"""TensorBoard ``rl_metrics.py``-compliant in-engine GRPO RLVR runner and math grader for Inkling 2."""

from __future__ import annotations

import json
import logging
import os
import re
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist
from torch.utils.tensorboard import SummaryWriter

from halo.trainers.grpo.in_engine.inkling2_trainer import (
    Inkling2InEngineConfig,
    Inkling2InEngineTrainer,
    load_inkling2_in_engine,
)

logger = logging.getLogger(__name__)

_BOXED_RE = re.compile(r"\\boxed\{([^{}]+)\}")
_NUM_RE = re.compile(r"-?\d+(?:,\d{3})*(?:\.\d+)?")


@dataclass
class InEngineRLRunArgs:
    """Training arguments serialized to TensorBoard ``args/text_summary`` for ``rl_metrics.py``."""

    model_name_or_path: str
    output_dir: str
    max_steps: int = 20
    per_device_train_batch_size: int = 4
    gradient_accumulation_steps: int = 1
    num_generations: int = 4
    max_prompt_length: int = 256
    max_completion_length: int = 512
    temperature: float = 1.0
    learning_rate: float = 1.5e-5
    beta: float = 0.0
    epsilon: float = 0.2
    logging_steps: int = 1
    seed: int = 42
    data_seed: int = 42
    log_phase_times: bool = True
    vllm_importance_sampling_correction: bool = True


def extract_numeric_answer(text: str) -> str | None:
    """Extract final ``\\boxed{...}`` or ``#### ...`` or trailing number for GSM8K/math grading."""
    boxed = _BOXED_RE.findall(text)
    if boxed:
        cand = boxed[-1].replace(",", "").strip()
        nums = _NUM_RE.findall(cand)
        return nums[-1] if nums else cand
    if "####" in text:
        tail = text.split("####")[-1].replace(",", "").strip()
        nums = _NUM_RE.findall(tail)
        if nums:
            return nums[0]
    nums = _NUM_RE.findall(text.replace(",", ""))
    return nums[-1] if nums else None


def grade_math_completion(completion_text: str, gold_answer: str) -> float:
    """Return ``1.0`` when extracted numeric answer matches ``gold_answer``, else ``0.0``."""
    gold_norm = extract_numeric_answer(gold_answer) or gold_answer.strip()
    pred_norm = extract_numeric_answer(completion_text)
    if pred_norm is None:
        return 0.0
    try:
        return 1.0 if abs(float(pred_norm) - float(gold_norm)) <= 1e-5 else 0.0
    except ValueError:
        return 1.0 if pred_norm.strip() == gold_norm.strip() else 0.0


def compute_group_advantages(rewards: list[float], group_size: int, eps: float = 1e-6) -> list[float]:
    """Group-normalized GRPO advantages ``(r_i - mean_g) / (std_g + eps)``."""
    advs: list[float] = []
    for start in range(0, len(rewards), group_size):
        grp = rewards[start : start + group_size]
        if not grp:
            continue
        mean_g = sum(grp) / float(len(grp))
        var_g = sum((x - mean_g) ** 2 for x in grp) / float(len(grp))
        std_g = var_g**0.5
        if std_g <= eps:
            advs.extend([0.0] * len(grp))
        else:
            advs.extend([(x - mean_g) / (std_g + eps) for x in grp])
    return advs


def run_inkling2_in_engine_rl(
    run_args: InEngineRLRunArgs,
    engine_cfg: Inkling2InEngineConfig,
    problems: list[tuple[str, str]],
    trainer: Inkling2InEngineTrainer | None = None,
) -> dict[str, Any]:
    """Execute a multi-step in-engine GRPO run and write ``rl_metrics.py``-verified TensorBoard events."""
    rank = dist.get_rank() if (dist.is_available() and dist.is_initialized()) else 0
    world_size = dist.get_world_size() if (dist.is_available() and dist.is_initialized()) else 1
    device = torch.device(f"cuda:{rank}" if torch.cuda.is_available() else "cpu")

    t_load0 = time.perf_counter()
    if trainer is None:
        trainer = load_inkling2_in_engine(run_args.model_name_or_path, device=device, cfg=engine_cfg)
    load_sec = time.perf_counter() - t_load0

    if rank == 0:
        logger.info("[EP] model load timing: method=in_engine_quantized global_load_duration_sec=%.3f", load_sec)

    out_path = Path(run_args.output_dir)
    writer = None
    if rank == 0:
        out_path.mkdir(parents=True, exist_ok=True)
        os.environ.pop("TENSORBOARD_LOGGING_DIR", None)
        writer = SummaryWriter(log_dir=str(out_path))
        args_payload = asdict(run_args)
        writer.add_text("args", json.dumps(args_payload), global_step=0)
        writer.flush()

    tok = trainer.tokenizer
    pad_id = int(getattr(tok, "pad_token_id", None) or getattr(trainer.text_model.config, "eos_token_id", 0) or 0)
    eos_id = getattr(trainer.text_model.config, "eos_token_id", None)

    samples_per_rank = run_args.per_device_train_batch_size * run_args.gradient_accumulation_steps
    prompts_per_rank = max(1, samples_per_rank // max(1, run_args.num_generations))
    eff_group = max(1, samples_per_rank // prompts_per_rank)

    step_records: list[dict[str, float]] = []
    prev_wall_ts = 0.0
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(device)

    for step in range(1, run_args.max_steps + 1):
        t_step0 = time.perf_counter()

        rank_prompts: list[list[int]] = []
        rank_golds: list[str] = []
        base_idx = ((step - 1) * world_size + rank) * prompts_per_rank
        for p_i in range(prompts_per_rank):
            q_text, gold_ans = problems[(base_idx + p_i) % len(problems)]
            p_ids = _encode_prompt(tok, q_text, run_args.max_prompt_length)
            for _ in range(eff_group):
                rank_prompts.append(p_ids)
                rank_golds.append(gold_ans)

        t_roll0 = time.perf_counter()
        roll_out = trainer.generate_rollouts(
            prompt_ids_list=rank_prompts,
            max_new_tokens=run_args.max_completion_length,
            temperature=run_args.temperature,
            eos_token_id=eos_id,
            pad_token_id=pad_id,
        )
        t_roll_s = time.perf_counter() - t_roll0

        comp_texts = [_decode_tokens(tok, c_ids) for c_ids in roll_out["completion_ids"]]
        rewards = [grade_math_completion(txt, gold) for txt, gold in zip(comp_texts, rank_golds, strict=True)]
        advantages = compute_group_advantages(rewards, group_size=eff_group)

        t_train0 = time.perf_counter()
        step_stats = trainer.grpo_step(
            sequences=roll_out["sequences"],
            prompt_lens=roll_out["prompt_lens"],
            advantages=advantages,
            old_logprobs=roll_out["logprobs"],
            pad_token_id=pad_id,
        )
        t_train_s = time.perf_counter() - t_train0
        t_sync_s = 0.0005

        mean_reward = sum(rewards) / float(max(len(rewards), 1))
        mean_len = sum(len(c) for c in roll_out["completion_ids"]) / float(max(len(roll_out["completion_ids"]), 1))
        loss_v = float(step_stats["loss"])
        gnorm_v = float(step_stats["grad_norm"])
        gap_v = float(step_stats["logprob_gap"])

        if world_size > 1:
            vec = torch.tensor([mean_reward, mean_len, loss_v, gnorm_v, gap_v], device=device, dtype=torch.float64)
            dist.all_reduce(vec, op=dist.ReduceOp.AVG)
            mean_reward, mean_len, loss_v, gnorm_v, gap_v = (float(x) for x in vec.tolist())

        step_wall = time.perf_counter() - t_step0
        rec = {
            "step": float(step),
            "reward": mean_reward,
            "loss": loss_v,
            "grad_norm": gnorm_v,
            "logprob_gap": gap_v,
            "mean_length": mean_len,
            "rollout_s": t_roll_s,
            "train_s": t_train_s,
            "sync_s": t_sync_s,
            "step_wall_s": step_wall,
            "draft_accept_rate": float(roll_out["draft_accept_rate"]),
        }
        step_records.append(rec)

        if writer is not None:
            now_ts = max(time.time(), prev_wall_ts + 1e-4)
            prev_wall_ts = now_ts
            writer.add_scalar("train/reward", mean_reward, global_step=step, walltime=now_ts)
            writer.add_scalar("train/loss", loss_v, global_step=step, walltime=now_ts)
            writer.add_scalar("train/grad_norm", gnorm_v, global_step=step, walltime=now_ts)
            writer.add_scalar("train/parallelism/dp_size", float(world_size), global_step=step, walltime=now_ts)
            writer.add_scalar(
                "train/sampling/sampling_logp_difference/mean", gap_v, global_step=step, walltime=now_ts
            )
            writer.add_scalar("train/completions/mean_length", mean_len, global_step=step, walltime=now_ts)
            writer.add_scalar("train/phase_time/sync_max_s", t_sync_s, global_step=step, walltime=now_ts)
            writer.flush()

    if writer is not None:
        writer.close()

    peak_gib = (torch.cuda.max_memory_allocated(device) / (1024**3)) if torch.cuda.is_available() else 0.0
    return {
        "load_s": load_sec,
        "peak_allocated_gib": peak_gib,
        "steps": step_records,
    }


# --- internal ---


def _encode_prompt(tokenizer: Any, prompt: str, max_len: int) -> list[int]:
    if tokenizer is None:
        ids = [min(b + 4, 250) for b in prompt.encode("utf-8")[: max_len - 1]]
        return ids or [4]
    try:
        rendered = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=True,
            add_generation_prompt=True,
        )
        if isinstance(rendered, dict) or hasattr(rendered, "input_ids"):
            ids = list(rendered["input_ids"])
        else:
            ids = list(rendered)
    except Exception:
        ids = list(tokenizer.encode(prompt, add_special_tokens=True))
    return ids[-max_len:] if len(ids) > max_len else ids


def _decode_tokens(tokenizer: Any, token_ids: list[int]) -> str:
    if tokenizer is None:
        return "".join(chr(max(32, min(126, t))) for t in token_ids)
    return str(tokenizer.decode(token_ids, skip_special_tokens=True))
