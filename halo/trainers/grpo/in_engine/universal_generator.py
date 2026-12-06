"""Model-agnostic live-weight ``torch.inference_mode()`` rollout generator + adaptive co-inference balancer.

Runs rollouts directly on the trainer GPU's live weights (Full-FT or PEFT/LoRA, zero weight copy, zero extra
weight VRAM) concurrently with vLLM (50/50 adaptive split) or standalone when ``use_vllm=false``:
  1. Works across any Halo model family (dense, MoE, hybrid Mamba-2+MoE+Attn, composite VLMs, and PEFT LoRA
     on any target modules) via the model's exact forward + ``HeadTransform``.
  2. Temporarily switches to ``eval()`` + ``use_cache=True`` inside ``torch.inference_mode()`` and restores
     training state in ``finally:`` so ``gradient_checkpointing`` never disables KV / Mamba-2 state caches.
  3. Passes ``logits_to_keep=1`` when supported so prefill never allocates ``[B, P, V]`` logits.
  4. Computes exact temperature-scaled ``log_softmax(logits / T)`` per generated token (``0.0000`` nats policy
     mismatch on trainer-generated completions).
  5. ``CoInferenceLoadBalancer`` measures per-sequence wall time on vLLM vs trainer GPUs and automatically
     converges to the exact optimal split ``n_vllm`` minimizing ``max(t_vllm, t_local)``.

Builds on public MIT-licensed ``keell0renz/ov-grpo`` (https://github.com/keell0renz/ov-grpo).
"""

from __future__ import annotations

import inspect
import logging
import os
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from halo.distributed.expert_parallel.deepep.capacity import bump_forward_generation
from halo.env import env_int
from halo.models.introspection.unwrapping import base_transformers_model

logger = logging.getLogger(__name__)


class CoInferenceLoadBalancer:
    """Closed-loop adaptive split controller balancing vLLM (GPU 0) and trainer GPUs (GPU 1..W)."""

    def __init__(self) -> None:
        self._vllm_sec_per_seq: float | None = None
        self._local_sec_per_seq: float | None = None
        self._ema_alpha = 0.45

    def choose_vllm_count(self, total_n: int, world_size: int) -> int:
        """Choose how many of ``total_n`` prompts go to vLLM (GPU 0); the rest split across ``world_size`` trainers."""
        override = env_int("HALO_CO_INFERENCE_VLLM_SEQS", -1)
        if override is not None and override >= 0:
            return min(total_n, int(override))
        if total_n <= 1:
            return total_n

        # Step 1 (cold start): balanced split across vLLM + trainer GPUs.
        if self._vllm_sec_per_seq is None or self._local_sec_per_seq is None:
            if world_size == 1:
                return max(1, total_n // 2)
            return max(1, total_n // (world_size + 1))

        s_v = max(self._vllm_sec_per_seq, 1e-4)
        s_l = max(self._local_sec_per_seq, 1e-4)
        # Minimize wall time max(k * s_v, ceil((total_n - k) / world_size) * s_l).
        # Keep k in [1, total_n - 1] whenever trainer-side work strictly reduces wall time vs vLLM-only.
        best_k = total_n
        best_t = total_n * s_v
        for k in range(1, total_n):
            rem = total_n - k
            per_rank = (rem + world_size - 1) // world_size
            t_est = max(k * s_v, per_rank * s_l)
            if t_est < best_t:
                best_t = t_est
                best_k = k
        return best_k

    def observe(self, *, n_vllm: int, t_vllm: float, n_local_max: int, t_local: float) -> None:
        """Update per-sequence wall-time EMA from observed step timings."""
        if n_vllm > 0 and t_vllm > 0.0:
            sv = t_vllm / float(n_vllm)
            self._vllm_sec_per_seq = (
                sv if self._vllm_sec_per_seq is None else (1.0 - self._ema_alpha) * self._vllm_sec_per_seq + self._ema_alpha * sv
            )
        if n_local_max > 0 and t_local > 0.0:
            sl = t_local / float(n_local_max)
            self._local_sec_per_seq = (
                sl
                if self._local_sec_per_seq is None
                else (1.0 - self._ema_alpha) * self._local_sec_per_seq + self._ema_alpha * sl
            )


class UniversalInEngineGenerator:
    """Live-weight ``torch.inference_mode()`` batched generator for any Halo Full-FT or PEFT/LoRA model."""

    def __init__(
        self,
        model: nn.Module,
        *,
        pad_token_id: int | None = None,
    ) -> None:
        self.model = model
        self.base_model = base_transformers_model(model)
        self.config = getattr(self.base_model, "config", getattr(model, "config", None))
        self.device = next(model.parameters()).device
        self._pad_token_id = _resolve_pad_token_id(pad_token_id, self.config)
        self._supports_logits_to_keep = _accepts_kwarg(self.base_model.forward, "logits_to_keep")
        self._supports_position_ids = _accepts_kwarg(self.base_model.forward, "position_ids")

    @torch.inference_mode()
    def generate(
        self,
        prompt_ids_list: list[list[int]],
        *,
        max_new_tokens: int,
        temperature: float = 1.0,
        top_p: float = 1.0,
        top_k: int = 0,
        min_p: float = 0.0,
        repetition_penalty: float = 1.0,
        eos_token_ids: int | list[int] | set[int] | None = None,
        seed: int | None = None,
    ) -> dict[str, Any]:
        """Generate ``len(prompt_ids_list)`` completions with exact policy log-probabilities."""
        bsz = len(prompt_ids_list)
        if bsz == 0 or max_new_tokens <= 0:
            return {"completion_ids": [[] for _ in range(bsz)], "logprobs": [[] for _ in range(bsz)]}

        stop_set = _normalize_stop_ids(eos_token_ids, self.config)
        gen_seed = (int.from_bytes(os.urandom(8), "little") & 0x7FFFFFFF) if seed is None else int(seed)
        rng = torch.Generator(device=self.device).manual_seed(gen_seed)

        # Left-pad prompts into a single batched prefill tensor [B, P_max].
        prompt_lens = [len(p) for p in prompt_ids_list]
        max_p = max(prompt_lens)
        input_ids = torch.full((bsz, max_p), self._pad_token_id, device=self.device, dtype=torch.long)  # [B, P]
        attn_mask = torch.zeros((bsz, max_p), device=self.device, dtype=torch.long)  # [B, P]
        for b, p_ids in enumerate(prompt_ids_list):
            p_len = len(p_ids)
            if p_len > 0:
                input_ids[b, max_p - p_len :] = torch.tensor(p_ids, device=self.device, dtype=torch.long)
                attn_mask[b, max_p - p_len :] = 1

        comp_tokens: list[list[int]] = [[] for _ in range(bsz)]
        comp_logps: list[list[float]] = [[] for _ in range(bsz)]
        history_seqs: list[list[int]] = [list(p) for p in prompt_ids_list]
        finished = [False] * bsz

        was_training = self.model.training
        prev_use_cache = getattr(self.config, "use_cache", None)
        self.model.eval()
        if self.config is not None and hasattr(self.config, "use_cache"):
            self.config.use_cache = True

        try:
            # Prefill pass: compute KV / Mamba-2 recurrent cache and last-token logits [B, V].
            prefill_kwargs: dict[str, Any] = {
                "input_ids": input_ids,
                "attention_mask": attn_mask,
                "use_cache": True,
            }
            if self._supports_position_ids:
                pos_ids = attn_mask.cumsum(dim=-1) - 1
                pos_ids.masked_fill_(attn_mask == 0, 0)
                prefill_kwargs["position_ids"] = pos_ids
            if self._supports_logits_to_keep:
                prefill_kwargs["logits_to_keep"] = 1

            bump_forward_generation()
            out = self.model(**prefill_kwargs)
            logits = out.logits[:, -1, :]  # [B, V]
            past_kv = getattr(out, "past_key_values", None)
            del out

            cur_pos = attn_mask.sum(dim=-1, keepdim=True)  # [B, 1] next token position per row
            one_col = torch.ones((bsz, 1), device=self.device, dtype=torch.long)

            for step in range(max_new_tokens):
                toks, lps = _sample_batch_tokens(
                    logits=logits,
                    temperature=temperature,
                    top_p=top_p,
                    top_k=top_k,
                    min_p=min_p,
                    repetition_penalty=repetition_penalty,
                    history_seqs=history_seqs,
                    rng=rng,
                )
                tok_list = toks.tolist()
                lp_list = lps.tolist()

                all_done = True
                for b in range(bsz):
                    if finished[b]:
                        continue
                    t_id = int(tok_list[b])
                    comp_tokens[b].append(t_id)
                    comp_logps[b].append(float(lp_list[b]))
                    history_seqs[b].append(t_id)
                    if t_id in stop_set:
                        finished[b] = True
                    else:
                        all_done = False

                if all_done or step + 1 >= max_new_tokens:
                    break

                # Single-token autoregressive decode step using live KV / Mamba cache.
                next_ids = toks.unsqueeze(1)  # [B, 1]
                attn_mask = torch.cat([attn_mask, one_col], dim=1)  # [B, P + step + 1]
                step_kwargs: dict[str, Any] = {
                    "input_ids": next_ids,
                    "attention_mask": attn_mask,
                    "past_key_values": past_kv,
                    "use_cache": True,
                }
                if self._supports_position_ids:
                    step_kwargs["position_ids"] = cur_pos
                if self._supports_logits_to_keep:
                    step_kwargs["logits_to_keep"] = 1

                bump_forward_generation()
                out = self.model(**step_kwargs)
                logits = out.logits[:, -1, :]  # [B, V]
                past_kv = getattr(out, "past_key_values", None)
                del out
                cur_pos = cur_pos + 1
        finally:
            if prev_use_cache is not None and self.config is not None:
                self.config.use_cache = prev_use_cache
            if was_training:
                self.model.train()

        return {"completion_ids": comp_tokens, "logprobs": comp_logps}


# --- internal ---


def _accepts_kwarg(fn: Any, name: str) -> bool:
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    if name in sig.parameters:
        return True
    return any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())


def _resolve_pad_token_id(pad_token_id: int | None, config: Any) -> int:
    if pad_token_id is not None:
        return int(pad_token_id)
    for attr in ("pad_token_id", "eos_token_id"):
        val = getattr(config, attr, None)
        if isinstance(val, int):
            return val
        if isinstance(val, (list, tuple)) and val:
            return int(val[0])
    return 0


def _normalize_stop_ids(eos_token_ids: int | list[int] | set[int] | None, config: Any) -> set[int]:
    stop: set[int] = set()
    for raw in (eos_token_ids, getattr(config, "eos_token_id", None)):
        if isinstance(raw, int):
            stop.add(raw)
        elif isinstance(raw, (list, tuple, set)):
            stop.update(int(x) for x in raw)
    return stop


def _sample_batch_tokens(
    *,
    logits: torch.Tensor,  # [B, V]
    temperature: float,
    top_p: float,
    top_k: int,
    min_p: float,
    repetition_penalty: float,
    history_seqs: list[list[int]],
    rng: torch.Generator,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample ``[B]`` tokens and return exact temperature-scaled policy log-probs ``[B]``."""
    bsz = logits.shape[0]
    logits_f = logits.float()  # [B, V]
    eff_temp = max(float(temperature), 1e-6)
    policy_logp = F.log_softmax(logits_f / eff_temp, dim=-1)  # [B, V] exact trainer logp

    if temperature <= 0.0:
        toks = logits_f.argmax(dim=-1)  # [B]
        lps = policy_logp.gather(1, toks.unsqueeze(1)).squeeze(1)
        return toks, lps

    sample_logits = logits_f.clone()
    if repetition_penalty != 1.0:
        for b in range(bsz):
            if not history_seqs[b]:
                continue
            seen = torch.tensor(list(set(history_seqs[b])), device=logits.device, dtype=torch.long)
            scores = sample_logits[b, seen]
            sample_logits[b, seen] = torch.where(scores < 0, scores * repetition_penalty, scores / repetition_penalty)

    sample_logits = sample_logits / eff_temp

    if top_k > 0 and top_k < sample_logits.shape[-1]:
        kth = torch.topk(sample_logits, k=top_k, dim=-1).values[:, -1:]
        sample_logits = sample_logits.masked_fill(sample_logits < kth, float("-inf"))

    if min_p > 0.0:
        probs_tmp = F.softmax(sample_logits, dim=-1)
        max_p = probs_tmp.max(dim=-1, keepdim=True).values
        sample_logits = sample_logits.masked_fill(probs_tmp < (min_p * max_p), float("-inf"))

    if 0.0 < top_p < 1.0:
        sorted_logits, sorted_idx = torch.sort(sample_logits, descending=True, dim=-1)
        sorted_probs = F.softmax(sorted_logits, dim=-1)
        cum_probs = torch.cumsum(sorted_probs, dim=-1)
        remove = cum_probs > top_p
        remove[:, 1:] = remove[:, :-1].clone()
        remove[:, 0] = False
        sorted_logits = sorted_logits.masked_fill(remove, float("-inf"))
        sample_logits = torch.full_like(sample_logits, float("-inf"))
        sample_logits.scatter_(1, sorted_idx, sorted_logits)

    probs = F.softmax(sample_logits, dim=-1)  # [B, V]
    toks = torch.multinomial(probs, num_samples=1, generator=rng).squeeze(1)  # [B]
    lps = policy_logp.gather(1, toks.unsqueeze(1)).squeeze(1)  # [B] exact policy logp
    return toks, lps
