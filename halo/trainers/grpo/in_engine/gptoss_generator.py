"""In-engine CUDA-Graph generator for GptOss over live trainer weights with static-pointer views, indirect active-K
Triton Gather-GEMM, ring SWA-128 KV cache, fused sink decode attention, and 2-tier lossless speculative decoding."""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from typing import Any

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F

from halo.env import env_flag, env_int, head_sniper_enabled, speculative_decode
from halo.kernels.gptoss_fast_moe import (
    fused_add_rmsnorm,
    fused_moe_combine_add_rmsnorm,
    fused_rmsnorm,
    fused_rope_and_write_kv,
    gptoss_indirect_moe_slots,
)
from halo.kernels.gptoss_sink_attn import gptoss_sink_flash_attention, gptoss_sink_kv_decode_attn
from halo.kernels.head_sniper import HeadSniper
from halo.kernels.prompt_span_draft import AdaptivePromptSpanController, verify_deterministic_draft
from halo.trainers.grpo.in_engine.gptoss_ov_grpo import GptOssLiveWeightView, moe_grouped_forward

logger = logging.getLogger(__name__)


class StaticGptOssCache:
    """Zero-allocation rollbackable KV cache: L2-resident ``SWA-128`` ring buffers + linear full-attention buffers."""

    def __init__(
        self,
        config: Any,
        max_batch_size: int,
        max_seq_len: int,
        device: torch.device,
        dtype: torch.dtype = torch.bfloat16,
        max_draft_q: int = 16,
    ) -> None:
        self.num_layers = int(config.num_hidden_layers)
        self.h_kv = int(config.num_key_value_heads)
        self.head_dim = int(getattr(config, "head_dim", int(config.hidden_size) // int(config.num_attention_heads)))
        self.max_batch_size = int(max_batch_size)
        self.max_seq_len = int(max_seq_len)
        self.device = device
        self.dtype = dtype

        swa_win = getattr(config, "sliding_window", 128)
        swa_win = int(swa_win) if swa_win is not None and int(swa_win) > 0 else 0
        layer_types = getattr(config, "layer_types", None)
        self.swa_ring_cap = (
            min(self.max_seq_len, swa_win + max(int(max_draft_q), 8)) if swa_win > 0 else self.max_seq_len
        )

        self.layer_windows: list[int] = []
        self.layer_ring_caps: list[int] = []
        self.k_cache: list[torch.Tensor] = []
        self.v_cache: list[torch.Tensor] = []

        for li in range(self.num_layers):
            is_swa = (
                swa_win > 0
                and layer_types is not None
                and li < len(layer_types)
                and "sliding" in str(layer_types[li]).lower()
            )
            win = swa_win if is_swa else 0
            cap = self.swa_ring_cap if (is_swa and self.swa_ring_cap < self.max_seq_len) else self.max_seq_len
            ring_cap = cap if (is_swa and cap < self.max_seq_len) else 0
            self.layer_windows.append(win)
            self.layer_ring_caps.append(ring_cap)
            self.k_cache.append(
                torch.zeros((self.max_batch_size, self.h_kv, cap, self.head_dim), device=device, dtype=dtype)
            )
            self.v_cache.append(
                torch.zeros((self.max_batch_size, self.h_kv, cap, self.head_dim), device=device, dtype=dtype)
            )

        self.seqlens = torch.zeros((self.max_batch_size,), device=device, dtype=torch.int32)

    def reset(self, batch_size: int | None = None) -> None:
        if batch_size is None:
            self.seqlens.zero_()
        else:
            self.seqlens[:batch_size].zero_()

    def copy_row(self, src_b: int, dst_b: int, seq_len: int) -> None:
        """Copy prefilled KV state from batch slot ``src_b`` to ``dst_b`` (reuses shared-prompt prefill in GRPO)."""
        for li in range(self.num_layers):
            cap = self.k_cache[li].shape[2]
            copy_n = min(seq_len, cap)
            self.k_cache[li][dst_b, :, :copy_n, :].copy_(self.k_cache[li][src_b, :, :copy_n, :])
            self.v_cache[li][dst_b, :, :copy_n, :].copy_(self.v_cache[li][src_b, :, :copy_n, :])
        self.seqlens[dst_b] = seq_len

    def write_kv(
        self,
        layer_idx: int,
        k_new: torch.Tensor,  # [B, H_kv, Q, Dh]
        v_new: torch.Tensor,  # [B, H_kv, Q, Dh]
        seqlens_before: torch.Tensor,  # [B] int32
        q_offsets: torch.Tensor,  # [Q] int64
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
        """Scatter ``Q`` new K/V tokens into static cache buffers with zero host syncs (CUDA-graph safe)."""
        bsz, h_kv, q_len, dh = k_new.shape
        k_buf = self.k_cache[layer_idx][:bsz]
        v_buf = self.v_cache[layer_idx][:bsz]
        cap = k_buf.shape[2]
        ring_cap = self.layer_ring_caps[layer_idx]
        starts = seqlens_before[:bsz].to(torch.long)  # [B]
        total_lens = seqlens_before[:bsz] + q_len  # [B] int32

        if ring_cap > 0:
            if q_len > cap:
                tail_offs = torch.arange(q_len - cap, q_len, device=k_new.device, dtype=torch.long)
                pos = (starts.unsqueeze(1) + tail_offs.unsqueeze(0)) % cap
                idx = pos.unsqueeze(1).unsqueeze(-1).expand(bsz, h_kv, cap, dh)
                k_buf.scatter_(2, idx, k_new[:, :, -cap:, :].to(self.dtype))
                v_buf.scatter_(2, idx, v_new[:, :, -cap:, :].to(self.dtype))
                return k_buf, v_buf, total_lens, ring_cap
            pos = (starts.unsqueeze(1) + q_offsets.unsqueeze(0)) % cap
        else:
            pos = (starts.unsqueeze(1) + q_offsets.unsqueeze(0)).clamp(0, cap - 1)

        idx = pos.unsqueeze(1).unsqueeze(-1).expand(bsz, h_kv, q_len, dh)
        k_buf.scatter_(2, idx, k_new.to(self.dtype))
        v_buf.scatter_(2, idx, v_new.to(self.dtype))
        return k_buf, v_buf, total_lens, ring_cap


@dataclass
class _CapturedStepGraph:
    graph: torch.cuda.CUDAGraph
    input_ids: torch.Tensor  # [B, Q] int64
    seqlens_in: torch.Tensor  # [B] int32
    logits_out: torch.Tensor  # [B, Q, V] bf16
    q_offsets: torch.Tensor  # [Q] int64 (pinned alive for graph replay)
    q_rot_buf: torch.Tensor  # [B, H_q, Q, Dh] (pinned alive for graph replay)
    act_buf: torch.Tensor  # [B*Q*top_k, I] (pinned alive for graph replay)
    slots_buf: torch.Tensor  # [B*Q, top_k, D] (pinned alive for graph replay)
    bsz: int
    q_len: int
    top_k: int


class GptOssInEngineGenerator:
    """CUDA-Graphed in-engine generator operating directly on live ``GptOssForCausalLM`` trainer weights."""

    def __init__(
        self,
        model: nn.Module,
        *,
        weight_view: GptOssLiveWeightView | None = None,
        max_batch_size: int = 4,
        max_seq_len: int = 1536,
        spec_k: int | None = None,
        use_cuda_graphs: bool | None = None,
    ) -> None:
        self.model = model
        self.weights = weight_view if weight_view is not None else GptOssLiveWeightView(model)
        self.backbone = self.weights.backbone
        self.lm_head = self.weights.lm_head
        self.config = self.weights.config
        self.device = self.weights.device
        self.dtype = self.weights.dtype
        self.max_batch_size = int(max_batch_size)
        self.max_seq_len = int(max_seq_len)

        self.num_layers = int(self.config.num_hidden_layers)
        self.hidden_size = int(self.config.hidden_size)
        self.h_q = int(self.config.num_attention_heads)
        self.h_kv = int(self.config.num_key_value_heads)
        self.head_dim = int(getattr(self.config, "head_dim", self.hidden_size // self.h_q))
        self.top_k = int(getattr(self.config, "num_experts_per_tok", 4))
        self.num_experts = int(getattr(self.config, "num_local_experts", 32))
        self.vocab_size = int(self.weights.lm_head_w.shape[0])
        self.final_norm_eps = float(getattr(self.backbone.norm, "variance_epsilon", 1e-5))

        self.spec_k = int(spec_k) if spec_k is not None else env_int("HALO_SPEC_K", 3)
        self.spec_k_max = max(16, self.spec_k)
        self.use_cuda_graphs = (
            env_flag("HALO_IN_ENGINE_CUDA_GRAPHS", True) if use_cuda_graphs is None else bool(use_cuda_graphs)
        ) and torch.cuda.is_available()
        # Tier-1 suffix n-gram lookup is zero draft cost (always profitable); Tier-2 top_k=1 self-draft is opt-in
        self.enable_tier2_draft = env_flag("HALO_SPEC_TIER2", False)

        self.cos_table, self.sin_table = self._precompute_rope(self.max_seq_len)
        self.cache = StaticGptOssCache(
            self.config,
            max_batch_size=self.max_batch_size,
            max_seq_len=self.max_seq_len,
            device=self.device,
            dtype=self.dtype,
            max_draft_q=max(20, self.spec_k_max + 4),
        )
        self._graphs: dict[tuple[int, int, int], _CapturedStepGraph] = {}
        self._captured_ptrs: dict[int, int] = {}
        self._head_sniper: HeadSniper | None = None
        self._step_counter = 0

    def ensure_capacity(self, batch_size: int, max_seq_len: int) -> None:
        """Grow static KV cache or RoPE table if a prompt + completion exceeds initial capacity."""
        need_reset = False
        if max_seq_len > self.max_seq_len:
            self.max_seq_len = max(max_seq_len, int(self.max_seq_len * 1.5))
            self.cos_table, self.sin_table = self._precompute_rope(self.max_seq_len)
            need_reset = True
        if batch_size > self.max_batch_size:
            self.max_batch_size = batch_size
            need_reset = True
        if need_reset:
            self._graphs.clear()
            self._captured_ptrs.clear()
            self.cache = StaticGptOssCache(
                self.config,
                max_batch_size=self.max_batch_size,
                max_seq_len=self.max_seq_len,
                device=self.device,
                dtype=self.dtype,
                max_draft_q=max(20, self.spec_k_max + 4),
            )

    def verify_weight_ptrs_invariant(self) -> bool:
        """Verify live weight ``data_ptr()`` stability across steps; invalidates graphs only if a pointer moved."""
        if not self._captured_ptrs:
            return True
        current = self._snapshot_weight_ptrs()
        if current != self._captured_ptrs:
            logger.warning("GptOssInEngineGenerator detected moved weight data_ptr(); recapturing CUDA graphs.")
            self._graphs.clear()
            self._captured_ptrs = current
            return False
        return True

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
        use_speculative: bool | None = None,
        use_head_sniper: bool | None = None,
    ) -> dict[str, Any]:
        """Generate ``len(prompt_ids_list)`` completions with exact target log-probabilities."""
        bsz = len(prompt_ids_list)
        if bsz == 0:
            return {"completion_ids": [], "logprobs": [], "draft_accept_rate": 0.0}

        max_prompt = max(len(p) for p in prompt_ids_list)
        needed_seq = max_prompt + max_new_tokens + self.spec_k_max + 8
        self.ensure_capacity(bsz, needed_seq)
        self.verify_weight_ptrs_invariant()

        stop_set = _normalize_stop_ids(eos_token_ids, self.config)
        self._step_counter += 1
        gen_seed = (int.from_bytes(os.urandom(8), "little") & 0x7FFFFFFF) if seed is None else int(seed)
        if self.weights.ep_size > 1 and self.weights.ep_group is not None:
            seed_t = torch.tensor([gen_seed], device=self.device, dtype=torch.int64)
            src_rank = dist.get_global_rank(self.weights.ep_group, 0)
            dist.broadcast(seed_t, src=src_rank, group=self.weights.ep_group)
            gen_seed = int(seed_t.item())
        rng = torch.Generator(device=self.device).manual_seed(gen_seed)

        # Prefill prompts (deduplicating identical prompts in GRPO groups so a 4x group prefills ONCE!)
        self.cache.reset(bsz)
        lead_tokens = torch.empty((bsz, 1), device=self.device, dtype=torch.long)
        prefilled_by_key: dict[tuple[int, ...], int] = {}
        for b, p_ids in enumerate(prompt_ids_list):
            if len(p_ids) > 1:
                prefix_key = tuple(p_ids[:-1])
                if prefix_key in prefilled_by_key:
                    self.cache.copy_row(prefilled_by_key[prefix_key], b, len(p_ids) - 1)
                else:
                    self._prefill_single(b, p_ids[:-1])
                    prefilled_by_key[prefix_key] = b
            else:
                self.cache.seqlens[b] = 0
            lead_tokens[b, 0] = p_ids[-1]

        spec_on = (
            (speculative_decode() if use_speculative is None else bool(use_speculative))
            and (max_new_tokens >= 4)
            and (repetition_penalty == 1.0)
        )
        sniper_on = (
            (head_sniper_enabled() if use_head_sniper is None else bool(use_head_sniper))
            and (temperature <= 1e-6)
            and (repetition_penalty == 1.0)
        )
        sniper = self._get_head_sniper() if sniper_on else None
        span_ctrl = AdaptivePromptSpanController(bsz, k_min=4, k_max=self.spec_k_max) if spec_on else None
        k_tier2 = max(2, self.spec_k)

        comp_tokens: list[list[int]] = [[] for _ in range(bsz)]
        comp_logps: list[list[float]] = [[] for _ in range(bsz)]
        history_seqs: list[list[int]] = [list(p) for p in prompt_ids_list]
        finished = [False] * bsz
        total_drafted = 0
        total_accepted = 0

        # Track adaptive Tier-2 acceptance so we automatically drop Tier-2 if acceptance is too low
        tier2_attempts = 0
        tier2_accepted = 0

        while not all(finished):
            if not spec_on:
                if sniper is not None:
                    normed = self._step_hidden(lead_tokens, self.cache.seqlens[:bsz], top_k=self.top_k)[:, 0, :]
                    next_ids, _, picked_lps = sniper.certified_argmax(normed)
                else:
                    logits = self._step_tokens(lead_tokens, self.cache.seqlens[:bsz], top_k=self.top_k)[
                        :, 0, :
                    ].float()
                    if repetition_penalty != 1.0:
                        _apply_repetition_penalty_(logits, history_seqs, repetition_penalty)
                    next_ids, picked_lps = _sample_with_logprobs(
                        logits, temperature=temperature, top_p=top_p, top_k=top_k, min_p=min_p, rng=rng
                    )
                if self.weights.ep_size > 1 and self.weights.ep_group is not None:
                    src_rank = dist.get_global_rank(self.weights.ep_group, 0)
                    dist.broadcast(next_ids, src=src_rank, group=self.weights.ep_group)
                    dist.broadcast(picked_lps, src=src_rank, group=self.weights.ep_group)
                self.cache.seqlens[:bsz] += 1
                lead_tokens.copy_(next_ids.unsqueeze(1))
                next_cpu = next_ids.tolist()
                lps_cpu = picked_lps.tolist()
                for b in range(bsz):
                    if finished[b]:
                        continue
                    tok = int(next_cpu[b])
                    comp_tokens[b].append(tok)
                    comp_logps[b].append(float(lps_cpu[b]))
                    history_seqs[b].append(tok)
                    if tok in stop_set or len(comp_tokens[b]) >= max_new_tokens:
                        finished[b] = True
                continue

            # --- Tier 1: Independent Per-Row Adaptive K=4..16 Prompt-Span Lookup ---
            assert span_ctrl is not None
            rem_tokens = [max(0, max_new_tokens - len(comp_tokens[b])) for b in range(bsz)]
            ngram_drafts, row_eff_k, k_span = span_ctrl.propose(history_seqs, finished, rem_tokens)
            saved_seqlens = self.cache.seqlens[:bsz].clone()
            draft_is_deterministic = False
            draft_probs: torch.Tensor | None = None
            k_step = 0

            if k_span > 0:
                draft_ids = torch.tensor(ngram_drafts, device=self.device, dtype=torch.long)  # [B, k_span]
                draft_is_deterministic = True
                k_step = k_span
            elif self.enable_tier2_draft and (
                tier2_attempts < 24 or (tier2_accepted / max(tier2_attempts, 1)) >= 0.45
            ):
                # --- Tier 2: Top-1-Expert Fast Self-Draft (4x lower MoE HBM traffic) ---
                k_step = k_tier2
                row_eff_k = [min(k_step, max(0, rem_tokens[b] - 1)) if not finished[b] else 0 for b in range(bsz)]
                draft_tok_list: list[torch.Tensor] = []
                draft_prob_list: list[torch.Tensor] = []
                cur_tok = lead_tokens
                cur_lens = saved_seqlens.clone()
                for _ in range(k_step):
                    d_logits = self._step_tokens(cur_tok, cur_lens, top_k=1)[:, 0, :].float()
                    cur_lens += 1
                    if temperature <= 1e-6:
                        nxt = d_logits.argmax(dim=-1, keepdim=True)
                    else:
                        d_probs = _processed_probs(
                            d_logits, temperature=temperature, top_p=top_p, top_k=top_k, min_p=min_p
                        )
                        nxt = torch.multinomial(d_probs, num_samples=1, generator=rng)
                        draft_prob_list.append(d_probs.unsqueeze(1))
                    if self.weights.ep_size > 1 and self.weights.ep_group is not None:
                        src_rank = dist.get_global_rank(self.weights.ep_group, 0)
                        dist.broadcast(nxt, src=src_rank, group=self.weights.ep_group)
                    draft_tok_list.append(nxt)
                    cur_tok = nxt
                draft_ids = torch.cat(draft_tok_list, dim=1)  # [B, k_step]
                draft_probs = None if temperature <= 1e-6 else torch.cat(draft_prob_list, dim=1)  # [B, k_step, V]
            else:
                # Fallback to single-step decode when both drafters are cold or on cooldown
                if sniper is not None:
                    normed = self._step_hidden(lead_tokens, saved_seqlens, top_k=self.top_k)[:, 0, :]
                    next_ids, _, picked_lps = sniper.certified_argmax(normed)
                else:
                    logits = self._step_tokens(lead_tokens, saved_seqlens, top_k=self.top_k)[:, 0, :].float()
                    next_ids, picked_lps = _sample_with_logprobs(
                        logits, temperature=temperature, top_p=top_p, top_k=top_k, min_p=min_p, rng=rng
                    )
                if self.weights.ep_size > 1 and self.weights.ep_group is not None:
                    src_rank = dist.get_global_rank(self.weights.ep_group, 0)
                    dist.broadcast(next_ids, src=src_rank, group=self.weights.ep_group)
                    dist.broadcast(picked_lps, src=src_rank, group=self.weights.ep_group)
                self.cache.seqlens[:bsz] = saved_seqlens + 1
                lead_tokens.copy_(next_ids.unsqueeze(1))
                next_cpu = next_ids.tolist()
                lps_cpu = picked_lps.tolist()
                for b in range(bsz):
                    if finished[b]:
                        continue
                    tok = int(next_cpu[b])
                    comp_tokens[b].append(tok)
                    comp_logps[b].append(float(lps_cpu[b]))
                    history_seqs[b].append(tok)
                    if tok in stop_set or len(comp_tokens[b]) >= max_new_tokens:
                        finished[b] = True
                continue

            # --- Target Verification Pass (exact top_k=4, q_len = k_step + 1, overwrites draft KV slots cleanly) ---
            verify_in = torch.cat([lead_tokens, draft_ids], dim=1)  # [B, k_step + 1]
            sniper_ids_cpu: list[list[int]] | None = None
            sniper_lps_cpu: list[list[float]] | None = None
            logits_v: torch.Tensor | None = None
            if sniper is not None and draft_is_deterministic:
                normed_v = self._step_hidden(verify_in, saved_seqlens, top_k=self.top_k)  # [B, k_step + 1, D]
                s_ids, _, s_lps = sniper.certified_argmax(normed_v)
                if self.weights.ep_size > 1 and self.weights.ep_group is not None:
                    src_rank = dist.get_global_rank(self.weights.ep_group, 0)
                    dist.broadcast(s_ids, src=src_rank, group=self.weights.ep_group)
                    dist.broadcast(s_lps, src=src_rank, group=self.weights.ep_group)
                sniper_ids_cpu = s_ids.tolist()
                sniper_lps_cpu = s_lps.tolist()
                probs_v = log_probs_v = None
            else:
                logits_v = self._step_tokens(verify_in, saved_seqlens, top_k=self.top_k).float()  # [B, k_step + 1, V]
                probs_v, log_probs_v = _processed_probs_and_logprobs(
                    logits_v, temperature=temperature, top_p=top_p, top_k=top_k, min_p=min_p
                )

            base_lens_cpu = saved_seqlens.tolist()
            draft_ids_cpu = draft_ids.tolist()
            new_lens_cpu = list(base_lens_cpu)
            step_records: list[tuple[list[int], list[float], int, bool]] = []

            if self.weights.ep_size <= 1 or self.weights.ep_rank == 0:
                for b in range(bsz):
                    if finished[b]:
                        step_records.append(([], [], 0, True))
                        continue
                    eff_k = row_eff_k[b]
                    if draft_is_deterministic:
                        if sniper_ids_cpu is not None and sniper_lps_cpu is not None:
                            emitted_toks: list[int] = []
                            emitted_lps: list[float] = []
                            n_acc = 0
                            hit_stop = False
                            for j in range(eff_k):
                                t_star = int(sniper_ids_cpu[b][j])
                                d_tok = int(draft_ids_cpu[b][j])
                                if d_tok == t_star:
                                    emitted_toks.append(d_tok)
                                    emitted_lps.append(float(sniper_lps_cpu[b][j]))
                                    n_acc += 1
                                    if d_tok in stop_set:
                                        hit_stop = True
                                        break
                                else:
                                    emitted_toks.append(t_star)
                                    emitted_lps.append(float(sniper_lps_cpu[b][j]))
                                    hit_stop = t_star in stop_set
                                    break
                            else:
                                bonus = int(sniper_ids_cpu[b][eff_k])
                                emitted_toks.append(bonus)
                                emitted_lps.append(float(sniper_lps_cpu[b][eff_k]))
                                hit_stop = bonus in stop_set
                        else:
                            assert logits_v is not None
                            emitted_toks, emitted_lps, n_acc, hit_stop = verify_deterministic_draft(
                                logits_row=logits_v[b],
                                draft_row=draft_ids_cpu[b],
                                eff_k=eff_k,
                                temperature=temperature,
                                top_p=top_p,
                                top_k=top_k,
                                min_p=min_p,
                                rng=rng,
                                stop_set=stop_set,
                                policy_logprobs_row=log_probs_v[b] if log_probs_v is not None else None,
                            )
                        step_records.append((emitted_toks, emitted_lps, n_acc, hit_stop))
                        continue

                    # Tier-2 stochastic self-draft verification
                    assert logits_v is not None and probs_v is not None and log_probs_v is not None
                    emitted_toks = []
                    emitted_lps = []
                    n_acc = 0
                    hit_stop = False
                    if temperature <= 1e-6:
                        argmax_v = logits_v[b].argmax(dim=-1).tolist()
                        for j in range(eff_k):
                            t_star = int(argmax_v[j])
                            d_tok = int(draft_ids_cpu[b][j])
                            if d_tok == t_star:
                                emitted_toks.append(d_tok)
                                emitted_lps.append(float(log_probs_v[b, j, d_tok].item()))
                                n_acc += 1
                                if d_tok in stop_set:
                                    hit_stop = True
                                    break
                            else:
                                emitted_toks.append(t_star)
                                emitted_lps.append(float(log_probs_v[b, j, t_star].item()))
                                hit_stop = t_star in stop_set
                                break
                        else:
                            bonus = int(argmax_v[eff_k])
                            emitted_toks.append(bonus)
                            emitted_lps.append(float(log_probs_v[b, eff_k, bonus].item()))
                            hit_stop = bonus in stop_set
                    else:
                        assert draft_probs is not None
                        u_draws = torch.rand((eff_k,), device=self.device, generator=rng).tolist() if eff_k > 0 else []
                        for j in range(eff_k):
                            d_tok = int(draft_ids_cpu[b][j])
                            p_d = float(probs_v[b, j, d_tok].item())
                            q_d = max(float(draft_probs[b, j, d_tok].item()), 1e-12)
                            if u_draws[j] <= min(1.0, p_d / q_d):
                                emitted_toks.append(d_tok)
                                emitted_lps.append(float(log_probs_v[b, j, d_tok].item()))
                                n_acc += 1
                                if d_tok in stop_set:
                                    hit_stop = True
                                    break
                            else:
                                diff = (probs_v[b, j] - draft_probs[b, j]).clamp_min(0.0)
                                s_res = float(diff.sum().item())
                                res_dist = (diff / s_res) if s_res > 1e-12 else probs_v[b, j]
                                corr_tok = int(torch.multinomial(res_dist, num_samples=1, generator=rng).item())
                                emitted_toks.append(corr_tok)
                                emitted_lps.append(float(log_probs_v[b, j, corr_tok].item()))
                                hit_stop = corr_tok in stop_set
                                break
                        else:
                            bonus_tok = int(torch.multinomial(probs_v[b, eff_k], num_samples=1, generator=rng).item())
                            emitted_toks.append(bonus_tok)
                            emitted_lps.append(float(log_probs_v[b, eff_k, bonus_tok].item()))
                            hit_stop = bonus_tok in stop_set
                    step_records.append((emitted_toks, emitted_lps, n_acc, hit_stop))

            if self.weights.ep_size > 1 and self.weights.ep_group is not None:
                obj_box: list[Any] = [step_records if self.weights.ep_rank == 0 else None]
                src_rank = dist.get_global_rank(self.weights.ep_group, 0)
                dist.broadcast_object_list(obj_box, src=src_rank, group=self.weights.ep_group)
                step_records = obj_box[0]

            for b in range(bsz):
                if finished[b]:
                    continue
                emitted_toks, emitted_lps, n_acc, hit_stop = step_records[b]
                eff_k = row_eff_k[b]
                if draft_is_deterministic:
                    span_ctrl.observe(b, eff_k, n_acc)
                else:
                    tier2_attempts += eff_k
                    tier2_accepted += n_acc
                total_drafted += eff_k
                total_accepted += n_acc

                rem = max_new_tokens - len(comp_tokens[b])
                if len(emitted_toks) > rem:
                    emitted_toks = emitted_toks[:rem]
                    emitted_lps = emitted_lps[:rem]
                    n_acc = min(n_acc, max(0, rem - 1))
                comp_tokens[b].extend(emitted_toks)
                comp_logps[b].extend(emitted_lps)
                history_seqs[b].extend(emitted_toks)
                lead_tokens[b, 0] = emitted_toks[-1]
                if hit_stop or len(comp_tokens[b]) >= max_new_tokens:
                    finished[b] = True
                new_lens_cpu[b] = int(base_lens_cpu[b]) + 1 + n_acc

            self.cache.seqlens[:bsz].copy_(torch.tensor(new_lens_cpu, device=self.device, dtype=torch.int32))

        accept_rate = float(total_accepted) / float(max(total_drafted, 1))
        return {
            "completion_ids": comp_tokens,
            "logprobs": comp_logps,
            "draft_accept_rate": accept_rate,
        }

    # --- internal ---

    def _get_head_sniper(self) -> HeadSniper:
        if self._head_sniper is None:
            self._head_sniper = HeadSniper(self.weights.lm_head_w, self.weights.lm_head_b)
        return self._head_sniper

    def _snapshot_weight_ptrs(self) -> dict[int, int]:
        ptrs: dict[int, int] = {
            0: int(self.weights.embed_w.data_ptr()),
            1: int(self.weights.final_norm_w.data_ptr()),
            2: int(self.weights.lm_head_w.data_ptr()),
        }
        idx = 10
        for lv in self.weights.layers:
            for t in (
                lv.in_norm_w,
                lv.post_norm_w,
                lv.q_w,
                lv.k_w,
                lv.v_w,
                lv.o_w,
                lv.sinks,
                lv.router_w,
                lv.w_gate,
                lv.w_up,
                lv.w_down,
            ):
                ptrs[idx] = int(t.data_ptr())
                idx += 1
        return ptrs

    def _precompute_rope(self, max_seq_len: int) -> tuple[torch.Tensor, torch.Tensor]:
        pos_ids = torch.arange(max_seq_len, device=self.device, dtype=torch.long).unsqueeze(0)
        dummy = torch.zeros((1, max_seq_len, self.hidden_size), device=self.device, dtype=self.dtype)
        with torch.inference_mode():
            cos, sin = self.backbone.rotary_emb(dummy, pos_ids)
        return cos[0].float().contiguous(), sin[0].float().contiguous()

    def _prefill_single(self, batch_slot: int, prompt_ids: list[int]) -> None:
        """Prefill one prompt into ``cache`` slot ``batch_slot`` using fused sink FlashAttention + live MoE."""
        if self.weights.embed_w.untyped_storage().size() == 0:
            raise RuntimeError(
                "GptOssInEngineGenerator cannot prefill with FSDP2-resharded 0-byte embed_w; "
                "unshard weights or disable trainer-side co-inference under FSDP2."
            )
        seq_len = len(prompt_ids)
        ids = torch.tensor([prompt_ids], device=self.device, dtype=torch.long)  # [1, T]
        h = F.embedding(ids, self.weights.embed_w)  # [1, T, D]
        cos = self.cos_table[:seq_len].unsqueeze(0).unsqueeze(1)  # [1, 1, T, Dh/2 or Dh]
        sin = self.sin_table[:seq_len].unsqueeze(0).unsqueeze(1)

        for li, lv in enumerate(self.weights.layers):
            normed = fused_rmsnorm(h, lv.in_norm_w, lv.in_norm_eps)
            q = F.linear(normed, lv.q_w, lv.q_b).view(1, seq_len, self.h_q, self.head_dim).transpose(1, 2)
            k = F.linear(normed, lv.k_w, lv.k_b).view(1, seq_len, self.h_kv, self.head_dim).transpose(1, 2)
            v = F.linear(normed, lv.v_w, lv.v_b).view(1, seq_len, self.h_kv, self.head_dim).transpose(1, 2)
            q = _apply_gptoss_rope(q, cos, sin)
            k = _apply_gptoss_rope(k, cos, sin)

            # Write prefill K/V into static cache row
            cap = self.cache.k_cache[li].shape[2]
            ring_cap = self.cache.layer_ring_caps[li]
            if ring_cap > 0 and seq_len > cap:
                tail_pos = torch.arange(seq_len - cap, seq_len, device=self.device, dtype=torch.long) % cap
                idx = tail_pos.view(1, 1, cap, 1).expand(1, self.h_kv, cap, self.head_dim)
                self.cache.k_cache[li][batch_slot : batch_slot + 1].scatter_(2, idx, k[:, :, -cap:, :].to(self.dtype))
                self.cache.v_cache[li][batch_slot : batch_slot + 1].scatter_(2, idx, v[:, :, -cap:, :].to(self.dtype))
            elif ring_cap > 0:
                pos = torch.arange(seq_len, device=self.device, dtype=torch.long) % cap
                idx = pos.view(1, 1, seq_len, 1).expand(1, self.h_kv, seq_len, self.head_dim)
                self.cache.k_cache[li][batch_slot : batch_slot + 1].scatter_(2, idx, k.to(self.dtype))
                self.cache.v_cache[li][batch_slot : batch_slot + 1].scatter_(2, idx, v.to(self.dtype))
            else:
                self.cache.k_cache[li][batch_slot, :, :seq_len, :].copy_(k[0].to(self.dtype))
                self.cache.v_cache[li][batch_slot, :, :seq_len, :].copy_(v[0].to(self.dtype))

            win = self.cache.layer_windows[li]
            attn_out = gptoss_sink_flash_attention(q, k, v, lv.sinks, None, lv.scaling, win or None)  # [1, T, H_q, Dh]
            o_out = F.linear(attn_out.reshape(1, seq_len, self.h_q * self.head_dim), lv.o_w, lv.o_b)
            norm_mlp, h = fused_add_rmsnorm(h, o_out, lv.post_norm_w, lv.post_norm_eps, inplace_residual=True)

            norm_mlp_2d = norm_mlp.view(seq_len, self.hidden_size)
            router_logits = F.linear(
                norm_mlp_2d,
                lv.router_w,
                lv.router_b if lv.router_b is None else lv.router_b.to(norm_mlp_2d.dtype),
            )
            topk_vals, topk_ids = torch.topk(router_logits, k=self.top_k, dim=-1)
            topk_wts = F.softmax(topk_vals.float(), dim=-1)
            mlp_out = moe_grouped_forward(
                norm_mlp_2d,
                topk_ids,
                topk_wts,
                lv.w_gate,
                lv.w_up,
                lv.w_down,
                lv.b_gate,
                lv.b_up,
                lv.b_down,
                self.num_experts,
                lv.alpha,
                lv.limit,
                ep_group=self.weights.ep_group if self.weights.ep_size > 1 else None,
                local_expert_start=self.weights.local_expert_start,
                replicated_input=self.weights.ep_size > 1,
            ).view(1, seq_len, self.hidden_size)
            h = h + mlp_out

        self.cache.seqlens[batch_slot] = seq_len

    def _forward_step_hidden(
        self,
        input_ids: torch.Tensor,  # [B, Q]
        seqlens_in: torch.Tensor,  # [B] int32
        top_k: int,
        q_offsets: torch.Tensor,  # [Q] int64
        q_rot_buf: torch.Tensor,  # [B, H_q, Q, Dh]
        act_buf: torch.Tensor,  # [B*Q*top_k, I]
        slots_buf: torch.Tensor,  # [B*Q, top_k, D]
    ) -> torch.Tensor:
        """Graph-capturable forward body over all 24 layers + final norm returning ``[B, Q, D]``."""
        del q_offsets
        bsz, q_len = input_ids.shape
        m_tok = bsz * q_len

        h = F.embedding(input_ids, self.weights.embed_w).view(m_tok, self.hidden_size)  # [M, D]
        normed = fused_rmsnorm(h, self.weights.layers[0].in_norm_w, self.weights.layers[0].in_norm_eps)

        for li, lv in enumerate(self.weights.layers):
            q_raw = F.linear(normed, lv.q_w, lv.q_b).view(bsz, q_len, self.h_q, self.head_dim)
            k_raw = F.linear(normed, lv.k_w, lv.k_b).view(bsz, q_len, self.h_kv, self.head_dim)
            v_raw = F.linear(normed, lv.v_w, lv.v_b).view(bsz, q_len, self.h_kv, self.head_dim)

            ring_cap = self.cache.layer_ring_caps[li]
            q, k_buf, v_buf, total_lens = fused_rope_and_write_kv(
                q_raw,
                k_raw,
                v_raw,
                self.cos_table,
                self.sin_table,
                seqlens_in,
                self.cache.k_cache[li],
                self.cache.v_cache[li],
                ring_cap=ring_cap,
                q_out_buf=q_rot_buf,
            )
            attn_out = gptoss_sink_kv_decode_attn(
                q,
                k_buf,
                v_buf,
                lv.sinks,
                total_lens,
                lv.scaling,
                sliding_window=self.cache.layer_windows[li],
                ring_cap=ring_cap,
            )  # [B, Q, H_q, Dh]
            o_out = F.linear(attn_out.reshape(m_tok, self.h_q * self.head_dim), lv.o_w, lv.o_b)
            norm_mlp, h = fused_add_rmsnorm(h, o_out, lv.post_norm_w, lv.post_norm_eps, inplace_residual=True)

            # Router + Expert-Deduplicated Tensor-Core MoE + fused clamped-GLU
            router_logits = F.linear(
                norm_mlp,
                lv.router_w,
                lv.router_b if lv.router_b is None else lv.router_b.to(norm_mlp.dtype),
            )
            topk_vals, topk_ids = torch.topk(router_logits, k=top_k, dim=-1)
            topk_weights = (
                torch.ones((m_tok, 1), device=self.device, dtype=torch.float32)
                if top_k == 1
                else F.softmax(topk_vals.float(), dim=-1)
            )
            if self.weights.ep_size > 1:
                in_local = (topk_ids >= self.weights.local_expert_start) & (topk_ids < self.weights.local_expert_end)
                local_ids = (topk_ids - self.weights.local_expert_start).clamp(0, self.weights.local_num_experts - 1)
                local_wts = torch.where(in_local, topk_weights, torch.zeros_like(topk_weights))
            else:
                local_ids = topk_ids
                local_wts = topk_weights

            slots_out = gptoss_indirect_moe_slots(
                norm_mlp,
                local_ids,
                lv.w_gate,
                lv.w_up,
                lv.w_down,
                lv.b_gate,
                lv.b_up,
                lv.b_down,
                alpha=lv.alpha,
                limit=lv.limit,
                act_buf=act_buf,
                out_slots_buf=slots_buf,
            )  # [M, top_k, D]

            next_norm_w = (
                self.weights.layers[li + 1].in_norm_w if (li + 1 < self.num_layers) else self.weights.final_norm_w
            )
            next_norm_eps = (
                self.weights.layers[li + 1].in_norm_eps if (li + 1 < self.num_layers) else self.final_norm_eps
            )
            if self.weights.ep_size > 1:
                mlp_out = (slots_out.float() * local_wts.unsqueeze(-1)).sum(dim=1).to(h.dtype)
                dist.all_reduce(mlp_out, group=self.weights.ep_group)
                normed, h = fused_add_rmsnorm(h, mlp_out, next_norm_w, next_norm_eps, inplace_residual=True)
            else:
                normed, h = fused_moe_combine_add_rmsnorm(
                    h, slots_out, local_wts, next_norm_w, next_norm_eps, inplace_residual=True
                )

        return normed.view(bsz, q_len, self.hidden_size)

    def _forward_step_body(
        self,
        input_ids: torch.Tensor,  # [B, Q]
        seqlens_in: torch.Tensor,  # [B] int32
        top_k: int,
        q_offsets: torch.Tensor,  # [Q] int64
        q_rot_buf: torch.Tensor,  # [B, H_q, Q, Dh]
        act_buf: torch.Tensor,  # [B*Q*top_k, I]
        slots_buf: torch.Tensor,  # [B*Q, top_k, D]
    ) -> torch.Tensor:
        """Graph-capturable forward body over all 24 layers + final norm + lm_head (0 host syncs)."""
        bsz, q_len = input_ids.shape
        normed = self._forward_step_hidden(
            input_ids, seqlens_in, top_k, q_offsets, q_rot_buf, act_buf, slots_buf
        ).reshape(bsz * q_len, self.hidden_size)
        logits = F.linear(normed, self.weights.lm_head_w, self.weights.lm_head_b)
        return logits.view(bsz, q_len, self.vocab_size)

    def _step_hidden(self, input_ids: torch.Tensor, seqlens_in: torch.Tensor, *, top_k: int) -> torch.Tensor:
        bsz, q_len = input_ids.shape
        inter_dim = self.weights.layers[0].w_gate.shape[2]
        m_tok = bsz * q_len
        q_offsets = torch.arange(q_len, device=self.device, dtype=torch.long)
        q_rot_buf = torch.empty((bsz, self.h_q, q_len, self.head_dim), device=self.device, dtype=self.dtype)
        act_buf = torch.empty((m_tok * top_k, inter_dim), device=self.device, dtype=self.dtype)
        slots_buf = torch.empty((m_tok, top_k, self.hidden_size), device=self.device, dtype=self.dtype)
        return self._forward_step_hidden(input_ids, seqlens_in, top_k, q_offsets, q_rot_buf, act_buf, slots_buf)

    def _get_or_capture_graph(self, bsz: int, q_len: int, top_k: int) -> _CapturedStepGraph:
        key = (bsz, q_len, top_k)
        if key in self._graphs:
            return self._graphs[key]

        inter_dim = self.weights.layers[0].w_gate.shape[2]
        m_tok = bsz * q_len
        static_ids = torch.zeros((bsz, q_len), device=self.device, dtype=torch.long)
        static_lens = torch.ones((bsz,), device=self.device, dtype=torch.int32)
        q_offsets = torch.arange(q_len, device=self.device, dtype=torch.long)
        q_rot_buf = torch.empty((bsz, self.h_q, q_len, self.head_dim), device=self.device, dtype=self.dtype)
        act_buf = torch.empty((m_tok * top_k, inter_dim), device=self.device, dtype=self.dtype)
        slots_buf = torch.empty((m_tok, top_k, self.hidden_size), device=self.device, dtype=self.dtype)

        # Save live KV state around warmup + capture so active prefilled rows are not corrupted
        saved_k = [k[:bsz].clone() for k in self.cache.k_cache]
        saved_v = [v[:bsz].clone() for v in self.cache.v_cache]

        capture_stream = torch.cuda.Stream(device=self.device)
        capture_stream.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(capture_stream):
            for _ in range(2):
                _ = self._forward_step_body(static_ids, static_lens, top_k, q_offsets, q_rot_buf, act_buf, slots_buf)
        torch.cuda.current_stream(self.device).wait_stream(capture_stream)
        torch.cuda.synchronize(self.device)

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=capture_stream):
            static_logits = self._forward_step_body(
                static_ids, static_lens, top_k, q_offsets, q_rot_buf, act_buf, slots_buf
            )

        # Restore live KV cache rows
        for li in range(self.num_layers):
            self.cache.k_cache[li][:bsz].copy_(saved_k[li])
            self.cache.v_cache[li][:bsz].copy_(saved_v[li])
        del saved_k, saved_v

        self._captured_ptrs = self._snapshot_weight_ptrs()
        entry = _CapturedStepGraph(
            graph=graph,
            input_ids=static_ids,
            seqlens_in=static_lens,
            logits_out=static_logits,
            q_offsets=q_offsets,
            q_rot_buf=q_rot_buf,
            act_buf=act_buf,
            slots_buf=slots_buf,
            bsz=bsz,
            q_len=q_len,
            top_k=top_k,
        )
        self._graphs[key] = entry
        return entry

    def _step_tokens(self, input_ids: torch.Tensor, seqlens_in: torch.Tensor, *, top_k: int) -> torch.Tensor:
        bsz, q_len = input_ids.shape
        if self.use_cuda_graphs:
            entry = self._get_or_capture_graph(bsz, q_len, top_k)
            entry.input_ids.copy_(input_ids)
            entry.seqlens_in.copy_(seqlens_in)
            entry.graph.replay()
            return entry.logits_out

        inter_dim = self.weights.layers[0].w_gate.shape[2]
        m_tok = bsz * q_len
        q_offsets = torch.arange(q_len, device=self.device, dtype=torch.long)
        q_rot_buf = torch.empty((bsz, self.h_q, q_len, self.head_dim), device=self.device, dtype=self.dtype)
        act_buf = torch.empty((m_tok * top_k, inter_dim), device=self.device, dtype=self.dtype)
        slots_buf = torch.empty((m_tok, top_k, self.hidden_size), device=self.device, dtype=self.dtype)
        return self._forward_step_body(input_ids, seqlens_in, top_k, q_offsets, q_rot_buf, act_buf, slots_buf)


def _apply_gptoss_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Apply GptOss split-halves RoPE in FP32 matching ``GptOssAttention``."""
    half = x.shape[-1] // 2
    xf = x.float()
    if cos.shape[-1] == half:
        x1, x2 = xf[..., :half], xf[..., half:]
        o1 = x1 * cos - x2 * sin
        o2 = x2 * cos + x1 * sin
        return torch.cat((o1, o2), dim=-1).to(x.dtype)
    x1, x2 = xf[..., :half], xf[..., half:]
    rot = torch.cat((-x2, x1), dim=-1)
    return ((xf * cos) + (rot * sin)).to(x.dtype)


def _normalize_stop_ids(eos_token_ids: int | list[int] | set[int] | None, config: Any) -> set[int]:
    raw = eos_token_ids if eos_token_ids is not None else getattr(config, "eos_token_id", None)
    if raw is None:
        return set()
    if isinstance(raw, int):
        return {raw}
    return {int(x) for x in raw}


def _apply_repetition_penalty_(logits: torch.Tensor, history_seqs: list[list[int]], penalty: float) -> None:
    if penalty == 1.0:
        return
    for b, seq in enumerate(history_seqs):
        if not seq:
            continue
        uniq = torch.tensor(sorted(set(seq)), device=logits.device, dtype=torch.long)
        scores = logits[b, uniq]
        logits[b, uniq] = torch.where(scores < 0.0, scores * penalty, scores / penalty)


def _filter_logits_for_sampling(
    logits: torch.Tensor,  # [..., V] fp32
    *,
    temperature: float,
    top_p: float,
    top_k: int,
    min_p: float,
) -> torch.Tensor:
    scaled = logits / max(float(temperature), 1e-6) if temperature > 1e-6 else logits
    if top_k is not None and top_k > 0 and top_k < scaled.shape[-1]:
        kth = torch.topk(scaled, top_k, dim=-1).values[..., -1:]
        scaled = scaled.masked_fill(scaled < kth, float("-inf"))
    if min_p is not None and min_p > 0.0:
        probs_raw = F.softmax(scaled, dim=-1)
        max_p = probs_raw.amax(dim=-1, keepdim=True)
        scaled = scaled.masked_fill(probs_raw < (float(min_p) * max_p), float("-inf"))
    if top_p is not None and 0.0 < top_p < 1.0:
        sorted_logits, sorted_idx = torch.sort(scaled, descending=True, dim=-1)
        cum_probs = F.softmax(sorted_logits, dim=-1).cumsum(dim=-1)
        remove = cum_probs > float(top_p)
        remove[..., 1:] = remove[..., :-1].clone()
        remove[..., 0] = False
        sorted_logits = sorted_logits.masked_fill(remove, float("-inf"))
        scaled = torch.empty_like(scaled).scatter_(-1, sorted_idx, sorted_logits)
    return scaled


def _processed_probs(
    logits: torch.Tensor,
    *,
    temperature: float,
    top_p: float,
    top_k: int,
    min_p: float,
) -> torch.Tensor:
    filtered = _filter_logits_for_sampling(logits, temperature=temperature, top_p=top_p, top_k=top_k, min_p=min_p)
    return F.softmax(filtered, dim=-1)


def _processed_probs_and_logprobs(
    logits: torch.Tensor,
    *,
    temperature: float,
    top_p: float,
    top_k: int,
    min_p: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    filtered = _filter_logits_for_sampling(logits, temperature=temperature, top_p=top_p, top_k=top_k, min_p=min_p)
    log_probs = F.log_softmax(filtered, dim=-1)
    return log_probs.exp(), log_probs


def _sample_with_logprobs(
    logits: torch.Tensor,  # [B, V] fp32
    *,
    temperature: float,
    top_p: float,
    top_k: int,
    min_p: float,
    rng: torch.Generator,
) -> tuple[torch.Tensor, torch.Tensor]:
    probs, log_probs = _processed_probs_and_logprobs(
        logits, temperature=temperature, top_p=top_p, top_k=top_k, min_p=min_p
    )
    if temperature <= 1e-6:
        next_ids = logits.argmax(dim=-1)
    else:
        next_ids = torch.multinomial(probs, num_samples=1, generator=rng).squeeze(-1)
    picked_lps = log_probs.gather(-1, next_ids.unsqueeze(-1)).squeeze(-1)
    return next_ids, picked_lps
