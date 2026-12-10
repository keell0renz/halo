"""Distributed EP in-engine Muse Spark rollout generator (0-byte weight sync, hybrid SWA/global KV cache, and
lossless per-row left-compacted GPU prompt-lookup speculative verification).
Portions adapted from paradigmxyz/muse-spark-open-kernel-challenge PR #1 (@pjmullin3, Apache-2.0)."""

from __future__ import annotations

import logging
import os
from typing import Any

import torch
import torch.distributed as dist
import torch.nn as nn
from transformers.cache_utils import DynamicCache

from halo.distributed.expert_parallel.deepep.capacity import bump_forward_generation
from halo.env import muse_spec_lookup_enabled, spec_lookup_max_k
from halo.kernels.fused.prompt_lookup import prompt_lookup_draft_batch, warm_prompt_lookup
from halo.models.introspection.config_access import text_config
from halo.models.introspection.unwrapping import base_transformers_model
from halo.trainers.grpo.in_engine.universal_generator import (
    AdaptiveDraftController,
    append_emitted_to_history,
    commit_single_step_tokens,
    compact_dynamic_cache_per_row,
    enable_cache_past_recording,
    resolve_pad_token_id,
    resolve_stop_ids,
    sample_batch_tokens,
    supports_forward_kwarg,
    verify_speculative_batch,
)

logger = logging.getLogger(__name__)


class MuseSparkGenerator:
    """Lockstep distributed EP in-engine rollout generator with hybrid SWA/global KV cache and lossless per-row
    prompt-lookup speculative verification."""

    def __init__(
        self,
        model: nn.Module,
        *,
        pad_token_id: int | None = None,
        ep_group: Any = None,
        num_draft_tokens: int | None = None,
    ) -> None:
        self.model = model
        self.base_model = base_transformers_model(model)
        self.config = getattr(self.base_model, "config", getattr(model, "config", None))
        self.text_cfg = text_config(self.config)
        self.device = next(model.parameters()).device
        self._pad_token_id = resolve_pad_token_id(pad_token_id, self.text_cfg or self.config)
        self._ep_group = ep_group
        self._max_draft_tokens = spec_lookup_max_k() if num_draft_tokens is None else max(0, int(num_draft_tokens))
        self._supports_logits_to_keep = supports_forward_kwarg(self.base_model.forward, "logits_to_keep")
        self._supports_position_ids = supports_forward_kwarg(self.base_model.forward, "position_ids")
        self._last_spec_stats: dict[str, int] = {"verify_calls": 0, "draft_accepted": 0, "tokens_emitted": 0}
        if self.device.type == "cuda":
            warm_prompt_lookup(self.device, num_draft=max(self._max_draft_tokens, 16))

    @property
    def last_spec_stats(self) -> dict[str, int]:
        return dict(self._last_spec_stats)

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
        use_spec_lookup: bool | None = None,
    ) -> dict[str, Any]:
        """Generate ``len(prompt_ids_list)`` completions in lockstep across the EP group with exact logprobs."""
        bsz = len(prompt_ids_list)
        if bsz == 0 or max_new_tokens <= 0:
            return {"completion_ids": [[] for _ in range(bsz)], "logprobs": [[] for _ in range(bsz)]}

        stop_set = resolve_stop_ids(eos_token_ids, self.text_cfg or self.config)
        gen_seed = self._agree_seed(seed)
        rng = torch.Generator(device=self.device).manual_seed(gen_seed)

        spec_on = (
            muse_spec_lookup_enabled() if use_spec_lookup is None else bool(use_spec_lookup)
        ) and self._max_draft_tokens > 0

        prompt_lens = [len(p) for p in prompt_ids_list]
        max_p = max(prompt_lens)
        input_ids = torch.full((bsz, max_p), self._pad_token_id, device=self.device, dtype=torch.long)
        attn_mask = torch.zeros((bsz, max_p), device=self.device, dtype=torch.long)
        max_hist = max_p + max_new_tokens + self._max_draft_tokens + 4
        max_mask = max_p + 2 * max_new_tokens + self._max_draft_tokens + 16
        history_buf = torch.zeros((bsz, max_hist), device=self.device, dtype=torch.long)
        seq_lens = torch.zeros((bsz,), device=self.device, dtype=torch.long)
        seq_lens_cpu: list[int] = [0] * bsz
        full_attn_mask = torch.ones((bsz, max_mask), device=self.device, dtype=torch.long)
        full_attn_mask[:, :max_p] = 0
        valid_lens: list[int] = list(prompt_lens)
        cur_mask_len = max_p

        for b, p_ids in enumerate(prompt_ids_list):
            p_len = len(p_ids)
            if p_len > 0:
                p_t = torch.tensor(p_ids, device=self.device, dtype=torch.long)
                input_ids[b, max_p - p_len :] = p_t
                attn_mask[b, max_p - p_len :] = 1
                full_attn_mask[b, max_p - p_len : max_p] = 1
                history_buf[b, :p_len] = p_t
                seq_lens[b] = p_len
                seq_lens_cpu[b] = p_len

        comp_tokens: list[list[int]] = [[] for _ in range(bsz)]
        comp_logps: list[list[float]] = [[] for _ in range(bsz)]
        history_seqs: list[list[int]] = [list(p) for p in prompt_ids_list]
        finished = [False] * bsz
        spec_verify_calls = 0
        spec_draft_accepted = 0
        tokens_emitted = 0
        draft_ctrl = AdaptiveDraftController(self._max_draft_tokens)

        was_training = self.model.training
        prev_use_cache = getattr(self.text_cfg or self.config, "use_cache", None)
        self.model.eval()
        if self.text_cfg is not None and hasattr(self.text_cfg, "use_cache"):
            self.text_cfg.use_cache = True
        elif self.config is not None and hasattr(self.config, "use_cache"):
            self.config.use_cache = True

        try:
            cache = DynamicCache(config=self.text_cfg or self.config)
            if spec_on:
                enable_cache_past_recording(cache)

            prefill_kwargs: dict[str, Any] = {
                "input_ids": input_ids,
                "attention_mask": attn_mask,
                "past_key_values": cache,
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
            cache = getattr(out, "past_key_values", getattr(out, "cache", cache))
            del out
            if spec_on:
                enable_cache_past_recording(cache)
                cache.crop(0)

            cur_pos = attn_mask.sum(dim=-1, keepdim=True)  # [B, 1]

            # Sample first token from prefill logits and sync across EP group for bit-exact lockstep.
            cur_tok, cur_lp = self._sample_and_sync(
                logits,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                min_p=min_p,
                repetition_penalty=repetition_penalty,
                history_seqs=history_seqs,
                rng=rng,
            )
            all_done, step_emitted = commit_single_step_tokens(
                cur_tok,
                cur_lp,
                comp_tokens,
                comp_logps,
                history_seqs,
                history_buf,
                seq_lens,
                seq_lens_cpu,
                finished,
                stop_set,
                max_new_tokens,
            )
            tokens_emitted += step_emitted

            while not all_done:
                max_rem = max((max_new_tokens - len(comp_tokens[b]) for b in range(bsz) if not finished[b]), default=0)
                if max_rem <= 0:
                    break
                k_try = draft_ctrl.next_k(max_rem) if spec_on else 0
                draft_toks: torch.Tensor | None = None
                fired_cpu: list[bool] = [False] * bsz
                if k_try > 0:
                    cand_draft, fired = prompt_lookup_draft_batch(history_buf, seq_lens, num_draft=k_try)
                    active_mask = torch.tensor([not f for f in finished], device=self.device, dtype=torch.bool)
                    active_fired = fired & active_mask
                    # Trigger speculative verify whenever ANY active sequence matches (critical for B=32!).
                    can_spec = bool(active_fired.any().item())
                    if self._is_ep_distributed():
                        src_rank = self._ep_src_rank()
                        flag_t = torch.tensor([int(can_spec)], device=self.device, dtype=torch.int32)
                        dist.broadcast(flag_t, src=src_rank, group=self._ep_group)
                        can_spec = bool(flag_t.item())
                        if can_spec:
                            fired_i32 = active_fired.to(torch.int32)
                            dist.broadcast(fired_i32, src=src_rank, group=self._ep_group)
                            active_fired = fired_i32.bool()
                            dist.broadcast(cand_draft, src=src_rank, group=self._ep_group)
                    if can_spec:
                        fired_cpu = active_fired.tolist()
                        draft_toks = cand_draft.clone()
                        if not bool(active_fired.all().item()):
                            draft_toks[~active_fired] = self._pad_token_id

                if draft_toks is not None:
                    # Verify [cur_tok, d_0, ..., d_{k_len-1}] in ONE distributed EP forward pass.
                    k_len = int(draft_toks.shape[1])
                    q_len = 1 + k_len
                    verify_ids = torch.cat([cur_tok.unsqueeze(1), draft_toks], dim=1)  # [B, 1 + k_len]
                    if cur_mask_len + q_len > full_attn_mask.shape[1]:
                        extra = max(q_len + 64, full_attn_mask.shape[1])
                        full_attn_mask = torch.cat(
                            [full_attn_mask, torch.ones((bsz, extra), device=self.device, dtype=torch.long)], dim=1
                        )
                    full_attn_mask[:, cur_mask_len : cur_mask_len + q_len] = 1
                    verify_kwargs: dict[str, Any] = {
                        "input_ids": verify_ids,
                        "attention_mask": full_attn_mask[:, : cur_mask_len + q_len],
                        "past_key_values": cache,
                        "use_cache": True,
                    }
                    if self._supports_position_ids:
                        offsets = torch.arange(q_len, device=self.device, dtype=torch.long).unsqueeze(0)
                        verify_kwargs["position_ids"] = cur_pos + offsets
                    if self._supports_logits_to_keep:
                        verify_kwargs["logits_to_keep"] = q_len

                    bump_forward_generation()
                    out = self.model(**verify_kwargs)
                    v_logits = out.logits[:, -q_len:, :]  # [B, 1 + k_len, V]
                    cache = getattr(out, "past_key_values", getattr(out, "cache", cache))
                    del out
                    spec_verify_calls += 1

                    res = self._verify_and_sync(
                        v_logits=v_logits,
                        draft_toks=draft_toks,
                        fired_cpu=fired_cpu,
                        finished=finished,
                        comp_tokens=comp_tokens,
                        comp_logps=comp_logps,
                        history_seqs=history_seqs,
                        history_buf=history_buf,
                        seq_lens=seq_lens,
                        seq_lens_cpu=seq_lens_cpu,
                        stop_set=stop_set,
                        max_new_tokens=max_new_tokens,
                        temperature=temperature,
                        top_p=top_p,
                        top_k=top_k,
                        min_p=min_p,
                        repetition_penalty=repetition_penalty,
                        rng=rng,
                    )
                    spec_draft_accepted += sum(res["draft_acc"])
                    tokens_emitted += res["emitted_total"]
                    draft_ctrl.observe(k_len, max(res["draft_acc"], default=0))

                    valid_lens, cur_mask_len = compact_dynamic_cache_per_row(
                        cache,
                        prev_valid=valid_lens,
                        kept_kv=res["kept_kv"],
                        q_len=q_len,
                        old_cache_len=cur_mask_len,
                        full_attn_mask=full_attn_mask,
                    )
                    cur_pos = torch.tensor(valid_lens, device=self.device, dtype=torch.long).unsqueeze(1)
                    cur_tok = torch.tensor(res["next_tok"], device=self.device, dtype=torch.long)
                    all_done = all(finished)
                else:
                    # Standard 1-token autoregressive decode step (zero tensor realloc for attention_mask).
                    next_ids = cur_tok.unsqueeze(1)  # [B, 1]
                    if cur_mask_len + 1 > full_attn_mask.shape[1]:
                        extra = max(64, full_attn_mask.shape[1])
                        full_attn_mask = torch.cat(
                            [full_attn_mask, torch.ones((bsz, extra), device=self.device, dtype=torch.long)], dim=1
                        )
                    full_attn_mask[:, cur_mask_len] = 1
                    cur_mask_len += 1
                    step_kwargs: dict[str, Any] = {
                        "input_ids": next_ids,
                        "attention_mask": full_attn_mask[:, :cur_mask_len],
                        "past_key_values": cache,
                        "use_cache": True,
                    }
                    if self._supports_position_ids:
                        step_kwargs["position_ids"] = cur_pos
                    if self._supports_logits_to_keep:
                        step_kwargs["logits_to_keep"] = 1

                    bump_forward_generation()
                    out = self.model(**step_kwargs)
                    logits = out.logits[:, -1, :]  # [B, V]
                    cache = getattr(out, "past_key_values", getattr(out, "cache", cache))
                    del out
                    if spec_on:
                        cache.crop(0)
                    for b in range(bsz):
                        if not finished[b]:
                            valid_lens[b] += 1
                    cur_pos = cur_pos + 1

                    cur_tok, cur_lp = self._sample_and_sync(
                        logits,
                        temperature=temperature,
                        top_p=top_p,
                        top_k=top_k,
                        min_p=min_p,
                        repetition_penalty=repetition_penalty,
                        history_seqs=history_seqs,
                        rng=rng,
                    )
                    all_done, step_emitted = commit_single_step_tokens(
                        cur_tok,
                        cur_lp,
                        comp_tokens,
                        comp_logps,
                        history_seqs,
                        history_buf,
                        seq_lens,
                        seq_lens_cpu,
                        finished,
                        stop_set,
                        max_new_tokens,
                    )
                    tokens_emitted += step_emitted
        finally:
            if prev_use_cache is not None:
                if self.text_cfg is not None and hasattr(self.text_cfg, "use_cache"):
                    self.text_cfg.use_cache = prev_use_cache
                elif self.config is not None and hasattr(self.config, "use_cache"):
                    self.config.use_cache = prev_use_cache
            if was_training:
                self.model.train()

        self._last_spec_stats = {
            "verify_calls": spec_verify_calls,
            "draft_accepted": spec_draft_accepted,
            "tokens_emitted": tokens_emitted,
        }
        return {"completion_ids": comp_tokens, "logprobs": comp_logps}

    # --- internal ---

    def _is_ep_distributed(self) -> bool:
        if not (dist.is_available() and dist.is_initialized()):
            return False
        if self._ep_group is not None:
            return dist.get_world_size(self._ep_group) > 1
        return dist.get_world_size() > 1

    def _ep_src_rank(self) -> int:
        if self._ep_group is None:
            return 0
        return dist.get_global_rank(self._ep_group, 0)

    def _agree_seed(self, seed: int | None) -> int:
        raw_seed = (int.from_bytes(os.urandom(8), "little") & 0x7FFFFFFF) if seed is None else int(seed)
        if not self._is_ep_distributed():
            return raw_seed
        t = torch.tensor([raw_seed], device=self.device, dtype=torch.int64)
        dist.broadcast(t, src=self._ep_src_rank(), group=self._ep_group)
        return int(t.item())

    def _sample_and_sync(
        self,
        logits: torch.Tensor,  # [B, V]
        *,
        temperature: float,
        top_p: float,
        top_k: int,
        min_p: float,
        repetition_penalty: float,
        history_seqs: list[list[int]],
        rng: torch.Generator,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        bsz = logits.shape[0]
        is_dist = self._is_ep_distributed()
        src_rank = self._ep_src_rank() if is_dist else 0
        is_leader = (not is_dist) or (dist.get_rank() == src_rank)

        if is_leader:
            toks, lps = sample_batch_tokens(
                logits=logits,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                min_p=min_p,
                repetition_penalty=repetition_penalty,
                history_seqs=history_seqs,
                rng=rng,
            )
        else:
            toks = torch.empty((bsz,), device=self.device, dtype=torch.long)
            lps = torch.empty((bsz,), device=self.device, dtype=torch.float32)

        if is_dist:
            dist.broadcast(toks, src=src_rank, group=self._ep_group)
            dist.broadcast(lps, src=src_rank, group=self._ep_group)
        return toks, lps

    def _verify_and_sync(
        self,
        *,
        v_logits: torch.Tensor,  # [B, 1 + k_len, V]
        draft_toks: torch.Tensor,  # [B, k_len]
        fired_cpu: list[bool],
        finished: list[bool],
        comp_tokens: list[list[int]],
        comp_logps: list[list[float]],
        history_seqs: list[list[int]],
        history_buf: torch.Tensor,
        seq_lens: torch.Tensor,
        seq_lens_cpu: list[int],
        stop_set: set[int],
        max_new_tokens: int,
        temperature: float,
        top_p: float,
        top_k: int,
        min_p: float,
        repetition_penalty: float,
        rng: torch.Generator,
    ) -> dict[str, Any]:
        """Run independent per-row speculative verification on the EP leader and broadcast results to all EP ranks."""
        is_dist = self._is_ep_distributed()
        if not is_dist:
            return verify_speculative_batch(
                v_logits=v_logits,
                draft_toks=draft_toks,
                fired_cpu=fired_cpu,
                finished=finished,
                comp_tokens=comp_tokens,
                comp_logps=comp_logps,
                history_seqs=history_seqs,
                history_buf=history_buf,
                seq_lens=seq_lens,
                seq_lens_cpu=seq_lens_cpu,
                stop_set=stop_set,
                max_new_tokens=max_new_tokens,
                pad_token_id=self._pad_token_id,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                min_p=min_p,
                repetition_penalty=repetition_penalty,
                rng=rng,
            )

        bsz = v_logits.shape[0]
        q_len = int(v_logits.shape[1])
        src_rank = self._ep_src_rank()
        is_leader = dist.get_rank() == src_rank

        emit_tok_mat = torch.zeros((bsz, q_len), device=self.device, dtype=torch.long)
        emit_lp_mat = torch.zeros((bsz, q_len), device=self.device, dtype=torch.float32)
        meta_mat = torch.zeros((bsz, 4), device=self.device, dtype=torch.long)  # [emit_cnt, draft_acc, kept_kv, next]

        if is_leader:
            res = verify_speculative_batch(
                v_logits=v_logits,
                draft_toks=draft_toks,
                fired_cpu=fired_cpu,
                finished=finished,
                comp_tokens=comp_tokens,
                comp_logps=comp_logps,
                history_seqs=history_seqs,
                history_buf=history_buf,
                seq_lens=seq_lens,
                seq_lens_cpu=seq_lens_cpu,
                stop_set=stop_set,
                max_new_tokens=max_new_tokens,
                pad_token_id=self._pad_token_id,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                min_p=min_p,
                repetition_penalty=repetition_penalty,
                rng=rng,
            )
            for b in range(bsz):
                row_t = res["emitted_per_row"][b]
                row_lp = res["lps_per_row"][b]
                cnt = len(row_t)
                if cnt > 0:
                    emit_tok_mat[b, :cnt] = torch.tensor(row_t, device=self.device, dtype=torch.long)
                    emit_lp_mat[b, :cnt] = torch.tensor(row_lp, device=self.device, dtype=torch.float32)
                meta_mat[b, 0] = cnt
                meta_mat[b, 1] = res["draft_acc"][b]
                meta_mat[b, 2] = res["kept_kv"][b]
                meta_mat[b, 3] = res["next_tok"][b]
            dist.broadcast(emit_tok_mat, src=src_rank, group=self._ep_group)
            dist.broadcast(emit_lp_mat, src=src_rank, group=self._ep_group)
            dist.broadcast(meta_mat, src=src_rank, group=self._ep_group)
            return res

        dist.broadcast(emit_tok_mat, src=src_rank, group=self._ep_group)
        dist.broadcast(emit_lp_mat, src=src_rank, group=self._ep_group)
        dist.broadcast(meta_mat, src=src_rank, group=self._ep_group)

        tok_lists = emit_tok_mat.tolist()
        lp_lists = emit_lp_mat.tolist()
        meta_lists = meta_mat.tolist()
        emitted_per_row: list[list[int]] = [[] for _ in range(bsz)]
        lps_per_row: list[list[float]] = [[] for _ in range(bsz)]
        draft_acc: list[int] = [0] * bsz
        kept_kv: list[int] = [0] * bsz
        next_tok: list[int] = [self._pad_token_id] * bsz
        emitted_total = 0

        for b in range(bsz):
            cnt, acc_b, kv_b, nxt_b = (int(x) for x in meta_lists[b])
            draft_acc[b] = acc_b
            kept_kv[b] = kv_b
            next_tok[b] = nxt_b
            if cnt > 0:
                row_t = [int(x) for x in tok_lists[b][:cnt]]
                row_lp = [float(x) for x in lp_lists[b][:cnt]]
                emitted_per_row[b] = row_t
                lps_per_row[b] = row_lp
                comp_tokens[b].extend(row_t)
                comp_logps[b].extend(row_lp)
                history_seqs[b].extend(row_t)
                emitted_total += cnt
                if (row_t[-1] in stop_set) or (len(comp_tokens[b]) >= max_new_tokens):
                    finished[b] = True

        append_emitted_to_history(history_buf, seq_lens, seq_lens_cpu, emitted_per_row)
        return {
            "emitted_per_row": emitted_per_row,
            "lps_per_row": lps_per_row,
            "draft_acc": draft_acc,
            "kept_kv": kept_kv,
            "next_tok": next_tok,
            "emitted_total": emitted_total,
        }
