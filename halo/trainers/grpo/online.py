"""Online GRPO under EP / TP / ETP (no CP or PP). Server-mode vLLM runs through ``TrlVLLMClient``; vLLM is not
installed in the training environment (ABI-incompatible extensions, older transformers than the image)."""

import contextlib
import logging
import time
import types
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import torch
import torch.distributed as dist
import trl.generation.vllm_client as _trl_vllm_client
import trl.generation.vllm_generation as _trl_vllm_generation
from accelerate.utils import gather_object, is_peft_model
from trl import GRPOTrainer

from halo.callbacks.phase_timer_callback import MICRO_STEP_END
from halo.configs.grpo import EarlyStopConfig, RLRRConfig
from halo.diagnostics.phase_timers import Phase
from halo.env import (
    co_inference_rollout_override,
    env_int,
    online_grpo_auto_chunked_logprobs,
    online_grpo_auto_fuse_pass,
    ov_grpo_inference_mode,
    ov_grpo_zero_state,
)
from halo.environments.rollout_config import VLLM_BACKEND
from halo.models.introspection.module_tree import backbone_with_layers, hidden_state_backbone
from halo.runtime.ranks import is_global_main_process
from halo.trainers.distributed_trainer import DistributedTrainerMixin
from halo.trainers.full_logits_memory import LogitsWidth
from halo.trainers.grpo.early_stop import SAMPLING_LOGP_GAP_KEY, build_early_stop_callback
from halo.trainers.grpo.grpo_rules import (
    reject_conflicting_advantage_hooks,
    reject_tool_calling_loop,
    reject_unhonored_trl_options,
    reject_unshared_rollout_func,
    require_vllm_server_mode,
)
from halo.trainers.grpo.in_engine.gptoss_generator import GptOssInEngineGenerator
from halo.trainers.grpo.in_engine.gptoss_ov_grpo import GptOssLiveWeightView, GptOssOVGRPOEngine
from halo.trainers.grpo.in_engine.universal_generator import CoInferenceLoadBalancer, UniversalInEngineGenerator
from halo.trainers.grpo.in_engine.universal_ov_grpo import (
    UniversalOVGRPOEngine,
    should_enable_universal_zero_state,
)
from halo.trainers.grpo.logprob_scoring import ChunkedGRPOLogprobsMixin, ProtectedTokenEntropyMixin
from halo.trainers.grpo.loss_forward_seam import LOSS_FORWARD_KNOB
from halo.trainers.grpo.objective.advantages import (
    degenerate_group_mask,
    group_relative_advantages,
    maxrl_zero_mean_groups,
)
from halo.trainers.grpo.objective.logratio import KL_CLAMP_FRAC_KEY, clamp_ref_logps, kl_clamp_counts
from halo.trainers.grpo.objective.loss_inputs import (
    DEGENERATE_GROUP_FRAC_KEY,
    MAXRL_ZERO_MEAN_GROUP_FRAC_KEY,
    gathered_num_items,
    narrow_loss_masks,
    record_token_mass,
)
from halo.trainers.grpo.objective.relative_rewards import rlrr_advantages_grouped
from halo.trainers.grpo.on_policy import GenerationRoundMixin, OnPolicyGRPOInitMixin
from halo.trainers.grpo.online_loss_forward import OnlineLossForwardMixin, online_loss_forward_blocker
from halo.trainers.grpo.phase_timing import PhaseTimedMixin
from halo.trainers.grpo.rollout.completions_logging import DecoupledCompletionsLogMixin
from halo.trainers.grpo.rollout.push_parity import verify_first_push_parity
from halo.trainers.grpo.rollout.trl_vllm_client import TrlVLLMClient
from halo.trainers.grpo.rollout.weight_push import sync_trainer_weights
from halo.trainers.grpo.rounds.packed_rounds import PackedRoundMixin
from halo.trainers.grpo.rounds.packed_rules import PACKED_KNOB
from halo.trainers.grpo.rounds.rank_balance import RankBalancedRoundMixin
from halo.trainers.grpo.rounds.row_order import reject_trainer_refusal
from halo.trainers.grpo.row_span_stash import RowSpanStashMixin
from halo.trainers.metrics.token_metrics import effective_loss_mask
from halo.trainers.metrics.world_metrics import world_sums

logger = logging.getLogger(__name__)


class DistributedOnlineGRPOTrainer(
    OnPolicyGRPOInitMixin,
    PackedRoundMixin,
    RankBalancedRoundMixin,
    GenerationRoundMixin,
    OnlineLossForwardMixin,
    PhaseTimedMixin,
    ProtectedTokenEntropyMixin,
    ChunkedGRPOLogprobsMixin,
    RowSpanStashMixin,
    DecoupledCompletionsLogMixin,
    DistributedTrainerMixin,
    GRPOTrainer,
):
    PP_REFUSAL = (
        "the vLLM weight sync gathers and sends the model's full named_parameters() from one "
        "rank-set in a fixed collective order, but under PP no rank holds all the layers, so the "
        "sync needs per-stage gathers assembled across stages; the rollout phase also forwards the "
        "TRAINING model outside compute_loss (old / reference per-token log-probs), which would have "
        "to run as a forward-only pass across the whole pipeline. The per-microbatch update itself "
        "is a single forward over precomputed advantages and reference log-probs, so the loss is not "
        "the blocker"
    )
    # TRL's server-mode generation is vLLM-only, so the engine the weight-sync gate reads is fixed here.
    _rollout_backend = VLLM_BACKEND
    # Whether the first weight push has been checked against the trainer's own log-probs (``verify_first_push_parity``).
    first_push_verified: bool = False
    # MaxRL advantages; off unless ``_adopt_advantage_hooks`` reads ``use_maxrl``.
    _use_maxrl: bool = False

    def __init__(self, *args, **kwargs):
        explicit_chunked = "use_chunked_grpo_logprobs" in kwargs
        self._use_chunked_grpo_logprobs = kwargs.pop("use_chunked_grpo_logprobs", False)
        self._log_phase_times = kwargs.pop("log_phase_times", False)
        self._packed_microbatch_tokens = kwargs.pop("packed_microbatch_tokens", None)
        self._rollout_weight_precision = kwargs.pop("rollout_weight_precision", "bf16")
        self._balances_rank_tokens = kwargs.pop("balance_rank_tokens", False)
        self._requests_loss_forward_weights = kwargs.pop(LOSS_FORWARD_KNOB, False)
        training_args, kwargs = self._begin_on_policy_init(args, kwargs)
        if self._packed_microbatch_tokens is not None:
            reject_trainer_refusal(type(self), self.PACKED_ROWS_REFUSAL, PACKED_KNOB)
        in_engine_no_vllm = not getattr(training_args, "use_vllm", True)
        grpo_args = training_args if in_engine_no_vllm else require_vllm_server_mode(training_args)
        reject_tool_calling_loop(args, kwargs)
        reject_unshared_rollout_func(self.parallelism_config, args, kwargs)
        self._adopt_advantage_hooks(kwargs)
        self._reject_conflicting_advantage_hooks(grpo_args)
        # Built before TRL's ctor opens the NCCL group to the rollout server, so a refused condition costs nothing.
        early_stop = build_early_stop_callback(
            kwargs.pop("early_stop", EarlyStopConfig()),
            gap_key=SAMPLING_LOGP_GAP_KEY,
            gap_logged=bool(getattr(grpo_args, "vllm_importance_sampling_correction", False)),
        )

        self._last_rewards_per_func: torch.Tensor | None = None

        if in_engine_no_vllm:
            with self._supplying_kl_reference():
                super().__init__(*args, **kwargs)
        else:
            with self._installing_trl_vllm_client(), self._supplying_kl_reference():
                super().__init__(*args, **kwargs)
        if early_stop is not None:
            self.add_callback(early_stop)

        if self._rlrr_config is not None and is_global_main_process():
            logger.info("RLRR relative-reward shaping enabled (mode=%s)", self._rlrr_config.mode)

        # The k3 tail clamp engages only when TRL's recompute gate produces old_per_token_logps.
        recompute_gate = self._misaligned_accumulation or (self.use_vllm and self.vllm_importance_sampling_correction)
        if self.beta != 0.0 and not recompute_gate and is_global_main_process():
            logger.warning(
                "beta=%s without the old-logps recompute (vllm_importance_sampling_correction off, "
                "aligned accumulation): the k3 KL tail clamp cannot engage — a single suppressed "
                "token can dominate the KL gradient. Enable the vLLM IS correction to restore it.",
                self.beta,
            )

        self.pad_token_id = self._tokenizer.pad_token_id
        if not explicit_chunked and not self._use_chunked_grpo_logprobs:
            self._maybe_auto_enable_chunked_logprobs(args, kwargs)
        self._finish_on_policy_init()
        self._configure_phase_timers()
        self._configure_row_span_stash()
        self._configure_packed_microbatches()
        self._configure_rank_balance()
        self._configure_loss_forward_weights()
        self._gptoss_weight_view: Any = None
        self._gptoss_generator: Any = None
        self._gptoss_ov_grpo: Any = None
        self._universal_generator: Any = None
        self._universal_ov_grpo: Any = None
        self._co_inf_balancer: Any = None
        self._co_inf_step_count: int = 0
        self._co_inf_pool: ThreadPoolExecutor | None = None
        self._co_inf_last_synced_step: int = -1

        if (
            not self._requests_loss_forward_weights
            and online_grpo_auto_fuse_pass()
            and torch.cuda.is_available()
            and online_loss_forward_blocker(
                runs_pass=self._is_correction,
                num_iterations=self.num_iterations,
                misaligned_accumulation=self._misaligned_accumulation,
                balance_token_mass=self._balance_token_mass,
            )
            is None
        ):
            self._adopt_loss_forward_weights(None)

    def _maybe_auto_enable_chunked_logprobs(self, ctor_args: tuple, ctor_kwargs: dict) -> None:
        if not (online_grpo_auto_chunked_logprobs() and torch.cuda.is_available()):
            return
        unwrapped = self.accelerator.unwrap_model(self.model)
        head = unwrapped.get_output_embeddings()
        if head is None or getattr(head, "weight", None) is None or head.weight.shape[0] < 65536:
            return
        try:
            reject_unhonored_trl_options(
                self.args,
                use_chunked_grpo_logprobs=True,
                needs_custom_dataloader=self._needs_custom_dataloader(),
                args=ctor_args,
                kwargs=ctor_kwargs,
            )
            self._resolve_output_embedding(unwrapped)
        except Exception:
            return
        self._use_chunked_grpo_logprobs = True

    @staticmethod
    def sums_sequence_logratio(grpo_args) -> bool:
        """Whether TRL's vLLM IS correction sums per-token log-ratios over each sequence (``sequence_*`` modes, or
        ``vespo``), the consumer the sampler-logprob preflight gates a nucleus-renormalized reference against."""
        if not grpo_args.vllm_importance_sampling_correction:
            return False
        return grpo_args.loss_type == "vespo" or grpo_args.vllm_importance_sampling_mode.startswith("sequence")

    def _adopt_advantage_hooks(self, kwargs: dict[str, Any]) -> None:
        """Pop the advantage-hook kwargs TRL's explicit signature would reject."""
        self._rlrr_config: RLRRConfig | None = kwargs.pop("rlrr_config", None)
        self._drop_degenerate_groups: bool = kwargs.pop("drop_degenerate_groups", False)
        self._scale_rewards_std_floor: float = kwargs.pop("scale_rewards_std_floor", 0.0)
        self._use_maxrl: bool = kwargs.pop("use_maxrl", False)
        self._balance_token_mass: bool = kwargs.pop("balance_token_mass", False)

    def _reject_conflicting_advantage_hooks(self, grpo_args) -> None:
        """The adopted hooks' refusals, each from this trainer's own field, so a hook left out of the call is
        accepted beside the one it conflicts with."""
        reject_conflicting_advantage_hooks(
            grpo_args,
            self._rlrr_config,
            std_floor=self._scale_rewards_std_floor,
            drop_degenerate_groups=self._drop_degenerate_groups,
            balance_token_mass=self._balance_token_mass,
            recomputes_from_gathered_rewards=self._recomputes_from_gathered_rewards,
            use_maxrl=self._use_maxrl,
        )

    @staticmethod
    @contextlib.contextmanager
    def _installing_trl_vllm_client() -> Iterator[None]:
        """Force TRL's ``is_vllm_available`` True during TRL's ctor, since vLLM is not installed here; server mode, the
        only shape TRL builds that client for, is required first."""
        originals = (
            _trl_vllm_generation.is_vllm_available,
            _trl_vllm_client.is_vllm_available,
            _trl_vllm_generation.VLLMClient,
        )
        _trl_vllm_generation.is_vllm_available = _trl_vllm_client.is_vllm_available = lambda: True
        _trl_vllm_generation.VLLMClient = TrlVLLMClient
        try:
            yield
        finally:
            (
                _trl_vllm_generation.is_vllm_available,
                _trl_vllm_client.is_vllm_available,
                _trl_vllm_generation.VLLMClient,
            ) = originals

    def _loss_logits_width(self) -> LogitsWidth | None:
        """TRL keeps one logit past the completion for the next-token shift."""
        if self.max_completion_length is None:
            return None
        return LogitsWidth(self.max_completion_length + 1, "max_completion_length")

    def _install_weight_sync(self) -> None:
        """TRL unfolds DTensors only under ``is_fsdp_enabled``, which the toolkit's ``fully_shard`` under accelerate
        MULTI_GPU never sets, so it would forward them verbatim and deadlock against the trainer-vLLM NCCL group."""
        if not self.use_vllm:
            return
        if getattr(self, "vllm_generation", None) is None:
            raise RuntimeError(
                "TRL built no vllm_generation for this trainer, so the distributed-aware weight sync "
                "cannot be installed and every rollout would be generated by an engine that never "
                "receives the trained weights. Server-mode vLLM is required (use_vllm=True, "
                "vllm_mode='server') — check vllm_server_host/vllm_server_port reach a running server."
            )

        self.vllm_generation.sync_weights = types.MethodType(type(self)._distributed_sync_weights, self)
        config = self.parallelism_config
        if is_global_main_process():
            logger.info(
                "Installed distributed-aware vLLM weight sync "
                f"(ep={config.has_ep_group}, tp={config.is_tp_mode}, "
                f"expert_tp={config.is_expert_tp_mode})"
            )

    def _distributed_sync_weights(self) -> None:
        """COLLECTIVE. The client TRL holds on ``vllm_generation`` forwards from the main process."""
        client = self.vllm_generation.vllm_client if self.accelerator.is_main_process else None
        with self.unbinned_scoring():
            with self._phase_timers.span(Phase.SYNC, "host"):
                sync_trainer_weights(self, client, precision=self._rollout_weight_precision)
            verify_first_push_parity(self, client)

    def _generate_single_turn(self, *args, **kwargs):
        """TRL slices the result by ``process_index``, so TP ranks land on different completions and deadlock at the
        first all-reduce in ``model.forward``; broadcast from the TP leader."""
        prompt_ids = args[0] if args else kwargs.get("prompt_ids")
        images = args[1] if len(args) > 1 else kwargs.get("images")
        has_images = images is not None and any(img is not None for img in images)
        co_inf_override = co_inference_rollout_override()
        gptoss_single_rank_auto = (
            co_inf_override is None and self._can_use_gptoss_in_engine() and self.accelerator.num_processes == 1
        )
        allow_in_engine = (not self.use_vllm) or (co_inf_override is True) or gptoss_single_rank_auto
        if (
            allow_in_engine
            and self.model.training
            and not has_images
            and isinstance(prompt_ids, list)
            and prompt_ids
            and isinstance(prompt_ids[0], (list, tuple))
        ):
            if self._can_use_gptoss_in_engine():
                with self._phase_timers.span(Phase.ROLLOUT, "host"):
                    if self.use_vllm:
                        result = self._co_inference_generate_single_turn(prompt_ids)
                    else:
                        result = self._in_engine_only_generate_single_turn(prompt_ids)
                return self._broadcast_object_from_tp_leader(result)
            if (not self.use_vllm or co_inf_override is True) and self._can_use_universal_in_engine():
                with self._phase_timers.span(Phase.ROLLOUT, "host"):
                    if self.use_vllm:
                        result = self._universal_co_inference_generate_single_turn(prompt_ids)
                    else:
                        result = self._universal_in_engine_only_generate_single_turn(prompt_ids)
                return self._broadcast_object_from_tp_leader(result)
        with self._phase_timers.span(Phase.ROLLOUT, "host"):
            result = super()._generate_single_turn(*args, **kwargs)
        return self._broadcast_object_from_tp_leader(result)

    def create_optimizer(self):
        """Skip AdamWBF16 state allocation when 100% Full-FT zero-state Philox SR owns parameter updates."""
        unwrapped = self.accelerator.unwrap_model(self.model)
        if ov_grpo_inference_mode() and (self._can_use_gptoss_ov_grpo() or self._can_use_universal_ov_grpo()):
            use_zero = ov_grpo_zero_state()
            if not use_zero and torch.cuda.is_available():
                use_zero = should_enable_universal_zero_state(unwrapped)
            if use_zero:
                unwrapped._halo_zero_state_fullft = True  # type: ignore[attr-defined]
                dummy = torch.nn.Parameter(
                    torch.zeros(1, device=next(unwrapped.parameters()).device), requires_grad=True
                )
                self._zero_state_dummy_param = dummy
                self.optimizer = torch.optim.SGD([dummy], lr=float(self.args.learning_rate))
                if is_global_main_process():
                    logger.info("Using stateless RMS-normalized Philox SR updates (no AdamW moment buffers).")
                return self.optimizer
        return super().create_optimizer()

    def training_step(self, model, inputs, num_items_in_batch=None):
        """Run ``GptOssOVGRPOEngine`` or ``UniversalOVGRPOEngine`` when eligible, else standard TRL step."""
        if ov_grpo_inference_mode() and self._can_use_gptoss_ov_grpo():
            with self._phase_timers.span(Phase.MICRO_STEP):
                model.train()
                if not (isinstance(inputs, dict) and "completion_ids" in inputs):
                    inputs = self._prepare_inputs(inputs)
                self._accumulate_unmasked_output_tokens(self._extract_output_token_count(inputs))
                self._accumulate_attention_flops(inputs)
                self._ensure_gptoss_engines()
                self._gptoss_ov_grpo.refresh_trainability()
                lr_zero = float(getattr(self.args, "learning_rate", 1e-6))
                with self._phase_timers.span(Phase.LOSS_FORWARD):
                    ov_out = self._gptoss_ov_grpo.run_microbatch(
                        prompt_ids=inputs["prompt_ids"],
                        prompt_mask=inputs["prompt_mask"],
                        completion_ids=inputs["completion_ids"],
                        completion_mask=inputs["completion_mask"],
                        advantages=inputs["advantages"],
                        sampling_per_token_logps=inputs.get("sampling_per_token_logps"),
                        temperature=float(self.temperature),
                        loss_type=str(getattr(self, "loss_type", "grpo")),
                        is_mode=str(getattr(self, "vllm_importance_sampling_mode", "token_truncate")),
                        is_clip_min=getattr(self, "vllm_importance_sampling_clip_min", None),
                        is_clip_max=getattr(self, "vllm_importance_sampling_clip_max", None),
                        num_items_in_batch=inputs.get("num_items_in_batch", num_items_in_batch),
                        grad_accum_steps=int(getattr(self.args, "gradient_accumulation_steps", 1)),
                        sync_grads=bool(self.accelerator.sync_gradients),
                        lr_zero_state=lr_zero,
                    )
                if self._skips_logprob_pass and self._is_correction:
                    sampling = inputs.get("sampling_per_token_logps")
                    if sampling is not None:
                        loss_mask = effective_loss_mask(inputs)
                        mode = str(getattr(self, "vllm_importance_sampling_mode", "token_truncate"))
                        seq_lvl = mode.startswith("sequence")
                        ratio_metric = ov_out["ratio_seq_2d"] if seq_lvl else ov_out["ratio_2d"]
                        self._record_loss_forward_metrics(
                            inputs,
                            ov_out["logps_2d"],
                            sampling,
                            loss_mask.bool(),
                            ratio_metric,
                            seq_lvl,
                        )
            self._phase_timers.checkpoint(MICRO_STEP_END)
            if self._skips_logprob_pass and self._step % self.args.steps_per_generation == 0:
                self._flush_loss_forward_metrics()
            return ov_out["loss"]
        if (
            ov_grpo_inference_mode()
            and self._can_use_universal_ov_grpo()
            and self.beta == 0.0
            and self.num_iterations == 1
        ):
            with self._phase_timers.span(Phase.MICRO_STEP):
                model.train()
                if not (isinstance(inputs, dict) and "completion_ids" in inputs):
                    inputs = self._prepare_inputs(inputs)
                self._accumulate_unmasked_output_tokens(self._extract_output_token_count(inputs))
                self._accumulate_attention_flops(inputs)
                self._ensure_universal_engines()
                self._universal_ov_grpo.refresh_trainability()
                lr_zero = float(getattr(self.args, "learning_rate", 1e-6))
                with self._phase_timers.span(Phase.LOSS_FORWARD):
                    ov_out = self._universal_ov_grpo.run_microbatch(
                        prompt_ids=inputs["prompt_ids"],
                        prompt_mask=inputs["prompt_mask"],
                        completion_ids=inputs["completion_ids"],
                        completion_mask=inputs["completion_mask"],
                        advantages=inputs["advantages"],
                        sampling_per_token_logps=inputs.get("sampling_per_token_logps"),
                        old_per_token_logps=inputs.get("old_per_token_logps"),
                        ref_per_token_logps=inputs.get("ref_per_token_logps"),
                        temperature=float(self.temperature),
                        beta=float(self.beta),
                        epsilon=float(getattr(self, "epsilon_low", getattr(self.args, "epsilon", 0.2))),
                        epsilon_high=getattr(self, "epsilon_high", getattr(self.args, "epsilon_high", None)),
                        loss_type=str(getattr(self, "loss_type", "grpo")),
                        is_mode=str(getattr(self, "vllm_importance_sampling_mode", "token_truncate")),
                        is_clip_min=getattr(self, "vllm_importance_sampling_clip_min", None),
                        is_clip_max=getattr(self, "vllm_importance_sampling_clip_max", None),
                        num_items_in_batch=inputs.get("num_items_in_batch", num_items_in_batch),
                        grad_accum_steps=int(getattr(self.args, "gradient_accumulation_steps", 1)),
                        sync_grads=bool(self.accelerator.sync_gradients),
                        lr_zero_state=lr_zero,
                    )
                if self._skips_logprob_pass and self._is_correction:
                    sampling = inputs.get("sampling_per_token_logps")
                    if sampling is not None:
                        loss_mask = effective_loss_mask(inputs)
                        mode = str(getattr(self, "vllm_importance_sampling_mode", "token_truncate"))
                        seq_lvl = mode.startswith("sequence")
                        ratio_metric = ov_out["ratio_seq_2d"] if seq_lvl else ov_out["ratio_2d"]
                        self._record_loss_forward_metrics(
                            inputs,
                            ov_out["logps_2d"],
                            sampling,
                            loss_mask.bool(),
                            ratio_metric,
                            seq_lvl,
                        )
            self._phase_timers.checkpoint(MICRO_STEP_END)
            if self._skips_logprob_pass and self._step % self.args.steps_per_generation == 0:
                self._flush_loss_forward_metrics()
            return ov_out["loss"]
        return super().training_step(model, inputs, num_items_in_batch)

    def _can_use_universal_in_engine(self) -> bool:
        if not torch.cuda.is_available():
            return False
        pc = self.parallelism_config
        if pc.is_tp_mode or pc.is_cp_mode or pc.is_pp_mode or pc.has_ep_group:
            return False
        unwrapped = self.accelerator.unwrap_model(self.model)
        if (getattr(self, "use_vllm", False) or self.accelerator.num_processes > 1) and any(
            hasattr(p, "to_local") or p.untyped_storage().size() == 0 for p in unwrapped.parameters()
        ):
            return False
        return hidden_state_backbone(unwrapped) is not None and unwrapped.get_output_embeddings() is not None

    def _can_use_universal_ov_grpo(self) -> bool:
        if not torch.cuda.is_available():
            return False
        pc = self.parallelism_config
        if pc.is_tp_mode or pc.is_cp_mode or pc.is_pp_mode:
            return False
        if self._packs_microbatches or self._balance_token_mass:
            return False
        unwrapped = self.accelerator.unwrap_model(self.model)
        if self.accelerator.num_processes > 1 and any(hasattr(p, "to_local") for p in unwrapped.parameters()):
            return False
        return (
            hidden_state_backbone(unwrapped) is not None
            and backbone_with_layers(unwrapped) is not None
            and unwrapped.get_output_embeddings() is not None
        )

    def _ensure_universal_engines(self) -> None:
        if self._universal_ov_grpo is not None:
            return

        unwrapped = self.accelerator.unwrap_model(self.model)
        self._universal_generator = UniversalInEngineGenerator(unwrapped, pad_token_id=self.pad_token_id)
        self._universal_ov_grpo = UniversalOVGRPOEngine(unwrapped)
        self._co_inf_balancer = CoInferenceLoadBalancer()

    def _universal_co_inference_generate_single_turn(self, local_prompt_ids: list[list[int]]):
        cur_step = int(self.state.global_step)
        if cur_step != getattr(self, "_last_loaded_step", -1):
            self.vllm_generation.sync_weights()
            self._last_loaded_step = cur_step
        self._ensure_universal_engines()
        world_size = self.accelerator.num_processes
        rank = self.accelerator.process_index
        local_n = len(local_prompt_ids)
        all_prompt_ids = gather_object(local_prompt_ids) if world_size > 1 else list(local_prompt_ids)
        all_prompt_ids = [list(p) for p in all_prompt_ids]
        total_n = len(all_prompt_ids)
        n_vllm = self._co_inf_balancer.choose_vllm_count(total_n, world_size)
        vllm_indices = list(range(0, n_vllm))
        rem_indices = list(range(n_vllm, total_n))
        rank_slices: list[list[int]] = [[] for _ in range(world_size)]
        for pos, g_idx in enumerate(rem_indices):
            rank_slices[pos % world_size].append(g_idx)
        my_indices = rank_slices[rank]
        vgen = self.vllm_generation
        temperature = float(getattr(vgen, "temperature", getattr(self, "temperature", 1.0)))
        top_p = float(getattr(vgen, "top_p", getattr(self, "top_p", 1.0)))
        raw_top_k = getattr(vgen, "top_k", getattr(self, "top_k", -1))
        vllm_top_k = -1 if raw_top_k is None else int(raw_top_k)
        local_top_k = vllm_top_k if vllm_top_k > 0 else 0
        raw_min_p = getattr(vgen, "min_p", getattr(self, "min_p", 0.0))
        min_p = 0.0 if raw_min_p is None else float(raw_min_p)
        rep_pen = float(getattr(vgen, "repetition_penalty", getattr(self, "repetition_penalty", 1.0)) or 1.0)
        max_tokens = int(getattr(vgen, "max_completion_length", getattr(self, "max_completion_length", 512)) or 512)
        gen_kwargs = dict(getattr(vgen, "generation_kwargs", getattr(self, "generation_kwargs", None)) or {})

        def _run_vllm(v_prompts: list[list[int]]) -> tuple[dict[str, Any], float]:
            t0 = time.perf_counter()
            out = self.vllm_generation.vllm_client.generate(
                prompts=v_prompts,
                n=1,
                repetition_penalty=rep_pen,
                temperature=temperature,
                top_p=top_p,
                top_k=vllm_top_k,
                min_p=min_p,
                max_tokens=max_tokens,
                logprobs=getattr(vgen, "logprobs", 0),
                structured_outputs_regex=getattr(vgen, "structured_outputs_regex", None),
                generation_kwargs=gen_kwargs,
            )
            return out, time.perf_counter() - t0

        vllm_future = None
        if rank == 0 and n_vllm > 0:
            if self._co_inf_pool is None:
                self._co_inf_pool = ThreadPoolExecutor(max_workers=1)
            vllm_future = self._co_inf_pool.submit(_run_vllm, [all_prompt_ids[i] for i in vllm_indices])

        local_results: list[tuple[int, list[int], list[float]]] = []
        t_local = 0.0
        if my_indices:
            eos_ids = getattr(self._tokenizer, "eos_token_id", None)
            trl_eos = getattr(self, "eos_token_ids", None)
            cfg_eos = getattr(self.accelerator.unwrap_model(self.model).config, "eos_token_id", None)
            gen_cfg = getattr(self, "generation_config", None)
            gcfg_eos = getattr(gen_cfg, "eos_token_id", None) if gen_cfg is not None else None
            stop_ids: set[int] = set()
            for raw_eos in (eos_ids, trl_eos, cfg_eos, gcfg_eos):
                if isinstance(raw_eos, int):
                    stop_ids.add(raw_eos)
                elif isinstance(raw_eos, (list, tuple, set)):
                    stop_ids.update(int(x) for x in raw_eos)
            torch.cuda.synchronize()
            t0_local = time.perf_counter()
            gen_out = self._universal_generator.generate(
                [all_prompt_ids[i] for i in my_indices],
                max_new_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
                top_k=local_top_k,
                min_p=min_p,
                repetition_penalty=rep_pen,
                eos_token_ids=stop_ids,
                seed=self._rollout_seed(ep_lockstep=False),
            )
            torch.cuda.synchronize()
            t_local = time.perf_counter() - t0_local
            for g_idx, c_ids, lps in zip(my_indices, gen_out["completion_ids"], gen_out["logprobs"], strict=True):
                local_results.append((g_idx, c_ids, lps))

        t_vllm = 0.0
        if vllm_future is not None:
            v_out, t_vllm = vllm_future.result()
            for g_idx, c_ids, lps in zip(vllm_indices, v_out["completion_ids"], v_out["logprobs"], strict=True):
                flat_lps = [float(tok_lp[0]) if isinstance(tok_lp, (list, tuple)) else float(tok_lp) for tok_lp in lps]
                local_results.append((g_idx, list(c_ids), flat_lps))

        self._co_inf_balancer.observe(
            n_vllm=n_vllm, t_vllm=t_vllm, n_local_max=max((len(s) for s in rank_slices), default=0), t_local=t_local
        )
        if world_size > 1:
            gathered_all: list[list[tuple[int, list[int], list[float]]]] = [None] * world_size  # type: ignore[list-item]
            dist.all_gather_object(gathered_all, local_results)
            merged = [item for sub in gathered_all for item in sub]
        else:
            merged = local_results
        by_idx = {g_idx: (c_ids, lps) for g_idx, c_ids, lps in merged}
        start = rank * local_n
        return [by_idx[g][0] for g in range(start, start + local_n)], [
            by_idx[g][1] for g in range(start, start + local_n)
        ]

    def _universal_in_engine_only_generate_single_turn(self, local_prompt_ids: list[list[int]]):
        self._ensure_universal_engines()
        cur_step = int(self.state.global_step)
        if cur_step != getattr(self, "_last_loaded_step", -1):
            with self._phase_timers.span(Phase.SYNC, "host"):
                pass
            self._last_loaded_step = cur_step
        temperature = float(getattr(self, "temperature", 1.0))
        top_p = float(getattr(self, "top_p", 1.0))
        raw_top_k = getattr(self, "top_k", -1)
        local_top_k = int(raw_top_k) if (raw_top_k is not None and int(raw_top_k) > 0) else 0
        raw_min_p = getattr(self, "min_p", 0.0)
        min_p = 0.0 if raw_min_p is None else float(raw_min_p)
        rep_pen = float(getattr(self, "repetition_penalty", 1.0) or 1.0)
        max_tokens = int(getattr(self, "max_completion_length", 512) or 512)
        eos_ids = getattr(self._tokenizer, "eos_token_id", None)
        trl_eos = getattr(self, "eos_token_ids", None)
        cfg_eos = getattr(self.accelerator.unwrap_model(self.model).config, "eos_token_id", None)
        gen_cfg = getattr(self, "generation_config", None)
        gcfg_eos = getattr(gen_cfg, "eos_token_id", None) if gen_cfg is not None else None
        stop_ids: set[int] = set()
        for raw_eos in (eos_ids, trl_eos, cfg_eos, gcfg_eos):
            if isinstance(raw_eos, int):
                stop_ids.add(raw_eos)
            elif isinstance(raw_eos, (list, tuple, set)):
                stop_ids.update(int(x) for x in raw_eos)
        gen_out = self._universal_generator.generate(
            [list(p) for p in local_prompt_ids],
            max_new_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            top_k=local_top_k,
            min_p=min_p,
            repetition_penalty=rep_pen,
            eos_token_ids=stop_ids,
            seed=self._rollout_seed(ep_lockstep=False),
        )
        return list(gen_out["completion_ids"]), list(gen_out["logprobs"])

    def _can_use_gptoss_in_engine(self) -> bool:
        if not torch.cuda.is_available():
            return False
        pc = self.parallelism_config
        if pc.is_tp_mode or pc.is_cp_mode or pc.is_pp_mode:
            return False
        unwrapped = self.accelerator.unwrap_model(self.model)
        # Under use_vllm + multi-rank FSDP2 / EP >= 2, non-expert parameters (e.g. embed_tokens) are resharded to
        # 0-sized storage between forwards; let vLLM + weight_push.py own rollouts cleanly without co-inference crash.
        has_sharded_or_empty = any(
            hasattr(p, "to_local") or p.untyped_storage().size() == 0 for p in unwrapped.parameters()
        )
        if getattr(self, "use_vllm", False) and (pc.has_ep_group or has_sharded_or_empty):
            return False
        base_model = unwrapped.get_base_model() if hasattr(unwrapped, "get_base_model") else unwrapped
        if getattr(getattr(base_model, "config", None), "model_type", None) != "gpt_oss":
            return False
        if not (hasattr(base_model, "model") and hasattr(base_model, "lm_head")):
            return False
        if is_peft_model(unwrapped):
            # Support LoRA on q/k/v/o attention projections (folded into static-data_ptr mirrors + exact LoRA VJPs).
            for name, p in unwrapped.named_parameters():
                if p.requires_grad and not any(
                    tag in name
                    for tag in (".self_attn.q_proj.", ".self_attn.k_proj.", ".self_attn.v_proj.", ".self_attn.o_proj.")
                ):
                    return False
        return True

    def _can_use_gptoss_ov_grpo(self) -> bool:
        if not self._can_use_gptoss_in_engine():
            return False
        if self.beta != 0.0 or self.num_iterations != 1:
            return False
        return not (self._packs_microbatches or self._balance_token_mass)

    def _ensure_gptoss_engines(self) -> None:
        if self._gptoss_weight_view is not None:
            return

        unwrapped = self.accelerator.unwrap_model(self.model)
        ep_grp = getattr(self.parallelism_config, "ep_group", None)
        if ep_grp is None and self.parallelism_config.has_ep_group:
            ep_grp = self.parallelism_config.ep_config().dispatch_ep_group
        self._gptoss_weight_view = GptOssLiveWeightView(unwrapped, ep_group=ep_grp)
        max_prompt = int(getattr(self, "max_prompt_length", 512) or 512)
        max_comp = int(getattr(self, "max_completion_length", 1024) or 1024)
        max_bsz = max(int(getattr(self.args, "per_device_train_batch_size", 4)), 4)
        self._gptoss_generator = GptOssInEngineGenerator(
            unwrapped,
            weight_view=self._gptoss_weight_view,
            max_batch_size=max_bsz,
            max_seq_len=max_prompt + max_comp + 32,
        )
        self._gptoss_ov_grpo = GptOssOVGRPOEngine(unwrapped, weight_view=self._gptoss_weight_view)
        if is_global_main_process():
            logger.info(
                "Installed GptOss in-engine CUDA-Graph generator + OV-GRPO engine "
                f"(first_trainable_layer={self._gptoss_ov_grpo.first_trainable_layer})"
            )

    def _co_inference_generate_single_turn(self, local_prompt_ids: list[list[int]]):
        """Concurrent ``(1 + W)``-GPU split-batch rollout across ``GPU 0`` (vLLM) + all ``W`` trainer GPUs."""
        # 1. Sync weights to vLLM on the exact same step boundary as TRL's GRPOTrainer._generate_single_turn
        cur_step = int(self.state.global_step)
        if cur_step != getattr(self, "_last_loaded_step", -1):
            self.vllm_generation.sync_weights()
            self._last_loaded_step = cur_step

        self._ensure_gptoss_engines()
        # COLLECTIVE: refresh dirty FSDP2 DTensor slices into static-data_ptr() mirror (<1 ms on NVLink)
        self._gptoss_weight_view.sync_dirty_dtensors()

        world_size = self.accelerator.num_processes
        rank = self.accelerator.process_index
        local_n = len(local_prompt_ids)

        # Gather all tokenized prompts across W trainer ranks so we can balance across GPU 0 (vLLM) + GPU 1..W
        all_prompt_ids = gather_object(local_prompt_ids) if world_size > 1 else list(local_prompt_ids)
        all_prompt_ids = [list(p) for p in all_prompt_ids]
        total_n = len(all_prompt_ids)

        # Compute split: GPU 0 (vLLM) gets n_vllm seqs, remaining (total_n - n_vllm) split across trainer GPUs.
        # Under EP >= 2, all EP ranks hold disjoint expert halves and decode rem_indices in lockstep via EP all_reduce.
        ep_sz = self._gptoss_weight_view.ep_size
        vllm_override = env_int("HALO_CO_INFERENCE_VLLM_SEQS", -1)
        if vllm_override is not None and vllm_override >= 0:
            n_vllm = min(total_n, vllm_override)
        elif world_size == 1 or ep_sz > 1:
            # Balanced 50/50 split between vLLM (GPU 0) and the trainer EP group (GPU 1..W).
            n_vllm = max(1, total_n // 2)
        else:
            # Independent DP replicas without EP sharding.
            n_vllm = max(1, total_n // (world_size + 2))

        vllm_indices = list(range(0, n_vllm))
        rem_indices = list(range(n_vllm, total_n))
        if ep_sz > 1:
            my_indices = rem_indices
        else:
            rank_slices: list[list[int]] = [[] for _ in range(world_size)]
            for pos, g_idx in enumerate(rem_indices):
                rank_slices[pos % world_size].append(g_idx)
            my_indices = rank_slices[rank]

        vgen = self.vllm_generation
        temperature = float(getattr(vgen, "temperature", getattr(self, "temperature", 1.0)))
        top_p = float(getattr(vgen, "top_p", getattr(self, "top_p", 1.0)))
        raw_top_k = getattr(vgen, "top_k", getattr(self, "top_k", -1))
        vllm_top_k = -1 if raw_top_k is None else int(raw_top_k)
        local_top_k = vllm_top_k if vllm_top_k > 0 else 0
        raw_min_p = getattr(vgen, "min_p", getattr(self, "min_p", 0.0))
        min_p = 0.0 if raw_min_p is None else float(raw_min_p)
        rep_pen = float(getattr(vgen, "repetition_penalty", getattr(self, "repetition_penalty", 1.0)) or 1.0)
        max_tokens = int(getattr(vgen, "max_completion_length", getattr(self, "max_completion_length", 512)) or 512)
        gen_kwargs = dict(getattr(vgen, "generation_kwargs", getattr(self, "generation_kwargs", None)) or {})

        # Launch vLLM HTTP request asynchronously on rank 0 while all W trainer GPUs generate concurrently!
        vllm_future = None
        if rank == 0 and n_vllm > 0:
            if self._co_inf_pool is None:
                self._co_inf_pool = ThreadPoolExecutor(max_workers=1)
            vllm_prompts = [all_prompt_ids[i] for i in vllm_indices]
            vllm_future = self._co_inf_pool.submit(
                self.vllm_generation.vllm_client.generate,
                prompts=vllm_prompts,
                n=1,
                repetition_penalty=rep_pen,
                temperature=temperature,
                top_p=top_p,
                top_k=vllm_top_k,
                min_p=min_p,
                max_tokens=max_tokens,
                logprobs=getattr(vgen, "logprobs", 0),
                structured_outputs_regex=getattr(vgen, "structured_outputs_regex", None),
                generation_kwargs=gen_kwargs,
            )

        # Run in-engine CUDA-Graphed generation on this trainer GPU concurrently with vLLM!
        local_results: list[tuple[int, list[int], list[float]]] = []
        if my_indices:
            my_p_ids = [all_prompt_ids[i] for i in my_indices]
            eos_ids = getattr(self._tokenizer, "eos_token_id", None)
            trl_eos = getattr(self, "eos_token_ids", None)
            cfg_eos = getattr(self.accelerator.unwrap_model(self.model).config, "eos_token_id", None)
            gen_cfg = getattr(self, "generation_config", None)
            gcfg_eos = getattr(gen_cfg, "eos_token_id", None) if gen_cfg is not None else None
            stop_ids: set[int] = set()
            for raw_eos in (eos_ids, trl_eos, cfg_eos, gcfg_eos):
                if isinstance(raw_eos, int):
                    stop_ids.add(raw_eos)
                elif isinstance(raw_eos, (list, tuple, set)):
                    stop_ids.update(int(x) for x in raw_eos)

            gen_out = self._gptoss_generator.generate(
                my_p_ids,
                max_new_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
                top_k=local_top_k,
                min_p=min_p,
                repetition_penalty=rep_pen,
                eos_token_ids=stop_ids,
                seed=self._rollout_seed(ep_lockstep=ep_sz > 1),
            )
            if ep_sz <= 1 or self._gptoss_weight_view.ep_rank == 0:
                for g_idx, c_ids, lps in zip(my_indices, gen_out["completion_ids"], gen_out["logprobs"], strict=True):
                    local_results.append((g_idx, c_ids, lps))

        # Collect vLLM HTTP result on rank 0
        if vllm_future is not None:
            v_out = vllm_future.result()
            for g_idx, c_ids, lps in zip(
                vllm_indices,
                v_out["completion_ids"],
                v_out["logprobs"],
                strict=True,
            ):
                flat_lps = [float(tok_lp[0]) if isinstance(tok_lp, (list, tuple)) else float(tok_lp) for tok_lp in lps]
                local_results.append((g_idx, list(c_ids), flat_lps))

        # Gather all global results back across W trainer ranks and slice each rank's local portion
        if world_size > 1:
            gathered_all: list[list[tuple[int, list[int], list[float]]]] = [None] * world_size  # type: ignore[list-item]
            dist.all_gather_object(gathered_all, local_results)
            merged = [item for sub in gathered_all for item in sub]
        else:
            merged = local_results

        by_idx = {g_idx: (c_ids, lps) for g_idx, c_ids, lps in merged}
        start = rank * local_n
        rank_comp_ids: list[list[int]] = []
        rank_logprobs: list[list[float]] = []
        for g_idx in range(start, start + local_n):
            c_ids, lps = by_idx[g_idx]
            rank_comp_ids.append(c_ids)
            rank_logprobs.append(lps)

        return rank_comp_ids, rank_logprobs

    def _in_engine_only_generate_single_turn(self, local_prompt_ids: list[list[int]]):
        """100% in-engine CUDA-Graph rollout on live trainer weights (0 ms weight sync, 0 vLLM server, W/W GPUs active)."""
        self._ensure_gptoss_engines()
        cur_step = int(self.state.global_step)
        if cur_step != getattr(self, "_last_loaded_step", -1):
            with self._phase_timers.span(Phase.SYNC, "host"):
                self._gptoss_weight_view.sync_dirty_dtensors()
            self._last_loaded_step = cur_step
        else:
            self._gptoss_weight_view.sync_dirty_dtensors()
        temperature = float(getattr(self, "temperature", 1.0))
        top_p = float(getattr(self, "top_p", 1.0))
        raw_top_k = getattr(self, "top_k", -1)
        local_top_k = int(raw_top_k) if (raw_top_k is not None and int(raw_top_k) > 0) else 0
        raw_min_p = getattr(self, "min_p", 0.0)
        min_p = 0.0 if raw_min_p is None else float(raw_min_p)
        rep_pen = float(getattr(self, "repetition_penalty", 1.0) or 1.0)
        max_tokens = int(getattr(self, "max_completion_length", 512) or 512)
        eos_ids = getattr(self._tokenizer, "eos_token_id", None)
        trl_eos = getattr(self, "eos_token_ids", None)
        cfg_eos = getattr(self.accelerator.unwrap_model(self.model).config, "eos_token_id", None)
        gen_cfg = getattr(self, "generation_config", None)
        gcfg_eos = getattr(gen_cfg, "eos_token_id", None) if gen_cfg is not None else None
        stop_ids: set[int] = set()
        for raw_eos in (eos_ids, trl_eos, cfg_eos, gcfg_eos):
            if isinstance(raw_eos, int):
                stop_ids.add(raw_eos)
            elif isinstance(raw_eos, (list, tuple, set)):
                stop_ids.update(int(x) for x in raw_eos)

        gen_out = self._gptoss_generator.generate(
            [list(p) for p in local_prompt_ids],
            max_new_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            top_k=local_top_k,
            min_p=min_p,
            repetition_penalty=rep_pen,
            eos_token_ids=stop_ids,
            seed=self._rollout_seed(ep_lockstep=False),
        )
        return list(gen_out["completion_ids"]), list(gen_out["logprobs"])

    def _rollout_seed(self, *, ep_lockstep: bool = False) -> int:
        base_seed = int(getattr(self.args, "seed", 42) or 42)
        cur_step = int(self.state.global_step)
        if ep_lockstep:
            return (base_seed * 1_000_003 + cur_step * 9_973) & 0x7FFFFFFF
        rank = int(self.accelerator.process_index)
        return (base_seed * 1_000_003 + cur_step * 9_973 + rank * 101) & 0x7FFFFFFF

    def _calculate_rewards(self, *args, **kwargs):
        """Stash TRL's gathered per-function rewards, so the advantage hooks see the full group set."""
        rewards_per_func = super()._calculate_rewards(*args, **kwargs)
        if self._recomputes_from_gathered_rewards:
            self._last_rewards_per_func = rewards_per_func
        return rewards_per_func

    @property
    def _recomputes_from_gathered_rewards(self) -> bool:
        return (
            self._rlrr_config is not None
            or self._drop_degenerate_groups
            or self._scale_rewards_std_floor > 0
            or self._use_maxrl
        )

    def _generate_and_score_completions(
        self, inputs: list[dict[str, torch.Tensor | Any]]
    ) -> dict[str, torch.Tensor | Any]:
        """Broadcast the scored tensors across the TP/ETP group, since CPU-side post-processing may diverge."""
        with self._phase_timers.span(Phase.BUILD, "host"), self._scoring_round_in_bins(), self._without_trl_old_pass():
            result = super()._generate_and_score_completions(inputs)

        # Before the TP/ETP broadcast, so the reshaped tensors are what gets broadcast.
        self._apply_rlrr_advantages(result)
        self._apply_std_floor_advantages(result)
        self._apply_maxrl_advantages(result)
        self._apply_degenerate_group_drop(result)
        self._apply_token_mass_balance(result)
        # Consumed: the next generation batch must stash its own rewards, never reuse these.
        self._last_rewards_per_func = None
        # After the drop, so the clamp share reads the loss mask the KL term is averaged on.
        self._clamp_kl_reference(result)
        result |= self._build_privileged_rows(result, inputs)
        if self._balances_rank_tokens and self.model.training:
            result = self._deal_round_across_ranks(result)
            # The scoring passes binned the rows as TRL dealt them.
            self._round_plan = None
        if self._packs_microbatches and self.model.training:
            result = self._lay_out_packed_round(result, self._take_round_plan(result))

        return self._with_row_spans(self._broadcast_tensors_from_tp_leader(result))

    def _build_privileged_rows(
        self, result: dict[str, torch.Tensor | Any], inputs: list[dict[str, torch.Tensor | Any]]
    ) -> dict[str, torch.Tensor]:
        """Row tensors a subclass adds to the round from ``inputs``, whose rows are still in the order of ``result``'s:
        the deal across ranks and the packed layout that follow reorder both together. A pair of left-padded prompt
        tensors it adds is declared on ``ROUND_PROMPT_ROWS``."""
        return {}

    def _apply_rlrr_advantages(self, result: dict[str, torch.Tensor | Any]) -> None:
        """Replace advantages with RLRR ones, recomputed on the full gathered reward set in TRL's group order. Train
        mode only."""
        if self._rlrr_config is None:
            return
        gathered = self._gathered_rewards()
        if gathered is None:
            return
        rewards, unscorable = gathered

        # Same process order as the rewards, so the length re-ranking sees each group's members.
        local_lengths = result["completion_mask"].sum(dim=1).to(rewards.device)
        full_lengths = self.accelerator.gather(local_lengths)

        # ``valid`` both keeps the unscorable placeholders out of their group's ranking and returns
        # their own advantage as 0, which is TRL's unscorable handling.
        advantages_full = torch.from_numpy(
            rlrr_advantages_grouped(
                rewards.float().cpu().numpy(),
                group_size=self.num_generations,
                config=self._rlrr_config,
                lengths=full_lengths.float().cpu().numpy(),
                valid=(~unscorable).cpu().numpy(),
            )
        )

        self._install_advantages(result, advantages_full, "RLRR")

    def _apply_std_floor_advantages(self, result: dict[str, torch.Tensor | Any]) -> None:
        """Replace advantages with ones whose std divisor honours ``scale_rewards_std_floor``, on the full gathered
        set; TRL divides by a fixed ``std + 1e-4``. Train mode only."""
        if self._scale_rewards_std_floor <= 0:
            return
        gathered = self._gathered_rewards()
        if gathered is None:
            return
        rewards, unscorable = gathered
        advantages_full = group_relative_advantages(
            rewards.float(),
            self.num_generations,
            self.args.scale_rewards,
            valid_mask=~unscorable,
            already_gathered=True,
            std_floor=self._scale_rewards_std_floor,
        )
        advantages_full = advantages_full.masked_fill(unscorable, 0.0)  # match TRL's unscorable handling
        self._install_advantages(result, advantages_full, "scale_rewards_std_floor")

    def _apply_maxrl_advantages(self, result: dict[str, torch.Tensor | Any]) -> None:
        """Replace advantages with MaxRL's, divided by the group mean, on the full gathered set; TRL has no mean
        divisor. Every rank holds the same gathered set, so the non-negative check agrees. Train mode only."""
        if not self._use_maxrl:
            return
        gathered = self._gathered_rewards()
        if gathered is None:
            return
        rewards, unscorable = gathered
        valid = ~unscorable
        advantages_full = group_relative_advantages(
            rewards.float(),
            self.num_generations,
            self.args.scale_rewards,
            valid_mask=valid,
            already_gathered=True,
            normalizer="mean",
        )
        advantages_full = advantages_full.masked_fill(unscorable, 0.0)  # match TRL's unscorable handling
        zero_mean = maxrl_zero_mean_groups(rewards.float(), self.num_generations, valid_mask=valid)
        self._metrics["train"][MAXRL_ZERO_MEAN_GROUP_FRAC_KEY].append(zero_mean.float().mean().item())
        self._install_advantages(result, advantages_full, "use_maxrl")

    def _apply_degenerate_group_drop(self, result: dict[str, torch.Tensor | Any]) -> None:
        """Mask all-equal-reward groups out of the loss: their advantage is 0, but their tokens would inflate the DAPO
        normalizer and dilute the groups that carry signal. Train mode only."""
        if not self._drop_degenerate_groups:
            return
        gathered = self._gathered_rewards()
        if gathered is None:
            return
        rewards, unscorable = gathered
        # Scorable members only: an unscorable placeholder's reward must not hide an all-alike group.
        drop_full = degenerate_group_mask(rewards, self.num_generations, valid_mask=~unscorable)
        drop = self._local_slice(drop_full, result["completion_mask"].shape[0])
        self._metrics["train"][DEGENERATE_GROUP_FRAC_KEY].append(drop_full.float().mean().item())
        # Narrow EVERY mask TRL composes into its loss mask, else untrained tokens inflate the normalizer.
        present = [name for name in ("completion_mask", "tool_mask") if result.get(name) is not None]
        narrowed = narrow_loss_masks(drop, *(result[name] for name in present))
        result.update(zip(present, narrowed, strict=True))
        # Recompute the global DAPO normalizer post-drop; the gate is rank-uniform, so the gather is safe.
        if "num_items_in_batch" in result:
            loss_mask = effective_loss_mask(result)
            if loss_mask is None:
                raise RuntimeError(
                    "drop_degenerate_groups cannot recompute the global DAPO normalizer: the scored "
                    "batch carries no completion_mask, so the post-drop token count is unknowable and "
                    "the loss would normalize by the pre-drop count."
                )
            result["num_items_in_batch"] = gathered_num_items(loss_mask, self.accelerator.gather)

    def _apply_token_mass_balance(self, result: dict[str, torch.Tensor | Any]) -> None:
        """Log the net token mass and, under ``balance_token_mass``, cancel it; a token weighs its place in the loss
        times TRL's vLLM IS ratio. Train mode only."""
        if not self.model.training or self._fuses_round:
            return
        loss_mask = effective_loss_mask(result)
        if loss_mask is None:
            raise RuntimeError(
                "The net token mass cannot be weighed: TRL's scored batch carries no completion_mask, so no "
                "row's trained token count is known."
            )
        advantages = result["advantages"]
        balance = record_token_mass(
            advantages,
            loss_mask.to(advantages.dtype),
            result.get("importance_sampling_ratio"),
            self.accelerator.gather,
            self._metrics["train"],
            self._balance_token_mass,
        )
        if balance is not None:
            self._install_advantages(result, balance.apply(self.accelerator.gather(advantages)), "balance_token_mass")

    def _clamp_kl_reference(self, result: dict[str, torch.Tensor | Any]) -> None:
        """``old_per_token_logps`` and ``ref_per_token_logps`` exist only when ``beta != 0`` and TRL's recompute gate
        fired, config verdicts every rank shares, so all or none reach the all-reduce."""
        old_logps = result.get("old_per_token_logps")
        ref_logps = result.get("ref_per_token_logps")
        if old_logps is None or ref_logps is None:
            return
        result["ref_per_token_logps"], clamped = clamp_ref_logps(ref_logps, old_logps)
        mode = "train" if self.model.training else "eval"
        clamped_tokens, loss_tokens = world_sums(kl_clamp_counts(clamped, effective_loss_mask(result)))
        self._metrics[mode][KL_CLAMP_FRAC_KEY].append(clamped_tokens / loss_tokens if loss_tokens else 0.0)

    def _gathered_rewards(self) -> tuple[torch.Tensor, torch.Tensor] | None:
        """``(rewards, unscorable)``, or ``None`` outside train; ``rewards`` aggregates as TRL's
        ``sum_then_normalize``. A missing stash in train mode raises rather than leave the hook unapplied."""
        if not self.model.training:
            return None
        if self._last_rewards_per_func is None:
            raise RuntimeError(
                "An advantage hook (RLRR / drop_degenerate_groups / scale_rewards_std_floor / use_maxrl) is armed "
                "but no gathered rewards were stashed for this generation batch: TRL's scoring no "
                "longer goes through _calculate_rewards, so the hook would silently leave TRL's "
                "advantages in place."
            )
        rewards_per_func = self._last_rewards_per_func
        weights = self.reward_weights.to(rewards_per_func.device).unsqueeze(0)
        rewards = (rewards_per_func * weights).nansum(dim=1)  # [total], gathered order
        return rewards, torch.isnan(rewards_per_func).all(dim=1)

    def _local_slice(self, full: torch.Tensor, n_local: int) -> torch.Tensor:
        """TRL's world-order process slice. Hooks compute on the full gathered set, where groups are contiguous, so a
        group may span two ranks."""
        start = self.accelerator.process_index * n_local
        return full[start : start + n_local]

    def _install_advantages(
        self, result: dict[str, torch.Tensor | Any], advantages_full: torch.Tensor, what: str
    ) -> None:
        """Slice to this rank, install, and realign TRL's advantage log. TRL fills ``_logs["advantages"]`` before any
        hook runs, in world order and length, so overwriting that tail realigns the record row for row."""
        local = self._local_slice(advantages_full, result["advantages"].shape[0])
        result["advantages"] = local.to(device=result["advantages"].device, dtype=result["advantages"].dtype)
        logged = self._logs["advantages"]
        replacement = advantages_full.tolist()
        if len(logged) < len(replacement):
            raise RuntimeError(
                f"{what} cannot realign the completions record: TRL logged {len(logged)} advantages "
                f"for this generation batch but the recomputed set has {len(replacement)}. Overwriting "
                f"the tail would attribute each row's advantage to the wrong completion."
            )
        for i, value in enumerate(replacement):
            logged[len(logged) - len(replacement) + i] = value
