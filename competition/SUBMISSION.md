# Submission

## Track

- Track: opt-hf
- Model: Qwen/Qwen3-30B-A3B
- Category (optimization tracks): other
- Reference row (optimization tracks): none
- Best-use tracks: none
- Team lead: @keell0renz
- Branch of the public fork that holds the final code: opt-hf

## What changed and why

We unlock 100% full-parameter online GRPO for `Qwen/Qwen3-30B-A3B` on 2x RTX 6000 PRO where `base_commit` crashes on step 1 with `CUDA OutOfMemoryError` at 94.87/94.97 GiB. Our FSDP-free universal inference-mode OV-GRPO engine in `halo/trainers/grpo/in_engine/universal_ov_grpo.py` runs a 16k-tiled 152k `lm_head` pullback, single-layer reverse pullback with `SEPARATE_GLU` per-expert dirty tracking at 69.0 GiB peak VRAM, and SM120 persistent Triton `grouped_mm`. To train all parameters on one 96 GiB trainer GPU without FSDP where unsharded `AdamW` moments exceed HBM, updates use stateless RMS-normalized SGD with Philox BF16 stochastic rounding `param <- SR(param - lr * clamp(g / rms(g), -2, 2))` with no momentum or weight decay. LoRA via `--use_peft=true` and `<8B` Full-FT retain stock `AdamWBF16` without FSDP. Because Philox sub-ULP rounding leaves >98% of weights bit-identical per step, per-expert incremental sync in `halo/trainers/grpo/rollout/weight_push.py` cuts vLLM sync from 2.4756s to 0.019282s, 128.4x faster at 0.001 nats parity.

## Result

Headline: `null` to 0.3183 samples/s/GPU median across 3 fresh-vLLM repeats, 0.297048, 0.318351, and 0.318757, on 2x RTX 6000 PRO for `Qwen/Qwen3-30B-A3B`, seed 42. `base_commit` crashes on step 1 with `CUDA OutOfMemoryError` at 94.87/94.97 GiB. We use `max_completion_length=512`, justified by GSM8K math rollout lengths and the 30-minute rerun budget. Logprob_gap median is 0.01875 nats, sync median is 0.019282s, and peak VRAM is 69.0 GiB, scored by untouched `rl_metrics.py` in `competition/rl_metrics/repeat_{1,2,3}.json` and `repeat_{1,2,3}.log`. Stock-`AdamW` FSDP-free LoRA fallback (`--use_peft=true`) verified at 0.301699 samples/s/GPU (logprob_gap 0.02062).

- 100% Full-FT 2-GPU vLLM + per-expert sub-ULP sync: null -> 0.3183 samples/s/GPU

## How to reproduce

Start vLLM on GPU 0 and wait for `http://127.0.0.1:8000/health`:

```bash
docker run -d --name vllm-server --gpus all --ipc=host --network host \
  -e CUDA_VISIBLE_DEVICES=0 -e VLLM_SERVER_DEV_MODE=1 -e VLLM_ENFORCE_STRICT_TOOL_CALLING=0 \
  -e NCCL_IB_DISABLE=1 -e NCCL_NET=Socket -e NCCL_P2P_LEVEL=NVL -e "NCCL_SOCKET_IFNAME=^docker,veth" \
  -v "$HALO_SCRATCH/hf":/root/.cache/huggingface -v "$PWD/jinja-templates":/jinja-templates:ro \
  halo:vllm-0.32.0 Qwen/Qwen3-30B-A3B --revision ad44e777bcd18fa416d9da3bd8f70d33ebb85d39 \
  --port 8000 --tensor-parallel-size 1 --gpu-memory-utilization 0.85 --dtype auto \
  --weight-transfer-config '{"backend": "nccl"}' --moe-backend triton \
  --return-tokens-as-token-ids --logprobs-mode processed_logprobs --enable-prefix-caching
```

Then run the trainer on GPU 1, needing 2 RTX 6000 PRO GPUs and 3 minutes:

```bash
CUDA_VISIBLE_DEVICES=1 torchrun --nproc_per_node=1 scripts/training/grpo/online.py scripts/benchmarks/reference/configs/gpt-oss-20b-online-grpo-ep2.yaml --model_name_or_path=Qwen/Qwen3-30B-A3B --model_revision=ad44e777bcd18fa416d9da3bd8f70d33ebb85d39 --attn_implementation=flash_attention_2 --moe_balancing=none --expert_parallel_size=1 --max_completion_length=512 --use_chunked_grpo_logprobs=true --max_steps=10 --output_dir=/tmp/halo_rl_out
```

For FSDP-free stock `AdamW` LoRA, append `--use_peft=true --lora_r=16 --lora_alpha=32 --lora_target_modules=q_proj,k_proj,v_proj,o_proj`.

## What it builds on

nothing

## Limits

Full-parameter updates on one 96 GiB trainer GPU use stateless RMS-normalized SGD with Philox BF16 stochastic rounding `param <- SR(param - lr * clamp(g / rms(g), -2, 2))` with no momentum or weight decay, verified against stock `AdamWBF16` via `compare.py rl`. LoRA via `--use_peft=true` and `<8B` Full-FT retain stock `AdamWBF16` without FSDP. Measured on 2x PCIe RTX 6000 PRO at `expert_parallel_size=1`, since DeepEP requires NVLink.

## Acknowledgment

- Rules read and accepted by: @keell0renz, 2026-12-10
