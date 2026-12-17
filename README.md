# kern-edge-qwen4-35b

Model package for **`Qwen4-35B-A3B-NVFP4`** with **`DFlash2`** speculative decoding targeting `kern-edge` (`edge-1` manifests, reproducible CUDA `.cubin` modules, and 112-byte `KernCpuCtx` `cpu_cabi` `.so` kernels across `VRAM <-> DRAM <-> NVMe`).

## Architecture Overview

- **Target Model (`Qwen4-35B-A3B-NVFP4`, text-only 40L)**:
  - 10 hybrid blocks of 3x Gated DeltaNet (`GDN`, 32 V-heads / 16 K-heads, head_dim=128, FP32 SSM state, 256-CTA v-split fused gated recurrence) + 1x Qwen Sparse Attention (`QSA`, 16 Q-heads / 2 KV-heads, head_dim=256, partial RoPE 64, 4-token `fp8_e4m3` compressed indexer with 32-CTA parallel radix top-512 groups and `max_ctx=2048` short bucket skip, 4-way union streaming prefill, `q8_0` 1M elastic VRAM+DRAM KV cache with `min_pages = 0` / `max_pages = 36864`; opt-in `k8v4` / `bf16`).
  - 4-stream gated residual hyper-connections (`HC`, width 8192, low-rank 256) around every attention/GDN and MoE sublayer plus final mixer, derived at load to `q8_0_b128` (`bf16` scales) with fused `M=1` streaming kernels.
  - 128-shard FP8 Per-Layer Embedding (`PLE`) n-gram table at layer 1 (`19.07 GiB`), placed via `--ple-tier auto` in unpinned `ple_ram` (`FileMmapReadOnly` zero-copy mmap when packed into `.kew`, cutting peak host `VmHWM` by `-57.6%` to `17.7 GiB`) with `nvme_direct` (`O_DIRECT`) overflow on RAM-constrained hosts, overlapped with layer 0 execution.
  - MoE & Dense: 256 routed NVFP4 experts (top-8, single-copy in `host_pinned` DRAM, 100% VRAM-resident up to 128K on 24 GiB RTX 4090 via GPU VMM LRU cache with startup `moe_prewarm_cache_uva`, fused `moe_router_topk_plan`, inline UVA cold fetch, fused `down_combine`, and unpinned `cpu_ram` scratch for AVX-512/SIMD offload on constrained VRAM) plus 1 dense shared expert overlapped early on CUDA lane 1; dense projections (`shared`, `gdn`, `qsa`, `lm_head`, `hc`) are derived at load from BF16 to `q8_0_b128` (`bf16` scales, `derive: true`; opt-in `--target-fp8 none` for BF16).
  - Serving & Concurrency: Full multi-slot `B = 1/2/4` concurrency (`cu_seqlens`, `token_to_seq`, `seq_len`, `page_table`), `<think>` reasoning + `xml_function` tool-call parsing, and per-sequence GPU sampling (`gpu_sample_logits_split32`) with zero host logits D2H fallback.
- **Draft Model (`Qwen4-35B-A3B-Dflash2`, Stage 2 `spec_decode`)**:
  - 5 causal sliding-window (2048) GQA layers (`16 Q / 2 KV`, `head_dim=128`, full NeoX RoPE, 2-tap grouped dynamic convolutions; source BF16 derived at load to `fp8_e4m3` Tensor Core MMA weights & zero-extra-VRAM 98,304-token draft head by default, opt-in `--dflash-dtype bf16`), `block_size = 8` (1 anchor + 7 proposals), `mask_token_id = 248077`, rank-256 top-16 bilinear `CandidateSelector`, target taps `[19, 23, 27, 31, 35]`.
  - Exact device-side rollback/commit across all `nacc in 1..8`, lossless `T > 0` speculative rejection + residual distribution resampling (`dflash_verify_sample_split16` + `dflash_finalize_accept_stoch`), and strictly causal Renewal-Reward single-graph adaptive verify length `m*` (`d_active_k`) inside one CUDA Graph with zero host synchronization.

## Environment Setup

```bash
uv sync --python 3.12
```

Installs `numpy`, `ml-dtypes`, `safetensors`, `pyarrow`, `pytest`, `jsonschema`, and `pyyaml` (zero PyTorch or `transformers`).

## Quickstart

```bash
export KERN_EDGE_SPILL_DIR=/path/to/nvme/kern-edge-spill
mkdir -p "$KERN_EDGE_SPILL_DIR"

# 1. Calibrate local machine
kern-edge calibrate --gpu 0 --nvme-dir "$KERN_EDGE_SPILL_DIR" --out machine.toml

# 2. Build reproducible GPU (.cubin) + CPU (cpu_cabi .so) modules
.venv/bin/python scripts/build.py --machine machine.toml

# 3. Generate Stage 1 (default) and/or Stage 2 (spec_decode) manifests
#    On >=64 GiB RAM hosts (`--ple-tier auto`), PLE stays in RAM and no `.kew` cache is required.
.venv/bin/python scripts/gen.py --profile default --machine machine.toml \
  --checkpoint /path/to/Qwen4-35B-A3B-NVFP4 --write-config
.venv/bin/python scripts/gen.py --profile spec_decode --machine machine.toml \
  --checkpoint /path/to/Qwen4-35B-A3B-NVFP4 \
  --draft-checkpoint /path/to/Qwen4-35B-A3B-Dflash2 --write-config

# 3b. Optional (only for `<64 GiB` RAM / `--ple-tier nvme` / constrained `--ram-budget`): pack NVMe PLE `.kew` cache
# .venv/bin/python scripts/gen.py --profile spec_decode --ple-tier nvme --machine machine.toml \
#   --checkpoint /path/to/Qwen4-35B-A3B-NVFP4 --draft-checkpoint /path/to/Qwen4-35B-A3B-Dflash2 --no-verify
# .venv/bin/python scripts/pack.py --only-tier nvme_direct \
#   --manifest artifacts/manifests/sm_89-avx512_vnni/spec_decode.json \
#   --weights /path/to/Qwen4-35B-A3B-NVFP4 --out "$KERN_EDGE_SPILL_DIR/qwen4-ple.kew"
# .venv/bin/python scripts/gen.py --profile spec_decode --ple-tier nvme --machine machine.toml \
#   --checkpoint /path/to/Qwen4-35B-A3B-NVFP4 --draft-checkpoint /path/to/Qwen4-35B-A3B-Dflash2 \
#   --kew-cache "$KERN_EDGE_SPILL_DIR/qwen4-ple.kew" --write-config

# 4. Pure-CPU static & lint checks
.venv/bin/python scripts/check.py --strict-lint --machine machine.toml

# 5. L0 unit tests + L1 runtime invariants (guard GPU with flock)
.venv/bin/python tests/unit/test_qwen4_ops.py --cpu-only
flock /tmp/kern-edge-gpu0.lock .venv/bin/python tests/unit/test_qwen4_ops.py
flock /tmp/kern-edge-gpu0.lock .venv/bin/python tests/unit/test_dflash2_ops.py
flock /tmp/kern-edge-gpu0.lock .venv/bin/python tests/unit/test_multiseq_batch.py
flock /tmp/kern-edge-gpu0.lock .venv/bin/python tests/unit/test_stochastic_dflash.py
flock /tmp/kern-edge-gpu0.lock .venv/bin/python tests/invariants/test_invariants.py

# 6. L2 GSM8K evaluation, benchmarking & live server
flock /tmp/kern-edge-gpu0.lock .venv/bin/python tests/e2e/run_eval.py \
  --mode batch --dataset /path/to/gsm8k --chat --speculative --temperature 0 --max-tokens 8192 --resume
flock /tmp/kern-edge-gpu0.lock kern-edge bench --workload workloads/serve.toml --synthetic-verify
flock /tmp/kern-edge-gpu0.lock kern-edge serve --host 127.0.0.1 --port 8000
```

## Performance & Accuracy (`RTX 4090`, 24 GiB VRAM, `perf/serve-v2`)

| Benchmark / Metric | Result | Notes |
| :--- | ---: | :--- |
| **GSM8K-1319 Accuracy (`T=0`, chat, `spec_decode`)** | **`97.65%` (`1,288 / 1,319`)** | `mean_accept_len = 5.927`, `9.45 ms/round`, 1 graph capture |
| **GSM8K-1319 Real Effective Decode Throughput** | **`599.83` agg / `627.78` mean tok/s** | `+28.7%` vs previous `master`, `6.43x` vs bring-up |
| **`workloads/serve.toml` (`spec_decode`, `638467d --preserve-expert-cache`)** | **`626.227` (`+49.0%` vs P1 / `+27.5%` vs `2ab9cf3`)** | `spec_ctx1m = 7.36 ms` (`100%` exp, `CLOSED`), `decode_b4_ctx32k = 618.3 tok/s` (`96.2%` SOL) |
| **`workloads/guard.toml` (`spec_decode` / `default`, `638467d`)** | **`389.373` / `393.118` (`+19.4%` / `+20.6%` vs `2ab9cf3`)** | `guard_decode_ctx1m = 193.6 / 195.4 tok/s` (`82.1%` SOL), `b4_ctx4k = 636.3 tok/s` (`97.4%` SOL) |
| **`prefill_4k` / `prefill_tail_64k`** | **`12,598` / `10,405 tok/s`** | `max_tokens = 2048` chunking + `bf16` Q8 scales + 4-way union QSA |
| **Live `serve` Batch 1 (`bs=1`, `T=0` / `T=1.0`, `638467d` default)** | **`493.5` / `484.4 tok/s` (`Plain 221.0`)** | Cold boot `8.03 s` (`Plain 7.78 s`), `512K` `4,551 / 408.3 tok/s`, GSM8K-200 `98.5% @ 646.2 tok/s` |
| **Peak Host RSS (`VmHWM`) — Raw vs `.kew` `FileMmapReadOnly`** | **`41.8 GiB` -> `17.7 GiB` (`-57.6%`)** | Post-derive `.kew` (`kern-edge pack --all --run-derive`) |

See [results/bench-optimized.json](results/bench-optimized.json), [results/eval-optimized.json](results/eval-optimized.json), and [results/roofline-optimized.txt](results/roofline-optimized.txt) for detailed breakdowns.

## Repository Layout

- `model.toml`, `precision.toml`, `kernels.toml` — Declarative model specs, precision contract, and SHA-256 pinned dual-target kernel build manifest.
- `kernels/cuda/` — `qwen4_core.cu`, `qwen4_gdn.cu`, `qwen4_qsa.cu`, `qwen4_moe.cu`, `qwen4_dflash2.cu`.
- `kernels/cpu/` — `qwen4_moe_common.h`, `qwen4_moe_cpu.c` (112-byte `KernCpuCtx`, single-copy NVFP4 weights from `host_pinned`, AVX-512/AVX2/scalar deterministic reductions).
- `scripts/` — `build.py`, `gen.py`, `check.py`, `pack.py`, `emit_op_specs.py`.
- `workloads/` — `serve.toml` (balanced `BS=1` + `B>1` long-context objective, monotonically ordered by total KV) and `guard.toml` (boundary regression guard).
- `tests/` — `unit/` (L0), `invariants/` (L1), `e2e/` (L2 GSM8K & server evaluation).
- `results/` — Compact benchmark, roofline, and GSM8K evaluation summaries.
