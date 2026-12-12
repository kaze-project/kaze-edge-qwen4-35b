# kern-edge-qwen4-35b

Model package for **`Qwen4-35B-A3B-NVFP4`** with **`DFlash2`** speculative decoding targeting `kern-edge` (`edge-1` manifests, reproducible CUDA `.cubin` modules, and 96-byte `KernCpuCtx` `cpu_cabi` `.so` kernels across `VRAM <-> DRAM <-> NVMe`).

## Architecture Overview

- **Target Model (`Qwen4-35B-A3B-NVFP4`, text-only 40L)**:
  - 10 hybrid blocks of 3x Gated DeltaNet (`GDN`, 32 V-heads / 16 K-heads, head_dim=128, FP32 SSM state) + 1x Qwen Sparse Attention (`QSA`, 16 Q-heads / 2 KV-heads, head_dim=256, partial RoPE 64, 4-token compressed indexer top-512 groups).
  - 4-stream gated residual hyper-connections (`HC`, width 8192, low-rank 256) around every attention/GDN and MoE sublayer plus final mixer.
  - 128-shard FP8 Per-Layer Embedding (`PLE`) n-gram table at layer 1 (`19.07 GiB`), streamed on demand from `nvme_direct` (`O_DIRECT`) overlapped with layer 0 execution.
  - MoE: 256 routed NVFP4 experts (top-8, single-copy in `host_pinned` DRAM, on-the-fly GPU VMM LRU cache + CPU AVX-512/SIMD offload) plus 1 dense BF16 shared expert overlapped on CUDA lane 1.
- **Draft Model (`Qwen4-35B-A3B-Dflash2`, Stage 2 `spec_decode`)**:
  - 5 causal sliding-window (2048) BF16 GQA layers (`16 Q / 2 KV`, `head_dim=128`, full NeoX RoPE, 2-tap grouped dynamic convolutions), `block_size = 8` (1 anchor + 7 proposals), `mask_token_id = 248077`, rank-256 top-16 bilinear `CandidateSelector`, target taps `[19, 23, 27, 31, 35]`.
  - Exact device-side rollback/commit across all `nacc in 1..8` for PLE, GDN conv/SSM, QSA indexer, and DFlash2 KV ring inside one CUDA Graph with zero host synchronization.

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

# 3. Generate Stage 1 (default) or Stage 2 (spec_decode) manifest and pack NVMe PLE cache
.venv/bin/python scripts/gen.py --profile default --machine machine.toml \
  --checkpoint /path/to/Qwen4-35B-A3B-NVFP4 --write-config --no-verify
.venv/bin/python scripts/pack.py --only-tier nvme_direct \
  --manifest artifacts/manifests/sm_89-avx512_vnni/default.json \
  --weights /path/to/Qwen4-35B-A3B-NVFP4 \
  --out "$KERN_EDGE_SPILL_DIR/qwen4-ple.kew"
.venv/bin/python scripts/gen.py --profile default --machine machine.toml \
  --checkpoint /path/to/Qwen4-35B-A3B-NVFP4 \
  --kew-cache "$KERN_EDGE_SPILL_DIR/qwen4-ple.kew" --write-config

# 4. Pure-CPU static & lint checks
.venv/bin/python scripts/check.py --strict-lint --machine machine.toml

# 5. L0 unit tests + L1 runtime invariants (guard GPU with flock)
.venv/bin/python tests/unit/test_qwen4_ops.py --cpu-only
flock /tmp/kern-edge-gpu0.lock .venv/bin/python tests/unit/test_qwen4_ops.py
flock /tmp/kern-edge-gpu0.lock .venv/bin/python tests/unit/test_dflash2_ops.py
flock /tmp/kern-edge-gpu0.lock .venv/bin/python tests/invariants/test_invariants.py

# 6. L2 GSM8K evaluation & benchmarking
flock /tmp/kern-edge-gpu0.lock .venv/bin/python tests/e2e/run_eval.py \
  --mode batch --dataset /path/to/gsm8k --chat --temperature 0 --max-tokens 8192 --resume
flock /tmp/kern-edge-gpu0.lock kern-edge bench --workload workloads/serve.toml
```

## Repository Layout

- `model.toml`, `precision.toml`, `kernels.toml` — Declarative model specs, precision contract, and SHA-256 pinned dual-target kernel build manifest.
- `kernels/cuda/` — `qwen4_core.cu`, `qwen4_gdn.cu`, `qwen4_qsa.cu`, `qwen4_moe.cu`, `qwen4_dflash2.cu`.
- `kernels/cpu/` — `qwen4_moe_common.h`, `qwen4_moe_cpu.c` (96-byte `KernCpuCtx`, single-copy NVFP4 weights from `host_pinned`, AVX-512/AVX2/scalar deterministic reductions).
- `scripts/` — `build.py`, `gen.py`, `check.py`, `pack.py`, `emit_op_specs.py`.
- `workloads/` — `serve.toml` (primary long-context `spec_decode` objective) and `guard.toml` (boundary regression guard).
- `tests/` — `unit/` (L0), `invariants/` (L1), `e2e/` (L2 GSM8K & server evaluation).
- `results/` — Compact benchmark, roofline, and GSM8K evaluation summaries.
