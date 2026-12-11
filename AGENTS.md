# AGENTS.md

Conventions for agents working in a `kern-edge-<model>` repository.

## Core Principles

- **Iron Law**: `kern-edge` contains no model-specific logic and never will. Everything that knows a model's layer count, head dimension, quantization layout, token IDs, or offload topology lives in this repository or in generated `edge-1` manifests — never in `kern-edge/crates/`.
- **Source of truth**: `pyproject.toml`, `model.toml`, `precision.toml`, `kernels.toml`, `kernels/`, `scripts/`, `workloads/`, and `tests/` define the model package. Never commit build outputs (`build/`, `artifacts/`, `out/`), machine-local configs (`kern-edge.toml`, `machine.toml`), `.kew` caches, `.venv/`, or ephemeral workflow state (`.kern-edge/`, `workbench/`).
- **One-time Python environment**: Set up `.venv/` once via `uv sync --python 3.12` (or `uv venv -p 3.12 && uv pip install -r pyproject.toml`). This installs the full lean dependency set (`numpy`, `ml-dtypes`, `safetensors`, `pyarrow`, `pytest`, `jsonschema`, `pyyaml`) with zero PyTorch or `transformers`; prefer `.venv/bin/python` for all repo scripts, probes, unit tests, and skills (`kern-edge-bringup`, `system-roofline`, `kern-edge-optimize`).
- **Zero-JIT runtime**: `kern-edge` loads standalone `.cubin` and `cpu_cabi` `.so` artifacts strictly by SHA-256 and executes verified `edge-1` manifests without Python or runtime JIT compilation.
- **Self-contained scripts**: Scripts under `scripts/` stay self-contained with zero imports from `kern-edge` source directories (`build.py`, `check.py`, `pack.py`, and `emit_op_specs.py` use stdlib only; `tests/e2e/run_eval.py` uses stdlib plus `pyarrow` when reading `.parquet`).

## Dual-Target Kernel Rules

- **Reproducible CUDA builds (`kernels/cuda/`)**: Compile via `scripts/build.py` using two-stage `nvcc -ptx -Xcicc --orig_src_path_name,<relpath>` -> PTX `.file` absolute-prefix strip -> `nvcc -cubin -Xptxas=-v` so `.cubin` hashes never depend on clone/worktree paths. Enforce `cuobjdump -res-usage` and per-arch forbidden-SASS checks.
- **CPU `cpu_cabi` contract (`kernels/cpu/`)**:
  - Include `<kern_edge_cpu_abi.h>` and export `uint32_t kern_edge_cpu_abi_version(void)` returning `KERN_EDGE_CPU_ABI_VERSION` (`1`).
  - Check `ctx->abi_version == KERN_EDGE_CPU_ABI_VERSION` and `ctx->struct_size >= sizeof(KernCpuCtx)` at entry.
  - **Single-copy weights**: Read GPU-native weights directly from `host_pinned`; never allocate duplicate repacked DRAM copies.
  - **Never spawn threads**: Always dispatch parallel work via `ctx->parallel_for` or `ctx->parallel_steal` and use 64B-aligned `ctx->thread_scratch`.
  - **Deterministic numerics**: Treat `ctx->step_id` as diagnostics only; never let scheduling order alter floating-point reductions.
  - Pass `clang-format --dry-run --Werror`, `clang-tidy` (C11/C++17), `-Wall -Wextra -Werror`, `nm -D` export checks, and `objdump -d` forbidden-ISA checks.
- **Provenance**: Record any copied or adapted external files in `upstreams.json` with `original_sha256`, and pin git submodules under `third_party/` in `kernels.toml`.

## `edge-1` Manifest & Hardware Hygiene

- Emit generated manifests into gitignored `artifacts/manifests/<gpu_arch>-<cpu_isa>/<profile>.json` and always verify with `kern-edge verify --json`.
- Set `reset_before_exec: 0` and 64-byte alignment on every watched/signaled `host_mapped` mailbox doorbell buffer.
- Declare explicit `vars.<name>.role` + `graph_mode` (`bucket` | `dynamic` | `update_node`), `calib.<name>.role`, and `preserve_on_reset: true` on persistent cache metadata carry buffers.
- Guard all GPU commands with `flock` on shared hosts (e.g., `flock /tmp/kern-edge-gpu0.lock ...`).
- Place `.kew` caches and NVMe `O_DIRECT` spill outputs on `$KERN_EDGE_SPILL_DIR` scratch storage and clean them up after runs. Never hardcode user-specific paths or host mount points in tracked files.

## Verification & Two-Tier Optimization Gates

1. **Static & lint gate (pure CPU)**: `.venv/bin/python scripts/check.py --strict-lint`.
2. **Level 0 (Operator)**: `tests/unit/` covering both CPU `cpu_cabi` `.so` (96-byte `KernCpuCtx`) and GPU `.cubin` against pure FP32/FP64 NumPy math + `compute-sanitizer --tool memcheck` & `synccheck` (0 errors).
3. **Level 1 (Invariants)**: `tests/invariants/test_invariants.py` (`kern-edge test invariants --json`, exit code `0`, 0 failed, 0 skipped).
4. **Level 2 (GSM8K Acceptance)**: `tests/e2e/run_eval.py --mode batch --dataset <gsm8k_dir_or_file> --chat --resume` at `--limit 200` (fast iteration) then `--limit 0` (full dataset sign-off against published HF/vLLM/SGLang reference scores; natively reads `.parquet`, `.jsonl`, or HF dataset directories), plus optional live server check (`--mode server`).
5. **Two-Tier Optimization**:
   - **Tier A (Macro Topology)**: Compare offload topologies (UVA vs DMA, KV placement, speculative width, RAM budget) with `kern-edge test logits` and `kern-edge bench --compare <cand> --abba-rounds 2`.
   - **Tier B (Micro Kernels)**: Tune hot GPU/CPU ops ranked by `scripts/emit_op_specs.py` (4-engine `op_specs.json`) using `kern-edge test span` and `kern-edge bench --compare`.

## Commits

- Use Conventional Commits: `<type>(<scope>): <summary>` or `<type>: <summary>`.
- Single-line subject only: **no commit body**, **no trailers**, and **no `Co-Authored-By:`** lines.
- Keep subjects imperative, lowercase, no trailing period, <= 72 chars.
