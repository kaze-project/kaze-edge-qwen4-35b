# kern-edge-qwen4-35b

Model package for `qwen4-35b` targeting `kern-edge`
(`VRAM <-> DRAM <-> NVMe`, single-machine edge inference), initialized from
`kern-edge-template` as the bring-up starting point.

A freshly cloned repository compiles a working dual-engine starter skeleton (CUDA `.cubin` +
CPU `cpu_cabi` `.so` via `<kern_edge_cpu_abi.h>`), generates a verified `edge-1` manifest, and
runs end-to-end on any supported GPU + CPU host with zero external model weights.

## Environment Setup (One-Time Per Model Repo)

Create a local `.venv` with `uv` once after instantiating a new `kern-edge-<model>` repository.
All Python dependencies are declared in `pyproject.toml` (`numpy`, `ml-dtypes`, `safetensors`,
`pyarrow`, `pytest`, `jsonschema`, `pyyaml`) — zero PyTorch, zero `transformers`, and zero
mandatory `lm-eval`. Once installed, no additional Python packages are needed for
`kern-edge-bringup`, `system-roofline`, or `kern-edge-optimize`.

```bash
uv venv -p 3.12
uv pip install -r pyproject.toml
# Equivalently: `uv sync --python 3.12`
source .venv/bin/activate
```

(Optional extra: `uv pip install 'lm-eval>=0.4'` only if you later run non-GSM8K benchmarks via
`tests/e2e/run_eval.py --mode server --lm-eval`.)

## Quickstart

```bash
# 1. Calibrate local machine once (optional; auto-detected if omitted)
kern-edge calibrate --gpu 0 --out machine.toml

# 2. Compile starter GPU (.cubin) + CPU (cpu_cabi .so) kernels
.venv/bin/python scripts/build.py

# 3. Generate verified edge-1 manifest and local kern-edge.toml
.venv/bin/python scripts/gen.py --write-config

# 4. Run pure-CPU static & lint checks
.venv/bin/python scripts/check.py --strict-lint

# 5. Run L0 unit tests (CPU 96B KernCpuCtx + GPU .cubin) and L1 runtime invariants
flock /tmp/kern-edge-gpu0.lock .venv/bin/python tests/unit/test_example_ops.py
flock /tmp/kern-edge-gpu0.lock .venv/bin/python tests/invariants/test_invariants.py

# 6. Run single-graph replay smoke test
flock /tmp/kern-edge-gpu0.lock kern-edge run --program decode --steps 5 --dump-tensors build/smoke_out
```

## Repository Layout

- `pyproject.toml` — One-time Python environment dependencies (`numpy`, `ml-dtypes`, `safetensors`, `pyarrow`, `pytest`, `jsonschema`, `pyyaml`) shared by all repo scripts, tests, and skills.
- `model.toml` — Model identity, checkpoint reference, supported GPU/CPU targets, and manifest profiles (`default`, `block0`, `uva`, `dma`, `spec_decode`).
- `precision.toml` — Weight, quantization, activation, KV-cache, recurrent-state, and compute accumulation precision policy.
- `kernels.toml` — Dual-target AOT build manifest (`[cuda_kernels.*]` and `[cpu_kernels.*]`), per-ISA flags, forbidden SASS/ISA guards, and SHA-256 pins.
- `kern-edge.toml.example` — Template for local gitignored `kern-edge.toml` workspace bindings.
- `kernels/cuda/` — CUDA kernel sources compiled to reproducible SHA-256 pinned `.cubin` artifacts.
- `kernels/cpu/` — Host C11/C++17 `cpu_cabi` kernel sources linked against `<kern_edge_cpu_abi.h>`.
- `scripts/` — Self-contained Python tooling (`build.py`, `gen.py`, `check.py`, `pack.py`, `emit_op_specs.py`).
- `workloads/` — `kern-edge bench` `[[scenarios]]` definitions (`serve.toml` and `guard.toml`).
- `tests/` — 3-tier verification: `unit/` (L0 pure-NumPy/C-ABI/CUDA), `invariants/` (L1 runtime invariants), and `e2e/` (L2 built-in progressive GSM8K & server evaluator).
- `upstreams.json` — Provenance and SHA-256 ledger for any copied or adapted external source files.
- `third_party/`, `prebuilt/`, `results/` — Pinned submodules, optional prebuilt binaries, and compact benchmark/eval summaries.

## Customization Workflow

1. Create `.venv` once (`uv venv -p 3.12 && uv pip install -r pyproject.toml`) and update `model.toml`, `precision.toml`, and `kernels.toml` for your model architecture.
2. Implement or extract GPU `.cu` and CPU `.c`/`.cpp` kernels under `kernels/cuda/` and `kernels/cpu/`, verifying each op in L0 (`tests/unit/`) against pure FP32/FP64 NumPy math.
3. Replace the starter graph in `scripts/gen.py` with your `edge-1` manifest profiles (`block0` 4-layer bring-up slice first, then full-layer `uva`/`dma`/`spec_decode`).
4. Pass pure-CPU `scripts/check.py --strict-lint`, L1 `tests/invariants/test_invariants.py`, and L2 GSM8K validation (`tests/e2e/run_eval.py --mode batch --dataset <gsm8k_dir_or_file> --chat --resume` with `--limit 200` for fast iteration and `--limit 0` for full acceptance against published HF/vLLM/SGLang reference scores; accepts `.parquet`, `.jsonl`, or HF dataset directories directly), debugging any mismatch with `kern-edge dump --after <label>:<buf>` and L0 tests.
5. Freeze the SHA-256 baseline anchor (`kern-edge test logits record`), then optimize across Tier A (macro topology) and Tier B (micro kernels) using `scripts/emit_op_specs.py`, `kern-edge test span`, `kern-edge test logits`, and `kern-edge bench --compare --abba-rounds 2`.
