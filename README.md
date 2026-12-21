# kaze-edge-qwen4-35b

[`kaze-edge`](https://github.com/kaze-project/kaze-edge) zero-JIT `edge-1` model package for **Qwen4-35B-A3B-NVFP4 + DFlash2** (`RadixArk/Qwen4-35B-A3B-NVFP4` + `RadixArk/Qwen4-35B-A3B-Dflash2`), tuned for single-GPU **NVIDIA RTX 4090 (24 GiB, `sm_89`)** with **1M elastic context** across `VRAM ⇄ DRAM ⇄ NVMe`.

## Performance Highlights (`RTX 4090 24 GiB`, `sm_89`)

Detailed hardware roofline calibration, operator SOL convergence, and external engine comparisons:
- **[RTX 4090 Four-Engine System Roofline & Operator SOL Analysis](docs/system_roofline.md)**
- **[RTX 4090 (24 GiB) NVFP4 Engine Comparison (`llm-serving-bench v3.3` & `GSM8K-200`)](docs/llm_serving_bench_comparison.md)**

| Metric (`RTX 4090 24 GiB`, `master`) | Result | Notes |
| :--- | ---: | :--- |
| **Live `serve` DFlash2 (`bs=1`, `llm-serving-bench v3.3`)** | **`493.5` (`T=0`) / `484.4` (`T=1.0`) tok/s** | Plain `M=1`: `221.0 tok/s`, HumanEval `758 / 822 tok/s`, boot `8.03 s` |
| **Long Context (`32K / 224K / 512K` cold prefill)** | **`10.6K / 7.7K / 4.55K tok/s`** | `512K` depth decode `408.3 tok/s`, follow-up TTFT `147 ms` |
| **GSM8K-1319 (`T=0`, chat, `spec_decode`)** | **`97.65%` (`1,288 / 1,319`)** | `599.8` agg / `627.8` mean tok/s (`mean_accept_len = 5.93`, 1 graph capture) |
| **Roofline (`workloads/serve.toml` / `guard.toml`)** | **`626.2`** (`+49.0%`) / **`389.4` (`default 393.1`)** | `B=4` decode `618–636 tok/s` (`96.2%–97.4%` SOL `CLOSED`), `1M` `195.4 tok/s` |
| **Memory Footprint (`VRAM` / `Host RSS`)** | **`22.45 GiB` VRAM · `17.7 GiB` RSS (`.kew`)** | `45.6 GiB` raw safetensors RSS; `0 B` expert spill up to `144K` KV (`1M` with `--preserve-expert-cache`) |

### Head-to-Head vs. RTX 4090 (24 GiB) NVFP4 Engines ([Full Report](docs/llm_serving_bench_comparison.md))

*Identical on-disk `Qwen4-35B-A3B-NVFP4` + `DFlash2` safetensors checkpoints, `bs = 1`, `450 W`, `reasoning_effort = high`, `Francesco/llm-serving-bench@v3.3` + `GSM8K-200`.*

| Engine (`1× RTX 4090 24 GiB`) | Plain `M=1` | DFlash2 `T=0` | DFlash2 `T=1.0` | HumanEval (`T=0/1`) | PF `32K / 512K` | `512K` Decode | Follow TTFT (`Agent/512K`) | GSM8K-200 | Peak VRAM |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`kaze-edge` (`master` / `638467d`)** | `221.0` | **`493.5`** | **`484.4`** | **`758 / 822`** | **`10.6K / 4.55K`** | **`408.3`** | **`0.136 / 0.147 s`** | `98.5%` @ **`646.2`** | **`22.45 GiB`** |
| `qwengine` (`c1a62a3`, `256K` cap) | **`224.5`** | `428.5` | `472.5` | `723 / 704` | `6.84K` / *N/A* | *N/A* | `0.238 s` / *N/A* | **`99.0%`** @ `591.6` | `22.88 GiB` |
| `SmallTide` (`1eeb36b`, `1M` cap) | `182.7` | `316.6` | `280.5` | `525 / 455` | `3.51K / 1.53K` | `125.0` | `0.303 / 0.321 s` | **`99.0%`** @ `343.0` | `22.65 GiB` |
| `Extensa` (`bcb1ff3`, `1M` cap) | `148.1` | `287.6` | `270.3` | `508 / 404` | `5.17K / 4.34K` | `347.0` | `0.790 / 125.8 s` | `98.5%` @ `297.5` | `23.51 GiB` |

---

## Quickstart: Build Artifacts, Generate Manifest & Serve

**Prerequisites:** [`kaze-edge`](https://github.com/kaze-project/kaze-edge) binary on `PATH`, CUDA toolkit (`nvcc`), C compiler, `uv`, and local Hugging Face checkpoints for `Qwen4-35B-A3B-NVFP4` and `Qwen4-35B-A3B-Dflash2`.

```bash
# 0. Install lean Python tooling (zero PyTorch / transformers)
uv sync --python 3.12

# 1. Calibrate local GPU / DRAM / PCIe (add --nvme-dir /path/to/spill if <64 GiB RAM)
kaze-edge calibrate --gpu 0 --out machine.toml

# 2. Build kernel artifacts -> artifacts/kernels/<sm>-<cpu_isa>/
#    Emits 5 reproducible CUDA .cubin modules + 1 cpu_cabi .so
#    (auto-detects ../kaze-edge/include; otherwise pass --include-dir /path/to/kaze-edge/include)
.venv/bin/python scripts/build.py --machine machine.toml

# 3. Generate & statically verify edge-1 manifest -> artifacts/manifests/<sm>-<cpu_isa>/spec_decode.json
#    Also writes local gitignored kaze-edge.toml pointing to your checkpoints and artifacts
.venv/bin/python scripts/gen.py \
  --profile spec_decode \
  --machine machine.toml \
  --checkpoint /path/to/Qwen4-35B-A3B-NVFP4 \
  --draft-checkpoint /path/to/Qwen4-35B-A3B-Dflash2 \
  --write-config

# 4. Serve OpenAI/Anthropic-compatible HTTP/SSE endpoint (uses generated kaze-edge.toml)
#    --kv-backing-pages 32768 allocates 512K host DRAM KV backing (use 65536 for full 1M)
kaze-edge serve --target spec_decode --kv-backing-pages 32768 --host 127.0.0.1 --port 8000
```

Or launch `kaze-edge serve` directly from built artifacts without `kaze-edge.toml`:

```bash
kaze-edge serve \
  --manifest artifacts/manifests/sm_89-avx512_vnni/spec_decode.json \
  --kernels artifacts/kernels/sm_89-avx512_vnni \
  --weights /path/to/Qwen4-35B-A3B-NVFP4 \
  --draft-weights /path/to/Qwen4-35B-A3B-Dflash2 \
  --kv-backing-pages 32768 \
  --host 127.0.0.1 --port 8000
```

### Optional Serving & Generation Modes

```bash
# Low-RSS serving (cuts peak host RSS from 45.6 GiB -> 17.7 GiB via FileMmapReadOnly .kew pack)
kaze-edge pack --target spec_decode --all --run-derive --out /path/to/qwen4.kew
kaze-edge serve --target spec_decode --kew-cache /path/to/qwen4.kew --kv-backing-pages 32768 --port 8000

# >576K-1M context serving (keeps 100% experts resident in VRAM; keep default false for <=512K serve)
kaze-edge serve --target spec_decode --preserve-expert-cache --kv-backing-pages 65536 --port 8000

# Target-only profile (no drafter) or alternative precision / NVMe PLE placement
.venv/bin/python scripts/gen.py --profile default --machine machine.toml \
  --checkpoint /path/to/Qwen4-35B-A3B-NVFP4 --write-config
# Supported gen.py overrides: --kv-dtype {q8_0,k8v4,bf16} --target-fp8 none --dflash-dtype bf16 --ple-tier nvme
```

---

## Model & Precision Summary

- **Target (`Qwen4-35B-A3B-NVFP4`, 40L, text-only)** ([model.toml](model.toml), [precision.toml](precision.toml)):
  - **Hybrid Backbone**: 10 blocks of 3× Gated DeltaNet (`GDN`, FP32 recurrent state) + 1× Qwen Sparse Attention (`QSA`, `fp8_e4m3` 4-token compressed indexer with `max_ctx=2048` short-bucket skip, Top-512 block selection, elastic `q8_0` KV cache `10.6 KiB/tok` across `144K→576K` VRAM + DRAM up to `1M`), wrapped in 4-stream gated Hyper-Connections (`HC`).
  - **Weights & Tiering**: On-disk checkpoints remain untouched. Startup `derive: true` quantizes dense target projections (`gdn`, `qsa`, `shared`, `hc`, `lm_head`) from BF16 to `q8_0_b128` (`bf16` scales; `3.06 GiB` static VRAM). All `256` NVFP4 routed experts per layer (`10,240` total, `16.88 GiB` / `17,280 MiB`) stay single-copy in `host_pinned` DRAM and 100% resident in elastic CUDA VMM up to `144K` KV (or `1M` with `--preserve-expert-cache`), with inline UVA cold fetch and CPU AVX-512/AVX2 offload fallback on constrained VRAM. The `19.07 GiB` FP8 Per-Layer Embedding (`PLE`) table lives in unpinned `ple_ram` (`FileMmapReadOnly` with `.kew`) with `nvme_direct` overflow on `<64 GiB` RAM hosts.
- **Drafter (`Qwen4-35B-A3B-Dflash2`, Stage 2 `spec_decode`)**:
  - 5-layer SWA-2048 GQA drafter (`fp8_e4m3` derived at load + zero-extra-VRAM 98,304-token draft head, `block_size = 8`, target taps `[19, 23, 27, 31, 35]`).
  - Runs full device-side rollback/commit, lossless `T > 0` speculative rejection + residual resampling, and strictly causal Renewal-Reward adaptive verify length `m*` inside a single CUDA Graph (`0` host sync).
- **Serving**: Multi-slot `B = 1/2/4` concurrency, `<think>` reasoning + `xml_function` tool-call parsing, and GPU-side logits sampling.

---

## Verification Gates (`RTX 4090`, `sm_89`)

Guard GPU commands with `flock /tmp/kaze-edge-gpu0.lock` on shared hosts.

| Gate | Command | Verified Result |
| :--- | :--- | :--- |
| **Static Lint & SHA Pin** | `.venv/bin/python scripts/check.py --strict-lint --machine machine.toml` | **PASS** (5 `.cubin` + 1 `.so`, `0 B` stack/local spills, `kaze-edge verify` clean) |
| **Level 0 (Operators)** | `for t in tests/unit/test_*.py; do .venv/bin/python "$t"; done` | **PASS** (CPU + GPU vs. FP32/FP64 NumPy; `memcheck` & `synccheck` `0` errors) |
| **Level 1 (Invariants)** | `.venv/bin/python tests/invariants/test_invariants.py` | **5/5 PASS** (`0` failed, `0` skipped) |
| **Frozen Logits** | `kaze-edge test logits` (`default.json` & `spec_decode.json`) | **PASS** (`100%` top-1 match, `min cos = 0.9981`, `0` confident flips) |
| **Level 2 (GSM8K-1319)** | `.venv/bin/python tests/e2e/run_eval.py --mode batch --dataset <gsm8k> --chat --speculative --temperature 0 --max-tokens 8192` | **`97.65%`** (`1,288 / 1,319`), `627.8` mean tok/s (`AL = 5.93`) |
| **Roofline Benchmarks** | `kaze-edge bench --workload workloads/serve.toml --synthetic-verify --preserve-expert-cache` (and `guard.toml`) | `serve`: **`626.2`** (`+49.0%`), `guard`: **`389.4 / 393.1`** (`B=4` `96.2–97.4%` SOL) |

Machine-readable receipts: [results/bench-optimized.json](results/bench-optimized.json), [results/eval-optimized.json](results/eval-optimized.json), and [results/roofline-optimized.txt](results/roofline-optimized.txt).

---

## Repository Layout

- `docs/` — RTX 4090 four-engine roofline ([system_roofline.md](docs/system_roofline.md)), external NVFP4 comparison ([llm_serving_bench_comparison.md](docs/llm_serving_bench_comparison.md)), and charts (`docs/charts/`).
- `model.toml`, `precision.toml`, `kernels.toml` — Declarative model specs, precision contract, and SHA-256 pinned dual-target kernel build manifest.
- `kernels/cuda/` — `qwen4_core.cu`, `qwen4_gdn.cu`, `qwen4_qsa.cu`, `qwen4_moe.cu`, `qwen4_dflash2.cu`.
- `kernels/cpu/` — `qwen4_moe_common.h`, `qwen4_moe_cpu.c` (112-byte `KazeCpuCtx`, single-copy NVFP4 weights, AVX-512/AVX2/scalar deterministic reductions).
- `scripts/` — `build.py`, `gen.py`, `check.py`, `pack.py`, `emit_op_specs.py`.
- `workloads/`, `results/` — `serve.toml` / `guard.toml` benchmark suites and archived benchmark/roofline/GSM8K receipts.
- `tests/` — `unit/` (L0), `invariants/` (L1), `e2e/` (L2 GSM8K & server evaluation).

## License

Apache-2.0 — see [LICENSE](LICENSE).
