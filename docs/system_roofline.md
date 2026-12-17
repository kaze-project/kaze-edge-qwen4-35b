# RTX 4090 (24GB) Four-Engine System Roofline & Operator SOL Analysis

This document records the calibrated hardware ceilings, byte/FLOP budgets, and Speed-of-Light (SOL) convergence of `kern-edge-qwen4-35b` (`master`, kernels `69a8d32`, runtime `kern-edge@638467d`) on a single **NVIDIA RTX 4090 (24 GiB, `sm_89`)**.

![RTX 4090 System Roofline and Speed-of-Light Convergence](charts/01_system_roofline.png)

**Bottom line:** Every decode and speculative-decode regime from `1K` to `1M` context (`B = 1` through `B = 4`) is now memory-bandwidth saturated against the calibrated RTX 4090 GDDR6X ceiling (`81.4%–84.1%` SOL at `B = 1`, `96.2%–97.4%` `CLOSED` at `B = 4`, and `110.8%–112.6%` vs. static `K = 8` floor under adaptive `m*`). Further single-stream decode gains require changing weight precision (fewer bytes per token) rather than kernel micro-tuning. The only remaining compute headroom is prefill (`37.8%–45.7%` of dense `BF16` peak), bounded by `sm_89` software `NVFP4 → BF16` dequantization and small per-expert `M_e = 64` grouped GEMM tiles.

---

## 1. Calibrated Hardware Ceilings

Measured on the target machine via `kern-edge calibrate` and `calibrate_gpu.py` with unlocked clocks (450 W TDP cap, sustained burn `2,685 MHz`, `throttle = 0.865`):

| Engine / Resource | Metric | Practical Ceiling |
| :--- | :--- | ---: |
| **GPU VRAM (GDDR6X)** | Cold-L2 100% Read / 50:50 R+W / 100% Write | `905.88 / 878.59 / 957.68 GB/s` |
| **GPU L2 Cache (72 MiB)** | Warm read (16–64 MiB working set) | `4,416–4,448 GB/s` |
| **Tensor Core (`cuBLASLt` BF16)** | `M = 64 / 128 / 256 / 512 / 2048 / 8192` | `36.8 / 66.3 / 125.2 / 149.8 / 170.5 / 173.2 TFLOPS` |
| **Tensor Core (`cuBLASLt` FP8)** | `M = 64 / 128 / 256 / 512 / 2048 / 8192` | `63.6 / 122.6 / 210.7 / 294.3 / 318.1 / 338.6 TFLOPS` |
| **Launch Overhead** | Eager kernel launch / CUDA Graph node | `2.256 µs / 0.528 µs` |
| **PCIe Gen4 ×16** | Solo / overlapped H2D | `25.3 / 25.3 GB/s` |
| **Host DRAM (`Xeon 4310`)** | GPU-local NUMA / all-NUMA aggregate | `27.3 / 52.0 GB/s` |
| **Host CPU (`avx512_vnni`)** | GPU-local 6-core overlapped streaming | `22.7 GB/s` |
| **NVMe (`O_DIRECT`)** | Sequential read (`ssd_ro` overflow) | `4.5 GB/s` |
| **Offload Split** | Analytical `frac_q16*` / observed 24 GiB steady state | `34543` (`52.7%` GPU) / **`65536` (`100%` GPU, `0 B` spill)** |

---

## 2. Model Byte Budget & Physical Bounds

### 2.1 `M = 1` Active Weight Reads (~2,958 MB / token)

With load-time `q8_0_b128` derivation (`bf16` block-128 scales on `gdn`, `qsa`, `shared`, `hc`, `lm_head`) and `NVFP4` routed experts (`1,769,472 B` each):

| Subsystem | Runtime Precision | Active Read / Token | Share |
| :--- | :--- | ---: | ---: |
| 30L GDN (`in_all`, `out_proj`, conv) | `q8_0_b128` (`bf16` scales) + `bf16` | `1,028 MB` | `34.7%` |
| 40L × 8 Routed MoE (`320` experts) | `NVFP4` (E2M1 + block-16 FP8 scales) | `566 MB` | `19.1%` |
| Target `lm_head` (`248,320 × 2,048`) | `q8_0_b128` (`bf16` scales) | `517 MB` | `17.4%` |
| 40L + Final HyperConnections | `q8_0_b128` (`bf16` scales) + `bf16` | `345 MB` | `11.6%` |
| 10L QSA (`qkv_idx`, `o_proj`) | `q8_0_b128` (`bf16` scales) | `290 MB` | `9.8%` |
| 40L Shared Expert + Router | `q8_0_b128` + `bf16` router | `170 MB` | `5.7%` |
| 1L PLE Projections (`key`, `value`) | `bf16` | `42 MB` | `1.4%` |
| **Total Active Weights** | — | **`~2,958 MB`** | **`100%`** |

- At `905.9 GB/s`, pure weight reads establish a `3.27 ms` floor; adding activation R/W, 30L FP32 GDN state (`60 MiB`), and KV/indexer reads raises the full `M = 1` floor to **`3.85–3.87 ms`** (`~258 tok/s`).
- Measured `M = 1` runs in **`4.52 ms`** (`default.json`, `221.2 tok/s`, `85.1%` SOL; `spec_decode`: `4.57 ms`, `84.1%` SOL) at `1K` and **`4.70 ms`** (`212.8 tok/s`, `82.3%` SOL) at `32K`. The remaining `0.67–0.83 ms` is inter-kernel launch/drain overhead across the 40-layer graph; amortizing it at **`B = 4`** reaches **`96.2%–97.4%` SOL (`618–636 tok/s`, `0.16–0.25 ms` from the byte floor)**.

### 2.2 Why Adaptive Verify ($m^* \in \{1..8\}$) Beats the Static `K = 8` Floor

In a 256-expert top-8 MoE, verifying $m$ tokens touches $E(m) = 256(1 - (248/256)^m)$ distinct experts per layer: `8.0` at `m = 1` (`0.57 GB`), `30.5` at `m = 4` (`2.16 GB`), and `57.4` at `m = 8` (`4.06 GB`, `4.49 ms` at `905.9 GB/s` — over half the entire `spec_decode` floor).

Computing the optimal verify cutoff $m^*$ inside the draft selector (`d_active_k`) and passing it directly to all 40 target layers inside one CUDA Graph skips wasted expert reads with zero host sync:
- **`T = 0` (greedy)**: Maximizes $E_{\text{acc}}(m) / T_{\text{step}}(m)$ against the calibrated RTX 4090 step curve `kStepMs[1..8] = {5.50, 5.95, 6.15, 6.32, 6.48, 6.62, 6.76, 6.90} ms`.
- **`T > 0` (stochastic)**: Uses a strictly causal Renewal-Reward stopping rule ($\prod_{i<l} q_i(d_i)\sum_c q_l(c)^2 \ge 0.35$, $k_{\min}=2$, $m^*\ge 3$) that never inspects the realized token $d_l$, preserving the exact target distribution under rejection sampling.

### 2.3 Why Prefill Reads `38%–46%` Against the Level-1 `BF16` Floor

Level-1 `op_specs.json` scores `prefill_4k` (`24.85 TFLOPs`) against the dense `cuBLASLt BF16` ceiling at `M = 4096` (`171.38 TFLOPS` → `145.01 ms`). Two hardware effects limit achieved throughput (`76.4 TFLOPS`, `325.1 ms`):
1. **`sm_89` lacks native FP4 Tensor Cores**: Routed `NVFP4` MoE prefill GEMMs execute as `W4A16` (register bit-unpack + block-16 FP8 scale → `BF16` MMA), adding ALU dequantization overhead.
2. **Small per-expert `M_e`**: A `2048`-token prefill chunk distributes `M_e ≈ 2048 × 8 / 256 = 64` rows per expert, where even native `cuBLASLt BF16` measures `36.8 TFLOPS` (`66.3 TFLOPS` at `M = 128`).

*(Note: Level-1 flags `prefill_4k` as `DRAM-CONTENTION` only because `emit_op_specs.py` keeps a generic `miss_frac = 0.25` budget; on 24 GiB RTX 4090 with 100% resident experts, observed `pcie_transfer_ms = 0.0 ms` and `cpu_worker_ms = 0.0 ms`.)*

### 2.4 Memory Ledger (24 GiB RTX 4090)

- **Static VRAM**: `3,131.1 MiB` (`default.json`: `2,655.6 MiB`) — includes `q8_0_b128` dense/HC/`lm_head`, `fp8` DFlash2 + zero-extra-VRAM 98K draft head, and `330 MiB` FP8 1M QSA indexer.
- **Unified Elastic VMM (`vram_vmm`)**: `19,284.0 MiB` shared across `expert_cache` (`17,280 MiB` = 10,240/10,240 experts), `q8_0` `kv_cache` (`10.6 KiB/tok`, `144K → 576K`), and `rec_state`. Peak VRAM stays at `22.45 GiB` (`Plain 21.91 GiB`).
- **Host RAM (`VmHWM`)**: `41.8–45.6 GiB` on raw safetensors (`load_ms = 6.55 s` weight load with coalesced reads `99a5f96`; `8.03 s` total cold boot including CUDA init & graph capture), dropping to **`17.7 GiB`** when packed to `.kew` (`FileMmapReadOnly`).

---

## 3. Level-1 Four-Engine Roofline Progression

Evaluated via `system_roofline.py` (`scripts/emit_op_specs.py`, 133 ops, `0 NEEDS-SPEC`) with `--preserve-expert-cache` (`100%` expert residency through `1M` context, `0.01 ms` CUDA Graph sync bubble on all decode/spec steps). Latencies below are scenario medians from `results/bench-optimized.json`; `%SOL` is taken directly from `results/roofline-optimized.txt`.

### 3.1 `workloads/serve.toml` (`spec_decode`, `--synthetic-verify --preserve-expert-cache`)

| Scenario | Phase | Shape | `52e3eab` | `2ab9cf3` | `e285391` | **`638467d`** | `T_GPU` (ms) | `%SOL` | Verdict |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `prefill_4k` | prefill | `B=1, 4K` | 362.0 | 344.3 | 325.2 | **325.1 ms** | 145.0 | `45.7%` | `W4A16` compute |
| `prefill_tail_64k` | prefill | `B=1, 64K` | 512.4 | 405.7 | 393.7 | **393.7 ms** | 148.8 | `37.8%` | `W4A16` compute |
| `decode_b1_ctx32k` | decode | `B=1, 32K` | 5.91 | 5.55 | 4.70 | **4.70 ms** | 3.87 | `82.3%` | `MARGINAL` |
| `decode_b2_ctx32k` | decode | `B=2, 32K` | 6.63 | 6.10 | 5.62 | **5.61 ms** | 4.67 | `83.2%` | `MARGINAL` |
| `decode_b4_ctx32k` | decode | `B=4, 32K` | 7.88 | 7.33 | 6.47 | **6.47 ms** | 6.22 | **`96.2%`** | **`CLOSED`** |
| `spec_ctx4k` | spec | `B=1, 4K` | 11.83 | 10.41 | 6.96 | **6.96 ms** | 7.84* | **`112.6%`** | **`CLOSED`** |
| `spec_ctx32k` | spec | `B=1, 32K` | 12.91 | 10.63 | 7.08 | **7.09 ms** | 7.85* | **`110.8%`** | **`CLOSED`** |
| `spec_ctx128k` | spec | `B=1, 128K` | 11.57 | 9.70 | 7.10 | **7.09 ms** | 7.89* | **`111.2%`** | **`CLOSED`** |
| `spec_ctx1m` | spec | `B=1, 1M` | 13.19 | 10.28 | 9.72 | **7.36 ms** | 8.22* | **`111.6%`** | **`CLOSED`** |

*Weighted score: `420.4 (52e3eab) → 491.2 (2ab9cf3) → 626.2 (638467d)` (`+49.0%`). \*Static full-`K = 8` analytical floor; adaptive `m*` executes fewer rows in-graph.*

### 3.2 `workloads/guard.toml` (`--preserve-expert-cache`)

| Scenario | Shape | `52e3eab` | `2ab9cf3` | `638467d` (`default`) | **`638467d` (`spec`)** | `T_GPU` (ms) | `%SOL` (`spec`) | Verdict |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `guard_prefill_256` | `B=1, 256` | 39.21 | 38.45 | 38.44 ms | **38.62 ms** | 27.57 | `71.4%` | `MARGINAL` |
| `guard_decode_ctx1k` | `B=1, 1K` | 6.40 | 6.08 | 4.52 ms (`221.2 t/s`) | **4.57 ms** | 3.85 | `84.1%` | `MARGINAL` |
| `guard_decode_b4_ctx4k` | `B=4, 4K` | 8.48 | 8.04 | 6.29 ms (`636.3 t/s`) | **6.34 ms** | 6.18 | **`97.4%`** | **`CLOSED`** |
| `guard_decode_ctx128k` | `B=1, 128K` | 5.98 | 5.52 | 4.74 ms (`211.0 t/s`) | **4.79 ms** | 3.90 | `81.4%` | `MARGINAL` |
| `guard_decode_ctx1m` | `B=1, 1M` | 7.67 | 5.93 | 5.12 ms (`195.4 t/s`) | **5.17 ms** | 4.24 | `82.1%` | `MARGINAL` |

*Weighted score: `389.4 (spec)` / `393.1 (default)` (`+32%–33%` vs. `52e3eab`). `default` trims an extra `~0.05 ms` (`85.1%` SOL at `1K`, `98.2%` at `B = 4`). With `--preserve-expert-cache`, `1M` expert residency stays at `100.0%` (`17,280 MiB`), cutting `spec_ctx1m` by `-24.2%` (`9.72 → 7.36 ms`) and `guard_decode_ctx1m` by `-15.0%` (`6.07 → 5.17 ms`) vs. `e285391`.*

---

## 4. Level-2 Kernel Convergence (NCU & `nsys`)

All 5 `.cubin` modules compile with **`0 B STACK / 0 B LOCAL`** spills (`cuobjdump -res-usage`) and pass L0 unit tests (`memcheck` & `synccheck` 0 errors), L1 invariants (`5/5`), and Frozen Logits (`100% top-1`, `cos = 0.9981`).

| Subsystem | Before (`52e3eab`) | Final (`69a8d32 / 638467d`) | Key Mechanism |
| :--- | :--- | :--- | :--- |
| Dense `q8_0_b128` (`GDN`/`QSA`/`lm_head`) | 64B-strided (`71.7%` DRAM) | `bf16` scales (`-34 MB/step`), `m1_tn_r1` (`95%` SOL), `lm_head` **`924 GB/s`** | Register-only `M=1` streaming GEMV (`REG:47`) |
| HyperConnections (`40L`) | `BF16` (`4.32 MB`/call) | Fused `hc_norm_down_silu_inj_m1` + `hc_up_mix_m1` (`Grid=1024`) | `-81` `hc_norm_4x` launches + `bf16` scales |
| `out_proj_hc_combine` | `25.6 KB` SMEM (`12.40 µs`) | Zero-SMEM register reduction (`REG:55, STACK:0`, **`10.91 µs`**) | Eliminated SMEM bank conflicts |
| MoE Router + Plan (`40L`) | Separate `gemv` + 1-CTA LRU (`395 µs`) | Fused `moe_router_topk_plan_{m1,ak}` (`Grid=128`, 100%-resident bypass) | `-89 µs/step`, overlapped with Lane-1 shared MoE |
| MoE Routed `NVFP4` | 1 CTA/SM + separate `uva_fill` & `combine` | Inline UVA cold fetch + fused `down_combine` + MMA `M=2..8` + `prewarm` | `-40` `combine` & separate `uva_fill` launches |
| GDN Recurrence (`30L`) | `Grid=32` (`30.5%` SOL) + separate norm | 256-CTA `gdn_recurrence_vsplit_f32_gated_ak` | `-30` norm launches (`-62 µs`), saturates 128 SMs |
| QSA Short Context (`<=2048`) | Always runs 3 indexer kernels/layer | `max_ctx=2048` bucket skips 30 indexer launches + single-warp writeback | `-38.4 µs/step` on short decode & prefill |
| DFlash2 + Adaptive `m*` | Fixed `K=8`, `64K` draft head | Causal Renewal-Reward `T>0` (`tau=0.35, kmin=2`) + zero-VRAM `98K` head | `+8.7 tok/s` `T=0`, lossless `T=1.0` `484 tok/s` |
| Runtime & VMM (`638467d`) | Full `stage_fill`, `RadixTree` clone, uncoalesced reads | Deduped `stage_fill`, zero-clone KV pool, `-35 ms` short TTFT fix, coalesced shard reads | `load_ms 8.9 → 6.5 s`, short TTFT `65 → 26 ms` |

---

## 5. Practical Takeaways

- **Decode is hardware-bound (`CLOSED`)**: `B = 1` sits at `81–84%` SOL across `1K–1M`, and `B = 4` reaches `96.2%–97.4%` SOL. Additional `M = 1` gains beyond `~225 tok/s` require smaller dense weight formats (e.g., `fp8` vs. `q8_0_b128`), not further kernel tuning.
- **Serving vs. 1M VMM policy**: Use default `preserve_expert_cache = false` for `<= 512K` live `serve` (keeping `q8_0` KV resident in VRAM avoids random PCIe UVA KV reads on QSA Top-512), and pass `--preserve-expert-cache` for `> 576K–1M` workloads where KV spills to DRAM regardless (see [llm_serving_bench_comparison.md](llm_serving_bench_comparison.md#34-preserve-expert-cache-ab-trade-off)).
- **Prefill ceiling**: Real gains past `10.6K tok/s` (`32K`) / `12.6K tok/s` (`4K` bench) on `NVFP4` MoE require native FP4 Tensor Cores (`sm_100` / `sm_120`).
