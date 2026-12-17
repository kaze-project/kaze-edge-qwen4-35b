# RTX 4090 (24GB) Single-Stream (`bs = 1`) NVFP4 Engine Comparison

Head-to-head black-box OpenAI HTTP/SSE comparison of **`kern-edge-qwen4-35b`** (`master`, kernels `69a8d32`, runtime `kern-edge@638467d`) against **`qwengine`**, **`SmallTide`**, and **`Extensa`** on a single **NVIDIA RTX 4090 (24 GiB, `sm_89`, 450 W)** using identical on-disk `Qwen4-35B-A3B-NVFP4` + `DFlash2` safetensors checkpoints (zero re-downloads, zero GGUF conversion).

For hardware ceilings and operator-level SOL analysis, see [system_roofline.md](system_roofline.md).

---

## 1. Benchmark Setup & Parity Checks

- **Hardware**: RTX 4090 24 GiB (450 W cap, Driver `620.70.10`, CUDA `13.5.79`) · Dual Xeon Silver 4310 (48T, `avx512_vnni`) · 1 TiB RAM.
- **Isolation**: One engine running at a time behind `flock /tmp/kern-edge-gpu0.lock`; idle VRAM verified at `1.0 MiB` before every launch.
- **Suites**: `Francesco/llm-serving-bench@v3.3` (`short` 60 + `code` 20 + `agent` 3×8 turns + `long` `4K/8K/16K/32K/224K/512K`, `repeat = 3` up to `32K`, cache-busted cold prefills, `bs = 1`) + `GSM8K-200` (`--mode server --chat --temperature 0 --max-tokens 8192`).
- **Prompt & Thinking Parity**: All four engines use official `reasoning_effort = high` (`<think>` split into `reasoning_content`; `Extensa` passed `--effort high` to override its `low` default). All four returned identical `prompt_tokens = 41` on the SSE probe, `4,310` tokens on the 4K warmup, and agreed within `3.7%` total output tokens across the 104 `T = 0` requests (`20,445–21,197` tokens).

| Engine | Commit | Dense / Draft Precision | KV Cache & Context Cap | PLE `19.1 GiB` Strategy | Notes |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`kern-edge`** | `3422bfe` / `638467d` | `q8_0_b128` (`bf16` scales) / `fp8` + 98K head | `q8_0` (`k8v8`), elastic `144K→576K` VRAM + DRAM (`1M` cap; `768K` configured) | Read-only `mmap` + `MADV_RANDOM` + coalesced reads | Causal Renewal-Reward `m*`; default `preserve_expert_cache=false` |
| **`qwengine`** | `c1a62a3` | `fp8` / `fp8` + host codebook | `k8v8` static VRAM (`256K` cap, `--prefill-chunk 512`) | OS page-cache `mmap` | `--spec dflash`; built-in `DRAFT_SHAPE=0.6/0.9` at `T=1.0` |
| **`SmallTide`** | `1eeb36b` | `fp8` / `fp8` + RAM codebook | Elastic `fp8` (`32K→1M`, cold experts → `10 GiB` pinned RAM) | Direct read + `256 MiB` LRU | Local `.stide` expert pack (`13.16 s` one-time) |
| **`Extensa`** | `bcb1ff3` | `Q6_32` / `Q6_32` | Elastic `int8` (`1M` cap, VRAM → RAM → NVMe) | `io_uring O_DIRECT` + `64 MiB` cache | `EXTENSA_TREE_SPEC=0` (pure DFlash2); `Tree=1` ref: `291.1` vs `287.6` |

---

## 2. Vertical Evolution of `kern-edge-qwen4-35b`

| Metric (`RTX 4090 24GB`, `bs = 1`) | S1: Initial Serve (`ac69b7f`) | S2: Prefix Pool & GPU Sampling (`ed90293`) | S3: Kernel Overhaul & Coalesced Load (`3422bfe / 638467d`) | Net Gain |
| :--- | :---: | :---: | :---: | :---: |
| Plain `M=1` (`short+code`, `T=0`) | `126.2` | `177.5` | **`221.0 tok/s`** | `+75.1%` |
| DFlash2 `T=0` (`short+code`) | `122.1` (`0.97×`) | `388.8` (`2.19×`) | **`493.5 tok/s` (`2.23×`)** | `4.04×` |
| DFlash2 `T=1.0` (`short+code`) | `37.1` (`0.29×`) | `383.2` (`2.16×`) | **`484.4 tok/s` (`2.19×`)** | `13.06×` |
| Short Cold TTFT (`qa` / `mt_bench`) | `95 / 105 ms` | `65 / 75 ms` | **`26 / 30 ms`** | `3.6×` faster |
| Cold Prefill (`32K` / `224K` / `512K`) | `7.7K / 1.3K / 0.9K` | `9.7K / 7.0K / 2.7K` | **`10.6K / 7.7K / 4.55K tok/s`** | `1.4× / 5.7× / 4.8×` |
| 512K Depth Decode & Follow-Up TTFT | `89.4 t/s` · `578.9 s` | `215.3 t/s` · `0.162 s` | **`408.3 t/s` · `0.147 s`** | `4.6×` / `3,900×` |
| GSM8K-200 (`T=0`, `max_tokens=8192`) | `99.5%` @ `91.4 t/s` | `98.5%` @ `493.2 t/s` | **`98.5%` @ `646.2 t/s`** (`85.5 s`) | `7.07×` speed |
| Cold Boot Ready (`DFlash2` / `Plain`) | `17.30 / 15.05 s` | `12.80 / 12.79 s` | **`8.03 / 7.78 s`** | `-53.6%` |

---

## 3. Head-to-Head Comparison

### 3.1 Single-Stream Decode & GSM8K-200 Quality

![Single-Stream Decode Throughput and GSM8K-200 Verification](charts/02_decode_and_gsm8k.png)

| Engine & Mode (`tok/s`) | `mt_bench` | `translation` | `summarization` | `qa` | `math` | `rag` | `short` | `HumanEval` | **`short+code`** | `agent` | **All-104** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`kern-edge`** · Plain `M=1` | 220.7 | 222.5 | 220.1 | 221.0 | 221.7 | 219.9 | 220.8 | 221.9 | 221.0 | 215.7 | 220.1 |
| **`kern-edge`** · DFlash2 (`T=0`) | **396.8** | **499.3** | **445.6** | **366.5** | **737.4** | **472.5** | **451.5** | **758.4** | **493.5** | **398.6** | **475.0** |
| **`kern-edge`** · DFlash2 (`T=1.0`) | 370.1 | 472.2 | **453.7** | **356.4** | **721.4** | **460.0** | **438.5** | **822.2** | **484.4** | **378.1** | **460.7** |
| **`qwengine`** · Plain `M=1` | **223.6** | **225.3** | **223.5** | **224.1** | **225.4** | **223.6** | **224.1** | **225.8** | **224.5** | **218.8** | **223.6** |
| **`qwengine`** · DFlash2 (`T=0`) | 329.2 | 430.5 | 399.9 | 305.9 | 691.6 | 395.8 | 388.2 | 722.5 | 428.5 | 349.3 | 414.3 |
| **`qwengine`** · DFlash2 (`T=1.0`) | **377.8** | **492.6** | 422.6 | 347.8 | 695.9 | 431.1 | 429.8 | 704.4 | 472.5 | 376.8 | 453.0 |
| **`SmallTide`** · Plain `M=1` | 180.8 | 183.2 | 181.8 | 183.1 | 182.9 | 181.2 | 182.1 | 185.1 | 182.7 | 167.9 | 180.2 |
| **`SmallTide`** · DFlash2 (`T=0`) | 241.6 | 314.6 | 287.1 | 229.8 | 493.0 | 303.3 | 287.5 | 524.8 | 316.6 | 241.9 | 301.0 |
| **`SmallTide`** · DFlash2 (`T=1.0`) | 211.4 | 301.2 | 252.6 | 197.7 | 470.3 | 249.3 | 253.3 | 454.5 | 280.5 | 192.6 | 260.4 |
| **`Extensa`** · Plain `M=1` | 147.4 | 148.5 | 147.5 | 147.7 | 148.5 | 147.5 | 147.8 | 149.1 | 148.1 | 141.4 | 146.9 |
| **`Extensa`** · DFlash2 (`T=0`) | 234.1 | 284.6 | 261.2 | 215.0 | 366.1 | 267.6 | 260.1 | 508.0 | 287.6 | 229.7 | 275.1 |
| **`Extensa`** · DFlash2 (`T=1.0`) | 220.0 | 267.5 | 250.0 | 199.4 | 379.0 | 268.0 | 249.1 | 403.6 | 270.3 | 195.1 | 253.8 |

- On Plain `M = 1`, `qwengine` (`fp8` dense) is `1.6%` (`0.07 ms/tok`) ahead of `kern-edge` (`q8_0_b128` dense).
- Under DFlash2, `kern-edge` achieves a higher speculative gain (`2.23×` at `T = 0`, `2.19×` at `T = 1.0`), finishing ahead on both `T = 0` (`493.5` vs. `428.5 tok/s`, `+15.2%`) and `T = 1.0` (`484.4` vs. `472.5`, All-104 `460.7` vs. `453.0`).
- On `GSM8K-200`, all four engines clear `98.5%` exact match (`qwengine` & `SmallTide` `99.0%`, `kern-edge` & `Extensa` `98.5%` with `200/200` extraction); `kern-edge` completes fastest at **`646.2 tok/s`** (`85.5 s` vs. `qwengine` `100.6 s`).

### 3.2 Long-Context Scaling (`4K → 512K`)

![Long-Context Prefill and Deep Decode Scaling](charts/03_long_context_scaling.png)

| Window (`prompt_tokens`) | Metric (`DFlash2 T=0`) | **`kern-edge`** (`1M` cap; `768K` cfg) | **`qwengine`** (`256K`) | **`SmallTide`** (`1M`) | **`Extensa`** (`1M`) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **4K** (`2,055`, 3 runs) | Cold Prefill / Depth Decode (`tok/s`) | **`8,072` / `449.4`** | `6,760` / `346.8` | `2,885` / `235.8` | `2,531` / `229.2` |
| **8K** (`6,168`, 3 runs) | Cold Prefill / Depth Decode (`tok/s`) | **`9,922` / `454.8`** | `6,793` / `391.9` | `3,385` / `288.2` | `4,296` / `233.7` |
| **16K** (`13,520`, 3 runs) | Cold Prefill / Depth Decode (`tok/s`) | **`10,554` / `424.5`** | `6,823` / `373.9` | `3,493` / `290.1` | `4,858` / `247.8` |
| **32K** (`29,380`, 3 runs) | Cold Prefill / Depth Decode (`tok/s`) | **`10,624` / `491.4`** | `6,837` / `464.3` | `3,511` / `282.3` | `5,172` / `241.9` |
| **224K** (`242,523`, 1 run) | Cold Prefill / Depth Decode (`tok/s`) | **`7,656` / `476.7`** | `6,757` / `399.5` | `1,889` / `221.6` | `5,635` / `193.9` |
| **512K** (`544,345`, 1 run) | Cold Prefill / Depth Decode (`tok/s`) | **`4,551` / `408.3`** (`B ok`) | *N/A* | `1,528` / `125.0` (`B ok`) | `4,341` / `347.0` (`B ok`) |

### 3.3 Interactive TTFT, Memory Footprint & Cold Boot

![Interactive TTFT Latency and Resource Profile](charts/04_ttft_and_footprint.png)

| Engine | Short TTFT (`qa / mt`) | Follow-Up TTFT (`Agent / 224K / 512K`) | Peak VRAM (`DFlash2 / Plain`) | Peak Host RSS (`VmHWM`) | Cold Boot (`DFlash2 / Plain`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`kern-edge`** | **`26 / 30 ms`** | **`136 ms / 105 ms / 147 ms`** | **`22.45 / 21.91 GiB`** | `45.6 GiB` raw (`17.7 GiB` `.kew`) | `8.03 / 7.78 s` |
| **`qwengine`** | `28 / 33 ms` | `238 ms / 226 ms` / *N/A* | `22.88 / 22.45 GiB` | `21.7 GiB` | `7.84 / 7.59 s` |
| **`SmallTide`** | `50 / 58 ms` | `303 ms / 247 ms / 321 ms` | `22.65 / 21.16 GiB` | **`12.7 GiB`** | `15.29 / 13.04 s` |
| **`Extensa`** | `79 / 159 ms` | `790 ms / 41.7 s / 125.8 s` | `23.51 / 23.51 GiB` | `20.9 GiB` | **`6.53 / 6.28 s`** |

### 3.4 Preserve-Expert-Cache A/B Trade-Off

`kern-edge@638467d` adds `--preserve-expert-cache` (default `false`), which spills KV pages to host DRAM before shrinking `expert_cache`. Controlled A/B testing on the same binary shows two distinct regimes:

| Workload (`kern-edge@638467d`) | Default (`false`, best `<= 512K` serve) | `--preserve-expert-cache` (`true`, best `> 576K–1M`) | Cause |
| :--- | :---: | :---: | :--- |
| `bench` `spec_ctx1m` / `guard_decode_ctx1m` | `9.72 ms` / `6.07 ms` (`73.4%` exp) | **`7.36 ms (+32%)` / `5.17 ms (+18%)`** (`100%` exp) | At `1M`, KV exceeds the `576K` VRAM cap anyway; preserving `100%` experts avoids cold UVA fetches |
| Live `serve` `224K` Prefill / Decode | **`7,656` / `476.7 tok/s`** | `4,180` / `379.3 tok/s` (`-45% / -20%`) | Real QSA Top-512 attends heavily to tail KV (`> 144K`), turning spilled tail pages into random PCIe reads |
| Live `serve` `512K` Prefill / Decode | **`4,551` / `408.3 tok/s`** (`76.1%` exp) | `2,372` / `297.1 tok/s` (`-48% / -27%`, `100%` exp) | Contiguous `1.73 MB` UVA cold expert bursts amortized over 2048-token chunks beat random DRAM KV reads |
| Live `serve` Peak Host RSS | **`45.6 GiB`** | `50.9 GiB` (`+5.3 GiB`) | Early DRAM overflow pins `~397K` host-backed KV tokens (`~24.8K` pages) |

### 3.5 Trade-Off Summary

- **`kern-edge`**: Fastest on DFlash2 (`T = 0` & `T = 1.0`), HumanEval, Agent, GSM8K-200 E2E speed, all cold prefill and deep-decode windows (`4K–512K`), all short and follow-up TTFTs, and lowest peak VRAM (`22.45 GiB`). Trade-offs: raw-safetensors host RSS peaks at `45.6 GiB` (reduced to `17.7 GiB` via `.kew` `FileMmapReadOnly`), and Plain `M = 1` trails `qwengine` by `1.6%`.
- **`qwengine`**: Highest Plain `M = 1` (`224.5 tok/s`), tied highest GSM8K-200 accuracy (`99.0%`), low RSS (`21.7 GiB`), and `7.84 s` boot; capped at `256K` context.
- **`SmallTide`**: Lowest host RSS (`12.7 GiB`), tied highest GSM8K-200 accuracy (`99.0%`), and `1M` elastic context with `0.32 s` 512K follow-up; slower decode and prefill.
- **`Extensa`**: Fastest cold boot (`6.53 s`) and strong `512K` cold prefill/decode (`4,341 / 347 tok/s`); slower short-context decode and no long-context RAM prefix cache (`41.7 s / 125.8 s` follow-up TTFT at `224K / 512K`).

---

## 4. Reproducibility

```bash
export MODEL_DIR="/path/to/Qwen4-35B-A3B-NVFP4"
export DRAFT_DIR="/path/to/Qwen4-35B-A3B-Dflash2"
export BENCH_CACHE="/path/to/llm-serving-bench"  # Francesco/llm-serving-bench@v3.3

# 1. Start kern-edge server (add --preserve-expert-cache for >576K-1M workloads)
flock /tmp/kern-edge-gpu0.lock kern-edge serve \
  --target spec_decode --kv-backing-pages 32768 --host 127.0.0.1 --port 8101

# 2. Run llm-serving-bench v3.3 (T=0 4K-512K, then T=1.0 short)
python3 "$BENCH_CACHE/bench.py" --url http://127.0.0.1:8101/v1 --cache "$BENCH_CACHE" \
  --temperature 0 --repeat 3 --repeat-long 1 --windows 4K,8K,16K,32K,224K,512K --out dflash2_t0_full.json
python3 "$BENCH_CACHE/bench.py" --url http://127.0.0.1:8101/v1 --cache "$BENCH_CACHE" \
  --short-only --temperature 1.0 --out dflash2_t1_short.json

# 3. Run GSM8K-200 verification
.venv/bin/python tests/e2e/run_eval.py --mode server --url http://127.0.0.1:8101 \
  --model qwen4-35b-a3b-nvfp4 --dataset /path/to/gsm8k --chat --temperature 0 --max-tokens 8192 --limit 200 \
  --out dflash2_gsm8k200.json
```
