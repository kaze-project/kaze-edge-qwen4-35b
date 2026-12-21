#!/usr/bin/env python3
"""L0 operator unit tests for Qwen4-35B-A3B-NVFP4 dual-target GPU (.cubin) and CPU (cpu_cabi .so) kernels.

Validates every custom kernel against exact pure-NumPy FP32/FP64 reference math:
  - Track CPU (`--cpu-only`, zero GPU lock):
      `kaze_cpu_qwen4_moe_nvfp4` via live 112-byte `KazeCpuCtx` (AVX-512F single-copy NVFP4,
      multi-worker `parallel_steal`/`parallel_for`, 64B `thread_scratch`, 20x bit-exact determinism,
      and negative ABI checks).
  - Track GPU (`--sanitize` + `compute-sanitizer --tool synccheck`):
      `qwen4_core.cubin`, `qwen4_gdn.cubin`, `qwen4_qsa.cubin`, `qwen4_moe.cubin`
      (exact math parity, chunk invariance, sparse QSA top-512, LRU/VMM shrink, null-slot immutability,
      cross-target GPU==CPU NVFP4 MoE equivalence, and 20x bit-exact replay determinism).
"""

from __future__ import annotations

import argparse
import ctypes
from pathlib import Path
import struct
import sys

import ml_dtypes
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))

from harness import CpuAbiRunner, CudaDriver, run_compute_sanitizer  # noqa: E402

HIDDEN = 2048
HC_COUNT = 4
HC_HIDDEN = HIDDEN * HC_COUNT
HC_LOWRANK = 256
MOE_INTER = 512
NUM_EXPERTS = 256
TOP_K = 8
MAX_TOKENS = 2048
MAX_ASSIGN = MAX_TOKENS * TOP_K
CPU_PLAN_BYTES = 217152
GPU_PLAN_BYTES = 219200
EXPERT_W_BYTES = 1572864
EXPERT_S_BYTES = 196608
EXPERT_BYTES = EXPERT_W_BYTES + EXPERT_S_BYTES
OFF_GATE_W = 0
OFF_UP_W = 524288
OFF_DOWN_W = 1048576
OFF_GATE_S = 1572864
OFF_UP_S = 1638400
OFF_DOWN_S = 1703936
EOS_TOKEN = 248044

NVFP4_LUT = np.array(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=np.float32,
)


def discover_kernels_dir(explicit: Path | None = None) -> Path:
    if explicit is not None:
        return explicit
    kroot = ROOT / "artifacts" / "kernels"
    if kroot.is_dir():
        dirs = sorted(p for p in kroot.iterdir() if p.is_dir())
        for d in dirs:
            if (d / "qwen4_moe_cpu.so").is_file() and (d / "qwen4_core.cubin").is_file():
                return d
    raise FileNotFoundError("Compiled kernels not found under artifacts/kernels/<arch>-<isa>/; run scripts/build.py.")


def f32_to_bf16_u16(arr: np.ndarray) -> np.ndarray:
    a = np.ascontiguousarray(arr, dtype=np.float32)
    u32 = a.view(np.uint32)
    lsb = (u32 >> 16) & np.uint32(1)
    rounded = u32 + np.uint32(0x7FFF) + lsb
    return (rounded >> 16).astype(np.uint16)


def bf16_u16_to_f32(u16: np.ndarray) -> np.ndarray:
    return (np.ascontiguousarray(u16, dtype=np.uint16).astype(np.uint32) << 16).view(np.float32)


def round_bf16(arr: np.ndarray) -> np.ndarray:
    return bf16_u16_to_f32(f32_to_bf16_u16(arr))


def sigmoid(x: np.ndarray) -> np.ndarray:
    return (1.0 / (1.0 + np.exp(-x.astype(np.float64)))).astype(np.float32)


def silu(x: np.ndarray) -> np.ndarray:
    x64 = x.astype(np.float64)
    return (x64 / (1.0 + np.exp(-x64))).astype(np.float32)


def rms_norm_gemma(x: np.ndarray, w: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    x64 = x.astype(np.float64)
    inv = 1.0 / np.sqrt(np.mean(x64 * x64, axis=-1, keepdims=True) + eps)
    return (x64 * inv * (1.0 + w.astype(np.float64))).astype(np.float32)


def dequant_nvfp4(w_u8: np.ndarray, s_u8: np.ndarray, s2: float) -> np.ndarray:
    lo = NVFP4_LUT[w_u8 & 0x0F]
    hi = NVFP4_LUT[(w_u8 >> 4) & 0x0F]
    unpacked = np.empty((w_u8.shape[0], w_u8.shape[1] * 2), dtype=np.float32)
    unpacked[:, 0::2] = lo
    unpacked[:, 1::2] = hi
    sc = s_u8.view(ml_dtypes.float8_e4m3fn).astype(np.float32)
    return unpacked * np.repeat(sc, 16, axis=1) * np.float32(s2)


def make_synthetic_expert_blob(rng: np.random.Generator) -> tuple[bytes, bytes, np.ndarray, dict[str, np.ndarray]]:
    """Build synthetic split NVFP4 expert U8 weights (1,572,864 B) + FP8 scales (196,608 B) + scale2 + FP32 refs."""
    # Valid FP8 E4M3FN positive scales avoiding NaN (0x7F/0xFF)
    valid_fp8_u8 = np.arange(0x18, 0x58, dtype=np.uint8)
    gw = rng.integers(0, 256, size=(MOE_INTER, HIDDEN // 2), dtype=np.uint8)
    gs = rng.choice(valid_fp8_u8, size=(MOE_INTER, HIDDEN // 16))
    uw = rng.integers(0, 256, size=(MOE_INTER, HIDDEN // 2), dtype=np.uint8)
    us = rng.choice(valid_fp8_u8, size=(MOE_INTER, HIDDEN // 16))
    dw = rng.integers(0, 256, size=(HIDDEN, MOE_INTER // 2), dtype=np.uint8)
    ds = rng.choice(valid_fp8_u8, size=(HIDDEN, MOE_INTER // 16))
    s2 = rng.uniform(0.0005, 0.002, size=(3,)).astype(np.float32)
    w_blob = gw.tobytes() + uw.tobytes() + dw.tobytes()
    s_blob = gs.tobytes() + us.tobytes() + ds.tobytes()
    assert len(w_blob) == EXPERT_W_BYTES and len(s_blob) == EXPERT_S_BYTES
    refs = {
        "gate": dequant_nvfp4(gw, gs, float(s2[0])),
        "up": dequant_nvfp4(uw, us, float(s2[1])),
        "down": dequant_nvfp4(dw, ds, float(s2[2])),
    }
    return w_blob, s_blob, s2, refs


def build_cpu_plan_bytes(
    layer: int,
    tokens: int,
    tasks: list[tuple[int, int, int]],
    tok_ids: list[int],
    topk_slots: list[int],
    tok_weights: list[float],
) -> bytes:
    buf = bytearray(CPU_PLAN_BYTES)
    struct.pack_into("<IIII", buf, 0, layer, tokens, len(tasks), len(tok_ids))
    off = 16
    for i, (eid, a_off, a_cnt) in enumerate(tasks):
        struct.pack_into("<IIII", buf, off + i * 16, eid, a_off, a_cnt, 0)
    off += NUM_EXPERTS * 16
    for i, t in enumerate(tok_ids):
        struct.pack_into("<I", buf, off + i * 4, t)
    off += MAX_ASSIGN * 4
    for i, ks in enumerate(topk_slots):
        struct.pack_into("<I", buf, off + i * 4, ks)
    off += MAX_ASSIGN * 4
    for i, w in enumerate(tok_weights):
        struct.pack_into("<f", buf, off + i * 4, w)
    off += MAX_ASSIGN * 4
    for t, ks in zip(tok_ids, topk_slots):
        buf[off + t * TOP_K + ks] = 1
    return bytes(buf)


# ---------------------------------------------------------------------------
# Track CPU: Pure-CPU 112-byte KazeCpuCtx L0 test (zero GPU lock)
# ---------------------------------------------------------------------------


def test_qwen4_cpu_moe(kernels_dir: Path | None = None) -> None:
    kdir = discover_kernels_dir(kernels_dir)
    so_path = kdir / "qwen4_moe_cpu.so"
    assert so_path.is_file(), f"missing {so_path}"

    rng = np.random.default_rng(42)
    # Allocate compact 1-layer expert table of 256 experts (only populate active experts to keep test fast)
    active_experts = [3, 17, 64, 199]
    experts_w_buf = bytearray(NUM_EXPERTS * EXPERT_W_BYTES)
    experts_s_buf = bytearray(NUM_EXPERTS * EXPERT_S_BYTES)
    scale2_arr = np.zeros((NUM_EXPERTS, 3), dtype=np.float32)
    refs: dict[int, dict[str, np.ndarray]] = {}
    for eid in active_experts:
        w_blob, s_blob, s2, ref = make_synthetic_expert_blob(rng)
        experts_w_buf[eid * EXPERT_W_BYTES : (eid + 1) * EXPERT_W_BYTES] = w_blob
        experts_s_buf[eid * EXPERT_S_BYTES : (eid + 1) * EXPERT_S_BYTES] = s_blob
        scale2_arr[eid] = s2
        refs[eid] = ref

    # Skewed multi-token routing (tokens=3, varying assignments per expert)
    tokens = 3
    x_f32 = round_bf16(rng.normal(0.0, 0.5, size=(tokens, HIDDEN)).astype(np.float32))
    x_u16 = f32_to_bf16_u16(x_f32)

    # Assignments: expert 3 -> tok 0(slot 0), tok 2(slot 1); expert 17 -> tok 0(slot 2);
    #              expert 64 -> tok 1(slot 0), tok 2(slot 3); expert 199 -> tok 0(slot 5), tok 1(slot 7)
    plan_tasks = [(3, 0, 2), (17, 2, 1), (64, 3, 2), (199, 5, 2)]
    tok_idx = [0, 2, 0, 1, 2, 0, 1]
    topk_slot = [0, 1, 2, 0, 3, 5, 7]
    tok_w = [0.35, 0.25, 0.40, 0.60, 0.50, 0.25, 0.40]
    plan_bytes = build_cpu_plan_bytes(0, tokens, plan_tasks, tok_idx, topk_slot, tok_w)

    # Compute pure-NumPy FP64/FP32 reference
    ref_y = np.zeros((tokens, HIDDEN), dtype=np.float32)
    for eid, a_off, a_cnt in plan_tasks:
        w_g = refs[eid]["gate"].astype(np.float64)
        w_u = refs[eid]["up"].astype(np.float64)
        w_d = refs[eid]["down"].astype(np.float64)
        for j in range(a_cnt):
            t = tok_idx[a_off + j]
            rw = tok_w[a_off + j]
            xv = x_f32[t].astype(np.float64)
            g = xv @ w_g.T
            u = xv @ w_u.T
            h = round_bf16((silu(g) * u).astype(np.float32)).astype(np.float64)
            ref_y[t] += ((h @ w_d.T) * rw).astype(np.float32)

    c_experts_w = (ctypes.c_ubyte * len(experts_w_buf)).from_buffer(experts_w_buf)
    c_experts_s = (ctypes.c_ubyte * len(experts_s_buf)).from_buffer(experts_s_buf)
    c_scale2 = np.ascontiguousarray(scale2_arr)
    c_plan = (ctypes.c_ubyte * len(plan_bytes)).from_buffer_copy(plan_bytes)
    c_x = np.ascontiguousarray(x_u16)
    c_inter = np.zeros((MAX_ASSIGN, MOE_INTER), dtype=np.float32)
    c_slot_out = np.zeros((MAX_ASSIGN, HIDDEN), dtype=np.float32)
    c_y = np.zeros((tokens, HIDDEN), dtype=np.float32)

    watch_val = (1 << 32) | tokens
    args_pack = struct.pack(
        "<QQQQQQQQQ",
        ctypes.addressof(c_experts_w),
        ctypes.addressof(c_experts_s),
        c_scale2.ctypes.data,
        ctypes.addressof(c_plan),
        c_x.ctypes.data,
        c_inter.ctypes.data,
        c_slot_out.ctypes.data,
        c_y.ctypes.data,
        watch_val,
    )
    assert len(args_pack) == 72

    with CpuAbiRunner(so_path, num_workers=4, scratch_bytes=65536) as runner:
        ctx = runner.make_ctx(watch_value=watch_val, step_id=1)
        rc = runner.call_op("kaze_cpu_qwen4_moe_nvfp4", args_pack, ctx)
        assert rc == 0, f"kaze_cpu_qwen4_moe_nvfp4 failed rc={rc}"
        max_err = float(np.max(np.abs(c_y - ref_y)))
        assert max_err < 1e-4, f"CPU NVFP4 MoE mismatch: max_err={max_err}"

        # 20x bit-exact multi-worker determinism check
        first_bytes = c_y.tobytes()
        for step in range(2, 22):
            c_y.fill(-999.0)
            ctx_r = runner.make_ctx(watch_value=watch_val, step_id=step)
            assert runner.call_op("kaze_cpu_qwen4_moe_nvfp4", args_pack, ctx_r) == 0
            assert c_y.tobytes() == first_bytes, f"CPU determinism failed at replay {step}"

        # Empty-work check (`num_cpu_experts == 0`)
        empty_plan = build_cpu_plan_bytes(0, tokens, [], [], [], [])
        c_empty = (ctypes.c_ubyte * len(empty_plan)).from_buffer_copy(empty_plan)
        c_y.fill(123.0)
        empty_pack = struct.pack(
            "<QQQQQQQQQ",
            ctypes.addressof(c_experts_w),
            ctypes.addressof(c_experts_s),
            c_scale2.ctypes.data,
            ctypes.addressof(c_empty),
            c_x.ctypes.data,
            c_inter.ctypes.data,
            c_slot_out.ctypes.data,
            c_y.ctypes.data,
            watch_val,
        )
        assert runner.call_op("kaze_cpu_qwen4_moe_nvfp4", empty_pack, ctx) == 0
        assert np.all(c_y == 0.0), "empty CPU plan did not zero io_y"

        # Negative fail-closed ABI checks
        assert runner.call_op("kaze_cpu_qwen4_moe_nvfp4", args_pack, runner.make_ctx(watch_val, abi_version=99)) != 0
        assert runner.call_op("kaze_cpu_qwen4_moe_nvfp4", args_pack, runner.make_ctx(watch_val, struct_size=96)) != 0
        assert runner.call_op("kaze_cpu_qwen4_moe_nvfp4", args_pack, ctx, args_size=32) != 0
        assert runner.call_op("kaze_cpu_qwen4_moe_nvfp4", args_pack, runner.make_ctx(watch_val ^ 1)) != 0

    print(f"L0 CPU NVFP4 MoE (112B KazeCpuCtx, 20x deterministic, ABI checks): PASS (max_err={max_err:.2e})")


# ---------------------------------------------------------------------------
# Track GPU: Pure-Python CUDA Driver L0 tests across all 4 .cubin modules
# ---------------------------------------------------------------------------


_PACK_MIN_SIZES: dict[str, int] = {
    "ple_prepare_nvme_req": 120,
    "ple_dilated_conv_add": 96,
    "gdn_conv1d_silu": 128,
    "gdn_conv1d_silu_prefill": 128,
    "gdn_conv1d_commit_state": 128,
    "gdn_recurrence_f32": 144,
    "gdn_recurrence_vsplit_f32": 144,
    "qsa_qk_norm_rope_cache": 152,
    "qsa_qk_norm_rope_cache_fp8": 152,
    "qsa_qk_norm_rope_cache_q8": 152,
    "qsa_qk_norm_rope_cache_k8v4": 152,
    "qsa_indexer_update_k": 144,
    "qsa_indexer_update_k_fp8": 144,
    "qsa_indexer_score_topk": 136,
    "qsa_indexer_score_topk_chunked": 136,
    "qsa_indexer_score_topk_chunked_fp8": 136,
    "qsa_indexer_score_split": 136,
    "qsa_indexer_score_split_fp8": 136,
    "qsa_indexer_radix_topk": 136,
    "qsa_sparse_gqa_attn_and_gate": 128,
    "qsa_sparse_gqa_attn_mma": 144,
    "qsa_sparse_gqa_attn_mma_fp8": 144,
    "qsa_sparse_gqa_attn_mma_q8": 144,
    "qsa_sparse_gqa_attn_mma_k8v4": 144,
    "qsa_sparse_gqa_prefill_mma": 144,
    "qsa_sparse_gqa_prefill_mma_fp8": 144,
    "qsa_sparse_gqa_prefill_mma_q8": 144,
    "qsa_sparse_gqa_prefill_mma_k8v4": 144,
    "dflash_ctx_kv_store": 104,
    "dflash_commit_qsa_idx_all": 120,
    "dflash_commit_qsa_idx_all_fp8": 120,
}


def launch_pack(
    cu: CudaDriver,
    mod: str,
    entry: str,
    grid: tuple[int, int, int],
    block: tuple[int, int, int],
    pack: bytes,
    extra_args: list | None = None,
) -> None:
    min_sz = _PACK_MIN_SIZES.get(entry, len(pack))
    if len(pack) < min_sz:
        pack = pack + bytes(min_sz - len(pack))
    arg = (ctypes.c_ubyte * len(pack)).from_buffer_copy(pack)
    cu.launch(mod, entry, grid, block, [arg] + (extra_args or []))


def test_gpu_core_ops(cu: CudaDriver, rng: np.random.Generator) -> None:
    # 1. init_rope_table
    max_pos, rope_dim, theta = 64, 64, 10000000.0
    half = rope_dim // 2
    d_cos = cu.alloc(max_pos * half * 4)
    d_sin = cu.alloc(max_pos * half * 4)
    cu.launch(
        "qwen4_core",
        "init_rope_table",
        ((max_pos * half + 255) // 256, 1, 1),
        (256, 1, 1),
        [ctypes.c_uint64(d_cos), ctypes.c_uint64(d_sin), ctypes.c_uint32(max_pos), ctypes.c_uint32(rope_dim), ctypes.c_float(theta)],
    )
    cu.synchronize()
    got_cos = np.frombuffer(cu.copy_dtoh(d_cos, max_pos * half * 4), dtype=np.float32).reshape(max_pos, half)
    got_sin = np.frombuffer(cu.copy_dtoh(d_sin, max_pos * half * 4), dtype=np.float32).reshape(max_pos, half)
    inv_freq = 1.0 / (theta ** (np.arange(0, rope_dim, 2, dtype=np.float64) / rope_dim))
    angles = np.arange(max_pos, dtype=np.float64)[:, None] * inv_freq[None, :]
    assert float(np.max(np.abs(got_cos - np.cos(angles).astype(np.float32)))) < 1e-6
    assert float(np.max(np.abs(got_sin - np.sin(angles).astype(np.float32)))) < 1e-6

    # 2. hc_norm_4x + hc_silu_scale + hc_mix_and_inject_gate + hc_combine
    tokens = 3
    h_in = round_bf16(rng.normal(0.0, 0.7, size=(tokens, HC_HIDDEN)).astype(np.float32))
    hc_w = round_bf16(rng.normal(0.0, 0.3, size=(HC_HIDDEN,)).astype(np.float32))
    mu_in = round_bf16(rng.normal(0.0, 0.5, size=(tokens, HC_HIDDEN)).astype(np.float32))
    inj_w_mat = round_bf16(rng.normal(0.0, 0.05, size=(HC_COUNT, HC_HIDDEN)).astype(np.float32))
    blk_out = round_bf16(rng.normal(0.0, 0.4, size=(tokens, HIDDEN)).astype(np.float32))

    d_h = cu.alloc(h_in.size * 2)
    d_hn = cu.alloc(h_in.size * 2)
    d_w = cu.alloc(hc_w.size * 2)
    d_mu = cu.alloc(mu_in.size * 2)
    d_iw = cu.alloc(inj_w_mat.size * 2)
    d_mix = cu.alloc(tokens * HIDDEN * 2)
    d_inj = cu.alloc(tokens * HC_COUNT * 4)
    d_blk = cu.alloc(blk_out.size * 2)
    cu.copy_htod(d_h, f32_to_bf16_u16(h_in).tobytes())
    cu.copy_htod(d_w, f32_to_bf16_u16(hc_w).tobytes())
    cu.copy_htod(d_mu, f32_to_bf16_u16(mu_in).tobytes())
    cu.copy_htod(d_iw, f32_to_bf16_u16(inj_w_mat).tobytes())
    cu.copy_htod(d_blk, f32_to_bf16_u16(blk_out).tobytes())

    cu.launch(
        "qwen4_core",
        "hc_norm_4x",
        (tokens * HC_COUNT, 1, 1),
        (256, 1, 1),
        [ctypes.c_uint64(d_h), ctypes.c_uint64(d_w), ctypes.c_uint64(d_hn), ctypes.c_uint32(tokens)],
    )
    launch_pack(
        cu,
        "qwen4_core",
        "hc_mix_and_inject_gate",
        (tokens, 1, 1),
        (256, 1, 1),
        struct.pack("<QQQQQIIQ", d_hn, d_mu, d_iw, d_mix, d_inj, tokens, 1, 0),
    )
    cu.launch(
        "qwen4_core",
        "hc_combine",
        ((tokens * HC_HIDDEN + 255) // 256, 1, 1),
        (256, 1, 1),
        [ctypes.c_uint64(d_h), ctypes.c_uint64(d_blk), ctypes.c_uint64(d_inj), ctypes.c_uint32(tokens)],
    )
    cu.synchronize()

    ref_hn = round_bf16(
        rms_norm_gemma(h_in.reshape(tokens, HC_COUNT, HIDDEN), hc_w.reshape(HC_COUNT, HIDDEN)).reshape(tokens, HC_HIDDEN)
    )
    got_hn = bf16_u16_to_f32(np.frombuffer(cu.copy_dtoh(d_hn, h_in.size * 2), dtype=np.uint16).reshape(tokens, HC_HIDDEN))
    assert float(np.max(np.abs(got_hn - ref_hn))) < 2e-2

    ref_mix = np.mean(
        sigmoid(mu_in).reshape(tokens, HC_COUNT, HIDDEN) * ref_hn.reshape(tokens, HC_COUNT, HIDDEN), axis=1
    )
    got_mix = bf16_u16_to_f32(np.frombuffer(cu.copy_dtoh(d_mix, tokens * HIDDEN * 2), dtype=np.uint16).reshape(tokens, HIDDEN))
    assert float(np.max(np.abs(got_mix - ref_mix))) < 2e-2

    ref_inj = 2.0 * sigmoid((ref_hn.astype(np.float64) @ inj_w_mat.astype(np.float64).T) / 4.0)
    got_inj = np.frombuffer(cu.copy_dtoh(d_inj, tokens * HC_COUNT * 4), dtype=np.float32).reshape(tokens, HC_COUNT)
    assert float(np.max(np.abs(got_inj - ref_inj))) < 2e-3

    ref_comb = h_in.reshape(tokens, HC_COUNT, HIDDEN) + ref_inj[:, :, None] * blk_out[:, None, :]
    got_comb = bf16_u16_to_f32(np.frombuffer(cu.copy_dtoh(d_h, h_in.size * 2), dtype=np.uint16).reshape(tokens, HC_COUNT, HIDDEN))
    assert float(np.max(np.abs(got_comb - ref_comb))) < 3e-2

    # 3. PLE prepare_nvme_req (including EOS segment reset & multi-chunk carry) + dilated conv1d (dilation=3)
    toks_full = np.array([101, 202, EOS_TOKEN, 303, 404, 505], dtype=np.int64)
    mult = np.array([23703573157769, 20109073645365, 8052911324071], dtype=np.int64)
    vsizes = np.array([10000019 + i * 20 for i in range(16)], dtype=np.int64)
    voffs = np.cumsum(np.concatenate([[0], vsizes[:-1]])).astype(np.int64)

    def ref_ple_offsets(seq: np.ndarray) -> np.ndarray:
        hist = [EOS_TOKEN, EOS_TOKEN] + seq.tolist()
        out = []
        for i in range(len(seq)):
            s0 = hist[i + 2]
            p1, p2 = hist[i + 1], hist[i]
            s1 = EOS_TOKEN if p1 == EOS_TOKEN else p1
            s2 = EOS_TOKEN if (p1 == EOS_TOKEN or p2 == EOS_TOKEN) else p2
            for h in range(16):
                mixed = (s0 * int(mult[0])) ^ (s1 * int(mult[1]))
                if h >= 8:
                    mixed ^= s2 * int(mult[2])
                row_id = (mixed % int(vsizes[h])) + int(voffs[h])
                out.append(row_id * 128)
        return np.array(out, dtype=np.uint64)

    rec_stride = 262144
    d_rec = cu.alloc(2 * rec_stride)
    d_tok = cu.alloc(6 * 8)
    d_pos = cu.alloc(6 * 4)
    d_slot = cu.alloc(4)
    d_mult = cu.alloc(3 * 8)
    d_vs = cu.alloc(16 * 8)
    d_vo = cu.alloc(16 * 8)
    d_req = cu.alloc((1 + 6 * 16) * 8)
    d_done = cu.alloc(8)
    d_ready = cu.alloc(8)
    cu.copy_htod(d_mult, mult.tobytes())
    cu.copy_htod(d_vs, vsizes.tobytes())
    cu.copy_htod(d_vo, voffs.tobytes())
    cu.copy_htod(d_slot, struct.pack("<i", 1))

    # Run as two chunks [0..3) and [3..6) and compare against full-sequence reference!
    got_offs = []
    for c_start, c_end in ((0, 3), (3, 6)):
        clen = c_end - c_start
        cu.copy_htod(d_tok, toks_full[c_start:c_end].tobytes())
        cu.copy_htod(d_pos, np.arange(c_start, c_end, dtype=np.int32).tobytes())
        launch_pack(
            cu,
            "qwen4_core",
            "ple_prepare_nvme_req",
            (1, 1, 1),
            (256, 1, 1),
            struct.pack(
                "<QQQQQQQQQQQQII",
                d_tok, d_pos, d_slot, d_rec, d_mult, d_vs, d_vo, d_req, d_done, d_ready,
                rec_stride, 0, clen, 1,
            ),
        )
        cu.synchronize()
        req_u64 = np.frombuffer(cu.copy_dtoh(d_req, (1 + clen * 16) * 8), dtype=np.uint64)
        assert (req_u64[0] & 0xFFFFFFFF) == clen * 16 and (req_u64[0] >> 32) == 128
        got_offs.append(req_u64[1:])
    assert np.array_equal(np.concatenate(got_offs), ref_ple_offsets(toks_full)), "PLE chunked n-gram hash mismatch!"

    # Test ple_dilated_conv_add (dilation=3, kernel=4, state_len=9) chunk invariance
    t_len = 11
    gv = round_bf16(rng.normal(0.0, 0.3, size=(t_len, HC_HIDDEN)).astype(np.float32))
    gvn = round_bf16(rng.normal(0.0, 0.3, size=(t_len, HC_HIDDEN)).astype(np.float32))
    cw = round_bf16(rng.normal(0.0, 0.2, size=(HC_HIDDEN, 4)).astype(np.float32))
    hs0 = round_bf16(rng.normal(0.0, 0.5, size=(t_len, HC_HIDDEN)).astype(np.float32))
    d_gv = cu.alloc(gv.size * 2)
    d_gvn = cu.alloc(gvn.size * 2)
    d_cw = cu.alloc(cw.size * 2)
    d_hs_full = cu.alloc(hs0.size * 2)
    d_hs_chk = cu.alloc(hs0.size * 2)
    cu.copy_htod(d_cw, f32_to_bf16_u16(cw).tobytes())

    # Full run
    cu.copy_htod(d_gv, f32_to_bf16_u16(gv).tobytes())
    cu.copy_htod(d_gvn, f32_to_bf16_u16(gvn).tobytes())
    cu.copy_htod(d_hs_full, f32_to_bf16_u16(hs0).tobytes())
    d_pos11 = cu.alloc(t_len * 4)
    cu.copy_htod(d_pos11, np.arange(t_len, dtype=np.int32).tobytes())
    launch_pack(
        cu, "qwen4_core", "ple_dilated_conv_add", (32, 1, 1), (256, 1, 1),
        struct.pack("<QQQQQQQQQIIQ", d_gv, d_gvn, d_cw, d_pos11, d_slot, d_rec, d_hs_full, rec_stride, 256, t_len, 1, 0),
    )
    cu.synchronize()
    out_full = bf16_u16_to_f32(np.frombuffer(cu.copy_dtoh(d_hs_full, hs0.size * 2), dtype=np.uint16).reshape(t_len, HC_HIDDEN))

    # Reference pure-NumPy dilated conv1d
    ref_conv = np.zeros_like(hs0)
    for t in range(t_len):
        acc = cw[:, 3] * gvn[t]
        if t >= 3:
            acc += cw[:, 2] * gvn[t - 3]
        if t >= 6:
            acc += cw[:, 1] * gvn[t - 6]
        if t >= 9:
            acc += cw[:, 0] * gvn[t - 9]
        ref_conv[t] = hs0[t] + gv[t] + silu(acc)
    assert float(np.max(np.abs(out_full - ref_conv))) < 2e-2

    # 2-chunk run [0..5) + [5..11) must match single-chunk run!
    out_chunks = []
    for s0, s1 in ((0, 5), (5, t_len)):
        cl = s1 - s0
        cu.copy_htod(d_gv, f32_to_bf16_u16(gv[s0:s1]).tobytes())
        cu.copy_htod(d_gvn, f32_to_bf16_u16(gvn[s0:s1]).tobytes())
        cu.copy_htod(d_hs_chk, f32_to_bf16_u16(hs0[s0:s1]).tobytes())
        cu.copy_htod(d_pos11, np.arange(s0, s1, dtype=np.int32).tobytes())
        launch_pack(
            cu, "qwen4_core", "ple_dilated_conv_add", (32, 1, 1), (256, 1, 1),
            struct.pack("<QQQQQQQQQIIQ", d_gv, d_gvn, d_cw, d_pos11, d_slot, d_rec, d_hs_chk, rec_stride, 256, cl, 1, 0),
        )
        cu.synchronize()
        out_chunks.append(bf16_u16_to_f32(np.frombuffer(cu.copy_dtoh(d_hs_chk, cl * HC_HIDDEN * 2), dtype=np.uint16).reshape(cl, HC_HIDDEN)))
    assert float(np.max(np.abs(np.concatenate(out_chunks, axis=0) - out_full))) == 0.0, "PLE dilated conv chunk drift!"

    # 4. silu_mul_bf16_interleaved (shared expert inter=512 & DFlash2 MLP inter=6144)
    for itoks, inter in ((5, MOE_INTER), (8, 6144)):
        gu = round_bf16(rng.normal(0.0, 0.7, size=(itoks, 2 * inter)).astype(np.float32))
        d_gu = cu.alloc(gu.size * 2)
        d_so = cu.alloc(itoks * inter * 2)
        cu.copy_htod(d_gu, f32_to_bf16_u16(gu).tobytes())
        cu.launch(
            "qwen4_core",
            "silu_mul_bf16_interleaved",
            ((itoks * inter + 1023) // 1024, 1, 1),
            (256, 1, 1),
            [ctypes.c_uint64(d_gu), ctypes.c_uint64(d_so), ctypes.c_uint32(itoks), ctypes.c_uint32(inter)],
        )
        cu.synchronize()
        got_so = bf16_u16_to_f32(np.frombuffer(cu.copy_dtoh(d_so, itoks * inter * 2), dtype=np.uint16).reshape(itoks, inter))
        ref_so = round_bf16(silu(gu[:, :inter]) * gu[:, inter:])
        assert float(np.max(np.abs(got_so - ref_so))) < 2e-2, f"silu_mul_bf16_interleaved inter={inter} mismatch!"

    print("L0 GPU qwen4_core (RoPE, HyperConnection, PLE hash & dilated conv1d, silu_mul_interleaved): PASS")


def test_gpu_gdn_ops(cu: CudaDriver, rng: np.random.Generator) -> None:
    t_len = 6
    qkv = round_bf16(rng.normal(0.0, 0.4, size=(t_len, 8192)).astype(np.float32))
    conv_w = round_bf16(rng.normal(0.0, 0.2, size=(8192, 4)).astype(np.float32))
    z_in = round_bf16(rng.normal(0.0, 0.5, size=(t_len, 4096)).astype(np.float32))
    a_in = round_bf16(rng.normal(0.0, 0.5, size=(t_len, 32)).astype(np.float32))
    b_in = round_bf16(rng.normal(0.0, 0.5, size=(t_len, 32)).astype(np.float32))
    a_log = round_bf16(rng.uniform(-1.0, 1.0, size=(32,)).astype(np.float32))
    dt_bias = round_bf16(rng.uniform(-1.0, 1.0, size=(32,)).astype(np.float32))
    norm_w = round_bf16(rng.uniform(0.8, 1.1, size=(128,)).astype(np.float32))

    # Pure-NumPy FP64 GDN reference (matching modeling_qwen4_moe.py)
    qkv_conv_ref = np.zeros_like(qkv)
    for t in range(t_len):
        acc = conv_w[:, 3] * qkv[t]
        if t >= 1:
            acc += conv_w[:, 2] * qkv[t - 1]
        if t >= 2:
            acc += conv_w[:, 1] * qkv[t - 2]
        if t >= 3:
            acc += conv_w[:, 0] * qkv[t - 3]
        qkv_conv_ref[t] = round_bf16(silu(acc))

    S = np.zeros((32, 128, 128), dtype=np.float64)
    out_ref = np.zeros((t_len, 32, 128), dtype=np.float32)
    for t in range(t_len):
        q = qkv_conv_ref[t, :2048].reshape(16, 128).astype(np.float64)
        k = qkv_conv_ref[t, 2048:4096].reshape(16, 128).astype(np.float64)
        v = qkv_conv_ref[t, 4096:].reshape(32, 128).astype(np.float64)
        q = np.repeat(q, 2, axis=0)
        k = np.repeat(k, 2, axis=0)
        q = q / np.sqrt(np.sum(q * q, axis=-1, keepdims=True) + 1e-6) / np.sqrt(128.0)
        k = k / np.sqrt(np.sum(k * k, axis=-1, keepdims=True) + 1e-6)
        beta = 1.0 / (1.0 + np.exp(-b_in[t].astype(np.float64)))
        g = -np.exp(a_log.astype(np.float64)) * np.log1p(np.exp(a_in[t].astype(np.float64) + dt_bias.astype(np.float64)))
        decay = np.exp(g)[:, None, None]
        S = S * decay
        kv_mem = np.einsum("hkv,hk->hv", S, k)
        delta = (v - kv_mem) * beta[:, None]
        S = S + k[:, :, None] * delta[:, None, :]
        o = round_bf16(np.einsum("hkv,hk->hv", S, q).astype(np.float32)).astype(np.float64)
        inv_rms = 1.0 / np.sqrt(np.mean(o * o, axis=-1, keepdims=True) + 1e-6)
        normed = round_bf16((o * inv_rms).astype(np.float32)).astype(np.float64) * norm_w[None, :].astype(np.float64)
        z = z_in[t].reshape(32, 128).astype(np.float64)
        out_ref[t] = (normed * (1.0 / (1.0 + np.exp(-z)))).astype(np.float32)

    rec_stride = 2097152 + 49152 + 4096
    d_rec = cu.alloc(2 * rec_stride)
    d_qkv = cu.alloc(qkv.size * 2)
    d_qkv_c = cu.alloc(qkv.size * 2)
    d_cw = cu.alloc(conv_w.size * 2)
    d_z = cu.alloc(z_in.size * 2)
    d_a = cu.alloc(a_in.size * 2)
    d_b = cu.alloc(b_in.size * 2)
    d_alog = cu.alloc(a_log.size * 2)
    d_dt = cu.alloc(dt_bias.size * 2)
    d_nw = cu.alloc(norm_w.size * 2)
    d_out = cu.alloc(t_len * 4096 * 2)
    d_pos = cu.alloc(t_len * 4)
    d_slot = cu.alloc(4)
    cu.copy_htod(d_cw, f32_to_bf16_u16(conv_w).tobytes())
    cu.copy_htod(d_alog, f32_to_bf16_u16(a_log).tobytes())
    cu.copy_htod(d_dt, f32_to_bf16_u16(dt_bias).tobytes())
    cu.copy_htod(d_nw, f32_to_bf16_u16(norm_w).tobytes())
    cu.copy_htod(d_slot, struct.pack("<i", 1))

    # Full 6-token launch
    cu.copy_htod(d_qkv, f32_to_bf16_u16(qkv).tobytes())
    cu.copy_htod(d_z, f32_to_bf16_u16(z_in).tobytes())
    cu.copy_htod(d_a, f32_to_bf16_u16(a_in).tobytes())
    cu.copy_htod(d_b, f32_to_bf16_u16(b_in).tobytes())
    cu.copy_htod(d_pos, np.arange(t_len, dtype=np.int32).tobytes())
    launch_pack(
        cu, "qwen4_gdn", "gdn_conv1d_silu", (32, 1, 1), (256, 1, 1),
        struct.pack("<QQQQQQQQQQQQIIII", d_qkv, d_cw, d_pos, d_slot, d_rec, d_qkv_c, 0, 0, 0, 0, rec_stride, 2097152, 0, t_len, 1, 0),
    )
    launch_pack(
        cu, "qwen4_gdn", "gdn_recurrence_f32", (32, 1, 1), (512, 1, 1),
        struct.pack(
            "<QQQQQQQQQQQQQIIIIII",
            d_qkv_c, d_z, d_a, d_b, d_alog, d_dt, d_nw, d_pos, d_slot, d_rec, d_out, rec_stride, 0, 0, t_len, 1, 0, 0, 0,
        ),
    )
    cu.synchronize()
    got_full = bf16_u16_to_f32(np.frombuffer(cu.copy_dtoh(d_out, t_len * 4096 * 2), dtype=np.uint16).reshape(t_len, 32, 128))
    err_full = float(np.max(np.abs(got_full - out_ref)))
    assert err_full < 2e-2, f"GDN mismatch vs FP64 ref: max_err={err_full}"

    # Verify 1-token-at-a-time sequential decode is bit-exact with 6-token chunk!
    seq_outs = []
    for t in range(t_len):
        cu.copy_htod(d_qkv, f32_to_bf16_u16(qkv[t : t + 1]).tobytes())
        cu.copy_htod(d_z, f32_to_bf16_u16(z_in[t : t + 1]).tobytes())
        cu.copy_htod(d_a, f32_to_bf16_u16(a_in[t : t + 1]).tobytes())
        cu.copy_htod(d_b, f32_to_bf16_u16(b_in[t : t + 1]).tobytes())
        cu.copy_htod(d_pos, np.array([t], dtype=np.int32).tobytes())
        launch_pack(
            cu, "qwen4_gdn", "gdn_conv1d_silu", (32, 1, 1), (256, 1, 1),
            struct.pack("<QQQQQQQQQQQQIIII", d_qkv, d_cw, d_pos, d_slot, d_rec, d_qkv_c, 0, 0, 0, 0, rec_stride, 2097152, 0, 1, 1, 0),
        )
        launch_pack(
            cu, "qwen4_gdn", "gdn_recurrence_f32", (32, 1, 1), (512, 1, 1),
            struct.pack(
                "<QQQQQQQQQQQQQIIIIII",
                d_qkv_c, d_z, d_a, d_b, d_alog, d_dt, d_nw, d_pos, d_slot, d_rec, d_out, rec_stride, 0, 0, 1, 1, 0, 0, 0,
            ),
        )
        cu.synchronize()
        seq_outs.append(bf16_u16_to_f32(np.frombuffer(cu.copy_dtoh(d_out, 4096 * 2), dtype=np.uint16).reshape(1, 32, 128)))
    assert float(np.max(np.abs(np.concatenate(seq_outs, axis=0) - got_full))) == 0.0, "GDN chunk vs seq drift!"

    # Verify null-slot (slot=0) leaves slot 0 state strictly untouched
    cu.copy_htod(d_slot, struct.pack("<i", 0))
    launch_pack(
        cu, "qwen4_gdn", "gdn_recurrence_f32", (32, 1, 1), (512, 1, 1),
        struct.pack(
            "<QQQQQQQQQQQQQIIIIII",
            d_qkv_c, d_z, d_a, d_b, d_alog, d_dt, d_nw, d_pos, d_slot, d_rec, d_out, rec_stride, 0, 0, 1, 1, 0, 0, 0,
        ),
    )
    cu.synchronize()
    assert all(b == 0 for b in cu.copy_dtoh(d_rec, 1024)), "GDN modified null slot 0!"

    # Verify 4-way V-split `gdn_recurrence_vsplit_f32` + `gdn_rmsnorm_gated`:
    # FP64 parity, chunk==seq invariance, legacy parity, and null-slot immutability!
    cu.copy_htod(d_slot, struct.pack("<i", 1))
    cu.copy_htod(d_qkv, f32_to_bf16_u16(qkv).tobytes())
    cu.copy_htod(d_z, f32_to_bf16_u16(z_in).tobytes())
    cu.copy_htod(d_a, f32_to_bf16_u16(a_in).tobytes())
    cu.copy_htod(d_b, f32_to_bf16_u16(b_in).tobytes())
    cu.copy_htod(d_pos, np.arange(t_len, dtype=np.int32).tobytes())
    launch_pack(
        cu, "qwen4_gdn", "gdn_conv1d_silu", (32, 1, 1), (256, 1, 1),
        struct.pack("<QQQQQQQQQQQQIIII", d_qkv, d_cw, d_pos, d_slot, d_rec, d_qkv_c, 0, 0, 0, 0, rec_stride, 2097152, 0, t_len, 1, 0),
    )
    launch_pack(
        cu, "qwen4_gdn", "gdn_recurrence_vsplit_f32", (32, 4, 1), (256, 1, 1),
        struct.pack(
            "<QQQQQQQQQQQQQIIIIII",
            d_qkv_c, d_z, d_a, d_b, d_alog, d_dt, d_nw, d_pos, d_slot, d_rec, d_out, rec_stride, 0, 0, t_len, 1, 0, 0, 0,
        ),
    )
    cu.launch(
        "qwen4_gdn", "gdn_rmsnorm_gated", (t_len, 32, 1), (32, 1, 1),
        [ctypes.c_uint64(d_out), ctypes.c_uint64(d_z), ctypes.c_uint64(d_nw), ctypes.c_uint32(t_len), ctypes.c_uint32(0)],
    )
    cu.synchronize()
    got_vsplit = bf16_u16_to_f32(np.frombuffer(cu.copy_dtoh(d_out, t_len * 4096 * 2), dtype=np.uint16).reshape(t_len, 32, 128))
    err_vsplit = float(np.max(np.abs(got_vsplit - out_ref)))
    assert err_vsplit < 2e-2, f"GDN vsplit mismatch vs FP64 ref: max_err={err_vsplit}"

    # Verify fused concatenated `gdn_in_all` (stride=12352) + fused spec staging matches bit-exactly!
    gdn_in_all = np.concatenate([qkv, z_in, a_in, b_in], axis=-1)
    assert gdn_in_all.shape == (t_len, 12352)
    d_in_all = cu.alloc(gdn_in_all.size * 2)
    cu.copy_htod(d_in_all, f32_to_bf16_u16(gdn_in_all).tobytes())
    d_sqkv = cu.alloc(8 * 8192 * 2)
    d_sqkvc = cu.alloc(8 * 8192 * 2)
    d_sa = cu.alloc(8 * 32 * 2)
    d_sb = cu.alloc(8 * 32 * 2)
    launch_pack(
        cu, "qwen4_gdn", "gdn_conv1d_silu", (32, 1, 1), (256, 1, 1),
        struct.pack(
            "<QQQQQQQQQQQQIIII",
            d_in_all, d_cw, d_pos, d_slot, d_rec, d_qkv_c, d_sqkv, d_sqkvc, d_sa, d_sb,
            rec_stride, 2097152, 0, t_len, 1, 12352,
        ),
    )
    launch_pack(
        cu, "qwen4_gdn", "gdn_recurrence_vsplit_f32", (32, 4, 1), (256, 1, 1),
        struct.pack(
            "<QQQQQQQQQQQQQIIIIII",
            d_qkv_c, d_in_all + 8192 * 2, d_in_all + 12288 * 2, d_in_all + 12320 * 2,
            d_alog, d_dt, d_nw, d_pos, d_slot, d_rec, d_out, rec_stride, 0, 0, t_len, 1, 12352, 12352, 0,
        ),
    )
    cu.launch(
        "qwen4_gdn", "gdn_rmsnorm_gated", (t_len, 32, 1), (32, 1, 1),
        [ctypes.c_uint64(d_out), ctypes.c_uint64(d_in_all + 8192 * 2), ctypes.c_uint64(d_nw), ctypes.c_uint32(t_len), ctypes.c_uint32(12352)],
    )
    cu.synchronize()
    got_fused = bf16_u16_to_f32(np.frombuffer(cu.copy_dtoh(d_out, t_len * 4096 * 2), dtype=np.uint16).reshape(t_len, 32, 128))
    assert np.array_equal(got_fused, got_vsplit), "GDN fused stride=12352 mismatch!"
    assert cu.copy_dtoh(d_sqkv, t_len * 8192 * 2) == f32_to_bf16_u16(qkv).tobytes(), "GDN fused stage qkv mismatch!"
    assert cu.copy_dtoh(d_sqkvc, t_len * 8192 * 2) == cu.copy_dtoh(d_qkv_c, t_len * 8192 * 2), "GDN fused stage qkv_conv mismatch!"
    assert cu.copy_dtoh(d_sa, t_len * 32 * 2) == f32_to_bf16_u16(a_in).tobytes(), "GDN fused stage a mismatch!"
    assert cu.copy_dtoh(d_sb, t_len * 32 * 2) == f32_to_bf16_u16(b_in).tobytes(), "GDN fused stage b mismatch!"

    # Verify vsplit 3+3 chunk == 6-token full run (bit-exact!)
    vsplit_chunks = []
    for s0, s1 in ((0, 3), (3, t_len)):
        cl = s1 - s0
        cu.copy_htod(d_qkv, f32_to_bf16_u16(qkv[s0:s1]).tobytes())
        cu.copy_htod(d_z, f32_to_bf16_u16(z_in[s0:s1]).tobytes())
        cu.copy_htod(d_a, f32_to_bf16_u16(a_in[s0:s1]).tobytes())
        cu.copy_htod(d_b, f32_to_bf16_u16(b_in[s0:s1]).tobytes())
        cu.copy_htod(d_pos, np.arange(s0, s1, dtype=np.int32).tobytes())
        launch_pack(
            cu, "qwen4_gdn", "gdn_conv1d_silu", (32, 1, 1), (256, 1, 1),
            struct.pack("<QQQQQQQQQQQQIIII", d_qkv, d_cw, d_pos, d_slot, d_rec, d_qkv_c, 0, 0, 0, 0, rec_stride, 2097152, 0, cl, 1, 0),
        )
        launch_pack(
            cu, "qwen4_gdn", "gdn_recurrence_vsplit_f32", (32, 4, 1), (256, 1, 1),
            struct.pack(
                "<QQQQQQQQQQQQQIIIIII",
                d_qkv_c, d_z, d_a, d_b, d_alog, d_dt, d_nw, d_pos, d_slot, d_rec, d_out, rec_stride, 0, 0, cl, 1, 0, 0, 0,
            ),
        )
        cu.launch(
            "qwen4_gdn", "gdn_rmsnorm_gated", (cl, 32, 1), (32, 1, 1),
            [ctypes.c_uint64(d_out), ctypes.c_uint64(d_z), ctypes.c_uint64(d_nw), ctypes.c_uint32(cl), ctypes.c_uint32(0)],
        )
        cu.synchronize()
        vsplit_chunks.append(
            bf16_u16_to_f32(np.frombuffer(cu.copy_dtoh(d_out, cl * 4096 * 2), dtype=np.uint16).reshape(cl, 32, 128))
        )
    assert float(np.max(np.abs(np.concatenate(vsplit_chunks, axis=0) - got_vsplit))) == 0.0, "GDN vsplit chunk drift!"

    # Verify vsplit null-slot (slot=0) immutability
    cu.copy_htod(d_slot, struct.pack("<i", 0))
    launch_pack(
        cu, "qwen4_gdn", "gdn_recurrence_vsplit_f32", (32, 4, 1), (256, 1, 1),
        struct.pack(
            "<QQQQQQQQQQQQQIIIIII",
            d_qkv_c, d_z, d_a, d_b, d_alog, d_dt, d_nw, d_pos, d_slot, d_rec, d_out, rec_stride, 0, 0, 3, 1, 0, 0, 0,
        ),
    )
    cu.synchronize()
    assert all(b == 0 for b in cu.copy_dtoh(d_rec, 1024)), "GDN vsplit modified null slot 0!"

    # Verify chunkwise parallel WY-GDN (`gdn_chunk64_wy_prep` + `gdn_chunk64_state_scan_f32`, TF32 MMA, FP32 state)
    # across partial-tail multi-chunk `t_wy = 133` (64 + 64 + 5) AND `70 + 63` continuation vs exact sequential vsplit!
    wy_rng = np.random.default_rng(42064)
    t_wy = 133
    qkv_wy = bf16_u16_to_f32(f32_to_bf16_u16(wy_rng.standard_normal((t_wy, 8192)).astype(np.float32) * 0.25))
    z_wy = bf16_u16_to_f32(f32_to_bf16_u16(wy_rng.standard_normal((t_wy, 4096)).astype(np.float32) * 0.25))
    a_wy = bf16_u16_to_f32(f32_to_bf16_u16(wy_rng.standard_normal((t_wy, 32)).astype(np.float32) * 0.5))
    b_wy = bf16_u16_to_f32(f32_to_bf16_u16(wy_rng.standard_normal((t_wy, 32)).astype(np.float32) * 0.5))
    d_qkv_wy = cu.alloc(qkv_wy.size * 2)
    d_z_wy = cu.alloc(z_wy.size * 2)
    d_a_wy = cu.alloc(a_wy.size * 2)
    d_b_wy = cu.alloc(b_wy.size * 2)
    d_pos_wy = cu.alloc(t_wy * 4)
    d_out_ref_wy = cu.alloc(t_wy * 4096 * 2)
    d_out_wy = cu.alloc(t_wy * 4096 * 2)
    d_rec_ref_wy = cu.alloc(2 * rec_stride)
    d_rec_wy = cu.alloc(2 * rec_stride)
    wy_chunks = (t_wy + 63) // 64
    d_wy_ws = cu.alloc(wy_chunks * 32 * 10432 * 4)

    cu.copy_htod(d_qkv_wy, f32_to_bf16_u16(qkv_wy).tobytes())
    cu.copy_htod(d_z_wy, f32_to_bf16_u16(z_wy).tobytes())
    cu.copy_htod(d_a_wy, f32_to_bf16_u16(a_wy).tobytes())
    cu.copy_htod(d_b_wy, f32_to_bf16_u16(b_wy).tobytes())
    cu.copy_htod(d_pos_wy, np.arange(t_wy, dtype=np.int32).tobytes())
    cu.copy_htod(d_slot, struct.pack("<i", 1))
    zeros_rec = bytes(2 * rec_stride)
    cu.copy_htod(d_rec_ref_wy, zeros_rec)
    cu.copy_htod(d_rec_wy, zeros_rec)

    launch_pack(
        cu, "qwen4_gdn", "gdn_recurrence_vsplit_f32", (32, 4, 1), (256, 1, 1),
        struct.pack(
            "<QQQQQQQQQQQQQIIIIII",
            d_qkv_wy, d_z_wy, d_a_wy, d_b_wy, d_alog, d_dt, d_nw, d_pos_wy, d_slot, d_rec_ref_wy, d_out_ref_wy,
            rec_stride, 0, 0, t_wy, 1, 0, 0, 0,
        ),
    )
    cu.launch(
        "qwen4_gdn", "gdn_rmsnorm_gated", (t_wy, 32, 1), (32, 1, 1),
        [ctypes.c_uint64(d_out_ref_wy), ctypes.c_uint64(d_z_wy), ctypes.c_uint64(d_nw), ctypes.c_uint32(t_wy), ctypes.c_uint32(0)],
    )

    wy_pack = struct.pack(
        "<QQQQQQQQQQQQIIII",
        d_qkv_wy, d_a_wy, d_b_wy, d_alog, d_dt, d_pos_wy, d_slot, d_rec_wy, d_out_wy, d_wy_ws,
        rec_stride, 0, 0, t_wy, 1, 0,
    )
    launch_pack(cu, "qwen4_gdn", "gdn_chunk64_wy_prep", (32, wy_chunks, 1), (256, 1, 1), wy_pack)
    launch_pack(cu, "qwen4_gdn", "gdn_chunk64_state_scan_f32", (32, 4, 1), (256, 1, 1), wy_pack)
    cu.launch(
        "qwen4_gdn", "gdn_rmsnorm_gated", (t_wy, 32, 1), (32, 1, 1),
        [ctypes.c_uint64(d_out_wy), ctypes.c_uint64(d_z_wy), ctypes.c_uint64(d_nw), ctypes.c_uint32(t_wy), ctypes.c_uint32(0)],
    )
    cu.synchronize()

    ref_wy = bf16_u16_to_f32(np.frombuffer(cu.copy_dtoh(d_out_ref_wy, t_wy * 4096 * 2), dtype=np.uint16).reshape(t_wy, 4096))
    got_wy = bf16_u16_to_f32(np.frombuffer(cu.copy_dtoh(d_out_wy, t_wy * 4096 * 2), dtype=np.uint16).reshape(t_wy, 4096))
    st_ref_wy = np.frombuffer(cu.copy_dtoh(d_rec_ref_wy + rec_stride, 32 * 128 * 128 * 4), dtype=np.float32)
    st_got_wy = np.frombuffer(cu.copy_dtoh(d_rec_wy + rec_stride, 32 * 128 * 128 * 4), dtype=np.float32)
    wy_rel_out = float(np.linalg.norm(got_wy - ref_wy) / (np.linalg.norm(ref_wy) + 1e-12))
    wy_rel_st = float(np.linalg.norm(st_got_wy - st_ref_wy) / (np.linalg.norm(st_ref_wy) + 1e-12))
    wy_max_out = float(np.max(np.abs(got_wy - ref_wy)))
    assert wy_rel_out < 7e-3 and wy_rel_st < 5e-3, (
        f"GDN WY chunk64 mismatch: rel_out={wy_rel_out:.3e} rel_st={wy_rel_st:.3e} max_out={wy_max_out:.3e}"
    )

    # Multi-chunk continuation (70 + 63 == 133) with non-zero initial FP32 state
    cu.copy_htod(d_rec_wy, zeros_rec)
    wy_parts = []
    for s0, s1 in ((0, 70), (70, t_wy)):
        cl = s1 - s0
        cc = (cl + 63) // 64
        cu.copy_htod(d_pos_wy, np.arange(s0, s1, dtype=np.int32).tobytes())
        pack_p = struct.pack(
            "<QQQQQQQQQQQQIIII",
            d_qkv_wy + s0 * 8192 * 2, d_a_wy + s0 * 32 * 2, d_b_wy + s0 * 32 * 2,
            d_alog, d_dt, d_pos_wy, d_slot, d_rec_wy, d_out_wy, d_wy_ws,
            rec_stride, 0, 0, cl, 1, 0,
        )
        launch_pack(cu, "qwen4_gdn", "gdn_chunk64_wy_prep", (32, cc, 1), (256, 1, 1), pack_p)
        launch_pack(cu, "qwen4_gdn", "gdn_chunk64_state_scan_f32", (32, 4, 1), (256, 1, 1), pack_p)
        cu.launch(
            "qwen4_gdn", "gdn_rmsnorm_gated", (cl, 32, 1), (32, 1, 1),
            [ctypes.c_uint64(d_out_wy), ctypes.c_uint64(d_z_wy + s0 * 4096 * 2), ctypes.c_uint64(d_nw), ctypes.c_uint32(cl), ctypes.c_uint32(0)],
        )
        cu.synchronize()
        wy_parts.append(bf16_u16_to_f32(np.frombuffer(cu.copy_dtoh(d_out_wy, cl * 4096 * 2), dtype=np.uint16).reshape(cl, 4096)))
    wy_cont = np.concatenate(wy_parts, axis=0)
    wy_cont_rel = float(np.linalg.norm(wy_cont - ref_wy) / (np.linalg.norm(ref_wy) + 1e-12))
    assert wy_cont_rel < 7e-3, f"GDN WY chunk64 continuation drift: rel={wy_cont_rel:.3e}"

    # Verify 2D uint4 `gdn_conv1d_silu_prefill` + `gdn_conv1d_commit_state` is 100% bit-exact with `gdn_conv1d_silu`!
    d_conv_ref = cu.alloc(t_wy * 8192 * 2)
    d_conv_pf = cu.alloc(t_wy * 8192 * 2)
    cu.copy_htod(d_pos_wy, np.arange(t_wy, dtype=np.int32).tobytes())
    cu.copy_htod(d_rec_ref_wy, zeros_rec)
    cu.copy_htod(d_rec_wy, zeros_rec)
    c_pack_ref = struct.pack(
        "<QQQQQQQQQQQQIIII", d_qkv_wy, d_cw, d_pos_wy, d_slot, d_rec_ref_wy, d_conv_ref, 0, 0, 0, 0, rec_stride, 2097152, 0, t_wy, 1, 0
    )
    c_pack_pf = struct.pack(
        "<QQQQQQQQQQQQIIII", d_qkv_wy, d_cw, d_pos_wy, d_slot, d_rec_wy, d_conv_pf, 0, 0, 0, 0, rec_stride, 2097152, 0, t_wy, 1, 0
    )
    launch_pack(cu, "qwen4_gdn", "gdn_conv1d_silu", (128, 1, 1), (64, 1, 1), c_pack_ref)
    launch_pack(cu, "qwen4_gdn", "gdn_conv1d_silu_prefill", (16, wy_chunks, 1), (64, 1, 1), c_pack_pf)
    launch_pack(cu, "qwen4_gdn", "gdn_conv1d_commit_state", (16, 1, 1), (64, 1, 1), c_pack_pf)
    cu.synchronize()
    assert cu.copy_dtoh(d_conv_pf, t_wy * 8192 * 2) == cu.copy_dtoh(d_conv_ref, t_wy * 8192 * 2), "conv1d_prefill out mismatch!"
    assert cu.copy_dtoh(d_rec_wy + rec_stride + 2097152, 3 * 8192 * 2) == cu.copy_dtoh(d_rec_ref_wy + rec_stride + 2097152, 3 * 8192 * 2), "conv1d_prefill state mismatch!"
    print(
        f"L0 GPU qwen4_gdn (conv1d + FP32/vsplit + WY-chunk64 + rmsnorm_gated): PASS "
        f"(vsplit_err={err_vsplit:.2e}, wy_rel_out={wy_rel_out:.2e}, wy_rel_st={wy_rel_st:.2e}, wy_cont={wy_cont_rel:.2e})"
    )


def test_gpu_qsa_ops(cu: CudaDriver, rng: np.random.Generator) -> None:
    # Test BOTH dense causal (ctx=8 <= 2051) AND sparse QSA indexer (ctx=2200 > 2051 -> top-512 groups!)
    max_ctx = 2560
    max_groups = max_ctx // 4
    d_cos = cu.alloc(max_ctx * 32 * 4)
    d_sin = cu.alloc(max_ctx * 32 * 4)
    cu.launch(
        "qwen4_core", "init_rope_table", ((max_ctx * 32 + 255) // 256, 1, 1), (256, 1, 1),
        [ctypes.c_uint64(d_cos), ctypes.c_uint64(d_sin), ctypes.c_uint32(max_ctx), ctypes.c_uint32(64), ctypes.c_float(10000000.0)],
    )
    cu.synchronize()
    cos_tab = np.frombuffer(cu.copy_dtoh(d_cos, max_ctx * 32 * 4), dtype=np.float32).reshape(max_ctx, 32)
    sin_tab = np.frombuffer(cu.copy_dtoh(d_sin, max_ctx * 32 * 4), dtype=np.float32).reshape(max_ctx, 32)

    def apply_partial_rope(x: np.ndarray, pos: np.ndarray) -> np.ndarray:
        out = x.copy()
        c = cos_tab[pos][:, None, :]
        s = sin_tab[pos][:, None, :]
        x0 = x[..., :32]
        x1 = x[..., 32:64]
        out[..., :32] = x0 * c - x1 * s
        out[..., 32:64] = x1 * c + x0 * s
        return out

    # Part A: Dense causal QSA check on 5 tokens
    t_len = 5
    qg = round_bf16(rng.normal(0.0, 0.4, size=(t_len, 16, 512)).astype(np.float32))
    k_in = round_bf16(rng.normal(0.0, 0.4, size=(t_len, 2, 256)).astype(np.float32))
    v_in = round_bf16(rng.normal(0.0, 0.4, size=(t_len, 2, 256)).astype(np.float32))
    qn_w = round_bf16(rng.normal(0.2, 0.1, size=(256,)).astype(np.float32))
    kn_w = round_bf16(rng.normal(0.2, 0.1, size=(256,)).astype(np.float32))

    kv_page_bytes = 2 * 16 * 2 * 256 * 2  # num_qsa=1 -> 32768 B/page
    num_pages = max_ctx // 16
    kv_bytes = num_pages * kv_page_bytes
    d_kv = cu.alloc(kv_bytes)
    d_kv_host = cu.alloc(kv_bytes)
    d_kv_cap = cu.alloc(8)
    cu.copy_htod(d_kv_cap, struct.pack("<Q", kv_bytes))
    d_qg = cu.alloc(qg.size * 2)
    d_kin = cu.alloc(k_in.size * 2)
    d_vin = cu.alloc(v_in.size * 2)
    d_qnw = cu.alloc(256 * 2)
    d_knw = cu.alloc(256 * 2)
    d_qout = cu.alloc(t_len * 16 * 256 * 2)
    d_gout = cu.alloc(t_len * 16 * 256 * 2)
    d_aout = cu.alloc(t_len * 16 * 256 * 2)
    d_pos = cu.alloc(t_len * 4)
    d_slot = cu.alloc(4)
    d_tk_g = cu.alloc(t_len * 512 * 4)
    d_tk_c = cu.alloc(t_len * 4)

    cu.copy_htod(d_qg, f32_to_bf16_u16(qg).tobytes())
    cu.copy_htod(d_kin, f32_to_bf16_u16(k_in).tobytes())
    cu.copy_htod(d_vin, f32_to_bf16_u16(v_in).tobytes())
    cu.copy_htod(d_qnw, f32_to_bf16_u16(qn_w).tobytes())
    cu.copy_htod(d_knw, f32_to_bf16_u16(kn_w).tobytes())
    cu.copy_htod(d_pos, np.arange(t_len, dtype=np.int32).tobytes())
    cu.copy_htod(d_slot, struct.pack("<i", 1))

    launch_pack(
        cu, "qwen4_qsa", "qsa_qk_norm_rope_cache", (t_len, 18, 1), (256, 1, 1),
        struct.pack("<QQQQQQQQQQQQIIIIII", d_qg, d_kin, d_vin, d_qnw, d_knw, d_pos, d_slot, d_kv, d_kv_host, d_kv_cap, d_qout, d_gout, 0, 1, t_len, max_ctx, 0, 0),
    )
    launch_pack(
        cu, "qwen4_qsa", "qsa_sparse_gqa_attn_and_gate", (t_len, 16, 1), (256, 1, 1),
        struct.pack("<QQQQQQQQQQIIII", d_qout, d_gout, d_kv, d_kv_host, d_kv_cap, d_pos, d_slot, d_tk_g, d_tk_c, d_aout, 0, 1, t_len, max_ctx),
    )
    cu.synchronize()
    got_attn = bf16_u16_to_f32(np.frombuffer(cu.copy_dtoh(d_aout, t_len * 16 * 256 * 2), dtype=np.uint16).reshape(t_len, 16, 256))

    # Verify fused concatenated `qsa_qkv_idx` (stride=9856) produces bit-exact Q/gate/KV output!
    dummy_idx = np.zeros((t_len, 640), dtype=np.float32)
    qsa_cat = np.concatenate([qg.reshape(t_len, 8192), k_in.reshape(t_len, 512), v_in.reshape(t_len, 512), dummy_idx], axis=-1)
    assert qsa_cat.shape == (t_len, 9856)
    d_qcat = cu.alloc(qsa_cat.size * 2)
    cu.copy_htod(d_qcat, f32_to_bf16_u16(qsa_cat).tobytes())
    d_qout2 = cu.alloc(t_len * 16 * 256 * 2)
    d_gout2 = cu.alloc(t_len * 16 * 256 * 2)
    launch_pack(
        cu, "qwen4_qsa", "qsa_qk_norm_rope_cache", (t_len, 18, 1), (256, 1, 1),
        struct.pack(
            "<QQQQQQQQQQQQIIIIII",
            d_qcat, d_qcat + 8192 * 2, d_qcat + 8704 * 2, d_qnw, d_knw, d_pos, d_slot, d_kv, d_kv_host, d_kv_cap, d_qout2, d_gout2,
            0, 1, t_len, max_ctx, 9856, 9856,
        ),
    )
    cu.synchronize()
    assert cu.copy_dtoh(d_qout2, t_len * 16 * 256 * 2) == cu.copy_dtoh(d_qout, t_len * 16 * 256 * 2), "QSA strided Q mismatch!"
    assert cu.copy_dtoh(d_gout2, t_len * 16 * 256 * 2) == cu.copy_dtoh(d_gout, t_len * 16 * 256 * 2), "QSA strided gate mismatch!"

    # Verify on-the-fly RoPE at 1M context positions (0, 40959, 131071, 1048575) matches FP64 reference!
    hi_pos = np.array([0, 40959, 131071, 524287, 1048575], dtype=np.int32)
    cu.copy_htod(d_pos, hi_pos.tobytes())
    d_slot0 = cu.alloc(4)
    cu.copy_htod(d_slot0, struct.pack("<i", 0))
    launch_pack(
        cu, "qwen4_qsa", "qsa_qk_norm_rope_cache", (t_len, 18, 1), (256, 1, 1),
        struct.pack("<QQQQQQQQQQQQIIIIII", d_qg, d_kin, d_vin, d_qnw, d_knw, d_pos, d_slot0, d_kv, d_kv_host, d_kv_cap, d_qout2, d_gout2, 0, 1, t_len, 1048576, 0, 0),
    )
    cu.synchronize()
    got_q_hi = bf16_u16_to_f32(np.frombuffer(cu.copy_dtoh(d_qout2, t_len * 16 * 256 * 2), dtype=np.uint16).reshape(t_len, 16, 256))
    inv_f64 = np.exp2(-(2.0 * np.arange(32, dtype=np.float64) / 64.0) * np.log2(10000000.0))
    ang_hi = hi_pos.astype(np.float64)[:, None] * inv_f64[None, :]
    c_hi = np.cos(ang_hi).astype(np.float32)[:, None, :]
    s_hi = np.sin(ang_hi).astype(np.float32)[:, None, :]
    qn_hi = round_bf16(rms_norm_gemma(qg[:, :, :256], qn_w))
    q_hi_ref = qn_hi.copy()
    q_hi_ref[..., :32] = qn_hi[..., :32] * c_hi - qn_hi[..., 32:64] * s_hi
    q_hi_ref[..., 32:64] = qn_hi[..., 32:64] * c_hi + qn_hi[..., :32] * s_hi
    err_rope_1m = float(np.max(np.abs(got_q_hi - round_bf16(q_hi_ref))))
    assert err_rope_1m < 1.5e-2, f"1M on-the-fly RoPE Q mismatch: max_err={err_rope_1m}"
    cu.copy_htod(d_pos, np.arange(t_len, dtype=np.int32).tobytes())

    # Pure-NumPy reference
    q_ref = round_bf16(apply_partial_rope(round_bf16(rms_norm_gemma(qg[:, :, :256], qn_w)), np.arange(t_len)))
    k_ref = round_bf16(apply_partial_rope(round_bf16(rms_norm_gemma(k_in, kn_w)), np.arange(t_len)))
    g_ref = qg[:, :, 256:]
    ref_attn = np.zeros((t_len, 16, 256), dtype=np.float32)
    for t in range(t_len):
        for h in range(16):
            kh = h // 8
            scores = (k_ref[: t + 1, kh].astype(np.float64) @ q_ref[t, h].astype(np.float64)) / 16.0
            scores -= np.max(scores)
            probs = np.exp(scores)
            probs /= np.sum(probs)
            ctx_v = round_bf16((probs @ v_in[: t + 1, kh].astype(np.float64)).astype(np.float32))
            ref_attn[t, h] = ctx_v * sigmoid(g_ref[t, h])
    err_dense = float(np.max(np.abs(got_attn - ref_attn)))
    assert err_dense < 2e-2, f"QSA dense attn mismatch: max_err={err_dense}"

    # Part B: Sparse QSA Indexer top-512 radix select at q_pos = 2201 (complete_groups = 550 > 512)
    # Test BOTH 100% VRAM AND dual-tier VRAM+host spill (live_idx_pages=64 -> groups 256..559 in idx_host!)
    n_groups = 560
    comp_k = round_bf16(rng.normal(0.0, 0.3, size=(n_groups, 128)).astype(np.float32))
    idx_qk = round_bf16(rng.normal(0.0, 0.4, size=(1, 640)).astype(np.float32))
    iq_nw = round_bf16(rng.normal(0.1, 0.1, size=(128,)).astype(np.float32))
    idx_page_bytes = 4 * 128 * 2  # num_qsa=1 -> 1024 B/page
    idx_total_bytes = num_pages * idx_page_bytes
    d_idx_vram = cu.alloc(idx_total_bytes)
    d_idx_host = cu.alloc(idx_total_bytes)
    d_idx_cap = cu.alloc(8)
    cu.copy_htod(d_idx_vram, f32_to_bf16_u16(comp_k).tobytes())
    cu.copy_htod(d_idx_cap, struct.pack("<Q", idx_total_bytes))
    d_iqk = cu.alloc(640 * 2)
    d_iqnw = cu.alloc(128 * 2)
    d_scws = cu.alloc(8 * max_groups * 4)
    cu.copy_htod(d_iqk, f32_to_bf16_u16(idx_qk).tobytes())
    cu.copy_htod(d_iqnw, f32_to_bf16_u16(iq_nw).tobytes())
    q_pos_sparse = 2201
    cu.copy_htod(d_pos, struct.pack("<i", q_pos_sparse))
    launch_pack(
        cu, "qwen4_qsa", "qsa_indexer_score_topk", (1, 1, 1), (256, 1, 1),
        struct.pack("<QQQQQQQQQQIIIIII", d_iqk, d_iqnw, d_pos, d_slot, d_idx_vram, d_idx_host, d_idx_cap, d_scws, d_tk_g, d_tk_c, 0, 1, max_groups, 1, 0, 0),
    )
    cu.synchronize()
    got_cnt = struct.unpack("<i", cu.copy_dtoh(d_tk_c, 4))[0]
    assert got_cnt == 512
    got_groups_bytes = cu.copy_dtoh(d_tk_g, 512 * 4)
    got_groups = set(np.frombuffer(got_groups_bytes, dtype=np.int32).tolist())
    got_scores = np.frombuffer(cu.copy_dtoh(d_scws, 550 * 4), dtype=np.float32)
    ref_order = np.argsort(-got_scores, kind="stable")[:512]
    assert got_groups == set(ref_order.tolist()), "QSA indexer radix top-512 mismatch!"

    # Split `comp_k` across VRAM (pages 0..63 = groups 0..255) and host (pages 64..159 = groups 256..559)!
    live_idx_pages = 64
    cu.copy_htod(d_idx_vram, bytes(idx_total_bytes))
    cu.copy_htod(d_idx_host, bytes(idx_total_bytes))
    cu.copy_htod(d_idx_vram, f32_to_bf16_u16(comp_k[: live_idx_pages * 4]).tobytes())
    cu.copy_htod(d_idx_host, f32_to_bf16_u16(comp_k[live_idx_pages * 4 :]).tobytes())
    cu.copy_htod(d_idx_cap, struct.pack("<Q", live_idx_pages * idx_page_bytes))
    launch_pack(
        cu, "qwen4_qsa", "qsa_indexer_score_topk", (1, 1, 1), (256, 1, 1),
        struct.pack("<QQQQQQQQQQIIIIII", d_iqk, d_iqnw, d_pos, d_slot, d_idx_vram, d_idx_host, d_idx_cap, d_scws, d_tk_g, d_tk_c, 0, 1, max_groups, 1, 0, 0),
    )
    cu.synchronize()
    assert cu.copy_dtoh(d_tk_g, 512 * 4) == got_groups_bytes, "Dual-tier idx_cache+idx_host top-512 mismatch!"

    # Part C: Split-SM BF16 MMA indexer (`qsa_indexer_score_split` + `qsa_indexer_radix_topk`)
    # AND fixed `[8, max_groups]` long-context chunked prefill fallback (`qsa_indexer_score_topk_chunked`)!
    # Keep dual-tier `live_idx_pages=64` active so split-SM and chunked MMA both test VRAM+host spill!
    n_tok_idx = 12
    idx_qk12 = round_bf16(rng.normal(0.0, 0.4, size=(n_tok_idx, 640)).astype(np.float32))
    d_iqk12 = cu.alloc(idx_qk12.size * 2)
    d_scws12 = cu.alloc(8 * max_groups * 4)  # Fixed [8, max_groups] matching manifest!
    d_tkg12 = cu.alloc(n_tok_idx * 512 * 4)
    d_tkc12 = cu.alloc(n_tok_idx * 4)
    d_pos12 = cu.alloc(n_tok_idx * 4)
    cu.copy_htod(d_iqk12, f32_to_bf16_u16(idx_qk12).tobytes())

    for tok_i, base_p in ((1, 2201), (8, 2207), (12, 2211), (8, 500)):
        pos_i = np.arange(base_p - tok_i + 1, base_p + 1, dtype=np.int32)
        cu.copy_htod(d_pos12, pos_i.tobytes())
        pack_i = struct.pack(
            "<QQQQQQQQQQIIIIII",
            d_iqk12, d_iqnw, d_pos12, d_slot, d_idx_vram, d_idx_host, d_idx_cap, d_scws12, d_tkg12, d_tkc12,
            0, 1, max_groups, tok_i, 0, 0,
        )
        grid_s1 = (1, 128, 1) if tok_i <= 8 else ((tok_i + 7) // 8, 8, 1)
        launch_pack(cu, "qwen4_qsa", "qsa_indexer_score_split", grid_s1, (128, 1, 1), pack_i)
        launch_pack(cu, "qwen4_qsa", "qsa_indexer_radix_topk", (tok_i, 1, 1), (512, 1, 1), pack_i)
        if tok_i >= 9:
            launch_pack(cu, "qwen4_qsa", "qsa_indexer_score_topk_chunked", (64, 1, 1), (256, 1, 1), pack_i)
        cu.synchronize()
        got_c = np.frombuffer(cu.copy_dtoh(d_tkc12, tok_i * 4), dtype=np.int32)
        if base_p <= 2050:
            assert np.all(got_c == 0), f"dense fast-exit failed: {got_c}"
        else:
            assert np.all(got_c == 512), f"sparse count failed: {got_c}"
            got_g = np.frombuffer(cu.copy_dtoh(d_tkg12, tok_i * 512 * 4), dtype=np.int32).reshape(tok_i, 512)
            for ti in range(tok_i):
                cg = (int(pos_i[ti]) + 1) // 4
                q_h = idx_qk12[ti, :512].reshape(4, 128)
                q_n = round_bf16(rms_norm_gemma(q_h, iq_nw))
                q_r = round_bf16(apply_partial_rope(q_n[None, :, :], np.array([pos_i[ti]]))[0])
                dots = comp_k[:cg].astype(np.float64) @ q_r.astype(np.float64).T
                ref_sc = (np.sum(np.maximum(dots, 0.0), axis=-1) / np.sqrt(128.0)).astype(np.float32)
                ref_g = np.sort(np.argsort(-ref_sc, kind="stable")[:512]).astype(np.int32)
                if tok_i <= 8:
                    got_sc = np.frombuffer(cu.copy_dtoh(d_scws12, tok_i * max_groups * 4), dtype=np.float32).reshape(tok_i, max_groups)
                    assert float(np.max(np.abs(got_sc[ti, :cg] - ref_sc))) < 1e-3, "split-SM indexer score drift vs FP64"
                    ref_g_exact = np.sort(np.argsort(-got_sc[ti, :cg], kind="stable")[:512]).astype(np.int32)
                    assert np.array_equal(got_g[ti], ref_g_exact), f"split-SM indexer top-512 mismatch tok={tok_i} ti={ti}"
                else:
                    # tok_i=12 with max_groups=640 (12*556 > 8*640) exercises `qsa_indexer_score_topk_chunked`!
                    # Cross-check BIT-EXACT against single-token `qsa_indexer_score_split` + `qsa_indexer_radix_topk`!
                    d_tkg1 = cu.alloc(512 * 4)
                    d_tkc1 = cu.alloc(4)
                    cu.copy_htod(d_pos, np.array([pos_i[ti]], dtype=np.int32).tobytes())
                    pack_1 = struct.pack(
                        "<QQQQQQQQQQIIIIII",
                        d_iqk12 + ti * 640 * 2, d_iqnw, d_pos, d_slot, d_idx_vram, d_idx_host, d_idx_cap,
                        d_scws, d_tkg1, d_tkc1, 0, 1, max_groups, 1, 0, 0,
                    )
                    launch_pack(cu, "qwen4_qsa", "qsa_indexer_score_split", (1, 128, 1), (128, 1, 1), pack_1)
                    launch_pack(cu, "qwen4_qsa", "qsa_indexer_radix_topk", (1, 1, 1), (512, 1, 1), pack_1)
                    cu.synchronize()
                    ref_1 = np.frombuffer(cu.copy_dtoh(d_tkg1, 512 * 4), dtype=np.int32)
                    assert np.array_equal(got_g[ti], ref_1), f"chunked long-ctx prefill indexer not bit-exact at ti={ti}!"

    # Part C2: FP8 E4M3FN compressed key indexer (`qsa_indexer_update_k_fp8` + `qsa_indexer_score_split_fp8` +
    # `qsa_indexer_score_topk_chunked_fp8`): verify scalar==fast-warp update parity, dual-tier VRAM+host spill,
    # FP64 accuracy, and bit-exact chunked long-context prefill parity!
    fp8_page_bytes = 528  # num_qsa=1 -> 4*128 + 4*4 = 528 B/page
    fp8_total_bytes = num_pages * fp8_page_bytes
    d_fp8_vram = cu.alloc(fp8_total_bytes)
    d_fp8_host = cu.alloc(fp8_total_bytes)
    d_fp8_cap = cu.alloc(8)
    # 1. Verify `qsa_indexer_update_k_fp8` scalar path == 4-warp fast path bit-exact across VRAM->host page boundary!
    upd_toks = 20  # 5 full 4-token groups (crosses page 0 -> page 1 with live_pages=1!)
    upd_iqk = round_bf16(rng.normal(0.0, 0.35, size=(upd_toks, 640)).astype(np.float32))
    upd_knw = round_bf16(rng.normal(0.1, 0.1, size=(128,)).astype(np.float32))
    d_up_iqk = cu.alloc(upd_iqk.size * 2)
    d_up_knw = cu.alloc(128 * 2)
    d_up_pos = cu.alloc(upd_toks * 4)
    d_up_rec_b = cu.alloc(2 * 4096)
    d_up_rec_s = cu.alloc(2 * 4096)
    d_up_v_b = cu.alloc(4 * fp8_page_bytes)
    d_up_h_b = cu.alloc(4 * fp8_page_bytes)
    d_up_v_s = cu.alloc(4 * fp8_page_bytes)
    d_up_h_s = cu.alloc(4 * fp8_page_bytes)
    cu.copy_htod(d_up_iqk, f32_to_bf16_u16(upd_iqk).tobytes())
    cu.copy_htod(d_up_knw, f32_to_bf16_u16(upd_knw).tobytes())
    cu.copy_htod(d_up_pos, np.arange(upd_toks, dtype=np.int32).tobytes())
    cu.copy_htod(d_fp8_cap, struct.pack("<Q", 1 * fp8_page_bytes))  # page 0 VRAM, page 1+ host
    cu.copy_htod(d_up_rec_b, bytes(2 * 4096))
    cu.copy_htod(d_up_rec_s, bytes(2 * 4096))
    cu.copy_htod(d_up_v_b, bytes(4 * fp8_page_bytes))
    cu.copy_htod(d_up_h_b, bytes(4 * fp8_page_bytes))
    cu.copy_htod(d_up_v_s, bytes(4 * fp8_page_bytes))
    cu.copy_htod(d_up_h_s, bytes(4 * fp8_page_bytes))
    launch_pack(
        cu, "qwen4_qsa", "qsa_indexer_update_k_fp8", (1, 1, 1), (128, 1, 1),
        struct.pack("<QQQQQQQQQQQIIIIII", d_up_iqk, d_up_knw, d_up_pos, d_slot, d_up_rec_b, d_up_v_b, d_up_h_b, d_fp8_cap, 0, 4096, 0, 0, 1, max_groups, upd_toks, 1, 0),
    )
    for st in range(upd_toks):
        cu.copy_htod(d_pos, struct.pack("<i", st))
        launch_pack(
            cu, "qwen4_qsa", "qsa_indexer_update_k_fp8", (1, 1, 1), (128, 1, 1),
            struct.pack("<QQQQQQQQQQQIIIIII", d_up_iqk + st * 640 * 2, d_up_knw, d_pos, d_slot, d_up_rec_s, d_up_v_s, d_up_h_s, d_fp8_cap, 0, 4096, 0, 0, 1, max_groups, 1, 1, 0),
        )
    cu.synchronize()
    assert cu.copy_dtoh(d_up_v_b, 4 * fp8_page_bytes) == cu.copy_dtoh(d_up_v_s, 4 * fp8_page_bytes), "FP8 idx update VRAM fast!=scalar!"
    assert cu.copy_dtoh(d_up_h_b, 4 * fp8_page_bytes) == cu.copy_dtoh(d_up_h_s, 4 * fp8_page_bytes), "FP8 idx update host fast!=scalar!"

    # 2. Pack `comp_k` into dual-tier FP8 pages (live_idx_pages=64 -> groups 0..255 VRAM, 256..559 host!)
    fp8_v_bytes = bytearray(fp8_total_bytes)
    fp8_h_bytes = bytearray(fp8_total_bytes)
    comp_k_deq = np.zeros_like(comp_k, dtype=np.float32)
    for g in range(n_groups):
        row = comp_k[g].astype(np.float32)
        amax = float(np.max(np.abs(row)))
        sc = max(amax / 448.0, 1e-30) if amax > 0.0 else 0.0
        inv_sc = (1.0 / sc) if sc > 0.0 else 0.0
        q_f8 = (row * inv_sc).astype(ml_dtypes.float8_e4m3fn)
        comp_k_deq[g] = q_f8.astype(np.float32) * sc
        pg = g >> 2
        sub_g = g & 3
        if pg < live_idx_pages:
            base = pg * fp8_page_bytes
            fp8_v_bytes[base + sub_g * 128 : base + (sub_g + 1) * 128] = q_f8.view(np.uint8).tobytes()
            fp8_v_bytes[base + 512 + sub_g * 4 : base + 512 + (sub_g + 1) * 4] = struct.pack("<f", sc)
        else:
            base = (pg - live_idx_pages) * fp8_page_bytes
            fp8_h_bytes[base + sub_g * 128 : base + (sub_g + 1) * 128] = q_f8.view(np.uint8).tobytes()
            fp8_h_bytes[base + 512 + sub_g * 4 : base + 512 + (sub_g + 1) * 4] = struct.pack("<f", sc)
    cu.copy_htod(d_fp8_vram, bytes(fp8_v_bytes))
    cu.copy_htod(d_fp8_host, bytes(fp8_h_bytes))
    cu.copy_htod(d_fp8_cap, struct.pack("<Q", live_idx_pages * fp8_page_bytes))

    for tok_i, base_p in ((1, 2201), (8, 2207), (12, 2211), (8, 500)):
        pos_i = np.arange(base_p - tok_i + 1, base_p + 1, dtype=np.int32)
        cu.copy_htod(d_pos12, pos_i.tobytes())
        pack_f = struct.pack(
            "<QQQQQQQQQQIIIIII",
            d_iqk12, d_iqnw, d_pos12, d_slot, d_fp8_vram, d_fp8_host, d_fp8_cap, d_scws12, d_tkg12, d_tkc12,
            0, 1, max_groups, tok_i, 0, 0,
        )
        grid_s1 = (1, 128, 1) if tok_i <= 8 else ((tok_i + 7) // 8, 8, 1)
        launch_pack(cu, "qwen4_qsa", "qsa_indexer_score_split_fp8", grid_s1, (128, 1, 1), pack_f)
        launch_pack(cu, "qwen4_qsa", "qsa_indexer_radix_topk", (tok_i, 1, 1), (512, 1, 1), pack_f)
        if tok_i >= 9:
            launch_pack(cu, "qwen4_qsa", "qsa_indexer_score_topk_chunked_fp8", (128, 1, 1), (256, 1, 1), pack_f)
        cu.synchronize()
        got_c = np.frombuffer(cu.copy_dtoh(d_tkc12, tok_i * 4), dtype=np.int32)
        if base_p <= 2050:
            assert np.all(got_c == 0), f"FP8 dense fast-exit failed: {got_c}"
        else:
            assert np.all(got_c == 512), f"FP8 sparse count failed: {got_c}"
            got_g = np.frombuffer(cu.copy_dtoh(d_tkg12, tok_i * 512 * 4), dtype=np.int32).reshape(tok_i, 512)
            for ti in range(tok_i):
                cg = (int(pos_i[ti]) + 1) // 4
                if tok_i <= 8:
                    q_h = idx_qk12[ti, :512].reshape(4, 128)
                    q_n = round_bf16(rms_norm_gemma(q_h, iq_nw))
                    q_r = apply_partial_rope(q_n[None, :, :], np.array([pos_i[ti]]))[0].astype(np.float16)
                    dots = comp_k_deq[:cg].astype(np.float64) @ q_r.astype(np.float64).T
                    ref_sc = (np.sum(np.maximum(dots, 0.0), axis=-1) / np.sqrt(128.0)).astype(np.float32)
                    got_sc = np.frombuffer(cu.copy_dtoh(d_scws12, tok_i * max_groups * 4), dtype=np.float32).reshape(tok_i, max_groups)
                    assert float(np.max(np.abs(got_sc[ti, :cg] - ref_sc))) < 2e-3, f"FP8 split-SM score drift vs FP64: {float(np.max(np.abs(got_sc[ti, :cg] - ref_sc)))}"
                    ref_g_exact = np.sort(np.argsort(-got_sc[ti, :cg], kind="stable")[:512]).astype(np.int32)
                    assert np.array_equal(got_g[ti], ref_g_exact), f"FP8 split-SM top-512 mismatch tok={tok_i} ti={ti}"
                else:
                    d_tkg1 = cu.alloc(512 * 4)
                    d_tkc1 = cu.alloc(4)
                    cu.copy_htod(d_pos, np.array([pos_i[ti]], dtype=np.int32).tobytes())
                    pack_1 = struct.pack(
                        "<QQQQQQQQQQIIIIII",
                        d_iqk12 + ti * 640 * 2, d_iqnw, d_pos, d_slot, d_fp8_vram, d_fp8_host, d_fp8_cap,
                        d_scws, d_tkg1, d_tkc1, 0, 1, max_groups, 1, 0, 0,
                    )
                    launch_pack(cu, "qwen4_qsa", "qsa_indexer_score_split_fp8", (1, 128, 1), (128, 1, 1), pack_1)
                    launch_pack(cu, "qwen4_qsa", "qsa_indexer_radix_topk", (1, 1, 1), (512, 1, 1), pack_1)
                    cu.synchronize()
                    ref_1 = np.frombuffer(cu.copy_dtoh(d_tkg1, 512 * 4), dtype=np.int32)
                    assert np.array_equal(got_g[ti], ref_1), f"FP8 chunked long-ctx prefill indexer not bit-exact at ti={ti}!"

    # Part C3: Adaptive multi-CTA parallel radix top-512 (`qsa_indexer_radix_p1` + `qsa_indexer_radix_p2`)
    # Bit-exact parity vs single-CTA `qsa_indexer_radix_topk` across 4K, 32K, 128K, 1M (262,144 groups) + ties + 3x self-reset!
    max_g_1m = 262144
    n_tok_m = 5
    sc_1m = rng.uniform(0.0, 20.0, size=(n_tok_m, max_g_1m)).astype(np.float32)
    # Row 3: massive tie at boundary (thousands of identical scores); Row 4: sparse positive + 262K exact zeros
    sc_1m[3, 100:5000] = 12.5
    sc_1m[4, :] = 0.0
    sc_1m[4, [7, 500, 12345, 200000, 260000]] = np.array([3.5, 1.2, 8.8, 0.5, 4.1], dtype=np.float32)
    d_sc_1m = cu.alloc(sc_1m.nbytes)
    d_rws = cu.alloc(8 * 12832 * 4)
    d_pos_m = cu.alloc(n_tok_m * 4)
    d_tkg_ref = cu.alloc(n_tok_m * 512 * 4)
    d_tkc_ref = cu.alloc(n_tok_m * 4)
    d_tkg_par = cu.alloc(n_tok_m * 512 * 4)
    d_tkc_par = cu.alloc(n_tok_m * 4)
    cu.copy_htod(d_sc_1m, sc_1m.tobytes())
    cu.copy_htod(d_rws, bytes(8 * 12832 * 4))
    pos_m = np.array([1500, 4095, 131071, 1048575, 1048575], dtype=np.int32)
    cu.copy_htod(d_pos_m, pos_m.tobytes())
    pack_ref = struct.pack(
        "<QQQQQQQQQQIIIIIIQQQII",
        0, 0, d_pos_m, d_slot, 0, 0, 0, d_sc_1m, d_tkg_ref, d_tkc_ref,
        0, 1, max_g_1m, n_tok_m, 0, 1, 0, 0, 0, 0, 0,
    )
    pack_par = struct.pack(
        "<QQQQQQQQQQIIIIIIQQQII",
        0, 0, d_pos_m, d_slot, 0, 0, 0, d_sc_1m, d_tkg_par, d_tkc_par,
        0, 1, max_g_1m, n_tok_m, 0, 1, 0, 0, 0, 0, 0,
    )
    cu.launch("qwen4_qsa", "qsa_indexer_radix_topk", (n_tok_m, 1, 1), (512, 1, 1), [(ctypes.c_ubyte * 136)(*pack_ref)])
    for rep in range(3):
        p_arr = (ctypes.c_ubyte * 136)(*pack_par)
        cu.launch("qwen4_qsa", "qsa_indexer_radix_p1", (n_tok_m, 32, 1), (256, 1, 1), [p_arr, ctypes.c_uint64(d_rws)])
        cu.launch("qwen4_qsa", "qsa_indexer_radix_p2", (n_tok_m, 32, 1), (256, 1, 1), [p_arr, ctypes.c_uint64(d_rws)])
        cu.synchronize()
        got_c_par = np.frombuffer(cu.copy_dtoh(d_tkc_par, n_tok_m * 4), dtype=np.int32)
        ref_c_par = np.frombuffer(cu.copy_dtoh(d_tkc_ref, n_tok_m * 4), dtype=np.int32)
        assert np.array_equal(got_c_par, ref_c_par), f"multi-CTA radix count mismatch rep={rep}: {got_c_par} vs {ref_c_par}"
        got_g_par = np.frombuffer(cu.copy_dtoh(d_tkg_par, n_tok_m * 512 * 4), dtype=np.int32).reshape(n_tok_m, 512)
        ref_g_par = np.frombuffer(cu.copy_dtoh(d_tkg_ref, n_tok_m * 512 * 4), dtype=np.int32).reshape(n_tok_m, 512)
        for ti in (1, 2, 3, 4):
            assert np.array_equal(got_g_par[ti], ref_g_par[ti]), f"multi-CTA radix top-512 mismatch rep={rep} ti={ti}"

    # Part D: GQA 8:1 BF16 MMA attention (`qsa_sparse_gqa_attn_mma` + `qsa_sparse_gqa_reduce_gate` +
    # `qsa_sparse_gqa_prefill_mma`): dense pos=0..4, split_k=1/8/32, sparse union, dual-tier KV spill,
    # and bit-exact chunk invariance (8 vs 4+4)!
    d_pacc = cu.alloc(64 * 16 * 256 * 4)
    d_pml = cu.alloc(64 * 16 * 2 * 4)
    d_aout_mma = cu.alloc(t_len * 16 * 256 * 2)
    cu.copy_htod(d_pos, np.arange(t_len, dtype=np.int32).tobytes())
    cu.copy_htod(d_tk_c, np.zeros(t_len, dtype=np.int32).tobytes())
    for sk in (1, 8):
        pack_m = struct.pack(
            "<QQQQQQQQQQQQIIII",
            d_qout, d_gout, d_kv, d_kv_host, d_kv_cap, d_pos, d_slot, d_tk_g, d_tk_c, d_aout_mma, d_pacc, d_pml,
            0, 1, t_len, max_ctx,
        )
        launch_pack(cu, "qwen4_qsa", "qsa_sparse_gqa_attn_mma", (t_len, 2, sk), (128, 1, 1), pack_m)
        if sk > 1:
            launch_pack(
                cu, "qwen4_qsa", "qsa_sparse_gqa_reduce_gate", (t_len, 16, 1), (256, 1, 1),
                struct.pack("<QQQQII", d_pacc, d_pml, d_gout, d_aout_mma, t_len, sk),
            )
        cu.synchronize()
        got_m = bf16_u16_to_f32(np.frombuffer(cu.copy_dtoh(d_aout_mma, t_len * 16 * 256 * 2), dtype=np.uint16).reshape(t_len, 16, 256))
        err_m = float(np.max(np.abs(got_m - ref_attn)))
        assert err_m < 2e-2, f"QSA MMA dense (sk={sk}) mismatch: max_err={err_m}"

    # Verify decode split_k=32 on token 4 (pos=4)
    cu.copy_htod(d_pos, np.array([4], dtype=np.int32).tobytes())
    pack_d1 = struct.pack(
        "<QQQQQQQQQQQQIIII",
        d_qout + 4 * 16 * 256 * 2, d_gout + 4 * 16 * 256 * 2, d_kv, d_kv_host, d_kv_cap, d_pos, d_slot, d_tk_g, d_tk_c, d_aout_mma, d_pacc, d_pml,
        0, 1, 1, max_ctx,
    )
    launch_pack(cu, "qwen4_qsa", "qsa_sparse_gqa_attn_mma", (1, 2, 32), (128, 1, 1), pack_d1)
    launch_pack(
        cu, "qwen4_qsa", "qsa_sparse_gqa_reduce_gate", (1, 16, 1), (256, 1, 1),
        struct.pack("<QQQQII", d_pacc, d_pml, d_gout + 4 * 16 * 256 * 2, d_aout_mma, 1, 32),
    )
    cu.synchronize()
    got_d1 = bf16_u16_to_f32(np.frombuffer(cu.copy_dtoh(d_aout_mma, 16 * 256 * 2), dtype=np.uint16).reshape(16, 256))
    assert float(np.max(np.abs(got_d1 - ref_attn[4]))) < 2e-2, "QSA MMA decode split_k=32 mismatch"

    # Verify 4-token shared-KV prefill kernel on dense + mixed dense/sparse + sparse union (tokens=10)
    # AND dual-tier VRAM+host KV spill (`live_kv_pages=64`, spilling pages 64..159 to `kv_host`)
    # AND bit-exact chunk invariance (tokens=8 vs 4+4 under split_k=8)!
    t_pf = 10
    kv_pf = f32_to_bf16_u16(rng.normal(0.0, 0.3, size=(num_pages, 2, 16, 2, 256)).astype(np.float32))
    q_pf = f32_to_bf16_u16(rng.normal(0.0, 0.5, size=(t_pf, 16, 256)).astype(np.float32))
    g_pf = f32_to_bf16_u16(rng.normal(0.0, 0.5, size=(t_pf, 16, 256)).astype(np.float32))
    cu.copy_htod(d_kv, kv_pf.tobytes())
    cu.copy_htod(d_kv_cap, struct.pack("<Q", kv_bytes))
    d_qpf = cu.alloc(q_pf.nbytes); cu.copy_htod(d_qpf, q_pf.tobytes())
    d_gpf = cu.alloc(g_pf.nbytes); cu.copy_htod(d_gpf, g_pf.tobytes())
    d_opf1 = cu.alloc(q_pf.nbytes); d_opf2 = cu.alloc(q_pf.nbytes); d_opf3 = cu.alloc(q_pf.nbytes)
    pos_mix = np.arange(2046, 2046 + t_pf, dtype=np.int32)
    cnt_mix = np.array([0 if (int(p) + 1) // 4 <= 512 else 512 for p in pos_mix], dtype=np.int32)
    grp_mix = np.array([np.sort(rng.choice(513, 512, replace=False)) for _ in range(t_pf)], dtype=np.int32)
    cu.copy_htod(d_pos12, pos_mix.tobytes())
    cu.copy_htod(d_tkc12, cnt_mix.tobytes())
    cu.copy_htod(d_tkg12, grp_mix.tobytes())
    launch_pack(
        cu, "qwen4_qsa", "qsa_sparse_gqa_attn_and_gate", (t_pf, 16, 1), (256, 1, 1),
        struct.pack("<QQQQQQQQQQIIII", d_qpf, d_gpf, d_kv, d_kv_host, d_kv_cap, d_pos12, d_slot, d_tkg12, d_tkc12, d_opf1, 0, 1, t_pf, max_ctx),
    )
    launch_pack(
        cu, "qwen4_qsa", "qsa_sparse_gqa_prefill_mma", ((t_pf + 3) // 4, 2, 1), (128, 1, 1),
        struct.pack("<QQQQQQQQQQQQIIII", d_qpf, d_gpf, d_kv, d_kv_host, d_kv_cap, d_pos12, d_slot, d_tkg12, d_tkc12, d_opf2, d_pacc, d_pml, 0, 1, t_pf, max_ctx),
    )
    cu.synchronize()
    o_ref_pf_bytes = cu.copy_dtoh(d_opf1, q_pf.nbytes)
    o_got_pf_bytes = cu.copy_dtoh(d_opf2, q_pf.nbytes)
    o_ref_pf = bf16_u16_to_f32(np.frombuffer(o_ref_pf_bytes, dtype=np.uint16))
    o_got_pf = bf16_u16_to_f32(np.frombuffer(o_got_pf_bytes, dtype=np.uint16))
    cos_pf = float(np.dot(o_ref_pf, o_got_pf) / (np.linalg.norm(o_ref_pf) * np.linalg.norm(o_got_pf) + 1e-12))
    assert cos_pf > 0.9999 and float(np.max(np.abs(o_ref_pf - o_got_pf))) < 2e-2, f"QSA prefill MMA mismatch cos={cos_pf}"

    # Now split KV across VRAM (pages 0..63) + host (pages 64..159) and assert BIT-EXACT match on BOTH kernels!
    live_kv_pages = 64
    cu.copy_htod(d_kv, bytes(kv_bytes))
    cu.copy_htod(d_kv_host, bytes(kv_bytes))
    cu.copy_htod(d_kv, kv_pf[:live_kv_pages].tobytes())
    cu.copy_htod(d_kv_host, kv_pf[live_kv_pages:].tobytes())
    cu.copy_htod(d_kv_cap, struct.pack("<Q", live_kv_pages * kv_page_bytes))
    launch_pack(
        cu, "qwen4_qsa", "qsa_sparse_gqa_attn_and_gate", (t_pf, 16, 1), (256, 1, 1),
        struct.pack("<QQQQQQQQQQIIII", d_qpf, d_gpf, d_kv, d_kv_host, d_kv_cap, d_pos12, d_slot, d_tkg12, d_tkc12, d_opf3, 0, 1, t_pf, max_ctx),
    )
    cu.synchronize()
    assert cu.copy_dtoh(d_opf3, q_pf.nbytes) == o_ref_pf_bytes, "Dual-tier KV spill mismatch on attn_and_gate!"
    launch_pack(
        cu, "qwen4_qsa", "qsa_sparse_gqa_prefill_mma", ((t_pf + 3) // 4, 2, 1), (128, 1, 1),
        struct.pack("<QQQQQQQQQQQQIIII", d_qpf, d_gpf, d_kv, d_kv_host, d_kv_cap, d_pos12, d_slot, d_tkg12, d_tkc12, d_opf3, d_pacc, d_pml, 0, 1, t_pf, max_ctx),
    )
    cu.synchronize()
    assert cu.copy_dtoh(d_opf3, q_pf.nbytes) == o_got_pf_bytes, "Dual-tier KV spill mismatch on prefill_mma!"

    # Bit-exact chunk invariance under dual-tier KV spill: tokens=8 vs 4+4 under split_k=8!
    pack_8 = struct.pack(
        "<QQQQQQQQQQQQIIII",
        d_qpf, d_gpf, d_kv, d_kv_host, d_kv_cap, d_pos12, d_slot, d_tkg12, d_tkc12, d_opf1, d_pacc, d_pml, 0, 1, 8, max_ctx,
    )
    launch_pack(cu, "qwen4_qsa", "qsa_sparse_gqa_attn_mma", (8, 2, 8), (128, 1, 1), pack_8)
    launch_pack(
        cu, "qwen4_qsa", "qsa_sparse_gqa_reduce_gate", (8, 16, 1), (256, 1, 1),
        struct.pack("<QQQQII", d_pacc, d_pml, d_gpf, d_opf1, 8, 8),
    )
    cu.synchronize()
    out_8_bytes = cu.copy_dtoh(d_opf1, 8 * 16 * 256 * 2)
    chunks_4 = []
    for off_t in (0, 4):
        pack_4 = struct.pack(
            "<QQQQQQQQQQQQIIII",
            d_qpf + off_t * 16 * 256 * 2, d_gpf + off_t * 16 * 256 * 2, d_kv, d_kv_host, d_kv_cap,
            d_pos12 + off_t * 4, d_slot, d_tkg12 + off_t * 512 * 4, d_tkc12 + off_t * 4,
            d_opf2, d_pacc, d_pml, 0, 1, 4, max_ctx,
        )
        launch_pack(cu, "qwen4_qsa", "qsa_sparse_gqa_attn_mma", (4, 2, 8), (128, 1, 1), pack_4)
        launch_pack(
            cu, "qwen4_qsa", "qsa_sparse_gqa_reduce_gate", (4, 16, 1), (256, 1, 1),
            struct.pack("<QQQQII", d_pacc, d_pml, d_gpf + off_t * 16 * 256 * 2, d_opf2, 4, 8),
        )
        cu.synchronize()
        chunks_4.append(cu.copy_dtoh(d_opf2, 4 * 16 * 256 * 2))
    assert b"".join(chunks_4) == out_8_bytes, "QSA MMA chunk invariance (8 vs 4+4) failed!"

    # Part E: FP8 E4M3FN KV cache (`qsa_qk_norm_rope_cache_fp8`, `qsa_sparse_gqa_attn_mma_fp8`,
    # `qsa_sparse_gqa_prefill_mma_fp8`) accuracy vs FP64 reference + dual-tier VRAM/host spill parity!
    fp8_page_bytes = 2 * (16 * 2 * 256 + 16 * 2 * 8 * 2)  # 17,408 B for 1 QSA layer
    d_kv_fp8 = cu.alloc(2 * fp8_page_bytes)
    d_kv_fp8_host = cu.alloc(2 * fp8_page_bytes)
    d_kv_fp8_cap = cu.alloc(8)
    cu.copy_htod(d_kv_fp8, bytes(2 * fp8_page_bytes))
    cu.copy_htod(d_kv_fp8_host, bytes(2 * fp8_page_bytes))
    cu.copy_htod(d_kv_fp8_cap, struct.pack("<Q", 2 * fp8_page_bytes))
    d_qout_fp8 = cu.alloc(t_len * 16 * 256 * 2)
    d_gout_fp8 = cu.alloc(t_len * 16 * 256 * 2)
    d_aout_fp8 = cu.alloc(t_len * 16 * 256 * 2)
    cu.copy_htod(d_pos, np.arange(t_len, dtype=np.int32).tobytes())
    cu.copy_htod(d_tk_c, np.zeros(t_len, dtype=np.int32).tobytes())
    launch_pack(
        cu, "qwen4_qsa", "qsa_qk_norm_rope_cache_fp8", (t_len, 18, 1), (256, 1, 1),
        struct.pack(
            "<QQQQQQQQQQQQIIIIII",
            d_qg, d_kin, d_vin, d_qnw, d_knw, d_pos, d_slot, d_kv_fp8, d_kv_fp8_host, d_kv_fp8_cap,
            d_qout_fp8, d_gout_fp8, 0, 1, t_len, max_ctx, 0, 0,
        ),
    )
    for sk in (1, 8):
        launch_pack(
            cu, "qwen4_qsa", "qsa_sparse_gqa_attn_mma_fp8", (t_len, 2, sk), (128, 1, 1),
            struct.pack(
                "<QQQQQQQQQQQQIIII",
                d_qout_fp8, d_gout_fp8, d_kv_fp8, d_kv_fp8_host, d_kv_fp8_cap, d_pos, d_slot, d_tk_g, d_tk_c,
                d_aout_fp8, d_pacc, d_pml, 0, 1, t_len, max_ctx,
            ),
        )
        if sk > 1:
            launch_pack(
                cu, "qwen4_qsa", "qsa_sparse_gqa_reduce_gate", (t_len, 16, 1), (256, 1, 1),
                struct.pack("<QQQQII", d_pacc, d_pml, d_gout_fp8, d_aout_fp8, t_len, sk),
            )
        cu.synchronize()
        got_fp8 = bf16_u16_to_f32(np.frombuffer(cu.copy_dtoh(d_aout_fp8, t_len * 16 * 256 * 2), dtype=np.uint16).reshape(t_len, 16, 256))
        cos_fp8 = float(np.dot(got_fp8.ravel(), ref_attn.ravel()) / (np.linalg.norm(got_fp8) * np.linalg.norm(ref_attn) + 1e-12))
        assert cos_fp8 > 0.998, f"FP8 KV MMA (sk={sk}) cosine too low: {cos_fp8}"

    launch_pack(
        cu, "qwen4_qsa", "qsa_sparse_gqa_prefill_mma_fp8", ((t_len + 3) // 4, 2, 1), (128, 1, 1),
        struct.pack(
            "<QQQQQQQQQQQQIIII",
            d_qout_fp8, d_gout_fp8, d_kv_fp8, d_kv_fp8_host, d_kv_fp8_cap, d_pos, d_slot, d_tk_g, d_tk_c,
            d_aout_fp8, d_pacc, d_pml, 0, 1, t_len, max_ctx,
        ),
    )
    cu.synchronize()
    fp8_pf_vram_bytes = cu.copy_dtoh(d_aout_fp8, t_len * 16 * 256 * 2)
    got_fp8_pf = bf16_u16_to_f32(np.frombuffer(fp8_pf_vram_bytes, dtype=np.uint16).reshape(t_len, 16, 256))
    cos_fp8_pf = float(np.dot(got_fp8_pf.ravel(), ref_attn.ravel()) / (np.linalg.norm(got_fp8_pf) * np.linalg.norm(ref_attn) + 1e-12))
    assert cos_fp8_pf > 0.998, f"FP8 KV prefill MMA cosine too low: {cos_fp8_pf}"

    cu.copy_htod(d_kv_fp8, bytes(2 * fp8_page_bytes))
    cu.copy_htod(d_kv_fp8_host, bytes(2 * fp8_page_bytes))
    cu.copy_htod(d_kv_fp8_cap, struct.pack("<Q", 0))  # 0 VRAM pages -> force 100% host spill!
    launch_pack(
        cu, "qwen4_qsa", "qsa_qk_norm_rope_cache_fp8", (t_len, 18, 1), (256, 1, 1),
        struct.pack(
            "<QQQQQQQQQQQQIIIIII",
            d_qg, d_kin, d_vin, d_qnw, d_knw, d_pos, d_slot, d_kv_fp8, d_kv_fp8_host, d_kv_fp8_cap,
            d_qout_fp8, d_gout_fp8, 0, 1, t_len, max_ctx, 0, 0,
        ),
    )
    launch_pack(
        cu, "qwen4_qsa", "qsa_sparse_gqa_prefill_mma_fp8", ((t_len + 3) // 4, 2, 1), (128, 1, 1),
        struct.pack(
            "<QQQQQQQQQQQQIIII",
            d_qout_fp8, d_gout_fp8, d_kv_fp8, d_kv_fp8_host, d_kv_fp8_cap, d_pos, d_slot, d_tk_g, d_tk_c,
            d_aout_fp8, d_pacc, d_pml, 0, 1, t_len, max_ctx,
        ),
    )
    cu.synchronize()
    assert cu.copy_dtoh(d_aout_fp8, t_len * 16 * 256 * 2) == fp8_pf_vram_bytes, "FP8 KV dual-tier spill not bit-exact!"

    # Part F: Q8_0 (k8v8) and K8V4 quantized KV caches (accuracy vs FP64 + dual-tier VRAM/host spill parity!)
    for kv_tag, kv_pb, cos_min in (("_q8", fp8_page_bytes, 0.9995), ("_k8v4", 13312, 0.990)):
        d_kv_q = cu.alloc(2 * kv_pb)
        d_kv_qh = cu.alloc(2 * kv_pb)
        d_kv_qc = cu.alloc(8)
        cu.copy_htod(d_kv_q, bytes(2 * kv_pb))
        cu.copy_htod(d_kv_qh, bytes(2 * kv_pb))
        cu.copy_htod(d_kv_qc, struct.pack("<Q", 2 * kv_pb))
        launch_pack(
            cu, "qwen4_qsa", f"qsa_qk_norm_rope_cache{kv_tag}", (t_len, 18, 1), (256, 1, 1),
            struct.pack(
                "<QQQQQQQQQQQQIIIIII",
                d_qg, d_kin, d_vin, d_qnw, d_knw, d_pos, d_slot, d_kv_q, d_kv_qh, d_kv_qc,
                d_qout_fp8, d_gout_fp8, 0, 1, t_len, max_ctx, 0, 0,
            ),
        )
        for sk in (1, 8):
            launch_pack(
                cu, "qwen4_qsa", f"qsa_sparse_gqa_attn_mma{kv_tag}", (t_len, 2, sk), (128, 1, 1),
                struct.pack(
                    "<QQQQQQQQQQQQIIII",
                    d_qout_fp8, d_gout_fp8, d_kv_q, d_kv_qh, d_kv_qc, d_pos, d_slot, d_tk_g, d_tk_c,
                    d_aout_fp8, d_pacc, d_pml, 0, 1, t_len, max_ctx,
                ),
            )
            if sk > 1:
                launch_pack(
                    cu, "qwen4_qsa", "qsa_sparse_gqa_reduce_gate", (t_len, 16, 1), (256, 1, 1),
                    struct.pack("<QQQQII", d_pacc, d_pml, d_gout_fp8, d_aout_fp8, t_len, sk),
                )
            cu.synchronize()
            got_q = bf16_u16_to_f32(np.frombuffer(cu.copy_dtoh(d_aout_fp8, t_len * 16 * 256 * 2), dtype=np.uint16).reshape(t_len, 16, 256))
            cos_q = float(np.dot(got_q.ravel(), ref_attn.ravel()) / (np.linalg.norm(got_q) * np.linalg.norm(ref_attn) + 1e-12))
            assert cos_q > cos_min, f"KV{kv_tag} MMA (sk={sk}) cosine too low: {cos_q}"

        launch_pack(
            cu, "qwen4_qsa", f"qsa_sparse_gqa_prefill_mma{kv_tag}", ((t_len + 3) // 4, 2, 1), (128, 1, 1),
            struct.pack(
                "<QQQQQQQQQQQQIIII",
                d_qout_fp8, d_gout_fp8, d_kv_q, d_kv_qh, d_kv_qc, d_pos, d_slot, d_tk_g, d_tk_c,
                d_aout_fp8, d_pacc, d_pml, 0, 1, t_len, max_ctx,
            ),
        )
        cu.synchronize()
        q_pf_vram = cu.copy_dtoh(d_aout_fp8, t_len * 16 * 256 * 2)
        got_q_pf = bf16_u16_to_f32(np.frombuffer(q_pf_vram, dtype=np.uint16).reshape(t_len, 16, 256))
        cos_q_pf = float(np.dot(got_q_pf.ravel(), ref_attn.ravel()) / (np.linalg.norm(got_q_pf) * np.linalg.norm(ref_attn) + 1e-12))
        assert cos_q_pf > cos_min, f"KV{kv_tag} prefill MMA cosine too low: {cos_q_pf}"

        cu.copy_htod(d_kv_q, bytes(2 * kv_pb))
        cu.copy_htod(d_kv_qh, bytes(2 * kv_pb))
        cu.copy_htod(d_kv_qc, struct.pack("<Q", 0))
        launch_pack(
            cu, "qwen4_qsa", f"qsa_qk_norm_rope_cache{kv_tag}", (t_len, 18, 1), (256, 1, 1),
            struct.pack(
                "<QQQQQQQQQQQQIIIIII",
                d_qg, d_kin, d_vin, d_qnw, d_knw, d_pos, d_slot, d_kv_q, d_kv_qh, d_kv_qc,
                d_qout_fp8, d_gout_fp8, 0, 1, t_len, max_ctx, 0, 0,
            ),
        )
        launch_pack(
            cu, "qwen4_qsa", f"qsa_sparse_gqa_prefill_mma{kv_tag}", ((t_len + 3) // 4, 2, 1), (128, 1, 1),
            struct.pack(
                "<QQQQQQQQQQQQIIII",
                d_qout_fp8, d_gout_fp8, d_kv_q, d_kv_qh, d_kv_qc, d_pos, d_slot, d_tk_g, d_tk_c,
                d_aout_fp8, d_pacc, d_pml, 0, 1, t_len, max_ctx,
            ),
        )
        cu.synchronize()
        assert cu.copy_dtoh(d_aout_fp8, t_len * 16 * 256 * 2) == q_pf_vram, f"KV{kv_tag} dual-tier spill not bit-exact!"

    # Part F2: High-context (>4K) streaming 4-way sorted-merge union parity for `qsa_sparse_gqa_prefill_mma_q8`
    # Uses group IDs in [0..2047] (> old kUnionCap=1024!) with overlapping 512-group selections + tail tokens.
    hi_pages = 520  # 8,320 tokens = 2,080 compressed groups
    hi_max_ctx = hi_pages * 16
    hi_t = 8
    kv_q8_hi = rng.integers(0, 256, size=(hi_pages * fp8_page_bytes,), dtype=np.uint8)
    # Give valid small FP16 scales in the scale region of every page so dequant stays finite & well-conditioned
    kv_q8_hi_pages = kv_q8_hi.reshape(hi_pages, fp8_page_bytes)
    sc_h_bytes = np.full((hi_pages, 16 * 2 * 8), 0.01, dtype=np.float16).view(np.uint8).reshape(hi_pages, 512)
    kv_q8_hi_pages[:, 8192:8704] = sc_h_bytes
    kv_q8_hi_pages[:, 8704 + 8192 : 8704 + 8704] = sc_h_bytes
    d_kv_hi = cu.alloc(kv_q8_hi.nbytes)
    d_kv_hi_cap = cu.alloc(8)
    cu.copy_htod(d_kv_hi, kv_q8_hi.tobytes())
    cu.copy_htod(d_kv_hi_cap, struct.pack("<Q", kv_q8_hi.nbytes))
    q_hi = f32_to_bf16_u16(rng.normal(0.0, 0.4, size=(hi_t, 16, 256)).astype(np.float32))
    g_hi = f32_to_bf16_u16(rng.normal(0.0, 0.4, size=(hi_t, 16, 256)).astype(np.float32))
    d_q_hi = cu.alloc(q_hi.nbytes); cu.copy_htod(d_q_hi, q_hi.tobytes())
    d_g_hi = cu.alloc(g_hi.nbytes); cu.copy_htod(d_g_hi, g_hi.tobytes())
    d_o_hi_ref = cu.alloc(q_hi.nbytes); d_o_hi_pf = cu.alloc(q_hi.nbytes)
    pos_hi = np.arange(8192, 8192 + hi_t, dtype=np.int32)
    cnt_hi = np.full(hi_t, 512, dtype=np.int32)
    shared_core = rng.choice(2040, 420, replace=False)
    grp_hi = np.array([
        np.sort(np.concatenate([shared_core, rng.choice(np.setdiff1d(np.arange(2040), shared_core), 92, replace=False)]))
        for _ in range(hi_t)
    ], dtype=np.int32)
    d_pos_hi = cu.alloc(pos_hi.nbytes); cu.copy_htod(d_pos_hi, pos_hi.tobytes())
    d_cnt_hi = cu.alloc(cnt_hi.nbytes); cu.copy_htod(d_cnt_hi, cnt_hi.tobytes())
    d_grp_hi = cu.alloc(grp_hi.nbytes); cu.copy_htod(d_grp_hi, grp_hi.tobytes())
    launch_pack(
        cu, "qwen4_qsa", "qsa_sparse_gqa_attn_mma_q8", (hi_t, 2, 1), (128, 1, 1),
        struct.pack("<QQQQQQQQQQQQIIII", d_q_hi, d_g_hi, d_kv_hi, d_kv_hi, d_kv_hi_cap, d_pos_hi, d_slot, d_grp_hi, d_cnt_hi, d_o_hi_ref, d_pacc, d_pml, 0, 1, hi_t, hi_max_ctx),
    )
    launch_pack(
        cu, "qwen4_qsa", "qsa_sparse_gqa_prefill_mma_q8", ((hi_t + 3) // 4, 2, 1), (128, 1, 1),
        struct.pack("<QQQQQQQQQQQQIIII", d_q_hi, d_g_hi, d_kv_hi, d_kv_hi, d_kv_hi_cap, d_pos_hi, d_slot, d_grp_hi, d_cnt_hi, d_o_hi_pf, d_pacc, d_pml, 0, 1, hi_t, hi_max_ctx),
    )
    cu.synchronize()
    o_hi_ref = bf16_u16_to_f32(np.frombuffer(cu.copy_dtoh(d_o_hi_ref, q_hi.nbytes), dtype=np.uint16))
    o_hi_pf = bf16_u16_to_f32(np.frombuffer(cu.copy_dtoh(d_o_hi_pf, q_hi.nbytes), dtype=np.uint16))
    cos_hi = float(np.dot(o_hi_ref, o_hi_pf) / (np.linalg.norm(o_hi_ref) * np.linalg.norm(o_hi_pf) + 1e-12))
    assert cos_hi > 0.9999 and float(np.max(np.abs(o_hi_ref - o_hi_pf))) < 2e-2, f"High-ctx streaming union QSA prefill mismatch cos={cos_hi}"

    print(f"L0 GPU qwen4_qsa (1M on-the-fly RoPE + dual-tier KV/idx spill + chunked MMA idx + GQA MMA + FP8/Q8/K8V4 KV): PASS (max_err={err_dense:.2e}, cos_pf={cos_pf:.6f}, cos_fp8={cos_fp8_pf:.6f})")


def test_gpu_moe_and_cpu_parity(cu: CudaDriver, kernels_dir: Path, rng: np.random.Generator) -> None:
    # Verify router softmax+top8+renorm, LRU planner + VMM shrink, UVA gather, GPU NVFP4 MoE,
    # combine_shared, 20x bit-exact determinism, AND GPU==CPU NVFP4 MoE numerical parity!
    tokens = 2
    router_logits = rng.normal(0.0, 2.0, size=(tokens, NUM_EXPERTS)).astype(np.float32)
    router_logits[0, 5] = 40.0  # Extreme logit test
    d_rlog = cu.alloc(router_logits.size * 4)
    d_tids = cu.alloc(tokens * TOP_K * 4)
    d_tw = cu.alloc(tokens * TOP_K * 4)
    cu.copy_htod(d_rlog, router_logits.tobytes())
    cu.launch(
        "qwen4_moe", "moe_router_topk", (tokens, 1, 1), (256, 1, 1),
        [ctypes.c_uint64(d_rlog), ctypes.c_uint64(d_tids), ctypes.c_uint64(d_tw), ctypes.c_uint32(tokens)],
    )
    cu.synchronize()
    got_ids = np.frombuffer(cu.copy_dtoh(d_tids, tokens * TOP_K * 4), dtype=np.int32).reshape(tokens, TOP_K)
    got_w = np.frombuffer(cu.copy_dtoh(d_tw, tokens * TOP_K * 4), dtype=np.float32).reshape(tokens, TOP_K)

    for t in range(tokens):
        r = router_logits[t].astype(np.float64)
        p = np.exp(r - np.max(r))
        p /= np.sum(p)
        top = np.argsort(-p, kind="stable")[:TOP_K]
        rw = p[top]
        rw = round_bf16((rw / np.sum(rw)).astype(np.float32))
        assert np.array_equal(got_ids[t], top)
        assert float(np.max(np.abs(got_w[t] - rw))) < 1e-4

    # Build synthetic 1-layer expert pool with 16 active experts
    uniq_eids = sorted(set(got_ids.ravel().tolist()))
    host_exp_w = bytearray(NUM_EXPERTS * EXPERT_W_BYTES)
    host_exp_s = bytearray(NUM_EXPERTS * EXPERT_S_BYTES)
    scale2 = np.zeros((NUM_EXPERTS, 3), dtype=np.float32)
    refs = {}
    for eid in uniq_eids:
        w_blob, s_blob, s2, ref = make_synthetic_expert_blob(rng)
        host_exp_w[eid * EXPERT_W_BYTES : (eid + 1) * EXPERT_W_BYTES] = w_blob
        host_exp_s[eid * EXPERT_S_BYTES : (eid + 1) * EXPERT_S_BYTES] = s_blob
        scale2[eid] = s2
        refs[eid] = ref

    x_in = round_bf16(rng.normal(0.0, 0.5, size=(tokens, HIDDEN)).astype(np.float32))
    shared_out = round_bf16(rng.normal(0.0, 0.3, size=(tokens, HIDDEN)).astype(np.float32))
    shared_gw = round_bf16(rng.normal(0.0, 0.1, size=(HIDDEN,)).astype(np.float32))

    max_slots = 32
    d_host_w = cu.alloc(len(host_exp_w), zero=False)
    cu.copy_htod(d_host_w, host_exp_w)
    d_host_s = cu.alloc(len(host_exp_s), zero=False)
    cu.copy_htod(d_host_s, host_exp_s)
    d_cache = cu.alloc(max_slots * EXPERT_BYTES)
    d_s2 = cu.alloc(scale2.nbytes)
    cu.copy_htod(d_s2, scale2.tobytes())
    d_x = cu.alloc(x_in.size * 2)
    cu.copy_htod(d_x, f32_to_bf16_u16(x_in).tobytes())
    d_sh_out = cu.alloc(shared_out.size * 2)
    cu.copy_htod(d_sh_out, f32_to_bf16_u16(shared_out).tobytes())
    d_sh_gw = cu.alloc(shared_gw.size * 2)
    cu.copy_htod(d_sh_gw, f32_to_bf16_u16(shared_gw).tobytes())

    d_cap = cu.alloc(8)
    d_pol = cu.alloc(8)
    d_owner = cu.alloc(max_slots * 4)
    d_e2s = cu.alloc(NUM_EXPERTS * 4)
    d_ts = cu.alloc(max_slots * 8)
    d_clk = cu.alloc(16)
    d_gplan = cu.alloc(GPU_PLAN_BYTES)
    d_cplan = cu.alloc(CPU_PLAN_BYTES)
    d_iox = cu.alloc(tokens * HIDDEN * 2)
    d_cdone = cu.alloc(8)
    d_cready = cu.alloc(8)
    d_dplan = cu.alloc(8 + 256 * 24)
    d_ginter = cu.alloc(MAX_ASSIGN * MOE_INTER * 2)
    d_gslot = cu.alloc(MAX_ASSIGN * HIDDEN * 4)
    d_ioy = cu.alloc(tokens * HIDDEN * 4)
    d_bout = cu.alloc(tokens * HIDDEN * 2)

    cu.copy_htod(d_cap, struct.pack("<Q", max_slots * EXPERT_BYTES))
    cu.copy_htod(d_pol, struct.pack("<II", 65536, 0))  # 100% GPU fetch

    cu.launch(
        "qwen4_moe", "moe_init_cache_tables", (1, 1, 1), (256, 1, 1),
        [ctypes.c_uint64(d_owner), ctypes.c_uint64(d_e2s), ctypes.c_uint64(d_ts), ctypes.c_uint64(d_clk), ctypes.c_uint32(max_slots), ctypes.c_uint32(1)],
    )
    launch_pack(
        cu, "qwen4_moe", "moe_plan_and_publish", (1, 1, 1), (256, 1, 1),
        struct.pack(
            "<QQQQQQQQQQQQQQQIIIIII",
            d_x, d_tids, d_tw, d_cap, d_pol, d_owner, d_e2s, d_ts, d_clk, d_gplan, d_cplan, d_iox, d_cdone, d_cready, d_dplan,
            0, tokens, max_slots, 1, 65536, 0,
        ),
    )
    cu.launch(
        "qwen4_moe", "moe_uva_gather_experts", (64, 1, 1), (256, 1, 1),
        [ctypes.c_uint64(d_host_w), ctypes.c_uint64(d_host_s), ctypes.c_uint64(d_cache), ctypes.c_uint64(d_gplan), ctypes.c_uint32(0)],
    )
    launch_pack(
        cu, "qwen4_moe", "moe_gpu_nvfp4_gate_up", (128, 1, 1), (256, 1, 1),
        struct.pack("<QQQQQIIQ", d_x, d_cache, d_s2, d_gplan, d_ginter, 0, 0, 0),
    )
    launch_pack(
        cu, "qwen4_moe", "moe_gpu_nvfp4_down", (128, 1, 1), (256, 1, 1),
        struct.pack("<QQQQQIIQ", d_ginter, d_cache, d_s2, d_gplan, d_gslot, 0, 0, 0),
    )
    launch_pack(
        cu, "qwen4_moe", "moe_combine_shared", (tokens, 1, 1), (256, 1, 1),
        struct.pack("<QQQQQQQQ", d_x, d_sh_out, d_sh_gw, d_gslot, d_ioy, d_gplan, d_cplan, d_bout),
    )
    cu.synchronize()
    gpu_out_bytes = cu.copy_dtoh(d_bout, tokens * HIDDEN * 2)
    gpu_out = bf16_u16_to_f32(np.frombuffer(gpu_out_bytes, dtype=np.uint16).reshape(tokens, HIDDEN))

    # Pure-NumPy reference for routed experts + shared expert
    ref_out = np.zeros((tokens, HIDDEN), dtype=np.float32)
    for t in range(tokens):
        xv = x_in[t].astype(np.float64)
        for k in range(TOP_K):
            eid = int(got_ids[t, k])
            rw = float(got_w[t, k])
            g = xv @ refs[eid]["gate"].astype(np.float64).T
            u = xv @ refs[eid]["up"].astype(np.float64).T
            h = round_bf16((silu(g) * u).astype(np.float32)).astype(np.float64)
            ref_out[t] += ((h @ refs[eid]["down"].astype(np.float64).T) * rw).astype(np.float32)
        sg = float(sigmoid(np.array([np.dot(xv, shared_gw.astype(np.float64))]))[0])
        ref_out[t] += sg * shared_out[t]
    err_gpu = float(np.max(np.abs(gpu_out - ref_out)))
    assert err_gpu < 3e-2, f"GPU NVFP4 MoE mismatch: max_err={err_gpu}"

    # 20x replay determinism check (now hitting warm VRAM cache!)
    for _ in range(20):
        launch_pack(
            cu, "qwen4_moe", "moe_plan_and_publish", (1, 1, 1), (256, 1, 1),
            struct.pack(
                "<QQQQQQQQQQQQQQQIIIIII",
                d_x, d_tids, d_tw, d_cap, d_pol, d_owner, d_e2s, d_ts, d_clk, d_gplan, d_cplan, d_iox, d_cdone, d_cready, d_dplan,
                0, tokens, max_slots, 0, 65536, 0,
            ),
        )
        launch_pack(
            cu, "qwen4_moe", "moe_gpu_nvfp4_gate_up", (128, 1, 1), (256, 1, 1),
            struct.pack("<QQQQQIIQ", d_x, d_cache, d_s2, d_gplan, d_ginter, 0, 0, 0),
        )
        launch_pack(
            cu, "qwen4_moe", "moe_gpu_nvfp4_down", (128, 1, 1), (256, 1, 1),
            struct.pack("<QQQQQIIQ", d_ginter, d_cache, d_s2, d_gplan, d_gslot, 0, 0, 0),
        )
        launch_pack(
            cu, "qwen4_moe", "moe_combine_shared", (tokens, 1, 1), (256, 1, 1),
            struct.pack("<QQQQQQQQ", d_x, d_sh_out, d_sh_gw, d_gslot, d_ioy, d_gplan, d_cplan, d_bout),
        )
        cu.synchronize()
        assert cu.copy_dtoh(d_bout, tokens * HIDDEN * 2) == gpu_out_bytes, "GPU MoE 20x determinism failed!"

    # Cross-target parity: shrink expert_cap to 0 (forces 100% CPU offload via cpu_plan!), execute CPU kernel, combine on GPU!
    cu.copy_htod(d_cap, struct.pack("<Q", 0))
    cu.copy_htod(d_pol, struct.pack("<II", 0, 0))
    launch_pack(
        cu, "qwen4_moe", "moe_plan_and_publish", (1, 1, 1), (256, 1, 1),
        struct.pack(
            "<QQQQQQQQQQQQQQQIIIIII",
            d_x, d_tids, d_tw, d_cap, d_pol, d_owner, d_e2s, d_ts, d_clk, d_gplan, d_cplan, d_iox, d_cdone, d_cready, d_dplan,
            0, tokens, max_slots, 0, 0, 0,
        ),
    )
    cu.synchronize()
    cplan_bytes = cu.copy_dtoh(d_cplan, CPU_PLAN_BYTES)
    watch_v = struct.unpack("<Q", cu.copy_dtoh(d_cready, 8))[0]
    assert watch_v == ((1 << 32) | tokens)

    c_exp_w = (ctypes.c_ubyte * len(host_exp_w)).from_buffer(host_exp_w)
    c_exp_s = (ctypes.c_ubyte * len(host_exp_s)).from_buffer(host_exp_s)
    c_s2 = np.ascontiguousarray(scale2)
    c_pl = (ctypes.c_ubyte * len(cplan_bytes)).from_buffer_copy(cplan_bytes)
    c_x = np.ascontiguousarray(f32_to_bf16_u16(x_in))
    c_int = np.zeros((MAX_ASSIGN, MOE_INTER), dtype=np.float32)
    c_sout = np.zeros((MAX_ASSIGN, HIDDEN), dtype=np.float32)
    c_y = np.zeros((tokens, HIDDEN), dtype=np.float32)
    with CpuAbiRunner(kernels_dir / "qwen4_moe_cpu.so", num_workers=4) as runner:
        rc = runner.call_op(
            "kaze_cpu_qwen4_moe_nvfp4",
            struct.pack("<QQQQQQQQQ", ctypes.addressof(c_exp_w), ctypes.addressof(c_exp_s), c_s2.ctypes.data, ctypes.addressof(c_pl), c_x.ctypes.data, c_int.ctypes.data, c_sout.ctypes.data, c_y.ctypes.data, watch_v),
            runner.make_ctx(watch_value=watch_v),
        )
        assert rc == 0
    cu.copy_htod(d_ioy, c_y.tobytes())
    launch_pack(
        cu, "qwen4_moe", "moe_combine_shared", (tokens, 1, 1), (256, 1, 1),
        struct.pack("<QQQQQQQQ", d_x, d_sh_out, d_sh_gw, d_gslot, d_ioy, d_gplan, d_cplan, d_bout),
    )
    cu.synchronize()
    cpu_combined = bf16_u16_to_f32(np.frombuffer(cu.copy_dtoh(d_bout, tokens * HIDDEN * 2), dtype=np.uint16).reshape(tokens, HIDDEN))
    parity_diff = float(np.max(np.abs(gpu_out - cpu_combined)))
    assert parity_diff < 2e-2, f"GPU vs CPU MoE parity mismatch: {parity_diff}"
    print(f"L0 GPU qwen4_moe (router, LRU/VMM shrink, UVA gather, NVFP4 MoE, 20x det, GPU==CPU): PASS (parity={parity_diff:.2e})")


def test_gpu_fused_gemm_and_moe_ops(cu: CudaDriver, kernels_dir: Path, rng: np.random.Generator) -> None:
    """L0 tests for fused Phase 2 decode/spec kernels: HC down/inj/up MMA, out_proj_hc, router_gemv, topk_plan, combine_hc."""
    tokens = 8
    d_cnt = cu.alloc(64 * 4, zero=False)
    cu.launch("qwen4_core", "init_zero_u32", (1, 1, 1), (64, 1, 1), [ctypes.c_uint64(d_cnt), ctypes.c_uint32(64)])
    cu.synchronize()
    assert int(np.max(np.frombuffer(cu.copy_dtoh(d_cnt, 64 * 4), dtype=np.uint32))) == 0

    # 1. hc_down_silu_inj_mma_sk8 (has_inject=1 & 0, M=8 vs M=3 bit-exact) + hc_up_mix_mma_g256
    x_hn = round_bf16(rng.normal(0.0, 0.4, size=(tokens, HC_HIDDEN)).astype(np.float32))
    w_down = round_bf16(rng.normal(0.0, 0.05, size=(HC_LOWRANK, HC_HIDDEN)).astype(np.float32))
    w_inj = round_bf16(rng.normal(0.0, 0.05, size=(HC_COUNT, HC_HIDDEN)).astype(np.float32))
    w_up = round_bf16(rng.normal(0.0, 0.05, size=(HC_HIDDEN, HC_LOWRANK)).astype(np.float32))
    d_xhn = cu.alloc(tokens * HC_HIDDEN * 2)
    d_wd = cu.alloc(HC_LOWRANK * HC_HIDDEN * 2)
    d_wi = cu.alloc(HC_COUNT * HC_HIDDEN * 2)
    d_wu = cu.alloc(HC_HIDDEN * HC_LOWRANK * 2)
    d_hclow = cu.alloc(tokens * HC_LOWRANK * 2)
    d_injw = cu.alloc(tokens * HC_COUNT * 4)
    d_spart = cu.alloc(17 * 2048 * 4)
    d_mixed = cu.alloc(tokens * HIDDEN * 2)
    cu.copy_htod(d_xhn, f32_to_bf16_u16(x_hn).tobytes())
    cu.copy_htod(d_wd, f32_to_bf16_u16(w_down).tobytes())
    cu.copy_htod(d_wi, f32_to_bf16_u16(w_inj).tobytes())
    cu.copy_htod(d_wu, f32_to_bf16_u16(w_up).tobytes())

    launch_pack(
        cu, "qwen4_core", "hc_down_silu_inj_mma_sk8", (17, 16, 1), (512, 1, 1),
        struct.pack("<QQQQQQQII", d_xhn, d_wd, d_wi, d_hclow, d_injw, d_spart, d_cnt, tokens, 1),
    )
    cu.synchronize()
    got_low8 = bf16_u16_to_f32(np.frombuffer(cu.copy_dtoh(d_hclow, tokens * HC_LOWRANK * 2), dtype=np.uint16)).reshape(tokens, HC_LOWRANK)
    got_inj8 = np.frombuffer(cu.copy_dtoh(d_injw, tokens * HC_COUNT * 4), dtype=np.float32).reshape(tokens, HC_COUNT)
    ref_dot = round_bf16((x_hn.astype(np.float64) @ w_down.astype(np.float64).T).astype(np.float32))
    ref_low = round_bf16(silu(ref_dot * 0.25).astype(np.float32))
    ref_inj = (2.0 * sigmoid((x_hn.astype(np.float64) @ w_inj.astype(np.float64).T) * 0.25)).astype(np.float32)
    assert float(np.max(np.abs(got_low8 - ref_low))) < 2e-2
    assert float(np.max(np.abs(got_inj8 - ref_inj))) < 2e-4
    assert int(np.max(np.frombuffer(cu.copy_dtoh(d_cnt, 64 * 4), dtype=np.uint32))) == 0

    # has_inject=0 & M=3 bit-exact check
    launch_pack(
        cu, "qwen4_core", "hc_down_silu_inj_mma_sk8", (16, 16, 1), (512, 1, 1),
        struct.pack("<QQQQQQQII", d_xhn, d_wd, 0, d_hclow, 0, d_spart, d_cnt, 3, 0),
    )
    cu.synchronize()
    got_low3 = bf16_u16_to_f32(np.frombuffer(cu.copy_dtoh(d_hclow, 3 * HC_LOWRANK * 2), dtype=np.uint16)).reshape(3, HC_LOWRANK)
    assert np.array_equal(got_low3, got_low8[:3]), "hc_down_silu_inj_mma_sk8 M=3 vs M=8 drift!"

    # Restore full 8 rows in d_hclow and test hc_up_mix_mma_g256
    cu.copy_htod(d_hclow, f32_to_bf16_u16(got_low8).tobytes())
    cu.launch(
        "qwen4_core", "hc_up_mix_mma_g256", (256, 1, 1), (512, 1, 1),
        [ctypes.c_uint64(d_hclow), ctypes.c_uint64(d_wu), ctypes.c_uint64(d_xhn), ctypes.c_uint64(d_mixed), ctypes.c_uint32(tokens)],
    )
    cu.synchronize()
    got_mix8 = bf16_u16_to_f32(np.frombuffer(cu.copy_dtoh(d_mixed, tokens * HIDDEN * 2), dtype=np.uint16)).reshape(tokens, HIDDEN)
    ref_up = round_bf16((got_low8.astype(np.float64) @ w_up.astype(np.float64).T).astype(np.float32)).reshape(tokens, HC_COUNT, HIDDEN)
    ref_mix = round_bf16((np.sum(sigmoid(ref_up.astype(np.float64)) * x_hn.reshape(tokens, HC_COUNT, HIDDEN).astype(np.float64), axis=1) * 0.25).astype(np.float32))
    assert float(np.max(np.abs(got_mix8 - ref_mix))) < 1e-2

    # 2. out_proj_hc_combine_bf16
    x_op = round_bf16(rng.normal(0.0, 0.3, size=(tokens, 4096)).astype(np.float32))
    w_op = round_bf16(rng.normal(0.0, 0.05, size=(HIDDEN, 4096)).astype(np.float32))
    h_init = round_bf16(rng.normal(0.0, 0.5, size=(tokens, HC_COUNT, HIDDEN)).astype(np.float32))
    d_xop = cu.alloc(x_op.size * 2)
    d_wop = cu.alloc(w_op.size * 2)
    d_hs = cu.alloc(h_init.size * 2)
    cu.copy_htod(d_xop, f32_to_bf16_u16(x_op).tobytes())
    cu.copy_htod(d_wop, f32_to_bf16_u16(w_op).tobytes())
    cu.copy_htod(d_hs, f32_to_bf16_u16(h_init).tobytes())
    cu.launch(
        "qwen4_core", "out_proj_hc_combine_bf16", (256, 1, 1), (256, 1, 1),
        [ctypes.c_uint64(d_xop), ctypes.c_uint64(d_wop), ctypes.c_uint64(d_hs), ctypes.c_uint64(d_injw), ctypes.c_uint32(tokens)],
    )
    cu.synchronize()
    got_hs = bf16_u16_to_f32(np.frombuffer(cu.copy_dtoh(d_hs, h_init.size * 2), dtype=np.uint16)).reshape(tokens, HC_COUNT, HIDDEN)
    ref_b = round_bf16((x_op.astype(np.float64) @ w_op.astype(np.float64).T).astype(np.float32))
    ref_hs = round_bf16((h_init + got_inj8[:, :, None] * ref_b[:, None, :]).astype(np.float32))
    assert float(np.max(np.abs(got_hs - ref_hs))) < 3e-2

    # 3. moe_router_gemv_g256 + moe_topk_plan_and_publish parity with moe_router_topk + moe_plan_and_publish
    x_rt = round_bf16(rng.normal(0.0, 0.4, size=(tokens, HIDDEN)).astype(np.float32))
    w_rt = round_bf16(rng.normal(0.0, 0.05, size=(NUM_EXPERTS, HIDDEN)).astype(np.float32))
    d_xrt = cu.alloc(x_rt.size * 2)
    d_wrt = cu.alloc(w_rt.size * 2)
    d_rlog = cu.alloc(tokens * NUM_EXPERTS * 4)
    d_tids = cu.alloc(tokens * TOP_K * 4)
    d_tw = cu.alloc(tokens * TOP_K * 4)
    cu.copy_htod(d_xrt, f32_to_bf16_u16(x_rt).tobytes())
    cu.copy_htod(d_wrt, f32_to_bf16_u16(w_rt).tobytes())
    cu.launch(
        "qwen4_moe", "moe_router_gemv_g256", (NUM_EXPERTS, 1, 1), (128, 1, 1),
        [ctypes.c_uint64(d_xrt), ctypes.c_uint64(d_wrt), ctypes.c_uint64(d_rlog), ctypes.c_uint32(tokens)],
    )
    cu.synchronize()
    got_rlog = np.frombuffer(cu.copy_dtoh(d_rlog, tokens * NUM_EXPERTS * 4), dtype=np.float32).reshape(tokens, NUM_EXPERTS)
    ref_rlog = (x_rt.astype(np.float64) @ w_rt.astype(np.float64).T).astype(np.float32)
    assert float(np.max(np.abs(got_rlog - ref_rlog))) < 1e-4

    # Compare moe_router_topk + moe_plan_and_publish vs moe_topk_plan_and_publish (GPU-only and CPU-fallback)
    max_slots = 64
    d_cap = cu.alloc(8)
    d_pol = cu.alloc(8)
    d_own1 = cu.alloc(max_slots * 4)
    d_e2s1 = cu.alloc(NUM_EXPERTS * 4)
    d_ts1 = cu.alloc(max_slots * 8)
    d_clk1 = cu.alloc(16)
    d_gp1 = cu.alloc(GPU_PLAN_BYTES)
    d_cp1 = cu.alloc(CPU_PLAN_BYTES)
    d_own2 = cu.alloc(max_slots * 4)
    d_e2s2 = cu.alloc(NUM_EXPERTS * 4)
    d_ts2 = cu.alloc(max_slots * 8)
    d_clk2 = cu.alloc(16)
    d_gp2 = cu.alloc(GPU_PLAN_BYTES)
    d_cp2 = cu.alloc(CPU_PLAN_BYTES)
    d_iox = cu.alloc(tokens * HIDDEN * 2)
    d_cd1 = cu.alloc(8)
    d_cr1 = cu.alloc(8)
    d_cd2 = cu.alloc(8)
    d_cr2 = cu.alloc(8)
    d_dp = cu.alloc(8 + 256 * 24)

    for cap_val, pol_val, prom_min_k in (
        (max_slots * EXPERT_BYTES, 65536, 0),
        (max_slots * EXPERT_BYTES, 34497, 0),
        (max_slots * EXPERT_BYTES, 34497, 2),
        (0, 0, 0),
    ):
        cu.copy_htod(d_cap, struct.pack("<Q", cap_val))
        cu.copy_htod(d_pol, struct.pack("<II", pol_val, prom_min_k))
        cu.launch("qwen4_moe", "moe_init_cache_tables", (1, 1, 1), (256, 1, 1), [ctypes.c_uint64(d_own1), ctypes.c_uint64(d_e2s1), ctypes.c_uint64(d_ts1), ctypes.c_uint64(d_clk1), ctypes.c_uint32(max_slots), ctypes.c_uint32(1)])
        cu.launch("qwen4_moe", "moe_init_cache_tables", (1, 1, 1), (256, 1, 1), [ctypes.c_uint64(d_own2), ctypes.c_uint64(d_e2s2), ctypes.c_uint64(d_ts2), ctypes.c_uint64(d_clk2), ctypes.c_uint32(max_slots), ctypes.c_uint32(1)])
        cu.launch("qwen4_moe", "moe_router_topk", (tokens, 1, 1), (NUM_EXPERTS, 1, 1), [ctypes.c_uint64(d_rlog), ctypes.c_uint64(d_tids), ctypes.c_uint64(d_tw), ctypes.c_uint32(tokens)])
        launch_pack(
            cu, "qwen4_moe", "moe_plan_and_publish", (1, 1, 1), (256, 1, 1),
            struct.pack("<QQQQQQQQQQQQQQQIIIIII", d_xrt, d_tids, d_tw, d_cap, d_pol, d_own1, d_e2s1, d_ts1, d_clk1, d_gp1, d_cp1, d_iox, d_cd1, d_cr1, d_dp, 0, tokens, max_slots, 0, pol_val, 0),
        )
        launch_pack(
            cu, "qwen4_moe", "moe_topk_plan_and_publish", (1, 1, 1), (256, 1, 1),
            struct.pack("<QQQQQQQQQQQQQQQIIIIII", d_xrt, d_rlog, 0, d_cap, d_pol, d_own2, d_e2s2, d_ts2, d_clk2, d_gp2, d_cp2, d_iox, d_cd2, d_cr2, d_dp, 0, tokens, max_slots, 0, pol_val, 0),
        )
        cu.synchronize()
        gp1_b = cu.copy_dtoh(d_gp1, GPU_PLAN_BYTES)
        gp2_b = cu.copy_dtoh(d_gp2, GPU_PLAN_BYTES)
        assert gp1_b == gp2_b, f"gpu_plan mismatch (cap={cap_val}, pol={pol_val}, prom={prom_min_k})"
        assert cu.copy_dtoh(d_cd1, 8) == cu.copy_dtoh(d_cd2, 8), f"cpu_done mismatch (cap={cap_val}, pol={pol_val})"
        if pol_val < 65535 or cap_val == 0:
            cp1_b = cu.copy_dtoh(d_cp1, CPU_PLAN_BYTES)
            cp2_b = cu.copy_dtoh(d_cp2, CPU_PLAN_BYTES)
            assert cp1_b == cp2_b, f"cpu_plan mismatch (cap={cap_val}, pol={pol_val}, prom={prom_min_k})"
            if prom_min_k == 2:
                # Verify promote_min_k=2 prioritized high-reuse (assign_cnt >= 2) misses onto GPU ahead of cnt==1 CPU misses!
                n_gpu_exp = struct.unpack_from("<I", gp2_b, 4)[0]
                n_cpu_exp = struct.unpack_from("<I", cp2_b, 8)[0]
                gpu_cnts = [struct.unpack_from("<I", gp2_b, 16 + 2 * 256 * 4 + i * 16 + 12)[0] for i in range(n_gpu_exp)]
                cpu_cnts = [struct.unpack_from("<I", cp2_b, 16 + i * 16 + 8)[0] for i in range(n_cpu_exp)]
                assert n_gpu_exp > 0 and n_cpu_exp > 0
                if any(c >= 2 for c in cpu_cnts):
                    assert all(c >= 2 for c in gpu_cnts), f"promote_min_k=2 leaked cnt<2 onto GPU while cnt>=2 on CPU: gpu={gpu_cnts}, cpu={cpu_cnts}"
                elif any(c == 1 for c in gpu_cnts):
                    assert all(c == 1 for c in cpu_cnts), f"promote_min_k=2 left cnt>=2 on CPU while cnt==1 on GPU: gpu={gpu_cnts}, cpu={cpu_cnts}"

    # 3b. Cross-target GPU==CPU hybrid parity at tokens=8 (spec_decode width!) via moe_topk_plan_and_publish + AVX-512 CPU + moe_combine_shared_hc
    # Bias router logits slightly so multiple tokens share experts (testing batch 1..8 in CPU AVX-512 & promote_min_k=2).
    rlog8 = rng.normal(0.0, 1.5, size=(tokens, NUM_EXPERTS)).astype(np.float32)
    rlog8[:, :16] += 3.5  # Concentrate routing onto 16..32 experts for multi-token reuse
    d_rlog8 = cu.alloc(rlog8.nbytes)
    cu.copy_htod(d_rlog8, rlog8.tobytes())
    cu.launch("qwen4_moe", "moe_router_topk", (tokens, 1, 1), (NUM_EXPERTS, 1, 1), [ctypes.c_uint64(d_rlog8), ctypes.c_uint64(d_tids), ctypes.c_uint64(d_tw), ctypes.c_uint32(tokens)])
    cu.synchronize()
    ids8 = np.frombuffer(cu.copy_dtoh(d_tids, tokens * TOP_K * 4), dtype=np.int32).reshape(tokens, TOP_K)
    uniq8 = sorted(set(ids8.ravel().tolist()))
    host_exp8_w = bytearray(NUM_EXPERTS * EXPERT_W_BYTES)
    host_exp8_s = bytearray(NUM_EXPERTS * EXPERT_S_BYTES)
    s2_8 = np.zeros((NUM_EXPERTS, 3), dtype=np.float32)
    for eid in uniq8:
        w_b, s_b, s2_v, _ = make_synthetic_expert_blob(rng)
        host_exp8_w[eid * EXPERT_W_BYTES : (eid + 1) * EXPERT_W_BYTES] = w_b
        host_exp8_s[eid * EXPERT_S_BYTES : (eid + 1) * EXPERT_S_BYTES] = s_b
        s2_8[eid] = s2_v
    d_hexp8_w = cu.alloc(len(host_exp8_w), zero=False)
    cu.copy_htod(d_hexp8_w, host_exp8_w)
    d_hexp8_s = cu.alloc(len(host_exp8_s), zero=False)
    cu.copy_htod(d_hexp8_s, host_exp8_s)
    d_cache8 = cu.alloc(max_slots * EXPERT_BYTES)
    d_s2_8 = cu.alloc(s2_8.nbytes)
    cu.copy_htod(d_s2_8, s2_8.tobytes())
    d_gint8 = cu.alloc(MAX_ASSIGN * MOE_INTER * 2)
    d_gsl8 = cu.alloc(MAX_ASSIGN * HIDDEN * 4)
    sh_out8 = round_bf16(rng.normal(0.0, 0.3, size=(tokens, HIDDEN)).astype(np.float32))
    sh_gw8 = round_bf16(rng.normal(0.0, 0.1, size=(HIDDEN,)).astype(np.float32))
    d_sho8 = cu.alloc(sh_out8.size * 2)
    d_shg8 = cu.alloc(sh_gw8.size * 2)
    d_ioy8 = cu.alloc(tokens * HIDDEN * 4)
    d_hs_gpu8 = cu.alloc(h_init.size * 2)
    d_hs_hyb8 = cu.alloc(h_init.size * 2)
    cu.copy_htod(d_sho8, f32_to_bf16_u16(sh_out8).tobytes())
    cu.copy_htod(d_shg8, f32_to_bf16_u16(sh_gw8).tobytes())

    # 100% GPU reference at tokens=8
    cu.copy_htod(d_cap, struct.pack("<Q", max_slots * EXPERT_BYTES))
    cu.copy_htod(d_pol, struct.pack("<II", 65536, 0))
    cu.copy_htod(d_hs_gpu8, f32_to_bf16_u16(h_init).tobytes())
    cu.launch("qwen4_moe", "moe_init_cache_tables", (1, 1, 1), (256, 1, 1), [ctypes.c_uint64(d_own1), ctypes.c_uint64(d_e2s1), ctypes.c_uint64(d_ts1), ctypes.c_uint64(d_clk1), ctypes.c_uint32(max_slots), ctypes.c_uint32(1)])
    launch_pack(
        cu, "qwen4_moe", "moe_topk_plan_and_publish", (1, 1, 1), (256, 1, 1),
        struct.pack("<QQQQQQQQQQQQQQQIIIIII", d_xrt, d_rlog8, 0, d_cap, d_pol, d_own1, d_e2s1, d_ts1, d_clk1, d_gp1, d_cp1, d_iox, d_cd1, d_cr1, d_dp, 0, tokens, max_slots, 0, 65536, 0),
    )
    cu.launch("qwen4_moe", "moe_uva_gather_experts", (64, 1, 1), (256, 1, 1), [ctypes.c_uint64(d_hexp8_w), ctypes.c_uint64(d_hexp8_s), ctypes.c_uint64(d_cache8), ctypes.c_uint64(d_gp1), ctypes.c_uint32(0)])
    launch_pack(cu, "qwen4_moe", "moe_gpu_nvfp4_gate_up", (128, 1, 1), (256, 1, 1), struct.pack("<QQQQQIIQ", d_xrt, d_cache8, d_s2_8, d_gp1, d_gint8, 0, 0, 0))
    launch_pack(cu, "qwen4_moe", "moe_gpu_nvfp4_down", (128, 1, 1), (256, 1, 1), struct.pack("<QQQQQIIQ", d_gint8, d_cache8, d_s2_8, d_gp1, d_gsl8, 0, 0, 0))
    launch_pack(cu, "qwen4_moe", "moe_combine_shared_hc", (tokens, 1, 1), (256, 1, 1), struct.pack("<QQQQQQQQQII", d_xrt, d_sho8, d_shg8, d_gsl8, d_ioy8, d_gp1, d_cp1, d_hs_gpu8, d_injw, tokens, 0))
    cu.synchronize()
    hs_gpu8 = bf16_u16_to_f32(np.frombuffer(cu.copy_dtoh(d_hs_gpu8, h_init.size * 2), dtype=np.uint16).reshape(tokens, HC_COUNT, HIDDEN))

    # Hybrid 52.6% GPU / 47.4% CPU (frac=34497, promote_min_k=2) + 100% CPU (frac=0) at tokens=8
    c_exp8_w = (ctypes.c_ubyte * len(host_exp8_w)).from_buffer(host_exp8_w)
    c_exp8_s = (ctypes.c_ubyte * len(host_exp8_s)).from_buffer(host_exp8_s)
    c_s2_8 = np.ascontiguousarray(s2_8)
    c_int8 = np.zeros((MAX_ASSIGN, MOE_INTER), dtype=np.float32)
    c_sout8 = np.zeros((MAX_ASSIGN, HIDDEN), dtype=np.float32)
    c_y8 = np.zeros((tokens, HIDDEN), dtype=np.float32)
    with CpuAbiRunner(kernels_dir / "qwen4_moe_cpu.so", num_workers=6) as runner:
        for frac_test, prom_test in ((34497, 2), (0, 0)):
            cu.copy_htod(d_pol, struct.pack("<II", frac_test, prom_test))
            cu.copy_htod(d_hs_hyb8, f32_to_bf16_u16(h_init).tobytes())
            cu.launch("qwen4_moe", "moe_init_cache_tables", (1, 1, 1), (256, 1, 1), [ctypes.c_uint64(d_own2), ctypes.c_uint64(d_e2s2), ctypes.c_uint64(d_ts2), ctypes.c_uint64(d_clk2), ctypes.c_uint32(max_slots), ctypes.c_uint32(1)])
            launch_pack(
                cu, "qwen4_moe", "moe_topk_plan_and_publish", (1, 1, 1), (256, 1, 1),
                struct.pack("<QQQQQQQQQQQQQQQIIIIII", d_xrt, d_rlog8, 0, d_cap, d_pol, d_own2, d_e2s2, d_ts2, d_clk2, d_gp2, d_cp2, d_iox, d_cd2, d_cr2, d_dp, 0, tokens, max_slots, 0, frac_test, 0),
            )
            cu.launch("qwen4_moe", "moe_uva_gather_experts", (64, 1, 1), (256, 1, 1), [ctypes.c_uint64(d_hexp8_w), ctypes.c_uint64(d_hexp8_s), ctypes.c_uint64(d_cache8), ctypes.c_uint64(d_gp2), ctypes.c_uint32(0)])
            launch_pack(cu, "qwen4_moe", "moe_gpu_nvfp4_gate_up", (128, 1, 1), (256, 1, 1), struct.pack("<QQQQQIIQ", d_xrt, d_cache8, d_s2_8, d_gp2, d_gint8, 0, 0, 0))
            launch_pack(cu, "qwen4_moe", "moe_gpu_nvfp4_down", (128, 1, 1), (256, 1, 1), struct.pack("<QQQQQIIQ", d_gint8, d_cache8, d_s2_8, d_gp2, d_gsl8, 0, 0, 0))
            cu.synchronize()
            cp_b8 = cu.copy_dtoh(d_cp2, CPU_PLAN_BYTES)
            iox_b8 = cu.copy_dtoh(d_iox, tokens * HIDDEN * 2)
            watch_v8 = struct.unpack("<Q", cu.copy_dtoh(d_cr2, 8))[0]
            assert watch_v8 == ((1 << 32) | tokens)
            c_pl8 = (ctypes.c_ubyte * len(cp_b8)).from_buffer_copy(cp_b8)
            c_x8 = (ctypes.c_ubyte * len(iox_b8)).from_buffer_copy(iox_b8)
            c_y8.fill(0.0)
            rc = runner.call_op(
                "kaze_cpu_qwen4_moe_nvfp4",
                struct.pack("<QQQQQQQQQ", ctypes.addressof(c_exp8_w), ctypes.addressof(c_exp8_s), c_s2_8.ctypes.data, ctypes.addressof(c_pl8), ctypes.addressof(c_x8), c_int8.ctypes.data, c_sout8.ctypes.data, c_y8.ctypes.data, watch_v8),
                runner.make_ctx(watch_value=watch_v8),
            )
            assert rc == 0, f"AVX-512 CPU MoE failed at tokens=8 frac={frac_test} rc={rc}"
            cu.copy_htod(d_ioy8, c_y8.tobytes())
            launch_pack(cu, "qwen4_moe", "moe_combine_shared_hc", (tokens, 1, 1), (256, 1, 1), struct.pack("<QQQQQQQQQII", d_xrt, d_sho8, d_shg8, d_gsl8, d_ioy8, d_gp2, d_cp2, d_hs_hyb8, d_injw, tokens, 0))
            cu.synchronize()
            hs_hyb8 = bf16_u16_to_f32(np.frombuffer(cu.copy_dtoh(d_hs_hyb8, h_init.size * 2), dtype=np.uint16).reshape(tokens, HC_COUNT, HIDDEN))
            diff8 = float(np.max(np.abs(hs_gpu8 - hs_hyb8)))
            assert diff8 < 3e-2, f"GPU==CPU tokens=8 parity mismatch (frac={frac_test}, prom={prom_test}): {diff8}"

    # 4. moe_combine_shared_hc BIT-EXACT parity with moe_combine_shared + hc_combine
    sh_out = round_bf16(rng.normal(0.0, 0.3, size=(tokens, HIDDEN)).astype(np.float32))
    sh_gw = round_bf16(rng.normal(0.0, 0.1, size=(HIDDEN,)).astype(np.float32))
    gslot = rng.normal(0.0, 0.2, size=(tokens * TOP_K, HIDDEN)).astype(np.float32)
    ioy = rng.normal(0.0, 0.2, size=(tokens, HIDDEN)).astype(np.float32)
    d_sho = cu.alloc(sh_out.size * 2)
    d_shg = cu.alloc(sh_gw.size * 2)
    d_gsl = cu.alloc(gslot.nbytes)
    d_ioy = cu.alloc(ioy.nbytes)
    d_bo = cu.alloc(tokens * HIDDEN * 2)
    d_hs1 = cu.alloc(h_init.size * 2)
    d_hs2 = cu.alloc(h_init.size * 2)
    cu.copy_htod(d_sho, f32_to_bf16_u16(sh_out).tobytes())
    cu.copy_htod(d_shg, f32_to_bf16_u16(sh_gw).tobytes())
    cu.copy_htod(d_gsl, gslot.tobytes())
    cu.copy_htod(d_ioy, ioy.tobytes())
    cu.copy_htod(d_hs1, f32_to_bf16_u16(h_init).tobytes())
    cu.copy_htod(d_hs2, f32_to_bf16_u16(h_init).tobytes())

    launch_pack(
        cu, "qwen4_moe", "moe_combine_shared", (tokens, 1, 1), (256, 1, 1),
        struct.pack("<QQQQQQQQ", d_xrt, d_sho, d_shg, d_gsl, d_ioy, d_gp2, d_cp2, d_bo),
    )
    cu.launch(
        "qwen4_core", "hc_combine", ((tokens * HC_HIDDEN + 255) // 256, 1, 1), (256, 1, 1),
        [ctypes.c_uint64(d_hs1), ctypes.c_uint64(d_bo), ctypes.c_uint64(d_injw), ctypes.c_uint32(tokens)],
    )
    launch_pack(
        cu, "qwen4_moe", "moe_combine_shared_hc", (tokens, 1, 1), (256, 1, 1),
        struct.pack("<QQQQQQQQQII", d_xrt, d_sho, d_shg, d_gsl, d_ioy, d_gp2, d_cp2, d_hs2, d_injw, tokens, 0),
    )
    cu.synchronize()
    assert cu.copy_dtoh(d_hs1, h_init.size * 2) == cu.copy_dtoh(d_hs2, h_init.size * 2), "moe_combine_shared_hc not bit-exact!"
    cu.copy_htod(d_hs2, f32_to_bf16_u16(h_init).tobytes())
    launch_pack(
        cu, "qwen4_moe", "moe_combine_shared_hc", (tokens, 4, 1), (256, 1, 1),
        struct.pack("<QQQQQQQQQII", d_xrt, d_sho, d_shg, d_gsl, d_ioy, d_gp2, d_cp2, d_hs2, d_injw, tokens, 0),
    )
    cu.synchronize()
    assert cu.copy_dtoh(d_hs1, h_init.size * 2) == cu.copy_dtoh(d_hs2, h_init.size * 2), "moe_combine_shared_hc gridY=4 not bit-exact!"
    print("L0 GPU fused GEMM & MoE ops (hc_down_silu_inj_mma_sk8, hc_up_mix_mma_g256, out_proj_hc_combine_bf16, moe_router_gemv_g256, moe_topk_plan_and_publish, moe_combine_shared_hc): PASS")


def test_gpu_moe_prefill_bm32(cu: CudaDriver, rng: np.random.Generator) -> None:
    """Verify high-occupancy BM=32 `moe_gpu_nvfp4_{gate_up,down}_prefill` + 32-slice scatter across cnt in {3,8,12,24,35,40}."""
    tokens = 40
    max_slots = 64
    x_in = round_bf16(rng.normal(0.0, 0.35, size=(tokens, HIDDEN)).astype(np.float32))
    # Build deterministic skewed routing exercising cnt <= 8 (3, 8), cnt in 9..16 (12), cnt in 17..32 (24), and cnt > 32 (35, 40)
    top_ids = np.zeros((tokens, TOP_K), dtype=np.int32)
    top_w = np.full((tokens, TOP_K), 1.0 / TOP_K, dtype=np.float32)
    for t in range(tokens):
        e0 = 0  # cnt = 40 (> 32, multi-tile m_tile=0,1)
        e1 = 1 if t < 35 else 10  # e1: cnt=35 (>32), e10: cnt=5 (<=8)
        e2 = 2 if t < 24 else 11  # e2: cnt=24 (17..32), e11: cnt=16 (9..16)
        e3 = 3 if t < 12 else 12  # e3: cnt=12 (9..16), e12: cnt=28 (17..32)
        e4 = 4 if t < 8 else (13 + (t - 8) // 8)  # e4: cnt=8 (<=8), e13..16: cnt=8
        e5 = 5 if t < 3 else (20 + (t - 3) // 19)  # e5: cnt=3 (<=8)
        e6 = 30 + (t % 2)  # cnt=20 each
        e7 = 40 + (t % 4)  # cnt=10 each
        top_ids[t] = [e0, e1, e2, e3, e4, e5, e6, e7]

    uniq = sorted(set(top_ids.ravel().tolist()))
    host_exp_w = bytearray(NUM_EXPERTS * EXPERT_W_BYTES)
    host_exp_s = bytearray(NUM_EXPERTS * EXPERT_S_BYTES)
    scale2 = np.zeros((NUM_EXPERTS, 3), dtype=np.float32)
    refs: dict[int, dict[str, np.ndarray]] = {}
    for eid in uniq:
        w_blob, s_blob, s2, ref = make_synthetic_expert_blob(rng)
        host_exp_w[eid * EXPERT_W_BYTES : (eid + 1) * EXPERT_W_BYTES] = w_blob
        host_exp_s[eid * EXPERT_S_BYTES : (eid + 1) * EXPERT_S_BYTES] = s_blob
        scale2[eid] = s2
        refs[eid] = ref

    d_x = cu.alloc(x_in.size * 2)
    d_tids = cu.alloc(top_ids.nbytes)
    d_tw = cu.alloc(top_w.nbytes)
    d_hw = cu.alloc(len(host_exp_w), zero=False)
    d_hs = cu.alloc(len(host_exp_s), zero=False)
    d_cache = cu.alloc(max_slots * EXPERT_BYTES)
    d_s2 = cu.alloc(scale2.nbytes)
    d_owner = cu.alloc(max_slots * 4)
    d_e2s = cu.alloc(NUM_EXPERTS * 4)
    d_ts = cu.alloc(max_slots * 8)
    d_clk = cu.alloc(16)
    d_cap = cu.alloc(8)
    d_pol = cu.alloc(8)
    d_gplan = cu.alloc(GPU_PLAN_BYTES)
    d_cplan = cu.alloc(CPU_PLAN_BYTES)
    d_iox = cu.alloc(tokens * HIDDEN * 2)
    d_cdone = cu.alloc(8)
    d_cready = cu.alloc(8)
    d_dplan = cu.alloc((1 + NUM_EXPERTS * 3) * 8)
    d_gint_pf = cu.alloc(MAX_ASSIGN * MOE_INTER * 2)
    d_gsl_pf = cu.alloc(MAX_ASSIGN * HIDDEN * 4)
    d_gint_ref = cu.alloc(MAX_ASSIGN * MOE_INTER * 2)
    d_gsl_ref = cu.alloc(MAX_ASSIGN * HIDDEN * 4)

    cu.copy_htod(d_x, f32_to_bf16_u16(x_in).tobytes())
    cu.copy_htod(d_tids, top_ids.tobytes())
    cu.copy_htod(d_tw, top_w.tobytes())
    cu.copy_htod(d_hw, host_exp_w)
    cu.copy_htod(d_hs, host_exp_s)
    cu.copy_htod(d_s2, scale2.tobytes())
    cu.copy_htod(d_cap, struct.pack("<Q", max_slots * EXPERT_BYTES))
    cu.copy_htod(d_pol, struct.pack("<II", 65536, 0))

    cu.launch("qwen4_moe", "moe_init_cache_tables", (1, 1, 1), (256, 1, 1), [ctypes.c_uint64(d_owner), ctypes.c_uint64(d_e2s), ctypes.c_uint64(d_ts), ctypes.c_uint64(d_clk), ctypes.c_uint32(max_slots), ctypes.c_uint32(1)])
    launch_pack(
        cu, "qwen4_moe", "moe_plan_and_publish", (1, 1, 1), (256, 1, 1),
        struct.pack(
            "<QQQQQQQQQQQQQQQIIIIII",
            d_x, d_tids, d_tw, d_cap, d_pol, d_owner, d_e2s, d_ts, d_clk, d_gplan, d_cplan, d_iox, d_cdone, d_cready, d_dplan,
            0, tokens, max_slots, 0, 65536, 0,
        ),
    )
    cu.launch("qwen4_moe", "moe_uva_gather_experts", (64, 1, 1), (256, 1, 1), [ctypes.c_uint64(d_hw), ctypes.c_uint64(d_hs), ctypes.c_uint64(d_cache), ctypes.c_uint64(d_gplan), ctypes.c_uint32(0)])
    launch_pack(cu, "qwen4_moe", "moe_gpu_nvfp4_gate_up_prefill", (256, 1, 1), (256, 1, 1), struct.pack("<QQQQQIIQ", d_x, d_cache, d_s2, d_gplan, d_gint_pf, 0, 0, 0))
    launch_pack(cu, "qwen4_moe", "moe_gpu_nvfp4_down_prefill", (256, 1, 1), (256, 1, 1), struct.pack("<QQQQQIIQ", d_gint_pf, d_cache, d_s2, d_gplan, d_gsl_pf, 0, 0, 0))
    launch_pack(cu, "qwen4_moe", "moe_gpu_nvfp4_gate_up", (128, 1, 1), (256, 1, 1), struct.pack("<QQQQQIIQ", d_x, d_cache, d_s2, d_gplan, d_gint_ref, 0, 0, 0))
    launch_pack(cu, "qwen4_moe", "moe_gpu_nvfp4_down", (128, 1, 1), (256, 1, 1), struct.pack("<QQQQQIIQ", d_gint_ref, d_cache, d_s2, d_gplan, d_gsl_ref, 0, 0, 0))
    cu.synchronize()

    got_pf = np.frombuffer(cu.copy_dtoh(d_gsl_pf, tokens * TOP_K * HIDDEN * 4), dtype=np.float32).reshape(tokens, TOP_K, HIDDEN)
    got_ref = np.frombuffer(cu.copy_dtoh(d_gsl_ref, tokens * TOP_K * HIDDEN * 4), dtype=np.float32).reshape(tokens, TOP_K, HIDDEN)
    # Check full FP64 NumPy math parity across all 40 tokens x 8 slots (unified BM=32 MMA for all cnt >= 1)!
    max_err_np = 0.0
    for t in range(tokens):
        xv = x_in[t].astype(np.float64)
        for k in range(TOP_K):
            eid = int(top_ids[t, k])
            g = xv @ refs[eid]["gate"].astype(np.float64).T
            u = xv @ refs[eid]["up"].astype(np.float64).T
            h = round_bf16((silu(g) * u).astype(np.float32)).astype(np.float64)
            ref_v = ((h @ refs[eid]["down"].astype(np.float64).T) * float(top_w[t, k])).astype(np.float32)
            max_err_np = max(max_err_np, float(np.max(np.abs(got_pf[t, k] - ref_v))))
    max_diff_pf_ref = float(np.max(np.abs(got_pf - got_ref)))
    assert max_err_np < 2e-2, f"moe_gpu_nvfp4_prefill vs NumPy FP64 mismatch: {max_err_np}"
    assert max_diff_pf_ref < 1.5e-2, f"moe_gpu_nvfp4_prefill vs decode MMA mismatch: {max_diff_pf_ref}"

    # Verify deterministic chunk-invariant moe_router_gemm_prefill_f32 (tokens=40 == tokens=19 == tokens=8 bit-exact!)
    w_rt = round_bf16(rng.normal(0.0, 0.05, size=(NUM_EXPERTS, HIDDEN)).astype(np.float32))
    d_wrt = cu.alloc(w_rt.size * 2)
    d_ro40 = cu.alloc(tokens * NUM_EXPERTS * 4)
    d_ro19 = cu.alloc(19 * NUM_EXPERTS * 4)
    cu.copy_htod(d_wrt, f32_to_bf16_u16(w_rt).tobytes())
    cu.launch("qwen4_moe", "moe_router_gemm_prefill_f32", ((tokens + 15) // 16, 4, 1), (256, 1, 1), [ctypes.c_uint64(d_x), ctypes.c_uint64(d_wrt), ctypes.c_uint64(d_ro40), ctypes.c_uint32(tokens)])
    cu.launch("qwen4_moe", "moe_router_gemm_prefill_f32", ((19 + 15) // 16, 4, 1), (256, 1, 1), [ctypes.c_uint64(d_x), ctypes.c_uint64(d_wrt), ctypes.c_uint64(d_ro19), ctypes.c_uint32(19)])
    cu.synchronize()
    ro40 = np.frombuffer(cu.copy_dtoh(d_ro40, tokens * NUM_EXPERTS * 4), dtype=np.float32).reshape(tokens, NUM_EXPERTS)
    ro19 = np.frombuffer(cu.copy_dtoh(d_ro19, 19 * NUM_EXPERTS * 4), dtype=np.float32).reshape(19, NUM_EXPERTS)
    assert np.array_equal(ro40[:19], ro19), "moe_router_gemm_prefill_f32 must be bit-exact across chunk sizes!"
    ref_ro = (x_in.astype(np.float64) @ w_rt.astype(np.float64).T).astype(np.float32)
    err_ro = float(np.max(np.abs(ro40 - ref_ro)))
    assert err_ro < 1e-3, f"moe_router_gemm_prefill_f32 math error: {err_ro}"
    print(f"L0 GPU prefill BM=32 MoE + router MMA (cnt 3..40, chunk bit-exact): PASS (vs_fp64={max_err_np:.3e}, router_err={err_ro:.3e})")


def test_gpu_fp8_derive_and_gemm_ops(cu: CudaDriver, rng: np.random.Generator) -> None:
    """Verify FP8 E4M3FN derive, quant, row/col rescale, W8A16 GEMM (BF16 & F32), and out_proj_hc_combine_fp8."""
    # 1. init_one_f32
    d_one = cu.alloc(4)
    cu.launch("qwen4_core", "init_one_f32", (1, 1, 1), (1, 1, 1), [ctypes.c_uint64(d_one)])
    cu.synchronize()
    one_val = np.frombuffer(cu.copy_dtoh(d_one, 4), dtype=np.float32)[0]
    assert one_val == 1.0, f"init_one_f32 got {one_val}"

    def dequant_fp8_e4m3_u8(arr_u8: np.ndarray) -> np.ndarray:
        b = arr_u8.astype(np.uint32)
        sign = np.where((b >> 7) != 0, -1.0, 1.0)
        exp = (b >> 3) & 0xF
        mant = b & 0x7
        sub = (mant.astype(np.float32) / 512.0) * sign
        norm = ((1.0 + mant.astype(np.float32) / 8.0) * np.ldexp(np.ones_like(mant, dtype=np.float32), exp.astype(np.int32) - 7)) * sign
        out = np.where(exp == 0, sub, norm)
        return np.where((exp == 15) & (mant == 7), 0.0, out).astype(np.float32)

    # 2. derive_bf16_to_fp8_rowwise across K=256 (warp reg), K=512 (warp reg 2x), K=2048 & K=10240 (SMEM 1-pass)
    for n_rows, k_dim in ((64, 256), (40, 512), (48, 2048), (16, 10240)):
        w_f32 = round_bf16(rng.normal(0.0, 0.4, size=(n_rows, k_dim)).astype(np.float32))
        w_f32[0, :] = 0.0  # exercise exact zero row
        d_src = cu.alloc(w_f32.size * 2)
        d_fp8 = cu.alloc(w_f32.size)
        d_sc = cu.alloc(n_rows * 4)
        cu.copy_htod(d_src, f32_to_bf16_u16(w_f32).tobytes())
        cu.launch(
            "qwen4_core", "derive_bf16_to_fp8_rowwise", (1024, 1, 1), (256, 1, 1),
            [ctypes.c_uint64(d_src), ctypes.c_uint64(d_fp8), ctypes.c_uint64(d_sc), ctypes.c_uint32(n_rows), ctypes.c_uint32(k_dim)],
        )
        cu.synchronize()
        got_u8 = np.frombuffer(cu.copy_dtoh(d_fp8, w_f32.size), dtype=np.uint8).reshape(n_rows, k_dim)
        got_sc = np.frombuffer(cu.copy_dtoh(d_sc, n_rows * 4), dtype=np.float32)
        rec = dequant_fp8_e4m3_u8(got_u8) * got_sc[:, None]
        assert got_sc[0] == 0.0 and np.all(rec[0] == 0.0)
        cos = float(np.dot(w_f32[1:].ravel(), rec[1:].ravel()) / (np.linalg.norm(w_f32[1:]) * np.linalg.norm(rec[1:]) + 1e-12))
        assert cos > 0.9985, f"derive_bf16_to_fp8_rowwise ({n_rows},{k_dim}) low cos={cos}"

    # 3. quant_bf16_to_fp8_rowwise (M=5 padded to 16) + bf16_mul_row_col_scale
    m_rows, m_pad, k_q, n_q = 5, 16, 2048, 256
    x_q = round_bf16(rng.normal(0.0, 0.5, size=(m_rows, k_q)).astype(np.float32))
    d_xq = cu.alloc(m_pad * k_q * 2)
    d_xfp8 = cu.alloc(m_pad * k_q)
    d_asc = cu.alloc(m_pad * 4)
    cu.copy_htod(d_xq, f32_to_bf16_u16(x_q).tobytes())
    cu.launch(
        "qwen4_core", "quant_bf16_to_fp8_rowwise", (m_pad, 1, 1), (256, 1, 1),
        [ctypes.c_uint64(d_xq), ctypes.c_uint64(d_xfp8), ctypes.c_uint64(d_asc), ctypes.c_uint32(m_rows), ctypes.c_uint32(k_q)],
    )
    cu.synchronize()
    q_u8 = np.frombuffer(cu.copy_dtoh(d_xfp8, m_pad * k_q), dtype=np.uint8).reshape(m_pad, k_q)
    q_sc = np.frombuffer(cu.copy_dtoh(d_asc, m_pad * 4), dtype=np.float32)
    assert np.all(q_u8[m_rows:] == 0) and np.all(q_sc[m_rows:] == 0.0), "padded quant rows must be zero"
    q_rec = dequant_fp8_e4m3_u8(q_u8[:m_rows]) * q_sc[:m_rows, None]
    cos_q = float(np.dot(x_q.ravel(), q_rec.ravel()) / (np.linalg.norm(x_q) * np.linalg.norm(q_rec) + 1e-12))
    assert cos_q > 0.9985, f"quant_bf16_to_fp8_rowwise cos={cos_q}"

    c_in = round_bf16(rng.normal(0.0, 1.0, size=(m_rows, n_q)).astype(np.float32))
    a_sc = rng.uniform(0.01, 2.0, size=(m_rows,)).astype(np.float32)
    w_sc = rng.uniform(0.01, 2.0, size=(n_q,)).astype(np.float32)
    d_c = cu.alloc(c_in.size * 2)
    d_as = cu.alloc(a_sc.nbytes)
    d_ws = cu.alloc(w_sc.nbytes)
    cu.copy_htod(d_c, f32_to_bf16_u16(c_in).tobytes())
    cu.copy_htod(d_as, a_sc.tobytes())
    cu.copy_htod(d_ws, w_sc.tobytes())
    cu.launch(
        "qwen4_core", "bf16_mul_row_col_scale", ((m_rows * n_q + 2047) // 2048, 1, 1), (256, 1, 1),
        [ctypes.c_uint64(d_c), ctypes.c_uint64(d_as), ctypes.c_uint64(d_ws), ctypes.c_uint32(m_rows), ctypes.c_uint32(n_q)],
    )
    cu.synchronize()
    c_got = bf16_u16_to_f32(np.frombuffer(cu.copy_dtoh(d_c, c_in.size * 2), dtype=np.uint16)).reshape(m_rows, n_q)
    c_ref = round_bf16((c_in * a_sc[:, None] * w_sc[None, :]).astype(np.float32))
    assert float(np.max(np.abs(c_got - c_ref))) == 0.0, "bf16_mul_row_col_scale must be bit-exact"

    # 4. gemm_bf16_fp8_m8_tn (BF16) and gemm_bf16_fp8_m8_tn_f32 (F32) across M in {1, 7, 8}
    n_g, k_g = 256, 2048
    w_bf = round_bf16(rng.normal(0.0, 0.35, size=(n_g, k_g)).astype(np.float32))
    d_wbf = cu.alloc(w_bf.size * 2)
    d_wfp8 = cu.alloc(w_bf.size)
    d_wsc = cu.alloc(n_g * 4)
    cu.copy_htod(d_wbf, f32_to_bf16_u16(w_bf).tobytes())
    cu.launch(
        "qwen4_core", "derive_bf16_to_fp8_rowwise", (1024, 1, 1), (256, 1, 1),
        [ctypes.c_uint64(d_wbf), ctypes.c_uint64(d_wfp8), ctypes.c_uint64(d_wsc), ctypes.c_uint32(n_g), ctypes.c_uint32(k_g)],
    )
    cu.synchronize()
    w_deq = dequant_fp8_e4m3_u8(np.frombuffer(cu.copy_dtoh(d_wfp8, w_bf.size), dtype=np.uint8).reshape(n_g, k_g)) * np.frombuffer(cu.copy_dtoh(d_wsc, n_g * 4), dtype=np.float32)[:, None]

    for m_tok in (1, 7, 8):
        x_m = round_bf16(rng.normal(0.0, 0.5, size=(m_tok, k_g)).astype(np.float32))
        d_xm = cu.alloc(x_m.size * 2)
        d_obf = cu.alloc(m_tok * n_g * 2)
        d_of32 = cu.alloc(m_tok * n_g * 4)
        cu.copy_htod(d_xm, f32_to_bf16_u16(x_m).tobytes())
        cu.launch(
            "qwen4_core", "gemm_bf16_fp8_m8_tn", ((n_g + 15) // 16, 1, 1), (256, 1, 1),
            [ctypes.c_uint64(d_xm), ctypes.c_uint64(d_wfp8), ctypes.c_uint64(d_wsc), ctypes.c_uint64(d_obf), ctypes.c_uint32(m_tok), ctypes.c_uint32(n_g), ctypes.c_uint32(k_g)],
        )
        cu.launch(
            "qwen4_core", "gemm_bf16_fp8_m8_tn_f32", ((n_g + 15) // 16, 1, 1), (256, 1, 1),
            [ctypes.c_uint64(d_xm), ctypes.c_uint64(d_wfp8), ctypes.c_uint64(d_wsc), ctypes.c_uint64(d_of32), ctypes.c_uint32(m_tok), ctypes.c_uint32(n_g), ctypes.c_uint32(k_g)],
        )
        cu.synchronize()
        ref_f32 = (x_m.astype(np.float64) @ w_deq.astype(np.float64).T).astype(np.float32)
        got_bf = bf16_u16_to_f32(np.frombuffer(cu.copy_dtoh(d_obf, m_tok * n_g * 2), dtype=np.uint16)).reshape(m_tok, n_g)
        got_f32 = np.frombuffer(cu.copy_dtoh(d_of32, m_tok * n_g * 4), dtype=np.float32).reshape(m_tok, n_g)
        assert float(np.max(np.abs(got_f32 - ref_f32))) < 2e-4, f"gemm_bf16_fp8_m8_tn_f32 M={m_tok} err"
        assert float(np.max(np.abs(got_bf - round_bf16(ref_f32)))) < 2e-2, f"gemm_bf16_fp8_m8_tn M={m_tok} err"
        inter_fp8 = n_g // 2
        d_osil = cu.alloc(m_tok * inter_fp8 * 2)
        cu.launch(
            "qwen4_core", "gemm_bf16_fp8_m8_silu_mul", ((inter_fp8 + 7) // 8, 1, 1), (256, 1, 1),
            [ctypes.c_uint64(d_xm), ctypes.c_uint64(d_wfp8), ctypes.c_uint64(d_wsc), ctypes.c_uint64(d_osil), ctypes.c_uint32(m_tok), ctypes.c_uint32(inter_fp8), ctypes.c_uint32(k_g)],
        )
        cu.synchronize()
        got_sil = bf16_u16_to_f32(np.frombuffer(cu.copy_dtoh(d_osil, m_tok * inter_fp8 * 2), dtype=np.uint16)).reshape(m_tok, inter_fp8)
        ref_gu_fp8 = round_bf16(ref_f32)
        ref_sil_fp8 = round_bf16((silu(ref_gu_fp8[:, :inter_fp8].astype(np.float64)) * ref_gu_fp8[:, inter_fp8:].astype(np.float64)).astype(np.float32))
        assert float(np.max(np.abs(got_sil - ref_sil_fp8))) < 2e-2, f"gemm_bf16_fp8_m8_silu_mul M={m_tok} err"

    # 5. out_proj_hc_combine_fp8 (M=8, [2048, 4096])
    m_op = 8
    x_op = round_bf16(rng.normal(0.0, 0.3, size=(m_op, 4096)).astype(np.float32))
    w_op = round_bf16(rng.normal(0.0, 0.25, size=(HIDDEN, 4096)).astype(np.float32))
    hs_in = round_bf16(rng.normal(0.0, 0.4, size=(m_op, HC_COUNT, HIDDEN)).astype(np.float32))
    inj = rng.uniform(0.5, 1.5, size=(m_op, HC_COUNT)).astype(np.float32)
    d_xop = cu.alloc(x_op.size * 2)
    d_wop_bf = cu.alloc(w_op.size * 2)
    d_wop_fp8 = cu.alloc(w_op.size)
    d_wop_sc = cu.alloc(HIDDEN * 4)
    d_hs = cu.alloc(hs_in.size * 2)
    d_inj = cu.alloc(inj.nbytes)
    cu.copy_htod(d_xop, f32_to_bf16_u16(x_op).tobytes())
    cu.copy_htod(d_wop_bf, f32_to_bf16_u16(w_op).tobytes())
    cu.copy_htod(d_hs, f32_to_bf16_u16(hs_in).tobytes())
    cu.copy_htod(d_inj, inj.tobytes())
    cu.launch(
        "qwen4_core", "derive_bf16_to_fp8_rowwise", (1024, 1, 1), (256, 1, 1),
        [ctypes.c_uint64(d_wop_bf), ctypes.c_uint64(d_wop_fp8), ctypes.c_uint64(d_wop_sc), ctypes.c_uint32(HIDDEN), ctypes.c_uint32(4096)],
    )
    cu.launch(
        "qwen4_core", "out_proj_hc_combine_fp8", (256, 1, 1), (256, 1, 1),
        [ctypes.c_uint64(d_xop), ctypes.c_uint64(d_wop_fp8), ctypes.c_uint64(d_wop_sc), ctypes.c_uint64(d_hs), ctypes.c_uint64(d_inj), ctypes.c_uint32(m_op)],
    )
    cu.synchronize()
    wop_deq = dequant_fp8_e4m3_u8(np.frombuffer(cu.copy_dtoh(d_wop_fp8, w_op.size), dtype=np.uint8).reshape(HIDDEN, 4096)) * np.frombuffer(cu.copy_dtoh(d_wop_sc, HIDDEN * 4), dtype=np.float32)[:, None]
    proj_bf = round_bf16((x_op.astype(np.float64) @ wop_deq.astype(np.float64).T).astype(np.float32))
    hs_ref = round_bf16((hs_in + inj[:, :, None] * proj_bf[:, None, :]).astype(np.float32))
    hs_got = bf16_u16_to_f32(np.frombuffer(cu.copy_dtoh(d_hs, hs_in.size * 2), dtype=np.uint16)).reshape(m_op, HC_COUNT, HIDDEN)
    max_op_err = float(np.max(np.abs(hs_got - hs_ref)))
    assert max_op_err < 2e-2, f"out_proj_hc_combine_fp8 err={max_op_err}"
    print(f"L0 GPU FP8 derive/quant/rescale/W8A16 GEMM/out_proj_hc_combine_fp8: PASS (op_err={max_op_err:.3e})")


def test_gpu_q8b128_derive_and_gemm_ops(cu: CudaDriver, rng: np.random.Generator) -> None:
    """L0 tests for Q8_0 block-128 derive, dynamic quant, W8A16 M<=8 GEMM + HC combine, and INT8 Tensor Core MMA."""
    # 1. derive_bf16_to_q8b128 across K=512, 2048, 4096 (including exact zero group)
    for n_rows, k_dim in ((40, 512), (48, 2048), (16, 4096)):
        w_f32 = round_bf16(rng.normal(0.0, 0.4, size=(n_rows, k_dim)).astype(np.float32))
        w_f32[0, :] = 0.0
        num_g = k_dim // 128
        d_src = cu.alloc(w_f32.size * 2)
        d_q8 = cu.alloc(w_f32.size)
        d_sc = cu.alloc(n_rows * num_g * 2)
        cu.copy_htod(d_src, f32_to_bf16_u16(w_f32).tobytes())
        cu.launch(
            "qwen4_core", "derive_bf16_to_q8b128", (1024, 1, 1), (256, 1, 1),
            [ctypes.c_uint64(d_src), ctypes.c_uint64(d_q8), ctypes.c_uint64(d_sc), ctypes.c_uint32(n_rows), ctypes.c_uint32(k_dim)],
        )
        cu.synchronize()
        got_i8 = np.frombuffer(cu.copy_dtoh(d_q8, w_f32.size), dtype=np.int8).reshape(n_rows, num_g, 128)
        got_sc = bf16_u16_to_f32(np.frombuffer(cu.copy_dtoh(d_sc, n_rows * num_g * 2), dtype=np.uint16)).reshape(num_g, n_rows).T
        rec = (got_i8.astype(np.float32) * got_sc[:, :, None]).reshape(n_rows, k_dim)
        assert np.all(got_sc[0] == 0.0) and np.all(rec[0] == 0.0)
        cos = float(np.dot(w_f32[1:].ravel(), rec[1:].ravel()) / (np.linalg.norm(w_f32[1:]) * np.linalg.norm(rec[1:]) + 1e-12))
        assert cos > 0.9999, f"derive_bf16_to_q8b128 ({n_rows},{k_dim}) low cos={cos}"

    # 2. gemm_bf16_q8b128_m8_tn & gemm_bf16_q8b128_m8_tn_f32 across K in {512, 2048} and M in {1, 7, 8}
    for n_g, k_g in ((128, 512), (256, 2048)):
        num_g = k_g // 128
        w_bf = round_bf16(rng.normal(0.0, 0.35, size=(n_g, k_g)).astype(np.float32))
        d_wbf = cu.alloc(w_bf.size * 2)
        d_wq8 = cu.alloc(w_bf.size)
        d_wsc = cu.alloc(n_g * num_g * 2)
        cu.copy_htod(d_wbf, f32_to_bf16_u16(w_bf).tobytes())
        cu.launch(
            "qwen4_core", "derive_bf16_to_q8b128", (1024, 1, 1), (256, 1, 1),
            [ctypes.c_uint64(d_wbf), ctypes.c_uint64(d_wq8), ctypes.c_uint64(d_wsc), ctypes.c_uint32(n_g), ctypes.c_uint32(k_g)],
        )
        cu.synchronize()
        w_i8 = np.frombuffer(cu.copy_dtoh(d_wq8, w_bf.size), dtype=np.int8).reshape(n_g, num_g, 128)
        w_sc = bf16_u16_to_f32(np.frombuffer(cu.copy_dtoh(d_wsc, n_g * num_g * 2), dtype=np.uint16)).reshape(num_g, n_g).T
        w_deq = (w_i8.astype(np.float64) * w_sc[:, :, None].astype(np.float64)).reshape(n_g, k_g)
        for m_tok in (1, 7, 8):
            x_m = round_bf16(rng.normal(0.0, 0.5, size=(m_tok, k_g)).astype(np.float32))
            d_xm = cu.alloc(x_m.size * 2)
            d_obf = cu.alloc(m_tok * n_g * 2)
            d_of32 = cu.alloc(m_tok * n_g * 4)
            cu.copy_htod(d_xm, f32_to_bf16_u16(x_m).tobytes())
            cu.launch(
                "qwen4_core", "gemm_bf16_q8b128_m8_tn", ((n_g + 15) // 16, 1, 1), (256, 1, 1),
                [ctypes.c_uint64(d_xm), ctypes.c_uint64(d_wq8), ctypes.c_uint64(d_wsc), ctypes.c_uint64(d_obf), ctypes.c_uint32(m_tok), ctypes.c_uint32(n_g), ctypes.c_uint32(k_g)],
            )
            cu.launch(
                "qwen4_core", "gemm_bf16_q8b128_m8_tn_f32", ((n_g + 15) // 16, 1, 1), (256, 1, 1),
                [ctypes.c_uint64(d_xm), ctypes.c_uint64(d_wq8), ctypes.c_uint64(d_wsc), ctypes.c_uint64(d_of32), ctypes.c_uint32(m_tok), ctypes.c_uint32(n_g), ctypes.c_uint32(k_g)],
            )
            cu.synchronize()
            ref_f32 = (x_m.astype(np.float64) @ w_deq.T).astype(np.float32)
            got_bf = bf16_u16_to_f32(np.frombuffer(cu.copy_dtoh(d_obf, m_tok * n_g * 2), dtype=np.uint16)).reshape(m_tok, n_g)
            got_f32 = np.frombuffer(cu.copy_dtoh(d_of32, m_tok * n_g * 4), dtype=np.float32).reshape(m_tok, n_g)
            assert float(np.max(np.abs(got_f32 - ref_f32))) < 2e-4, f"gemm_bf16_q8b128_m8_tn_f32 ({n_g},{k_g}) M={m_tok}"
            assert float(np.max(np.abs(got_bf - round_bf16(ref_f32)))) < 2e-2, f"gemm_bf16_q8b128_m8_tn ({n_g},{k_g}) M={m_tok}"

    # 2b. gemm_bf16_q8b128_m8_silu_mul (shared MoE gate_up + silu*up fusion, inter=512, K=2048, M=1,4,8)
    inter_sh, k_sh = 512, 2048
    w_sh_bf = round_bf16(rng.normal(0.0, 0.2, size=(2 * inter_sh, k_sh)).astype(np.float32))
    d_wsh_bf = cu.alloc(w_sh_bf.size * 2)
    d_wsh_q8 = cu.alloc(w_sh_bf.size)
    d_wsh_sc = cu.alloc(2 * inter_sh * (k_sh // 128) * 2)
    cu.copy_htod(d_wsh_bf, f32_to_bf16_u16(w_sh_bf).tobytes())
    cu.launch(
        "qwen4_core", "derive_bf16_to_q8b128", (1024, 1, 1), (256, 1, 1),
        [ctypes.c_uint64(d_wsh_bf), ctypes.c_uint64(d_wsh_q8), ctypes.c_uint64(d_wsh_sc), ctypes.c_uint32(2 * inter_sh), ctypes.c_uint32(k_sh)],
    )
    cu.synchronize()
    wsh_i8 = np.frombuffer(cu.copy_dtoh(d_wsh_q8, w_sh_bf.size), dtype=np.int8).reshape(2 * inter_sh, k_sh // 128, 128)
    wsh_sc = bf16_u16_to_f32(np.frombuffer(cu.copy_dtoh(d_wsh_sc, 2 * inter_sh * (k_sh // 128) * 2), dtype=np.uint16)).reshape(k_sh // 128, 2 * inter_sh).T
    wsh_deq = (wsh_i8.astype(np.float64) * wsh_sc[:, :, None].astype(np.float64)).reshape(2 * inter_sh, k_sh)
    for m_tok in (1, 4, 8):
        x_sh = round_bf16(rng.normal(0.0, 0.4, size=(m_tok, k_sh)).astype(np.float32))
        d_xsh = cu.alloc(x_sh.size * 2)
        d_osh = cu.alloc(m_tok * inter_sh * 2)
        cu.copy_htod(d_xsh, f32_to_bf16_u16(x_sh).tobytes())
        cu.launch(
            "qwen4_core", "gemm_bf16_q8b128_m8_silu_mul", (inter_sh // 4, 1, 1), (256, 1, 1),
            [ctypes.c_uint64(d_xsh), ctypes.c_uint64(d_wsh_q8), ctypes.c_uint64(d_wsh_sc), ctypes.c_uint64(d_osh), ctypes.c_uint32(m_tok), ctypes.c_uint32(inter_sh), ctypes.c_uint32(k_sh)],
        )
        cu.synchronize()
        got_sh = bf16_u16_to_f32(np.frombuffer(cu.copy_dtoh(d_osh, m_tok * inter_sh * 2), dtype=np.uint16)).reshape(m_tok, inter_sh)
        ref_gu = round_bf16((x_sh.astype(np.float64) @ wsh_deq.T).astype(np.float32))
        ref_sh = round_bf16((silu(ref_gu[:, :inter_sh].astype(np.float64)) * ref_gu[:, inter_sh:].astype(np.float64)).astype(np.float32))
        assert float(np.max(np.abs(got_sh - ref_sh))) < 2e-2, f"gemm_bf16_q8b128_m8_silu_mul M={m_tok}"

    # 2c. hc_down_silu_inj_q8b128 (has_inject=1 & 0, M=8 vs M=3 bit-exact) + hc_up_mix_q8b128
    m_hc = 8
    x_hc = round_bf16(rng.normal(0.0, 0.4, size=(m_hc, HC_HIDDEN)).astype(np.float32))
    wd_bf = round_bf16(rng.normal(0.0, 0.05, size=(HC_LOWRANK, HC_HIDDEN)).astype(np.float32))
    wi_bf = round_bf16(rng.normal(0.0, 0.05, size=(HC_COUNT, HC_HIDDEN)).astype(np.float32))
    wu_bf = round_bf16(rng.normal(0.0, 0.05, size=(HC_HIDDEN, HC_LOWRANK)).astype(np.float32))
    d_xhc = cu.alloc(x_hc.size * 2)
    d_wd_bf = cu.alloc(wd_bf.size * 2)
    d_wd_q8 = cu.alloc(wd_bf.size)
    d_wd_sc = cu.alloc(HC_LOWRANK * (HC_HIDDEN // 128) * 2)
    d_wi_bf = cu.alloc(wi_bf.size * 2)
    d_wu_bf = cu.alloc(wu_bf.size * 2)
    d_wu_q8 = cu.alloc(wu_bf.size)
    d_wu_sc = cu.alloc(HC_HIDDEN * (HC_LOWRANK // 128) * 2)
    d_hclow = cu.alloc(m_hc * HC_LOWRANK * 2)
    d_injw = cu.alloc(m_hc * HC_COUNT * 4)
    d_spart = cu.alloc(17 * 2048 * 4)
    d_cnt = cu.alloc(64 * 4)
    d_mixed = cu.alloc(m_hc * HIDDEN * 2)
    cu.copy_htod(d_xhc, f32_to_bf16_u16(x_hc).tobytes())
    cu.copy_htod(d_wd_bf, f32_to_bf16_u16(wd_bf).tobytes())
    cu.copy_htod(d_wi_bf, f32_to_bf16_u16(wi_bf).tobytes())
    cu.copy_htod(d_wu_bf, f32_to_bf16_u16(wu_bf).tobytes())
    cu.copy_htod(d_cnt, bytes(64 * 4))
    cu.launch(
        "qwen4_core", "derive_bf16_to_q8b128", (HC_LOWRANK, 1, 1), (256, 1, 1),
        [ctypes.c_uint64(d_wd_bf), ctypes.c_uint64(d_wd_q8), ctypes.c_uint64(d_wd_sc), ctypes.c_uint32(HC_LOWRANK), ctypes.c_uint32(HC_HIDDEN)],
    )
    cu.launch(
        "qwen4_core", "derive_bf16_to_q8b128", (HC_HIDDEN, 1, 1), (256, 1, 1),
        [ctypes.c_uint64(d_wu_bf), ctypes.c_uint64(d_wu_q8), ctypes.c_uint64(d_wu_sc), ctypes.c_uint32(HC_HIDDEN), ctypes.c_uint32(HC_LOWRANK)],
    )
    cu.synchronize()
    wd_i8 = np.frombuffer(cu.copy_dtoh(d_wd_q8, wd_bf.size), dtype=np.int8).reshape(HC_LOWRANK, HC_HIDDEN // 128, 128)
    wd_sc = bf16_u16_to_f32(np.frombuffer(cu.copy_dtoh(d_wd_sc, HC_LOWRANK * (HC_HIDDEN // 128) * 2), dtype=np.uint16)).reshape(HC_HIDDEN // 128, HC_LOWRANK).T
    wd_deq = (wd_i8.astype(np.float64) * wd_sc[:, :, None].astype(np.float64)).reshape(HC_LOWRANK, HC_HIDDEN)
    wu_i8 = np.frombuffer(cu.copy_dtoh(d_wu_q8, wu_bf.size), dtype=np.int8).reshape(HC_HIDDEN, HC_LOWRANK // 128, 128)
    wu_sc = bf16_u16_to_f32(np.frombuffer(cu.copy_dtoh(d_wu_sc, HC_HIDDEN * (HC_LOWRANK // 128) * 2), dtype=np.uint16)).reshape(HC_LOWRANK // 128, HC_HIDDEN).T
    wu_deq = (wu_i8.astype(np.float64) * wu_sc[:, :, None].astype(np.float64)).reshape(HC_HIDDEN, HC_LOWRANK)
    launch_pack(
        cu, "qwen4_core", "hc_down_silu_inj_q8b128", (17, 16, 1), (256, 1, 1),
        struct.pack("<QQQQQQQQII", d_xhc, d_wd_q8, d_wd_sc, d_wi_bf, d_hclow, d_injw, d_spart, d_cnt, m_hc, 1),
    )
    cu.synchronize()
    got_low8 = bf16_u16_to_f32(np.frombuffer(cu.copy_dtoh(d_hclow, m_hc * HC_LOWRANK * 2), dtype=np.uint16)).reshape(m_hc, HC_LOWRANK)
    got_inj8 = np.frombuffer(cu.copy_dtoh(d_injw, m_hc * HC_COUNT * 4), dtype=np.float32).reshape(m_hc, HC_COUNT)
    ref_dot = round_bf16((x_hc.astype(np.float64) @ wd_deq.T).astype(np.float32))
    ref_low = round_bf16(silu(ref_dot * 0.25).astype(np.float32))
    ref_inj = (2.0 * sigmoid((x_hc.astype(np.float64) @ wi_bf.astype(np.float64).T) * 0.25)).astype(np.float32)
    assert float(np.max(np.abs(got_low8 - ref_low))) < 2e-2, "hc_down_silu_inj_q8b128 low mismatch"
    assert float(np.max(np.abs(got_inj8 - ref_inj))) < 2e-4, "hc_down_silu_inj_q8b128 inj mismatch"
    assert int(np.max(np.frombuffer(cu.copy_dtoh(d_cnt, 64 * 4), dtype=np.uint32))) == 0
    launch_pack(
        cu, "qwen4_core", "hc_down_silu_inj_q8b128", (16, 16, 1), (256, 1, 1),
        struct.pack("<QQQQQQQQII", d_xhc, d_wd_q8, d_wd_sc, 0, d_hclow, 0, d_spart, d_cnt, 3, 0),
    )
    cu.synchronize()
    got_low3 = bf16_u16_to_f32(np.frombuffer(cu.copy_dtoh(d_hclow, 3 * HC_LOWRANK * 2), dtype=np.uint16)).reshape(3, HC_LOWRANK)
    assert np.array_equal(got_low3, got_low8[:3]), "hc_down_silu_inj_q8b128 M=3 vs M=8 drift!"
    cu.copy_htod(d_hclow, f32_to_bf16_u16(got_low8).tobytes())
    cu.launch(
        "qwen4_core", "hc_up_mix_q8b128", (128, 1, 1), (256, 1, 1),
        [ctypes.c_uint64(d_hclow), ctypes.c_uint64(d_wu_q8), ctypes.c_uint64(d_wu_sc), ctypes.c_uint64(d_xhc), ctypes.c_uint64(d_mixed), ctypes.c_uint32(m_hc)],
    )
    cu.synchronize()
    got_mix8 = bf16_u16_to_f32(np.frombuffer(cu.copy_dtoh(d_mixed, m_hc * HIDDEN * 2), dtype=np.uint16)).reshape(m_hc, HIDDEN)
    ref_up = round_bf16((got_low8.astype(np.float64) @ wu_deq.T).astype(np.float32)).reshape(m_hc, HC_COUNT, HIDDEN)
    ref_mix = round_bf16((np.sum(sigmoid(ref_up.astype(np.float64)) * x_hc.reshape(m_hc, HC_COUNT, HIDDEN).astype(np.float64), axis=1) * 0.25).astype(np.float32))
    assert float(np.max(np.abs(got_mix8 - ref_mix))) < 1e-2, "hc_up_mix_q8b128 mismatch"
    cu.launch(
        "qwen4_core", "hc_up_mix_q8b128", (128, 1, 1), (256, 1, 1),
        [ctypes.c_uint64(d_hclow), ctypes.c_uint64(d_wu_q8), ctypes.c_uint64(d_wu_sc), ctypes.c_uint64(d_xhc), ctypes.c_uint64(d_mixed), ctypes.c_uint32(3)],
    )
    cu.synchronize()
    got_mix3 = bf16_u16_to_f32(np.frombuffer(cu.copy_dtoh(d_mixed, 3 * HIDDEN * 2), dtype=np.uint16)).reshape(3, HIDDEN)
    assert np.array_equal(got_mix3, got_mix8[:3]), "hc_up_mix_q8b128 M=3 vs M=8 drift!"

    # 3. out_proj_hc_combine_q8b128 (M=8, [2048, 4096])
    m_op = 8
    x_op = round_bf16(rng.normal(0.0, 0.3, size=(m_op, 4096)).astype(np.float32))
    w_op = round_bf16(rng.normal(0.0, 0.25, size=(HIDDEN, 4096)).astype(np.float32))
    hs_in = round_bf16(rng.normal(0.0, 0.4, size=(m_op, HC_COUNT, HIDDEN)).astype(np.float32))
    inj = rng.uniform(0.5, 1.5, size=(m_op, HC_COUNT)).astype(np.float32)
    d_xop = cu.alloc(x_op.size * 2)
    d_wop_bf = cu.alloc(w_op.size * 2)
    d_wop_q8 = cu.alloc(w_op.size)
    d_wop_sc = cu.alloc(HIDDEN * (4096 // 128) * 2)
    d_hs = cu.alloc(hs_in.size * 2)
    d_inj = cu.alloc(inj.nbytes)
    cu.copy_htod(d_xop, f32_to_bf16_u16(x_op).tobytes())
    cu.copy_htod(d_wop_bf, f32_to_bf16_u16(w_op).tobytes())
    cu.copy_htod(d_hs, f32_to_bf16_u16(hs_in).tobytes())
    cu.copy_htod(d_inj, inj.tobytes())
    cu.launch(
        "qwen4_core", "derive_bf16_to_q8b128", (1024, 1, 1), (256, 1, 1),
        [ctypes.c_uint64(d_wop_bf), ctypes.c_uint64(d_wop_q8), ctypes.c_uint64(d_wop_sc), ctypes.c_uint32(HIDDEN), ctypes.c_uint32(4096)],
    )
    cu.launch(
        "qwen4_core", "out_proj_hc_combine_q8b128", (256, 1, 1), (512, 1, 1),
        [ctypes.c_uint64(d_xop), ctypes.c_uint64(d_wop_q8), ctypes.c_uint64(d_wop_sc), ctypes.c_uint64(d_hs), ctypes.c_uint64(d_inj), ctypes.c_uint32(m_op)],
    )
    cu.synchronize()
    wop_i8 = np.frombuffer(cu.copy_dtoh(d_wop_q8, w_op.size), dtype=np.int8).reshape(HIDDEN, 32, 128)
    wop_sc = bf16_u16_to_f32(np.frombuffer(cu.copy_dtoh(d_wop_sc, HIDDEN * 32 * 2), dtype=np.uint16)).reshape(32, HIDDEN).T
    wop_deq = (wop_i8.astype(np.float64) * wop_sc[:, :, None].astype(np.float64)).reshape(HIDDEN, 4096)
    proj_bf = round_bf16((x_op.astype(np.float64) @ wop_deq.T).astype(np.float32))
    hs_ref = round_bf16((hs_in + inj[:, :, None] * proj_bf[:, None, :]).astype(np.float32))
    hs_got = bf16_u16_to_f32(np.frombuffer(cu.copy_dtoh(d_hs, hs_in.size * 2), dtype=np.uint16)).reshape(m_op, HC_COUNT, HIDDEN)
    max_op_err = float(np.max(np.abs(hs_got - hs_ref)))
    assert max_op_err < 2e-2, f"out_proj_hc_combine_q8b128 err={max_op_err}"

    # 4. quant_bf16_to_q8b128 + gemm_q8b128_prefill_mma (64x64) & gemm_q8b128_prefill_mma_128x128 (3-stage!) + bit-exact parity!
    m_full, n_pf, k_pf = 269, 320, 2048
    num_g_pf = k_pf // 128
    x_pf = round_bf16(rng.normal(0.0, 0.45, size=(m_full, k_pf)).astype(np.float32))
    w_pf = round_bf16(rng.normal(0.0, 0.25, size=(n_pf, k_pf)).astype(np.float32))
    d_xpf = cu.alloc(x_pf.size * 2)
    d_xq8 = cu.alloc(x_pf.size)
    d_xsc = cu.alloc(m_full * num_g_pf * 4)
    d_wpf = cu.alloc(w_pf.size * 2)
    d_wq8 = cu.alloc(w_pf.size)
    d_wsc = cu.alloc(n_pf * num_g_pf * 2)
    d_cpf = cu.alloc(m_full * n_pf * 2)
    d_cpf128 = cu.alloc(m_full * n_pf * 2)
    cu.copy_htod(d_xpf, f32_to_bf16_u16(x_pf).tobytes())
    cu.copy_htod(d_wpf, f32_to_bf16_u16(w_pf).tobytes())
    cu.launch(
        "qwen4_core", "derive_bf16_to_q8b128", (1024, 1, 1), (256, 1, 1),
        [ctypes.c_uint64(d_wpf), ctypes.c_uint64(d_wq8), ctypes.c_uint64(d_wsc), ctypes.c_uint32(n_pf), ctypes.c_uint32(k_pf)],
    )
    cu.launch(
        "qwen4_core", "quant_bf16_to_q8b128", (m_full, 1, 1), (256, 1, 1),
        [ctypes.c_uint64(d_xpf), ctypes.c_uint64(d_xq8), ctypes.c_uint64(d_xsc), ctypes.c_uint32(m_full), ctypes.c_uint32(k_pf)],
    )
    cu.launch(
        "qwen4_core", "gemm_q8b128_prefill_mma", ((n_pf + 63) // 64, (m_full + 63) // 64, 1), (128, 1, 1),
        [ctypes.c_uint64(d_xq8), ctypes.c_uint64(d_xsc), ctypes.c_uint64(d_wq8), ctypes.c_uint64(d_wsc), ctypes.c_uint64(d_cpf), ctypes.c_uint32(m_full), ctypes.c_uint32(n_pf), ctypes.c_uint32(k_pf)],
    )
    cu.launch(
        "qwen4_core", "gemm_q8b128_prefill_mma_128x128", ((n_pf + 127) // 128, (m_full + 127) // 128, 1), (256, 1, 1),
        [ctypes.c_uint64(d_xq8), ctypes.c_uint64(d_xsc), ctypes.c_uint64(d_wq8), ctypes.c_uint64(d_wsc), ctypes.c_uint64(d_cpf128), ctypes.c_uint32(m_full), ctypes.c_uint32(n_pf), ctypes.c_uint32(k_pf)],
    )
    cu.synchronize()
    got_full_u16 = np.frombuffer(cu.copy_dtoh(d_cpf, m_full * n_pf * 2), dtype=np.uint16).reshape(m_full, n_pf).copy()
    got_128_u16 = np.frombuffer(cu.copy_dtoh(d_cpf128, m_full * n_pf * 2), dtype=np.uint16).reshape(m_full, n_pf).copy()
    assert np.array_equal(got_128_u16, got_full_u16), "128x128 vs 64x64 INT8 MMA mismatch!"
    got_full = bf16_u16_to_f32(got_full_u16)
    xq_i8 = np.frombuffer(cu.copy_dtoh(d_xq8, x_pf.size), dtype=np.int8).reshape(m_full, num_g_pf, 128)
    xq_sc = np.frombuffer(cu.copy_dtoh(d_xsc, m_full * num_g_pf * 4), dtype=np.float32).reshape(num_g_pf, m_full).T
    wq_i8 = np.frombuffer(cu.copy_dtoh(d_wq8, w_pf.size), dtype=np.int8).reshape(n_pf, num_g_pf, 128)
    wq_sc = bf16_u16_to_f32(np.frombuffer(cu.copy_dtoh(d_wsc, n_pf * num_g_pf * 2), dtype=np.uint16)).reshape(num_g_pf, n_pf).T
    ref_mma = np.zeros((m_full, n_pf), dtype=np.float64)
    for g in range(num_g_pf):
        ref_mma += (xq_i8[:, g, :].astype(np.float64) @ wq_i8[:, g, :].astype(np.float64).T) * (xq_sc[:, g : g + 1].astype(np.float64) * wq_sc[:, g : g + 1].T.astype(np.float64))
    ref_bf = round_bf16(ref_mma.astype(np.float32))
    mma_err = float(np.max(np.abs(got_full - ref_bf)))
    mma_rel = float(np.linalg.norm(got_full - ref_bf) / (np.linalg.norm(ref_bf) + 1e-12))
    assert mma_rel < 1e-4 and mma_err < 0.1, f"gemm_q8b128_prefill_mma err={mma_err} rel={mma_rel}"
    ref_fp64 = (x_pf.astype(np.float64) @ w_pf.astype(np.float64).T).astype(np.float32)
    mma_cos = float(np.dot(got_full.ravel(), ref_fp64.ravel()) / (np.linalg.norm(got_full) * np.linalg.norm(ref_fp64) + 1e-12))
    assert mma_cos > 0.9999, f"gemm_q8b128_prefill_mma vs FP64 low cos={mma_cos}"

    # Bit-exact chunk invariance across M=17 vs M=269 on 128x128!
    m_c1 = 17
    d_c1 = cu.alloc(m_c1 * n_pf * 2)
    cu.launch(
        "qwen4_core", "quant_bf16_to_q8b128", (m_c1, 1, 1), (256, 1, 1),
        [ctypes.c_uint64(d_xpf), ctypes.c_uint64(d_xq8), ctypes.c_uint64(d_xsc), ctypes.c_uint32(m_c1), ctypes.c_uint32(k_pf)],
    )
    cu.launch(
        "qwen4_core", "gemm_q8b128_prefill_mma_128x128", ((n_pf + 127) // 128, (m_c1 + 127) // 128, 1), (256, 1, 1),
        [ctypes.c_uint64(d_xq8), ctypes.c_uint64(d_xsc), ctypes.c_uint64(d_wq8), ctypes.c_uint64(d_wsc), ctypes.c_uint64(d_c1), ctypes.c_uint32(m_c1), ctypes.c_uint32(n_pf), ctypes.c_uint32(k_pf)],
    )
    cu.synchronize()
    got_c1_u16 = np.frombuffer(cu.copy_dtoh(d_c1, m_c1 * n_pf * 2), dtype=np.uint16).reshape(m_c1, n_pf)
    assert np.array_equal(got_c1_u16, got_128_u16[:m_c1]), "gemm_q8b128_prefill_mma_128x128 chunk invariance drift!"
    print(f"L0 GPU Q8_0 b128 derive/quant/W8A16 GEMM/out_proj_hc/INT8 MMA 64&128: PASS (mma_err={mma_err:.3e}, cos={mma_cos:.6f}, 128==64==chunk bit-exact)")


def test_gpu_bf16_prefill_mma(cu: CudaDriver, rng: np.random.Generator) -> None:
    """Verify deterministic chunk-invariant BF16 MMA prefill GEMM (`gemm_bf16_tn_prefill_mma`)."""
    m_full, k_dim = 39, 2048
    for n_dim in (64, 256):
        a_f = round_bf16((rng.standard_normal((m_full, k_dim)) * 0.25).astype(np.float32))
        b_f = round_bf16((rng.standard_normal((n_dim, k_dim)) * 0.25).astype(np.float32))
        a_bytes = f32_to_bf16_u16(a_f).tobytes()
        b_bytes = f32_to_bf16_u16(b_f).tobytes()
        d_a = cu.alloc(len(a_bytes))
        d_b = cu.alloc(len(b_bytes))
        cu.copy_htod(d_a, a_bytes)
        cu.copy_htod(d_b, b_bytes)
        d_out_full = cu.alloc(m_full * n_dim * 2)
        grid_full = (min(128, ((m_full + 31) // 32) * ((n_dim + 63) // 64)), 1, 1)
        cu.launch(
            "qwen4_core",
            "gemm_bf16_tn_prefill_mma",
            grid_full,
            (256, 1, 1),
            [ctypes.c_uint64(d_a), ctypes.c_uint64(d_b), ctypes.c_uint64(d_out_full), ctypes.c_uint32(m_full), ctypes.c_uint32(n_dim), ctypes.c_uint32(k_dim)],
        )
        cu.synchronize()
        got_full_u16 = np.frombuffer(cu.copy_dtoh(d_out_full, m_full * n_dim * 2), dtype=np.uint16).reshape(m_full, n_dim)
        got_full = bf16_u16_to_f32(got_full_u16)
        ref = round_bf16((a_f.astype(np.float64) @ b_f.astype(np.float64).T).astype(np.float32))
        rel = float(np.linalg.norm(got_full - ref) / (np.linalg.norm(ref) + 1e-12))
        assert rel < 1e-3, f"gemm_bf16_tn_prefill_mma N={n_dim} rel={rel}"

        # Bit-exact chunk invariance across M=19 and M=1 slices
        for m_sub in (19, 1):
            d_sub = cu.alloc(m_sub * n_dim * 2)
            grid_sub = (min(128, ((m_sub + 31) // 32) * ((n_dim + 63) // 64)), 1, 1)
            cu.launch(
                "qwen4_core",
                "gemm_bf16_tn_prefill_mma",
                grid_sub,
                (256, 1, 1),
                [ctypes.c_uint64(d_a), ctypes.c_uint64(d_b), ctypes.c_uint64(d_sub), ctypes.c_uint32(m_sub), ctypes.c_uint32(n_dim), ctypes.c_uint32(k_dim)],
            )
            cu.synchronize()
            got_sub_u16 = np.frombuffer(cu.copy_dtoh(d_sub, m_sub * n_dim * 2), dtype=np.uint16).reshape(m_sub, n_dim)
            assert np.array_equal(got_sub_u16, got_full_u16[:m_sub]), f"gemm_bf16_tn_prefill_mma chunk drift M={m_sub} N={n_dim}"
    print("L0 GPU gemm_bf16_tn_prefill_mma: PASS (N=64,256 FP64 accurate + M=39/19/1 bit-exact)")


def test_gpu_m1_fused_ops(cu: CudaDriver, rng: np.random.Generator) -> None:
    """L0 tests for Wave 1 fused M=1 decode kernels across core, GDN, and MoE (incl. inline cold UVA fetch)."""
    # 1. hc_norm_down_silu_inj_q8b128_m1 (has_inject=1 & 0) + hc_up_mix_q8b128_m1 + out_proj_hc_combine_q8b128_m1
    h_in = round_bf16(rng.normal(0.0, 0.4, size=(1, HC_COUNT, HIDDEN)).astype(np.float32))
    hc_nw = round_bf16(rng.uniform(-0.2, 0.2, size=(HC_HIDDEN,)).astype(np.float32))
    wd_bf = round_bf16(rng.normal(0.0, 0.05, size=(HC_LOWRANK, HC_HIDDEN)).astype(np.float32))
    wi_bf = round_bf16(rng.normal(0.0, 0.05, size=(HC_COUNT, HC_HIDDEN)).astype(np.float32))
    wu_bf = round_bf16(rng.normal(0.0, 0.05, size=(HC_HIDDEN, HC_LOWRANK)).astype(np.float32))
    d_h = cu.alloc(HC_HIDDEN * 2)
    d_nw = cu.alloc(HC_HIDDEN * 2)
    d_hn = cu.alloc(HC_HIDDEN * 2)
    d_wd_bf = cu.alloc(wd_bf.size * 2)
    d_wd_q8 = cu.alloc(wd_bf.size)
    d_wd_sc = cu.alloc(HC_LOWRANK * (HC_HIDDEN // 128) * 2)
    d_wi = cu.alloc(wi_bf.size * 2)
    d_wu_bf = cu.alloc(wu_bf.size * 2)
    d_wu_q8 = cu.alloc(wu_bf.size)
    d_wu_sc = cu.alloc(HC_HIDDEN * (HC_LOWRANK // 128) * 2)
    d_hclow = cu.alloc(HC_LOWRANK * 2)
    d_injw = cu.alloc(HC_COUNT * 4)
    d_mixed = cu.alloc(HIDDEN * 2)
    cu.copy_htod(d_h, f32_to_bf16_u16(h_in).tobytes())
    cu.copy_htod(d_nw, f32_to_bf16_u16(hc_nw).tobytes())
    cu.copy_htod(d_wd_bf, f32_to_bf16_u16(wd_bf).tobytes())
    cu.copy_htod(d_wi, f32_to_bf16_u16(wi_bf).tobytes())
    cu.copy_htod(d_wu_bf, f32_to_bf16_u16(wu_bf).tobytes())
    cu.launch(
        "qwen4_core", "derive_bf16_to_q8b128", (HC_LOWRANK, 1, 1), (256, 1, 1),
        [ctypes.c_uint64(d_wd_bf), ctypes.c_uint64(d_wd_q8), ctypes.c_uint64(d_wd_sc), ctypes.c_uint32(HC_LOWRANK), ctypes.c_uint32(HC_HIDDEN)],
    )
    cu.launch(
        "qwen4_core", "derive_bf16_to_q8b128", (HC_HIDDEN, 1, 1), (256, 1, 1),
        [ctypes.c_uint64(d_wu_bf), ctypes.c_uint64(d_wu_q8), ctypes.c_uint64(d_wu_sc), ctypes.c_uint32(HC_HIDDEN), ctypes.c_uint32(HC_LOWRANK)],
    )
    launch_pack(
        cu, "qwen4_core", "hc_norm_down_silu_inj_q8b128_m1", (HC_LOWRANK, 1, 1), (512, 1, 1),
        struct.pack("<QQQQQQQQII", d_h, d_nw, d_wd_q8, d_wd_sc, d_wi, d_hn, d_hclow, d_injw, 1, 0),
    )
    cu.launch(
        "qwen4_core", "hc_up_mix_q8b128_m1", (1024, 1, 1), (128, 1, 1),
        [ctypes.c_uint64(d_hclow), ctypes.c_uint64(d_wu_q8), ctypes.c_uint64(d_wu_sc), ctypes.c_uint64(d_hn), ctypes.c_uint64(d_mixed)],
    )
    cu.synchronize()
    wd_deq = (
        np.frombuffer(cu.copy_dtoh(d_wd_q8, wd_bf.size), dtype=np.int8).reshape(HC_LOWRANK, HC_HIDDEN // 128, 128).astype(np.float64)
        * bf16_u16_to_f32(np.frombuffer(cu.copy_dtoh(d_wd_sc, HC_LOWRANK * (HC_HIDDEN // 128) * 2), dtype=np.uint16)).reshape(HC_HIDDEN // 128, HC_LOWRANK).T[:, :, None].astype(np.float64)
    ).reshape(HC_LOWRANK, HC_HIDDEN)
    wu_deq = (
        np.frombuffer(cu.copy_dtoh(d_wu_q8, wu_bf.size), dtype=np.int8).reshape(HC_HIDDEN, HC_LOWRANK // 128, 128).astype(np.float64)
        * bf16_u16_to_f32(np.frombuffer(cu.copy_dtoh(d_wu_sc, HC_HIDDEN * (HC_LOWRANK // 128) * 2), dtype=np.uint16)).reshape(HC_LOWRANK // 128, HC_HIDDEN).T[:, :, None].astype(np.float64)
    ).reshape(HC_HIDDEN, HC_LOWRANK)
    hn_ref = np.stack([round_bf16(rms_norm_gemma(h_in[0, s], hc_nw[s * HIDDEN : (s + 1) * HIDDEN])) for s in range(HC_COUNT)], axis=0).reshape(1, HC_HIDDEN)
    hn_got = bf16_u16_to_f32(np.frombuffer(cu.copy_dtoh(d_hn, HC_HIDDEN * 2), dtype=np.uint16)).reshape(1, HC_HIDDEN)
    assert float(np.max(np.abs(hn_got - hn_ref))) < 2e-2, "hc_norm_down_silu_inj_q8b128_m1 h_normed mismatch"
    low_ref = round_bf16(silu(round_bf16((hn_ref.astype(np.float64) @ wd_deq.T).astype(np.float32)) * 0.25).astype(np.float32))
    low_got = bf16_u16_to_f32(np.frombuffer(cu.copy_dtoh(d_hclow, HC_LOWRANK * 2), dtype=np.uint16)).reshape(1, HC_LOWRANK)
    inj_ref = (2.0 * sigmoid((hn_ref.astype(np.float64) @ wi_bf.astype(np.float64).T) * 0.25)).astype(np.float32)
    inj_got = np.frombuffer(cu.copy_dtoh(d_injw, HC_COUNT * 4), dtype=np.float32).reshape(1, HC_COUNT)
    assert float(np.max(np.abs(low_got - low_ref))) < 2e-2, "hc_norm_down_silu_inj_q8b128_m1 hc_low mismatch"
    assert float(np.max(np.abs(inj_got - inj_ref))) < 2e-4, "hc_norm_down_silu_inj_q8b128_m1 inj_w mismatch"
    up_ref = round_bf16((low_got.astype(np.float64) @ wu_deq.T).astype(np.float32)).reshape(HC_COUNT, HIDDEN)
    mix_ref = round_bf16((np.sum(sigmoid(up_ref.astype(np.float64)) * hn_got.reshape(HC_COUNT, HIDDEN).astype(np.float64), axis=0) * 0.25).astype(np.float32))
    mix_got = bf16_u16_to_f32(np.frombuffer(cu.copy_dtoh(d_mixed, HIDDEN * 2), dtype=np.uint16))
    assert float(np.max(np.abs(mix_got - mix_ref))) < 1e-2, "hc_up_mix_q8b128_m1 mismatch"

    # 2. out_proj_hc_combine_q8b128_m1 + gemm_bf16_q8b128_m1_{tn, tn_r1, silu_mul}
    x_op = round_bf16(rng.normal(0.0, 0.3, size=(1, 4096)).astype(np.float32))
    w_op = round_bf16(rng.normal(0.0, 0.2, size=(HIDDEN, 4096)).astype(np.float32))
    d_xop = cu.alloc(4096 * 2)
    d_wop_bf = cu.alloc(w_op.size * 2)
    d_wop_q8 = cu.alloc(w_op.size)
    d_wop_sc = cu.alloc(HIDDEN * 32 * 2)
    cu.copy_htod(d_xop, f32_to_bf16_u16(x_op).tobytes())
    cu.copy_htod(d_wop_bf, f32_to_bf16_u16(w_op).tobytes())
    cu.launch(
        "qwen4_core", "derive_bf16_to_q8b128", (1024, 1, 1), (256, 1, 1),
        [ctypes.c_uint64(d_wop_bf), ctypes.c_uint64(d_wop_q8), ctypes.c_uint64(d_wop_sc), ctypes.c_uint32(HIDDEN), ctypes.c_uint32(4096)],
    )
    cu.launch(
        "qwen4_core", "out_proj_hc_combine_q8b128_m1", (512, 1, 1), (128, 1, 1),
        [ctypes.c_uint64(d_xop), ctypes.c_uint64(d_wop_q8), ctypes.c_uint64(d_wop_sc), ctypes.c_uint64(d_h), ctypes.c_uint64(d_injw)],
    )
    cu.synchronize()
    wop_deq = (
        np.frombuffer(cu.copy_dtoh(d_wop_q8, w_op.size), dtype=np.int8).reshape(HIDDEN, 32, 128).astype(np.float64)
        * bf16_u16_to_f32(np.frombuffer(cu.copy_dtoh(d_wop_sc, HIDDEN * 32 * 2), dtype=np.uint16)).reshape(32, HIDDEN).T[:, :, None].astype(np.float64)
    ).reshape(HIDDEN, 4096)
    hs_ref = round_bf16((h_in[0] + inj_got[0, :, None] * round_bf16((x_op.astype(np.float64) @ wop_deq.T).astype(np.float32))).astype(np.float32))
    hs_got = bf16_u16_to_f32(np.frombuffer(cu.copy_dtoh(d_h, HC_HIDDEN * 2), dtype=np.uint16)).reshape(HC_COUNT, HIDDEN)
    op_rel = float(np.linalg.norm(hs_got - hs_ref) / (np.linalg.norm(hs_ref) + 1e-12))
    assert op_rel < 1e-3, f"out_proj_hc_combine_q8b128_m1 mismatch rel={op_rel} max={float(np.max(np.abs(hs_got - hs_ref)))}"

    for entry, n_rows, k_dim, grid_x, is_f32 in (
        ("gemm_bf16_q8b128_m1_tn", 256, 2048, 32, False),
        ("gemm_bf16_q8b128_m1_tn_r1", 256, 512, 64, False),
        ("gemm_bf16_q8b128_m1_tn_f32", 256, 2048, 64, True),
    ):
        xg = round_bf16(rng.normal(0.0, 0.4, size=(1, k_dim)).astype(np.float32))
        wg = round_bf16(rng.normal(0.0, 0.25, size=(n_rows, k_dim)).astype(np.float32))
        d_xg = cu.alloc(k_dim * 2)
        d_wg_bf = cu.alloc(wg.size * 2)
        d_wg_q8 = cu.alloc(wg.size)
        d_wg_sc = cu.alloc(n_rows * (k_dim // 128) * 2)
        d_og = cu.alloc(n_rows * (4 if is_f32 else 2))
        cu.copy_htod(d_xg, f32_to_bf16_u16(xg).tobytes())
        cu.copy_htod(d_wg_bf, f32_to_bf16_u16(wg).tobytes())
        cu.launch(
            "qwen4_core", "derive_bf16_to_q8b128", (n_rows, 1, 1), (256, 1, 1),
            [ctypes.c_uint64(d_wg_bf), ctypes.c_uint64(d_wg_q8), ctypes.c_uint64(d_wg_sc), ctypes.c_uint32(n_rows), ctypes.c_uint32(k_dim)],
        )
        cu.launch(
            "qwen4_core", entry, (grid_x, 1, 1), (128, 1, 1),
            [ctypes.c_uint64(d_xg), ctypes.c_uint64(d_wg_q8), ctypes.c_uint64(d_wg_sc), ctypes.c_uint64(d_og), ctypes.c_uint32(1), ctypes.c_uint32(n_rows), ctypes.c_uint32(k_dim)],
        )
        cu.synchronize()
        wg_deq = (
            np.frombuffer(cu.copy_dtoh(d_wg_q8, wg.size), dtype=np.int8).reshape(n_rows, k_dim // 128, 128).astype(np.float64)
            * bf16_u16_to_f32(np.frombuffer(cu.copy_dtoh(d_wg_sc, n_rows * (k_dim // 128) * 2), dtype=np.uint16)).reshape(k_dim // 128, n_rows).T[:, :, None].astype(np.float64)
        ).reshape(n_rows, k_dim)
        if is_f32:
            ref_g = (xg.astype(np.float64) @ wg_deq.T).astype(np.float32).ravel()
            got_g = np.frombuffer(cu.copy_dtoh(d_og, n_rows * 4), dtype=np.float32)
        else:
            ref_g = round_bf16((xg.astype(np.float64) @ wg_deq.T).astype(np.float32)).ravel()
            got_g = bf16_u16_to_f32(np.frombuffer(cu.copy_dtoh(d_og, n_rows * 2), dtype=np.uint16))
        assert float(np.max(np.abs(got_g - ref_g))) < 2e-2, f"{entry} mismatch"

    x_sm = round_bf16(rng.normal(0.0, 0.35, size=(1, HIDDEN)).astype(np.float32))
    w_sm = round_bf16(rng.normal(0.0, 0.2, size=(2 * MOE_INTER, HIDDEN)).astype(np.float32))
    d_xsm = cu.alloc(HIDDEN * 2)
    d_wsm_bf = cu.alloc(w_sm.size * 2)
    d_wsm_q8 = cu.alloc(w_sm.size)
    d_wsm_sc = cu.alloc(2 * MOE_INTER * (HIDDEN // 128) * 2)
    d_osm = cu.alloc(MOE_INTER * 2)
    cu.copy_htod(d_xsm, f32_to_bf16_u16(x_sm).tobytes())
    cu.copy_htod(d_wsm_bf, f32_to_bf16_u16(w_sm).tobytes())
    cu.launch(
        "qwen4_core", "derive_bf16_to_q8b128", (2 * MOE_INTER, 1, 1), (256, 1, 1),
        [ctypes.c_uint64(d_wsm_bf), ctypes.c_uint64(d_wsm_q8), ctypes.c_uint64(d_wsm_sc), ctypes.c_uint32(2 * MOE_INTER), ctypes.c_uint32(HIDDEN)],
    )
    cu.launch(
        "qwen4_core", "gemm_bf16_q8b128_m1_silu_mul", (MOE_INTER, 1, 1), (256, 1, 1),
        [ctypes.c_uint64(d_xsm), ctypes.c_uint64(d_wsm_q8), ctypes.c_uint64(d_wsm_sc), ctypes.c_uint64(d_osm), ctypes.c_uint32(1), ctypes.c_uint32(MOE_INTER), ctypes.c_uint32(HIDDEN)],
    )
    cu.synchronize()
    wsm_deq = (
        np.frombuffer(cu.copy_dtoh(d_wsm_q8, w_sm.size), dtype=np.int8).reshape(2 * MOE_INTER, HIDDEN // 128, 128).astype(np.float64)
        * bf16_u16_to_f32(np.frombuffer(cu.copy_dtoh(d_wsm_sc, 2 * MOE_INTER * (HIDDEN // 128) * 2), dtype=np.uint16)).reshape(HIDDEN // 128, 2 * MOE_INTER).T[:, :, None].astype(np.float64)
    ).reshape(2 * MOE_INTER, HIDDEN)
    gu_ref = round_bf16((x_sm.astype(np.float64) @ wsm_deq.T).astype(np.float32))[0]
    sm_ref = round_bf16((silu(gu_ref[:MOE_INTER].astype(np.float64)) * gu_ref[MOE_INTER:].astype(np.float64)).astype(np.float32))
    sm_got = bf16_u16_to_f32(np.frombuffer(cu.copy_dtoh(d_osm, MOE_INTER * 2), dtype=np.uint16))
    assert float(np.max(np.abs(sm_got - sm_ref))) < 2e-2, "gemm_bf16_q8b128_m1_silu_mul mismatch"

    # 3. gdn_conv_recurrence_m1 (2 sequential steps vs exact FP64 GDN reference + self-resetting sync_buf)
    qkv_all = round_bf16(rng.normal(0.0, 0.35, size=(2, 12352)).astype(np.float32))
    cw_g = round_bf16(rng.normal(0.0, 0.2, size=(8192, 4)).astype(np.float32))
    al_g = round_bf16(rng.uniform(-1.0, 1.0, size=(32,)).astype(np.float32))
    dt_g = round_bf16(rng.uniform(-1.0, 1.0, size=(32,)).astype(np.float32))
    nw_g = round_bf16(rng.uniform(0.8, 1.1, size=(128,)).astype(np.float32))
    rec_stride = 2097152 + 49152 + 4096
    d_rec_g = cu.alloc(2 * rec_stride)
    d_qkv_g = cu.alloc(12352 * 2)
    d_cw_g = cu.alloc(cw_g.size * 2)
    d_al_g = cu.alloc(32 * 2)
    d_dt_g = cu.alloc(32 * 2)
    d_nw_g = cu.alloc(128 * 2)
    d_pos_g = cu.alloc(4)
    d_slot_g = cu.alloc(4)
    d_out_g = cu.alloc(4096 * 2)
    d_sync_g = cu.alloc(320 * 4)
    cu.copy_htod(d_cw_g, f32_to_bf16_u16(cw_g).tobytes())
    cu.copy_htod(d_al_g, f32_to_bf16_u16(al_g).tobytes())
    cu.copy_htod(d_dt_g, f32_to_bf16_u16(dt_g).tobytes())
    cu.copy_htod(d_nw_g, f32_to_bf16_u16(nw_g).tobytes())
    cu.copy_htod(d_slot_g, struct.pack("<i", 1))
    S_ref = np.zeros((32, 128, 128), dtype=np.float64)
    for step in range(2):
        cu.copy_htod(d_qkv_g, f32_to_bf16_u16(qkv_all[step]).tobytes())
        cu.copy_htod(d_pos_g, struct.pack("<i", step))
        launch_pack(
            cu, "qwen4_gdn", "gdn_conv_recurrence_m1", (32, 8, 1), (256, 1, 1),
            struct.pack(
                "<QQQQQQQQQQQQQII",
                d_qkv_g, d_cw_g, d_al_g, d_dt_g, d_nw_g, d_pos_g, d_slot_g, d_rec_g, d_out_g, d_sync_g,
                rec_stride, 2097152, 0, 0, 1,
            ),
        )
        cu.synchronize()
        acc_c = cw_g[:, 3] * qkv_all[step, :8192] + (cw_g[:, 2] * qkv_all[step - 1, :8192] if step >= 1 else 0.0)
        qc_s = round_bf16(silu(acc_c))
        q = np.repeat(qc_s[:2048].reshape(16, 128).astype(np.float64), 2, axis=0)
        k = np.repeat(qc_s[2048:4096].reshape(16, 128).astype(np.float64), 2, axis=0)
        v = qc_s[4096:].reshape(32, 128).astype(np.float64)
        q = q / np.sqrt(np.sum(q * q, axis=-1, keepdims=True) + 1e-6) / np.sqrt(128.0)
        k = k / np.sqrt(np.sum(k * k, axis=-1, keepdims=True) + 1e-6)
        a_s = qkv_all[step, 12288:12320].astype(np.float64)
        b_s = qkv_all[step, 12320:12352].astype(np.float64)
        beta = 1.0 / (1.0 + np.exp(-b_s))
        g = -np.exp(al_g.astype(np.float64)) * np.log1p(np.exp(a_s + dt_g.astype(np.float64)))
        S_ref = S_ref * np.exp(g)[:, None, None]
        delta = (v - np.einsum("hkv,hk->hv", S_ref, k)) * beta[:, None]
        S_ref = S_ref + k[:, :, None] * delta[:, None, :]
        o = round_bf16(np.einsum("hkv,hk->hv", S_ref, q).astype(np.float32)).astype(np.float64)
        inv_rms = 1.0 / np.sqrt(np.mean(o * o, axis=-1, keepdims=True) + 1e-6)
        normed = round_bf16((o * inv_rms).astype(np.float32)).astype(np.float64) * nw_g[None, :].astype(np.float64)
        z_s = qkv_all[step, 8192:12288].reshape(32, 128).astype(np.float64)
        out_r = (normed * (1.0 / (1.0 + np.exp(-z_s)))).astype(np.float32)
        out_got = bf16_u16_to_f32(np.frombuffer(cu.copy_dtoh(d_out_g, 4096 * 2), dtype=np.uint16)).reshape(32, 128)
        assert float(np.max(np.abs(out_got - out_r))) < 1.5e-2, f"gdn_conv_recurrence_m1 step={step} mismatch"
    assert int(np.max(np.frombuffer(cu.copy_dtoh(d_sync_g + 256 * 4, 48 * 4), dtype=np.uint32))) == 0

    # 4. moe_router_topk_plan_{m1,ak} + moe_gpu_nvfp4_gate_up_m1 (inline cold UVA + hot hit) + moe_gpu_nvfp4_down_combine_m1
    num_e = 16
    max_slots = 16
    host_w = bytearray(NUM_EXPERTS * EXPERT_W_BYTES)
    host_s = bytearray(NUM_EXPERTS * EXPERT_S_BYTES)
    scale2 = np.zeros((NUM_EXPERTS, 3), dtype=np.float32)
    refs_m1: dict[int, dict[str, np.ndarray]] = {}
    for e in range(num_e):
        wb, sb, s2, rf = make_synthetic_expert_blob(rng)
        host_w[e * EXPERT_W_BYTES : (e + 1) * EXPERT_W_BYTES] = wb
        host_s[e * EXPERT_S_BYTES : (e + 1) * EXPERT_S_BYTES] = sb
        scale2[e] = s2
        refs_m1[e] = rf
    x_m1 = round_bf16(rng.normal(0.0, 0.4, size=(1, HIDDEN)).astype(np.float32))
    rw_m1 = np.full((NUM_EXPERTS, HIDDEN), -0.5, dtype=np.float32)
    rw_m1[:num_e] = round_bf16(rng.normal(0.2, 0.3, size=(num_e, HIDDEN)).astype(np.float32))
    rw_m1 = round_bf16(rw_m1)
    sh_gw = round_bf16(rng.normal(0.0, 0.1, size=(HIDDEN,)).astype(np.float32))
    sh_out = round_bf16(rng.normal(0.0, 0.3, size=(HIDDEN,)).astype(np.float32))
    hs_m1_in = round_bf16(rng.normal(0.0, 0.4, size=(HC_COUNT, HIDDEN)).astype(np.float32))
    inj_m1 = rng.uniform(0.5, 1.5, size=(HC_COUNT,)).astype(np.float32)
    d_xm1 = cu.alloc(HIDDEN * 2)
    d_rwm1 = cu.alloc(rw_m1.size * 2)
    d_shgw = cu.alloc(HIDDEN * 2)
    d_shout = cu.alloc(HIDDEN * 2)
    d_shsc = cu.alloc(8 * 4)
    d_rlog = cu.alloc(8 * NUM_EXPERTS * 4)
    d_cap = cu.alloc(8)
    d_pol = cu.alloc(8)
    d_owner = cu.alloc(max_slots * 4)
    d_e2s = cu.alloc(NUM_EXPERTS * 4)
    d_ts = cu.alloc(max_slots * 8)
    d_clk = cu.alloc(16)
    d_gplan = cu.alloc(GPU_PLAN_BYTES)
    d_cplan = cu.alloc(CPU_PLAN_BYTES)
    d_iox = cu.alloc(8 * HIDDEN * 2)
    d_ioy = cu.alloc(8 * HIDDEN * 4)
    d_cdone = cu.alloc(8)
    d_cready = cu.alloc(8)
    d_dplan = cu.alloc(64)
    d_sync_m = cu.alloc(4)
    d_hw = cu.alloc(len(host_w), zero=False)
    d_hs_sc = cu.alloc(len(host_s), zero=False)
    d_cache = cu.alloc(max_slots * EXPERT_BYTES)
    d_s2 = cu.alloc(scale2.nbytes)
    d_ginter = cu.alloc(MAX_ASSIGN * MOE_INTER * 2)
    d_hsm1 = cu.alloc(HC_HIDDEN * 2)
    d_injm1 = cu.alloc(HC_COUNT * 4)
    cu.copy_htod(d_xm1, f32_to_bf16_u16(x_m1).tobytes())
    cu.copy_htod(d_rwm1, f32_to_bf16_u16(rw_m1).tobytes())
    cu.copy_htod(d_shgw, f32_to_bf16_u16(sh_gw).tobytes())
    cu.copy_htod(d_shout, f32_to_bf16_u16(sh_out).tobytes())
    cu.copy_htod(d_cap, struct.pack("<Q", max_slots * EXPERT_BYTES))
    cu.copy_htod(d_pol, struct.pack("<II", 65536, 0))
    cu.copy_htod(d_hw, bytes(host_w))
    cu.copy_htod(d_hs_sc, bytes(host_s))
    cu.copy_htod(d_s2, scale2.tobytes())
    cu.copy_htod(d_injm1, inj_m1.tobytes())
    cu.launch(
        "qwen4_moe", "moe_init_cache_tables", (1, 1, 1), (256, 1, 1),
        [ctypes.c_uint64(d_owner), ctypes.c_uint64(d_e2s), ctypes.c_uint64(d_ts), ctypes.c_uint64(d_clk), ctypes.c_uint32(max_slots), ctypes.c_uint32(1)],
    )
    # Run TWICE: pass 0 = 100% cold miss (tests inline uva_fetch_m1_tile!), pass 1 = 100% hot hit (tests fast path + bit-exact parity!)
    prev_out_bytes = None
    for pass_idx in range(2):
        cu.copy_htod(d_hsm1, f32_to_bf16_u16(hs_m1_in).tobytes())
        pack_rp = struct.pack(
            "<QQQQQQQQQQQQQQQIIIIIIQQQQ",
            d_xm1, d_rlog, 0, d_cap, d_pol, d_owner, d_e2s, d_ts, d_clk, d_gplan, d_cplan, d_iox, d_cdone, d_cready, d_dplan,
            0, 1, max_slots, 0, 65536, 0, d_rwm1, d_shgw, d_shsc, d_sync_m,
        )
        launch_pack(cu, "qwen4_moe", "moe_router_topk_plan_m1", (128, 1, 1), (256, 1, 1), pack_rp)
        launch_pack(
            cu, "qwen4_moe", "moe_gpu_nvfp4_gate_up_m1", (256, 1, 1), (256, 1, 1),
            struct.pack("<QQQQQQQIIQ", d_xm1, d_cache, d_s2, d_gplan, d_ginter, d_hw, d_hs_sc, 0, 0, 0),
        )
        launch_pack(
            cu, "qwen4_moe", "moe_gpu_nvfp4_down_combine_m1", (512, 1, 1), (128, 1, 1),
            struct.pack("<QQQQQQQQQQQII", d_ginter, d_cache, d_s2, d_gplan, d_shsc, d_shout, d_shgw, d_ioy, d_cplan, d_hsm1, d_injm1, 0, 0),
        )
        cu.synchronize()
        assert int(np.frombuffer(cu.copy_dtoh(d_sync_m, 4), dtype=np.uint32)[0]) == 0
        got_bytes = cu.copy_dtoh(d_hsm1, HC_HIDDEN * 2)
        if pass_idx == 0:
            prev_out_bytes = got_bytes
        else:
            assert got_bytes == prev_out_bytes, "moe_gpu_nvfp4_gate_up_m1 inline cold UVA vs hot cache drift!"
    # Compare against FP64 reference
    rlog = (x_m1.astype(np.float64) @ rw_m1.astype(np.float64).T)[0]
    probs = np.exp(rlog - np.max(rlog))
    probs /= np.sum(probs)
    top8 = np.argsort(-probs, kind="stable")[:TOP_K]
    tw8 = round_bf16((probs[top8] / np.sum(probs[top8])).astype(np.float32))
    routed_ref = np.zeros((HIDDEN,), dtype=np.float64)
    for eid, wv in zip(top8, tw8):
        g = x_m1[0].astype(np.float64) @ refs_m1[int(eid)]["gate"].astype(np.float64).T
        u = x_m1[0].astype(np.float64) @ refs_m1[int(eid)]["up"].astype(np.float64).T
        h = round_bf16((silu(g) * u).astype(np.float32)).astype(np.float64)
        routed_ref += (h @ refs_m1[int(eid)]["down"].astype(np.float64).T) * float(wv)
    sg_ref = float(sigmoid(np.array([np.dot(x_m1[0].astype(np.float64), sh_gw.astype(np.float64))]))[0])
    bout_ref = round_bf16((routed_ref + sg_ref * sh_out.astype(np.float64)).astype(np.float32))
    hs_m1_ref = round_bf16((hs_m1_in + inj_m1[:, None] * bout_ref[None, :]).astype(np.float32))
    hs_m1_got = bf16_u16_to_f32(np.frombuffer(prev_out_bytes, dtype=np.uint16)).reshape(HC_COUNT, HIDDEN)
    assert float(np.max(np.abs(hs_m1_got - hs_m1_ref))) < 3e-2, "fused M=1 MoE pipeline mismatch"

    # Also verify `moe_router_topk_plan_ak` clamps tokens=8 to active_k=3 cleanly
    d_ak = cu.alloc(4)
    cu.copy_htod(d_ak, struct.pack("<i", 3))
    d_xm8 = cu.alloc(8 * HIDDEN * 2)
    cu.copy_htod(d_xm8, f32_to_bf16_u16(np.repeat(x_m1, 8, axis=0)).tobytes())
    pack_ak = struct.pack(
        "<QQQQQQQQQQQQQQQIIIIIIQQQQ",
        d_xm8, d_rlog, 0, d_cap, d_pol, d_owner, d_e2s, d_ts, d_clk, d_gplan, d_cplan, d_iox, d_cdone, d_cready, d_dplan,
        0, 8, max_slots, 0, 65536, 0, d_rwm1, d_shgw, d_shsc, d_sync_m,
    )
    launch_pack(cu, "qwen4_moe", "moe_router_topk_plan_ak", (128, 1, 1), (256, 1, 1), pack_ak, extra_args=[ctypes.c_uint64(d_ak)])
    cu.synchronize()
    gplan_hdr = struct.unpack("<IIII", cu.copy_dtoh(d_gplan, 16))
    assert gplan_hdr[2] == 3, f"moe_router_topk_plan_ak failed to clamp tokens to active_k=3: got {gplan_hdr}"
    assert int(np.frombuffer(cu.copy_dtoh(d_sync_m, 4), dtype=np.uint32)[0]) == 0

    # 5. Wave 3D: moe_prewarm_cache_uva + moe_gpu_nvfp4_gate_up_mma + moe_gpu_nvfp4_down_combine_mma (M=1 & M=8 + CPU merge)
    # 5a. Prewarm `max_slots` experts from host_pinned into expert_cache and verify tables + bytes
    cu.launch(
        "qwen4_moe", "moe_init_cache_tables", (1, 1, 1), (256, 1, 1),
        [ctypes.c_uint64(d_owner), ctypes.c_uint64(d_e2s), ctypes.c_uint64(d_ts), ctypes.c_uint64(d_clk), ctypes.c_uint32(max_slots), ctypes.c_uint32(1)],
    )
    cu.launch(
        "qwen4_moe", "moe_prewarm_cache_uva", (128, 1, 1), (256, 1, 1),
        [
            ctypes.c_uint64(d_hw), ctypes.c_uint64(d_hs_sc), ctypes.c_uint64(d_cache), ctypes.c_uint64(d_cap),
            ctypes.c_uint64(d_owner), ctypes.c_uint64(d_e2s), ctypes.c_uint64(d_ts), ctypes.c_uint64(d_clk),
            ctypes.c_uint32(max_slots), ctypes.c_uint32(1),
        ],
    )
    cu.synchronize()
    owners_pw = np.frombuffer(cu.copy_dtoh(d_owner, max_slots * 4), dtype=np.int32)
    e2s_pw = np.frombuffer(cu.copy_dtoh(d_e2s, NUM_EXPERTS * 4), dtype=np.int32)
    assert np.array_equal(owners_pw, np.arange(max_slots, dtype=np.int32)), f"prewarm owners mismatch: {owners_pw}"
    assert np.array_equal(e2s_pw[:max_slots], np.arange(max_slots, dtype=np.int32)), "prewarm e2s[:max_slots] mismatch"
    assert np.all(e2s_pw[max_slots:] == -1), "prewarm e2s[max_slots:] should stay -1"

    # 5b. M=1 cold inline UVA == hot cache parity for `moe_gpu_nvfp4_gate_up_mma` + `moe_gpu_nvfp4_down_combine_mma`
    cu.launch(
        "qwen4_moe", "moe_init_cache_tables", (1, 1, 1), (256, 1, 1),
        [ctypes.c_uint64(d_owner), ctypes.c_uint64(d_e2s), ctypes.c_uint64(d_ts), ctypes.c_uint64(d_clk), ctypes.c_uint32(max_slots), ctypes.c_uint32(1)],
    )
    mma_m1_prev = None
    for pass_idx in range(2):
        cu.copy_htod(d_hsm1, f32_to_bf16_u16(hs_m1_in).tobytes())
        launch_pack(cu, "qwen4_moe", "moe_router_topk_plan_m1", (128, 1, 1), (256, 1, 1), pack_rp)
        launch_pack(
            cu, "qwen4_moe", "moe_gpu_nvfp4_gate_up_mma", (64, 8, 1), (128, 1, 1),
            struct.pack("<QQQQQQQIIQ", d_xm1, d_cache, d_s2, d_gplan, d_ginter, d_hw, d_hs_sc, 0, 0, 0),
        )
        launch_pack(
            cu, "qwen4_moe", "moe_gpu_nvfp4_down_combine_mma", (128, 1, 1), (512, 1, 1),
            struct.pack("<QQQQQQQQQQQII", d_ginter, d_cache, d_s2, d_gplan, d_shsc, d_shout, d_shgw, d_ioy, d_cplan, d_hsm1, d_injm1, 0, 0),
        )
        cu.synchronize()
        got_m1 = cu.copy_dtoh(d_hsm1, HC_HIDDEN * 2)
        if pass_idx == 0:
            mma_m1_prev = got_m1
        else:
            assert got_m1 == mma_m1_prev, "moe_gpu_nvfp4_gate_up_mma M=1 cold inline UVA vs hot cache drift!"
    hs_mma_m1 = bf16_u16_to_f32(np.frombuffer(mma_m1_prev, dtype=np.uint16)).reshape(HC_COUNT, HIDDEN)
    assert float(np.max(np.abs(hs_mma_m1 - hs_m1_ref))) < 3e-2, f"MMA M=1 max err: {np.max(np.abs(hs_mma_m1 - hs_m1_ref))}"

    # 5c. M=8 diverse tokens: cold inline UVA == hot cache == FP64 reference (plus partial CPU offload merge!)
    m8_tok = 8
    x_m8 = round_bf16(rng.normal(0.0, 0.4, size=(m8_tok, HIDDEN)).astype(np.float32))
    rw_m8 = np.zeros((NUM_EXPERTS, HIDDEN), dtype=np.float32)
    rw_m8[:num_e] = round_bf16(rng.normal(0.0, 0.3, size=(num_e, HIDDEN)).astype(np.float32))
    rw_m8[:num_e, 0] = 4.0
    rw_m8[num_e:, 0] = -4.0
    x_m8[:, 0] = 2.0
    rw_m8 = round_bf16(rw_m8)
    cu.copy_htod(d_rwm1, f32_to_bf16_u16(rw_m8).tobytes())
    sh_out_m8 = round_bf16(rng.normal(0.0, 0.3, size=(m8_tok, HIDDEN)).astype(np.float32))
    hs_m8_in = round_bf16(rng.normal(0.0, 0.4, size=(m8_tok, HC_COUNT, HIDDEN)).astype(np.float32))
    inj_m8 = rng.uniform(0.5, 1.5, size=(m8_tok, HC_COUNT)).astype(np.float32)
    d_shout8 = cu.alloc(sh_out_m8.size * 2)
    d_hsm8 = cu.alloc(hs_m8_in.size * 2)
    d_injm8 = cu.alloc(inj_m8.nbytes)
    cu.copy_htod(d_xm8, f32_to_bf16_u16(x_m8).tobytes())
    cu.copy_htod(d_shout8, f32_to_bf16_u16(sh_out_m8).tobytes())
    cu.copy_htod(d_injm8, inj_m8.tobytes())
    cu.launch(
        "qwen4_moe", "moe_init_cache_tables", (1, 1, 1), (256, 1, 1),
        [ctypes.c_uint64(d_owner), ctypes.c_uint64(d_e2s), ctypes.c_uint64(d_ts), ctypes.c_uint64(d_clk), ctypes.c_uint32(max_slots), ctypes.c_uint32(1)],
    )
    pack_rp8 = struct.pack(
        "<QQQQQQQQQQQQQQQIIIIIIQQQQ",
        d_xm8, d_rlog, 0, d_cap, d_pol, d_owner, d_e2s, d_ts, d_clk, d_gplan, d_cplan, d_iox, d_cdone, d_cready, d_dplan,
        0, m8_tok, max_slots, 0, 65536, 0, d_rwm1, d_shgw, d_shsc, d_sync_m,
    )
    mma_m8_prev = None
    for pass_idx in range(2):
        cu.copy_htod(d_hsm8, f32_to_bf16_u16(hs_m8_in).tobytes())
        launch_pack(cu, "qwen4_moe", "moe_router_topk_plan_m1", (128, 1, 1), (256, 1, 1), pack_rp8)
        launch_pack(
            cu, "qwen4_moe", "moe_gpu_nvfp4_gate_up_mma", (64, 64, 1), (128, 1, 1),
            struct.pack("<QQQQQQQIIQ", d_xm8, d_cache, d_s2, d_gplan, d_ginter, d_hw, d_hs_sc, 0, 0, 0),
        )
        launch_pack(
            cu, "qwen4_moe", "moe_gpu_nvfp4_down_combine_mma", (128, 1, 1), (512, 1, 1),
            struct.pack("<QQQQQQQQQQQII", d_ginter, d_cache, d_s2, d_gplan, d_shsc, d_shout8, d_shgw, d_ioy, d_cplan, d_hsm8, d_injm8, 0, 0),
        )
        cu.synchronize()
        got_m8 = cu.copy_dtoh(d_hsm8, hs_m8_in.size * 2)
        if pass_idx == 0:
            mma_m8_prev = got_m8
        else:
            assert got_m8 == mma_m8_prev, "moe_gpu_nvfp4_gate_up_mma M=8 cold inline UVA vs hot cache drift!"
    hs_m8_ref = np.zeros_like(hs_m8_in)
    for ti in range(m8_tok):
        rlog_t = x_m8[ti].astype(np.float64) @ rw_m8.astype(np.float64).T
        pr_t = np.exp(rlog_t - np.max(rlog_t))
        pr_t /= np.sum(pr_t)
        top8_t = np.argsort(-pr_t, kind="stable")[:TOP_K]
        tw8_t = round_bf16((pr_t[top8_t] / np.sum(pr_t[top8_t])).astype(np.float32))
        rt_ref = np.zeros((HIDDEN,), dtype=np.float64)
        for eid, wv in zip(top8_t, tw8_t):
            g = x_m8[ti].astype(np.float64) @ refs_m1[int(eid)]["gate"].astype(np.float64).T
            u = x_m8[ti].astype(np.float64) @ refs_m1[int(eid)]["up"].astype(np.float64).T
            h = round_bf16((silu(g) * u).astype(np.float32)).astype(np.float64)
            rt_ref += (h @ refs_m1[int(eid)]["down"].astype(np.float64).T) * float(wv)
        sg_t = float(sigmoid(np.array([np.dot(x_m8[ti].astype(np.float64), sh_gw.astype(np.float64))]))[0])
        bo_t = round_bf16((rt_ref + sg_t * sh_out_m8[ti].astype(np.float64)).astype(np.float32))
        hs_m8_ref[ti] = round_bf16((hs_m8_in[ti] + inj_m8[ti][:, None] * bo_t[None, :]).astype(np.float32))
    hs_mma_m8 = bf16_u16_to_f32(np.frombuffer(mma_m8_prev, dtype=np.uint16)).reshape(m8_tok, HC_COUNT, HIDDEN)
    assert float(np.max(np.abs(hs_mma_m8 - hs_m8_ref))) < 3e-2, f"MMA M=8 max err: {np.max(np.abs(hs_mma_m8 - hs_m8_ref))}"

    # 5d. Verify M=8 partial CPU offload merge (`s_has_cpu != 0`, `mb_io_y` added cleanly when frac=0 & cache empty)
    cu.copy_htod(d_pol, struct.pack("<II", 0, 0))
    cu.launch(
        "qwen4_moe", "moe_init_cache_tables", (1, 1, 1), (256, 1, 1),
        [ctypes.c_uint64(d_owner), ctypes.c_uint64(d_e2s), ctypes.c_uint64(d_ts), ctypes.c_uint64(d_clk), ctypes.c_uint32(max_slots), ctypes.c_uint32(1)],
    )
    cpu_delta = rng.normal(0.0, 0.25, size=(m8_tok, HIDDEN)).astype(np.float32)
    cu.copy_htod(d_ioy, cpu_delta.tobytes())
    cu.copy_htod(d_hsm8, f32_to_bf16_u16(hs_m8_in).tobytes())
    launch_pack(cu, "qwen4_moe", "moe_router_topk_plan_m1", (128, 1, 1), (256, 1, 1), pack_rp8)
    launch_pack(
        cu, "qwen4_moe", "moe_gpu_nvfp4_down_combine_mma", (128, 1, 1), (512, 1, 1),
        struct.pack("<QQQQQQQQQQQII", d_ginter, d_cache, d_s2, d_gplan, d_shsc, d_shout8, d_shgw, d_ioy, d_cplan, d_hsm8, d_injm8, 0, 0),
    )
    cu.synchronize()
    hs_cpu_got = bf16_u16_to_f32(np.frombuffer(cu.copy_dtoh(d_hsm8, hs_m8_in.size * 2), dtype=np.uint16)).reshape(m8_tok, HC_COUNT, HIDDEN)
    hs_cpu_ref = np.zeros_like(hs_m8_in)
    for ti in range(m8_tok):
        sg_t = float(sigmoid(np.array([np.dot(x_m8[ti].astype(np.float64), sh_gw.astype(np.float64))]))[0])
        bo_t = round_bf16((cpu_delta[ti].astype(np.float64) + sg_t * sh_out_m8[ti].astype(np.float64)).astype(np.float32))
        hs_cpu_ref[ti] = round_bf16((hs_m8_in[ti] + inj_m8[ti][:, None] * bo_t[None, :]).astype(np.float32))
    assert float(np.max(np.abs(hs_cpu_got - hs_cpu_ref))) < 2e-2, f"MMA M=8 CPU-merge max err: {np.max(np.abs(hs_cpu_got - hs_cpu_ref))}"
    print("L0 GPU M=1/M=8 fused ops (hc_norm_down/up/out_proj, q8_m1, gdn_m1, moe_prewarm, moe_router_plan_{m1,ak}, gate_up_{m1,mma} UVA==hot, down_combine_{m1,mma} + CPU merge): PASS")


def test_all_gpu_cubins(kernels_dir: Path | None = None, gpu: int = 0) -> None:
    kdir = discover_kernels_dir(kernels_dir)
    rng = np.random.default_rng(1234)
    with CudaDriver(gpu=gpu) as cu:
        for mod in ("qwen4_core", "qwen4_gdn", "qwen4_qsa", "qwen4_moe"):
            cu.load_cubin(mod, kdir / f"{mod}.cubin")
        test_gpu_core_ops(cu, rng)
        test_gpu_gdn_ops(cu, rng)
        test_gpu_qsa_ops(cu, rng)
        test_gpu_moe_and_cpu_parity(cu, kdir, rng)
        test_gpu_fused_gemm_and_moe_ops(cu, kdir, rng)
        test_gpu_moe_prefill_bm32(cu, rng)
        test_gpu_fp8_derive_and_gemm_ops(cu, rng)
        test_gpu_q8b128_derive_and_gemm_ops(cu, rng)
        test_gpu_bf16_prefill_mma(cu, rng)
        test_gpu_m1_fused_ops(cu, rng)


def main() -> None:
    ap = argparse.ArgumentParser(description="Run L0 CPU + GPU operator unit tests for Qwen4-35B-A3B-NVFP4.")
    ap.add_argument("--kernels", type=Path, default=None, help="Compiled kernels directory")
    ap.add_argument("--gpu", type=int, default=0, help="CUDA device index")
    ap.add_argument("--cpu-only", action="store_true", help="Run only pure-CPU C-ABI unit tests (zero GPU lock)")
    ap.add_argument("--sanitize", action="store_true", help="Run GPU tests under compute-sanitizer --tool memcheck")
    args = ap.parse_args()

    test_qwen4_cpu_moe(args.kernels)
    if not args.cpu_only:
        if args.sanitize:
            cmd = [sys.executable, str(Path(__file__).resolve()), "--gpu", str(args.gpu)]
            if args.kernels is not None:
                cmd.extend(["--kernels", str(args.kernels)])
            run_compute_sanitizer(cmd, tool="memcheck", cwd=ROOT)
            print("L0 GPU compute-sanitizer memcheck: PASS (0 errors)")
        else:
            test_all_gpu_cubins(args.kernels, gpu=args.gpu)


if __name__ == "__main__":
    main()
