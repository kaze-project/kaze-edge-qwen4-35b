#!/usr/bin/env python3
"""L0 operator unit tests for Stage 2 DFlash2 speculative decoding kernels (`qwen4_dflash2.cu`).

Verifies every custom DFlash2 CUDA kernel against pure FP32/FP64 NumPy math (zero PyTorch),
including:
  - DFlash2 block embedding, target tap capture, standard `w` RMSNorm / fused add+RMSNorm
  - Exact BF16 two-tap grouped dynamic conv (`side=0` prepare, `side=1` finish, `t % 8` mask)
  - Block QK-norm + full 128-dim NeoX RoPE + causal sliding-window 2048 GQA with ring wrap (>2064)
  - Top-16 deterministic logits extraction + rank-256 bilinear CandidateSelector 7-step walk
  - Greedy prefix verification (`nacc = 1..8`)
  - Exact rollback/commit bit-for-bit state parity across EVERY `nacc = 1..8` vs sequential decode
    for PLE (n-gram + dilated conv), GDN (conv1d + FP32 SSM), QSA indexer, and DFlash2 KV ring
  - Null-slot (`slot = 0`) immutability across every stateful commit/store kernel
  - `--sanitize` (`compute-sanitizer --tool memcheck`)
"""

from __future__ import annotations

import argparse
import ctypes
from pathlib import Path
import struct
import sys

import numpy as np

UNIT_DIR = Path(__file__).resolve().parent
ROOT = UNIT_DIR.parents[1]
if str(UNIT_DIR) not in sys.path:
    sys.path.insert(0, str(UNIT_DIR))

from harness import CudaDriver, run_compute_sanitizer
from test_qwen4_ops import (
    HC_HIDDEN,
    HIDDEN,
    bf16_u16_to_f32,
    discover_kernels_dir,
    f32_to_bf16_u16,
    launch_pack,
    round_bf16,
)

BLOCK = 8
PRED_ROWS = 7
D_Q_HEADS = 16
D_KV_HEADS = 2
D_HEAD_DIM = 128
D_ROPE_HALF = 64
D_RING_SLOTS = 2064
D_WINDOW = 2048
D_CONV_GROUPS = 128
D_TOP_K = 16
D_SEL_RANK = 256
VOCAB = 248320
MASK_TOKEN = 248077
EOS_TOKEN = 248044


def rmsnorm_std_np(x: np.ndarray, w: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    xf = x.astype(np.float64)
    inv = 1.0 / np.sqrt(np.mean(xf * xf, axis=-1, keepdims=True) + eps)
    return round_bf16((xf * inv * w.astype(np.float64)).astype(np.float32))


def apply_rope_full_np(x: np.ndarray, pos: np.ndarray, cos: np.ndarray, sin: np.ndarray) -> np.ndarray:
    # x: [..., 128], pos: [...]
    c = cos[pos]  # [..., 64]
    s = sin[pos]
    x1 = x[..., :64]
    x2 = x[..., 64:]
    out = np.concatenate([x1 * c - x2 * s, x2 * c + x1 * s], axis=-1)
    return round_bf16(out.astype(np.float32))


def test_dflash_core_and_conv(cu: CudaDriver, rng: np.random.Generator) -> None:
    # 1. dflash_embed_block + dflash_capture_tap + dflash_slice_pred_rows
    embed_w = round_bf16(rng.normal(0.0, 0.2, size=(VOCAB, HIDDEN)).astype(np.float32))
    in_toks = np.array([12345, 0, 0, 0, 0, 0, 0, 0], dtype=np.int64)
    d_emb = cu.alloc(embed_w.size * 2, zero=False)
    cu.copy_htod(d_emb, f32_to_bf16_u16(embed_w).tobytes())
    d_toks = cu.alloc(8 * 8)
    cu.copy_htod(d_toks, in_toks.tobytes())
    d_dh = cu.alloc(BLOCK * HIDDEN * 2)
    cu.launch(
        "qwen4_dflash2",
        "dflash_embed_block",
        (64, 1, 1),
        (256, 1, 1),
        [ctypes.c_uint64(d_toks), ctypes.c_uint64(d_emb), ctypes.c_uint64(d_dh), ctypes.c_uint32(MASK_TOKEN)],
    )
    cu.synchronize()
    got_dh = bf16_u16_to_f32(np.frombuffer(cu.copy_dtoh(d_dh, BLOCK * HIDDEN * 2), dtype=np.uint16).reshape(BLOCK, HIDDEN))
    assert np.array_equal(got_dh[0], embed_w[12345])
    for r in range(1, BLOCK):
        assert np.array_equal(got_dh[r], embed_w[MASK_TOKEN])

    # Capture 5 taps
    d_taps = cu.alloc(BLOCK * 5 * HIDDEN * 2)
    taps_ref = []
    for ti in range(5):
        xm = round_bf16(rng.normal(0.0, 0.5, size=(BLOCK, HIDDEN)).astype(np.float32))
        taps_ref.append(xm)
        d_xm = cu.alloc(xm.size * 2)
        cu.copy_htod(d_xm, f32_to_bf16_u16(xm).tobytes())
        cu.launch(
            "qwen4_dflash2",
            "dflash_capture_tap",
            ((BLOCK * HIDDEN + 255) // 256, 1, 1),
            (256, 1, 1),
            [ctypes.c_uint64(d_xm), ctypes.c_uint64(d_taps), ctypes.c_uint32(ti), ctypes.c_uint32(BLOCK)],
        )
    cu.synchronize()
    got_taps = bf16_u16_to_f32(
        np.frombuffer(cu.copy_dtoh(d_taps, BLOCK * 5 * HIDDEN * 2), dtype=np.uint16).reshape(BLOCK, 5 * HIDDEN)
    )
    assert np.array_equal(got_taps, np.concatenate(taps_ref, axis=-1))

    # dflash_slice_pred_rows
    d_pred = cu.alloc(PRED_ROWS * HIDDEN * 2)
    cu.launch("qwen4_dflash2", "dflash_slice_pred_rows", (56, 1, 1), (256, 1, 1), [ctypes.c_uint64(d_dh), ctypes.c_uint64(d_pred)])
    cu.synchronize()
    got_pred = bf16_u16_to_f32(np.frombuffer(cu.copy_dtoh(d_pred, PRED_ROWS * HIDDEN * 2), dtype=np.uint16).reshape(PRED_ROWS, HIDDEN))
    assert np.array_equal(got_pred, got_dh[1:])

    # 2. dflash_rmsnorm & dflash_add_rmsnorm (standard `w`)
    x = round_bf16(rng.normal(0.0, 0.8, size=(BLOCK, HIDDEN)).astype(np.float32))
    res = round_bf16(rng.normal(0.0, 0.6, size=(BLOCK, HIDDEN)).astype(np.float32))
    w = round_bf16(rng.normal(1.0, 0.2, size=(HIDDEN,)).astype(np.float32))
    d_x, d_res, d_w, d_out = cu.alloc(x.size * 2), cu.alloc(res.size * 2), cu.alloc(w.size * 2), cu.alloc(x.size * 2)
    cu.copy_htod(d_x, f32_to_bf16_u16(x).tobytes())
    cu.copy_htod(d_res, f32_to_bf16_u16(res).tobytes())
    cu.copy_htod(d_w, f32_to_bf16_u16(w).tobytes())
    cu.launch(
        "qwen4_dflash2",
        "dflash_rmsnorm",
        (BLOCK, 1, 1),
        (256, 1, 1),
        [ctypes.c_uint64(d_x), ctypes.c_uint64(d_w), ctypes.c_uint64(d_out), ctypes.c_uint32(BLOCK)],
    )
    cu.synchronize()
    got_n = bf16_u16_to_f32(np.frombuffer(cu.copy_dtoh(d_out, x.size * 2), dtype=np.uint16).reshape(BLOCK, HIDDEN))
    assert float(np.max(np.abs(got_n - rmsnorm_std_np(x, w)))) < 2e-2

    cu.launch(
        "qwen4_dflash2",
        "dflash_add_rmsnorm",
        (BLOCK, 1, 1),
        (256, 1, 1),
        [ctypes.c_uint64(d_x), ctypes.c_uint64(d_res), ctypes.c_uint64(d_w), ctypes.c_uint64(d_out), ctypes.c_uint32(BLOCK)],
    )
    cu.synchronize()
    got_res = bf16_u16_to_f32(np.frombuffer(cu.copy_dtoh(d_res, res.size * 2), dtype=np.uint16).reshape(BLOCK, HIDDEN))
    got_an = bf16_u16_to_f32(np.frombuffer(cu.copy_dtoh(d_out, x.size * 2), dtype=np.uint16).reshape(BLOCK, HIDDEN))
    ref_res = round_bf16(res + x)
    assert np.array_equal(got_res, ref_res)
    assert float(np.max(np.abs(got_an - rmsnorm_std_np(ref_res, w)))) < 2e-2

    # 3. dflash_grouped_conv (both side=0 and side=1, exact BF16 chain!)
    delta = round_bf16(rng.normal(0.0, 0.3, size=(BLOCK, 2, 2, D_CONV_GROUPS)).astype(np.float32))
    base = round_bf16(rng.normal(0.0, 0.3, size=(2, 2, HIDDEN)).astype(np.float32))
    base[:, 0, :] = round_bf16(1.0 + rng.normal(0.0, 0.1, size=(2, HIDDEN)).astype(np.float32))
    d_dl = cu.alloc(delta.size * 2)
    d_bk = cu.alloc(base.size * 2)
    cu.copy_htod(d_dl, f32_to_bf16_u16(delta).tobytes())
    cu.copy_htod(d_bk, f32_to_bf16_u16(base).tobytes())
    for side in (0, 1):
        xc = x.copy()
        cu.copy_htod(d_x, f32_to_bf16_u16(xc).tobytes())
        cu.launch(
            "qwen4_dflash2",
            "dflash_grouped_conv",
            (8, 1, 1),
            (256, 1, 1),
            [ctypes.c_uint64(d_x), ctypes.c_uint64(d_dl), ctypes.c_uint64(d_bk), ctypes.c_uint32(BLOCK), ctypes.c_uint32(side)],
        )
        cu.synchronize()
        got_c = bf16_u16_to_f32(np.frombuffer(cu.copy_dtoh(d_x, xc.size * 2), dtype=np.uint16).reshape(BLOCK, HIDDEN))
        ref_c = np.zeros_like(xc)
        g_idx = np.arange(HIDDEN) // 16
        for t in range(BLOCK):
            c0 = round_bf16(base[side, 0] + delta[t, side, 0, g_idx])
            c1 = round_bf16(base[side, 1] + delta[t, side, 1, g_idx])
            t0 = round_bf16(c0 * xc[t])
            t1 = np.zeros(HIDDEN, dtype=np.float32) if (t & 7) == 0 else round_bf16(c1 * xc[t - 1])
            ref_c[t] = round_bf16(t0 + t1)
        assert np.array_equal(got_c, ref_c), f"dflash_grouped_conv side={side} not bit-exact!"

    print("L0 GPU dflash2 core + rmsnorm + grouped_conv (side 0/1 bit-exact): PASS")


def test_dflash_sliding_attn_and_ring_wrap(cu: CudaDriver, rng: np.random.Generator) -> None:
    # Test sliding window GQA across ring wrap-around: ctx length = 2100 (> 2064 ring & > 2048 window!)
    max_ctx = 2200
    d_cos, d_sin = cu.alloc(max_ctx * D_ROPE_HALF * 4), cu.alloc(max_ctx * D_ROPE_HALF * 4)
    cu.launch(
        "qwen4_core",
        "init_rope_table",
        ((max_ctx * D_ROPE_HALF + 255) // 256, 1, 1),
        (256, 1, 1),
        [ctypes.c_uint64(d_cos), ctypes.c_uint64(d_sin), ctypes.c_uint32(max_ctx), ctypes.c_uint32(D_HEAD_DIM), ctypes.c_float(1e7)],
    )
    cu.synchronize()
    cos = np.frombuffer(cu.copy_dtoh(d_cos, max_ctx * D_ROPE_HALF * 4), dtype=np.float32).reshape(max_ctx, D_ROPE_HALF)
    sin = np.frombuffer(cu.copy_dtoh(d_sin, max_ctx * D_ROPE_HALF * 4), dtype=np.float32).reshape(max_ctx, D_ROPE_HALF)

    ctx_len = 2100
    base_pos = ctx_len
    ctx_k = round_bf16(rng.normal(0.0, 0.5, size=(ctx_len, D_KV_HEADS, D_HEAD_DIM)).astype(np.float32))
    ctx_v = round_bf16(rng.normal(0.0, 0.5, size=(ctx_len, D_KV_HEADS, D_HEAD_DIM)).astype(np.float32))
    blk_q = round_bf16(rng.normal(0.0, 0.5, size=(BLOCK, D_Q_HEADS, D_HEAD_DIM)).astype(np.float32))
    blk_k = round_bf16(rng.normal(0.0, 0.5, size=(BLOCK, D_KV_HEADS, D_HEAD_DIM)).astype(np.float32))
    blk_v = round_bf16(rng.normal(0.0, 0.5, size=(BLOCK, D_KV_HEADS, D_HEAD_DIM)).astype(np.float32))
    qn_w = round_bf16(rng.normal(1.0, 0.1, size=(D_HEAD_DIM,)).astype(np.float32))
    kn_w = round_bf16(rng.normal(1.0, 0.1, size=(D_HEAD_DIM,)).astype(np.float32))

    # Ring size for 5 layers = 5 * 2 * 2064 * 2 * 128 * 2 = 10,567,680 B
    rec_stride = 5 * 2 * D_RING_SLOTS * D_KV_HEADS * D_HEAD_DIM * 2
    d_rec = cu.alloc(2 * rec_stride)
    d_qnw, d_knw = cu.alloc(D_HEAD_DIM * 2), cu.alloc(D_HEAD_DIM * 2)
    cu.copy_htod(d_qnw, f32_to_bf16_u16(qn_w).tobytes())
    cu.copy_htod(d_knw, f32_to_bf16_u16(kn_w).tobytes())
    d_slot = cu.alloc(4)
    cu.copy_htod(d_slot, struct.pack("<i", 1))

    # Populate ctx KV into layer 3 in chunks of 256 (wrapping past 2064!)
    layer_id = 3
    d_ck = cu.alloc(256 * D_KV_HEADS * D_HEAD_DIM * 2)
    d_cv = cu.alloc(256 * D_KV_HEADS * D_HEAD_DIM * 2)
    d_cp = cu.alloc(256 * 4)
    for start in range(0, ctx_len, 256):
        end = min(start + 256, ctx_len)
        cnt = end - start
        cu.copy_htod(d_ck, f32_to_bf16_u16(ctx_k[start:end]).tobytes())
        cu.copy_htod(d_cv, f32_to_bf16_u16(ctx_v[start:end]).tobytes())
        cu.copy_htod(d_cp, np.arange(start, end, dtype=np.int32).tobytes())
        launch_pack(
            cu,
            "qwen4_dflash2",
            "dflash_ctx_kv_store",
            (cnt, D_KV_HEADS, 1),
            (D_HEAD_DIM, 1, 1),
            struct.pack("<QQQQQQQQQIIII", d_ck, d_cv, d_knw, d_cp, d_slot, 0, d_rec, rec_stride, 0, layer_id, cnt, max_ctx, 0),
        )

    # Also test null-slot immutability on slot=0!
    d_slot0 = cu.alloc(4)
    cu.copy_htod(d_slot0, struct.pack("<i", 0))
    launch_pack(
        cu,
        "qwen4_dflash2",
        "dflash_ctx_kv_store",
        (8, D_KV_HEADS, 1),
        (D_HEAD_DIM, 1, 1),
        struct.pack("<QQQQQQQQQIIII", d_ck, d_cv, d_knw, d_cp, d_slot0, 0, d_rec, rec_stride, 0, layer_id, 8, max_ctx, 0),
    )
    cu.synchronize()
    assert not np.any(np.frombuffer(cu.copy_dtoh(d_rec, rec_stride), dtype=np.uint8)), "slot=0 mutated by dflash_ctx_kv_store!"

    # Run block QK-norm + RoPE + sliding window GQA
    b_pos = np.arange(base_pos, base_pos + BLOCK, dtype=np.int32)
    d_bp = cu.alloc(BLOCK * 4)
    cu.copy_htod(d_bp, b_pos.tobytes())
    d_bq, d_bk, d_bv = cu.alloc(blk_q.size * 2), cu.alloc(blk_k.size * 2), cu.alloc(blk_v.size * 2)
    d_bqo, d_bko, d_ao = cu.alloc(blk_q.size * 2), cu.alloc(blk_k.size * 2), cu.alloc(blk_q.size * 2)
    cu.copy_htod(d_bq, f32_to_bf16_u16(blk_q).tobytes())
    cu.copy_htod(d_bk, f32_to_bf16_u16(blk_k).tobytes())
    cu.copy_htod(d_bv, f32_to_bf16_u16(blk_v).tobytes())
    launch_pack(
        cu,
        "qwen4_dflash2",
        "dflash_block_qk_norm_rope",
        (BLOCK, D_Q_HEADS + D_KV_HEADS, 1),
        (D_HEAD_DIM, 1, 1),
        struct.pack("<QQQQQQQIIII", d_bq, d_bk, d_qnw, d_knw, d_bp, d_bqo, d_bko, BLOCK, max_ctx, 0, 0),
    )
    launch_pack(
        cu,
        "qwen4_dflash2",
        "dflash_sliding_gqa_attn",
        (BLOCK, D_Q_HEADS, 1),
        (256, 1, 1),
        struct.pack("<QQQQQQQQQIIII", d_bqo, d_bko, d_bv, d_bp, d_slot, d_rec, d_ao, rec_stride, 0, layer_id, BLOCK, 0, 0),
    )
    cu.synchronize()
    got_ao = bf16_u16_to_f32(np.frombuffer(cu.copy_dtoh(d_ao, blk_q.size * 2), dtype=np.uint16).reshape(BLOCK, D_Q_HEADS, D_HEAD_DIM))

    # Verify fused `df_qkv` (stride=2560) and `df_ctx_kv` (stride=512) match bit-exactly!
    blk_qkv = np.concatenate([blk_q.reshape(BLOCK, 2048), blk_k.reshape(BLOCK, 256), blk_v.reshape(BLOCK, 256)], axis=-1)
    d_bqkv = cu.alloc(blk_qkv.size * 2)
    cu.copy_htod(d_bqkv, f32_to_bf16_u16(blk_qkv).tobytes())
    d_ao2 = cu.alloc(blk_q.size * 2)
    launch_pack(
        cu,
        "qwen4_dflash2",
        "dflash_block_qk_norm_rope",
        (BLOCK, D_Q_HEADS + D_KV_HEADS, 1),
        (D_HEAD_DIM, 1, 1),
        struct.pack(
            "<QQQQQQQIIII",
            d_bqkv, d_bqkv + 2048 * 2, d_qnw, d_knw, d_bp, d_bqo, d_bko, BLOCK, max_ctx, 2560, 2560,
        ),
    )
    launch_pack(
        cu,
        "qwen4_dflash2",
        "dflash_sliding_gqa_attn",
        (BLOCK, D_Q_HEADS, 1),
        (256, 1, 1),
        struct.pack(
            "<QQQQQQQQQIIII",
            d_bqo, d_bko, d_bqkv + 2304 * 2, d_bp, d_slot, d_rec, d_ao2, rec_stride, 0, layer_id, BLOCK, 2560, 0,
        ),
    )
    cu.synchronize()
    assert cu.copy_dtoh(d_ao2, blk_q.size * 2) == cu.copy_dtoh(d_ao, blk_q.size * 2), "dflash strided qkv mismatch!"

    # Pure-NumPy sliding window 2048 causal GQA reference
    ctx_kn = apply_rope_full_np(rmsnorm_std_np(ctx_k, kn_w), np.arange(ctx_len)[:, None], cos, sin)
    blk_qn = apply_rope_full_np(rmsnorm_std_np(blk_q, qn_w), b_pos[:, None], cos, sin)
    blk_kn = apply_rope_full_np(rmsnorm_std_np(blk_k, kn_w), b_pos[:, None], cos, sin)
    all_k = np.concatenate([ctx_kn, blk_kn], axis=0).astype(np.float64)
    all_v = np.concatenate([ctx_v, blk_v], axis=0).astype(np.float64)
    ref_ao = np.zeros_like(got_ao)
    scale = 1.0 / np.sqrt(D_HEAD_DIM)
    for t in range(BLOCK):
        qp = int(b_pos[t])
        ws = max(0, qp - (D_WINDOW - 1))
        for h in range(D_Q_HEADS):
            kh = h // 8
            sc = (all_k[ws : qp + 1, kh] @ blk_qn[t, h].astype(np.float64)) * scale
            p = np.exp(sc - np.max(sc))
            p /= np.sum(p)
            ref_ao[t, h] = (p @ all_v[ws : qp + 1, kh]).astype(np.float32)

    err = float(np.max(np.abs(got_ao - ref_ao)))
    assert err < 2e-2, f"dflash_sliding_gqa_attn mismatch: {err}"
    print(f"L0 GPU dflash2 sliding-window 2048 GQA + ring wrap (pos=2100) + slot=0: PASS (max_err={err:.2e})")


def test_dflash_topk16_selector_and_verify(cu: CudaDriver, rng: np.random.Generator) -> None:
    # 1. Top-16 logits extraction + tie-breaking
    logits = rng.normal(0.0, 2.5, size=(PRED_ROWS, VOCAB)).astype(np.float32)
    # Plant exact ties on row 0
    logits[0, 1000] = 20.0
    logits[0, 500] = 20.0
    logits[0, 200000] = 25.0
    d_log = cu.alloc(logits.nbytes, zero=False)
    cu.copy_htod(d_log, logits.tobytes())
    d_cids = cu.alloc(PRED_ROWS * D_TOP_K * 8)
    d_cvals = cu.alloc(PRED_ROWS * D_TOP_K * 4)
    cu.launch(
        "qwen4_dflash2",
        "dflash_logits_topk16",
        (PRED_ROWS, 1, 1),
        (128, 1, 1),
        [ctypes.c_uint64(d_log), ctypes.c_uint64(d_cids), ctypes.c_uint64(d_cvals)],
    )
    cu.synchronize()
    got_cids = np.frombuffer(cu.copy_dtoh(d_cids, PRED_ROWS * D_TOP_K * 8), dtype=np.int64).reshape(PRED_ROWS, D_TOP_K)
    got_cvals = np.frombuffer(cu.copy_dtoh(d_cvals, PRED_ROWS * D_TOP_K * 4), dtype=np.float32).reshape(PRED_ROWS, D_TOP_K)
    for r in range(PRED_ROWS):
        ref_idx = np.argsort(-logits[r], kind="stable")[:D_TOP_K]
        assert np.array_equal(got_cids[r], ref_idx), f"top-16 IDs mismatch on row {r}"
        assert np.array_equal(got_cvals[r], logits[r, ref_idx])
    assert got_cids[0, 0] == 200000 and got_cids[0, 1] == 500 and got_cids[0, 2] == 1000

    # 2. CandidateSelector rank-256 bilinear 7-step walk
    hidden_r = round_bf16(rng.normal(0.0, 0.4, size=(PRED_ROWS, D_SEL_RANK)).astype(np.float32))
    # Populate only touched vocab rows in sparse codebook to stay fast in NumPy
    pred_cb = np.zeros((VOCAB, D_SEL_RANK), dtype=np.uint16)
    succ_cb = np.zeros((VOCAB, D_SEL_RANK), dtype=np.uint16)
    anchor = 4242
    touched = sorted(set(got_cids.ravel().tolist() + [anchor]))
    pred_f32 = {}
    succ_f32 = {}
    for tid in touched:
        pf = round_bf16(rng.normal(0.0, 0.5, size=(D_SEL_RANK,)).astype(np.float32))
        sf = round_bf16(rng.normal(0.0, 0.5, size=(D_SEL_RANK,)).astype(np.float32))
        pred_f32[tid] = pf
        succ_f32[tid] = sf
        pred_cb[tid] = f32_to_bf16_u16(pf)
        succ_cb[tid] = f32_to_bf16_u16(sf)

    d_hr = cu.alloc(hidden_r.size * 2)
    cu.copy_htod(d_hr, f32_to_bf16_u16(hidden_r).tobytes())
    d_pcb = cu.alloc(pred_cb.nbytes, zero=False)
    d_scb = cu.alloc(succ_cb.nbytes, zero=False)
    cu.copy_htod(d_pcb, pred_cb.tobytes())
    cu.copy_htod(d_scb, succ_cb.tobytes())
    d_in = cu.alloc(BLOCK * 8)
    cu.copy_htod(d_in, np.array([anchor, 0, 0, 0, 0, 0, 0, 0], dtype=np.int64).tobytes())
    d_spec = cu.alloc(BLOCK * 8)
    launch_pack(
        cu,
        "qwen4_dflash2",
        "dflash_selector_walk",
        (1, 1, 1),
        (D_SEL_RANK, 1, 1),
        struct.pack("<QQQQQQQQ", d_cids, d_cvals, d_hr, d_pcb, d_scb, d_in, d_spec, 0),
    )
    cu.synchronize()
    got_spec = np.frombuffer(cu.copy_dtoh(d_spec, BLOCK * 8), dtype=np.int64)

    ref_spec = [anchor]
    prev = anchor
    for l in range(PRED_ROWS):
        ph = round_bf16(pred_f32[prev] * hidden_r[l])
        scores = []
        for c in range(D_TOP_K):
            cid = int(got_cids[l, c])
            dot = round_bf16(np.array([np.sum(ph.astype(np.float64) * succ_f32[cid].astype(np.float64))], dtype=np.float32))[0]
            scores.append(float(got_cvals[l, c]) + float(dot))
        best = int(np.argmax(scores))
        chosen = int(got_cids[l, best])
        ref_spec.append(chosen)
        prev = chosen
    assert np.array_equal(got_spec, np.array(ref_spec, dtype=np.int64)), f"Selector walk mismatch: {got_spec} vs {ref_spec}"

    # 3. Greedy verify & accept across every nacc = 1..8!
    v_logits = rng.normal(0.0, 1.0, size=(BLOCK, VOCAB)).astype(np.float32)
    d_vlog = cu.alloc(v_logits.nbytes, zero=False)
    d_vpred = cu.alloc(BLOCK * 8)
    d_out_toks = cu.alloc(BLOCK * 8)
    d_nacc = cu.alloc(4)
    d_olog = cu.alloc(VOCAB * 4)
    for target_nacc in range(1, BLOCK + 1):
        vl = v_logits.copy()
        bonus = 7777
        for i in range(BLOCK):
            if i < target_nacc - 1:
                tok = int(got_spec[i + 1])  # match draft token i+1
            elif i == target_nacc - 1:
                tok = (int(got_spec[i + 1]) + 1) % VOCAB if i < PRED_ROWS else bonus
            else:
                tok = 9999
            vl[i, tok] = 50.0
        cu.copy_htod(d_vlog, vl.tobytes())
        cu.launch("qwen4_dflash2", "dflash_verify_argmax", (BLOCK, 1, 1), (256, 1, 1), [ctypes.c_uint64(d_vlog), ctypes.c_uint64(d_vpred)])
        cu.launch(
            "qwen4_dflash2",
            "dflash_finalize_accept",
            ((VOCAB + 255) // 256, 1, 1),
            (256, 1, 1),
            [ctypes.c_uint64(d_spec), ctypes.c_uint64(d_vpred), ctypes.c_uint64(d_vlog), ctypes.c_uint64(d_out_toks), ctypes.c_uint64(d_nacc), ctypes.c_uint64(d_olog)],
        )
        cu.synchronize()
        got_n = struct.unpack("<i", cu.copy_dtoh(d_nacc, 4))[0]
        got_ot = np.frombuffer(cu.copy_dtoh(d_out_toks, BLOCK * 8), dtype=np.int64)
        assert got_n == target_nacc, f"Expected nacc={target_nacc}, got {got_n}"
        for i in range(target_nacc - 1):
            assert got_ot[i] == got_spec[i + 1]
        assert np.array_equal(np.frombuffer(cu.copy_dtoh(d_olog, VOCAB * 4), dtype=np.float32), vl[0])

    print("L0 GPU dflash2 topk16 + CandidateSelector walk + verify (nacc=1..8): PASS")


def test_rollback_invariance_all_nacc(cu: CudaDriver, rng: np.random.Generator) -> None:
    # Verify BIT-EXACT state parity across EVERY nacc in 1..8 for:
    #   PLE (ngram + dilated conv), GDN (conv1d + FP32 SSM), QSA indexer (tail + comp_k), and DFlash2 KV ring!
    # Also verify slot=0 immutability on every commit kernel!
    max_ctx = 64
    max_groups = max_ctx // 4
    num_gdn = 2
    num_qsa = 2

    d_cos_qsa, d_sin_qsa = cu.alloc(max_ctx * 32 * 4), cu.alloc(max_ctx * 32 * 4)
    cu.launch(
        "qwen4_core",
        "init_rope_table",
        ((max_ctx * 32 + 255) // 256, 1, 1),
        (256, 1, 1),
        [ctypes.c_uint64(d_cos_qsa), ctypes.c_uint64(d_sin_qsa), ctypes.c_uint32(max_ctx), ctypes.c_uint32(64), ctypes.c_float(1e7)],
    )
    d_cos_df, d_sin_df = cu.alloc(max_ctx * D_ROPE_HALF * 4), cu.alloc(max_ctx * D_ROPE_HALF * 4)
    cu.launch(
        "qwen4_core",
        "init_rope_table",
        ((max_ctx * D_ROPE_HALF + 255) // 256, 1, 1),
        (256, 1, 1),
        [ctypes.c_uint64(d_cos_df), ctypes.c_uint64(d_sin_df), ctypes.c_uint32(max_ctx), ctypes.c_uint32(D_HEAD_DIM), ctypes.c_float(1e7)],
    )
    cu.synchronize()

    # Unified rec_state layout matching scripts/gen.py (qsa_idx_comp_k now lives in paged idx_cache + idx_host!)
    off_gdn_ssm = 0
    off_gdn_conv = num_gdn * 32 * 128 * 128 * 4
    off_ple_conv = off_gdn_conv + num_gdn * 3 * 8192 * 2
    off_ple_ngram = off_ple_conv + 9 * HC_HIDDEN * 2
    off_qsa_tail = off_ple_ngram + 64
    off_df_kv = off_qsa_tail + num_qsa * 4 * 128 * 2
    rec_stride = off_df_kv + 2 * 2 * D_RING_SLOTS * D_KV_HEADS * D_HEAD_DIM * 2  # 2 draft layers for unit test

    # Dual-tier paged idx_cache (1 VRAM page = 16 toks = 4 groups, spill pages 1.. into idx_host!)
    idx_page_bytes = num_qsa * 4 * 128 * 2
    idx_total_pages = max_ctx // 16
    idx_total_bytes = idx_total_pages * idx_page_bytes
    live_idx_pages = 1  # pos0=15 crosses page 0 -> page 1 (VRAM -> host spill!)
    pos0 = 15
    d_idx_v_spec = cu.alloc(idx_total_bytes)
    d_idx_h_spec = cu.alloc(idx_total_bytes)
    d_idx_v_seq = cu.alloc(idx_total_bytes)
    d_idx_h_seq = cu.alloc(idx_total_bytes)
    d_idx_cap = cu.alloc(8)
    cu.copy_htod(d_idx_cap, struct.pack("<Q", live_idx_pages * idx_page_bytes))
    init_state = rng.integers(0, 255, size=(rec_stride,), dtype=np.uint8)
    # Keep FP32 GDN SSM finite small floats and BF16 regions valid finite BF16!
    init_state[:] = 0
    ssm_init = rng.normal(0.0, 0.2, size=(num_gdn, 32, 128, 128)).astype(np.float32)
    gconv_init = f32_to_bf16_u16(rng.normal(0.0, 0.3, size=(num_gdn, 3, 8192)).astype(np.float32))
    pconv_init = f32_to_bf16_u16(rng.normal(0.0, 0.3, size=(9, HC_HIDDEN)).astype(np.float32))
    pngram_init = np.array([101, 202], dtype=np.int64)
    qtail_init = f32_to_bf16_u16(rng.normal(0.0, 0.3, size=(num_qsa, 4, 128)).astype(np.float32))
    init_bytes = bytearray(rec_stride)
    init_bytes[off_gdn_ssm : off_gdn_ssm + ssm_init.nbytes] = ssm_init.tobytes()
    init_bytes[off_gdn_conv : off_gdn_conv + gconv_init.nbytes] = gconv_init.tobytes()
    init_bytes[off_ple_conv : off_ple_conv + pconv_init.nbytes] = pconv_init.tobytes()
    init_bytes[off_ple_ngram : off_ple_ngram + 16] = pngram_init.tobytes()
    init_bytes[off_qsa_tail : off_qsa_tail + qtail_init.nbytes] = qtail_init.tobytes()

    spec_toks = rng.integers(100, 50000, size=(BLOCK,), dtype=np.int64)
    pos_arr = np.arange(pos0, pos0 + BLOCK, dtype=np.int32)
    ple_gv = f32_to_bf16_u16(rng.normal(0.0, 0.3, size=(BLOCK, HC_HIDDEN)).astype(np.float32))
    ple_gvn = f32_to_bf16_u16(rng.normal(0.0, 0.3, size=(BLOCK, HC_HIDDEN)).astype(np.float32))
    ple_cw = f32_to_bf16_u16(rng.normal(0.0, 0.2, size=(HC_HIDDEN, 4)).astype(np.float32))
    ple_h = f32_to_bf16_u16(rng.normal(0.0, 0.2, size=(BLOCK, HC_HIDDEN)).astype(np.float32))
    ple_mult = np.array([23703573157769, 20109073645365, 8052911324071], dtype=np.int64)
    ple_voc = np.full((16,), 10000000, dtype=np.int64)
    ple_off = np.arange(16, dtype=np.int64) * 10000000

    gdn_qkv = f32_to_bf16_u16(rng.normal(0.0, 0.3, size=(num_gdn, BLOCK, 8192)).astype(np.float32))
    gdn_qkv_conv = f32_to_bf16_u16(rng.normal(0.0, 0.3, size=(num_gdn, BLOCK, 8192)).astype(np.float32))
    gdn_z = f32_to_bf16_u16(rng.normal(0.0, 0.3, size=(num_gdn, BLOCK, 4096)).astype(np.float32))
    gdn_a = f32_to_bf16_u16(rng.normal(0.0, 0.3, size=(num_gdn, BLOCK, 32)).astype(np.float32))
    gdn_b = f32_to_bf16_u16(rng.normal(0.0, 0.3, size=(num_gdn, BLOCK, 32)).astype(np.float32))
    gdn_cw = f32_to_bf16_u16(rng.normal(0.0, 0.2, size=(num_gdn, 8192, 4)).astype(np.float32))
    gdn_alog = f32_to_bf16_u16(rng.normal(-1.0, 0.3, size=(num_gdn, 32)).astype(np.float32))
    gdn_dt = f32_to_bf16_u16(rng.normal(0.0, 0.3, size=(num_gdn, 32)).astype(np.float32))
    gdn_nw = f32_to_bf16_u16(rng.normal(1.0, 0.1, size=(128,)).astype(np.float32))

    qsa_iqk = f32_to_bf16_u16(rng.normal(0.0, 0.3, size=(num_qsa, BLOCK, 640)).astype(np.float32))
    qsa_kn = f32_to_bf16_u16(rng.normal(0.0, 0.1, size=(num_qsa, 128)).astype(np.float32))

    df_k = f32_to_bf16_u16(rng.normal(0.0, 0.3, size=(BLOCK, D_KV_HEADS, D_HEAD_DIM)).astype(np.float32))
    df_v = f32_to_bf16_u16(rng.normal(0.0, 0.3, size=(BLOCK, D_KV_HEADS, D_HEAD_DIM)).astype(np.float32))
    df_kn = f32_to_bf16_u16(rng.normal(1.0, 0.1, size=(D_HEAD_DIM,)).astype(np.float32))

    # Allocate device copies
    d_rec_spec = cu.alloc(2 * rec_stride)
    d_rec_seq = cu.alloc(2 * rec_stride)
    d_spec_t = cu.alloc(BLOCK * 8); cu.copy_htod(d_spec_t, spec_toks.tobytes())
    d_pos = cu.alloc(BLOCK * 4); cu.copy_htod(d_pos, pos_arr.tobytes())
    d_slot1 = cu.alloc(4); cu.copy_htod(d_slot1, struct.pack("<i", 1))
    d_slot0 = cu.alloc(4); cu.copy_htod(d_slot0, struct.pack("<i", 0))
    d_nacc = cu.alloc(4)

    d_pgv = cu.alloc(ple_gv.nbytes); cu.copy_htod(d_pgv, ple_gv.tobytes())
    d_pgvn = cu.alloc(ple_gvn.nbytes); cu.copy_htod(d_pgvn, ple_gvn.tobytes())
    d_pcw = cu.alloc(ple_cw.nbytes); cu.copy_htod(d_pcw, ple_cw.tobytes())
    d_ph = cu.alloc(ple_h.nbytes); cu.copy_htod(d_ph, ple_h.tobytes())
    d_pm = cu.alloc(24); cu.copy_htod(d_pm, ple_mult.tobytes())
    d_pv = cu.alloc(128); cu.copy_htod(d_pv, ple_voc.tobytes())
    d_po = cu.alloc(128); cu.copy_htod(d_po, ple_off.tobytes())
    d_preq, d_pdn, d_prd = cu.alloc((1 + BLOCK * 16) * 8), cu.alloc(8), cu.alloc(8)

    d_gqkv = cu.alloc(gdn_qkv.nbytes); cu.copy_htod(d_gqkv, gdn_qkv.tobytes())
    d_gqkc = cu.alloc(gdn_qkv_conv.nbytes); cu.copy_htod(d_gqkc, gdn_qkv_conv.tobytes())
    d_gz = cu.alloc(gdn_z.nbytes); cu.copy_htod(d_gz, gdn_z.tobytes())
    d_ga = cu.alloc(gdn_a.nbytes); cu.copy_htod(d_ga, gdn_a.tobytes())
    d_gb = cu.alloc(gdn_b.nbytes); cu.copy_htod(d_gb, gdn_b.tobytes())
    d_gcw = cu.alloc(gdn_cw.nbytes); cu.copy_htod(d_gcw, gdn_cw.tobytes())
    d_gal = cu.alloc(gdn_alog.nbytes); cu.copy_htod(d_gal, gdn_alog.tobytes())
    d_gdt = cu.alloc(gdn_dt.nbytes); cu.copy_htod(d_gdt, gdn_dt.tobytes())
    d_gnw = cu.alloc(gdn_nw.nbytes); cu.copy_htod(d_gnw, gdn_nw.tobytes())
    d_gout = cu.alloc(BLOCK * 4096 * 2)
    d_gcout = cu.alloc(BLOCK * 8192 * 2)

    d_qiqk = cu.alloc(qsa_iqk.nbytes); cu.copy_htod(d_qiqk, qsa_iqk.tobytes())
    d_qkn = cu.alloc(qsa_kn.nbytes); cu.copy_htod(d_qkn, qsa_kn.tobytes())

    d_dfk = cu.alloc(df_k.nbytes); cu.copy_htod(d_dfk, df_k.tobytes())
    d_dfv = cu.alloc(df_v.nbytes); cu.copy_htod(d_dfv, df_v.tobytes())
    d_dfkn = cu.alloc(df_kn.nbytes); cu.copy_htod(d_dfkn, df_kn.tobytes())

    for nacc in range(1, BLOCK + 1):
        # Reset both rec_state slot 0 (zeros) and slot 1 (init_bytes) and dual-tier idx buffers
        cu.copy_htod(d_rec_spec, bytes(rec_stride) + bytes(init_bytes))
        cu.copy_htod(d_rec_seq, bytes(rec_stride) + bytes(init_bytes))
        cu.copy_htod(d_idx_v_spec, bytes(idx_total_bytes))
        cu.copy_htod(d_idx_h_spec, bytes(idx_total_bytes))
        cu.copy_htod(d_idx_v_seq, bytes(idx_total_bytes))
        cu.copy_htod(d_idx_h_seq, bytes(idx_total_bytes))
        cu.copy_htod(d_nacc, struct.pack("<i", nacc))

        # --- Path A: Speculative verify (`commit_state = 0` on 8 tokens) + exact `nacc` commit ---
        launch_pack(
            cu, "qwen4_core", "ple_prepare_nvme_req", (1, 1, 1), (256, 1, 1),
            struct.pack("<QQQQQQQQQQQQII", d_spec_t, d_pos, d_slot1, d_rec_spec, d_pm, d_pv, d_po, d_preq, d_pdn, d_prd, rec_stride, off_ple_ngram, BLOCK, 0),
        )
        launch_pack(
            cu, "qwen4_core", "ple_dilated_conv_add", (32, 1, 1), (256, 1, 1),
            struct.pack("<QQQQQQQQQIIQ", d_pgv, d_pgvn, d_pcw, d_pos, d_slot1, d_rec_spec, d_ph, rec_stride, off_ple_conv, BLOCK, 0, 0),
        )
        for gl in range(num_gdn):
            launch_pack(
                cu, "qwen4_gdn", "gdn_conv1d_silu", (32, 1, 1), (256, 1, 1),
                struct.pack("<QQQQQQQQQQQQIIII", d_gqkv + gl * BLOCK * 8192 * 2, d_gcw + gl * 8192 * 4 * 2, d_pos, d_slot1, d_rec_spec, d_gcout, 0, 0, 0, 0, rec_stride, off_gdn_conv, gl, BLOCK, 0, 0),
            )
            launch_pack(
                cu, "qwen4_gdn", "gdn_recurrence_f32", (32, 1, 1), (512, 1, 1),
                struct.pack("<QQQQQQQQQQQQQIIIIII", d_gqkc + gl * BLOCK * 8192 * 2, d_gz + gl * BLOCK * 4096 * 2, d_ga + gl * BLOCK * 32 * 2, d_gb + gl * BLOCK * 32 * 2, d_gal + gl * 32 * 2, d_gdt + gl * 32 * 2, d_gnw, d_pos, d_slot1, d_rec_spec, d_gout, rec_stride, off_gdn_ssm, gl, BLOCK, 0, 0, 0, 0),
            )
        for ql in range(num_qsa):
            launch_pack(
                cu, "qwen4_qsa", "qsa_indexer_update_k", (1, 1, 1), (128, 1, 1),
                struct.pack("<QQQQQQQQQQQIIIIII", d_qiqk + ql * BLOCK * 640 * 2, d_qkn + ql * 128 * 2, d_pos, d_slot1, d_rec_spec, d_idx_v_spec, d_idx_h_spec, d_idx_cap, 0, rec_stride, off_qsa_tail, ql, num_qsa, max_groups, BLOCK, 0, 0),
            )

        # Now commit exact `nacc` tokens on slot 1 + verify slot 0 immutability!
        for d_sl in (d_slot1, d_slot0):
            launch_pack(
                cu, "qwen4_dflash2", "dflash_commit_ple", (32, 1, 1), (256, 1, 1),
                struct.pack("<QQQQQQQQQ", d_spec_t, d_pgvn, d_pos, d_sl, d_nacc, d_rec_spec, rec_stride, off_ple_conv, off_ple_ngram),
            )
            launch_pack(
                cu, "qwen4_dflash2", "dflash_commit_gdn_conv_all", (num_gdn, 32, 1), (256, 1, 1),
                struct.pack("<QQQQQQQII", d_gqkv, d_pos, d_sl, d_nacc, d_rec_spec, rec_stride, off_gdn_conv, num_gdn, 0),
            )
            launch_pack(
                cu, "qwen4_dflash2", "dflash_commit_gdn_ssm_all", (num_gdn, 32, 1), (512, 1, 1),
                struct.pack("<QQQQQQQQQQQII", d_gqkc, d_ga, d_gb, d_gal, d_gdt, d_pos, d_sl, d_nacc, d_rec_spec, rec_stride, off_gdn_ssm, num_gdn, 0),
            )
            launch_pack(
                cu, "qwen4_dflash2", "dflash_commit_qsa_idx_all", (num_qsa, 1, 1), (128, 1, 1),
                struct.pack("<QQQQQQQQQQQII", d_qiqk, d_qkn, d_pos, d_sl, d_nacc, d_rec_spec, d_idx_v_spec, d_idx_h_spec, d_idx_cap, rec_stride, off_qsa_tail, num_qsa, max_groups),
            )
            launch_pack(
                cu, "qwen4_dflash2", "dflash_ctx_kv_store", (BLOCK, D_KV_HEADS, 1), (D_HEAD_DIM, 1, 1),
                struct.pack("<QQQQQQQQQIIII", d_dfk, d_dfv, d_dfkn, d_pos, d_sl, d_nacc, d_rec_spec, rec_stride, off_df_kv, 0, BLOCK, max_ctx, 0),
            )

        # --- Path B: Reference sequential commit of exact `nacc` tokens (`commit_state = 1`) ---
        launch_pack(
            cu, "qwen4_core", "ple_prepare_nvme_req", (1, 1, 1), (256, 1, 1),
            struct.pack("<QQQQQQQQQQQQII", d_spec_t, d_pos, d_slot1, d_rec_seq, d_pm, d_pv, d_po, d_preq, d_pdn, d_prd, rec_stride, off_ple_ngram, nacc, 1),
        )
        launch_pack(
            cu, "qwen4_core", "ple_dilated_conv_add", (32, 1, 1), (256, 1, 1),
            struct.pack("<QQQQQQQQQIIQ", d_pgv, d_pgvn, d_pcw, d_pos, d_slot1, d_rec_seq, d_ph, rec_stride, off_ple_conv, nacc, 1, 0),
        )
        for gl in range(num_gdn):
            launch_pack(
                cu, "qwen4_gdn", "gdn_conv1d_silu", (32, 1, 1), (256, 1, 1),
                struct.pack("<QQQQQQQQQQQQIIII", d_gqkv + gl * BLOCK * 8192 * 2, d_gcw + gl * 8192 * 4 * 2, d_pos, d_slot1, d_rec_seq, d_gcout, 0, 0, 0, 0, rec_stride, off_gdn_conv, gl, nacc, 1, 0),
            )
            launch_pack(
                cu, "qwen4_gdn", "gdn_recurrence_f32", (32, 1, 1), (512, 1, 1),
                struct.pack("<QQQQQQQQQQQQQIIIIII", d_gqkc + gl * BLOCK * 8192 * 2, d_gz + gl * BLOCK * 4096 * 2, d_ga + gl * BLOCK * 32 * 2, d_gb + gl * BLOCK * 32 * 2, d_gal + gl * 32 * 2, d_gdt + gl * 32 * 2, d_gnw, d_pos, d_slot1, d_rec_seq, d_gout, rec_stride, off_gdn_ssm, gl, nacc, 1, 0, 0, 0),
            )
        for ql in range(num_qsa):
            launch_pack(
                cu, "qwen4_qsa", "qsa_indexer_update_k", (1, 1, 1), (128, 1, 1),
                struct.pack("<QQQQQQQQQQQIIIIII", d_qiqk + ql * BLOCK * 640 * 2, d_qkn + ql * 128 * 2, d_pos, d_slot1, d_rec_seq, d_idx_v_seq, d_idx_h_seq, d_idx_cap, 0, rec_stride, off_qsa_tail, ql, num_qsa, max_groups, nacc, 1, 0),
            )
        launch_pack(
            cu, "qwen4_dflash2", "dflash_ctx_kv_store", (nacc, D_KV_HEADS, 1), (D_HEAD_DIM, 1, 1),
            struct.pack("<QQQQQQQQQIIII", d_dfk, d_dfv, d_dfkn, d_pos, d_slot1, 0, d_rec_seq, rec_stride, off_df_kv, 0, nacc, max_ctx, 0),
        )
        cu.synchronize()

        got_full = cu.copy_dtoh(d_rec_spec, 2 * rec_stride)
        ref_full = cu.copy_dtoh(d_rec_seq, 2 * rec_stride)
        # Check slot 0 untouched (all zeros)
        assert not np.any(np.frombuffer(got_full[:rec_stride], dtype=np.uint8)), f"Null slot 0 mutated for nacc={nacc}!"
        got_s1 = got_full[rec_stride:]
        ref_s1 = ref_full[rec_stride:]
        # Every persistent state region must be BIT-EXACT across nacc=1..8:
        assert got_s1[off_gdn_ssm:off_gdn_conv] == ref_s1[off_gdn_ssm:off_gdn_conv], f"GDN SSM mismatch at nacc={nacc}"
        assert got_s1[off_gdn_conv:off_ple_conv] == ref_s1[off_gdn_conv:off_ple_conv], f"GDN conv mismatch at nacc={nacc}"
        assert got_s1[off_ple_conv:off_ple_ngram] == ref_s1[off_ple_conv:off_ple_ngram], f"PLE conv mismatch at nacc={nacc}"
        assert got_s1[off_ple_ngram:off_qsa_tail] == ref_s1[off_ple_ngram:off_qsa_tail], f"PLE ngram mismatch at nacc={nacc}"
        assert got_s1[off_qsa_tail:off_df_kv] == ref_s1[off_qsa_tail:off_df_kv], f"QSA tail mismatch at nacc={nacc}"
        assert got_s1[off_df_kv:] == ref_s1[off_df_kv:], f"DFlash2 KV ring mismatch at nacc={nacc}"
        # QSA comp_k in dual-tier paged idx_cache + idx_host: all valid completed groups must be BIT-EXACT!
        got_idx_v = cu.copy_dtoh(d_idx_v_spec, idx_total_bytes)
        got_idx_h = cu.copy_dtoh(d_idx_h_spec, idx_total_bytes)
        ref_idx_v = cu.copy_dtoh(d_idx_v_seq, idx_total_bytes)
        ref_idx_h = cu.copy_dtoh(d_idx_h_seq, idx_total_bytes)
        valid_groups = (int(pos_arr[0]) + nacc) // 4
        for g in range(valid_groups):
            pg = g >> 2
            sub_g = g & 3
            for ql in range(num_qsa):
                if pg < live_idx_pages:
                    off = pg * idx_page_bytes + (ql * 4 + sub_g) * 128 * 2
                    assert got_idx_v[off : off + 256] == ref_idx_v[off : off + 256], f"VRAM idx_cache mismatch nacc={nacc} g={g} ql={ql}"
                else:
                    off = (pg - live_idx_pages) * idx_page_bytes + (ql * 4 + sub_g) * 128 * 2
                    assert got_idx_h[off : off + 256] == ref_idx_h[off : off + 256], f"Host idx_host mismatch nacc={nacc} g={g} ql={ql}"

    # Verify FP8 E4M3FN `dflash_commit_qsa_idx_all_fp8` == `qsa_indexer_update_k_fp8` BIT-EXACT across VRAM->host spill!
    fp8_page_bytes = num_qsa * 528
    fp8_total_bytes = idx_total_pages * fp8_page_bytes
    d_fp8_v_spec = cu.alloc(fp8_total_bytes)
    d_fp8_h_spec = cu.alloc(fp8_total_bytes)
    d_fp8_v_seq = cu.alloc(fp8_total_bytes)
    d_fp8_h_seq = cu.alloc(fp8_total_bytes)
    d_fp8_cap = cu.alloc(8)
    cu.copy_htod(d_fp8_cap, struct.pack("<Q", live_idx_pages * fp8_page_bytes))
    for nacc in range(1, BLOCK + 1):
        cu.copy_htod(d_rec_spec, bytes(rec_stride) + bytes(init_bytes))
        cu.copy_htod(d_rec_seq, bytes(rec_stride) + bytes(init_bytes))
        cu.copy_htod(d_fp8_v_spec, bytes(fp8_total_bytes))
        cu.copy_htod(d_fp8_h_spec, bytes(fp8_total_bytes))
        cu.copy_htod(d_fp8_v_seq, bytes(fp8_total_bytes))
        cu.copy_htod(d_fp8_h_seq, bytes(fp8_total_bytes))
        cu.copy_htod(d_nacc, struct.pack("<i", nacc))
        for d_sl in (d_slot1, d_slot0):
            launch_pack(
                cu, "qwen4_dflash2", "dflash_commit_qsa_idx_all_fp8", (num_qsa, 1, 1), (128, 1, 1),
                struct.pack("<QQQQQQQQQQQII", d_qiqk, d_qkn, d_pos, d_sl, d_nacc, d_rec_spec, d_fp8_v_spec, d_fp8_h_spec, d_fp8_cap, rec_stride, off_qsa_tail, num_qsa, max_groups),
            )
        for ql in range(num_qsa):
            launch_pack(
                cu, "qwen4_qsa", "qsa_indexer_update_k_fp8", (1, 1, 1), (128, 1, 1),
                struct.pack("<QQQQQQQQQQQIIIIII", d_qiqk + ql * BLOCK * 640 * 2, d_qkn + ql * 128 * 2, d_pos, d_slot1, d_rec_seq, d_fp8_v_seq, d_fp8_h_seq, d_fp8_cap, 0, rec_stride, off_qsa_tail, ql, num_qsa, max_groups, nacc, 1, 0),
            )
        cu.synchronize()
        got_v = cu.copy_dtoh(d_fp8_v_spec, fp8_total_bytes)
        got_h = cu.copy_dtoh(d_fp8_h_spec, fp8_total_bytes)
        ref_v = cu.copy_dtoh(d_fp8_v_seq, fp8_total_bytes)
        ref_h = cu.copy_dtoh(d_fp8_h_seq, fp8_total_bytes)
        assert got_v == ref_v, f"FP8 VRAM idx_cache mismatch nacc={nacc}"
        assert got_h == ref_h, f"FP8 host idx_host mismatch nacc={nacc}"

    print("L0 GPU dflash2 rollback/commit BIT-EXACT invariance (nacc=1..8, BF16+FP8) + slot=0 immutability: PASS")


def test_dflash_gqa8_and_topk16_split16(cu: CudaDriver, rng: np.random.Generator) -> None:
    """L0 tests for `dflash_sliding_gqa_attn_gqa8` (vs FP64 NumPy) and `dflash_logits_topk16_split16` (bit-exact)."""
    # 1. dflash_sliding_gqa_attn_gqa8 at base_pos=16000 with fused df_qkv stride=2560
    ring_shape = (1, 2, D_RING_SLOTS, D_KV_HEADS, D_HEAD_DIM)
    kv_ring = round_bf16(rng.normal(0.0, 0.25, size=ring_shape).astype(np.float32))
    rec_stride = kv_ring.size * 2
    d_rec = cu.alloc(2 * rec_stride)
    cu.copy_htod(d_rec + rec_stride, f32_to_bf16_u16(kv_ring).tobytes())

    q_in = round_bf16(rng.normal(0.0, 0.5, size=(BLOCK, D_Q_HEADS, D_HEAD_DIM)).astype(np.float32))
    bk = round_bf16(rng.normal(0.0, 0.5, size=(BLOCK, D_KV_HEADS, D_HEAD_DIM)).astype(np.float32))
    qkv_fused = round_bf16(rng.normal(0.0, 0.5, size=(BLOCK, 2560)).astype(np.float32))
    bv = qkv_fused[:, 2304:2560].reshape(BLOCK, D_KV_HEADS, D_HEAD_DIM)

    base_p = 16000
    pos = np.arange(base_p, base_p + BLOCK, dtype=np.int32)
    sl = np.array([1], dtype=np.int32)
    d_q = cu.alloc(q_in.size * 2)
    d_bk = cu.alloc(bk.size * 2)
    d_qkv = cu.alloc(qkv_fused.size * 2)
    d_pos = cu.alloc(pos.nbytes)
    d_sl = cu.alloc(sl.nbytes)
    d_out = cu.alloc(q_in.size * 2)
    d_spart = cu.alloc(BLOCK * D_KV_HEADS * 8 * 8 * 132 * 4)
    d_cnt = cu.alloc(16 * 4)
    cu.copy_htod(d_q, f32_to_bf16_u16(q_in).tobytes())
    cu.copy_htod(d_bk, f32_to_bf16_u16(bk).tobytes())
    cu.copy_htod(d_qkv, f32_to_bf16_u16(qkv_fused).tobytes())
    cu.copy_htod(d_pos, pos.tobytes())
    cu.copy_htod(d_sl, sl.tobytes())

    launch_pack(
        cu, "qwen4_dflash2", "dflash_sliding_gqa_attn_gqa8", (BLOCK, D_KV_HEADS, 8), (256, 1, 1),
        struct.pack("<QQQQQQQQQQQIIII", d_q, d_bk, d_qkv + 2304 * 2, d_pos, d_sl, d_rec, d_out, d_spart, d_cnt, rec_stride, 0, 0, BLOCK, 2560, 0),
    )
    cu.synchronize()
    got_attn = bf16_u16_to_f32(np.frombuffer(cu.copy_dtoh(d_out, q_in.size * 2), dtype=np.uint16)).reshape(BLOCK, D_Q_HEADS, D_HEAD_DIM)
    assert int(np.max(np.frombuffer(cu.copy_dtoh(d_cnt, 16 * 4), dtype=np.uint32))) == 0

    for t in (0, 3, 7):
        win_start = base_p + t - (D_WINDOW - 1)
        rslots = np.arange(win_start, base_p) % D_RING_SLOTS
        for kh in range(D_KV_HEADS):
            K = np.concatenate([kv_ring[0, 0, rslots, kh, :].astype(np.float64), bk[: t + 1, kh, :].astype(np.float64)], axis=0)
            V = np.concatenate([kv_ring[0, 1, rslots, kh, :].astype(np.float64), bv[: t + 1, kh, :].astype(np.float64)], axis=0)
            for hl in range(8):
                h = kh * 8 + hl
                sc = (K @ q_in[t, h, :].astype(np.float64)) / np.sqrt(float(D_HEAD_DIM))
                w = np.exp(sc - sc.max())
                w /= w.sum()
                ref = round_bf16((w @ V).astype(np.float32))
                err = float(np.max(np.abs(got_attn[t, h] - ref)))
                assert err < 2e-3, f"gqa8 attn mismatch at t={t}, h={h}: err={err}"

    # 2. dflash_logits_topk16_split16 BIT-EXACT match with dflash_logits_topk16
    logits = rng.normal(0.0, 2.0, size=(PRED_ROWS, VOCAB)).astype(np.float32)
    d_log = cu.alloc(logits.nbytes)
    d_ci1 = cu.alloc(PRED_ROWS * D_TOP_K * 8)
    d_cv1 = cu.alloc(PRED_ROWS * D_TOP_K * 4)
    d_ci2 = cu.alloc(PRED_ROWS * D_TOP_K * 8)
    d_cv2 = cu.alloc(PRED_ROWS * D_TOP_K * 4)
    d_si = cu.alloc(PRED_ROWS * 32 * D_TOP_K * 8)
    d_sv = cu.alloc(PRED_ROWS * 32 * D_TOP_K * 4)
    cu.copy_htod(d_log, logits.tobytes())
    cu.launch("qwen4_dflash2", "dflash_logits_topk16", (PRED_ROWS, 1, 1), (128, 1, 1), [ctypes.c_uint64(d_log), ctypes.c_uint64(d_ci1), ctypes.c_uint64(d_cv1)])
    for nchunks in (16, 32):
        cu.launch(
            "qwen4_dflash2", "dflash_logits_topk16_split16", (PRED_ROWS, nchunks, 1), (128, 1, 1),
            [ctypes.c_uint64(d_log), ctypes.c_uint64(d_ci2), ctypes.c_uint64(d_cv2), ctypes.c_uint64(d_si), ctypes.c_uint64(d_sv), ctypes.c_uint64(d_cnt)],
        )
        cu.synchronize()
        assert cu.copy_dtoh(d_ci1, PRED_ROWS * D_TOP_K * 8) == cu.copy_dtoh(d_ci2, PRED_ROWS * D_TOP_K * 8), f"topk16_split{nchunks} ids mismatch!"
        assert cu.copy_dtoh(d_cv1, PRED_ROWS * D_TOP_K * 4) == cu.copy_dtoh(d_cv2, PRED_ROWS * D_TOP_K * 4), f"topk16_split{nchunks} vals mismatch!"
        assert int(np.max(np.frombuffer(cu.copy_dtoh(d_cnt, 16 * 4), dtype=np.uint32))) == 0

    # 3. dflash_selector_walk_fp8 vs dflash_selector_walk (FP8 derived codebooks, exact token match on clear margins)
    small_v = 1024
    pred_cb = round_bf16(rng.normal(0.0, 0.35, size=(small_v, D_SEL_RANK)).astype(np.float32))
    succ_cb = round_bf16(rng.normal(0.0, 0.35, size=(small_v, D_SEL_RANK)).astype(np.float32))
    hidden_r = round_bf16(rng.normal(0.0, 0.4, size=(PRED_ROWS, D_SEL_RANK)).astype(np.float32))
    cand_ids = rng.integers(0, small_v, size=(PRED_ROWS, D_TOP_K), dtype=np.int64)
    cand_vals = rng.normal(0.0, 1.5, size=(PRED_ROWS, D_TOP_K)).astype(np.float32)
    in_tok = np.array([42] + [0] * (BLOCK - 1), dtype=np.int64)
    d_pbf = cu.alloc(pred_cb.size * 2); cu.copy_htod(d_pbf, f32_to_bf16_u16(pred_cb).tobytes())
    d_sbf = cu.alloc(succ_cb.size * 2); cu.copy_htod(d_sbf, f32_to_bf16_u16(succ_cb).tobytes())
    d_pfp8 = cu.alloc(pred_cb.size); d_psc = cu.alloc(small_v * 4)
    d_sfp8 = cu.alloc(succ_cb.size); d_ssc = cu.alloc(small_v * 4)
    d_hr = cu.alloc(hidden_r.size * 2); cu.copy_htod(d_hr, f32_to_bf16_u16(hidden_r).tobytes())
    d_cids = cu.alloc(cand_ids.nbytes); cu.copy_htod(d_cids, cand_ids.tobytes())
    d_cvals = cu.alloc(cand_vals.nbytes); cu.copy_htod(d_cvals, cand_vals.tobytes())
    d_intok = cu.alloc(in_tok.nbytes); cu.copy_htod(d_intok, in_tok.tobytes())
    d_spec_bf = cu.alloc(BLOCK * 8); d_spec_fp8 = cu.alloc(BLOCK * 8)
    cu.launch("qwen4_core", "derive_bf16_to_fp8_rowwise", (1024, 1, 1), (256, 1, 1), [ctypes.c_uint64(d_pbf), ctypes.c_uint64(d_pfp8), ctypes.c_uint64(d_psc), ctypes.c_uint32(small_v), ctypes.c_uint32(D_SEL_RANK)])
    cu.launch("qwen4_core", "derive_bf16_to_fp8_rowwise", (1024, 1, 1), (256, 1, 1), [ctypes.c_uint64(d_sbf), ctypes.c_uint64(d_sfp8), ctypes.c_uint64(d_ssc), ctypes.c_uint32(small_v), ctypes.c_uint32(D_SEL_RANK)])
    launch_pack(cu, "qwen4_dflash2", "dflash_selector_walk", (1, 1, 1), (D_SEL_RANK, 1, 1), struct.pack("<8Q", d_cids, d_cvals, d_hr, d_pbf, d_sbf, d_intok, d_spec_bf, 0))
    launch_pack(cu, "qwen4_dflash2", "dflash_selector_walk_fp8", (1, 1, 1), (D_SEL_RANK, 1, 1), struct.pack("<10Q", d_cids, d_cvals, d_hr, d_pfp8, d_psc, d_sfp8, d_ssc, d_intok, d_spec_fp8, 0))
    cu.synchronize()
    spec_bf = np.frombuffer(cu.copy_dtoh(d_spec_bf, BLOCK * 8), dtype=np.int64)
    spec_fp8 = np.frombuffer(cu.copy_dtoh(d_spec_fp8, BLOCK * 8), dtype=np.int64)
    assert spec_fp8[0] == 42 and np.array_equal(spec_bf, spec_fp8), f"selector_walk_fp8 mismatch: bf={spec_bf} fp8={spec_fp8}"
    print("L0 GPU dflash2 gqa8 sliding attn + split16 topk16 + selector_walk_fp8: PASS")


def test_all_dflash2_cubins(kernels_dir: Path | None = None, gpu: int = 0) -> None:
    kdir = discover_kernels_dir(kernels_dir)
    rng = np.random.default_rng(2026)
    with CudaDriver(gpu=gpu) as cu:
        for mod in ("qwen4_core", "qwen4_gdn", "qwen4_qsa", "qwen4_dflash2"):
            cu.load_cubin(mod, kdir / f"{mod}.cubin")
        test_dflash_core_and_conv(cu, rng)
        test_dflash_sliding_attn_and_ring_wrap(cu, rng)
        test_dflash_topk16_selector_and_verify(cu, rng)
        test_rollback_invariance_all_nacc(cu, rng)
        test_dflash_gqa8_and_topk16_split16(cu, rng)


def main() -> None:
    ap = argparse.ArgumentParser(description="Run L0 GPU unit tests for Stage 2 DFlash2 kernels.")
    ap.add_argument("--kernels", type=Path, default=None, help="Compiled kernels directory")
    ap.add_argument("--gpu", type=int, default=0, help="CUDA device index")
    ap.add_argument("--sanitize", action="store_true", help="Run under compute-sanitizer --tool memcheck")
    args = ap.parse_args()

    if args.sanitize:
        cmd = [sys.executable, str(Path(__file__).resolve()), "--gpu", str(args.gpu)]
        if args.kernels is not None:
            cmd.extend(["--kernels", str(args.kernels)])
        run_compute_sanitizer(cmd, tool="memcheck", cwd=ROOT)
        print("L0 GPU dflash2 compute-sanitizer memcheck: PASS (0 errors)")
    else:
        test_all_dflash2_cubins(args.kernels, gpu=args.gpu)


if __name__ == "__main__":
    main()
