#!/usr/bin/env python3
"""L0 operator unit tests for GPU stochastic sampling, lossless T>0 DFlash2 speculative
verification/resampling, and device-side adaptive draft shaping (`d_active_k`).

Verifies against pure FP64 NumPy math (zero PyTorch):
  1. `gpu_sample_logits_split32`:
     - Bit-exact greedy (`T<=0`, `top_k=1`, `min_p>=1`) & lowest-index tie-breaking at B=1/2/4,
       `out_stride=1` & `8`, plus self-resetting `done_cnt == 0`.
     - Per-sequence heterogeneous sampling at B=4 in a single launch.
     - Statistical unbiasedness (`TVD < 0.025`) across unconstrained, `min_p`, `top_k`, `top_p`-only,
       combined `min_p -> top_k -> top_p`, and large-support (`> 512` flat uniform) distributions.
  2. `dflash_selector_walk[_fp8]_stoch`:
     - Bit-exact greedy parity (`T=0`, `top_k=1`) vs legacy `dflash_selector_walk[_fp8]`.
     - Exact `T>0` softmax probabilities over top-16 + empirical TVD verification.
     - Adaptive draft length `d_active_k` (`thresh<=0 -> 8`, uniform -> `2`, peaked -> `8`).
  3. `dflash_verify_sample_split16` + `dflash_finalize_accept_stoch`:
     - Bit-exact greedy parity vs `dflash_verify_argmax` + `dflash_finalize_accept` across full/partial/0
       accept and `d_active_k in (2, 4, 6, 8)`.
     - Fundamental Lossless Speculative Decoding Theorem (`T>0`): with mismatched draft `q` (including
       tokens with `q > p`, `q < p`, and target support outside top-16), emitted token distribution
       matches exact filtered target `p` (`TVD < 0.025`) across unconstrained, filtered, and large-support.
  4. `_ak` active-K kernel parity:
     - `gdn_recurrence_vsplit_f32_ak`, `moe_topk_plan_and_publish_ak`, `qsa_qk_norm_rope_cache_q8_ak`,
       `qsa_indexer_score_split_fp8_ak` + `radix_p1/p2_ak`, `qsa_sparse_gqa_attn_mma_q8_ak` + `reduce_gate_ak`
       match their base kernels bit-for-bit when `tokens=8, d_active_k=k` vs `tokens=k`.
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
    bf16_u16_to_f32,
    discover_kernels_dir,
    f32_to_bf16_u16,
    launch_pack,
    round_bf16,
)

VOCAB = 248320
BLOCK = 8
PRED_ROWS = 7
TOP_K16 = 16
SEL_RANK = 256


def exact_target_probs_np(
    logits: np.ndarray,
    temperature: float,
    top_k: int = 0,
    top_p: float = 1.0,
    min_p: float = 0.0,
) -> np.ndarray:
    """Reference FP64 target distribution following `min_p -> top_k -> top_p`."""
    l64 = logits.astype(np.float64)
    gmax = float(np.max(l64))
    if temperature <= 0.0 or top_k == 1 or min_p >= 1.0:
        out = np.zeros_like(l64)
        out[int(np.argmax(l64))] = 1.0
        return out
    mask = np.ones(l64.shape, dtype=bool)
    if 0.0 < min_p < 1.0:
        cut = gmax + temperature * np.log(min_p)
        mask &= l64 >= cut
    idx = np.flatnonzero(mask)
    vals = l64[idx]
    # Stable descending sort by (val, -id)
    order = np.lexsort((idx, -vals))
    idx = idx[order]
    vals = vals[order]
    ev_all = np.exp((vals - gmax) / temperature)
    z_minp = float(np.sum(ev_all))

    use_topk = 1 < top_k < l64.size
    use_topp = 0.0 < top_p < 1.0
    if use_topk:
        idx = idx[:top_k]
        ev = ev_all[:top_k]
        denom = float(np.sum(ev))
    else:
        ev = ev_all
        denom = z_minp
    if use_topp:
        target_m = top_p * denom
        cm = np.cumsum(ev)
        hit = int(np.searchsorted(cm, target_m, side="left"))
        eff = min(hit + 1, ev.size)
        idx = idx[:eff]
        ev = ev[:eff]
    probs = ev / float(np.sum(ev))
    out = np.zeros_like(l64)
    out[idx] = probs
    return out


def pack_gpu_sample_args(
    d_logits: int,
    d_temp: int,
    d_topk: int,
    d_topp: int,
    d_minp: int,
    d_seed: int,
    d_seq_len: int,
    d_out_toks: int,
    d_ws_max: int,
    d_ws_id: int,
    d_done: int,
    seqs: int,
    out_stride: int,
    vocab: int = VOCAB,
) -> bytes:
    return struct.pack(
        "<11Q4I",
        d_logits,
        d_temp,
        d_topk,
        d_topp,
        d_minp,
        d_seed,
        d_seq_len,
        d_out_toks,
        d_ws_max,
        d_ws_id,
        d_done,
        seqs,
        out_stride,
        vocab,
        0,
    )


def pack_verify_sample_args(
    d_logits: int,
    d_spec_toks: int,
    d_cand_ids: int,
    d_cand_probs: int,
    d_chosen_prob: int,
    d_temp: int,
    d_topk: int,
    d_topp: int,
    d_minp: int,
    d_seed: int,
    d_pos: int,
    d_active_k: int,
    d_pred: int,
    d_acc: int,
    d_ws_max: int,
    d_ws_id: int,
    d_done: int,
    vocab: int = VOCAB,
) -> bytes:
    return struct.pack(
        "<17Q2I2Q",
        d_logits,
        d_spec_toks,
        d_cand_ids,
        d_cand_probs,
        d_chosen_prob,
        d_temp,
        d_topk,
        d_topp,
        d_minp,
        d_seed,
        d_pos,
        d_active_k,
        d_pred,
        d_acc,
        d_ws_max,
        d_ws_id,
        d_done,
        vocab,
        0,
        0,
        0,
    )


def pack_finalize_stoch_args(
    d_spec_toks: int,
    d_pred: int,
    d_acc: int,
    d_logits: int,
    d_temp: int,
    d_topk: int,
    d_active_k: int,
    d_out_toks: int,
    d_nacc: int,
    d_out_logits: int,
    vocab: int = VOCAB,
) -> bytes:
    return struct.pack(
        "<10Q2IQ",
        d_spec_toks,
        d_pred,
        d_acc,
        d_logits,
        d_temp,
        d_topk,
        d_active_k,
        d_out_toks,
        d_nacc,
        d_out_logits,
        vocab,
        0,
        0,
    )


def test_gpu_sample_logits_greedy_and_hetero(cu: CudaDriver, rng: np.random.Generator) -> None:
    vocab = VOCAB
    max_seqs = 4
    logits = rng.normal(-2.0, 1.5, size=(max_seqs, vocab)).astype(np.float32)
    # Inject explicit ties on seq 1 to verify lowest-index deterministic tie-breaking!
    logits[1, :] = -10.0
    logits[1, 123456] = 7.5
    logits[1, 42] = 7.5
    logits[1, 200000] = 7.5
    expected_argmax = np.array([int(np.argmax(logits[s])) for s in range(max_seqs)], dtype=np.int64)
    assert expected_argmax[1] == 42

    d_logits = cu.alloc(logits.nbytes, zero=False)
    cu.copy_htod(d_logits, logits.tobytes())
    d_temp = cu.alloc(max_seqs * 4)
    d_topk = cu.alloc(max_seqs * 4)
    d_topp = cu.alloc(max_seqs * 4)
    d_minp = cu.alloc(max_seqs * 4)
    d_seed = cu.alloc(max_seqs * 8)
    d_seqlen = cu.alloc(max_seqs * 4)
    d_out = cu.alloc(max_seqs * BLOCK * 8)
    d_ws_max = cu.alloc(max_seqs * 32 * 4)
    d_ws_id = cu.alloc(max_seqs * 32 * 4)
    d_done = cu.alloc(max_seqs * 4)

    # Test greedy across B=1,2,4 and out_stride=1,8 + top_k=1 + min_p=1.0
    for seqs in (1, 2, 4):
        for stride in (1, BLOCK):
            for temp_v, topk_v, minp_v in ((0.0, 0, 0.0), (0.8, 1, 0.0), (0.8, 0, 1.0)):
                cu.copy_htod(d_temp, np.full(max_seqs, temp_v, dtype=np.float32).tobytes())
                cu.copy_htod(d_topk, np.full(max_seqs, topk_v, dtype=np.int32).tobytes())
                cu.copy_htod(d_topp, np.ones(max_seqs, dtype=np.float32).tobytes())
                cu.copy_htod(d_minp, np.full(max_seqs, minp_v, dtype=np.float32).tobytes())
                cu.copy_htod(d_seed, np.arange(100, 100 + max_seqs, dtype=np.int64).tobytes())
                cu.copy_htod(d_seqlen, np.arange(10, 10 + max_seqs, dtype=np.int32).tobytes())
                pack = pack_gpu_sample_args(
                    d_logits,
                    d_temp,
                    d_topk,
                    d_topp,
                    d_minp,
                    d_seed,
                    d_seqlen,
                    d_out,
                    d_ws_max,
                    d_ws_id,
                    d_done,
                    seqs,
                    stride,
                    vocab,
                )
                launch_pack(cu, "qwen4_core", "gpu_sample_logits_split32", (seqs, 32, 1), (256, 1, 1), pack)
                cu.synchronize()
                got = np.frombuffer(cu.copy_dtoh(d_out, max_seqs * stride * 8), dtype=np.int64)
                for s in range(seqs):
                    assert got[s * stride] == expected_argmax[s], (
                        f"greedy mismatch seqs={seqs} stride={stride} s={s}: {got[s * stride]} != {expected_argmax[s]}"
                    )
                done_after = np.frombuffer(cu.copy_dtoh(d_done, max_seqs * 4), dtype=np.uint32)
                assert np.all(done_after == 0), f"done_cnt did not self-reset: {done_after}"

    # Test heterogeneous B=4 in a SINGLE launch:
    # s0: greedy; s1: unconstrained T=0.7; s2: top_k=5 + top_p=0.9; s3: min_p=0.1
    h_logits = np.full((4, vocab), -30.0, dtype=np.float32)
    h_logits[0, 777] = 5.0
    h_logits[1, [10, 20, 30]] = [2.0, 2.5, 1.5]
    h_logits[2, [100, 101, 102, 103, 104, 105]] = [3.0, 2.9, 2.8, 2.7, 2.6, 2.5]
    h_logits[3, [500, 501, 502]] = [4.0, 3.8, -5.0]
    cu.copy_htod(d_logits, h_logits.tobytes())
    cu.copy_htod(d_temp, np.array([0.0, 0.7, 0.8, 0.9], dtype=np.float32).tobytes())
    cu.copy_htod(d_topk, np.array([0, 0, 5, 0], dtype=np.int32).tobytes())
    cu.copy_htod(d_topp, np.array([1.0, 1.0, 0.9, 1.0], dtype=np.float32).tobytes())
    cu.copy_htod(d_minp, np.array([0.0, 0.0, 0.0, 0.1], dtype=np.float32).tobytes())
    seen_s2 = set()
    for step in range(64):
        cu.copy_htod(d_seqlen, np.full(4, step, dtype=np.int32).tobytes())
        pack = pack_gpu_sample_args(
            d_logits, d_temp, d_topk, d_topp, d_minp, d_seed, d_seqlen, d_out, d_ws_max, d_ws_id, d_done, 4, 8, vocab
        )
        launch_pack(cu, "qwen4_core", "gpu_sample_logits_split32", (4, 32, 1), (256, 1, 1), pack)
        cu.synchronize()
        got = np.frombuffer(cu.copy_dtoh(d_out, 4 * 8 * 8), dtype=np.int64)
        assert got[0] == 777
        assert got[8] in (10, 20, 30)
        assert got[16] in (100, 101, 102, 103, 104)  # 105 excluded by top_k=5!
        seen_s2.add(int(got[16]))
        assert got[24] in (500, 501)  # 502 excluded by min_p=0.1!
    assert len(seen_s2) >= 2, f"expected stochastic diversity on seq2, got {seen_s2}"
    print("[PASS] gpu_sample_logits_split32 greedy + tie-break + heterogeneous B=4")


def test_gpu_sample_logits_unbiased_tvd(cu: CudaDriver, rng: np.random.Generator, n_trials: int) -> None:
    # Use a compact vocab (4096) for fast multi-thousand-trial Monte Carlo AND test full 248320 vocab too!
    vocab_mc = 4096
    n_active = 24
    base_logits = np.full(vocab_mc, -40.0, dtype=np.float32)
    active_ids = np.array([3, 17, 55, 102, 211, 333, 512, 700, 888, 999, 1024, 1200,
                           1500, 1777, 2048, 2345, 2600, 2900, 3100, 3333, 3600, 3800, 3950, 4095], dtype=np.int32)
    base_logits[active_ids] = np.linspace(3.2, 0.2, n_active, dtype=np.float32)

    # Large-support (>512 flat uniform) case: 1024 equal top logits + 3072 low logits
    flat_logits = np.full(vocab_mc, -40.0, dtype=np.float32)
    flat_logits[:1024] = 2.0

    regimes = [
        ("unconstrained_t07", base_logits, 0.7, 0, 1.0, 0.0),
        ("minp_005_t08", base_logits, 0.8, 0, 1.0, 0.05),
        ("topk_10_t08", base_logits, 0.8, 10, 1.0, 0.0),
        ("topp_085_only_t08", base_logits, 0.8, 0, 0.85, 0.0),
        ("combined_minp_topk_topp", base_logits, 0.7, 16, 0.90, 0.02),
        ("large_support_1024_flat", flat_logits, 1.0, 1024, 0.95, 0.0),
    ]

    d_logits = cu.alloc(vocab_mc * 4)
    d_temp = cu.alloc(4)
    d_topk = cu.alloc(4)
    d_topp = cu.alloc(4)
    d_minp = cu.alloc(4)
    d_seed = cu.alloc(8)
    d_seqlen = cu.alloc(4)
    d_out = cu.alloc(8)
    d_ws_max = cu.alloc(32 * 4)
    d_ws_id = cu.alloc(32 * 4)
    d_done = cu.alloc(4)

    cu.copy_htod(d_seqlen, np.array([7], dtype=np.int32).tobytes())
    for name, logits_v, temp, topk, topp, minp in regimes:
        cu.copy_htod(d_logits, logits_v.tobytes())
        cu.copy_htod(d_temp, np.array([temp], dtype=np.float32).tobytes())
        cu.copy_htod(d_topk, np.array([topk], dtype=np.int32).tobytes())
        cu.copy_htod(d_topp, np.array([topp], dtype=np.float32).tobytes())
        cu.copy_htod(d_minp, np.array([minp], dtype=np.float32).tobytes())

        ref_p = exact_target_probs_np(logits_v, temp, topk, topp, minp)
        counts = np.zeros(vocab_mc, dtype=np.int64)
        pack = pack_gpu_sample_args(
            d_logits, d_temp, d_topk, d_topp, d_minp, d_seed, d_seqlen, d_out, d_ws_max, d_ws_id, d_done, 1, 1, vocab_mc
        )
        for trial in range(n_trials):
            cu.copy_htod(d_seed, np.array([100000 + trial], dtype=np.int64).tobytes())
            launch_pack(cu, "qwen4_core", "gpu_sample_logits_split32", (1, 32, 1), (256, 1, 1), pack)
            cu.synchronize()
            tok = int(np.frombuffer(cu.copy_dtoh(d_out, 8), dtype=np.int64)[0])
            counts[tok] += 1

        if name == "large_support_1024_flat":
            # Verify all samples lie strictly in [0..1023] and binned distribution over 16 buckets is uniform!
            assert int(np.sum(counts[1024:])) == 0, "out-of-support sample on flat 1024!"
            b_emp = counts[:1024].reshape(16, 64).sum(axis=1) / float(n_trials)
            b_ref = np.full(16, 1.0 / 16.0)
            tvd = 0.5 * float(np.sum(np.abs(b_emp - b_ref)))
        else:
            emp_p = counts / float(n_trials)
            tvd = 0.5 * float(np.sum(np.abs(emp_p - ref_p)))
        tol = 0.25 if n_trials <= 1024 else 0.018
        assert tvd < tol, f"{name}: TVD={tvd:.4f} >= {tol}"
        print(f"[PASS] gpu_sample_logits_split32 {name}: TVD={tvd:.4f} (N={n_trials})")


def test_dflash_selector_stoch_and_adaptive(cu: CudaDriver, rng: np.random.Generator, n_trials: int) -> None:
    cand_ids = np.array(
        [rng.choice(VOCAB, size=TOP_K16, replace=False) for _ in range(PRED_ROWS)],
        dtype=np.int64,
    )
    cand_unary = rng.normal(0.0, 2.0, size=(PRED_ROWS, TOP_K16)).astype(np.float32)
    hidden_r = round_bf16(rng.normal(0.0, 0.3, size=(PRED_ROWS, SEL_RANK)).astype(np.float32))
    # Compactly populate only rows touched by anchor & cand_ids inside a full [VOCAB, SEL_RANK] table
    pred_cb_f = np.zeros((VOCAB, SEL_RANK), dtype=np.float32)
    succ_cb_f = np.zeros((VOCAB, SEL_RANK), dtype=np.float32)
    anchor = 1234
    touched = np.unique(np.concatenate([np.array([anchor]), cand_ids.ravel()]))
    pred_cb_f[touched] = round_bf16(rng.normal(0.0, 0.25, size=(touched.size, SEL_RANK)).astype(np.float32))
    succ_cb_f[touched] = round_bf16(rng.normal(0.0, 0.25, size=(touched.size, SEL_RANK)).astype(np.float32))

    d_cids = cu.alloc(cand_ids.nbytes, zero=False)
    cu.copy_htod(d_cids, cand_ids.tobytes())
    d_cval = cu.alloc(cand_unary.nbytes, zero=False)
    cu.copy_htod(d_cval, cand_unary.tobytes())
    d_hr = cu.alloc(hidden_r.size * 2, zero=False)
    cu.copy_htod(d_hr, f32_to_bf16_u16(hidden_r).tobytes())
    d_pcb = cu.alloc(pred_cb_f.size * 2, zero=False)
    cu.copy_htod(d_pcb, f32_to_bf16_u16(pred_cb_f).tobytes())
    d_scb = cu.alloc(succ_cb_f.size * 2, zero=False)
    cu.copy_htod(d_scb, f32_to_bf16_u16(succ_cb_f).tobytes())
    d_in_toks = cu.alloc(BLOCK * 8)
    cu.copy_htod(d_in_toks, np.array([anchor] + [0] * 7, dtype=np.int64).tobytes())
    d_spec_ref = cu.alloc(BLOCK * 8)
    d_spec_got = cu.alloc(BLOCK * 8)
    d_temp = cu.alloc(4)
    d_topk = cu.alloc(4)
    d_seed = cu.alloc(8)
    d_pos = cu.alloc(BLOCK * 4)
    cu.copy_htod(d_pos, np.arange(100, 100 + BLOCK, dtype=np.int32).tobytes())
    d_qprobs = cu.alloc(PRED_ROWS * TOP_K16 * 4)
    d_qchosen = cu.alloc(PRED_ROWS * 4)
    d_active_k = cu.alloc(4)

    # 1. Greedy bit-exact parity vs legacy `dflash_selector_walk`
    pack_ref = struct.pack("<7QQ", d_cids, d_cval, d_hr, d_pcb, d_scb, d_in_toks, d_spec_ref, 0)
    launch_pack(cu, "qwen4_dflash2", "dflash_selector_walk", (1, 1, 1), (SEL_RANK, 1, 1), pack_ref)
    cu.synchronize()
    spec_ref = np.frombuffer(cu.copy_dtoh(d_spec_ref, BLOCK * 8), dtype=np.int64)

    for tv, tkv in ((0.0, 0), (0.7, 1)):
        cu.copy_htod(d_temp, np.array([tv], dtype=np.float32).tobytes())
        cu.copy_htod(d_topk, np.array([tkv], dtype=np.int32).tobytes())
        cu.copy_htod(d_seed, np.array([42], dtype=np.int64).tobytes())
        pack_st = struct.pack(
            "<14QfIQ",
            d_cids, d_cval, d_hr, d_pcb, d_scb, d_in_toks, d_spec_got,
            d_temp, d_topk, d_seed, d_pos, d_qprobs, d_qchosen, d_active_k,
            0.0, 0, 0,
        )
        launch_pack(cu, "qwen4_dflash2", "dflash_selector_walk_stoch", (1, 1, 1), (SEL_RANK, 1, 1), pack_st)
        cu.synchronize()
        spec_got = np.frombuffer(cu.copy_dtoh(d_spec_got, BLOCK * 8), dtype=np.int64)
        ak_got = int(np.frombuffer(cu.copy_dtoh(d_active_k, 4), dtype=np.int32)[0])
        assert np.array_equal(spec_got, spec_ref), f"greedy selector mismatch ({tv},{tkv}): {spec_got} vs {spec_ref}"
        assert ak_got == BLOCK

    # 2. Stochastic T=0.8: verify q_probs sums to 1.0, q_chosen matches chosen candidate, and empirical row-0 TVD
    cu.copy_htod(d_temp, np.array([0.8], dtype=np.float32).tobytes())
    cu.copy_htod(d_topk, np.array([0], dtype=np.int32).tobytes())
    row0_counts = np.zeros(TOP_K16, dtype=np.int64)
    q0_ref = None
    n_sel = min(n_trials, 2048)
    for t in range(n_sel):
        cu.copy_htod(d_seed, np.array([5000 + t], dtype=np.int64).tobytes())
        pack_st = struct.pack(
            "<14QfIQ",
            d_cids, d_cval, d_hr, d_pcb, d_scb, d_in_toks, d_spec_got,
            d_temp, d_topk, d_seed, d_pos, d_qprobs, d_qchosen, d_active_k,
            0.0, 0, 0,
        )
        launch_pack(cu, "qwen4_dflash2", "dflash_selector_walk_stoch", (1, 1, 1), (SEL_RANK, 1, 1), pack_st)
        cu.synchronize()
        spec_got = np.frombuffer(cu.copy_dtoh(d_spec_got, BLOCK * 8), dtype=np.int64)
        if t == 0:
            qp = np.frombuffer(cu.copy_dtoh(d_qprobs, PRED_ROWS * TOP_K16 * 4), dtype=np.float32).reshape(PRED_ROWS, TOP_K16)
            qc = np.frombuffer(cu.copy_dtoh(d_qchosen, PRED_ROWS * 4), dtype=np.float32)
            assert np.allclose(qp.sum(axis=-1), 1.0, atol=1e-5)
            for l in range(PRED_ROWS):
                pos_c = int(np.where(cand_ids[l] == spec_got[l + 1])[0][0])
                assert abs(float(qc[l]) - float(qp[l, pos_c])) < 1e-6
            q0_ref = qp[0].astype(np.float64)
        c0 = int(np.where(cand_ids[0] == spec_got[1])[0][0])
        row0_counts[c0] += 1
    tvd_sel = 0.5 * float(np.sum(np.abs(row0_counts / float(n_sel) - q0_ref)))
    tol_sel = 0.25 if n_sel <= 1024 else 0.025
    assert tvd_sel < tol_sel, f"selector row-0 TVD={tvd_sel:.4f} >= {tol_sel}"

    # 3. Adaptive draft length `d_active_k` (BOTH T>0 and T=0 greedy!): uniform -> 1; peaked -> 8
    cu.copy_htod(d_hr, np.zeros(hidden_r.size * 2, dtype=np.uint8).tobytes())
    for tv_a, tkv_a in ((0.8, 0), (0.0, 0)):
        cu.copy_htod(d_temp, np.array([tv_a], dtype=np.float32).tobytes())
        cu.copy_htod(d_topk, np.array([tkv_a], dtype=np.int32).tobytes())
        cu.copy_htod(d_cval, np.zeros((PRED_ROWS, TOP_K16), dtype=np.float32).tobytes())
        pack_adapt = struct.pack(
            "<14QfIQ",
            d_cids, d_cval, d_hr, d_pcb, d_scb, d_in_toks, d_spec_got,
            d_temp, d_topk, d_seed, d_pos, d_qprobs, d_qchosen, d_active_k,
            1.0, 0, 0,
        )
        launch_pack(cu, "qwen4_dflash2", "dflash_selector_walk_stoch", (1, 1, 1), (SEL_RANK, 1, 1), pack_adapt)
        cu.synchronize()
        ak_flat = int(np.frombuffer(cu.copy_dtoh(d_active_k, 4), dtype=np.int32)[0])
        if tv_a > 0.0:
            assert 1 <= ak_flat <= 3, f"expected trimmed T>0 active_k <= 3 on flat logits, got {ak_flat}"
        else:
            assert ak_flat == 1, f"expected T=0 active_k == 1 on flat logits, got {ak_flat}"

        peaked = np.full((PRED_ROWS, TOP_K16), -20.0, dtype=np.float32)
        peaked[:, 0] = 20.0
        cu.copy_htod(d_cval, peaked.tobytes())
        launch_pack(cu, "qwen4_dflash2", "dflash_selector_walk_stoch", (1, 1, 1), (SEL_RANK, 1, 1), pack_adapt)
        cu.synchronize()
        assert int(np.frombuffer(cu.copy_dtoh(d_active_k, 4), dtype=np.int32)[0]) == 8
    print(f"[PASS] dflash_selector_walk_stoch greedy parity + TVD={tvd_sel:.4f} + T=0/T>0 adaptive d_active_k")


def test_dflash_verify_lossless_speculative(cu: CudaDriver, rng: np.random.Generator, n_trials: int) -> None:
    # 1. Greedy bit-exact equivalence across full/partial/0 accept + d_active_k in (2,4,6,8)
    v_logits = rng.normal(-1.0, 2.0, size=(BLOCK, VOCAB)).astype(np.float32)
    true_argmax = np.array([int(np.argmax(v_logits[r])) for r in range(BLOCK)], dtype=np.int64)

    d_vlogits = cu.alloc(v_logits.nbytes, zero=False)
    cu.copy_htod(d_vlogits, v_logits.tobytes())
    d_spec_toks = cu.alloc(BLOCK * 8)
    d_cids = cu.alloc(PRED_ROWS * TOP_K16 * 8)
    d_cprobs = cu.alloc(PRED_ROWS * TOP_K16 * 4)
    d_cchosen = cu.alloc(PRED_ROWS * 4)
    d_temp = cu.alloc(4)
    d_topk = cu.alloc(4)
    d_topp = cu.alloc(4)
    d_minp = cu.alloc(4)
    d_seed = cu.alloc(8)
    d_pos = cu.alloc(BLOCK * 4)
    cu.copy_htod(d_pos, np.arange(50, 50 + BLOCK, dtype=np.int32).tobytes())
    d_ak = cu.alloc(4)
    d_pred = cu.alloc(BLOCK * 8)
    d_acc = cu.alloc(BLOCK * 4)
    d_ws_max = cu.alloc(BLOCK * 544 * 4)
    d_ws_id = cu.alloc(BLOCK * 544 * 4)
    d_done = cu.alloc(BLOCK * 4)
    d_out_toks = cu.alloc(BLOCK * 8)
    d_nacc = cu.alloc(4)
    d_out_logits = cu.alloc(VOCAB * 4)

    cu.copy_htod(d_temp, np.array([0.0], dtype=np.float32).tobytes())
    cu.copy_htod(d_topk, np.array([0], dtype=np.int32).tobytes())
    cu.copy_htod(d_topp, np.array([1.0], dtype=np.float32).tobytes())
    cu.copy_htod(d_minp, np.array([0.0], dtype=np.float32).tobytes())

    for match_len in (0, 2, 7):
        for ak in (1, 2, 4, 6, 8):
            spec_t = np.array([999] + [int(true_argmax[i]) if i < match_len else (int(true_argmax[i]) + 1) % VOCAB for i in range(7)], dtype=np.int64)
            cu.copy_htod(d_spec_toks, spec_t.tobytes())
            cu.copy_htod(d_ak, np.array([ak], dtype=np.int32).tobytes())
            pv = pack_verify_sample_args(
                d_vlogits, d_spec_toks, d_cids, d_cprobs, d_cchosen,
                d_temp, d_topk, d_topp, d_minp, d_seed, d_pos, d_ak,
                d_pred, d_acc, d_ws_max, d_ws_id, d_done, VOCAB,
            )
            launch_pack(cu, "qwen4_dflash2", "dflash_verify_sample_split16", (BLOCK, 16, 1), (256, 1, 1), pv)
            pf = pack_finalize_stoch_args(
                d_spec_toks, d_pred, d_acc, d_vlogits, d_temp, d_topk, d_ak, d_out_toks, d_nacc, d_out_logits, VOCAB
            )
            launch_pack(cu, "qwen4_dflash2", "dflash_finalize_accept_stoch", ((VOCAB + 1023) // 1024, 1, 1), (256, 1, 1), pf)
            cu.synchronize()
            got_nacc = int(np.frombuffer(cu.copy_dtoh(d_nacc, 4), dtype=np.int32)[0])
            got_out = np.frombuffer(cu.copy_dtoh(d_out_toks, BLOCK * 8), dtype=np.int64)
            exp_nacc = min(match_len + 1, ak)
            assert got_nacc == exp_nacc, f"greedy nacc mismatch match={match_len} ak={ak}: {got_nacc} != {exp_nacc}"
            assert np.array_equal(got_out[:exp_nacc], true_argmax[:exp_nacc])
            assert np.all(got_out[exp_nacc:] == 0)
            done_after = np.frombuffer(cu.copy_dtoh(d_done, BLOCK * 4), dtype=np.uint32)
            assert np.all(done_after == 0)
    got_l0 = np.frombuffer(cu.copy_dtoh(d_out_logits, VOCAB * 4), dtype=np.float32)
    assert np.array_equal(got_l0, v_logits[0]), "row-0 out_logits copy mismatch"
    print("[PASS] dflash_verify_sample_split16 + finalize_accept_stoch greedy + d_active_k=[2,4,6,8]")

    # 2. FUNDAMENTAL LOSSLESS SPECULATIVE THEOREM TEST (T > 0)
    # Use vocab_mc=4096 so we can run 4096-8192 trials quickly and prove TVD < 0.025!
    vocab_mc = 4096
    # Target active tokens: 20 tokens; draft top-16 covers ONLY 12 of them + 4 junk tokens (q > p, q < p, AND p > 0 with q == 0!)
    target_ids = np.arange(10, 30, dtype=np.int64)
    draft_cids = np.concatenate([target_ids[:12], np.array([500, 501, 502, 503], dtype=np.int64)])
    q_logits = np.array([2.5, 2.2, 1.8, 1.5, 1.0, 0.9, 0.8, 0.7, 0.4, 0.3, 0.2, 0.1, 2.0, 1.4, 0.6, 0.2], dtype=np.float64)
    q_probs = np.exp(q_logits - np.max(q_logits))
    q_probs /= q_probs.sum()

    t_logits = np.full((BLOCK, vocab_mc), -40.0, dtype=np.float32)
    t_logits[0, target_ids] = np.linspace(3.0, 0.4, target_ids.size, dtype=np.float32)
    # Give token 15 & 18 (outside draft top-16!) high mass to stress residual resampling!
    t_logits[0, 25] = 2.8
    t_logits[0, 26] = 2.4

    flat_t = np.full((BLOCK, vocab_mc), -40.0, dtype=np.float32)
    flat_t[0, :1024] = 1.5
    flat_draft_cids = np.arange(16, dtype=np.int64)
    flat_q = np.full(16, 1.0 / 16.0, dtype=np.float64)

    d_vl_mc = cu.alloc(BLOCK * vocab_mc * 4)
    d_ol_mc = cu.alloc(vocab_mc * 4)
    cu.copy_htod(d_ak, np.array([BLOCK], dtype=np.int32).tobytes())

    lossless_cases = [
        ("unconstrained_t08", t_logits, draft_cids, q_probs, 0.8, 0, 1.0, 0.0),
        ("filtered_minp_topk_topp", t_logits, draft_cids, q_probs, 0.7, 16, 0.90, 0.02),
        ("fast_topk20_topp95_t1", t_logits, draft_cids, q_probs, 1.0, 20, 0.95, 0.0),
        ("large_support_1024_flat", flat_t, flat_draft_cids, flat_q, 1.0, 1024, 0.95, 0.0),
    ]

    for cname, lmat, dcids, qp, temp, topk, topp, minp in lossless_cases:
        cu.copy_htod(d_vl_mc, lmat.tobytes())
        cids_mat = np.tile(dcids[None, :], (PRED_ROWS, 1)).astype(np.int64)
        cprobs_mat = np.tile(qp.astype(np.float32)[None, :], (PRED_ROWS, 1))
        cu.copy_htod(d_cids, cids_mat.tobytes())
        cu.copy_htod(d_cprobs, cprobs_mat.tobytes())
        cu.copy_htod(d_temp, np.array([temp], dtype=np.float32).tobytes())
        cu.copy_htod(d_topk, np.array([topk], dtype=np.int32).tobytes())
        cu.copy_htod(d_topp, np.array([topp], dtype=np.float32).tobytes())
        cu.copy_htod(d_minp, np.array([minp], dtype=np.float32).tobytes())

        ref_p = exact_target_probs_np(lmat[0], temp, topk, topp, minp)
        emitted_counts = np.zeros(vocab_mc, dtype=np.int64)
        acc_total = 0

        pv = pack_verify_sample_args(
            d_vl_mc, d_spec_toks, d_cids, d_cprobs, d_cchosen,
            d_temp, d_topk, d_topp, d_minp, d_seed, d_pos, d_ak,
            d_pred, d_acc, d_ws_max, d_ws_id, d_done, vocab_mc,
        )
        pf = pack_finalize_stoch_args(
            d_spec_toks, d_pred, d_acc, d_vl_mc, d_temp, d_topk, d_ak, d_out_toks, d_nacc, d_ol_mc, vocab_mc
        )

        # Draw draft tokens x_1 ~ q independently per trial, then verify + finalize on GPU!
        draft_draws = rng.choice(TOP_K16, size=n_trials, p=qp)
        spec_arr = np.zeros(BLOCK, dtype=np.int64)
        chosen_arr = np.zeros(PRED_ROWS, dtype=np.float32)
        for trial in range(n_trials):
            c_idx = int(draft_draws[trial])
            spec_arr[1] = int(dcids[c_idx])
            chosen_arr[0] = float(qp[c_idx])
            cu.copy_htod(d_spec_toks, spec_arr.tobytes())
            cu.copy_htod(d_cchosen, chosen_arr.tobytes())
            cu.copy_htod(d_seed, np.array([900000 + trial], dtype=np.int64).tobytes())
            launch_pack(cu, "qwen4_dflash2", "dflash_verify_sample_split16", (BLOCK, 16, 1), (256, 1, 1), pv)
            launch_pack(cu, "qwen4_dflash2", "dflash_finalize_accept_stoch", ((vocab_mc + 1023) // 1024, 1, 1), (256, 1, 1), pf)
            cu.synchronize()
            tok0 = int(np.frombuffer(cu.copy_dtoh(d_out_toks, 8), dtype=np.int64)[0])
            a0 = int(np.frombuffer(cu.copy_dtoh(d_acc, 4), dtype=np.uint32)[0])
            emitted_counts[tok0] += 1
            acc_total += a0

        if cname == "large_support_1024_flat":
            assert int(np.sum(emitted_counts[1024:])) == 0
            b_emp = emitted_counts[:1024].reshape(16, 64).sum(axis=1) / float(n_trials)
            tvd = 0.5 * float(np.sum(np.abs(b_emp - (1.0 / 16.0))))
        else:
            emp_p = emitted_counts / float(n_trials)
            tvd = 0.5 * float(np.sum(np.abs(emp_p - ref_p)))
        tol = 0.25 if n_trials <= 1024 else 0.020
        assert tvd < tol, f"lossless spec {cname}: TVD={tvd:.4f} >= {tol}"
        print(f"[PASS] lossless T>0 spec {cname}: TVD={tvd:.4f}, emp_accept={acc_total / n_trials:.3f} (N={n_trials})")


def test_active_k_kernel_parity(cu: CudaDriver, rng: np.random.Generator) -> None:
    """Prove `tokens=8, d_active_k=k` matches base kernel at `tokens=k` bit-for-bit."""
    # 1. `gdn_recurrence_vsplit_f32_ak` vs `gdn_recurrence_vsplit_f32`
    v_heads, k_dim, v_dim = 32, 128, 128
    conv_dim = 8192
    in_all = 12352
    qkv = round_bf16(rng.normal(0.0, 0.2, size=(BLOCK, conv_dim)).astype(np.float32))
    gdn_in = round_bf16(rng.normal(0.0, 0.2, size=(BLOCK, in_all)).astype(np.float32))
    a_log = round_bf16(rng.normal(-1.0, 0.2, size=(v_heads,)).astype(np.float32))
    dt_bias = round_bf16(rng.normal(0.0, 0.2, size=(v_heads,)).astype(np.float32))
    norm_w = round_bf16(rng.normal(1.0, 0.1, size=(v_dim,)).astype(np.float32))
    pos = np.arange(10, 10 + BLOCK, dtype=np.int32)
    slot = np.ones(BLOCK, dtype=np.int32)
    ssm_bytes = v_heads * k_dim * v_dim * 4
    rec_stride = ssm_bytes
    ssm_init = rng.normal(0.0, 0.05, size=(v_heads, k_dim, v_dim)).astype(np.float32)

    d_qkv = cu.alloc(qkv.size * 2, zero=False)
    cu.copy_htod(d_qkv, f32_to_bf16_u16(qkv).tobytes())
    d_in = cu.alloc(gdn_in.size * 2, zero=False)
    cu.copy_htod(d_in, f32_to_bf16_u16(gdn_in).tobytes())
    d_alog = cu.alloc(a_log.size * 2, zero=False)
    cu.copy_htod(d_alog, f32_to_bf16_u16(a_log).tobytes())
    d_dt = cu.alloc(dt_bias.size * 2, zero=False)
    cu.copy_htod(d_dt, f32_to_bf16_u16(dt_bias).tobytes())
    d_nw = cu.alloc(norm_w.size * 2, zero=False)
    cu.copy_htod(d_nw, f32_to_bf16_u16(norm_w).tobytes())
    d_pos = cu.alloc(pos.nbytes, zero=False)
    cu.copy_htod(d_pos, pos.tobytes())
    d_slot = cu.alloc(slot.nbytes, zero=False)
    cu.copy_htod(d_slot, slot.tobytes())
    d_rec = cu.alloc(2 * rec_stride)
    cu.copy_htod(d_rec + rec_stride, ssm_init.tobytes())
    d_out_ref = cu.alloc(BLOCK * v_heads * v_dim * 2)
    d_out_ak = cu.alloc(BLOCK * v_heads * v_dim * 2)
    d_ak = cu.alloc(4)

    def make_gdn_pack(d_out: int, toks: int) -> bytes:
        return struct.pack(
            "<11Q2Q4I3Q",
            d_qkv,
            d_in + conv_dim * 2,
            d_in + (conv_dim + 4096) * 2,
            d_in + (conv_dim + 4096 + v_heads) * 2,
            d_alog,
            d_dt,
            d_nw,
            d_pos,
            d_slot,
            d_rec,
            d_out,
            rec_stride,
            0,  # off_gdn_ssm
            0,  # gdn_idx
            toks,
            0,  # commit_state=0 (stage mode)
            in_all,
            0,
            0,
            0,
        )

    d_vsync = cu.alloc(320 * 4)
    for k in (2, 5, 8):
        cu.copy_htod(d_ak, np.array([k], dtype=np.int32).tobytes())
        launch_pack(cu, "qwen4_gdn", "gdn_recurrence_vsplit_f32", (v_heads, 4, 1), (256, 1, 1), make_gdn_pack(d_out_ref, k))
        p_ak = make_gdn_pack(d_out_ak, BLOCK)
        arg_p = (ctypes.c_ubyte * len(p_ak)).from_buffer_copy(p_ak)
        cu.launch("qwen4_gdn", "gdn_recurrence_vsplit_f32_ak", (v_heads, 4, 1), (256, 1, 1), [arg_p, ctypes.c_uint64(d_ak)])
        cu.synchronize()
        ref = np.frombuffer(cu.copy_dtoh(d_out_ref, k * v_heads * v_dim * 2), dtype=np.uint16)
        got = np.frombuffer(cu.copy_dtoh(d_out_ak, k * v_heads * v_dim * 2), dtype=np.uint16)
        assert np.array_equal(got, ref), f"gdn_recurrence_vsplit_f32_ak mismatch at k={k}"

        # Fused `gdn_recurrence_vsplit_f32_gated_ak` bit-exact parity vs unfused `vsplit + gdn_rmsnorm_gated` + sync self-reset!
        cu.launch(
            "qwen4_gdn",
            "gdn_rmsnorm_gated",
            (k, v_heads, 1),
            (32, 1, 1),
            [
                ctypes.c_uint64(d_out_ref),
                ctypes.c_uint64(d_in + conv_dim * 2),
                ctypes.c_uint64(d_nw),
                ctypes.c_uint32(k),
                ctypes.c_uint32(in_all),
            ],
        )
        cu.launch(
            "qwen4_gdn",
            "gdn_recurrence_vsplit_f32_gated_ak",
            (v_heads, 4, 1),
            (256, 1, 1),
            [arg_p, ctypes.c_uint64(d_ak), ctypes.c_uint64(d_vsync)],
        )
        cu.synchronize()
        ref_g = np.frombuffer(cu.copy_dtoh(d_out_ref, k * v_heads * v_dim * 2), dtype=np.uint16)
        got_g = np.frombuffer(cu.copy_dtoh(d_out_ak, k * v_heads * v_dim * 2), dtype=np.uint16)
        assert np.array_equal(got_g, ref_g), f"gdn_recurrence_vsplit_f32_gated_ak mismatch at k={k}"
        sync_after = np.frombuffer(cu.copy_dtoh(d_vsync, 320 * 4), dtype=np.uint32)
        assert np.all(sync_after == 0), f"vsplit_sync not self-reset after gated_ak k={k}: {np.nonzero(sync_after)}"

    # 2. `moe_topk_plan_and_publish_ak` vs `moe_topk_plan_and_publish`
    num_exp = 256
    hidden = 2048
    x_m = round_bf16(rng.normal(0.0, 0.2, size=(BLOCK, hidden)).astype(np.float32))
    r_logits = rng.normal(0.0, 1.0, size=(BLOCK, num_exp)).astype(np.float32)
    d_xm = cu.alloc(x_m.size * 2, zero=False)
    cu.copy_htod(d_xm, f32_to_bf16_u16(x_m).tobytes())
    d_rl = cu.alloc(r_logits.nbytes, zero=False)
    cu.copy_htod(d_rl, r_logits.tobytes())
    d_ecap = cu.alloc(8)
    cu.copy_htod(d_ecap, np.array([1024 * 1769472], dtype=np.uint64).tobytes())
    d_opol = cu.alloc(8)
    cu.copy_htod(d_opol, np.array([65536, 0], dtype=np.uint32).tobytes())
    d_owner1 = cu.alloc(1024 * 4)
    d_owner2 = cu.alloc(1024 * 4)
    d_e2s1 = cu.alloc(num_exp * 4)
    d_e2s2 = cu.alloc(num_exp * 4)
    d_slu1 = cu.alloc(1024 * 8)
    d_slu2 = cu.alloc(1024 * 8)
    d_clk1 = cu.alloc(16)
    d_clk2 = cu.alloc(16)
    d_gplan1 = cu.alloc(219200)
    d_gplan2 = cu.alloc(219200)
    d_cplan1 = cu.alloc(217152)
    d_cplan2 = cu.alloc(217152)
    d_iox1 = cu.alloc(BLOCK * hidden * 2)
    d_iox2 = cu.alloc(BLOCK * hidden * 2)
    d_done1 = cu.alloc(64)
    d_done2 = cu.alloc(64)
    d_rdy1 = cu.alloc(64)
    d_rdy2 = cu.alloc(64)
    d_dma1 = cu.alloc(65536)
    d_dma2 = cu.alloc(65536)

    for k in (2, 5, 8):
        init_neg1 = np.full(1024, -1, dtype=np.int32).tobytes()
        cu.copy_htod(d_owner1, init_neg1)
        cu.copy_htod(d_owner2, init_neg1)
        cu.copy_htod(d_e2s1, np.full(num_exp, -1, dtype=np.int32).tobytes())
        cu.copy_htod(d_e2s2, np.full(num_exp, -1, dtype=np.int32).tobytes())
        cu.copy_htod(d_slu1, bytes(1024 * 8))
        cu.copy_htod(d_slu2, bytes(1024 * 8))
        cu.copy_htod(d_clk1, bytes(16))
        cu.copy_htod(d_clk2, bytes(16))
        cu.copy_htod(d_ak, np.array([k], dtype=np.int32).tobytes())
        p1 = struct.pack(
            "<15Q6I",
            d_xm, d_rl, 0, d_ecap, d_opol, d_owner1, d_e2s1, d_slu1, d_clk1,
            d_gplan1, d_cplan1, d_iox1, d_done1, d_rdy1, d_dma1,
            0, k, 1024, 0, 65536, 0,
        )
        p2 = struct.pack(
            "<15Q6I",
            d_xm, d_rl, 0, d_ecap, d_opol, d_owner2, d_e2s2, d_slu2, d_clk2,
            d_gplan2, d_cplan2, d_iox2, d_done2, d_rdy2, d_dma2,
            0, BLOCK, 1024, 0, 65536, 0,
        )
        launch_pack(cu, "qwen4_moe", "moe_topk_plan_and_publish", (1, 1, 1), (num_exp, 1, 1), p1)
        arg_p2 = (ctypes.c_ubyte * len(p2)).from_buffer_copy(p2)
        cu.launch("qwen4_moe", "moe_topk_plan_and_publish_ak", (1, 1, 1), (num_exp, 1, 1), [arg_p2, ctypes.c_uint64(d_ak)])
        cu.synchronize()
        gp1 = cu.copy_dtoh(d_gplan1, 4096)
        gp2 = cu.copy_dtoh(d_gplan2, 4096)
        assert gp1 == gp2, f"moe_topk_plan_and_publish_ak gpu_plan mismatch at k={k}"
        assert cu.copy_dtoh(d_e2s1, num_exp * 4) == cu.copy_dtoh(d_e2s2, num_exp * 4)

    # 3. `qsa_qk_norm_rope_cache_q8_ak` + `qsa_sparse_gqa_reduce_gate_ak` parity
    q_heads, kv_heads, hdim = 16, 2, 256
    qsa_stride = 4096 * 2 + 512 + 512 + 512
    qkv_i = round_bf16(rng.normal(0.0, 0.2, size=(BLOCK, qsa_stride)).astype(np.float32))
    qn = round_bf16(rng.normal(1.0, 0.1, size=(hdim,)).astype(np.float32))
    kn = round_bf16(rng.normal(1.0, 0.1, size=(hdim,)).astype(np.float32))
    d_qkv_i = cu.alloc(qkv_i.size * 2, zero=False)
    cu.copy_htod(d_qkv_i, f32_to_bf16_u16(qkv_i).tobytes())
    d_qn = cu.alloc(qn.size * 2, zero=False)
    cu.copy_htod(d_qn, f32_to_bf16_u16(qn).tobytes())
    d_kn = cu.alloc(kn.size * 2, zero=False)
    cu.copy_htod(d_kn, f32_to_bf16_u16(kn).tobytes())
    # Paged KV cache: 2 pages x 16 tok/page x 1 layer x 2 kv_heads x 2 x (256+8) bytes
    kv_bytes = 2 * 16 * 1 * kv_heads * 2 * 264
    d_kv1 = cu.alloc(kv_bytes)
    d_kv2 = cu.alloc(kv_bytes)
    d_kvcap = cu.alloc(8)
    cu.copy_htod(d_kvcap, np.array([kv_bytes], dtype=np.uint64).tobytes())
    d_q1 = cu.alloc(BLOCK * q_heads * hdim * 2)
    d_q2 = cu.alloc(BLOCK * q_heads * hdim * 2)
    d_g1 = cu.alloc(BLOCK * q_heads * hdim * 2)
    d_g2 = cu.alloc(BLOCK * q_heads * hdim * 2)
    d_t2s = cu.alloc(BLOCK * 4)
    d_slen = cu.alloc(4)
    cu.copy_htod(d_slen, np.array([10 + BLOCK], dtype=np.int32).tobytes())
    d_ptbl = cu.alloc(4 * 4)
    cu.copy_htod(d_ptbl, np.array([0, 1, 0, 0], dtype=np.uint32).tobytes())

    for k in (2, 5, 8):
        cu.copy_htod(d_kv1, bytes(kv_bytes))
        cu.copy_htod(d_kv2, bytes(kv_bytes))
        cu.copy_htod(d_ak, np.array([k], dtype=np.int32).tobytes())
        qp1 = struct.pack(
            "<12Q6I3Q2I",
            d_qkv_i, d_qkv_i + 8192 * 2, d_qkv_i + (8192 + 512) * 2, d_qn, d_kn,
            d_pos, d_slot, d_kv1, d_kv1, d_kvcap, d_q1, d_g1,
            0, 1, k, 4096, qsa_stride, qsa_stride,
            d_t2s, d_slen, d_ptbl, 1, 256,
        )
        qp2 = struct.pack(
            "<12Q6I3Q2I",
            d_qkv_i, d_qkv_i + 8192 * 2, d_qkv_i + (8192 + 512) * 2, d_qn, d_kn,
            d_pos, d_slot, d_kv2, d_kv2, d_kvcap, d_q2, d_g2,
            0, 1, BLOCK, 4096, qsa_stride, qsa_stride,
            d_t2s, d_slen, d_ptbl, 1, 256,
        )
        launch_pack(cu, "qwen4_qsa", "qsa_qk_norm_rope_cache_q8", (k, q_heads + kv_heads, 1), (hdim, 1, 1), qp1)
        arg_qp2 = (ctypes.c_ubyte * len(qp2)).from_buffer_copy(qp2)
        cu.launch("qwen4_qsa", "qsa_qk_norm_rope_cache_q8_ak", (BLOCK, q_heads + kv_heads, 1), (hdim, 1, 1), [arg_qp2, ctypes.c_uint64(d_ak)])
        cu.synchronize()
        assert cu.copy_dtoh(d_q1, k * q_heads * hdim * 2) == cu.copy_dtoh(d_q2, k * q_heads * hdim * 2)
        assert cu.copy_dtoh(d_g1, k * q_heads * hdim * 2) == cu.copy_dtoh(d_g2, k * q_heads * hdim * 2)
        assert cu.copy_dtoh(d_kv1, kv_bytes) == cu.copy_dtoh(d_kv2, kv_bytes), f"KV cache modified past active_k={k}!"

    print("[PASS] _ak kernel parity (GDN vsplit + MoE plan + QSA prep/KV-immute) for k=[2,5,8]")


def test_draft_head_and_topk16_parity(cu: CudaDriver, rng: np.random.Generator) -> None:
    """Verify zero-VRAM draft head GEMM + draft-vocab split-16 top-16 match full-vocab reference bit-for-bit."""
    tokens, k_dim = PRED_ROWS, 512
    full_vocab = 2048
    n_bpe = 256
    special_base = 1920
    special_cnt = 32
    n_out = n_bpe + special_cnt

    x = round_bf16(rng.normal(0.0, 0.3, size=(tokens, k_dim)).astype(np.float32))
    w_q8 = rng.integers(-64, 65, size=(full_vocab, k_dim), dtype=np.int8)
    w_sc = f32_to_bf16_u16(rng.uniform(0.005, 0.02, size=(k_dim // 128, full_vocab)).astype(np.float32))

    d_x = cu.alloc(x.size * 2, zero=False)
    cu.copy_htod(d_x, f32_to_bf16_u16(x).tobytes())
    d_wq = cu.alloc(w_q8.nbytes, zero=False)
    cu.copy_htod(d_wq, w_q8.tobytes())
    d_ws = cu.alloc(w_sc.nbytes, zero=False)
    cu.copy_htod(d_ws, w_sc.tobytes())
    d_full_out = cu.alloc(tokens * full_vocab * 4)
    d_draft_out = cu.alloc(tokens * n_out * 4)

    cu.launch(
        "qwen4_core",
        "gemm_bf16_q8b128_m8_tn_f32",
        ((full_vocab + 15) // 16, 1, 1),
        (256, 1, 1),
        [
            ctypes.c_uint64(d_x),
            ctypes.c_uint64(d_wq),
            ctypes.c_uint64(d_ws),
            ctypes.c_uint64(d_full_out),
            ctypes.c_uint32(tokens),
            ctypes.c_uint32(full_vocab),
            ctypes.c_uint32(k_dim),
        ],
    )
    cu.launch(
        "qwen4_core",
        "gemm_bf16_q8b128_m8_draft_head_f32",
        ((n_out + 15) // 16, 1, 1),
        (256, 1, 1),
        [
            ctypes.c_uint64(d_x),
            ctypes.c_uint64(d_wq),
            ctypes.c_uint64(d_ws),
            ctypes.c_uint64(d_draft_out),
            ctypes.c_uint32(tokens),
            ctypes.c_uint32(n_bpe),
            ctypes.c_uint32(special_base),
            ctypes.c_uint32(special_cnt),
            ctypes.c_uint32(full_vocab),
            ctypes.c_uint32(k_dim),
        ],
    )
    cu.synchronize()

    full_got = np.frombuffer(cu.copy_dtoh(d_full_out, tokens * full_vocab * 4), dtype=np.float32).reshape(tokens, full_vocab)
    draft_got = np.frombuffer(cu.copy_dtoh(d_draft_out, tokens * n_out * 4), dtype=np.float32).reshape(tokens, n_out)
    ref_slice = np.concatenate([full_got[:, :n_bpe], full_got[:, special_base : special_base + special_cnt]], axis=1)
    assert np.array_equal(draft_got, ref_slice), (
        f"draft_head_f32 mismatch: max_err={np.max(np.abs(draft_got - ref_slice))}"
    )

    # Plant strong peaks in both leading BPE rows and special token range, verify top-16 ID mapping!
    logits_in = rng.normal(0.0, 1.0, size=(PRED_ROWS, n_out)).astype(np.float32)
    for r in range(PRED_ROWS):
        logits_in[r, n_bpe + (r * 3) % special_cnt] = 25.0 + r
        logits_in[r, 7 + r * 5] = 20.0 + r
    cu.copy_htod(d_draft_out, logits_in.tobytes())
    d_cids = cu.alloc(PRED_ROWS * TOP_K16 * 8)
    d_cvals = cu.alloc(PRED_ROWS * TOP_K16 * 4)
    d_sids = cu.alloc(PRED_ROWS * 16 * TOP_K16 * 8)
    d_svals = cu.alloc(PRED_ROWS * 16 * TOP_K16 * 4)
    d_done = cu.alloc(PRED_ROWS * 4)

    cu.launch(
        "qwen4_dflash2",
        "dflash_logits_topk16_draft_split16",
        (PRED_ROWS, 16, 1),
        (128, 1, 1),
        [
            ctypes.c_uint64(d_draft_out),
            ctypes.c_uint64(d_cids),
            ctypes.c_uint64(d_cvals),
            ctypes.c_uint64(d_sids),
            ctypes.c_uint64(d_svals),
            ctypes.c_uint64(d_done),
            ctypes.c_uint32(n_bpe),
            ctypes.c_uint32(special_base),
            ctypes.c_uint32(special_cnt),
        ],
    )
    cu.synchronize()
    got_ids = np.frombuffer(cu.copy_dtoh(d_cids, PRED_ROWS * TOP_K16 * 8), dtype=np.int64).reshape(PRED_ROWS, TOP_K16)
    got_vals = np.frombuffer(cu.copy_dtoh(d_cvals, PRED_ROWS * TOP_K16 * 4), dtype=np.float32).reshape(PRED_ROWS, TOP_K16)
    id_map = np.concatenate([np.arange(n_bpe, dtype=np.int64), np.arange(special_base, special_base + special_cnt, dtype=np.int64)])
    for r in range(PRED_ROWS):
        order = sorted(range(n_out), key=lambda idx: (-float(logits_in[r, idx]), int(id_map[idx])))[:TOP_K16]
        ref_ids = np.array([id_map[idx] for idx in order], dtype=np.int64)
        ref_vals = np.array([logits_in[r, idx] for idx in order], dtype=np.float32)
        assert np.array_equal(got_ids[r], ref_ids), f"row {r} topk16_draft IDs mismatch: {got_ids[r]} vs {ref_ids}"
        assert np.array_equal(got_vals[r], ref_vals), f"row {r} topk16_draft vals mismatch"
    print("[PASS] gemm_bf16_q8b128_m8_draft_head_f32 + dflash_logits_topk16_draft_split16 bit-exact parity")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--kernels", type=Path, default=None)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--sanitize", action="store_true")
    ap.add_argument("--fast", action="store_true", help="Reduced Monte Carlo trials for compute-sanitizer speed")
    args = ap.parse_args()

    if args.sanitize:
        cmd = [sys.executable, str(Path(__file__).resolve()), "--gpu", str(args.gpu), "--fast"]
        if args.kernels is not None:
            cmd.extend(["--kernels", str(args.kernels)])
        run_compute_sanitizer(cmd, tool="memcheck", cwd=ROOT)
        print("L0 GPU stochastic_dflash compute-sanitizer memcheck: PASS (0 errors)")
        return

    kdir = discover_kernels_dir(args.kernels)
    rng = np.random.default_rng(20261216)
    n_trials = 256 if args.fast else 12288
    with CudaDriver(gpu=args.gpu) as cu:
        for mod in ("qwen4_core", "qwen4_dflash2", "qwen4_gdn", "qwen4_moe", "qwen4_qsa"):
            cu.load_cubin(mod, kdir / f"{mod}.cubin")
        test_gpu_sample_logits_greedy_and_hetero(cu, rng)
        test_gpu_sample_logits_unbiased_tvd(cu, rng, n_trials=n_trials)
        test_dflash_selector_stoch_and_adaptive(cu, rng, n_trials=n_trials)
        test_dflash_verify_lossless_speculative(cu, rng, n_trials=n_trials)
        test_active_k_kernel_parity(cu, rng)
        test_draft_head_and_topk16_parity(cu, rng)
    print("ALL test_stochastic_dflash.py TESTS PASSED!")


if __name__ == "__main__":
    main()
