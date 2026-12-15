"""L0 unit tests verifying exact B>1 (B=2, B=4) multi-sequence concurrency parity vs B=1.

Covers every stateful per-sequence GPU kernel with permuted slot IDs ([3, 1, 4, 2]),
heterogeneous positions (mixed dense <=2051 and sparse >2051 in the same batch),
shuffled non-contiguous page tables with shared CoW prefix page 0, and dual-tier
VRAM + host KV/indexer spill:
  - PLE n-gram hashing (`ple_prepare_nvme_req`) & dilated conv (`ple_dilated_conv_add`)
  - GDN causal conv1d (`gdn_conv1d_silu`) & fused decode recurrence (`gdn_recurrence_decode_f32`)
  - QSA Q8_0 KV write (`qsa_qk_norm_rope_cache_q8`), FP8 indexer update/score/topk
    (`qsa_indexer_update_k_fp8`, `qsa_indexer_score_split_fp8`, `qsa_indexer_radix_topk`),
    and split-K MMA attention (`qsa_sparse_gqa_attn_mma_q8` + `qsa_sparse_gqa_reduce`)
  - DFlash2 context KV ring writer (`dflash_ctx_kv_store`)
"""

from __future__ import annotations

import ctypes
from pathlib import Path
import struct
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))

from harness import CudaDriver  # noqa: E402
from test_qwen4_ops import (  # noqa: E402
    f32_to_bf16_u16,
    launch_pack,
    round_bf16,
)

HC_HIDDEN = 8192
GDN_CONV_DIM = 8192
GDN_V_DIM = 4096
GDN_V_HEADS = 32
QSA_KV_HEADS = 2
QSA_HEAD_DIM = 256
QSA_PAGE_TOKS = 16
QSA_IDX_DIM = 128
QSA_Q8_HALF_PAGE_BYTES = 8192 + 512  # 8,704 B (16*2*256 i8 + 16*2*8 fp16 scales)
QSA_Q8_LAYER_PAGE_BYTES = 2 * QSA_Q8_HALF_PAGE_BYTES  # 17,408 B
QSA_FP8_IDX_LAYER_PAGE_BYTES = 4 * QSA_IDX_DIM + 4 * 4  # 528 B


def _load_all_cubins(cu: CudaDriver) -> None:
    arch = "sm_89"
    out_dir = ROOT / "artifacts" / "kernels" / f"{arch}-avx512_vnni"
    for mod in ("qwen4_core", "qwen4_gdn", "qwen4_qsa", "qwen4_dflash2"):
        cu.load_cubin(mod, out_dir / f"{mod}.cubin")


def test_multiseq_ple_gdn_dflash_parity() -> None:
    """Prove B=2 and B=4 batched PLE, GDN, and DFlash2 KV updates are bit-exact vs B=1."""
    cu = CudaDriver()
    try:
        _load_all_cubins(cu)
        rng = np.random.default_rng(2026)

        num_slots = 5  # slots 0..4 (0 = immutable null slot, 1..4 = live sequences)
        off_ple_ngram = 0
        off_ple_conv = 64
        off_gdn_conv = off_ple_conv + 9 * HC_HIDDEN * 2
        off_gdn_ssm = off_gdn_conv + 3 * GDN_CONV_DIM * 2
        off_dflash_kv = off_gdn_ssm + GDN_V_HEADS * 128 * 128 * 4
        rec_slot_stride = off_dflash_kv + 2048 * 2 * 256 * 2

        init_rec = rng.normal(0.0, 0.05, size=(num_slots, rec_slot_stride // 4)).astype(np.float32).tobytes()
        # Keep ple_ngram realistic token IDs for every slot.
        init_rec_ba = bytearray(init_rec)
        for sl in range(num_slots):
            base = sl * rec_slot_stride + off_ple_ngram
            struct.pack_into("<qq", init_rec_ba, base, 1000 + sl * 17, 2000 + sl * 29)
        init_rec_bytes = bytes(init_rec_ba)

        # Shared weights across B=1 reference and B=2/B=4 batched runs.
        ple_mult = np.array([1000003, 1000033, 1000037], dtype=np.int64)
        ple_vocabs = np.full((16,), 65536, dtype=np.int64)
        ple_offsets = np.arange(16, dtype=np.int64) * 65536
        ple_conv_w = round_bf16(rng.normal(0.0, 0.2, size=(HC_HIDDEN, 4)).astype(np.float32))
        gdn_conv_w = round_bf16(rng.normal(0.0, 0.2, size=(GDN_CONV_DIM, 4)).astype(np.float32))
        gdn_a_log = round_bf16(rng.normal(-1.0, 0.3, size=(GDN_V_HEADS,)).astype(np.float32))
        gdn_dt_bias = round_bf16(rng.normal(0.0, 0.2, size=(GDN_V_HEADS,)).astype(np.float32))
        gdn_norm_w = round_bf16(rng.normal(0.8, 0.1, size=(128,)).astype(np.float32))
        df_k_norm_w = round_bf16(rng.normal(0.1, 0.1, size=(128,)).astype(np.float32))

        d_ple_mult = cu.alloc(ple_mult.nbytes)
        d_ple_vocabs = cu.alloc(ple_vocabs.nbytes)
        d_ple_offsets = cu.alloc(ple_offsets.nbytes)
        d_ple_conv_w = cu.alloc(ple_conv_w.size * 2)
        d_gdn_conv_w = cu.alloc(gdn_conv_w.size * 2)
        d_gdn_a_log = cu.alloc(gdn_a_log.size * 2)
        d_gdn_dt_bias = cu.alloc(gdn_dt_bias.size * 2)
        d_gdn_norm_w = cu.alloc(gdn_norm_w.size * 2)
        d_df_knw = cu.alloc(df_k_norm_w.size * 2)
        cu.copy_htod(d_ple_mult, ple_mult.tobytes())
        cu.copy_htod(d_ple_vocabs, ple_vocabs.tobytes())
        cu.copy_htod(d_ple_offsets, ple_offsets.tobytes())
        cu.copy_htod(d_ple_conv_w, f32_to_bf16_u16(ple_conv_w).tobytes())
        cu.copy_htod(d_gdn_conv_w, f32_to_bf16_u16(gdn_conv_w).tobytes())
        cu.copy_htod(d_gdn_a_log, f32_to_bf16_u16(gdn_a_log).tobytes())
        cu.copy_htod(d_gdn_dt_bias, f32_to_bf16_u16(gdn_dt_bias).tobytes())
        cu.copy_htod(d_gdn_norm_w, f32_to_bf16_u16(gdn_norm_w).tobytes())
        cu.copy_htod(d_df_knw, f32_to_bf16_u16(df_k_norm_w).tobytes())

        d_rec_ref = cu.alloc(len(init_rec_bytes))
        d_rec_bat = cu.alloc(len(init_rec_bytes))

        for batch_size, slots, start_pos in (
            (2, [4, 2], [0, 17]),
            (4, [3, 1, 4, 2], [5, 19, 0, 42]),
        ):
            cu.copy_htod(d_rec_ref, init_rec_bytes)
            cu.copy_htod(d_rec_bat, init_rec_bytes)

            # Run 3 consecutive decode steps to verify state evolution & cross-step isolation.
            for step in range(3):
                toks = np.array([101 + step * 13 + s * 37 for s in range(batch_size)], dtype=np.int64)
                pos = np.array([start_pos[s] + step for s in range(batch_size)], dtype=np.int32)
                slot_arr = np.array(slots, dtype=np.int32)
                t2s = np.arange(batch_size, dtype=np.int32)
                cu_seq = np.arange(batch_size + 1, dtype=np.int32)

                ple_gv = round_bf16(rng.normal(0.0, 0.3, size=(batch_size, HC_HIDDEN)).astype(np.float32))
                ple_gvn = round_bf16(rng.normal(0.0, 0.3, size=(batch_size, HC_HIDDEN)).astype(np.float32))
                h_init = round_bf16(rng.normal(0.0, 0.2, size=(batch_size, HC_HIDDEN)).astype(np.float32))
                gdn_in = round_bf16(rng.normal(0.0, 0.25, size=(batch_size, 12352)).astype(np.float32))
                df_kv = round_bf16(rng.normal(0.0, 0.3, size=(batch_size, 512)).astype(np.float32))

                # --- Reference: batch_size separate B=1 launches ---
                ref_ple_reqs = []
                ref_h_rows = []
                ref_gdn_rows = []
                for s in range(batch_size):
                    d_tok1 = cu.alloc(8)
                    d_pos1 = cu.alloc(4)
                    d_sl1 = cu.alloc(4)
                    d_req1 = cu.alloc((1 + 16) * 8)
                    d_done1 = cu.alloc(8)
                    d_rdy1 = cu.alloc(8)
                    d_gv1 = cu.alloc(HC_HIDDEN * 2)
                    d_gvn1 = cu.alloc(HC_HIDDEN * 2)
                    d_h1 = cu.alloc(HC_HIDDEN * 2)
                    d_gin1 = cu.alloc(12352 * 2)
                    d_gconv1 = cu.alloc(GDN_CONV_DIM * 2)
                    d_gout1 = cu.alloc(GDN_V_DIM * 2)
                    d_dfkv1 = cu.alloc(512 * 2)

                    cu.copy_htod(d_tok1, toks[s : s + 1].tobytes())
                    cu.copy_htod(d_pos1, pos[s : s + 1].tobytes())
                    cu.copy_htod(d_sl1, slot_arr[s : s + 1].tobytes())
                    cu.copy_htod(d_gv1, f32_to_bf16_u16(ple_gv[s]).tobytes())
                    cu.copy_htod(d_gvn1, f32_to_bf16_u16(ple_gvn[s]).tobytes())
                    cu.copy_htod(d_h1, f32_to_bf16_u16(h_init[s]).tobytes())
                    cu.copy_htod(d_gin1, f32_to_bf16_u16(gdn_in[s]).tobytes())
                    cu.copy_htod(d_dfkv1, f32_to_bf16_u16(df_kv[s]).tobytes())

                    launch_pack(
                        cu,
                        "qwen4_core",
                        "ple_prepare_nvme_req",
                        (1, 1, 1),
                        (256, 1, 1),
                        struct.pack(
                            "<QQQQQQQQQQQQIIQII",
                            d_tok1, d_pos1, d_sl1, d_rec_ref, d_ple_mult, d_ple_vocabs, d_ple_offsets,
                            d_req1, d_done1, d_rdy1, rec_slot_stride, off_ple_ngram, 1, 1, 0, 1, 0,
                        ),
                    )
                    launch_pack(
                        cu,
                        "qwen4_core",
                        "ple_dilated_conv_add",
                        (32, 1, 1),
                        (256, 1, 1),
                        struct.pack(
                            "<QQQQQQQQQIIQII",
                            d_gv1, d_gvn1, d_ple_conv_w, d_pos1, d_sl1, d_rec_ref, d_h1,
                            rec_slot_stride, off_ple_conv, 1, 1, 0, 1, 0,
                        ),
                    )
                    launch_pack(
                        cu,
                        "qwen4_gdn",
                        "gdn_conv1d_silu",
                        (128, 1, 1),
                        (64, 1, 1),
                        struct.pack(
                            "<QQQQQQQQQQQQIIIIQII",
                            d_gin1, d_gdn_conv_w, d_pos1, d_sl1, d_rec_ref, d_gconv1,
                            0, 0, 0, 0, rec_slot_stride, off_gdn_conv, 0, 1, 1, 12352, 0, 1, 0,
                        ),
                    )
                    launch_pack(
                        cu,
                        "qwen4_gdn",
                        "gdn_recurrence_f32",
                        (32, 1, 1),
                        (128, 1, 1),
                        struct.pack(
                            "<QQQQQQQQQQQQQIIIIIIQQ",
                            d_gconv1, d_gin1 + GDN_CONV_DIM * 2, d_gin1 + (GDN_CONV_DIM + GDN_V_DIM) * 2,
                            d_gin1 + (GDN_CONV_DIM + GDN_V_DIM + GDN_V_HEADS) * 2,
                            d_gdn_a_log, d_gdn_dt_bias, d_gdn_norm_w, d_pos1, d_sl1, d_rec_ref, d_gout1,
                            rec_slot_stride, off_gdn_ssm, 0, 1, 1, 12352, 12352, 1, 0, 0,
                        ),
                    )
                    launch_pack(
                        cu,
                        "qwen4_dflash2",
                        "dflash_ctx_kv_store",
                        (1, 2, 1),
                        (128, 1, 1),
                        struct.pack(
                            "<QQQQQQQQQIIIIQII",
                            d_dfkv1, d_dfkv1 + 256 * 2, d_df_knw, d_pos1, d_sl1, 0, d_rec_ref,
                            rec_slot_stride, off_dflash_kv, 0, 1, 4096, 512, 0, 1, 0,
                        ),
                    )
                    cu.synchronize()
                    req1 = np.frombuffer(cu.copy_dtoh(d_req1, (1 + 16) * 8), dtype=np.uint64)
                    ref_ple_reqs.append(req1[1:].copy())
                    ref_h_rows.append(cu.copy_dtoh(d_h1, HC_HIDDEN * 2))
                    ref_gdn_rows.append(cu.copy_dtoh(d_gout1, GDN_V_DIM * 2))

                # --- Batched: single B=batch_size launch ---
                d_tokb = cu.alloc(toks.nbytes)
                d_posb = cu.alloc(pos.nbytes)
                d_slb = cu.alloc(slot_arr.nbytes)
                d_t2s = cu.alloc(t2s.nbytes)
                d_cuseq = cu.alloc(cu_seq.nbytes)
                d_reqb = cu.alloc((1 + batch_size * 16) * 8)
                d_doneb = cu.alloc(8)
                d_rdyb = cu.alloc(8)
                d_gvb = cu.alloc(ple_gv.size * 2)
                d_gvnb = cu.alloc(ple_gvn.size * 2)
                d_hb = cu.alloc(h_init.size * 2)
                d_ginb = cu.alloc(gdn_in.size * 2)
                d_gconvb = cu.alloc(batch_size * GDN_CONV_DIM * 2)
                d_goutb = cu.alloc(batch_size * GDN_V_DIM * 2)
                d_dfkvb = cu.alloc(df_kv.size * 2)

                cu.copy_htod(d_tokb, toks.tobytes())
                cu.copy_htod(d_posb, pos.tobytes())
                cu.copy_htod(d_slb, slot_arr.tobytes())
                cu.copy_htod(d_t2s, t2s.tobytes())
                cu.copy_htod(d_cuseq, cu_seq.tobytes())
                cu.copy_htod(d_gvb, f32_to_bf16_u16(ple_gv).tobytes())
                cu.copy_htod(d_gvnb, f32_to_bf16_u16(ple_gvn).tobytes())
                cu.copy_htod(d_hb, f32_to_bf16_u16(h_init).tobytes())
                cu.copy_htod(d_ginb, f32_to_bf16_u16(gdn_in).tobytes())
                cu.copy_htod(d_dfkvb, f32_to_bf16_u16(df_kv).tobytes())

                launch_pack(
                    cu,
                    "qwen4_core",
                    "ple_prepare_nvme_req",
                    (1, 1, 1),
                    (256, 1, 1),
                    struct.pack(
                        "<QQQQQQQQQQQQIIQII",
                        d_tokb, d_posb, d_slb, d_rec_bat, d_ple_mult, d_ple_vocabs, d_ple_offsets,
                        d_reqb, d_doneb, d_rdyb, rec_slot_stride, off_ple_ngram, batch_size, 1, d_t2s, batch_size, 0,
                    ),
                )
                launch_pack(
                    cu,
                    "qwen4_core",
                    "ple_dilated_conv_add",
                    (32, batch_size, 1),
                    (256, 1, 1),
                    struct.pack(
                        "<QQQQQQQQQIIQII",
                        d_gvb, d_gvnb, d_ple_conv_w, d_posb, d_slb, d_rec_bat, d_hb,
                        rec_slot_stride, off_ple_conv, batch_size, 1, d_cuseq, batch_size, 0,
                    ),
                )
                launch_pack(
                    cu,
                    "qwen4_gdn",
                    "gdn_conv1d_silu",
                    (128, batch_size, 1),
                    (64, 1, 1),
                    struct.pack(
                        "<QQQQQQQQQQQQIIIIQII",
                        d_ginb, d_gdn_conv_w, d_posb, d_slb, d_rec_bat, d_gconvb,
                        0, 0, 0, 0, rec_slot_stride, off_gdn_conv, 0, batch_size, 1, 12352, d_cuseq, batch_size, 0,
                    ),
                )
                launch_pack(
                    cu,
                    "qwen4_gdn",
                    "gdn_recurrence_f32",
                    (32, batch_size, 1),
                    (128, 1, 1),
                    struct.pack(
                        "<QQQQQQQQQQQQQIIIIIIQQ",
                        d_gconvb, d_ginb + GDN_CONV_DIM * 2, d_ginb + (GDN_CONV_DIM + GDN_V_DIM) * 2,
                        d_ginb + (GDN_CONV_DIM + GDN_V_DIM + GDN_V_HEADS) * 2,
                        d_gdn_a_log, d_gdn_dt_bias, d_gdn_norm_w, d_posb, d_slb, d_rec_bat, d_goutb,
                        rec_slot_stride, off_gdn_ssm, 0, batch_size, 1, 12352, 12352, batch_size, d_cuseq, 0,
                    ),
                )
                launch_pack(
                    cu,
                    "qwen4_dflash2",
                    "dflash_ctx_kv_store",
                    (batch_size, 2, 1),
                    (128, 1, 1),
                    struct.pack(
                        "<QQQQQQQQQIIIIQII",
                        d_dfkvb, d_dfkvb + 256 * 2, d_df_knw, d_posb, d_slb, 0, d_rec_bat,
                        rec_slot_stride, off_dflash_kv, 0, batch_size, 4096, 512, d_t2s, batch_size, 0,
                    ),
                )
                cu.synchronize()

                got_req = np.frombuffer(cu.copy_dtoh(d_reqb, (1 + batch_size * 16) * 8), dtype=np.uint64)
                assert got_req[0] == ((128 << 32) | (batch_size * 16))
                assert np.array_equal(got_req[1:], np.concatenate(ref_ple_reqs)), (
                    f"PLE hash mismatch at B={batch_size} step={step}"
                )
                assert cu.copy_dtoh(d_hb, h_init.size * 2) == b"".join(ref_h_rows), (
                    f"PLE conv_add mismatch at B={batch_size} step={step}"
                )
                assert cu.copy_dtoh(d_goutb, batch_size * GDN_V_DIM * 2) == b"".join(ref_gdn_rows), (
                    f"GDN decode recurrence mismatch at B={batch_size} step={step}"
                )
                assert cu.copy_dtoh(d_rec_bat, len(init_rec_bytes)) == cu.copy_dtoh(d_rec_ref, len(init_rec_bytes)), (
                    f"rec_state (PLE/GDN/DFlash2) mismatch at B={batch_size} step={step}"
                )

        print("L0 multi-seq PLE/GDN/DFlash2 (B=2, B=4, permuted slots, 3 steps): PASS (bit-exact)")
    finally:
        cu.close()


def test_multiseq_qsa_mixed_dense_sparse_cow_pagetable() -> None:
    """Prove B=4 QSA with mixed dense+sparse seqs, permuted slots, CoW page 0, and VRAM/host spill == B=1."""
    cu = CudaDriver()
    try:
        _load_all_cubins(cu)
        rng = np.random.default_rng(777)

        batch_size = 4
        slots = [3, 1, 4, 2]
        # Mixed dense (<=2051) and sparse (>2051) in the SAME batch!
        positions = [18, 2115, 2199, 3]
        seq_lens = [p + 1 for p in positions]
        max_context = 4096
        max_groups = max_context // 4
        pt_stride = max_context // QSA_PAGE_TOKS  # 256 logical pages/seq

        # Build shuffled non-contiguous physical page tables where seq 0 and seq 2 SHARE CoW page 0!
        total_phys_pages = 320
        live_vram_pages = 200  # Forces pages 200..319 to live in host backing (dual-tier VRAM+host spill!)
        free_pool = list(range(1, total_phys_pages))
        rng.shuffle(free_pool)
        page_tables = np.zeros((batch_size, pt_stride), dtype=np.uint32)
        for s, slen in enumerate(seq_lens):
            n_lp = (slen + QSA_PAGE_TOKS - 1) // QSA_PAGE_TOKS
            if s in (0, 2):
                page_tables[s, 0] = 0  # Shared CoW prefix physical page 0
                for lp in range(1, n_lp):
                    page_tables[s, lp] = free_pool.pop()
            else:
                for lp in range(n_lp):
                    page_tables[s, lp] = free_pool.pop()

        # Initialize shared physical Q8_0 KV pool and FP8 indexer pool across VRAM + host tiers.
        kv_vram_init = rng.integers(0, 256, size=(live_vram_pages * QSA_Q8_LAYER_PAGE_BYTES,), dtype=np.uint8)
        kv_host_init = rng.integers(
            0, 256, size=((total_phys_pages - live_vram_pages) * QSA_Q8_LAYER_PAGE_BYTES,), dtype=np.uint8
        )
        # Keep Q8 scales well-conditioned FP16 values in [0.02, 0.12] so attention never overflows.
        for arr, npg in ((kv_vram_init, live_vram_pages), (kv_host_init, total_phys_pages - live_vram_pages)):
            pages_view = arr.reshape(npg, 2, QSA_Q8_HALF_PAGE_BYTES)
            scales_f16 = rng.uniform(0.02, 0.12, size=(npg, 2, 256)).astype(np.float16).view(np.uint8)
            pages_view[:, :, 8192:8704] = scales_f16.reshape(npg, 2, 512)

        idx_vram_init = np.zeros((live_vram_pages, QSA_FP8_IDX_LAYER_PAGE_BYTES), dtype=np.uint8)
        idx_host_init = np.zeros((total_phys_pages - live_vram_pages, QSA_FP8_IDX_LAYER_PAGE_BYTES), dtype=np.uint8)
        for arr, npg in ((idx_vram_init, live_vram_pages), (idx_host_init, total_phys_pages - live_vram_pages)):
            # Non-NaN E4M3FN codes (0x00..0x7E / 0x80..0xFE) + positive FP32 scales.
            codes = rng.integers(0, 120, size=(npg, 4 * QSA_IDX_DIM), dtype=np.uint8)
            signs = rng.integers(0, 2, size=(npg, 4 * QSA_IDX_DIM), dtype=np.uint8) << 7
            arr[:, :512] = codes | signs
            arr[:, 512:528] = rng.uniform(0.05, 0.4, size=(npg, 4)).astype(np.float32).view(np.uint8)

        # Shared rec_state for QSA indexer tail_k (5 slots x 4*128*2 bytes).
        num_slots = 5
        rec_slot_stride = 4096
        off_qsa_tail = 128
        init_rec_bytes = f32_to_bf16_u16(
            round_bf16(rng.normal(0.0, 0.2, size=(num_slots * rec_slot_stride // 2,)).astype(np.float32))
        ).tobytes()

        q_norm_w = round_bf16(rng.normal(0.1, 0.1, size=(256,)).astype(np.float32))
        k_norm_w = round_bf16(rng.normal(0.1, 0.1, size=(256,)).astype(np.float32))
        idx_knw = round_bf16(rng.normal(0.1, 0.1, size=(128,)).astype(np.float32))
        idx_qnw = round_bf16(rng.normal(0.1, 0.1, size=(128,)).astype(np.float32))
        qkv_idx = round_bf16(rng.normal(0.0, 0.35, size=(batch_size, 9856)).astype(np.float32))

        d_qnw = cu.alloc(256 * 2)
        d_knw = cu.alloc(256 * 2)
        d_iknw = cu.alloc(128 * 2)
        d_iqnw = cu.alloc(128 * 2)
        d_kv_cap = cu.alloc(8)
        d_idx_cap = cu.alloc(8)
        cu.copy_htod(d_qnw, f32_to_bf16_u16(q_norm_w).tobytes())
        cu.copy_htod(d_knw, f32_to_bf16_u16(k_norm_w).tobytes())
        cu.copy_htod(d_iknw, f32_to_bf16_u16(idx_knw).tobytes())
        cu.copy_htod(d_iqnw, f32_to_bf16_u16(idx_qnw).tobytes())
        cu.copy_htod(d_kv_cap, struct.pack("<Q", live_vram_pages * QSA_Q8_LAYER_PAGE_BYTES))
        cu.copy_htod(d_idx_cap, struct.pack("<Q", live_vram_pages * QSA_FP8_IDX_LAYER_PAGE_BYTES))

        def run_qsa_step(
            n_seqs: int,
            qkv_arr: np.ndarray,
            pos_arr: np.ndarray,
            sl_arr: np.ndarray,
            slen_arr: np.ndarray,
            pt_arr: np.ndarray,
            kv_v_bytes: bytes,
            kv_h_bytes: bytes,
            idx_v_bytes: bytes,
            idx_h_bytes: bytes,
            rec_bytes: bytes,
        ) -> tuple[np.ndarray, np.ndarray, bytes, bytes, bytes, bytes, bytes]:
            d_qkv = cu.alloc(qkv_arr.size * 2)
            d_pos = cu.alloc(pos_arr.nbytes)
            d_sl = cu.alloc(sl_arr.nbytes)
            d_slen = cu.alloc(slen_arr.nbytes)
            d_pt = cu.alloc(pt_arr.nbytes)
            d_t2s = cu.alloc(n_seqs * 4)
            d_cuseq = cu.alloc((n_seqs + 1) * 4)
            d_kv_v = cu.alloc(len(kv_v_bytes))
            d_kv_h = cu.alloc(len(kv_h_bytes))
            d_idx_v = cu.alloc(len(idx_v_bytes))
            d_idx_h = cu.alloc(len(idx_h_bytes))
            d_rec = cu.alloc(len(rec_bytes))
            d_q = cu.alloc(n_seqs * 16 * 256 * 2)
            d_gate = cu.alloc(n_seqs * 16 * 256 * 2)
            d_sc = cu.alloc(8 * max_groups * 4)
            d_tkg = cu.alloc(n_seqs * 512 * 4)
            d_tkc = cu.alloc(n_seqs * 4)
            d_out = cu.alloc(n_seqs * 16 * 256 * 2)
            split_k = 32
            d_pacc = cu.alloc(n_seqs * split_k * 16 * 256 * 4)
            d_pml = cu.alloc(n_seqs * split_k * 16 * 2 * 4)

            cu.copy_htod(d_qkv, f32_to_bf16_u16(qkv_arr).tobytes())
            cu.copy_htod(d_pos, pos_arr.tobytes())
            cu.copy_htod(d_sl, sl_arr.tobytes())
            cu.copy_htod(d_slen, slen_arr.tobytes())
            cu.copy_htod(d_pt, pt_arr.tobytes())
            cu.copy_htod(d_t2s, np.arange(n_seqs, dtype=np.int32).tobytes())
            cu.copy_htod(d_cuseq, np.arange(n_seqs + 1, dtype=np.int32).tobytes())
            cu.copy_htod(d_kv_v, kv_v_bytes)
            cu.copy_htod(d_kv_h, kv_h_bytes)
            cu.copy_htod(d_idx_v, idx_v_bytes)
            cu.copy_htod(d_idx_h, idx_h_bytes)
            cu.copy_htod(d_rec, rec_bytes)

            # 1. QK norm + RoPE + Q8_0 KV cache write
            launch_pack(
                cu,
                "qwen4_qsa",
                "qsa_qk_norm_rope_cache_q8",
                (n_seqs, 18, 1),
                (256, 1, 1),
                struct.pack(
                    "<QQQQQQQQQQQQIIIIIIQQQII",
                    d_qkv, d_qkv + 8192 * 2, d_qkv + (8192 + 512) * 2, d_qnw, d_knw,
                    d_pos, d_sl, d_kv_v, d_kv_h, d_kv_cap, d_q, d_gate,
                    0, 1, n_seqs, max_context, 9856, 9856,
                    d_t2s, d_slen, d_pt, n_seqs, pt_stride,
                ),
            )
            # 2. FP8 indexer key update
            idx_off = (8192 + 1024) * 2
            launch_pack(
                cu,
                "qwen4_qsa",
                "qsa_indexer_update_k_fp8",
                (n_seqs, 1, 1),
                (128, 1, 1),
                struct.pack(
                    "<QQQQQQQQQQQIIIIIIQQQII",
                    d_qkv + idx_off, d_iknw, d_pos, d_sl, d_rec, d_idx_v, d_idx_h, d_idx_cap,
                    0, rec_slot_stride, off_qsa_tail,
                    0, 1, max_groups, n_seqs, 1, 9856,
                    d_cuseq, d_slen, d_pt, n_seqs, pt_stride,
                ),
            )
            # 3. FP8 split-SM indexer score + radix top-512
            score_pack = struct.pack(
                "<QQQQQQQQQQIIIIIIQQQII",
                d_qkv + idx_off, d_iqnw, d_pos, d_sl, d_idx_v, d_idx_h, d_idx_cap, d_sc, d_tkg, d_tkc,
                0, 1, max_groups, n_seqs, 9856, n_seqs,
                d_t2s, d_slen, d_pt, pt_stride, 0,
            )
            launch_pack(cu, "qwen4_qsa", "qsa_indexer_score_split_fp8", (n_seqs, 128, 1), (128, 1, 1), score_pack)
            launch_pack(cu, "qwen4_qsa", "qsa_indexer_radix_topk", (n_seqs, 1, 1), (512, 1, 1), score_pack)
            # 4. Split-K Q8_0 GQA MMA attention + reduction
            launch_pack(
                cu,
                "qwen4_qsa",
                "qsa_sparse_gqa_attn_mma_q8",
                (n_seqs, 2, split_k),
                (128, 1, 1),
                struct.pack(
                    "<QQQQQQQQQQQQIIIIQQQII",
                    d_q, d_gate, d_kv_v, d_kv_h, d_kv_cap, d_pos, d_sl, d_tkg, d_tkc, d_out, d_pacc, d_pml,
                    0, 1, n_seqs, max_context, d_t2s, d_slen, d_pt, n_seqs, pt_stride,
                ),
            )
            launch_pack(
                cu,
                "qwen4_qsa",
                "qsa_sparse_gqa_reduce_gate",
                (n_seqs, 16, 1),
                (256, 1, 1),
                struct.pack("<QQQQII", d_pacc, d_pml, d_gate, d_out, n_seqs, split_k),
            )
            cu.synchronize()
            return (
                np.frombuffer(cu.copy_dtoh(d_tkc, n_seqs * 4), dtype=np.int32).copy(),
                np.frombuffer(cu.copy_dtoh(d_tkg, n_seqs * 512 * 4), dtype=np.int32).reshape(n_seqs, 512).copy(),
                cu.copy_dtoh(d_out, n_seqs * 16 * 256 * 2),
                cu.copy_dtoh(d_kv_v, len(kv_v_bytes)),
                cu.copy_dtoh(d_kv_h, len(kv_h_bytes)),
                cu.copy_dtoh(d_idx_v, len(idx_v_bytes)),
                cu.copy_dtoh(d_idx_h, len(idx_h_bytes)),
            )

        # Batched B=4 execution
        bat_c, bat_g, bat_out, bat_kvv, bat_kvh, bat_idxv, bat_idxh = run_qsa_step(
            batch_size,
            qkv_idx,
            np.array(positions, dtype=np.int32),
            np.array(slots, dtype=np.int32),
            np.array(seq_lens, dtype=np.int32),
            page_tables,
            kv_vram_init.tobytes(),
            kv_host_init.tobytes(),
            idx_vram_init.tobytes(),
            idx_host_init.tobytes(),
            init_rec_bytes,
        )

        # Verify dense vs sparse selection counts: seq 0 (18) & seq 3 (3) -> 0; seq 1 (2115) & seq 2 (2199) -> 512!
        assert bat_c.tolist() == [0, 512, 512, 0], f"Unexpected mixed dense/sparse topk_counts: {bat_c.tolist()}"

        # Independent B=1 reference for each sequence (same initial pools & sequence's own page table)
        ref_kv_v = kv_vram_init.tobytes()
        ref_kv_h = kv_host_init.tobytes()
        ref_idx_v = idx_vram_init.tobytes()
        ref_idx_h = idx_host_init.tobytes()
        row_bytes = 16 * 256 * 2
        for s in range(batch_size):
            r_c, r_g, r_out, ref_kv_v, ref_kv_h, ref_idx_v, ref_idx_h = run_qsa_step(
                1,
                qkv_idx[s : s + 1],
                np.array([positions[s]], dtype=np.int32),
                np.array([slots[s]], dtype=np.int32),
                np.array([seq_lens[s]], dtype=np.int32),
                page_tables[s : s + 1],
                ref_kv_v,
                ref_kv_h,
                ref_idx_v,
                ref_idx_h,
                init_rec_bytes,
            )
            assert int(bat_c[s]) == int(r_c[0]), f"seq {s} topk_count mismatch"
            if int(r_c[0]) > 0:
                assert np.array_equal(bat_g[s], r_g[0]), f"seq {s} topk_groups mismatch"
            assert bat_out[s * row_bytes : (s + 1) * row_bytes] == r_out, f"seq {s} QSA attn_out mismatch"

        # Every written KV/indexer page (both VRAM and host tiers) must be byte-identical!
        assert bat_kvv == ref_kv_v, "QSA KV VRAM pool mismatch between B=4 and 4x B=1"
        assert bat_kvh == ref_kv_h, "QSA KV host pool mismatch between B=4 and 4x B=1"
        assert bat_idxv == ref_idx_v, "QSA FP8 indexer VRAM pool mismatch between B=4 and 4x B=1"
        assert bat_idxh == ref_idx_h, "QSA FP8 indexer host pool mismatch between B=4 and 4x B=1"

        print("L0 multi-seq QSA (B=4 mixed dense+sparse, CoW page 0, shuffled page_table, VRAM+host spill): PASS (bit-exact)")
    finally:
        cu.close()


if __name__ == "__main__":
    test_multiseq_ple_gdn_dflash_parity()
    test_multiseq_qsa_mixed_dense_sparse_cow_pagetable()
