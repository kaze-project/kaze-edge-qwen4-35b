#!/usr/bin/env python3
"""Emit 4-engine analytical `op_specs.json` (schema v1) for `system-roofline`.

Covers GPU VRAM, PCIe DMA/UVA, CPU DRAM/compute, and NVMe O_DIRECT for every
Qwen4-35B-A3B-NVFP4 (+ DFlash2) operator so roofline triage reports `0 NEEDS-SPEC`.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

try:
    import tomllib
except ModuleNotFoundError:  # pragma: no cover - Python 3.10 fallback
    import tomli as tomllib  # type: ignore[no-redef]

ROOT = Path(__file__).resolve().parents[1]

HIDDEN = 2048
HC_COUNT = 4
HC_HIDDEN = HIDDEN * HC_COUNT  # 8192
HC_LOWRANK = 256
MOE_INTER = 512
SHARED_INTER = 512
NUM_EXPERTS = 256
TOP_K = 8
EXPERT_BYTES = 1769472  # 1,728 KiB single-copy NVFP4 + FP8 scales
VOCAB = 248320


def load_toml(path: Path) -> dict[str, Any]:
    return tomllib.loads(path.read_text(encoding="utf-8"))


def build_base_ops(num_layers: int, num_gdn: int, num_qsa: int, frac_q16: int) -> dict[str, dict[str, Any]]:
    """Analytical per-call 4-engine resource formulas for every Qwen4 (+ DFlash2) op."""
    gpu_frac = max(0.0, min(1.0, frac_q16 / 65536.0))
    cpu_frac = 1.0 - gpu_frac
    # Conservative miss estimate for decode step analytical budget (~25% miss rate on 12 GiB cache)
    miss_frac = 0.25
    gpu_fetch_exp = f"min({NUM_EXPERTS}, tokens * {TOP_K}) * {miss_frac:.4f} * {gpu_frac:.4f}"
    cpu_off_exp = f"min({NUM_EXPERTS}, tokens * {TOP_K}) * {miss_frac:.4f} * {cpu_frac:.4f}"
    gpu_exec_exp = f"min({NUM_EXPERTS}, tokens * {TOP_K}) * (1.0 - {miss_frac:.4f} * {cpu_frac:.4f})"

    return {
        # Init ops
        "init_rope_table": {
            "engine": "gpu",
            "op_class": "elementwise_write",
            "dtype": "fp32",
            "is_fusable_glue": False,
            "vram_bytes_read": 0,
            "vram_bytes_write": 40960 * 64 * 4 * 2,
            "flops": 40960 * 64 * 4,
            "pcie_bytes": 0,
            "cpu_dram_bytes": 0,
            "cpu_flops": 0,
            "nvme_bytes": 0,
        },
        "moe_init_cache_tables": {
            "engine": "gpu",
            "op_class": "elementwise_write",
            "dtype": "fp32",
            "is_fusable_glue": False,
            "vram_bytes_read": 0,
            "vram_bytes_write": num_layers * NUM_EXPERTS * 4 + 8192 * 12,
            "flops": 0,
            "pcie_bytes": 0,
            "cpu_dram_bytes": 0,
            "cpu_flops": 0,
            "nvme_bytes": 0,
        },
        # Core / HyperConnection / PLE ops
        "embed_expand_4x": {
            "engine": "gpu",
            "op_class": "gather",
            "dtype": "bf16",
            "is_fusable_glue": False,
            "vram_bytes_read": f"tokens * ({HIDDEN} * 2 + 8)",
            "vram_bytes_write": f"tokens * {HC_HIDDEN} * 2",
            "flops": 0,
            "pcie_bytes": 0,
            "cpu_dram_bytes": 0,
            "cpu_flops": 0,
            "nvme_bytes": 0,
        },
        "hc_norm_4x": {
            "engine": "gpu",
            "op_class": "elementwise_rw",
            "dtype": "bf16",
            "is_fusable_glue": True,
            "vram_bytes_read": f"tokens * {HC_HIDDEN} * 2 + {HC_HIDDEN} * 2",
            "vram_bytes_write": f"tokens * {HC_HIDDEN} * 2",
            "flops": f"tokens * {HC_HIDDEN} * 4",
            "pcie_bytes": 0,
            "cpu_dram_bytes": 0,
            "cpu_flops": 0,
            "nvme_bytes": 0,
        },
        "hc_silu_scale": {
            "engine": "gpu",
            "op_class": "elementwise_rw",
            "dtype": "bf16",
            "is_fusable_glue": True,
            "vram_bytes_read": f"tokens * {HC_LOWRANK} * 2",
            "vram_bytes_write": f"tokens * {HC_LOWRANK} * 2",
            "flops": f"tokens * {HC_LOWRANK} * 5",
            "pcie_bytes": 0,
            "cpu_dram_bytes": 0,
            "cpu_flops": 0,
            "nvme_bytes": 0,
        },
        "hc_mix_and_inject_gate": {
            "engine": "gpu",
            "op_class": "elementwise_rw",
            "dtype": "bf16",
            "is_fusable_glue": False,
            "vram_bytes_read": f"tokens * {HC_HIDDEN} * 4 + 4 * {HC_HIDDEN} * 2",
            "vram_bytes_write": f"tokens * ({HIDDEN} * 2 + 16)",
            "flops": f"tokens * ({HC_HIDDEN} * 4 + 2 * 4 * {HC_HIDDEN})",
            "pcie_bytes": 0,
            "cpu_dram_bytes": 0,
            "cpu_flops": 0,
            "nvme_bytes": 0,
        },
        "hc_mix_only": {
            "engine": "gpu",
            "op_class": "elementwise_rw",
            "dtype": "bf16",
            "is_fusable_glue": False,
            "vram_bytes_read": f"tokens * {HC_HIDDEN} * 4",
            "vram_bytes_write": f"tokens * {HIDDEN} * 2",
            "flops": f"tokens * {HC_HIDDEN} * 4",
            "pcie_bytes": 0,
            "cpu_dram_bytes": 0,
            "cpu_flops": 0,
            "nvme_bytes": 0,
        },
        "hc_combine": {
            "engine": "gpu",
            "op_class": "elementwise_rw",
            "dtype": "bf16",
            "is_fusable_glue": True,
            "vram_bytes_read": f"tokens * ({HC_HIDDEN} * 2 + {HIDDEN} * 2 + 16)",
            "vram_bytes_write": f"tokens * {HC_HIDDEN} * 2",
            "flops": f"tokens * {HC_HIDDEN} * 2",
            "pcie_bytes": 0,
            "cpu_dram_bytes": 0,
            "cpu_flops": 0,
            "nvme_bytes": 0,
        },
        "copy_last_row": {
            "engine": "gpu",
            "op_class": "elementwise_rw",
            "dtype": "bf16",
            "is_fusable_glue": True,
            "vram_bytes_read": HIDDEN * 2,
            "vram_bytes_write": HIDDEN * 2,
            "flops": 0,
            "pcie_bytes": 0,
            "cpu_dram_bytes": 0,
            "cpu_flops": 0,
            "nvme_bytes": 0,
        },
        "ple_prepare_nvme_req": {
            "engine": "gpu",
            "op_class": "elementwise_rw",
            "dtype": "fp32",
            "is_fusable_glue": False,
            "vram_bytes_read": "tokens * 12 + 256",
            "vram_bytes_write": 64,
            "flops": "tokens * 128",
            "pcie_bytes": "tokens * 16 * 8 + 24",
            "cpu_dram_bytes": "tokens * 16 * 8 + 24",
            "cpu_flops": 0,
            "nvme_bytes": 0,
        },
        "nvme_ple_gather": {
            "engine": "nvme",
            "op_class": "gather",
            "dtype": "fp8",
            "is_fusable_glue": False,
            "vram_bytes_read": 0,
            "vram_bytes_write": 0,
            "flops": 0,
            "pcie_bytes": 0,
            "cpu_dram_bytes": "tokens * 16 * 128",
            "cpu_flops": 0,
            "nvme_bytes": "tokens * 16 * 4096",
        },
        "wait_u64_ge_1": {
            "engine": "gpu",
            "op_class": "elementwise_rw",
            "dtype": "fp32",
            "launch_only": True,
            "vram_bytes_read": 0,
            "vram_bytes_write": 0,
            "flops": 0,
            "pcie_bytes": 8,
            "cpu_dram_bytes": 0,
            "cpu_flops": 0,
            "nvme_bytes": 0,
        },
        "wait_ple_done": {
            "engine": "gpu",
            "op_class": "elementwise_rw",
            "dtype": "fp32",
            "launch_only": True,
            "vram_bytes_read": 0,
            "vram_bytes_write": 0,
            "flops": 0,
            "pcie_bytes": 8,
            "cpu_dram_bytes": 0,
            "cpu_flops": 0,
            "nvme_bytes": 0,
        },
        "ple_dequant_fp8": {
            "engine": "gpu",
            "op_class": "elementwise_rw",
            "dtype": "bf16",
            "is_fusable_glue": True,
            "vram_bytes_read": 4,
            "vram_bytes_write": f"tokens * {HIDDEN} * 2",
            "flops": f"tokens * {HIDDEN}",
            "pcie_bytes": f"tokens * {HIDDEN}",
            "cpu_dram_bytes": f"tokens * {HIDDEN}",
            "cpu_flops": 0,
            "nvme_bytes": 0,
        },
        "ple_gate_norm": {
            "engine": "gpu",
            "op_class": "elementwise_rw",
            "dtype": "bf16",
            "is_fusable_glue": False,
            "vram_bytes_read": f"tokens * {HC_HIDDEN} * 4 + tokens * {HIDDEN} * 2 + 3 * {HC_HIDDEN} * 2",
            "vram_bytes_write": f"tokens * {HC_HIDDEN} * 4",
            "flops": f"tokens * {HC_HIDDEN} * 12",
            "pcie_bytes": 0,
            "cpu_dram_bytes": 0,
            "cpu_flops": 0,
            "nvme_bytes": 0,
        },
        "ple_dilated_conv_add": {
            "engine": "gpu",
            "op_class": "elementwise_rw",
            "dtype": "bf16",
            "is_fusable_glue": False,
            "vram_bytes_read": f"tokens * {HC_HIDDEN} * 6 + seqs * 9 * {HC_HIDDEN} * 2 + 4 * {HC_HIDDEN} * 2",
            "vram_bytes_write": f"tokens * {HC_HIDDEN} * 2 + seqs * 9 * {HC_HIDDEN} * 2",
            "flops": f"tokens * {HC_HIDDEN} * 10",
            "pcie_bytes": 0,
            "cpu_dram_bytes": 0,
            "cpu_flops": 0,
            "nvme_bytes": 0,
        },
        "silu_mul_bf16": {
            "engine": "gpu",
            "op_class": "elementwise_rw",
            "dtype": "bf16",
            "is_fusable_glue": True,
            "vram_bytes_read": f"tokens * {SHARED_INTER} * 4",
            "vram_bytes_write": f"tokens * {SHARED_INTER} * 2",
            "flops": f"tokens * {SHARED_INTER} * 5",
            "pcie_bytes": 0,
            "cpu_dram_bytes": 0,
            "cpu_flops": 0,
            "nvme_bytes": 0,
        },
        "cpu_qwen4_moe_nvfp4": {
            "engine": "cpu",
            "op_class": "gemm",
            "dtype": "fp4",
            "is_fusable_glue": False,
            "vram_bytes_read": 0,
            "vram_bytes_write": 0,
            "flops": 0,
            "pcie_bytes": 0,
            "cpu_dram_bytes": f"({cpu_off_exp}) * {EXPERT_BYTES} + tokens * {HIDDEN} * 6",
            "cpu_flops": f"({cpu_off_exp}) * 2 * 3 * {HIDDEN} * {MOE_INTER}",
            "nvme_bytes": 0,
        },
        "gemm_bf16_tn": {
            "engine": "gpu",
            "op_class": "gemm",
            "dtype": "bf16",
            "is_fusable_glue": False,
            "vram_bytes_read": f"tokens * {HIDDEN} * 2 + {HIDDEN} * {HIDDEN} * 2",
            "vram_bytes_write": f"tokens * {HIDDEN} * 2",
            "flops": f"2 * tokens * {HIDDEN} * {HIDDEN}",
            "pcie_bytes": 0,
            "cpu_dram_bytes": 0,
            "cpu_flops": 0,
            "nvme_bytes": 0,
        },
        "gemm_bf16_tn_prefill": {
            "engine": "gpu",
            "op_class": "gemm",
            "dtype": "bf16",
            "is_fusable_glue": False,
            "vram_bytes_read": f"tokens * {HIDDEN} * 2 + {HIDDEN} * {HIDDEN} * 2",
            "vram_bytes_write": f"tokens * {HIDDEN} * 2",
            "flops": f"2 * tokens * {HIDDEN} * {HIDDEN}",
            "pcie_bytes": 0,
            "cpu_dram_bytes": 0,
            "cpu_flops": 0,
            "nvme_bytes": 0,
        },
        "gemm_bf16_tn_f32": {
            "engine": "gpu",
            "op_class": "gemm",
            "dtype": "bf16",
            "is_fusable_glue": False,
            "vram_bytes_read": f"tokens * {HIDDEN} * 2 + {NUM_EXPERTS} * {HIDDEN} * 2",
            "vram_bytes_write": f"tokens * {NUM_EXPERTS} * 4",
            "flops": f"2 * tokens * {NUM_EXPERTS} * {HIDDEN}",
            "pcie_bytes": 0,
            "cpu_dram_bytes": 0,
            "cpu_flops": 0,
            "nvme_bytes": 0,
        },
        "gemm_bf16_tn_f32_prefill": {
            "engine": "gpu",
            "op_class": "gemm",
            "dtype": "bf16",
            "is_fusable_glue": False,
            "vram_bytes_read": f"tokens * {HIDDEN} * 2 + {NUM_EXPERTS} * {HIDDEN} * 2",
            "vram_bytes_write": f"tokens * {NUM_EXPERTS} * 4",
            "flops": f"2 * tokens * {NUM_EXPERTS} * {HIDDEN}",
            "pcie_bytes": 0,
            "cpu_dram_bytes": 0,
            "cpu_flops": 0,
            "nvme_bytes": 0,
        },
        # cuBLASLt BF16 GEMMs (generic + specialized aliases)
        "gemm_bf16": {
            "engine": "gpu",
            "op_class": "gemm",
            "dtype": "bf16",
            "is_fusable_glue": False,
            "vram_bytes_read": f"tokens * {HIDDEN} * 2 + {HIDDEN} * {HIDDEN} * 2",
            "vram_bytes_write": f"tokens * {HIDDEN} * 2",
            "flops": f"2 * tokens * {HIDDEN} * {HIDDEN}",
            "pcie_bytes": 0,
            "cpu_dram_bytes": 0,
            "cpu_flops": 0,
            "nvme_bytes": 0,
        },
        "gemm_bf16_f32": {
            "engine": "gpu",
            "op_class": "gemm",
            "dtype": "bf16",
            "is_fusable_glue": False,
            "vram_bytes_read": f"tokens * {HIDDEN} * 2 + {NUM_EXPERTS} * {HIDDEN} * 2",
            "vram_bytes_write": f"tokens * {NUM_EXPERTS} * 4",
            "flops": f"2 * tokens * {NUM_EXPERTS} * {HIDDEN}",
            "pcie_bytes": 0,
            "cpu_dram_bytes": 0,
            "cpu_flops": 0,
            "nvme_bytes": 0,
        },
        # GDN ops
        "gdn_conv1d_silu": {
            "engine": "gpu",
            "op_class": "elementwise_rw",
            "dtype": "bf16",
            "is_fusable_glue": False,
            "vram_bytes_read": "tokens * 8192 * 2 + seqs * 3 * 8192 * 2 + 4 * 8192 * 2",
            "vram_bytes_write": "tokens * 8192 * 2 + seqs * 3 * 8192 * 2",
            "flops": "tokens * 8192 * 10",
            "pcie_bytes": 0,
            "cpu_dram_bytes": 0,
            "cpu_flops": 0,
            "nvme_bytes": 0,
        },
        "gdn_recurrence_decode_f32": {
            "engine": "gpu",
            "op_class": "attention",
            "dtype": "fp32",
            "is_fusable_glue": False,
            "vram_bytes_read": "seqs * 32 * 128 * 128 * 4 + tokens * (8192 + 4096 + 64) * 2",
            "vram_bytes_write": "seqs * 32 * 128 * 128 * 4 + tokens * 4096 * 2",
            "flops": "tokens * 32 * 128 * 128 * 6",
            "pcie_bytes": 0,
            "cpu_dram_bytes": 0,
            "cpu_flops": 0,
            "nvme_bytes": 0,
        },
        "gdn_recurrence_f32": {
            "engine": "gpu",
            "op_class": "attention",
            "dtype": "fp32",
            "is_fusable_glue": False,
            "vram_bytes_read": "seqs * 32 * 128 * 128 * 4 + tokens * (8192 + 4096 + 64) * 2",
            "vram_bytes_write": "seqs * 32 * 128 * 128 * 4 + tokens * 4096 * 2",
            "flops": "tokens * 32 * 128 * 128 * 6",
            "pcie_bytes": 0,
            "cpu_dram_bytes": 0,
            "cpu_flops": 0,
            "nvme_bytes": 0,
        },
        "gdn_recurrence_prefill_f32": {
            "engine": "gpu",
            "op_class": "attention",
            "dtype": "bf16",
            "is_fusable_glue": False,
            "vram_bytes_read": "32 * 128 * 128 * 4 + tokens * (8192 + 4096 + 64) * 2",
            "vram_bytes_write": "32 * 128 * 128 * 4 + tokens * 4096 * 2",
            "flops": "tokens * 32 * 128 * 128 * 11",
            "pcie_bytes": 0,
            "cpu_dram_bytes": 0,
            "cpu_flops": 0,
            "nvme_bytes": 0,
        },
        # QSA ops
        "qsa_qk_norm_rope_cache": {
            "engine": "gpu",
            "op_class": "elementwise_rw",
            "dtype": "bf16",
            "is_fusable_glue": False,
            "vram_bytes_read": "tokens * (8192 + 512 + 512) * 2 + 1024",
            "vram_bytes_write": "tokens * (4096 + 4096 + 512 + 512) * 2",
            "flops": "tokens * (16 + 2) * 256 * 6",
            "pcie_bytes": 0,
            "cpu_dram_bytes": 0,
            "cpu_flops": 0,
            "nvme_bytes": 0,
        },
        "qsa_indexer_update_k": {
            "engine": "gpu",
            "op_class": "elementwise_rw",
            "dtype": "bf16",
            "is_fusable_glue": True,
            "vram_bytes_read": "tokens * 128 * 2 + seqs * 4 * 128 * 2 + 256",
            "vram_bytes_write": "(tokens // 4 + seqs) * 128 * 2 + seqs * 4 * 128 * 2",
            "flops": "tokens * 128 * 4",
            "pcie_bytes": 0,
            "cpu_dram_bytes": 0,
            "cpu_flops": 0,
            "nvme_bytes": 0,
        },
        "qsa_indexer_score_topk": {
            "engine": "gpu",
            "op_class": "attention",
            "dtype": "bf16",
            "is_fusable_glue": False,
            "vram_bytes_read": "tokens * 512 * 2 + seqs * (context // 4) * 132",
            "vram_bytes_write": "tokens * 512 * 4",
            "flops": "2 * tokens * 4 * (context // 4) * 128",
            "pcie_bytes": 0,
            "cpu_dram_bytes": 0,
            "cpu_flops": 0,
            "nvme_bytes": 0,
        },
        "qsa_sparse_gqa_attn_and_gate": {
            "engine": "gpu",
            "op_class": "attention",
            "dtype": "bf16",
            "is_fusable_glue": False,
            "vram_bytes_read": "tokens * 8192 * 2 + seqs * min(context, 2051) * 1088",
            "vram_bytes_write": "tokens * 4096 * 2",
            "flops": "4 * tokens * 16 * min(context, 2051) * 256",
            "pcie_bytes": 0,
            "cpu_dram_bytes": 0,
            "cpu_flops": 0,
            "nvme_bytes": 0,
        },
        "qsa_sparse_gqa_attn_and_gate_prefill": {
            "engine": "gpu",
            "op_class": "attention",
            "dtype": "bf16",
            "is_fusable_glue": False,
            "vram_bytes_read": "tokens * 8192 * 2 + seqs * min(context, 2051) * 1088",
            "vram_bytes_write": "tokens * 4096 * 2",
            "flops": "4 * tokens * 16 * min(context, 2051) * 256",
            "pcie_bytes": 0,
            "cpu_dram_bytes": 0,
            "cpu_flops": 0,
            "nvme_bytes": 0,
        },
        # MoE ops
        "moe_router_topk": {
            "engine": "gpu",
            "op_class": "elementwise_rw",
            "dtype": "fp32",
            "is_fusable_glue": True,
            "vram_bytes_read": f"tokens * {NUM_EXPERTS} * 4",
            "vram_bytes_write": f"tokens * {TOP_K} * 8",
            "flops": f"tokens * {NUM_EXPERTS} * 8",
            "pcie_bytes": 0,
            "cpu_dram_bytes": 0,
            "cpu_flops": 0,
            "nvme_bytes": 0,
        },
        "moe_plan_and_publish": {
            "engine": "gpu",
            "op_class": "elementwise_rw",
            "dtype": "fp32",
            "is_fusable_glue": False,
            "vram_bytes_read": f"tokens * ({HIDDEN} * 2 + {TOP_K} * 8) + 8192 * 12",
            "vram_bytes_write": "32768",
            "flops": 8192,
            "pcie_bytes": f"tokens * {HIDDEN} * 2 + 4096",
            "cpu_dram_bytes": f"tokens * {HIDDEN} * 2 + 4096",
            "cpu_flops": 0,
            "nvme_bytes": 0,
        },
        "moe_trigger_dma": {
            "engine": "gpu",
            "op_class": "elementwise_rw",
            "dtype": "fp32",
            "launch_only": True,
            "vram_bytes_read": 64,
            "vram_bytes_write": 0,
            "flops": 0,
            "pcie_bytes": 16,
            "cpu_dram_bytes": 16,
            "cpu_flops": 0,
            "nvme_bytes": 0,
        },
        "moe_uva_gather_experts": {
            "engine": "dma",
            "op_class": "gather",
            "dtype": "nvfp4",
            "is_fusable_glue": False,
            "vram_bytes_read": 0,
            "vram_bytes_write": f"({gpu_fetch_exp}) * {EXPERT_BYTES}",
            "flops": 0,
            "pcie_bytes": f"({gpu_fetch_exp}) * {EXPERT_BYTES}",
            "cpu_dram_bytes": f"({gpu_fetch_exp}) * {EXPERT_BYTES}",
            "cpu_flops": 0,
            "nvme_bytes": 0,
        },
        "moe_uva_gather_scales": {
            "engine": "dma",
            "op_class": "gather",
            "dtype": "fp8",
            "is_fusable_glue": False,
            "vram_bytes_read": 0,
            "vram_bytes_write": f"({gpu_fetch_exp}) * 196608",
            "flops": 0,
            "pcie_bytes": f"({gpu_fetch_exp}) * 196608",
            "cpu_dram_bytes": f"({gpu_fetch_exp}) * 196608",
            "cpu_flops": 0,
            "nvme_bytes": 0,
        },
        "dma_moe_gather": {
            "engine": "dma",
            "op_class": "gather",
            "dtype": "nvfp4",
            "is_fusable_glue": False,
            "vram_bytes_read": 0,
            "vram_bytes_write": f"({gpu_fetch_exp}) * {EXPERT_BYTES}",
            "flops": 0,
            "pcie_bytes": f"({gpu_fetch_exp}) * {EXPERT_BYTES}",
            "cpu_dram_bytes": f"({gpu_fetch_exp}) * {EXPERT_BYTES}",
            "cpu_flops": 0,
            "nvme_bytes": 0,
        },
        "wait_dma_done": {
            "engine": "gpu",
            "op_class": "elementwise_rw",
            "dtype": "fp32",
            "launch_only": True,
            "vram_bytes_read": 0,
            "vram_bytes_write": 0,
            "flops": 0,
            "pcie_bytes": 8,
            "cpu_dram_bytes": 0,
            "cpu_flops": 0,
            "nvme_bytes": 0,
        },
        "moe_gpu_nvfp4_gate_up": {
            "engine": "gpu",
            "op_class": "grouped_gemm",
            "dtype": "nvfp4",
            "is_fusable_glue": False,
            "vram_bytes_read": f"({gpu_exec_exp}) * 1179648 + tokens * {HIDDEN} * 2",
            "vram_bytes_write": f"tokens * {TOP_K} * {MOE_INTER} * 2",
            "flops": f"tokens * {TOP_K} * (1.0 - {miss_frac:.4f} * {cpu_frac:.4f}) * 4 * {HIDDEN} * {MOE_INTER}",
            "pcie_bytes": 0,
            "cpu_dram_bytes": 0,
            "cpu_flops": 0,
            "nvme_bytes": 0,
        },
        "moe_uva_and_gpu_gate_up": {
            "engine": "gpu",
            "op_class": "grouped_gemm",
            "dtype": "nvfp4",
            "is_fusable_glue": False,
            "vram_bytes_read": f"({gpu_exec_exp}) * 1179648 + tokens * {HIDDEN} * 2",
            "vram_bytes_write": f"({gpu_fetch_exp}) * ({EXPERT_BYTES} + 196608) + tokens * {TOP_K} * {MOE_INTER} * 2",
            "flops": f"tokens * {TOP_K} * (1.0 - {miss_frac:.4f} * {cpu_frac:.4f}) * 4 * {HIDDEN} * {MOE_INTER}",
            "pcie_bytes": f"({gpu_fetch_exp}) * ({EXPERT_BYTES} + 196608)",
            "cpu_dram_bytes": f"({gpu_fetch_exp}) * ({EXPERT_BYTES} + 196608)",
            "cpu_flops": 0,
            "nvme_bytes": 0,
        },
        "moe_gpu_nvfp4_down": {
            "engine": "gpu",
            "op_class": "grouped_gemm",
            "dtype": "nvfp4",
            "is_fusable_glue": False,
            "vram_bytes_read": f"({gpu_exec_exp}) * 589824 + tokens * {TOP_K} * {MOE_INTER} * 2",
            "vram_bytes_write": f"tokens * {TOP_K} * {HIDDEN} * 4",
            "flops": f"tokens * {TOP_K} * (1.0 - {miss_frac:.4f} * {cpu_frac:.4f}) * 2 * {HIDDEN} * {MOE_INTER}",
            "pcie_bytes": 0,
            "cpu_dram_bytes": 0,
            "cpu_flops": 0,
            "nvme_bytes": 0,
        },
        "moe_gpu_nvfp4_down_combine": {
            "engine": "gpu",
            "op_class": "grouped_gemm",
            "dtype": "nvfp4",
            "is_fusable_glue": False,
            "vram_bytes_read": f"({gpu_exec_exp}) * 589824 + tokens * ({TOP_K} * {MOE_INTER} * 2 + {HIDDEN} * 4 + {HC_HIDDEN} * 2 + 16) + {HIDDEN} * 2",
            "vram_bytes_write": f"tokens * {HC_HIDDEN} * 2",
            "flops": f"tokens * {TOP_K} * (1.0 - {miss_frac:.4f} * {cpu_frac:.4f}) * 2 * {HIDDEN} * {MOE_INTER} + tokens * ({TOP_K} * {HIDDEN} + {HC_HIDDEN} * 2)",
            "pcie_bytes": 0,
            "cpu_dram_bytes": 0,
            "cpu_flops": 0,
            "nvme_bytes": 0,
        },
        "moe_prewarm_cache_uva": {
            "engine": "dma",
            "op_class": "gather",
            "dtype": "nvfp4",
            "launch_only": True,
            "vram_bytes_read": 0,
            "vram_bytes_write": 0,
            "flops": 0,
            "pcie_bytes": 0,
            "cpu_dram_bytes": 0,
            "cpu_flops": 0,
            "nvme_bytes": 0,
        },
        "cpu_moe_nvfp4": {
            "engine": "cpu",
            "op_class": "grouped_gemm",
            "dtype": "nvfp4",
            "is_fusable_glue": False,
            "vram_bytes_read": 0,
            "vram_bytes_write": 0,
            "flops": 0,
            "pcie_bytes": 0,
            "cpu_dram_bytes": f"({cpu_off_exp}) * {EXPERT_BYTES} + tokens * {HIDDEN} * 6",
            "cpu_flops": f"tokens * {TOP_K} * {miss_frac:.4f} * {cpu_frac:.4f} * 6 * {HIDDEN} * {MOE_INTER}",
            "nvme_bytes": 0,
        },
        "wait_cpu_done": {
            "engine": "gpu",
            "op_class": "elementwise_rw",
            "dtype": "fp32",
            "launch_only": True,
            "vram_bytes_read": 0,
            "vram_bytes_write": 0,
            "flops": 0,
            "pcie_bytes": 8,
            "cpu_dram_bytes": 0,
            "cpu_flops": 0,
            "nvme_bytes": 0,
        },
        "moe_combine_shared": {
            "engine": "gpu",
            "op_class": "elementwise_rw",
            "dtype": "bf16",
            "is_fusable_glue": True,
            "vram_bytes_read": f"tokens * ({TOP_K} * {HIDDEN} * 4 + {HIDDEN} * 4)",
            "vram_bytes_write": f"tokens * {HIDDEN} * 2",
            "flops": f"tokens * {HIDDEN} * ({TOP_K} + 4)",
            "pcie_bytes": f"tokens * {HIDDEN} * 4",
            "cpu_dram_bytes": f"tokens * {HIDDEN} * 4",
            "cpu_flops": 0,
            "nvme_bytes": 0,
        },
    }


def compute_scenario_totals(
    num_layers: int,
    num_gdn: int,
    num_qsa: int,
    rows: int,
    seqs: int,
    context: int,
    frac_q16: int,
    include_ple: bool,
    miss_frac: float | None = None,
    ple_in_ram: bool = False,
    idx_fp8: bool = False,
    kv_bytes_per_tok_layer: int = 2048,
    w8_lm_head: bool = False,
    w8_gdn: bool = False,
    w8_qsa: bool = False,
    w8_shared: bool = False,
    w8_hc: bool = False,
) -> dict[str, Any]:
    """Exact 4-engine analytical totals for one step of Qwen4-35B-A3B-NVFP4."""
    tokens = rows * seqs
    gpu_frac = max(0.0, min(1.0, frac_q16 / 65536.0))
    cpu_frac = 1.0 - gpu_frac
    # Effective distinct active experts per layer (coupon-collector approximation)
    if tokens == 1:
        uniq_exp = float(TOP_K)
    else:
        uniq_exp = float(NUM_EXPERTS) * (1.0 - ((NUM_EXPERTS - TOP_K) / float(NUM_EXPERTS)) ** tokens)
    # Use observed warm-cache miss rate when bench telemetry confirms zero offloads; else conservative estimate.
    if miss_frac is None:
        miss_frac = 0.20 if tokens <= 8 else 0.35
    gpu_fetch_exp = uniq_exp * miss_frac * gpu_frac
    cpu_off_exp = uniq_exp * miss_frac * cpu_frac
    gpu_exec_exp = uniq_exp * (1.0 - miss_frac * cpu_frac)

    # Dense VRAM reads per step:
    # - embed + lm_head (last row per seq for prefill/decode):
    lm_w_b = int(VOCAB * HIDDEN * 1.03125) if w8_lm_head else (VOCAB * HIDDEN * 2)
    vram_r = tokens * HIDDEN * 2 + lm_w_b
    vram_w = tokens * HC_HIDDEN * 2 + seqs * VOCAB * 4
    flops = 2 * seqs * VOCAB * HIDDEN

    # HyperConnections: 2 * num_layers + 1 final mixer
    n_hc = 2 * num_layers + 1
    # down (256x8192) + up (8192x256) + inject (4x8192) + norms
    if w8_hc:
        hc_w = int(HC_LOWRANK * HC_HIDDEN * 2 * 1.03125) + 4 * HC_HIDDEN * 2
    else:
        hc_w = (HC_LOWRANK * HC_HIDDEN * 2 + 4 * HC_HIDDEN) * 2
    vram_r += n_hc * (hc_w + tokens * HC_HIDDEN * 6)
    vram_w += n_hc * (tokens * (HC_HIDDEN * 4 + HIDDEN * 2 + HC_LOWRANK * 2))
    flops += n_hc * (2 * tokens * HC_LOWRANK * HC_HIDDEN * 2 + 2 * tokens * 4 * HC_HIDDEN)

    # GDN (num_gdn layers)
    # Weights: qkv(8192x2048) + z(4096x2048) + a(32x2048) + b(32x2048) + out(2048x4096)
    gdn_w_elems = (8192 + 4096 + 64) * HIDDEN + HIDDEN * 4096
    gdn_w = int(gdn_w_elems * 1.03125) if w8_gdn else (gdn_w_elems * 2)
    gdn_state = seqs * 32 * 128 * 128 * 4
    vram_r += num_gdn * (gdn_w + gdn_state + tokens * (HIDDEN + 8192 + 4096) * 2)
    vram_w += num_gdn * (gdn_state + tokens * (8192 + 4096 + HIDDEN) * 2)
    flops += num_gdn * (
        2 * tokens * ((8192 + 4096 + 64) * HIDDEN + HIDDEN * 4096)
        + tokens * 32 * 128 * 128 * 6
    )

    # QSA (num_qsa layers)
    # Weights: q(8192x2048) + k(512x2048) + v(512x2048) + o(2048x4096) + idx(640x2048)
    qsa_w_elems = (8192 + 512 + 512 + 640) * HIDDEN + HIDDEN * 4096
    qsa_w = int(qsa_w_elems * 1.03125) if w8_qsa else (qsa_w_elems * 2)
    eff_ctx = min(context, 2051)
    idx_grp_bytes = 132 if idx_fp8 else 256
    kv_r = seqs * (eff_ctx * kv_bytes_per_tok_layer + (context // 4) * idx_grp_bytes)
    vram_r += num_qsa * (qsa_w + kv_r + tokens * (HIDDEN + 8192) * 2)
    vram_w += num_qsa * (tokens * (4096 + 4096 + 512 + 512 + HIDDEN) * 2)
    flops += num_qsa * (
        2 * tokens * ((8192 + 512 + 512 + 640) * HIDDEN + HIDDEN * 4096)
        + 4 * tokens * 16 * eff_ctx * 256
        + 2 * tokens * 4 * (context // 4) * 128
    )

    # MoE (num_layers): router + shared expert + GPU routed NVFP4 + CPU routed NVFP4
    sh_w_b = int(3 * SHARED_INTER * HIDDEN * 1.03125) if w8_shared else (3 * SHARED_INTER * HIDDEN * 2)
    moe_dense_w = (NUM_EXPERTS * HIDDEN + HIDDEN) * 2 + sh_w_b
    vram_r += num_layers * int(moe_dense_w + gpu_exec_exp * EXPERT_BYTES + tokens * TOP_K * HIDDEN * 4)
    vram_w += num_layers * int(gpu_fetch_exp * EXPERT_BYTES + tokens * (TOP_K * (MOE_INTER * 2 + HIDDEN * 4) + HIDDEN * 4))
    flops += num_layers * int(
        2 * tokens * (NUM_EXPERTS * HIDDEN + 3 * SHARED_INTER * HIDDEN)
        + tokens * TOP_K * (1.0 - miss_frac * cpu_frac) * 6 * HIDDEN * MOE_INTER
    )

    # PCIe & CPU DRAM (MoE fetch + CPU offload + mailbox activations)
    pcie_b = num_layers * int(gpu_fetch_exp * EXPERT_BYTES + tokens * HIDDEN * 6 + 4096)
    cpu_dram_b = num_layers * int((gpu_fetch_exp + cpu_off_exp) * EXPERT_BYTES + tokens * HIDDEN * 6 + 4096)
    cpu_flops = num_layers * int(tokens * TOP_K * miss_frac * cpu_frac * 6 * HIDDEN * MOE_INTER)

    # PLE (1 layer if include_ple)
    nvme_b = 0
    if include_ple:
        ple_w = (8192 * HIDDEN + HIDDEN * HIDDEN) * 2
        vram_r += ple_w + seqs * 9 * HC_HIDDEN * 2 + tokens * HC_HIDDEN * 4
        vram_w += seqs * 9 * HC_HIDDEN * 2 + tokens * HC_HIDDEN * 4
        flops += 2 * tokens * (8192 * HIDDEN + HIDDEN * HIDDEN)
        if ple_in_ram:
            nvme_b = 0
            cpu_dram_b += tokens * 16 * 128 * 2 + tokens * HIDDEN
        else:
            nvme_b = tokens * 16 * 4096
            cpu_dram_b += tokens * 16 * 128 + tokens * HIDDEN
        pcie_b += tokens * HIDDEN

    return {
        "vram_bytes_read": int(vram_r),
        "vram_bytes_write": int(vram_w),
        "flops": int(flops),
        "dtype": "bf16",
        "op_class": "gemm",
        "mma_m": int(tokens),
        "launches": int(num_layers * 22 + 8),
        "pcie_bytes": int(pcie_b),
        "cpu_dram_bytes": int(cpu_dram_b),
        "cpu_flops": int(cpu_flops),
        "nvme_bytes": int(nvme_b),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Emit 4-engine op_specs.json (schema v1) for system-roofline.")
    ap.add_argument("--profile", default="default", help="Profile in model.toml (default: default)")
    ap.add_argument("--manifest", type=Path, default=None, help="Optional edge-1 manifest to cross-check op coverage")
    ap.add_argument("--workload", type=Path, default=ROOT / "workloads" / "serve.toml", help="Workload TOML")
    ap.add_argument("--bench", type=Path, default=None, help="Optional kern-edge bench JSON output")
    ap.add_argument("--machine", type=Path, default=ROOT / "machine.toml", help="Optional machine.toml for frac_q16")
    ap.add_argument(
        "--out",
        type=Path,
        default=ROOT / ".kern-edge" / "bringup" / "op_specs.json",
        help="Output op_specs.json path",
    )
    args = ap.parse_args()

    model_cfg = load_toml(ROOT / "model.toml")
    profile_cfg = model_cfg.get("profiles", {}).get(args.profile, {})
    model_name = str(model_cfg.get("model", {}).get("name", "qwen4-35b-a3b-nvfp4"))
    num_layers = int(profile_cfg.get("num_layers", 40))

    frac_q16 = 34497
    if args.machine is not None and args.machine.is_file():
        mcfg = load_toml(args.machine)
        frac_q16 = int(mcfg.get("calib", {}).get("offload_frac_q16", frac_q16))

    manifest = None
    ple_in_ram = False
    idx_fp8 = False
    kv_bytes_per_tok_layer = 2048
    w8_lm_head = False
    w8_gdn = False
    w8_qsa = False
    w8_shared = False
    w8_hc = False
    if args.manifest is not None and args.manifest.is_file():
        manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
        consts = manifest.get("constants", {})
        num_layers = int(consts.get("NUM_LAYERS", num_layers))
        m_bufs = manifest.get("buffers", {})
        ple_buf = m_bufs.get("w.ple.table", {})
        ple_arena = manifest.get("arenas", {}).get(str(ple_buf.get("arena", "")), {})
        ple_in_ram = str(ple_arena.get("tier", "")) == "host_pinned"
        idx_st = manifest.get("states", {}).get("qsa_idx_cache", {})
        idx_fp8 = int(idx_st.get("bytes_per_token", 640)) <= num_layers // 4 * 33
        kv_st = manifest.get("states", {}).get("kv_cache", {})
        if "bytes_per_token" in kv_st and num_layers >= 4:
            kv_bytes_per_tok_layer = int(kv_st["bytes_per_token"]) // (num_layers // 4)
        w8_dtypes = {"i8", "fp8e4m3"}
        w8_lm_head = str(m_bufs.get("w.lm_head", {}).get("dtype", "")) in w8_dtypes
        w8_gdn = str(m_bufs.get("w.l0.gdn.in_all", {}).get("dtype", "")) in w8_dtypes
        w8_qsa = str(m_bufs.get("w.l3.qsa.qkv_idx", {}).get("dtype", "")) in w8_dtypes
        w8_shared = str(m_bufs.get("w.l0.moe.sh_gate_up", {}).get("dtype", "")) in w8_dtypes
        w8_hc = str(m_bufs.get("w.l0.hc_attn.down", {}).get("dtype", "")) in w8_dtypes

    num_qsa = num_layers // 4
    num_gdn = num_layers - num_qsa
    include_ple = num_layers >= 2

    ops = build_base_ops(num_layers=num_layers, num_gdn=num_gdn, num_qsa=num_qsa, frac_q16=frac_q16)
    if ple_in_ram and "nvme_ple_gather" in ops:
        ops["nvme_ple_gather"]["engine"] = "cpu"
        ops["nvme_ple_gather"]["cpu_dram_bytes"] = "tokens * 16 * 128 * 2"
        ops["nvme_ple_gather"]["nvme_bytes"] = 0

    # Also add Stage 2 DFlash2 op specs so spec_decode manifests get 0 NEEDS-SPEC automatically.
    ops.update(
        {
            "dflash_embed_block": {
                "engine": "gpu",
                "op_class": "gather",
                "dtype": "bf16",
                "is_fusable_glue": False,
                "vram_bytes_read": f"8 * {HIDDEN} * 2 + 64",
                "vram_bytes_write": f"8 * {HIDDEN} * 2",
                "flops": 0,
                "pcie_bytes": 0,
                "cpu_dram_bytes": 0,
                "cpu_flops": 0,
                "nvme_bytes": 0,
            },
            "dflash_rmsnorm": {
                "engine": "gpu",
                "op_class": "elementwise_rw",
                "dtype": "bf16",
                "is_fusable_glue": True,
                "vram_bytes_read": f"tokens * {HIDDEN} * 2 + {HIDDEN} * 2",
                "vram_bytes_write": f"tokens * {HIDDEN} * 2",
                "flops": f"tokens * {HIDDEN} * 4",
                "pcie_bytes": 0,
                "cpu_dram_bytes": 0,
                "cpu_flops": 0,
                "nvme_bytes": 0,
            },
            "dflash_grouped_conv": {
                "engine": "gpu",
                "op_class": "elementwise_rw",
                "dtype": "bf16",
                "is_fusable_glue": False,
                "vram_bytes_read": f"8 * ({HIDDEN} + 512) * 2 + 4 * {HIDDEN} * 2",
                "vram_bytes_write": f"8 * {HIDDEN} * 2",
                "flops": f"8 * {HIDDEN} * 6",
                "pcie_bytes": 0,
                "cpu_dram_bytes": 0,
                "cpu_flops": 0,
                "nvme_bytes": 0,
            },
            "dflash_add_rmsnorm": {
                "engine": "gpu",
                "op_class": "elementwise_rw",
                "dtype": "bf16",
                "is_fusable_glue": True,
                "vram_bytes_read": f"tokens * {HIDDEN} * 4 + {HIDDEN} * 2",
                "vram_bytes_write": f"tokens * {HIDDEN} * 4",
                "flops": f"tokens * {HIDDEN} * 5",
                "pcie_bytes": 0,
                "cpu_dram_bytes": 0,
                "cpu_flops": 0,
                "nvme_bytes": 0,
            },
            "dflash_block_qk_norm_rope": {
                "engine": "gpu",
                "op_class": "elementwise_rw",
                "dtype": "bf16",
                "is_fusable_glue": False,
                "vram_bytes_read": "8 * (16 + 2) * 128 * 2 + 2 * 128 * 2 + 8 * 64 * 8",
                "vram_bytes_write": "8 * (16 + 2) * 128 * 2",
                "flops": "8 * (16 + 2) * 128 * 10",
                "pcie_bytes": 0,
                "cpu_dram_bytes": 0,
                "cpu_flops": 0,
                "nvme_bytes": 0,
            },
            "dflash_sliding_gqa_attn": {
                "engine": "gpu",
                "op_class": "attention",
                "dtype": "bf16",
                "is_fusable_glue": False,
                "vram_bytes_read": "8 * 2560 * 2 + min(context, 2048) * 2 * 2 * 128 * 2",
                "vram_bytes_write": "8 * 2048 * 2",
                "flops": "4 * 8 * 16 * min(context, 2048) * 128",
                "pcie_bytes": 0,
                "cpu_dram_bytes": 0,
                "cpu_flops": 0,
                "nvme_bytes": 0,
            },
            "dflash_slice_pred_rows": {
                "engine": "gpu",
                "op_class": "elementwise_rw",
                "dtype": "bf16",
                "is_fusable_glue": True,
                "vram_bytes_read": f"7 * {HIDDEN} * 2",
                "vram_bytes_write": f"7 * {HIDDEN} * 2",
                "flops": 0,
                "pcie_bytes": 0,
                "cpu_dram_bytes": 0,
                "cpu_flops": 0,
                "nvme_bytes": 0,
            },
            "dflash_logits_topk16": {
                "engine": "gpu",
                "op_class": "elementwise_rw",
                "dtype": "fp32",
                "is_fusable_glue": False,
                "vram_bytes_read": f"7 * {VOCAB} * 4",
                "vram_bytes_write": 7 * 16 * 12,
                "flops": f"7 * {VOCAB}",
                "pcie_bytes": 0,
                "cpu_dram_bytes": 0,
                "cpu_flops": 0,
                "nvme_bytes": 0,
            },
            "dflash_selector_walk": {
                "engine": "gpu",
                "op_class": "gather",
                "dtype": "bf16",
                "is_fusable_glue": False,
                "vram_bytes_read": "7 * 16 * 256 * 2 + 7 * 256 * 4",
                "vram_bytes_write": 64,
                "flops": "7 * 16 * 256 * 2",
                "pcie_bytes": 0,
                "cpu_dram_bytes": 0,
                "cpu_flops": 0,
                "nvme_bytes": 0,
            },
            "dflash_verify_argmax": {
                "engine": "gpu",
                "op_class": "elementwise_rw",
                "dtype": "fp32",
                "is_fusable_glue": False,
                "vram_bytes_read": f"8 * {VOCAB} * 4",
                "vram_bytes_write": 64,
                "flops": f"8 * {VOCAB}",
                "pcie_bytes": 0,
                "cpu_dram_bytes": 0,
                "cpu_flops": 0,
                "nvme_bytes": 0,
            },
            "dflash_finalize_accept": {
                "engine": "gpu",
                "op_class": "elementwise_rw",
                "dtype": "fp32",
                "is_fusable_glue": True,
                "vram_bytes_read": f"{VOCAB} * 4 + 128",
                "vram_bytes_write": f"{VOCAB} * 4 + 68",
                "flops": 64,
                "pcie_bytes": 0,
                "cpu_dram_bytes": 0,
                "cpu_flops": 0,
                "nvme_bytes": 0,
            },
            "dflash_stage_layer_bf16": {
                "engine": "gpu",
                "op_class": "elementwise_rw",
                "dtype": "bf16",
                "is_fusable_glue": True,
                "vram_bytes_read": "8 * 8192 * 2",
                "vram_bytes_write": "8 * 8192 * 2",
                "flops": 0,
                "pcie_bytes": 0,
                "cpu_dram_bytes": 0,
                "cpu_flops": 0,
                "nvme_bytes": 0,
            },
            "dflash_commit_ple": {
                "engine": "gpu",
                "op_class": "elementwise_rw",
                "dtype": "bf16",
                "is_fusable_glue": False,
                "vram_bytes_read": "17 * 8192 * 2 + 128",
                "vram_bytes_write": "9 * 8192 * 2 + 16",
                "flops": 0,
                "pcie_bytes": 0,
                "cpu_dram_bytes": 0,
                "cpu_flops": 0,
                "nvme_bytes": 0,
            },
            "dflash_commit_gdn_conv_all": {
                "engine": "gpu",
                "op_class": "elementwise_rw",
                "dtype": "bf16",
                "is_fusable_glue": False,
                "vram_bytes_read": "30 * 11 * 8192 * 2",
                "vram_bytes_write": "30 * 3 * 8192 * 2",
                "flops": 0,
                "pcie_bytes": 0,
                "cpu_dram_bytes": 0,
                "cpu_flops": 0,
                "nvme_bytes": 0,
            },
            "dflash_commit_gdn_ssm_all": {
                "engine": "gpu",
                "op_class": "attention",
                "dtype": "fp32",
                "is_fusable_glue": False,
                "vram_bytes_read": "30 * 32 * 128 * 128 * 4 + 30 * 6 * 8192 * 2",
                "vram_bytes_write": "30 * 32 * 128 * 128 * 4",
                "flops": "6 * 30 * 32 * 128 * 128 * 6",
                "pcie_bytes": 0,
                "cpu_dram_bytes": 0,
                "cpu_flops": 0,
                "nvme_bytes": 0,
            },
            "dflash_commit_qsa_idx_all": {
                "engine": "gpu",
                "op_class": "elementwise_rw",
                "dtype": "bf16",
                "is_fusable_glue": False,
                "vram_bytes_read": "10 * 12 * 128 * 2",
                "vram_bytes_write": "10 * 6 * 128 * 2",
                "flops": "10 * 6 * 128 * 8",
                "pcie_bytes": 0,
                "cpu_dram_bytes": 0,
                "cpu_flops": 0,
                "nvme_bytes": 0,
            },
            "dflash_attn_sliding": {
                "engine": "gpu",
                "op_class": "attention",
                "dtype": "bf16",
                "is_fusable_glue": False,
                "vram_bytes_read": "8 * 2560 * 2 + min(context, 2048) * 2 * 2 * 128 * 2",
                "vram_bytes_write": "8 * 2048 * 2",
                "flops": "4 * 8 * 16 * min(context, 2048) * 128",
                "pcie_bytes": 0,
                "cpu_dram_bytes": 0,
                "cpu_flops": 0,
                "nvme_bytes": 0,
            },
            "dflash_residual_add": {
                "engine": "gpu",
                "op_class": "elementwise_rw",
                "dtype": "bf16",
                "is_fusable_glue": True,
                "vram_bytes_read": f"8 * {HIDDEN} * 4",
                "vram_bytes_write": f"8 * {HIDDEN} * 2",
                "flops": f"8 * {HIDDEN}",
                "pcie_bytes": 0,
                "cpu_dram_bytes": 0,
                "cpu_flops": 0,
                "nvme_bytes": 0,
            },
            "dflash_topk16_and_select": {
                "engine": "gpu",
                "op_class": "gather",
                "dtype": "bf16",
                "is_fusable_glue": False,
                "vram_bytes_read": f"7 * {VOCAB} * 4 + 7 * 16 * 256 * 4",
                "vram_bytes_write": 128,
                "flops": f"7 * {VOCAB} + 7 * 16 * 256 * 2",
                "pcie_bytes": 0,
                "cpu_dram_bytes": 0,
                "cpu_flops": 0,
                "nvme_bytes": 0,
            },
            "dflash_capture_tap": {
                "engine": "gpu",
                "op_class": "elementwise_rw",
                "dtype": "bf16",
                "is_fusable_glue": True,
                "vram_bytes_read": f"tokens * {HIDDEN} * 2",
                "vram_bytes_write": f"tokens * {HIDDEN} * 2",
                "flops": 0,
                "pcie_bytes": 0,
                "cpu_dram_bytes": 0,
                "cpu_flops": 0,
                "nvme_bytes": 0,
            },
            "dflash_verify_and_accept": {
                "engine": "gpu",
                "op_class": "elementwise_rw",
                "dtype": "fp32",
                "is_fusable_glue": False,
                "vram_bytes_read": f"8 * {VOCAB} * 4",
                "vram_bytes_write": 128,
                "flops": f"8 * {VOCAB}",
                "pcie_bytes": 0,
                "cpu_dram_bytes": 0,
                "cpu_flops": 0,
                "nvme_bytes": 0,
            },
            "dflash_ctx_kv_store": {
                "engine": "gpu",
                "op_class": "elementwise_rw",
                "dtype": "bf16",
                "is_fusable_glue": False,
                "vram_bytes_read": "tokens * 512 * 2 + 1024",
                "vram_bytes_write": "tokens * 512 * 2",
                "flops": "tokens * 512 * 4",
                "pcie_bytes": 0,
                "cpu_dram_bytes": 0,
                "cpu_flops": 0,
                "nvme_bytes": 0,
            },
            "dflash_ctx_kv_store_static": {
                "engine": "gpu",
                "op_class": "elementwise_rw",
                "dtype": "bf16",
                "is_fusable_glue": False,
                "vram_bytes_read": "tokens * 512 * 2 + 1024",
                "vram_bytes_write": "tokens * 512 * 2",
                "flops": "tokens * 512 * 4",
                "pcie_bytes": 0,
                "cpu_dram_bytes": 0,
                "cpu_flops": 0,
                "nvme_bytes": 0,
            },
            "dflash_ctx_kv_store_dyn": {
                "engine": "gpu",
                "op_class": "elementwise_rw",
                "dtype": "bf16",
                "is_fusable_glue": False,
                "vram_bytes_read": "8 * 512 * 2 + 1024",
                "vram_bytes_write": "8 * 512 * 2",
                "flops": "8 * 512 * 4",
                "pcie_bytes": 0,
                "cpu_dram_bytes": 0,
                "cpu_flops": 0,
                "nvme_bytes": 0,
            },
            "init_dflash_rope_table": {
                "engine": "gpu",
                "op_class": "elementwise_write",
                "dtype": "fp32",
                "is_fusable_glue": False,
                "vram_bytes_read": 0,
                "vram_bytes_write": 40960 * 64 * 4 * 2,
                "flops": 40960 * 64 * 4,
                "pcie_bytes": 0,
                "cpu_dram_bytes": 0,
                "cpu_flops": 0,
                "nvme_bytes": 0,
            },
            "dflash_silu_mul_mlp": {
                "engine": "gpu",
                "op_class": "elementwise_rw",
                "dtype": "bf16",
                "is_fusable_glue": True,
                "vram_bytes_read": "8 * 6144 * 4",
                "vram_bytes_write": "8 * 6144 * 2",
                "flops": "8 * 6144 * 5",
                "pcie_bytes": 0,
                "cpu_dram_bytes": 0,
                "cpu_flops": 0,
                "nvme_bytes": 0,
            },
            "dflash_stage_gdn_qkv": {
                "engine": "gpu",
                "op_class": "elementwise_rw",
                "dtype": "bf16",
                "is_fusable_glue": True,
                "vram_bytes_read": "8 * 8192 * 2",
                "vram_bytes_write": "8 * 8192 * 2",
                "flops": 0,
                "pcie_bytes": 0,
                "cpu_dram_bytes": 0,
                "cpu_flops": 0,
                "nvme_bytes": 0,
            },
            "dflash_stage_gdn_ab": {
                "engine": "gpu",
                "op_class": "elementwise_rw",
                "dtype": "bf16",
                "is_fusable_glue": True,
                "vram_bytes_read": "8 * 32 * 2",
                "vram_bytes_write": "8 * 32 * 2",
                "flops": 0,
                "pcie_bytes": 0,
                "cpu_dram_bytes": 0,
                "cpu_flops": 0,
                "nvme_bytes": 0,
            },
            "dflash_stage_qsa_idx": {
                "engine": "gpu",
                "op_class": "elementwise_rw",
                "dtype": "bf16",
                "is_fusable_glue": True,
                "vram_bytes_read": "8 * 640 * 2",
                "vram_bytes_write": "8 * 640 * 2",
                "flops": 0,
                "pcie_bytes": 0,
                "cpu_dram_bytes": 0,
                "cpu_flops": 0,
                "nvme_bytes": 0,
            },
            "dflash_commit_target_states": {
                "engine": "gpu",
                "op_class": "attention",
                "dtype": "fp32",
                "is_fusable_glue": False,
                "vram_bytes_read": "30 * 32 * 128 * 128 * 4",
                "vram_bytes_write": "30 * 32 * 128 * 128 * 4",
                "flops": "6 * 30 * 32 * 128 * 128 * 6",
                "pcie_bytes": 0,
                "cpu_dram_bytes": 0,
                "cpu_flops": 0,
                "nvme_bytes": 0,
            },
            # Round 2 fused ops (GEMM concat, HC MMA, router, out_proj, strided staging)
            "init_zero_u32": {
                "engine": "gpu",
                "op_class": "elementwise_write",
                "dtype": "fp32",
                "is_fusable_glue": True,
                "vram_bytes_read": 0,
                "vram_bytes_write": 4,
                "flops": 0,
                "pcie_bytes": 0,
                "cpu_dram_bytes": 0,
                "cpu_flops": 0,
                "nvme_bytes": 0,
            },
            "hc_down_silu_inj_mma": {
                "engine": "gpu",
                "op_class": "gemm",
                "dtype": "bf16",
                "is_fusable_glue": False,
                "vram_bytes_read": f"tokens * {HC_HIDDEN} * 2 + ({HC_LOWRANK} + {HC_COUNT}) * {HC_HIDDEN} * 2",
                "vram_bytes_write": f"tokens * ({HC_LOWRANK} * 2 + {HC_COUNT} * 4)",
                "flops": f"2 * tokens * ({HC_LOWRANK} + {HC_COUNT}) * {HC_HIDDEN}",
                "pcie_bytes": 0,
                "cpu_dram_bytes": 0,
                "cpu_flops": 0,
                "nvme_bytes": 0,
            },
            "hc_down_silu_only_mma": {
                "engine": "gpu",
                "op_class": "gemm",
                "dtype": "bf16",
                "is_fusable_glue": False,
                "vram_bytes_read": f"tokens * {HC_HIDDEN} * 2 + {HC_LOWRANK} * {HC_HIDDEN} * 2",
                "vram_bytes_write": f"tokens * {HC_LOWRANK} * 2",
                "flops": f"2 * tokens * {HC_LOWRANK} * {HC_HIDDEN}",
                "pcie_bytes": 0,
                "cpu_dram_bytes": 0,
                "cpu_flops": 0,
                "nvme_bytes": 0,
            },
            "hc_up_mix_mma": {
                "engine": "gpu",
                "op_class": "gemm",
                "dtype": "bf16",
                "is_fusable_glue": False,
                "vram_bytes_read": f"tokens * ({HC_LOWRANK} + {HC_HIDDEN}) * 2 + {HC_HIDDEN} * {HC_LOWRANK} * 2",
                "vram_bytes_write": f"tokens * {HIDDEN} * 2",
                "flops": f"2 * tokens * {HC_HIDDEN} * {HC_LOWRANK} + tokens * {HC_HIDDEN} * 4",
                "pcie_bytes": 0,
                "cpu_dram_bytes": 0,
                "cpu_flops": 0,
                "nvme_bytes": 0,
            },
            "out_proj_hc_combine_bf16": {
                "engine": "gpu",
                "op_class": "gemm",
                "dtype": "bf16",
                "is_fusable_glue": False,
                "vram_bytes_read": f"tokens * (4096 + {HC_HIDDEN}) * 2 + {HIDDEN} * 4096 * 2 + tokens * 16",
                "vram_bytes_write": f"tokens * {HC_HIDDEN} * 2",
                "flops": f"2 * tokens * {HIDDEN} * 4096 + tokens * {HC_HIDDEN} * 2",
                "pcie_bytes": 0,
                "cpu_dram_bytes": 0,
                "cpu_flops": 0,
                "nvme_bytes": 0,
            },
            "moe_router_gemv_g256": {
                "engine": "gpu",
                "op_class": "gemm",
                "dtype": "bf16",
                "is_fusable_glue": False,
                "vram_bytes_read": f"tokens * {HIDDEN} * 2 + {NUM_EXPERTS} * {HIDDEN} * 2",
                "vram_bytes_write": f"tokens * {NUM_EXPERTS} * 4",
                "flops": f"2 * tokens * {NUM_EXPERTS} * {HIDDEN}",
                "pcie_bytes": 0,
                "cpu_dram_bytes": 0,
                "cpu_flops": 0,
                "nvme_bytes": 0,
            },
            "moe_router_gemm_prefill_f32": {
                "engine": "gpu",
                "op_class": "gemm",
                "dtype": "bf16",
                "is_fusable_glue": False,
                "vram_bytes_read": f"tokens * {HIDDEN} * 2 + {NUM_EXPERTS} * {HIDDEN} * 2",
                "vram_bytes_write": f"tokens * {NUM_EXPERTS} * 4",
                "flops": f"2 * tokens * {NUM_EXPERTS} * {HIDDEN}",
                "pcie_bytes": 0,
                "cpu_dram_bytes": 0,
                "cpu_flops": 0,
                "nvme_bytes": 0,
            },
            "moe_topk_plan_and_publish": {
                "engine": "gpu",
                "op_class": "elementwise_rw",
                "dtype": "fp32",
                "is_fusable_glue": False,
                "vram_bytes_read": f"tokens * {NUM_EXPERTS} * 4 + 10240 * 12",
                "vram_bytes_write": f"tokens * {TOP_K} * 12 + 4096",
                "flops": f"tokens * {NUM_EXPERTS} * 8",
                "pcie_bytes": 64,
                "cpu_dram_bytes": 64,
                "cpu_flops": 0,
                "nvme_bytes": 0,
            },
            "moe_combine_shared_hc": {
                "engine": "gpu",
                "op_class": "elementwise_rw",
                "dtype": "bf16",
                "is_fusable_glue": False,
                "vram_bytes_read": f"tokens * ({TOP_K} * {HIDDEN} * 4 + {HIDDEN} * 4 + {HC_HIDDEN} * 2 + 16) + {HIDDEN} * 2",
                "vram_bytes_write": f"tokens * {HC_HIDDEN} * 2",
                "flops": f"tokens * ({TOP_K} * {HIDDEN} + {HC_HIDDEN} * 2)",
                "pcie_bytes": 0,
                "cpu_dram_bytes": 0,
                "cpu_flops": 0,
                "nvme_bytes": 0,
            },
            "moe_gpu_nvfp4_gate_up_prefill": {
                "engine": "gpu",
                "op_class": "gemm",
                "dtype": "fp4",
                "is_fusable_glue": False,
                "vram_bytes_read": f"min(256, tokens * {TOP_K}) * 1179648 + tokens * {HIDDEN} * 2",
                "vram_bytes_write": f"tokens * {TOP_K} * {MOE_INTER} * 2",
                "flops": f"tokens * {TOP_K} * 4 * {HIDDEN} * {MOE_INTER}",
                "pcie_bytes": 0,
                "cpu_dram_bytes": 0,
                "cpu_flops": 0,
                "nvme_bytes": 0,
            },
            "moe_gpu_nvfp4_down_prefill": {
                "engine": "gpu",
                "op_class": "gemm",
                "dtype": "fp4",
                "is_fusable_glue": False,
                "vram_bytes_read": f"min(256, tokens * {TOP_K}) * 589824 + tokens * {TOP_K} * {MOE_INTER} * 2",
                "vram_bytes_write": f"tokens * {TOP_K} * {HIDDEN} * 4",
                "flops": f"tokens * {TOP_K} * 2 * {HIDDEN} * {MOE_INTER}",
                "pcie_bytes": 0,
                "cpu_dram_bytes": 0,
                "cpu_flops": 0,
                "nvme_bytes": 0,
            },
            "silu_mul_bf16_interleaved": {
                "engine": "gpu",
                "op_class": "elementwise_rw",
                "dtype": "bf16",
                "is_fusable_glue": True,
                "vram_bytes_read": f"tokens * {SHARED_INTER} * 4",
                "vram_bytes_write": f"tokens * {SHARED_INTER} * 2",
                "flops": f"tokens * {SHARED_INTER} * 5",
                "pcie_bytes": 0,
                "cpu_dram_bytes": 0,
                "cpu_flops": 0,
                "nvme_bytes": 0,
            },
            "gdn_conv1d_silu_stage": {
                "engine": "gpu",
                "op_class": "elementwise_rw",
                "dtype": "bf16",
                "is_fusable_glue": False,
                "vram_bytes_read": "tokens * 8256 * 2 + 8192 * 14",
                "vram_bytes_write": "tokens * (8192 * 3 + 64) * 2 + 8192 * 6",
                "flops": "tokens * 8192 * 10",
                "pcie_bytes": 0,
                "cpu_dram_bytes": 0,
                "cpu_flops": 0,
                "nvme_bytes": 0,
            },
            "qsa_indexer_update_k_stage": {
                "engine": "gpu",
                "op_class": "elementwise_rw",
                "dtype": "bf16",
                "is_fusable_glue": False,
                "vram_bytes_read": "tokens * 640 * 2 + 128 * 10",
                "vram_bytes_write": "tokens * 640 * 2 + (tokens / 4 + 4) * 128 * 2",
                "flops": "tokens * 128 * 10",
                "pcie_bytes": 0,
                "cpu_dram_bytes": 0,
                "cpu_flops": 0,
                "nvme_bytes": 0,
            },
            "init_one_f32": {
                "engine": "gpu",
                "op_class": "elementwise_write",
                "dtype": "fp32",
                "is_fusable_glue": True,
                "vram_bytes_read": 0,
                "vram_bytes_write": 4,
                "flops": 0,
                "pcie_bytes": 0,
                "cpu_dram_bytes": 0,
                "cpu_flops": 0,
                "nvme_bytes": 0,
            },
            "derive_bf16_to_fp8_rowwise": {
                "engine": "gpu",
                "op_class": "elementwise_rw",
                "dtype": "fp8",
                "is_fusable_glue": False,
                "vram_bytes_read": 0,
                "vram_bytes_write": f"{HIDDEN} * {HIDDEN}",
                "flops": f"{HIDDEN} * {HIDDEN} * 2",
                "pcie_bytes": f"{HIDDEN} * {HIDDEN} * 2",
                "cpu_dram_bytes": f"{HIDDEN} * {HIDDEN} * 2",
                "cpu_flops": 0,
                "nvme_bytes": 0,
            },
            "gemm_fp8_m8_df_gate_up_silu": {
                "engine": "gpu",
                "op_class": "gemm",
                "dtype": "fp8",
                "is_fusable_glue": False,
                "vram_bytes_read": f"8 * {HIDDEN} * 2 + 12288 * {HIDDEN} + 12288 * 4",
                "vram_bytes_write": "8 * 6144 * 2",
                "flops": f"2 * 8 * 12288 * {HIDDEN} + 8 * 6144 * 5",
                "pcie_bytes": 0,
                "cpu_dram_bytes": 0,
                "cpu_flops": 0,
                "nvme_bytes": 0,
            },
            "out_proj_hc_combine_fp8": {
                "engine": "gpu",
                "op_class": "gemm",
                "dtype": "fp8",
                "is_fusable_glue": False,
                "vram_bytes_read": f"tokens * (4096 + {HC_HIDDEN}) * 2 + {HIDDEN} * 4096 + {HIDDEN} * 4 + tokens * 16",
                "vram_bytes_write": f"tokens * {HC_HIDDEN} * 2",
                "flops": f"2 * tokens * {HIDDEN} * 4096 + tokens * {HC_HIDDEN} * 2",
                "pcie_bytes": 0,
                "cpu_dram_bytes": 0,
                "cpu_flops": 0,
                "nvme_bytes": 0,
            },
            "derive_bf16_to_q8b128": {
                "engine": "gpu",
                "op_class": "elementwise_rw",
                "dtype": "int8",
                "is_fusable_glue": False,
                "vram_bytes_read": 0,
                "vram_bytes_write": f"{HIDDEN} * {HIDDEN}",
                "flops": f"{HIDDEN} * {HIDDEN} * 2",
                "pcie_bytes": f"{HIDDEN} * {HIDDEN} * 2",
                "cpu_dram_bytes": f"{HIDDEN} * {HIDDEN} * 2",
                "cpu_flops": 0,
                "nvme_bytes": 0,
            },
            "out_proj_hc_combine_q8b128": {
                "engine": "gpu",
                "op_class": "gemm",
                "dtype": "int8",
                "is_fusable_glue": False,
                "vram_bytes_read": f"tokens * (4096 + {HC_HIDDEN}) * 2 + {HIDDEN} * 4096 + {HIDDEN} * 64 + tokens * 16",
                "vram_bytes_write": f"tokens * {HC_HIDDEN} * 2",
                "flops": f"2 * tokens * {HIDDEN} * 4096 + tokens * {HC_HIDDEN} * 2",
                "pcie_bytes": 0,
                "cpu_dram_bytes": 0,
                "cpu_flops": 0,
                "nvme_bytes": 0,
            },
            "hc_down_silu_inj_q8b128": {
                "engine": "gpu",
                "op_class": "gemm",
                "dtype": "int8",
                "is_fusable_glue": False,
                "vram_bytes_read": f"tokens * {HC_HIDDEN} * 2 + {HC_LOWRANK} * {HC_HIDDEN} + {HC_LOWRANK} * ({HC_HIDDEN} // 128) * 2 + {HC_COUNT} * {HC_HIDDEN} * 2",
                "vram_bytes_write": f"tokens * ({HC_LOWRANK} * 2 + {HC_COUNT} * 4)",
                "flops": f"2 * tokens * ({HC_LOWRANK} + {HC_COUNT}) * {HC_HIDDEN}",
                "pcie_bytes": 0,
                "cpu_dram_bytes": 0,
                "cpu_flops": 0,
                "nvme_bytes": 0,
            },
            "hc_down_silu_only_q8b128": {
                "engine": "gpu",
                "op_class": "gemm",
                "dtype": "int8",
                "is_fusable_glue": False,
                "vram_bytes_read": f"tokens * {HC_HIDDEN} * 2 + {HC_LOWRANK} * {HC_HIDDEN} + {HC_LOWRANK} * ({HC_HIDDEN} // 128) * 2",
                "vram_bytes_write": f"tokens * {HC_LOWRANK} * 2",
                "flops": f"2 * tokens * {HC_LOWRANK} * {HC_HIDDEN}",
                "pcie_bytes": 0,
                "cpu_dram_bytes": 0,
                "cpu_flops": 0,
                "nvme_bytes": 0,
            },
            "hc_up_mix_q8b128": {
                "engine": "gpu",
                "op_class": "gemm",
                "dtype": "int8",
                "is_fusable_glue": False,
                "vram_bytes_read": f"tokens * ({HC_LOWRANK} + {HC_HIDDEN}) * 2 + {HC_HIDDEN} * {HC_LOWRANK} + {HC_HIDDEN} * ({HC_LOWRANK} // 128) * 2",
                "vram_bytes_write": f"tokens * {HIDDEN} * 2",
                "flops": f"2 * tokens * {HC_HIDDEN} * {HC_LOWRANK} + tokens * {HC_HIDDEN} * 4",
                "pcie_bytes": 0,
                "cpu_dram_bytes": 0,
                "cpu_flops": 0,
                "nvme_bytes": 0,
            },
            "gemm_q8_m8_sh_gate_up_silu": {
                "engine": "gpu",
                "op_class": "gemm",
                "dtype": "int8",
                "is_fusable_glue": False,
                "vram_bytes_read": f"tokens * {HIDDEN} * 2 + 1024 * {HIDDEN} + 1024 * ({HIDDEN} // 128) * 2",
                "vram_bytes_write": "tokens * 512 * 2",
                "flops": f"2 * tokens * 1024 * {HIDDEN} + tokens * 512 * 4",
                "pcie_bytes": 0,
                "cpu_dram_bytes": 0,
                "cpu_flops": 0,
                "nvme_bytes": 0,
            },
            "dflash_selector_walk_fp8": {
                "engine": "gpu",
                "op_class": "elementwise_rw",
                "dtype": "fp8",
                "is_fusable_glue": False,
                "vram_bytes_read": "7 * (17 * 256 + 17 * 4 + 256 * 2 + 16 * 12)",
                "vram_bytes_write": "8 * 8",
                "flops": "7 * 16 * 256 * 2",
                "pcie_bytes": 0,
                "cpu_dram_bytes": 0,
                "cpu_flops": 0,
                "nvme_bytes": 0,
            },
            "dflash_selector_walk_stoch": {
                "engine": "gpu",
                "op_class": "elementwise_rw",
                "dtype": "bf16",
                "is_fusable_glue": False,
                "vram_bytes_read": "7 * (17 * 256 * 2 + 256 * 2 + 16 * 12)",
                "vram_bytes_write": "8 * 8 + 7 * 17 * 4 + 4",
                "flops": "7 * 16 * 256 * 2",
                "pcie_bytes": 0,
                "cpu_dram_bytes": 0,
                "cpu_flops": 0,
                "nvme_bytes": 0,
            },
            "dflash_selector_walk_fp8_stoch": {
                "engine": "gpu",
                "op_class": "elementwise_rw",
                "dtype": "fp8",
                "is_fusable_glue": False,
                "vram_bytes_read": "7 * (17 * 256 + 17 * 4 + 256 * 2 + 16 * 12)",
                "vram_bytes_write": "8 * 8 + 7 * 17 * 4 + 4",
                "flops": "7 * 16 * 256 * 2",
                "pcie_bytes": 0,
                "cpu_dram_bytes": 0,
                "cpu_flops": 0,
                "nvme_bytes": 0,
            },
            "dflash_verify_sample_split16": {
                "engine": "gpu",
                "op_class": "reduction",
                "dtype": "fp32",
                "is_fusable_glue": False,
                "vram_bytes_read": f"8 * {VOCAB} * 4 + 7 * 16 * 12",
                "vram_bytes_write": "8 * 12 + 8 * 16 * 8",
                "flops": f"8 * {VOCAB} * 2",
                "pcie_bytes": 0,
                "cpu_dram_bytes": 0,
                "cpu_flops": 0,
                "nvme_bytes": 0,
            },
            "dflash_finalize_accept_stoch": {
                "engine": "gpu",
                "op_class": "elementwise_rw",
                "dtype": "fp32",
                "is_fusable_glue": False,
                "vram_bytes_read": f"{VOCAB} * 4 + 8 * 20",
                "vram_bytes_write": f"{VOCAB} * 4 + 8 * 8 + 4",
                "flops": 64,
                "pcie_bytes": 0,
                "cpu_dram_bytes": 0,
                "cpu_flops": 0,
                "nvme_bytes": 0,
            },
            "init_i32_scalar": {
                "engine": "gpu",
                "op_class": "elementwise_write",
                "dtype": "fp32",
                "launch_only": True,
                "vram_bytes_read": 0,
                "vram_bytes_write": 4,
                "flops": 0,
                "pcie_bytes": 0,
                "cpu_dram_bytes": 0,
                "cpu_flops": 0,
                "nvme_bytes": 0,
            },
            "gpu_sample_logits_split32": {
                "engine": "gpu",
                "op_class": "reduction",
                "dtype": "fp32",
                "is_fusable_glue": False,
                "vram_bytes_read": f"seqs * {VOCAB} * 4",
                "vram_bytes_write": "seqs * (8 + 32 * 8)",
                "flops": f"seqs * {VOCAB} * 2",
                "pcie_bytes": 0,
                "cpu_dram_bytes": 0,
                "cpu_flops": 0,
                "nvme_bytes": 0,
            },
            "gemm_fp8_m8_df_gate_up_silu": {
                "engine": "gpu",
                "op_class": "gemm",
                "dtype": "fp8",
                "is_fusable_glue": False,
                "vram_bytes_read": f"tokens * {HIDDEN} * 2 + 12288 * {HIDDEN} + 12288 * 4",
                "vram_bytes_write": "tokens * 6144 * 2",
                "flops": f"2 * tokens * 12288 * {HIDDEN} + tokens * 6144 * 4",
                "pcie_bytes": 0,
                "cpu_dram_bytes": 0,
                "cpu_flops": 0,
                "nvme_bytes": 0,
            },
        }
    )
    for ak_dst, ak_src in (
        ("qsa_qk_norm_rope_cache_ak", "qsa_qk_norm_rope_cache"),
        ("qsa_indexer_score_topk_ak", "qsa_indexer_score_topk"),
        ("qsa_indexer_score_topk_prefill", "qsa_indexer_score_topk"),
        ("qsa_sparse_gqa_attn_and_gate_ak", "qsa_sparse_gqa_attn_and_gate"),
        ("moe_topk_plan_and_publish_ak", "moe_topk_plan_and_publish"),
    ):
        if ak_src in ops:
            ops[ak_dst] = dict(ops[ak_src])

    if manifest is not None:
        m_consts = manifest.get("constants", {})
        for op_name in sorted(manifest.get("ops", {}).keys()):
            if op_name in ops:
                continue
            if op_name.startswith(("gemm_fp8_m8_", "gemm_fp8_pf_", "gemm_q8_m8_", "gemm_q8_pf_")):
                is_f32 = op_name.endswith("_f32")
                is_q8 = op_name.startswith("gemm_q8_")
                for pfx in ("gemm_fp8_m8_", "gemm_fp8_pf_", "gemm_q8_m8_", "gemm_q8_pf_"):
                    if op_name.startswith(pfx):
                        tag = op_name[len(pfx) :]
                        break
                if is_f32:
                    tag = tag[:-4]
                n_val = int(m_consts.get(tag, HIDDEN))
                out_b = 4 if is_f32 else 2
                scale_b = (n_val * (HIDDEN // 128) * 4) if is_q8 else (n_val * 4)
                ops[op_name] = {
                    "engine": "gpu",
                    "op_class": "gemm",
                    "dtype": "int8" if is_q8 else "fp8",
                    "is_fusable_glue": False,
                    "vram_bytes_read": f"tokens * {HIDDEN} * 2 + {n_val} * {HIDDEN} + {scale_b}",
                    "vram_bytes_write": f"tokens * {n_val} * {out_b}",
                    "flops": f"2 * tokens * {n_val} * {HIDDEN}",
                    "pcie_bytes": 0,
                    "cpu_dram_bytes": 0,
                    "cpu_flops": 0,
                    "nvme_bytes": 0,
                }
        manifest_ops = set(manifest.get("ops", {}).keys())
        missing = sorted(manifest_ops - set(ops.keys()))
        if missing:
            raise SystemExit(f"NEEDS-SPEC: manifest op(s) missing from op_specs.json: {', '.join(missing)}")

    scenarios_summary: dict[str, dict[str, Any]] = {}
    src_scenarios: list[dict[str, Any]] = []
    if args.bench is not None and args.bench.is_file():
        bench = json.loads(args.bench.read_text(encoding="utf-8"))
        src_scenarios = list(bench.get("scenarios", []))
    elif args.workload is not None and args.workload.is_file():
        wcfg = load_toml(args.workload)
        src_scenarios = list(wcfg.get("scenarios", []))

    for sc in src_scenarios:
        name = str(sc["name"])
        rows = int(sc.get("rows", sc.get("tokens", 1)))
        seqs = int(sc.get("seqs", 1))
        context = int(sc.get("context", max(rows, 1)))
        tel = sc.get("telemetry", {})
        obs_miss = (
            0.0
            if isinstance(tel, dict)
            and "cpu_dispatches" in tel
            and int(tel.get("cpu_dispatches", 0)) == 0
            and int(tel.get("pcie_bytes", 0)) == 0
            else None
        )
        scenarios_summary[name] = compute_scenario_totals(
            num_layers=num_layers,
            num_gdn=num_gdn,
            num_qsa=num_qsa,
            rows=rows,
            seqs=seqs,
            context=context,
            frac_q16=frac_q16,
            include_ple=include_ple,
            miss_frac=obs_miss,
            ple_in_ram=ple_in_ram,
            idx_fp8=idx_fp8,
            kv_bytes_per_tok_layer=kv_bytes_per_tok_layer,
            w8_lm_head=w8_lm_head,
            w8_gdn=w8_gdn,
            w8_qsa=w8_qsa,
            w8_shared=w8_shared,
            w8_hc=w8_hc,
        )

    doc = {
        "schema_version": 1,
        "model": model_name,
        "profile": args.profile,
        "engines": ["gpu", "pcie", "cpu", "nvme"],
        "constants": {
            "DIM": HIDDEN,
            "NUM_LAYERS": num_layers,
            "NUM_GDN_LAYERS": num_gdn,
            "NUM_QSA_LAYERS": num_qsa,
            "NUM_EXPERTS": NUM_EXPERTS,
            "TOP_K": TOP_K,
            "cpu_peak_gflops": 0,
        },
        "scenarios": scenarios_summary,
        "ops": ops,
        "patterns": {},
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {args.out} ({len(ops)} ops, {len(scenarios_summary)} scenarios, 0 NEEDS-SPEC)")


if __name__ == "__main__":
    main()
