#!/usr/bin/env python3
"""Self-contained `edge-1` manifest generator for Qwen4-35B-A3B-NVFP4 (+ DFlash2).

Emits a valid `schema_version: "edge-1"` manifest into:
  `artifacts/manifests/<gpu_arch>-<cpu_isa>/<profile>.json`
and optionally writes gitignored `kaze-edge.toml` (`--write-config`) and validates
the output via `kaze-edge verify --json` (unless `--no-verify`).
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
from typing import Any

try:
    import tomllib
except ModuleNotFoundError:  # pragma: no cover - Python 3.10 fallback
    import tomli as tomllib  # type: ignore[no-redef]

ROOT = Path(__file__).resolve().parents[1]

# Fixed Qwen4-35B-A3B-NVFP4 architecture constants (text language model only).
VOCAB = 248320
HIDDEN = 2048
HC_COUNT = 4
HC_HIDDEN = HIDDEN * HC_COUNT  # 8192
HC_LOWRANK = 256

GDN_CONV_DIM = 8192
GDN_V_DIM = 4096
GDN_V_HEADS = 32
GDN_HEAD_DIM = 128
GDN_IN_ALL = GDN_CONV_DIM + GDN_V_DIM + GDN_V_HEADS + GDN_V_HEADS  # 12352 (qkv + z + a + b)

QSA_Q_HEADS = 16
QSA_KV_HEADS = 2
QSA_HEAD_DIM = 256
QSA_Q_OUT = QSA_Q_HEADS * QSA_HEAD_DIM * 2  # 8192 (Q + gate interleaved per head)
QSA_KV_OUT = QSA_KV_HEADS * QSA_HEAD_DIM  # 512
QSA_O_IN = QSA_Q_HEADS * QSA_HEAD_DIM  # 4096
QSA_IDX_OUT = 640  # 4*128 Q + 1*128 K
QSA_QKV_IDX = QSA_Q_OUT + QSA_KV_OUT + QSA_KV_OUT + QSA_IDX_OUT  # 9856 (q_and_gate + k + v + idx_qk)
QSA_ROPE_HALF = 32  # partial rotary dim 64 / 2
QSA_PAGE_TOKENS = 16
QSA_COMPRESS_RATIO = 4

NUM_EXPERTS = 256
TOP_K = 8
MOE_INTER = 512
MOE_SH_GATE_UP = MOE_INTER * 2  # 1024 (gate + up)
EXPERT_W_BYTES = 1572864  # 3 * 524288 (gate_w, up_w, down_w, U8)
EXPERT_S_BYTES = 196608  # 3 * 65536 (gate_s, up_s, down_s, FP8 E4M3)
EXPERT_BYTES = EXPERT_W_BYTES + EXPERT_S_BYTES  # 1,769,472 B total per expert slot

PLE_SHARDS = 128
PLE_SHARD_ROWS = 1250028
PLE_TOTAL_ROWS = PLE_SHARDS * PLE_SHARD_ROWS  # 160,003,584
PLE_ROW_BYTES = 128
PLE_RAM_THRESHOLD_MIB = 65536  # >= 64 GiB host RAM -> keep 19.07 GiB w.ple.table RAM-resident (with ssd_ro overflow)

GPU_PLAN_BYTES = 219200
CPU_PLAN_BYTES = 217152

# Stage 2 DFlash2 speculative drafter constants (`Qwen4-35B-A3B-Dflash2`).
DFLASH_BLOCK = 8
DFLASH_PRED_ROWS = 7
DFLASH_NUM_LAYERS = 5
DFLASH_Q_HEADS = 16
DFLASH_KV_HEADS = 2
DFLASH_HEAD_DIM = 128
DFLASH_ROPE_HALF = 64
DFLASH_KV_OUT = DFLASH_KV_HEADS * DFLASH_HEAD_DIM  # 256
DFLASH_QKV_OUT = HIDDEN + DFLASH_KV_OUT * 2  # 2560 (q + k + v)
DFLASH_CTX_KV_OUT = DFLASH_KV_OUT * 2  # 512 (k + v)
DFLASH_MLP_INTER = 6144
DFLASH_MLP_GATE_UP = DFLASH_MLP_INTER * 2  # 12288 (gate + up)
DFLASH_CONV_OUT = 512
DFLASH_RING_SLOTS = 2064  # 2048 sliding window + 16 slack
DFLASH_TOP_K = 16
DFLASH_SEL_RANK = 256
DFLASH_MASK_TOKEN = 248077
DFLASH_TAP_TARGET_LAYERS = (20, 24, 28, 32, 36)  # +1 over target_layer_ids [19, 23, 27, 31, 35]
DFLASH_TAP_WIDTH = len(DFLASH_TAP_TARGET_LAYERS) * HIDDEN  # 10240
DFLASH_KV_BYTES_PER_SLOT = DFLASH_NUM_LAYERS * 2 * DFLASH_RING_SLOTS * DFLASH_KV_HEADS * DFLASH_HEAD_DIM * 2


def load_toml(path: Path) -> dict[str, Any]:
    return tomllib.loads(path.read_text(encoding="utf-8"))


def align_up(x: int, a: int) -> int:
    return ((x + a - 1) // a) * a


def detect_cuda_arch(gpu_index: int = 0) -> str:
    env_arch = os.environ.get("KAZE_EDGE_CUDA_ARCH", "").strip()
    if env_arch:
        return env_arch
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=compute_cap",
                "--format=csv,noheader",
                "-i",
                str(gpu_index),
            ],
            text=True,
            stderr=subprocess.PIPE,
        ).strip()
    except (FileNotFoundError, subprocess.CalledProcessError) as exc:
        raise SystemExit(
            f"Failed to auto-detect CUDA compute capability via `nvidia-smi` ({exc}); "
            "pass `--arch sm_XX` or `--machine machine.toml`."
        ) from exc

    first = out.splitlines()[0].strip() if out else ""
    if (
        not first
        or first.upper() in {"[N/A]", "N/A", "[NOT SUPPORTED]", "NOT SUPPORTED"}
        or "." not in first
    ):
        raise SystemExit(
            f"`nvidia-smi` returned unsupported compute capability `{first or '<empty>'}`; "
            "pass `--arch sm_XX` or `--machine machine.toml`."
        )
    major, minor = first.split(".", 1)
    return f"sm_{major}{minor}"


def detect_cpu_isa() -> str:
    env_isa = os.environ.get("KAZE_EDGE_CPU_ISA", "").strip()
    if env_isa:
        return env_isa
    arch = platform.machine().lower()
    cpuinfo = Path("/proc/cpuinfo")
    if not cpuinfo.is_file():
        return "scalar"
    text = cpuinfo.read_text(encoding="utf-8", errors="ignore")
    if arch in {"x86_64", "amd64"}:
        flags: set[str] = set()
        for line in text.splitlines():
            if line.startswith("flags") and ":" in line:
                flags = set(line.split(":", 1)[1].split())
                break
        for tok, isa in (
            ("avx512_bf16", "avx512_bf16"),
            ("avx512_vnni", "avx512_vnni"),
            ("avx512f", "avx512"),
            ("avx_vnni", "avx_vnni"),
            ("avx2", "avx2"),
        ):
            if tok == "avx512_bf16" and "amx_tile" in flags and "amx_bf16" in flags:
                return "amx"
            if tok in flags:
                return isa
        return "scalar"
    if arch in {"aarch64", "arm64"}:
        features: set[str] = set()
        for line in text.splitlines():
            if line.startswith("Features") and ":" in line:
                features = set(line.split(":", 1)[1].split())
                break
        for tok, isa in (
            ("sve2", "sve2"),
            ("sve", "sve"),
            ("i8mm", "i8mm"),
            ("bf16", "bf16"),
            ("asimd", "neon"),
            ("neon", "neon"),
        ):
            if tok in features:
                return isa
        return "scalar"
    return "scalar"


def detect_host_ram_mib() -> int:
    meminfo = Path("/proc/meminfo")
    if not meminfo.is_file():
        return 0
    for line in meminfo.read_text(encoding="utf-8", errors="ignore").splitlines():
        if line.startswith("MemTotal:"):
            parts = line.split()
            if len(parts) >= 2 and parts[1].isdigit():
                return int(parts[1]) // 1024
            break
    return 0


def resolve_ple_tier(
    ple_tier_arg: str,
    machine_path: Path | None,
    profile_cfg: dict[str, Any],
) -> str:
    raw = str(ple_tier_arg or profile_cfg.get("ple_tier", "auto")).strip().lower()
    if raw in {"ram", "nvme"}:
        return raw
    if raw != "auto":
        raise SystemExit(f"Unsupported --ple-tier `{raw}` (expected auto|ram|nvme).")
    machine_cfg: dict[str, Any] = {}
    if machine_path is not None and machine_path.is_file():
        machine_cfg = load_toml(machine_path)
    elif (ROOT / "machine.toml").is_file():
        machine_cfg = load_toml(ROOT / "machine.toml")
    host_cfg = machine_cfg.get("host", {})
    total_ram_mib = int(host_cfg.get("total_ram_mib", 0)) or detect_host_ram_mib()
    ram_budget_mib = int(host_cfg.get("ram_budget_mib", 0))
    if total_ram_mib >= PLE_RAM_THRESHOLD_MIB and (ram_budget_mib == 0 or ram_budget_mib >= 49152):
        return "ram"
    return "nvme"


def resolve_targets(
    machine_path: Path | None,
    arch_arg: str,
    cpu_isa_arg: str,
    model_cfg: dict[str, Any],
) -> tuple[str, str]:
    machine_cfg: dict[str, Any] = {}
    if machine_path is not None:
        if not machine_path.is_file():
            raise SystemExit(f"Machine config not found: {machine_path}")
        machine_cfg = load_toml(machine_path)
    elif (ROOT / "machine.toml").is_file():
        machine_cfg = load_toml(ROOT / "machine.toml")

    targets = model_cfg.get("targets", {})
    gpu_arch = (
        arch_arg.strip()
        or str(machine_cfg.get("gpu", {}).get("sm", "")).strip()
        or str(targets.get("default_gpu_arch", "")).strip()
        or detect_cuda_arch()
    )
    cpu_isa = (
        cpu_isa_arg.strip()
        or str(machine_cfg.get("host", {}).get("isa", "")).strip()
        or str(targets.get("default_cpu_isa", "")).strip()
        or detect_cpu_isa()
    )
    return gpu_arch, cpu_isa


def find_kaze_edge_bin(explicit: str) -> Path | None:
    if explicit:
        p = Path(explicit)
        if not p.is_file():
            raise SystemExit(f"`--kaze-edge-bin` not found: {explicit}")
        return p
    env_bin = os.environ.get("KAZE_EDGE_BIN", "").strip()
    if env_bin:
        p = Path(env_bin)
        if p.is_file():
            return p
    found = shutil.which("kaze-edge")
    if found:
        return Path(found)
    sibling = ROOT.parent / "kaze-edge" / "target" / "release" / "kaze-edge"
    if sibling.is_file():
        return sibling
    return None


class ManifestBuilder:
    """Minimal self-contained builder for `schema_version: "edge-1"` manifests."""

    def __init__(self, model_name: str) -> None:
        self.doc: dict[str, Any] = {
            "schema_version": "edge-1",
            "model": model_name,
            "constants": {},
            "calib": {},
            "arenas": {},
            "vars": {},
            "states": {},
            "buffers": {},
            "modules": {},
            "ops": {},
            "workers": {},
            "programs": {},
        }

    def set_moe(self, num_experts_per_layer: int, top_k: int) -> None:
        self.doc["moe"] = {
            "num_experts_per_layer": num_experts_per_layer,
            "top_k": top_k,
        }

    def set_chat(
        self,
        tool_parser: str = "xml_function",
        reasoning_parser: str = "think_tags",
        tool_call_end_token: str | None = "</tool_call>",
    ) -> None:
        chat: dict[str, Any] = {
            "tool_parser": tool_parser,
            "reasoning_parser": reasoning_parser,
        }
        if tool_call_end_token:
            chat["tool_call_end_token"] = tool_call_end_token
        self.doc["chat"] = chat

    def add_constant(self, name: str, value: int | float) -> None:
        self.doc["constants"][name] = value

    def add_calib(self, name: str, spec: dict[str, Any]) -> None:
        self.doc["calib"][name] = spec

    def add_arena(self, name: str, spec: dict[str, Any]) -> None:
        self.doc["arenas"][name] = spec

    def add_var(self, name: str, spec: dict[str, Any]) -> None:
        self.doc["vars"][name] = spec

    def add_state(self, name: str, spec: dict[str, Any]) -> None:
        self.doc["states"][name] = spec

    def add_buffer(self, name: str, spec: dict[str, Any]) -> None:
        self.doc["buffers"][name] = spec

    def add_module(self, name: str, spec: dict[str, Any]) -> None:
        self.doc["modules"][name] = spec

    def add_op(self, name: str, spec: dict[str, Any]) -> None:
        self.doc["ops"][name] = spec

    def add_worker(self, name: str, spec: dict[str, Any]) -> None:
        self.doc["workers"][name] = spec

    def add_program(self, name: str, spec: dict[str, Any]) -> None:
        self.doc["programs"][name] = spec

    def build(self) -> dict[str, Any]:
        return self.doc


def compute_rec_layout(
    num_gdn: int,
    num_qsa: int,
    has_ple: bool,
    has_dflash: bool = False,
) -> dict[str, int]:
    off = 0
    off_gdn_ssm = off
    off += num_gdn * GDN_V_HEADS * GDN_HEAD_DIM * GDN_HEAD_DIM * 4  # 2 MiB / GDN layer
    off = align_up(off, 64)

    off_gdn_conv = off
    off += num_gdn * 3 * GDN_CONV_DIM * 2  # 48 KiB / GDN layer
    off = align_up(off, 64)

    off_ple_conv = off
    if has_ple:
        off += 9 * HC_HIDDEN * 2  # 144 KiB
        off = align_up(off, 64)

    off_ple_ngram = off
    if has_ple:
        off += 2 * 8  # 16 B -> 64 B aligned
        off = align_up(off, 64)

    off_qsa_tail = off
    off += num_qsa * QSA_COMPRESS_RATIO * 128 * 2  # 1 KiB / QSA layer
    off = align_up(off, 64)

    off_dflash_kv = off
    if has_dflash:
        off += DFLASH_KV_BYTES_PER_SLOT  # 10,567,680 B (~10.08 MiB)
        off = align_up(off, 64)

    # Align per-sequence recurrent slot stride to 2 MiB CUDA VMM granularity so
    # elastic `rec_state` shrink targets never disagree with driver rounding.
    layout = {
        "REC_SLOT_STRIDE": align_up(max(off, 64), 2 * 1024 * 1024),
        "OFF_GDN_SSM": off_gdn_ssm,
        "OFF_GDN_CONV": off_gdn_conv,
        "OFF_PLE_CONV": off_ple_conv,
        "OFF_PLE_NGRAM": off_ple_ngram,
        "OFF_QSA_TAIL": off_qsa_tail,
    }
    if has_dflash:
        layout["OFF_DFLASH_KV"] = off_dflash_kv
    return layout


def add_hc_calls(
    calls: list[dict[str, Any]],
    prefix: str,
    w_prefix: str,
    has_inject: bool,
    tok_arg: dict[str, Any],
    gemm_op: str = "gemm_bf16_tn",
    after_prev: list[int] | None = None,
    fused_decode: bool = False,
    use_q8_hc: bool = False,
) -> None:
    if fused_decode and use_q8_hc:
        if has_inject:
            c0 = {
                "label": f"{prefix}.hc_down_silu_inj",
                "op": "hc_down_silu_inj_q8b128",
                "lane": 0,
                "args": [
                    {"buf": "h_streams"},
                    {"buf": f"{w_prefix}.hc_norm"},
                    {"buf": "h_normed"},
                    {"buf": f"{w_prefix}.down"},
                    {"buf": f"{w_prefix}.down.scale"},
                    {"buf": f"{w_prefix}.inject"},
                    {"buf": "hc_low"},
                    {"buf": "inj_w"},
                    {"buf": "hc_splitk_part"},
                    {"buf": "gemm_sync_cnt"},
                    tok_arg,
                ],
            }
        else:
            c0 = {
                "label": f"{prefix}.hc_down_silu",
                "op": "hc_down_silu_only_q8b128",
                "lane": 0,
                "args": [
                    {"buf": "h_streams"},
                    {"buf": f"{w_prefix}.hc_norm"},
                    {"buf": "h_normed"},
                    {"buf": f"{w_prefix}.down"},
                    {"buf": f"{w_prefix}.down.scale"},
                    {"buf": "hc_low"},
                    {"buf": "hc_splitk_part"},
                    {"buf": "gemm_sync_cnt"},
                    tok_arg,
                ],
            }
        if after_prev:
            c0["after"] = after_prev
        calls.append(c0)
        calls.append(
            {
                "label": f"{prefix}.hc_up_mix",
                "op": "hc_up_mix_q8b128",
                "lane": 0,
                "args": [
                    {"buf": "hc_low"},
                    {"buf": f"{w_prefix}.up"},
                    {"buf": f"{w_prefix}.up.scale"},
                    {"buf": "h_normed"},
                    {"buf": "x_mixed"},
                    tok_arg,
                ],
            }
        )
        return

    c0: dict[str, Any] = {
        "label": f"{prefix}.hc_norm",
        "op": "hc_norm_4x",
        "lane": 0,
        "args": [
            {"buf": "h_streams"},
            {"buf": f"{w_prefix}.hc_norm"},
            {"buf": "h_normed"},
            tok_arg,
        ],
    }
    if after_prev:
        c0["after"] = after_prev
    calls.append(c0)

    if fused_decode:
        if has_inject:
            calls.append(
                {
                    "label": f"{prefix}.hc_down_silu_inj",
                    "op": "hc_down_silu_inj_mma",
                    "lane": 0,
                    "args": [
                        {"buf": "h_normed"},
                        {"buf": f"{w_prefix}.down"},
                        {"buf": f"{w_prefix}.inject"},
                        {"buf": "hc_low"},
                        {"buf": "inj_w"},
                        {"buf": "hc_splitk_part"},
                        {"buf": "gemm_sync_cnt"},
                        tok_arg,
                    ],
                }
            )
        else:
            calls.append(
                {
                    "label": f"{prefix}.hc_down_silu",
                    "op": "hc_down_silu_only_mma",
                    "lane": 0,
                    "args": [
                        {"buf": "h_normed"},
                        {"buf": f"{w_prefix}.down"},
                        {"buf": "hc_low"},
                        {"buf": "hc_splitk_part"},
                        {"buf": "gemm_sync_cnt"},
                        tok_arg,
                    ],
                }
            )
        calls.append(
            {
                "label": f"{prefix}.hc_up_mix",
                "op": "hc_up_mix_mma",
                "lane": 0,
                "args": [
                    {"buf": "hc_low"},
                    {"buf": f"{w_prefix}.up"},
                    {"buf": "h_normed"},
                    {"buf": "x_mixed"},
                    tok_arg,
                ],
            }
        )
        return

    if use_q8_hc:
        calls.append(
            {
                "label": f"{prefix}.hc_down",
                "op": "gemm_q8_pf_HC_LOWRANK",
                "lane": 0,
                "args": [
                    {"buf": "h_normed"},
                    {"buf": f"{w_prefix}.down"},
                    {"buf": f"{w_prefix}.down.scale"},
                    {"buf": "hc_low"},
                    {"buf": "act_q8"},
                    {"buf": "act_q8_scale"},
                    tok_arg,
                    {"constant": "HC_LOWRANK"},
                    {"constant": "HC_HIDDEN"},
                ],
            }
        )
    else:
        calls.append(
            {
                "label": f"{prefix}.hc_down",
                "op": gemm_op,
                "lane": 0,
                "args": [
                    {"buf": "h_normed"},
                    {"buf": f"{w_prefix}.down"},
                    {"buf": "hc_low"},
                    tok_arg,
                    {"constant": "HC_LOWRANK"},
                    {"constant": "HC_HIDDEN"},
                ],
            }
        )
    calls.append(
        {
            "label": f"{prefix}.hc_silu",
            "op": "hc_silu_scale",
            "lane": 0,
            "args": [{"buf": "hc_low"}, tok_arg],
        }
    )
    if use_q8_hc:
        calls.append(
            {
                "label": f"{prefix}.hc_up",
                "op": "gemm_q8_pf_HC_HIDDEN",
                "lane": 0,
                "args": [
                    {"buf": "hc_low"},
                    {"buf": f"{w_prefix}.up"},
                    {"buf": f"{w_prefix}.up.scale"},
                    {"buf": "gdn_qkv_conv"},
                    {"buf": "act_q8"},
                    {"buf": "act_q8_scale"},
                    tok_arg,
                    {"constant": "HC_HIDDEN"},
                    {"constant": "HC_LOWRANK"},
                ],
            }
        )
    else:
        calls.append(
            {
                "label": f"{prefix}.hc_up",
                "op": gemm_op,
                "lane": 0,
                "args": [
                    {"buf": "hc_low"},
                    {"buf": f"{w_prefix}.up"},
                    {"buf": "gdn_qkv_conv"},
                    tok_arg,
                    {"constant": "HC_HIDDEN"},
                    {"constant": "HC_LOWRANK"},
                ],
            }
        )
    if has_inject:
        calls.append(
            {
                "label": f"{prefix}.hc_mix_inj",
                "op": "hc_mix_and_inject_gate",
                "lane": 0,
                "args": [
                    {"buf": "h_normed"},
                    {"buf": "gdn_qkv_conv"},
                    {"buf": f"{w_prefix}.inject"},
                    {"buf": "x_mixed"},
                    {"buf": "inj_w"},
                    tok_arg,
                ],
            }
        )
    else:
        calls.append(
            {
                "label": f"{prefix}.hc_mix_final",
                "op": "hc_mix_only",
                "lane": 0,
                "args": [
                    {"buf": "h_normed"},
                    {"buf": "gdn_qkv_conv"},
                    {"buf": "x_mixed"},
                    tok_arg,
                ],
            }
        )


def add_dflash_ctx_materialize_calls(
    calls: list[dict[str, Any]],
    prefix: str,
    tok_arg: dict[str, Any],
    dynamic_limit: bool,
    gemm_op: str = "gemm_bf16_tn",
    use_dflash_fp8: bool = False,
) -> None:
    is_pf = gemm_op == "gemm_bf16_tn_prefill"
    if use_dflash_fp8:
        if is_pf:
            calls.append(
                {
                    "label": f"{prefix}.fc",
                    "op": "gemm_fp8_pf_HIDDEN",
                    "lane": 0,
                    "args": [
                        {"buf": "df_taps"},
                        {"buf": "w.df.fc"},
                        {"buf": "w.df.fc.scale"},
                        {"buf": "df_ctx_proj"},
                        {"buf": "act_fp8"},
                        {"buf": "act_scale"},
                        {"buf": "const_one_f32"},
                        tok_arg,
                        {"constant": "HIDDEN"},
                        {"constant": "DFLASH_TAP_WIDTH"},
                    ],
                }
            )
        else:
            calls.append(
                {
                    "label": f"{prefix}.fc",
                    "op": "gemm_fp8_m8_HIDDEN",
                    "lane": 0,
                    "args": [
                        {"buf": "df_taps"},
                        {"buf": "w.df.fc"},
                        {"buf": "w.df.fc.scale"},
                        {"buf": "df_ctx_proj"},
                        tok_arg,
                        {"constant": "HIDDEN"},
                        {"constant": "DFLASH_TAP_WIDTH"},
                    ],
                }
            )
    else:
        calls.append(
            {
                "label": f"{prefix}.fc",
                "op": gemm_op,
                "lane": 0,
                "args": [
                    {"buf": "df_taps"},
                    {"buf": "w.df.fc"},
                    {"buf": "df_ctx_proj"},
                    tok_arg,
                    {"constant": "HIDDEN"},
                    {"constant": "DFLASH_TAP_WIDTH"},
                ],
            }
        )
    calls.append(
        {
            "label": f"{prefix}.hidden_norm",
            "op": "dflash_rmsnorm",
            "lane": 0,
            "args": [
                {"buf": "df_ctx_proj"},
                {"buf": "w.df.hidden_norm"},
                {"buf": "df_ctx_norm"},
                tok_arg,
            ],
        }
    )
    store_op = "dflash_ctx_kv_store_dyn" if dynamic_limit else "dflash_ctx_kv_store_static"
    for dl in range(DFLASH_NUM_LAYERS):
        if use_dflash_fp8:
            if is_pf:
                calls.append(
                    {
                        "label": f"{prefix}.l{dl}.kv_proj",
                        "op": "gemm_fp8_pf_DFLASH_CTX_KV_OUT",
                        "lane": 0,
                        "args": [
                            {"buf": "df_ctx_norm"},
                            {"buf": f"w.df.l{dl}.qkv", "offset": HIDDEN * HIDDEN},
                            {"buf": f"w.df.l{dl}.qkv.scale", "offset": HIDDEN * 4},
                            {"buf": "df_ctx_kv"},
                            {"buf": "act_fp8"},
                            {"buf": "act_scale"},
                            {"buf": "const_one_f32"},
                            tok_arg,
                            {"constant": "DFLASH_CTX_KV_OUT"},
                            {"constant": "HIDDEN"},
                        ],
                    }
                )
            else:
                calls.append(
                    {
                        "label": f"{prefix}.l{dl}.kv_proj",
                        "op": "gemm_fp8_m8_DFLASH_CTX_KV_OUT",
                        "lane": 0,
                        "args": [
                            {"buf": "df_ctx_norm"},
                            {"buf": f"w.df.l{dl}.qkv", "offset": HIDDEN * HIDDEN},
                            {"buf": f"w.df.l{dl}.qkv.scale", "offset": HIDDEN * 4},
                            {"buf": "df_ctx_kv"},
                            tok_arg,
                            {"constant": "DFLASH_CTX_KV_OUT"},
                            {"constant": "HIDDEN"},
                        ],
                    }
                )
        else:
            calls.append(
                {
                    "label": f"{prefix}.l{dl}.kv_proj",
                    "op": gemm_op,
                    "lane": 0,
                    "args": [
                        {"buf": "df_ctx_norm"},
                        {"buf": f"w.df.l{dl}.qkv", "offset": HIDDEN * HIDDEN * 2},
                        {"buf": "df_ctx_kv"},
                        tok_arg,
                        {"constant": "DFLASH_CTX_KV_OUT"},
                        {"constant": "HIDDEN"},
                    ],
                }
            )
        store_args: list[dict[str, Any]] = [
            {"buf": "df_ctx_kv"},
            {"buf": "df_ctx_kv", "offset": DFLASH_KV_OUT * 2},
            {"buf": f"w.df.l{dl}.k_norm"},
            {"buf": "position"},
            {"buf": "slot"},
        ]
        if dynamic_limit:
            store_args.append({"buf": "accepted_count"})
        store_args.extend([{"state": "rec_state"}, {"u32": dl}, tok_arg])
        if not dynamic_limit:
            store_args.extend([{"buf": "token_to_seq"}, {"var": "seqs"}])
        calls.append(
            {
                "label": f"{prefix}.l{dl}.kv_store",
                "op": store_op,
                "lane": 0,
                "args": store_args,
            }
        )


def parse_target_fp8_groups(raw: str | None) -> frozenset[str]:
    if raw is None:
        return frozenset()
    text = str(raw).strip().lower()
    if not text or text == "none":
        return frozenset()
    base_all = {"shared", "gdn", "qsa", "lm_head", "hc"}
    valid = base_all
    out: set[str] = set()
    for part in text.split(","):
        tok = part.strip()
        if not tok or tok == "none":
            continue
        if tok == "all":
            out.update(base_all)
        elif tok in valid:
            out.add(tok)
        else:
            raise SystemExit(
                f"Unsupported target_fp8 group `{tok}` (expected none|all or comma-separated subset of shared,gdn,qsa,lm_head,hc)."
            )
    return frozenset(out)


def build_step_calls(
    num_layers: int,
    topology: str,
    tok_arg: dict[str, Any],
    commit_state: int = 1,
    is_prefill: bool = False,
    capture_dflash_taps: bool = False,
    stage_for_spec_commit: bool = False,
    tok_buf: str = "token_ids",
    emit_lm_head: bool = True,
    update_max_ctx_on_embed: bool = True,
    use_dflash_fp8: bool = False,
    target_fp8_groups: frozenset[str] = frozenset(),
    target_w8_dtype: str = "q8b128",
    output_tokens_stride: int = 1,
) -> list[dict[str, Any]]:
    calls: list[dict[str, Any]] = []
    has_ple = num_layers >= 2
    write_dma = 1 if topology == "dma" else 0
    gemm_op = "gemm_bf16_tn_prefill" if is_prefill else "gemm_bf16_tn"
    gemm_f32_op = "gemm_bf16_tn_f32_prefill" if is_prefill else "gemm_bf16_tn_f32"
    tap_map = {lid: idx for idx, lid in enumerate(DFLASH_TAP_TARGET_LAYERS)}
    fp8_shared = "shared" in target_fp8_groups
    fp8_gdn = "gdn" in target_fp8_groups
    fp8_qsa = "qsa" in target_fp8_groups
    fp8_lm_head = "lm_head" in target_fp8_groups
    use_q8 = target_w8_dtype == "q8b128"
    use_q8_hc = ("hc" in target_fp8_groups) and use_q8

    def add_dense_gemm(
        label: str,
        x_buf: str,
        w_buf: str,
        out_buf: str,
        m_arg: dict[str, Any],
        n_const: str,
        k_const: str,
        use_w8: bool,
        lane: int = 0,
        after: list[int] | None = None,
    ) -> None:
        if use_w8:
            if is_prefill:
                if use_q8:
                    call: dict[str, Any] = {
                        "label": label,
                        "op": f"gemm_q8_pf_{n_const}",
                        "lane": lane,
                        "args": [
                            {"buf": x_buf},
                            {"buf": w_buf},
                            {"buf": f"{w_buf}.scale"},
                            {"buf": out_buf},
                            {"buf": "act_q8"},
                            {"buf": "act_q8_scale"},
                            m_arg,
                            {"constant": n_const},
                            {"constant": k_const},
                        ],
                    }
                else:
                    call = {
                        "label": label,
                        "op": f"gemm_fp8_pf_{n_const}",
                        "lane": lane,
                        "args": [
                            {"buf": x_buf},
                            {"buf": w_buf},
                            {"buf": f"{w_buf}.scale"},
                            {"buf": out_buf},
                            {"buf": "act_fp8"},
                            {"buf": "act_scale"},
                            {"buf": "const_one_f32"},
                            m_arg,
                            {"constant": n_const},
                            {"constant": k_const},
                        ],
                    }
            else:
                op_pfx = "gemm_q8_m8_" if use_q8 else "gemm_fp8_m8_"
                call = {
                    "label": label,
                    "op": f"{op_pfx}{n_const}",
                    "lane": lane,
                    "args": [
                        {"buf": x_buf},
                        {"buf": w_buf},
                        {"buf": f"{w_buf}.scale"},
                        {"buf": out_buf},
                        m_arg,
                        {"constant": n_const},
                        {"constant": k_const},
                    ],
                }
        else:
            call = {
                "label": label,
                "op": gemm_op,
                "lane": lane,
                "args": [
                    {"buf": x_buf},
                    {"buf": w_buf},
                    {"buf": out_buf},
                    m_arg,
                    {"constant": n_const},
                    {"constant": k_const},
                ],
            }
        if after is not None:
            call["after"] = after
        calls.append(call)

    embed_call: dict[str, Any] = {
        "label": "embed",
        "op": "embed_expand_4x",
        "lane": 0,
    }
    embed_call["args"] = [
        {"buf": tok_buf},
        {"buf": "w.embed"},
        {"buf": "h_streams"},
        tok_arg,
    ]
    calls.append(embed_call)

    ple_trig_idx = -1
    if has_ple:
        ple_trig_idx = len(calls)
        calls.append(
            {
                "label": "ple.prepare_nvme",
                "op": "ple_prepare_nvme_req",
                "lane": 0,
                "triggers_worker": "nvme_ple_worker",
                "bypass_signals": ["mb.ple_done"],
                "args": [
                    {"buf": tok_buf},
                    {"buf": "position"},
                    {"buf": "slot"},
                    {"buf": "w.ple.multipliers"},
                    {"buf": "w.ple.offsets"},
                    {"buf": "w.ple.vocabs"},
                    {"state": "rec_state"},
                    {"buf": "mb.ple_req"},
                    {"buf": "mb.ple_done"},
                    {"buf": "mb.ple_ready"},
                    tok_arg,
                    {"u32": commit_state},
                    {"buf": "token_to_seq"},
                    {"u32": 1} if stage_for_spec_commit else {"var": "seqs"},
                ],
            }
        )

    gdn_idx = 0
    qsa_idx = 0

    for layer in range(num_layers):
        # Layer 1 PLE runs BEFORE layer 1 attn_hyper_connection, overlapping NVMe read across all of Layer 0.
        if layer == 1 and has_ple:
            calls.append(
                {
                    "label": "l1.ple.wait_nvme",
                    "op": "wait_u64_ge_1",
                    "lane": 0,
                    "after": [ple_trig_idx],
                    "args": [{"buf": "mb.ple_done"}],
                }
            )
            calls.append(
                {
                    "label": "l1.ple.dequant",
                    "op": "ple_dequant_fp8",
                    "lane": 0,
                    "args": [
                        {"buf": "mb.ple_dst"},
                        {"buf": "w.ple.weight_scale"},
                        {"buf": "ple_emb"},
                        tok_arg,
                    ],
                }
            )
            add_dense_gemm(
                "l1.ple.key_proj",
                "ple_emb",
                "w.ple.key_proj",
                "gdn_in_all",
                tok_arg,
                "HC_HIDDEN",
                "HIDDEN",
                use_q8_hc,
            )
            add_dense_gemm(
                "l1.ple.val_proj",
                "ple_emb",
                "w.ple.value_proj",
                "ple_val",
                tok_arg,
                "HIDDEN",
                "HIDDEN",
                use_q8_hc,
            )
            calls.append(
                {
                    "label": "l1.ple.gate_norm",
                    "op": "ple_gate_norm",
                    "lane": 0,
                    "args": [
                        {"buf": "gdn_in_all"},
                        {"buf": "h_streams"},
                        {"buf": "ple_val"},
                        {"buf": "w.ple.norm_key"},
                        {"buf": "w.ple.norm_query"},
                        {"buf": "w.ple.norm_conv"},
                        {"buf": "gdn_qkv_conv"},
                        {"buf": "ple_gv_norm"},
                        tok_arg,
                    ],
                }
            )
            calls.append(
                {
                    "label": "l1.ple.conv_add",
                    "op": "ple_dilated_conv_add",
                    "lane": 0,
                    "args": [
                        {"buf": "gdn_qkv_conv"},
                        {"buf": "ple_gv_norm"},
                        {"buf": "w.ple.conv1d"},
                        {"buf": "position"},
                        {"buf": "slot"},
                        {"state": "rec_state"},
                        {"buf": "h_streams"},
                        tok_arg,
                        {"u32": commit_state},
                        {"buf": "cu_seqlens"},
                        {"u32": 1} if stage_for_spec_commit else {"var": "seqs"},
                    ],
                }
            )

        # ---- Attention / Linear-Attention HyperConnection ----
        add_hc_calls(
            calls,
            f"l{layer}.attn",
            f"w.l{layer}.attn_hc",
            True,
            tok_arg,
            gemm_op=gemm_op,
            fused_decode=not is_prefill,
            use_q8_hc=use_q8_hc,
        )
        if capture_dflash_taps and layer in tap_map:
            calls.append(
                {
                    "label": f"l{layer}.dflash_tap",
                    "op": "dflash_capture_tap",
                    "lane": 0,
                    "args": [
                        {"buf": "x_mixed"},
                        {"buf": "df_taps"},
                        {"u32": tap_map[layer]},
                        tok_arg,
                    ],
                }
            )

        if layer % 4 != 3:
            # ---- Gated DeltaNet ----
            add_dense_gemm(
                f"l{layer}.gdn.in_proj",
                "x_mixed",
                f"w.l{layer}.gdn.in_all",
                "gdn_in_all",
                tok_arg,
                "GDN_IN_ALL",
                "HIDDEN",
                fp8_gdn,
            )
            if stage_for_spec_commit:
                calls.append(
                    {
                        "label": f"l{layer}.gdn.conv1d",
                        "op": "gdn_conv1d_silu_stage",
                        "lane": 0,
                        "args": [
                            {"buf": "gdn_in_all"},
                            {"buf": f"w.l{layer}.gdn.conv1d"},
                            {"buf": "position"},
                            {"buf": "slot"},
                            {"state": "rec_state"},
                            {"buf": "gdn_qkv_conv"},
                            {"u32": gdn_idx},
                            tok_arg,
                            {"u32": commit_state},
                            {"buf": "spec_gdn_qkv"},
                            {"buf": "spec_gdn_qkv_conv"},
                            {"buf": "spec_gdn_a"},
                            {"buf": "spec_gdn_b"},
                        ],
                    }
                )
            elif is_prefill:
                calls.append(
                    {
                        "label": f"l{layer}.gdn.conv1d",
                        "op": "gdn_conv1d_silu",
                        "lane": 0,
                        "args": [
                            {"buf": "gdn_in_all"},
                            {"buf": f"w.l{layer}.gdn.conv1d"},
                            {"buf": "position"},
                            {"buf": "slot"},
                            {"state": "rec_state"},
                            {"buf": "gdn_qkv_conv"},
                            {"u32": gdn_idx},
                            tok_arg,
                            {"u32": commit_state},
                            {"buf": "cu_seqlens"},
                            {"var": "seqs"},
                        ],
                    }
                )
            if not is_prefill and not stage_for_spec_commit:
                calls.append(
                    {
                        "label": f"l{layer}.gdn.recurrence",
                        "op": "gdn_recurrence_decode_f32",
                        "lane": 0,
                        "args": [
                            {"buf": "gdn_in_all"},
                            {"buf": f"w.l{layer}.gdn.conv1d"},
                            {"buf": "gdn_qkv_conv"},
                            {"buf": "gdn_in_all", "offset": GDN_CONV_DIM * 2},
                            {"buf": "gdn_in_all", "offset": (GDN_CONV_DIM + GDN_V_DIM) * 2},
                            {"buf": "gdn_in_all", "offset": (GDN_CONV_DIM + GDN_V_DIM + GDN_V_HEADS) * 2},
                            {"buf": f"w.l{layer}.gdn.a_log"},
                            {"buf": f"w.l{layer}.gdn.dt_bias"},
                            {"buf": f"w.l{layer}.gdn.norm"},
                            {"buf": "position"},
                            {"buf": "slot"},
                            {"state": "rec_state"},
                            {"buf": "gdn_out"},
                            {"buf": "gdn_vsplit_sync"},
                            {"u32": gdn_idx},
                            tok_arg,
                            {"u32": commit_state},
                            {"buf": "cu_seqlens"},
                            {"var": "seqs"},
                        ],
                    }
                )
            else:
                gdn_rec_op = "gdn_recurrence_prefill_f32" if is_prefill else "gdn_recurrence_f32"
                calls.append(
                    {
                        "label": f"l{layer}.gdn.recurrence",
                        "op": gdn_rec_op,
                        "lane": 0,
                        "args": [
                            {"buf": "gdn_qkv_conv"},
                            {"buf": "gdn_in_all", "offset": GDN_CONV_DIM * 2},
                            {"buf": "gdn_in_all", "offset": (GDN_CONV_DIM + GDN_V_DIM) * 2},
                            {"buf": "gdn_in_all", "offset": (GDN_CONV_DIM + GDN_V_DIM + GDN_V_HEADS) * 2},
                            {"buf": f"w.l{layer}.gdn.a_log"},
                            {"buf": f"w.l{layer}.gdn.dt_bias"},
                            {"buf": f"w.l{layer}.gdn.norm"},
                            {"buf": "position"},
                            {"buf": "slot"},
                            {"state": "rec_state"},
                            {"buf": "gdn_out"},
                            {"u32": gdn_idx},
                            tok_arg,
                            {"u32": commit_state},
                            *(({"buf": "gpu_slot_out"},) if is_prefill else ()),
                            *(({"buf": "d_active_k"}, {"buf": "gdn_vsplit_sync"}) if stage_for_spec_commit else ()),
                        ],
                    }
                )
            if not is_prefill:
                if fp8_gdn:
                    calls.append(
                        {
                            "label": f"l{layer}.gdn.out_proj_hc",
                            "op": "out_proj_hc_combine_q8b128" if use_q8 else "out_proj_hc_combine_fp8",
                            "lane": 0,
                            "args": [
                                {"buf": "gdn_out"},
                                {"buf": f"w.l{layer}.gdn.out_proj"},
                                {"buf": f"w.l{layer}.gdn.out_proj.scale"},
                                {"buf": "h_streams"},
                                {"buf": "inj_w"},
                                tok_arg,
                            ],
                        }
                    )
                else:
                    calls.append(
                        {
                            "label": f"l{layer}.gdn.out_proj_hc",
                            "op": "out_proj_hc_combine_bf16",
                            "lane": 0,
                            "args": [
                                {"buf": "gdn_out"},
                                {"buf": f"w.l{layer}.gdn.out_proj"},
                                {"buf": "h_streams"},
                                {"buf": "inj_w"},
                                tok_arg,
                            ],
                        }
                    )
            else:
                add_dense_gemm(
                    f"l{layer}.gdn.out_proj",
                    "gdn_out",
                    f"w.l{layer}.gdn.out_proj",
                    "gdn_qkv_conv",
                    tok_arg,
                    "HIDDEN",
                    "GDN_V_DIM",
                    fp8_gdn,
                )
            gdn_idx += 1
        else:
            # ---- Qwen Sparse Attention (QSA) ----
            qkv_idx_proj_idx = len(calls)
            add_dense_gemm(
                f"l{layer}.qsa.qkv_idx_proj",
                "x_mixed",
                f"w.l{layer}.qsa.qkv_idx",
                "gdn_in_all",
                tok_arg,
                "QSA_QKV_IDX",
                "HIDDEN",
                fp8_qsa,
            )
            qk_norm_idx = len(calls)
            qk_norm_call: dict[str, Any] = {
                "label": f"l{layer}.qsa.qk_norm_rope",
                "op": "qsa_qk_norm_rope_cache_ak" if stage_for_spec_commit else "qsa_qk_norm_rope_cache",
                "lane": 0 if is_prefill else 1,
                "args": [
                    {"buf": "gdn_in_all"},
                    {"buf": "gdn_in_all", "offset": QSA_Q_OUT * 2},
                    {"buf": "gdn_in_all", "offset": (QSA_Q_OUT + QSA_KV_OUT) * 2},
                    {"buf": f"w.l{layer}.qsa.q_norm"},
                    {"buf": f"w.l{layer}.qsa.k_norm"},
                    {"buf": "position"},
                    {"buf": "slot"},
                    {"state": "kv_cache"},
                    {"state": "kv_cache"},
                    {"buf": "kv_cap"},
                    {"buf": "gdn_qkv_conv"},
                    {"buf": "h_normed"},
                    {"u32": qsa_idx},
                    tok_arg,
                    {"buf": "token_to_seq"},
                    {"buf": "seq_len"},
                    {"buf": "page_table"},
                    {"u32": 1} if stage_for_spec_commit else {"var": "seqs"},
                    *(({"buf": "d_active_k"},) if stage_for_spec_commit else ()),
                ],
            }
            if not is_prefill:
                qk_norm_call["after"] = [qkv_idx_proj_idx]
            calls.append(qk_norm_call)
            qsa_idx_off = (QSA_Q_OUT + 2 * QSA_KV_OUT) * 2
            if stage_for_spec_commit:
                calls.append(
                    {
                        "label": f"l{layer}.qsa.idx_update",
                        "op": "qsa_indexer_update_k_stage",
                        "lane": 0,
                        "args": [
                            {"buf": "gdn_in_all", "offset": qsa_idx_off},
                            {"buf": f"w.l{layer}.qsa.idx_k_norm"},
                            {"buf": "position"},
                            {"buf": "slot"},
                            {"state": "rec_state"},
                            {"state": "qsa_idx_cache"},
                            {"state": "qsa_idx_cache"},
                            {"buf": "idx_cap"},
                            {"u32": qsa_idx},
                            tok_arg,
                            {"u32": commit_state},
                            {"buf": "spec_qsa_idx_qk"},
                            {"buf": "seq_len"},
                            {"buf": "page_table"},
                        ],
                    }
                )
            else:
                calls.append(
                    {
                        "label": f"l{layer}.qsa.idx_update",
                        "op": "qsa_indexer_update_k",
                        "lane": 0,
                        "args": [
                            {"buf": "gdn_in_all", "offset": qsa_idx_off},
                            {"buf": f"w.l{layer}.qsa.idx_k_norm"},
                            {"buf": "position"},
                            {"buf": "slot"},
                            {"state": "rec_state"},
                            {"state": "qsa_idx_cache"},
                            {"state": "qsa_idx_cache"},
                            {"buf": "idx_cap"},
                            {"u32": qsa_idx},
                            tok_arg,
                            {"u32": commit_state},
                            {"buf": "cu_seqlens"},
                            {"buf": "seq_len"},
                            {"buf": "page_table"},
                            {"var": "seqs"},
                        ],
                    }
                )
            calls.append(
                {
                    "label": f"l{layer}.qsa.idx_topk",
                    "op": (
                        "qsa_indexer_score_topk_prefill"
                        if is_prefill
                        else ("qsa_indexer_score_topk_ak" if stage_for_spec_commit else "qsa_indexer_score_topk")
                    ),
                    "lane": 0,
                    "args": [
                        {"buf": "gdn_in_all", "offset": qsa_idx_off},
                        {"buf": f"w.l{layer}.qsa.idx_q_norm"},
                        {"buf": "position"},
                        {"buf": "slot"},
                        {"state": "qsa_idx_cache"},
                        {"state": "qsa_idx_cache"},
                        {"buf": "idx_cap"},
                        {"buf": "gpu_slot_out"},
                        {"buf": "qsa_topk_groups"},
                        {"buf": "qsa_topk_counts"},
                        {"u32": qsa_idx},
                        tok_arg,
                        {"buf": "token_to_seq"},
                        {"buf": "seq_len"},
                        {"buf": "page_table"},
                        {"u32": 1} if stage_for_spec_commit else {"var": "seqs"},
                        {"buf": "qsa_radix_ws"},
                        *(({"buf": "d_active_k"},) if stage_for_spec_commit else ()),
                    ],
                }
            )
            sparse_attn_call: dict[str, Any] = {
                "label": f"l{layer}.qsa.sparse_attn",
                "op": (
                    "qsa_sparse_gqa_attn_and_gate_prefill"
                    if is_prefill
                    else ("qsa_sparse_gqa_attn_and_gate_ak" if stage_for_spec_commit else "qsa_sparse_gqa_attn_and_gate")
                ),
                "lane": 0,
                "args": [
                    {"buf": "gdn_qkv_conv"},
                    {"buf": "h_normed"},
                    {"state": "kv_cache"},
                    {"state": "kv_cache"},
                    {"buf": "kv_cap"},
                    {"buf": "position"},
                    {"buf": "slot"},
                    {"buf": "qsa_topk_groups"},
                    {"buf": "qsa_topk_counts"},
                    {"buf": "gdn_out"},
                    {"u32": qsa_idx},
                    tok_arg,
                    {"buf": "token_to_seq"},
                    {"buf": "seq_len"},
                    {"buf": "page_table"},
                    {"u32": 1} if stage_for_spec_commit else {"var": "seqs"},
                    *(({"buf": "d_active_k"},) if stage_for_spec_commit else ()),
                ],
            }
            if not is_prefill:
                sparse_attn_call["after"] = [qk_norm_idx]
            calls.append(sparse_attn_call)
            if not is_prefill:
                if fp8_qsa:
                    calls.append(
                        {
                            "label": f"l{layer}.qsa.o_proj_hc",
                            "op": "out_proj_hc_combine_q8b128" if use_q8 else "out_proj_hc_combine_fp8",
                            "lane": 0,
                            "args": [
                                {"buf": "gdn_out"},
                                {"buf": f"w.l{layer}.qsa.o_proj"},
                                {"buf": f"w.l{layer}.qsa.o_proj.scale"},
                                {"buf": "h_streams"},
                                {"buf": "inj_w"},
                                tok_arg,
                            ],
                        }
                    )
                else:
                    calls.append(
                        {
                            "label": f"l{layer}.qsa.o_proj_hc",
                            "op": "out_proj_hc_combine_bf16",
                            "lane": 0,
                            "args": [
                                {"buf": "gdn_out"},
                                {"buf": f"w.l{layer}.qsa.o_proj"},
                                {"buf": "h_streams"},
                                {"buf": "inj_w"},
                                tok_arg,
                            ],
                        }
                    )
            else:
                add_dense_gemm(
                    f"l{layer}.qsa.o_proj",
                    "gdn_out",
                    f"w.l{layer}.qsa.o_proj",
                    "gdn_qkv_conv",
                    tok_arg,
                    "HIDDEN",
                    "QSA_O_IN",
                    fp8_qsa,
                )
            qsa_idx += 1

        if is_prefill:
            calls.append(
                {
                    "label": f"l{layer}.attn.hc_combine",
                    "op": "hc_combine",
                    "lane": 0,
                    "args": [
                        {"buf": "h_streams"},
                        {"buf": "gdn_qkv_conv"},
                        {"buf": "inj_w"},
                        tok_arg,
                    ],
                }
            )

        # ---- MLP / MoE HyperConnection ----
        add_hc_calls(
            calls,
            f"l{layer}.mlp",
            f"w.l{layer}.mlp_hc",
            True,
            tok_arg,
            gemm_op=gemm_op,
            fused_decode=not is_prefill,
            use_q8_hc=use_q8_hc,
        )
        hc_mix_idx = len(calls) - 1

        if not is_prefill:
            if stage_for_spec_commit:
                plan_idx = len(calls)
                router_idx = plan_idx
                calls.append(
                    {
                        "label": f"l{layer}.moe.topk_plan_publish",
                        "op": "moe_topk_plan_and_publish_ak",
                        "lane": 0,
                        "triggers_worker": "cpu_moe_worker",
                        "bypass_signals": ["mb.cpu_done"],
                        "args": [
                            {"buf": "x_mixed"},
                            {"buf": "router_logits"},
                            {"buf": "expert_cap"},
                            {"buf": "offload_policy"},
                            {"buf": "cache_slot_owner"},
                            {"buf": "expert_to_slot"},
                            {"buf": "slot_last_used"},
                            {"buf": "lru_clock"},
                            {"buf": "gpu_plan"},
                            {"buf": "mb.cpu_plan"},
                            {"buf": "mb.io_x"},
                            {"buf": "mb.cpu_done"},
                            {"buf": "mb.cpu_ready"},
                            {"buf": "mb.dma_plan"},
                            {"u32": layer},
                            tok_arg,
                            {"u32": write_dma},
                            {"buf": f"w.l{layer}.moe.router"},
                            {"buf": f"w.l{layer}.moe.sh_gate_w"},
                            {"buf": "sh_gate_scalar"},
                            {"buf": "gdn_vsplit_sync", "offset": 312 * 4},
                            {"buf": "d_active_k"},
                        ],
                    }
                )
            else:
                plan_idx = len(calls)
                router_idx = plan_idx
                calls.append(
                    {
                        "label": f"l{layer}.moe.topk_plan_publish",
                        "op": "moe_topk_plan_and_publish",
                        "lane": 0,
                        "triggers_worker": "cpu_moe_worker",
                        "bypass_signals": ["mb.cpu_done"],
                        "args": [
                            {"buf": "x_mixed"},
                            {"buf": "router_logits"},
                            {"buf": "expert_cap"},
                            {"buf": "offload_policy"},
                            {"buf": "cache_slot_owner"},
                            {"buf": "expert_to_slot"},
                            {"buf": "slot_last_used"},
                            {"buf": "lru_clock"},
                            {"buf": "gpu_plan"},
                            {"buf": "mb.cpu_plan"},
                            {"buf": "mb.io_x"},
                            {"buf": "mb.cpu_done"},
                            {"buf": "mb.cpu_ready"},
                            {"buf": "mb.dma_plan"},
                            {"u32": layer},
                            tok_arg,
                            {"u32": write_dma},
                            {"buf": f"w.l{layer}.moe.router"},
                            {"buf": f"w.l{layer}.moe.sh_gate_w"},
                            {"buf": "sh_gate_scalar"},
                            {"buf": "gdn_vsplit_sync", "offset": 312 * 4},
                        ],
                    }
                )
        else:
            calls.append(
                {
                    "label": f"l{layer}.moe.router_gemm",
                    "op": "moe_router_gemm_prefill_f32" if is_prefill else gemm_f32_op,
                    "lane": 0,
                    "args": (
                        [
                            {"buf": "x_mixed"},
                            {"buf": f"w.l{layer}.moe.router"},
                            {"buf": "router_logits"},
                            tok_arg,
                        ]
                        if is_prefill
                        else [
                            {"buf": "x_mixed"},
                            {"buf": f"w.l{layer}.moe.router"},
                            {"buf": "router_logits"},
                            tok_arg,
                            {"constant": "NUM_EXPERTS"},
                            {"constant": "HIDDEN"},
                        ]
                    ),
                }
            )
            calls.append(
                {
                    "label": f"l{layer}.moe.router_topk",
                    "op": "moe_router_topk",
                    "lane": 0,
                    "args": [
                        {"buf": "router_logits"},
                        {"buf": "top_ids"},
                        {"buf": "top_weights"},
                        tok_arg,
                    ],
                }
            )
            plan_idx = len(calls)
            calls.append(
                {
                    "label": f"l{layer}.moe.plan_publish",
                    "op": "moe_plan_and_publish",
                    "lane": 0,
                    "triggers_worker": "cpu_moe_worker",
                    "bypass_signals": ["mb.cpu_done"],
                    "args": [
                        {"buf": "x_mixed"},
                        {"buf": "top_ids"},
                        {"buf": "top_weights"},
                        {"buf": "expert_cap"},
                        {"buf": "offload_policy"},
                        {"buf": "cache_slot_owner"},
                        {"buf": "expert_to_slot"},
                        {"buf": "slot_last_used"},
                        {"buf": "lru_clock"},
                        {"buf": "gpu_plan"},
                        {"buf": "mb.cpu_plan"},
                        {"buf": "mb.io_x"},
                        {"buf": "mb.cpu_done"},
                        {"buf": "mb.cpu_ready"},
                        {"buf": "mb.dma_plan"},
                        {"u32": layer},
                        tok_arg,
                        {"u32": write_dma},
                    ],
                }
            )

        # Shared expert on Lane 1 runs in parallel with fused router_topk_plan_m1 (127 SMs idle during top-8 plan!).
        sh_after_idx = hc_mix_idx if not is_prefill else plan_idx
        if not is_prefill and fp8_shared and use_q8:
            calls.append(
                {
                    "label": f"l{layer}.moe.shared_gate_up_silu",
                    "op": "gemm_q8_m8_sh_gate_up_silu",
                    "lane": 1,
                    "after": [sh_after_idx],
                    "args": [
                        {"buf": "x_mixed"},
                        {"buf": f"w.l{layer}.moe.sh_gate_up"},
                        {"buf": f"w.l{layer}.moe.sh_gate_up.scale"},
                        {"buf": "sh_inter"},
                        tok_arg,
                        {"constant": "MOE_INTER"},
                        {"constant": "HIDDEN"},
                    ],
                }
            )
        else:
            add_dense_gemm(
                f"l{layer}.moe.shared_gate_up",
                "x_mixed",
                f"w.l{layer}.moe.sh_gate_up",
                "sh_gate_up",
                tok_arg,
                "MOE_SH_GATE_UP",
                "HIDDEN",
                fp8_shared,
                lane=1,
                after=[sh_after_idx],
            )
            calls.append(
                {
                    "label": f"l{layer}.moe.shared_silu",
                    "op": "silu_mul_bf16_interleaved",
                    "lane": 1,
                    "args": [{"buf": "sh_gate_up"}, {"buf": "sh_inter"}, tok_arg],
                }
            )
        sh_done_idx = len(calls)
        add_dense_gemm(
            f"l{layer}.moe.shared_down",
            "sh_inter",
            f"w.l{layer}.moe.sh_down",
            "sh_out",
            tok_arg,
            "HIDDEN",
            "MOE_INTER",
            fp8_shared,
            lane=1,
        )

        # Lane 0: Fetch promoted experts (UVA or Hardware DMA) -> GPU NVFP4 MoE -> Wait CPU done
        if topology == "dma":
            dma_trig_idx = len(calls)
            calls.append(
                {
                    "label": f"l{layer}.moe.trigger_dma",
                    "op": "moe_trigger_dma",
                    "lane": 0,
                    "after": [plan_idx],
                    "triggers_worker": "dma_moe_worker",
                    "bypass_signals": ["mb.dma_done"],
                    "args": [
                        {"buf": "gpu_plan"},
                        {"buf": "mb.dma_done"},
                        {"buf": "mb.dma_ready"},
                        {"u32": layer},
                    ],
                }
            )
            calls.append(
                {
                    "label": f"l{layer}.moe.wait_dma",
                    "op": "wait_u64_ge_1",
                    "lane": 0,
                    "after": [dma_trig_idx],
                    "args": [{"buf": "mb.dma_done"}],
                }
            )
            calls.append(
                {
                    "label": f"l{layer}.moe.uva_gather_scales",
                    "op": "moe_uva_gather_scales",
                    "lane": 0,
                    "args": [
                        {"buf": "ram.moe_scales"},
                        {"state": "expert_cache"},
                        {"buf": "gpu_plan"},
                        {"u32": layer},
                    ],
                }
            )
        elif is_prefill:
            calls.append(
                {
                    "label": f"l{layer}.moe.uva_gather",
                    "op": "moe_uva_gather_experts",
                    "lane": 0,
                    "after": [plan_idx],
                    "args": [
                        {"buf": "ram.moe_weights"},
                        {"buf": "ram.moe_scales"},
                        {"state": "expert_cache"},
                        {"buf": "gpu_plan"},
                        {"u32": layer},
                    ],
                }
            )
            calls.append(
                {
                    "label": f"l{layer}.moe.gpu_gate_up",
                    "op": "moe_gpu_nvfp4_gate_up_prefill",
                    "lane": 0,
                    "args": [
                        {"buf": "x_mixed"},
                        {"state": "expert_cache"},
                        {"buf": "w.moe_scale2"},
                        {"buf": "gpu_plan"},
                        {"buf": "gdn_out"},
                        {"u32": layer},
                    ],
                }
            )
        else:
            calls.append(
                {
                    "label": f"l{layer}.moe.gpu_gate_up",
                    "op": "moe_uva_and_gpu_gate_up",
                    "lane": 0,
                    "after": [plan_idx],
                    "args": [
                        {"buf": "x_mixed"},
                        {"state": "expert_cache"},
                        {"buf": "w.moe_scale2"},
                        {"buf": "gpu_plan"},
                        {"buf": "gdn_out"},
                        {"buf": "ram.moe_weights"},
                        {"buf": "ram.moe_scales"},
                        {"u32": layer},
                    ],
                }
            )

        if topology == "dma":
            calls.append(
                {
                    "label": f"l{layer}.moe.gpu_gate_up",
                    "op": "moe_gpu_nvfp4_gate_up_prefill" if is_prefill else "moe_gpu_nvfp4_gate_up",
                    "lane": 0,
                    "args": [
                        {"buf": "x_mixed"},
                        {"state": "expert_cache"},
                        {"buf": "w.moe_scale2"},
                        {"buf": "gpu_plan"},
                        {"buf": "gdn_out"},
                        {"u32": layer},
                    ],
                }
            )
        if is_prefill:
            calls.append(
                {
                    "label": f"l{layer}.moe.gpu_down",
                    "op": "moe_gpu_nvfp4_down_prefill",
                    "lane": 0,
                    "args": [
                        {"buf": "gdn_out"},
                        {"state": "expert_cache"},
                        {"buf": "w.moe_scale2"},
                        {"buf": "gpu_plan"},
                        {"buf": "gpu_slot_out"},
                        {"u32": layer},
                    ],
                }
            )
            wait_cpu_idx = len(calls)
            calls.append(
                {
                    "label": f"l{layer}.moe.wait_cpu",
                    "op": "wait_u64_ge_1",
                    "lane": 0,
                    "args": [{"buf": "mb.cpu_done"}],
                }
            )
            calls.append(
                {
                    "label": f"l{layer}.moe.combine_hc",
                    "op": "moe_combine_shared_hc",
                    "lane": 0,
                    "after": [wait_cpu_idx, sh_done_idx],
                    "args": [
                        {"buf": "x_mixed"},
                        {"buf": "sh_out"},
                        {"buf": f"w.l{layer}.moe.sh_gate_w"},
                        {"buf": "gpu_slot_out"},
                        {"buf": "mb.io_y"},
                        {"buf": "gpu_plan"},
                        {"buf": "mb.cpu_plan"},
                        {"buf": "h_streams"},
                        {"buf": "inj_w"},
                        tok_arg,
                    ],
                }
            )
        else:
            # Overlap the ~3.2 us host_mapped PCIe wait (`mb.cpu_done`) on Lane 1 right after shared_down + plan,
            # completely hidden behind `moe_gpu_nvfp4_gate_up` on Lane 0!
            wait_cpu_idx = len(calls)
            calls.append(
                {
                    "label": f"l{layer}.moe.wait_cpu",
                    "op": "wait_u64_ge_1",
                    "lane": 1,
                    "after": [plan_idx, sh_done_idx],
                    "args": [{"buf": "mb.cpu_done"}],
                }
            )
            calls.append(
                {
                    "label": f"l{layer}.moe.gpu_down_combine",
                    "op": "moe_gpu_nvfp4_down_combine",
                    "lane": 0,
                    "after": [wait_cpu_idx],
                    "args": [
                        {"buf": "gdn_out"},
                        {"state": "expert_cache"},
                        {"buf": "w.moe_scale2"},
                        {"buf": "gpu_plan"},
                        {"buf": "gpu_slot_out"},
                        {"buf": "x_mixed"},
                        {"buf": "sh_out"},
                        {"buf": f"w.l{layer}.moe.sh_gate_w"},
                        {"buf": "mb.io_y"},
                        {"buf": "mb.cpu_plan"},
                        {"buf": "h_streams"},
                        {"buf": "inj_w"},
                        {"buf": "sh_gate_scalar"},
                        {"u32": layer},
                        tok_arg,
                    ],
                }
            )

    # ---- Final HyperConnection Mixer -> Last Row -> LM Head ----
    add_hc_calls(
        calls,
        "final",
        "w.final_hc",
        False,
        tok_arg,
        gemm_op=gemm_op,
        fused_decode=not is_prefill,
        use_q8_hc=use_q8_hc,
    )
    if capture_dflash_taps and not stage_for_spec_commit:
        add_dflash_ctx_materialize_calls(
            calls, "dflash_ctx", tok_arg, dynamic_limit=False, gemm_op=gemm_op, use_dflash_fp8=use_dflash_fp8
        )
    if emit_lm_head:
        if is_prefill:
            calls.append(
                {
                    "label": "copy_last_row",
                    "op": "copy_last_row",
                    "lane": 0,
                    "args": [{"buf": "x_mixed"}, {"buf": "final_x"}, tok_arg],
                }
            )
            lm_in_buf = "final_x"
            lm_m_arg: dict[str, Any] = {"u32": 1}
        else:
            lm_in_buf = "x_mixed"
            lm_m_arg = {"var": "seqs"}
        if fp8_lm_head:
            calls.append(
                {
                    "label": "lm_head",
                    "op": "gemm_q8_m8_VOCAB_f32" if use_q8 else "gemm_fp8_m8_VOCAB_f32",
                    "lane": 0,
                    "args": [
                        {"buf": lm_in_buf},
                        {"buf": "w.lm_head"},
                        {"buf": "w.lm_head.scale"},
                        {"buf": "out_logits"},
                        lm_m_arg,
                        {"constant": "VOCAB"},
                        {"constant": "HIDDEN"},
                    ],
                }
            )
        else:
            calls.append(
                {
                    "label": "lm_head",
                    "op": "gemm_bf16_tn_f32",
                    "lane": 0,
                    "args": [
                        {"buf": lm_in_buf},
                        {"buf": "w.lm_head"},
                        {"buf": "out_logits"},
                        lm_m_arg,
                        {"constant": "VOCAB"},
                        {"constant": "HIDDEN"},
                    ],
                }
            )
        calls.append(
            {
                "label": "gpu_sample_logits",
                "op": "gpu_sample_logits_split32",
                "lane": 0,
                "args": [
                    {"buf": "out_logits"},
                    {"buf": "sampling_temperature"},
                    {"buf": "sampling_top_k"},
                    {"buf": "sampling_top_p"},
                    {"buf": "sampling_min_p"},
                    {"buf": "sampling_seed"},
                    {"buf": "seq_len"},
                    {"buf": "output_tokens"},
                    {"buf": "sample_ws_max"},
                    {"buf": "sample_ws_id"},
                    {"buf": "sample_done_cnt"},
                    lm_m_arg,
                    {"u32": output_tokens_stride},
                ],
            }
        )
    return calls


def build_spec_decode_calls(
    num_layers: int,
    topology: str,
    use_dflash_fp8: bool = False,
    target_fp8_groups: frozenset[str] = frozenset(),
    target_w8_dtype: str = "q8b128",
    use_draft_head_subset: bool = False,
    draft_vocab_bpe: int = 98304,
) -> list[dict[str, Any]]:
    """Fused single-graph Stage 2 DFlash2 draft + 8-token target verify + exact `nacc` state commit."""
    calls: list[dict[str, Any]] = []
    t8 = {"u32": DFLASH_BLOCK}
    t7 = {"u32": DFLASH_PRED_ROWS}
    fp8_lm_head = "lm_head" in target_fp8_groups
    lm_head_w8_op = "gemm_q8_m8_VOCAB_f32" if target_w8_dtype == "q8b128" else "gemm_fp8_m8_VOCAB_f32"

    def add_df_gemm(label: str, x_buf: str, w_buf: str, out_buf: str, m_arg: dict[str, Any], n_const: str, k_const: str) -> None:
        if use_dflash_fp8:
            calls.append(
                {
                    "label": label,
                    "op": f"gemm_fp8_m8_{n_const}",
                    "lane": 0,
                    "args": [
                        {"buf": x_buf},
                        {"buf": w_buf},
                        {"buf": f"{w_buf}.scale"},
                        {"buf": out_buf},
                        m_arg,
                        {"constant": n_const},
                        {"constant": k_const},
                    ],
                }
            )
        else:
            calls.append(
                {
                    "label": label,
                    "op": "gemm_bf16_tn",
                    "lane": 0,
                    "args": [
                        {"buf": x_buf},
                        {"buf": w_buf},
                        {"buf": out_buf},
                        m_arg,
                        {"constant": n_const},
                        {"constant": k_const},
                    ],
                }
            )

    # ---- Phase 1: DFlash2 5-layer causal sliding-window GQA drafter + CandidateSelector ----
    calls.append(
        {
            "label": "df.embed_block",
            "op": "dflash_embed_block",
            "lane": 0,
            "args": [
                {"buf": "token_ids"},
                {"buf": "w.embed"},
                {"buf": "df_res"},
                {"u32": DFLASH_MASK_TOKEN},
            ],
        }
    )
    calls.append(
        {
            "label": "df.l0.in_norm",
            "op": "dflash_rmsnorm",
            "lane": 0,
            "args": [{"buf": "df_res"}, {"buf": "w.df.l0.in_norm"}, {"buf": "df_h"}, t8],
        }
    )
    for dl in range(DFLASH_NUM_LAYERS):
        if dl > 0:
            calls.append(
                {
                    "label": f"df.l{dl}.in_add_norm",
                    "op": "dflash_add_rmsnorm",
                    "lane": 0,
                    "args": [
                        {"buf": "df_mlp_out"},
                        {"buf": "df_res"},
                        {"buf": f"w.df.l{dl}.in_norm"},
                        {"buf": "df_h"},
                        t8,
                    ],
                }
            )
        add_df_gemm(f"df.l{dl}.attn_conv_proj", "df_h", f"w.df.l{dl}.attn_conv_proj", "df_conv_delta", t8, "DFLASH_CONV_OUT", "HIDDEN")
        calls.append(
            {
                "label": f"df.l{dl}.attn_conv_prep",
                "op": "dflash_grouped_conv",
                "lane": 0,
                "args": [
                    {"buf": "df_h"},
                    {"buf": "df_conv_delta"},
                    {"buf": f"w.df.l{dl}.attn_conv_base"},
                    t8,
                    {"u32": 0},
                ],
            }
        )
        add_df_gemm(f"df.l{dl}.qkv_proj", "df_h", f"w.df.l{dl}.qkv", "df_qkv", t8, "DFLASH_QKV_OUT", "HIDDEN")
        calls.append(
            {
                "label": f"df.l{dl}.qk_norm_rope",
                "op": "dflash_block_qk_norm_rope",
                "lane": 0,
                "args": [
                    {"buf": "df_qkv"},
                    {"buf": "df_qkv", "offset": HIDDEN * 2},
                    {"buf": f"w.df.l{dl}.q_norm"},
                    {"buf": f"w.df.l{dl}.k_norm"},
                    {"buf": "position"},
                    {"buf": "df_q_rot"},
                    {"buf": "df_k_rot"},
                    t8,
                ],
            }
        )
        calls.append(
            {
                "label": f"df.l{dl}.sliding_attn",
                "op": "dflash_sliding_gqa_attn",
                "lane": 0,
                "args": [
                    {"buf": "df_q_rot"},
                    {"buf": "df_k_rot"},
                    {"buf": "df_qkv", "offset": (HIDDEN + DFLASH_KV_OUT) * 2},
                    {"buf": "position"},
                    {"buf": "slot"},
                    {"state": "rec_state"},
                    {"buf": "df_attn_out"},
                    {"buf": "gemm_sync_cnt", "offset": 48 * 4},
                    {"u32": dl},
                    t8,
                ],
            }
        )
        add_df_gemm(f"df.l{dl}.o_proj", "df_attn_out", f"w.df.l{dl}.o_proj", "df_o_out", t8, "HIDDEN", "HIDDEN")
        calls.append(
            {
                "label": f"df.l{dl}.attn_conv_fin",
                "op": "dflash_grouped_conv",
                "lane": 0,
                "args": [
                    {"buf": "df_o_out"},
                    {"buf": "df_conv_delta"},
                    {"buf": f"w.df.l{dl}.attn_conv_base"},
                    t8,
                    {"u32": 1},
                ],
            }
        )
        calls.append(
            {
                "label": f"df.l{dl}.post_add_norm",
                "op": "dflash_add_rmsnorm",
                "lane": 0,
                "args": [
                    {"buf": "df_o_out"},
                    {"buf": "df_res"},
                    {"buf": f"w.df.l{dl}.post_norm"},
                    {"buf": "df_h"},
                    t8,
                ],
            }
        )
        add_df_gemm(f"df.l{dl}.mlp_conv_proj", "df_h", f"w.df.l{dl}.mlp_conv_proj", "df_conv_delta", t8, "DFLASH_CONV_OUT", "HIDDEN")
        calls.append(
            {
                "label": f"df.l{dl}.mlp_conv_prep",
                "op": "dflash_grouped_conv",
                "lane": 0,
                "args": [
                    {"buf": "df_h"},
                    {"buf": "df_conv_delta"},
                    {"buf": f"w.df.l{dl}.mlp_conv_base"},
                    t8,
                    {"u32": 0},
                ],
            }
        )
        if use_dflash_fp8:
            calls.append(
                {
                    "label": f"df.l{dl}.mlp_gate_up_silu",
                    "op": "gemm_fp8_m8_df_gate_up_silu",
                    "lane": 0,
                    "args": [
                        {"buf": "df_h"},
                        {"buf": f"w.df.l{dl}.mlp_gate_up"},
                        {"buf": f"w.df.l{dl}.mlp_gate_up.scale"},
                        {"buf": "df_mlp_inter"},
                        t8,
                        {"constant": "DFLASH_MLP_INTER"},
                        {"constant": "HIDDEN"},
                    ],
                }
            )
        else:
            add_df_gemm(f"df.l{dl}.mlp_gate_up", "df_h", f"w.df.l{dl}.mlp_gate_up", "df_mlp_gate_up", t8, "DFLASH_MLP_GATE_UP", "HIDDEN")
            calls.append(
                {
                    "label": f"df.l{dl}.mlp_silu",
                    "op": "dflash_silu_mul_mlp",
                    "lane": 0,
                    "args": [{"buf": "df_mlp_gate_up"}, {"buf": "df_mlp_inter"}],
                }
            )
        add_df_gemm(f"df.l{dl}.mlp_down", "df_mlp_inter", f"w.df.l{dl}.mlp_down", "df_mlp_out", t8, "HIDDEN", "DFLASH_MLP_INTER")
        calls.append(
            {
                "label": f"df.l{dl}.mlp_conv_fin",
                "op": "dflash_grouped_conv",
                "lane": 0,
                "args": [
                    {"buf": "df_mlp_out"},
                    {"buf": "df_conv_delta"},
                    {"buf": f"w.df.l{dl}.mlp_conv_base"},
                    t8,
                    {"u32": 1},
                ],
            }
        )

    calls.append(
        {
            "label": "df.final_add_norm",
            "op": "dflash_add_rmsnorm",
            "lane": 0,
            "args": [{"buf": "df_mlp_out"}, {"buf": "df_res"}, {"buf": "w.df.norm"}, {"buf": "df_h"}, t8],
        }
    )
    calls.append(
        {
            "label": "df.slice_pred",
            "op": "dflash_slice_pred_rows",
            "lane": 0,
            "args": [{"buf": "df_h"}, {"buf": "df_pred_h"}],
        }
    )
    if use_draft_head_subset:
        calls.append(
            {
                "label": "df.pred_lm_head",
                "op": "gemm_q8_m8_draft_head_f32",
                "lane": 0,
                "args": [
                    {"buf": "df_pred_h"},
                    {"buf": "w.lm_head"},
                    {"buf": "w.lm_head.scale"},
                    {"buf": "df_pred_logits"},
                    t7,
                    {"u32": draft_vocab_bpe},
                    {"u32": 248044},
                    {"u32": 32},
                    {"constant": "VOCAB"},
                    {"constant": "HIDDEN"},
                ],
            }
        )
    elif fp8_lm_head:
        calls.append(
            {
                "label": "df.pred_lm_head",
                "op": lm_head_w8_op,
                "lane": 0,
                "args": [
                    {"buf": "df_pred_h"},
                    {"buf": "w.lm_head"},
                    {"buf": "w.lm_head.scale"},
                    {"buf": "df_pred_logits"},
                    t7,
                    {"constant": "VOCAB"},
                    {"constant": "HIDDEN"},
                ],
            }
        )
    else:
        calls.append(
            {
                "label": "df.pred_lm_head",
                "op": "gemm_bf16_tn_f32",
                "lane": 0,
                "args": [
                    {"buf": "df_pred_h"},
                    {"buf": "w.lm_head"},
                    {"buf": "df_pred_logits"},
                    t7,
                    {"constant": "VOCAB"},
                    {"constant": "HIDDEN"},
                ],
            }
        )
    add_df_gemm("df.sel_hproj", "df_pred_h", "w.df.sel_hproj", "df_hidden_r", t7, "DFLASH_SEL_RANK", "HIDDEN")
    calls.append(
        {
            "label": "df.logits_topk16",
            "op": "dflash_logits_topk16",
            "lane": 0,
            "args": [
                {"buf": "df_pred_logits"},
                {"buf": "df_cand_ids"},
                {"buf": "df_cand_vals"},
                {"buf": "gemm_sync_cnt", "offset": 48 * 4},
            ],
        }
    )
    if use_dflash_fp8:
        calls.append(
            {
                "label": "df.selector_walk",
                "op": "dflash_selector_walk_fp8_stoch",
                "lane": 0,
                "args": [
                    {"buf": "df_cand_ids"},
                    {"buf": "df_cand_vals"},
                    {"buf": "df_hidden_r"},
                    {"buf": "w.df.sel_pred"},
                    {"buf": "w.df.sel_pred.scale"},
                    {"buf": "w.df.sel_succ"},
                    {"buf": "w.df.sel_succ.scale"},
                    {"buf": "token_ids"},
                    {"buf": "spec_tokens"},
                    {"buf": "sampling_temperature"},
                    {"buf": "sampling_top_k"},
                    {"buf": "sampling_seed"},
                    {"buf": "position"},
                    {"buf": "df_draft_cand_probs"},
                    {"buf": "df_draft_chosen_prob"},
                    {"buf": "d_active_k"},
                ],
            }
        )
    else:
        calls.append(
            {
                "label": "df.selector_walk",
                "op": "dflash_selector_walk_stoch",
                "lane": 0,
                "args": [
                    {"buf": "df_cand_ids"},
                    {"buf": "df_cand_vals"},
                    {"buf": "df_hidden_r"},
                    {"buf": "w.df.sel_pred"},
                    {"buf": "w.df.sel_succ"},
                    {"buf": "token_ids"},
                    {"buf": "spec_tokens"},
                    {"buf": "sampling_temperature"},
                    {"buf": "sampling_top_k"},
                    {"buf": "sampling_seed"},
                    {"buf": "position"},
                    {"buf": "df_draft_cand_probs"},
                    {"buf": "df_draft_chosen_prob"},
                    {"buf": "d_active_k"},
                ],
            }
        )

    # ---- Phase 2: Target 8-token verify (`commit_state = 0`, stage GDN/QSA, capture taps) ----
    target_calls = build_step_calls(
        num_layers=num_layers,
        topology=topology,
        tok_arg={"var": "tokens"},
        commit_state=0,
        is_prefill=False,
        capture_dflash_taps=True,
        stage_for_spec_commit=True,
        tok_buf="spec_tokens",
        emit_lm_head=False,
        update_max_ctx_on_embed=False,
        use_dflash_fp8=use_dflash_fp8,
        target_fp8_groups=target_fp8_groups,
        target_w8_dtype=target_w8_dtype,
    )
    base_idx = len(calls)
    for c in target_calls:
        if "after" in c:
            c = dict(c)
            c["after"] = [idx + base_idx for idx in c["after"]]
        calls.append(c)

    if fp8_lm_head:
        calls.append(
            {
                "label": "spec.verify_lm_head",
                "op": lm_head_w8_op,
                "lane": 0,
                "args": [
                    {"buf": "x_mixed"},
                    {"buf": "w.lm_head"},
                    {"buf": "w.lm_head.scale"},
                    {"buf": "spec_verify_logits"},
                    t8,
                    {"constant": "VOCAB"},
                    {"constant": "HIDDEN"},
                ],
            }
        )
    else:
        calls.append(
            {
                "label": "spec.verify_lm_head",
                "op": "gemm_bf16_tn_f32",
                "lane": 0,
                "args": [
                    {"buf": "x_mixed"},
                    {"buf": "w.lm_head"},
                    {"buf": "spec_verify_logits"},
                    t8,
                    {"constant": "VOCAB"},
                    {"constant": "HIDDEN"},
                ],
            }
        )
    calls.append(
        {
            "label": "spec.verify_sample",
            "op": "dflash_verify_sample_split16",
            "lane": 0,
            "args": [
                {"buf": "spec_verify_logits"},
                {"buf": "spec_tokens"},
                {"buf": "df_cand_ids"},
                {"buf": "df_draft_cand_probs"},
                {"buf": "df_draft_chosen_prob"},
                {"buf": "sampling_temperature"},
                {"buf": "sampling_top_k"},
                {"buf": "sampling_top_p"},
                {"buf": "sampling_min_p"},
                {"buf": "sampling_seed"},
                {"buf": "position"},
                {"buf": "d_active_k"},
                {"buf": "spec_verify_pred"},
                {"buf": "spec_verify_accept"},
                {"buf": "spec_verify_ws_max"},
                {"buf": "spec_verify_ws_id"},
                {"buf": "spec_verify_done_cnt"},
            ],
        }
    )
    calls.append(
        {
            "label": "spec.finalize_accept",
            "op": "dflash_finalize_accept_stoch",
            "lane": 0,
            "args": [
                {"buf": "spec_tokens"},
                {"buf": "spec_verify_pred"},
                {"buf": "spec_verify_accept"},
                {"buf": "spec_verify_logits"},
                {"buf": "sampling_temperature"},
                {"buf": "sampling_top_k"},
                {"buf": "d_active_k"},
                {"buf": "output_tokens"},
                {"buf": "accepted_count"},
                {"buf": "out_logits"},
            ],
        }
    )

    # ---- Phase 3: Exact `nacc in 1..8` state commits (zero host sync!) ----
    calls.append(
        {
            "label": "spec.commit_ple",
            "op": "dflash_commit_ple",
            "lane": 0,
            "args": [
                {"buf": "spec_tokens"},
                {"buf": "ple_gv_norm"},
                {"buf": "position"},
                {"buf": "slot"},
                {"buf": "accepted_count"},
                {"state": "rec_state"},
            ],
        }
    )
    calls.append(
        {
            "label": "spec.commit_gdn_conv",
            "op": "dflash_commit_gdn_conv_all",
            "lane": 0,
            "args": [
                {"buf": "spec_gdn_qkv"},
                {"buf": "position"},
                {"buf": "slot"},
                {"buf": "accepted_count"},
                {"state": "rec_state"},
            ],
        }
    )
    calls.append(
        {
            "label": "spec.commit_gdn_ssm",
            "op": "dflash_commit_gdn_ssm_all",
            "lane": 0,
            "args": [
                {"buf": "spec_gdn_qkv_conv"},
                {"buf": "spec_gdn_a"},
                {"buf": "spec_gdn_b"},
                {"buf": "w.gdn_a_log_all"},
                {"buf": "w.gdn_dt_bias_all"},
                {"buf": "position"},
                {"buf": "slot"},
                {"buf": "accepted_count"},
                {"state": "rec_state"},
            ],
        }
    )
    calls.append(
        {
            "label": "spec.commit_qsa_idx",
            "op": "dflash_commit_qsa_idx_all",
            "lane": 0,
            "args": [
                {"buf": "spec_qsa_idx_qk"},
                {"buf": "w.qsa_idx_knorm_all"},
                {"buf": "position"},
                {"buf": "slot"},
                {"buf": "accepted_count"},
                {"state": "rec_state"},
                {"state": "qsa_idx_cache"},
                {"state": "qsa_idx_cache"},
                {"buf": "idx_cap"},
                {"buf": "seq_len"},
                {"buf": "page_table"},
            ],
        }
    )
    add_dflash_ctx_materialize_calls(
        calls, "spec.dflash_ctx", t8, dynamic_limit=True, gemm_op="gemm_bf16_tn", use_dflash_fp8=use_dflash_fp8
    )
    return calls


def generate_qwen4_manifest(
    model_cfg: dict[str, Any],
    profile_name: str,
    profile_cfg: dict[str, Any],
    build_index: dict[str, Any],
    num_layers_override: int | None = None,
    max_context_override: int | None = None,
    max_seqs_override: int | None = None,
    max_tokens_override: int | None = None,
    kv_dtype_override: str | None = None,
    idx_dtype_override: str | None = None,
    dflash_dtype_override: str | None = None,
    target_fp8_override: str | None = None,
    target_w8_dtype_override: str | None = None,
    topology_override: str | None = None,
    offload_frac_q16_override: str | int | None = None,
    cpu_workers_override: int | None = None,
    numa_override: str | None = None,
    ple_tier_override: str | None = None,
    adaptive_draft_thresh_override: float | None = None,
    draft_vocab_bpe_override: int | None = None,
    gpu_vram_mib: int = 0,
) -> dict[str, Any]:
    num_layers = int(num_layers_override or profile_cfg.get("num_layers", 40))
    topology = str(topology_override or profile_cfg.get("topology", "uva")).strip().lower()
    if topology not in {"uva", "dma"}:
        raise SystemExit(f"Unsupported topology `{topology}` in profile `{profile_name}` (expected uva|dma).")

    ple_tier = str(ple_tier_override or profile_cfg.get("ple_tier", "nvme")).strip().lower()
    if ple_tier not in {"ram", "nvme"}:
        raise SystemExit(f"Unsupported resolved ple_tier `{ple_tier}` (expected ram|nvme).")
    use_ram_ple = ple_tier == "ram"

    numa_raw = str(numa_override or profile_cfg.get("numa", "gpu_local")).strip().lower()
    if numa_raw == "interleave":
        numa_policy = "numa_tp"
    elif numa_raw in {"gpu_local", "numa_tp", "any"}:
        numa_policy = numa_raw
    else:
        raise SystemExit(f"Unsupported NUMA policy `{numa_raw}` (expected gpu_local|numa_tp|interleave|any).")

    offload_use_machine = False
    offload_frac_int: int | None = None
    if offload_frac_q16_override is not None:
        raw_frac = str(offload_frac_q16_override).strip().lower()
        if raw_frac == "machine":
            offload_use_machine = True
        else:
            try:
                offload_frac_int = int(raw_frac)
            except ValueError as exc:
                raise SystemExit(
                    f"--offload-frac-q16 must be an integer in [0, 65536] or `machine` (got `{offload_frac_q16_override}`)."
                ) from exc
            if not (0 <= offload_frac_int <= 65536):
                raise SystemExit(f"--offload-frac-q16 must be in [0, 65536] (got {offload_frac_int}).")
    if cpu_workers_override is not None and not (1 <= cpu_workers_override <= 64):
        raise SystemExit(f"--cpu-workers must be in [1, 64] (got {cpu_workers_override}).")

    kv_dtype = str(kv_dtype_override or profile_cfg.get("kv_dtype", "q8_0")).strip().lower()
    if kv_dtype not in {"bf16", "fp8_e4m3", "q8_0", "k8v4"}:
        raise SystemExit(f"Unsupported kv_dtype `{kv_dtype}` (expected bf16|q8_0|k8v4|fp8_e4m3).")

    idx_dtype = str(idx_dtype_override or profile_cfg.get("idx_dtype", "fp8_e4m3")).strip().lower()
    if idx_dtype not in {"bf16", "fp8_e4m3"}:
        raise SystemExit(f"Unsupported idx_dtype `{idx_dtype}` (expected bf16|fp8_e4m3).")
    use_fp8_idx = idx_dtype == "fp8_e4m3"

    dflash_dtype = str(dflash_dtype_override or profile_cfg.get("dflash_dtype", "fp8_e4m3")).strip().lower()
    if dflash_dtype not in {"bf16", "fp8_e4m3"}:
        raise SystemExit(f"Unsupported dflash_dtype `{dflash_dtype}` (expected bf16|fp8_e4m3).")

    target_fp8_raw = target_fp8_override if target_fp8_override is not None else profile_cfg.get("target_fp8", "all")
    target_fp8_groups = parse_target_fp8_groups(target_fp8_raw)
    target_w8_dtype = str(target_w8_dtype_override or profile_cfg.get("target_w8_dtype", "q8b128")).strip().lower()
    if target_w8_dtype not in {"q8b128", "fp8_e4m3"}:
        raise SystemExit(f"Unsupported target_w8_dtype `{target_w8_dtype}` (expected q8b128|fp8_e4m3).")
    fp8_shared = "shared" in target_fp8_groups
    fp8_gdn = "gdn" in target_fp8_groups
    fp8_qsa = "qsa" in target_fp8_groups
    fp8_lm_head = "lm_head" in target_fp8_groups
    use_target_q8 = bool(target_fp8_groups) and (target_w8_dtype == "q8b128")
    use_q8_hc = ("hc" in target_fp8_groups) and use_target_q8
    use_target_fp8 = bool(target_fp8_groups) and (target_w8_dtype == "fp8_e4m3")

    max_seqs = int(max_seqs_override or profile_cfg.get("max_seqs", 4))
    if max_seqs < 1 or max_seqs > 16:
        raise SystemExit(f"max_seqs must be in [1, 16] (got {max_seqs}).")
    max_tokens = int(max_tokens_override or profile_cfg.get("max_tokens", 2048))
    max_context = int(max_context_override or profile_cfg.get("max_context", 1048576))
    if max_context < 4096 or (max_context % QSA_PAGE_TOKENS) != 0:
        raise SystemExit(f"max_context must be >= 4096 and a multiple of {QSA_PAGE_TOKENS} (got {max_context}).")
    max_comp_groups = max_context // QSA_COMPRESS_RATIO
    max_pages = max_context // QSA_PAGE_TOKENS
    kv_min_pages = 0
    kv_max_vram_pages = min(36864, max_pages)
    default_kv_pages_base = 9216 if (gpu_vram_mib >= 22000 and num_layers >= 40) else 2560
    default_kv_pages = max(1, min(default_kv_pages_base, kv_max_vram_pages))
    max_assign = max_tokens * TOP_K

    num_gdn = sum(1 for l in range(num_layers) if l % 4 != 3)
    num_qsa = sum(1 for l in range(num_layers) if l % 4 == 3)
    has_ple = num_layers >= 2
    spec_tokens = int(profile_cfg.get("spec_tokens", 1))
    has_dflash = spec_tokens > 1
    use_dflash_fp8 = has_dflash and (dflash_dtype == "fp8_e4m3")
    has_fp8_weights = use_dflash_fp8 or use_target_fp8
    has_q8_weights = use_target_q8
    adaptive_draft_thresh = float(
        adaptive_draft_thresh_override
        if adaptive_draft_thresh_override is not None
        else profile_cfg.get("adaptive_draft_thresh", 1.4)
    )
    draft_vocab_bpe = int(
        draft_vocab_bpe_override
        if draft_vocab_bpe_override is not None
        else profile_cfg.get("draft_vocab_bpe", 98304)
    )
    use_draft_head_subset = (
        has_dflash
        and use_target_q8
        and ("lm_head" in target_fp8_groups)
        and draft_vocab_bpe > 0
        and draft_vocab_bpe < VOCAB
        and (draft_vocab_bpe % 16 == 0)
    )
    draft_logits_cols: int | str = (draft_vocab_bpe + 32) if use_draft_head_subset else "VOCAB"

    if num_qsa == 0 or num_gdn == 0:
        raise SystemExit(f"Profile `{profile_name}` must include both GDN and QSA layers (got num_layers={num_layers}).")
    if has_dflash and (spec_tokens != DFLASH_BLOCK or num_layers <= max(DFLASH_TAP_TARGET_LAYERS)):
        raise SystemExit(
            f"Profile `{profile_name}` requires spec_tokens={DFLASH_BLOCK} and num_layers>{max(DFLASH_TAP_TARGET_LAYERS)} for DFlash2."
        )

    # Allow elastic VMM auto-sizing to reclaim all remaining free VRAM (minus headroom) up to 100% expert residency!
    max_cache_slots = num_layers * NUM_EXPERTS
    max_cache_bytes = max_cache_slots * EXPERT_BYTES
    min_cache_bytes = 67108864  # 64 MiB >= AUTO_SIZE_THRESHOLD_BYTES so vmm_resize_invariance auto-sizes & shrinks

    rec = compute_rec_layout(num_gdn, num_qsa, has_ple, has_dflash=has_dflash)

    if kv_dtype in {"fp8_e4m3", "q8_0"}:
        # Per-32-dim Q8_0 (int8) or FP8 E4M3FN + FP16 scale: 256B data + 16B scale = 272B/head -> 10,880 B/tok (170 KiB/page).
        kv_bytes_per_token = num_qsa * 2 * QSA_KV_HEADS * (QSA_HEAD_DIM + (QSA_HEAD_DIM // 32) * 2)
    elif kv_dtype == "k8v4":
        # Per-32-dim Q8_0 K (272B/head) + Q4 V (128B data + 16B scale = 144B/head) -> 8,320 B/tok (130 KiB/page).
        kv_bytes_per_token = num_qsa * QSA_KV_HEADS * ((QSA_HEAD_DIM + (QSA_HEAD_DIM // 32) * 2) + ((QSA_HEAD_DIM // 2) + (QSA_HEAD_DIM // 32) * 2))
    else:
        kv_bytes_per_token = num_qsa * 2 * QSA_KV_HEADS * QSA_HEAD_DIM * 2  # 20,480 B/tok for 40L BF16
    kv_page_bytes = QSA_PAGE_TOKENS * kv_bytes_per_token  # 320 KiB (BF16), 170 KiB (Q8_0/FP8), or 130 KiB (K8V4)
    if use_fp8_idx:
        # Per-128-dim FP8 E4M3FN + FP32 scale: 4*(128+4) = 528 B/layer/page -> 330 B/tok (330 MiB at 1M) for 40L!
        idx_bytes_per_token = num_qsa * ((128 + 4) // QSA_COMPRESS_RATIO)
    else:
        idx_bytes_per_token = num_qsa * (128 * 2 // QSA_COMPRESS_RATIO)  # 640 B/tok for 40L
    idx_page_bytes = QSA_PAGE_TOKENS * idx_bytes_per_token  # 5,280 B (FP8) or 10,240 B (BF16)

    model_name = str(model_cfg.get("model", {}).get("name", "qwen4-35b-a3b-nvfp4"))
    mb = ManifestBuilder(model_name)
    mb.set_chat(tool_parser="xml_function", reasoning_parser="think_tags", tool_call_end_token="</tool_call>")
    mb.set_moe(num_experts_per_layer=NUM_EXPERTS, top_k=TOP_K)

    # ---- Constants ----
    consts = {
        "NUM_LAYERS": num_layers,
        "NUM_QSA_LAYERS": num_qsa,
        "VOCAB": VOCAB,
        "HIDDEN": HIDDEN,
        "HC_COUNT": HC_COUNT,
        "HC_HIDDEN": HC_HIDDEN,
        "HC_LOWRANK": HC_LOWRANK,
        "GDN_CONV_DIM": GDN_CONV_DIM,
        "GDN_V_DIM": GDN_V_DIM,
        "GDN_V_HEADS": GDN_V_HEADS,
        "GDN_IN_ALL": GDN_IN_ALL,
        "QSA_O_IN": QSA_O_IN,
        "QSA_QKV_IDX": QSA_QKV_IDX,
        "MAX_TOKENS": max_tokens,
        "MAX_CONTEXT": max_context,
        "MAX_COMP_GROUPS": max_comp_groups,
        "MAX_PAGES": max_pages,
        "NUM_EXPERTS": NUM_EXPERTS,
        "TOP_K": TOP_K,
        "MOE_INTER": MOE_INTER,
        "MOE_SH_GATE_UP": MOE_SH_GATE_UP,
        "MAX_ASSIGN": max_assign,
        "EXPERT_W_BYTES": EXPERT_W_BYTES,
        "EXPERT_S_BYTES": EXPERT_S_BYTES,
        "MAX_CACHE_SLOTS": max_cache_slots,
        "GPU_PLAN_BYTES": GPU_PLAN_BYTES,
        "CPU_PLAN_BYTES": CPU_PLAN_BYTES,
        **rec,
    }
    if has_ple:
        consts["PLE_TOTAL_ROWS"] = PLE_TOTAL_ROWS
        consts["PLE_ROW_BYTES"] = PLE_ROW_BYTES
    if has_dflash:
        consts.update(
            {
                "NUM_GDN_LAYERS": num_gdn,
                "QSA_IDX_OUT": QSA_IDX_OUT,
                "DFLASH_BLOCK": DFLASH_BLOCK,
                "DFLASH_PRED_ROWS": DFLASH_PRED_ROWS,
                "DFLASH_KV_OUT": DFLASH_KV_OUT,
                "DFLASH_QKV_OUT": DFLASH_QKV_OUT,
                "DFLASH_CTX_KV_OUT": DFLASH_CTX_KV_OUT,
                "DFLASH_MLP_INTER": DFLASH_MLP_INTER,
                "DFLASH_MLP_GATE_UP": DFLASH_MLP_GATE_UP,
                "DFLASH_CONV_OUT": DFLASH_CONV_OUT,
                "DFLASH_TOP_K": DFLASH_TOP_K,
                "DFLASH_SEL_RANK": DFLASH_SEL_RANK,
                "DFLASH_TAP_WIDTH": DFLASH_TAP_WIDTH,
            }
        )
    for k, v in consts.items():
        mb.add_constant(k, v)

    # ---- Calib ----
    default_cpu_workers = int(profile_cfg.get("cpu_workers", 12))
    cpu_workers_val = default_cpu_workers if cpu_workers_override is None else int(cpu_workers_override)
    mb.add_calib(
        "CPU_WORKERS",
        {
            "dtype": "u32",
            "role": "cpu_workers",
            "default": cpu_workers_val,
            "min": cpu_workers_val if cpu_workers_override is not None else 1,
            "max": cpu_workers_val if cpu_workers_override is not None else 64,
        },
    )
    default_offload_cfg = profile_cfg.get("offload_frac_q16", 65536)
    if offload_use_machine or str(default_offload_cfg).strip().lower() == "machine":
        offload_frac_val = 34497
        offload_frac_min = 0
        offload_frac_max = 65536
    elif offload_frac_int is not None:
        offload_frac_val = offload_frac_int
        offload_frac_min = offload_frac_int
        offload_frac_max = offload_frac_int
    else:
        offload_frac_val = int(default_offload_cfg)
        offload_frac_min = offload_frac_val
        offload_frac_max = offload_frac_val
    mb.add_calib(
        "OFFLOAD_FRAC_Q16",
        {
            "dtype": "u32",
            "role": "offload_frac_q16",
            "default": offload_frac_val,
            "min": offload_frac_min,
            "max": offload_frac_max,
        },
    )
    mb.add_calib(
        "KV_INIT",
        {
            "dtype": "u64",
            "role": "kv_resident_pages",
            "default": default_kv_pages,
            "min": 1,
            "max": kv_max_vram_pages,
        },
    )
    mb.add_calib(
        "KV_BACK",
        {
            "dtype": "u64",
            "role": "kv_backing_pages",
            "default": default_kv_pages,
            "min": 16,
            "max": max_pages,
        },
    )

    # ---- Arenas (5-tier hierarchy) ----
    mb.add_arena("vram", {"tier": "vram_static"})
    mb.add_arena("vram_vmm", {"tier": "vram_vmm", "chunk_mib": 2})
    mb.add_arena(
        "ram_pool",
        {"tier": "host_pinned", "numa": numa_policy, "pin_strategy": "pin_after_fill", "respect_ram_budget": False},
    )
    mb.add_arena(
        "cpu_ram",
        {"tier": "host_pinned", "numa": numa_policy, "pin_strategy": "none", "respect_ram_budget": False},
    )
    mb.add_arena("mailbox", {"tier": "host_mapped"})
    if has_ple:
        mb.add_arena("ssd_ro", {"tier": "nvme_direct", "io_engine": "auto", "align_bytes": 4096})
        if use_ram_ple:
            mb.add_arena(
                "ple_ram",
                {
                    "tier": "host_pinned",
                    "numa": numa_policy,
                    "pin_strategy": "none",
                    "respect_ram_budget": True,
                },
            )

    # ---- Vars ----
    tok_buckets = sorted({b for b in (1, 2, 4, 8, 32, 64, 128, 256, 512, max_tokens) if b <= max_tokens})
    seq_buckets = sorted({b for b in (1, 2, 4, max_seqs) if b <= max_seqs})
    mb.add_var(
        "tokens",
        {
            "role": "total_tokens",
            "graph_mode": "bucket",
            "buckets": tok_buckets,
            "max": max_tokens,
        },
    )
    mb.add_var(
        "seqs",
        {
            "role": "num_seqs",
            "graph_mode": "bucket",
            "buckets": seq_buckets,
            "max": max_seqs,
        },
    )
    mb.add_var(
        "max_ctx",
        {
            "role": "max_context",
            "graph_mode": "bucket",
            "buckets": sorted({b for b in (2048, max_context) if b <= max_context}),
            "max": max_context,
        },
    )

    # ---- States ----
    mb.add_state(
        "kv_cache",
        {
            "kind": "paged_tokens",
            "arena": "vram_vmm",
            "backing_arena": "ram_pool",
            "bytes_per_token": kv_bytes_per_token,
            "page_tokens": QSA_PAGE_TOKENS,
            "min_pages": kv_min_pages,
            "initial_pages": {"calib": "KV_INIT"},
            "max_pages": kv_max_vram_pages,
            "backing_pages": {"calib": "KV_BACK"},
        },
    )
    idx_vmm_page_bytes = idx_bytes_per_token * QSA_PAGE_TOKENS
    idx_min_pages = max_pages if (use_fp8_idx and (max_pages * idx_vmm_page_bytes) % (2 * 1024 * 1024) == 0) else 0
    mb.add_state(
        "qsa_idx_cache",
        {
            "kind": "paged_tokens",
            "arena": "vram_vmm",
            "backing_arena": "ram_pool",
            "bytes_per_token": idx_bytes_per_token,
            "page_tokens": QSA_PAGE_TOKENS,
            "min_pages": idx_min_pages,
            "initial_pages": max_pages if use_fp8_idx else {"calib": "KV_INIT"},
            "max_pages": max_pages if use_fp8_idx else kv_max_vram_pages,
            "backing_pages": 16 if use_fp8_idx else {"calib": "KV_BACK"},
        },
    )
    mb.add_state(
        "rec_state",
        {
            "kind": "per_seq",
            "arena": "vram_vmm",
            "bytes_per_seq": rec["REC_SLOT_STRIDE"],
            "initial_seqs": 1,
            "max_seqs": max_seqs,
        },
    )
    mb.add_state(
        "expert_cache",
        {
            "kind": "byte_pool",
            "arena": "vram_vmm",
            "min_bytes": min_cache_bytes,
            "max_bytes": max_cache_bytes,
            "shrink_tail_first": True,
        },
    )

    # ---- Serving Protocol Input / Output Buffers ----
    mb.add_buffer(
        "token_ids",
        {
            "arena": "vram",
            "dtype": "i64",
            "shape": ["tokens"],
            "kind": "input",
            "fill": "input_tokens",
            "domain": {"min": 0, "max": VOCAB - 1},
        },
    )
    mb.add_buffer(
        "position",
        {
            "arena": "vram",
            "dtype": "i32",
            "shape": ["tokens"],
            "kind": "input",
            "fill": "position",
            "domain": {"min": 0, "max": max_context - 1},
        },
    )
    mb.add_buffer(
        "slot",
        {
            "arena": "vram",
            "dtype": "i32",
            "shape": ["seqs"],
            "kind": "input",
            "fill": "slot",
            "domain": {"min": 0, "max": max_seqs},
        },
    )
    mb.add_buffer(
        "seq_len",
        {
            "arena": "vram",
            "dtype": "i32",
            "shape": ["seqs"],
            "kind": "input",
            "fill": "seq_len",
            "domain": {"min": 0, "max": max_context},
        },
    )
    mb.add_buffer(
        "token_to_seq",
        {
            "arena": "vram",
            "dtype": "i32",
            "shape": ["tokens"],
            "kind": "input",
            "fill": "token_to_seq",
            "domain": {"min": 0, "max": max(0, max_seqs - 1)},
        },
    )
    mb.add_buffer(
        "cu_seqlens",
        {
            "arena": "vram",
            "dtype": "i32",
            "shape": [max_seqs + 1],
            "kind": "input",
            "fill": "cu_seqlens",
            "domain": {"min": 0, "max": max_tokens},
        },
    )
    mb.add_buffer(
        "page_table",
        {
            "arena": "vram",
            "dtype": "u32",
            "shape": ["seqs", "MAX_PAGES"],
            "kind": "input",
            "fill": "page_table",
            "domain": {"min": 0, "max": max(0, max_pages - 1)},
        },
    )
    mb.add_buffer(
        "expert_cap",
        {
            "arena": "vram",
            "dtype": "u64",
            "shape": [1],
            "kind": "input",
            "fill": "state_capacity",
            "domain": {"capacity_of": "expert_cache"},
        },
    )
    mb.add_buffer(
        "kv_cap",
        {
            "arena": "vram",
            "dtype": "u64",
            "shape": [1],
            "kind": "input",
            "fill": "state_capacity",
            "domain": {"capacity_of": "kv_cache"},
        },
    )
    mb.add_buffer(
        "idx_cap",
        {
            "arena": "vram",
            "dtype": "u64",
            "shape": [1],
            "kind": "input",
            "fill": "state_capacity",
            "domain": {"capacity_of": "qsa_idx_cache"},
        },
    )
    mb.add_buffer(
        "offload_policy",
        {
            "arena": "vram",
            "dtype": "u32",
            "shape": [2],
            "kind": "input",
            "fill": "offload_policy",
        },
    )
    mb.add_buffer(
        "out_logits",
        {
            "arena": "vram",
            "dtype": "f32",
            "shape": ["seqs", "VOCAB"],
            "kind": "output",
            "fill": "logits",
        },
    )
    for sb_name, sb_dtype, sb_fill in (
        ("sampling_temperature", "f32", "temperature"),
        ("sampling_top_k", "i32", "top_k"),
        ("sampling_top_p", "f32", "top_p"),
        ("sampling_min_p", "f32", "min_p"),
        ("sampling_seed", "i64", "seed"),
    ):
        mb.add_buffer(
            sb_name,
            {
                "arena": "vram",
                "dtype": sb_dtype,
                "shape": ["seqs"],
                "kind": "input",
                "fill": sb_fill,
            },
        )
    mb.add_buffer(
        "output_tokens",
        {
            "arena": "mailbox",
            "dtype": "i64",
            "shape": ["seqs", "DFLASH_BLOCK"] if has_dflash else ["seqs"],
            "kind": "output",
            "fill": "output_tokens",
            "align": 64,
        },
    )
    if has_dflash:
        mb.add_buffer(
            "accepted_count",
            {
                "arena": "mailbox",
                "dtype": "i32",
                "shape": ["seqs"],
                "kind": "output",
                "fill": "accepted_count",
                "align": 64,
            },
        )

    # ---- Persistent Carry Buffers (`preserve_on_reset: true`) ----
    mb.add_buffer(
        "cache_slot_owner",
        {
            "arena": "vram",
            "dtype": "i32",
            "shape": ["MAX_CACHE_SLOTS"],
            "kind": "carry",
            "fill": "cache_slot_owner",
            "preserve_on_reset": True,
        },
    )
    mb.add_buffer(
        "expert_to_slot",
        {
            "arena": "vram",
            "dtype": "i32",
            "shape": ["NUM_LAYERS", "NUM_EXPERTS"],
            "kind": "carry",
            "preserve_on_reset": True,
        },
    )
    mb.add_buffer(
        "slot_last_used",
        {
            "arena": "vram",
            "dtype": "u64",
            "shape": ["MAX_CACHE_SLOTS"],
            "kind": "carry",
            "preserve_on_reset": True,
        },
    )
    mb.add_buffer(
        "lru_clock",
        {
            "arena": "vram",
            "dtype": "u64",
            "shape": [2],
            "kind": "carry",
            "preserve_on_reset": True,
        },
    )
    mb.add_buffer(
        "gemm_sync_cnt",
        {
            "arena": "vram",
            "dtype": "u32",
            "shape": [64],
            "kind": "carry",
            "preserve_on_reset": True,
            "align": 64,
        },
    )
    mb.add_buffer(
        "gdn_vsplit_sync",
        {
            "arena": "vram",
            "dtype": "u32",
            "shape": [320],
            "kind": "carry",
            "preserve_on_reset": True,
            "align": 64,
        },
    )
    mb.add_buffer(
        "sh_gate_scalar",
        {
            "arena": "vram",
            "dtype": "f32",
            "shape": [8],
            "kind": "workspace",
            "align": 64,
        },
    )
    mb.add_buffer(
        "qsa_radix_ws",
        {
            "arena": "vram",
            "dtype": "u32",
            "shape": [8, 12832],
            "kind": "carry",
            "preserve_on_reset": True,
            "align": 128,
        },
    )
    mb.add_buffer(
        "sample_done_cnt",
        {
            "arena": "vram",
            "dtype": "u32",
            "shape": [max_seqs],
            "kind": "carry",
            "preserve_on_reset": True,
            "align": 64,
        },
    )
    mb.add_buffer(
        "sample_ws_max",
        {"arena": "vram", "dtype": "f32", "shape": [max_seqs, 32], "kind": "workspace", "align": 64},
    )
    mb.add_buffer(
        "sample_ws_id",
        {"arena": "vram", "dtype": "i32", "shape": [max_seqs, 32], "kind": "workspace", "align": 64},
    )
    if has_dflash:
        mb.add_buffer(
            "spec_verify_done_cnt",
            {
                "arena": "vram",
                "dtype": "u32",
                "shape": ["DFLASH_BLOCK"],
                "kind": "carry",
                "preserve_on_reset": True,
                "align": 64,
            },
        )
        mb.add_buffer(
            "d_active_k",
            {
                "arena": "vram",
                "dtype": "i32",
                "shape": [1],
                "kind": "carry",
                "preserve_on_reset": True,
                "align": 64,
            },
        )
    if has_fp8_weights:
        mb.add_buffer(
            "const_one_f32",
            {
                "arena": "vram",
                "dtype": "f32",
                "shape": [1],
                "kind": "carry",
                "preserve_on_reset": True,
                "align": 64,
            },
        )
        mb.add_buffer(
            "act_fp8",
            {
                "arena": "vram",
                "dtype": "fp8e4m3",
                "shape": ["MAX_TOKENS", "DFLASH_TAP_WIDTH" if has_dflash else "GDN_V_DIM"],
                "kind": "workspace",
                "align": 64,
            },
        )
        mb.add_buffer(
            "act_scale",
            {
                "arena": "vram",
                "dtype": "f32",
                "shape": ["MAX_TOKENS"],
                "kind": "workspace",
                "align": 64,
            },
        )
    if has_q8_weights and (fp8_shared or fp8_gdn or fp8_qsa or use_q8_hc):
        mb.add_buffer(
            "act_q8",
            {
                "arena": "vram",
                "dtype": "i8",
                "shape": ["MAX_TOKENS", "HC_HIDDEN" if use_q8_hc else "GDN_V_DIM"],
                "kind": "workspace",
                "align": 64,
            },
        )
        mb.add_buffer(
            "act_q8_scale",
            {
                "arena": "vram",
                "dtype": "f32",
                "shape": ["MAX_TOKENS", 64 if use_q8_hc else 32],
                "kind": "workspace",
                "align": 64,
            },
        )

    # ---- VRAM Scratch Buffers ----
    for bname, dtype, shape in (
        ("h_streams", "bf16", ["MAX_TOKENS", "HC_HIDDEN"]),
        ("h_normed", "bf16", ["MAX_TOKENS", "HC_HIDDEN"]),
        ("hc_low", "bf16", ["MAX_TOKENS", "HC_LOWRANK"]),
        ("hc_splitk_part", "f32", [17, 2048]),
        ("x_mixed", "bf16", ["MAX_TOKENS", "HIDDEN"]),
        ("inj_w", "f32", ["MAX_TOKENS", "HC_COUNT"]),
        ("final_x", "bf16", [1, "HIDDEN"]),
        ("gdn_in_all", "bf16", ["MAX_TOKENS", "GDN_IN_ALL"]),
        ("gdn_qkv_conv", "bf16", ["MAX_TOKENS", "GDN_CONV_DIM"]),
        ("gdn_out", "bf16", ["MAX_TOKENS", "GDN_V_DIM"]),
        ("qsa_topk_groups", "i32", ["MAX_TOKENS", 512]),
        ("qsa_topk_counts", "i32", ["MAX_TOKENS"]),
        ("router_logits", "f32", ["MAX_TOKENS", "NUM_EXPERTS"]),
        ("top_ids", "i32", ["MAX_TOKENS", "TOP_K"]),
        ("top_weights", "f32", ["MAX_TOKENS", "TOP_K"]),
        ("gpu_plan", "u8", ["GPU_PLAN_BYTES"]),
        ("gpu_slot_out", "f32", ["MAX_ASSIGN", "HIDDEN"]),
        ("sh_gate_up", "bf16", ["MAX_TOKENS", "MOE_SH_GATE_UP"]),
        ("sh_inter", "bf16", ["MAX_TOKENS", "MOE_INTER"]),
        ("sh_out", "bf16", ["MAX_TOKENS", "HIDDEN"]),
    ):
        mb.add_buffer(bname, {"arena": "vram", "dtype": dtype, "shape": shape, "kind": "workspace", "align": 64})

    if has_ple:
        for bname, dtype, shape in (
            ("ple_emb", "bf16", ["MAX_TOKENS", "HIDDEN"]),
            ("ple_val", "bf16", ["MAX_TOKENS", "HIDDEN"]),
            ("ple_gv_norm", "bf16", ["MAX_TOKENS", "HC_HIDDEN"]),
        ):
            mb.add_buffer(bname, {"arena": "vram", "dtype": dtype, "shape": shape, "kind": "workspace", "align": 64})

    if has_dflash:
        for bname, dtype, shape in (
            ("df_taps", "bf16", ["MAX_TOKENS", "DFLASH_TAP_WIDTH"]),
            ("df_ctx_proj", "bf16", ["MAX_TOKENS", "HIDDEN"]),
            ("df_ctx_norm", "bf16", ["MAX_TOKENS", "HIDDEN"]),
            ("df_ctx_kv", "bf16", ["MAX_TOKENS", "DFLASH_CTX_KV_OUT"]),
            ("df_res", "bf16", ["DFLASH_BLOCK", "HIDDEN"]),
            ("df_h", "bf16", ["DFLASH_BLOCK", "HIDDEN"]),
            ("df_conv_delta", "bf16", ["DFLASH_BLOCK", "DFLASH_CONV_OUT"]),
            ("df_qkv", "bf16", ["DFLASH_BLOCK", "DFLASH_QKV_OUT"]),
            ("df_q_rot", "bf16", ["DFLASH_BLOCK", "HIDDEN"]),
            ("df_k_rot", "bf16", ["DFLASH_BLOCK", "DFLASH_KV_OUT"]),
            ("df_attn_out", "bf16", ["DFLASH_BLOCK", "HIDDEN"]),
            ("df_o_out", "bf16", ["DFLASH_BLOCK", "HIDDEN"]),
            ("df_mlp_inter", "bf16", ["DFLASH_BLOCK", "DFLASH_MLP_INTER"]),
            ("df_mlp_out", "bf16", ["DFLASH_BLOCK", "HIDDEN"]),
            ("df_pred_h", "bf16", ["DFLASH_PRED_ROWS", "HIDDEN"]),
            ("df_pred_logits", "f32", ["DFLASH_PRED_ROWS", draft_logits_cols]),
            ("df_hidden_r", "bf16", ["DFLASH_PRED_ROWS", "DFLASH_SEL_RANK"]),
            ("df_cand_ids", "i64", ["DFLASH_PRED_ROWS", "DFLASH_TOP_K"]),
            ("df_cand_vals", "f32", ["DFLASH_PRED_ROWS", "DFLASH_TOP_K"]),
            ("df_draft_cand_probs", "f32", ["DFLASH_PRED_ROWS", "DFLASH_TOP_K"]),
            ("df_draft_chosen_prob", "f32", ["DFLASH_PRED_ROWS"]),
            ("spec_tokens", "i64", ["DFLASH_BLOCK"]),
            ("spec_verify_logits", "f32", ["DFLASH_BLOCK", "VOCAB"]),
            ("spec_verify_pred", "i64", ["DFLASH_BLOCK"]),
            ("spec_verify_accept", "u32", ["DFLASH_BLOCK"]),
            ("spec_verify_ws_max", "f32", ["DFLASH_BLOCK", 544]),
            ("spec_verify_ws_id", "i32", ["DFLASH_BLOCK", 544]),
            ("spec_gdn_qkv", "bf16", ["NUM_GDN_LAYERS", "DFLASH_BLOCK", "GDN_CONV_DIM"]),
            ("spec_gdn_qkv_conv", "bf16", ["NUM_GDN_LAYERS", "DFLASH_BLOCK", "GDN_CONV_DIM"]),
            ("spec_gdn_a", "bf16", ["NUM_GDN_LAYERS", "DFLASH_BLOCK", "GDN_V_HEADS"]),
            ("spec_gdn_b", "bf16", ["NUM_GDN_LAYERS", "DFLASH_BLOCK", "GDN_V_HEADS"]),
            ("spec_qsa_idx_qk", "bf16", ["NUM_QSA_LAYERS", "DFLASH_BLOCK", "QSA_IDX_OUT"]),
        ):
            mb.add_buffer(bname, {"arena": "vram", "dtype": dtype, "shape": shape, "kind": "workspace", "align": 64})
        if not use_dflash_fp8:
            mb.add_buffer("df_mlp_gate_up", {"arena": "vram", "dtype": "bf16", "shape": ["DFLASH_BLOCK", "DFLASH_MLP_GATE_UP"], "kind": "workspace", "align": 64})

    # ---- Unpinned CPU-only MoE Scratch Buffers (`pin_strategy: "none"`, zero RSS when 100% VRAM-resident) ----
    mb.add_buffer(
        "cpu.inter",
        {"arena": "cpu_ram", "dtype": "f32", "shape": ["MAX_ASSIGN", "MOE_INTER"], "kind": "workspace", "align": 64},
    )
    mb.add_buffer(
        "cpu.slot_out",
        {"arena": "cpu_ram", "dtype": "f32", "shape": ["MAX_ASSIGN", "HIDDEN"], "kind": "workspace", "align": 64},
    )

    # ---- Host-Mapped Mailbox Doorbells & Bridges (64B isolated, reset_before_exec: 0) ----
    for db in ("mb.cpu_ready", "mb.cpu_done"):
        mb.add_buffer(
            db,
            {"arena": "mailbox", "dtype": "u64", "shape": [1], "kind": "workspace", "align": 64, "reset_before_exec": 0},
        )
    mb.add_buffer(
        "mb.cpu_plan",
        {"arena": "mailbox", "dtype": "u8", "shape": ["CPU_PLAN_BYTES"], "kind": "workspace", "align": 64},
    )
    mb.add_buffer(
        "mb.io_x",
        {"arena": "mailbox", "dtype": "bf16", "shape": ["MAX_TOKENS", "HIDDEN"], "kind": "workspace", "align": 64},
    )
    mb.add_buffer(
        "mb.io_y",
        {"arena": "mailbox", "dtype": "f32", "shape": ["MAX_TOKENS", "HIDDEN"], "kind": "workspace", "align": 64},
    )
    mb.add_buffer(
        "mb.dma_plan",
        {"arena": "mailbox", "dtype": "u64", "shape": [1 + NUM_EXPERTS * 3], "kind": "workspace", "align": 64},
    )
    if topology == "dma":
        for db in ("mb.dma_ready", "mb.dma_done"):
            mb.add_buffer(
                db,
                {
                    "arena": "mailbox",
                    "dtype": "u64",
                    "shape": [1],
                    "kind": "workspace",
                    "align": 64,
                    "reset_before_exec": 0,
                },
            )
    if has_ple:
        for db in ("mb.ple_ready", "mb.ple_done"):
            mb.add_buffer(
                db,
                {
                    "arena": "mailbox",
                    "dtype": "u64",
                    "shape": [1],
                    "kind": "workspace",
                    "align": 64,
                    "reset_before_exec": 0,
                },
            )
        mb.add_buffer(
            "mb.ple_req",
            {"arena": "mailbox", "dtype": "u64", "shape": [1 + max_tokens * 16], "kind": "workspace", "align": 64},
        )
        mb.add_buffer(
            "mb.ple_dst",
            {"arena": "mailbox", "dtype": "u8", "shape": ["MAX_TOKENS", "HIDDEN"], "kind": "workspace", "align": 4096},
        )

    # ---- Bound Checkpoint Weight Buffers ----
    derive_calls: list[dict[str, Any]] = []

    def add_w(name: str, arena: str, dtype: str, shape: list[Any], bind: Any, align: int = 64) -> None:
        bind_list = [bind] if isinstance(bind, str) else bind
        mb.add_buffer(
            name,
            {"arena": arena, "dtype": dtype, "shape": shape, "kind": "weight", "bind": bind_list, "align": align},
        )

    def add_fp8_derived_w(name: str, shape_nk: list[Any], bind: Any, align: int = 64, arena: str = "vram") -> None:
        bind_list = [bind] if isinstance(bind, str) else bind
        src_name = f"src.{name}"
        sc_name = f"{name}.scale"
        mb.add_buffer(
            src_name,
            {"arena": "ram_pool", "dtype": "bf16", "shape": shape_nk, "kind": "source", "bind": bind_list, "align": align},
        )
        mb.add_buffer(
            name,
            {"arena": arena, "dtype": "fp8e4m3", "shape": shape_nk, "kind": "weight", "align": align},
        )
        mb.add_buffer(
            sc_name,
            {"arena": arena, "dtype": "f32", "shape": [shape_nk[0]], "kind": "weight", "align": align},
        )
        n_arg = {"constant": shape_nk[0]} if isinstance(shape_nk[0], str) else {"u32": int(shape_nk[0])}
        k_arg = {"constant": shape_nk[1]} if isinstance(shape_nk[1], str) else {"u32": int(shape_nk[1])}
        derive_op = "derive_bf16_to_fp8_rowwise_host" if arena == "ram_pool" else "derive_bf16_to_fp8_rowwise"
        derive_calls.append(
            {
                "label": f"derive.{name}",
                "op": derive_op,
                "lane": 0,
                "args": [{"buf": src_name}, {"buf": name}, {"buf": sc_name}, n_arg, k_arg],
            }
        )

    def add_q8b128_derived_w(name: str, shape_nk: list[Any], bind: Any, align: int = 64) -> None:
        bind_list = [bind] if isinstance(bind, str) else bind
        src_name = f"src.{name}"
        sc_name = f"{name}.scale"
        k_val = int(consts[shape_nk[1]]) if isinstance(shape_nk[1], str) else int(shape_nk[1])
        if (k_val % 128) != 0:
            raise SystemExit(f"Q8_0 block-128 weight `{name}` requires K % 128 == 0 (got K={k_val}).")
        mb.add_buffer(
            src_name,
            {"arena": "ram_pool", "dtype": "bf16", "shape": shape_nk, "kind": "source", "bind": bind_list, "align": align},
        )
        mb.add_buffer(
            name,
            {"arena": "vram", "dtype": "i8", "shape": shape_nk, "kind": "weight", "align": align},
        )
        mb.add_buffer(
            sc_name,
            {"arena": "vram", "dtype": "bf16", "shape": [k_val // 128, shape_nk[0]], "kind": "weight", "align": align},
        )
        n_arg = {"constant": shape_nk[0]} if isinstance(shape_nk[0], str) else {"u32": int(shape_nk[0])}
        k_arg = {"constant": shape_nk[1]} if isinstance(shape_nk[1], str) else {"u32": int(shape_nk[1])}
        derive_calls.append(
            {
                "label": f"derive.{name}",
                "op": "derive_bf16_to_q8b128",
                "lane": 0,
                "args": [{"buf": src_name}, {"buf": name}, {"buf": sc_name}, n_arg, k_arg],
            }
        )

    def add_target_w8_w(name: str, shape_nk: list[Any], bind: Any) -> None:
        if use_target_q8:
            add_q8b128_derived_w(name, shape_nk, bind)
        else:
            add_fp8_derived_w(name, shape_nk, bind)

    add_w("w.embed", "ram_pool", "bf16", ["VOCAB", "HIDDEN"], "model.language_model.embed_tokens.weight")
    if fp8_lm_head:
        add_target_w8_w("w.lm_head", ["VOCAB", "HIDDEN"], "lm_head.weight")
    else:
        add_w("w.lm_head", "vram", "bf16", ["VOCAB", "HIDDEN"], "lm_head.weight")
    add_w("w.final_hc.hc_norm", "vram", "bf16", ["HC_HIDDEN"], "model.language_model.hyper_connection_mixer.hc_norm.weight")
    if use_q8_hc:
        add_q8b128_derived_w("w.final_hc.down", ["HC_LOWRANK", "HC_HIDDEN"], "model.language_model.hyper_connection_mixer.input_mix_weight_down.weight")
        add_q8b128_derived_w("w.final_hc.up", ["HC_HIDDEN", "HC_LOWRANK"], "model.language_model.hyper_connection_mixer.input_mix_weight_up.weight")
    else:
        add_w("w.final_hc.down", "vram", "bf16", ["HC_LOWRANK", "HC_HIDDEN"], "model.language_model.hyper_connection_mixer.input_mix_weight_down.weight")
        add_w("w.final_hc.up", "vram", "bf16", ["HC_HIDDEN", "HC_LOWRANK"], "model.language_model.hyper_connection_mixer.input_mix_weight_up.weight")

    if has_ple:
        ple_p = "model.language_model.layers.1.ple"
        ple_shards = [f"{ple_p}.ple_embedding.ngram_embedding.shard_{s}.weight" for s in range(PLE_SHARDS)]
        if use_ram_ple:
            mb.add_buffer(
                "w.ple.table",
                {
                    "arena": "ple_ram",
                    "overflow_arena": "ssd_ro",
                    "dtype": "fp8e4m3",
                    "shape": ["PLE_TOTAL_ROWS", "PLE_ROW_BYTES"],
                    "kind": "weight",
                    "bind": ple_shards,
                    "align": 4096,
                },
            )
        else:
            add_w("w.ple.table", "ssd_ro", "fp8e4m3", ["PLE_TOTAL_ROWS", "PLE_ROW_BYTES"], ple_shards, align=4096)
        add_w("w.ple.weight_scale", "vram", "f32", [1], f"{ple_p}.ple_embedding.ngram_embedding.weight_scale")
        add_w("w.ple.multipliers", "vram", "i64", [3], f"{ple_p}.ple_embedding.layer_multipliers")
        add_w("w.ple.offsets", "vram", "i64", [16], f"{ple_p}.ple_embedding.ngram_heads_offsets")
        add_w("w.ple.vocabs", "vram", "i64", [16], f"{ple_p}.ple_embedding.ngram_heads_vocab_sizes")
        if use_q8_hc:
            add_q8b128_derived_w("w.ple.key_proj", ["HC_HIDDEN", "HIDDEN"], f"{ple_p}.key_proj.weight")
            add_q8b128_derived_w("w.ple.value_proj", ["HIDDEN", "HIDDEN"], f"{ple_p}.value_proj.weight")
        else:
            add_w("w.ple.key_proj", "vram", "bf16", ["HC_HIDDEN", "HIDDEN"], f"{ple_p}.key_proj.weight")
            add_w("w.ple.value_proj", "vram", "bf16", ["HIDDEN", "HIDDEN"], f"{ple_p}.value_proj.weight")
        add_w("w.ple.norm_key", "vram", "bf16", ["HC_HIDDEN"], f"{ple_p}.norm_key.weight")
        add_w("w.ple.norm_query", "vram", "bf16", ["HC_HIDDEN"], f"{ple_p}.norm_query.weight")
        add_w("w.ple.norm_conv", "vram", "bf16", ["HC_HIDDEN"], f"{ple_p}.norm_conv.weight")
        add_w("w.ple.conv1d", "vram", "bf16", ["HC_HIDDEN", 4], f"{ple_p}.conv1d.weight")

    # Single-copy NVFP4 routed experts across all active layers in `ram_pool` (strictly typed U8 weights + FP8 scales) + scale2 in VRAM & RAM.
    expert_w_bind: list[str] = []
    expert_s_bind: list[str] = []
    scale2_bind: list[str] = []
    for l in range(num_layers):
        lp = f"model.language_model.layers.{l}"
        for e in range(NUM_EXPERTS):
            ep = f"{lp}.mlp.experts.{e}"
            expert_w_bind.extend(
                [
                    f"{ep}.gate_proj.weight",
                    f"{ep}.up_proj.weight",
                    f"{ep}.down_proj.weight",
                ]
            )
            expert_s_bind.extend(
                [
                    f"{ep}.gate_proj.weight_scale",
                    f"{ep}.up_proj.weight_scale",
                    f"{ep}.down_proj.weight_scale",
                ]
            )
            scale2_bind.extend(
                [
                    f"{ep}.gate_proj.weight_scale_2",
                    f"{ep}.up_proj.weight_scale_2",
                    f"{ep}.down_proj.weight_scale_2",
                ]
            )

        for hc_tag, hc_sub in (("attn_hc", "attn_hyper_connection"), ("mlp_hc", "mlp_hyper_connection")):
            add_w(f"w.l{l}.{hc_tag}.hc_norm", "vram", "bf16", ["HC_HIDDEN"], f"{lp}.{hc_sub}.hc_norm.weight")
            if use_q8_hc:
                add_q8b128_derived_w(f"w.l{l}.{hc_tag}.down", ["HC_LOWRANK", "HC_HIDDEN"], f"{lp}.{hc_sub}.input_mix_weight_down.weight")
                add_q8b128_derived_w(f"w.l{l}.{hc_tag}.up", ["HC_HIDDEN", "HC_LOWRANK"], f"{lp}.{hc_sub}.input_mix_weight_up.weight")
            else:
                add_w(f"w.l{l}.{hc_tag}.down", "vram", "bf16", ["HC_LOWRANK", "HC_HIDDEN"], f"{lp}.{hc_sub}.input_mix_weight_down.weight")
                add_w(f"w.l{l}.{hc_tag}.up", "vram", "bf16", ["HC_HIDDEN", "HC_LOWRANK"], f"{lp}.{hc_sub}.input_mix_weight_up.weight")
            add_w(f"w.l{l}.{hc_tag}.inject", "vram", "bf16", ["HC_COUNT", "HC_HIDDEN"], f"{lp}.{hc_sub}.block_inject_weight.weight")

        if l % 4 != 3:
            gp = f"{lp}.linear_attn"
            gdn_in_bind = [
                f"{gp}.in_proj_qkv.weight",
                f"{gp}.in_proj_z.weight",
                f"{gp}.in_proj_a.weight",
                f"{gp}.in_proj_b.weight",
            ]
            if fp8_gdn:
                add_target_w8_w(f"w.l{l}.gdn.in_all", ["GDN_IN_ALL", "HIDDEN"], gdn_in_bind)
            else:
                add_w(f"w.l{l}.gdn.in_all", "vram", "bf16", ["GDN_IN_ALL", "HIDDEN"], gdn_in_bind)
            add_w(f"w.l{l}.gdn.conv1d", "vram", "bf16", ["GDN_CONV_DIM", 4], f"{gp}.conv1d.weight")
            add_w(f"w.l{l}.gdn.a_log", "vram", "bf16", ["GDN_V_HEADS"], f"{gp}.A_log")
            add_w(f"w.l{l}.gdn.dt_bias", "vram", "bf16", ["GDN_V_HEADS"], f"{gp}.dt_bias")
            add_w(f"w.l{l}.gdn.norm", "vram", "bf16", [GDN_HEAD_DIM], f"{gp}.norm.weight")
            if fp8_gdn:
                add_target_w8_w(f"w.l{l}.gdn.out_proj", ["HIDDEN", "GDN_V_DIM"], f"{gp}.out_proj.weight")
            else:
                add_w(f"w.l{l}.gdn.out_proj", "vram", "bf16", ["HIDDEN", "GDN_V_DIM"], f"{gp}.out_proj.weight")
        else:
            qp = f"{lp}.self_attn"
            qsa_in_bind = [
                f"{qp}.q_proj.weight",
                f"{qp}.k_proj.weight",
                f"{qp}.v_proj.weight",
                f"{qp}.indexer.index_qk_proj.weight",
            ]
            if fp8_qsa:
                add_target_w8_w(f"w.l{l}.qsa.qkv_idx", ["QSA_QKV_IDX", "HIDDEN"], qsa_in_bind)
                add_target_w8_w(f"w.l{l}.qsa.o_proj", ["HIDDEN", "QSA_O_IN"], f"{qp}.o_proj.weight")
            else:
                add_w(f"w.l{l}.qsa.qkv_idx", "vram", "bf16", ["QSA_QKV_IDX", "HIDDEN"], qsa_in_bind)
                add_w(f"w.l{l}.qsa.o_proj", "vram", "bf16", ["HIDDEN", "QSA_O_IN"], f"{qp}.o_proj.weight")
            add_w(f"w.l{l}.qsa.q_norm", "vram", "bf16", [QSA_HEAD_DIM], f"{qp}.q_norm.weight")
            add_w(f"w.l{l}.qsa.k_norm", "vram", "bf16", [QSA_HEAD_DIM], f"{qp}.k_norm.weight")
            add_w(f"w.l{l}.qsa.idx_q_norm", "vram", "bf16", [128], f"{qp}.indexer.q_layernorm.weight")
            add_w(f"w.l{l}.qsa.idx_k_norm", "vram", "bf16", [128], f"{qp}.indexer.k_layernorm.weight")

        mp = f"{lp}.mlp"
        add_w(f"w.l{l}.moe.router", "vram", "bf16", ["NUM_EXPERTS", "HIDDEN"], f"{mp}.gate.weight")
        sh_gu_bind = [
            f"{mp}.shared_expert.gate_proj.weight",
            f"{mp}.shared_expert.up_proj.weight",
        ]
        if fp8_shared:
            add_target_w8_w(f"w.l{l}.moe.sh_gate_up", ["MOE_SH_GATE_UP", "HIDDEN"], sh_gu_bind)
            add_target_w8_w(f"w.l{l}.moe.sh_down", ["HIDDEN", "MOE_INTER"], f"{mp}.shared_expert.down_proj.weight")
        else:
            add_w(f"w.l{l}.moe.sh_gate_up", "vram", "bf16", ["MOE_SH_GATE_UP", "HIDDEN"], sh_gu_bind)
            add_w(f"w.l{l}.moe.sh_down", "vram", "bf16", ["HIDDEN", "MOE_INTER"], f"{mp}.shared_expert.down_proj.weight")
        add_w(f"w.l{l}.moe.sh_gate_w", "vram", "bf16", [1, "HIDDEN"], f"{mp}.shared_expert_gate.weight")

    add_w("ram.moe_weights", "ram_pool", "u8", ["NUM_LAYERS", "NUM_EXPERTS", "EXPERT_W_BYTES"], expert_w_bind, align=64)
    add_w("ram.moe_scales", "ram_pool", "fp8e4m3", ["NUM_LAYERS", "NUM_EXPERTS", "EXPERT_S_BYTES"], expert_s_bind, align=64)
    add_w("w.moe_scale2", "vram", "f32", ["NUM_LAYERS", "NUM_EXPERTS", 3], scale2_bind, align=64)
    add_w("ram.moe_scale2", "cpu_ram", "f32", ["NUM_LAYERS", "NUM_EXPERTS", 3], scale2_bind, align=64)

    if has_dflash:
        gdn_a_log_bind = [f"model.language_model.layers.{l}.linear_attn.A_log" for l in range(num_layers) if l % 4 != 3]
        gdn_dt_bind = [f"model.language_model.layers.{l}.linear_attn.dt_bias" for l in range(num_layers) if l % 4 != 3]
        qsa_knorm_bind = [
            f"model.language_model.layers.{l}.self_attn.indexer.k_layernorm.weight"
            for l in range(num_layers)
            if l % 4 == 3
        ]
        add_w("w.gdn_a_log_all", "vram", "bf16", ["NUM_GDN_LAYERS", "GDN_V_HEADS"], gdn_a_log_bind)
        add_w("w.gdn_dt_bias_all", "vram", "bf16", ["NUM_GDN_LAYERS", "GDN_V_HEADS"], gdn_dt_bind)
        add_w("w.qsa_idx_knorm_all", "vram", "bf16", ["NUM_QSA_LAYERS", 128], qsa_knorm_bind)

        def add_df_w(name: str, shape_nk: list[Any], bind: Any, arena: str = "vram") -> None:
            if use_dflash_fp8:
                add_fp8_derived_w(name, shape_nk, bind, arena=arena)
            else:
                add_w(name, arena, "bf16", shape_nk, bind)

        add_df_w("w.df.fc", ["HIDDEN", "DFLASH_TAP_WIDTH"], "draft::fc.weight")
        add_w("w.df.hidden_norm", "vram", "bf16", ["HIDDEN"], "draft::hidden_norm.weight")
        add_w("w.df.norm", "vram", "bf16", ["HIDDEN"], "draft::norm.weight")
        add_df_w("w.df.sel_hproj", ["DFLASH_SEL_RANK", "HIDDEN"], "draft::candidate_selector.hidden_projection.weight")
        add_df_w("w.df.sel_pred", ["VOCAB", "DFLASH_SEL_RANK"], "draft::candidate_selector.predecessor_codebook")
        add_df_w("w.df.sel_succ", ["VOCAB", "DFLASH_SEL_RANK"], "draft::candidate_selector.successor_codebook")
        for dl in range(DFLASH_NUM_LAYERS):
            dp = f"draft::layers.{dl}"
            add_w(f"w.df.l{dl}.in_norm", "vram", "bf16", ["HIDDEN"], f"{dp}.input_layernorm.weight")
            add_w(f"w.df.l{dl}.post_norm", "vram", "bf16", ["HIDDEN"], f"{dp}.post_attention_layernorm.weight")
            add_w(f"w.df.l{dl}.attn_conv_base", "vram", "bf16", [2, 2, "HIDDEN"], f"{dp}.attention_conv.base_kernel")
            add_df_w(f"w.df.l{dl}.attn_conv_proj", ["DFLASH_CONV_OUT", "HIDDEN"], f"{dp}.attention_conv.kernel_projection.weight")
            add_df_w(
                f"w.df.l{dl}.qkv",
                ["DFLASH_QKV_OUT", "HIDDEN"],
                [
                    f"{dp}.self_attn.q_proj.weight",
                    f"{dp}.self_attn.k_proj.weight",
                    f"{dp}.self_attn.v_proj.weight",
                ],
            )
            add_df_w(f"w.df.l{dl}.o_proj", ["HIDDEN", "HIDDEN"], f"{dp}.self_attn.o_proj.weight")
            add_w(f"w.df.l{dl}.q_norm", "vram", "bf16", [DFLASH_HEAD_DIM], f"{dp}.self_attn.q_norm.weight")
            add_w(f"w.df.l{dl}.k_norm", "vram", "bf16", [DFLASH_HEAD_DIM], f"{dp}.self_attn.k_norm.weight")
            add_w(f"w.df.l{dl}.mlp_conv_base", "vram", "bf16", [2, 2, "HIDDEN"], f"{dp}.mlp_conv.base_kernel")
            add_df_w(f"w.df.l{dl}.mlp_conv_proj", ["DFLASH_CONV_OUT", "HIDDEN"], f"{dp}.mlp_conv.kernel_projection.weight")
            add_df_w(
                f"w.df.l{dl}.mlp_gate_up",
                ["DFLASH_MLP_GATE_UP", "HIDDEN"],
                [
                    f"{dp}.mlp.gate_proj.weight",
                    f"{dp}.mlp.up_proj.weight",
                ],
            )
            add_df_w(f"w.df.l{dl}.mlp_down", ["HIDDEN", "DFLASH_MLP_INTER"], f"{dp}.mlp.down_proj.weight")

    # ---- Modules ----
    idx_mods = build_index["modules"]
    req_mods = ["qwen4_core", "qwen4_gdn", "qwen4_qsa", "qwen4_moe", "qwen4_moe_cpu"]
    if has_dflash:
        req_mods.append("qwen4_dflash2")
    for mod_name in req_mods:
        if mod_name not in idx_mods:
            raise SystemExit(f"Build index missing module `{mod_name}`; run `scripts/build.py` first.")
        m = idx_mods[mod_name]
        mb.add_module(
            mod_name,
            {
                "target": m["target"],
                "source": m["artifact_filename"],
                "sha256": m["sha256"],
            },
        )

    # ---- Operators ----
    # 1. Built-in cuBLASLt BF16 GEMMs + memop wait
    # Prefill clamps GEMM M >= 8 (`add(clamp(tokens, 8, MAX_TOKENS), 8)`) so chunk boundaries
    # stay on the same sm_89 Tensor Core HMMA kernel family with 0 overhead for tokens >= 8.
    prefill_m_expr = {"add": [{"clamp": ["tokens", 8, "MAX_TOKENS"]}, 8]}
    need_bf16_gemm = (not use_q8_hc) or (not fp8_shared) or (not fp8_gdn) or (not fp8_qsa) or (has_dflash and not use_dflash_fp8)
    if need_bf16_gemm:
        mb.add_op(
            "gemm_bf16_tn",
            {
                "params": ["in buffer<bf16>@vram", "in buffer<bf16>@vram", "out buffer<bf16>@vram", "u32", "u32", "u32"],
                "impl": {"launches": [{"entry": "extern:cublaslt_bf16_tn"}]},
            },
        )
    if not fp8_lm_head:
        mb.add_op(
            "gemm_bf16_tn_f32",
            {
                "params": ["in buffer<bf16>@vram", "in buffer<bf16>@vram", "out buffer<f32>@vram", "u32", "u32", "u32"],
                "impl": {"launches": [{"entry": "extern:cublaslt_bf16_tn_f32"}]},
            },
        )
    if need_bf16_gemm:
        mb.add_op(
            "gemm_bf16_tn_prefill",
            {
                "params": ["in buffer<bf16>@vram", "in buffer<bf16>@vram", "out buffer<bf16>@vram", "u32", "u32", "u32"],
                "impl": {
                    "launches": [
                        {
                            "module": "qwen4_core",
                            "entry": "gemm_bf16_tn_prefill_mma",
                            "grid": [256, 1, 1],
                            "block": [256, 1, 1],
                        }
                    ]
                },
            },
        )
    mb.add_op(
        "moe_router_gemm_prefill_f32",
        {
            "params": ["in buffer<bf16>@vram", "in buffer<bf16>@vram", "out buffer<f32>@vram", "u32"],
            "impl": {
                "launches": [
                    {
                        "module": "qwen4_moe",
                        "entry": "moe_router_gemm_prefill_f32",
                        "grid": [{"ceil_div": ["tokens", 16]}, 4, 1],
                        "block": [256, 1, 1],
                    }
                ]
            },
        },
    )
    mb.add_op(
        "wait_u64_ge_1",
        {
            "params": ["in buffer<u64>@mailbox"],
            "impl": {"launches": [{"entry": "memop:wait_u64_ge", "args": [{"param": 0}, {"u64": 1}]}]},
        },
    )

    # 2. Init ops
    mb.add_op(
        "moe_init_cache_tables",
        {
            "params": [
                "out buffer<i32>@vram",
                "out buffer<i32>@vram",
                "out buffer<u64>@vram",
                "out buffer<u64>@vram",
                "u32",
                "u32",
            ],
            "impl": {
                "launches": [
                    {
                        "module": "qwen4_moe",
                        "entry": "moe_init_cache_tables",
                        "grid": [{"ceil_div": [{"mul": ["NUM_LAYERS", "NUM_EXPERTS"]}, 256]}, 1, 1],
                        "block": [256, 1, 1],
                    }
                ]
            },
        },
    )
    if topology != "dma":
        mb.add_op(
            "moe_prewarm_cache_uva",
            {
                "params": [
                    "in buffer<u8>@ram_pool",
                    "in buffer<fp8e4m3>@ram_pool",
                    "inout state@vram_vmm",
                    "in buffer<u64>@vram",
                    "inout buffer<i32>@vram",
                    "inout buffer<i32>@vram",
                    "inout buffer<u64>@vram",
                    "inout buffer<u64>@vram",
                    "u32",
                    "u32",
                ],
                "impl": {
                    "launches": [
                        {
                            "module": "qwen4_moe",
                            "entry": "moe_prewarm_cache_uva",
                            "grid": [128, 1, 1],
                            "block": [256, 1, 1],
                        }
                    ]
                },
            },
        )
    mb.add_op(
        "init_zero_u32",
        {
            "params": ["out buffer<u32>@vram", "u32"],
            "impl": {
                "launches": [
                    {
                        "module": "qwen4_core",
                        "entry": "init_zero_u32",
                        "grid": [64, 1, 1],
                        "block": [256, 1, 1],
                    }
                ]
            },
        },
    )
    if has_dflash:
        mb.add_op(
            "init_i32_scalar",
            {
                "params": ["out buffer<i32>@vram", "i32"],
                "impl": {
                    "launches": [
                        {
                            "module": "qwen4_core",
                            "entry": "init_i32_scalar",
                            "grid": [1, 1, 1],
                            "block": [1, 1, 1],
                        }
                    ]
                },
            },
        )
    mb.add_op(
        "gpu_sample_logits_split32",
        {
            "params": [
                "in buffer<f32>@vram",
                "in buffer<f32>@vram",
                "in buffer<i32>@vram",
                "in buffer<f32>@vram",
                "in buffer<f32>@vram",
                "in buffer<i64>@vram",
                "in buffer<i32>@vram",
                "out buffer<i64>@mailbox",
                "inout buffer<f32>@vram",
                "inout buffer<i32>@vram",
                "inout buffer<u32>@vram",
                "u32",
                "u32",
            ],
            "impl": {
                "launches": [
                    {
                        "module": "qwen4_core",
                        "entry": "gpu_sample_logits_split32",
                        "params": ["bytes<104>"],
                        "grid": ["seqs", 32, 1],
                        "block": [256, 1, 1],
                        "args": [
                            {
                                "pack": {
                                    "size": 104,
                                    "fields": [
                                        {"at": 0, "param": 0},
                                        {"at": 8, "param": 1},
                                        {"at": 16, "param": 2},
                                        {"at": 24, "param": 3},
                                        {"at": 32, "param": 4},
                                        {"at": 40, "param": 5},
                                        {"at": 48, "param": 6},
                                        {"at": 56, "param": 7},
                                        {"at": 64, "param": 8},
                                        {"at": 72, "param": 9},
                                        {"at": 80, "param": 10},
                                        {"at": 88, "param": 11},
                                        {"at": 92, "param": 12},
                                        {"at": 96, "constant": "VOCAB"},
                                        {"at": 100, "u32": 0},
                                    ],
                                }
                            }
                        ],
                    }
                ]
            },
        },
    )
    if has_fp8_weights:
        prefill_fp8_m_expr = {"add": [{"clamp": ["tokens", 16, "MAX_TOKENS"]}, 16]}
        mb.add_op(
            "init_one_f32",
            {
                "params": ["out buffer<f32>@vram"],
                "impl": {
                    "launches": [
                        {
                            "module": "qwen4_core",
                            "entry": "init_one_f32",
                            "grid": [1, 1, 1],
                            "block": [1, 1, 1],
                        }
                    ]
                },
            },
        )
        mb.add_op(
            "derive_bf16_to_fp8_rowwise",
            {
                "params": [
                    "in buffer<bf16>@ram_pool",
                    "out buffer<fp8e4m3>@vram",
                    "out buffer<f32>@vram",
                    "u32",
                    "u32",
                ],
                "impl": {
                    "launches": [
                        {
                            "module": "qwen4_core",
                            "entry": "derive_bf16_to_fp8_rowwise",
                            "grid": [1024, 1, 1],
                            "block": [256, 1, 1],
                        }
                    ]
                },
            },
        )
        if any(c["op"] == "derive_bf16_to_fp8_rowwise_host" for c in derive_calls):
            mb.add_op(
                "derive_bf16_to_fp8_rowwise_host",
                {
                    "params": [
                        "in buffer<bf16>@ram_pool",
                        "out buffer<fp8e4m3>@ram_pool",
                        "out buffer<f32>@ram_pool",
                        "u32",
                        "u32",
                    ],
                    "impl": {
                        "launches": [
                            {
                                "module": "qwen4_core",
                                "entry": "derive_bf16_to_fp8_rowwise",
                                "grid": [1024, 1, 1],
                                "block": [256, 1, 1],
                            }
                        ]
                    },
                },
            )

        def add_fp8_m8_op(n_const: str, f32_out: bool = False) -> None:
            op_name = f"gemm_fp8_m8_{n_const}_f32" if f32_out else f"gemm_fp8_m8_{n_const}"
            entry = "gemm_bf16_fp8_m8_tn_f32" if f32_out else "gemm_bf16_fp8_m8_tn"
            out_ty = "out buffer<f32>@vram" if f32_out else "out buffer<bf16>@vram"
            mb.add_op(
                op_name,
                {
                    "params": [
                        "in buffer<bf16>@vram",
                        "in buffer<fp8e4m3>@vram",
                        "in buffer<f32>@vram",
                        out_ty,
                        "u32",
                        "u32",
                        "u32",
                    ],
                    "impl": {
                        "launches": [
                            {
                                "module": "qwen4_core",
                                "entry": entry,
                                "grid": [{"ceil_div": [n_const, 16]}, 1, 1],
                                "block": [256, 1, 1],
                            }
                        ]
                    },
                },
            )

        def add_fp8_prefill_op(n_const: str) -> None:
            mb.add_op(
                f"gemm_fp8_pf_{n_const}",
                {
                    "params": [
                        "in buffer<bf16>@vram",
                        "in buffer<fp8e4m3>@vram",
                        "in buffer<f32>@vram",
                        "out buffer<bf16>@vram",
                        "inout buffer<fp8e4m3>@vram",
                        "inout buffer<f32>@vram",
                        "in buffer<f32>@vram",
                        "u32",
                        "u32",
                        "u32",
                    ],
                    "impl": {
                        "launches": [
                            {
                                "module": "qwen4_core",
                                "entry": "quant_bf16_to_fp8_rowwise",
                                "params": [
                                    "in buffer<bf16>@vram",
                                    "out buffer<fp8e4m3>@vram",
                                    "out buffer<f32>@vram",
                                    "u32",
                                    "u32",
                                ],
                                "grid": [prefill_fp8_m_expr, 1, 1],
                                "block": [256, 1, 1],
                                "args": [{"param": 0}, {"param": 4}, {"param": 5}, {"param": 7}, {"param": 9}],
                            },
                            {
                                "entry": "extern:cublaslt_fp8_tn",
                                "args": [
                                    {"param": 4},
                                    {"param": 1},
                                    {"param": 3},
                                    {"param": 6},
                                    {"param": 6},
                                    {"expr": prefill_fp8_m_expr},
                                    {"param": 8},
                                    {"param": 9},
                                ],
                            },
                            {
                                "module": "qwen4_core",
                                "entry": "bf16_mul_row_col_scale",
                                "params": [
                                    "inout buffer<bf16>@vram",
                                    "in buffer<f32>@vram",
                                    "in buffer<f32>@vram",
                                    "u32",
                                    "u32",
                                ],
                                "grid": [{"ceil_div": [{"mul": ["tokens", n_const]}, 2048]}, 1, 1],
                                "block": [256, 1, 1],
                                "args": [{"param": 3}, {"param": 5}, {"param": 2}, {"param": 7}, {"param": 8}],
                            },
                        ]
                    },
                },
            )

        fp8_m8_consts: list[str] = []
        fp8_m8_f32_consts: list[str] = []
        fp8_pf_consts: list[str] = []
        if use_dflash_fp8:
            fp8_m8_consts.extend(
                [
                    "HIDDEN",
                    "DFLASH_CTX_KV_OUT",
                    "DFLASH_CONV_OUT",
                    "DFLASH_QKV_OUT",
                    "DFLASH_SEL_RANK",
                ]
            )
            fp8_pf_consts.extend(["HIDDEN", "DFLASH_CTX_KV_OUT"])
            mb.add_op(
                "gemm_fp8_m8_df_gate_up_silu",
                {
                    "params": [
                        "in buffer<bf16>@vram",
                        "in buffer<fp8e4m3>@vram",
                        "in buffer<f32>@vram",
                        "out buffer<bf16>@vram",
                        "u32",
                        "u32",
                        "u32",
                    ],
                    "impl": {
                        "launches": [
                            {
                                "module": "qwen4_core",
                                "entry": "gemm_bf16_fp8_m8_silu_mul",
                                "grid": [{"ceil_div": ["DFLASH_MLP_INTER", 8]}, 1, 1],
                                "block": [256, 1, 1],
                            }
                        ]
                    },
                },
            )
        if use_target_fp8 and fp8_shared:
            fp8_m8_consts.extend(["MOE_SH_GATE_UP", "HIDDEN"])
            fp8_pf_consts.extend(["MOE_SH_GATE_UP", "HIDDEN"])
        if use_target_fp8 and fp8_gdn:
            fp8_m8_consts.append("GDN_IN_ALL")
            fp8_pf_consts.extend(["GDN_IN_ALL", "HIDDEN"])
        if use_target_fp8 and fp8_qsa:
            fp8_m8_consts.append("QSA_QKV_IDX")
            fp8_pf_consts.extend(["QSA_QKV_IDX", "HIDDEN"])
        if use_target_fp8 and fp8_lm_head:
            fp8_m8_f32_consts.append("VOCAB")

        for nc in dict.fromkeys(fp8_m8_consts):
            add_fp8_m8_op(nc, f32_out=False)
        for nc in dict.fromkeys(fp8_m8_f32_consts):
            add_fp8_m8_op(nc, f32_out=True)
        for nc in dict.fromkeys(fp8_pf_consts):
            add_fp8_prefill_op(nc)
        if use_target_fp8 and (fp8_gdn or fp8_qsa):
            mb.add_op(
                "out_proj_hc_combine_fp8",
                {
                    "params": [
                        "in buffer<bf16>@vram",
                        "in buffer<fp8e4m3>@vram",
                        "in buffer<f32>@vram",
                        "inout buffer<bf16>@vram",
                        "in buffer<f32>@vram",
                        "u32",
                    ],
                    "impl": {
                        "launches": [
                            {
                                "module": "qwen4_core",
                                "entry": "out_proj_hc_combine_fp8",
                                "grid": [256, 1, 1],
                                "block": [256, 1, 1],
                            }
                        ]
                    },
                },
            )

    if has_q8_weights:
        mb.add_op(
            "derive_bf16_to_q8b128",
            {
                "params": [
                    "in buffer<bf16>@ram_pool",
                    "out buffer<i8>@vram",
                    "out buffer<bf16>@vram",
                    "u32",
                    "u32",
                ],
                "impl": {
                    "launches": [
                        {
                            "module": "qwen4_core",
                            "entry": "derive_bf16_to_q8b128",
                            "grid": [1024, 1, 1],
                            "block": [256, 1, 1],
                        }
                    ]
                },
            },
        )

        def add_q8_m8_op(n_const: str, f32_out: bool = False) -> None:
            op_name = f"gemm_q8_m8_{n_const}_f32" if f32_out else f"gemm_q8_m8_{n_const}"
            entry = "gemm_bf16_q8b128_m8_tn_f32" if f32_out else "gemm_bf16_q8b128_m8_tn"
            out_ty = "out buffer<f32>@vram" if f32_out else "out buffer<bf16>@vram"
            launches: list[dict[str, Any]] = []
            m1_entry = "gemm_bf16_q8b128_m1_tn_f32" if f32_out else "gemm_bf16_q8b128_m1_tn_r1"
            launches.append(
                {
                    "module": "qwen4_core",
                    "entry": m1_entry,
                    "grid": [{"ceil_div": [n_const, 4]}, 1, 1],
                    "block": [128, 1, 1],
                    "when": {"var": "tokens", "max": 1},
                }
            )
            launches.append(
                {
                    "module": "qwen4_core",
                    "entry": entry,
                    "grid": [{"ceil_div": [n_const, 16]}, 1, 1],
                    "block": [256, 1, 1],
                    "when": {"var": "tokens", "min": 2},
                }
            )
            mb.add_op(
                op_name,
                {
                    "params": [
                        "in buffer<bf16>@vram",
                        "in buffer<i8>@vram",
                        "in buffer<bf16>@vram",
                        out_ty,
                        "u32",
                        "u32",
                        "u32",
                    ],
                    "impl": {"launches": launches},
                },
            )

        def add_q8_prefill_op(n_const: str) -> None:
            use_128 = n_const in {"GDN_IN_ALL", "QSA_QKV_IDX", "HIDDEN", "HC_HIDDEN"}
            entry = "gemm_q8b128_prefill_mma_128x128" if use_128 else "gemm_q8b128_prefill_mma"
            tile = 128 if use_128 else 64
            blk = 256 if use_128 else 128
            mb.add_op(
                f"gemm_q8_pf_{n_const}",
                {
                    "params": [
                        "in buffer<bf16>@vram",
                        "in buffer<i8>@vram",
                        "in buffer<bf16>@vram",
                        "out buffer<bf16>@vram",
                        "inout buffer<i8>@vram",
                        "inout buffer<f32>@vram",
                        "u32",
                        "u32",
                        "u32",
                    ],
                    "impl": {
                        "launches": [
                            {
                                "module": "qwen4_core",
                                "entry": "quant_bf16_to_q8b128",
                                "params": [
                                    "in buffer<bf16>@vram",
                                    "out buffer<i8>@vram",
                                    "out buffer<f32>@vram",
                                    "u32",
                                    "u32",
                                ],
                                "grid": ["tokens", 1, 1],
                                "block": [256, 1, 1],
                                "args": [{"param": 0}, {"param": 4}, {"param": 5}, {"param": 6}, {"param": 8}],
                            },
                            {
                                "module": "qwen4_core",
                                "entry": entry,
                                "params": [
                                    "in buffer<i8>@vram",
                                    "in buffer<f32>@vram",
                                    "in buffer<i8>@vram",
                                    "in buffer<bf16>@vram",
                                    "out buffer<bf16>@vram",
                                    "u32",
                                    "u32",
                                    "u32",
                                ],
                                "grid": [{"ceil_div": [n_const, tile]}, {"ceil_div": ["tokens", tile]}, 1],
                                "block": [blk, 1, 1],
                                "args": [
                                    {"param": 4},
                                    {"param": 5},
                                    {"param": 1},
                                    {"param": 2},
                                    {"param": 3},
                                    {"param": 6},
                                    {"param": 7},
                                    {"param": 8},
                                ],
                            },
                        ]
                    },
                },
            )

        q8_m8_consts: list[str] = []
        q8_m8_f32_consts: list[str] = []
        q8_pf_consts: list[str] = []
        if fp8_shared:
            q8_m8_consts.append("HIDDEN")
            q8_pf_consts.extend(["MOE_SH_GATE_UP", "HIDDEN"])
            mb.add_op(
                "gemm_q8_m8_sh_gate_up_silu",
                {
                    "params": [
                        "in buffer<bf16>@vram",
                        "in buffer<i8>@vram",
                        "in buffer<bf16>@vram",
                        "out buffer<bf16>@vram",
                        "u32",
                        "u32",
                        "u32",
                    ],
                    "impl": {
                        "launches": [
                            {
                                "module": "qwen4_core",
                                "entry": "gemm_bf16_q8b128_m1_silu_mul",
                                "grid": ["MOE_INTER", 1, 1],
                                "block": [256, 1, 1],
                                "when": {"var": "tokens", "max": 1},
                            },
                            {
                                "module": "qwen4_core",
                                "entry": "gemm_bf16_q8b128_m8_silu_mul",
                                "grid": [{"ceil_div": ["MOE_INTER", 4]}, 1, 1],
                                "block": [256, 1, 1],
                                "when": {"var": "tokens", "min": 2},
                            },
                        ]
                    },
                },
            )
        if fp8_gdn:
            q8_m8_consts.append("GDN_IN_ALL")
            q8_pf_consts.extend(["GDN_IN_ALL", "HIDDEN"])
        if fp8_qsa:
            q8_m8_consts.append("QSA_QKV_IDX")
            q8_pf_consts.extend(["QSA_QKV_IDX", "HIDDEN"])
        if fp8_lm_head:
            q8_m8_f32_consts.append("VOCAB")
        if use_q8_hc:
            q8_m8_consts.extend(["HC_HIDDEN", "HIDDEN"])
            q8_pf_consts.extend(["HC_LOWRANK", "HC_HIDDEN", "HIDDEN"])
            mb.add_op(
                "hc_down_silu_inj_q8b128",
                {
                    "params": [
                        "in buffer<bf16>@vram",
                        "in buffer<bf16>@vram",
                        "inout buffer<bf16>@vram",
                        "in buffer<i8>@vram",
                        "in buffer<bf16>@vram",
                        "in buffer<bf16>@vram",
                        "out buffer<bf16>@vram",
                        "out buffer<f32>@vram",
                        "inout buffer<f32>@vram",
                        "inout buffer<u32>@vram",
                        "u32",
                    ],
                    "impl": {
                        "launches": [
                            {
                                "module": "qwen4_core",
                                "entry": "hc_norm_down_silu_inj_q8b128_m1",
                                "params": ["bytes<72>"],
                                "grid": [256, 1, 1],
                                "block": [512, 1, 1],
                                "when": {"var": "tokens", "max": 1},
                                "args": [
                                    {
                                        "pack": {
                                            "size": 72,
                                            "fields": [
                                                {"at": 0, "param": 0},
                                                {"at": 8, "param": 1},
                                                {"at": 16, "param": 3},
                                                {"at": 24, "param": 4},
                                                {"at": 32, "param": 5},
                                                {"at": 40, "param": 2},
                                                {"at": 48, "param": 6},
                                                {"at": 56, "param": 7},
                                                {"at": 64, "u32": 1},
                                                {"at": 68, "u32": 0},
                                            ],
                                        }
                                    }
                                ],
                            },
                            {
                                "module": "qwen4_core",
                                "entry": "hc_norm_4x",
                                "params": [
                                    "in buffer<bf16>@vram",
                                    "in buffer<bf16>@vram",
                                    "out buffer<bf16>@vram",
                                    "u32",
                                ],
                                "grid": [{"mul": ["tokens", "HC_COUNT"]}, 1, 1],
                                "block": [256, 1, 1],
                                "when": {"var": "tokens", "min": 2},
                                "args": [{"param": 0}, {"param": 1}, {"param": 2}, {"param": 10}],
                            },
                            {
                                "module": "qwen4_core",
                                "entry": "hc_down_silu_inj_q8b128",
                                "params": ["bytes<72>"],
                                "grid": [17, 16, 1],
                                "block": [256, 1, 1],
                                "when": {"var": "tokens", "min": 2},
                                "args": [
                                    {
                                        "pack": {
                                            "size": 72,
                                            "fields": [
                                                {"at": 0, "param": 2},
                                                {"at": 8, "param": 3},
                                                {"at": 16, "param": 4},
                                                {"at": 24, "param": 5},
                                                {"at": 32, "param": 6},
                                                {"at": 40, "param": 7},
                                                {"at": 48, "param": 8},
                                                {"at": 56, "param": 9},
                                                {"at": 64, "param": 10},
                                                {"at": 68, "u32": 1},
                                            ],
                                        }
                                    }
                                ],
                            },
                        ]
                    },
                },
            )
            mb.add_op(
                "hc_down_silu_only_q8b128",
                {
                    "params": [
                        "in buffer<bf16>@vram",
                        "in buffer<bf16>@vram",
                        "inout buffer<bf16>@vram",
                        "in buffer<i8>@vram",
                        "in buffer<bf16>@vram",
                        "out buffer<bf16>@vram",
                        "inout buffer<f32>@vram",
                        "inout buffer<u32>@vram",
                        "u32",
                    ],
                    "impl": {
                        "launches": [
                            {
                                "module": "qwen4_core",
                                "entry": "hc_norm_down_silu_inj_q8b128_m1",
                                "params": ["bytes<72>"],
                                "grid": [256, 1, 1],
                                "block": [512, 1, 1],
                                "when": {"var": "tokens", "max": 1},
                                "args": [
                                    {
                                        "pack": {
                                            "size": 72,
                                            "fields": [
                                                {"at": 0, "param": 0},
                                                {"at": 8, "param": 1},
                                                {"at": 16, "param": 3},
                                                {"at": 24, "param": 4},
                                                {"at": 32, "u64": 0},
                                                {"at": 40, "param": 2},
                                                {"at": 48, "param": 5},
                                                {"at": 56, "u64": 0},
                                                {"at": 64, "u32": 0},
                                                {"at": 68, "u32": 0},
                                            ],
                                        }
                                    }
                                ],
                            },
                            {
                                "module": "qwen4_core",
                                "entry": "hc_norm_4x",
                                "params": [
                                    "in buffer<bf16>@vram",
                                    "in buffer<bf16>@vram",
                                    "out buffer<bf16>@vram",
                                    "u32",
                                ],
                                "grid": [{"mul": ["tokens", "HC_COUNT"]}, 1, 1],
                                "block": [256, 1, 1],
                                "when": {"var": "tokens", "min": 2},
                                "args": [{"param": 0}, {"param": 1}, {"param": 2}, {"param": 8}],
                            },
                            {
                                "module": "qwen4_core",
                                "entry": "hc_down_silu_inj_q8b128",
                                "params": ["bytes<72>"],
                                "grid": [16, 16, 1],
                                "block": [256, 1, 1],
                                "when": {"var": "tokens", "min": 2},
                                "args": [
                                    {
                                        "pack": {
                                            "size": 72,
                                            "fields": [
                                                {"at": 0, "param": 2},
                                                {"at": 8, "param": 3},
                                                {"at": 16, "param": 4},
                                                {"at": 24, "u64": 0},
                                                {"at": 32, "param": 5},
                                                {"at": 40, "u64": 0},
                                                {"at": 48, "param": 6},
                                                {"at": 56, "param": 7},
                                                {"at": 64, "param": 8},
                                                {"at": 68, "u32": 0},
                                            ],
                                        }
                                    }
                                ],
                            },
                        ]
                    },
                },
            )
            mb.add_op(
                "hc_up_mix_q8b128",
                {
                    "params": [
                        "in buffer<bf16>@vram",
                        "in buffer<i8>@vram",
                        "in buffer<bf16>@vram",
                        "in buffer<bf16>@vram",
                        "out buffer<bf16>@vram",
                        "u32",
                    ],
                    "impl": {
                        "launches": [
                            {
                                "module": "qwen4_core",
                                "entry": "hc_up_mix_q8b128_m1",
                                "params": [
                                    "in buffer<bf16>@vram",
                                    "in buffer<i8>@vram",
                                    "in buffer<bf16>@vram",
                                    "in buffer<bf16>@vram",
                                    "out buffer<bf16>@vram",
                                ],
                                "grid": [1024, 1, 1],
                                "block": [128, 1, 1],
                                "when": {"var": "tokens", "max": 1},
                                "args": [{"param": 0}, {"param": 1}, {"param": 2}, {"param": 3}, {"param": 4}],
                            },
                            {
                                "module": "qwen4_core",
                                "entry": "hc_up_mix_q8b128",
                                "grid": [128, 1, 1],
                                "block": [256, 1, 1],
                                "when": {"var": "tokens", "min": 2},
                            },
                        ]
                    },
                },
            )

        for nc in dict.fromkeys(q8_m8_consts):
            add_q8_m8_op(nc, f32_out=False)
        for nc in dict.fromkeys(q8_m8_f32_consts):
            add_q8_m8_op(nc, f32_out=True)
        for nc in dict.fromkeys(q8_pf_consts):
            add_q8_prefill_op(nc)
        if fp8_gdn or fp8_qsa:
            mb.add_op(
                "out_proj_hc_combine_q8b128",
                {
                    "params": [
                        "in buffer<bf16>@vram",
                        "in buffer<i8>@vram",
                        "in buffer<bf16>@vram",
                        "inout buffer<bf16>@vram",
                        "in buffer<f32>@vram",
                        "u32",
                    ],
                    "impl": {
                        "launches": [
                            {
                                "module": "qwen4_core",
                                "entry": "out_proj_hc_combine_q8b128_m1",
                                "params": [
                                    "in buffer<bf16>@vram",
                                    "in buffer<i8>@vram",
                                    "in buffer<bf16>@vram",
                                    "inout buffer<bf16>@vram",
                                    "in buffer<f32>@vram",
                                ],
                                "grid": [512, 1, 1],
                                "block": [128, 1, 1],
                                "when": {"var": "tokens", "max": 1},
                                "args": [{"param": 0}, {"param": 1}, {"param": 2}, {"param": 3}, {"param": 4}],
                            },
                            {
                                "module": "qwen4_core",
                                "entry": "out_proj_hc_combine_q8b128",
                                "grid": [256, 1, 1],
                                "block": [512, 1, 1],
                                "when": {"var": "tokens", "min": 2},
                            },
                        ]
                    },
                },
            )

    # 3. Core / HyperConnection / PLE ops
    mb.add_op(
        "embed_expand_4x",
        {
            "params": ["in buffer<i64>@vram", "in buffer<bf16>@ram_pool", "out buffer<bf16>@vram", "u32"],
            "impl": {
                "launches": [
                    {
                        "module": "qwen4_core",
                        "entry": "embed_expand_4x",
                        "grid": [{"ceil_div": [{"mul": ["tokens", "HIDDEN"]}, 256]}, 1, 1],
                        "block": [256, 1, 1],
                        "when": {"var": "max_ctx", "min": 1},
                    }
                ]
            },
        },
    )
    mb.add_op(
        "hc_norm_4x",
        {
            "params": ["in buffer<bf16>@vram", "in buffer<bf16>@vram", "out buffer<bf16>@vram", "u32"],
            "impl": {
                "launches": [
                    {
                        "module": "qwen4_core",
                        "entry": "hc_norm_4x",
                        "grid": [{"mul": ["tokens", "HC_COUNT"]}, 1, 1],
                        "block": [256, 1, 1],
                    }
                ]
            },
        },
    )
    mb.add_op(
        "hc_silu_scale",
        {
            "params": ["inout buffer<bf16>@vram", "u32"],
            "impl": {
                "launches": [
                    {
                        "module": "qwen4_core",
                        "entry": "hc_silu_scale",
                        "grid": [{"ceil_div": [{"mul": ["tokens", "HC_LOWRANK"]}, 256]}, 1, 1],
                        "block": [256, 1, 1],
                    }
                ]
            },
        },
    )
    if not use_q8_hc:
        mb.add_op(
            "hc_down_silu_inj_mma",
            {
                "params": [
                    "in buffer<bf16>@vram",
                    "in buffer<bf16>@vram",
                    "in buffer<bf16>@vram",
                    "out buffer<bf16>@vram",
                    "out buffer<f32>@vram",
                    "inout buffer<f32>@vram",
                    "inout buffer<u32>@vram",
                    "u32",
                ],
                "impl": {
                    "launches": [
                        {
                            "module": "qwen4_core",
                            "entry": "hc_down_silu_inj_mma_sk8",
                            "params": ["bytes<64>"],
                            "grid": [17, 16, 1],
                            "block": [512, 1, 1],
                            "args": [
                                {
                                    "pack": {
                                        "size": 64,
                                        "fields": [
                                            {"at": 0, "param": 0},
                                            {"at": 8, "param": 1},
                                            {"at": 16, "param": 2},
                                            {"at": 24, "param": 3},
                                            {"at": 32, "param": 4},
                                            {"at": 40, "param": 5},
                                            {"at": 48, "param": 6},
                                            {"at": 56, "param": 7},
                                            {"at": 60, "u32": 1},
                                        ],
                                    }
                                }
                            ],
                        }
                    ]
                },
            },
        )
        mb.add_op(
            "hc_down_silu_only_mma",
            {
                "params": [
                    "in buffer<bf16>@vram",
                    "in buffer<bf16>@vram",
                    "out buffer<bf16>@vram",
                    "inout buffer<f32>@vram",
                    "inout buffer<u32>@vram",
                    "u32",
                ],
                "impl": {
                    "launches": [
                        {
                            "module": "qwen4_core",
                            "entry": "hc_down_silu_inj_mma_sk8",
                            "params": ["bytes<64>"],
                            "grid": [16, 16, 1],
                            "block": [512, 1, 1],
                            "args": [
                                {
                                    "pack": {
                                        "size": 64,
                                        "fields": [
                                            {"at": 0, "param": 0},
                                            {"at": 8, "param": 1},
                                            {"at": 16, "u64": 0},
                                            {"at": 24, "param": 2},
                                            {"at": 32, "u64": 0},
                                            {"at": 40, "param": 3},
                                            {"at": 48, "param": 4},
                                            {"at": 56, "param": 5},
                                            {"at": 60, "u32": 0},
                                        ],
                                    }
                                }
                            ],
                        }
                    ]
                },
            },
        )
        mb.add_op(
            "hc_up_mix_mma",
            {
                "params": [
                    "in buffer<bf16>@vram",
                    "in buffer<bf16>@vram",
                    "in buffer<bf16>@vram",
                    "out buffer<bf16>@vram",
                    "u32",
                ],
                "impl": {
                    "launches": [
                        {
                            "module": "qwen4_core",
                            "entry": "hc_up_mix_mma_g256",
                            "grid": [256, 1, 1],
                            "block": [512, 1, 1],
                        }
                    ]
                },
            },
        )
    mb.add_op(
        "hc_mix_and_inject_gate",
        {
            "params": [
                "in buffer<bf16>@vram",
                "in buffer<bf16>@vram",
                "in buffer<bf16>@vram",
                "out buffer<bf16>@vram",
                "out buffer<f32>@vram",
                "u32",
            ],
            "impl": {
                "launches": [
                    {
                        "module": "qwen4_core",
                        "entry": "hc_mix_and_inject_gate",
                        "params": ["bytes<56>"],
                        "grid": ["tokens", 1, 1],
                        "block": [256, 1, 1],
                        "args": [
                            {
                                "pack": {
                                    "size": 56,
                                    "fields": [
                                        {"at": 0, "param": 0},
                                        {"at": 8, "param": 1},
                                        {"at": 16, "param": 2},
                                        {"at": 24, "param": 3},
                                        {"at": 32, "param": 4},
                                        {"at": 40, "param": 5},
                                        {"at": 44, "u32": 1},
                                        {"at": 48, "u64": 0},
                                    ],
                                }
                            }
                        ],
                    }
                ]
            },
        },
    )
    mb.add_op(
        "hc_mix_only",
        {
            "params": [
                "in buffer<bf16>@vram",
                "in buffer<bf16>@vram",
                "out buffer<bf16>@vram",
                "u32",
            ],
            "impl": {
                "launches": [
                    {
                        "module": "qwen4_core",
                        "entry": "hc_mix_and_inject_gate",
                        "params": ["bytes<56>"],
                        "grid": ["tokens", 1, 1],
                        "block": [256, 1, 1],
                        "args": [
                            {
                                "pack": {
                                    "size": 56,
                                    "fields": [
                                        {"at": 0, "param": 0},
                                        {"at": 8, "param": 1},
                                        {"at": 16, "u64": 0},
                                        {"at": 24, "param": 2},
                                        {"at": 32, "u64": 0},
                                        {"at": 40, "param": 3},
                                        {"at": 44, "u32": 0},
                                        {"at": 48, "u64": 0},
                                    ],
                                }
                            }
                        ],
                    }
                ]
            },
        },
    )
    mb.add_op(
        "hc_combine",
        {
            "params": ["inout buffer<bf16>@vram", "in buffer<bf16>@vram", "in buffer<f32>@vram", "u32"],
            "impl": {
                "launches": [
                    {
                        "module": "qwen4_core",
                        "entry": "hc_combine",
                        "grid": [{"ceil_div": [{"mul": ["tokens", "HC_HIDDEN"]}, 256]}, 1, 1],
                        "block": [256, 1, 1],
                    }
                ]
            },
        },
    )
    if not (fp8_gdn and fp8_qsa):
        mb.add_op(
            "out_proj_hc_combine_bf16",
            {
                "params": [
                    "in buffer<bf16>@vram",
                    "in buffer<bf16>@vram",
                    "inout buffer<bf16>@vram",
                    "in buffer<f32>@vram",
                    "u32",
                ],
                "impl": {
                    "launches": [
                        {
                            "module": "qwen4_core",
                            "entry": "out_proj_hc_combine_bf16",
                            "grid": [256, 1, 1],
                            "block": [256, 1, 1],
                        }
                    ]
                },
            },
        )
    mb.add_op(
        "copy_last_row",
        {
            "params": ["in buffer<bf16>@vram", "out buffer<bf16>@vram", "u32"],
            "impl": {
                "launches": [
                    {
                        "module": "qwen4_core",
                        "entry": "copy_last_row",
                        "grid": [{"ceil_div": ["HIDDEN", 256]}, 1, 1],
                        "block": [256, 1, 1],
                    }
                ]
            },
        },
    )
    mb.add_op(
        "silu_mul_bf16_interleaved",
        {
            "params": ["in buffer<bf16>@vram", "out buffer<bf16>@vram", "u32"],
            "impl": {
                "launches": [
                    {
                        "module": "qwen4_core",
                        "entry": "silu_mul_bf16_interleaved",
                        "params": ["in buffer<bf16>@vram", "out buffer<bf16>@vram", "u32", "u32"],
                        "grid": [{"ceil_div": [{"mul": ["tokens", "MOE_INTER"]}, 1024]}, 1, 1],
                        "block": [256, 1, 1],
                        "args": [{"param": 0}, {"param": 1}, {"param": 2}, {"constant": "MOE_INTER"}],
                    }
                ]
            },
        },
    )

    if has_ple:
        mb.add_op(
            "ple_prepare_nvme_req",
            {
                "params": [
                    "in buffer<i64>@vram",
                    "in buffer<i32>@vram",
                    "in buffer<i32>@vram",
                    "in buffer<i64>@vram",
                    "in buffer<i64>@vram",
                    "in buffer<i64>@vram",
                    "inout state@vram_vmm",
                    "out buffer<u64>@mailbox",
                    "out buffer<u64>@mailbox",
                    "out buffer<u64>@mailbox",
                    "u32",
                    "u32",
                    "in buffer<i32>@vram",
                    "u32",
                ],
                "impl": {
                    "launches": [
                        {
                            "module": "qwen4_core",
                            "entry": "ple_prepare_nvme_req",
                            "params": ["bytes<120>"],
                            "grid": [1, 1, 1],
                            "block": [256, 1, 1],
                            "args": [
                                {
                                    "pack": {
                                        "size": 120,
                                        "fields": [
                                            {"at": 0, "param": 0},
                                            {"at": 8, "param": 1},
                                            {"at": 16, "param": 2},
                                            {"at": 24, "param": 6},
                                            {"at": 32, "param": 3},
                                            {"at": 40, "param": 5},
                                            {"at": 48, "param": 4},
                                            {"at": 56, "param": 7},
                                            {"at": 64, "param": 8},
                                            {"at": 72, "param": 9},
                                            {"at": 80, "constant": "REC_SLOT_STRIDE", "width": 8},
                                            {"at": 88, "constant": "OFF_PLE_NGRAM", "width": 8},
                                            {"at": 96, "param": 10},
                                            {"at": 100, "param": 11},
                                            {"at": 104, "param": 12},
                                            {"at": 112, "param": 13},
                                            {"at": 116, "u32": 0},
                                        ],
                                    }
                                }
                            ],
                        }
                    ]
                },
            },
        )
        mb.add_op(
            "ple_dequant_fp8",
            {
                "params": ["in buffer<u8>@mailbox", "in buffer<f32>@vram", "out buffer<bf16>@vram", "u32"],
                "impl": {
                    "launches": [
                        {
                            "module": "qwen4_core",
                            "entry": "ple_dequant_fp8",
                            "grid": [{"ceil_div": [{"mul": ["tokens", "HIDDEN"]}, 256]}, 1, 1],
                            "block": [256, 1, 1],
                        }
                    ]
                },
            },
        )
        mb.add_op(
            "ple_gate_norm",
            {
                "params": [
                    "in buffer<bf16>@vram",
                    "in buffer<bf16>@vram",
                    "in buffer<bf16>@vram",
                    "in buffer<bf16>@vram",
                    "in buffer<bf16>@vram",
                    "in buffer<bf16>@vram",
                    "out buffer<bf16>@vram",
                    "out buffer<bf16>@vram",
                    "u32",
                ],
                "impl": {
                    "launches": [
                        {
                            "module": "qwen4_core",
                            "entry": "ple_gate_norm",
                            "params": ["bytes<80>"],
                            "grid": [{"mul": ["tokens", "HC_COUNT"]}, 1, 1],
                            "block": [256, 1, 1],
                            "args": [
                                {
                                    "pack": {
                                        "size": 80,
                                        "fields": [
                                            {"at": 0, "param": 1},
                                            {"at": 8, "param": 0},
                                            {"at": 16, "param": 2},
                                            {"at": 24, "param": 3},
                                            {"at": 32, "param": 4},
                                            {"at": 40, "param": 5},
                                            {"at": 48, "param": 6},
                                            {"at": 56, "param": 7},
                                            {"at": 64, "param": 8},
                                            {"at": 68, "u32": 0},
                                            {"at": 72, "u64": 0},
                                        ],
                                    }
                                }
                            ],
                        }
                    ]
                },
            },
        )
        mb.add_op(
            "ple_dilated_conv_add",
            {
                "params": [
                    "in buffer<bf16>@vram",
                    "in buffer<bf16>@vram",
                    "in buffer<bf16>@vram",
                    "in buffer<i32>@vram",
                    "in buffer<i32>@vram",
                    "inout state@vram_vmm",
                    "inout buffer<bf16>@vram",
                    "u32",
                    "u32",
                    "in buffer<i32>@vram",
                    "u32",
                ],
                "impl": {
                    "launches": [
                        {
                            "module": "qwen4_core",
                            "entry": "ple_dilated_conv_add",
                            "params": ["bytes<96>"],
                            "grid": [32, "seqs", 1],
                            "block": [256, 1, 1],
                            "args": [
                                {
                                    "pack": {
                                        "size": 96,
                                        "fields": [
                                            {"at": 0, "param": 0},
                                            {"at": 8, "param": 1},
                                            {"at": 16, "param": 2},
                                            {"at": 24, "param": 3},
                                            {"at": 32, "param": 4},
                                            {"at": 40, "param": 5},
                                            {"at": 48, "param": 6},
                                            {"at": 56, "constant": "REC_SLOT_STRIDE", "width": 8},
                                            {"at": 64, "constant": "OFF_PLE_CONV", "width": 8},
                                            {"at": 72, "param": 7},
                                            {"at": 76, "param": 8},
                                            {"at": 80, "param": 9},
                                            {"at": 88, "param": 10},
                                            {"at": 92, "u32": 0},
                                        ],
                                    }
                                }
                            ],
                        }
                    ]
                },
            },
        )

    # 4. GDN ops
    gdn_conv_pack = {
        "pack": {
            "size": 128,
            "fields": [
                {"at": 0, "param": 0},
                {"at": 8, "param": 1},
                {"at": 16, "param": 2},
                {"at": 24, "param": 3},
                {"at": 32, "param": 4},
                {"at": 40, "param": 5},
                {"at": 48, "u64": 0},
                {"at": 56, "u64": 0},
                {"at": 64, "u64": 0},
                {"at": 72, "u64": 0},
                {"at": 80, "constant": "REC_SLOT_STRIDE", "width": 8},
                {"at": 88, "constant": "OFF_GDN_CONV", "width": 8},
                {"at": 96, "param": 6},
                {"at": 100, "param": 7},
                {"at": 104, "param": 8},
                {"at": 108, "constant": "GDN_IN_ALL"},
                {"at": 112, "param": 9},
                {"at": 120, "param": 10},
                {"at": 124, "u32": 0},
            ],
        }
    }
    mb.add_op(
        "gdn_conv1d_silu",
        {
            "params": [
                "in buffer<bf16>@vram",
                "in buffer<bf16>@vram",
                "in buffer<i32>@vram",
                "in buffer<i32>@vram",
                "inout state@vram_vmm",
                "out buffer<bf16>@vram",
                "u32",
                "u32",
                "u32",
                "in buffer<i32>@vram",
                "u32",
            ],
            "impl": {
                "launches": [
                    {
                        "module": "qwen4_gdn",
                        "entry": "gdn_conv1d_silu",
                        "params": ["bytes<128>"],
                        "grid": [128, "seqs", 1],
                        "block": [64, 1, 1],
                        "when": {"var": "tokens", "max": 64},
                        "args": [gdn_conv_pack],
                    },
                    {
                        "module": "qwen4_gdn",
                        "entry": "gdn_conv1d_silu_prefill",
                        "params": ["bytes<128>"],
                        "grid": [16, {"ceil_div": ["tokens", 64]}, 1],
                        "block": [64, 1, 1],
                        "when": {"var": "tokens", "min": 65},
                        "args": [gdn_conv_pack],
                    },
                    {
                        "module": "qwen4_gdn",
                        "entry": "gdn_conv1d_commit_state",
                        "params": ["bytes<128>"],
                        "grid": [16, 1, 1],
                        "block": [64, 1, 1],
                        "when": {"var": "tokens", "min": 65},
                        "args": [gdn_conv_pack],
                    },
                ]
            },
        },
    )
    if has_dflash:
        mb.add_op(
            "gdn_conv1d_silu_stage",
            {
                "params": [
                    "in buffer<bf16>@vram",
                    "in buffer<bf16>@vram",
                    "in buffer<i32>@vram",
                    "in buffer<i32>@vram",
                    "inout state@vram_vmm",
                    "out buffer<bf16>@vram",
                    "u32",
                    "u32",
                    "u32",
                    "out buffer<bf16>@vram",
                    "out buffer<bf16>@vram",
                    "out buffer<bf16>@vram",
                    "out buffer<bf16>@vram",
                ],
                "impl": {
                    "launches": [
                        {
                            "module": "qwen4_gdn",
                            "entry": "gdn_conv1d_silu",
                            "params": ["bytes<128>"],
                            "grid": [128, 1, 1],
                            "block": [64, 1, 1],
                            "args": [
                                {
                                    "pack": {
                                        "size": 128,
                                        "fields": [
                                            {"at": 0, "param": 0},
                                            {"at": 8, "param": 1},
                                            {"at": 16, "param": 2},
                                            {"at": 24, "param": 3},
                                            {"at": 32, "param": 4},
                                            {"at": 40, "param": 5},
                                            {"at": 48, "param": 9},
                                            {"at": 56, "param": 10},
                                            {"at": 64, "param": 11},
                                            {"at": 72, "param": 12},
                                            {"at": 80, "constant": "REC_SLOT_STRIDE", "width": 8},
                                            {"at": 88, "constant": "OFF_GDN_CONV", "width": 8},
                                            {"at": 96, "param": 6},
                                            {"at": 100, "param": 7},
                                            {"at": 104, "param": 8},
                                            {"at": 108, "constant": "GDN_IN_ALL"},
                                            {"at": 112, "u64": 0},
                                            {"at": 120, "u32": 1},
                                            {"at": 124, "u32": 0},
                                        ],
                                    }
                                }
                            ],
                        }
                    ]
                },
            },
        )
    gdn_rec_pack = {
        "pack": {
            "size": 144,
            "fields": [
                {"at": 0, "param": 0},
                {"at": 8, "param": 1},
                {"at": 16, "param": 2},
                {"at": 24, "param": 3},
                {"at": 32, "param": 4},
                {"at": 40, "param": 5},
                {"at": 48, "param": 6},
                {"at": 56, "param": 7},
                {"at": 64, "param": 8},
                {"at": 72, "param": 9},
                {"at": 80, "param": 10},
                {"at": 88, "constant": "REC_SLOT_STRIDE", "width": 8},
                {"at": 96, "constant": "OFF_GDN_SSM", "width": 8},
                {"at": 104, "param": 11},
                {"at": 108, "param": 12},
                {"at": 112, "param": 13},
                {"at": 116, "constant": "GDN_IN_ALL"},
                {"at": 120, "constant": "GDN_IN_ALL"},
                {"at": 124, "u32": 1},
                {"at": 128, "u64": 0},
                {"at": 136, "u64": 0},
            ],
        }
    }
    gdn_rec_decode_pack = {
        "pack": {
            "size": 144,
            "fields": [
                {"at": 0, "param": 0},
                {"at": 8, "param": 1},
                {"at": 16, "param": 2},
                {"at": 24, "param": 3},
                {"at": 32, "param": 4},
                {"at": 40, "param": 5},
                {"at": 48, "param": 6},
                {"at": 56, "param": 7},
                {"at": 64, "param": 8},
                {"at": 72, "param": 9},
                {"at": 80, "param": 10},
                {"at": 88, "constant": "REC_SLOT_STRIDE", "width": 8},
                {"at": 96, "constant": "OFF_GDN_SSM", "width": 8},
                {"at": 104, "param": 11},
                {"at": 108, "param": 12},
                {"at": 112, "param": 13},
                {"at": 116, "constant": "GDN_IN_ALL"},
                {"at": 120, "constant": "GDN_IN_ALL"},
                {"at": 124, "param": 15},
                {"at": 128, "param": 14},
                {"at": 136, "u64": 0},
            ],
        }
    }
    gdn_conv_rec_m1_pack = {
        "pack": {
            "size": 112,
            "fields": [
                {"at": 0, "param": 0},
                {"at": 8, "param": 1},
                {"at": 16, "param": 6},
                {"at": 24, "param": 7},
                {"at": 32, "param": 8},
                {"at": 40, "param": 9},
                {"at": 48, "param": 10},
                {"at": 56, "param": 11},
                {"at": 64, "param": 12},
                {"at": 72, "param": 13},
                {"at": 80, "constant": "REC_SLOT_STRIDE", "width": 8},
                {"at": 88, "constant": "OFF_GDN_CONV", "width": 8},
                {"at": 96, "constant": "OFF_GDN_SSM", "width": 8},
                {"at": 104, "param": 14},
                {"at": 108, "param": 16},
            ],
        }
    }
    gdn_conv_dec_pack = {
        "pack": {
            "size": 128,
            "fields": [
                {"at": 0, "param": 0},
                {"at": 8, "param": 1},
                {"at": 16, "param": 9},
                {"at": 24, "param": 10},
                {"at": 32, "param": 11},
                {"at": 40, "param": 2},
                {"at": 48, "u64": 0},
                {"at": 56, "u64": 0},
                {"at": 64, "u64": 0},
                {"at": 72, "u64": 0},
                {"at": 80, "constant": "REC_SLOT_STRIDE", "width": 8},
                {"at": 88, "constant": "OFF_GDN_CONV", "width": 8},
                {"at": 96, "param": 14},
                {"at": 100, "param": 15},
                {"at": 104, "param": 16},
                {"at": 108, "constant": "GDN_IN_ALL"},
                {"at": 112, "param": 17},
                {"at": 120, "param": 18},
                {"at": 124, "u32": 0},
            ],
        }
    }
    gdn_rec_dec_pack = {
        "pack": {
            "size": 144,
            "fields": [
                {"at": 0, "param": 2},
                {"at": 8, "param": 3},
                {"at": 16, "param": 4},
                {"at": 24, "param": 5},
                {"at": 32, "param": 6},
                {"at": 40, "param": 7},
                {"at": 48, "param": 8},
                {"at": 56, "param": 9},
                {"at": 64, "param": 10},
                {"at": 72, "param": 11},
                {"at": 80, "param": 12},
                {"at": 88, "constant": "REC_SLOT_STRIDE", "width": 8},
                {"at": 96, "constant": "OFF_GDN_SSM", "width": 8},
                {"at": 104, "param": 14},
                {"at": 108, "param": 15},
                {"at": 112, "param": 16},
                {"at": 116, "constant": "GDN_IN_ALL"},
                {"at": 120, "constant": "GDN_IN_ALL"},
                {"at": 124, "param": 18},
                {"at": 128, "param": 17},
                {"at": 136, "u64": 0},
            ],
        }
    }
    mb.add_op(
        "gdn_recurrence_decode_f32",
        {
            "params": [
                "in buffer<bf16>@vram",
                "in buffer<bf16>@vram",
                "inout buffer<bf16>@vram",
                "in buffer<bf16>@vram",
                "in buffer<bf16>@vram",
                "in buffer<bf16>@vram",
                "in buffer<bf16>@vram",
                "in buffer<bf16>@vram",
                "in buffer<bf16>@vram",
                "in buffer<i32>@vram",
                "in buffer<i32>@vram",
                "inout state@vram_vmm",
                "out buffer<bf16>@vram",
                "inout buffer<u32>@vram",
                "u32",
                "u32",
                "u32",
                "in buffer<i32>@vram",
                "u32",
            ],
            "impl": {
                "launches": [
                    {
                        "module": "qwen4_gdn",
                        "entry": "gdn_conv_recurrence_m1",
                        "params": ["bytes<112>"],
                        "grid": [GDN_V_HEADS, 8, 1],
                        "block": [256, 1, 1],
                        "when": {"var": "tokens", "max": 1},
                        "args": [gdn_conv_rec_m1_pack],
                    },
                    {
                        "module": "qwen4_gdn",
                        "entry": "gdn_conv1d_silu",
                        "params": ["bytes<128>"],
                        "grid": [128, "seqs", 1],
                        "block": [64, 1, 1],
                        "when": {"var": "tokens", "min": 2},
                        "args": [gdn_conv_dec_pack],
                    },
                    {
                        "module": "qwen4_gdn",
                        "entry": "gdn_recurrence_f32",
                        "params": ["bytes<144>"],
                        "grid": [GDN_V_HEADS, "seqs", 1],
                        "block": [512, 1, 1],
                        "when": {"var": "tokens", "min": 2},
                        "args": [gdn_rec_dec_pack],
                    },
                ]
            },
        },
    )
    if has_dflash:
        mb.add_op(
            "gdn_recurrence_f32",
            {
                "params": [
                    "in buffer<bf16>@vram",
                    "in buffer<bf16>@vram",
                    "in buffer<bf16>@vram",
                    "in buffer<bf16>@vram",
                    "in buffer<bf16>@vram",
                    "in buffer<bf16>@vram",
                    "in buffer<bf16>@vram",
                    "in buffer<i32>@vram",
                    "in buffer<i32>@vram",
                    "inout state@vram_vmm",
                    "out buffer<bf16>@vram",
                    "u32",
                    "u32",
                    "u32",
                    "in buffer<i32>@vram",
                    "inout buffer<u32>@vram",
                ],
                "impl": {
                    "launches": [
                        {
                            "module": "qwen4_gdn",
                            "entry": "gdn_recurrence_f32",
                            "params": ["bytes<144>"],
                            "grid": [GDN_V_HEADS, 1, 1],
                            "block": [512, 1, 1],
                            "when": {"var": "tokens", "max": 1},
                            "args": [gdn_rec_pack],
                        },
                        {
                            "module": "qwen4_gdn",
                            "entry": "gdn_recurrence_vsplit_f32_gated_ak",
                            "params": ["bytes<144>", "in buffer<i32>@vram", "inout buffer<u32>@vram"],
                            "grid": [GDN_V_HEADS, 4, 1],
                            "block": [256, 1, 1],
                            "when": {"var": "tokens", "min": 2},
                            "args": [gdn_rec_pack, {"param": 14}, {"param": 15}],
                        },
                    ]
                },
            },
        )
    gdn_wy_pack = {
        "pack": {
            "size": 112,
            "fields": [
                {"at": 0, "param": 0},
                {"at": 8, "param": 2},
                {"at": 16, "param": 3},
                {"at": 24, "param": 4},
                {"at": 32, "param": 5},
                {"at": 40, "param": 7},
                {"at": 48, "param": 8},
                {"at": 56, "param": 9},
                {"at": 64, "param": 10},
                {"at": 72, "param": 14},
                {"at": 80, "constant": "REC_SLOT_STRIDE", "width": 8},
                {"at": 88, "constant": "OFF_GDN_SSM", "width": 8},
                {"at": 96, "param": 11},
                {"at": 100, "param": 12},
                {"at": 104, "param": 13},
                {"at": 108, "constant": "GDN_IN_ALL"},
            ],
        }
    }
    mb.add_op(
        "gdn_recurrence_prefill_f32",
        {
            "params": [
                "in buffer<bf16>@vram",
                "in buffer<bf16>@vram",
                "in buffer<bf16>@vram",
                "in buffer<bf16>@vram",
                "in buffer<bf16>@vram",
                "in buffer<bf16>@vram",
                "in buffer<bf16>@vram",
                "in buffer<i32>@vram",
                "in buffer<i32>@vram",
                "inout state@vram_vmm",
                "out buffer<bf16>@vram",
                "u32",
                "u32",
                "u32",
                "inout buffer<f32>@vram",
            ],
            "impl": {
                "launches": [
                    {
                        "module": "qwen4_gdn",
                        "entry": "gdn_recurrence_vsplit_f32",
                        "params": ["bytes<144>"],
                        "grid": [GDN_V_HEADS, 4, 1],
                        "block": [256, 1, 1],
                        "when": {"var": "tokens", "max": 63},
                        "args": [gdn_rec_pack],
                    },
                    {
                        "module": "qwen4_gdn",
                        "entry": "gdn_chunk64_wy_prep",
                        "params": ["bytes<112>"],
                        "grid": [GDN_V_HEADS, {"ceil_div": ["tokens", 64]}, 1],
                        "block": [256, 1, 1],
                        "when": {"var": "tokens", "min": 64},
                        "args": [gdn_wy_pack],
                    },
                    {
                        "module": "qwen4_gdn",
                        "entry": "gdn_chunk64_state_scan_f32",
                        "params": ["bytes<112>"],
                        "grid": [GDN_V_HEADS, 4, 1],
                        "block": [256, 1, 1],
                        "when": {"var": "tokens", "min": 64},
                        "args": [gdn_wy_pack],
                    },
                    {
                        "module": "qwen4_gdn",
                        "entry": "gdn_rmsnorm_gated",
                        "params": [
                            "inout buffer<bf16>@vram",
                            "in buffer<bf16>@vram",
                            "in buffer<bf16>@vram",
                            "u32",
                            "u32",
                        ],
                        "grid": ["tokens", GDN_V_HEADS, 1],
                        "block": [32, 1, 1],
                        "args": [{"param": 10}, {"param": 1}, {"param": 6}, {"param": 12}, {"constant": "GDN_IN_ALL"}],
                    },
                ]
            },
        },
    )

    # 5. QSA ops
    kv_suffix = {"bf16": "", "fp8_e4m3": "_fp8", "q8_0": "_q8", "k8v4": "_k8v4"}[kv_dtype]
    qsa_prep_entry = f"qsa_qk_norm_rope_cache{kv_suffix}"
    qsa_mma_entry = f"qsa_sparse_gqa_attn_mma{kv_suffix}"
    qsa_prefill_entry = f"qsa_sparse_gqa_prefill_mma{kv_suffix}"
    qsa_idx_update_entry = "qsa_indexer_update_k_fp8" if use_fp8_idx else "qsa_indexer_update_k"
    qsa_idx_split_entry = "qsa_indexer_score_split_fp8" if use_fp8_idx else "qsa_indexer_score_split"
    qsa_idx_chunked_entry = "qsa_indexer_score_topk_chunked_fp8" if use_fp8_idx else "qsa_indexer_score_topk_chunked"
    dflash_commit_qsa_entry = "dflash_commit_qsa_idx_all_fp8" if use_fp8_idx else "dflash_commit_qsa_idx_all"
    mb.add_op(
        "qsa_qk_norm_rope_cache",
        {
            "params": [
                "in buffer<bf16>@vram",
                "in buffer<bf16>@vram",
                "in buffer<bf16>@vram",
                "in buffer<bf16>@vram",
                "in buffer<bf16>@vram",
                "in buffer<i32>@vram",
                "in buffer<i32>@vram",
                "inout state@vram_vmm",
                "inout state@ram_pool",
                "in buffer<u64>@vram",
                "out buffer<bf16>@vram",
                "out buffer<bf16>@vram",
                "u32",
                "u32",
                "in buffer<i32>@vram",
                "in buffer<i32>@vram",
                "in buffer<u32>@vram",
                "u32",
            ],
            "impl": {
                "launches": [
                    {
                        "module": "qwen4_qsa",
                        "entry": qsa_prep_entry,
                        "params": ["bytes<152>"],
                        "grid": ["tokens", QSA_Q_HEADS + QSA_KV_HEADS, 1],
                        "block": [QSA_HEAD_DIM, 1, 1],
                        "args": [
                            {
                                "pack": {
                                    "size": 152,
                                    "fields": [
                                        {"at": 0, "param": 0},
                                        {"at": 8, "param": 1},
                                        {"at": 16, "param": 2},
                                        {"at": 24, "param": 3},
                                        {"at": 32, "param": 4},
                                        {"at": 40, "param": 5},
                                        {"at": 48, "param": 6},
                                        {"at": 56, "param": 7},
                                        {"at": 64, "param": 8},
                                        {"at": 72, "param": 9},
                                        {"at": 80, "param": 10},
                                        {"at": 88, "param": 11},
                                        {"at": 96, "param": 12},
                                        {"at": 100, "constant": "NUM_QSA_LAYERS"},
                                        {"at": 104, "param": 13},
                                        {"at": 108, "constant": "MAX_CONTEXT"},
                                        {"at": 112, "constant": "QSA_QKV_IDX"},
                                        {"at": 116, "constant": "QSA_QKV_IDX"},
                                        {"at": 120, "param": 14},
                                        {"at": 128, "param": 15},
                                        {"at": 136, "param": 16},
                                        {"at": 144, "param": 17},
                                        {"at": 148, "constant": "MAX_PAGES"},
                                    ],
                                }
                            }
                        ],
                    }
                ]
            },
        },
    )
    if has_dflash:
        mb.add_op(
            "qsa_qk_norm_rope_cache_ak",
            {
                "params": [
                    "in buffer<bf16>@vram",
                    "in buffer<bf16>@vram",
                    "in buffer<bf16>@vram",
                    "in buffer<bf16>@vram",
                    "in buffer<bf16>@vram",
                    "in buffer<i32>@vram",
                    "in buffer<i32>@vram",
                    "inout state@vram_vmm",
                    "inout state@ram_pool",
                    "in buffer<u64>@vram",
                    "out buffer<bf16>@vram",
                    "out buffer<bf16>@vram",
                    "u32",
                    "u32",
                    "in buffer<i32>@vram",
                    "in buffer<i32>@vram",
                    "in buffer<u32>@vram",
                    "u32",
                    "in buffer<i32>@vram",
                ],
                "impl": {
                    "launches": [
                        {
                            "module": "qwen4_qsa",
                            "entry": f"{qsa_prep_entry}_ak",
                            "params": ["bytes<152>", "in buffer<i32>@vram"],
                            "grid": ["tokens", QSA_Q_HEADS + QSA_KV_HEADS, 1],
                            "block": [QSA_HEAD_DIM, 1, 1],
                            "args": [
                                {
                                    "pack": {
                                        "size": 152,
                                        "fields": [
                                            {"at": 0, "param": 0},
                                            {"at": 8, "param": 1},
                                            {"at": 16, "param": 2},
                                            {"at": 24, "param": 3},
                                            {"at": 32, "param": 4},
                                            {"at": 40, "param": 5},
                                            {"at": 48, "param": 6},
                                            {"at": 56, "param": 7},
                                            {"at": 64, "param": 8},
                                            {"at": 72, "param": 9},
                                            {"at": 80, "param": 10},
                                            {"at": 88, "param": 11},
                                            {"at": 96, "param": 12},
                                            {"at": 100, "constant": "NUM_QSA_LAYERS"},
                                            {"at": 104, "param": 13},
                                            {"at": 108, "constant": "MAX_CONTEXT"},
                                            {"at": 112, "constant": "QSA_QKV_IDX"},
                                            {"at": 116, "constant": "QSA_QKV_IDX"},
                                            {"at": 120, "param": 14},
                                            {"at": 128, "param": 15},
                                            {"at": 136, "param": 16},
                                            {"at": 144, "param": 17},
                                            {"at": 148, "constant": "MAX_PAGES"},
                                        ],
                                    }
                                },
                                {"param": 18},
                            ],
                        }
                    ]
                },
            },
        )
    mb.add_op(
        "qsa_indexer_update_k",
        {
            "params": [
                "in buffer<bf16>@vram",
                "in buffer<bf16>@vram",
                "in buffer<i32>@vram",
                "in buffer<i32>@vram",
                "inout state@vram_vmm",
                "inout state@vram_vmm",
                "inout state@ram_pool",
                "in buffer<u64>@vram",
                "u32",
                "u32",
                "u32",
                "in buffer<i32>@vram",
                "in buffer<i32>@vram",
                "in buffer<u32>@vram",
                "u32",
            ],
            "impl": {
                "launches": [
                    {
                        "module": "qwen4_qsa",
                        "entry": qsa_idx_update_entry,
                        "params": ["bytes<144>"],
                        "grid": ["seqs", 1, 1],
                        "block": [128, 1, 1],
                        "args": [
                            {
                                "pack": {
                                    "size": 144,
                                    "fields": [
                                        {"at": 0, "param": 0},
                                        {"at": 8, "param": 1},
                                        {"at": 16, "param": 2},
                                        {"at": 24, "param": 3},
                                        {"at": 32, "param": 4},
                                        {"at": 40, "param": 5},
                                        {"at": 48, "param": 6},
                                        {"at": 56, "param": 7},
                                        {"at": 64, "u64": 0},
                                        {"at": 72, "constant": "REC_SLOT_STRIDE", "width": 8},
                                        {"at": 80, "constant": "OFF_QSA_TAIL", "width": 8},
                                        {"at": 88, "param": 8},
                                        {"at": 92, "constant": "NUM_QSA_LAYERS"},
                                        {"at": 96, "constant": "MAX_COMP_GROUPS"},
                                        {"at": 100, "param": 9},
                                        {"at": 104, "param": 10},
                                        {"at": 108, "constant": "QSA_QKV_IDX"},
                                        {"at": 112, "param": 11},
                                        {"at": 120, "param": 12},
                                        {"at": 128, "param": 13},
                                        {"at": 136, "param": 14},
                                        {"at": 140, "constant": "MAX_PAGES"},
                                    ],
                                }
                            }
                        ],
                    }
                ]
            },
        },
    )
    if has_dflash:
        mb.add_op(
            "qsa_indexer_update_k_stage",
            {
                "params": [
                    "in buffer<bf16>@vram",
                    "in buffer<bf16>@vram",
                    "in buffer<i32>@vram",
                    "in buffer<i32>@vram",
                    "inout state@vram_vmm",
                    "inout state@vram_vmm",
                    "inout state@ram_pool",
                    "in buffer<u64>@vram",
                    "u32",
                    "u32",
                    "u32",
                    "out buffer<bf16>@vram",
                    "in buffer<i32>@vram",
                    "in buffer<u32>@vram",
                ],
                "impl": {
                    "launches": [
                        {
                            "module": "qwen4_qsa",
                            "entry": qsa_idx_update_entry,
                            "params": ["bytes<144>"],
                            "grid": [1, 1, 1],
                            "block": [128, 1, 1],
                            "args": [
                                {
                                    "pack": {
                                        "size": 144,
                                        "fields": [
                                            {"at": 0, "param": 0},
                                            {"at": 8, "param": 1},
                                            {"at": 16, "param": 2},
                                            {"at": 24, "param": 3},
                                            {"at": 32, "param": 4},
                                            {"at": 40, "param": 5},
                                            {"at": 48, "param": 6},
                                            {"at": 56, "param": 7},
                                            {"at": 64, "param": 11},
                                            {"at": 72, "constant": "REC_SLOT_STRIDE", "width": 8},
                                            {"at": 80, "constant": "OFF_QSA_TAIL", "width": 8},
                                            {"at": 88, "param": 8},
                                            {"at": 92, "constant": "NUM_QSA_LAYERS"},
                                            {"at": 96, "constant": "MAX_COMP_GROUPS"},
                                            {"at": 100, "param": 9},
                                            {"at": 104, "param": 10},
                                            {"at": 108, "constant": "QSA_QKV_IDX"},
                                            {"at": 112, "u64": 0},
                                            {"at": 120, "param": 12},
                                            {"at": 128, "param": 13},
                                            {"at": 136, "u32": 1},
                                            {"at": 140, "constant": "MAX_PAGES"},
                                        ],
                                    }
                                }
                            ],
                        }
                    ]
                },
            },
        )
    qsa_idx_pack = {
        "pack": {
            "size": 136,
            "fields": [
                {"at": 0, "param": 0},
                {"at": 8, "param": 1},
                {"at": 16, "param": 2},
                {"at": 24, "param": 3},
                {"at": 32, "param": 4},
                {"at": 40, "param": 5},
                {"at": 48, "param": 6},
                {"at": 56, "param": 7},
                {"at": 64, "param": 8},
                {"at": 72, "param": 9},
                {"at": 80, "param": 10},
                {"at": 84, "constant": "NUM_QSA_LAYERS"},
                {"at": 88, "constant": "MAX_COMP_GROUPS"},
                {"at": 92, "param": 11},
                {"at": 96, "constant": "QSA_QKV_IDX"},
                {"at": 100, "param": 15},
                {"at": 104, "param": 12},
                {"at": 112, "param": 13},
                {"at": 120, "param": 14},
                {"at": 128, "constant": "MAX_PAGES"},
                {"at": 132, "u32": 64},
            ],
        }
    }
    mb.add_op(
        "qsa_indexer_score_topk",
        {
            "params": [
                "in buffer<bf16>@vram",
                "in buffer<bf16>@vram",
                "in buffer<i32>@vram",
                "in buffer<i32>@vram",
                "in state@vram_vmm",
                "in state@ram_pool",
                "in buffer<u64>@vram",
                "out buffer<f32>@vram",
                "out buffer<i32>@vram",
                "out buffer<i32>@vram",
                "u32",
                "u32",
                "in buffer<i32>@vram",
                "in buffer<i32>@vram",
                "in buffer<u32>@vram",
                "u32",
                "inout buffer<u32>@vram",
            ],
            "impl": {
                "launches": [
                    {
                        "module": "qwen4_qsa",
                        "entry": qsa_idx_split_entry,
                        "params": ["bytes<136>"],
                        "grid": ["seqs", 128, 1],
                        "block": [128, 1, 1],
                        "when": {"var": "max_ctx", "min": 2049},
                        "args": [qsa_idx_pack],
                    },
                    {
                        "module": "qwen4_qsa",
                        "entry": "qsa_indexer_radix_p1",
                        "params": ["bytes<136>", "inout buffer<u32>@vram"],
                        "grid": ["tokens", 32, 1],
                        "block": [256, 1, 1],
                        "when": {"var": "max_ctx", "min": 2049},
                        "args": [qsa_idx_pack, {"param": 16}],
                    },
                    {
                        "module": "qwen4_qsa",
                        "entry": "qsa_indexer_radix_p2",
                        "params": ["bytes<136>", "inout buffer<u32>@vram"],
                        "grid": ["tokens", 32, 1],
                        "block": [256, 1, 1],
                        "when": {"var": "max_ctx", "min": 2049},
                        "args": [qsa_idx_pack, {"param": 16}],
                    },
                ]
            },
        },
    )
    mb.add_op(
        "qsa_indexer_score_topk_prefill",
        {
            "params": [
                "in buffer<bf16>@vram",
                "in buffer<bf16>@vram",
                "in buffer<i32>@vram",
                "in buffer<i32>@vram",
                "in state@vram_vmm",
                "in state@ram_pool",
                "in buffer<u64>@vram",
                "out buffer<f32>@vram",
                "out buffer<i32>@vram",
                "out buffer<i32>@vram",
                "u32",
                "u32",
                "in buffer<i32>@vram",
                "in buffer<i32>@vram",
                "in buffer<u32>@vram",
                "u32",
                "inout buffer<u32>@vram",
            ],
            "impl": {
                "launches": [
                    {
                        "module": "qwen4_qsa",
                        "entry": qsa_idx_split_entry,
                        "params": ["bytes<136>"],
                        "grid": [{"ceil_div": ["tokens", 8]}, 8, 1],
                        "block": [128, 1, 1],
                        "when": {"var": "max_ctx", "min": 2049},
                        "args": [qsa_idx_pack],
                    },
                    {
                        "module": "qwen4_qsa",
                        "entry": "qsa_indexer_radix_topk",
                        "params": ["bytes<136>"],
                        "grid": ["tokens", 1, 1],
                        "block": [512, 1, 1],
                        "when": {"var": "max_ctx", "min": 2049},
                        "args": [qsa_idx_pack],
                    },
                    {
                        "module": "qwen4_qsa",
                        "entry": qsa_idx_chunked_entry,
                        "params": ["bytes<136>"],
                        "grid": [128, 1, 1] if use_fp8_idx else [64, 1, 1],
                        "block": [256, 1, 1],
                        "when": {"var": "max_ctx", "min": 2049},
                        "args": [qsa_idx_pack],
                    },
                ]
            },
        },
    )
    if has_dflash:
        mb.add_op(
            "qsa_indexer_score_topk_ak",
            {
                "params": [
                    "in buffer<bf16>@vram",
                    "in buffer<bf16>@vram",
                    "in buffer<i32>@vram",
                    "in buffer<i32>@vram",
                    "in state@vram_vmm",
                    "in state@ram_pool",
                    "in buffer<u64>@vram",
                    "out buffer<f32>@vram",
                    "out buffer<i32>@vram",
                    "out buffer<i32>@vram",
                    "u32",
                    "u32",
                    "in buffer<i32>@vram",
                    "in buffer<i32>@vram",
                    "in buffer<u32>@vram",
                    "u32",
                    "inout buffer<u32>@vram",
                    "in buffer<i32>@vram",
                ],
                "impl": {
                    "launches": [
                        {
                            "module": "qwen4_qsa",
                            "entry": "qsa_indexer_score_split_fp8_ak" if use_fp8_idx else "qsa_indexer_score_split",
                            "params": ["bytes<136>", "in buffer<i32>@vram"] if use_fp8_idx else ["bytes<136>"],
                            "grid": ["seqs", 128, 1],
                            "block": [128, 1, 1],
                            "when": {"var": "max_ctx", "min": 2049},
                            "args": [qsa_idx_pack, {"param": 17}] if use_fp8_idx else [qsa_idx_pack],
                        },
                        {
                            "module": "qwen4_qsa",
                            "entry": "qsa_indexer_radix_p1_ak",
                            "params": ["bytes<136>", "inout buffer<u32>@vram", "in buffer<i32>@vram"],
                            "grid": ["tokens", 32, 1],
                            "block": [256, 1, 1],
                            "when": {"var": "max_ctx", "min": 2049},
                            "args": [qsa_idx_pack, {"param": 16}, {"param": 17}],
                        },
                        {
                            "module": "qwen4_qsa",
                            "entry": "qsa_indexer_radix_p2_ak",
                            "params": ["bytes<136>", "inout buffer<u32>@vram", "in buffer<i32>@vram"],
                            "grid": ["tokens", 32, 1],
                            "block": [256, 1, 1],
                            "when": {"var": "max_ctx", "min": 2049},
                            "args": [qsa_idx_pack, {"param": 16}, {"param": 17}],
                        },
                    ]
                },
            },
        )
    qsa_mma_pack = {
        "pack": {
            "size": 144,
            "fields": [
                {"at": 0, "param": 0},
                {"at": 8, "param": 1},
                {"at": 16, "param": 2},
                {"at": 24, "param": 3},
                {"at": 32, "param": 4},
                {"at": 40, "param": 5},
                {"at": 48, "param": 6},
                {"at": 56, "param": 7},
                {"at": 64, "param": 8},
                {"at": 72, "param": 9},
                {"at": 80, "scratch": "partial_acc"},
                {"at": 88, "scratch": "partial_ml"},
                {"at": 96, "param": 10},
                {"at": 100, "constant": "NUM_QSA_LAYERS"},
                {"at": 104, "param": 11},
                {"at": 108, "constant": "MAX_CONTEXT"},
                {"at": 112, "param": 12},
                {"at": 120, "param": 13},
                {"at": 128, "param": 14},
                {"at": 136, "param": 15},
                {"at": 140, "constant": "MAX_PAGES"},
            ],
        }
    }

    def qsa_reduce_pack(split_k: int) -> dict:
        return {
            "pack": {
                "size": 40,
                "fields": [
                    {"at": 0, "scratch": "partial_acc"},
                    {"at": 8, "scratch": "partial_ml"},
                    {"at": 16, "param": 1},
                    {"at": 24, "param": 9},
                    {"at": 32, "param": 11},
                    {"at": 36, "u32": split_k},
                ],
            }
        }

    mb.add_op(
        "qsa_sparse_gqa_attn_and_gate",
        {
            "params": [
                "in buffer<bf16>@vram",
                "in buffer<bf16>@vram",
                "in state@vram_vmm",
                "in state@ram_pool",
                "in buffer<u64>@vram",
                "in buffer<i32>@vram",
                "in buffer<i32>@vram",
                "in buffer<i32>@vram",
                "in buffer<i32>@vram",
                "out buffer<bf16>@vram",
                "u32",
                "u32",
                "in buffer<i32>@vram",
                "in buffer<i32>@vram",
                "in buffer<u32>@vram",
                "u32",
            ],
            "scratch": {
                "partial_acc": {
                    "arena": "vram",
                    "dtype": "f32",
                    "shape": [128, QSA_Q_HEADS, QSA_HEAD_DIM],
                    "align": 64,
                },
                "partial_ml": {
                    "arena": "vram",
                    "dtype": "f32",
                    "shape": [128, QSA_Q_HEADS, 2],
                    "align": 64,
                },
            },
            "impl": {
                "launches": [
                    {
                        "module": "qwen4_qsa",
                        "entry": qsa_mma_entry,
                        "params": ["bytes<144>"],
                        "grid": ["tokens", QSA_KV_HEADS, 32],
                        "block": [128, 1, 1],
                        "when": {"var": "tokens", "max": 4},
                        "args": [qsa_mma_pack],
                    },
                    {
                        "module": "qwen4_qsa",
                        "entry": "qsa_sparse_gqa_reduce_gate",
                        "params": ["bytes<40>"],
                        "grid": ["tokens", QSA_Q_HEADS, 1],
                        "block": [QSA_HEAD_DIM, 1, 1],
                        "when": {"var": "tokens", "max": 4},
                        "args": [qsa_reduce_pack(32)],
                    },
                    {
                        "module": "qwen4_qsa",
                        "entry": qsa_mma_entry,
                        "params": ["bytes<144>"],
                        "grid": ["tokens", QSA_KV_HEADS, 8],
                        "block": [128, 1, 1],
                        "when": {"var": "tokens", "min": 5, "max": 8},
                        "args": [qsa_mma_pack],
                    },
                    {
                        "module": "qwen4_qsa",
                        "entry": "qsa_sparse_gqa_reduce_gate",
                        "params": ["bytes<40>"],
                        "grid": ["tokens", QSA_Q_HEADS, 1],
                        "block": [QSA_HEAD_DIM, 1, 1],
                        "when": {"var": "tokens", "min": 5, "max": 8},
                        "args": [qsa_reduce_pack(8)],
                    },
                    {
                        "module": "qwen4_qsa",
                        "entry": qsa_prefill_entry,
                        "params": ["bytes<144>"],
                        "grid": [{"ceil_div": ["tokens", 4]}, QSA_KV_HEADS, 1],
                        "block": [128, 1, 1],
                        "when": {"var": "tokens", "min": 9},
                        "args": [qsa_mma_pack],
                    },
                ]
            },
        },
    )
    if has_dflash:
        mb.add_op(
            "qsa_sparse_gqa_attn_and_gate_ak",
            {
                "params": [
                    "in buffer<bf16>@vram",
                    "in buffer<bf16>@vram",
                    "in state@vram_vmm",
                    "in state@ram_pool",
                    "in buffer<u64>@vram",
                    "in buffer<i32>@vram",
                    "in buffer<i32>@vram",
                    "in buffer<i32>@vram",
                    "in buffer<i32>@vram",
                    "out buffer<bf16>@vram",
                    "u32",
                    "u32",
                    "in buffer<i32>@vram",
                    "in buffer<i32>@vram",
                    "in buffer<u32>@vram",
                    "u32",
                    "in buffer<i32>@vram",
                ],
                "scratch": {
                    "partial_acc": {
                        "arena": "vram",
                        "dtype": "f32",
                        "shape": [128, QSA_Q_HEADS, QSA_HEAD_DIM],
                        "align": 64,
                    },
                    "partial_ml": {
                        "arena": "vram",
                        "dtype": "f32",
                        "shape": [128, QSA_Q_HEADS, 2],
                        "align": 64,
                    },
                },
                "impl": {
                    "launches": [
                        {
                            "module": "qwen4_qsa",
                            "entry": f"{qsa_mma_entry}_ak",
                            "params": ["bytes<144>", "in buffer<i32>@vram"],
                            "grid": ["tokens", QSA_KV_HEADS, 8],
                            "block": [128, 1, 1],
                            "args": [qsa_mma_pack, {"param": 16}],
                        },
                        {
                            "module": "qwen4_qsa",
                            "entry": "qsa_sparse_gqa_reduce_gate_ak",
                            "params": ["bytes<40>", "in buffer<i32>@vram"],
                            "grid": ["tokens", QSA_Q_HEADS, 1],
                            "block": [QSA_HEAD_DIM, 1, 1],
                            "args": [qsa_reduce_pack(8), {"param": 16}],
                        },
                    ]
                },
            },
        )
    qsa_prefill_pack = {
        "pack": {
            "size": 144,
            "fields": [
                {"at": 0, "param": 0},
                {"at": 8, "param": 1},
                {"at": 16, "param": 2},
                {"at": 24, "param": 3},
                {"at": 32, "param": 4},
                {"at": 40, "param": 5},
                {"at": 48, "param": 6},
                {"at": 56, "param": 7},
                {"at": 64, "param": 8},
                {"at": 72, "param": 9},
                {"at": 80, "u64": 0},
                {"at": 88, "u64": 0},
                {"at": 96, "param": 10},
                {"at": 100, "constant": "NUM_QSA_LAYERS"},
                {"at": 104, "param": 11},
                {"at": 108, "constant": "MAX_CONTEXT"},
                {"at": 112, "param": 12},
                {"at": 120, "param": 13},
                {"at": 128, "param": 14},
                {"at": 136, "param": 15},
                {"at": 140, "constant": "MAX_PAGES"},
            ],
        }
    }
    mb.add_op(
        "qsa_sparse_gqa_attn_and_gate_prefill",
        {
            "params": [
                "in buffer<bf16>@vram",
                "in buffer<bf16>@vram",
                "in state@vram_vmm",
                "in state@ram_pool",
                "in buffer<u64>@vram",
                "in buffer<i32>@vram",
                "in buffer<i32>@vram",
                "in buffer<i32>@vram",
                "in buffer<i32>@vram",
                "out buffer<bf16>@vram",
                "u32",
                "u32",
                "in buffer<i32>@vram",
                "in buffer<i32>@vram",
                "in buffer<u32>@vram",
                "u32",
            ],
            "impl": {
                "launches": [
                    {
                        "module": "qwen4_qsa",
                        "entry": qsa_prefill_entry,
                        "params": ["bytes<144>"],
                        "grid": [{"ceil_div": ["tokens", 4]}, QSA_KV_HEADS, 1],
                        "block": [128, 1, 1],
                        "args": [qsa_prefill_pack],
                    }
                ]
            },
        },
    )

    # 6. MoE GPU + CPU ops
    mb.add_op(
        "moe_router_topk",
        {
            "params": ["in buffer<f32>@vram", "out buffer<i32>@vram", "out buffer<f32>@vram", "u32"],
            "impl": {
                "launches": [
                    {
                        "module": "qwen4_moe",
                        "entry": "moe_router_topk",
                        "grid": ["tokens", 1, 1],
                        "block": [NUM_EXPERTS, 1, 1],
                    }
                ]
            },
        },
    )
    moe_topk_plan_fields = [
        {"at": 0, "param": 0},
        {"at": 8, "param": 1},
        {"at": 16, "u64": 0},
        {"at": 24, "param": 2},
        {"at": 32, "param": 3},
        {"at": 40, "param": 4},
        {"at": 48, "param": 5},
        {"at": 56, "param": 6},
        {"at": 64, "param": 7},
        {"at": 72, "param": 8},
        {"at": 80, "param": 9},
        {"at": 88, "param": 10},
        {"at": 96, "param": 11},
        {"at": 104, "param": 12},
        {"at": 112, "param": 13},
        {"at": 120, "param": 14},
        {"at": 124, "param": 15},
        {"at": 128, "constant": "MAX_CACHE_SLOTS"},
        {"at": 132, "param": 16},
        {"at": 136, "calib": "OFFLOAD_FRAC_Q16"},
        {"at": 140, "u32": 0},
    ]
    mb.add_op(
        "moe_topk_plan_and_publish",
        {
            "params": [
                "in buffer<bf16>@vram",
                "inout buffer<f32>@vram",
                "in buffer<u64>@vram",
                "in buffer<u32>@vram",
                "inout buffer<i32>@vram",
                "inout buffer<i32>@vram",
                "inout buffer<u64>@vram",
                "inout buffer<u64>@vram",
                "out buffer<u8>@vram",
                "out buffer<u8>@mailbox",
                "out buffer<bf16>@mailbox",
                "out buffer<u64>@mailbox",
                "out buffer<u64>@mailbox",
                "out buffer<u64>@mailbox",
                "u32",
                "u32",
                "u32",
                "in buffer<bf16>@vram",
                "in buffer<bf16>@vram",
                "out buffer<f32>@vram",
                "inout buffer<u32>@vram",
            ],
            "impl": {
                "launches": [
                    {
                        "module": "qwen4_moe",
                        "entry": "moe_router_topk_plan_m1",
                        "params": ["bytes<176>"],
                        "grid": [128, 1, 1],
                        "block": [NUM_EXPERTS, 1, 1],
                        "args": [
                            {
                                "pack": {
                                    "size": 176,
                                    "fields": moe_topk_plan_fields
                                    + [
                                        {"at": 144, "param": 17},
                                        {"at": 152, "param": 18},
                                        {"at": 160, "param": 19},
                                        {"at": 168, "param": 20},
                                    ],
                                }
                            }
                        ],
                    }
                ]
            },
        },
    )
    if has_dflash:
        mb.add_op(
            "moe_topk_plan_and_publish_ak",
            {
                "params": [
                    "in buffer<bf16>@vram",
                    "inout buffer<f32>@vram",
                    "in buffer<u64>@vram",
                    "in buffer<u32>@vram",
                    "inout buffer<i32>@vram",
                    "inout buffer<i32>@vram",
                    "inout buffer<u64>@vram",
                    "inout buffer<u64>@vram",
                    "out buffer<u8>@vram",
                    "out buffer<u8>@mailbox",
                    "out buffer<bf16>@mailbox",
                    "out buffer<u64>@mailbox",
                    "out buffer<u64>@mailbox",
                    "out buffer<u64>@mailbox",
                    "u32",
                    "u32",
                    "u32",
                    "in buffer<bf16>@vram",
                    "in buffer<bf16>@vram",
                    "out buffer<f32>@vram",
                    "inout buffer<u32>@vram",
                    "in buffer<i32>@vram",
                ],
                "impl": {
                    "launches": [
                        {
                            "module": "qwen4_moe",
                            "entry": "moe_router_topk_plan_ak",
                            "params": ["bytes<176>", "in buffer<i32>@vram"],
                            "grid": [128, 1, 1],
                            "block": [NUM_EXPERTS, 1, 1],
                            "args": [
                                {
                                    "pack": {
                                        "size": 176,
                                        "fields": moe_topk_plan_fields
                                        + [
                                            {"at": 144, "param": 17},
                                            {"at": 152, "param": 18},
                                            {"at": 160, "param": 19},
                                            {"at": 168, "param": 20},
                                        ],
                                    }
                                },
                                {"param": 21},
                            ],
                        }
                    ]
                },
            },
        )
    mb.add_op(
        "moe_plan_and_publish",
        {
            "params": [
                "in buffer<bf16>@vram",
                "in buffer<i32>@vram",
                "in buffer<f32>@vram",
                "in buffer<u64>@vram",
                "in buffer<u32>@vram",
                "inout buffer<i32>@vram",
                "inout buffer<i32>@vram",
                "inout buffer<u64>@vram",
                "inout buffer<u64>@vram",
                "out buffer<u8>@vram",
                "out buffer<u8>@mailbox",
                "out buffer<bf16>@mailbox",
                "out buffer<u64>@mailbox",
                "out buffer<u64>@mailbox",
                "out buffer<u64>@mailbox",
                "u32",
                "u32",
                "u32",
            ],
            "impl": {
                "launches": [
                    {
                        "module": "qwen4_moe",
                        "entry": "moe_plan_and_publish",
                        "params": ["bytes<144>"],
                        "grid": [1, 1, 1],
                        "block": [NUM_EXPERTS, 1, 1],
                        "args": [
                            {
                                "pack": {
                                    "size": 144,
                                    "fields": [
                                        {"at": 0, "param": 0},
                                        {"at": 8, "param": 1},
                                        {"at": 16, "param": 2},
                                        {"at": 24, "param": 3},
                                        {"at": 32, "param": 4},
                                        {"at": 40, "param": 5},
                                        {"at": 48, "param": 6},
                                        {"at": 56, "param": 7},
                                        {"at": 64, "param": 8},
                                        {"at": 72, "param": 9},
                                        {"at": 80, "param": 10},
                                        {"at": 88, "param": 11},
                                        {"at": 96, "param": 12},
                                        {"at": 104, "param": 13},
                                        {"at": 112, "param": 14},
                                        {"at": 120, "param": 15},
                                        {"at": 124, "param": 16},
                                        {"at": 128, "constant": "MAX_CACHE_SLOTS"},
                                        {"at": 132, "param": 17},
                                        {"at": 136, "calib": "OFFLOAD_FRAC_Q16"},
                                        {"at": 140, "u32": 0},
                                    ],
                                }
                            }
                        ],
                    }
                ]
            },
        },
    )
    if topology == "dma":
        mb.add_op(
            "moe_trigger_dma",
            {
                "params": ["in buffer<u8>@vram", "out buffer<u64>@mailbox", "out buffer<u64>@mailbox", "u32"],
                "impl": {
                    "launches": [
                        {
                            "module": "qwen4_moe",
                            "entry": "moe_trigger_dma",
                            "grid": [1, 1, 1],
                            "block": [1, 1, 1],
                        }
                    ]
                },
            },
        )
        mb.add_op(
            "moe_uva_gather_scales",
            {
                "params": ["in buffer<fp8e4m3>@ram_pool", "inout state@vram_vmm", "in buffer<u8>@vram", "u32"],
                "impl": {
                    "launches": [
                        {
                            "module": "qwen4_moe",
                            "entry": "moe_uva_gather_scales",
                            "grid": [32, 1, 1],
                            "block": [256, 1, 1],
                        }
                    ]
                },
            },
        )
    else:
        mb.add_op(
            "moe_uva_gather_experts",
            {
                "params": [
                    "in buffer<u8>@ram_pool",
                    "in buffer<fp8e4m3>@ram_pool",
                    "inout state@vram_vmm",
                    "in buffer<u8>@vram",
                    "u32",
                ],
                "impl": {
                    "launches": [
                        {
                            "module": "qwen4_moe",
                            "entry": "moe_uva_gather_experts",
                            "grid": [64, 1, 1],
                            "block": [256, 1, 1],
                        }
                    ]
                },
            },
        )
    if topology == "dma":
        mb.add_op(
            "moe_gpu_nvfp4_gate_up",
            {
                "params": [
                    "in buffer<bf16>@vram",
                    "inout state@vram_vmm",
                    "in buffer<f32>@vram",
                    "in buffer<u8>@vram",
                    "out buffer<bf16>@vram",
                    "u32",
                ],
                "impl": {
                    "launches": [
                        {
                            "module": "qwen4_moe",
                            "entry": "moe_gpu_nvfp4_gate_up_m1",
                            "params": ["bytes<72>"],
                            "grid": [256, 1, 1],
                            "block": [256, 1, 1],
                            "when": {"var": "tokens", "max": 1},
                            "args": [
                                {
                                    "pack": {
                                        "size": 72,
                                        "fields": [
                                            {"at": 0, "param": 0},
                                            {"at": 8, "param": 1},
                                            {"at": 16, "param": 2},
                                            {"at": 24, "param": 3},
                                            {"at": 32, "param": 4},
                                            {"at": 40, "u64": 0},
                                            {"at": 48, "u64": 0},
                                            {"at": 56, "param": 5},
                                            {"at": 60, "u32": 0},
                                            {"at": 64, "u64": 0},
                                        ],
                                    }
                                }
                            ],
                        },
                        {
                            "module": "qwen4_moe",
                            "entry": "moe_gpu_nvfp4_gate_up_mma",
                            "params": ["bytes<72>"],
                            "grid": [64, 64, 1],
                            "block": [128, 1, 1],
                            "when": {"var": "tokens", "min": 2},
                            "args": [
                                {
                                    "pack": {
                                        "size": 72,
                                        "fields": [
                                            {"at": 0, "param": 0},
                                            {"at": 8, "param": 1},
                                            {"at": 16, "param": 2},
                                            {"at": 24, "param": 3},
                                            {"at": 32, "param": 4},
                                            {"at": 40, "u64": 0},
                                            {"at": 48, "u64": 0},
                                            {"at": 56, "param": 5},
                                            {"at": 60, "u32": 0},
                                            {"at": 64, "u64": 0},
                                        ],
                                    }
                                }
                            ],
                        },
                    ]
                },
            },
        )
    else:
        mb.add_op(
            "moe_uva_and_gpu_gate_up",
            {
                "params": [
                    "in buffer<bf16>@vram",
                    "inout state@vram_vmm",
                    "in buffer<f32>@vram",
                    "in buffer<u8>@vram",
                    "out buffer<bf16>@vram",
                    "in buffer<u8>@ram_pool",
                    "in buffer<fp8e4m3>@ram_pool",
                    "u32",
                ],
                "impl": {
                    "launches": [
                        {
                            "module": "qwen4_moe",
                            "entry": "moe_gpu_nvfp4_gate_up_m1",
                            "params": ["bytes<72>"],
                            "grid": [256, 1, 1],
                            "block": [256, 1, 1],
                            "when": {"var": "tokens", "max": 1},
                            "args": [
                                {
                                    "pack": {
                                        "size": 72,
                                        "fields": [
                                            {"at": 0, "param": 0},
                                            {"at": 8, "param": 1},
                                            {"at": 16, "param": 2},
                                            {"at": 24, "param": 3},
                                            {"at": 32, "param": 4},
                                            {"at": 40, "param": 5},
                                            {"at": 48, "param": 6},
                                            {"at": 56, "param": 7},
                                            {"at": 60, "u32": 0},
                                            {"at": 64, "u64": 0},
                                        ],
                                    }
                                }
                            ],
                        },
                        {
                            "module": "qwen4_moe",
                            "entry": "moe_gpu_nvfp4_gate_up_mma",
                            "params": ["bytes<72>"],
                            "grid": [64, 64, 1],
                            "block": [128, 1, 1],
                            "when": {"var": "tokens", "min": 2},
                            "args": [
                                {
                                    "pack": {
                                        "size": 72,
                                        "fields": [
                                            {"at": 0, "param": 0},
                                            {"at": 8, "param": 1},
                                            {"at": 16, "param": 2},
                                            {"at": 24, "param": 3},
                                            {"at": 32, "param": 4},
                                            {"at": 40, "param": 5},
                                            {"at": 48, "param": 6},
                                            {"at": 56, "param": 7},
                                            {"at": 60, "u32": 0},
                                            {"at": 64, "u64": 0},
                                        ],
                                    }
                                }
                            ],
                        },
                    ]
                },
            },
        )
    mb.add_op(
        "moe_gpu_nvfp4_down_combine",
        {
            "params": [
                "in buffer<bf16>@vram",
                "in state@vram_vmm",
                "in buffer<f32>@vram",
                "in buffer<u8>@vram",
                "inout buffer<f32>@vram",
                "in buffer<bf16>@vram",
                "in buffer<bf16>@vram",
                "in buffer<bf16>@vram",
                "in buffer<f32>@mailbox",
                "in buffer<u8>@mailbox",
                "inout buffer<bf16>@vram",
                "in buffer<f32>@vram",
                "in buffer<f32>@vram",
                "u32",
                "u32",
            ],
            "impl": {
                "launches": [
                    {
                        "module": "qwen4_moe",
                        "entry": "moe_gpu_nvfp4_down_combine_m1",
                        "params": ["bytes<96>"],
                        "grid": [512, 1, 1],
                        "block": [128, 1, 1],
                        "when": {"var": "tokens", "max": 1},
                        "args": [
                            {
                                "pack": {
                                    "size": 96,
                                    "fields": [
                                        {"at": 0, "param": 0},
                                        {"at": 8, "param": 1},
                                        {"at": 16, "param": 2},
                                        {"at": 24, "param": 3},
                                        {"at": 32, "param": 12},
                                        {"at": 40, "param": 6},
                                        {"at": 48, "param": 7},
                                        {"at": 56, "param": 8},
                                        {"at": 64, "param": 9},
                                        {"at": 72, "param": 10},
                                        {"at": 80, "param": 11},
                                        {"at": 88, "param": 13},
                                        {"at": 92, "u32": 0},
                                    ],
                                }
                            }
                        ],
                    },
                    {
                        "module": "qwen4_moe",
                        "entry": "moe_gpu_nvfp4_down_combine_mma",
                        "params": ["bytes<96>"],
                        "grid": [128, 1, 1],
                        "block": [512, 1, 1],
                        "when": {"var": "tokens", "min": 2},
                        "args": [
                            {
                                "pack": {
                                    "size": 96,
                                    "fields": [
                                        {"at": 0, "param": 0},
                                        {"at": 8, "param": 1},
                                        {"at": 16, "param": 2},
                                        {"at": 24, "param": 3},
                                        {"at": 32, "param": 12},
                                        {"at": 40, "param": 6},
                                        {"at": 48, "param": 7},
                                        {"at": 56, "param": 8},
                                        {"at": 64, "param": 9},
                                        {"at": 72, "param": 10},
                                        {"at": 80, "param": 11},
                                        {"at": 88, "param": 13},
                                        {"at": 92, "u32": 0},
                                    ],
                                }
                            }
                        ],
                    },
                ]
            },
        },
    )
    mb.add_op(
        "moe_gpu_nvfp4_gate_up_prefill",
        {
            "params": [
                "in buffer<bf16>@vram",
                "in state@vram_vmm",
                "in buffer<f32>@vram",
                "in buffer<u8>@vram",
                "out buffer<bf16>@vram",
                "u32",
            ],
            "impl": {
                "launches": [
                    {
                        "module": "qwen4_moe",
                        "entry": "moe_gpu_nvfp4_gate_up_prefill",
                        "params": ["bytes<56>"],
                        "grid": [256, 1, 1],
                        "block": [256, 1, 1],
                        "args": [
                            {
                                "pack": {
                                    "size": 56,
                                    "fields": [
                                        {"at": 0, "param": 0},
                                        {"at": 8, "param": 1},
                                        {"at": 16, "param": 2},
                                        {"at": 24, "param": 3},
                                        {"at": 32, "param": 4},
                                        {"at": 40, "param": 5},
                                        {"at": 44, "u32": 0},
                                        {"at": 48, "u64": 0},
                                    ],
                                }
                            }
                        ],
                    }
                ]
            },
        },
    )
    mb.add_op(
        "moe_gpu_nvfp4_down_prefill",
        {
            "params": [
                "in buffer<bf16>@vram",
                "in state@vram_vmm",
                "in buffer<f32>@vram",
                "in buffer<u8>@vram",
                "out buffer<f32>@vram",
                "u32",
            ],
            "impl": {
                "launches": [
                    {
                        "module": "qwen4_moe",
                        "entry": "moe_gpu_nvfp4_down_prefill",
                        "params": ["bytes<56>"],
                        "grid": [256, 1, 1],
                        "block": [256, 1, 1],
                        "args": [
                            {
                                "pack": {
                                    "size": 56,
                                    "fields": [
                                        {"at": 0, "param": 0},
                                        {"at": 8, "param": 1},
                                        {"at": 16, "param": 2},
                                        {"at": 24, "param": 3},
                                        {"at": 32, "param": 4},
                                        {"at": 40, "param": 5},
                                        {"at": 44, "u32": 0},
                                        {"at": 48, "u64": 0},
                                    ],
                                }
                            }
                        ],
                    }
                ]
            },
        },
    )
    mb.add_op(
        "moe_combine_shared_hc",
        {
            "params": [
                "in buffer<bf16>@vram",
                "in buffer<bf16>@vram",
                "in buffer<bf16>@vram",
                "in buffer<f32>@vram",
                "in buffer<f32>@mailbox",
                "in buffer<u8>@vram",
                "in buffer<u8>@mailbox",
                "inout buffer<bf16>@vram",
                "in buffer<f32>@vram",
                "u32",
            ],
            "impl": {
                "launches": [
                    {
                        "module": "qwen4_moe",
                        "entry": "moe_combine_shared_hc",
                        "params": ["bytes<80>"],
                        "grid": ["tokens", 16, 1],
                        "block": [256, 1, 1],
                        "args": [
                            {
                                "pack": {
                                    "size": 80,
                                    "fields": [
                                        {"at": 0, "param": 0},
                                        {"at": 8, "param": 1},
                                        {"at": 16, "param": 2},
                                        {"at": 24, "param": 3},
                                        {"at": 32, "param": 4},
                                        {"at": 40, "param": 5},
                                        {"at": 48, "param": 6},
                                        {"at": 56, "param": 7},
                                        {"at": 64, "param": 8},
                                        {"at": 72, "param": 9},
                                        {"at": 76, "u32": 0},
                                    ],
                                }
                            }
                        ],
                    }
                ]
            },
        },
    )
    mb.add_op(
        "cpu_qwen4_moe_nvfp4",
        {
            "params": [
                "in buffer<u8>@ram_pool",
                "in buffer<fp8e4m3>@ram_pool",
                "in buffer<f32>@cpu_ram",
                "in buffer<u8>@mailbox",
                "in buffer<bf16>@mailbox",
                "inout buffer<f32>@cpu_ram",
                "inout buffer<f32>@cpu_ram",
                "out buffer<f32>@mailbox",
                "u64",
            ],
            "impl": {
                "launches": [
                    {
                        "module": "qwen4_moe_cpu",
                        "entry": "kaze_cpu_qwen4_moe_nvfp4",
                        "params": ["bytes<72>"],
                        "args": [
                            {
                                "pack": {
                                    "size": 72,
                                    "fields": [
                                        {"at": 0, "param": 0},
                                        {"at": 8, "param": 1},
                                        {"at": 16, "param": 2},
                                        {"at": 24, "param": 3},
                                        {"at": 32, "param": 4},
                                        {"at": 40, "param": 5},
                                        {"at": 48, "param": 6},
                                        {"at": 56, "param": 7},
                                        {"at": 64, "param": 8},
                                    ],
                                }
                            }
                        ],
                    }
                ]
            },
        },
    )

    # ---- DFlash2 ops ----
    if has_dflash:
        mb.add_op(
            "dflash_embed_block",
            {
                "params": ["in buffer<i64>@vram", "in buffer<bf16>@ram_pool", "out buffer<bf16>@vram", "u32"],
                "impl": {
                    "launches": [
                        {
                            "module": "qwen4_dflash2",
                            "entry": "dflash_embed_block",
                            "grid": [64, 1, 1],
                            "block": [256, 1, 1],
                        }
                    ]
                },
            },
        )
        mb.add_op(
            "dflash_capture_tap",
            {
                "params": ["in buffer<bf16>@vram", "out buffer<bf16>@vram", "u32", "u32"],
                "impl": {
                    "launches": [
                        {
                            "module": "qwen4_dflash2",
                            "entry": "dflash_capture_tap",
                            "grid": [{"ceil_div": [{"mul": ["tokens", "HIDDEN"]}, 256]}, 1, 1],
                            "block": [256, 1, 1],
                        }
                    ]
                },
            },
        )
        mb.add_op(
            "dflash_rmsnorm",
            {
                "params": ["in buffer<bf16>@vram", "in buffer<bf16>@vram", "out buffer<bf16>@vram", "u32"],
                "impl": {
                    "launches": [
                        {
                            "module": "qwen4_dflash2",
                            "entry": "dflash_rmsnorm",
                            "grid": ["tokens", 1, 1],
                            "block": [256, 1, 1],
                        }
                    ]
                },
            },
        )
        mb.add_op(
            "dflash_add_rmsnorm",
            {
                "params": [
                    "in buffer<bf16>@vram",
                    "inout buffer<bf16>@vram",
                    "in buffer<bf16>@vram",
                    "out buffer<bf16>@vram",
                    "u32",
                ],
                "impl": {
                    "launches": [
                        {
                            "module": "qwen4_dflash2",
                            "entry": "dflash_add_rmsnorm",
                            "grid": ["tokens", 1, 1],
                            "block": [256, 1, 1],
                        }
                    ]
                },
            },
        )
        mb.add_op(
            "dflash_grouped_conv",
            {
                "params": ["inout buffer<bf16>@vram", "in buffer<bf16>@vram", "in buffer<bf16>@vram", "u32", "u32"],
                "impl": {
                    "launches": [
                        {
                            "module": "qwen4_dflash2",
                            "entry": "dflash_grouped_conv",
                            "grid": [8, 1, 1],
                            "block": [256, 1, 1],
                        }
                    ]
                },
            },
        )
        if not use_dflash_fp8:
            mb.add_op(
                "dflash_silu_mul_mlp",
                {
                    "params": ["in buffer<bf16>@vram", "out buffer<bf16>@vram"],
                    "impl": {
                        "launches": [
                            {
                                "module": "qwen4_core",
                                "entry": "silu_mul_bf16_interleaved",
                                "params": ["in buffer<bf16>@vram", "out buffer<bf16>@vram", "u32", "u32"],
                                "grid": [(DFLASH_BLOCK * DFLASH_MLP_INTER + 1023) // 1024, 1, 1],
                                "block": [256, 1, 1],
                                "args": [
                                    {"param": 0},
                                    {"param": 1},
                                    {"u32": DFLASH_BLOCK},
                                    {"constant": "DFLASH_MLP_INTER"},
                                ],
                            }
                        ]
                    },
                },
            )
        mb.add_op(
            "dflash_block_qk_norm_rope",
            {
                "params": [
                    "in buffer<bf16>@vram",
                    "in buffer<bf16>@vram",
                    "in buffer<bf16>@vram",
                    "in buffer<bf16>@vram",
                    "in buffer<i32>@vram",
                    "out buffer<bf16>@vram",
                    "out buffer<bf16>@vram",
                    "u32",
                ],
                "impl": {
                    "launches": [
                        {
                            "module": "qwen4_dflash2",
                            "entry": "dflash_block_qk_norm_rope",
                            "params": ["bytes<72>"],
                            "grid": [DFLASH_BLOCK, DFLASH_Q_HEADS + DFLASH_KV_HEADS, 1],
                            "block": [DFLASH_HEAD_DIM, 1, 1],
                            "args": [
                                {
                                    "pack": {
                                        "size": 72,
                                        "fields": [
                                            {"at": 0, "param": 0},
                                            {"at": 8, "param": 1},
                                            {"at": 16, "param": 2},
                                            {"at": 24, "param": 3},
                                            {"at": 32, "param": 4},
                                            {"at": 40, "param": 5},
                                            {"at": 48, "param": 6},
                                            {"at": 56, "param": 7},
                                            {"at": 60, "constant": "MAX_CONTEXT"},
                                            {"at": 64, "constant": "DFLASH_QKV_OUT"},
                                            {"at": 68, "constant": "DFLASH_QKV_OUT"},
                                        ],
                                    }
                                }
                            ],
                        }
                    ]
                },
            },
        )
        mb.add_op(
            "dflash_sliding_gqa_attn",
            {
                "params": [
                    "in buffer<bf16>@vram",
                    "in buffer<bf16>@vram",
                    "in buffer<bf16>@vram",
                    "in buffer<i32>@vram",
                    "in buffer<i32>@vram",
                    "in state@vram_vmm",
                    "out buffer<bf16>@vram",
                    "inout buffer<u32>@vram",
                    "u32",
                    "u32",
                ],
                "scratch": {
                    "part": {
                        "arena": "vram",
                        "dtype": "f32",
                        "shape": [DFLASH_BLOCK, DFLASH_KV_HEADS, 8, 8, 132],
                        "align": 64,
                    }
                },
                "impl": {
                    "launches": [
                        {
                            "module": "qwen4_dflash2",
                            "entry": "dflash_sliding_gqa_attn_gqa8",
                            "params": ["bytes<104>"],
                            "grid": [DFLASH_BLOCK, DFLASH_KV_HEADS, 8],
                            "block": [256, 1, 1],
                            "args": [
                                {
                                    "pack": {
                                        "size": 104,
                                        "fields": [
                                            {"at": 0, "param": 0},
                                            {"at": 8, "param": 1},
                                            {"at": 16, "param": 2},
                                            {"at": 24, "param": 3},
                                            {"at": 32, "param": 4},
                                            {"at": 40, "param": 5},
                                            {"at": 48, "param": 6},
                                            {"at": 56, "scratch": "part"},
                                            {"at": 64, "param": 7},
                                            {"at": 72, "constant": "REC_SLOT_STRIDE", "width": 8},
                                            {"at": 80, "constant": "OFF_DFLASH_KV", "width": 8},
                                            {"at": 88, "param": 8},
                                            {"at": 92, "param": 9},
                                            {"at": 96, "constant": "DFLASH_QKV_OUT"},
                                            {"at": 100, "u32": 0},
                                        ],
                                    }
                                }
                            ],
                        }
                    ]
                },
            },
        )
        mb.add_op(
            "dflash_ctx_kv_store_static",
            {
                "params": [
                    "in buffer<bf16>@vram",
                    "in buffer<bf16>@vram",
                    "in buffer<bf16>@vram",
                    "in buffer<i32>@vram",
                    "in buffer<i32>@vram",
                    "inout state@vram_vmm",
                    "u32",
                    "u32",
                    "in buffer<i32>@vram",
                    "u32",
                ],
                "impl": {
                    "launches": [
                        {
                            "module": "qwen4_dflash2",
                            "entry": "dflash_ctx_kv_store",
                            "params": ["bytes<104>"],
                            "grid": ["tokens", DFLASH_KV_HEADS, 1],
                            "block": [DFLASH_HEAD_DIM, 1, 1],
                            "args": [
                                {
                                    "pack": {
                                        "size": 104,
                                        "fields": [
                                            {"at": 0, "param": 0},
                                            {"at": 8, "param": 1},
                                            {"at": 16, "param": 2},
                                            {"at": 24, "param": 3},
                                            {"at": 32, "param": 4},
                                            {"at": 40, "u64": 0},
                                            {"at": 48, "param": 5},
                                            {"at": 56, "constant": "REC_SLOT_STRIDE", "width": 8},
                                            {"at": 64, "constant": "OFF_DFLASH_KV", "width": 8},
                                            {"at": 72, "param": 6},
                                            {"at": 76, "param": 7},
                                            {"at": 80, "constant": "MAX_CONTEXT"},
                                            {"at": 84, "constant": "DFLASH_CTX_KV_OUT"},
                                            {"at": 88, "param": 8},
                                            {"at": 96, "param": 9},
                                            {"at": 100, "u32": 0},
                                        ],
                                    }
                                }
                            ],
                        }
                    ]
                },
            },
        )
        mb.add_op(
            "dflash_ctx_kv_store_dyn",
            {
                "params": [
                    "in buffer<bf16>@vram",
                    "in buffer<bf16>@vram",
                    "in buffer<bf16>@vram",
                    "in buffer<i32>@vram",
                    "in buffer<i32>@vram",
                    "in buffer<i32>@mailbox",
                    "inout state@vram_vmm",
                    "u32",
                    "u32",
                ],
                "impl": {
                    "launches": [
                        {
                            "module": "qwen4_dflash2",
                            "entry": "dflash_ctx_kv_store",
                            "params": ["bytes<104>"],
                            "grid": [DFLASH_BLOCK, DFLASH_KV_HEADS, 1],
                            "block": [DFLASH_HEAD_DIM, 1, 1],
                            "args": [
                                {
                                    "pack": {
                                        "size": 104,
                                        "fields": [
                                            {"at": 0, "param": 0},
                                            {"at": 8, "param": 1},
                                            {"at": 16, "param": 2},
                                            {"at": 24, "param": 3},
                                            {"at": 32, "param": 4},
                                            {"at": 40, "param": 5},
                                            {"at": 48, "param": 6},
                                            {"at": 56, "constant": "REC_SLOT_STRIDE", "width": 8},
                                            {"at": 64, "constant": "OFF_DFLASH_KV", "width": 8},
                                            {"at": 72, "param": 7},
                                            {"at": 76, "param": 8},
                                            {"at": 80, "constant": "MAX_CONTEXT"},
                                            {"at": 84, "constant": "DFLASH_CTX_KV_OUT"},
                                            {"at": 88, "u64": 0},
                                            {"at": 96, "u32": 1},
                                            {"at": 100, "u32": 0},
                                        ],
                                    }
                                }
                            ],
                        }
                    ]
                },
            },
        )
        mb.add_op(
            "dflash_slice_pred_rows",
            {
                "params": ["in buffer<bf16>@vram", "out buffer<bf16>@vram"],
                "impl": {
                    "launches": [
                        {
                            "module": "qwen4_dflash2",
                            "entry": "dflash_slice_pred_rows",
                            "grid": [(DFLASH_PRED_ROWS * HIDDEN + 255) // 256, 1, 1],
                            "block": [256, 1, 1],
                        }
                    ]
                },
            },
        )
        if use_draft_head_subset:
            mb.add_op(
                "gemm_q8_m8_draft_head_f32",
                {
                    "params": [
                        "in buffer<bf16>@vram",
                        "in buffer<i8>@vram",
                        "in buffer<bf16>@vram",
                        "out buffer<f32>@vram",
                        "u32",
                        "u32",
                        "u32",
                        "u32",
                        "u32",
                        "u32",
                    ],
                    "impl": {
                        "launches": [
                            {
                                "module": "qwen4_core",
                                "entry": "gemm_bf16_q8b128_m8_draft_head_f32",
                                "grid": [(draft_vocab_bpe + 32 + 15) // 16, 1, 1],
                                "block": [256, 1, 1],
                            }
                        ]
                    },
                },
            )
        mb.add_op(
            "dflash_logits_topk16",
            {
                "params": [
                    "in buffer<f32>@vram",
                    "out buffer<i64>@vram",
                    "out buffer<f32>@vram",
                    "inout buffer<u32>@vram",
                ],
                "scratch": {
                    "scratch_ids": {
                        "arena": "vram",
                        "dtype": "i64",
                        "shape": [DFLASH_PRED_ROWS, 16 if use_draft_head_subset else 32, DFLASH_TOP_K],
                        "align": 64,
                    },
                    "scratch_vals": {
                        "arena": "vram",
                        "dtype": "f32",
                        "shape": [DFLASH_PRED_ROWS, 16 if use_draft_head_subset else 32, DFLASH_TOP_K],
                        "align": 64,
                    },
                },
                "impl": {
                    "launches": [
                        (
                            {
                                "module": "qwen4_dflash2",
                                "entry": "dflash_logits_topk16_draft_split16",
                                "params": [
                                    "in buffer<f32>@vram",
                                    "out buffer<i64>@vram",
                                    "out buffer<f32>@vram",
                                    "inout buffer<i64>@vram",
                                    "inout buffer<f32>@vram",
                                    "inout buffer<u32>@vram",
                                    "u32",
                                    "u32",
                                    "u32",
                                ],
                                "grid": [DFLASH_PRED_ROWS, 16, 1],
                                "block": [128, 1, 1],
                                "args": [
                                    {"param": 0},
                                    {"param": 1},
                                    {"param": 2},
                                    {"scratch": "scratch_ids"},
                                    {"scratch": "scratch_vals"},
                                    {"param": 3},
                                    {"u32": draft_vocab_bpe},
                                    {"u32": 248044},
                                    {"u32": 32},
                                ],
                            }
                            if use_draft_head_subset
                            else {
                                "module": "qwen4_dflash2",
                                "entry": "dflash_logits_topk16_split16",
                                "params": [
                                    "in buffer<f32>@vram",
                                    "out buffer<i64>@vram",
                                    "out buffer<f32>@vram",
                                    "inout buffer<i64>@vram",
                                    "inout buffer<f32>@vram",
                                    "inout buffer<u32>@vram",
                                ],
                                "grid": [DFLASH_PRED_ROWS, 32, 1],
                                "block": [128, 1, 1],
                                "args": [
                                    {"param": 0},
                                    {"param": 1},
                                    {"param": 2},
                                    {"scratch": "scratch_ids"},
                                    {"scratch": "scratch_vals"},
                                    {"param": 3},
                                ],
                            }
                        )
                    ]
                },
            },
        )
        if use_dflash_fp8:
            mb.add_op(
                "dflash_selector_walk_fp8_stoch",
                {
                    "params": [
                        "in buffer<i64>@vram",
                        "in buffer<f32>@vram",
                        "in buffer<bf16>@vram",
                        "in buffer<fp8e4m3>@vram",
                        "in buffer<f32>@vram",
                        "in buffer<fp8e4m3>@vram",
                        "in buffer<f32>@vram",
                        "in buffer<i64>@vram",
                        "out buffer<i64>@vram",
                        "in buffer<f32>@vram",
                        "in buffer<i32>@vram",
                        "in buffer<i64>@vram",
                        "in buffer<i32>@vram",
                        "out buffer<f32>@vram",
                        "out buffer<f32>@vram",
                        "out buffer<i32>@vram",
                    ],
                    "impl": {
                        "launches": [
                            {
                                "module": "qwen4_dflash2",
                                "entry": "dflash_selector_walk_fp8_stoch",
                                "params": ["bytes<144>"],
                                "grid": [1, 1, 1],
                                "block": [DFLASH_SEL_RANK, 1, 1],
                                "args": [
                                    {
                                        "pack": {
                                            "size": 144,
                                            "fields": [
                                                {"at": 0, "param": 0},
                                                {"at": 8, "param": 1},
                                                {"at": 16, "param": 2},
                                                {"at": 24, "param": 3},
                                                {"at": 32, "param": 4},
                                                {"at": 40, "param": 5},
                                                {"at": 48, "param": 6},
                                                {"at": 56, "param": 7},
                                                {"at": 64, "param": 8},
                                                {"at": 72, "param": 9},
                                                {"at": 80, "param": 10},
                                                {"at": 88, "param": 11},
                                                {"at": 96, "param": 12},
                                                {"at": 104, "param": 13},
                                                {"at": 112, "param": 14},
                                                {"at": 120, "param": 15},
                                                {"at": 128, "f32": adaptive_draft_thresh},
                                                {"at": 132, "u32": 0},
                                                {"at": 136, "u64": 0},
                                            ],
                                        }
                                    }
                                ],
                            }
                        ]
                    },
                },
            )
        else:
            mb.add_op(
                "dflash_selector_walk_stoch",
                {
                    "params": [
                        "in buffer<i64>@vram",
                        "in buffer<f32>@vram",
                        "in buffer<bf16>@vram",
                        "in buffer<bf16>@vram",
                        "in buffer<bf16>@vram",
                        "in buffer<i64>@vram",
                        "out buffer<i64>@vram",
                        "in buffer<f32>@vram",
                        "in buffer<i32>@vram",
                        "in buffer<i64>@vram",
                        "in buffer<i32>@vram",
                        "out buffer<f32>@vram",
                        "out buffer<f32>@vram",
                        "out buffer<i32>@vram",
                    ],
                    "impl": {
                        "launches": [
                            {
                                "module": "qwen4_dflash2",
                                "entry": "dflash_selector_walk_stoch",
                                "params": ["bytes<128>"],
                                "grid": [1, 1, 1],
                                "block": [DFLASH_SEL_RANK, 1, 1],
                                "args": [
                                    {
                                        "pack": {
                                            "size": 128,
                                            "fields": [
                                                {"at": 0, "param": 0},
                                                {"at": 8, "param": 1},
                                                {"at": 16, "param": 2},
                                                {"at": 24, "param": 3},
                                                {"at": 32, "param": 4},
                                                {"at": 40, "param": 5},
                                                {"at": 48, "param": 6},
                                                {"at": 56, "param": 7},
                                                {"at": 64, "param": 8},
                                                {"at": 72, "param": 9},
                                                {"at": 80, "param": 10},
                                                {"at": 88, "param": 11},
                                                {"at": 96, "param": 12},
                                                {"at": 104, "param": 13},
                                                {"at": 112, "f32": adaptive_draft_thresh},
                                                {"at": 116, "u32": 0},
                                                {"at": 120, "u64": 0},
                                            ],
                                        }
                                    }
                                ],
                            }
                        ]
                    },
                },
            )
        mb.add_op(
            "dflash_verify_sample_split16",
            {
                "params": [
                    "in buffer<f32>@vram",
                    "in buffer<i64>@vram",
                    "in buffer<i64>@vram",
                    "in buffer<f32>@vram",
                    "in buffer<f32>@vram",
                    "in buffer<f32>@vram",
                    "in buffer<i32>@vram",
                    "in buffer<f32>@vram",
                    "in buffer<f32>@vram",
                    "in buffer<i64>@vram",
                    "in buffer<i32>@vram",
                    "in buffer<i32>@vram",
                    "out buffer<i64>@vram",
                    "out buffer<u32>@vram",
                    "inout buffer<f32>@vram",
                    "inout buffer<i32>@vram",
                    "inout buffer<u32>@vram",
                ],
                "impl": {
                    "launches": [
                        {
                            "module": "qwen4_dflash2",
                            "entry": "dflash_verify_sample_split16",
                            "params": ["bytes<160>"],
                            "grid": [DFLASH_BLOCK, 16, 1],
                            "block": [256, 1, 1],
                            "args": [
                                {
                                    "pack": {
                                        "size": 160,
                                        "fields": [
                                            {"at": 0, "param": 0},
                                            {"at": 8, "param": 1},
                                            {"at": 16, "param": 2},
                                            {"at": 24, "param": 3},
                                            {"at": 32, "param": 4},
                                            {"at": 40, "param": 5},
                                            {"at": 48, "param": 6},
                                            {"at": 56, "param": 7},
                                            {"at": 64, "param": 8},
                                            {"at": 72, "param": 9},
                                            {"at": 80, "param": 10},
                                            {"at": 88, "param": 11},
                                            {"at": 96, "param": 12},
                                            {"at": 104, "param": 13},
                                            {"at": 112, "param": 14},
                                            {"at": 120, "param": 15},
                                            {"at": 128, "param": 16},
                                            {"at": 136, "constant": "VOCAB"},
                                            {"at": 140, "u32": 0},
                                            {"at": 144, "u64": 0},
                                            {"at": 152, "u64": 0},
                                        ],
                                    }
                                }
                            ],
                        }
                    ]
                },
            },
        )
        mb.add_op(
            "dflash_finalize_accept_stoch",
            {
                "params": [
                    "in buffer<i64>@vram",
                    "in buffer<i64>@vram",
                    "in buffer<u32>@vram",
                    "in buffer<f32>@vram",
                    "in buffer<f32>@vram",
                    "in buffer<i32>@vram",
                    "in buffer<i32>@vram",
                    "out buffer<i64>@mailbox",
                    "out buffer<i32>@mailbox",
                    "out buffer<f32>@vram",
                ],
                "impl": {
                    "launches": [
                        {
                            "module": "qwen4_dflash2",
                            "entry": "dflash_finalize_accept_stoch",
                            "params": ["bytes<96>"],
                            "grid": [{"ceil_div": ["VOCAB", 1024]}, 1, 1],
                            "block": [256, 1, 1],
                            "args": [
                                {
                                    "pack": {
                                        "size": 96,
                                        "fields": [
                                            {"at": 0, "param": 0},
                                            {"at": 8, "param": 1},
                                            {"at": 16, "param": 2},
                                            {"at": 24, "param": 3},
                                            {"at": 32, "param": 4},
                                            {"at": 40, "param": 5},
                                            {"at": 48, "param": 6},
                                            {"at": 56, "param": 7},
                                            {"at": 64, "param": 8},
                                            {"at": 72, "param": 9},
                                            {"at": 80, "constant": "VOCAB"},
                                            {"at": 84, "u32": 0},
                                            {"at": 88, "u64": 0},
                                        ],
                                    }
                                }
                            ],
                        }
                    ]
                },
            },
        )
        mb.add_op(
            "dflash_commit_ple",
            {
                "params": [
                    "in buffer<i64>@vram",
                    "in buffer<bf16>@vram",
                    "in buffer<i32>@vram",
                    "in buffer<i32>@vram",
                    "in buffer<i32>@mailbox",
                    "inout state@vram_vmm",
                ],
                "impl": {
                    "launches": [
                        {
                            "module": "qwen4_dflash2",
                            "entry": "dflash_commit_ple",
                            "params": ["bytes<72>"],
                            "grid": [32, 1, 1],
                            "block": [256, 1, 1],
                            "args": [
                                {
                                    "pack": {
                                        "size": 72,
                                        "fields": [
                                            {"at": 0, "param": 0},
                                            {"at": 8, "param": 1},
                                            {"at": 16, "param": 2},
                                            {"at": 24, "param": 3},
                                            {"at": 32, "param": 4},
                                            {"at": 40, "param": 5},
                                            {"at": 48, "constant": "REC_SLOT_STRIDE", "width": 8},
                                            {"at": 56, "constant": "OFF_PLE_CONV", "width": 8},
                                            {"at": 64, "constant": "OFF_PLE_NGRAM", "width": 8},
                                        ],
                                    }
                                }
                            ],
                        }
                    ]
                },
            },
        )
        mb.add_op(
            "dflash_commit_gdn_conv_all",
            {
                "params": [
                    "in buffer<bf16>@vram",
                    "in buffer<i32>@vram",
                    "in buffer<i32>@vram",
                    "in buffer<i32>@mailbox",
                    "inout state@vram_vmm",
                ],
                "impl": {
                    "launches": [
                        {
                            "module": "qwen4_dflash2",
                            "entry": "dflash_commit_gdn_conv_all",
                            "params": ["bytes<64>"],
                            "grid": ["NUM_GDN_LAYERS", 32, 1],
                            "block": [256, 1, 1],
                            "args": [
                                {
                                    "pack": {
                                        "size": 64,
                                        "fields": [
                                            {"at": 0, "param": 0},
                                            {"at": 8, "param": 1},
                                            {"at": 16, "param": 2},
                                            {"at": 24, "param": 3},
                                            {"at": 32, "param": 4},
                                            {"at": 40, "constant": "REC_SLOT_STRIDE", "width": 8},
                                            {"at": 48, "constant": "OFF_GDN_CONV", "width": 8},
                                            {"at": 56, "constant": "NUM_GDN_LAYERS"},
                                            {"at": 60, "u32": 0},
                                        ],
                                    }
                                }
                            ],
                        }
                    ]
                },
            },
        )
        mb.add_op(
            "dflash_commit_gdn_ssm_all",
            {
                "params": [
                    "in buffer<bf16>@vram",
                    "in buffer<bf16>@vram",
                    "in buffer<bf16>@vram",
                    "in buffer<bf16>@vram",
                    "in buffer<bf16>@vram",
                    "in buffer<i32>@vram",
                    "in buffer<i32>@vram",
                    "in buffer<i32>@mailbox",
                    "inout state@vram_vmm",
                ],
                "impl": {
                    "launches": [
                        {
                            "module": "qwen4_dflash2",
                            "entry": "dflash_commit_gdn_ssm_all",
                            "params": ["bytes<96>"],
                            "grid": ["NUM_GDN_LAYERS", GDN_V_HEADS, 1],
                            "block": [512, 1, 1],
                            "args": [
                                {
                                    "pack": {
                                        "size": 96,
                                        "fields": [
                                            {"at": 0, "param": 0},
                                            {"at": 8, "param": 1},
                                            {"at": 16, "param": 2},
                                            {"at": 24, "param": 3},
                                            {"at": 32, "param": 4},
                                            {"at": 40, "param": 5},
                                            {"at": 48, "param": 6},
                                            {"at": 56, "param": 7},
                                            {"at": 64, "param": 8},
                                            {"at": 72, "constant": "REC_SLOT_STRIDE", "width": 8},
                                            {"at": 80, "constant": "OFF_GDN_SSM", "width": 8},
                                            {"at": 88, "constant": "NUM_GDN_LAYERS"},
                                            {"at": 92, "u32": 0},
                                        ],
                                    }
                                }
                            ],
                        }
                    ]
                },
            },
        )
        mb.add_op(
            "dflash_commit_qsa_idx_all",
            {
                "params": [
                    "in buffer<bf16>@vram",
                    "in buffer<bf16>@vram",
                    "in buffer<i32>@vram",
                    "in buffer<i32>@vram",
                    "in buffer<i32>@mailbox",
                    "inout state@vram_vmm",
                    "inout state@vram_vmm",
                    "inout state@ram_pool",
                    "in buffer<u64>@vram",
                    "in buffer<i32>@vram",
                    "in buffer<u32>@vram",
                ],
                "impl": {
                    "launches": [
                        {
                            "module": "qwen4_dflash2",
                            "entry": dflash_commit_qsa_entry,
                            "params": ["bytes<120>"],
                            "grid": ["NUM_QSA_LAYERS", 1, 1],
                            "block": [128, 1, 1],
                            "args": [
                                {
                                    "pack": {
                                        "size": 120,
                                        "fields": [
                                            {"at": 0, "param": 0},
                                            {"at": 8, "param": 1},
                                            {"at": 16, "param": 2},
                                            {"at": 24, "param": 3},
                                            {"at": 32, "param": 4},
                                            {"at": 40, "param": 5},
                                            {"at": 48, "param": 6},
                                            {"at": 56, "param": 7},
                                            {"at": 64, "param": 8},
                                            {"at": 72, "constant": "REC_SLOT_STRIDE", "width": 8},
                                            {"at": 80, "constant": "OFF_QSA_TAIL", "width": 8},
                                            {"at": 88, "constant": "NUM_QSA_LAYERS"},
                                            {"at": 92, "constant": "MAX_COMP_GROUPS"},
                                            {"at": 96, "param": 9},
                                            {"at": 104, "param": 10},
                                            {"at": 112, "constant": "MAX_PAGES"},
                                            {"at": 116, "u32": 0},
                                        ],
                                    }
                                }
                            ],
                        }
                    ]
                },
            },
        )

    # ---- Workers ----
    active_workers: list[str] = ["cpu_moe_worker"]
    mb.add_worker(
        "cpu_moe_worker",
        {
            "device": "cpu",
            "numa": numa_policy,
            "threads": {"calib": "CPU_WORKERS"},
            "spin_budget": 32768,
            "watch": {"buf": "mb.cpu_ready", "mode": "nonzero_u64", "clear_on_ack": True},
            "reads": ["ram.moe_weights", "ram.moe_scales", "ram.moe_scale2", "mb.cpu_plan", "mb.io_x", "cpu.inter", "cpu.slot_out"],
            "writes": ["cpu.inter", "cpu.slot_out", "mb.io_y"],
            "op": "cpu_qwen4_moe_nvfp4",
            "args": [
                {"buf": "ram.moe_weights"},
                {"buf": "ram.moe_scales"},
                {"buf": "ram.moe_scale2"},
                {"buf": "mb.cpu_plan"},
                {"buf": "mb.io_x"},
                {"buf": "cpu.inter"},
                {"buf": "cpu.slot_out"},
                {"buf": "mb.io_y"},
                {"watch_value": True},
            ],
            "signal": {"buf": "mb.cpu_done", "mode": "store_release_u64", "value": 1},
        },
    )
    if topology == "dma":
        active_workers.append("dma_moe_worker")
        mb.add_worker(
            "dma_moe_worker",
            {
                "device": "dma",
                "spin_budget": 16384,
                "watch": {"buf": "mb.dma_ready", "mode": "nonzero_u64", "clear_on_ack": True},
                "reads": ["ram.moe_weights", "mb.dma_plan"],
                "writes": ["expert_cache"],
                "op": "extern:dma_gather_batch",
                "args": [
                    {"buf": "ram.moe_weights"},
                    {"state": "expert_cache"},
                    {"buf": "mb.dma_plan"},
                    {"watch_value": True},
                ],
                "signal": {"buf": "mb.dma_done", "mode": "stream_write_u64", "value": 1},
            },
        )
    if has_ple:
        active_workers.append("nvme_ple_worker")
        mb.add_worker(
            "nvme_ple_worker",
            {
                "device": "nvme",
                "queue_depth": 64,
                "cancelable": True,
                "spin_budget": 16384,
                "watch": {"buf": "mb.ple_ready", "mode": "nonzero_u64", "clear_on_ack": True},
                "reads": ["w.ple.table", "mb.ple_req"],
                "writes": ["mb.ple_dst"],
                "op": "extern:nvme_gather_fixed",
                "args": [
                    {"buf": "w.ple.table"},
                    {"buf": "mb.ple_req"},
                    {"buf": "mb.ple_dst"},
                    {"u64": PLE_ROW_BYTES},
                ],
                "signal": {"buf": "mb.ple_done", "mode": "store_release_u64", "value": 1},
            },
        )

    # ---- Programs ----
    init_calls: list[dict[str, Any]] = [
        {
            "label": "init_moe_cache",
            "op": "moe_init_cache_tables",
            "preserve_on_reset": True,
            "args": [
                {"buf": "cache_slot_owner"},
                {"buf": "expert_to_slot"},
                {"buf": "slot_last_used"},
                {"buf": "lru_clock"},
                {"constant": "MAX_CACHE_SLOTS"},
                {"constant": "NUM_LAYERS"},
            ],
        },
        {
            "label": "init_gemm_sync_cnt",
            "op": "init_zero_u32",
            "preserve_on_reset": True,
            "args": [
                {"buf": "gemm_sync_cnt"},
                {"u32": 64},
            ],
        },
        {
            "label": "init_gdn_vsplit_sync",
            "op": "init_zero_u32",
            "preserve_on_reset": True,
            "args": [
                {"buf": "gdn_vsplit_sync"},
                {"u32": 320},
            ],
        },
        {
            "label": "init_qsa_radix_ws",
            "op": "init_zero_u32",
            "preserve_on_reset": True,
            "args": [
                {"buf": "qsa_radix_ws"},
                {"u32": 8 * 12832},
            ],
        },
        {
            "label": "init_sample_done_cnt",
            "op": "init_zero_u32",
            "preserve_on_reset": True,
            "args": [
                {"buf": "sample_done_cnt"},
                {"u32": max_seqs},
            ],
        },
    ]
    if topology != "dma":
        init_calls.insert(
            1,
            {
                "label": "prewarm_moe_cache",
                "op": "moe_prewarm_cache_uva",
                "preserve_on_reset": True,
                "args": [
                    {"buf": "ram.moe_weights"},
                    {"buf": "ram.moe_scales"},
                    {"state": "expert_cache"},
                    {"buf": "expert_cap"},
                    {"buf": "cache_slot_owner"},
                    {"buf": "expert_to_slot"},
                    {"buf": "slot_last_used"},
                    {"buf": "lru_clock"},
                    {"constant": "MAX_CACHE_SLOTS"},
                    {"constant": "NUM_LAYERS"},
                ],
            },
        )
    if has_dflash:
        init_calls.append(
            {
                "label": "init_spec_verify_done_cnt",
                "op": "init_zero_u32",
                "preserve_on_reset": True,
                "args": [
                    {"buf": "spec_verify_done_cnt"},
                    {"u32": DFLASH_BLOCK},
                ],
            }
        )
        init_calls.append(
            {
                "label": "init_d_active_k",
                "op": "init_i32_scalar",
                "preserve_on_reset": True,
                "args": [
                    {"buf": "d_active_k"},
                    {"i32": DFLASH_BLOCK},
                ],
            }
        )
    if has_fp8_weights:
        init_calls.append(
            {
                "label": "init_const_one_f32",
                "op": "init_one_f32",
                "preserve_on_reset": True,
                "args": [{"buf": "const_one_f32"}],
            }
        )
    if derive_calls:
        mb.add_program("derive_weights", {"derive": True, "calls": derive_calls})
    mb.add_program("init", {"init": True, "calls": init_calls})

    out_tok_stride = DFLASH_BLOCK if has_dflash else 1
    prefill_calls = build_step_calls(
        num_layers,
        topology,
        {"var": "tokens"},
        commit_state=1,
        is_prefill=True,
        capture_dflash_taps=has_dflash,
        use_dflash_fp8=use_dflash_fp8,
        target_fp8_groups=target_fp8_groups,
        target_w8_dtype=target_w8_dtype,
        output_tokens_stride=out_tok_stride,
    )
    decode_calls = build_step_calls(
        num_layers,
        topology,
        {"var": "tokens"},
        commit_state=1,
        is_prefill=False,
        capture_dflash_taps=has_dflash,
        use_dflash_fp8=use_dflash_fp8,
        target_fp8_groups=target_fp8_groups,
        target_w8_dtype=target_w8_dtype,
        output_tokens_stride=out_tok_stride,
    )

    mb.add_program(
        "prefill",
        {
            "step": {"max_seqs": 1, "tokens_per_seq": "var"},
            "graph": False,
            "active_workers": active_workers,
            "calls": prefill_calls,
        },
    )
    mb.add_program(
        "decode",
        {
            "step": {"max_seqs": max_seqs, "tokens_per_seq": 1},
            "graph": True,
            "active_workers": active_workers,
            "calls": decode_calls,
        },
    )
    if has_dflash:
        spec_calls = build_spec_decode_calls(
            num_layers,
            topology,
            use_dflash_fp8=use_dflash_fp8,
            target_fp8_groups=target_fp8_groups,
            target_w8_dtype=target_w8_dtype,
            use_draft_head_subset=use_draft_head_subset,
            draft_vocab_bpe=draft_vocab_bpe,
        )
        mb.add_program(
            "spec_decode",
            {
                "step": {"max_seqs": 1, "tokens_per_seq": DFLASH_BLOCK},
                "graph": True,
                "active_workers": active_workers,
                "calls": spec_calls,
            },
        )
    return mb.build()


def rel_or_abs(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT.resolve()))
    except ValueError:
        return str(path.resolve())


def write_kaze_edge_toml(
    manifest_out: Path,
    kernels_dir: Path,
    profile_name: str,
    profile_cfg: dict[str, Any],
    machine_path: Path | None,
    checkpoint: Path | None,
    draft_checkpoint: Path | None,
    kew_cache: Path | None,
) -> Path:
    cfg_path = ROOT / "kaze-edge.toml"
    lines = [
        "# Auto-generated by scripts/gen.py --write-config (gitignored).",
        "gpu = 0",
    ]
    eff_machine = (
        machine_path
        if (machine_path and machine_path.is_file())
        else (ROOT / "machine.toml" if (ROOT / "machine.toml").is_file() else None)
    )
    if eff_machine is not None:
        lines.append(f'machine = "{rel_or_abs(eff_machine)}"')
    spill_dir = os.environ.get("KAZE_EDGE_SPILL_DIR", "").strip()
    if spill_dir:
        lines.append(f'nvme_dir = "{spill_dir}"')
    lines.append("")
    lines.append(f"[targets.{profile_name}]")
    lines.append(f'manifest = "{rel_or_abs(manifest_out)}"')
    lines.append(f'reference = "{rel_or_abs(manifest_out)}"')
    lines.append(f'kernels = "{rel_or_abs(kernels_dir)}"')
    if checkpoint is not None:
        lines.append(f'weights = "{rel_or_abs(checkpoint)}"')
        tok_compat = checkpoint / "tokenizer-compat"
        tok_dir = tok_compat if tok_compat.is_dir() else checkpoint
        lines.append(f'tokenizer = "{rel_or_abs(tok_dir)}"')
    if draft_checkpoint is not None:
        lines.append(f'draft_weights = "{rel_or_abs(draft_checkpoint)}"')
    if kew_cache is not None:
        lines.append(f'kew_cache = "{rel_or_abs(kew_cache)}"')
    workload = str(profile_cfg.get("workload", "workloads/serve.toml"))
    if (ROOT / workload).is_file():
        lines.append(f'workload = "{workload}"')

    if profile_name != "default":
        lines.insert(1, f'default_target = "{profile_name}"')

    cfg_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return cfg_path


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate and verify a Qwen4-35B-A3B-NVFP4 edge-1 manifest.")
    ap.add_argument("--profile", default="default", help="Profile name in model.toml (default: default)")
    ap.add_argument("--machine", type=Path, default=None, help="Optional machine.toml path")
    ap.add_argument("--arch", default="", help="Target CUDA SM architecture (e.g. sm_89)")
    ap.add_argument("--cpu-isa", default="", help="Target host CPU ISA tier (e.g. avx512_vnni)")
    ap.add_argument("--checkpoint", type=Path, default=None, help="Optional model checkpoint directory")
    ap.add_argument("--draft-checkpoint", type=Path, default=None, help="Optional DFlash2 draft checkpoint directory")
    ap.add_argument("--kew-cache", type=Path, default=None, help="Optional packed .kew cache directory")
    ap.add_argument("--num-layers", type=int, default=None, help="Override layer count from profile")
    ap.add_argument("--max-seqs", type=int, default=None, help="Override max_seqs concurrency (default from profile)")
    ap.add_argument("--max-context", type=int, default=None, help="Override max_context (multiple of 16, default from profile)")
    ap.add_argument("--max-tokens", type=int, default=None, help="Override max_tokens chunk size (default from profile)")
    ap.add_argument(
        "--kv-dtype",
        choices=("bf16", "q8_0", "k8v4", "fp8_e4m3"),
        default=None,
        help="Reversible QSA KV cache dtype (default: q8_0 [k8v8, 10.6 KiB/tok]; opt-in k8v4 [8.1 KiB/tok], bf16, fp8_e4m3)",
    )
    ap.add_argument(
        "--idx-dtype",
        choices=("bf16", "fp8_e4m3"),
        default=None,
        help="Reversible QSA indexer comp_k cache dtype (default: fp8_e4m3, 330 MiB @ 1M; bf16 = 640 MiB @ 1M)",
    )
    ap.add_argument(
        "--dflash-dtype",
        choices=("bf16", "fp8_e4m3"),
        default=None,
        help="Reversible DFlash2 draft weight dtype via derive: true (default: fp8_e4m3, -377 MiB VRAM; 0.0 target KL)",
    )
    ap.add_argument(
        "--target-fp8",
        type=str,
        default=None,
        help="Reversible target dense 8-bit weight groups via derive: true (default: all; none|all or comma-separated subset of shared,gdn,qsa,lm_head)",
    )
    ap.add_argument(
        "--target-w8-dtype",
        choices=("q8b128", "fp8_e4m3"),
        default=None,
        help="8-bit weight format for --target-fp8 groups (default: q8b128 [INT8 block-128 + 660-TOPS INT8 MMA]; opt-in fp8_e4m3)",
    )
    ap.add_argument(
        "--topology",
        choices=("uva", "dma"),
        default=None,
        help="Override MoE expert fetch topology from profile (uva or hardware dma Copy Engine)",
    )
    ap.add_argument(
        "--offload-frac-q16",
        type=str,
        default=None,
        help="Override OFFLOAD_FRAC_Q16: integer in [0, 65536] (0=100%% CPU misses, 65536=100%% GPU promo) or `machine`",
    )
    ap.add_argument(
        "--cpu-workers",
        type=int,
        default=None,
        help="Override CPU_WORKERS thread count in [1, 64]",
    )
    ap.add_argument(
        "--numa",
        choices=("gpu_local", "numa_tp", "interleave", "any"),
        default=None,
        help="Override ram_pool and cpu_moe_worker NUMA policy (interleave maps to edge-1 numa_tp)",
    )
    ap.add_argument(
        "--ple-tier",
        choices=("auto", "ram", "nvme"),
        default="auto",
        help="Placement for 19.07 GiB w.ple.table: auto (>=64 GiB RAM -> ple_ram w/ ssd_ro overflow), ram, or nvme",
    )
    ap.add_argument(
        "--adaptive-draft-thresh",
        type=float,
        default=None,
        help="DFlash2 confidence calibration temp for lossless adaptive verify length m* (default: 1.4; <=0 disables)",
    )
    ap.add_argument(
        "--draft-vocab-bpe",
        type=int,
        default=None,
        help="Zero-VRAM DFlash2 draft head leading BPE rows + 32 special rows (default: 65536; 0 = full 248320)",
    )
    ap.add_argument("--build-index", type=Path, default=None, help="Optional explicit build_index.json path")
    ap.add_argument("--write-config", action="store_true", help="Write local gitignored kaze-edge.toml")
    ap.add_argument("--out", type=Path, default=None, help="Output manifest JSON path")
    ap.add_argument("--no-verify", action="store_true", help="Skip running `kaze-edge verify --json`")
    ap.add_argument("--kaze-edge-bin", default="", help="Optional path to `kaze-edge` binary")
    args = ap.parse_args()

    model_cfg = load_toml(ROOT / "model.toml")
    profiles = model_cfg.get("profiles", {})
    if args.profile not in profiles:
        avail = ", ".join(sorted(profiles))
        raise SystemExit(f"Unknown profile `{args.profile}` in model.toml (available: {avail}).")
    profile_cfg = profiles[args.profile]

    gpu_arch, cpu_isa = resolve_targets(args.machine, args.arch, args.cpu_isa, model_cfg)
    ple_tier = resolve_ple_tier(args.ple_tier, args.machine, profile_cfg)
    gpu_vram_mib = 0
    eff_machine_cfg_path = args.machine if (args.machine and args.machine.is_file()) else (ROOT / "machine.toml")
    if eff_machine_cfg_path.is_file():
        gpu_vram_mib = int(load_toml(eff_machine_cfg_path).get("gpu", {}).get("vram_mib", 0))
    target_triple = f"{gpu_arch}-{cpu_isa}"

    index_path = args.build_index or (ROOT / "build" / target_triple / "build_index.json")
    if not index_path.is_file():
        raise SystemExit(
            f"Missing build index `{index_path}`; run `python3 scripts/build.py --arch {gpu_arch} --cpu-isa {cpu_isa}` first."
        )
    build_index = json.loads(index_path.read_text(encoding="utf-8"))
    kernels_dir = ROOT / build_index["artifacts_dir"]

    manifest = generate_qwen4_manifest(
        model_cfg=model_cfg,
        profile_name=args.profile,
        profile_cfg=profile_cfg,
        build_index=build_index,
        num_layers_override=args.num_layers,
        max_seqs_override=args.max_seqs,
        max_context_override=args.max_context,
        max_tokens_override=args.max_tokens,
        kv_dtype_override=args.kv_dtype,
        idx_dtype_override=args.idx_dtype,
        dflash_dtype_override=args.dflash_dtype,
        target_fp8_override=args.target_fp8,
        target_w8_dtype_override=args.target_w8_dtype,
        topology_override=args.topology,
        offload_frac_q16_override=args.offload_frac_q16,
        cpu_workers_override=args.cpu_workers,
        numa_override=args.numa,
        ple_tier_override=ple_tier,
        adaptive_draft_thresh_override=args.adaptive_draft_thresh,
        draft_vocab_bpe_override=args.draft_vocab_bpe,
        gpu_vram_mib=gpu_vram_mib,
    )

    out_path = args.out or (ROOT / "artifacts" / "manifests" / target_triple / f"{args.profile}.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote manifest: {rel_or_abs(out_path)}")

    if args.write_config:
        cfg_path = write_kaze_edge_toml(
            manifest_out=out_path,
            kernels_dir=kernels_dir,
            profile_name=args.profile,
            profile_cfg=profile_cfg,
            machine_path=args.machine,
            checkpoint=args.checkpoint,
            draft_checkpoint=args.draft_checkpoint,
            kew_cache=args.kew_cache,
        )
        print(f"Wrote config:   {rel_or_abs(cfg_path)}")

    if not args.no_verify:
        kaze_edge = find_kaze_edge_bin(args.kaze_edge_bin)
        if kaze_edge is None:
            raise SystemExit(
                "Could not locate `kaze-edge` binary to verify manifest "
                "(pass `--kaze-edge-bin`, set `KAZE_EDGE_BIN`, add to `PATH`, or pass `--no-verify`)."
            )
        cmd = [str(kaze_edge), "verify", str(out_path), "--kernels", str(kernels_dir), "--json"]
        if args.kew_cache is not None:
            cmd.extend(["--kew-cache", str(args.kew_cache)])
        eff_machine = args.machine if (args.machine and args.machine.is_file()) else None
        if eff_machine is not None:
            cmd.extend(["--machine", str(eff_machine)])
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            raise SystemExit(f"`kaze-edge verify` failed:\n{proc.stdout}\n{proc.stderr}")
        print(f"Verified:       {proc.stdout.strip()}")


if __name__ == "__main__":
    main()
