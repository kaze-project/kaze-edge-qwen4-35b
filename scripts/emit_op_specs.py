#!/usr/bin/env python3
"""Emit 4-engine analytical `op_specs.json` (schema v1) for `system-roofline`.

Covers GPU VRAM, PCIe DMA/mailbox, CPU DRAM/compute, and NVMe I/O for every starter
operator in `scripts/gen.py` so roofline triage reports `0 NEEDS-SPEC`.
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


def load_toml(path: Path) -> dict[str, Any]:
    return tomllib.loads(path.read_text(encoding="utf-8"))


def build_base_ops(dim: int, num_layers: int) -> dict[str, dict[str, Any]]:
    """Analytical per-call 4-engine resource formulas for starter ops."""
    elem_b = 4  # f32 starter buffers
    return {
        "init_ram_weights": {
            "engine": "gpu",
            "op_class": "elementwise_write",
            "dtype": "f32",
            "is_fusable_glue": False,
            "l2_resident": False,
            "vram_bytes_read": 0,
            "vram_bytes_write": 0,
            "flops": num_layers * dim * 4,
            "pcie_bytes": num_layers * dim * elem_b,
            "cpu_dram_bytes": num_layers * dim * elem_b,
            "cpu_flops": 0,
            "nvme_bytes": 0,
        },
        "embed_step": {
            "engine": "gpu",
            "op_class": "elementwise_rw",
            "dtype": "f32",
            "is_fusable_glue": True,
            "l2_resident": False,
            "vram_bytes_read": "tokens * 12 + 8",
            "vram_bytes_write": f"tokens * {dim} * {elem_b} + 8",
            "flops": f"tokens * {dim} * 6",
            "pcie_bytes": 0,
            "cpu_dram_bytes": 0,
            "cpu_flops": 0,
            "nvme_bytes": 0,
        },
        "publish_layer": {
            "engine": "pcie",
            "op_class": "doorbell_publish",
            "dtype": "f32",
            "is_fusable_glue": False,
            "l2_resident": False,
            "vram_bytes_read": f"tokens * {dim} * {elem_b}",
            "vram_bytes_write": f"tokens * {dim} * {elem_b}",
            "flops": f"tokens * {dim}",
            "pcie_bytes": f"tokens * {dim} * {elem_b} + 16",
            "cpu_dram_bytes": f"tokens * {dim} * {elem_b} + 16",
            "cpu_flops": 0,
            "nvme_bytes": 0,
        },
        "shared_branch": {
            "engine": "gpu",
            "op_class": "elementwise_rw",
            "dtype": "f32",
            "is_fusable_glue": False,
            "l2_resident": False,
            "vram_bytes_read": f"tokens * {dim} * {elem_b}",
            "vram_bytes_write": f"tokens * {dim} * {elem_b}",
            "flops": f"tokens * {dim} * 2",
            "pcie_bytes": 0,
            "cpu_dram_bytes": 0,
            "cpu_flops": 0,
            "nvme_bytes": 0,
        },
        "wait_cpu_done": {
            "engine": "sync",
            "op_class": "memop_wait",
            "dtype": "u64",
            "is_fusable_glue": False,
            "l2_resident": False,
            "vram_bytes_read": 0,
            "vram_bytes_write": 0,
            "flops": 0,
            "pcie_bytes": 8,
            "cpu_dram_bytes": 0,
            "cpu_flops": 0,
            "nvme_bytes": 0,
        },
        "combine_layer": {
            "engine": "gpu",
            "op_class": "elementwise_rw",
            "dtype": "f32",
            "is_fusable_glue": True,
            "l2_resident": False,
            "vram_bytes_read": f"2 * tokens * {dim} * {elem_b}",
            "vram_bytes_write": f"tokens * {dim} * {elem_b}",
            "flops": f"tokens * {dim} * 2",
            "pcie_bytes": f"tokens * {dim} * {elem_b}",
            "cpu_dram_bytes": f"tokens * {dim} * {elem_b}",
            "cpu_flops": 0,
            "nvme_bytes": 0,
        },
        "copy_output": {
            "engine": "gpu",
            "op_class": "elementwise_rw",
            "dtype": "f32",
            "is_fusable_glue": True,
            "l2_resident": False,
            "vram_bytes_read": f"tokens * {dim} * {elem_b}",
            "vram_bytes_write": f"tokens * {dim} * {elem_b}",
            "flops": 0,
            "pcie_bytes": 0,
            "cpu_dram_bytes": 0,
            "cpu_flops": 0,
            "nvme_bytes": 0,
        },
        "cpu_example_op": {
            "engine": "cpu",
            "op_class": "cpu_vector_op",
            "dtype": "f32",
            "is_fusable_glue": False,
            "l2_resident": False,
            "vram_bytes_read": 0,
            "vram_bytes_write": 0,
            "flops": 0,
            "pcie_bytes": 0,
            "cpu_dram_bytes": f"(2 * tokens * {dim} + {dim}) * {elem_b}",
            "cpu_flops": f"tokens * {dim} * 2",
            "nvme_bytes": 0,
        },
    }


def eval_scenario_totals(dim: int, num_layers: int, rows: int, seqs: int) -> dict[str, dict[str, Any]]:
    """Exact per-scenario integer totals across all layers for one forward step."""
    tokens = rows * seqs
    elem_b = 4
    vec_b = tokens * dim * elem_b
    w_row_b = dim * elem_b

    return {
        "embed_step": {
            "engine": "gpu",
            "calls": 1,
            "vram_bytes_read": tokens * 12 + 8,
            "vram_bytes_write": vec_b + 8,
            "flops": tokens * dim * 6,
            "pcie_bytes": 0,
            "cpu_dram_bytes": 0,
            "cpu_flops": 0,
            "nvme_bytes": 0,
        },
        "publish_layer": {
            "engine": "pcie",
            "calls": num_layers,
            "vram_bytes_read": num_layers * vec_b,
            "vram_bytes_write": num_layers * vec_b,
            "flops": num_layers * tokens * dim,
            "pcie_bytes": num_layers * (vec_b + 16),
            "cpu_dram_bytes": num_layers * (vec_b + 16),
            "cpu_flops": 0,
            "nvme_bytes": 0,
        },
        "shared_branch": {
            "engine": "gpu",
            "calls": num_layers,
            "vram_bytes_read": num_layers * vec_b,
            "vram_bytes_write": num_layers * vec_b,
            "flops": num_layers * tokens * dim * 2,
            "pcie_bytes": 0,
            "cpu_dram_bytes": 0,
            "cpu_flops": 0,
            "nvme_bytes": 0,
        },
        "wait_cpu_done": {
            "engine": "sync",
            "calls": num_layers,
            "vram_bytes_read": 0,
            "vram_bytes_write": 0,
            "flops": 0,
            "pcie_bytes": num_layers * 8,
            "cpu_dram_bytes": 0,
            "cpu_flops": 0,
            "nvme_bytes": 0,
        },
        "combine_layer": {
            "engine": "gpu",
            "calls": num_layers,
            "vram_bytes_read": num_layers * 2 * vec_b,
            "vram_bytes_write": num_layers * vec_b,
            "flops": num_layers * tokens * dim * 2,
            "pcie_bytes": num_layers * vec_b,
            "cpu_dram_bytes": num_layers * vec_b,
            "cpu_flops": 0,
            "nvme_bytes": 0,
        },
        "copy_output": {
            "engine": "gpu",
            "calls": 1,
            "vram_bytes_read": vec_b,
            "vram_bytes_write": vec_b,
            "flops": 0,
            "pcie_bytes": 0,
            "cpu_dram_bytes": 0,
            "cpu_flops": 0,
            "nvme_bytes": 0,
        },
        "cpu_example_op": {
            "engine": "cpu",
            "calls": num_layers,
            "vram_bytes_read": 0,
            "vram_bytes_write": 0,
            "flops": 0,
            "pcie_bytes": 0,
            "cpu_dram_bytes": num_layers * (2 * vec_b + w_row_b),
            "cpu_flops": num_layers * tokens * dim * 2,
            "nvme_bytes": 0,
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Emit 4-engine op_specs.json (schema v1) for system-roofline.")
    ap.add_argument("--profile", default="default", help="Profile in model.toml (default: default)")
    ap.add_argument("--manifest", type=Path, default=None, help="Optional edge-1 manifest to cross-check op coverage")
    ap.add_argument("--workload", type=Path, default=ROOT / "workloads" / "serve.toml", help="Workload TOML with [[scenarios]]")
    ap.add_argument("--bench", type=Path, default=None, help="Optional kern-edge bench JSON output")
    ap.add_argument(
        "--out",
        type=Path,
        default=ROOT / ".kern-edge" / "optimize" / "op_specs.json",
        help="Output op_specs.json path",
    )
    args = ap.parse_args()

    model_cfg = load_toml(ROOT / "model.toml")
    profile_cfg = model_cfg.get("profiles", {}).get(args.profile, {})
    model_name = str(model_cfg.get("model", {}).get("name", "example-model"))
    dim = int(profile_cfg.get("dim", 1024))
    num_layers = int(profile_cfg.get("num_layers", 2))

    if args.manifest is not None and args.manifest.is_file():
        manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
        consts = manifest.get("constants", {})
        dim = int(consts.get("DIM", dim))
        num_layers = int(consts.get("NUM_LAYERS", num_layers))
    else:
        manifest = None

    ops = build_base_ops(dim=dim, num_layers=num_layers)
    by_scenario: dict[str, dict[str, Any]] = {}

    if args.bench is not None and args.bench.is_file():
        bench = json.loads(args.bench.read_text(encoding="utf-8"))
        for sc in bench.get("scenarios", []):
            name = str(sc["name"])
            rows = int(sc.get("rows", 1))
            seqs = int(sc.get("seqs", 1))
            by_scenario[name] = eval_scenario_totals(dim, num_layers, rows, seqs)
    elif args.workload is not None and args.workload.is_file():
        wcfg = load_toml(args.workload)
        for sc in wcfg.get("scenarios", []):
            name = str(sc["name"])
            rows = int(sc.get("rows", sc.get("tokens", 1)))
            seqs = int(sc.get("seqs", 1))
            by_scenario[name] = eval_scenario_totals(dim, num_layers, rows, seqs)

    if manifest is not None:
        manifest_ops = set(manifest.get("ops", {}).keys())
        missing = sorted(manifest_ops - set(ops.keys()))
        if missing:
            raise SystemExit(f"NEEDS-SPEC: manifest op(s) missing from op_specs.json: {', '.join(missing)}")

    scenarios_summary: dict[str, dict[str, int]] = {}
    for sc_name, sc_ops in by_scenario.items():
        scenarios_summary[sc_name] = {
            "vram_bytes_read": sum(int(v["vram_bytes_read"]) for v in sc_ops.values()),
            "vram_bytes_write": sum(int(v["vram_bytes_write"]) for v in sc_ops.values()),
            "flops": sum(int(v["flops"]) for v in sc_ops.values()),
            "pcie_bytes": sum(int(v["pcie_bytes"]) for v in sc_ops.values()),
            "cpu_dram_bytes": sum(int(v["cpu_dram_bytes"]) for v in sc_ops.values()),
            "cpu_flops": sum(int(v["cpu_flops"]) for v in sc_ops.values()),
            "nvme_bytes": sum(int(v["nvme_bytes"]) for v in sc_ops.values()),
        }

    doc = {
        "schema_version": 1,
        "model": model_name,
        "profile": args.profile,
        "engines": ["gpu", "pcie", "cpu", "nvme"],
        "constants": {
            "DIM": dim,
            "NUM_LAYERS": num_layers,
        },
        "scenarios": scenarios_summary,
        "ops": ops,
        "patterns": [],
        "by_scenario": by_scenario,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {args.out} ({len(ops)} ops, {len(by_scenario)} scenarios, 0 NEEDS-SPEC)")


if __name__ == "__main__":
    main()
