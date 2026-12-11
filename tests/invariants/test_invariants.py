#!/usr/bin/env python3
"""L1 reference-free runtime invariants wrapper calling `kern-edge test invariants --json`.

Enforces exit code 0 with 0 failed and 0 skipped invariants:
  - Eager == CUDA Graph replay invariance
  - Single-chunk == multi-chunk prefill invariance
  - Forced LRU cache eviction invariance
  - Elastic VMM shrink/regrow invariance
  - Optional `--check-ram-budget-overflow` NVMe weight overflow invariance
  - Optional `--check-spill-odirect` zero-double-buffer O_DIRECT spill cost check
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]


def find_kern_edge_bin(explicit: str = "") -> Path:
    if explicit:
        p = Path(explicit)
        if not p.is_file():
            raise SystemExit(f"`--kern-edge-bin` not found: {explicit}")
        return p
    env_bin = os.environ.get("KERN_EDGE_BIN", "").strip()
    if env_bin:
        p = Path(env_bin)
        if p.is_file():
            return p
    found = shutil.which("kern-edge")
    if found:
        return Path(found)
    sibling = ROOT.parent / "kern-edge" / "target" / "release" / "kern-edge"
    if sibling.is_file():
        return sibling
    raise SystemExit("Could not locate `kern-edge` binary (set `KERN_EDGE_BIN`, pass `--kern-edge-bin`, or add to PATH).")


def run_invariants(argv: list[str] | None = None) -> dict:
    ap = argparse.ArgumentParser(description="Run `kern-edge test invariants --json` and enforce 0 fail / 0 skip.")
    ap.add_argument("--config", type=Path, default=None, help="Optional explicit kern-edge.toml path")
    ap.add_argument("--target", default=None, help="Optional target name in kern-edge.toml")
    ap.add_argument("--manifest", type=Path, default=None, help="Manifest JSON path")
    ap.add_argument("--kernels", type=Path, default=None, help="Compiled kernels directory")
    ap.add_argument("--weights", type=Path, default=None, help="Optional weights directory")
    ap.add_argument("--draft-weights", type=Path, default=None, help="Optional draft weights directory")
    ap.add_argument("--kew-cache", type=Path, default=None, help="Optional .kew cache directory")
    ap.add_argument("--machine", type=Path, default=None, help="Optional machine.toml path")
    ap.add_argument("--gpu", type=int, default=None, help="CUDA device index")
    ap.add_argument("--ram-budget", default=None, help="Optional host RAM budget (e.g. 48G)")
    ap.add_argument("--nvme-dir", type=Path, default=None, help="Optional NVMe spill directory")
    ap.add_argument("--tokens", default=None, help="Comma-separated prompt token IDs")
    ap.add_argument("--cos-tol", type=float, default=None, help="Minimum cosine similarity threshold")
    ap.add_argument("--kl-tol", type=float, default=None, help="Maximum symmetric KL divergence threshold")
    ap.add_argument(
        "--check-ram-budget-overflow",
        action="store_true",
        help="Verify logits invariance across --ram-budget NVMe weight overflow",
    )
    ap.add_argument(
        "--check-spill-odirect",
        action="store_true",
        help="Measure O_DIRECT SpillCost admissibility",
    )
    ap.add_argument("--kern-edge-bin", default="", help="Optional path to `kern-edge` binary")
    args = ap.parse_args(argv)

    kern_edge = find_kern_edge_bin(args.kern_edge_bin)
    cmd: list[str] = [str(kern_edge)]
    if args.config is not None:
        cmd.extend(["--config", str(args.config)])
    if args.target is not None:
        cmd.extend(["--target", args.target])
    cmd.extend(["test", "invariants", "--json"])

    opt_pairs = [
        ("--manifest", args.manifest),
        ("--kernels", args.kernels),
        ("--weights", args.weights),
        ("--draft-weights", args.draft_weights),
        ("--kew-cache", args.kew_cache),
        ("--machine", args.machine),
        ("--gpu", args.gpu),
        ("--ram-budget", args.ram_budget),
        ("--nvme-dir", args.nvme_dir),
        ("--tokens", args.tokens),
        ("--cos-tol", args.cos_tol),
        ("--kl-tol", args.kl_tol),
    ]
    for flag, val in opt_pairs:
        if val is not None:
            cmd.extend([flag, str(val)])
    if args.check_ram_budget_overflow:
        cmd.append("--check-ram-budget-overflow")
    if args.check_spill_odirect:
        cmd.append("--check-spill-odirect")

    proc = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    raw = proc.stdout.strip()
    try:
        report = json.loads(raw) if raw else {}
    except json.JSONDecodeError as exc:
        raise AssertionError(
            f"`kern-edge test invariants --json` emitted non-JSON output (rc={proc.returncode}):\n"
            f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
        ) from exc

    results = report.get("results", report.get("invariants", []))
    failed = [r for r in results if str(r.get("status", "")).lower() == "fail"]
    skipped = [r for r in results if str(r.get("status", "")).lower() == "skipped"]

    if proc.returncode != 0 or failed or skipped:
        raise AssertionError(
            f"L1 invariants gate failed (rc={proc.returncode}, failed={len(failed)}, skipped={len(skipped)}):\n"
            f"{json.dumps(report, indent=2)}\n{proc.stderr}"
        )
    return report


def test_runtime_invariants() -> None:
    """Pytest entry point running L1 invariants via workspace `kern-edge.toml`."""
    run_invariants([])


def main() -> None:
    report = run_invariants(sys.argv[1:])
    print(json.dumps(report, indent=2))
    print("L1 invariants: PASS (0 failed, 0 skipped)")


if __name__ == "__main__":
    main()
