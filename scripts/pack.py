#!/usr/bin/env python3
"""Wrap `kaze-edge pack` and `kaze-edge verify --kew-cache` for 4096B-aligned `.kew` caches.

Supports selective tier packing (`--only-tier nvme_direct`), full packing (`--all`),
and post-`derive` layout caching (`--run-derive` with `--ram-budget` enforcement).
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]


def find_kaze_edge_bin(explicit: str) -> Path:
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
    raise SystemExit("Could not locate `kaze-edge` binary (set `KAZE_EDGE_BIN`, pass `--kaze-edge-bin`, or add to PATH).")


def default_nvme_dir() -> Path:
    env_dir = os.environ.get("KAZE_EDGE_SPILL_DIR", "").strip()
    if env_dir:
        return Path(env_dir)
    return Path(tempfile.gettempdir()) / "kaze-edge-spill"


def main() -> None:
    ap = argparse.ArgumentParser(description="Materialize and verify a local 4096B-aligned .kew cache.")
    ap.add_argument("--config", type=Path, default=None, help="Optional explicit kaze-edge.toml path")
    ap.add_argument("--target", default=None, help="Optional target profile name in kaze-edge.toml")
    ap.add_argument("--manifest", type=Path, default=None, help="Manifest JSON path (optional if set in kaze-edge.toml)")
    ap.add_argument("--weights", type=Path, default=None, help="HF .safetensors directory")
    ap.add_argument("--draft-weights", type=Path, default=None, help="Optional draft model weights directory")
    ap.add_argument("--kernels", type=Path, default=None, help="Compiled kernels directory (required for --run-derive)")
    ap.add_argument("--machine", type=Path, default=None, help="Optional machine.toml path")
    mode_group = ap.add_mutually_exclusive_group()
    mode_group.add_argument("--only-tier", default=None, help="Pack only buffers targeting this arena tier (e.g. nvme_direct)")
    mode_group.add_argument("--all", action="store_true", help="Pack all bound weight/source buffers")
    ap.add_argument("--run-derive", action="store_true", help="Execute derive:true programs on GPU and persist post-derive weights")
    ap.add_argument("--ram-budget", default=None, help="Host RAM budget enforced during --run-derive (e.g. 48G)")
    ap.add_argument("--nvme-dir", type=Path, default=None, help="NVMe spill scratch directory")
    ap.add_argument("--gpu", type=int, default=0, help="GPU index used when --run-derive is set")
    ap.add_argument("--out", type=Path, default=None, help="Output directory for .kew shards and index.json")
    ap.add_argument("--skip-verify", action="store_true", help="Skip post-pack `kaze-edge verify --kew-cache --json`")
    ap.add_argument("--kaze-edge-bin", default="", help="Optional path to `kaze-edge` binary")
    args = ap.parse_args()

    kaze_edge = find_kaze_edge_bin(args.kaze_edge_bin)
    nvme_dir = args.nvme_dir or default_nvme_dir()
    out_dir = args.out or (nvme_dir / "model-cache.kew")

    global_opts: list[str] = []
    if args.config is not None:
        global_opts.extend(["--config", str(args.config)])
    if args.target is not None:
        global_opts.extend(["--target", args.target])

    pack_cmd = [str(kaze_edge), *global_opts, "pack", "--out", str(out_dir)]
    if args.manifest is not None:
        pack_cmd.extend(["--manifest", str(args.manifest)])
    if args.weights is not None:
        pack_cmd.extend(["--weights", str(args.weights)])
    if args.draft_weights is not None:
        pack_cmd.extend(["--draft-weights", str(args.draft_weights)])
    if args.machine is not None:
        pack_cmd.extend(["--machine", str(args.machine)])
    if args.only_tier is not None:
        pack_cmd.extend(["--only-tier", args.only_tier])
    elif args.all:
        pack_cmd.append("--all")
    if args.run_derive:
        pack_cmd.append("--run-derive")
        pack_cmd.extend(["--gpu", str(args.gpu)])
        if args.kernels is not None:
            pack_cmd.extend(["--kernels", str(args.kernels)])
    if args.ram_budget is not None:
        pack_cmd.extend(["--ram-budget", args.ram_budget])
    pack_cmd.extend(["--nvme-dir", str(nvme_dir)])

    print("Running:", " ".join(pack_cmd))
    subprocess.run(pack_cmd, check=True)

    if not args.skip_verify:
        verify_cmd = [str(kaze_edge), *global_opts, "verify", "--kew-cache", str(out_dir), "--json"]
        if args.manifest is not None:
            verify_cmd.insert(len(global_opts) + 2, str(args.manifest))
        if args.weights is not None:
            verify_cmd.extend(["--weights", str(args.weights)])
        if args.draft_weights is not None:
            verify_cmd.extend(["--draft-weights", str(args.draft_weights)])
        if args.kernels is not None:
            verify_cmd.extend(["--kernels", str(args.kernels)])
        if args.machine is not None:
            verify_cmd.extend(["--machine", str(args.machine)])
        print("Verifying:", " ".join(verify_cmd))
        proc = subprocess.run(verify_cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            raise SystemExit(f"`kaze-edge verify --kew-cache` failed:\n{proc.stdout}\n{proc.stderr}")
        print(proc.stdout.strip())


if __name__ == "__main__":
    main()
