#!/usr/bin/env python3
"""Pure-CPU static integrity and lint gate for kern-edge model packages.

Checks:
  1. Valid TOML/JSON syntax and required fields in model.toml, precision.toml,
     kernels.toml, kern-edge.toml.example, and upstreams.json.
  2. Pinned upstream submodule commits and prebuilt artifact SHA-256 hashes.
  3. Workload TOML schema (`[[scenarios]]` matching `kern-edge bench`).
  4. `clang-format --dry-run --Werror` on `kernels/cpu/` and `kernels/cuda/`.
  5. `clang-tidy` (C11/C++17) on `kernels/cpu/` against `kern_edge_cpu_abi.h`.
  6. Python syntax compilation (`compileall`) across `scripts/` and `tests/`.
  7. `kern-edge verify --json` on any generated manifests under `artifacts/manifests/`.
"""

from __future__ import annotations

import argparse
import compileall
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from typing import Any

try:
    import tomllib
except ModuleNotFoundError:  # pragma: no cover - Python 3.10 fallback
    import tomli as tomllib  # type: ignore[no-redef]

ROOT = Path(__file__).resolve().parents[1]

ALLOWED_CONFIG_TOP_KEYS = {
    "default_target",
    "gpu",
    "machine",
    "nvme_dir",
    "kew_cache_dir",
    "kew_cache",
    "weights_dir",
    "weights",
    "tokenizer_dir",
    "tokenizer",
    "kernels_dir",
    "kernels",
    "ram_budget",
    "defaults",
    "targets",
}

ALLOWED_TARGET_KEYS = {
    "gpu",
    "manifest",
    "reference",
    "kernels",
    "kernels_dir",
    "weights",
    "weights_dir",
    "draft_weights",
    "kew_cache",
    "kew_cache_dir",
    "tokenizer",
    "tokenizer_dir",
    "machine",
    "workload",
    "nvme_dir",
    "ram_budget",
}

VALID_PHASES = {"prefill", "decode", "spec_decode"}


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def find_include_dir(explicit: str) -> Path | None:
    candidates: list[Path] = []
    if explicit:
        candidates.append(Path(explicit))
    env_inc = os.environ.get("KERN_EDGE_INCLUDE", "").strip()
    if env_inc:
        candidates.append(Path(env_inc))
    candidates.append(ROOT / "include")
    candidates.append(ROOT.parent / "kern-edge" / "include")
    for cand in candidates:
        if (cand / "kern_edge_cpu_abi.h").is_file():
            return cand.resolve()
    return None


def find_kern_edge_bin(explicit: str) -> Path | None:
    if explicit:
        p = Path(explicit)
        return p if p.is_file() else None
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
    return None


def validate_workloads(errors: list[str]) -> None:
    wdir = ROOT / "workloads"
    if not wdir.is_dir():
        errors.append("missing workloads/ directory")
        return
    toml_files = sorted(wdir.glob("*.toml"))
    if not toml_files:
        errors.append("no workload *.toml files found under workloads/")
        return
    for wf in toml_files:
        rel = wf.relative_to(ROOT)
        try:
            doc = tomllib.loads(wf.read_text(encoding="utf-8"))
        except Exception as exc:
            errors.append(f"invalid TOML in {rel}: {exc}")
            continue
        scenarios = doc.get("scenarios")
        if not isinstance(scenarios, list) or not scenarios:
            errors.append(f"{rel}: missing non-empty `[[scenarios]]` array")
            continue
        for idx, sc in enumerate(scenarios):
            if not isinstance(sc, dict):
                errors.append(f"{rel}: scenario #{idx} must be a table")
                continue
            name = sc.get("name")
            if not isinstance(name, str) or not name.strip():
                errors.append(f"{rel}: scenario #{idx} missing non-empty `name`")
            phase = sc.get("phase")
            if phase not in VALID_PHASES:
                errors.append(
                    f"{rel}: scenario #{idx} (`{name}`) has invalid phase `{phase}` "
                    f"(expected one of {sorted(VALID_PHASES)})"
                )
            rows = sc.get("rows", sc.get("tokens"))
            if not isinstance(rows, int) or rows < 1:
                errors.append(f"{rel}: scenario #{idx} (`{name}`) must define positive integer `rows` or `tokens`")
            for field in ("seqs", "context"):
                val = sc.get(field)
                if not isinstance(val, int) or val < 1:
                    errors.append(f"{rel}: scenario #{idx} (`{name}`) must define positive integer `{field}`")
            weight = sc.get("weight")
            if not isinstance(weight, (int, float)) or weight <= 0:
                errors.append(f"{rel}: scenario #{idx} (`{name}`) must define positive numeric `weight`")
            for opt_field, min_val in (("warmup", 0), ("iters", 1)):
                if opt_field in sc and (not isinstance(sc[opt_field], int) or sc[opt_field] < min_val):
                    errors.append(
                        f"{rel}: scenario #{idx} (`{name}`) `{opt_field}` must be integer >= {min_val}"
                    )


def validate_example_config(errors: list[str]) -> None:
    p = ROOT / "kern-edge.toml.example"
    if not p.is_file():
        errors.append("missing kern-edge.toml.example")
        return
    try:
        doc = tomllib.loads(p.read_text(encoding="utf-8"))
    except Exception as exc:
        errors.append(f"invalid TOML in kern-edge.toml.example: {exc}")
        return
    unknown_top = set(doc.keys()) - ALLOWED_CONFIG_TOP_KEYS
    if unknown_top:
        errors.append(f"kern-edge.toml.example has unknown top-level key(s): {sorted(unknown_top)}")
    defaults = doc.get("defaults")
    if isinstance(defaults, dict):
        unknown_def = set(defaults.keys()) - ALLOWED_TARGET_KEYS
        if unknown_def:
            errors.append(f"kern-edge.toml.example [defaults] has unknown key(s): {sorted(unknown_def)}")
    targets = doc.get("targets", {})
    if isinstance(targets, dict):
        for tname, tcfg in targets.items():
            if not isinstance(tcfg, dict):
                errors.append(f"kern-edge.toml.example [targets.{tname}] must be a table")
                continue
            unknown_t = set(tcfg.keys()) - ALLOWED_TARGET_KEYS
            if unknown_t:
                errors.append(f"kern-edge.toml.example [targets.{tname}] has unknown key(s): {sorted(unknown_t)}")


def run_clang_checks(errors: list[str], strict_lint: bool, include_dir: Path | None) -> None:
    cpu_sources = sorted(
        list((ROOT / "kernels" / "cpu").glob("*.c"))
        + list((ROOT / "kernels" / "cpu").glob("*.cpp"))
        + list((ROOT / "kernels" / "cpu").glob("*.h"))
        + list((ROOT / "kernels" / "cpu").glob("*.hpp"))
    )
    cuda_sources = sorted(
        list((ROOT / "kernels" / "cuda").glob("*.cu"))
        + list((ROOT / "kernels" / "cuda").glob("*.cuh"))
    )

    fmt_targets = cpu_sources + cuda_sources
    clang_format = shutil.which("clang-format")
    if fmt_targets:
        if clang_format:
            proc = subprocess.run(
                [clang_format, "--dry-run", "--Werror", *[str(p) for p in fmt_targets]],
                cwd=ROOT,
                capture_output=True,
                text=True,
            )
            if proc.returncode != 0:
                errors.append(f"clang-format failed:\n{proc.stderr.strip()}")
        elif strict_lint:
            errors.append("`clang-format` not found on PATH (--strict-lint)")

    tidy_targets = [p for p in cpu_sources if p.suffix in {".c", ".cpp"}]
    clang_tidy = shutil.which("clang-tidy")
    if tidy_targets:
        if clang_tidy and include_dir is not None:
            for src in tidy_targets:
                std_flag = "-std=c++17" if src.suffix == ".cpp" else "-std=c11"
                proc = subprocess.run(
                    [clang_tidy, str(src), "--", std_flag, f"-I{include_dir}"],
                    cwd=ROOT,
                    capture_output=True,
                    text=True,
                )
                if proc.returncode != 0:
                    errors.append(
                        f"clang-tidy failed on {src.relative_to(ROOT)}:\n"
                        f"{proc.stdout.strip()}\n{proc.stderr.strip()}"
                    )
        elif strict_lint:
            if not clang_tidy:
                errors.append("`clang-tidy` not found on PATH (--strict-lint)")
            if include_dir is None:
                errors.append("`kern_edge_cpu_abi.h` not found for clang-tidy (--strict-lint)")


def main() -> None:
    ap = argparse.ArgumentParser(description="Pure-CPU static checks for kern-edge model repo.")
    ap.add_argument("--strict-lint", action="store_true", help="Fail if clang-format/clang-tidy tools are missing")
    ap.add_argument("--include-dir", default="", help="Directory containing kern_edge_cpu_abi.h")
    ap.add_argument("--kern-edge-bin", default="", help="Optional path to `kern-edge` binary")
    ap.add_argument("--machine", type=Path, default=None, help="Optional machine.toml passed to kern-edge verify")
    args = ap.parse_args()

    errors: list[str] = []

    parsed_toml: dict[str, dict[str, Any]] = {}
    for rel in ("model.toml", "precision.toml", "kernels.toml"):
        p = ROOT / rel
        if not p.is_file():
            errors.append(f"missing required config: {rel}")
            continue
        try:
            parsed_toml[rel] = tomllib.loads(p.read_text(encoding="utf-8"))
        except Exception as exc:
            errors.append(f"invalid TOML in {rel}: {exc}")

    # Validate kernel source files declared in kernels.toml
    kcfg = parsed_toml.get("kernels.toml", {})
    for section in ("cuda_kernels", "cpu_kernels"):
        for mod_name, spec in kcfg.get(section, {}).items():
            src = spec.get("source")
            if not src or not (ROOT / src).is_file():
                errors.append(f"kernels.toml [{section}.{mod_name}]: missing source file `{src}`")

    # Validate upstreams.json provenance & original_sha256 if non-empty
    upstreams_path = ROOT / "upstreams.json"
    if not upstreams_path.is_file():
        errors.append("missing upstreams.json")
    else:
        try:
            upstreams = json.loads(upstreams_path.read_text(encoding="utf-8"))
            if not isinstance(upstreams, dict):
                errors.append("upstreams.json must be a JSON object")
            else:
                for rel_file, meta in upstreams.items():
                    fp = ROOT / rel_file
                    if not fp.is_file():
                        errors.append(f"upstreams.json references missing file `{rel_file}`")
                        continue
                    if isinstance(meta, dict):
                        orig_sha = meta.get("original_sha256", "")
                        if orig_sha and not meta.get("adaptation"):
                            actual = sha256_file(fp)
                            if actual != orig_sha:
                                errors.append(
                                    f"upstreams.json `{rel_file}` SHA-256 differs from original_sha256 "
                                    "without an `adaptation` note"
                                )
        except Exception as exc:
            errors.append(f"invalid upstreams.json: {exc}")

    # Validate pinned git submodules and prebuilt artifacts
    for name, info in kcfg.get("upstreams", {}).items():
        rel = info.get("path")
        rev = info.get("revision")
        if rel and rev:
            repo = ROOT / rel
            if not repo.exists():
                errors.append(f"missing upstream submodule `{name}` at `{rel}`")
            else:
                actual = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()
                if actual != rev:
                    errors.append(f"submodule `{name}` at {actual}, expected {rev}")

    for name, info in kcfg.get("prebuilt", {}).items():
        p = ROOT / info.get("path", "")
        if not p.is_file():
            errors.append(f"missing prebuilt artifact `{name}`: {info.get('path')}")
        elif info.get("sha256") and sha256_file(p) != info["sha256"]:
            errors.append(f"prebuilt artifact `{name}` SHA-256 mismatch")

    validate_workloads(errors)
    validate_example_config(errors)
    run_clang_checks(errors, args.strict_lint, find_include_dir(args.include_dir))

    # Python bytecode syntax check across scripts/ and tests/
    for sub in ("scripts", "tests"):
        target_dir = ROOT / sub
        if target_dir.is_dir():
            ok = compileall.compile_dir(str(target_dir), quiet=1, force=False)
            if not ok:
                errors.append(f"python compileall failed under {sub}/")

    # Verify any generated manifests under artifacts/manifests/
    manifests_dir = ROOT / "artifacts" / "manifests"
    if manifests_dir.is_dir():
        manifests = sorted(manifests_dir.rglob("*.json"))
        if manifests:
            kern_edge = find_kern_edge_bin(args.kern_edge_bin)
            if kern_edge is None:
                errors.append("generated manifests exist under artifacts/manifests/ but `kern-edge` binary was not found")
            else:
                local_targets: set[str] = set()
                local_cfg = ROOT / "kern-edge.toml"
                if local_cfg.is_file():
                    try:
                        local_targets = set(tomllib.loads(local_cfg.read_text(encoding="utf-8")).get("targets", {}).keys())
                    except Exception:
                        local_targets = set()
                for mf in manifests:
                    triple_dir = mf.parent.name
                    kdir = ROOT / "artifacts" / "kernels" / triple_dir
                    cmd = [str(kern_edge), "verify", str(mf), "--json"]
                    if mf.stem in local_targets:
                        cmd.extend(["--target", mf.stem])
                    if kdir.is_dir():
                        cmd.extend(["--kernels", str(kdir)])
                    if args.machine and args.machine.is_file():
                        cmd.extend(["--machine", str(args.machine)])
                    proc = subprocess.run(cmd, capture_output=True, text=True)
                    if proc.returncode != 0:
                        errors.append(
                            f"kern-edge verify failed on {mf.relative_to(ROOT)}:\n"
                            f"{proc.stdout.strip()}\n{proc.stderr.strip()}"
                        )

    if errors:
        for err in errors:
            print(f"ERROR: {err}", file=sys.stderr)
        raise SystemExit(1)

    print("check.py: OK")


if __name__ == "__main__":
    main()
