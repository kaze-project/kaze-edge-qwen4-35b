#!/usr/bin/env python3
"""Incremental, reproducible dual-target AOT builder for kern-edge model packages.

Reads `kernels.toml` and builds:
  - CUDA `.cu` modules -> reproducible `.cubin` via two-stage PTX `.file`-prefix stripping,
    `cuobjdump -res-usage`, entry verification, and per-arch forbidden-SASS checks.
  - Host C/C++ `cpu_cabi` modules -> `.so` linked against `<kern_edge_cpu_abi.h>`,
    with mandatory `nm -D` symbol checks (`kern_edge_cpu_abi_version` + declared entries)
    and per-ISA `objdump -d` forbidden-instruction checks.

Outputs:
  - `build/<gpu_arch>-<cpu_isa>/build_index.json`
  - `artifacts/kernels/<gpu_arch>-<cpu_isa>/<module>.{cubin,so}`
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
from typing import Any

try:
    import tomllib
except ModuleNotFoundError:  # pragma: no cover - Python 3.10 fallback
    import tomli as tomllib  # type: ignore[no-redef]

ROOT = Path(__file__).resolve().parents[1]

SUPPORTED_CPU_ISAS = {
    "scalar",
    "avx2",
    "avx_vnni",
    "avx512",
    "avx512_vnni",
    "avx512_bf16",
    "amx",
    "neon",
    "bf16",
    "i8mm",
    "sve",
    "sve2",
}


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    return sha256_bytes(path.read_bytes())


def load_toml(path: Path) -> dict[str, Any]:
    return tomllib.loads(path.read_text(encoding="utf-8"))


def detect_cuda_arch(gpu_index: int) -> str:
    env_arch = os.environ.get("KERN_EDGE_CUDA_ARCH", "").strip()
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
            f"Failed to auto-detect CUDA compute capability for GPU {gpu_index} via `nvidia-smi` ({exc}); "
            "pass `--arch sm_XX`, `--machine machine.toml`, or set `KERN_EDGE_CUDA_ARCH=sm_XX`."
        ) from exc

    first = out.splitlines()[0].strip() if out else ""
    if (
        not first
        or first.upper() in {"[N/A]", "N/A", "[NOT SUPPORTED]", "NOT SUPPORTED"}
        or "." not in first
    ):
        raise SystemExit(
            f"`nvidia-smi` returned unsupported compute capability `{first or '<empty>'}` for GPU {gpu_index} "
            "(common on Tegra/UMA hosts); pass `--arch sm_XX`, `--machine machine.toml`, "
            "or set `KERN_EDGE_CUDA_ARCH=sm_XX`."
        )
    major, minor = first.split(".", 1)
    if not (major.isdigit() and minor.isdigit()):
        raise SystemExit(
            f"Could not parse compute capability `{first}` from `nvidia-smi` for GPU {gpu_index}; "
            "pass `--arch sm_XX` or set `KERN_EDGE_CUDA_ARCH=sm_XX`."
        )
    return f"sm_{major}{minor}"


def detect_cpu_isa() -> str:
    env_isa = os.environ.get("KERN_EDGE_CPU_ISA", "").strip()
    if env_isa:
        return env_isa

    arch = platform.machine().lower()
    cpuinfo_path = Path("/proc/cpuinfo")
    if not cpuinfo_path.is_file():
        return "scalar"
    text = cpuinfo_path.read_text(encoding="utf-8", errors="ignore")

    if arch in {"x86_64", "amd64"}:
        flags: set[str] = set()
        for line in text.splitlines():
            if line.startswith("flags") and ":" in line:
                flags = set(line.split(":", 1)[1].split())
                break
        if "amx_tile" in flags and "amx_bf16" in flags:
            return "amx"
        if "avx512_bf16" in flags:
            return "avx512_bf16"
        if "avx512_vnni" in flags:
            return "avx512_vnni"
        if "avx512f" in flags:
            return "avx512"
        if "avx_vnni" in flags:
            return "avx_vnni"
        if "avx2" in flags:
            return "avx2"
        return "scalar"

    if arch in {"aarch64", "arm64"}:
        features: set[str] = set()
        for line in text.splitlines():
            if line.startswith("Features") and ":" in line:
                features = set(line.split(":", 1)[1].split())
                break
        if "sve2" in features:
            return "sve2"
        if "sve" in features:
            return "sve"
        if "i8mm" in features:
            return "i8mm"
        if "bf16" in features:
            return "bf16"
        if "asimd" in features or "neon" in features:
            return "neon"
        return "scalar"

    return "scalar"


def resolve_targets(
    machine_path: Path | None,
    arch_arg: str,
    cpu_isa_arg: str,
    gpu_index: int,
) -> tuple[str, str]:
    machine_cfg: dict[str, Any] = {}
    if machine_path is not None:
        if not machine_path.is_file():
            raise SystemExit(f"Machine config not found: {machine_path}")
        machine_cfg = load_toml(machine_path)
    elif (ROOT / "machine.toml").is_file():
        machine_cfg = load_toml(ROOT / "machine.toml")

    model_targets: dict[str, Any] = {}
    model_toml = ROOT / "model.toml"
    if model_toml.is_file():
        model_targets = load_toml(model_toml).get("targets", {})

    gpu_arch = (
        arch_arg.strip()
        or str(machine_cfg.get("gpu", {}).get("sm", "")).strip()
        or str(model_targets.get("default_gpu_arch", "")).strip()
        or detect_cuda_arch(gpu_index)
    )
    cpu_isa = (
        cpu_isa_arg.strip()
        or str(machine_cfg.get("host", {}).get("isa", "")).strip()
        or str(model_targets.get("default_cpu_isa", "")).strip()
        or detect_cpu_isa()
    )

    if cpu_isa not in SUPPORTED_CPU_ISAS:
        raise SystemExit(
            f"Unsupported CPU ISA `{cpu_isa}` (expected one of: {', '.join(sorted(SUPPORTED_CPU_ISAS))})."
        )
    return gpu_arch, cpu_isa


def resolve_include_dir(explicit: str) -> Path:
    candidates: list[Path] = []
    if explicit:
        candidates.append(Path(explicit))
    env_inc = os.environ.get("KERN_EDGE_INCLUDE", "").strip()
    if env_inc:
        candidates.append(Path(env_inc))
    candidates.append(ROOT / "include")
    candidates.append(ROOT.parent / "kern-edge" / "include")

    for cand in candidates:
        hdr = cand / "kern_edge_cpu_abi.h"
        if hdr.is_file():
            return cand.resolve()

    searched = ", ".join(str(c) for c in candidates)
    raise SystemExit(
        f"Could not locate `kern_edge_cpu_abi.h` (searched: {searched}). "
        "Pass `--include-dir <path>` or set `KERN_EDGE_INCLUDE`."
    )


def verify_abi_header(include_dir: Path, expected_abi: int) -> None:
    hdr = include_dir / "kern_edge_cpu_abi.h"
    text = hdr.read_text(encoding="utf-8")
    m = re.search(r"#define\s+KERN_EDGE_CPU_ABI_VERSION\s+(\d+)u?", text)
    if not m:
        raise SystemExit(f"Could not parse KERN_EDGE_CPU_ABI_VERSION in {hdr}")
    found = int(m.group(1))
    if found != expected_abi:
        raise SystemExit(
            f"CPU ABI version mismatch: kernels.toml expects {expected_abi}, "
            f"but {hdr} defines {found}."
        )


def find_tool(name: str, env_var: str = "", cuda_tool: bool = False) -> str:
    if env_var:
        override = os.environ.get(env_var, "").strip()
        if override:
            return override
    if cuda_tool:
        cuda_home = os.environ.get("CUDA_HOME", "").strip()
        if cuda_home:
            cand = Path(cuda_home) / "bin" / name
            if cand.is_file() and os.access(cand, os.X_OK):
                return str(cand)
    found = shutil.which(name)
    if found:
        return found
    if cuda_tool:
        fallback = Path("/usr/local/cuda/bin") / name
        if fallback.is_file() and os.access(fallback, os.X_OK):
            return str(fallback)
    raise SystemExit(f"Required tool `{name}` not found on PATH.")


def check_upstreams(cfg: dict[str, Any]) -> None:
    for name, info in cfg.get("upstreams", {}).items():
        rev = info.get("revision")
        rel = info.get("path")
        if not rev or not rel:
            continue
        repo = ROOT / rel
        if not repo.exists():
            raise SystemExit(f"Missing upstream submodule `{name}` at `{rel}`.")
        actual = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=repo, text=True
        ).strip()
        if actual != rev:
            raise SystemExit(
                f"Upstream `{name}` revision mismatch: expected {rev}, got {actual}."
            )


def input_fingerprint(
    target_tag: str,
    source_path: Path,
    cmd: list[str],
    extra_files: list[Path],
) -> str:
    h = hashlib.sha256()
    h.update(target_tag.encode("utf-8"))
    h.update("\0".join(cmd).encode("utf-8"))
    h.update(source_path.read_bytes())
    for p in sorted(set(extra_files)):
        if p.is_file():
            h.update(str(p).encode("utf-8"))
            h.update(p.read_bytes())
    kernels_dir = ROOT / "kernels"
    if kernels_dir.is_dir():
        for hdr in sorted(
            list(kernels_dir.rglob("*.h"))
            + list(kernels_dir.rglob("*.hpp"))
            + list(kernels_dir.rglob("*.cuh"))
        ):
            h.update(str(hdr.relative_to(ROOT)).encode("utf-8"))
            h.update(hdr.read_bytes())
    return h.hexdigest()


def inspect_cubin(cubin_path: Path, cuobjdump: str) -> dict[str, dict[str, int]]:
    proc = subprocess.run(
        [cuobjdump, "-res-usage", str(cubin_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"`{cuobjdump} -res-usage {cubin_path}` failed:\n{proc.stderr}"
        )
    entries: dict[str, dict[str, int]] = {}
    cur: str | None = None
    for line in proc.stdout.splitlines():
        m = re.match(r"\s*Function\s+([^\s:]+)\s*:", line)
        if m:
            cur = m.group(1)
            entries[cur] = {}
            continue
        if cur is not None:
            for key, pat in (
                ("registers", r"REG:(\d+)"),
                ("stack_bytes", r"STACK:(\d+)"),
                ("shared_bytes", r"SHARED:(\d+)"),
                ("local_bytes", r"LOCAL:(\d+)"),
            ):
                rm = re.search(pat, line)
                if rm:
                    entries[cur][key] = int(rm.group(1))
    return entries


def check_forbidden_sass(
    cubin_path: Path,
    cuobjdump: str,
    patterns: list[str],
    mod_name: str,
    arch: str,
) -> None:
    if not patterns:
        return
    proc = subprocess.run(
        [cuobjdump, "-sass", str(cubin_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"`{cuobjdump} -sass {cubin_path}` failed:\n{proc.stderr}")
    for pat in patterns:
        m = re.search(pat, proc.stdout)
        if m:
            raise RuntimeError(
                f"Forbidden SASS instruction matching `{pat}` (`{m.group(0)}`) "
                f"found in CUDA module `{mod_name}` for {arch}."
            )


def check_cpu_symbols(so_path: Path, nm: str, required_entries: list[str], mod_name: str) -> list[str]:
    proc = subprocess.run(
        [nm, "-D", "--defined-only", str(so_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"`{nm} -D --defined-only {so_path}` failed:\n{proc.stderr}")

    exported: set[str] = set()
    for line in proc.stdout.splitlines():
        parts = line.split()
        if len(parts) >= 3 and parts[1] in {"T", "W"}:
            exported.add(parts[2].split("@", 1)[0])

    mandatory = ["kern_edge_cpu_abi_version", *required_entries]
    missing = [sym for sym in mandatory if sym not in exported]
    if missing:
        raise RuntimeError(
            f"CPU module `{mod_name}` ({so_path.name}) is missing required exported symbol(s): "
            f"{', '.join(missing)}"
        )
    return sorted(exported)


def check_forbidden_cpu_isa(
    so_path: Path,
    objdump: str,
    patterns: list[str],
    mod_name: str,
    cpu_isa: str,
) -> None:
    if not patterns:
        return
    proc = subprocess.run(
        [objdump, "-d", str(so_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"`{objdump} -d {so_path}` failed:\n{proc.stderr}")
    for pat in patterns:
        m = re.search(pat, proc.stdout)
        if m:
            raise RuntimeError(
                f"Forbidden CPU instruction matching `{pat}` (`{m.group(0)}`) "
                f"found in CPU module `{mod_name}` for ISA `{cpu_isa}`."
            )


def stage_binary(src: Path, dst: Path, digest: str) -> Path:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if not dst.is_file() or sha256_file(dst) != digest:
        shutil.copyfile(src, dst)
    return dst


def build_cuda_module(
    name: str,
    spec: dict[str, Any],
    cfg: dict[str, Any],
    arch: str,
    nvcc: str,
    cuobjdump: str,
    build_dir: Path,
    artifacts_dir: Path,
    prev_index: dict[str, Any],
    force: bool,
) -> tuple[str, dict[str, Any]]:
    rel_src = str(spec["source"])
    src_path = ROOT / rel_src
    if not src_path.is_file():
        raise FileNotFoundError(f"Missing CUDA kernel source: {rel_src}")

    cuda_flags_cfg = cfg.get("cuda_flags", {})
    flags = list(cuda_flags_cfg.get("common", ["-std=c++17", "-O3", "-lineinfo"]))
    flags.extend(cuda_flags_cfg.get("arch_overrides", {}).get(arch, []))
    flags.extend(spec.get("extra_flags", []))
    for define in spec.get("defines", []):
        flags.append(f"-D{define}")

    inc_flags: list[str] = []
    for inc in spec.get("includes", []):
        inc_flags.append(f"-I{inc}")

    out_ptx = build_dir / f"{name}.ptx"
    out_cubin = build_dir / f"{name}.cubin"
    ptxas_log = build_dir / f"{name}.ptxas.log"
    staged_path = artifacts_dir / f"{name}.cubin"

    ptx_cmd = [
        nvcc,
        *flags,
        f"-arch={arch}",
        "-ptx",
        "-Xcicc",
        f"--orig_src_path_name,{rel_src}",
        *inc_flags,
        "-o",
        str(out_ptx.relative_to(ROOT)),
        rel_src,
    ]
    asm_flags: list[str] = []
    i = 0
    while i < len(flags):
        fl = flags[i]
        if fl in ("-lineinfo", "-G") or fl.startswith(("-O", "--maxrregcount", "-maxrregcount")):
            asm_flags.append(fl)
        elif fl in ("-Xptxas", "--ptxas-options") and i + 1 < len(flags):
            asm_flags.extend([fl, flags[i + 1]])
            i += 1
        elif fl.startswith(("-Xptxas=", "--ptxas-options=")):
            asm_flags.append(fl)
        i += 1

    cubin_cmd = [
        nvcc,
        *asm_flags,
        f"-arch={arch}",
        "-cubin",
        "-Xptxas=-v",
        "-o",
        str(out_cubin.relative_to(ROOT)),
        str(out_ptx.relative_to(ROOT)),
    ]

    fp = input_fingerprint(f"cuda:{arch}", src_path, ptx_cmd + cubin_cmd, [])
    prev = prev_index.get(name)
    if (
        not force
        and prev
        and prev.get("fingerprint") == fp
        and out_cubin.is_file()
        and sha256_file(out_cubin) == prev.get("sha256")
    ):
        stage_binary(out_cubin, staged_path, prev["sha256"])
        rec = dict(prev)
        rec["artifact"] = str(staged_path.relative_to(ROOT))
        return name, rec

    proc1 = subprocess.run(ptx_cmd, cwd=ROOT, capture_output=True, text=True)
    if proc1.returncode != 0:
        ptxas_log.write_text(proc1.stderr, encoding="utf-8")
        raise RuntimeError(f"nvcc -ptx failed for `{name}`:\n{proc1.stdout}\n{proc1.stderr}")

    # Strip absolute repo-root prefix from PTX `.file` directives so `-lineinfo`
    # cubin hashes remain independent of clone or worktree location.
    root_prefix = str(ROOT.resolve()) + "/"
    ptx_text = out_ptx.read_text(encoding="utf-8", errors="surrogateescape")
    ptx_clean = re.sub(
        r'^([ \t]*\.file[ \t]+\d+[ \t]+")' + re.escape(root_prefix),
        r"\1",
        ptx_text,
        flags=re.MULTILINE,
    )
    if ptx_clean != ptx_text:
        out_ptx.write_text(ptx_clean, encoding="utf-8", errors="surrogateescape")

    proc2 = subprocess.run(cubin_cmd, cwd=ROOT, capture_output=True, text=True)
    ptxas_log.write_text(proc1.stderr + proc2.stderr, encoding="utf-8")
    if proc2.returncode != 0:
        raise RuntimeError(f"nvcc -cubin failed for `{name}`:\n{proc2.stdout}\n{proc2.stderr}")

    resources = inspect_cubin(out_cubin, cuobjdump)
    declared_entries = list(spec.get("entries", []))
    missing_entries = [e for e in declared_entries if e not in resources]
    if missing_entries:
        raise RuntimeError(
            f"CUDA module `{name}` ({arch}) missing declared kernel entry symbol(s): "
            f"{', '.join(missing_entries)} (found: {', '.join(sorted(resources))})"
        )

    forbidden_sass = list(cuda_flags_cfg.get("forbidden_sass", {}).get(arch, []))
    forbidden_sass.extend(spec.get("forbidden_sass", []))
    check_forbidden_sass(out_cubin, cuobjdump, forbidden_sass, name, arch)

    digest = sha256_file(out_cubin)
    stage_binary(out_cubin, staged_path, digest)
    record = {
        "target": "cubin",
        "arch": arch,
        "source": rel_src,
        "artifact_filename": staged_path.name,
        "artifact": str(staged_path.relative_to(ROOT)),
        "build_output": str(out_cubin.relative_to(ROOT)),
        "ptxas_log": str(ptxas_log.relative_to(ROOT)),
        "sha256": digest,
        "fingerprint": fp,
        "entries": declared_entries or sorted(resources.keys()),
        "resources": resources,
    }
    return name, record


def build_cpu_module(
    name: str,
    spec: dict[str, Any],
    cfg: dict[str, Any],
    cpu_isa: str,
    include_dir: Path,
    cc: str,
    cxx: str,
    nm: str,
    objdump: str,
    build_dir: Path,
    artifacts_dir: Path,
    prev_index: dict[str, Any],
    force: bool,
) -> tuple[str, dict[str, Any]]:
    rel_src = str(spec["source"])
    src_path = ROOT / rel_src
    if not src_path.is_file():
        raise FileNotFoundError(f"Missing CPU kernel source: {rel_src}")

    abi = str(spec.get("abi", "cpu_cabi"))
    if abi != "cpu_cabi":
        raise RuntimeError(f"Unsupported CPU module ABI `{abi}` on `{name}` (expected `cpu_cabi`).")

    is_cpp = src_path.suffix.lower() in {".cpp", ".cc", ".cxx"}
    compiler = cxx if is_cpp else cc
    std_flag = "-std=c++17" if is_cpp else "-std=c11"

    cpu_flags_cfg = cfg.get("cpu_flags", {})
    flags = list(cpu_flags_cfg.get("common", ["-O3", "-shared", "-fPIC", "-Wall", "-Wextra", "-Werror"]))
    isa_flags = list(cpu_flags_cfg.get("isa", {}).get(cpu_isa, []))
    flags.extend(isa_flags)
    flags.extend(spec.get("extra_flags", []))
    for define in spec.get("defines", []):
        flags.append(f"-D{define}")

    inc_flags = [f"-I{include_dir}"]
    for inc in spec.get("includes", []):
        inc_flags.append(f"-I{inc}")

    out_so = build_dir / f"{name}.so"
    staged_path = artifacts_dir / f"{name}.so"
    cmd = [
        compiler,
        std_flag,
        *flags,
        *inc_flags,
        rel_src,
        "-o",
        str(out_so.relative_to(ROOT)),
    ]

    abi_header = include_dir / "kern_edge_cpu_abi.h"
    fp = input_fingerprint(f"cpu:{cpu_isa}", src_path, cmd, [abi_header])
    prev = prev_index.get(name)
    if (
        not force
        and prev
        and prev.get("fingerprint") == fp
        and out_so.is_file()
        and sha256_file(out_so) == prev.get("sha256")
    ):
        stage_binary(out_so, staged_path, prev["sha256"])
        rec = dict(prev)
        rec["artifact"] = str(staged_path.relative_to(ROOT))
        return name, rec

    proc = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"{compiler} failed for `{name}`:\n{proc.stdout}\n{proc.stderr}")

    declared_entries = list(spec.get("entries", []))
    exported = check_cpu_symbols(out_so, nm, declared_entries, name)

    forbidden_isa = list(cpu_flags_cfg.get("forbidden_isa", {}).get(cpu_isa, []))
    forbidden_isa.extend(spec.get("forbidden_isa", []))
    check_forbidden_cpu_isa(out_so, objdump, forbidden_isa, name, cpu_isa)

    digest = sha256_file(out_so)
    stage_binary(out_so, staged_path, digest)
    record = {
        "target": "cpu_cabi",
        "cpu_isa": cpu_isa,
        "abi": abi,
        "abi_version": int(cfg.get("toolchain", {}).get("abi_version", 1)),
        "source": rel_src,
        "artifact_filename": staged_path.name,
        "artifact": str(staged_path.relative_to(ROOT)),
        "build_output": str(out_so.relative_to(ROOT)),
        "sha256": digest,
        "fingerprint": fp,
        "entries": declared_entries,
        "exported_symbols": exported,
    }
    return name, record


def expected_sha(spec: dict[str, Any], key: str) -> str:
    raw = spec.get("sha256")
    if isinstance(raw, dict):
        return str(raw.get(key, ""))
    return str(raw or "")


def pin_hashes(modules: dict[str, dict[str, Any]], gpu_arch: str, cpu_isa: str) -> None:
    path = ROOT / "kernels.toml"
    text = path.read_text(encoding="utf-8")
    for name, rec in modules.items():
        if rec.get("target") == "cubin":
            section = "cuda_kernels"
            key = gpu_arch
        elif rec.get("target") == "cpu_cabi":
            section = "cpu_kernels"
            key = cpu_isa
        else:
            continue
        digest = rec["sha256"]
        hdr = rf'(\[{section}\.["\']?{re.escape(name)}["\']?\][^\[]*?\n[ \t]*)'
        pat_key = re.compile(
            rf'{hdr}(sha256\s*=\s*\{{[^}}]*?\b{re.escape(key)}\s*=\s*")[^"]*(")',
            re.DOTALL,
        )
        new_text, count = pat_key.subn(rf"\g<1>\g<2>{digest}\g<3>", text, count=1)
        if count:
            text = new_text
            continue
        pat_table = re.compile(
            rf"{hdr}(sha256\s*=\s*\{{)([^}}]*?)(\s*\}})",
            re.DOTALL,
        )
        m = pat_table.search(text)
        if m:
            inner = m.group(3).strip().rstrip(",")
            sep = ", " if inner else ""
            repl = f'{m.group(1)}{m.group(2)} {inner}{sep}{key} = "{digest}" }}'
            text = text[: m.start()] + repl + text[m.end() :]
            continue
        pat_scalar = re.compile(rf'{hdr}(sha256\s*=\s*")[^"]*(")', re.DOTALL)
        new_text, count = pat_scalar.subn(rf"\g<1>\g<2>{digest}\g<3>", text, count=1)
        if count:
            text = new_text
            continue
        pat_hdr = re.compile(rf'(\[{section}\.["\']?{re.escape(name)}["\']?\]\n)')
        text = pat_hdr.sub(rf'\g<1>sha256 = {{ {key} = "{digest}" }}\n', text, count=1)
    path.write_text(text, encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description="Build CUDA (.cubin) and CPU (cpu_cabi .so) kernels.")
    ap.add_argument("--machine", type=Path, default=None, help="Optional machine.toml path")
    ap.add_argument("--arch", default="", help="Target CUDA SM architecture (e.g. sm_89, sm_120)")
    ap.add_argument("--cpu-isa", default="", help="Target host CPU ISA tier (e.g. avx512_vnni, avx2, neon)")
    ap.add_argument("--include-dir", default="", help="Directory containing kern_edge_cpu_abi.h")
    ap.add_argument("--gpu", type=int, default=0, help="GPU index used when probing nvidia-smi")
    ap.add_argument("--nvcc", default="", help="Optional nvcc binary path")
    ap.add_argument("--cuobjdump", default="", help="Optional cuobjdump binary path")
    ap.add_argument("--cc", default="", help="Optional host C compiler path")
    ap.add_argument("--cxx", default="", help="Optional host C++ compiler path")
    ap.add_argument("--nm", default="", help="Optional nm binary path")
    ap.add_argument("--objdump", default="", help="Optional objdump binary path")
    ap.add_argument("--jobs", type=int, default=min(8, os.cpu_count() or 4), help="Parallel build jobs")
    ap.add_argument("--force", action="store_true", help="Rebuild all modules ignoring fingerprint cache")
    ap.add_argument("--pin", action="store_true", help="Write built SHA-256 hashes into kernels.toml")
    ap.add_argument("--verify-sha", action="store_true", help="Fail if built SHA-256 != kernels.toml pin")
    ap.add_argument("--only", nargs="*", help="Build only named kernel modules")
    args = ap.parse_args()

    cfg = load_toml(ROOT / "kernels.toml")
    toolchain = cfg.get("toolchain", {})
    gpu_arch, cpu_isa = resolve_targets(args.machine, args.arch, args.cpu_isa, args.gpu)
    target_triple = f"{gpu_arch}-{cpu_isa}"

    check_upstreams(cfg)

    cuda_specs: dict[str, Any] = dict(cfg.get("cuda_kernels", {}))
    cpu_specs: dict[str, Any] = dict(cfg.get("cpu_kernels", {}))

    if args.only:
        known = set(cuda_specs) | set(cpu_specs)
        missing = [k for k in args.only if k not in known]
        if missing:
            raise SystemExit(f"Unknown kernel module(s) in --only: {', '.join(missing)}")
        only_set = set(args.only)
        cuda_specs = {k: v for k, v in cuda_specs.items() if k in only_set}
        cpu_specs = {k: v for k, v in cpu_specs.items() if k in only_set}

    nvcc = args.nvcc or find_tool("nvcc", "NVCC", cuda_tool=True) if cuda_specs else ""
    cuobjdump = args.cuobjdump or find_tool("cuobjdump", "CUOBJDUMP", cuda_tool=True) if cuda_specs else ""
    if cuda_specs and toolchain.get("nvcc"):
        nvcc_ver = subprocess.check_output([nvcc, "--version"], text=True)
        if toolchain["nvcc"] not in nvcc_ver:
            raise SystemExit(f"nvcc version `{toolchain['nvcc']}` not found in:\n{nvcc_ver}")

    include_dir: Path | None = None
    cc = cxx = nm = objdump = ""
    if cpu_specs:
        include_dir = resolve_include_dir(args.include_dir)
        verify_abi_header(include_dir, int(toolchain.get("abi_version", 1)))
        cc = args.cc or str(toolchain.get("cc") or "") or find_tool("gcc", "CC")
        cxx = args.cxx or str(toolchain.get("cxx") or "") or find_tool("g++", "CXX")
        nm = args.nm or find_tool("nm", "NM")
        objdump = args.objdump or find_tool("objdump", "OBJDUMP")

    build_dir = ROOT / "build" / target_triple
    artifacts_dir = ROOT / "artifacts" / "kernels" / target_triple
    build_dir.mkdir(parents=True, exist_ok=True)
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    index_path = build_dir / "build_index.json"
    prev_index = (
        json.loads(index_path.read_text(encoding="utf-8")).get("modules", {})
        if index_path.is_file()
        else {}
    )

    modules: dict[str, dict[str, Any]] = dict(prev_index) if args.only else {}
    with ThreadPoolExecutor(max_workers=max(1, args.jobs)) as pool:
        futs = []
        for name, spec in cuda_specs.items():
            futs.append(
                pool.submit(
                    build_cuda_module,
                    name,
                    spec,
                    cfg,
                    gpu_arch,
                    nvcc,
                    cuobjdump,
                    build_dir,
                    artifacts_dir,
                    prev_index,
                    args.force,
                )
            )
        for name, spec in cpu_specs.items():
            assert include_dir is not None
            futs.append(
                pool.submit(
                    build_cpu_module,
                    name,
                    spec,
                    cfg,
                    cpu_isa,
                    include_dir,
                    cc,
                    cxx,
                    nm,
                    objdump,
                    build_dir,
                    artifacts_dir,
                    prev_index,
                    args.force,
                )
            )
        for fut in futs:
            mod_name, rec = fut.result()
            modules[mod_name] = rec

    if not args.only:
        active = {rec["artifact_filename"] for rec in modules.values() if "artifact_filename" in rec}
        for stale in list(artifacts_dir.glob("*.cubin")) + list(artifacts_dir.glob("*.so")):
            if stale.name not in active:
                stale.unlink(missing_ok=True)

    if args.verify_sha:
        for name, spec in cfg.get("cuda_kernels", {}).items():
            want = expected_sha(spec, gpu_arch)
            if want and name in modules and modules[name]["sha256"] != want:
                raise SystemExit(
                    f"SHA-256 mismatch for CUDA module `{name}` ({gpu_arch}): "
                    f"expected {want}, got {modules[name]['sha256']}"
                )
        for name, spec in cfg.get("cpu_kernels", {}).items():
            want = expected_sha(spec, cpu_isa)
            if want and name in modules and modules[name]["sha256"] != want:
                raise SystemExit(
                    f"SHA-256 mismatch for CPU module `{name}` ({cpu_isa}): "
                    f"expected {want}, got {modules[name]['sha256']}"
                )

    if args.pin:
        pin_hashes(modules, gpu_arch, cpu_isa)

    index_doc = {
        "schema_version": 1,
        "gpu_arch": gpu_arch,
        "cpu_isa": cpu_isa,
        "target_triple": target_triple,
        "artifacts_dir": str(artifacts_dir.relative_to(ROOT)),
        "modules": dict(sorted(modules.items())),
    }
    index_path.write_text(json.dumps(index_doc, indent=2) + "\n", encoding="utf-8")
    print(
        f"Built {len(modules)} module(s) for {target_triple} -> "
        f"{artifacts_dir.relative_to(ROOT)} (index: {index_path.relative_to(ROOT)})"
    )


if __name__ == "__main__":
    main()
