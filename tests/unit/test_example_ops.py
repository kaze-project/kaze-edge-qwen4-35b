#!/usr/bin/env python3
"""L0 operator unit tests for the starter dual-engine kernels.

Exercises:
  1. `example_cpu.so` on pure CPU via the 96-byte `KernCpuCtx` C-ABI harness
     (multi-worker `parallel_steal` + 64B-aligned `thread_scratch` + negative ABI checks).
  2. `example_gpu.cubin` on GPU via pure-Python `ctypes` `CudaDriver`
     (`init_ram_weights`, `embed_step`, `shared_branch`, `combine_layer`, `copy_output`).
"""

from __future__ import annotations

import argparse
import ctypes
from pathlib import Path
import struct
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))

from harness import CpuAbiRunner, CudaDriver, run_compute_sanitizer  # noqa: E402


def discover_kernels_dir(explicit: Path | None = None) -> Path:
    if explicit is not None:
        return explicit
    kroot = ROOT / "artifacts" / "kernels"
    if kroot.is_dir():
        dirs = sorted(p for p in kroot.iterdir() if p.is_dir())
        if len(dirs) == 1:
            return dirs[0]
        for d in dirs:
            if (d / "example_cpu.so").is_file() and (d / "example_gpu.cubin").is_file():
                return d
    raise FileNotFoundError(
        "Could not locate compiled kernels under artifacts/kernels/<arch>-<isa>/; "
        "run `python3 scripts/build.py` first."
    )


def f32_round(val: float) -> float:
    return struct.unpack("<f", struct.pack("<f", val))[0]


def test_example_cpu_cabi(kernels_dir: Path | None = None) -> None:
    """Pure-CPU L0 test of `example_cpu.so` through 96-byte `KernCpuCtx`."""
    kdir = discover_kernels_dir(kernels_dir)
    so_path = kdir / "example_cpu.so"
    assert so_path.is_file(), f"missing {so_path}"

    num_layers = 2
    rows = 3
    dim = 128
    layer = 1
    total = rows * dim

    ram_w = (ctypes.c_float * (num_layers * dim))()
    for l_idx in range(num_layers):
        for c in range(dim):
            ram_w[l_idx * dim + c] = f32_round((l_idx + 1) * 0.5 + (c % 7) * 0.125)

    io_x = (ctypes.c_float * total)()
    for i in range(total):
        io_x[i] = f32_round(0.05 * ((i % 29) - 14))
    io_y = (ctypes.c_float * total)()

    watch_value = ((layer + 1) << 48) | ((rows & 0xFFFF) << 32) | dim
    args_pack = struct.pack(
        "<QQQQII",
        ctypes.addressof(ram_w),
        ctypes.addressof(io_x),
        ctypes.addressof(io_y),
        watch_value,
        16384,
        0,
    )
    assert len(args_pack) == 40

    with CpuAbiRunner(so_path, num_workers=4) as runner:
        ctx = runner.make_ctx(watch_value=watch_value, step_id=7)
        rc = runner.call_op("kern_cpu_example_op", args_pack, ctx)
        assert rc == 0, f"kern_cpu_example_op returned error {rc}"

        bias = f32_round((layer + 1) * 0.25)
        max_err = 0.0
        for idx in range(total):
            col = idx % dim
            expected = f32_round(f32_round(io_x[idx] * ram_w[layer * dim + col]) + bias)
            err = abs(io_y[idx] - expected)
            max_err = max(max_err, err)
        assert max_err < 1e-5, f"CPU output mismatch: max_err={max_err}"

        # Fail-closed ABI & argument checks
        bad_abi_ctx = runner.make_ctx(watch_value=watch_value, abi_version=99)
        assert runner.call_op("kern_cpu_example_op", args_pack, bad_abi_ctx) != 0
        bad_watch_ctx = runner.make_ctx(watch_value=watch_value ^ 1)
        assert runner.call_op("kern_cpu_example_op", args_pack, bad_watch_ctx) != 0
        assert runner.call_op("kern_cpu_example_op", args_pack, ctx, args_size=8) != 0


def test_example_gpu_cubin(kernels_dir: Path | None = None, gpu: int = 0) -> None:
    """GPU L0 test of `example_gpu.cubin` via pure-Python `ctypes` `CudaDriver`."""
    kdir = discover_kernels_dir(kernels_dir)
    cubin_path = kdir / "example_gpu.cubin"
    assert cubin_path.is_file(), f"missing {cubin_path}"

    num_layers = 2
    rows = 4
    dim = 128
    max_ctx = 2048
    total = rows * dim
    grid_x = (total + 255) // 256

    tokens = [10, 11, 12, 13]
    positions = [0, 1, 2, 3]
    cap_val = 64 * 1024 * 1024

    with CudaDriver(gpu=gpu) as cu:
        cu.load_cubin("example_gpu", cubin_path)

        d_ram_w = cu.alloc(num_layers * dim * 4)
        d_tok = cu.alloc(rows * 8)
        d_pos = cu.alloc(rows * 4)
        d_cap = cu.alloc(8)
        d_cache = cu.alloc(64)
        d_x = cu.alloc(total * 4)
        d_gpu = cu.alloc(total * 4)
        d_cpu = cu.alloc(total * 4)
        d_shared = cu.alloc(total * 4)
        d_out = cu.alloc(total * 4)

        cu.copy_htod(d_tok, struct.pack(f"<{rows}q", *tokens))
        cu.copy_htod(d_pos, struct.pack(f"<{rows}i", *positions))
        cu.copy_htod(d_cap, struct.pack("<Q", cap_val))

        # 1. init_ram_weights
        cu.launch(
            "example_gpu",
            "init_ram_weights",
            ((num_layers * dim + 255) // 256, 1, 1),
            (256, 1, 1),
            [ctypes.c_uint64(d_ram_w), ctypes.c_uint32(num_layers), ctypes.c_uint32(dim)],
        )
        # 2. embed_step (packed 56B EmbedArgs)
        embed_pack = struct.pack(
            "<QQQQQIIII", d_tok, d_pos, d_cap, d_cache, d_x, rows, dim, max_ctx, 0
        )
        embed_arg = (ctypes.c_ubyte * len(embed_pack)).from_buffer_copy(embed_pack)
        cu.launch("example_gpu", "embed_step", (grid_x, 1, 1), (256, 1, 1), [embed_arg])

        # 3. shared_branch -> combine_layer -> copy_output
        layer = 0
        cu.launch(
            "example_gpu",
            "shared_branch",
            (grid_x, 1, 1),
            (256, 1, 1),
            [
                ctypes.c_uint64(d_x),
                ctypes.c_uint64(d_shared),
                ctypes.c_uint32(layer),
                ctypes.c_uint32(rows),
                ctypes.c_uint32(dim),
            ],
        )
        cu.launch(
            "example_gpu",
            "combine_layer",
            (grid_x, 1, 1),
            (256, 1, 1),
            [
                ctypes.c_uint64(d_x),
                ctypes.c_uint64(d_cpu),
                ctypes.c_uint64(d_shared),
                ctypes.c_uint64(d_gpu),
                ctypes.c_uint32(rows),
                ctypes.c_uint32(dim),
            ],
        )
        cu.launch(
            "example_gpu",
            "copy_output",
            (grid_x, 1, 1),
            (256, 1, 1),
            [
                ctypes.c_uint64(d_gpu),
                ctypes.c_uint64(d_out),
                ctypes.c_uint32(rows),
                ctypes.c_uint32(dim),
            ],
        )
        cu.synchronize()

        got_cache = struct.unpack("<Q", cu.copy_dtoh(d_cache, 8))[0]
        assert got_cache == cap_val, f"expert_cache[0] = {got_cache}, expected {cap_val}"

        got_w = struct.unpack(f"<{num_layers * dim}f", cu.copy_dtoh(d_ram_w, num_layers * dim * 4))
        got_out = struct.unpack(f"<{total}f", cu.copy_dtoh(d_out, total * 4))

        for l_idx in range(num_layers):
            for c in range(dim):
                exp_w = (l_idx + 1) * 0.5 + (c % 7) * 0.125
                assert abs(got_w[l_idx * dim + c] - exp_w) < 1e-5

        max_err = 0.0
        for r in range(rows):
            for c in range(dim):
                x_val = (tokens[r] + positions[r]) * 0.01 + c * 0.001 + max_ctx * 0.0001
                shared_val = x_val * 0.5 + (layer + 1)
                exp = x_val + 0.0 + shared_val
                max_err = max(max_err, abs(got_out[r * dim + c] - exp))
        assert max_err < 1e-4, f"GPU output mismatch: max_err={max_err}"


def main() -> None:
    ap = argparse.ArgumentParser(description="Run L0 CPU + GPU operator unit tests.")
    ap.add_argument("--kernels", type=Path, default=None, help="Compiled kernels directory")
    ap.add_argument("--gpu", type=int, default=0, help="CUDA device index")
    ap.add_argument("--cpu-only", action="store_true", help="Run only pure-CPU C-ABI unit test")
    ap.add_argument("--sanitize", action="store_true", help="Re-run GPU test under compute-sanitizer memcheck")
    args = ap.parse_args()

    test_example_cpu_cabi(args.kernels)
    print("L0 CPU C-ABI (96B KernCpuCtx) test: PASS")

    if not args.cpu_only:
        if args.sanitize:
            cmd = [sys.executable, str(Path(__file__).resolve()), "--gpu", str(args.gpu)]
            if args.kernels is not None:
                cmd.extend(["--kernels", str(args.kernels)])
            run_compute_sanitizer(cmd, tool="memcheck", cwd=ROOT)
            print("L0 GPU .cubin + compute-sanitizer memcheck test: PASS")
        else:
            test_example_gpu_cubin(args.kernels, gpu=args.gpu)
            print("L0 GPU .cubin test: PASS")


if __name__ == "__main__":
    main()
