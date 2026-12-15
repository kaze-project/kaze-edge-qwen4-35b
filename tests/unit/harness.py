"""Reusable L0 operator test harness for kern-edge model packages.

Provides:
  - `CudaDriver`: pure-Python `ctypes` wrapper around `libcuda.so.1` for loading and
    launching compiled `.cubin` kernels with zero PyTorch dependency.
  - `KernCpuCtx`: exact 112-byte LP64 `ctypes.Structure` matching `include/kern_edge_cpu_abi.h`.
  - `CpuAbiRunner`: loads a `cpu_cabi` `.so`, verifies `kern_edge_cpu_abi_version() == 1`,
    and supplies resident-pool `parallel_for`, `parallel_steal`, `thread_scratch`, `worker_numa_node`,
    and `parallel_for_numa`.
  - `run_compute_sanitizer`: executes a command under `compute-sanitizer --tool <tool>`.
"""

from __future__ import annotations

import concurrent.futures
import ctypes
import os
from pathlib import Path
import shutil
import subprocess
import threading
from typing import Any

# ---------------------------------------------------------------------------
# Pure-Python CUDA Driver API wrapper (`libcuda.so.1`)
# ---------------------------------------------------------------------------


class CudaDriver:
    """Minimal `ctypes` CUDA Driver API context for L0 `.cubin` operator tests."""

    def __init__(self, gpu: int = 0) -> None:
        self.lib = ctypes.CDLL("libcuda.so.1")
        self._bind_symbols()
        self._check(self.lib.cuInit(0), "cuInit")
        dev = ctypes.c_int()
        self._check(self.lib.cuDeviceGet(ctypes.byref(dev), gpu), f"cuDeviceGet({gpu})")
        self.device = dev.value
        self.ctx = ctypes.c_void_p()
        self._check(self.lib.cuCtxCreate_v2(ctypes.byref(self.ctx), 0, self.device), "cuCtxCreate_v2")
        self.modules: dict[str, ctypes.c_void_p] = {}
        self.funcs: dict[str, ctypes.c_void_p] = {}
        self._allocs: list[int] = []

    def _bind_symbols(self) -> None:
        lib = self.lib
        lib.cuInit.argtypes = [ctypes.c_uint]
        lib.cuInit.restype = ctypes.c_int
        lib.cuDeviceGet.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int]
        lib.cuDeviceGet.restype = ctypes.c_int
        lib.cuCtxCreate_v2.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_uint, ctypes.c_int]
        lib.cuCtxCreate_v2.restype = ctypes.c_int
        lib.cuCtxDestroy_v2.argtypes = [ctypes.c_void_p]
        lib.cuCtxDestroy_v2.restype = ctypes.c_int
        lib.cuCtxSynchronize.argtypes = []
        lib.cuCtxSynchronize.restype = ctypes.c_int
        lib.cuModuleLoad.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_char_p]
        lib.cuModuleLoad.restype = ctypes.c_int
        lib.cuModuleUnload.argtypes = [ctypes.c_void_p]
        lib.cuModuleUnload.restype = ctypes.c_int
        lib.cuModuleGetFunction.argtypes = [
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_void_p,
            ctypes.c_char_p,
        ]
        lib.cuModuleGetFunction.restype = ctypes.c_int
        lib.cuMemAlloc_v2.argtypes = [ctypes.POINTER(ctypes.c_uint64), ctypes.c_size_t]
        lib.cuMemAlloc_v2.restype = ctypes.c_int
        lib.cuMemFree_v2.argtypes = [ctypes.c_uint64]
        lib.cuMemFree_v2.restype = ctypes.c_int
        lib.cuMemcpyHtoD_v2.argtypes = [ctypes.c_uint64, ctypes.c_void_p, ctypes.c_size_t]
        lib.cuMemcpyHtoD_v2.restype = ctypes.c_int
        lib.cuMemcpyDtoH_v2.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_size_t]
        lib.cuMemcpyDtoH_v2.restype = ctypes.c_int
        lib.cuMemsetD8_v2.argtypes = [ctypes.c_uint64, ctypes.c_ubyte, ctypes.c_size_t]
        lib.cuMemsetD8_v2.restype = ctypes.c_int
        lib.cuLaunchKernel.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint,
            ctypes.c_uint,
            ctypes.c_uint,
            ctypes.c_uint,
            ctypes.c_uint,
            ctypes.c_uint,
            ctypes.c_uint,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_void_p,
        ]
        lib.cuLaunchKernel.restype = ctypes.c_int

    @staticmethod
    def _check(rc: int, op: str) -> None:
        if rc != 0:
            raise RuntimeError(f"CUDA driver error {rc} in {op}")

    def load_cubin(self, name: str, path: Path) -> None:
        mod = ctypes.c_void_p()
        self._check(self.lib.cuModuleLoad(ctypes.byref(mod), str(path).encode("utf-8")), f"cuModuleLoad({path})")
        self.modules[name] = mod

    def func(self, mod_name: str, entry: str) -> ctypes.c_void_p:
        key = f"{mod_name}::{entry}"
        if key not in self.funcs:
            fn = ctypes.c_void_p()
            self._check(
                self.lib.cuModuleGetFunction(
                    ctypes.byref(fn), self.modules[mod_name], entry.encode("utf-8")
                ),
                f"cuModuleGetFunction({key})",
            )
            self.funcs[key] = fn
        return self.funcs[key]

    def alloc(self, nbytes: int, zero: bool = True) -> int:
        ptr = ctypes.c_uint64()
        alloc_bytes = max(1, int(nbytes))
        self._check(self.lib.cuMemAlloc_v2(ctypes.byref(ptr), alloc_bytes), f"cuMemAlloc_v2({alloc_bytes})")
        if zero:
            self._check(self.lib.cuMemsetD8_v2(ptr.value, 0, alloc_bytes), "cuMemsetD8_v2")
        self._allocs.append(ptr.value)
        return ptr.value

    def free(self, ptr: int) -> None:
        if ptr in self._allocs:
            self._allocs.remove(ptr)
        self._check(self.lib.cuMemFree_v2(ptr), "cuMemFree_v2")

    def copy_htod(self, dst_dev: int, src_bytes: bytes | bytearray) -> None:
        buf = (ctypes.c_ubyte * len(src_bytes)).from_buffer_copy(src_bytes)
        self._check(self.lib.cuMemcpyHtoD_v2(dst_dev, ctypes.byref(buf), len(src_bytes)), "cuMemcpyHtoD_v2")

    def copy_dtoh(self, src_dev: int, nbytes: int) -> bytes:
        buf = (ctypes.c_ubyte * nbytes)()
        self._check(self.lib.cuMemcpyDtoH_v2(ctypes.byref(buf), src_dev, nbytes), "cuMemcpyDtoH_v2")
        return bytes(buf)

    def launch(
        self,
        mod_name: str,
        entry: str,
        grid: tuple[int, int, int],
        block: tuple[int, int, int],
        args: list[Any],
        shared_mem: int = 0,
        stream: int = 0,
    ) -> None:
        fn = self.func(mod_name, entry)
        ptrs = (ctypes.c_void_p * len(args))(*[ctypes.addressof(a) for a in args])
        self._check(
            self.lib.cuLaunchKernel(
                fn,
                grid[0],
                grid[1],
                grid[2],
                block[0],
                block[1],
                block[2],
                shared_mem,
                ctypes.c_void_p(stream),
                ptrs,
                None,
            ),
            f"cuLaunchKernel({mod_name}::{entry})",
        )

    def synchronize(self) -> None:
        self._check(self.lib.cuCtxSynchronize(), "cuCtxSynchronize")

    def close(self) -> None:
        for ptr in reversed(self._allocs):
            self.lib.cuMemFree_v2(ptr)
        self._allocs.clear()
        for mod in self.modules.values():
            self.lib.cuModuleUnload(mod)
        self.modules.clear()
        self.funcs.clear()
        if self.ctx:
            self.lib.cuCtxDestroy_v2(self.ctx)
            self.ctx = ctypes.c_void_p()

    def __enter__(self) -> CudaDriver:
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.close()


# ---------------------------------------------------------------------------
# 112-byte CPU C-ABI contract matching `include/kern_edge_cpu_abi.h` (LP64)
# ---------------------------------------------------------------------------

KERN_EDGE_CPU_ABI_VERSION = 1

TASK_FN_TYPE = ctypes.CFUNCTYPE(None, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_void_p)
PARALLEL_FN_TYPE = ctypes.CFUNCTYPE(None, ctypes.c_void_p, ctypes.c_uint32, TASK_FN_TYPE, ctypes.c_void_p)
SCRATCH_FN_TYPE = ctypes.CFUNCTYPE(
    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32, ctypes.POINTER(ctypes.c_size_t)
)
WORKER_NUMA_FN_TYPE = ctypes.CFUNCTYPE(ctypes.c_uint32, ctypes.c_void_p, ctypes.c_uint32)
PARALLEL_NUMA_FN_TYPE = ctypes.CFUNCTYPE(
    None, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32, TASK_FN_TYPE, ctypes.c_void_p
)


class KernCpuCtx(ctypes.Structure):
    _fields_ = [
        ("abi_version", ctypes.c_uint32),               # offset 0
        ("struct_size", ctypes.c_uint32),               # offset 4
        ("num_workers", ctypes.c_uint32),               # offset 8
        ("numa_node", ctypes.c_uint32),                 # offset 12
        ("num_numa_nodes", ctypes.c_uint32),            # offset 16
        ("flags", ctypes.c_uint32),                     # offset 20
        ("step_id", ctypes.c_uint64),                   # offset 24
        ("watch_value", ctypes.c_uint64),               # offset 32
        ("pool_handle", ctypes.c_void_p),               # offset 40
        ("cancel_flag", ctypes.c_void_p),               # offset 48
        ("reserved", ctypes.c_uint64 * 2),              # offset 56
        ("parallel_for", PARALLEL_FN_TYPE),             # offset 72
        ("parallel_steal", PARALLEL_FN_TYPE),           # offset 80
        ("thread_scratch", SCRATCH_FN_TYPE),            # offset 88
        ("worker_numa_node", WORKER_NUMA_FN_TYPE),      # offset 96
        ("parallel_for_numa", PARALLEL_NUMA_FN_TYPE),   # offset 104
    ]


assert ctypes.sizeof(KernCpuCtx) == 112, f"KernCpuCtx size mismatch: {ctypes.sizeof(KernCpuCtx)} != 112"
assert KernCpuCtx.step_id.offset == 24
assert KernCpuCtx.watch_value.offset == 32
assert KernCpuCtx.pool_handle.offset == 40
assert KernCpuCtx.cancel_flag.offset == 48
assert KernCpuCtx.reserved.offset == 56
assert KernCpuCtx.parallel_for.offset == 72
assert KernCpuCtx.parallel_steal.offset == 80
assert KernCpuCtx.thread_scratch.offset == 88
assert KernCpuCtx.worker_numa_node.offset == 96
assert KernCpuCtx.parallel_for_numa.offset == 104


class CpuAbiRunner:
    """Loads a `cpu_cabi` `.so` and dispatches ops with a live 112-byte `KernCpuCtx`."""

    def __init__(self, so_path: Path, num_workers: int = 4, scratch_bytes: int = 65536) -> None:
        self.so_path = so_path
        self.lib = ctypes.CDLL(str(so_path))
        self.lib.kern_edge_cpu_abi_version.argtypes = []
        self.lib.kern_edge_cpu_abi_version.restype = ctypes.c_uint32
        ver = int(self.lib.kern_edge_cpu_abi_version())
        if ver != KERN_EDGE_CPU_ABI_VERSION:
            raise RuntimeError(f"{so_path}: ABI version {ver} != {KERN_EDGE_CPU_ABI_VERSION}")

        self.num_workers = max(1, num_workers)
        self.scratch_bytes = scratch_bytes
        self.pool = concurrent.futures.ThreadPoolExecutor(max_workers=self.num_workers)

        # Allocate 64-byte aligned per-worker scratch buffers matching KernCpuCtx contract.
        self._scratch_backing = [
            (ctypes.c_ubyte * (scratch_bytes + 64))() for _ in range(self.num_workers)
        ]
        self._scratch_ptrs: list[int] = []
        for buf in self._scratch_backing:
            base = ctypes.addressof(buf)
            aligned = (base + 63) & ~63
            self._scratch_ptrs.append(aligned)

        def _parallel_for(_handle: Any, total_chunks: int, fn: Any, user_ctx: Any) -> None:
            if total_chunks == 0:
                return
            n_threads = min(self.num_workers, total_chunks)
            per = (total_chunks + n_threads - 1) // n_threads

            def _run(wid: int) -> None:
                start = wid * per
                end = min(total_chunks, start + per)
                for chunk_id in range(start, end):
                    fn(wid, chunk_id, user_ctx)

            futs = [self.pool.submit(_run, w) for w in range(n_threads)]
            for fut in futs:
                fut.result()

        def _parallel_steal(_handle: Any, total_chunks: int, fn: Any, user_ctx: Any) -> None:
            if total_chunks == 0:
                return
            lock = threading.Lock()
            cursor = [0]

            def _run(wid: int) -> None:
                while True:
                    with lock:
                        chunk_id = cursor[0]
                        if chunk_id >= total_chunks:
                            return
                        cursor[0] = chunk_id + 1
                    fn(wid, chunk_id, user_ctx)

            n_threads = min(self.num_workers, total_chunks)
            futs = [self.pool.submit(_run, w) for w in range(n_threads)]
            for fut in futs:
                fut.result()

        def _thread_scratch(_handle: Any, worker_idx: int, out_bytes: Any) -> int:
            idx = int(worker_idx) % self.num_workers
            if out_bytes:
                out_bytes[0] = self.scratch_bytes
            return self._scratch_ptrs[idx]

        def _worker_numa_node(_handle: Any, _worker_idx: int) -> int:
            return 0

        def _parallel_for_numa(_handle: Any, _numa_node: int, total_chunks: int, fn: Any, user_ctx: Any) -> None:
            _parallel_for(_handle, total_chunks, fn, user_ctx)

        self._cb_for = PARALLEL_FN_TYPE(_parallel_for)
        self._cb_steal = PARALLEL_FN_TYPE(_parallel_steal)
        self._cb_scratch = SCRATCH_FN_TYPE(_thread_scratch)
        self._cb_worker_numa = WORKER_NUMA_FN_TYPE(_worker_numa_node)
        self._cb_for_numa = PARALLEL_NUMA_FN_TYPE(_parallel_for_numa)

    def make_ctx(
        self,
        watch_value: int,
        step_id: int = 0,
        abi_version: int = KERN_EDGE_CPU_ABI_VERSION,
        struct_size: int | None = None,
    ) -> KernCpuCtx:
        ctx = KernCpuCtx()
        ctx.abi_version = abi_version
        ctx.struct_size = ctypes.sizeof(KernCpuCtx) if struct_size is None else struct_size
        ctx.num_workers = self.num_workers
        ctx.numa_node = 0
        ctx.num_numa_nodes = 1
        ctx.flags = 0
        ctx.step_id = step_id
        ctx.watch_value = watch_value
        ctx.pool_handle = None
        ctx.cancel_flag = None
        ctx.reserved[0] = 0
        ctx.reserved[1] = 0
        ctx.parallel_for = self._cb_for
        ctx.parallel_steal = self._cb_steal
        ctx.thread_scratch = self._cb_scratch
        ctx.worker_numa_node = self._cb_worker_numa
        ctx.parallel_for_numa = self._cb_for_numa
        return ctx

    def call_op(
        self,
        symbol: str,
        args_pack: bytes | bytearray,
        ctx: KernCpuCtx,
        args_size: int | None = None,
    ) -> int:
        fn = getattr(self.lib, symbol)
        fn.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.POINTER(KernCpuCtx)]
        fn.restype = ctypes.c_int32
        buf = (ctypes.c_ubyte * len(args_pack)).from_buffer_copy(args_pack)
        size = len(args_pack) if args_size is None else args_size
        return int(fn(ctypes.byref(buf), size, ctypes.byref(ctx)))

    def close(self) -> None:
        self.pool.shutdown(wait=True)

    def __enter__(self) -> CpuAbiRunner:
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.close()


# ---------------------------------------------------------------------------
# `compute-sanitizer` wrapper
# ---------------------------------------------------------------------------


def find_compute_sanitizer() -> str:
    cuda_home = os.environ.get("CUDA_HOME", "").strip()
    if cuda_home:
        cand = Path(cuda_home) / "bin" / "compute-sanitizer"
        if cand.is_file() and os.access(cand, os.X_OK):
            return str(cand)
    found = shutil.which("compute-sanitizer")
    if found:
        return found
    fallback = Path("/usr/local/cuda/bin/compute-sanitizer")
    if fallback.is_file() and os.access(fallback, os.X_OK):
        return str(fallback)
    raise FileNotFoundError("Could not locate `compute-sanitizer` (checked CUDA_HOME, PATH, /usr/local/cuda/bin).")


def run_compute_sanitizer(
    cmd: list[str],
    tool: str = "memcheck",
    cwd: Path | None = None,
) -> subprocess.CompletedProcess[str]:
    sanitizer = find_compute_sanitizer()
    full_cmd = [sanitizer, "--tool", tool, "--error-exitcode", "1", *cmd]
    proc = subprocess.run(full_cmd, cwd=cwd, capture_output=True, text=True, check=False)
    if proc.returncode != 0 or "ERROR SUMMARY: 0 errors" not in proc.stdout + proc.stderr:
        raise RuntimeError(
            f"compute-sanitizer ({tool}) failed (rc={proc.returncode}):\n{proc.stdout}\n{proc.stderr}"
        )
    return proc
