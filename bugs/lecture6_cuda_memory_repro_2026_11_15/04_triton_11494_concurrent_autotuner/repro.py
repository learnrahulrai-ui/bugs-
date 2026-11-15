# Upstream reported reproducer for https://github.com/triton-lang/triton/issues/11494
# Not executed in this session. Test against original affected versions.
"""
Usage:
    python triton_autotuner_thread_race.py            # reproduces the crash
    python triton_autotuner_thread_race.py --patched  # same race with thread-local nargs, passes

Requires: torch, triton, one CUDA device.
"""

import os, sys, tempfile, threading

# Fresh cache dir to force autotuning, before importing Triton
_cache_dir = tempfile.mkdtemp(prefix = "triton_race_cache_")
os.environ["TRITON_CACHE_DIR"] = _cache_dir

import torch
import triton
import triton.language as tl


def apply_thread_local_nargs_patch():
    """
    Rebind Autotuner.nargs to per-instance thread-local storage. Data descriptor on the
    class overrides instance-dict attributes, so this should be safe to apply at any time.
    """
    from triton.runtime.autotuner import Autotuner

    def _get(self):
        tls = self.__dict__.get("_tls_nargs")
        return getattr(tls, "value", None) if tls is not None else None

    def _set(self, value):
        tls = self.__dict__.get("_tls_nargs")
        if tls is None:
            tls = self.__dict__.setdefault("_tls_nargs", threading.local())
        tls.value = value

    Autotuner.nargs = property(_get, _set)


@triton.autotune(
    configs = [
        triton.Config({"BLOCK": block}, num_warps = warps)
        for block in (64, 128, 256, 512, 1024)
        for warps in (1, 2, 4, 8)
    ],
    key = ["n"],
)
@triton.jit
def add_kernel(x, y, z, n, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    tl.store(z + offs, tl.load(x + offs, mask = mask) + tl.load(y + offs, mask = mask), mask = mask)


def main():
    if "--patched" in sys.argv:
        apply_thread_local_nargs_patch()
        print("running WITH thread-local nargs patch")
    else:
        print("running unpatched (expect TypeError: 'NoneType' object is not a mapping)")

    num_threads = 4
    errors = []

    def worker(t):
        try:
            torch.cuda.set_device(0)
            for i in range(10):
                # several distinct keys -> repeated concurrent autotune passes; all threads
                # share each key so their benchmark windows overlap
                n = 65536 + i * 4096
                x = torch.randn(n, device = "cuda")
                y = torch.randn(n, device = "cuda")
                z = torch.empty_like(x)
                # NOTE: grid must be a callable of META (BLOCK is autotuned)
                add_kernel[lambda META: (triton.cdiv(n, META["BLOCK"]),)](x, y, z, n)
                assert torch.allclose(z, x + y), "wrong kernel result"
        except Exception as e:
            errors.append((t, repr(e)))

    threads = [threading.Thread(target = worker, args = (t,)) for t in range(num_threads)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    if errors:
        print(f"\n{len(errors)}/{num_threads} threads failed:")
        for t, e in errors:
            print(f"  thread {t}: {e[:160]}")
        sys.exit(1)
    print(f"\nall {num_threads} threads completed with correct results")


if __name__ == "__main__":
    main()
