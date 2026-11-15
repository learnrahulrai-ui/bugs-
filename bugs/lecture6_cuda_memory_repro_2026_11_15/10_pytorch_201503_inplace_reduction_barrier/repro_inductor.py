# Upstream reported reproducer for https://github.com/pytorch/pytorch/issues/201503
# Not executed in this session. Test against original affected versions.
import os
import sys
import tempfile

os.environ["TORCHINDUCTOR_CACHE_DIR"] = tempfile.mkdtemp()  # compile and tune afresh
import torch
import torch._inductor.config as inductor_config
import triton
from torch._inductor.codecache import PyCodeCache
from torch._inductor.runtime import triton_heuristics
from torch._inductor.utils import run_and_get_code

inductor_config.compile_threads = 1  # keeps the config filter below in this process
inductor_config.triton.persistent_reductions = False  # a looped reduction

# Keep only the 8-warp entry of the default reduction configs,
# make_config(64, 4, num_warps=8): XBLOCK shrinks to the size hint 16, so the
# 256 threads hold the 16 x 4 block four times over.
reduction_configs = triton_heuristics._reduction_configs
triton_heuristics._reduction_configs = lambda **kwargs: [
    c for c in reduction_configs(**kwargs) if c.num_warps == 8
]

if "barrier" in sys.argv[1:]:
    # The triton#1615 guard applied to every in-place store, broadcast or not.
    from torch._inductor.codegen.common import DeferredLine
    from torch._inductor.codegen.triton import TritonKernel

    triton_store = TritonKernel.store

    def store_after_barrier(self, name, index, value, mode=None):
        if name in self.args.inplace_buffers:
            self.stores.writeline(DeferredLine(name, "tl.debug_barrier()"))
        return triton_store(self, name, index, value, mode)

    TritonKernel.store = store_after_barrier


def f(a, b, w, u, v):
    t = a @ b + 1.0  # the reduction kernel stores t over the mm output (in_out_ptr0)
    return t, (t * w.t() * u * v).sum(-1)


def inputs():
    shapes = ((16, 9), (9, 9), (9, 16), (16, 9), (16, 9))
    return [torch.randn(s, dtype=torch.float64, device="cuda") for s in shapes]


torch.manual_seed(0)
compiled = torch.compile(f, dynamic=True)
_, (code,) = run_and_get_code(compiled, *inputs())
kernel = next(getattr(m, n) for m in PyCodeCache.modules for n in dir(m) if n.startswith("triton_red"))
print(kernel.launchers[0].config, "| in_out_ptr0:", "in_out_ptr0" in code,
      "| tl.debug_barrier:", "tl.debug_barrier" in code)
flush = torch.empty(2**23, dtype=torch.float64, device="cuda")
calls, wrong = 3000, 0
for call in range(calls):
    # Live tensors of varying number and size move the buffers between calls.
    spacers = [torch.empty(64 * (1 + (call * 7 + k) % 5), dtype=torch.float64, device="cuda")
               for k in range(call % 4)]
    args = inputs()
    expected = f(*args)[1]
    flush.add_(1.0)  # evicts the operands from L2
    t, s = compiled(*args)
    wrong += not torch.allclose(s, expected)
    del spacers
print(f"torch {torch.__version__}, triton {triton.__version__}, {torch.cuda.get_device_name()}, "
      f"{sys.argv[1:]}: {wrong} of {calls} calls give a wrong sum")
