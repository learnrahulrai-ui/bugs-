# Upstream reported reproducer for https://github.com/pytorch/pytorch/issues/201503
# Not executed in this session. Test against original affected versions.
import sys

import torch
import triton
import triton.language as tl


@triton.jit
def inplace_reduce(io_ptr, b_ptr, w_ptr, out_ptr, xnumel, rnumel,
                   EXTRA: tl.constexpr, BARRIER: tl.constexpr,
                   XBLOCK: tl.constexpr, RBLOCK: tl.constexpr):
    # The pattern of an Inductor reduction over an in-place buffer (in_out_ptr):
    # every iteration loads a block of io, accumulates (io + b) * w and stores
    # io + b back to the same addresses.
    x = tl.program_id(0) * XBLOCK + tl.arange(0, XBLOCK)[:, None]
    xmask = x < xnumel
    acc = tl.full([XBLOCK, RBLOCK], 0, tl.float64)
    for r0 in tl.range(0, rnumel, RBLOCK):
        r = r0 + tl.arange(0, RBLOCK)[None, :]
        mask = (r < rnumel) & xmask
        a = tl.load(io_ptr + (r + rnumel * x), mask, other=0.0)
        b = tl.load(b_ptr + (r + rnumel * x), mask, other=0.0)
        w = tl.load(w_ptr + (r + rnumel * x), mask, other=0.0)
        for k in tl.static_range(EXTRA):  # further loads, as in the generated kernel
            w += 0.0 * tl.load(w_ptr + (r + rnumel * x) + (k + 1) * xnumel * rnumel, mask, other=0.0)
        t = a + b
        acc = tl.where(mask, acc + t * w, acc)
        if BARRIER:
            tl.debug_barrier()
        tl.store(io_ptr + (r + rnumel * x), t, mask)
    tl.store(out_ptr + x, tl.sum(acc, 1)[:, None], xmask)


num_warps = int(sys.argv[1]) if len(sys.argv) > 1 else 8
barrier = len(sys.argv) > 2 and sys.argv[2] == "barrier"
trials, rows, cols, extra = 3000, 16, 9, 6
torch.manual_seed(0)
flush = torch.empty(8 * 1024 * 1024, dtype=torch.float64, device="cuda")
wrong = 0
for trial in range(trials):
    # Small live tensors of varying number move the buffers between trials.
    spacers = [torch.empty(64 * (1 + (trial * 7 + k) % 5), dtype=torch.float64, device="cuda")
               for k in range(trial % 4)]
    io = torch.randn(rows, cols, dtype=torch.float64, device="cuda")
    b = io.clone() if trial % 2 else torch.randn(rows, cols, dtype=torch.float64, device="cuda")
    w = torch.randn(1 + extra, rows, cols, dtype=torch.float64, device="cuda")
    out = torch.empty(rows, dtype=torch.float64, device="cuda")
    expected = ((io + b) * w[0]).sum(1)
    flush.add_(1.0)  # evicts the operands from L2
    inplace_reduce[(1,)](io, b, w, out, rows, cols, EXTRA=extra, BARRIER=barrier,
                         XBLOCK=16, RBLOCK=4, num_warps=num_warps, num_stages=1)
    torch.cuda.synchronize()
    wrong += bool(((out - expected).abs() > 1e-12 * expected.abs().max()).any())
    del spacers
print(f"triton {triton.__version__}, {torch.cuda.get_device_name()}, num_warps {num_warps}, "
      f"barrier {barrier}: {wrong} of {trials} launches give a wrong sum")
