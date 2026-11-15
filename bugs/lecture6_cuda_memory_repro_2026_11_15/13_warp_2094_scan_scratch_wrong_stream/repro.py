# Upstream reported reproducer for https://github.com/NVIDIA/warp/issues/2094
# Not executed in this session. Test against original affected versions.
"""wp.utils.array_scan frees its CUB scratch on the NULL stream, out of order with a non-blocking stream.

Run each mode in a fresh process under compute-sanitizer, for example:

    compute-sanitizer --tool memcheck --error-exitcode 99 python repro_array_scan_stream.py --stream torch

Modes: "null" (CUDA default stream), "warp" (Warp-created, blocking) and "torch"
(torch.cuda.Stream(), non-blocking, borrowed with wp.stream_from_torch). All user-owned
arrays stay alive until the final device synchronization, so the only allocations freed
during the loop are array_scan's internal scratch buffers.
"""
import argparse

import numpy as np
import warp as wp

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--stream", choices=("null", "warp", "torch"), required=True)
parser.add_argument("--iterations", type=int, default=2)
args = parser.parse_args()

wp.init()
device = wp.get_device("cuda:0")
# The Python-side mempool setting does not affect the native scan: wp_alloc_device() uses
# cudaMallocAsync whenever the device supports mempools. Off matches the recorded runs.
wp.set_mempool_enabled(device, False)

if args.stream == "null":
    stream = wp.Stream(device, cuda_stream=None)  # wraps the CUDA default stream
elif args.stream == "warp":
    stream = wp.Stream(device)  # Warp-created streams are blocking
else:
    import torch

    stream = wp.stream_from_torch(torch.cuda.Stream(device=0))  # non-blocking
print(f"warp {wp.__version__}, stream={args.stream}, blocking={stream.is_blocking}")

source_np = np.arange(1, 65, dtype=np.int32)
source = wp.array(source_np, device=device)
outputs = [wp.empty(64, dtype=wp.int32, device=device) for _ in range(args.iterations)]
wp.synchronize_device(device)

for out in outputs:
    with wp.ScopedStream(stream):
        wp.utils.array_scan(source, out, inclusive=True)

wp.synchronize_device(device)
expected = np.cumsum(source_np, dtype=np.int32)
mismatches = sum(not np.array_equal(out.numpy(), expected) for out in outputs)
print(f"numerical mismatches: {mismatches} of {len(outputs)}")
