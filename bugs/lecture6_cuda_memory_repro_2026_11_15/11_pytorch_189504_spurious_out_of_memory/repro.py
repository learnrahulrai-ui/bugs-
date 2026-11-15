# Upstream reported reproducer for https://github.com/pytorch/pytorch/issues/189504
# Not executed in this session. Test against original affected versions.
import time

import torch

assert torch.cuda.is_available()
dev = torch.device("cuda:0")
torch.cuda.set_device(dev)
MiB = 1024 * 1024

def alloc(mib):
    return torch.empty(mib * MiB, dtype=torch.uint8, device=dev)

# 1. Build one segment holding [small live pin | big block]: allocate 1228 MiB (its own segment), free it (the
#    segment stays cached), then carve a 100 MiB pin and a 1024 MiB block out of the cached segment.
seg_seed = alloc(1228)
del seg_seed
pin = alloc(100)          # splits the cached 1228 MiB block -> pins the segment for the rest of the run
big = alloc(1024)         # takes (most of) the remainder of the same segment

# 2. Exhaust the rest of the device so no fresh 1 GiB segment can be cudaMalloc'd.
filler = []
for chunk in (512, 128, 32):
    while True:
        free_b, _ = torch.cuda.mem_get_info(dev)
        if free_b < (chunk + 64) * MiB:
            break
        filler.append(alloc(chunk))
free_b, _ = torch.cuda.mem_get_info(dev)
print(f"device free after fill: {free_b / MiB:.0f} MiB (must be < 1024)")

# 3. Make `big`'s free PEND on a side stream: enqueue a long sleep on the stream, mark `big` as used by it, free.
#    The allocator inserts an event at the stream's tail (after the sleep); until the GPU reaches it, the block is
#    neither allocated nor reusable.
sleep_s = 4.0
# clock_rate (kHz) is missing from some builds' device props; 2 GHz is a safe overestimate (sleep just runs longer)
clock_hz = getattr(torch.cuda.get_device_properties(dev), "clock_rate", 2_000_000) * 1000
side = torch.cuda.Stream(dev)
with torch.cuda.stream(side):
    torch.cuda._sleep(int(sleep_s * clock_hz))
big.record_stream(side)
del big

# 4. Request an allocation only the pending block can satisfy. The pool search misses it (pending), cudaMalloc
#    fails (device full), release_cached_blocks blocks in synchronize_and_free_events until the sleep finishes --
#    returning the block to the pool -- and the allocator then only retries cudaMalloc and raises.
t0 = time.perf_counter()
try:
    c = alloc(1024)
    print(f"no OOM after {time.perf_counter() - t0:.1f}s -- bug NOT reproduced (allocator found the block)")
except torch.cuda.OutOfMemoryError:
    waited = time.perf_counter() - t0
    print(f"OOM raised (the failing call blocked {waited:.1f}s in the allocator's event sync first)")
    # 5. The identical request, retried immediately with NO cleanup: succeeds, because the failed call itself
    #    already completed the pending free and its block now sits in the pool.
    t1 = time.perf_counter()
    c = alloc(1024)
    print(f"immediate identical retry: SUCCESS in {time.perf_counter() - t1:.3f}s -- no gc/empty_cache in between")
