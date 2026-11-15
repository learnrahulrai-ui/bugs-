# Upstream reported reproducer for https://github.com/NVIDIA/warp/issues/2283
# Not executed in this session. Test against original affected versions.
import warp as wp

device = "cuda:0"  # Also reproduces with "cpu".


@wp.struct
class Entry:
    values: wp.array[float]


@wp.kernel
def read_first(entries: wp.array[Entry], out: wp.array[float]):
    out[0] = entries[0].values[0]


value = Entry()
value.values = wp.array([5.0], dtype=float, device=device)
entries = wp.array([value], dtype=Entry, device=device)
out = wp.zeros(1, dtype=float, device=device)

with wp.ScopedCapture(device=device, apic=True) as capture:
    wp.launch(read_first, 1, inputs=[entries, out], device=device)

wp.capture_launch(capture.graph)
print("original:", out.numpy())

wp.capture_save(capture.graph, "struct_array.wrp", outputs={"out": out})
