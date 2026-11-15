# Upstream reported reproducer for https://github.com/NVIDIA/warp/issues/2283
# Not executed in this session. Test against original affected versions.
import warp as wp

device = "cuda:0"  # Use the same device as save_graph.py.

graph = wp.capture_load("struct_array.wrp", device=device)
wp.capture_launch(graph)

out = wp.zeros(1, dtype=float, device=device)
graph.get_param("out", out)
print("loaded:", out.numpy())
