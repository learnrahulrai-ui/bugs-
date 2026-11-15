# Upstream reported reproducer for https://github.com/NVIDIA/warp/issues/2284
# Not executed in this session. Test against original affected versions.
import numpy as np

import warp as wp

device = "cuda:0"  # Also reproduces with "cpu".


@wp.kernel
def sample(tex: wp.Texture2D, out: wp.array[float]):
    out[0] = wp.texture_sample(tex, wp.vec2(0.5, 0.5), dtype=float)


tex = wp.Texture2D(np.ones((2, 2), dtype=np.float32), device=device)
out = wp.zeros(1, dtype=float, device=device)

with wp.ScopedCapture(device=device, apic=True) as capture:
    wp.launch(sample, 1, inputs=[tex, out], device=device)

wp.capture_launch(capture.graph)
print("original:", out.numpy())

wp.capture_save(capture.graph, "texture.wrp", outputs={"out": out})
