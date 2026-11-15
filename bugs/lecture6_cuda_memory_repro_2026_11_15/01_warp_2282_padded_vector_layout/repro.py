# Upstream reported reproducer for https://github.com/NVIDIA/warp/issues/2282
# Not executed in this session. Test against original affected versions.
import numpy as np
import warp as wp

wp.init()
device = "cuda:0"  # Also reproduces with "cpu".

@wp.kernel(enable_backward=False)
def copy_register(src: wp.array[wp.vec3], dst: wp.array[wp.vec3]):
    t = wp.tile_load(src, shape=3, storage="register")
    wp.tile_store(dst, t)

padded = np.arange(12, dtype=np.float32).reshape(3, 4)
backing = wp.array(padded, dtype=wp.float32, device=device)
src = wp.array(
    ptr=backing.ptr,
    shape=(3,),
    strides=(backing.strides[0],),
    dtype=wp.vec3,
    device=device,
    copy=False,
)
dst = wp.empty(3, dtype=wp.vec3, device=device)
wp.launch_tiled(copy_register, dim=1, inputs=[src, dst], block_dim=32, device=device)
print(dst.numpy())
np.testing.assert_array_equal(dst.numpy(), padded[:, :3])
