# Upstream reported reproducer for https://github.com/NVIDIA/warp/issues/2294
# Not executed in this session. Test against original affected versions.
import numpy as np
import warp as wp

K = 16
N = 20
BLOCK_DIM = 128


@wp.func
def double_tile(a: wp.array[float]):
    t = wp.tile_load(a, shape=K)
    return wp.tile_map(wp.add, t, t)


@wp.kernel(module="unique", enable_backward=False)
def compute(a: wp.array[float], J: wp.array2d[float], out: wp.array2d[float]):
    J_kj = wp.tile_load(J, shape=(K, N), storage="shared")
    d = double_tile(a)
    # tile_broadcast() needs `d` in shared memory
    J_ki = wp.tile_map(wp.mul, wp.tile_transpose(J_kj), wp.tile_broadcast(d, shape=(N, K)))
    wp.tile_store(out, wp.tile_matmul(J_ki, J_kj))


wp.config.verify_cuda = True

a = wp.ones(K, dtype=float, device="cuda:0")
J = wp.ones((K, N), dtype=float, device="cuda:0")
out = wp.zeros((N, N), dtype=float, device="cuda:0")

hooks = compute.module.load("cuda:0", BLOCK_DIM).get_kernel_hooks(compute)
# shared tiles: J_kj and J_ki (K * N floats each), d (K floats) and the product (N * N floats),
# plus the K floats that double_tile() returns
print("requested:", hooks.forward_smem_bytes, "allocated:", (2 * K * N + K + N * N + K) * 4)

wp.launch_tiled(compute, dim=[1], inputs=[a, J], outputs=[out], block_dim=BLOCK_DIM, device="cuda:0")
print("ok:", np.allclose(out.numpy(), 2.0 * K))
