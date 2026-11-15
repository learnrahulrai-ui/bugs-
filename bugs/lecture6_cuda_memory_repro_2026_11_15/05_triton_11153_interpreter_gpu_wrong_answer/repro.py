# Upstream reported reproducer for https://github.com/triton-lang/triton/issues/11153
# Not executed in this session. Test against original affected versions.
import triton
import triton.language as tl


# ---------------------------------------------------------------- original
@triton.jit
def fma_kernel_original(a_ptr, x_ptr, y_ptr, M, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(axis=0)
    num_programs = tl.num_programs(axis=0)
    offset = tl.arange(0, BLOCK_SIZE)
    mask = offset < N

    row = tl.load(a_ptr + pid * N + offset, mask=mask, other=0.0)
    x = tl.load(x_ptr + offset, mask=mask, other=0.0)
    dot = tl.sum(row * x, axis=0)
    tl.store(y_ptr + pid, dot)
    return


def solve_original(
    A: torch.Tensor, x: torch.Tensor, y: torch.Tensor, M: int, N: int, nnz: int
):
    BLOCK_SIZE = triton.next_power_of_2(N)
    fma_kernel_original[(M, 1, 1)](A, x, y, M, N, BLOCK_SIZE=BLOCK_SIZE)
    return y


# --------------------------------------------------------------------------
@triton.jit
def fma_kernel(
    _fz_switch_ptr,
    _fz_switch_output_ptr,
    a_ptr,
    x_ptr,
    y_ptr,
    M,
    N,
    BLOCK_SIZE: tl.constexpr,
):
    opaque_values = tl.load(_fz_switch_ptr + tl.arange(0, 2))
    opaque_zero, opaque_one = tl.split(opaque_values)
    opaque_true = opaque_zero < opaque_one
    opaque_false = opaque_zero > opaque_one
    if opaque_true:
        _fz_live_add_value = opaque_zero + opaque_one
        _fz_live_sub_value = opaque_one - opaque_zero
        _fz_live_mul_value = (_fz_live_add_value + 1) * (_fz_live_sub_value + 1)
        _fz_live_float_value = _fz_live_mul_value.to(tl.float32)
        _fz_live_div_value = _fz_live_float_value / (opaque_one + 1)
        _fz_live_row_value = tl.expand_dims(
            opaque_values + _fz_live_div_value, 0
        ) * tl.full((1, 2), opaque_one, tl.float32)
        _fz_live_transposed_value = tl.trans(_fz_live_row_value)
        _fz_live_sin_value = tl.sin(_fz_live_transposed_value)
        _fz_live_cos_value = tl.cos(_fz_live_sin_value)
        tl.store(
            _fz_switch_output_ptr + tl.arange(0, 2),
            tl.ravel(_fz_live_cos_value),
            mask=(tl.program_id(axis=0) == 0),
        )
    pid = tl.program_id(axis=0)
    if opaque_true:
        _fz_live_add_value_1 = opaque_zero + opaque_one
        _fz_live_sub_value_1 = opaque_one - opaque_zero
        _fz_live_mul_value_1 = (_fz_live_add_value_1 + 1) * (_fz_live_sub_value_1 + 1)
        _fz_live_float_value_1 = _fz_live_mul_value_1.to(tl.float32)
        _fz_live_div_value_1 = _fz_live_float_value_1 / (opaque_one + 1)
        _fz_live_row_value_1 = tl.expand_dims(opaque_values + _fz_live_div_value_1, 0)
        _fz_live_transposed_value_1 = tl.trans(_fz_live_row_value_1)
        _fz_live_sin_value_1 = tl.sin(_fz_live_transposed_value_1)
        _fz_live_cos_value_1 = tl.cos(_fz_live_sin_value_1)
        tl.store(
            _fz_switch_output_ptr + tl.arange(0, 2),
            tl.ravel(_fz_live_cos_value_1),
            mask=tl.program_id(axis=0) == 0,
        )
    num_programs = tl.num_programs(axis=0)
    offset = tl.arange(0, BLOCK_SIZE)
    if opaque_false:
        add_value = opaque_zero + opaque_one
        sub_value = opaque_one - opaque_zero
        mul_value = (add_value + 1) * (sub_value + 1)
        float_value = mul_value.to(tl.float32)
        div_value = float_value / (opaque_one + 1)
        row_value = tl.expand_dims(opaque_values + div_value, 0)
        transposed_value = tl.trans(row_value)
        sin_value = tl.sin(transposed_value)
        cos_value = tl.cos(sin_value)
        tl.store(
            _fz_switch_output_ptr + tl.arange(0, 2),
            tl.ravel(cos_value),
            mask=tl.program_id(axis=0) == 0,
        )
        return
    mask = offset < N
    if opaque_true:
        _fz_live_add_value_2 = opaque_zero + opaque_one
        _fz_live_sub_value_2 = opaque_one - opaque_zero
        _fz_live_mul_value_2 = (_fz_live_add_value_2 + 1) * (_fz_live_sub_value_2 + 1)
        _fz_live_float_value_2 = _fz_live_mul_value_2.to(tl.float32)
        _fz_live_div_value_2 = _fz_live_float_value_2 / (opaque_one + 1)
        _fz_live_row_value_2 = tl.expand_dims(opaque_values + _fz_live_div_value_2, 0)
        _fz_live_transposed_value_2 = tl.trans(_fz_live_row_value_2)
        _fz_live_sin_value_2 = tl.sin(_fz_live_transposed_value_2)
        _fz_live_cos_value_2 = tl.cos(_fz_live_sin_value_2)
        tl.store(
            _fz_switch_output_ptr + tl.arange(0, 2),
            tl.ravel(_fz_live_cos_value_2),
            mask=tl.program_id(axis=0) == 0,
        )

    row = tl.load(a_ptr + pid * N + offset, mask=mask, other=0.0)
    x = tl.load(x_ptr + offset, mask=mask, other=0.0)

    dot = tl.sum(row * x, axis=0)
    tl.store(y_ptr + pid, dot)


def solve(A: torch.Tensor, x: torch.Tensor, y: torch.Tensor, M: int, N: int, nnz: int):
    _fz_device = next(
        (
            _fz_value.device
            for _fz_value in (A, x, y, M, N, nnz)
            if isinstance(_fz_value, torch.Tensor)
        )
    )
    _fz_switch_ptr = torch.tensor([0, 1], dtype=torch.int32, device=_fz_device)
    _fz_switch_output_ptr = torch.empty(2, dtype=torch.float32, device=_fz_device)
    BLOCK_SIZE = triton.next_power_of_2(N)
    fma_kernel[M, 1, 1](
        _fz_switch_ptr, _fz_switch_output_ptr, A, x, y, M, N, BLOCK_SIZE=BLOCK_SIZE
    )
    return y


# ------------------------------------------------------------------ run
if __name__ == "__main__":
    RUNS = 3
    A = torch.ones(4, 4, dtype=torch.float32, device="cuda")
    x = torch.ones(4, dtype=torch.float32, device="cuda")
    M = N = 4
    expected = (A @ x).cpu()

    y = torch.full((M,), -1.0, dtype=torch.float32, device="cuda")
    solve_original(A, x, y, M, N, M)
    torch.cuda.synchronize()
    if not torch.allclose(y.cpu(), expected):
        print(f"reference check failed: original output {y.cpu().tolist()}")
        raise SystemExit(2)
    print(f"reference OK: original == A@x == {expected.tolist()}")

    mismatches = 0
    for i in range(RUNS):
        y = torch.full((M,), -1.0, dtype=torch.float32, device="cuda")
        solve(A, x, y, M, N, M)
        torch.cuda.synchronize()
        ok = torch.allclose(y.cpu(), expected)
        mismatches += 0 if ok else 1
        print(
            f"variant run {i}: y={y.cpu().tolist()} {'OK' if ok else 'MISMATCH (expected %s)' % expected.tolist()}"
        )
    raise SystemExit(0 if mismatches == 0 else 1)

