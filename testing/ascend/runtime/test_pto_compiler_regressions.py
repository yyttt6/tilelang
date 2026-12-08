"""Exercise the PTO launch ABI and device instructions on physical Ascend."""

import pytest
import torch

import tilelang
import tilelang.testing
from tilelang.ascend import language as T

pytest.importorskip("torch_npu")
pytestmark = pytest.mark.pto


@tilelang.testing.requires_ascend
def test_pointer_and_dynamic_extent_share_name():
    count = T.dynamic("tokens")

    @T.prim_func
    def copy(tokens: T.Tensor((count, 32), "int32"), do: T.Tensor((count, 32), "int32")):
        with T.Kernel(count) as row, T.SimtVF(threads=32):
            lane = T.get_thread_binding()
            do[row, lane] = tokens[row, lane] + 1

    kernel = tilelang.compile(copy, target="pto", execution_backend="pto", out_idx=[1])
    for rows in (1, 5):
        x = torch.arange(rows * 32, dtype=torch.int32).reshape(rows, 32)
        torch.testing.assert_close(kernel(x.npu()).cpu(), x + 1)


@pytest.mark.parametrize("dtype", ["int32", "uint32"])
@tilelang.testing.requires_ascend
def test_runtime_integer_shift_counts(dtype):
    @T.prim_func
    def shift(
        x: T.Tensor((32,), dtype),
        count: T.Tensor((32,), dtype),
        left: T.Tensor((32,), dtype),
        right: T.Tensor((32,), dtype),
    ):
        with T.Kernel(1), T.SimtVF(threads=32):
            lane = T.get_thread_binding()
            left[lane] = x[lane] << count[lane]
            right[lane] = x[lane] >> count[lane]

    kernel = tilelang.compile(shift, target="pto", out_idx=[2, 3])
    bits = torch.arange(-16, 16, dtype=torch.int32)
    counts = torch.arange(32, dtype=torch.int32)
    storage_dtype = getattr(torch, dtype)
    left, right = kernel(bits.view(storage_dtype).npu(), counts.view(storage_dtype).npu())
    wide = bits.to(torch.int64)
    unsigned = wide & 0xFFFFFFFF
    expected_left = (wide << counts.long()).to(torch.int32)
    expected_right = ((unsigned if dtype == "uint32" else wide) >> counts.long()).to(torch.int32)
    torch.testing.assert_close(left.cpu().view(torch.int32), expected_left)
    torch.testing.assert_close(right.cpu().view(torch.int32), expected_right)


@pytest.mark.parametrize(("dtype", "width"), [("float32", 32), ("int32", 16), ("uint32", 32)])
@tilelang.testing.requires_ascend
def test_simt_lane_shuffles(dtype, width):
    @T.prim_func
    def shuffle(x: T.Tensor((64,), dtype), indexed: T.Tensor((64,), dtype), butterfly: T.Tensor((64,), dtype)):
        with T.Kernel(1), T.SimtVF(threads=64):
            lane = T.get_thread_binding()
            indexed[lane] = T.call_extern(dtype, "asc_shfl", x[lane], width - 1 - lane % width, width)
            butterfly[lane] = T.call_extern(dtype, "asc_shfl_xor", x[lane], lane % 4)

    kernel = tilelang.compile(shuffle, target="pto", out_idx=[1, 2])
    lane = torch.arange(64)
    bits = (lane - 32).to(torch.int32)
    values = bits.float() / 8 if dtype == "float32" else bits.view(getattr(torch, dtype))
    indexed, butterfly = kernel(values.npu())
    # Compare raw bits so unsigned values are checked without a numeric conversion.
    storage = values.view(torch.int32)
    torch.testing.assert_close(indexed.cpu().view(torch.int32), storage[(lane // width) * width + width - 1 - lane % width])
    torch.testing.assert_close(butterfly.cpu().view(torch.int32), storage[lane ^ (lane % 4)])


@pytest.mark.parametrize("dtype", ["float16", "float32"])
@tilelang.testing.requires_ascend
def test_scalar_log1p_boundaries(dtype):
    @T.prim_func
    def evaluate(x: T.Tensor((32,), dtype), out: T.Tensor((32,), dtype)):
        with T.Kernel(1), T.SimtVF(threads=32):
            lane = T.get_thread_binding()
            out[lane] = T.log1p(x[lane])

    kernel = tilelang.compile(evaluate, target="pto", out_idx=[1])
    small = 2.0 ** (-25 if dtype == "float32" else -12)
    values = [
        -0.0,
        0.0,
        small,
        -small,
        0.125,
        -0.125,
        -0.999,
        -1.0,
        -1.5,
        1.0,
        8.0,
        4096.0,
        float("inf"),
        -float("inf"),
        float("nan"),
        0.001,
    ]
    x = torch.tensor(values * 2, dtype=getattr(torch, dtype))
    out = kernel(x.npu()).cpu()
    torch.testing.assert_close(out, torch.log1p(x.float()).to(x.dtype), rtol=2e-3 if dtype == "float16" else 3e-6, atol=0.0, equal_nan=True)
    assert torch.equal(torch.signbit(out[x == 0]), torch.signbit(x[x == 0]))


@tilelang.testing.requires_ascend
def test_nested_guards_keep_loads_in_bounds():
    @T.prim_func
    def guarded(x: T.Tensor((16,), "int32"), count: T.Tensor((1,), "int32"), y: T.Tensor((32,), "int32")):
        with T.Kernel(1), T.SimtVF(threads=32):
            lane = T.get_thread_binding()
            y[lane] = -1
            # Keep separate IR guards to exercise short-circuit lowering.
            if lane < count[0]:  # noqa: SIM102
                if x[lane] >= 0:  # noqa: SIM102
                    if x[lane] < 8:
                        y[lane] = x[lane] + 11

    kernel = tilelang.compile(guarded, target="pto", out_idx=[2])
    x = torch.arange(-4, 12, dtype=torch.int32)
    for count in (0, 7, 16):
        out = kernel(x.npu(), torch.tensor([count], dtype=torch.int32).npu()).cpu()
        expected = torch.full((32,), -1, dtype=torch.int32)
        valid = (torch.arange(16) < count) & (x >= 0) & (x < 8)
        expected[:16][valid] = x[valid] + 11
        torch.testing.assert_close(out, expected)


@tilelang.testing.requires_ascend
def test_mutable_scalar_leaves_nested_simt_loops():
    @T.prim_func
    def classify(x: T.Tensor((32,), "float32"), count: T.Tensor((1,), "int32"), y: T.Tensor((32,), "float32")):
        with T.Kernel(1), T.SimtVF(threads=32):
            lane = T.get_thread_binding()
            flag = T.alloc_var("float32", init=3.0)
            for step in T.serial(count[0]):
                flag = T.float32(0)
                for k in T.serial(2):
                    if x[(lane + step + k) % 32] > 0:
                        flag = T.float32(1)
            y[lane] = flag

    kernel = tilelang.compile(classify, target="pto", out_idx=[2])
    lane = torch.arange(32)
    x = (lane - 15).float()
    for count in (0, 1, 4):
        actual = kernel(x.npu(), torch.tensor([count], dtype=torch.int32).npu()).cpu()
        expected = torch.full_like(x, 3.0)
        if count:
            expected = ((x[(lane + count - 1) % 32] > 0) | (x[(lane + count) % 32] > 0)).float()
        torch.testing.assert_close(actual, expected)


@pytest.mark.parametrize("dtype", ["float16", "float32"])
@tilelang.testing.requires_ascend
def test_scalar_tanh_boundaries(dtype):
    @T.prim_func
    def activate(x: T.Tensor((32,), dtype), out: T.Tensor((32,), dtype)):
        with T.Kernel(1), T.SimtVF(threads=32):
            lane = T.get_thread_binding()
            out[lane] = T.tanh(x[lane])

    kernel = tilelang.compile(activate, target="pto", out_idx=[1])
    values = [-float("inf"), -20, -2, -0.5, -0.125, -0.124, -1e-4, -0.0, 0.0, 1e-4, 0.124, 0.125, 0.5, 2, float("inf"), float("nan")]
    x = torch.tensor(values * 2, dtype=getattr(torch, dtype))
    out = kernel(x.npu()).cpu()
    expected = torch.tanh(x.float()).to(x.dtype)
    torch.testing.assert_close(out, expected, rtol=1e-3 if dtype == "float16" else 2e-6, atol=1e-7, equal_nan=True)
    assert torch.equal(torch.signbit(out[x == 0]), torch.signbit(x[x == 0]))


@pytest.mark.parametrize("literal", [0x7FC00000, 0x80000000])
@tilelang.testing.requires_ascend
def test_scalar_reinterpret_literal_and_runtime_preserve_bits(literal):
    @T.prim_func
    def unpack(x: T.Tensor((32,), "int32"), out: T.Tensor((32,), "float32")):
        with T.Kernel(1), T.SimtVF(threads=32):
            lane = T.get_thread_binding()
            out[lane] = T.if_then_else(lane % 2 == 0, T.reinterpret(T.uint32(literal), "float32"), T.reinterpret(x[lane], "float32"))

    kernel = tilelang.compile(unpack, target="pto", out_idx=[1])
    bits = (-torch.arange(1, 33, dtype=torch.float32)).view(torch.int32)
    expected = bits.clone()
    expected[::2] = literal if literal < 2**31 else literal - 2**32
    torch.testing.assert_close(kernel(bits.npu()).cpu().view(torch.int32), expected, rtol=0, atol=0)


@tilelang.testing.requires_ascend
def test_uint32_fill_preserves_high_bit():
    @T.prim_func
    def fill(out: T.Tensor((256,), "uint32")):
        with T.Kernel(1):
            buf = T.alloc_shared((256,), "uint32")
            T.fill(buf, T.uint32(0xF1234567))
            T.copy(buf, out)

    kernel = tilelang.compile(fill, target="pto", out_idx=[])
    out = torch.zeros(256, dtype=torch.int32).view(torch.uint32).npu()
    kernel(out)
    assert torch.all(out.cpu().to(torch.int64) == 0xF1234567)


def _check_packed_fp8_widen(dtype, out_dtype):
    pair = out_dtype + "x2"

    @T.prim_func
    def widen(x: T.Tensor((256,), dtype), out: T.Tensor((256,), out_dtype)):
        with T.Kernel(1):
            src = T.alloc_shared((256,), dtype)
            dst = T.alloc_shared((256,), out_dtype)
            T.copy(x, src)
            with T.SimtVF(threads=128):
                lane = T.get_thread_binding()
                dst[T.Ramp(2 * lane, 1, 2)] = T.cast(src[T.Ramp(2 * lane, 1, 2)], pair)
            T.copy(dst, out)

    kernel = tilelang.compile(widen, target="pto", out_idx=[1])
    x = torch.arange(256).to(torch.uint8).view(getattr(torch, dtype))
    expected = x.to(getattr(torch, out_dtype))
    actual = kernel(x.npu()).cpu()
    torch.testing.assert_close(actual, expected, rtol=0, atol=0, equal_nan=True)
    assert torch.equal(torch.signbit(actual[expected == 0]), torch.signbit(expected[expected == 0]))


@pytest.mark.parametrize("dtype", ["float8_e4m3fn", "float8_e5m2"])
@tilelang.testing.requires_ascend
def test_packed_fp8_widen_to_f32(dtype):
    _check_packed_fp8_widen(dtype, "float32")


@pytest.mark.parametrize("dtype", ["float8_e4m3fn", "float8_e5m2"])
@tilelang.testing.requires_ascend
def test_packed_fp8_widen_to_f16(dtype):
    _check_packed_fp8_widen(dtype, "float16")


@pytest.mark.parametrize("store_to_ub", [False, True])
@tilelang.testing.requires_ascend
def test_rectangular_accumulator_store(store_to_ub):
    output_dtype = "float32" if store_to_ub else "float16"

    @T.prim_func
    def gemm(a: T.Tensor((64, 64), "float16"), b: T.Tensor((128, 64), "float16"), c: T.Tensor((64, 128), output_dtype)):
        with T.Kernel(1):
            acc = T.alloc_l0c((64, 128), "float32")
            lhs = T.alloc_l1((64, 64), "float16")
            rhs = T.alloc_l1((128, 64), "float16")
            T.copy(a, lhs)
            T.copy(b, rhs)
            T.gemm(lhs, rhs, acc, transpose_B=True, clear_accum=True)
            if store_to_ub:
                ub = T.alloc_shared((32, 128), "float32")
                T.dual_copy(acc, ub)
                T.dual_copy(ub, c)
            else:
                T.copy(acc, c)

    kernel = tilelang.compile(gemm, target="pto", out_idx=[2])
    gen = torch.Generator().manual_seed(375)
    a = torch.randint(-6, 7, (64, 64), generator=gen).half()
    b = torch.randint(-6, 7, (128, 64), generator=gen).half()
    expected = (a.float() @ b.float().T).to(getattr(torch, output_dtype))
    torch.testing.assert_close(kernel(a.npu(), b.npu()).cpu(), expected, rtol=0, atol=0)
