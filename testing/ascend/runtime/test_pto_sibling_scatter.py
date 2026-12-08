import torch
import tilelang
import tilelang.ascend.language as T
import tilelang.testing


@tilelang.testing.requires_ascend
def test_predicated_sibling_scatter_orders_coincident_addresses():
    @T.prim_func
    def scatter(
        x: T.Tensor((2, 16), "float16"),
        indices: T.Tensor((4, 2), "int32"),
        counts: T.Tensor((4,), "int32"),
        y: T.Tensor((4, 16), "float16"),
        m: T.Tensor((16, 16), "float16"),
        product: T.Tensor((16, 16), "float32"),
    ):
        with T.MixedKernel(1) as (_, sid):
            ub = T.alloc_shared((16,), "float16")
            lhs = T.alloc_l1((16, 16), "float16")
            rhs = T.alloc_l1((16, 16), "float16")
            acc = T.alloc_l0c((16, 16), "float32")
            T.copy(m, lhs)
            T.copy(m, rhs)
            T.gemm(lhs, rhs, acc, transpose_B=True, clear_accum=True)
            T.copy(acc, product)
            T.copy(x[sid, :], ub)
            for i in T.serial(4):
                if sid < counts[i]:
                    T.copy(ub, y[indices[i, sid], :])

    kernel = tilelang.compile(scatter, target="pto")
    x = torch.arange(32, dtype=torch.float16).reshape(2, 16).npu()
    indices = torch.arange(4, dtype=torch.int32).repeat_interleave(2).reshape(4, 2).npu()
    counts = torch.tensor([2, 0, 1, 2], dtype=torch.int32).npu()
    m = torch.eye(16, dtype=torch.float16).npu()
    product = torch.empty((16, 16), dtype=torch.float32, device="npu")
    expected = torch.stack([x[1].cpu(), torch.full((16,), -1.0, dtype=torch.float16), x[0].cpu(), x[1].cpu()])
    for _ in range(3):
        y = torch.full((4, 16), -1.0, dtype=torch.float16, device="npu")
        kernel(x, indices, counts, y, m, product)
        torch.testing.assert_close(y.cpu(), expected, rtol=0, atol=0)
        torch.testing.assert_close(product.cpu(), torch.eye(16), rtol=0, atol=0)
    assert "tl.ascend_cross_core_set_flag(1," in kernel.get_kernel_source(kernel_only=True)
