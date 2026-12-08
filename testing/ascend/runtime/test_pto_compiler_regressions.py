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
