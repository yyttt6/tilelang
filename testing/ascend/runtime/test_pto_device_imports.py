"""Device imports keep their address spaces and track transitive header contents."""

import subprocess

import pytest
import torch
import tilelang
import tilelang.ascend.language as T
import tilelang.testing


pytestmark = pytest.mark.pto


def _require_device_import_linker(core):
    option = f"--vpto-{core}-link-bitcode"
    help_text = subprocess.check_output(["ptoas", "--help"], text=True)
    if option not in help_text:
        pytest.skip(f"installed ptoas lacks {option}, required to link device C++")


@tilelang.testing.requires_ascend
def test_namespaced_vector_import_and_header_cache(tmp_path):
    _require_device_import_linker("vector")
    include = tmp_path / "device.h"
    config = tmp_path / "config.h"
    include.write_text(
        '#include <stdint.h>\n#include "config.h"\n'
        "namespace independent_test {\n"
        "__aicore__ inline void add(__ubuf__ int32_t *out, __ubuf__ int32_t *in) {\n"
        "  for (int i = 0; i < 8; ++i) out[i] = in[i] + ADDEND;\n"
        "}\n}\n"
    )

    @T.prim_func
    def apply(x: T.Tensor((8,), "int32"), y: T.Tensor((8,), "int32")):
        with T.Kernel(1):
            src = T.alloc_shared((8,), "int32")
            dst = T.alloc_shared((8,), "int32")
            with T.Vector(vector=1):
                T.copy(x, src)
                T.ascend_set_flag("MTE2_S", 0)
                T.ascend_wait_flag("MTE2_S", 0)
                T.call_extern("handle", "independent_test::add", T.address_of(dst[0]), T.address_of(src[0]))
                T.ascend_set_flag("S_MTE3", 0)
                T.ascend_wait_flag("S_MTE3", 0)
                T.copy(dst, y)

    x = torch.arange(8, dtype=torch.int32, device="npu")
    flags = {"tl.device_compile_flags": ["-include", str(include)]}
    for addend in (3, 17):
        config.write_text(f"#define ADDEND {addend}\n")
        kernel = tilelang.compile(apply, target="pto", pass_configs=flags, out_idx=[1])
        actual = kernel(x).cpu()
        torch.testing.assert_close(actual, x.cpu() + addend, rtol=0, atol=0)


@pytest.mark.parametrize("core,execution_backend", [("cube", "tvm_ffi"), ("vector", "pto")])
@tilelang.testing.requires_ascend
def test_prelude_import_with_scalars_and_gm_offsets(tmp_path, core, execution_backend):
    _require_device_import_linker(core)
    header = tmp_path / "adjust.h"
    prelude = f'#include "{header}"\n'
    section = T.Cube if core == "cube" else lambda: T.Vector(vector=1)

    @T.prim_func
    def apply(x: T.Tensor((4,), "int32"), y: T.Tensor((4,), "int32")):
        with T.Kernel(1, prelude=prelude), section():
            T.call_extern("handle", "write_value", T.address_of(y[2]), T.address_of(x[1]), 11)

    x = torch.tensor([13, 31, 43, 71], dtype=torch.int32, device="npu")
    for offset in (3, 17):
        header.write_text(
            "__aicore__ inline void write_value(__gm__ int32_t *out, __gm__ int32_t *in, int32_t scale) {\n"
            f"  out[0] = in[0] * scale + {offset};\n"
            "}\n"
        )
        kernel = tilelang.compile(
            apply, target="pto", execution_backend=execution_backend, out_idx=[], pass_configs={"tl.enable_auto_schedule": False}
        )
        assert f'tl.call_cpp_device("{core}"' in kernel.get_kernel_source(kernel_only=True)
        y = torch.zeros_like(x)
        kernel(x, y)
        expected = torch.tensor([0, 0, 31 * 11 + offset, 0], dtype=torch.int32)
        torch.testing.assert_close(y.cpu(), expected, rtol=0, atol=0)
