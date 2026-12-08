"""Check lexical bindings at the scheduled-TIR to PTODSL boundary."""

import ast

from tilelang import tvm

tir = tvm.tirx


def device_source(body, params):
    target = tvm.target.Target({"kind": "ascend", "keys": ["pto"]})
    func = tir.PrimFunc(params, body).with_attr("global_symbol", "main").with_attr("target", target)
    build = tvm.get_global_func("target.build.tilelang_pto_without_compile")
    return build(tvm.IRModule({"main": func}), target).inspect_source()


def test_mixed_capture_does_not_add_a_loop_result():
    n = tir.Var("n", "int32")
    i = tir.Var("i", "int32")
    value = tir.decl_buffer((1,), "int32", name="total", scope="local.var")
    increment = tir.BufferStore(value, value[0] + 1, [0])
    l1 = tir.decl_buffer((16,), "float16", name="tile", scope="shared.l1")
    fill = tir.Evaluate(tir.call_intrin("handle", tvm.ir.Op.get("tl.ascend_fill_l1"), tir.address_of(l1[0]), 0, value[0], 1, 1, 0, 16))
    body = tir.SeqStmt(
        [
            tir.AllocBuffer(value),
            tir.AllocBuffer(l1),
            tir.BufferStore(value, 0, [0]),
            tir.For(i, 0, n, tir.ForKind.SERIAL, increment),
            tir.SBlock([], [], [], "CUBE", fill),
            tir.SBlock([], [], [], "VECTOR", increment),
        ]
    )
    tree = ast.parse(device_source(body, [n]))
    (loop,) = [node for node in ast.walk(tree) if isinstance(node, ast.For)]
    stores = [node.id for node in ast.walk(loop) if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store)]
    assert "total" in stores
    assert all(not name.startswith("tl_mixed_entry_") for name in stores)


def test_sibling_simt_scopes_can_bind_the_same_iter_var():
    tx = tir.IterVar(tvm.ir.Range(0, 32), tir.Var("simtvf_tx", "int32"), tir.IterVar.ThreadIndex, "threadIdx.x")

    def region():
        return tir.SBlock([], [], [], "SIMT_VF", tir.AttrStmt(tx, "thread_extent", 32, tir.Evaluate(tx.var)))

    source = device_source(tir.SeqStmt([region(), region()]), [])
    assert source.count("pto.get_tid_x()") == 2


def test_repeated_physical_sections_preserve_per_core_flag_order():
    def block(role, action, mode, pipe, flag, before=()):
        op = tvm.ir.Op.get("tl.ascend_cross_core_" + action + "_flag")
        signal = tir.Evaluate(tir.call_intrin("handle", op, mode, tir.StringImm(pipe), flag))
        return tir.SBlock([], [], [], role, tir.SeqStmt([*before, signal]) if before else signal)

    tile = tir.decl_buffer((16,), "float16", name="tile", scope="shared.l1")
    fill = tir.Evaluate(tir.call_intrin("handle", tvm.ir.Op.get("tl.ascend_fill_l1"), tir.address_of(tile[0]), 0, 0, 1, 1, 0, 16))
    parts = [
        block("CUBE", "set", 0, "PIPE_FIX", 0, before=[fill]),
        block("VECTOR", "wait", 0, "PIPE_S", 0),
        block("VECTOR", "set", 4, "PIPE_MTE3", 15),
        block("CUBE", "wait", 4, "PIPE_S", 15),
    ]
    tree = ast.parse(device_source(tir.SeqStmt([tir.AllocBuffer(tile), *parts]), []))
    (func,) = [node for node in tree.body if isinstance(node, ast.FunctionDef)]
    sections = [node for node in func.body if isinstance(node, ast.With)]
    assert [ast.literal_eval(node.items[0].context_expr.args[0]) for node in sections] == ["cube", "vector"]
    signals = [
        [
            ast.unparse(s.value)
            for s in node.body
            if isinstance(s, ast.Expr) and isinstance(s.value, ast.Call) and "cross_core" in ast.unparse(s.value.func)
        ]
        for node in sections
    ]
    assert signals == [
        ["tl.ascend_cross_core_set_flag(0, 'PIPE_FIX', 0)", "tl.ascend_cross_core_wait_flag(4, 'PIPE_S', 15)"],
        ["tl.ascend_cross_core_wait_flag(0, 'PIPE_S', 0)", "tl.ascend_cross_core_set_flag(4, 'PIPE_MTE3', 15)"],
    ]

    # A common operation between role blocks gives them different program points.
    shared = tir.decl_buffer((1,), "int32", name="position", scope="local.var")
    separated = tir.SeqStmt([tir.AllocBuffer(shared), tir.AllocBuffer(tile), *parts[:2], tir.BufferStore(shared, 1, [0]), *parts[2:]])
    assert device_source(separated, []).count("with tl.mixed_kernel_section(") == 4
