"""Control normalization snapshots mutable memory before scheduling splits tasks."""

import pytest
from tilelang import tvm
from tilelang.ascend import transform
from tvm import tirx
from testing.ascend._ir import kernel, nodes


@pytest.mark.parametrize("control", ["condition", "loop-bound"])
def test_control_read_is_snapshotted_before_body_mutates_it(control):
    pred = tirx.decl_buffer((1,), "int32", name="pred", scope="shared.dyn")
    write = tirx.BufferStore(pred, 0, [0])
    if control == "condition":
        body = tirx.IfThenElse(pred[0] > 0, write, tirx.BufferStore(pred, 1, [0]))
    else:
        body = tirx.For(tirx.Var("i", "int32"), 0, pred[0], tirx.ForKind.SERIAL, write)
    before = kernel(body, buffers=[pred])
    after = transform.NormalizeControlFlowForSchedule()(before)
    (snapshot,) = nodes(after, tirx.Bind)
    (load,) = nodes(snapshot.value, tirx.BufferLoad)
    assert load.buffer.same_as(pred)
    if control == "condition":
        (branch,) = nodes(after, tirx.IfThenElse)
        assert branch.condition.same_as(snapshot.var)
        assert isinstance(branch.then_case, tirx.BufferStore) and isinstance(branch.else_case, tirx.BufferStore)
    else:
        (loop,) = nodes(after, tirx.For)
        assert loop.extent.same_as(snapshot.var)
    before_snapshot, after_snapshot = after["main"].body.block.body.seq
    assert before_snapshot.same_as(snapshot)
    tvm.ir.assert_structural_equal(nodes(after_snapshot, tirx.BufferStore)[0], write)


def test_private_constant_read_requires_a_dominating_store():
    slot = tirx.decl_buffer((1,), "int32", name="slot", scope="local.var")
    out = tirx.decl_buffer((2,), "int32", name="out")
    body = tirx.SeqStmt(
        [
            tirx.BufferStore(out, slot[0], [0]),
            tirx.BufferStore(slot, 7, [0]),
            tirx.BufferStore(out, slot[0], [1]),
        ]
    )
    after = transform.NormalizeControlFlowForSchedule()(kernel(body, buffers=[slot], params=[out]))
    outputs = [s for s in nodes(after, tirx.BufferStore) if s.buffer.same_as(out)]
    assert isinstance(outputs[0].value, tirx.BufferLoad)
    assert isinstance(outputs[1].value, tirx.IntImm) and int(outputs[1].value) == 7


@pytest.mark.parametrize("kind", ["branch", "loop", "different-write", "alias", "address", "opaque", "scope"])
def test_private_constant_facts_do_not_escape_control_or_memory(kind):
    flag = tirx.Var("flag", "int32")
    slot = tirx.decl_buffer((1,), "int32", name="slot", scope="local.var")
    out = tirx.decl_buffer((1,), "int32", name="out")
    store = tirx.BufferStore(slot, 7, [0])
    if kind == "branch":
        prefix = [tirx.IfThenElse(flag > 0, store, None)]
    elif kind == "loop":
        prefix = [tirx.For(tirx.Var("i", "int32"), 0, flag, tirx.ForKind.SERIAL, store)]
    elif kind == "different-write":
        prefix = [store, tirx.BufferStore(slot, 9, [0])]
    elif kind == "alias":
        view = tirx.decl_buffer((1,), "int32", name="view", data=slot.data, scope="local.var")
        prefix = [store, tirx.BufferStore(view, 9, [0])]
    elif kind == "address":
        prefix = [store, tirx.Evaluate(tirx.address_of(slot[0]))]
    elif kind == "opaque":
        prefix = [store, tirx.Evaluate(tirx.call_extern("int32", "may_write", slot.data))]
    else:
        prefix = [store]
    consumer = tirx.BufferStore(out, slot[0], [0])
    if kind == "scope":
        consumer = tirx.AttrStmt(flag, "pragma_scope", 1, consumer)
    body = tirx.SeqStmt([*prefix, consumer])
    after = transform.NormalizeControlFlowForSchedule()(kernel(body, buffers=[slot], params=[out, flag]))
    (consumer,) = [s for s in nodes(after, tirx.BufferStore) if s.buffer.same_as(out)]
    assert isinstance(consumer.value, tirx.BufferLoad) and consumer.value.buffer.same_as(slot)
