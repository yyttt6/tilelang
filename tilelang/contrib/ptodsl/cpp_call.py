"""Trace a statement call to an authored C++ device function."""

import hashlib
import json
import re

from ptoas.mlir.dialects import func
from ptoas.mlir.ir import ArrayAttr, FunctionType, InsertionPoint, StringAttr, SymbolTable

from .common import unwrap_surface_value


def _call_external(name, symbol, operands, attributes):
    values = [unwrap_surface_value(p) for p in operands]
    signature = FunctionType.get([v.type for v in values], [])
    owner = InsertionPoint.current.block.owner
    while owner.operation.name != "builtin.module":
        owner = owner.operation.parent
    symbols = SymbolTable(owner.operation)
    try:
        decl = symbols[symbol]
    except KeyError:
        with InsertionPoint.at_block_begin(owner.operation.regions[0].blocks[0]):
            decl = func.FuncOp(symbol, signature, visibility="private")
            for key, value in attributes.items():
                decl.attributes[key] = value
    if decl.attributes["function_type"].value != signature:
        raise TypeError(f"Inconsistent PTO operand types in calls to {name}")
    func.CallOp([], symbol, values)


def call_cpp_vector(name, element_types, *pointers):
    if not re.fullmatch(r"(?:[A-Za-z_][A-Za-z_0-9]*::)+[A-Za-z_][A-Za-z_0-9]*", name):
        raise ValueError(f"Invalid qualified C++ device function name: {name!r}")
    if not pointers or len(pointers) != len(element_types):
        raise ValueError("A vector device call requires an element type for every UB pointer")
    identity = "\0".join((name, *element_types))
    symbol = "__tilelang_cpp_vec_" + hashlib.sha256(identity.encode()).hexdigest()
    _call_external(
        name,
        symbol,
        pointers,
        {
            "tilelang.cpp_callee": StringAttr.get(name),
            "tilelang.ub_elements": ArrayAttr.get([StringAttr.get(t) for t in element_types]),
        },
    )


def call_cpp_device(core, name, prelude, types, *operands):
    if core not in ("cube", "vector") or not re.fullmatch(r"(?:[A-Za-z_]\w*::)*[A-Za-z_]\w*", name, re.ASCII):
        raise ValueError(f"Invalid {core!r} C++ device import: {name!r}")
    if len(types) != len(operands):
        raise ValueError(f"Missing C++ operand types for {name}")
    record = json.dumps([core, name, prelude, types], ensure_ascii=True)
    symbol = "__tilelang_cpp_" + hashlib.sha256(record.encode()).hexdigest()
    _call_external(name, symbol, operands, {"tilelang.cpp_device": StringAttr.get(record)})


def _declarations(op):
    if op.name == "func.func":
        yield op
    if op.name == "builtin.module":
        for child in op.regions[0].blocks[0].operations:
            yield from _declarations(child.operation)


def vector_imports(module):
    """Collect the header-defined vector routines in the traced kernel modules."""
    result = {}
    for op in _declarations(module.operation):
        attrs = op.attributes
        if "tilelang.cpp_callee" in attrs:
            signature = (attrs["tilelang.cpp_callee"].value, [a.value for a in attrs["tilelang.ub_elements"]])
            symbol = attrs["sym_name"].value
            if result.setdefault(symbol, signature) != signature:
                raise ValueError(f"Conflicting C++ device imports for {symbol}")
    return result


def prelude_imports(module):
    result = {}
    for op in _declarations(module.operation):
        attrs = op.attributes
        if "tilelang.cpp_device" in attrs:
            signature = json.loads(attrs["tilelang.cpp_device"].value)
            symbol = attrs["sym_name"].value
            if result.setdefault(symbol, signature) != signature:
                raise ValueError(f"Conflicting C++ device imports for {symbol}")
    return result
