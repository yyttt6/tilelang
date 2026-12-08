"""Compile authored C++ routines for the corresponding VPTO device core."""

import ast
import hashlib
import json
import os
from pathlib import Path
import subprocess

from tilelang.contrib.bisheng import find_bisheng_path, normalize_options
from tilelang.env import env


_CPP_TYPES = {
    "bool": "bool",
    "float16": "half",
    "bfloat16": "bfloat16_t",
    "float32": "float",
    "int8": "int8_t",
    "uint8": "uint8_t",
    "int16": "int16_t",
    "uint16": "uint16_t",
    "int32": "int32_t",
    "uint32": "uint32_t",
    "int64": "int64_t",
    "uint64": "uint64_t",
}


def _options(configs, flags):
    device = (configs or {}).get("tl.device_compile_flags", [])
    if not isinstance(device, str):
        device = list(device)
    return normalize_options(device) + normalize_options(flags)


_SPACES = {"gm": "__gm__", "ub": "__ubuf__", "mat": "__cbuf__", "left": "__ca__", "right": "__cb__", "acc": "__cc__"}
_PRELUDE_HEADERS = "#include <tl_templates/ascend/common.h>\n#include <tl_templates/ascend/debug.h>\n"


def _device_compiler(options, core="vector", prelude=False):
    sdk = Path(os.environ["ASCEND_HOME_PATH"])
    arch = os.environ.get("PTO_AICORE_ARCH", "dav-c310")
    if core not in ("cube", "vector"):
        raise ValueError(f"Unknown PTO device core {core!r}")
    suffix = "cube" if core == "cube" else "vec"
    template_flags = ["-I", env.TILELANG_TEMPLATE_PATH] if prelude else []
    return [
        find_bisheng_path(),
        "-xcce",
        "-std=c++20" if prelude else "-std=c++17",
        "-O2",
        "-fenable-matrix",
        "--cce-aicore-enable-tl",
        "--cce-aicore-only",
        f"--cce-aicore-arch={arch}-{suffix}",
        "-DREGISTER_BASE",
        "-I",
        str(sdk / "asc/include"),
        "-I",
        str(sdk / "asc"),
        "-I",
        str(sdk / "include"),
        *template_flags,
        *options,
    ]


def _preludes(func):
    from tvm import tirx
    from tvm.tirx.stmt_functor import ir_transform

    blocks = []

    def visit(node):
        source = None
        if isinstance(node, tirx.AttrStmt) and node.attr_key == "pragma_import_c":
            source = node.value
        elif isinstance(node, tirx.SBlock):
            source = node.annotations.get("pragma_import_c")
        if source is not None:
            text = source.value if isinstance(source, tirx.StringImm) else str(source)
            blocks.append(text)

    ir_transform(func.body, visit, None, ["tirx.AttrStmt", "tirx.SBlock"])
    return "\n\n".join(blocks)


def _header_digest(options, prelude):
    if prelude:
        # Core-dependent #includes may differ. A prelude may also explicitly
        # reject one core with #error; only a successful preprocessing can
        # produce a kernel for that core.
        hashes = hashlib.sha256()
        errors = []
        for core in ("cube", "vector"):
            cmd = [*_device_compiler(options, core, prelude=True), "-E", "-P", "-"]
            result = subprocess.run(cmd, input=(_PRELUDE_HEADERS + prelude).encode(), capture_output=True)
            if result.returncode:
                errors.append(result.stderr.decode(errors="replace"))
            else:
                hashes.update(core.encode() + hashlib.sha256(result.stdout).digest())
        if len(errors) == 2:
            raise RuntimeError("Cannot preprocess PTO device prelude:\n" + "\n".join(errors))
        return hashes.hexdigest()
    if not any(f.startswith(("-include", "-imacros")) for f in options):
        return None
    # Preprocessing resolves nested includes, search paths and conditional macros
    # exactly as the device wrapper's translation unit does.
    result = subprocess.run([*_device_compiler(options), "-E", "-P", "-"], input=b"", capture_output=True)
    if result.returncode:
        raise RuntimeError(f"Cannot preprocess PTO device headers:\n{result.stderr.decode(errors='replace')}")
    return hashlib.sha256(result.stdout).hexdigest()


def device_header_digest(configs, flags, func):
    return _header_digest(_options(configs, flags), _preludes(func))


def source_import_digest(source, configs):
    """Account for external files when a generated module enters PTOBinaryCache."""
    if "tl.call_cpp_" not in source:
        return None
    units = set()
    for node in ast.walk(ast.parse(source)):
        if not (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id == "tl"
        ):
            continue
        if node.func.attr == "call_cpp_vector":
            units.add("")
        elif node.func.attr == "call_cpp_device":
            units.add(ast.literal_eval(node.args[2]))
    if not units:
        return None
    options = _options(configs, None)
    digests = [_header_digest(options, prelude) for prelude in sorted(units)]
    return hashlib.sha256(json.dumps([options, digests]).encode()).hexdigest()


def compile_vector_imports(imports, directory, configs, flags):
    source = Path(directory) / "vector_imports.cpp"
    bitcode = source.with_suffix(".bc")
    wrappers = ["#include <stdint.h>"]
    for symbol, (name, elements) in sorted(imports.items()):
        try:
            params = [f"__ubuf__ {_CPP_TYPES[t]} *a{i}" for i, t in enumerate(elements)]
        except KeyError as exc:
            raise TypeError(f"Unsupported UB element type in imported function {name}: {exc.args[0]}") from exc
        args = ", ".join(f"a{i}" for i in range(len(params)))
        wrappers.append(f'extern "C" __aicore__ void {symbol}({", ".join(params)}) {{ {name}({args}); }}')
    source.write_text("\n".join(wrappers) + "\n")
    return _compile_bitcode(source, bitcode, _device_compiler(_options(configs, flags)))


def _compile_bitcode(source, bitcode, compiler):
    # The linked VPTO module goes through the CCE device pipeline once. Running
    # that pipeline here as well adds the scalar UB virtual base twice.
    cmd = [*compiler, "-Xclang", "-disable-llvm-passes", "-c", "-emit-llvm", str(source), "-o", str(bitcode)]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode:
        raise RuntimeError(f"PTO device import compilation failed:\n{result.stderr}")
    return str(bitcode)


def compile_prelude_imports(imports, directory, configs, flags):
    groups = {}
    for symbol, (core, name, prelude, operands) in sorted(imports.items()):
        params = []
        for i, operand in enumerate(operands):
            space, sep, dtype = operand.partition(":")
            if sep:
                params.append(f"{_SPACES[space]} {_CPP_TYPES[dtype]} *a{i}")
            else:
                params.append(f"{_CPP_TYPES[operand]} a{i}")
        args = ", ".join(f"a{i}" for i in range(len(params)))
        wrapper = f'extern "C" __aicore__ void {symbol}({", ".join(params)}) {{ {name}({args}); }}'
        groups.setdefault((core, prelude), []).append(wrapper)
    flags_out = []
    for i, ((core, prelude), wrappers) in enumerate(groups.items()):
        source = Path(directory) / f"{core}_prelude_{i}.cpp"
        source.write_text(_PRELUDE_HEADERS + prelude + "\n\n" + "\n".join(wrappers) + "\n")
        compiler = _device_compiler(_options(configs, flags), core, prelude=True)
        bitcode = _compile_bitcode(source, source.with_suffix(".bc"), compiler)
        flags_out.append(f"--vpto-{core}-link-bitcode={bitcode}")
    return flags_out
