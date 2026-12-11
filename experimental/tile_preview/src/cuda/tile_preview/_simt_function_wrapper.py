# SPDX-FileCopyrightText: Copyright (c) <2026> NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

import hashlib
import linecache
from types import FunctionType
from typing import Sequence

from ._simt_provider import (
    FragmentSpec, ScratchSharedMemSpec, scratch_shared_mem_offsets,
)

_LANG_IMPORT_ALIAS = "__simt_cl"
_USER_FUNCTION = "__simt_user_function"
_WRAPPER_FUNCTION = "__simt_wrapper"


def _build_function(source: str, namespace: dict, name: str) -> FunctionType:
    """Compile the source text into a function and writes linecache entry so cuda-lang can find it.
    """
    filename = f"<simt_{hashlib.sha256(source.encode()).hexdigest()[:16]}>"
    linecache.cache[filename] = (len(source), None, source.splitlines(True), filename)
    globals_ = dict(namespace)
    exec(compile(source, filename, "exec"), globals_)
    function = globals_[_WRAPPER_FUNCTION]
    function.__name__ = function.__qualname__ = name
    return function


def simt_call_function_wrapper(function: FunctionType,
                               args: Sequence[FragmentSpec | ScratchSharedMemSpec]
                               ) -> FunctionType:
    """The device function for calling `function` with the fragments and scratch arrays of `args`.

    The compiler passes one pointer per fragment, plus one trailing pointer to the scratch
    shared memory if there are scratch arrays. The wrapper rebuilds each fragment as a
    `cl.Array` with the shape and strides of the fragment's memory layout, rebuilds each
    scratch array from the scratch pointer at its aligned offset, and calls the user function
    with one argument per entry of `args`, in order.

    For a function `fn(samples, shared_0, out, shared_1)` called with two fragments of layout
    ``((1,), (1,))`` and two `int32` scratch arrays of 256 elements, the generated module is::

        import cuda.lang as __simt_cl


        def __simt_wrapper(__p0, __p1, __scratch_ptr):
            __f0 = __simt_cl.Array.from_parts(__p0, (1,), (1,))
            __f1 = __simt_cl.Array.from_parts(__p1, (1,), (1,))
            __scratch_0 = __simt_cl.Array.from_parts(__scratch_ptr, (256,))
            __scratch_1 = __simt_cl.Array.from_parts(__scratch_ptr + 256, (256,))
            __simt_user_function(__f0, __scratch_0, __f1, __scratch_1)

    When the scratch arrays have different dtypes, the pointer is advanced in bytes and cast
    to each array's pointer type instead, e.g. for a `float32` array at byte offset 1024::

        __scratch_1 = __simt_cl.Array.from_parts(
            __simt_cl.bitcast(__scratch_ptr + 1024,
                              __simt_cl.pointer_dtype(__simt_cl.float32,
                                                      __simt_cl.MemorySpace.SHARED)),
            (64,))
    """
    fragments = [arg for arg in args if isinstance(arg, FragmentSpec)]
    scratch = [arg for arg in args if isinstance(arg, ScratchSharedMemSpec)]
    parameters = [f"__p{i}" for i in range(len(fragments))]
    if scratch:
        parameters.append("__scratch_ptr")
    lines = [f"def {_WRAPPER_FUNCTION}({', '.join(parameters)}):"]
    typed = len({array.dtype for array in scratch}) == 1
    element_size = scratch[0].dtype.bitwidth // 8 if typed else None
    arguments, fragment_index, scratch_index = [], 0, 0
    offsets = iter(scratch_shared_mem_offsets(scratch))
    for arg in args:
        if isinstance(arg, ScratchSharedMemSpec):
            offset = next(offsets)
            if typed:
                element_offset = offset // element_size
                pointer = f"__scratch_ptr + {element_offset}" if element_offset else "__scratch_ptr"
            else:
                byte_offset = f"__scratch_ptr + {offset}" if offset else "__scratch_ptr"
                pointer = (f"{_LANG_IMPORT_ALIAS}.bitcast({byte_offset}, "
                           f"{_LANG_IMPORT_ALIAS}.pointer_dtype("
                           f"{_LANG_IMPORT_ALIAS}.{arg.dtype.name}, "
                           f"{_LANG_IMPORT_ALIAS}.MemorySpace.SHARED))")
            name = f"__scratch_{scratch_index}"
            lines.append(f"    {name} = {_LANG_IMPORT_ALIAS}.Array.from_parts("
                         f"{pointer}, {arg.shape!r})")
            scratch_index += 1
        else:
            name = f"__f{fragment_index}"
            layout = arg.memory_layout
            lines.append(f"    {name} = {_LANG_IMPORT_ALIAS}.Array.from_parts("
                         f"{parameters[fragment_index]}, {layout.shape!r}, {layout.stride!r})")
            fragment_index += 1
        arguments.append(name)
    lines.append(f"    {_USER_FUNCTION}({', '.join(arguments)})")
    source = f"import cuda.lang as {_LANG_IMPORT_ALIAS}\n\n\n" + "\n".join(lines) + "\n"
    return _build_function(source, {_USER_FUNCTION: function},
                           function.__name__)


def elementwise_function_wrapper(function: FunctionType) -> FunctionType:
    """Wrap a Python function for `simt_map`, which invokes user function per element.

        import cuda.lang as __simt_cl


        def __simt_wrapper(__ptr):
            __r = __simt_user_function(__ptr[0])
            __simt_cl.static_assert(
                not isinstance(__r, tuple),
                "simt_map: the function must return a single element, not a tuple")
            __ptr[0] = __r
    """
    source = (f"import cuda.lang as {_LANG_IMPORT_ALIAS}\n\n\n"
              f"def {_WRAPPER_FUNCTION}(__ptr):\n"
              f"    __r = {_USER_FUNCTION}(__ptr[0])\n"
              f"    {_LANG_IMPORT_ALIAS}.static_assert(\n"
              f"        not isinstance(__r, tuple),\n"
              f"        \"simt_map: the function must return a single element, not a tuple\")\n"
              f"    __ptr[0] = __r\n")
    return _build_function(source, {_USER_FUNCTION: function}, function.__name__)
