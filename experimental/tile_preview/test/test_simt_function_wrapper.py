# SPDX-FileCopyrightText: Copyright (c) <2026> NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

import linecache

import pytest

import cuda.tile as ct
from cuda import tile_preview as tp
from cuda.tile_preview._simt_function_wrapper import (
    _USER_FUNCTION, _WRAPPER_FUNCTION, _build_function,
    elementwise_function_wrapper, simt_call_function_wrapper,
)
from cuda.tile_preview._simt_provider import (
    Access, FragmentSpec, Layout, ScratchSharedMemSpec,
)
from _util import get_cuda_lang_or_skip


# TODO: remove this when cuda-lang is merged into cuda-tile
@pytest.fixture(scope="session")
def cuda_lang():
    return get_cuda_lang_or_skip()


FRAGMENT = FragmentSpec(Access.INOUT, tp.MemorySpace.LOCAL, Layout((1,), (1,)),
                        Layout((128, 1, 1), (1, 0, 0)), ct.float32, (128,))


def _generated_source(function):
    return "".join(linecache.getlines(function.__code__.co_filename))


def _user_function(*args):
    pass


def test_simt_call_function_wrapper_same_dtype(cuda_lang):
    args = (FRAGMENT,
            ScratchSharedMemSpec((4,), ct.float32),
            ScratchSharedMemSpec((2, 3), ct.float32),
            FRAGMENT,
            ScratchSharedMemSpec((8,), ct.float32),
            FRAGMENT)
    wrapper = simt_call_function_wrapper(_user_function, args)
    assert wrapper.__name__ == "_user_function"
    assert wrapper.__globals__[_USER_FUNCTION] is _user_function
    assert _generated_source(wrapper) == (
        "import cuda.lang as __simt_cl\n\n\n"
        f"def {_WRAPPER_FUNCTION}(__p0, __p1, __p2, __scratch_ptr):\n"
        "    __f0 = __simt_cl.Array.from_parts(__p0, (1,), (1,))\n"
        "    __scratch_0 = __simt_cl.Array.from_parts(__scratch_ptr, (4,))\n"
        "    __scratch_1 = __simt_cl.Array.from_parts(__scratch_ptr + 4, (2, 3))\n"
        "    __f1 = __simt_cl.Array.from_parts(__p1, (1,), (1,))\n"
        "    __scratch_2 = __simt_cl.Array.from_parts(__scratch_ptr + 10, (8,))\n"
        "    __f2 = __simt_cl.Array.from_parts(__p2, (1,), (1,))\n"
        f"    {_USER_FUNCTION}(__f0, __scratch_0, __scratch_1, __f1, __scratch_2, __f2)\n"
    )


def test_simt_call_function_wrapper_mixed_dtype(cuda_lang):
    args = (ScratchSharedMemSpec((1,), ct.float16),
            FRAGMENT,
            ScratchSharedMemSpec((4,), ct.int32),
            ScratchSharedMemSpec((4,), ct.float32))
    wrapper = simt_call_function_wrapper(_user_function, args)
    pointer = "__simt_cl.pointer_dtype(__simt_cl.{}, __simt_cl.MemorySpace.SHARED)"
    assert _generated_source(wrapper) == (
        "import cuda.lang as __simt_cl\n\n\n"
        f"def {_WRAPPER_FUNCTION}(__p0, __scratch_ptr):\n"
        "    __scratch_0 = __simt_cl.Array.from_parts("
        f"__simt_cl.bitcast(__scratch_ptr, {pointer.format('float16')}), (1,))\n"
        "    __f0 = __simt_cl.Array.from_parts(__p0, (1,), (1,))\n"
        "    __scratch_1 = __simt_cl.Array.from_parts("
        f"__simt_cl.bitcast(__scratch_ptr + 4, {pointer.format('int32')}), (4,))\n"
        "    __scratch_2 = __simt_cl.Array.from_parts("
        f"__simt_cl.bitcast(__scratch_ptr + 20, {pointer.format('float32')}), (4,))\n"
        f"    {_USER_FUNCTION}(__scratch_0, __f0, __scratch_1, __scratch_2)\n"
    )


def test_simt_call_function_wrapper_without_scratch(cuda_lang):
    layout = Layout((2, 4), (4, 1))
    fragment = FragmentSpec(Access.IN, tp.MemorySpace.LOCAL, layout,
                            Layout((1, 8, 8), (0, 8, 1)), ct.float32, (64,))
    wrapper = simt_call_function_wrapper(_user_function, (fragment, fragment))
    assert _generated_source(wrapper) == (
        "import cuda.lang as __simt_cl\n\n\n"
        f"def {_WRAPPER_FUNCTION}(__p0, __p1):\n"
        "    __f0 = __simt_cl.Array.from_parts(__p0, (2, 4), (4, 1))\n"
        "    __f1 = __simt_cl.Array.from_parts(__p1, (2, 4), (4, 1))\n"
        f"    {_USER_FUNCTION}(__f0, __f1)\n"
    )


def test_elementwise_function_wrapper(cuda_lang):
    wrapper = elementwise_function_wrapper(_user_function)
    assert wrapper.__name__ == "_user_function"
    assert wrapper.__globals__[_USER_FUNCTION] is _user_function
    assert _generated_source(wrapper) == (
        "import cuda.lang as __simt_cl\n\n\n"
        f"def {_WRAPPER_FUNCTION}(__ptr):\n"
        f"    __r = {_USER_FUNCTION}(__ptr[0])\n"
        "    __simt_cl.static_assert(\n"
        "        not isinstance(__r, tuple),\n"
        "        \"simt_map: the function must return a single element, not a tuple\")\n"
        "    __ptr[0] = __r\n"
    )


def test_build_function_captures_global():
    source = f"def {_WRAPPER_FUNCTION}():\n    return VALUE\n"
    assert _build_function(source, {"VALUE": 1}, "f")() == 1
    assert _build_function(source, {"VALUE": 2}, "f")() == 2


def _make_function_with_unindented_continuation_line():
    def unindented(value):
        return (value +
1)  # noqa: E122, E128
    return unindented


def test_function_with_an_unindented_continuation_line_can_be_wrapped(cuda_lang):
    function = _make_function_with_unindented_continuation_line()
    wrapper = elementwise_function_wrapper(function)
    assert wrapper.__name__ == "unindented"
    assert wrapper.__globals__[_USER_FUNCTION] is function
