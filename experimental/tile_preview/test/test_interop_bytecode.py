# SPDX-FileCopyrightText: Copyright (c) <2026> NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

import math

import pytest

import cuda.tile as ct
from cuda.tile._bytecode import BytecodeVersion
from cuda.tile._compile import _bytecode_to_mlir_text
from cuda.tile._memory_model import MemorySpace
from cuda.tile_preview._types import Synchronization
from cuda.tile_preview._simt_provider import Access, FragmentSpec, Layout
from cuda.tile_preview._bytecode.interop import (
    ExternDecl, ExternImpl,
    build_extern_decl_bytecode, build_extern_impl_bytecode,
)

from _util import SIMT_INTEROP_MIN_VERSION, requires_tileiras


def _disasm(bytecode: bytes) -> str:
    return _bytecode_to_mlir_text(bytecode, preview_features=("simt",))


def _fragment(dtype=ct.float32, shape=(128,), access=Access.INOUT,
              memory_space=MemorySpace.LOCAL, memory_layout=((1,), (1,)),
              fragmap=None):
    if fragmap is None:
        fragmap = ((math.prod(shape), 1, 1), (1, 0, 0))
    return FragmentSpec(access, memory_space, Layout(*memory_layout), Layout(*fragmap),
                        dtype, shape)


@requires_tileiras(SIMT_INTEROP_MIN_VERSION)
def test_build_extern_decl_bytecode():
    decl = ExternDecl("func_name", (
        _fragment(ct.int32, (), Access.IN),
        _fragment(ct.float32, (4, 4), Access.OUT),
        _fragment(ct.float32, (8,), Access.INOUT),
    ))
    text = _disasm(build_extern_decl_bytecode([decl], SIMT_INTEROP_MIN_VERSION))
    assert "preview$func extern @func_name" in text, "expected function name"
    assert "%arg0: tile<i32>" in text, "expected input fragment_0"
    assert "%arg1: tile<4x4xf32>" in text, "expected input fragment_1"
    assert "%arg2: tile<8xf32>" in text, "expected input fragment_2"
    assert "-> (tile<4x4xf32>, tile<8xf32>)" in text, "expected 2 output fragments"


@requires_tileiras(SIMT_INTEROP_MIN_VERSION)
def test_build_extern_decl_bytecode_multiple_decls():
    decl1 = ExternDecl("func_name_1", (
        _fragment(ct.int32, (1,), Access.INOUT),
    ))
    decl2 = ExternDecl("func_name_2", (
        _fragment(ct.float32, (4, 4), Access.OUT),
    ))
    text = _disasm(build_extern_decl_bytecode([decl1, decl2], SIMT_INTEROP_MIN_VERSION))
    assert "preview$func extern @func_name_1" in text
    assert "preview$func extern @func_name_2" in text


@requires_tileiras(SIMT_INTEROP_MIN_VERSION)
def test_build_extern_impl_bytecode():
    frag = _fragment(
        ct.float32, (8, 8), Access.OUT, MemorySpace.SHARED,
        memory_layout=((8, 8), (8, 1)),
        fragmap=((1, 128, (8, 8)), (0, 0, (8, 1))))
    impl = ExternImpl("impl_name", "interface_name", (frag,),
                      synchronization=Synchronization.CTA)
    text = _disasm(build_extern_impl_bytecode([impl], SIMT_INTEROP_MIN_VERSION))
    assert "preview$extern_impl @impl_name implements @interface_name" in text
    assert "preview$fragment<8x8xf32, smem" in text
    assert "fragmap = <(1, 128, (8, 8)):(0, 0, (8, 1))>" in text
    assert "synchronization = #cuda_tile<preview$synchronization<cta>>" in text


@requires_tileiras(SIMT_INTEROP_MIN_VERSION)
def test_build_extern_impl_bytecode_multiple_impls():
    impl1 = ExternImpl("impl_name_1", "interface_name_1", (_fragment(),),
                       synchronization=Synchronization.CTA)
    impl2 = ExternImpl("impl_name_2", "interface_name_2", (_fragment(),))
    text = _disasm(build_extern_impl_bytecode([impl1, impl2], SIMT_INTEROP_MIN_VERSION))
    assert "preview$extern_impl @impl_name_1 implements @interface_name_1" in text
    assert "preview$extern_impl @impl_name_2 implements @interface_name_2" in text


@pytest.mark.parametrize("version", [BytecodeVersion.V_13_4, BytecodeVersion.V_13_5])
def test_extern_entries_require_13_6(version):
    with pytest.raises(ValueError, match="13.6"):
        build_extern_decl_bytecode([ExternDecl("func_name", (_fragment(),))], version)
    with pytest.raises(ValueError, match="13.6"):
        build_extern_impl_bytecode(
            [ExternImpl("impl_name", "interface_name", (_fragment(),))], version)
