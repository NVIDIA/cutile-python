# SPDX-FileCopyrightText: Copyright (c) <2026> NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

from dataclasses import dataclass
from typing import Optional, Sequence

from cuda.tile._bytecode import BytecodeVersion, encodings, write_bytecode
from cuda.tile._bytecode.attribute import Dictionary
from cuda.tile._bytecode.basic import encode_varint
from cuda.tile._bytecode.code_builder import CodeBuilder
from cuda.tile._bytecode.debug_info import DebugAttrId
from cuda.tile._bytecode.type import TypeId, TypeTable
from cuda.tile._bytecode.writer import patch_header_preview_flag
from cuda.tile._ir2bytecode import dtype_typeid
from cuda.tile._memory_model import MemorySpace

from .._simt_provider import Access, FragmentSpec, Layout, layout_size
from .._types import Synchronization
from . import attribute as preview_attribute

ACCESS_ATTR_NAME = "cuda_tile.preview$access"

ENCODED_ACCESS = {
    Access.IN: encodings.Access.In,
    Access.OUT: encodings.Access.Out,
    Access.INOUT: encodings.Access.InOut,
}
ENCODED_MEMORY_SPACE = {
    MemorySpace.LOCAL: encodings.MemorySpace.LOCAL,
    MemorySpace.SHARED: encodings.MemorySpace.SMEM,
}
ENCODED_SYNCHRONIZATION = {
    Synchronization.NONE: None,
    Synchronization.WARP: encodings.Synchronization.Warp,
    Synchronization.WARPGROUP: encodings.Synchronization.Warpgroup,
    Synchronization.CTA: encodings.Synchronization.CTA,
}


@dataclass(frozen=True)
class ExternDecl:
    name: str
    fragments: tuple[FragmentSpec, ...]


@dataclass(frozen=True)
class ScratchRequest:
    size: int
    alignment: int


@dataclass(frozen=True)
class ExternImpl:
    name: str
    implements: str
    fragments: tuple[FragmentSpec, ...]
    synchronization: Synchronization = Synchronization.NONE
    scratch: Optional[ScratchRequest] = None


def _layout_tuple(x: tuple) -> preview_attribute.SymbolicTuple:
    nodes = []
    for entry in x:
        if isinstance(entry, int) and not isinstance(entry, bool):
            nodes.append(preview_attribute.SymbolicExprInt(entry))
        elif isinstance(entry, tuple):
            nodes.append(_layout_tuple(entry))
        else:
            raise TypeError(
                f"shape and stride entries must be integers or nested tuples of integers, "
                f"got {type(entry).__name__}")
    return preview_attribute.SymbolicTuple(tuple(nodes))


def _layout_attr(layout: Layout) -> preview_attribute.Layout:
    if not isinstance(layout.shape, tuple) or not isinstance(layout.stride, tuple):
        raise TypeError("A layout must be a (shape, stride) pair of tuples")
    return preview_attribute.Layout(_layout_tuple(layout.shape), _layout_tuple(layout.stride))


def _access_attrs(fragments: Sequence[FragmentSpec]) -> list[Dictionary]:
    return [Dictionary(((ACCESS_ATTR_NAME, preview_attribute.Access(ENCODED_ACCESS[f.access])),))
            for f in fragments]


def _scratch_attr(scratch: Optional[ScratchRequest]):
    if scratch is None:
        return None
    return preview_attribute.ScratchRequest(preview_attribute.SymbolicExprInt(scratch.size),
                                            preview_attribute.SymbolicExprInt(scratch.alignment))


def _alignment_in_elements(fragment: FragmentSpec) -> int:
    # Convert from number of bytes to number of elements.
    if fragment.alignment is None:
        return 1
    return fragment.alignment * 8 // fragment.dtype.bitwidth


def _fragment_typeid(tt: TypeTable, fragment: FragmentSpec) -> TypeId:
    return tt.fragment(
        symbolicShape=_layout_tuple(()),
        shape=tuple(layout_size(mode) for mode in fragment.memory_layout.shape),
        element_type=dtype_typeid(tt, fragment.dtype),
        memory_space=preview_attribute.MemorySpace(ENCODED_MEMORY_SPACE[fragment.memory_space]),
        mem_layout=_layout_attr(fragment.memory_layout),
        fragmap=_layout_attr(fragment.fragmap),
        alignment=preview_attribute.SymbolicExprInt(_alignment_in_elements(fragment)),
    )


def build_extern_decl_bytecode(decls: Sequence[ExternDecl],
                               version: BytecodeVersion) -> bytes:
    if version < BytecodeVersion.V_13_6:
        raise ValueError("Extern functions/decls require bytecode version "
                         f"{BytecodeVersion.V_13_6.as_string()} or later")
    buf = bytearray()
    with write_bytecode(len(decls), buf, version) as w:
        for decl in decls:
            tt = w.type_table
            param_types = [tt.tile(dtype_typeid(tt, f.dtype), f.shape) for f in decl.fragments]
            result_types = [type_id for type_id, fragment in zip(param_types, decl.fragments)
                            if fragment.access is not Access.IN]
            with w.function(decl.name, param_types, result_types,
                            entry_point=False, hints={}, debug_attr=DebugAttrId(0),
                            visibility_private=True,
                            arg_attrs=_access_attrs(decl.fragments),
                            const_params=()):
                pass
    patch_header_preview_flag(buf, version)
    return bytes(buf)


def build_extern_impl_bytecode(impls: Sequence[ExternImpl],
                               version: BytecodeVersion) -> bytes:
    if version < BytecodeVersion.V_13_6:
        raise ValueError("Extern implementations require bytecode version "
                         f"{BytecodeVersion.V_13_6.as_string()} or later")
    buf = bytearray()
    with write_bytecode(len(impls), buf, version) as w:
        for impl in impls:
            param_types = [_fragment_typeid(w.type_table, fragment) for fragment in impl.fragments]
            sig_ty = w.type_table.function(param_types, [])
            with w.function(impl.name, param_types, [],
                            entry_point=False, hints={}, debug_attr=DebugAttrId(0),
                            visibility_private=True, foreign_impl=True,
                            arg_attrs=(), const_params=None):
                op_buf = bytearray()
                builder = CodeBuilder(buf=op_buf, version=w.version,
                                      string_table=w._string_table,
                                      constant_table=w.constant_table,
                                      debug_attr_per_op=[])
                encodings.encode_PreviewExternImplOp(
                    builder,
                    sym_name=impl.name,
                    implements=impl.implements,
                    const_params=None,
                    const_args=None,
                    function_type=sig_ty,
                    arg_attrs=_access_attrs(impl.fragments),
                    res_attrs=None,
                    scratch_smem=_scratch_attr(impl.scratch),
                    config=None,
                    arch=None,
                    frontendABI=None,
                    synchronization=ENCODED_SYNCHRONIZATION[impl.synchronization],
                    provider_score=None,
                    no_effects=False,
                    speculatable=False)

                # strip the opcode from beginning of op_buf
                opcode_prefix = bytearray()
                encode_varint(16388, opcode_prefix)  # opcode of cuda_tile.preview$extern_impl
                assert op_buf.startswith(opcode_prefix)
                w._buf.extend(op_buf[len(opcode_prefix):])
                encode_varint(0, w._buf)  # one region with zero blocks
    patch_header_preview_flag(buf, version)
    return bytes(buf)
