# SPDX-FileCopyrightText: Copyright (c) <2026> NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0
from cuda.lang._ir.op_defs import RawLLVMIntrinsic
from cuda.lang._ir.type_checking_helpers import (
    require_pointer_type,
    require_pointer_in_memory_space,
    tensor_map_descriptor_pointer_like,
    require_constant_enum,
    is_none,
)
from cuda.lang._ir.op_impl.core_api_impl import bitcast
import cuda.lang._datatype as datatype
from cuda.lang._stub._nvvm_support import _implicit_cast_with_fallback
from cuda.lang._exception import TypeCheckingError

from cuda.tile._ir.ir import Var, add_operation_variadic
from cuda.tile._ir.op_impl import (
    ImplRegistry,
    require_constant_int,
    require_integer_scalar_type,
    require_tuple_type,
)
from cuda.tile._memory_model import MemorySpace
from cuda.lang._stub.tensor_map import tensor_map_replace
from cuda.tile._ir.arithmetic_ops import binary_arithmetic_tensorlike
from cuda.tile._ir.core_ops import loosely_typed_const
from cuda.tile._cext import (
    SwizzleMode,
    TensorMapInterleave,
    TensorMapFloatOOBFill,
    SwizzleAtomicity,
    TensorMapDataType
)
from cuda.tile._ir.type import TupleTy

_registry = ImplRegistry()
impl = _registry.impl


def tensor_map_impl_registry() -> ImplRegistry:
    return _registry


def _tensor_map_replace_add_operation(descriptor: Var, intrinsic_suffix: str, *args: Var):
    add_operation_variadic(
        RawLLVMIntrinsic,
        (),
        intrinsic=f"llvm.nvvm.tensormap.replace.{intrinsic_suffix}",
        operands_=(descriptor, *args)
    )


def _verify_integral(vars: Var | tuple[Var, ...],
                     dtypes: datatype.DType | tuple[datatype.DType, ...]):
    if not isinstance(vars, tuple) and not isinstance(dtypes, tuple):
        require_integer_scalar_type(vars)
        return _implicit_cast_with_fallback(vars, dtypes, "tensor_map replace")

    vars_out = ()
    for var, dtype in zip(vars, dtypes, strict=True):
        require_integer_scalar_type(var)
        vars_out += (_implicit_cast_with_fallback(var, dtype, "tensor_map replace"),)
    return vars_out


def _replace_axis_value_pairs(var: Var, descriptor: Var, message: str, fn):
    require_tuple_type(var)
    vals = var.get_aggregate().items
    if len(vals) == 0:
        raise TypeCheckingError(message)
    pairs = vals if isinstance(vals[0].get_type(), TupleTy) else (var,)
    for pair_var in pairs:
        require_tuple_type(pair_var)
        pair = pair_var.get_aggregate().items
        if len(pair) != 2:
            raise TypeCheckingError(message)
        fn(descriptor, *pair)


@impl(tensor_map_replace)
def tensor_map_replace_c_impl(
    descriptor: Var,
    address: Var,
    interleave: Var,
    fill_mode: Var,
    element_type: Var,
    swizzle_atomicity: Var,
    swizzle_mode: Var,
    rank: Var,
    global_dim: Var,
    global_stride: Var,
    box_dim: Var,
    element_stride: Var,
) -> None:
    descriptor = tensor_map_descriptor_pointer_like(
        descriptor, memory_spaces=(MemorySpace.GLOBAL, MemorySpace.SHARED)
    )
    if not is_none(address):
        tensor_map_replace_global_address_impl(descriptor, address)
    if not is_none(interleave):
        tensor_map_replace_interleave_layout_impl(descriptor, interleave)
    if not is_none(fill_mode):
        tensor_map_replace_fill_mode_impl(descriptor, fill_mode)
    if not is_none(element_type):
        tensor_map_replace_element_type_impl(descriptor, element_type)
    if not is_none(swizzle_atomicity):
        tensor_map_replace_swizzle_atomicity_impl(descriptor, swizzle_atomicity)
    if not is_none(swizzle_mode):
        tensor_map_replace_swizzle_mode_impl(descriptor, swizzle_mode)
    if not is_none(rank):
        tensor_map_replace_rank_impl(descriptor, rank)
    if not is_none(global_dim):
        _replace_axis_value_pairs(
            global_dim, descriptor,
            "global_dim must be an (axis, value) pair", tensor_map_replace_global_dim_impl
        )
    if not is_none(global_stride):
        _replace_axis_value_pairs(
            global_stride, descriptor,
            "global_stride must be an (axis, value) pair", tensor_map_replace_global_stride_impl
        )
    if not is_none(box_dim):
        _replace_axis_value_pairs(
            box_dim, descriptor,
            "box_dim must be an (axis, value) pair", tensor_map_replace_box_dim_impl
        )
    if not is_none(element_stride):
        _replace_axis_value_pairs(
            element_stride, descriptor,
            "element_stride must be an (axis, value) pair", tensor_map_replace_element_stride_impl
        )


def tensor_map_replace_global_address_impl(descriptor: Var, new_address: Var):
    require_pointer_type(new_address)
    require_pointer_in_memory_space(new_address, (MemorySpace.GLOBAL, MemorySpace.GENERIC))
    new_address = bitcast(new_address, datatype.int64)
    _tensor_map_replace_add_operation(descriptor, "global.address", new_address)


def tensor_map_replace_global_dim_impl(descriptor: Var, axis: Var, new_dim: Var):
    require_constant_int(axis)
    axis, new_dim = _verify_integral((axis, new_dim), (datatype.int32, datatype.int32))
    _tensor_map_replace_add_operation(descriptor, "global.dim", axis, new_dim)


def tensor_map_replace_global_stride_impl(descriptor: Var, axis: Var, new_stride: Var):
    require_constant_int(axis)
    axis, new_stride = _verify_integral((axis, new_stride), (datatype.int32, datatype.int64))
    if not 1 <= axis.get_constant() <= 4:
        raise TypeCheckingError("global_stride axis must be between 1 and 4, \
                                axis 0 has implicit contiguous spacing")
    axis = binary_arithmetic_tensorlike("sub", axis, loosely_typed_const(1))
    _tensor_map_replace_add_operation(descriptor, "global.stride", axis, new_stride)


def tensor_map_replace_box_dim_impl(descriptor: Var, axis: Var, new_dim: Var):
    require_constant_int(axis)
    axis, new_dim = _verify_integral((axis, new_dim), (datatype.int32, datatype.int32))
    _tensor_map_replace_add_operation(descriptor, "box.dim", axis, new_dim)


def tensor_map_replace_interleave_layout_impl(descriptor: Var, new_interleave: Var):
    interleave = require_constant_enum(new_interleave, TensorMapInterleave)
    match interleave:
        case TensorMapInterleave.NONE: interleave = loosely_typed_const(0)
        case TensorMapInterleave.INTERLEAVE_16B: interleave = loosely_typed_const(1)
        case TensorMapInterleave.INTERLEAVE_32B: interleave = loosely_typed_const(2)
    _tensor_map_replace_add_operation(descriptor, "interleave.layout", interleave)


def tensor_map_replace_fill_mode_impl(descriptor: Var, new_fill_mode: Var):
    oob_fill = require_constant_enum(new_fill_mode, TensorMapFloatOOBFill)
    match oob_fill:
        case TensorMapFloatOOBFill.NONE: oob_fill = loosely_typed_const(0)
        case TensorMapFloatOOBFill.NAN_REQUEST_ZERO_FMA: oob_fill = loosely_typed_const(1)
    _tensor_map_replace_add_operation(descriptor, "fill.mode", oob_fill)


def tensor_map_replace_element_type_impl(descriptor: Var, new_element_type: Var):
    elemtype = require_constant_enum(new_element_type, TensorMapDataType)
    match elemtype:
        case TensorMapDataType.UINT8: elemtype = loosely_typed_const(0)
        case TensorMapDataType.UINT16: elemtype = loosely_typed_const(1)
        case TensorMapDataType.UINT32: elemtype = loosely_typed_const(2)
        case TensorMapDataType.INT32: elemtype = loosely_typed_const(3)
        case TensorMapDataType.UINT64: elemtype = loosely_typed_const(4)
        case TensorMapDataType.INT64: elemtype = loosely_typed_const(5)
        case TensorMapDataType.FLOAT16: elemtype = loosely_typed_const(6)
        case TensorMapDataType.FLOAT32: elemtype = loosely_typed_const(7)
        case TensorMapDataType.FLOAT32_FTZ: elemtype = loosely_typed_const(8)
        case TensorMapDataType.FLOAT64: elemtype = loosely_typed_const(9)
        case TensorMapDataType.BFLOAT16: elemtype = loosely_typed_const(10)
        case TensorMapDataType.TFLOAT32: elemtype = loosely_typed_const(11)
        case TensorMapDataType.TFLOAT32_FTZ: elemtype = loosely_typed_const(12)

        # FIXME: are the next 3 correct?
        case TensorMapDataType._16U4_ALIGN8B: elemtype = loosely_typed_const(13)
        case TensorMapDataType._16U4_ALIGN16B: elemtype = loosely_typed_const(14)
        case TensorMapDataType._16U6_ALIGN16B: elemtype = loosely_typed_const(15)
    _tensor_map_replace_add_operation(descriptor, "elemtype", elemtype)


def tensor_map_replace_element_stride_impl(descriptor: Var, axis: Var, new_stride: Var):
    require_constant_int(axis)
    axis, new_stride = _verify_integral((axis, new_stride), (datatype.int32, datatype.int32))
    _tensor_map_replace_add_operation(descriptor, "element.stride", axis, new_stride)


def tensor_map_replace_rank_impl(descriptor: Var, new_rank: Var):
    new_rank = _verify_integral(new_rank, datatype.int32)
    new_rank = binary_arithmetic_tensorlike("sub", new_rank, loosely_typed_const(1))
    _tensor_map_replace_add_operation(descriptor, "rank", new_rank)


def tensor_map_replace_swizzle_atomicity_impl(descriptor: Var, new_swizzle_atomicity: Var):
    atomicity = require_constant_enum(new_swizzle_atomicity, SwizzleAtomicity)
    match atomicity:
        case SwizzleAtomicity.SWIZZLE_ATOMICITY_16B: atomicity = loosely_typed_const(0)
        case SwizzleAtomicity.SWIZZLE_ATOMICITY_32B: atomicity = loosely_typed_const(1)
        case SwizzleAtomicity.SWIZZLE_ATOMICITY_32B_FLIP_8B: atomicity = loosely_typed_const(2)
        case SwizzleAtomicity.SWIZZLE_ATOMICITY_64B: atomicity = loosely_typed_const(3)
    _tensor_map_replace_add_operation(descriptor, "swizzle.atomicity", atomicity)


def tensor_map_replace_swizzle_mode_impl(descriptor: Var, new_swizzle_mode: Var):
    swizzle_mode = require_constant_enum(new_swizzle_mode, SwizzleMode)
    match swizzle_mode:
        case SwizzleMode.SWIZZLE_NONE: swizzle_mode = loosely_typed_const(0)
        case SwizzleMode.SWIZZLE_32B: swizzle_mode = loosely_typed_const(1)
        case SwizzleMode.SWIZZLE_64B: swizzle_mode = loosely_typed_const(2)
        case SwizzleMode.SWIZZLE_128B: swizzle_mode = loosely_typed_const(3)
        case _: raise TypeCheckingError("Only swizzle modes: SWIZZLE_NONE, SWIZZLE_32B,"
                                        "SWIZZLE_64B, and SWIZZLE_128B are supported")
    _tensor_map_replace_add_operation(descriptor, "swizzle.mode", swizzle_mode)
