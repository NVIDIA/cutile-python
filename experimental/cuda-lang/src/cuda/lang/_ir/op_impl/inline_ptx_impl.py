# SPDX-FileCopyrightText: Copyright (c) <2026> NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

import re
from typing import Sequence

from cuda.tile._datatype import is_pointer_dtype, is_integral
from cuda.tile._exception import InvalidValueError
from cuda.tile._ir.arithmetic_ops import astype
from cuda.tile._ir.op_impl import (
    require_constant_str,
    ImplRegistry, make_type_checking_error,
)
from cuda.tile._ir.core_ops import (
    build_tuple,
)
from cuda.tile._ir.ir import add_operation_variadic
from cuda.lang._exception import TypeCheckingError
import cuda.lang._datatype as datatype
from cuda.tile._ir.type import DTypeSpec, TensorLikeTy
from ..op_defs import InlinePTX, InlineAsmPiece, InlineAsmOutput, \
    InlineAsmInput
from ..type import (
    ScalarTy,
    PointerTy,
    TupleTy,
)
from ..ir import Var
from ..._stub import core_api

_registry = ImplRegistry()
impl = _registry.impl


def inline_ptx_impl_registry() -> ImplRegistry:
    return _registry


@impl(core_api._inline_ptx)
def inline_ptx_impl(ptx_code: Var, args: tuple[Var]) -> Var[TupleTy]:
    ptx_code = require_constant_str(ptx_code)
    args = [_require_arg(x) for x in args]
    results = inline_ptx(ptx_code, *args)
    return build_tuple(results)


def _require_arg(arg: Var) -> Var[TensorLikeTy] | datatype.DType:
    ty = arg.get_type()
    if isinstance(ty, DTypeSpec):
        return ty.dtype

    if not isinstance(ty, ScalarTy | PointerTy):
        raise make_type_checking_error(
            f"Inline PTX inputs must be scalars or pointers,"
            f" but given value has type {ty}", arg)
    return arg


SUPPORTED_BITWIDTHS = (8, 16, 32, 64, 128)
_PTX_BITCAST_DTYPES = {
    datatype.float16: datatype.uint16,
    datatype.bfloat16: datatype.uint16,
    datatype.tfloat32: datatype.uint32,
}


def inline_ptx(ptx_code: str, *args: Var | datatype.DType) -> tuple[Var, ...]:
    inputs = []
    result_types = []
    arg_pieces = []
    result_dtypes = {}
    prefix = []
    suffix = []
    for index, arg in enumerate(args):
        is_output = isinstance(arg, datatype.DType)
        dtype = arg if is_output else arg.get_type().tensor_dtype()
        if dtype.bitwidth not in SUPPORTED_BITWIDTHS:
            raise TypeCheckingError(f"{dtype.bitwidth}-bit arguments are not supported")
        piece = (InlineAsmOutput(len(result_types)) if is_output
                 else InlineAsmInput(len(inputs)))
        transport_dtype = _PTX_BITCAST_DTYPES.get(dtype, dtype)

        if dtype.bitwidth == 8 and dtype != datatype.bool_:
            # Inline asm transports bytes through 16-bit operands, but the supplied
            # PTX sees byte registers regardless of the instruction's operand rules.
            register = f"__cuda_lang_byte_{index}"
            prefix.append(f".reg .b8 {register};\n")
            transport_dtype = datatype.integer_dtype(16, signed=datatype.is_signed(dtype))
            if is_output:
                suffix.extend(("cvt.u16.u8 ", piece, f", {register};\n"))
            else:
                prefix.extend((f"cvt.u8.u16 {register}, ", piece, ";\n"))
            arg_pieces.append(register)
        else:
            arg_pieces.append(piece)

        if transport_dtype != dtype:
            if is_output:
                result_dtypes[piece.index] = dtype
            else:
                arg = _convert_ptx_operand(arg, transport_dtype)

        if is_output:
            result_types.append(PointerTy(transport_dtype) if is_pointer_dtype(transport_dtype)
                                else ScalarTy(transport_dtype))
        else:
            inputs.append(arg)

    text = _parse_inline_asm_text(ptx_code, arg_pieces)
    if prefix:
        text = ("{\n", *prefix, *text, "\n", *suffix, "}\n")
    results = list(add_operation_variadic(
        InlinePTX,
        tuple(result_types),
        text=text,
        inputs=tuple(inputs),
    ))
    for index, dtype in result_dtypes.items():
        results[index] = _convert_ptx_operand(results[index], dtype)
    return tuple(results)


def _convert_ptx_operand(x: Var, dtype: datatype.DType) -> Var:
    """Convert to/from integer asm operands without changing floating-point encodings."""
    from .core_api_impl import bitcast

    source_dtype = x.get_type().tensor_dtype()
    if not is_integral(source_dtype):
        x = bitcast(x, datatype.integer_dtype(source_dtype.bitwidth, signed=False))
    int_dtype = (dtype if is_integral(dtype)
                 else datatype.integer_dtype(dtype.bitwidth, signed=False))
    x = astype(x, int_dtype)
    return x if dtype == int_dtype else bitcast(x, dtype)


# Match either a placeholder (e.g. %123), an escaped percent sign (%%), a stray %, or the end.
_PLACEHOLDER_REGEX = re.compile("%([0-9]+|%?)|$")


def _parse_inline_asm_text(text: str,
                           args: Sequence[InlineAsmPiece]
                           ) -> tuple[InlineAsmPiece]:
    start = 0
    pieces = []
    while True:
        m = _PLACEHOLDER_REGEX.search(text, start)
        pieces.append(text[start:m.start()])
        match m[1]:
            case None: break  # Reached the end of the string
            case "%": pieces.append("%")  # '%%' escape
            case "": raise InvalidValueError(
                "Literal percent signs in inline PTX must be escaped as '%%'")
            case index:
                index = int(index)
                if index >= len(args):
                    raise TypeCheckingError(f"inline_ptx placeholder %{index} is out of range "
                                            f"for {len(args)} arguments")
                pieces.append(args[index])
        start = m.end()
    return tuple(pieces)
