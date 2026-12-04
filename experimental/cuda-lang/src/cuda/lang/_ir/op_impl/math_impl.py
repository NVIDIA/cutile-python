# SPDX-FileCopyrightText: Copyright (c) <2026> NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

from cuda.tile._ir.arithmetic_ops import binop_propagate_constant
import operator

from cuda.tile._ir.ir import add_operation_variadic
from cuda.tile._ir.type import LooselyTypedScalar
from cuda.tile._ir.ops_utils import promote_types

import cuda.lang._datatype as datatype
from cuda.lang._exception import TypeCheckingError
from cuda.lang._ir.ir import Var, add_operation
from .vector_impl import vector_elementwise_apply
from cuda.lang._ir.type import (
    ScalarTy,
    TensorLikeTy,
    VectorTy,
)
from cuda.lang._ir.op_defs import (
    RawLLVMIntrinsic,
    FmaOperation,
    MathUnaryOperation,
)
from cuda.lang._ir.type_checking_helpers import (
    common_type,
    require_scalar_or_vector_float_type,
    require_scalar_or_vector_type,
)
from cuda.tile._datatype import is_float, is_integral
from cuda.tile._stub import cdiv
from cuda.tile._ir.arithmetic_ops import (
    UNARY_INT_FLOAT,
    binary_arithmetic_tensorlike,
    binary_arithmetic_tensorlike_raw,
    binary_bitwise_tensorlike,
    binary_wrapping_arithmetic_tensorlike,
    bitwise_shift_tensorlike,
    compare_tensorlike,
    promote_and_broadcast_to,
    unary,
    where, invert_tensorlike, logical_not_impl, divmod_tensorlike,
)
from cuda.tile._ir.core_ops import build_tuple, loosely_typed_const, strictly_typed_const
from cuda.tile._ir.op_impl import (
    ImplRegistry,
    require_constant_bool,
    require_constant_enum,
    require_constant_str,
)
from cuda.lang._enums import RoundingMode, SaturationMode
from cuda.tile._numeric_semantics import RoundingMode as TileRoundingMode
from ..._stub import math as cl_math


_registry = ImplRegistry()
impl = _registry.impl


def math_impl_registry() -> ImplRegistry:
    return _registry


@impl(cdiv, fixed_args=["cdiv"])
@impl(cl_math.floordiv, fixed_args=["floordiv"])
def math_binary_arithmetic_impl(fn: str, x: Var, y: Var):
    require_scalar_or_vector_type(x)
    require_scalar_or_vector_type(y)
    return binary_arithmetic_tensorlike(fn, x, y)


@impl(cl_math.wrapping_add, fixed_args=["wrapping_add"])
@impl(cl_math.wrapping_sub, fixed_args=["wrapping_sub"])
@impl(cl_math.wrapping_mul, fixed_args=["wrapping_mul"])
def math_binary_wrapping_arithmetic_impl(fn: str, x: Var, y: Var):
    require_scalar_or_vector_type(x)
    require_scalar_or_vector_type(y)
    return binary_wrapping_arithmetic_tensorlike(fn, x, y)


def _require_rounding_mode(value: Var) -> RoundingMode:
    """Validate the Lang API rounding mode."""
    try:
        return require_constant_enum(value, RoundingMode)
    except TypeCheckingError as error:
        raise TypeCheckingError(
            "Expected cuda.lang.RoundingMode constant (RN, RZ, RM, RP), "
            f"but given value has type {value.get_type()}."
        ) from error


def _check_arithmetic_options(fn, dtype, mode, ftz, saturation, *, relu=False, oob=False):
    if saturation not in (SaturationMode.NONE, SaturationMode.SAT):
        raise TypeCheckingError(
            f"{fn} does not support saturation_mode={saturation.name}; use NONE or SAT."
        )
    if not is_float(dtype):
        if mode != RoundingMode.RN or ftz or saturation != SaturationMode.NONE:
            raise TypeCheckingError(
                f"{fn} with integer operands requires rounding_mode=RN, "
                "flush_to_zero=False, and saturation_mode=NONE"
            )
        return
    if not datatype.is_unrestricted_float(dtype):
        raise TypeCheckingError(f"{fn} requires float16, bfloat16, float32, or float64 operands")
    if (dtype in (datatype.bfloat16, datatype.float64)
            and (ftz or saturation != SaturationMode.NONE)):
        raise TypeCheckingError(
            f"{fn} with {dtype} operands requires flush_to_zero=False and saturation_mode=NONE"
        )
    if dtype in (datatype.float16, datatype.bfloat16) and mode != RoundingMode.RN:
        if ftz or saturation != SaturationMode.NONE or relu or oob:
            raise TypeCheckingError(
                f"{fn} directed half rounding requires flush_to_zero=False, "
                "saturation_mode=NONE, relu=False, and oob=False"
            )
    if relu or oob:
        if dtype not in (datatype.float16, datatype.bfloat16):
            raise TypeCheckingError("fma relu/oob require float16 or bfloat16 operands")
        if saturation != SaturationMode.NONE:
            raise TypeCheckingError("fma SAT cannot be combined with relu or oob")
        if oob and ftz:
            raise TypeCheckingError("fma oob=True requires flush_to_zero=False")


@impl(cl_math.add, fixed_args=["add"])
@impl(cl_math.sub, fixed_args=["sub"])
@impl(cl_math.mul, fixed_args=["mul"])
def math_binary_arithmetic_with_options_impl(
    fn: str, x: Var, y: Var, rounding_mode: Var, flush_to_zero: Var, saturation_mode: Var,
):
    mode = _require_rounding_mode(rounding_mode)
    ftz = require_constant_bool(flush_to_zero)
    saturation = require_constant_enum(saturation_mode, SaturationMode)
    require_scalar_or_vector_type(x)
    require_scalar_or_vector_type(y)
    ty = common_type(x, y)
    dtype = ty.tensor_dtype()
    _check_arithmetic_options(fn, dtype, mode, ftz, saturation)
    if not is_float(dtype):
        return binary_arithmetic_tensorlike(fn, x, y)
    return binary_arithmetic_tensorlike(
        fn, x, y, rounding_mode=TileRoundingMode[mode.name], flush_to_zero=ftz,
        saturate=saturation == SaturationMode.SAT,
    )


@impl(cl_math.fma)
def math_fma_impl(
    x: Var,
    y: Var,
    z: Var,
    rounding_mode: Var,
    saturation_mode: Var,
    flush_to_zero: Var,
    relu: Var,
    oob: Var,
):
    rounding_mode = _require_rounding_mode(rounding_mode)
    saturation_mode = require_constant_enum(
        saturation_mode, SaturationMode
    )
    flush_to_zero = require_constant_bool(flush_to_zero)
    relu = require_constant_bool(relu)
    oob = require_constant_bool(oob)

    require_scalar_or_vector_float_type(x)
    require_scalar_or_vector_float_type(y)
    require_scalar_or_vector_float_type(z)
    ty = promote_types(
        common_type(x, y), z.get_loose_type(), x.ctx.typing_hooks
    )
    x = promote_and_broadcast_to(x, ty)
    y = promote_and_broadcast_to(y, ty)
    z = promote_and_broadcast_to(z, ty)

    _check_arithmetic_options("fma", ty.tensor_dtype(), rounding_mode,
                              flush_to_zero, saturation_mode, relu=relu, oob=oob)
    return add_operation(
        FmaOperation,
        ty,
        x=x,
        y=y,
        z=z,
        rounding_mode=rounding_mode,
        saturation_mode=saturation_mode,
        flush_to_zero=flush_to_zero,
        relu=relu,
        oob=oob,
    )


def _division_operands(x: Var, y: Var, *, fast: bool = False):
    require_scalar_or_vector_type(x)
    require_scalar_or_vector_type(y)
    ty = common_type(x, y)
    dtype = ty.tensor_dtype()
    if not is_float(dtype):
        if fast:
            raise TypeCheckingError("truediv_fast requires float16, bfloat16, or float32 operands")
        ty = x.ctx.typing_hooks.get_tensor_like_type(datatype.float32, ty.tensor_shape())
    elif not datatype.is_unrestricted_float(dtype):
        raise TypeCheckingError("division requires float16, bfloat16, float32, or float64 operands")
    return promote_and_broadcast_to(x, ty), promote_and_broadcast_to(y, ty), ty


@impl(cl_math.truediv)
def math_truediv_impl(x: Var, y: Var, rounding_mode: Var, flush_to_zero: Var):
    mode = _require_rounding_mode(rounding_mode)
    ftz = require_constant_bool(flush_to_zero)
    x, y, ty = _division_operands(x, y)
    if ftz and ty.tensor_dtype() != datatype.float32:
        raise TypeCheckingError("truediv flush_to_zero=True is supported only for float32 operands")
    return binary_arithmetic_tensorlike(
        "truediv", x, y, rounding_mode=TileRoundingMode[mode.name],
        flush_to_zero=ftz,
    )


@impl(operator.truediv, overload=(TensorLikeTy, TensorLikeTy))
def math_truediv_operator_impl(x: Var, y: Var):
    x, y, _ = _division_operands(x, y)
    return binary_arithmetic_tensorlike("truediv", x, y, rounding_mode=TileRoundingMode.RN)


@impl(cl_math.truediv_fast)
def math_truediv_fast_impl(x: Var, y: Var, approx_range: Var, flush_to_zero: Var):
    approx_range = require_constant_str(approx_range)
    if approx_range not in ("full", "partial"):
        raise TypeCheckingError(
            f"truediv_fast approx_range must be 'full' or 'partial'; got {approx_range!r}."
        )
    ftz = require_constant_bool(flush_to_zero)
    x, y, ty = _division_operands(x, y, fast=True)
    if ty.tensor_dtype() == datatype.float64:
        raise TypeCheckingError(
            "truediv_fast does not support float64 operands; use truediv instead."
        )
    if ftz and ty.tensor_dtype() != datatype.float32:
        raise TypeCheckingError(
            "truediv_fast flush_to_zero=True is supported only for float32 operands"
        )
    mode = TileRoundingMode.FULL if approx_range == "full" else TileRoundingMode.APPROX
    return binary_arithmetic_tensorlike(
        "truediv", x, y, rounding_mode=mode, flush_to_zero=ftz,
    )


@impl(cl_math.sqrt, fixed_args=["sqrt"])
@impl(cl_math.reciprocal, fixed_args=["reciprocal"])
def math_unary_rounded_impl(fn: str, x: Var, rounding_mode: Var, flush_to_zero: Var):
    ty = require_scalar_or_vector_type(x, datatype.is_unrestricted_float)
    mode = _require_rounding_mode(rounding_mode)
    ftz = require_constant_bool(flush_to_zero)
    if ftz and ty.tensor_dtype() != datatype.float32:
        raise TypeCheckingError(f"{fn} flush_to_zero=True is supported only for float32 operands")
    return add_operation(MathUnaryOperation, ty, fn=fn, x=x,
                         rounding_mode=mode, flush_to_zero=ftz)


@impl(cl_math.rsqrt)
def math_rsqrt_impl(x: Var, flush_to_zero: Var):
    ty = require_scalar_or_vector_type(x, datatype.is_unrestricted_float)
    ftz = require_constant_bool(flush_to_zero)
    if ftz and ty.tensor_dtype() != datatype.float32:
        raise TypeCheckingError("rsqrt flush_to_zero=True is supported only for float32 operands")
    return add_operation(MathUnaryOperation, ty, fn="rsqrt", x=x, flush_to_zero=ftz)


@impl(cl_math.bitwise_and, fixed_args=["and_"])
@impl(cl_math.bitwise_or, fixed_args=["or_"])
@impl(cl_math.bitwise_xor, fixed_args=["xor"])
def math_binary_bitwise_impl(fn: str, x: Var, y: Var):
    require_scalar_or_vector_type(x)
    require_scalar_or_vector_type(y)
    return binary_bitwise_tensorlike(fn, x, y)


@impl(cl_math.bitwise_lshift, fixed_args=["lshift"])
@impl(cl_math.bitwise_rshift, fixed_args=["rshift"])
def math_bitwise_shift_impl(fn: str, x: Var, y: Var):
    require_scalar_or_vector_type(x)
    require_scalar_or_vector_type(y)
    return bitwise_shift_tensorlike(fn, x, y)


@impl(cl_math.bitwise_not, fixed_args=[False])
@impl(operator.invert, fixed_args=[True], overload=(TensorLikeTy,))
def math_bitwise_not_impl(use_operator: bool, x: Var):
    require_scalar_or_vector_type(x)
    if x.get_type().tensor_dtype() == datatype.bool_ and x.is_constant():
        if use_operator and isinstance(x.get_loose_type(), LooselyTypedScalar):
            return loosely_typed_const(~int(x.get_constant()))
        return logical_not_impl(x)
    return invert_tensorlike(x)


@impl(cl_math.greater, fixed_args=["gt"])
@impl(cl_math.greater_equal, fixed_args=["ge"])
@impl(cl_math.less, fixed_args=["lt"])
@impl(cl_math.less_equal, fixed_args=["le"])
@impl(cl_math.equal, fixed_args=["eq"])
@impl(cl_math.not_equal, fixed_args=["ne"])
def math_comparison_impl(fn: str, x: Var, y: Var):
    require_scalar_or_vector_type(x)
    require_scalar_or_vector_type(y)
    return compare_tensorlike(fn, x, y)


@impl(cl_math.mod)
def math_mod_impl(x: Var, y: Var):
    require_scalar_or_vector_type(x, datatype.is_numeric)
    require_scalar_or_vector_type(y, datatype.is_numeric)
    return binary_arithmetic_tensorlike("mod", x, y)


@impl(cl_math.integer_remainder)
def math_integer_remainder_impl(x: Var, y: Var):
    require_scalar_or_vector_type(x, is_integral)
    require_scalar_or_vector_type(y, is_integral)
    ty = common_type(x, y)
    x = promote_and_broadcast_to(x, ty)
    y = promote_and_broadcast_to(y, ty)
    return binary_arithmetic_tensorlike_raw("c_mod", x, y)


@impl(cl_math.divmod)
def math_divmod_impl(x: Var, y: Var):
    require_scalar_or_vector_type(x, datatype.is_numeric)
    require_scalar_or_vector_type(y, datatype.is_numeric)
    return divmod_tensorlike(x, y)


@impl(cl_math.negative)
def math_negative_impl(x: Var):
    return unary("neg", UNARY_INT_FLOAT, x)


@impl(cl_math.rsqrt_fast, fixed_args=["rsqrt"])
@impl(cl_math.sqrt_fast, fixed_args=["sqrt"])
@impl(cl_math.reciprocal_fast, fixed_args=["reciprocal"])
@impl(cl_math.sin_fast, fixed_args=["sin"])
@impl(cl_math.cos_fast, fixed_args=["cos"])
@impl(cl_math.exp_fast, fixed_args=["exp"])
@impl(cl_math.log_fast, fixed_args=["log"])
@impl(cl_math.log2_fast, fixed_args=["log2"])
def math_unary_fast_ftz_impl(fn: str, x: Var, flush_to_zero: Var):
    ty = require_scalar_or_vector_type(x, datatype.is_unrestricted_float)
    dtype = ty.tensor_dtype()
    name = f"{fn}_fast"
    ftz = require_constant_bool(flush_to_zero)
    if dtype == datatype.float64:
        if fn not in ("reciprocal", "rsqrt"):
            raise TypeCheckingError(
                f"{name} does not support {dtype} operands; use {fn} instead."
            )
        if not ftz:
            raise TypeCheckingError(f"{name} with float64 operands requires flush_to_zero=True")
    elif ftz and dtype != datatype.float32:
        raise TypeCheckingError(
            f"{name} with {dtype} operands requires flush_to_zero=False; got True."
        )
    return add_operation(MathUnaryOperation, ty, fn=fn, x=x, fast=True, flush_to_zero=ftz)


@impl(cl_math.exp2_fast)
def math_exp2_fast_impl(x: Var, flush_to_zero: Var):
    ty = require_scalar_or_vector_type(x, datatype.is_unrestricted_float)
    dtype = ty.tensor_dtype()
    ftz = require_constant_bool(flush_to_zero)
    if dtype == datatype.float64:
        message = f"exp2_fast does not support {dtype} operands; use exp2 instead."
        raise TypeCheckingError(message)
    if dtype != datatype.float32:
        required_ftz = dtype == datatype.bfloat16
        if ftz != required_ftz:
            raise TypeCheckingError(
                f"exp2_fast with {dtype} operands requires "
                f"flush_to_zero={required_ftz}; got {ftz}."
            )
    return add_operation(MathUnaryOperation, ty, fn="exp2", x=x, fast=True, flush_to_zero=ftz)


@impl(cl_math.sin, fixed_args=["sin"])
@impl(cl_math.cos, fixed_args=["cos"])
@impl(cl_math.tan, fixed_args=["tan"])
@impl(cl_math.exp, fixed_args=["exp"])
@impl(cl_math.exp2, fixed_args=["exp2"])
@impl(cl_math.log, fixed_args=["log"])
@impl(cl_math.log2, fixed_args=["log2"])
@impl(cl_math.ceil, fixed_args=["ceil"])
@impl(cl_math.sinh, fixed_args=["sinh"])
@impl(cl_math.cosh, fixed_args=["cosh"])
@impl(cl_math.tanh, fixed_args=["tanh"])
@impl(cl_math.floor, fixed_args=["floor"])
def math_float_unary_impl(fn: str, x: Var):
    x_ty = require_scalar_or_vector_type(x, datatype.is_unrestricted_float)
    return add_operation(MathUnaryOperation, x_ty, fn=fn, x=x)


@impl(cl_math.tan_fast, fixed_args=["tan"])
@impl(cl_math.tanh_fast, fixed_args=["tanh"])
def math_unary_fast_impl(fn: str, x: Var):
    ty = require_scalar_or_vector_type(x, datatype.is_unrestricted_float)
    if ty.tensor_dtype() == datatype.float64:
        raise TypeCheckingError(f"{fn}_fast does not support float64 operands; use {fn} instead.")
    return add_operation(MathUnaryOperation, ty, fn=fn, x=x, fast=True)


@impl(cl_math.sincos, fixed_args=[False])
@impl(cl_math.sincos_fast, fixed_args=[True])
def math_sincos_impl(fast: bool, x: Var):
    ty = require_scalar_or_vector_type(x, datatype.is_unrestricted_float)
    dtype = ty.tensor_dtype()
    if fast and dtype == datatype.float64:
        raise TypeCheckingError(
            "sincos_fast does not support float64 operands; use sincos instead."
        )
    results = add_operation_variadic(
        MathUnaryOperation, (ty, ty), fn="sincos", x=x, fast=fast,
    )
    return build_tuple(results)


@impl(cl_math.isnormal)
def math_isnormal_impl(x: Var):
    x_ty = require_scalar_or_vector_type(x, datatype.is_unrestricted_float)
    match x_ty:
        case ScalarTy():
            res_ty = ScalarTy(datatype.bool_)
        case VectorTy(length=length):
            res_ty = VectorTy(datatype.bool_, length=length)
        case _:
            assert False
    # see https://llvm.org/docs/LangRef.html#llvm-is-fpclass-intrinsic
    mask = strictly_typed_const((1 << 3) | (1 << 8), ScalarTy(datatype.int32))
    return add_operation(
        RawLLVMIntrinsic,
        res_ty,
        intrinsic="llvm.is.fpclass",
        operands_=(x, mask),
    )


@impl(cl_math.isnan, fixed_args=["isnan"])
@impl(cl_math.isinf, fixed_args=["isinf"])
@impl(cl_math.isfinite, fixed_args=["isfinite"])
def math_float_fpclass_impl(fn: str, x: Var):
    x_ty = require_scalar_or_vector_type(x, datatype.is_float)

    # Work around MathToNVVM checking boolean result types before its vector
    # scalarization pattern can run.
    def scalar_fpclass(element: Var):
        return add_operation(
            MathUnaryOperation,
            ScalarTy(datatype.bool_),
            fn=fn,
            x=element,
        )

    if isinstance(x_ty, ScalarTy):
        return scalar_fpclass(x)
    return vector_elementwise_apply(scalar_fpclass, x)


@impl(cl_math.pow)
def math_pow_impl(x: Var, y: Var):
    require_scalar_or_vector_type(x)
    require_scalar_or_vector_type(y)
    # Preserve promotion and the existing integer-exponent (FPowI) dispatch.
    return binary_arithmetic_tensorlike("pow", x, y)


@impl(cl_math.pow_fast)
def math_pow_fast_impl(x: Var, y: Var):
    require_scalar_or_vector_type(x)
    require_scalar_or_vector_type(y)
    if not is_float(y.get_loose_type().tensor_dtype()):
        raise TypeCheckingError(
            "pow_fast requires a floating-point exponent before promotion; "
            "integer/bool exponents are not supported. "
            "Use pow or cast the exponent to floating point."
        )
    dtype = common_type(x, y).tensor_dtype()
    if dtype == datatype.float64:
        raise TypeCheckingError("pow_fast does not support float64 operands; use pow instead.")
    return binary_arithmetic_tensorlike(
        "pow", x, y, rounding_mode=TileRoundingMode.APPROX,
    )


@impl(cl_math.atan2, fixed_args=["atan2"])
def math_float_binary_impl(fn: str, x: Var, y: Var):
    require_scalar_or_vector_float_type(x)
    require_scalar_or_vector_float_type(y)
    return binary_arithmetic_tensorlike(fn, x, y)


def minmax_impl(
    fn: str, x: Var, y: Var, propagate_nan: bool
) -> Var:
    require_scalar_or_vector_type(x)
    require_scalar_or_vector_type(y)

    ty = common_type(x, y)
    x = promote_and_broadcast_to(x, ty)
    y = promote_and_broadcast_to(y, ty)
    dtype = ty.tensor_dtype()

    if x.is_constant() and y.is_constant():
        return binop_propagate_constant(fn, x.get_constant(), y.get_constant(), None)

    if not (datatype.is_float(dtype) or datatype.is_integral(dtype)):
        raise TypeCheckingError(f"{fn}() expects arithmetic operands, got {ty}")

    return binary_arithmetic_tensorlike_raw(fn, x, y, propagate_nan=propagate_nan)


@impl(cl_math.maximum, fixed_args=["max"])
@impl(cl_math.minimum, fixed_args=["min"])
def math_minmax_impl(fn: str, x: Var, y: Var, propagate_nan: Var) -> Var:
    return minmax_impl(
        fn, x, y, require_constant_bool(propagate_nan)
    )


@impl(max, fixed_args=["max"], overload=(TensorLikeTy, TensorLikeTy))
@impl(min, fixed_args=["min"], overload=(TensorLikeTy, TensorLikeTy))
def builtin_minmax_impl(fn: str, x: Var, y: Var) -> Var:
    return minmax_impl(fn, x, y, False)


@impl(cl_math.abs)
def abs_impl(x: Var) -> Var:
    x_ty = require_scalar_or_vector_type(x)
    x_dtype = x_ty.tensor_dtype()
    if datatype.is_integral(x_dtype):
        # If it's unsigned, then the absolute value is the identity
        if not datatype.is_signed(x_dtype):
            return x
    elif not datatype.is_float(x_dtype):
        raise TypeCheckingError(f"abs() expects an arithmetic scalar, got {x_ty}")
    return add_operation(
        MathUnaryOperation,
        x_ty,
        fn="abs",
        x=x,
    )


@impl(cl_math.where)
def math_where_impl(condition: Var, x: Var, y: Var):
    require_scalar_or_vector_type(condition, lambda dtype: dtype == datatype.bool_)
    require_scalar_or_vector_type(x, datatype.is_numeric)
    require_scalar_or_vector_type(y, datatype.is_numeric)
    lengths = {value.get_type().length for value in (condition, x, y)
               if isinstance(value.get_type(), VectorTy)}
    if len(lengths) > 1:
        raise TypeCheckingError("where vector inputs must have equal lengths")
    return where(condition, x, y)
