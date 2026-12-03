# SPDX-FileCopyrightText: Copyright (c) <2026> NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

from cuda.lang._execution import simt_stub
from cuda.lang._enums import RoundingMode, SaturationMode
from cuda.tile._cext import _binary_wrapping_arithmetic_tensorlike


@simt_stub(static_eval_ok=True, compiled_host=True)
def add(x, y, /, *, rounding_mode: RoundingMode | None = None,
        flush_to_zero: bool = False):
    """Compute ``x + y``.

    Args:
        rounding_mode: The rounding mode.
        flush_to_zero: Whether to flush subnormal inputs and results to
            sign-preserving zero.
    """
    ...


@simt_stub(static_eval_ok=True, compiled_host=True)
def sub(x, y, /, *, rounding_mode: RoundingMode | None = None,
        flush_to_zero: bool = False):
    """Compute ``x - y``.

    Args:
        rounding_mode: The rounding mode.
        flush_to_zero: Whether to flush subnormal inputs and results to
            sign-preserving zero.
    """
    ...


@simt_stub(static_eval_ok=True, compiled_host=True)
def mul(x, y, /):
    """Compute ``x * y``."""
    ...


@simt_stub(host=True, compiled_host=True)
def wrapping_add(x, y, /):
    """Compute ``x + y`` for integers, wrapping around on overflow.

    Unlike :func:`add`, the dtypes are not promoted: ``x`` and ``y`` must have the same
    integer dtype, and the result is computed modulo 2**bitwidth of that dtype.
    A loosely typed constant is converted to the dtype of the other operand,
    also modulo 2**bitwidth: for example, -1 becomes 255 for uint8.

    At least one of the operands must have a concrete dtype, since loosely typed constants
    don't have a bit width. For example, ``wrapping_add(1, 2)`` is an error,
    but ``wrapping_add(uint8(150), 110)`` is ``uint8(4)``.
    """
    return _binary_wrapping_arithmetic_tensorlike("wrapping_add", x, y, False)


@simt_stub(host=True, compiled_host=True)
def wrapping_sub(x, y, /):
    """Compute ``x - y`` for integers, wrapping around on overflow.

    Unlike :func:`sub`, the dtypes are not promoted: ``x`` and ``y`` must have the same
    integer dtype, and the result is computed modulo 2**bitwidth of that dtype.
    A loosely typed constant is converted to the dtype of the other operand,
    also modulo 2**bitwidth: for example, -1 becomes 255 for uint8.

    At least one of the operands must have a concrete dtype, since loosely typed constants
    don't have a bit width. For example, ``wrapping_sub(1, 2)`` is an error,
    but ``wrapping_sub(uint8(0), 1)`` is ``uint8(255)``.
    """
    return _binary_wrapping_arithmetic_tensorlike("wrapping_sub", x, y, False)


@simt_stub(host=True, compiled_host=True)
def wrapping_mul(x, y, /):
    """Compute ``x * y`` for integers, wrapping around on overflow.

    Unlike :func:`mul`, the dtypes are not promoted: ``x`` and ``y`` must have the same
    integer dtype, and the result is computed modulo 2**bitwidth of that dtype.
    A loosely typed constant is converted to the dtype of the other operand,
    also modulo 2**bitwidth: for example, -1 becomes 255 for uint8.

    At least one of the operands must have a concrete dtype, since loosely typed constants
    don't have a bit width. For example, ``wrapping_mul(1, 2)`` is an error,
    but ``wrapping_mul(uint8(16), 17)`` is ``uint8(16)``.
    """
    return _binary_wrapping_arithmetic_tensorlike("wrapping_mul", x, y, False)


@simt_stub
def fma(
    x,
    y,
    z,
    /,
    *,
    rounding_mode=RoundingMode.RN,
    saturation_mode=SaturationMode.NONE,
    flush_to_zero=False,
    relu=False,
    oob=False,
):
    """Compute fused ``x * y + z`` with one rounding step.

    Args:
        x: First multiplicand.
        y: Second multiplicand.
        z: Value added to ``x * y``.
        rounding_mode: The rounding mode.
        saturation_mode: The saturation mode. ``SAT`` limits the result to
            ``[0.0, 1.0]`` and flushes a NaN result to positive zero.
        flush_to_zero: Whether to flush subnormal inputs and results to
            sign-preserving zero.
        relu: Whether to apply ReLU to the result.
        oob: Whether to set the result to zero when an operand is an OOB NaN.
    """
    ...


@simt_stub(static_eval_ok=True, compiled_host=True)
def truediv(x, y, /, *, approx=False):
    """Compute ``x / y``.

    Args:
        approx: Whether to use an approximate implementation if one is available
            for the given operand types.
    """


@simt_stub
def reciprocal(x, /, *, rounding_mode=RoundingMode.RN, flush_to_zero=False):
    """Compute ``1 / x`` with CUDA C++ math accuracy by default.

    Args:
        x: Input scalar or vector with dtype float16, bfloat16, float32,
            or float64.
        rounding_mode (const RoundingMode): RN (default), RZ, RM, or RP.
        flush_to_zero (const bool): Defaults to False. If True,
            flush subnormal inputs and results to sign-preserving zero.
            True is supported only for float32; float16, bfloat16,
            and float64 require False.

    Accuracy:
        Float32 and float64 results are correctly rounded in the selected
        direction without FTZ. Directed half modes are correctly rounded;
        half RN follows CUDA C++ math accuracy.
        See the `CUDA math accuracy table
        <https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/mathematical-functions.html>`_.
    """
    ...


@simt_stub
def reciprocal_fast(x, /, *, flush_to_zero=False):
    """Compute ``1 / x`` with fast approximation.

    Args:
        x: Input scalar or vector with dtype float16, bfloat16, float32,
            or float64.
        flush_to_zero (const bool): Defaults to False. If True,
            flush subnormal inputs and results to sign-preserving zero.
            float32 accepts either value. float16 and bfloat16 require False.
            float64 requires explicit True; its default False is rejected.

    Accuracy:
        Float64 uses a reduced-precision approximation whose low 32 result
        bits are zero.
    """
    ...


@simt_stub(static_eval_ok=True, compiled_host=True)
def floordiv(x, y, /):
    """Compute ``x // y``."""
    ...


@simt_stub(static_eval_ok=True, compiled_host=True)
def mod(x, y, /):
    """Compute ``x % y``."""
    ...


@simt_stub(static_eval_ok=True, compiled_host=True)
def integer_remainder(x, y, /):
    """Compute the remainder of integer division following C truncation rules.
    """
    ...


@simt_stub(static_eval_ok=True, compiled_host=True)
def divmod(x, y, /):
    """Compute divmod(x, y)."""


@simt_stub(static_eval_ok=True, compiled_host=True)
def negative(x, /):
    """Compute ``-x``."""
    ...


@simt_stub
def ceil(x, /):
    """Round ``x`` toward positive infinity."""
    ...


@simt_stub
def exp(x, /):
    """Compute exp(x) with CUDA C++ math accuracy.

    Args:
        x: Input scalar or vector with dtype float16, bfloat16, float32,
            or float64.

    Accuracy:
        See the `CUDA math accuracy table
        <https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/mathematical-functions.html#exponential-functions>`_.
    """
    ...


@simt_stub
def exp_fast(x, /, *, flush_to_zero=False):
    """Compute exp(x) with fast approximation.

    Args:
        x: Input scalar or vector with dtype float16, bfloat16, or float32.
        flush_to_zero (const bool): Defaults to False. If True,
            flush subnormal inputs and results to sign-preserving zero.
            Set True when preserving subnormal values is unnecessary.
            True is supported only for float32; float16 and bfloat16
            require False.
    """
    ...


@simt_stub
def exp2(x, /):
    """Compute ``2**x`` with CUDA C++ math accuracy.

    Args:
        x: Input scalar or vector with dtype float16, bfloat16, float32,
            or float64.

    Accuracy:
        See the `CUDA math accuracy table
        <https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/mathematical-functions.html#exponential-functions>`_.
    """
    ...


@simt_stub
def exp2_fast(x, /, *, flush_to_zero=False):
    """Compute ``2**x`` with fast approximation.

    Args:
        x: Input scalar or vector with dtype float16, bfloat16, or float32.
        flush_to_zero (const bool): Defaults to False. If True,
            flush subnormal inputs and results to sign-preserving zero.
            Set True when preserving subnormal values is unnecessary.
            float32 accepts either value. float16 requires False.
            bfloat16 requires explicit True; its default False is rejected.

    Accuracy:
        float32 has a maximum error of 2 ULP from the correctly rounded.
        float16 has a maximum relative error of ``2**-9.9`` for finite nonzero results.
        bfloat16 has a maximum relative error of ``2**-7`` for finite nonzero results.
    """
    ...


@simt_stub
def sin(x, /):
    """Compute the sine of ``x`` in radians with CUDA C++ math accuracy.

    Args:
        x: Input scalar or vector with dtype float16, bfloat16, float32,
            or float64.

    Accuracy:
        Results are not guaranteed to be correctly rounded.
        See the `CUDA math accuracy table
        <https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/mathematical-functions.html#trigonometric-functions>`_.
    """
    ...


@simt_stub
def sin_fast(x, /, *, flush_to_zero=False):
    """Compute the sine of ``x`` in radians with fast approximation.

    Args:
        x: Input scalar or vector with dtype float16, bfloat16, or float32.
        flush_to_zero (const bool): Defaults to False. If True,
            flush subnormal inputs and results to sign-preserving zero.
            True is supported only for float32; float16 and bfloat16
            require False.

    Accuracy:
        Float32 maximum absolute error is ``2**-20.5`` on [-2*pi, 2*pi]
        and ``2**-14.7`` on [-100*pi, 100*pi]. Outside this range,
        only best effort is specified. For half types these bounds apply
        before RN narrowing, which adds rounding error in the result dtype.
    """
    ...


@simt_stub
def cos(x, /):
    """Compute the cosine of ``x`` in radians with CUDA C++ math accuracy.

    Args:
        x: Input scalar or vector with dtype float16, bfloat16, float32,
            or float64.

    Accuracy:
        Results are not guaranteed to be correctly rounded.
        See the `CUDA math accuracy table
        <https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/mathematical-functions.html#trigonometric-functions>`_.
    """
    ...


@simt_stub
def cos_fast(x, /, *, flush_to_zero=False):
    """Compute the cosine of ``x`` in radians with fast approximation.

    Args:
        x: Input scalar or vector with dtype float16, bfloat16, or float32.
        flush_to_zero (const bool): Defaults to False. If True,
            flush subnormal inputs and results to sign-preserving zero.
            True is supported only for float32; float16 and bfloat16
            require False.

    Accuracy:
        Float32 maximum absolute error is ``2**-20.4`` on [-2*pi, 2*pi]
        and ``2**-14.7`` on [-100*pi, 100*pi]. Outside this range,
        only best effort is specified. For half types these bounds apply
        before RN narrowing, which adds rounding error in the result dtype.
    """
    ...


@simt_stub
def sincos(x, /, *, approx=False):
    """Compute both the sine and cosine of ``x``.

    Args:
        approx: Whether to use an approximate implementation if one is available
            for the given operand types.
    """
    ...


@simt_stub
def tan(x, /):
    """Compute the tangent of ``x`` in radians with CUDA C++ math accuracy.

    Args:
        x: Input scalar or vector with dtype float16, bfloat16, float32,
            or float64.

    Accuracy:
        Results are not guaranteed to be correctly rounded.
        See the `CUDA math accuracy table
        <https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/mathematical-functions.html#trigonometric-functions>`_.
    """
    ...


@simt_stub
def tan_fast(x, /):
    """Compute the tangent of ``x`` in radians with fast approximation.

    Args:
        x: Input scalar or vector with dtype float16, bfloat16, or float32.

    Accuracy:
        Follows CUDA's fast tangent approximation. Accuracy degrades near
        poles and for large arguments; correct rounding is not guaranteed.
    """
    ...


@simt_stub
def sinh(x, /):
    """Compute the hyperbolic sine of ``x`` with CUDA C++ math accuracy.

    Args:
        x: Input scalar or vector with dtype float16, bfloat16, float32,
            or float64.

    Accuracy:
        Results are not guaranteed to be correctly rounded.
        See the `CUDA math accuracy table
        <https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/mathematical-functions.html#hyperbolic-functions>`_.
    """
    ...


@simt_stub
def cosh(x, /):
    """Compute the hyperbolic cosine of ``x`` with CUDA C++ math accuracy.

    Args:
        x: Input scalar or vector with dtype float16, bfloat16, float32,
            or float64.

    Accuracy:
        Results are not guaranteed to be correctly rounded.
        See the `CUDA math accuracy table
        <https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/mathematical-functions.html#hyperbolic-functions>`_.
    """
    ...


@simt_stub
def tanh(x, /):
    """Compute the hyperbolic tangent of ``x`` with CUDA C++ math accuracy.

    Args:
        x: Input scalar or vector with dtype float16, bfloat16, float32,
            or float64.

    Accuracy:
        Results are not guaranteed to be correctly rounded.
        See the `CUDA math accuracy table
        <https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/mathematical-functions.html#hyperbolic-functions>`_.
    """
    ...


@simt_stub
def tanh_fast(x, /):
    """Compute the hyperbolic tangent of ``x`` with native fast approximation.

    Args:
        x: Input scalar or vector with dtype float16, bfloat16, or float32.
            float16/float32 require SM75 or newer; bfloat16 requires SM90
            or newer.

    Accuracy:
        Float32 has maximum relative error ``2**-11``. Float16 and bfloat16
        have maximum absolute errors ``2**-10.987`` and ``2**-8``, respectively.
        Subnormal inputs and results are supported.
    """
    ...


@simt_stub
def sqrt(x, /, *, rounding_mode=RoundingMode.RN, flush_to_zero=False):
    """Compute the square root of ``x`` with CUDA C++ math accuracy by default.

    Args:
        x: Input scalar or vector with dtype float16, bfloat16, float32,
            or float64.
        rounding_mode (const RoundingMode): RN (default), RZ, RM, or RP.
        flush_to_zero (const bool): Defaults to False. If True,
            flush subnormal inputs and results to sign-preserving zero.
            True is supported only for float32; float16, bfloat16,
            and float64 require False.

    Accuracy:
        Float32 and float64 results are correctly rounded in the selected
        direction without FTZ. Directed half modes are correctly rounded;
        half RN follows CUDA C++ math accuracy.
        See the `CUDA math accuracy table
        <https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/mathematical-functions.html>`_.
    """
    ...


@simt_stub
def sqrt_fast(x, /, *, flush_to_zero=False):
    """Compute the square root of ``x`` with fast approximation.

    Args:
        x: Input scalar or vector with dtype float16, bfloat16, or float32.
        flush_to_zero (const bool): Defaults to False. If True,
            flush subnormal inputs and results to sign-preserving zero.
            True is supported only for float32; float16 and bfloat16
            require False.
    """
    ...


@simt_stub
def rsqrt(x, /, *, flush_to_zero=False):
    """Compute the reciprocal square root of ``x`` with CUDA C++ math accuracy.

    Args:
        x: Input scalar or vector with dtype float16, bfloat16, float32,
            or float64.
        flush_to_zero (const bool): Defaults to False. If True,
            flush subnormal inputs and results to sign-preserving zero.
            True is supported only for float32; float16, bfloat16,
            and float64 require False.

    Accuracy:
        Results are not guaranteed to be correctly rounded.
        See the `CUDA math accuracy table
        <https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/mathematical-functions.html>`_.
    """
    ...


@simt_stub
def rsqrt_fast(x, /, *, flush_to_zero=False):
    """Compute the reciprocal square root of ``x`` with fast approximation.

    Args:
        x: Input scalar or vector with dtype float16, bfloat16, float32,
            or float64.
        flush_to_zero (const bool): Defaults to False. If True,
            flush subnormal inputs and results to sign-preserving zero.
            float32 accepts either value. float16 and bfloat16 require False.
            float64 requires explicit True; its default False is rejected.

    Accuracy:
        Results are not guaranteed to be correctly rounded. Float64 uses a
        reduced-precision approximation whose low 32 result bits are zero.
    """
    ...


@simt_stub
def floor(x, /):
    """Round ``x`` toward negative infinity."""
    ...


@simt_stub
def log(x, /):
    """Compute the natural logarithm of ``x`` with CUDA C++ math accuracy.

    Args:
        x: Input scalar or vector with dtype float16, bfloat16, float32,
            or float64.

    Accuracy:
        See the `CUDA math accuracy table
        <https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/mathematical-functions.html#exponential-functions>`_.
    """
    ...


@simt_stub
def log_fast(x, /, *, flush_to_zero=False):
    """Compute the natural logarithm of ``x`` with fast approximation.

    Args:
        x: Input scalar or vector with dtype float16, bfloat16, or float32.
        flush_to_zero (const bool): Whether to flush subnormal inputs and
            results to sign-preserving zero. Defaults to False. Set True
            when preserving subnormal values is unnecessary. True is
            supported only for float32; float16 and bfloat16 require False.
    """
    ...


@simt_stub
def log2(x, /):
    """Compute the base-2 logarithm of ``x`` with CUDA C++ math accuracy.

    Args:
        x: Input scalar or vector with dtype float16, bfloat16, float32,
            or float64.

    Accuracy:
        See the `CUDA math accuracy table
        <https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/mathematical-functions.html#exponential-functions>`_.
    """
    ...


@simt_stub
def log2_fast(x, /, *, flush_to_zero=False):
    """Compute the base-2 logarithm of ``x`` with fast approximation.

    Args:
        x: Input scalar or vector with dtype float16, bfloat16, or float32.
        flush_to_zero (const bool): Whether to flush subnormal inputs and
            results to sign-preserving zero. Defaults to False. Set True
            when preserving subnormal values is unnecessary. True is
            supported only for float32; float16 and bfloat16 require False.

    Accuracy:
        float32 has maximum absolute error ``2**-22`` for ``0.5 < x < 2``;
        other positive finite inputs have maximum relative error ``2**-22``.
        For half types these bounds apply before round-to-nearest-even
        narrowing, which adds rounding error in the result dtype.
    """
    ...


@simt_stub
def abs(x, /):
    """Compute the absolute value of ``x``."""
    ...


@simt_stub
def atan2(x, y, /):
    """Compute the angle whose tangent is ``x / y``."""
    ...


@simt_stub
def isnan(x, /):
    """Return whether ``x`` is NaN."""
    ...


@simt_stub
def isinf(x, /):
    """Return whether ``x`` is positive or negative infinity."""
    ...


@simt_stub
def isfinite(x, /):
    """Return whether ``x`` is finite."""
    ...


@simt_stub
def isnormal(x, /):
    """Return whether ``x`` is a normal floating-point value."""
    ...


@simt_stub
def pow(x, y, /, *, approx=False):
    """Calculate the value of ``x`` to the power of ``y``.

    Args:
        approx: Whether to use an approximate implementation. Only supported for float32.
            Has no effect for integer exponents, which use an exact implementation.
    """
    ...


@simt_stub(static_eval_ok=True)
def maximum(x, y, /, *, propagate_nan=False):
    """Compute the element-wise maximum of ``x`` and ``y``.

    Args:
        propagate_nan: If ``True``, the result is ``NaN`` whenever either
            operand is ``NaN`` (IEEE-754 ``maximum``). If ``False`` (the
            default), a ``NaN`` operand is ignored and the other operand is
            returned, matching C ``fmax`` (IEEE-754 ``maximumNumber``).
            Has no effect for integer operands.
    """
    ...


@simt_stub(static_eval_ok=True)
def minimum(x, y, /, *, propagate_nan=False):
    """Compute the element-wise minimum of ``x`` and ``y``.

    Args:
        propagate_nan: If ``True``, the result is ``NaN`` whenever either
            operand is ``NaN`` (IEEE-754 ``minimum``). If ``False`` (the
            default), a ``NaN`` operand is ignored and the other operand is
            returned, matching C ``fmin`` (IEEE-754 ``minimumNumber``).
            Has no effect for integer operands.
    """
    ...


@simt_stub(static_eval_ok=True, compiled_host=True)
def bitwise_and(x, y, /):
    """Compute ``x & y``."""


@simt_stub(static_eval_ok=True, compiled_host=True)
def bitwise_or(x, y, /):
    """Compute ``x | y``."""


@simt_stub(static_eval_ok=True, compiled_host=True)
def bitwise_xor(x, y, /):
    """Compute ``x ^ y``."""


@simt_stub(static_eval_ok=True, compiled_host=True)
def bitwise_lshift(x, y, /):
    """Compute ``x << y``."""


@simt_stub(static_eval_ok=True, compiled_host=True)
def bitwise_rshift(x, y, /):
    """Compute ``x >> y``."""


@simt_stub(static_eval_ok=True, compiled_host=True)
def bitwise_not(x, /):
    """Compute ``~x``."""


@simt_stub(static_eval_ok=True, compiled_host=True)
def greater(x, y, /):
    """Compute ``x > y``."""


@simt_stub(static_eval_ok=True, compiled_host=True)
def greater_equal(x, y, /):
    """Compute ``x >= y``."""


@simt_stub(static_eval_ok=True, compiled_host=True)
def less(x, y, /):
    """Compute ``x < y``."""


@simt_stub(static_eval_ok=True, compiled_host=True)
def less_equal(x, y, /):
    """Compute ``x <= y``."""


@simt_stub(static_eval_ok=True, compiled_host=True)
def equal(x, y, /):
    """Compute ``x == y``."""


@simt_stub(static_eval_ok=True, compiled_host=True)
def not_equal(x, y, /):
    """Compute ``x != y``."""


@simt_stub
def where(condition, x, y, /):
    """Select elements from ``x`` or ``y`` with a scalar or vector condition.

    Scalar inputs broadcast to the vector shape, if any. All vector inputs
    must have the same length. The result uses the promoted type of ``x``
    and ``y``.
    """
    ...


__all__ = (
    "add",
    "sub",
    "mul",
    "wrapping_add",
    "wrapping_sub",
    "wrapping_mul",
    "fma",
    "truediv",
    "reciprocal",
    "reciprocal_fast",
    "floordiv",
    "mod",
    "integer_remainder",
    "divmod",
    "negative",
    "ceil",
    "exp",
    "exp_fast",
    "exp2",
    "exp2_fast",
    "where",
    "sin",
    "sin_fast",
    "cos",
    "cos_fast",
    "sincos",
    "tan",
    "tan_fast",
    "sinh",
    "cosh",
    "tanh",
    "tanh_fast",
    "sqrt",
    "sqrt_fast",
    "rsqrt",
    "rsqrt_fast",
    "floor",
    "log",
    "log_fast",
    "log2",
    "log2_fast",
    "abs",
    "atan2",
    "isnan",
    "isinf",
    "isfinite",
    "isnormal",
    "pow",
    "maximum",
    "minimum",
    "bitwise_and",
    "bitwise_or",
    "bitwise_xor",
    "bitwise_not",
    "greater",
    "greater_equal",
    "less",
    "less_equal",
    "equal",
    "not_equal",
)
