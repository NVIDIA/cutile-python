# SPDX-FileCopyrightText: Copyright (c) <2026> NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

import operator
import re

import pytest
import torch

import cuda.lang as cl
import cuda.lang._datatype as datatype
from cuda.lang._exception import TypeCheckingError
from cuda.lang.compilation import KernelSignature

from .cuda_reference import binary_reference_source, run_reference
from ..util import compile_kernel


_DTYPES = (cl.float16, cl.bfloat16, cl.float32, cl.float64)
_INTEGER_DTYPES = (*datatype.signed_integral_dtypes, *datatype.unsigned_integral_dtypes)
_MODES = (cl.RoundingMode.RN, cl.RoundingMode.RZ, cl.RoundingMode.RM, cl.RoundingMode.RP, None)


@pytest.mark.parametrize("dtype", _DTYPES, ids=str)
@pytest.mark.parametrize("mode", _MODES, ids=lambda m: "operator" if m is None else str(m))
def test_truediv(dtype, mode, compile_cuda):
    @cl.kernel
    def kernel(lhs, rhs, output):
        i = cl.thread_index(0)
        if mode is None:
            output[i] = lhs[i] / rhs[i]
        else:
            output[i] = cl.truediv(lhs[i], rhs[i], rounding_mode=mode)

    rounding_mode = cl.RoundingMode.RN if mode is None else mode
    direction = {
        cl.RoundingMode.RN: "rn", cl.RoundingMode.RZ: "rz",
        cl.RoundingMode.RM: "rd", cl.RoundingMode.RP: "ru",
    }[rounding_mode]
    if dtype in (cl.float16, cl.bfloat16) and rounding_mode == cl.RoundingMode.RN:
        expression = "__hdiv(x, y)"
    elif dtype == cl.float16:
        expression = (f"__float2half_{direction}("
                      f"__fdiv_{direction}(__half2float(x), __half2float(y)))")
    elif dtype == cl.bfloat16:
        expression = (f"__float2bfloat16_{direction}("
                      f"__fdiv_{direction}(__bfloat162float(x), __bfloat162float(y)))")
    elif dtype == cl.float32:
        expression = f"__fdiv_{direction}(x, y)"
    else:
        expression = f"__ddiv_{direction}(x, y)"
    torch_dtype = datatype.to_torch_dtype(dtype)
    limits = torch.finfo(torch_dtype)
    pairs = [(1.0, 3.0), (-1.0, 3.0), (1.0, -3.0), (0.0, 2.0), (-0.0, 2.0),
             (0.0, 0.0), (1.0, 0.0), (-1.0, 0.0), (float("inf"), 2.0),
             (2.0, float("inf")), (float("inf"), float("inf")), (float("nan"), 1.0),
             (limits.tiny, 2.0), (limits.tiny / 2, 1.0), (limits.max, 2.0), (1.0, limits.max)]
    if dtype == cl.float16:
        # 0x0183 / 6 is a small subnormal halfway case in CUDA __hdiv's
        # refinement region (nonzero result bits below 0x008f).
        small = torch.tensor([0x0183], dtype=torch.uint16).view(torch.float16).item()
        pairs += [(small, 6.0), (-small, 6.0)]
    elif dtype == cl.bfloat16:
        # CUDA scales denominators >=2^126 to avoid div.approx's range limit,
        # then rescales without FTZ so 1/2^127 remains a BF16 subnormal.
        pairs += [(1.0, 2.0 ** 126), (1.0, 2.0 ** 127), (-1.0, 2.0 ** 127)]
    lhs = torch.tensor([a for a, _ in pairs], dtype=torch_dtype, device="cuda")
    rhs = torch.tensor([b for _, b in pairs], dtype=torch_dtype, device="cuda")
    output = torch.empty_like(lhs)
    reference = compile_cuda(binary_reference_source(dtype, expression))
    stream = torch.cuda.current_stream()
    expected = run_reference(stream, reference, lhs, rhs)
    cl.launch(stream, (1,), (lhs.numel(),), kernel, (lhs, rhs, output))
    # Exact CUDA-reference compatibility, including half RN refinement/scaling.
    torch.testing.assert_close(output, expected, rtol=0, atol=0, equal_nan=True)
    zeros = expected == 0
    assert torch.equal(torch.signbit(output[zeros]), torch.signbit(expected[zeros]))


# Both instructions permit 2 ULPs in the denominator range used here. Include
# 0.5 ULP of reference rounding for FP64 comparison: relative error <=2.5*2^-23.
# Half RN narrowing adds u+(1+u)*error, fitting 5e-4 (f16) / 4e-3 (bf16).
# Finite nonzero results here are normal, so no absolute tolerance is needed.
@pytest.mark.parametrize("approx_range,instruction", [
    ("full", "div.full"), ("partial", "div.approx"),
])
@pytest.mark.parametrize("dtype,ftz,rtol", [
    (cl.float16, False, 5e-4), (cl.bfloat16, False, 4e-3),
    (cl.float32, False, 2.5 * 2.0 ** -23), (cl.float32, True, 2.5 * 2.0 ** -23),
])
def test_truediv_fast(dtype, ftz, rtol, approx_range, instruction):
    @cl.kernel
    def kernel(lhs, rhs, output):
        i = cl.thread_index(0)
        output[i] = cl.truediv_fast(lhs[i], rhs[i], approx_range=approx_range, flush_to_zero=ftz)

    torch_dtype = datatype.to_torch_dtype(dtype)
    lhs = torch.tensor([1.0, -1.0, 7.0, 0.0, -0.0, float("inf"), 0.0, float("nan")],
                       dtype=torch_dtype, device="cuda")
    rhs = torch.tensor([3.0, 3.0, 9.0, 2.0, 2.0, 2.0, 0.0, 1.0],
                       dtype=torch_dtype, device="cuda")
    output = torch.empty_like(lhs)
    expected_ptx = instruction + (".ftz" if ftz else "") + ".f32"
    signature = KernelSignature.from_kernel_args(kernel, (lhs, rhs, output))
    compile_kernel(kernel, signature, assert_in_ptx=expected_ptx)
    cl.launch(torch.cuda.current_stream(), (1,), (lhs.numel(),), kernel, (lhs, rhs, output))
    expected = lhs.to(torch.float64) / rhs.to(torch.float64)
    torch.testing.assert_close(output.to(torch.float64), expected,
                               rtol=rtol, atol=0, equal_nan=True)
    zeros = expected == 0
    assert torch.equal(torch.signbit(output[zeros]), torch.signbit(expected[zeros]))


@pytest.mark.parametrize("dtype", [cl.bfloat16, cl.float32], ids=str)
@pytest.mark.parametrize("approx_range", ["full", "partial"])
def test_truediv_fast_large_denominator(dtype, approx_range):
    @cl.kernel
    def kernel(lhs, rhs, output):
        i = cl.thread_index(0)
        output[i] = cl.truediv_fast(lhs[i], rhs[i], approx_range=approx_range)

    torch_dtype = datatype.to_torch_dtype(dtype)
    lhs = torch.tensor([1.0, float("inf")], dtype=torch_dtype, device="cuda")
    rhs = torch.full_like(lhs, 2.0 ** 127)
    output = torch.empty_like(lhs)
    cl.launch(torch.cuda.current_stream(), (1,), (2,), kernel, (lhs, rhs, output))
    # div.approx's specified behavior outside |denominator|<=2^126 differs
    # from full-range division; do not apply CUDA __hdiv's BF16 scaling fix.
    values = [0.0, float("nan")] if approx_range == "partial" else [2.0 ** -127, float("inf")]
    expected = torch.tensor(values, dtype=torch_dtype, device="cuda")
    torch.testing.assert_close(output, expected, rtol=0, atol=0, equal_nan=True)


@pytest.mark.parametrize("approx_range", [None, "full", "partial"])
def test_truediv_ftz(approx_range):
    @cl.kernel
    def kernel(lhs, rhs, output):
        i = cl.thread_index(0)
        if approx_range is None:
            output[i] = cl.truediv(lhs[i], rhs[i], flush_to_zero=True)
        else:
            output[i] = cl.truediv_fast(lhs[i], rhs[i], approx_range=approx_range,
                                        flush_to_zero=True)

    tiny = torch.finfo(torch.float32).tiny
    lhs = torch.tensor([tiny / 2, -tiny / 2, 1.0, -1.0, tiny, -tiny], device="cuda")
    rhs = torch.tensor([1.0, 1.0, tiny / 2, tiny / 2, 2.0, 2.0], device="cuda")
    output = torch.empty_like(lhs)
    cl.launch(torch.cuda.current_stream(), (1,), (lhs.numel(),), kernel, (lhs, rhs, output))
    # Exact FTZ corner values, independent of the instruction's approximation bound.
    expected = torch.tensor([0.0, -0.0, float("inf"), -float("inf"), 0.0, -0.0], device="cuda")
    torch.testing.assert_close(output, expected, rtol=0, atol=0)
    zeros = expected == 0
    assert torch.equal(torch.signbit(output[zeros]), torch.signbit(expected[zeros]))


@pytest.mark.parametrize("dtype", [cl.bool_, cl.int32, cl.int64], ids=str)
def test_truediv_integer_promotion_and_broadcast(dtype):
    @cl.kernel
    def kernel(lhs, rhs, output, operator_output):
        x = lhs.pointer().load(count=3)
        y = rhs[0]
        output.pointer().store(cl.truediv(x, y))
        operator_output.pointer().store(x / y)

    torch_dtype = datatype.to_torch_dtype(dtype)
    lhs = torch.tensor([1, 0, 3], dtype=torch_dtype, device="cuda")
    rhs = torch.tensor([1 if dtype == cl.bool_ else 2], dtype=torch_dtype, device="cuda")
    output = torch.empty(3, dtype=torch.float32, device="cuda")
    operator_output = torch.empty_like(output)
    cl.launch(torch.cuda.current_stream(), (1,), (1,), kernel, (lhs, rhs, output, operator_output))
    expected = lhs.to(torch.float32) / rhs.to(torch.float32)
    torch.testing.assert_close(output, expected, rtol=0, atol=0)
    torch.testing.assert_close(operator_output, expected, rtol=0, atol=0)


@pytest.mark.parametrize("dtype", _INTEGER_DTYPES, ids=str)
def test_truediv_integer_cast(dtype):
    @cl.kernel
    def kernel(lhs, rhs, output):
        i = cl.thread_index(0)
        quotient = lhs[i] / rhs[i]
        cl.static_assert(quotient.dtype == cl.float32)
        output[i] = dtype(quotient)

    values = [10, -10] if datatype.is_signed(dtype) else [10]
    lhs = torch.tensor(values, dtype=datatype.to_torch_dtype(dtype), device="cuda")
    rhs = torch.full_like(lhs, 3)
    output = torch.empty_like(lhs)
    cl.launch(torch.cuda.current_stream(), (1,), (lhs.numel(),), kernel, (lhs, rhs, output))
    assert output.cpu().tolist() == [int(value / 3) for value in values]


@pytest.mark.parametrize("dtype,fast,message", [
    *[(dtype, False, "truediv flush_to_zero=True is supported only for float32 operands")
      for dtype in (cl.float16, cl.bfloat16, cl.float64)],
    *[(dtype, True, "truediv_fast flush_to_zero=True is supported only for float32 operands")
      for dtype in (cl.float16, cl.bfloat16)],
    (cl.float64, True, "truediv_fast does not support float64 operands; use truediv instead."),
    (cl.int32, True, "truediv_fast requires float16, bfloat16, or float32 operands"),
])
def test_truediv_reject(dtype, fast, message):
    def kernel():
        data = cl.shared_array(1, dtype)
        if fast:
            data[0] = cl.truediv_fast(data[0], data[0], approx_range="full", flush_to_zero=True)
        else:
            data[0] = cl.truediv(data[0], data[0], flush_to_zero=True)

    compile_kernel(kernel, raises=pytest.raises(TypeCheckingError, match=re.escape(message)))


def test_truediv_fast_reject_range():
    def kernel():
        data = cl.shared_array(1, cl.float32)
        data[0] = cl.truediv_fast(data[0], data[0], approx_range="invalid")

    compile_kernel(kernel, raises=pytest.raises(
        TypeCheckingError, match="truediv_fast approx_range must be 'full' or 'partial'",
    ))


def _assert_division_exact(output, expected_values):
    if not output.is_floating_point():
        assert output.cpu().tolist() == list(expected_values)
        return
    expected = torch.tensor(expected_values, dtype=output.dtype, device=output.device)
    torch.testing.assert_close(output, expected, rtol=0, atol=0, equal_nan=True)
    zeros = expected == 0
    assert torch.equal(torch.signbit(output[zeros]), torch.signbit(expected[zeros]))


def _floor_mod_values(dtype):
    if datatype.is_float(dtype):
        return ([-7.0, 9.0, 5.0, -1.0, -7.5, 7.5, 5.5, -5.5],
                [3.0, 2.0, -2.0, -4.0, -2.0, -2.0, 3.0, 3.0])
    if datatype.is_signed(dtype):
        return [-7, 9, 5, -1, -3, 10, -5, 6, 0], [3, 2, -2, -4, 2, 3, 3, -3, 7]
    # Values above the signed range expose incorrect signed division/remainder.
    high = 1 << (dtype.bitwidth - 1)
    return [high + 1, 10, 5, 2 * high - 1, 0, 6, 8, 9], [2, 3, 3, 2, 7, 3, 4, 5]


def _check_floor_mod(operation, python_op, dtype):
    @cl.kernel
    def kernel(lhs, rhs, output, operator_output):
        i = cl.thread_index(0)
        result, operator_result = operation(lhs[i], rhs[i]), python_op(lhs[i], rhs[i])
        cl.static_assert(result.dtype == dtype)
        cl.static_assert(operator_result.dtype == dtype)
        output[i], operator_output[i] = result, operator_result

    lhs_values, rhs_values = _floor_mod_values(dtype)
    torch_dtype = datatype.to_torch_dtype(dtype)
    lhs, rhs = (torch.tensor(values, dtype=torch_dtype, device="cuda")
                for values in (lhs_values, rhs_values))
    output, operator_output = torch.empty_like(lhs), torch.empty_like(lhs)
    # These finite, nonzero-divisor cases use Python floor/mod semantics.
    expected = [python_op(x, y) for x, y in zip(lhs_values, rhs_values, strict=True)]
    cl.launch(torch.cuda.current_stream(), (1,), (lhs.numel(),), kernel,
              (lhs, rhs, output, operator_output))
    _assert_division_exact(output, expected)
    _assert_division_exact(operator_output, expected)


@pytest.mark.parametrize("dtype", (*_DTYPES, *_INTEGER_DTYPES), ids=str)
def test_floordiv(dtype):
    _check_floor_mod(cl.floordiv, operator.floordiv, dtype)


@pytest.mark.parametrize("dtype", (*_DTYPES, *_INTEGER_DTYPES), ids=str)
def test_mod(dtype):
    _check_floor_mod(cl.mod, operator.mod, dtype)


@pytest.mark.parametrize("dtype", (cl.int32, cl.float16, cl.float32, cl.float64), ids=str)
@pytest.mark.parametrize("operation,python_op", [
    (cl.floordiv, operator.floordiv), (cl.mod, operator.mod),
])
def test_floor_mod_vector(dtype, operation, python_op):
    @cl.kernel
    def kernel(lhs, rhs, output, operator_output):
        x, y = lhs.pointer().load(count=4), rhs.pointer().load(count=4)
        result, operator_result = operation(x, y), python_op(x, y)
        cl.static_assert(result.dtype == dtype)
        cl.static_assert(operator_result.dtype == dtype)
        output.pointer().store(result)
        operator_output.pointer().store(operator_result)

    lhs_values, rhs_values = (values[:4] for values in _floor_mod_values(dtype))
    torch_dtype = datatype.to_torch_dtype(dtype)
    lhs, rhs = (torch.tensor(values, dtype=torch_dtype, device="cuda")
                for values in (lhs_values, rhs_values))
    output, operator_output = torch.empty_like(lhs), torch.empty_like(lhs)
    expected = [python_op(x, y) for x, y in zip(lhs_values, rhs_values, strict=True)]
    cl.launch(torch.cuda.current_stream(), (1,), (1,), kernel, (lhs, rhs, output, operator_output))
    _assert_division_exact(output, expected)
    _assert_division_exact(operator_output, expected)


@pytest.mark.parametrize("operation,python_op,pairs", [
    (cl.floordiv, operator.floordiv, [
        (-0.0, 2.0, -0.0), (0.0, -2.0, -0.0),
        (1.0, 0.0, float("inf")), (0.0, 0.0, float("nan")),
        (float("inf"), 2.0, float("inf")), (-float("inf"), 2.0, -float("inf")),
        (1.0, float("inf"), 0.0), (-1.0, float("inf"), -0.0),
    ]),
    (cl.mod, operator.mod, [
        (-4.0, 2.0, 0.0), (4.0, -2.0, -0.0), (-0.0, 2.0, 0.0), (0.0, -2.0, -0.0),
        (float("inf"), 2.0, float("nan")), (-float("inf"), 2.0, float("nan")),
        (3.0, -float("inf"), -float("inf")), (-3.0, float("inf"), float("inf")),
        (1.0, 0.0, float("nan")), (0.0, 0.0, float("nan")),
        (5.5, -2.0, -0.5), (-5.5, 2.0, 0.5),
    ]),
])
def test_floor_mod_float_edges(operation, python_op, pairs):
    count = len(pairs)

    @cl.kernel
    def kernel(lhs, rhs, output, operator_output):
        x, y = lhs.pointer().load(count=count), rhs.pointer().load(count=count)
        output.pointer().store(operation(x, y))
        operator_output.pointer().store(python_op(x, y))

    lhs_values, rhs_values, expected = zip(*pairs)
    lhs, rhs = (torch.tensor(values, dtype=torch.float64, device="cuda")
                for values in (lhs_values, rhs_values))
    output, operator_output = torch.empty_like(lhs), torch.empty_like(lhs)
    cl.launch(torch.cuda.current_stream(), (1,), (1,), kernel, (lhs, rhs, output, operator_output))
    _assert_division_exact(output, expected)
    _assert_division_exact(operator_output, expected)


# Signed cases include both positive and negative non-integral quotients.
# Unsigned high-bit values distinguish unsigned division from signed division.
_CDIV_CASES = [
    (cl.int32, [-30, 100, 30, -100, 30, -100, 0, 8, 9, -3],
     [13, -23, 13, -23, -13, 23, 7, 4, 4, 2]),
    (cl.uint32, [2**31 + 1, 0, 31, 99, 30, 100, 8, 9, 2**32 - 1],
     [2, 7, 13, 23, 13, 23, 4, 4, 2]),
]


def test_cdiv_reexport():
    assert cl.cdiv(9, 4) == 3
    assert cl.cdiv(8, 4) == 2


@pytest.mark.parametrize("dtype,lhs_values,rhs_values", _CDIV_CASES)
@pytest.mark.parametrize("vector", (False, True))
def test_cdiv(dtype, lhs_values, rhs_values, vector):
    count = 4 if vector else len(lhs_values)

    @cl.kernel
    def kernel(lhs, rhs, output):
        if vector:
            result = cl.cdiv(lhs.pointer().load(count=4), rhs.pointer().load(count=4))
            cl.static_assert(result.dtype == dtype)
            output.pointer().store(result)
        else:
            i = cl.thread_index(0)
            result = cl.cdiv(lhs[i], rhs[i])
            cl.static_assert(result.dtype == dtype)
            output[i] = result

    lhs_values, rhs_values = lhs_values[:count], rhs_values[:count]
    torch_dtype = datatype.to_torch_dtype(dtype)
    lhs, rhs = (torch.tensor(values, dtype=torch_dtype, device="cuda")
                for values in (lhs_values, rhs_values))
    output = torch.empty_like(lhs)
    # Exact integer ceiling, without a potentially lossy intermediate float.
    expected = [-(-x // y) for x, y in zip(lhs_values, rhs_values, strict=True)]
    cl.launch(torch.cuda.current_stream(), (1,), (1 if vector else count,),
              kernel, (lhs, rhs, output))
    _assert_division_exact(output, expected)


_INTEGER_REMAINDER_CASES = [
    (cl.int32, [-5, 5, -5, 5], [3, -3, -3, 3], [-2, 2, -2, 2]),
    # The high bit catches an incorrect signed remainder instruction.
    (cl.uint32, [2**31 + 1, 6, 8, 9, 5, 0, 2**32 - 1],
     [2, 3, 4, 5, 3, 7, 3], [1, 0, 0, 4, 2, 0, 0]),
]


@pytest.mark.parametrize("dtype,lhs_values,rhs_values,expected", _INTEGER_REMAINDER_CASES)
@pytest.mark.parametrize("vector", (False, True))
def test_integer_remainder(dtype, lhs_values, rhs_values, expected, vector):
    count = 4 if vector else len(lhs_values)

    @cl.kernel
    def kernel(lhs, rhs, output):
        if vector:
            result = cl.integer_remainder(lhs.pointer().load(count=4), rhs.pointer().load(count=4))
            cl.static_assert(result.dtype == dtype)
            output.pointer().store(result)
        else:
            i = cl.thread_index(0)
            result = cl.integer_remainder(lhs[i], rhs[i])
            cl.static_assert(result.dtype == dtype)
            output[i] = result

    torch_dtype = datatype.to_torch_dtype(dtype)
    lhs, rhs = (torch.tensor(values[:count], dtype=torch_dtype, device="cuda")
                for values in (lhs_values, rhs_values))
    output = torch.empty_like(lhs)
    cl.launch(torch.cuda.current_stream(), (1,), (1 if vector else count,),
              kernel, (lhs, rhs, output))
    _assert_division_exact(output, expected[:count])


@pytest.mark.parametrize("vector_side", ("lhs", "rhs"))
def test_integer_remainder_broadcast(vector_side):
    @cl.kernel
    def kernel(lhs, rhs, output):
        x = lhs.pointer().load(count=4) if vector_side == "lhs" else lhs[0]
        y = rhs[0] if vector_side == "lhs" else rhs.pointer().load(count=4)
        output.pointer().store(cl.integer_remainder(x, y))

    lhs_values = [-5, 5, -7, 7] if vector_side == "lhs" else [-5]
    rhs_values = [3] if vector_side == "lhs" else [3, -3, 2, -2]
    expected = [-2, 2, -1, 1] if vector_side == "lhs" else [-2, -2, -1, -1]
    lhs, rhs = (torch.tensor(values, dtype=torch.int32, device="cuda")
                for values in (lhs_values, rhs_values))
    output = torch.empty(4, dtype=torch.int32, device="cuda")
    cl.launch(torch.cuda.current_stream(), (1,), (1,), kernel, (lhs, rhs, output))
    _assert_division_exact(output, expected)


def test_integer_remainder_constants():
    @cl.kernel
    def kernel(output):
        output[0] = cl.integer_remainder(-5, 3)
        output[1] = cl.integer_remainder(5, -3)
        output[2] = cl.integer_remainder(-5, -3)
        output[3] = cl.integer_remainder(6, 3)

    output = torch.empty(4, dtype=torch.int32, device="cuda")
    cl.launch(torch.cuda.current_stream(), (1,), (1,), kernel, (output,))
    _assert_division_exact(output, [-2, 2, -2, 0])


@pytest.mark.parametrize("lhs_dtype,rhs_dtype", [
    (cl.float32, cl.float32), (cl.int32, cl.float32),
    (cl.float32, cl.int32), (cl.bool_, cl.bool_),
])
def test_integer_remainder_reject(lhs_dtype, rhs_dtype):
    def kernel():
        cl.integer_remainder(lhs_dtype(5), rhs_dtype(3))

    compile_kernel(kernel, raises=pytest.raises(TypeCheckingError, match="constraint is_integral"))


@pytest.mark.parametrize("operation", [divmod, cl.divmod])
def test_divmod(operation):
    @cl.kernel
    def kernel(lhs, rhs, quotient, remainder):
        i, j = cl.block_index(0), cl.thread_index(0)
        quotient[i, j], remainder[i, j] = operation(lhs[i], rhs[j])

    lhs = torch.arange(-64, 64, dtype=torch.int32, device="cuda")
    rhs = torch.arange(-8, 8, dtype=torch.int32, device="cuda")
    rhs = torch.where(rhs == 0, 1, rhs)
    expected_q, expected_r = lhs[:, None] // rhs, lhs[:, None] % rhs
    quotient, remainder = torch.empty_like(expected_q), torch.empty_like(expected_r)
    cl.launch(torch.cuda.current_stream(), (lhs.numel(),), (rhs.numel(),), kernel,
              (lhs, rhs, quotient, remainder))
    torch.testing.assert_close(quotient, expected_q, rtol=0, atol=0)
    torch.testing.assert_close(remainder, expected_r, rtol=0, atol=0)
