# SPDX-FileCopyrightText: Copyright (c) <2026> NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

import re

import pytest
import torch

import cuda.lang as cl
import cuda.lang._datatype as datatype
from cuda.lang._exception import TypeCheckingError
from cuda.lang.compilation import KernelSignature

from .cuda_reference import binary_reference_source, run_reference
from ..util import compile_kernel, make_symbolic_tensor


_DTYPES = (cl.float16, cl.bfloat16, cl.float32, cl.float64)
_POWI_CASES = [
    (dtype, exponent_dtype)
    for dtype in _DTYPES
    for exponent_dtype in (cl.bool_, cl.int8, cl.int16, cl.int32, cl.uint8, cl.uint16)
]
# Cover both libdevice signatures, half conversion, and exponent conversion categories.
_POWI_VECTOR_CASES = [
    # (dtype, exponent_dtype)
    (cl.float16, cl.int32),
    (cl.bfloat16, cl.int32),
    (cl.float32, cl.int32),
    (cl.float64, cl.int32),
    (cl.float32, cl.bool_),
    (cl.float32, cl.int8),
    (cl.float64, cl.int16),
    (cl.float32, cl.uint8),
    (cl.float64, cl.uint16),
]


@pytest.mark.parametrize("dtype", _DTYPES, ids=str)
def test_powf(dtype, compile_cuda):
    @cl.kernel
    def kernel(base, exponent, output, operator_output):
        i = cl.thread_index(0)
        result = cl.pow(base[i], exponent[i])
        operator_result = base[i] ** exponent[i]
        cl.static_assert(result.dtype == dtype)
        cl.static_assert(operator_result.dtype == dtype)
        output[i] = result
        operator_output[i] = operator_result

    pairs = [(1.25, 3.5), (0.5, -1.5), (-2, 3), (-2, 0.5),
             (0, 0), (-0.0, 3), (0, -3), (float("inf"), -1),
             (float("nan"), 0), (1, float("nan"))]
    if dtype in (cl.float16, cl.bfloat16):
        expression, includes = "cuda::std::pow(x, y)", ("cuda/std/cmath",)
    else:
        expression, includes = ("powf(x, y)" if dtype == cl.float32 else "pow(x, y)"), ()
    torch_dtype = datatype.to_torch_dtype(dtype)
    base, exponent = (torch.tensor(values, dtype=torch_dtype, device="cuda")
                      for values in zip(*pairs))
    output, operator_output = torch.empty_like(base), torch.empty_like(base)
    reference = compile_cuda(binary_reference_source(dtype, expression, includes=includes))
    stream = torch.cuda.current_stream()
    expected = run_reference(stream, reference, base, exponent)
    cl.launch(stream, (1,), (base.numel(),), kernel, (base, exponent, output, operator_output))
    for actual in (output, operator_output):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0, equal_nan=True)
        zeros = expected == 0
        assert torch.equal(torch.signbit(actual[zeros]), torch.signbit(expected[zeros]))


@pytest.mark.parametrize("dtype,exponent_dtype", _POWI_CASES)
def test_powi(dtype, exponent_dtype, compile_cuda):
    @cl.kernel
    def kernel(base, exponent, output, operator_output):
        i = cl.thread_index(0)
        result = cl.pow(base[i], exponent[i])
        operator_result = base[i] ** exponent[i]
        cl.static_assert(result.dtype == dtype)
        cl.static_assert(operator_result.dtype == dtype)
        output[i] = result
        operator_output[i] = operator_result

    if exponent_dtype == cl.bool_:
        pairs = [(-2, True), (-2, False), (0.5, True), (1.25, False),
                 (float("nan"), False)]
    elif datatype.is_signed(exponent_dtype):
        pairs = [(-2, -3), (-2, 4), (0.5, -2), (1.25, 0),
                 (0, 0), (-0.0, 3), (0, -3), (float("inf"), -1),
                 (float("nan"), 0), (1.25, 3)]
    else:
        pairs = [(-2, 3), (-2, 4), (0.5, 2), (1.25, 0),
                 (0, 0), (-0.0, 3), (float("inf"), 0), (float("nan"), 0)]
    expression = ("T(pow(float(x), int(y)))" if dtype in (cl.float16, cl.bfloat16)
                  else "pow(x, int(y))")
    base = torch.tensor([x for x, _ in pairs], dtype=datatype.to_torch_dtype(dtype), device="cuda")
    exponent = torch.tensor([y for _, y in pairs],
                            dtype=datatype.to_torch_dtype(exponent_dtype), device="cuda")
    output, operator_output = torch.empty_like(base), torch.empty_like(base)
    reference = compile_cuda(binary_reference_source(dtype, expression, rhs_dtype=exponent_dtype))
    stream = torch.cuda.current_stream()
    expected = run_reference(stream, reference, base, exponent)
    cl.launch(stream, (1,), (base.numel(),), kernel, (base, exponent, output, operator_output))
    for actual in (output, operator_output):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0, equal_nan=True)
        zeros = expected == 0
        assert torch.equal(torch.signbit(actual[zeros]), torch.signbit(expected[zeros]))


@pytest.mark.parametrize("dtype,exponent_dtype", _POWI_VECTOR_CASES)
def test_powi_vector(dtype, exponent_dtype, compile_cuda):
    @cl.kernel
    def kernel(base, exponent, output, operator_output):
        x = base.pointer().load(count=4)
        y = exponent.pointer().load(count=4)
        result = cl.pow(x, y)
        operator_result = x ** y
        cl.static_assert(result.dtype == dtype)
        cl.static_assert(operator_result.dtype == dtype)
        output.pointer().store(result)
        operator_output.pointer().store(operator_result)

    if exponent_dtype == cl.bool_:
        pairs = [(-2, True), (-2, False), (0.5, True), (1.25, False)]
    elif datatype.is_signed(exponent_dtype):
        pairs = [(-2, -3), (-2, 4), (0.5, -2), (1.25, 0)]
    else:
        # These must be widened as unsigned, not interpreted as negative.
        high = 1 << (exponent_dtype.bitwidth - 1)
        pairs = [(1, 0), (0.5, 1), (0.5, high), (1, 2 * high - 1)]
    expression = ("T(pow(float(x), int(y)))" if dtype in (cl.float16, cl.bfloat16)
                  else "pow(x, int(y))")
    base = torch.tensor([x for x, _ in pairs], dtype=datatype.to_torch_dtype(dtype), device="cuda")
    exponent = torch.tensor([y for _, y in pairs],
                            dtype=datatype.to_torch_dtype(exponent_dtype), device="cuda")
    output, operator_output = torch.empty_like(base), torch.empty_like(base)
    reference = compile_cuda(binary_reference_source(dtype, expression, rhs_dtype=exponent_dtype))
    stream = torch.cuda.current_stream()
    expected = run_reference(stream, reference, base, exponent)
    cl.launch(stream, (1,), (1,), kernel, (base, exponent, output, operator_output))
    torch.testing.assert_close(output, expected, rtol=0, atol=0)
    torch.testing.assert_close(operator_output, expected, rtol=0, atol=0)


@pytest.mark.parametrize("exponent_dtype,values", [
    (cl.uint8, [128, 255]), (cl.uint16, [32768, 65535]),
])
def test_powi_unsigned_exponents_keep_high_bit(exponent_dtype, values):
    @cl.kernel
    def kernel(base, exponent, output):
        i = cl.thread_index(0)
        output[i] = cl.pow(base[i], exponent[i])

    base = torch.full((2,), 0.5, dtype=torch.float64, device="cuda")
    exponent = torch.tensor(values, dtype=datatype.to_torch_dtype(exponent_dtype), device="cuda")
    output = torch.empty_like(base)
    cl.launch(torch.cuda.current_stream(), (1,), (2,), kernel, (base, exponent, output))
    # Widening uint8(128) as a signed value gives -128 instead of +128.
    # For base 0.5, that produces 2**128 instead of the expected 2**-128.
    assert output.cpu().tolist() == [0.5 ** value for value in values]


@pytest.mark.parametrize("base,exponent", [("scalar", "vector"), ("vector", "scalar")])
def test_powi_vector_broadcast_preserves_int_dtype(base, exponent, compile_cuda):
    @cl.kernel
    def kernel(base_input, exponent_input, output, operator_output):
        if base == "scalar":
            x, y = base_input[0], exponent_input.pointer().load(count=4)
        else:
            x, y = base_input.pointer().load(count=4), exponent_input[0]
        result = cl.pow(x, y)
        operator_result = x ** y
        cl.static_assert(result.dtype == cl.float32)
        cl.static_assert(operator_result.dtype == cl.float32)
        output.pointer().store(result)
        operator_output.pointer().store(operator_result)

    base_count = 1 if base == "scalar" else 4
    exponent_count = 1 if exponent == "scalar" else 4
    bases = torch.tensor([-1, 0.5, 1, 2][:base_count], dtype=torch.float32, device="cuda")
    # This odd exponent rounds to an even value in f32, so (-1)**y detects
    # accidental conversion of the integer exponent during broadcasting.
    exponents = torch.tensor([2**24 + 1, -3, 0, 4][:exponent_count],
                             dtype=torch.int32, device="cuda")
    output = torch.empty(4, dtype=torch.float32, device="cuda")
    operator_output = torch.empty_like(output)
    reference = compile_cuda(binary_reference_source(
        cl.float32, "pow(x, int(y))", rhs_dtype=cl.int32,
    ))
    stream = torch.cuda.current_stream()
    expected = run_reference(stream, reference, bases.expand(4).contiguous(),
                             exponents.expand(4).contiguous())
    cl.launch(stream, (1,), (1,), kernel, (bases, exponents, output, operator_output))
    torch.testing.assert_close(output, expected, rtol=0, atol=0)
    torch.testing.assert_close(operator_output, expected, rtol=0, atol=0)


@pytest.mark.parametrize("use_operator", (False, True))
@pytest.mark.parametrize("vector", (False, True))
@pytest.mark.parametrize("lhs_dtype,rhs_dtype", [
    (cl.bool_, cl.bool_), (cl.bool_, cl.int32), (cl.int32, cl.bool_),
    (cl.int32, cl.int32), (cl.uint32, cl.uint32),
])
def test_pow_reject(lhs_dtype, rhs_dtype, vector, use_operator):
    def kernel(lhs, rhs, output):
        if vector:
            x, y = lhs.pointer().load(count=2), rhs.pointer().load(count=2)
        else:
            x, y = lhs[0], rhs[0]
        result = x ** y if use_operator else cl.pow(x, y)
        if vector:
            output.pointer().store(result)
        else:
            output[0] = result

    if lhs_dtype == rhs_dtype == cl.bool_:
        message = "Binary arithmetic is not supported for booleans"
    else:
        message = "Exponentiation of non-constant integers is not supported"
    signature = KernelSignature([
        make_symbolic_tensor([2], lhs_dtype), make_symbolic_tensor([2], rhs_dtype),
        make_symbolic_tensor([2], cl.float32),
    ])
    compile_kernel(kernel, signature, raises=pytest.raises(TypeCheckingError, match=message))


# For x in [0.5, 2] and |y|<=2, log2 absolute error <=2^-22 plus RN
# multiplication gives exponent error <=5*2^-23. Combining 2**error with
# ex2's relative error <=2^-22.5 fits 6e-7. Half RN narrowing fits 5e-4/4e-3.
@pytest.mark.parametrize("dtype,rtol", [
    (cl.float16, 5e-4), (cl.bfloat16, 4e-3), (cl.float32, 6e-7),
])
def test_pow_fast(dtype, rtol):
    @cl.kernel
    def kernel(base, exponent, output):
        i = cl.thread_index(0)
        output[i] = cl.pow_fast(base[i], exponent[i])

    pairs = [(0.5, -2), (0.75, -1), (1, 0), (1.25, 0.5), (2, 2), (-2, 2)]
    if dtype == cl.float32:
        # Check a subnormal result separately from the normal-domain bound.
        pairs += [(2.0 ** -127, 1)]
    torch_dtype = datatype.to_torch_dtype(dtype)
    base, exponent = (torch.tensor(values, dtype=torch_dtype, device="cuda")
                      for values in zip(*pairs))
    output = torch.empty_like(base)
    expected_ptx = ("lg2.approx.f32", "ex2.approx.f32")
    signature = KernelSignature.from_kernel_args(kernel, (base, exponent, output))
    compile_kernel(kernel, signature, assert_in_ptx=expected_ptx)
    stream = torch.cuda.current_stream()
    cl.launch(stream, (1,), (base.numel(),), kernel, (base, exponent, output))
    expected = torch.pow(base.to(torch.float64), exponent.to(torch.float64))
    # Fast CUDA power uses log2, so negative bases yield NaN even for y=2.0.
    expected = torch.where(base < 0, float("nan"), expected)
    if dtype == cl.float32:
        # At log2(x)=-127, one FP32 ULP is 2^-17. The lg2 bound of 2 ULPs,
        # ex2 relative error, and subnormal result rounding fit 1.1e-5 relative.
        torch.testing.assert_close(output[-1].to(torch.float64), expected[-1],
                                   rtol=1.1e-5, atol=0)
        output, expected = output[:-1], expected[:-1]
    torch.testing.assert_close(output.to(torch.float64), expected,
                               rtol=rtol, atol=0, equal_nan=True)


@pytest.mark.parametrize("dtype,exponent_kind,message", [
    (cl.float32, "int", "requires a floating-point exponent before promotion"),
    (cl.float32, "bool", "requires a floating-point exponent before promotion"),
    (cl.float32, "int_literal", "requires a floating-point exponent before promotion"),
    (cl.float32, "bool_literal", "requires a floating-point exponent before promotion"),
    (cl.float64, "float", "does not support float64 operands; use pow instead"),
])
def test_pow_fast_reject(dtype, exponent_kind, message):
    def kernel():
        data = cl.shared_array(1, dtype)
        if exponent_kind == "int":
            y = cl.int32(data[0])
        elif exponent_kind == "bool":
            y = cl.bool_(data[0])
        elif exponent_kind == "int_literal":
            y = 2
        elif exponent_kind == "bool_literal":
            y = True
        else:
            y = data[0]
        data[0] = cl.pow_fast(data[0], y)

    compile_kernel(kernel, raises=pytest.raises(TypeCheckingError, match=re.escape(message)))
