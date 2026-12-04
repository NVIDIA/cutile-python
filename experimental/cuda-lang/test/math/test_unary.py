# SPDX-FileCopyrightText: Copyright (c) <2026> NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

import cuda.lang as cl
import cuda.lang._datatype as datatype

from .cuda_reference import run_reference, unary_reference_source


_DTYPES = (cl.float16, cl.bfloat16, cl.float32, cl.float64)
_INTEGER_DTYPES = (*datatype.signed_integral_dtypes, *datatype.unsigned_integral_dtypes)


def _float_inputs(dtype):
    torch_dtype = datatype.to_torch_dtype(dtype)
    limits = torch.finfo(torch_dtype)
    # Adjacent representable values on either side of +/-1 test rounding boundaries.
    return torch.tensor([
        -2, -1.5, -1 - limits.eps, -1, -1 + limits.eps / 2, -0.5,
        -limits.tiny, -limits.tiny / 2, -0.0, 0.0, limits.tiny / 2, limits.tiny,
        0.5, 1 - limits.eps / 2, 1, 1 + limits.eps, 1.5, 2,
        -limits.max, limits.max, -float("inf"), float("inf"), float("nan"),
    ], dtype=torch_dtype, device="cuda")


def _assert_exact(output, expected):
    torch.testing.assert_close(output, expected, rtol=0, atol=0, equal_nan=True)
    if expected.is_floating_point():
        zeros = expected == 0
        assert torch.equal(torch.signbit(output[zeros]), torch.signbit(expected[zeros]))


def _check_standard(operation, dtype, expression, compile_cuda):
    @cl.kernel
    def kernel(input, output):
        i = cl.thread_index(0)
        result = operation(input[i])
        cl.static_assert(result.dtype == dtype)
        output[i] = result

    inputs = _float_inputs(dtype)
    output = torch.empty_like(inputs)
    reference = compile_cuda(unary_reference_source(
        dtype, expression, includes=("cuda/std/cmath",),
    ))
    stream = torch.cuda.current_stream()
    expected = run_reference(stream, reference, inputs)
    cl.launch(stream, (1,), (inputs.numel(),), kernel, (inputs, output))
    _assert_exact(output, expected)


@pytest.mark.parametrize("dtype", _DTYPES, ids=str)
def test_abs(dtype, compile_cuda):
    _check_standard(cl.abs, dtype, "cuda::std::fabs(x)", compile_cuda)


@pytest.mark.parametrize("dtype", _DTYPES, ids=str)
def test_ceil(dtype, compile_cuda):
    _check_standard(cl.ceil, dtype, "cuda::std::ceil(x)", compile_cuda)


@pytest.mark.parametrize("dtype", _DTYPES, ids=str)
def test_floor(dtype, compile_cuda):
    _check_standard(cl.floor, dtype, "cuda::std::floor(x)", compile_cuda)


@pytest.mark.parametrize("dtype", (*_INTEGER_DTYPES, *_DTYPES), ids=str)
def test_positive(dtype):
    @cl.kernel
    def kernel(input, output):
        result = +input[0]
        cl.static_assert(result.dtype == dtype)
        output[0] = result

    inputs = torch.tensor([10], dtype=datatype.to_torch_dtype(dtype), device="cuda")
    output = torch.empty_like(inputs)
    cl.launch(torch.cuda.current_stream(), (1,), (1,), kernel, (inputs, output))
    assert output.item() == 10


@pytest.mark.parametrize("dtype", _DTYPES, ids=str)
def test_negative(dtype, compile_cuda):
    @cl.kernel
    def kernel(input, output, operator_output):
        i = cl.thread_index(0)
        result = cl.negative(input[i])
        operator_result = -input[i]
        cl.static_assert(result.dtype == dtype)
        cl.static_assert(operator_result.dtype == dtype)
        output[i] = result
        operator_output[i] = operator_result

    inputs = _float_inputs(dtype)
    output, operator_output = torch.empty_like(inputs), torch.empty_like(inputs)
    reference = compile_cuda(unary_reference_source(dtype, "-x"))
    stream = torch.cuda.current_stream()
    expected = run_reference(stream, reference, inputs)
    cl.launch(stream, (1,), (inputs.numel(),), kernel, (inputs, output, operator_output))
    _assert_exact(output, expected)
    _assert_exact(operator_output, expected)


@pytest.mark.parametrize("dtype", (cl.int8, cl.int16, cl.int32, cl.int64), ids=str)
def test_abs_signed_integer(dtype):
    @cl.kernel
    def kernel(input, output):
        i = cl.thread_index(0)
        result = cl.abs(input[i])
        cl.static_assert(result.dtype == dtype)
        output[i] = result

    torch_dtype = datatype.to_torch_dtype(dtype)
    maximum = torch.iinfo(torch_dtype).max
    values = [-maximum, -5, -1, 0, 1, 5, maximum]
    inputs = torch.tensor(values, dtype=torch_dtype, device="cuda")
    output = torch.empty_like(inputs)
    cl.launch(torch.cuda.current_stream(), (1,), (inputs.numel(),), kernel, (inputs, output))
    assert output.cpu().tolist() == [abs(value) for value in values]


@pytest.mark.parametrize("dtype", (cl.uint8, cl.uint16, cl.uint32, cl.uint64), ids=str)
def test_abs_unsigned_integer(dtype):
    @cl.kernel
    def kernel(input, output):
        i = cl.thread_index(0)
        result = cl.abs(input[i])
        cl.static_assert(result.dtype == dtype)
        output[i] = result

    torch_dtype = datatype.to_torch_dtype(dtype)
    # Values with the high bit set expose accidental signed absolute value.
    values = [0, 1, 5, 1 << (dtype.bitwidth - 1), torch.iinfo(torch_dtype).max]
    inputs = torch.tensor(values, dtype=torch_dtype, device="cuda")
    output = torch.empty_like(inputs)
    cl.launch(torch.cuda.current_stream(), (1,), (inputs.numel(),), kernel, (inputs, output))
    assert output.cpu().tolist() == values


@pytest.mark.parametrize("dtype", _INTEGER_DTYPES, ids=str)
def test_negative_integer(dtype):
    @cl.kernel
    def kernel(input, output, operator_output):
        i = cl.thread_index(0)
        result = cl.negative(input[i])
        operator_result = -input[i]
        cl.static_assert(result.dtype == dtype)
        cl.static_assert(operator_result.dtype == dtype)
        output[i] = result
        operator_output[i] = operator_result

    if datatype.is_signed(dtype):
        values = [-7, 9, 5, -1, 0, 10]
        expected = [-value for value in values]
    else:
        # Unsigned negation wraps modulo 2**bitwidth, including high-bit inputs.
        values = [0, 1, 10, 1 << (dtype.bitwidth - 1), (1 << dtype.bitwidth) - 1]
        expected = [(-value) % (1 << dtype.bitwidth) for value in values]
    inputs = torch.tensor(values, dtype=datatype.to_torch_dtype(dtype), device="cuda")
    output, operator_output = torch.empty_like(inputs), torch.empty_like(inputs)
    cl.launch(torch.cuda.current_stream(), (1,), (inputs.numel(),), kernel,
              (inputs, output, operator_output))
    assert output.cpu().tolist() == expected
    assert operator_output.cpu().tolist() == expected


def test_floor_vector(compile_cuda):
    @cl.kernel
    def kernel(input, output):
        result = cl.floor(input.pointer().load(count=4))
        cl.static_assert(result.dtype == cl.float32)
        output.pointer().store(result)

    inputs = torch.tensor([-1.5, -0.0, 1.5, 3.5], dtype=torch.float32, device="cuda")
    output = torch.empty_like(inputs)
    reference = compile_cuda(unary_reference_source(
        cl.float32, "cuda::std::floor(x)", includes=("cuda/std/cmath",),
    ))
    stream = torch.cuda.current_stream()
    expected = run_reference(stream, reference, inputs)
    cl.launch(stream, (1,), (1,), kernel, (inputs, output))
    _assert_exact(output, expected)


@pytest.mark.parametrize("dtype", (cl.float32, cl.int32), ids=str)
def test_negative_vector(dtype, compile_cuda):
    @cl.kernel
    def kernel(input, output, operator_output):
        value = input.pointer().load(count=4)
        result = cl.negative(value)
        operator_result = -value
        cl.static_assert(result.dtype == dtype)
        cl.static_assert(operator_result.dtype == dtype)
        output.pointer().store(result)
        operator_output.pointer().store(operator_result)

    inputs = torch.tensor([-7, -0.0, 5, -1], dtype=datatype.to_torch_dtype(dtype), device="cuda")
    output, operator_output = torch.empty_like(inputs), torch.empty_like(inputs)
    reference = compile_cuda(unary_reference_source(dtype, "-x"))
    stream = torch.cuda.current_stream()
    expected = run_reference(stream, reference, inputs)
    cl.launch(stream, (1,), (1,), kernel, (inputs, output, operator_output))
    _assert_exact(output, expected)
    _assert_exact(operator_output, expected)
