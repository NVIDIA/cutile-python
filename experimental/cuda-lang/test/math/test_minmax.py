# SPDX-FileCopyrightText: Copyright (c) <2026> NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

import cuda.lang as cl
import cuda.lang._datatype as datatype

from .cuda_reference import binary_reference_source, run_reference
from ..util import compile_kernel


_DTYPES = (cl.float16, cl.bfloat16, cl.float32, cl.float64)
_INTEGER_DTYPES = (*datatype.signed_integral_dtypes, *datatype.unsigned_integral_dtypes)
_NAN = float("nan")


def _assert_float_exact(output, expected):
    torch.testing.assert_close(output, expected, rtol=0, atol=0, equal_nan=True)
    zeros = expected == 0
    assert torch.equal(torch.signbit(output[zeros]), torch.signbit(expected[zeros]))


def _check_default(operation, builtin_operation, dtype, expression, compile_cuda):
    @cl.kernel
    def kernel(lhs, rhs, output, builtin_output):
        i = cl.thread_index(0)
        result = operation(lhs[i], rhs[i])
        builtin_result = builtin_operation(lhs[i], rhs[i])
        cl.static_assert(result.dtype == dtype)
        cl.static_assert(builtin_result.dtype == dtype)
        output[i] = result
        builtin_output[i] = builtin_result

    torch_dtype = datatype.to_torch_dtype(dtype)
    limits = torch.finfo(torch_dtype)
    tiny = limits.tiny / 2
    lhs = torch.tensor([1, limits.max, 3, -limits.max, float("inf"), -float("inf"),
                        tiny, -tiny, 3, _NAN, 3, _NAN], dtype=torch_dtype, device="cuda")
    rhs = torch.tensor([limits.max, 2, -limits.max, limits.max, -float("inf"), float("inf"),
                        -tiny, tiny, _NAN, 3, 3, _NAN], dtype=torch_dtype, device="cuda")
    output, builtin_output = torch.empty_like(lhs), torch.empty_like(lhs)
    reference = compile_cuda(binary_reference_source(
        dtype, expression, includes=("cuda/std/cmath",),
    ))
    stream = torch.cuda.current_stream()
    expected = run_reference(stream, reference, lhs, rhs)
    cl.launch(stream, (1,), (lhs.numel(),), kernel, (lhs, rhs, output, builtin_output))
    _assert_float_exact(output, expected)
    _assert_float_exact(builtin_output, expected)


@pytest.mark.parametrize("dtype", _DTYPES, ids=str)
def test_maximum(dtype, compile_cuda):
    _check_default(cl.maximum, max, dtype, "cuda::std::fmax(x, y)", compile_cuda)


@pytest.mark.parametrize("dtype", _DTYPES, ids=str)
def test_minimum(dtype, compile_cuda):
    _check_default(cl.minimum, min, dtype, "cuda::std::fmin(x, y)", compile_cuda)


@pytest.mark.parametrize("dtype", _DTYPES, ids=str)
@pytest.mark.parametrize("operation,expected", [
    (cl.maximum, [_NAN, _NAN, 3, _NAN, 4, 0.0, 0.0, -0.0, 0.0,
                  float("inf"), float("inf")]),
    (cl.minimum, [_NAN, _NAN, 3, _NAN, 3, -0.0, -0.0, -0.0, 0.0,
                  -float("inf"), -float("inf")]),
])
def test_minmax_propagate_nan(dtype, operation, expected):
    @cl.kernel
    def kernel(lhs, rhs, output):
        i = cl.thread_index(0)
        result = operation(lhs[i], rhs[i], propagate_nan=True)
        cl.static_assert(result.dtype == dtype)
        output[i] = result

    torch_dtype = datatype.to_torch_dtype(dtype)
    lhs = torch.tensor([3, _NAN, 3, _NAN, 3, 0.0, -0.0, -0.0, 0.0,
                        float("inf"), -float("inf")], dtype=torch_dtype, device="cuda")
    rhs = torch.tensor([_NAN, 3, 3, _NAN, 4, -0.0, 0.0, -0.0, 0.0,
                        -float("inf"), float("inf")], dtype=torch_dtype, device="cuda")
    output = torch.empty_like(lhs)
    expected = torch.tensor(expected, dtype=torch_dtype, device="cuda")
    cl.launch(torch.cuda.current_stream(), (1,), (lhs.numel(),), kernel, (lhs, rhs, output))
    _assert_float_exact(output, expected)


def _basic_values(dtype):
    if datatype.is_integral(dtype):
        limits = torch.iinfo(datatype.to_torch_dtype(dtype))
        low, high = limits.min, limits.max
    else:
        low, high = -8, 8
    return [1, high, 3, low], [high, 2, low, high]


def _check_integer(operation, builtin_operation, dtype):
    @cl.kernel
    def kernel(lhs, rhs, output, builtin_output):
        i = cl.thread_index(0)
        result = operation(lhs[i], rhs[i])
        builtin_result = builtin_operation(lhs[i], rhs[i])
        cl.static_assert(result.dtype == dtype)
        cl.static_assert(builtin_result.dtype == dtype)
        output[i] = result
        builtin_output[i] = builtin_result

    lhs_values, rhs_values = _basic_values(dtype)
    torch_dtype = datatype.to_torch_dtype(dtype)
    lhs, rhs = (torch.tensor(values, dtype=torch_dtype, device="cuda")
                for values in (lhs_values, rhs_values))
    output, builtin_output = torch.empty_like(lhs), torch.empty_like(lhs)
    expected = [builtin_operation(x, y) for x, y in zip(lhs_values, rhs_values, strict=True)]
    cl.launch(torch.cuda.current_stream(), (1,), (lhs.numel(),), kernel,
              (lhs, rhs, output, builtin_output))
    assert output.cpu().tolist() == expected
    assert builtin_output.cpu().tolist() == expected


@pytest.mark.parametrize("dtype", _INTEGER_DTYPES, ids=str)
def test_maximum_integer(dtype):
    _check_integer(cl.maximum, max, dtype)


@pytest.mark.parametrize("dtype", _INTEGER_DTYPES, ids=str)
def test_minimum_integer(dtype):
    _check_integer(cl.minimum, min, dtype)


@pytest.mark.parametrize("dtype", (cl.int32, cl.uint32, cl.float32), ids=str)
@pytest.mark.parametrize("operation,builtin_operation", [(cl.maximum, max), (cl.minimum, min)])
def test_minmax_builtin_vector(dtype, operation, builtin_operation):
    @cl.kernel
    def kernel(lhs, rhs, output, builtin_output):
        x, y = lhs.pointer().load(count=4), rhs.pointer().load(count=4)
        result = operation(x, y)
        builtin_result = builtin_operation(x, y)
        cl.static_assert(result.dtype == dtype)
        cl.static_assert(builtin_result.dtype == dtype)
        output.pointer().store(result)
        builtin_output.pointer().store(builtin_result)

    lhs_values, rhs_values = _basic_values(dtype)
    torch_dtype = datatype.to_torch_dtype(dtype)
    lhs, rhs = (torch.tensor(values, dtype=torch_dtype, device="cuda")
                for values in (lhs_values, rhs_values))
    output, builtin_output = torch.empty_like(lhs), torch.empty_like(lhs)
    expected = [builtin_operation(x, y) for x, y in zip(lhs_values, rhs_values, strict=True)]
    cl.launch(torch.cuda.current_stream(), (1,), (1,), kernel, (lhs, rhs, output, builtin_output))
    assert output.cpu().tolist() == expected
    assert builtin_output.cpu().tolist() == expected


@pytest.mark.parametrize("dtype", _DTYPES, ids=str)
@pytest.mark.parametrize("operation,propagate_nan,expected", [
    (cl.maximum, False, [3, 3, _NAN, 0.0, 0.0, 7, 7, 3]),
    (cl.maximum, True, [_NAN, _NAN, _NAN, 0.0, 0.0, 7, 7, 3]),
    (cl.minimum, False, [3, 3, _NAN, 0.0, 0.0, -5, -5, 3]),
    (cl.minimum, True, [_NAN, _NAN, _NAN, -0.0, -0.0, -5, -5, 3]),
])
def test_minmax_vector(dtype, operation, propagate_nan, expected):
    @cl.kernel
    def kernel(lhs, rhs, output):
        x, y = lhs.pointer().load(count=8), rhs.pointer().load(count=8)
        result = operation(x, y, propagate_nan=propagate_nan)
        cl.static_assert(result.dtype == dtype)
        output.pointer().store(result)

    lhs_values = [3, _NAN, _NAN, 0.0, 0.0, 7, -5, 3]
    rhs_values = [_NAN, 3, _NAN, 0.0, 0.0, -5, 7, 3]
    # Only the propagating mode specifies the result sign for mixed-zero ties.
    if propagate_nan:
        lhs_values[3], rhs_values[4] = -0.0, -0.0
    torch_dtype = datatype.to_torch_dtype(dtype)
    lhs, rhs = (torch.tensor(values, dtype=torch_dtype, device="cuda")
                for values in (lhs_values, rhs_values))
    output = torch.empty_like(lhs)
    expected = torch.tensor(expected, dtype=torch_dtype, device="cuda")
    cl.launch(torch.cuda.current_stream(), (1,), (1,), kernel, (lhs, rhs, output))
    _assert_float_exact(output, expected)


@pytest.mark.parametrize("operation,expected", [
    (min, 4), (cl.minimum, 4), (max, 5), (cl.maximum, 5),
])
def test_minmax_constants(operation, expected):
    def kernel():
        cl.static_assert(operation(4, 5) == expected)

    compile_kernel(kernel)
