# SPDX-FileCopyrightText: Copyright (c) <2026> NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

import operator

import pytest
import torch

import cuda.lang as cl
import cuda.lang._datatype as datatype
from cuda.lang._exception import TypeCheckingError

from ..util import compile_kernel


_INTEGER_DTYPES = (*datatype.signed_integral_dtypes, *datatype.unsigned_integral_dtypes)


def _binary_values(dtype):
    if dtype == cl.bool_:
        # Cover all four boolean input pairs.
        return [False, False, True, True], [False, True, False, True]
    # Cover overlapping bit patterns, zero operands, and small mixed patterns.
    if datatype.is_signed(dtype):
        # Cover negative/positive, positive/positive, positive/negative,
        # and negative/negative operand pairs.
        lhs = [0b1100, 0, 1, 13, -7, 9, 5, -1]
        rhs = [0b1010, 1, 0, 6, 3, 2, -2, -4]
    else:
        # high has only the top bit set; high - 1 has every lower bit set.
        # For uint8, 128 and 127 give AND=0 and OR=XOR=255. Test both orders.
        high = 1 << (dtype.bitwidth - 1)
        lhs = [0b1100, 0, 1, 13, high, high - 1]
        rhs = [0b1010, 1, 0, 6, high - 1, high]
    return lhs, rhs


def _check_binary(operation, python_op, dtype, lhs_values, rhs_values):
    @cl.kernel
    def kernel(lhs, rhs, output, operator_output):
        i = cl.thread_index(0)
        result = operation(lhs[i], rhs[i])
        operator_result = python_op(lhs[i], rhs[i])
        cl.static_assert(result.dtype == dtype)
        cl.static_assert(operator_result.dtype == dtype)
        output[i] = result
        operator_output[i] = operator_result

    torch_dtype = datatype.to_torch_dtype(dtype)
    lhs, rhs = (torch.tensor(values, dtype=torch_dtype, device="cuda")
                for values in (lhs_values, rhs_values))
    output, operator_output = torch.empty_like(lhs), torch.empty_like(lhs)
    expected = [python_op(x, y) for x, y in zip(lhs_values, rhs_values, strict=True)]
    cl.launch(torch.cuda.current_stream(), (1,), (lhs.numel(),), kernel,
              (lhs, rhs, output, operator_output))
    assert output.cpu().tolist() == expected
    assert operator_output.cpu().tolist() == expected


@pytest.mark.parametrize("dtype", (*_INTEGER_DTYPES, cl.bool_), ids=str)
def test_bitwise_and(dtype):
    _check_binary(cl.bitwise_and, operator.and_, dtype, *_binary_values(dtype))


@pytest.mark.parametrize("dtype", (*_INTEGER_DTYPES, cl.bool_), ids=str)
def test_bitwise_or(dtype):
    _check_binary(cl.bitwise_or, operator.or_, dtype, *_binary_values(dtype))


@pytest.mark.parametrize("dtype", (*_INTEGER_DTYPES, cl.bool_), ids=str)
def test_bitwise_xor(dtype):
    _check_binary(cl.bitwise_xor, operator.xor, dtype, *_binary_values(dtype))


@pytest.mark.parametrize("dtype", _INTEGER_DTYPES, ids=str)
def test_bitwise_lshift(dtype):
    # Keep results representable while exercising a shift near the dtype width.
    _check_binary(cl.bitwise_lshift, operator.lshift, dtype,
                  [0, 1, 3, 5], [0, dtype.bitwidth - 2, 2, 1])


@pytest.mark.parametrize("dtype", _INTEGER_DTYPES, ids=str)
def test_bitwise_rshift(dtype):
    if datatype.is_signed(dtype):
        lhs = [0, 48, -16, -1]
    else:
        # Unsigned right shift must shift in zeros, even when the high bit is set.
        lhs = [0, 48, 1 << (dtype.bitwidth - 1), (1 << dtype.bitwidth) - 1]
    _check_binary(cl.bitwise_rshift, operator.rshift, dtype,
                  lhs, [0, 3, 2, dtype.bitwidth - 1])


@pytest.mark.parametrize("dtype", (cl.int32, cl.bool_), ids=str)
def test_bitwise_not(dtype):
    @cl.kernel
    def kernel(input, output, operator_output):
        i = cl.thread_index(0)
        result = cl.bitwise_not(input[i])
        operator_result = ~input[i]
        cl.static_assert(result.dtype == dtype)
        cl.static_assert(operator_result.dtype == dtype)
        output[i] = result
        operator_output[i] = operator_result

    inputs = torch.tensor([0, 1, 0xffff, 13, -1], dtype=datatype.to_torch_dtype(dtype),
                          device="cuda")
    output, operator_output = torch.empty_like(inputs), torch.empty_like(inputs)
    expected = torch.bitwise_not(inputs).cpu().tolist()
    cl.launch(torch.cuda.current_stream(), (1,), (inputs.numel(),), kernel,
              (inputs, output, operator_output))
    assert output.cpu().tolist() == expected
    assert operator_output.cpu().tolist() == expected


@pytest.mark.parametrize("operation,python_op", [
    (cl.bitwise_and, operator.and_), (cl.bitwise_or, operator.or_), (cl.bitwise_xor, operator.xor),
])
def test_bitwise_binary_vector(operation, python_op):
    @cl.kernel
    def kernel(lhs, rhs, output, operator_output):
        x, y = lhs.pointer().load(count=4), rhs.pointer().load(count=4)
        result, operator_result = operation(x, y), python_op(x, y)
        cl.static_assert(result.dtype == cl.int32)
        cl.static_assert(operator_result.dtype == cl.int32)
        output.pointer().store(result)
        operator_output.pointer().store(operator_result)

    lhs_values, rhs_values = [-7, 9, 5, -1], [3, 2, -2, -4]
    lhs, rhs = (torch.tensor(values, dtype=torch.int32, device="cuda")
                for values in (lhs_values, rhs_values))
    output, operator_output = torch.empty_like(lhs), torch.empty_like(lhs)
    expected = [python_op(x, y) for x, y in zip(lhs_values, rhs_values, strict=True)]
    cl.launch(torch.cuda.current_stream(), (1,), (1,), kernel, (lhs, rhs, output, operator_output))
    assert output.cpu().tolist() == expected
    assert operator_output.cpu().tolist() == expected


@pytest.mark.parametrize("dtype", (cl.int32, cl.bool_), ids=str)
def test_bitwise_not_vector(dtype):
    @cl.kernel
    def kernel(input, output, operator_output):
        value = input.pointer().load(count=5)
        result, operator_result = cl.bitwise_not(value), ~value
        cl.static_assert(result.dtype == dtype)
        cl.static_assert(operator_result.dtype == dtype)
        output.pointer().store(result)
        operator_output.pointer().store(operator_result)

    inputs = torch.tensor([0, 1, 0xffff, 13, -1], dtype=datatype.to_torch_dtype(dtype),
                          device="cuda")
    output, operator_output = torch.empty_like(inputs), torch.empty_like(inputs)
    expected = torch.bitwise_not(inputs).cpu().tolist()
    cl.launch(torch.cuda.current_stream(), (1,), (1,), kernel, (inputs, output, operator_output))
    assert output.cpu().tolist() == expected
    assert operator_output.cpu().tolist() == expected


@pytest.mark.parametrize("value", (False, True))
def test_bitwise_not_typed_bool_constant(value):
    @cl.kernel
    def kernel(output):
        x = cl.bool_(value)
        output[0] = cl.bitwise_not(x)
        output[1] = ~x

    # Typed boolean inversion produces 0/1, not Python's integer -1/-2.
    output = torch.empty(2, dtype=torch.int32, device="cuda")
    cl.launch(torch.cuda.current_stream(), (1,), (1,), kernel, (output,))
    assert output.cpu().tolist() == [not value, not value]


@pytest.mark.parametrize("value,expected_invert", [(False, -1), (True, -2)])
def test_bitwise_not_python_bool_constant(value, expected_invert):
    @cl.kernel
    def kernel(output_not, output_invert):
        output_not[0] = cl.bitwise_not(value)
        output_invert[0] = ~value

    output_not = torch.empty(1, dtype=torch.bool, device="cuda")
    output_invert = torch.empty(1, dtype=torch.int32, device="cuda")
    cl.launch(torch.cuda.current_stream(), (1,), (1,), kernel, (output_not, output_invert))
    assert output_not.item() == (not value)
    assert output_invert.item() == expected_invert


@pytest.mark.parametrize("operation,lhs_dtype,rhs_dtype,message", [
    (cl.bitwise_and, cl.float32, cl.float32, "Bitwise operations require integers or booleans"),
    (cl.bitwise_and, cl.int32, cl.int64, "Bitwise operands must have the same dtype"),
    (cl.bitwise_lshift, cl.bool_, cl.int32, "Left-hand side of bitwise shift must be an integer"),
    (cl.bitwise_rshift, cl.int32, cl.bool_, "Right-hand side of bitwise shift must be an integer"),
])
def test_bitwise_reject(operation, lhs_dtype, rhs_dtype, message):
    def kernel():
        lhs = cl.shared_array(1, lhs_dtype)
        rhs = cl.shared_array(1, rhs_dtype)
        operation(lhs[0], rhs[0])

    compile_kernel(kernel, raises=pytest.raises(TypeCheckingError, match=message))
