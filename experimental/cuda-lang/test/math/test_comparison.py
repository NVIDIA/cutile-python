# SPDX-FileCopyrightText: Copyright (c) <2026> NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

import operator

import pytest
import torch

import cuda.lang as cl
import cuda.lang._datatype as datatype


_COMPARISONS = (
    (cl.less, operator.lt),
    (cl.less_equal, operator.le),
    (cl.greater, operator.gt),
    (cl.greater_equal, operator.ge),
    (cl.equal, operator.eq),
    (cl.not_equal, operator.ne),
)
_DTYPES = (cl.bool_, *datatype.signed_integral_dtypes, *datatype.unsigned_integral_dtypes,
           cl.float16, cl.bfloat16, cl.float32, cl.float64)


def _comparison_values(dtype):
    if dtype == cl.bool_:
        return [False, False, True, True], [False, True, False, True]
    if datatype.is_integral(dtype):
        limits = torch.iinfo(datatype.to_torch_dtype(dtype))
        if datatype.is_signed(dtype):
            # Mixed signs and integer limits distinguish signed comparisons.
            lhs = [-7, 9, 5, -1, 5, 5, 6, limits.min, limits.max]
            rhs = [3, 2, -2, -4, 5, 6, 5, limits.max, limits.min]
        else:
            # Compare across the high bit in both orders to catch signed lowering.
            high = 1 << (dtype.bitwidth - 1)
            lhs = [0, 1, 1, high, high - 1, limits.max, limits.max]
            rhs = [1, 0, 1, high - 1, high, high, limits.max]
        return lhs, rhs

    limits = torch.finfo(datatype.to_torch_dtype(dtype))
    # The smallest subnormal must compare greater than zero without being flushed.
    subnormal = limits.tiny * limits.eps
    inf, nan = float("inf"), float("nan")
    lhs = [-7, 9, 5, -1, 5, 5, 6, 0.0, -0.0, inf, -inf, nan, 1, nan, subnormal, 0]
    rhs = [3, 2, -2, -4, 5, 6, 5, -0.0, 0.0, inf, inf, 1, nan, nan, 0, subnormal]
    return lhs, rhs


@pytest.mark.parametrize("dtype", _DTYPES, ids=str)
@pytest.mark.parametrize("operation,python_op", _COMPARISONS)
def test_comparison(operation, python_op, dtype):
    @cl.kernel
    def kernel(lhs, rhs, output, operator_output):
        i = cl.thread_index(0)
        result = operation(lhs[i], rhs[i])
        operator_result = python_op(lhs[i], rhs[i])
        cl.static_assert(result.dtype == cl.bool_)
        cl.static_assert(operator_result.dtype == cl.bool_)
        output[i] = result
        operator_output[i] = operator_result

    lhs_values, rhs_values = _comparison_values(dtype)
    torch_dtype = datatype.to_torch_dtype(dtype)
    lhs, rhs = (torch.tensor(values, dtype=torch_dtype, device="cuda")
                for values in (lhs_values, rhs_values))
    output = torch.empty_like(lhs, dtype=torch.bool)
    operator_output = torch.empty_like(output)
    expected = [python_op(x, y) for x, y in zip(lhs_values, rhs_values, strict=True)]
    cl.launch(torch.cuda.current_stream(), (1,), (lhs.numel(),), kernel,
              (lhs, rhs, output, operator_output))
    assert output.cpu().tolist() == expected
    assert operator_output.cpu().tolist() == expected


@pytest.mark.parametrize("operation", [python_op for _, python_op in _COMPARISONS])
def test_comparison_bool_to_int(operation):
    @cl.kernel
    def kernel(lhs, rhs, output):
        i = cl.thread_index(0)
        output[i] = cl.int8(operation(lhs[i], rhs[i]))

    # Each comparison produces both False and True, which must convert to 0 and 1.
    lhs_values, rhs_values = [0, 1, 2], [1, 1, 1]
    lhs, rhs = (torch.tensor(values, dtype=torch.int32, device="cuda")
                for values in (lhs_values, rhs_values))
    output = torch.empty(3, dtype=torch.int8, device="cuda")
    expected = [int(operation(x, y)) for x, y in zip(lhs_values, rhs_values, strict=True)]
    cl.launch(torch.cuda.current_stream(), (1,), (3,), kernel, (lhs, rhs, output))
    assert output.cpu().tolist() == expected
