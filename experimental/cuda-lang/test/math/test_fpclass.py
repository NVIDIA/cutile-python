# SPDX-FileCopyrightText: Copyright (c) <2026> NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

import cuda.lang as cl
import cuda.lang._datatype as datatype
from cuda.lang._exception import TypeCheckingError

from ..util import compile_kernel


_DTYPES = (cl.float16, cl.bfloat16, cl.float32, cl.float64)


def _classification_inputs(dtype):
    torch_dtype = datatype.to_torch_dtype(dtype)
    limits = torch.finfo(torch_dtype)
    smallest_subnormal = limits.tiny * limits.eps
    # These adjacent values distinguish normal from subnormal for each dtype.
    largest_subnormal = limits.tiny - smallest_subnormal
    return torch.tensor([
        0.0, -0.0, float("nan"), float("inf"), -float("inf"),
        1.0, -1.0, limits.max, -limits.max, limits.tiny, -limits.tiny,
        largest_subnormal, -largest_subnormal, smallest_subnormal, -smallest_subnormal,
        limits.tiny / 2, -limits.tiny / 2,
    ], dtype=torch_dtype, device="cuda")


def _check_scalar(operation, inputs, expected):
    @cl.kernel
    def kernel(input, output):
        i = cl.thread_index(0)
        result = operation(input[i])
        cl.static_assert(result.dtype == cl.bool_)
        output[i] = result

    output = torch.empty_like(inputs, dtype=torch.bool)
    cl.launch(torch.cuda.current_stream(), (1,), (inputs.numel(),), kernel, (inputs, output))
    torch.testing.assert_close(output, expected, rtol=0, atol=0)


@pytest.mark.parametrize("dtype", _DTYPES, ids=str)
def test_isnan(dtype):
    inputs = _classification_inputs(dtype)
    _check_scalar(cl.isnan, inputs, torch.isnan(inputs))


@pytest.mark.parametrize("dtype", _DTYPES, ids=str)
def test_isinf(dtype):
    inputs = _classification_inputs(dtype)
    _check_scalar(cl.isinf, inputs, torch.isinf(inputs))


@pytest.mark.parametrize("dtype", _DTYPES, ids=str)
def test_isfinite(dtype):
    inputs = _classification_inputs(dtype)
    _check_scalar(cl.isfinite, inputs, torch.isfinite(inputs))


@pytest.mark.parametrize("dtype", _DTYPES, ids=str)
def test_isnormal(dtype):
    inputs = _classification_inputs(dtype)
    expected = torch.isfinite(inputs) & (inputs.abs() >= torch.finfo(inputs.dtype).tiny)
    _check_scalar(cl.isnormal, inputs, expected)


@pytest.mark.parametrize("operation,expected", [
    (cl.isnan, [False, False, False, True]),
    (cl.isinf, [False, False, True, False]),
    (cl.isfinite, [True, True, False, False]),
    (cl.isnormal, [False, True, False, False]),
])
def test_fpclass_vector(operation, expected):
    @cl.kernel
    def kernel(input, output):
        result = operation(input.pointer().load(count=4))
        cl.static_assert(result.dtype == cl.bool_)
        output.pointer().store(result)

    # Mixed classes ensure every vector lane contributes a distinct check.
    inputs = torch.tensor([torch.finfo(torch.float32).tiny / 2, 1.0,
                           float("inf"), float("nan")], dtype=torch.float32, device="cuda")
    output = torch.empty(4, dtype=torch.bool, device="cuda")
    expected = torch.tensor(expected, dtype=torch.bool, device="cuda")
    cl.launch(torch.cuda.current_stream(), (1,), (1,), kernel, (inputs, output))
    torch.testing.assert_close(output, expected, rtol=0, atol=0)


def test_isnormal_reject():
    def kernel():
        cl.isnormal(cl.float8_e4m3fn(float("inf")))

    compile_kernel(kernel, raises=pytest.raises(
        TypeCheckingError,
        match="Expected scalar or vector to satisfy constraint is_unrestricted_float",
    ))
