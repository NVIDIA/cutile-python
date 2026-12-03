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

from .cuda_reference import run_reference, unary_reference_source
from ..util import compile_kernel


_DTYPES = (cl.float16, cl.bfloat16, cl.float32, cl.float64)
_MODES = (cl.RoundingMode.RN, cl.RoundingMode.RZ, cl.RoundingMode.RM, cl.RoundingMode.RP)


def _check_standard(operation, dtype, mode, expression, compile_cuda):
    @cl.kernel
    def kernel(input, output):
        i = cl.thread_index(0)
        if mode is None:
            output[i] = operation(input[i])
        else:
            output[i] = operation(input[i], rounding_mode=mode)

    torch_dtype = datatype.to_torch_dtype(dtype)
    limits = torch.finfo(torch_dtype)
    values = [0.0, -0.0, 0.125, 1.0, 2.0, 3.0, -3.0, limits.tiny / 2,
              limits.max, float("inf"), -float("inf"), float("nan")]
    inputs = torch.tensor(values, dtype=torch_dtype, device="cuda")
    output = torch.empty_like(inputs)
    reference = compile_cuda(unary_reference_source(dtype, expression))
    stream = torch.cuda.current_stream()
    expected = run_reference(stream, reference, inputs)
    cl.launch(stream, (1,), (inputs.numel(),), kernel, (inputs, output))
    # Exact CUDA-reference compatibility, including approximate half RN recipes;
    # this does not claim that every operation is correctly rounded.
    torch.testing.assert_close(output, expected, rtol=0, atol=0, equal_nan=True)
    zeros = expected == 0
    assert torch.equal(torch.signbit(output[zeros]), torch.signbit(expected[zeros]))


@pytest.mark.parametrize("dtype", _DTYPES, ids=str)
@pytest.mark.parametrize("rounding_mode", _MODES, ids=str)
def test_sqrt(dtype, rounding_mode, compile_cuda):
    direction = {
        cl.RoundingMode.RN: "rn",
        cl.RoundingMode.RZ: "rz",
        cl.RoundingMode.RM: "rd",
        cl.RoundingMode.RP: "ru",
    }[rounding_mode]
    if rounding_mode == cl.RoundingMode.RN and dtype in (cl.float16, cl.bfloat16):
        expression = "hsqrt(x)"
    elif dtype == cl.float16:
        expression = f"__float2half_{direction}(__fsqrt_{direction}(__half2float(x)))"
    elif dtype == cl.bfloat16:
        expression = f"__float2bfloat16_{direction}(__fsqrt_{direction}(__bfloat162float(x)))"
    elif dtype == cl.float32:
        expression = f"__fsqrt_{direction}(x)"
    else:
        expression = f"__dsqrt_{direction}(x)"
    _check_standard(cl.sqrt, dtype, rounding_mode, expression, compile_cuda)


@pytest.mark.parametrize("dtype", _DTYPES, ids=str)
@pytest.mark.parametrize("rounding_mode", _MODES, ids=str)
def test_reciprocal(dtype, rounding_mode, compile_cuda):
    direction = {
        cl.RoundingMode.RN: "rn",
        cl.RoundingMode.RZ: "rz",
        cl.RoundingMode.RM: "rd",
        cl.RoundingMode.RP: "ru",
    }[rounding_mode]
    if rounding_mode == cl.RoundingMode.RN and dtype in (cl.float16, cl.bfloat16):
        expression = "hrcp(x)"
    elif dtype == cl.float16:
        expression = f"__float2half_{direction}(__frcp_{direction}(__half2float(x)))"
    elif dtype == cl.bfloat16:
        expression = f"__float2bfloat16_{direction}(__frcp_{direction}(__bfloat162float(x)))"
    elif dtype == cl.float32:
        expression = f"__frcp_{direction}(x)"
    else:
        expression = f"__drcp_{direction}(x)"
    _check_standard(cl.reciprocal, dtype, rounding_mode, expression, compile_cuda)


@pytest.mark.parametrize("dtype", _DTYPES, ids=str)
def test_rsqrt(dtype, compile_cuda):
    if dtype in (cl.float16, cl.bfloat16):
        expression = "hrsqrt(x)"
    elif dtype == cl.float32:
        expression = "rsqrtf(x)"
    else:
        expression = "rsqrt(x)"
    _check_standard(cl.rsqrt, dtype, None, expression, compile_cuda)


def _check_fast(operation, reference, dtype, ftz, rtol, instruction):
    @cl.kernel
    def kernel(input, output):
        i = cl.thread_index(0)
        output[i] = operation(input[i], flush_to_zero=ftz)

    inputs = torch.tensor([0.125, 0.5, 1.0, 2.0, 3.0, 16.0, 0.0, -0.0,
                           float("inf"), -float("inf"), float("nan")],
                          dtype=datatype.to_torch_dtype(dtype), device="cuda")
    output = torch.empty_like(inputs)
    signature = KernelSignature.from_kernel_args(kernel, (inputs, output))
    compile_kernel(kernel, signature, assert_in_ptx=instruction)
    cl.launch(torch.cuda.current_stream(), (1,), (inputs.numel(),), kernel, (inputs, output))
    expected = reference(inputs.to(torch.float64))
    torch.testing.assert_close(output.to(torch.float64), expected,
                               rtol=rtol, atol=0, equal_nan=True)
    zeros = expected == 0
    assert torch.equal(torch.signbit(output[zeros]), torch.signbit(expected[zeros]))
    if dtype == cl.float64:
        finite = output[torch.isfinite(output)]
        assert torch.all((finite.view(torch.int64) & 0xffffffff) == 0)


# PTX sqrt.approx.f32 has relative error <=2^-23.
# Half RN narrowing adds u=2^-11 (f16) or u=2^-8 (bf16): u+(1+u)*2^-23
# fits 5e-4 / 4e-3. Finite nonzero results here are normal, so atol=0 suffices.
# https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#floating-point-instructions-sqrt
@pytest.mark.parametrize("dtype,ftz,rtol,instruction", [
    (cl.float16, False, 5e-4, "sqrt.approx.f32"),
    (cl.bfloat16, False, 4e-3, "sqrt.approx.f32"),
    (cl.float32, False, 2.0 ** -23, "sqrt.approx.f32"),
    (cl.float32, True, 2.0 ** -23, "sqrt.approx.ftz.f32"),
])
def test_sqrt_fast(dtype, ftz, rtol, instruction):
    _check_fast(cl.sqrt_fast, torch.sqrt, dtype, ftz, rtol, instruction)


# PTX rcp.approx.f32 has <=1 ULP error. Conservatively include 0.5 ULP for
# reference rounding when comparing with FP64: relative error <=1.5*2^-23.
# Including half RN narrowing still fits 5e-4 / 4e-3 as above.
# The coarse f64 variant has no documented numerical error bound: 2e-6 is a
# regression threshold for these inputs, not a PTX accuracy guarantee.
# Its documented low-32-bit-zero property is checked separately in _check_fast.
# https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#floating-point-instructions-rcp
@pytest.mark.parametrize("dtype,ftz,rtol,instruction", [
    (cl.float16, False, 5e-4, "rcp.approx.f32"),
    (cl.bfloat16, False, 4e-3, "rcp.approx.f32"),
    (cl.float32, False, 1.5 * 2.0 ** -23, "rcp.approx.f32"),
    (cl.float32, True, 1.5 * 2.0 ** -23, "rcp.approx.ftz.f32"),
    (cl.float64, True, 2e-6, "rcp.approx.ftz.f64"),
])
def test_reciprocal_fast(dtype, ftz, rtol, instruction):
    _check_fast(cl.reciprocal_fast, torch.reciprocal, dtype, ftz, rtol, instruction)


# PTX rsqrt.approx.f32 has relative error <=2^-22.9; half RN narrowing
# again fits 5e-4 / 4e-3. The f64 2e-6 threshold is a regression check only,
# for the same reason as the coarse f64 reciprocal above.
# https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#floating-point-instructions-rsqrt
@pytest.mark.parametrize("dtype,ftz,rtol,instruction", [
    (cl.float16, False, 5e-4, "rsqrt.approx.f32"),
    (cl.bfloat16, False, 4e-3, "rsqrt.approx.f32"),
    (cl.float32, False, 2.0 ** -22.9, "rsqrt.approx.f32"),
    (cl.float32, True, 2.0 ** -22.9, "rsqrt.approx.ftz.f32"),
    (cl.float64, True, 2e-6, "rsqrt.approx.ftz.f64"),
])
def test_rsqrt_fast(dtype, ftz, rtol, instruction):
    _check_fast(cl.rsqrt_fast, torch.rsqrt, dtype, ftz, rtol, instruction)


# Model FTZ on inputs/results explicitly. The remaining finite nonzero outputs
# use the same accuracy bounds as above; standard RN sqrt/rcp need only 2^-24.
@pytest.mark.parametrize("operation,dtype,reference,rtol", [
    (cl.sqrt, cl.float32, torch.sqrt, 2.0 ** -24),
    (cl.sqrt_fast, cl.float32, torch.sqrt, 2.0 ** -23),
    (cl.reciprocal, cl.float32, torch.reciprocal, 2.0 ** -24),
    (cl.reciprocal_fast, cl.float32, torch.reciprocal, 1.5 * 2.0 ** -23),
    (cl.reciprocal_fast, cl.float64, torch.reciprocal, 2e-6),
    (cl.rsqrt, cl.float32, torch.rsqrt, 2.0 ** -22.9),
    (cl.rsqrt_fast, cl.float32, torch.rsqrt, 2.0 ** -22.9),
    (cl.rsqrt_fast, cl.float64, torch.rsqrt, 2e-6),
])
def test_sqrt_reciprocal_rsqrt_ftz(operation, dtype, reference, rtol):
    @cl.kernel
    def kernel(input, output):
        i = cl.thread_index(0)
        output[i] = operation(input[i], flush_to_zero=True)

    torch_dtype = datatype.to_torch_dtype(dtype)
    tiny = torch.finfo(torch_dtype).tiny
    maximum = torch.finfo(torch_dtype).max
    inputs = torch.tensor([tiny / 2, -tiny / 2, maximum, -maximum, 3.0, -0.0],
                          dtype=torch_dtype, device="cuda")
    output = torch.empty_like(inputs)
    cl.launch(torch.cuda.current_stream(), (1,), (inputs.numel(),), kernel, (inputs, output))
    flushed = torch.where(inputs.abs() < tiny,
                          torch.copysign(torch.zeros_like(inputs), inputs), inputs)
    expected = reference(flushed.to(torch.float64))
    expected = torch.where(expected.abs() < tiny,
                           torch.copysign(torch.zeros_like(expected), expected), expected)
    torch.testing.assert_close(output.to(torch.float64), expected,
                               rtol=rtol, atol=0, equal_nan=True)
    zeros = expected == 0
    assert torch.equal(torch.signbit(output[zeros]), torch.signbit(expected[zeros]))


@pytest.mark.parametrize("operation,dtype,ftz,message", [
    (cl.sqrt_fast, cl.float64, False,
     "sqrt_fast does not support float64 operands; use sqrt instead"),
    (cl.reciprocal_fast, cl.float64, False,
     "reciprocal_fast with float64 operands requires flush_to_zero=True"),
    (cl.rsqrt_fast, cl.float64, False,
     "rsqrt_fast with float64 operands requires flush_to_zero=True"),
    *[(operation, dtype, True,
       f"{operation.__name__} with {dtype} operands requires flush_to_zero=False; got True.")
      for operation in (cl.sqrt_fast, cl.reciprocal_fast, cl.rsqrt_fast)
      for dtype in (cl.float16, cl.bfloat16)],
])
def test_sqrt_reciprocal_rsqrt_fast_reject(operation, dtype, ftz, message):
    def kernel():
        data = cl.shared_array(1, dtype)
        data[0] = operation(data[0], flush_to_zero=ftz)

    compile_kernel(kernel, raises=pytest.raises(TypeCheckingError, match=re.escape(message)))


@pytest.mark.parametrize("dtype", [cl.float16, cl.bfloat16, cl.float64], ids=str)
def test_rsqrt_reject(dtype):
    def kernel():
        data = cl.shared_array(1, dtype)
        data[0] = cl.rsqrt(data[0], flush_to_zero=True)

    compile_kernel(kernel, raises=pytest.raises(
        TypeCheckingError,
        match="rsqrt flush_to_zero=True is supported only for float32 operands",
    ))
