# SPDX-FileCopyrightText: Copyright (c) <2026> NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

import re

import pytest
import torch
import cuda.lang as cl
import cuda.lang._datatype as datatype
from cuda.lang.compilation import KernelSignature

from .cuda_reference import run_reference, unary_reference_source


_DTYPES = (cl.float16, cl.bfloat16, cl.float32, cl.float64)
_REJECTIONS = [
    (cl.float64, False, "{api} does not support float64 operands; use {fn} instead."),
    (cl.float16, True, "{api} with float16 operands requires flush_to_zero=False; got True."),
    (cl.bfloat16, True, "{api} with bfloat16 operands requires flush_to_zero=False; got True."),
    (cl.float32, None, 'Invalid argument "flush_to_zero" of {api}(): '
     'Expected a boolean constant, but given value has type None'),
]


@pytest.mark.parametrize("dtype", _DTYPES, ids=str)
def test_log(dtype, compile_cuda):
    @cl.kernel
    def kernel(input, output):
        i = cl.thread_index(0)
        output[i] = cl.log(input[i])

    function = {cl.float16: "hlog", cl.bfloat16: "hlog",
                cl.float32: "logf", cl.float64: "log"}[dtype]
    reference = compile_cuda(unary_reference_source(dtype, f"{function}(x)"))
    values = [0.0, -0.0, 0.25, 0.5, 1.0, 1.5, 2.0, 10.0, -1.0, float("inf"), float("nan")]
    values += [torch.finfo(datatype.to_torch_dtype(dtype)).tiny / 2]
    if dtype == cl.float16:
        # Exact FP16 input bits triggering CUDA hlog's four post-narrowing fixes
        # in cuda_fp16.hpp. Their deltas are -2^-8, -2^-20, -2^-17, and +2^-8.
        values += torch.tensor([0x160D, 0x3BFE, 0x3C0B, 0x6051],
                               dtype=torch.uint16).view(torch.float16).tolist()
    inputs = torch.tensor(values, dtype=datatype.to_torch_dtype(dtype), device="cuda")
    output = torch.empty_like(inputs)
    stream = torch.cuda.current_stream()
    expected = run_reference(stream, reference, inputs)
    cl.launch(stream, (1,), (inputs.numel(),), kernel, (inputs, output))
    torch.testing.assert_close(output, expected, rtol=0, atol=0, equal_nan=True)


@pytest.mark.parametrize("dtype", _DTYPES, ids=str)
def test_log2(dtype, compile_cuda):
    @cl.kernel
    def kernel(input, output):
        i = cl.thread_index(0)
        output[i] = cl.log2(input[i])

    function = {cl.float16: "hlog2", cl.bfloat16: "hlog2",
                cl.float32: "log2f", cl.float64: "log2"}[dtype]
    reference = compile_cuda(unary_reference_source(dtype, f"{function}(x)"))
    values = [0.0, -0.0, 0.25, 0.5, 1.0, 1.5, 2.0, 10.0, -1.0, float("inf"), float("nan")]
    values += [torch.finfo(datatype.to_torch_dtype(dtype)).tiny / 2]
    if dtype == cl.float16:
        # These FP16 inputs target CUDA hlog2's result-based corrections:
        # pre-correction results 0xA2E2 and 0xBF46, respectively. Unlike hlog,
        # hlog2 selects the correction from the narrowed result, not the input.
        values += torch.tensor([0x3BED, 0x3489], dtype=torch.uint16).view(torch.float16).tolist()
    inputs = torch.tensor(values, dtype=datatype.to_torch_dtype(dtype), device="cuda")
    output = torch.empty_like(inputs)
    stream = torch.cuda.current_stream()
    expected = run_reference(stream, reference, inputs)
    cl.launch(stream, (1,), (inputs.numel(),), kernel, (inputs, output))
    torch.testing.assert_close(output, expected, rtol=0, atol=0, equal_nan=True)


def _check_fast(operation, torch_reference, dtype, ftz, rtol, atol, expected_ptx,
                unexpected_ptx=None):
    from ..util import compile_kernel

    @cl.kernel
    def kernel(input, output):
        i = cl.thread_index(0)
        output[i] = operation(input[i], flush_to_zero=ftz)

    inputs = torch.tensor([0.125, 0.25, 0.75, 1.0, 1.25, 2.0, 4.0, 16.0],
                          dtype=datatype.to_torch_dtype(dtype), device="cuda")
    output = torch.empty_like(inputs)
    signature = KernelSignature.from_kernel_args(kernel, (inputs, output))
    compile_kernel(kernel, signature, assert_in_ptx=expected_ptx,
                   assert_not_in_ptx=unexpected_ptx)
    cl.launch(torch.cuda.current_stream(), (1,), (inputs.numel(),), kernel, (inputs, output))
    expected = torch_reference(inputs.to(torch.float64))
    torch.testing.assert_close(output.to(torch.float64), expected, rtol=rtol, atol=atol)


# PTX lg2 has absolute error <=2^-22 on (0.5, 2), relative error <=2^-22 elsewhere.
# RN multiplication by FP32 ln(2) adds coefficient error (<2.8e-9 relative) and
# rounding (<=2^-24 relative): combined bounds <3.01e-7 relative, <1.653e-7 absolute.
# Half RN narrowing adds relative error <=2^-11 (f16) or <=2^-8 (bf16).
# Include up to 2^-25 absolute rounding error for subnormal f16 results near zero.
# These test inputs/results are normal or zero, so FTZ adds no error.
# https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#floating-point-instructions-lg2
@pytest.mark.parametrize("dtype,ftz,rtol,atol", [
    (cl.float16, False, 5e-4, 2e-7),
    (cl.bfloat16, False, 4e-3, 1.7e-7),
    (cl.float32, False, 3.1e-7, 1.7e-7),
    (cl.float32, True, 3.1e-7, 1.7e-7),
])
def test_log_fast(dtype, ftz, rtol, atol):
    expected_ptx = (("lg2.approx.ftz.f32", "mul.rn.ftz.f32") if ftz
                    else ("lg2.approx.f32", "mul.f32"))
    unexpected_ptx = None if ftz else "lg2.approx.ftz.f32"
    _check_fast(cl.log_fast, torch.log, dtype, ftz, rtol, atol,
                expected_ptx, unexpected_ptx)


# Apply lg2's absolute/relative bounds directly for f32. For half types, add
# RN narrowing as above: rtol >= u + (1+u)*2^-22, atol >= (1+u)*2^-22.
# The f16 absolute budget also includes 2^-25 for subnormal rounding near zero.
@pytest.mark.parametrize("dtype,ftz,rtol,atol", [
    (cl.float16, False, 5e-4, 2.7e-7),
    (cl.bfloat16, False, 4e-3, 2.4e-7),
    (cl.float32, False, 2.0 ** -22, 2.0 ** -22),
    (cl.float32, True, 2.0 ** -22, 2.0 ** -22),
])
def test_log2_fast(dtype, ftz, rtol, atol):
    expected_ptx = "lg2.approx.ftz.f32" if ftz else "lg2.approx.f32"
    unexpected_ptx = None if ftz else "lg2.approx.ftz.f32"
    _check_fast(cl.log2_fast, torch.log2, dtype, ftz, rtol, atol,
                expected_ptx, unexpected_ptx)


def _check_reject(operation, dtype, ftz, message):
    from ..util import compile_kernel
    from cuda.lang._exception import TypeCheckingError

    def kernel():
        x = cl.shared_array(1, dtype)
        x[0] = operation(x[0], flush_to_zero=ftz)

    message = message.format(api=operation.__name__, fn=operation.__name__.removesuffix("_fast"))
    compile_kernel(kernel, raises=pytest.raises(TypeCheckingError, match=re.escape(message)))


@pytest.mark.parametrize("dtype,ftz,message", _REJECTIONS)
def test_log_fast_reject(dtype, ftz, message):
    _check_reject(cl.log_fast, dtype, ftz, message)


@pytest.mark.parametrize("dtype,ftz,message", _REJECTIONS)
def test_log2_fast_reject(dtype, ftz, message):
    _check_reject(cl.log2_fast, dtype, ftz, message)
