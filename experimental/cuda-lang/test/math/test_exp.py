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


@pytest.mark.parametrize(
    "dtype", (cl.float16, cl.bfloat16, cl.float32, cl.float64), ids=str,
)
def test_exp2(dtype, compile_cuda):
    @cl.kernel
    def kernel(input, output):
        i = cl.thread_index(0)
        cl.store(output.pointer(i), cl.exp2(input[i]))

    def reference_kernel(dtype):
        function = {
            cl.float16: "hexp2",
            cl.bfloat16: "hexp2",
            cl.float32: "exp2f",
            cl.float64: "exp2",
        }[dtype]
        return compile_cuda(unary_reference_source(dtype, f"{function}(x)"))

    # FP16 bits 0xA86D expose the last-bit change from CUDA hexp2's bias.
    values = [0.0, -0.0, 1.0, -1.0,
              -0.034576416015625 if dtype == cl.float16 else 0.5, -24.0, -127.0]
    stream = torch.cuda.current_stream()
    inputs = torch.tensor(values, dtype=datatype.to_torch_dtype(dtype), device="cuda")
    output = torch.empty_like(inputs)
    expected = run_reference(stream, reference_kernel(dtype), inputs)
    cl.launch(stream, (1,), (inputs.numel(),), kernel, (inputs, output))
    stream.synchronize()

    # Match CUDA C++'s recipe exactly, including half corrections and underflow.
    # This checks reference compatibility, not correct rounding of the real function.
    torch.testing.assert_close(output, expected, rtol=0, atol=0)


# Native half ex2 bounds: f16 relative error <=2^-9.9, bf16 <=2^-7.
# The scalar and packed forms use the same per-element accuracy contract.
# f32 rows use None because they check 2 ULPs below instead of a relative tolerance.
# https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#half-precision-floating-point-instructions-ex2
@pytest.mark.parametrize("dtype,ftz,arch,instruction,rtol", [
    (cl.float16, False, "75", "ex2.approx.f16", 2.0 ** -9.9),
    (cl.bfloat16, True, "90", "ex2.approx.ftz.bf16", 2.0 ** -7),
    (cl.float32, False, "80", "ex2.approx.f32", None),
    (cl.float32, True, "80", "ex2.approx.ftz.f32", None),
], ids=["f16", "bf16-ftz", "f32", "f32-ftz"])
def test_exp2_fast(dtype, ftz, arch, instruction, rtol):
    from ..util import compile_kernel

    @cl.kernel
    def kernel(input, output):
        i = cl.thread_index(0)
        output[i] = cl.exp2_fast(input[i], flush_to_zero=ftz)

    inputs = torch.tensor([-4.0, -1.5, -0.125, 0.0, 0.25, 0.5, 2.0, 4.0],
                          dtype=datatype.to_torch_dtype(dtype), device="cuda")
    output = torch.empty_like(inputs)
    signature = KernelSignature.from_kernel_args(kernel, (inputs, output))
    compile_kernel(kernel, signature, arch=f"compute_{arch}", gpu_name=f"sm_{arch}",
                   assert_in_ptx=instruction)

    minimum = (9, 0) if dtype == cl.bfloat16 else (7, 5) if dtype == cl.float16 else (7, 0)
    if torch.cuda.get_device_capability() < minimum:
        pytest.skip(f"PTX checked; runtime requires SM{minimum[0]}{minimum[1]}+")

    cl.launch(torch.cuda.current_stream(), (1,), (inputs.numel(),), kernel, (inputs, output))
    expected = torch.exp2(inputs.to(torch.float64))
    if dtype == cl.float32:
        # ex2.approx.f32 permits 2 ULPs from the correctly rounded result.
        # Use the reference's FP32 spacing: bit distance differs across powers of 2.
        rounded = expected.to(torch.float32)
        ulp = (torch.nextafter(rounded, torch.full_like(rounded, float("inf")))
               .to(torch.float64) - rounded.to(torch.float64))
        error_in_ulps = (output.to(torch.float64) - rounded.to(torch.float64)) / ulp
        torch.testing.assert_close(error_in_ulps, torch.zeros_like(expected), rtol=0, atol=2)
    else:
        # PTX's native half relative-error bounds apply directly, without narrowing.
        torch.testing.assert_close(output.to(torch.float64), expected, rtol=rtol, atol=0)


@pytest.mark.parametrize("dtype,ftz,arch,message", [
    (cl.float64, False, "80",
     "exp2_fast does not support float64 operands; use exp2 instead."),
    (cl.float16, True, "80",
     "exp2_fast with float16 operands requires flush_to_zero=False; got True."),
    (cl.bfloat16, False, "90",
     "exp2_fast with bfloat16 operands requires flush_to_zero=True; got False."),
    (cl.float32, None, "80",
     'Invalid argument "flush_to_zero" of exp2_fast(): '
     'Expected a boolean constant, but given value has type None'),
    (cl.float16, False, "70",
     "exp2_fast with float16 operands requires SM75 or newer; got SM70."),
    (cl.bfloat16, True, "80",
     "exp2_fast with bfloat16 operands requires SM90 or newer; got SM80."),
])
def test_exp2_fast_reject(dtype, ftz, arch, message):
    from ..util import compile_kernel
    from cuda.lang._exception import TypeCheckingError

    def kernel():
        x = cl.shared_array(1, dtype)
        x[0] = cl.exp2_fast(x[0], flush_to_zero=ftz)

    compile_kernel(kernel, arch=f"compute_{arch}", gpu_name=f"sm_{arch}",
                   raises=pytest.raises(TypeCheckingError, match=re.escape(message)))


# Packed lanes and any scalar tail have the same native half bounds as exp2_fast.
# All expected results are normal and nonzero, so atol=0 preserves the relative bound.
@pytest.mark.parametrize("dtype,ftz,arch,instruction,rtol", [
    (cl.float16, False, "75", "ex2.approx.f16x2", 2.0 ** -9.9),
    (cl.bfloat16, True, "90", "ex2.approx.ftz.bf16x2", 2.0 ** -7),
], ids=["f16x2", "bf16x2-ftz"])
@pytest.mark.parametrize("length", (2, 3, 4))
def test_exp2_fast_packed(dtype, ftz, arch, instruction, rtol, length):
    from ..util import compile_kernel

    @cl.kernel
    def kernel(input, output):
        output.pointer().store(
            cl.exp2_fast(input.pointer().load(count=length), flush_to_zero=ftz))

    inputs = torch.tensor([0.25, -1.0, 2.0, 0.5][:length],
                          dtype=datatype.to_torch_dtype(dtype), device="cuda")
    output = torch.empty_like(inputs)
    signature = KernelSignature.from_kernel_args(kernel, (inputs, output))
    scalar = instruction[:-2] + " "
    compile_kernel(kernel, signature, arch=f"compute_{arch}", gpu_name=f"sm_{arch}",
                   assert_in_ptx=(instruction, scalar) if length % 2 else instruction,
                   assert_not_in_ptx=None if length % 2 else scalar)

    minimum = (9, 0) if dtype == cl.bfloat16 else (7, 5)
    if torch.cuda.get_device_capability() < minimum:
        pytest.skip(f"PTX checked; runtime requires SM{minimum[0]}{minimum[1]}+")

    cl.launch(torch.cuda.current_stream(), (1,), (1,), kernel, (inputs, output))
    expected = torch.exp2(inputs.to(torch.float64))
    torch.testing.assert_close(output.to(torch.float64), expected, rtol=rtol, atol=0)


@pytest.mark.parametrize("dtype", (cl.float16, cl.bfloat16, cl.float32, cl.float64), ids=str)
def test_exp(dtype, compile_cuda):
    @cl.kernel
    def kernel(input, output):
        i = cl.thread_index(0)
        output[i] = cl.exp(input[i])

    def reference_kernel(dtype):
        function = {cl.float16: "hexp", cl.bfloat16: "hexp",
                    cl.float32: "expf", cl.float64: "exp"}[dtype]
        return compile_cuda(unary_reference_source(dtype, f"{function}(x)"))

    values = [0.0, -0.0, 0.5, -1.0, 1.0, -4.0, 4.0, -16.0]
    if dtype == cl.float16:
        # Exact FP16 input bits triggering CUDA hexp's four post-narrowing fixes
        # in cuda_fp16.hpp. The first two subtract one output ULP; the last two add one.
        values += torch.tensor([0x1F79, 0x25CF, 0xC13B, 0xC1EF],
                               dtype=torch.uint16).view(torch.float16).tolist()
    inputs = torch.tensor(values, dtype=datatype.to_torch_dtype(dtype), device="cuda")
    output = torch.empty_like(inputs)
    stream = torch.cuda.current_stream()
    expected = run_reference(stream, reference_kernel(dtype), inputs)
    cl.launch(stream, (1,), (inputs.numel(),), kernel, (inputs, output))
    # Match CUDA C++'s recipe exactly, including half corrections and underflow.
    # This checks reference compatibility, not correct rounding of the real function.
    torch.testing.assert_close(output, expected, rtol=0, atol=0)


# For these inputs, FP32 scaling contributes <6.2e-8 relative error.
# ex2 adds <=2 ULPs from RN, plus <=0.5 ULP from RN to the real result;
# their relative contribution is <=2.5*2^-23. Together these fit 4e-7.
# Half RN narrowing has relative error u=2^-11 (f16) or u=2^-8 (bf16).
# Combining errors gives u + (1+u)*4e-7, below 5e-4 and 4e-3 respectively.
# These exp bounds are specific to the inputs below, not the full input range.
# All these results are normal, so no absolute tolerance or FTZ adjustment is needed.
@pytest.mark.parametrize("dtype,ftz,rtol", [
    (cl.float16, False, 5e-4),
    (cl.bfloat16, False, 4e-3),
    (cl.float32, False, 4e-7),
    (cl.float32, True, 4e-7),
], ids=["f16", "bf16", "f32", "f32-ftz"])
def test_exp_fast(dtype, ftz, rtol):
    from ..util import compile_kernel

    @cl.kernel
    def kernel(input, output):
        i = cl.thread_index(0)
        output[i] = cl.exp_fast(input[i], flush_to_zero=ftz)

    inputs = torch.tensor([-4.0, -1.5, -0.125, 0.0, 0.25, 0.5, 2.0, 4.0],
                          dtype=datatype.to_torch_dtype(dtype), device="cuda")
    output = torch.empty_like(inputs)
    signature = KernelSignature.from_kernel_args(kernel, (inputs, output))
    instruction = "ex2.approx.ftz.f32" if ftz else "ex2.approx.f32"
    multiply = "mul.rn.ftz.f32" if ftz else "mul.f32"
    compile_kernel(kernel, signature, assert_in_ptx=(instruction, multiply),
                   assert_not_in_ptx=None if ftz else "ex2.approx.ftz.f32")
    cl.launch(torch.cuda.current_stream(), (1,), (inputs.numel(),), kernel, (inputs, output))
    expected = torch.exp(inputs.to(torch.float64))
    torch.testing.assert_close(output.to(torch.float64), expected, rtol=rtol, atol=0)


@pytest.mark.parametrize("dtype,ftz,message", [
    (cl.float64, False,
     "exp_fast does not support float64 operands; use exp instead."),
    (cl.float16, True,
     "exp_fast with float16 operands requires flush_to_zero=False; got True."),
    (cl.bfloat16, True,
     "exp_fast with bfloat16 operands requires flush_to_zero=False; got True."),
    (cl.float32, None,
     'Invalid argument "flush_to_zero" of exp_fast(): '
     'Expected a boolean constant, but given value has type None'),
])
def test_exp_fast_reject(dtype, ftz, message):
    from ..util import compile_kernel
    from cuda.lang._exception import TypeCheckingError

    def kernel():
        x = cl.shared_array(1, dtype)
        x[0] = cl.exp_fast(x[0], flush_to_zero=ftz)

    compile_kernel(kernel, raises=pytest.raises(TypeCheckingError, match=re.escape(message)))
