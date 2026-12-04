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

from .cuda_reference import (binary_reference_source, run_reference,
                             unary_reference_source, unary_pair_reference_source)
from ..util import compile_kernel


_DTYPES = (cl.float16, cl.bfloat16, cl.float32, cl.float64)


def _check_standard(operation, dtype, expression, compile_cuda, *, correction_bits=(),
                    includes=()):
    @cl.kernel
    def kernel(input, output):
        i = cl.thread_index(0)
        output[i] = operation(input[i])

    torch_dtype = datatype.to_torch_dtype(dtype)
    values = [0.0, -0.0, -4.0, -1.0, -0.5, 0.125, 0.5, 1.0, 4.0,
              torch.finfo(torch_dtype).tiny / 2, float("inf"), -float("inf"), float("nan")]
    if dtype == cl.float16 and correction_bits:
        special = torch.tensor(correction_bits, dtype=torch.uint16).view(torch.float16).tolist()
        values += special + [-value for value in special] + [65504.0, -65504.0]
    inputs = torch.tensor(values, dtype=torch_dtype, device="cuda")
    output = torch.empty_like(inputs)
    reference = compile_cuda(unary_reference_source(dtype, expression, includes=includes))
    stream = torch.cuda.current_stream()
    expected = run_reference(stream, reference, inputs)
    cl.launch(stream, (1,), (inputs.numel(),), kernel, (inputs, output))
    # Exact CUDA-reference compatibility, not a correct-rounding assertion.
    torch.testing.assert_close(output, expected, rtol=0, atol=0, equal_nan=True)
    zeros = expected == 0
    assert torch.equal(torch.signbit(output[zeros]), torch.signbit(expected[zeros]))


@pytest.mark.parametrize("dtype", _DTYPES, ids=str)
def test_sin(dtype, compile_cuda):
    if dtype in (cl.float16, cl.bfloat16):
        expression = "hsin(x)"
    elif dtype == cl.float32:
        expression = "sinf(x)"
    else:
        expression = "sin(x)"
    # CUDA hsin corrects these absolute FP16 input bit patterns after narrowing.
    _check_standard(cl.sin, dtype, expression, compile_cuda, correction_bits=(0x32B3, 0x5CB0))


@pytest.mark.parametrize("dtype", _DTYPES, ids=str)
def test_cos(dtype, compile_cuda):
    if dtype in (cl.float16, cl.bfloat16):
        expression = "hcos(x)"
    elif dtype == cl.float32:
        expression = "cosf(x)"
    else:
        expression = "cos(x)"
    # CUDA hcos corrects this absolute FP16 input bit pattern after narrowing.
    _check_standard(cl.cos, dtype, expression, compile_cuda, correction_bits=(0x2B7C,))


@pytest.mark.parametrize("dtype", _DTYPES, ids=str)
def test_tan(dtype, compile_cuda):
    expression = "cuda::std::tan(x)"
    _check_standard(cl.tan, dtype, expression, compile_cuda, includes=("cuda/std/cmath",))


@pytest.mark.parametrize("dtype", _DTYPES, ids=str)
def test_atan2(dtype, compile_cuda):
    @cl.kernel
    def kernel(lhs, rhs, output):
        i = cl.thread_index(0)
        result = cl.atan2(lhs[i], rhs[i])
        cl.static_assert(result.dtype == dtype)
        output[i] = result

    torch_dtype = datatype.to_torch_dtype(dtype)
    inf, nan = float("inf"), float("nan")
    pairs = [(1.5, 2.5), (1.5, -2.5), (-1.5, 2.5), (-1.5, -2.5)]
    # Cross the axes and infinite limits, preserving both signs of zero.
    boundaries = (0.0, -0.0, 1.0, -1.0, inf, -inf)
    pairs += [(x, y) for x in boundaries for y in boundaries]
    tiny = torch.finfo(torch_dtype).tiny / 2
    pairs += [(tiny, 1), (1, tiny), (nan, 1), (1, nan), (nan, nan)]
    lhs, rhs = (torch.tensor(values, dtype=torch_dtype, device="cuda")
                for values in zip(*pairs))
    output = torch.empty_like(lhs)
    expression = "cuda::std::atan2(x, y)"
    reference = compile_cuda(binary_reference_source(
        dtype, expression, includes=("cuda/std/cmath",),
    ))
    stream = torch.cuda.current_stream()
    expected = run_reference(stream, reference, lhs, rhs)
    cl.launch(stream, (1,), (lhs.numel(),), kernel, (lhs, rhs, output))
    torch.testing.assert_close(output, expected, rtol=0, atol=0, equal_nan=True)
    zeros = expected == 0
    assert torch.equal(torch.signbit(output[zeros]), torch.signbit(expected[zeros]))


@pytest.mark.parametrize("dtype", (cl.float32, cl.float64), ids=str)
def test_atan2_vector(dtype, compile_cuda):
    # An odd vector length exercises scalar libdevice call lowering,
    # including the final lane.
    @cl.kernel
    def kernel(lhs, rhs, output):
        x = lhs.pointer().load(count=3)
        y = rhs.pointer().load(count=3)
        result = cl.atan2(x, y)
        cl.static_assert(result.dtype == dtype)
        output.pointer().store(result)

    torch_dtype = datatype.to_torch_dtype(dtype)
    lhs = torch.tensor([-1.5, -0.0, 1.5], dtype=torch_dtype, device="cuda")
    rhs = torch.tensor([-2.5, 1.0, 0.0], dtype=torch_dtype, device="cuda")
    output = torch.empty_like(lhs)
    expression = "cuda::std::atan2(x, y)"
    reference = compile_cuda(binary_reference_source(
        dtype, expression, includes=("cuda/std/cmath",),
    ))
    stream = torch.cuda.current_stream()
    expected = run_reference(stream, reference, lhs, rhs)
    cl.launch(stream, (1,), (1,), kernel, (lhs, rhs, output))
    torch.testing.assert_close(output, expected, rtol=0, atol=0)
    zeros = expected == 0
    assert torch.equal(torch.signbit(output[zeros]), torch.signbit(expected[zeros]))


@pytest.mark.parametrize("dtype", _DTYPES, ids=str)
def test_sinh(dtype, compile_cuda):
    expression = "cuda::std::sinh(x)"
    _check_standard(cl.sinh, dtype, expression, compile_cuda, includes=("cuda/std/cmath",))


@pytest.mark.parametrize("dtype", _DTYPES, ids=str)
def test_cosh(dtype, compile_cuda):
    expression = "cuda::std::cosh(x)"
    _check_standard(cl.cosh, dtype, expression, compile_cuda, includes=("cuda/std/cmath",))


@pytest.mark.parametrize("dtype", _DTYPES, ids=str)
def test_tanh(dtype, compile_cuda):
    if dtype in (cl.float16, cl.bfloat16):
        expression = "htanh(x)"
    elif dtype == cl.float32:
        expression = "tanhf(x)"
    else:
        expression = "tanh(x)"
    _check_standard(cl.tanh, dtype, expression, compile_cuda)


def _check_fast(operation, reference, dtype, ftz, rtol, atol, expected_ptx, *, arch=None,
                values=(-4.0, -1.5, -0.125, -0.0, 0.0, 0.25, 0.5, 2.0, 4.0)):
    @cl.kernel
    def kernel(input, output):
        i = cl.thread_index(0)
        if ftz is None:
            output[i] = operation(input[i])
        else:
            output[i] = operation(input[i], flush_to_zero=ftz)

    inputs = torch.tensor([*values, float("inf"), -float("inf"), float("nan")],
                          dtype=datatype.to_torch_dtype(dtype), device="cuda")
    output = torch.empty_like(inputs)
    signature = KernelSignature.from_kernel_args(kernel, (inputs, output))
    target = {} if arch is None else {"arch": f"compute_{arch}", "gpu_name": f"sm_{arch}"}
    compile_kernel(kernel, signature, assert_in_ptx=expected_ptx, **target)
    capability = torch.cuda.get_device_capability()
    if arch is not None and capability[0] * 10 + capability[1] < arch:
        pytest.skip(f"PTX checked; runtime requires SM{arch}+")
    cl.launch(torch.cuda.current_stream(), (1,), (inputs.numel(),), kernel, (inputs, output))
    expected = reference(inputs.to(torch.float64))
    torch.testing.assert_close(output.to(torch.float64), expected,
                               rtol=rtol, atol=atol, equal_nan=True)
    zeros = expected == 0
    assert torch.equal(torch.signbit(output[zeros]), torch.signbit(expected[zeros]))


# Inputs lie in [-2*pi, 2*pi]: sin/cos absolute PTX bounds are 2^-20.5 / 2^-20.4.
# Half RN narrowing adds u*|reference| + u*PTX_error; FP16 also permits 2^-25
# absolute error when narrowing subnormal results. FTZ does not affect these inputs.
@pytest.mark.parametrize("dtype,ftz,rtol,atol", [
    (cl.float16, False, 2.0 ** -11, (1 + 2.0 ** -11) * 2.0 ** -20.5 + 2.0 ** -25),
    (cl.bfloat16, False, 2.0 ** -8, (1 + 2.0 ** -8) * 2.0 ** -20.5),
    (cl.float32, False, 0, 2.0 ** -20.5),
    (cl.float32, True, 0, 2.0 ** -20.5),
])
def test_sin_fast(dtype, ftz, rtol, atol):
    expected_ptx = "sin.approx.ftz.f32" if ftz else "sin.approx.f32"
    _check_fast(cl.sin_fast, torch.sin, dtype, ftz, rtol, atol, expected_ptx)


@pytest.mark.parametrize("dtype,ftz,rtol,atol", [
    (cl.float16, False, 2.0 ** -11, (1 + 2.0 ** -11) * 2.0 ** -20.4 + 2.0 ** -25),
    (cl.bfloat16, False, 2.0 ** -8, (1 + 2.0 ** -8) * 2.0 ** -20.4),
    (cl.float32, False, 0, 2.0 ** -20.4),
    (cl.float32, True, 0, 2.0 ** -20.4),
])
def test_cos_fast(dtype, ftz, rtol, atol):
    expected_ptx = "cos.approx.ftz.f32" if ftz else "cos.approx.f32"
    _check_fast(cl.cos_fast, torch.cos, dtype, ftz, rtol, atol, expected_ptx)


# On [-0.5, 0.5], |cos(x)|>=cos(0.5). Propagating the sin/cos absolute
# bounds through their ratio and allowing div.approx's 2 ULPs fits 1.5e-6.
# Half relative budgets additionally cover RN narrowing. This is not a bound near poles.
@pytest.mark.parametrize("dtype,rtol", [
    (cl.float16, 5e-4), (cl.bfloat16, 4e-3), (cl.float32, 0),
])
def test_tan_fast(dtype, rtol):
    expected_ptx = ("sin.approx.f32", "cos.approx.f32", "div.approx.f32")
    _check_fast(cl.tan_fast, torch.tan, dtype, None, rtol, 1.5e-6, expected_ptx,
                values=(-0.5, -0.25, -0.0, 0.0, 0.125, 0.25, 0.5))


# Native tanh PTX bounds: absolute error <=2^-10.987 (f16), <=2^-8 (bf16),
# relative error <=2^-11 (f32). These paths do not widen or narrow.
@pytest.mark.parametrize("dtype,arch,rtol,atol,expected_ptx", [
    (cl.float16, 75, 0, 2.0 ** -10.987, "tanh.approx.f16"),
    (cl.bfloat16, 90, 0, 2.0 ** -8, "tanh.approx.bf16"),
    (cl.float32, 75, 2.0 ** -11, 0, "tanh.approx.f32"),
])
def test_tanh_fast(dtype, arch, rtol, atol, expected_ptx):
    _check_fast(cl.tanh_fast, torch.tanh, dtype, None, rtol, atol, expected_ptx, arch=arch)


@pytest.mark.parametrize("dtype,arch,atol,expected_ptx", [
    (cl.float16, 75, 2.0 ** -10.987, "tanh.approx.f16x2"),
    (cl.bfloat16, 90, 2.0 ** -8, "tanh.approx.bf16x2"),
])
@pytest.mark.parametrize("length", (2, 3, 4))
def test_tanh_fast_packed(dtype, arch, atol, expected_ptx, length):
    @cl.kernel
    def kernel(input, output):
        output.pointer().store(cl.tanh_fast(input.pointer().load(count=length)))

    inputs = torch.tensor([-0.5, 0.25, -0.0, 2.0][:length],
                          dtype=datatype.to_torch_dtype(dtype), device="cuda")
    output = torch.empty_like(inputs)
    signature = KernelSignature.from_kernel_args(kernel, (inputs, output))
    scalar_ptx = expected_ptx[:-2] + " "
    compile_kernel(kernel, signature, arch=f"compute_{arch}", gpu_name=f"sm_{arch}",
                   assert_in_ptx=(expected_ptx, scalar_ptx) if length % 2 else expected_ptx,
                   assert_not_in_ptx=None if length % 2 else scalar_ptx)
    major, minor = torch.cuda.get_device_capability()
    if major * 10 + minor < arch:
        pytest.skip(f"PTX checked; runtime requires SM{arch}+")
    cl.launch(torch.cuda.current_stream(), (1,), (1,), kernel, (inputs, output))
    expected = torch.tanh(inputs.to(torch.float64))
    torch.testing.assert_close(output.to(torch.float64), expected, rtol=0, atol=atol)
    zeros = expected == 0
    assert torch.equal(torch.signbit(output[zeros]), torch.signbit(expected[zeros]))


@pytest.mark.parametrize("operation,reference", [
    (cl.sin_fast, torch.sin), (cl.cos_fast, torch.cos),
])
def test_trig_fast_ftz(operation, reference):
    @cl.kernel
    def kernel(input, output):
        i = cl.thread_index(0)
        output[i] = operation(input[i], flush_to_zero=True)

    tiny = torch.finfo(torch.float32).tiny
    inputs = torch.tensor([tiny / 2, -tiny / 2], dtype=torch.float32, device="cuda")
    output = torch.empty_like(inputs)
    cl.launch(torch.cuda.current_stream(), (1,), (2,), kernel, (inputs, output))
    expected = reference(torch.copysign(torch.zeros_like(inputs), inputs))
    torch.testing.assert_close(output, expected, rtol=0, atol=0)
    zeros = expected == 0
    assert torch.equal(torch.signbit(output[zeros]), torch.signbit(expected[zeros]))


def test_sin_reject():
    def kernel():
        cl.sin(cl.int32(5))

    compile_kernel(kernel, raises=pytest.raises(
        TypeCheckingError,
        match="Expected scalar or vector to satisfy constraint is_unrestricted_float but got int32",
    ))


@pytest.mark.parametrize("operation", [cl.sin_fast, cl.cos_fast])
@pytest.mark.parametrize("dtype,ftz,message", [
    (cl.float64, False, "{name} does not support float64 operands; use {standard} instead."),
    (cl.float16, True, "{name} with float16 operands requires flush_to_zero=False; got True."),
    (cl.bfloat16, True, "{name} with bfloat16 operands requires flush_to_zero=False; got True."),
    (cl.float32, None, 'Invalid argument "flush_to_zero" of {name}(): '
     'Expected a boolean constant, but given value has type None'),
])
def test_trig_fast_reject(operation, dtype, ftz, message):
    def kernel():
        data = cl.shared_array(1, dtype)
        data[0] = operation(data[0], flush_to_zero=ftz)

    message = message.format(name=operation.__name__, standard=operation.__name__[:-5])
    compile_kernel(kernel, raises=pytest.raises(TypeCheckingError, match=re.escape(message)))


@pytest.mark.parametrize("dtype,arch,message", [
    (cl.float64, 80, "tanh_fast does not support float64 operands; use tanh instead."),
    (cl.float16, 70, "tanh_fast with float16 operands requires SM75 or newer; got SM70."),
    (cl.float32, 70, "tanh_fast with float32 operands requires SM75 or newer; got SM70."),
    (cl.bfloat16, 80, "tanh_fast with bfloat16 operands requires SM90 or newer; got SM80."),
])
def test_tanh_fast_reject(dtype, arch, message):
    def kernel():
        data = cl.shared_array(1, dtype)
        data[0] = cl.tanh_fast(data[0])

    compile_kernel(kernel, arch=f"compute_{arch}", gpu_name=f"sm_{arch}",
                   raises=pytest.raises(TypeCheckingError, match=re.escape(message)))


def test_tan_fast_reject():
    def kernel():
        data = cl.shared_array(1, cl.float64)
        data[0] = cl.tan_fast(data[0])

    compile_kernel(kernel, raises=pytest.raises(
        TypeCheckingError,
        match="tan_fast does not support float64 operands; use tan instead.",
    ))


@pytest.mark.parametrize("dtype", _DTYPES, ids=str)
def test_sincos(dtype, compile_cuda):
    @cl.kernel
    def kernel(input, sine, cosine):
        i = cl.thread_index(0)
        s, c = cl.sincos(input[i])
        sine[i], cosine[i] = s, c

    if dtype in (cl.float16, cl.bfloat16):
        statements = "first = hsin(x); second = hcos(x);"
    else:
        function = "sincosf" if dtype == cl.float32 else "sincos"
        statements = f"{function}(x, &first, &second);"
    torch_dtype = datatype.to_torch_dtype(dtype)
    values = [-0.0, 0.0, -4, -0.5, 0.125, 1, 4, torch.finfo(torch_dtype).tiny / 2,
              float("inf"), -float("inf"), float("nan")]
    if dtype == cl.float16:
        # The hsin/hcos correction inputs must also be preserved by the paired API.
        special = torch.tensor([0x32B3, 0x5CB0, 0x2B7C], dtype=torch.uint16).view(torch.float16)
        values += special.tolist() + (-special).tolist() + [65504, -65504]
    inputs = torch.tensor(values, dtype=torch_dtype, device="cuda")
    sine, cosine = torch.empty_like(inputs), torch.empty_like(inputs)
    reference = compile_cuda(unary_pair_reference_source(dtype, statements))
    stream = torch.cuda.current_stream()
    expected = run_reference(stream, reference, inputs, num_outputs=2)
    cl.launch(stream, (1,), (inputs.numel(),), kernel, (inputs, sine, cosine))
    for result, target in zip((sine, cosine), expected):
        torch.testing.assert_close(result, target, rtol=0, atol=0, equal_nan=True)
        zeros = target == 0
        assert torch.equal(torch.signbit(result[zeros]), torch.signbit(target[zeros]))


# Same PTX error budgets as standalone sin_fast/cos_fast on [-2*pi, 2*pi].
# Half results also include RN narrowing; FP16 subnormal rounding adds 2^-25.
@pytest.mark.parametrize("dtype,rtol", [
    (cl.float16, 2.0 ** -11), (cl.bfloat16, 2.0 ** -8), (cl.float32, 0),
])
def test_sincos_fast(dtype, rtol):
    @cl.kernel
    def kernel(input, sine, cosine):
        i = cl.thread_index(0)
        s, c = cl.sincos_fast(input[i])
        sine[i], cosine[i] = s, c

    torch_dtype = datatype.to_torch_dtype(dtype)
    inputs = torch.tensor([-4, -0.5, -0.0, 0.0, 0.125, 1, 4], dtype=torch_dtype, device="cuda")
    if dtype == cl.float32:
        inputs = torch.cat((inputs, inputs.new_tensor([2.0 ** -127, -2.0 ** -127])))
    sine, cosine = torch.empty_like(inputs), torch.empty_like(inputs)
    expected_ptx = ("sin.approx.f32", "cos.approx.f32")
    signature = KernelSignature.from_kernel_args(kernel, (inputs, sine, cosine))
    compile_kernel(kernel, signature, assert_in_ptx=expected_ptx)
    cl.launch(torch.cuda.current_stream(), (1,), (inputs.numel(),), kernel, (inputs, sine, cosine))
    x = inputs.to(torch.float64)
    narrowing_error = 2.0 ** -25 if dtype == cl.float16 else 0
    for result, target, error in ((sine, torch.sin(x), 2.0 ** -20.5),
                                  (cosine, torch.cos(x), 2.0 ** -20.4)):
        atol = (1 + rtol) * error + narrowing_error
        torch.testing.assert_close(result.to(torch.float64), target, rtol=rtol, atol=atol)
        zeros = target == 0
        assert torch.equal(torch.signbit(result[zeros]), torch.signbit(target[zeros]))


def test_sincos_fast_reject():
    def kernel():
        data = cl.shared_array(1, cl.float64)
        sine, cosine = cl.sincos_fast(data[0])
        data[0] = sine + cosine

    compile_kernel(kernel, raises=pytest.raises(
        TypeCheckingError,
        match="sincos_fast does not support float64 operands; use sincos instead",
    ))
