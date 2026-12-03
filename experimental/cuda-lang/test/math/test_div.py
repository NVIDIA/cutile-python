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
from ..util import compile_kernel


_DTYPES = (cl.float16, cl.bfloat16, cl.float32, cl.float64)
_MODES = (cl.RoundingMode.RN, cl.RoundingMode.RZ, cl.RoundingMode.RM, cl.RoundingMode.RP, None)


@pytest.mark.parametrize("dtype", _DTYPES, ids=str)
@pytest.mark.parametrize("mode", _MODES, ids=lambda m: "operator" if m is None else str(m))
def test_truediv(dtype, mode, compile_cuda):
    @cl.kernel
    def kernel(lhs, rhs, output):
        i = cl.thread_index(0)
        if mode is None:
            output[i] = lhs[i] / rhs[i]
        else:
            output[i] = cl.truediv(lhs[i], rhs[i], rounding_mode=mode)

    rounding_mode = cl.RoundingMode.RN if mode is None else mode
    direction = {
        cl.RoundingMode.RN: "rn", cl.RoundingMode.RZ: "rz",
        cl.RoundingMode.RM: "rd", cl.RoundingMode.RP: "ru",
    }[rounding_mode]
    if dtype in (cl.float16, cl.bfloat16) and rounding_mode == cl.RoundingMode.RN:
        expression = "__hdiv(x, y)"
    elif dtype == cl.float16:
        expression = (f"__float2half_{direction}("
                      f"__fdiv_{direction}(__half2float(x), __half2float(y)))")
    elif dtype == cl.bfloat16:
        expression = (f"__float2bfloat16_{direction}("
                      f"__fdiv_{direction}(__bfloat162float(x), __bfloat162float(y)))")
    elif dtype == cl.float32:
        expression = f"__fdiv_{direction}(x, y)"
    else:
        expression = f"__ddiv_{direction}(x, y)"
    torch_dtype = datatype.to_torch_dtype(dtype)
    limits = torch.finfo(torch_dtype)
    pairs = [(1.0, 3.0), (-1.0, 3.0), (1.0, -3.0), (0.0, 2.0), (-0.0, 2.0),
             (0.0, 0.0), (1.0, 0.0), (-1.0, 0.0), (float("inf"), 2.0),
             (2.0, float("inf")), (float("inf"), float("inf")), (float("nan"), 1.0),
             (limits.tiny, 2.0), (limits.tiny / 2, 1.0), (limits.max, 2.0), (1.0, limits.max)]
    if dtype == cl.float16:
        # 0x0183 / 6 is a small subnormal halfway case in CUDA __hdiv's
        # refinement region (nonzero result bits below 0x008f).
        small = torch.tensor([0x0183], dtype=torch.uint16).view(torch.float16).item()
        pairs += [(small, 6.0), (-small, 6.0)]
    elif dtype == cl.bfloat16:
        # CUDA scales denominators >=2^126 to avoid div.approx's range limit,
        # then rescales without FTZ so 1/2^127 remains a BF16 subnormal.
        pairs += [(1.0, 2.0 ** 126), (1.0, 2.0 ** 127), (-1.0, 2.0 ** 127)]
    lhs = torch.tensor([a for a, _ in pairs], dtype=torch_dtype, device="cuda")
    rhs = torch.tensor([b for _, b in pairs], dtype=torch_dtype, device="cuda")
    output = torch.empty_like(lhs)
    reference = compile_cuda(binary_reference_source(dtype, expression))
    stream = torch.cuda.current_stream()
    expected = run_reference(stream, reference, lhs, rhs)
    cl.launch(stream, (1,), (lhs.numel(),), kernel, (lhs, rhs, output))
    # Exact CUDA-reference compatibility, including half RN refinement/scaling.
    torch.testing.assert_close(output, expected, rtol=0, atol=0, equal_nan=True)
    zeros = expected == 0
    assert torch.equal(torch.signbit(output[zeros]), torch.signbit(expected[zeros]))


# Both instructions permit 2 ULPs in the denominator range used here. Include
# 0.5 ULP of reference rounding for FP64 comparison: relative error <=2.5*2^-23.
# Half RN narrowing adds u+(1+u)*error, fitting 5e-4 (f16) / 4e-3 (bf16).
# Finite nonzero results here are normal, so no absolute tolerance is needed.
@pytest.mark.parametrize("approx_range,instruction", [
    ("full", "div.full"), ("partial", "div.approx"),
])
@pytest.mark.parametrize("dtype,ftz,rtol", [
    (cl.float16, False, 5e-4), (cl.bfloat16, False, 4e-3),
    (cl.float32, False, 2.5 * 2.0 ** -23), (cl.float32, True, 2.5 * 2.0 ** -23),
])
def test_truediv_fast(dtype, ftz, rtol, approx_range, instruction):
    @cl.kernel
    def kernel(lhs, rhs, output):
        i = cl.thread_index(0)
        output[i] = cl.truediv_fast(lhs[i], rhs[i], approx_range=approx_range, flush_to_zero=ftz)

    torch_dtype = datatype.to_torch_dtype(dtype)
    lhs = torch.tensor([1.0, -1.0, 7.0, 0.0, -0.0, float("inf"), 0.0, float("nan")],
                       dtype=torch_dtype, device="cuda")
    rhs = torch.tensor([3.0, 3.0, 9.0, 2.0, 2.0, 2.0, 0.0, 1.0],
                       dtype=torch_dtype, device="cuda")
    output = torch.empty_like(lhs)
    expected_ptx = instruction + (".ftz" if ftz else "") + ".f32"
    signature = KernelSignature.from_kernel_args(kernel, (lhs, rhs, output))
    compile_kernel(kernel, signature, assert_in_ptx=expected_ptx)
    cl.launch(torch.cuda.current_stream(), (1,), (lhs.numel(),), kernel, (lhs, rhs, output))
    expected = lhs.to(torch.float64) / rhs.to(torch.float64)
    torch.testing.assert_close(output.to(torch.float64), expected,
                               rtol=rtol, atol=0, equal_nan=True)
    zeros = expected == 0
    assert torch.equal(torch.signbit(output[zeros]), torch.signbit(expected[zeros]))


@pytest.mark.parametrize("dtype", [cl.bfloat16, cl.float32], ids=str)
@pytest.mark.parametrize("approx_range", ["full", "partial"])
def test_truediv_fast_large_denominator(dtype, approx_range):
    @cl.kernel
    def kernel(lhs, rhs, output):
        i = cl.thread_index(0)
        output[i] = cl.truediv_fast(lhs[i], rhs[i], approx_range=approx_range)

    torch_dtype = datatype.to_torch_dtype(dtype)
    lhs = torch.tensor([1.0, float("inf")], dtype=torch_dtype, device="cuda")
    rhs = torch.full_like(lhs, 2.0 ** 127)
    output = torch.empty_like(lhs)
    cl.launch(torch.cuda.current_stream(), (1,), (2,), kernel, (lhs, rhs, output))
    # div.approx's specified behavior outside |denominator|<=2^126 differs
    # from full-range division; do not apply CUDA __hdiv's BF16 scaling fix.
    values = [0.0, float("nan")] if approx_range == "partial" else [2.0 ** -127, float("inf")]
    expected = torch.tensor(values, dtype=torch_dtype, device="cuda")
    torch.testing.assert_close(output, expected, rtol=0, atol=0, equal_nan=True)


@pytest.mark.parametrize("approx_range", [None, "full", "partial"])
def test_truediv_ftz(approx_range):
    @cl.kernel
    def kernel(lhs, rhs, output):
        i = cl.thread_index(0)
        if approx_range is None:
            output[i] = cl.truediv(lhs[i], rhs[i], flush_to_zero=True)
        else:
            output[i] = cl.truediv_fast(lhs[i], rhs[i], approx_range=approx_range,
                                        flush_to_zero=True)

    tiny = torch.finfo(torch.float32).tiny
    lhs = torch.tensor([tiny / 2, -tiny / 2, 1.0, -1.0, tiny, -tiny], device="cuda")
    rhs = torch.tensor([1.0, 1.0, tiny / 2, tiny / 2, 2.0, 2.0], device="cuda")
    output = torch.empty_like(lhs)
    cl.launch(torch.cuda.current_stream(), (1,), (lhs.numel(),), kernel, (lhs, rhs, output))
    # Exact FTZ corner values, independent of the instruction's approximation bound.
    expected = torch.tensor([0.0, -0.0, float("inf"), -float("inf"), 0.0, -0.0], device="cuda")
    torch.testing.assert_close(output, expected, rtol=0, atol=0)
    zeros = expected == 0
    assert torch.equal(torch.signbit(output[zeros]), torch.signbit(expected[zeros]))


@pytest.mark.parametrize("dtype", [cl.bool_, cl.int32, cl.int64], ids=str)
def test_truediv_integer_promotion_and_broadcast(dtype):
    @cl.kernel
    def kernel(lhs, rhs, output, operator_output):
        x = lhs.pointer().load(count=3)
        y = rhs[0]
        output.pointer().store(cl.truediv(x, y))
        operator_output.pointer().store(x / y)

    torch_dtype = datatype.to_torch_dtype(dtype)
    lhs = torch.tensor([1, 0, 3], dtype=torch_dtype, device="cuda")
    rhs = torch.tensor([1 if dtype == cl.bool_ else 2], dtype=torch_dtype, device="cuda")
    output = torch.empty(3, dtype=torch.float32, device="cuda")
    operator_output = torch.empty_like(output)
    cl.launch(torch.cuda.current_stream(), (1,), (1,), kernel, (lhs, rhs, output, operator_output))
    expected = lhs.to(torch.float32) / rhs.to(torch.float32)
    torch.testing.assert_close(output, expected, rtol=0, atol=0)
    torch.testing.assert_close(operator_output, expected, rtol=0, atol=0)


@pytest.mark.parametrize("dtype,fast,message", [
    *[(dtype, False, "truediv flush_to_zero=True is supported only for float32 operands")
      for dtype in (cl.float16, cl.bfloat16, cl.float64)],
    *[(dtype, True, "truediv_fast flush_to_zero=True is supported only for float32 operands")
      for dtype in (cl.float16, cl.bfloat16)],
    (cl.float64, True, "truediv_fast does not support float64 operands; use truediv instead."),
    (cl.int32, True, "truediv_fast requires float16, bfloat16, or float32 operands"),
])
def test_truediv_reject(dtype, fast, message):
    def kernel():
        data = cl.shared_array(1, dtype)
        if fast:
            data[0] = cl.truediv_fast(data[0], data[0], approx_range="full", flush_to_zero=True)
        else:
            data[0] = cl.truediv(data[0], data[0], flush_to_zero=True)

    compile_kernel(kernel, raises=pytest.raises(TypeCheckingError, match=re.escape(message)))


def test_truediv_fast_reject_range():
    def kernel():
        data = cl.shared_array(1, cl.float32)
        data[0] = cl.truediv_fast(data[0], data[0], approx_range="invalid")

    compile_kernel(kernel, raises=pytest.raises(
        TypeCheckingError, match="truediv_fast approx_range must be 'full' or 'partial'",
    ))
