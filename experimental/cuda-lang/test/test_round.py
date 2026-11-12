# SPDX-FileCopyrightText: Copyright (c) <2026> NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

import cuda.lang as cl
from cuda.lang._exception import InvalidValueError, TypeCheckingError
from cuda.lang.compilation import KernelSignature
from test.util import compile_kernel, make_symbolic_tensor

TARGET = dict(gpu_name="sm_100a", arch="compute_100a")
SIGNATURE = KernelSignature([make_symbolic_tensor((4,), cl.float32)] * 2)


@pytest.mark.parametrize(
    "dtype,suffix",
    [(cl.float16, "f16"), (cl.bfloat16, "bf16"), (cl.float32, "f32"), (cl.float64, "f64")],
)
@pytest.mark.parametrize(
    "mode", [cl.RoundingMode.RN, cl.RoundingMode.RZ, cl.RoundingMode.RM, cl.RoundingMode.RP]
)
def test_round_instruction(dtype, suffix, mode):
    def kernel(inp, out):
        result = cl.round(inp[0], rounding_mode=mode)
        cl.static_assert(cl.dtype_of(result) == dtype)
        out[0] = result

    signature = KernelSignature([make_symbolic_tensor((4,), dtype)] * 2)
    compile_kernel(
        kernel, signature, assert_in_ptx=f"cvt.{mode.name.lower()}i.{suffix}.{suffix} ",
        **TARGET,
    )


def test_round_default():
    @cl.kernel
    def kernel(inp, out):
        i = cl.thread_index(0)
        result = cl.round(inp[i])
        cl.static_assert(cl.dtype_of(result) == cl.float32)
        out[i] = result

    inp = torch.tensor([1.5, -1.5, 2.5, -2.5]).cuda(0)
    out = torch.empty_like(inp)
    cl.launch(torch.cuda.current_stream(), (1,), (4,), kernel, (inp, out))
    torch.testing.assert_close(out, torch.tensor([2.0, -2.0, 2.0, -2.0]).cuda(0))
    compile_kernel(kernel, SIGNATURE, assert_in_ptx="cvt.rni.f32.f32 ", **TARGET)


@pytest.mark.parametrize("mode", [cl.RoundingMode.RA, cl.RoundingMode.RZI])
def test_round_invalid_mode(mode):
    def kernel(inp, out):
        out[0] = cl.round(inp[0], rounding_mode=mode)

    compile_kernel(
        kernel, SIGNATURE, raises=pytest.raises(InvalidValueError, match="Unsupported.*rounding"),
        **TARGET,
    )


@pytest.mark.parametrize("dtype", [cl.int32, cl.bool_, cl.tfloat32])
def test_round_invalid_dtype(dtype):
    def kernel(inp, out):
        value = cl.bitcast(cl.uint32(0), dtype) if dtype == cl.tfloat32 else dtype(inp[0])
        cl.round(value)

    compile_kernel(
        kernel, SIGNATURE,
        raises=pytest.raises(TypeCheckingError, match="round requires"), **TARGET,
    )
