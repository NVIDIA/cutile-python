# SPDX-FileCopyrightText: Copyright (c) <2026> NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

import cuda.lang as cl
import cuda.tile as ct
from cuda.lang._exception import TypeCheckingError

from .util import compile_kernel


def test_rounding_mode():
    assert cl.RoundingMode is not ct.RoundingMode
    assert set(cl.RoundingMode.__members__) == {"RN", "RZ", "RM", "RP", "RA"}


def _check_rounding_mode_reject(operation, arity, mode):
    def kernel():
        data = cl.shared_array(1, cl.float32)
        x = data[0]
        if arity == 1:
            data[0] = operation(x, rounding_mode=mode)
        elif arity == 2:
            data[0] = operation(x, x, rounding_mode=mode)
        else:
            data[0] = operation(x, x, x, rounding_mode=mode)

    compile_kernel(kernel, raises=pytest.raises(
        TypeCheckingError, match=r"Expected cuda\.lang\.RoundingMode constant",
    ))


@pytest.mark.parametrize("operation,arity", [
    (cl.add, 2), (cl.sub, 2), (cl.mul, 2), (cl.fma, 3),
    (cl.truediv, 2), (cl.sqrt, 1), (cl.reciprocal, 1),
])
def test_rounding_mode_rejects_tile_enum(operation, arity):
    _check_rounding_mode_reject(operation, arity, ct.RoundingMode.RN)


@pytest.mark.parametrize("mode", ["FULL", "APPROX", "RZI", None, 1])
def test_rounding_mode_rejects_invalid_value(mode):
    _check_rounding_mode_reject(cl.add, 2, mode)


@pytest.mark.parametrize("mode,expected", [
    ("RN", [1, -1]),
    ("RZ", [1, -1]),
    ("RM", [1, -1 - 2**-23]),
    ("RP", [1 + 2**-23, -1]),
])
def test_rounding_mode_accepts_name(mode, expected):
    @cl.kernel
    def kernel(lhs, rhs, output):
        i = cl.thread_index(0)
        output[i] = cl.add(lhs[i], rhs[i], rounding_mode=mode)

    # Half an FP32 ULP at +/-1 distinguishes nearest, truncation, and directed modes.
    lhs = torch.tensor([1, -1], dtype=torch.float32, device="cuda")
    rhs = torch.tensor([2**-24, -2**-24], dtype=torch.float32, device="cuda")
    output = torch.empty_like(lhs)
    cl.launch(torch.cuda.current_stream(), (1,), (2,), kernel, (lhs, rhs, output))
    assert output.cpu().tolist() == expected
