# SPDX-FileCopyrightText: Copyright (c) <2026> NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

import cuda.lang as cl
from cuda.lang._exception import TypeCheckingError

from ..util import compile_kernel


@pytest.mark.parametrize("mode", ["scalar_condition", "scalar_values", "vectors"])
def test_where_broadcast(mode):
    @cl.kernel
    def kernel(inp, out):
        values = inp.pointer().load(count=4)
        if mode == "scalar_condition":
            result = cl.where(inp[0] > 0, values, -values)
        elif mode == "scalar_values":
            result = cl.where(values > 0, cl.float32(3), cl.float32(-2))
        else:
            result = cl.where(values > 0, values, -values)
        cl.static_assert(result.dtype == cl.float32)
        out.pointer().store(result)

    inp = torch.tensor([-2., -1., 0., 3.], device="cuda")
    out = torch.empty_like(inp)
    cl.launch(torch.cuda.current_stream(), (1,), (1,), kernel, (inp, out))
    if mode == "scalar_condition":
        expected = -inp
    elif mode == "scalar_values":
        expected = torch.where(inp > 0, 3., -2.)
    else:
        expected = torch.where(inp > 0, inp, -inp)
    torch.testing.assert_close(out, expected, rtol=0, atol=0)
    zeros = expected == 0
    assert torch.equal(torch.signbit(out[zeros]), torch.signbit(expected[zeros]))


@pytest.mark.parametrize("invalid,message", [
    ("condition_dtype", r"Invalid argument #1 of where\(\): .* but got Vector\[float32, 4\]"),
    ("vector_length", "where vector inputs must have equal lengths"),
])
def test_where_reject(invalid, message):
    def kernel():
        data = cl.shared_array(4, cl.float32)
        values = data.pointer().load(count=4)
        if invalid == "condition_dtype":
            cl.where(values, values, -values)
        else:
            cl.where(values > 0, values[:2], values)

    compile_kernel(kernel, raises=pytest.raises(TypeCheckingError, match=message))
