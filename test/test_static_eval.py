# SPDX-FileCopyrightText: Copyright (c) <2026> NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0
import operator
import re

import torch
import pytest

import cuda.tile
import cuda.tile as ct
from cuda.tile import TileStaticEvalError


def test_tuple_sum():
    @ct.kernel
    def kernel(y):
        tup = (1, 2, 3)
        s1 = ct.static_eval(sum(tup))
        s2 = cuda.tile.static_eval(sum(tup))
        ct.scatter(y, 0, s1)
        ct.scatter(y, 1, s2)

    y = torch.zeros((2,), dtype=torch.int32, device="cuda:0")
    ct.launch(torch.cuda.current_stream(), (1,), kernel, (y,))
    assert y.tolist() == [6, 6]


def test_list_comprehension():
    @ct.kernel
    def kernel(y):
        tup = (1, 2, 3)
        s1 = ct.static_eval(sum([i*i for i in tup]))
        s2 = cuda.tile.static_eval(sum([i*i for i in tup]))
        ct.scatter(y, 0, s1)
        ct.scatter(y, 1, s2)

    y = torch.zeros((2,), dtype=torch.int32, device="cuda:0")
    ct.launch(torch.cuda.current_stream(), (1,), kernel, (y,))
    assert y.tolist() == [1*1 + 2*2 + 3*3, 1*1 + 2*2 + 3*3]


def test_mixed_tuple():
    @ct.kernel
    def kernel(y):
        t = ct.gather(y, ())
        tup = (1, t, 3)
        s = ct.static_eval(tup[1])
        ct.scatter(y, (), s + 5)

    y = torch.ones((), dtype=torch.int32, device="cuda:0")
    ct.launch(torch.cuda.current_stream(), (1,), kernel, (y,))
    assert y.item() == 6


def test_return_dynamic_tile():
    @ct.kernel
    def kernel(x, n: ct.Constant):
        a = ct.gather(x, 0) + 10
        b = ct.gather(x, 1) + 20
        t = ct.static_eval(a if n == 0 else b)
        ct.scatter(x, (2,), t + 100)

    x = torch.zeros((3,), dtype=torch.int32, device="cuda:0")
    ct.launch(torch.cuda.current_stream(), (1,), kernel, (x, 0))
    assert x[2] == 110

    ct.launch(torch.cuda.current_stream(), (1,), kernel, (x, 1))
    assert x[2] == 120


def test_symbolic_tile():
    type_string = []

    @ct.kernel
    def kernel(x):
        tile = ct.load(x, (0, 0), (4, 8))
        shape = ct.static_eval(tile.shape)
        dtype = ct.static_eval(tile.dtype)
        ct.static_eval(type_string.append(repr(tile)))
        ct.scatter(x, (0, 0), shape[0])
        ct.scatter(x, (0, 1), shape[1].astype(dtype))

    x = torch.zeros((10, 10), dtype=torch.int32, device="cuda:0")
    ct.launch(torch.cuda.current_stream(), (1,), kernel, (x,))
    assert x[0, 0] == 4
    assert x[0, 1] == 8

    assert type_string == ["<tile[int32, (4, 8)]>"]


def test_symbolic_array():
    type_string = []

    @ct.kernel
    def kernel(x):
        shape = ct.static_eval(x.shape)
        dtype = ct.static_eval(x.dtype)
        ct.static_eval(type_string.append(repr(x)))
        ct.scatter(x, (0, 0), shape[0])
        ct.scatter(x, (0, 1), shape[1].astype(dtype))

    x = torch.zeros((10, 20), dtype=torch.int32, device="cuda:0")
    ct.launch(torch.cuda.current_stream(), (1,), kernel, (x,))
    assert x[0, 0] == 10
    assert x[0, 1] == 20

    assert type_string == ["<array[int32, (?, ?)]>"]


def global_func(x):
    return x + 1


def test_global_func():
    @ct.kernel
    def kernel(x):
        t = ct.load(x, (0, 0), (4, 8))
        f = global_func
        v = ct.static_eval(f(t.shape[0]))
        ct.scatter(x, (0, 0), v)

    x = torch.zeros((10, 20), dtype=torch.int32, device="cuda:0")
    ct.launch(torch.cuda.current_stream(), (1,), kernel, (x,))
    assert x[0, 0] == 5


def test_closure():
    @ct.kernel
    def kernel():
        def f(n):
            return n + 1
        ct.static_eval(f(3))

    with pytest.raises(TileStaticEvalError,
                       match=re.escape("cannot be called inside static_eval()")):
        ct.launch(torch.cuda.current_stream(), (1,), kernel, ())


def test_static_eval_inside_closure():
    @ct.kernel
    def kernel(x):
        def f(n):
            return ct.static_eval(x.ndim + n)

        v = f(20)
        ct.scatter(x, 0, v)

    x = torch.zeros((1,), dtype=torch.int32, device="cuda:0")
    ct.launch(torch.cuda.current_stream(), (1,), kernel, (x,))
    assert x.item() == 21


def test_static_eval_error_when_called_indirectly():
    @ct.kernel
    def kernel_indirect(y):
        f = ct.static_eval
        v = f(1 * 2)
        ct.scatter(y, (), v)

    y = torch.zeros((), dtype=torch.int32, device="cuda:0")
    with pytest.raises(ct.TileSyntaxError, match=re.escape("static_eval() must be used directly")):
        ct.launch(torch.cuda.current_stream(), (1,), kernel_indirect, (y,))


def test_static_eval_error_when_calling_tile_func():
    @ct.kernel
    def kernel(y):
        t = ct.ones((4,), dtype=ct.int32)
        ct.static_eval(ct.scatter(y, (), t))

    y = torch.zeros((), dtype=torch.int32, device="cuda:0")
    with pytest.raises(ct.TileStaticEvalError,
                       match=re.escape("scatter() cannot be called inside static_eval()")):
        ct.launch(torch.cuda.current_stream(), (1,), kernel, (y,))


@pytest.mark.parametrize("func", [
    operator.add,
    operator.sub,
    operator.mul,
    operator.truediv,
    operator.floordiv,
    operator.mod,
    operator.gt,
    operator.ge,
    operator.lt,
    operator.le,
    operator.eq,
    operator.ne,
    ct.minimum,
    ct.maximum,
    operator.lshift,
    operator.rshift,
    operator.and_,
    operator.or_,
    operator.xor,
])
def test_static_eval_allow_pure_expressions_binary_op(func):
    A, B = 15, 4

    @ct.kernel
    def kernel(y):
        lhs = ct.bid(0) + 15
        rhs = ct.bid(1) + 4
        res = ct.static_eval(func(lhs, rhs))
        ct.scatter(y, (), res)

    if func is ct.minimum:
        expected = min(A, B)
    elif func is ct.maximum:
        expected = max(A, B)
    else:
        expected = func(A, B)

    y = torch.zeros((), dtype=torch.float64, device="cuda:0")
    ct.launch(torch.cuda.current_stream(), (1,), kernel, (y,))
    assert y.item() == expected


def test_nested_static_eval():
    @ct.kernel
    def kernel(x):
        v = ct.static_eval(ct.static_eval(20))
        ct.scatter(y, (), v)

    y = torch.zeros((), dtype=torch.int32, device="cuda:0")
    with pytest.raises(ct.TileStaticEvalError,
                       match=re.escape("static_eval() cannot be used inside static_eval().")):
        ct.launch(torch.cuda.current_stream(), (1,), kernel, (y,))


def test_exception_raised_inside_static_eval():
    @ct.kernel
    def kernel(n: ct.Constant):
        ct.static_eval(1 // n)

    with pytest.raises(ct.StaticException,
                       match=re.escape("Exception was raised inside static_eval()"
                                       " (ZeroDivisionError:")):
        ct.launch(torch.cuda.current_stream(), (1,), kernel, (0,))


def test_prohibit_walrus():
    @ct.kernel
    def kernel(x):
        ct.static_eval((y := x))  # noqa: F841

    x = torch.zeros((), dtype=torch.int32, device="cuda:0")
    with pytest.raises(ct.TileSyntaxError,
                       match=re.escape("static_eval() expression attempted"
                                       " to modify a local variable 'y'")):
        ct.launch(torch.cuda.current_stream(), (1,), kernel, (x,))


def test_prohibit_walrus_in_comprehension():
    @ct.kernel
    def kernel(x):
        ct.static_eval([(y := v) for v in range(3)])  # noqa: F841

    x = torch.zeros((), dtype=torch.int32, device="cuda:0")
    with pytest.raises(ct.TileSyntaxError,
                       match=re.escape("static_eval() expression attempted"
                                       " to modify a local variable 'y'")):
        ct.launch(torch.cuda.current_stream(), (1,), kernel, (x,))


def test_too_many_args():
    @ct.kernel
    def kernel(x):
        ct.static_eval(3, 5)

    x = torch.zeros((), dtype=torch.int32, device="cuda:0")
    with pytest.raises(ct.TileSyntaxError,
                       match=re.escape("static_eval() expects a single expression")):
        ct.launch(torch.cuda.current_stream(), (1,), kernel, (x,))


def test_static_eval_returns_array_method():
    @ct.kernel
    def kernel(x):
        f = ct.static_eval(x.slice)
        sub = f(0, 1, 2)
        ct.scatter(x, 0, ct.gather(sub, 0))

    x = torch.tensor([10, 20, 30], dtype=torch.int32, device="cuda:0")
    ct.launch(torch.cuda.current_stream(), (1,), kernel, (x,))
    assert x[0].item() == 20


def test_static_eval_stored_method():
    @ct.kernel
    def kernel(x):
        m = x.slice
        f = ct.static_eval(m)
        sub = f(0, 1, 2)
        ct.scatter(x, 0, ct.gather(sub, 0))

    x = torch.tensor([10, 20, 30], dtype=torch.int32, device="cuda:0")
    ct.launch(torch.cuda.current_stream(), (1,), kernel, (x,))
    assert x[0].item() == 20


def test_static_eval_returns_tile_method():
    shape_after = []

    @ct.kernel
    def kernel(x):
        t = ct.load(x, (0,), (4,))
        f = ct.static_eval(t.reshape)
        t2 = f((2, 2))
        ct.static_eval(shape_after.append(t2.shape))

    x = torch.zeros((4,), dtype=torch.int32, device="cuda:0")
    ct.launch(torch.cuda.current_stream(), (1,), kernel, (x,))
    assert shape_after == [(2, 2)]


def test_static_eval_error_when_calling_bound_method():
    @ct.kernel
    def kernel(x):
        ct.static_eval(x.slice(0, 1, 2))

    x = torch.zeros((3,), dtype=torch.int32, device="cuda:0")
    with pytest.raises(ct.TileStaticEvalError,
                       match=re.escape("Array.slice() cannot be used inside static_eval()")):
        ct.launch(torch.cuda.current_stream(), (1,), kernel, (x,))


def test_static_eval_dispatch_binop_via_rhs():
    class Custom:
        def __init__(self, val):
            self.val = val

        def __radd__(self, other):
            return other + self.val

    @ct.kernel
    def kern(x):
        bid = ct.bid(0)
        ct.scatter(x, bid, ct.static_eval(bid + Custom(5)))

    x = torch.zeros(4, dtype=torch.int32, device="cuda")
    ct.launch(torch.cuda.current_stream(), (4,), kern, (x,))
    assert x.tolist() == [5, 6, 7, 8]


def test_strictly_typed_constant_roundtrip():
    def helper(x):
        assert isinstance(x, ct.Tile)
        assert x.dtype == ct.int16
        return x + 3

    @ct.kernel
    def kern():
        x = ct.int16(5)
        y = ct.static_eval(helper(x))
        ct.static_assert(y.dtype == ct.int16)
        ct.static_assert(y == 8)

    ct.launch(torch.cuda.current_stream(), (1,), kern, ())
