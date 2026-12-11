# SPDX-FileCopyrightText: Copyright (c) <2026> NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

import cuda.tile as ct
from cuda import tile_preview as tp
from cuda.tile._exception import StaticAssertionError, TileTypeError
from _util import SIMT_INTEROP_MIN_VERSION, get_cuda_lang_or_skip, requires_tileiras


# TODO: remove this when cuda-lang is merged into cuda-tile
cl = get_cuda_lang_or_skip()

pytestmark = requires_tileiras(SIMT_INTEROP_MIN_VERSION)


# ========= cuda lang function with global variable =========

TILE_SIZE = 128
ONE = 1.0


def cos_plus_one(value):
    return cl.cos(value) + ONE


def test_elementwise_map():
    @ct.kernel
    def elementwise_map(input_data, output_data, original_data):
        tile = ct.load(input_data, (ct.bid(0),), shape=(TILE_SIZE,))
        result = tp.simt_map(cos_plus_one, tile)
        ct.store(output_data, (ct.bid(0),), result)
        ct.store(original_data, (ct.bid(0),), tile)

    size = 4096
    input_data = torch.randn(size, device="cuda", dtype=torch.float32)
    output_data = torch.empty_like(input_data)
    original_data = torch.empty_like(input_data)
    ct.launch(torch.cuda.current_stream(), (size // TILE_SIZE, 1, 1), elementwise_map,
              (input_data, output_data, original_data))
    torch.testing.assert_close(output_data, torch.cos(input_data) + ONE)
    torch.testing.assert_close(original_data, input_data)  # the original data is not modified


# ========= Direct cuda lang stub with different tile shapes =========

def _erf_kernel(tile_shape):
    @ct.kernel
    def kernel(input_data, output_data):
        index = (ct.bid(0),) if len(tile_shape) == 1 else (ct.bid(0), ct.bid(1))
        tile = ct.load(input_data, index, shape=tile_shape)
        result = tp.simt_map(cl._libdevice.__nv_erf, tile)
        ct.store(output_data, index, result)
    return kernel


@pytest.mark.parametrize("tile_shape,shape", [
    ((256,), (4096,)),
    ((16, 16), (512, 1024)),
], ids=["1d", "2d"])
def test_elementwise_erf(tile_shape, shape):
    input_data = torch.randn(shape, device="cuda", dtype=torch.float64)
    output_data = torch.empty_like(input_data)
    grid = (shape[0] // tile_shape[0], shape[1] // tile_shape[1] if len(tile_shape) == 2 else 1, 1)
    ct.launch(torch.cuda.current_stream(), grid, _erf_kernel(tile_shape),
              (input_data, output_data))
    torch.testing.assert_close(output_data, torch.erf(input_data), rtol=1e-12, atol=1e-12)


# ========= Validations ================================================================

def _launch(kernel):
    x = torch.zeros(128, device="cuda", dtype=torch.float32)
    ct.launch(torch.cuda.current_stream(), (1, 1, 1), ct.kernel(kernel), (x,))


def test_map_rejects_a_lambda():
    def kernel(x):
        a = ct.load(x, (0,), shape=(128,))
        tp.simt_map(lambda v: v + 1, a)

    with pytest.raises(TileTypeError, match="lambda"):
        _launch(kernel)


def test_map_rejects_a_nested_function():
    def kernel(x):
        def nested(v):
            return v + 1

        a = ct.load(x, (0,), shape=(128,))
        tp.simt_map(nested, a)

    with pytest.raises(TileTypeError, match="defined outside the kernel"):
        _launch(kernel)


map_module_level_lambda = lambda v: v * v * v  # noqa: E731


def test_map_rejects_a_module_level_lambda():
    def kernel(x):
        a = ct.load(x, (0,), shape=(128,))
        tp.simt_map(map_module_level_lambda, a)

    with pytest.raises(TileTypeError, match="lambda cannot be used"):
        _launch(kernel)


def test_map_rejects_wrong_number_of_parameters():
    def two_parameters(x, y):
        return x

    def kernel(x):
        a = ct.load(x, (0,), shape=(128,))
        tp.simt_map(two_parameters, a)

    with pytest.raises(TileTypeError, match="must take exactly one parameter as the element"):
        _launch(kernel)


def sin_and_cos(x):
    return cl.sin(x), cl.cos(x)


@pytest.mark.parametrize("function", [cl._libdevice.sincosf, sin_and_cos])
def test_map_rejects_a_function_returning_a_tuple(function):
    def kernel(x):
        a = ct.load(x, (0,), shape=(128,))
        tp.simt_map(function, a)

    with pytest.raises(StaticAssertionError,
                       match="must return a single element, not a tuple") as exc_info:
        _launch(kernel)
    # Report tile kernel call site.
    message = str(exc_info.value)
    assert "tp.simt_map(function, a)" in message
    assert message.index("tp.simt_map(function, a)") < message.index("__simt_wrapper")


def test_map_rejects_a_scalar():
    def square(x):
        return x * x

    def kernel(x):
        x = ct.float32(1.0)
        tp.simt_map(square, x)

    with pytest.raises(TileTypeError, match="at least one dimension"):
        _launch(kernel)
