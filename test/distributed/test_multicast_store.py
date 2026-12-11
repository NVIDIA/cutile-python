# SPDX-FileCopyrightText: Copyright (c) <2026> NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

from math import prod

import pytest
import torch
import torch.distributed as dist
import cuda.tile as ct

from cuda.tile._bytecode import BytecodeVersion
from cuda.tile._cext import cconv_v3_enabled
from conftest import requires_tileiras
from util import get_compute_capability
from .dist_util import alloc_symmetric_memory, sync_all_ranks, to_multicast_array

pytestmark = [
    requires_tileiras(BytecodeVersion.V_13_5),
    pytest.mark.skipif(not cconv_v3_enabled(), reason="Requires calling convention v3"),
    pytest.mark.skipif(get_compute_capability() not in ((10, 0), (10, 3), (10, 7)),
                       reason="Multicast ops require sm_100, sm_103 or sm_107"),
]

DTYPES = [torch.int32, torch.uint32, torch.int64, torch.uint64, torch.float32, torch.float64]
LAYOUT_DTYPES = [torch.float32, torch.uint32, torch.int64]

# Never a stored value, so a missed or out-of-bounds store would show.
SENTINEL = 0


@ct.kernel
def store_kernel(X, src, TILE: ct.Constant[tuple],
                 memory_order: ct.Constant[ct.MemoryOrder]):
    index = (ct.bid(0), ct.bid(1), ct.bid(2))[:X.ndim]
    t = ct.load(src, index, TILE)
    ct.multicast_store(X, index, t, memory_order=memory_order)


def _src(shape, dtype):
    # Distinct values other than SENTINEL, so an element stored to the wrong place would show.
    values = torch.arange(1, prod(shape) + 1,
                          device=torch.cuda.current_device()).reshape(shape)
    if dtype.is_signed and not dtype.is_floating_point:
        values = -values
    return values.to(dtype)


def _launch(data, group, src, tile_shape,
            memory_order=ct.MemoryOrder.RELAXED):
    # Only rank 0 stores, so the other ranks' copies can only get the values via multicast.
    mc = to_multicast_array(data, group)
    if dist.get_rank() == 0:
        grid = tuple(ct.cdiv(s, t) for s, t in zip(data.shape, tile_shape))
        ct.launch(torch.cuda.current_stream(), grid, store_kernel,
                  (mc, src, tile_shape, memory_order))


@pytest.mark.parametrize("dtype", DTYPES)
def test_multicast_store(dtype):
    data, group = alloc_symmetric_memory((20, 34), dtype, init=SENTINEL)
    src = _src(data.shape, dtype)
    sync_all_ranks()

    _launch(data, group, src, (8, 16))
    sync_all_ranks()

    torch.testing.assert_close(data, src, rtol=0, atol=0)


@pytest.mark.parametrize("dtype", LAYOUT_DTYPES)
@pytest.mark.parametrize("shape, tile_shape", [
    ((64,), (4,)), ((1027,), (128,)),
    ((3, 6), (1, 2)), ((22, 43), (8, 16)), ((128, 256), (64, 128)),
    ((3, 5, 6), (1, 2, 4)), ((4, 8, 16), (2, 4, 8)),
])
def test_multicast_store_shapes(dtype, shape, tile_shape):
    data, group = alloc_symmetric_memory(shape, dtype, init=SENTINEL)
    src = _src(shape, dtype)
    sync_all_ranks()

    _launch(data, group, src, tile_shape)
    sync_all_ranks()

    torch.testing.assert_close(data, src, rtol=0, atol=0)


@pytest.mark.parametrize("dtype", LAYOUT_DTYPES)
def test_multicast_store_2d_padded(dtype):
    # A (13, 30) view with row stride 64, starting 8 elements into the buffer. The partial
    # tiles reach rows 13-15 and columns 38-39 of the buffer, which must stay untouched.
    full, group = alloc_symmetric_memory((16, 64), dtype, init=SENTINEL)
    src = _src((13, 30), dtype)
    sync_all_ranks()

    _launch(full[:13, 8:38], group, src, (4, 8),
            memory_order=ct.MemoryOrder.RELEASE)
    sync_all_ranks()

    ref = torch.full_like(full, SENTINEL)
    ref[:13, 8:38] = src
    torch.testing.assert_close(full, ref, rtol=0, atol=0)


@pytest.mark.parametrize("dtype", LAYOUT_DTYPES)
def test_multicast_store_2d_every_other_column(dtype):
    # A (16, 30) view with column stride 2; the partial tiles reach columns 60 and 62.
    full, group = alloc_symmetric_memory((16, 64), dtype, init=SENTINEL)
    src = _src((16, 30), dtype)
    sync_all_ranks()

    _launch(full[:, :60:2], group, src, (4, 8))
    sync_all_ranks()

    ref = torch.full_like(full, SENTINEL)
    ref[:, :60:2] = src
    torch.testing.assert_close(full, ref, rtol=0, atol=0)


@pytest.mark.parametrize("dtype", LAYOUT_DTYPES)
@pytest.mark.parametrize("shape, tile_shape", [((6, 10), (2, 4)), ((21, 8), (8, 4))])
def test_multicast_store_2d_column_major(dtype, shape, tile_shape):
    full, group = alloc_symmetric_memory(shape[::-1], dtype, init=SENTINEL)
    src = _src(shape, dtype)
    sync_all_ranks()

    _launch(full.t(), group, src, tile_shape)
    sync_all_ranks()

    torch.testing.assert_close(full, src.t(), rtol=0, atol=0)


@pytest.mark.parametrize("src_dtype, dtype", [
    (torch.int8, torch.int32), (torch.uint16, torch.uint32), (torch.int32, torch.int64),
    (torch.uint32, torch.uint64), (torch.float16, torch.float32), (torch.float32, torch.float64),
])
def test_multicast_store_autocast(src_dtype, dtype):
    data, group = alloc_symmetric_memory((16,), dtype, init=SENTINEL)
    src = _src((16,), src_dtype)
    sync_all_ranks()

    _launch(data, group, src, (4,))
    sync_all_ranks()

    torch.testing.assert_close(data, src.to(dtype), rtol=0, atol=0)


@pytest.mark.parametrize("shape", [(5,), (3, 4), (2, 3, 4)])
def test_multicast_store_broadcast(shape):
    @ct.kernel
    def kernel(X, value):
        index = (ct.bid(0), ct.bid(1), ct.bid(2))[:X.ndim]
        ct.multicast_store(X, index, value)

    data, group = alloc_symmetric_memory(shape, torch.float32, init=SENTINEL)
    mc = to_multicast_array(data, group)
    sync_all_ranks()

    if dist.get_rank() == 0:
        ct.launch(torch.cuda.current_stream(), shape, kernel, (mc, 7))
    sync_all_ranks()

    torch.testing.assert_close(data, torch.full_like(data, 7), rtol=0, atol=0)


def test_multicast_store_from_every_rank():
    @ct.kernel
    def kernel(X, rank, TILE: ct.Constant[int]):
        ct.multicast_store(X, (rank, ct.bid(0)), ct.full((1, TILE), rank + 1, X.dtype))

    rank, n = dist.get_rank(), dist.get_world_size()
    data, group = alloc_symmetric_memory((n, 16), torch.int32, init=SENTINEL)
    mc = to_multicast_array(data, group)
    sync_all_ranks()

    ct.launch(torch.cuda.current_stream(), (8,), kernel, (mc, rank, 2))
    sync_all_ranks()

    rows = torch.arange(1, n + 1, dtype=torch.int32, device=data.device)
    torch.testing.assert_close(data, rows[:, None].expand(n, 16), rtol=0, atol=0)
