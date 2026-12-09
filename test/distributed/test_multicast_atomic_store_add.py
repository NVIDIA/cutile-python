# SPDX-FileCopyrightText: Copyright (c) <2026> NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

import time
from math import ceil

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


def _rank_value(dtype):
    # Small integers, so float sums are exact; negative for signed ints.
    v = dist.get_rank() + 1
    return -v if dtype in (torch.int32, torch.int64) else v


def _expected_sum(dtype, init):
    return init + sum(-v if dtype in (torch.int32, torch.int64) else v
                      for v in range(1, dist.get_world_size() + 1))


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("shape, tile_shape", [((2,), (2,)), ((64,), (4,)), ((30,), (8,)),
                                               ((1026,), (128,))])
def test_add_1d(dtype, shape, tile_shape):
    @ct.kernel
    def kernel(X, value, TILE: ct.Constant[int]):
        ct.multicast_atomic_store_add(X, (ct.bid(0),), ct.full((TILE,), value, X.dtype))

    data, group = alloc_symmetric_memory(shape, dtype, init=20)
    sync_all_ranks()

    ct.launch(torch.cuda.current_stream(), (ceil(shape[0] / tile_shape[0]),), kernel,
              (to_multicast_array(data, group), _rank_value(dtype), tile_shape[0]))
    sync_all_ranks()

    expected = torch.full_like(data, _expected_sum(dtype, 20))
    torch.testing.assert_close(data, expected, rtol=0, atol=0)


@ct.kernel
def add_2d(X, value, TILE_M: ct.Constant[int], TILE_N: ct.Constant[int],
           memory_order: ct.Constant[ct.MemoryOrder], memory_scope: ct.Constant[ct.MemoryScope]):
    ct.multicast_atomic_store_add(X, (ct.bid(0), ct.bid(1)),
                                  ct.full((TILE_M, TILE_N), value, X.dtype),
                                  memory_order=memory_order, memory_scope=memory_scope)


def _launch_add_2d(data, group, tile_shape, memory_order=ct.MemoryOrder.RELAXED,
                   memory_scope=ct.MemoryScope.SYS):
    tile_m, tile_n = tile_shape
    grid = (ceil(data.shape[0] / tile_m), ceil(data.shape[1] / tile_n))
    ct.launch(torch.cuda.current_stream(), grid, add_2d,
              (to_multicast_array(data, group), _rank_value(data.dtype), tile_m, tile_n,
               memory_order, memory_scope))


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("shape, tile_shape", [((3, 6), (1, 2)), ((16, 30), (4, 8)),
                                               ((20, 40), (8, 16)), ((128, 256), (64, 128))])
def test_add_2d(dtype, shape, tile_shape):
    data, group = alloc_symmetric_memory(shape, dtype, init=2)
    sync_all_ranks()

    _launch_add_2d(data, group, tile_shape)
    sync_all_ranks()

    expected = torch.full_like(data, _expected_sum(dtype, 2))
    torch.testing.assert_close(data, expected, rtol=0, atol=0)


@pytest.mark.parametrize("dtype", DTYPES)
def test_add_2d_padded(dtype):
    # A (14, 32) view with row stride 64, starting 2 * 64 + 8 elements into the buffer: the
    # multicast address must include the view's offset, and the rest must stay untouched.
    full, group = alloc_symmetric_memory((16, 64), dtype, init=20)
    data = full[2:, 8:40]
    sync_all_ranks()

    _launch_add_2d(data, group, (4, 8), ct.MemoryOrder.RELEASE, ct.MemoryScope.DEVICE)
    sync_all_ranks()

    expected = torch.full_like(full, 20)
    expected[2:, 8:40] = _expected_sum(dtype, 20)
    torch.testing.assert_close(full, expected, rtol=0, atol=0)


@pytest.mark.parametrize("dtype", DTYPES)
def test_add_2d_every_other_column(dtype):
    full, group = alloc_symmetric_memory((16, 64), dtype, init=2)
    data = full[:, ::2]
    sync_all_ranks()

    _launch_add_2d(data, group, (4, 8))
    sync_all_ranks()

    expected = torch.full_like(full, 2)
    expected[:, ::2] = _expected_sum(dtype, 2)
    torch.testing.assert_close(full, expected, rtol=0, atol=0)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("shape, tile_shape", [((6, 10), (2, 4)), ((20, 8), (8, 4))])
def test_add_2d_column_major(dtype, shape, tile_shape):
    @ct.kernel
    def kernel(X, value, TILE_M: ct.Constant[int], TILE_N: ct.Constant[int]):
        ct.multicast_atomic_store_add(X, (ct.bid(0), ct.bid(1)),
                                      ct.full((TILE_M, TILE_N), value, X.dtype))

    full, group = alloc_symmetric_memory(shape[::-1], dtype, init=2)
    data = full.t()
    sync_all_ranks()

    grid = (ceil(shape[0] / tile_shape[0]), ceil(shape[1] / tile_shape[1]))
    ct.launch(torch.cuda.current_stream(), grid, kernel,
              (to_multicast_array(data, group), _rank_value(dtype), *tile_shape))
    sync_all_ranks()

    expected = torch.full_like(data, _expected_sum(dtype, 2))
    torch.testing.assert_close(data, expected, rtol=0, atol=0)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("shape, tile_shape", [((3, 5, 6), (1, 2, 4)),
                                               ((4, 8, 16), (2, 4, 8))])
def test_add_3d(dtype, shape, tile_shape):
    @ct.kernel
    def kernel(X, value, TILE: ct.Constant[tuple]):
        ct.multicast_atomic_store_add(X, (ct.bid(0), ct.bid(1), ct.bid(2)),
                                      ct.full(TILE, value, X.dtype))

    data, group = alloc_symmetric_memory(shape, dtype, init=20)
    sync_all_ranks()

    grid = tuple(ceil(s / t) for s, t in zip(shape, tile_shape))
    ct.launch(torch.cuda.current_stream(), grid, kernel,
              (to_multicast_array(data, group), _rank_value(dtype), tile_shape))
    sync_all_ranks()

    expected = torch.full_like(data, _expected_sum(dtype, 20))
    torch.testing.assert_close(data, expected, rtol=0, atol=0)


@pytest.mark.parametrize("update_dtype, dtype", [
    (torch.int16, torch.int32), (torch.uint16, torch.uint32), (torch.int32, torch.int64),
    (torch.uint32, torch.uint64), (torch.float16, torch.float32), (torch.float32, torch.float64),
])
def test_add_update_autocast(update_dtype, dtype):
    @ct.kernel
    def add_loaded(X, U, TILE: ct.Constant[int]):
        ct.multicast_atomic_store_add(X, (ct.bid(0),), ct.load(U, (ct.bid(0),), (TILE,)))

    data, group = alloc_symmetric_memory((16,), dtype, init=20)
    update = torch.full((16,), _rank_value(dtype), dtype=update_dtype, device=data.device)
    sync_all_ranks()

    ct.launch(torch.cuda.current_stream(), (4,), add_loaded,
              (to_multicast_array(data, group), update, 4))
    sync_all_ranks()

    expected = torch.full_like(data, _expected_sum(dtype, 20))
    torch.testing.assert_close(data, expected, rtol=0, atol=0)


@pytest.mark.parametrize("shape", [(5,), (3, 4), (2, 3, 4)])
def test_add_broadcast(shape):
    @ct.kernel
    def kernel(X, value):
        index = (ct.bid(0), ct.bid(1), ct.bid(2))[:X.ndim]
        ct.multicast_atomic_store_add(X, index, value)

    data, group = alloc_symmetric_memory(shape, torch.float32, init=2)
    sync_all_ranks()

    ct.launch(torch.cuda.current_stream(), shape, kernel,
              (to_multicast_array(data, group), _rank_value(torch.float32)))
    sync_all_ranks()

    expected = torch.full_like(data, _expected_sum(torch.float32, 2))
    torch.testing.assert_close(data, expected, rtol=0, atol=0)


@ct.kernel
def barrier(counter_mc, counter, seen_out, world_size):
    # Arrive: add 1 to every rank's copy of the counter.
    ct.multicast_atomic_store_add(counter_mc, (0,), 1, memory_order=ct.MemoryOrder.RELAXED,
                                  memory_scope=ct.MemoryScope.SYS)
    # Wait: read the local copy until every rank has arrived. A CAS that swaps
    seen = ct.atomic_cas(counter, 0, world_size, world_size,
                         memory_order=ct.MemoryOrder.RELAXED,
                         memory_scope=ct.MemoryScope.SYS)
    while seen < world_size:
        seen = ct.atomic_cas(counter, 0, world_size, world_size,
                             memory_order=ct.MemoryOrder.RELAXED,
                             memory_scope=ct.MemoryScope.SYS)
    ct.store(seen_out, (0,), seen)


def test_barrier():
    world_size = dist.get_world_size()
    counter, group = alloc_symmetric_memory((1,), torch.int32)
    seen = torch.zeros(1, dtype=torch.int32, device=counter.device)
    sync_all_ranks()

    # Stagger the launches, so earlier ranks must actually wait in the barrier.
    time.sleep(0.2 * dist.get_rank())
    ct.launch(torch.cuda.current_stream(), (1,), barrier,
              (to_multicast_array(counter, group), counter, seen, world_size))
    sync_all_ranks()

    assert seen.item() == world_size
    assert counter.item() == world_size
