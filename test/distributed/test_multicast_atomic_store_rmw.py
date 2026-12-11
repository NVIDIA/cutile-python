# SPDX-FileCopyrightText: Copyright (c) <2026> NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

import time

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

INT_DTYPES = [torch.int32, torch.uint32, torch.int64, torch.uint64]
DTYPES = [*INT_DTYPES, torch.float32, torch.float64]

OP_DTYPES = ([("add", d) for d in DTYPES]
             + [(op, d) for op in ("max", "min", "and", "or", "xor") for d in INT_DTYPES])

# Layouts are tested on add, max, and xor.
LAYOUT_OP_DTYPES = [("add", torch.float32), ("max", torch.uint64), ("xor", torch.int32)]


def _case(op, dtype):
    """(initial value, this rank's update, expected result)"""
    r, n = dist.get_rank(), dist.get_world_size()
    if op == "add":
        # Small integers, so float sums are exact; negative for signed ints.
        sign = -1 if dtype in (torch.int32, torch.int64) else 1
        return 2, sign * (r + 1), 2 + sign * n * (n + 1) // 2
    if op == "max":
        # Signed: -100 would win if compared as unsigned.
        return (-100, r + 1, n) if dtype.is_signed else (0, r + 1, n)
    if op == "min":
        # Signed: 100 would win if compared as unsigned.
        return (100, -(r + 1), -n) if dtype.is_signed else (100, r + 1, 1)
    if op == "and":
        return 2**n - 1, ~(1 << r), 0
    if op == "or":
        return 0, 1 << r, 2**n - 1
    if op == "xor":
        return 2**n - 1, 1 << r, 0
    assert False


def _make_kernel(op):
    reduce = getattr(ct, f"multicast_atomic_store_{op}")

    @ct.kernel
    def kernel(X, value, TILE: ct.Constant[tuple],
               memory_order: ct.Constant[ct.MemoryOrder]):
        index = (ct.bid(0), ct.bid(1), ct.bid(2))[:X.ndim]
        reduce(X, index, ct.full(TILE, value, X.dtype), memory_order=memory_order)
    return kernel


def _launch(op, data, group, value, tile_shape, memory_order=ct.MemoryOrder.RELAXED):
    grid = tuple(ct.cdiv(s, t) for s, t in zip(data.shape, tile_shape))
    ct.launch(torch.cuda.current_stream(), grid, _make_kernel(op),
              (to_multicast_array(data, group), value, tile_shape, memory_order))


@pytest.mark.parametrize("op, dtype", OP_DTYPES)
def test_atomic_store_rmw(op, dtype):
    init, value, expected = _case(op, dtype)
    data, group = alloc_symmetric_memory((20, 34), dtype, init=init)
    sync_all_ranks()

    _launch(op, data, group, value, (8, 16))
    sync_all_ranks()

    torch.testing.assert_close(data, torch.full_like(data, expected), rtol=0, atol=0)


@pytest.mark.parametrize("op, dtype", LAYOUT_OP_DTYPES)
@pytest.mark.parametrize("shape, tile_shape", [
    ((64,), (4,)), ((1027,), (128,)),
    ((3, 6), (1, 2)), ((22, 43), (8, 16)), ((128, 256), (64, 128)),
    ((3, 5, 6), (1, 2, 4)), ((4, 8, 16), (2, 4, 8)),
])
def test_atomic_store_rmw_shapes(op, dtype, shape, tile_shape):
    init, value, expected = _case(op, dtype)
    data, group = alloc_symmetric_memory(shape, dtype, init=init)
    sync_all_ranks()

    _launch(op, data, group, value, tile_shape)
    sync_all_ranks()

    torch.testing.assert_close(data, torch.full_like(data, expected), rtol=0, atol=0)


@pytest.mark.parametrize("op, dtype", LAYOUT_OP_DTYPES)
def test_atomic_store_rmw_2d_padded(op, dtype):
    # A (14, 32) view with row stride 64, starting 2 * 64 + 8 elements into the buffer: the
    # multicast address must include the view's offset, and the rest must stay untouched.
    init, value, expected = _case(op, dtype)
    full, group = alloc_symmetric_memory((16, 64), dtype, init=init)
    sync_all_ranks()

    _launch(op, full[2:, 8:40], group, value, (4, 8), memory_order=ct.MemoryOrder.RELEASE)
    sync_all_ranks()

    ref = torch.full_like(full, init)
    ref[2:, 8:40] = expected
    torch.testing.assert_close(full, ref, rtol=0, atol=0)


@pytest.mark.parametrize("op, dtype", LAYOUT_OP_DTYPES)
def test_atomic_store_rmw_2d_every_other_column(op, dtype):
    init, value, expected = _case(op, dtype)
    full, group = alloc_symmetric_memory((16, 64), dtype, init=init)
    sync_all_ranks()

    _launch(op, full[:, ::2], group, value, (4, 8))
    sync_all_ranks()

    ref = torch.full_like(full, init)
    ref[:, ::2] = expected
    torch.testing.assert_close(full, ref, rtol=0, atol=0)


@pytest.mark.parametrize("op, dtype", LAYOUT_OP_DTYPES)
@pytest.mark.parametrize("shape, tile_shape", [((6, 10), (2, 4)), ((21, 8), (8, 4))])
def test_atomic_store_rmw_2d_column_major(op, dtype, shape, tile_shape):
    init, value, expected = _case(op, dtype)
    full, group = alloc_symmetric_memory(shape[::-1], dtype, init=init)
    sync_all_ranks()

    _launch(op, full.t(), group, value, tile_shape)
    sync_all_ranks()

    torch.testing.assert_close(full, torch.full_like(full, expected), rtol=0, atol=0)


@pytest.mark.parametrize("update_dtype, dtype", [
    (torch.int16, torch.int32), (torch.uint16, torch.uint32), (torch.int32, torch.int64),
    (torch.uint32, torch.uint64), (torch.float16, torch.float32), (torch.float32, torch.float64),
])
def test_atomic_store_add_update_autocast(update_dtype, dtype):
    @ct.kernel
    def add_loaded(X, U, TILE: ct.Constant[int]):
        ct.multicast_atomic_store_add(X, (ct.bid(0),), ct.load(U, (ct.bid(0),), (TILE,)))

    init, value, expected = _case("add", dtype)
    data, group = alloc_symmetric_memory((16,), dtype, init=init)
    update = torch.full((16,), value, dtype=update_dtype, device=data.device)
    sync_all_ranks()

    ct.launch(torch.cuda.current_stream(), (4,), add_loaded,
              (to_multicast_array(data, group), update, 4))
    sync_all_ranks()

    torch.testing.assert_close(data, torch.full_like(data, expected), rtol=0, atol=0)


@pytest.mark.parametrize("shape", [(5,), (3, 4), (2, 3, 4)])
def test_atomic_store_add_broadcast(shape):
    @ct.kernel
    def kernel(X, value):
        index = (ct.bid(0), ct.bid(1), ct.bid(2))[:X.ndim]
        ct.multicast_atomic_store_add(X, index, value)

    init, value, expected = _case("add", torch.float32)
    data, group = alloc_symmetric_memory(shape, torch.float32, init=init)
    sync_all_ranks()

    ct.launch(torch.cuda.current_stream(), shape, kernel,
              (to_multicast_array(data, group), value))
    sync_all_ranks()

    torch.testing.assert_close(data, torch.full_like(data, expected), rtol=0, atol=0)


@ct.kernel
def barrier(counter_mc, counter, seen_out, world_size: ct.Constant[int]):
    # Arrive: add 1 to every rank's copy of the counter.
    ct.multicast_atomic_store_add(counter_mc, (0,), 1, memory_order=ct.MemoryOrder.RELAXED)
    # Wait: read the local copy until every rank has arrived.
    seen = ct.atomic_cas(counter, 0, world_size, world_size,
                         memory_order=ct.MemoryOrder.RELAXED,
                         memory_scope=ct.MemoryScope.SYS)
    while seen < world_size:
        seen = ct.atomic_cas(counter, 0, world_size, world_size,
                             memory_order=ct.MemoryOrder.RELAXED,
                             memory_scope=ct.MemoryScope.SYS)
    ct.store(seen_out, (0,), seen)


@pytest.mark.parametrize("dtype", INT_DTYPES)
def test_barrier(dtype):
    world_size = dist.get_world_size()
    counter, group = alloc_symmetric_memory((1,), dtype)
    seen = torch.zeros(1, dtype=dtype, device=counter.device)
    sync_all_ranks()

    # Stagger the launches, so earlier ranks must actually wait in the barrier.
    time.sleep(0.2 * dist.get_rank())
    ct.launch(torch.cuda.current_stream(), (1,), barrier,
              (to_multicast_array(counter, group), counter, seen, world_size))
    sync_all_ranks()

    assert seen.item() == world_size
    assert counter.item() == world_size
