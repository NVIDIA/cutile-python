# SPDX-FileCopyrightText: Copyright (c) <2026> NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace

import pytest

import cuda.tile as ct
from cuda import tile_preview as tp
from cuda.tile_preview._simt_provider import (
    Access, FragmentSpec, SimtProvider, Layout, ScratchSharedMemSpec, WrapperKind,
    layout_size, scratch_shared_mem_offsets,
)


def test_layout_size():
    assert layout_size(()) == 1
    assert layout_size(5) == 5
    assert layout_size((2, (3, 4))) == 24


def _scratch(*shapes_and_dtypes):
    return [ScratchSharedMemSpec(shape, dtype) for shape, dtype in shapes_and_dtypes]


def test_scratch_shared_mem_num_bytes():
    assert [a.num_bytes for a in _scratch(((128,), ct.float32), ((3,), ct.int8),
                                          ((4, 4), ct.float16), ((1,), ct.float64))
            ] == [512, 3, 32, 8]


def test_scratch_shared_mem_offsets():
    arrays = _scratch(((128,), ct.float32), ((3,), ct.int8), ((4, 4), ct.float16),
                      ((1,), ct.float64))
    assert scratch_shared_mem_offsets(arrays) == (0, 512, 516, 552)
    assert scratch_shared_mem_offsets(
        _scratch(((3,), ct.int8), ((3,), ct.int8), ((3,), ct.int8))) == (0, 3, 6)
    assert scratch_shared_mem_offsets(
        _scratch(((129,), ct.int8), ((128,), ct.float32))) == (0, 132)
    assert scratch_shared_mem_offsets([]) == ()


def test_scratch_shared_mem_offsets_with_alignment():
    arrays = [ScratchSharedMemSpec((3,), ct.int8),
              ScratchSharedMemSpec((4,), ct.float32, alignment=64),
              ScratchSharedMemSpec((1,), ct.int32, alignment=256)]
    assert [a.byte_alignment for a in arrays] == [1, 64, 256]
    assert scratch_shared_mem_offsets(arrays) == (0, 64, 256)


def test_scratch_shared_mem_size_and_alignment():
    def provider(*scratch):
        return _provider(_fragment(), *scratch)

    assert provider().scratch_shared_mem_size == 0
    one = provider(ScratchSharedMemSpec((4,), ct.float32))
    assert one.scratch_shared_mem_alignment == 4
    two = provider(ScratchSharedMemSpec((3,), ct.int8),
                   ScratchSharedMemSpec((4,), ct.float32, alignment=512))
    assert two.scratch_shared_mem_size == 512 + 16
    assert two.scratch_shared_mem_alignment == 512


def plus_one(value):
    value[0] = value[0] + 1


def plus_two(value):
    value[0] = value[0] + 2


def _func_factory(factor):
    def func(value):
        value[0] = value[0] * factor
    return func


def test_provider_uses_original_function_identity():
    first, second = _func_factory(2.0), _func_factory(3.0)
    a = _provider(_fragment(), function=first)
    assert a == _provider(_fragment(), function=first)
    assert a != _provider(_fragment(), function=second)
    assert a != _provider(_fragment(), function=_func_factory(2.0))


def _provider(*args, function=plus_one):
    return SimtProvider(function, WrapperKind.CALL, tuple(args),
                        tp.Synchronization.NONE)


def _fragment(access=Access.INOUT, shape=(128,), dtype=ct.float32):
    return FragmentSpec(access, tp.MemorySpace.LOCAL, Layout((1,), (1,)),
                        Layout((128, 1, 1), (1, 0, 0)), dtype, shape)


@pytest.mark.parametrize("changes", [
    {"function": plus_two},
    {"wrapper_kind": WrapperKind.MAP},
    {"args": (_fragment(shape=(64,)),)},
    {"args": (_fragment(dtype=ct.int32),)},
    {"args": (replace(_fragment(), memory_layout=Layout((2,), (1,))),)},
    {"args": (_fragment(), ScratchSharedMemSpec((4,), ct.float32))},
    {"synchronization": tp.Synchronization.CTA},
])
def test_provider_identity(changes):
    a = _provider(_fragment())
    b = _provider(_fragment())
    c = replace(a, **changes)
    assert a == b
    assert {a: "first", c: "second"}[b] == "first"
    assert len({a, b, c}) == 2


def test_provider_splits_fragments_from_scratch_in_order():
    first, second = _fragment(Access.IN), _fragment(Access.OUT)
    scratch_a, scratch_b = _scratch(((4,), ct.float32), ((8,), ct.int32))
    provider = _provider(first, scratch_a, second, scratch_b)
    assert provider.fragments == (first, second)
    assert provider.scratch_shared_mem == (scratch_a, scratch_b)


def test_provider_scratch_shared_mem_size_covers_all_arrays():
    provider = _provider(_fragment(), *_scratch(((128,), ct.float32), ((3,), ct.int8)))
    assert provider.scratch_shared_mem_size == 515


def test_provider_without_scratch_has_no_scratch_shared_mem():
    provider = _provider(_fragment())
    assert provider.scratch_shared_mem == ()
    assert provider.scratch_shared_mem_size == 0


def test_scratch_pointer_dtype():
    same = _provider(_fragment(), *_scratch(((4,), ct.int32), ((8,), ct.int32)))
    assert same.scratch_pointer_dtype == ct.int32, "same scratch shared mem, same dtype"
    mixed = _provider(_fragment(), *_scratch(((4,), ct.int32), ((8,), ct.float32)))
    assert mixed.scratch_pointer_dtype == ct.uint8, "mixed dtypes, use uint8"
