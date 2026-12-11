# SPDX-FileCopyrightText: Copyright (c) <2026> NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

import enum
import math
from dataclasses import dataclass
from types import FunctionType
from typing import Sequence

from cuda.tile._datatype import DType
from cuda.tile._memory_model import MemorySpace

from ._types import Synchronization


class Access(enum.Enum):
    IN = "in"
    OUT = "out"
    INOUT = "inout"


@dataclass(frozen=True)
class Layout:
    shape: tuple | int
    stride: tuple | int


@dataclass(frozen=True)
class FragmentSpec:
    access: Access
    memory_space: MemorySpace
    memory_layout: Layout
    fragmap: Layout
    dtype: DType
    shape: tuple[int, ...]
    alignment: int | None = None


@dataclass(frozen=True)
class ScratchSharedMemSpec:
    shape: tuple[int, ...]
    dtype: DType
    alignment: int | None = None

    @property
    def byte_alignment(self) -> int:
        return self.alignment or max(1, self.dtype.bitwidth // 8)

    @property
    def num_bytes(self) -> int:
        return math.prod(self.shape) * (self.dtype.bitwidth // 8)


class WrapperKind(enum.Enum):
    CALL = "call"
    MAP = "map"


@dataclass(frozen=True)
class SimtProvider:
    function: FunctionType
    wrapper_kind: WrapperKind
    args: tuple[FragmentSpec | ScratchSharedMemSpec, ...]
    synchronization: Synchronization

    @property
    def fragments(self) -> tuple[FragmentSpec, ...]:
        return tuple(arg for arg in self.args if isinstance(arg, FragmentSpec))

    @property
    def scratch_shared_mem(self) -> tuple[ScratchSharedMemSpec, ...]:
        return tuple(arg for arg in self.args if isinstance(arg, ScratchSharedMemSpec))

    @property
    def scratch_shared_mem_size(self) -> int:
        """Size, in bytes, of the whole scratch buffer."""
        if not self.scratch_shared_mem:
            return 0
        offsets = scratch_shared_mem_offsets(self.scratch_shared_mem)
        return offsets[-1] + self.scratch_shared_mem[-1].num_bytes

    @property
    def scratch_shared_mem_alignment(self) -> int:
        """Alignment, in bytes, of the whole scratch buffer."""
        return max(array.byte_alignment for array in self.scratch_shared_mem)

    @property
    def scratch_pointer_dtype(self) -> DType:
        # If all arrays have the same element type, the pointer has that type and no pointer
        # conversion is needed; otherwise the buffer is addressed in bytes.
        dtypes = {array.dtype for array in self.scratch_shared_mem}
        if len(dtypes) == 1:
            return self.scratch_shared_mem[0].dtype
        from cuda.tile._datatype import uint8
        return uint8


def layout_size(shape) -> int:
    if isinstance(shape, tuple):
        n = 1
        for s in shape:
            n *= layout_size(s)
        return n
    return shape


def layout_max_index(shape, stride) -> int:
    """The largest index a layout produces"""
    if isinstance(shape, tuple):
        return sum(layout_max_index(s, d) for s, d in zip(shape, stride))
    return (shape - 1) * stride


def layout_injective_size(shape, stride) -> int:
    """The size of a mode counting only the leaves with a non-zero stride."""
    if isinstance(shape, tuple):
        n = 1
        for s, d in zip(shape, stride):
            n *= layout_injective_size(s, d)
        return n
    return 1 if stride == 0 else shape


def scratch_shared_mem_offsets(arrays: Sequence[ScratchSharedMemSpec]) -> tuple[int, ...]:
    offsets, cursor = [], 0
    for array in arrays:
        align = array.byte_alignment
        offset = -(-cursor // align) * align
        offsets.append(offset)
        cursor = offset + array.num_bytes
    return tuple(offsets)
