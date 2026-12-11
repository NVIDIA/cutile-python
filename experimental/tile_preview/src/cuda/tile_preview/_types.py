# SPDX-FileCopyrightText: Copyright (c) <2026> NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import enum
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

from cuda.tile._memory_model import MemorySpace


@dataclass(frozen=True)
class Tilelib:
    path: str | Path
    version: str

    def __post_init__(self):
        if not isinstance(self.path, (str, Path)):
            raise TypeError("Tilelib path must be a string or pathlib.Path")
        resolved = Path(self.path).expanduser().resolve(strict=True)
        if not resolved.is_file():
            raise ValueError(f"Tilelib is not a file: {resolved}")
        object.__setattr__(self, "path", str(resolved))
        if not isinstance(self.version, str) or not self.version:
            raise ValueError("Tilelib version must be a non-empty string")


class Synchronization(enum.Enum):
    """The widest cooperative synchronization domain used by a SIMT function."""

    NONE = "none"
    WARP = "warp"
    WARPGROUP = "warpgroup"
    CTA = "cta"


@dataclass(frozen=True)
class InputFragment:
    """A tile or scalar that a SIMT function reads.

    A SIMT function runs once per participating thread. Each thread sees the tile through a
    *fragment*: a buffer, described by `memory_layout`, whose elements the `fragmap` assigns
    to threads. The function receives a ``cuda.lang`` array of its thread's buffer, with the
    shape and strides of its `memory_layout`.

    The function must only read the fragment. Writing to it is undefined behavior: the buffer
    may be shared with other calls on the same tile. Use ``InputOutputFragment`` to update a tile.

    Args:
        data: The tile or scalar to pass.
        memory_space: Where the per-thread buffer lives: ``MemorySpace.LOCAL`` (registers) or
            ``MemorySpace.SHARED`` (shared memory).
        memory_layout: ``(shape, stride)`` of the per-thread buffer, as nested tuples of integers.
        fragmap: ``(shape, stride)``: a pair of tuples of integers with the same nesting, each with
            exactly three modes, in the order (invocation, participant, footprint). A coordinate
            in these modes maps to ``sum(coordinate * stride)``, an index into the tile. For
            example, ``((1, 128, 8), (0, 8, 1))`` is 1 invocation of 128 participant threads that
            each own 8 elements. A mode can itself be a nested tuple.
        alignment: Optional alignment of the per-thread buffer, in bytes, that the compiler may
            assume. It must be the element size times a power of two. Defaults to the element size
            in bytes.
    """

    data: Any
    memory_space: MemorySpace
    memory_layout: tuple
    fragmap: tuple
    alignment: Optional[int] = None


@dataclass(frozen=True)
class OutputFragment:
    """A tile that a SIMT function writes. The call returns it as a result.

    The fragment carries no input data. See `InputFragment` for the meaning of the layout
    arguments.

    Args:
        output_type: ``(dtype, shape)`` of the produced tile, or just a dtype for a scalar.
        memory_space: Where the per-thread buffer lives: ``MemorySpace.LOCAL`` (registers) or
            ``MemorySpace.SHARED`` (shared memory).
        memory_layout: ``(shape, stride)`` of the per-thread buffer, as nested tuples of integers.
        fragmap: ``(shape, stride)``: a pair of tuples of integers with the same nesting, each with
            exactly three modes, in the order (invocation, participant, footprint). A coordinate
            in these modes maps to ``sum(coordinate * stride)``, an index into the tile. For
            example, ``((1, 128, 8), (0, 8, 1))`` is 1 invocation of 128 participant threads that
            each own 8 elements. A mode can itself be a nested tuple.
        alignment: Optional alignment of the per-thread buffer, in bytes, that the compiler may
            assume. It must be the element size times a power of two. Defaults to the element size
            in bytes.
    """

    output_type: Any
    memory_space: MemorySpace
    memory_layout: tuple
    fragmap: tuple
    alignment: Optional[int] = None


@dataclass(frozen=True)
class InputOutputFragment:
    """A tile that a SIMT function reads and writes back.

    The fragment starts with the contents of `data`, and the call returns a new tile with the
    updated values; `data` itself is not modified, since tiles are immutable. See `InputFragment`
    for the meaning of the layout arguments.

    Args:
        data: The tile or scalar to pass.
        memory_space: Where the per-thread buffer lives: ``MemorySpace.LOCAL`` (registers) or
            ``MemorySpace.SHARED`` (shared memory).
        memory_layout: ``(shape, stride)`` of the per-thread buffer, as nested tuples of integers.
        fragmap: ``(shape, stride)``: a pair of tuples of integers with the same nesting, each with
            exactly three modes, in the order (invocation, participant, footprint). A coordinate
            in these modes maps to ``sum(coordinate * stride)``, an index into the tile. For
            example, ``((1, 128, 8), (0, 8, 1))`` is 1 invocation of 128 participant threads that
            each own 8 elements. A mode can itself be a nested tuple.
        alignment: Optional alignment of the per-thread buffer, in bytes, that the compiler may
            assume. It must be the element size times a power of two. Defaults to the element size
            in bytes.
    """

    data: Any
    memory_space: MemorySpace
    memory_layout: tuple
    fragmap: tuple
    alignment: Optional[int] = None


@dataclass(frozen=True)
class ScratchSharedMem:
    """Shared memory that a SIMT function uses as scratch space.

    An entry of the `args` tuple of ``simt_call``. The compiler allocates the memory
    for the duration of the call. The SIMT function receives it, at the entry's position among
    its ``args``, as an array. The contents are uninitialized. A scratch entry produces no result.

    Args:
        shape: Number of elements per dimension, an ``int`` or a tuple of ``int``.
        dtype: Element type, a numeric ``cuda.tile`` / ``cuda.lang`` dtype of at least one byte.
        alignment: Optional alignment of the array's first element, in bytes: a power of two
            that is at least the size of ``dtype``. Defaults to the size of ``dtype``.
    """

    shape: Any
    dtype: Any
    alignment: Optional[int] = None
