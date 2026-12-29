# SPDX-FileCopyrightText: Copyright (c) <2025> NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations
import functools
import inspect
import textwrap
from dataclasses import dataclass
from typing import Annotated, Any, TypeVar, Union, Literal, Optional, Protocol, get_origin

from cuda.tile._memory_model import MemoryOrder, MemoryScope
from cuda.tile._execution import function, stub, tile_stub
from cuda.tile._datatype import DType, int32, int64
from cuda.tile._cext import (Tile, _binary_wrapping_arithmetic_tensorlike,
                             _multicast_array_from_torch_symmetric_memory)
from cuda.tile._cext import _TileArray as Array
from cuda.tile._cext import MulticastArray
from cuda.tile._numeric_semantics import RoundingMode, PaddingMode


###############################################################################
# Types


class ScalarProtocol(Protocol):
    @function
    def __index__(self) -> int:
        """Scalar can be used as index in range"""

    @function
    def __add__(self, other) -> "TileOrScalar":
        ...

    @function
    def __sub__(self, other) -> "TileOrScalar":
        ...

    @function
    def __mul__(self, other) -> "TileOrScalar":
        ...

    @function
    def __truediv__(self, other) -> "TileOrScalar":
        ...

    @function
    def __floordiv__(self, other) -> "TileOrScalar":
        ...

    @function
    def __mod__(self, other) -> "TileOrScalar":
        ...

    @function
    def __pow__(self, other) -> "TileOrScalar":
        ...

    @function
    def __and__(self, other) -> "TileOrScalar":
        ...

    @function
    def __or__(self, other) -> "TileOrScalar":
        ...

    @function
    def __xor__(self, other) -> "TileOrScalar":
        ...

    @function
    def __radd__(self, other) -> "TileOrScalar":
        ...

    @function
    def __rsub__(self, other) -> "TileOrScalar":
        ...

    @function
    def __rmul__(self, other) -> "TileOrScalar":
        ...

    @function
    def __rtruediv__(self, other) -> "TileOrScalar":
        ...

    @function
    def __rfloordiv__(self, other) -> "TileOrScalar":
        ...

    @function
    def __rmod__(self, other) -> "TileOrScalar":
        ...

    @function
    def __rpow__(self, other) -> "TileOrScalar":
        ...

    @function
    def __rand__(self, other) -> "TileOrScalar":
        ...

    @function
    def __ror__(self, other) -> "TileOrScalar":
        ...

    @function
    def __rxor__(self, other) -> "TileOrScalar":
        ...

    @function
    def __ge__(self, other) -> "TileOrScalar":
        ...

    @function
    def __gt__(self, other) -> "TileOrScalar":
        ...

    @function
    def __le__(self, other) -> "TileOrScalar":
        ...

    @function
    def __lt__(self, other) -> "TileOrScalar":
        ...

    @function
    def __eq__(self, other) -> "TileOrScalar":
        ...

    @function
    def __ne__(self, other) -> "TileOrScalar":
        ...


Scalar = int | float | ScalarProtocol

Shape = Union[int, tuple[int, ...]]
Order = Union[tuple[int, ...], Literal['C'], Literal['F']]


def multicast_array_from_torch_symmetric_memory(tensor, group) -> MulticastArray:
    """Creates a multicast array over a PyTorch symmetric memory tensor. Host only.

    The tensor must have been allocated with `torch.distributed._symmetric_memory.empty()`.
    The multicast array has the tensor's dtype, shape, and strides.

    Args:
        tensor (torch.Tensor): A rendezvoused symmetric memory tensor.
        group (str): Name of the process group whose ranks share the multicast mapping.

    Returns:
        MulticastArray:
    """
    return _multicast_array_from_torch_symmetric_memory(tensor, group)


def _doc_raw_array_memory_atomic_rmw_op(f):
    op_name = f.__name__
    f.__doc__ += f"""\

        For each individual element, the operation is performed atomically,
        but the operation as a whole is not atomic, and the order of individual writes is
        unspecified.

        Args:
            offset: Element offset(s) from the base pointer; scalar or tile of integer type.
            update: Operand(s) to the atomic operation. Must be scalars
                or tiles whose shapes are broadcastable to the common shape of `offset`.
            mask: Optional boolean mask; where False, no operation is performed.
            memory_order: Memory ordering for the atomic operation.
            memory_scope: Memory scope for the atomic operation.

        Returns:
            Tile: Original elements before the operation.

        Examples:

            .. testcode::
                :template: setup_only.py

                @ct.kernel
                def kernel(x):
                    offset = ct.arange(4, dtype=ct.int32)
                    update = ct.full((4,), 10, dtype=ct.int32)
                    raw_mem = x.get_raw_memory()
                    old = raw_mem.{op_name}(offset, update)
                    print(old)

                x = torch.ones(4, dtype=torch.int32, device='cuda:0')
                ct.launch(stream, (1,), kernel, (x,))

            .. testoutput::

                [1, 1, 1, 1]
    """

    return f


class RawArrayMemory:
    """Type stub for RawArrayMemory objects returned by :py:meth:`Array.get_raw_memory`."""

    @property
    @function
    def dtype(self) -> "DType":
        """The data type of the elements in the |RawArrayMemory|.

        Returns:
            DType (constant):
        """

    @tile_stub
    def load_offset(self, offset: "TileOrScalar", /, *,
                    mask: Optional["Tile"] = None,
                    padding_value: "TileOrScalar" = 0,
                    latency: Optional[int] = None) -> "Tile":
        """Loads from memory at base_ptr + offset (offset in elements).

        Args:
            offset: Element offset(s); scalar or tile of integer type.
            mask: Optional boolean mask; where False, padding_value is used instead of load.
            padding_value: Value used when mask is False; default 0.
            latency: Optional latency hint (1--10).

        Returns:
            Tile: Loaded tile; shape matches broadcast(offset).
        """

    @tile_stub
    def store_offset(self, offset: "TileOrScalar", value: "TileOrScalar", /, *,
                     mask: Optional["Tile"] = None,
                     latency: Optional[int] = None) -> None:
        """Stores to memory at base_ptr + offset (offset in elements).

        Args:
            offset: Element offset(s); scalar or tile of integer type.
            value: Value(s) to store; broadcast to offset shape.
            mask: Optional boolean mask; where False, no store occurs.
            latency: Optional latency hint (1--10).
        """

    @tile_stub
    def atomic_cas_offset(self, offset: "TileOrScalar", expected: "TileOrScalar",
                          desired: "TileOrScalar", /, *,
                          mask: Optional["Tile"] = None,
                          memory_order: "MemoryOrder" = MemoryOrder.ACQ_REL,
                          memory_scope: "MemoryScope" = MemoryScope.DEVICE) -> "Tile":
        """Bulk atomic compare-and-swap on raw array memory at base_ptr + offset.

        For each offset, `atomic_cas_offset()` compares the corresponding element
        to the `expected` value. If it matches, it is then overwritten with the `desired` value;
        otherwise, no update is performed. In either case, the old value of the element is returned.
        For each individual element, the described compare-and-swap operation is performed
        atomically, but the operation as a whole is not atomic, and the order of individual updates
        is unspecified.

        Args:
            offset: Element offset(s) from the base pointer; scalar or tile of integer type.
            expected: Value(s) to compare against the current memory contents. Must be scalars
                or tiles whose shapes are broadcastable to the common shape of `offset`.
            desired: Value(s) to write when the comparison succeeds. Must be scalars
                or tiles whose shapes are broadcastable to the common shape of `offset`.
            mask: Optional boolean mask; where False, no update is performed, and a corresponding
                `expected` value is returned.
            memory_order: Memory ordering for the atomic operation.
            memory_scope: Memory scope for the atomic operation.

        Returns:
            Tile: Original elements before the operation.

        Examples:

            .. testcode::
                :template: setup_only.py

                @ct.kernel
                def kernel(x):
                    offset = ct.arange(4, dtype=ct.int32)
                    expected = ct.full((4,), 0, dtype=ct.int32)
                    desired = ct.full((4,), 42, dtype=ct.int32)
                    raw_mem = x.get_raw_memory()
                    old = raw_mem.atomic_cas_offset(offset, expected, desired)
                    print(old)

                x = torch.tensor([0, 1, 0, 1], device='cuda:0')
                ct.launch(stream, (1,), kernel, (x,))
                print(x.tolist())

            .. testoutput::

                [0, 1, 0, 1]
                [42, 1, 42, 1]
        """

    @_doc_raw_array_memory_atomic_rmw_op
    @tile_stub
    def atomic_xchg_offset(self, offset: "TileOrScalar", update: "TileOrScalar", /, *,
                           mask: Optional["Tile"] = None,
                           memory_order: "MemoryOrder" = MemoryOrder.ACQ_REL,
                           memory_scope: "MemoryScope" = MemoryScope.DEVICE) -> "Tile":
        """Bulk atomic exchange on raw array memory at base_ptr + offset.

        For each offset, stores ``update`` to the memory element and returns the original value.
        """

    @_doc_raw_array_memory_atomic_rmw_op
    @tile_stub
    def atomic_add_offset(self, offset: "TileOrScalar", update: "TileOrScalar", /, *,
                          mask: Optional["Tile"] = None,
                          memory_order: "MemoryOrder" = MemoryOrder.ACQ_REL,
                          memory_scope: "MemoryScope" = MemoryScope.DEVICE) -> "Tile":
        """Bulk atomic post-increment on raw array memory at base_ptr + offset.

        For each offset, reads the memory element, adds ``update`` to it, writes the result
        back, and returns the original value.
        """

    @_doc_raw_array_memory_atomic_rmw_op
    @tile_stub
    def atomic_max_offset(self, offset: "TileOrScalar", update: "TileOrScalar", /, *,
                          mask: Optional["Tile"] = None,
                          memory_order: "MemoryOrder" = MemoryOrder.ACQ_REL,
                          memory_scope: "MemoryScope" = MemoryScope.DEVICE) -> "TileOrScalar":
        """Bulk atomic maximum on raw array memory at base_ptr + offset.

        For each offset, reads the memory element, computes the maximum between its value
        and ``update``, writes the result back, and returns the original value.
        """

    @_doc_raw_array_memory_atomic_rmw_op
    @tile_stub
    def atomic_min_offset(self, offset: "TileOrScalar", update: "TileOrScalar", /, *,
                          mask: Optional["Tile"] = None,
                          memory_order: "MemoryOrder" = MemoryOrder.ACQ_REL,
                          memory_scope: "MemoryScope" = MemoryScope.DEVICE) -> "TileOrScalar":
        """Bulk atomic minimum on raw array memory at base_ptr + offset.

        For each offset, reads the memory element, computes the minimum between its value
        and ``update``, writes the result back, and returns the original value.
        """

    @_doc_raw_array_memory_atomic_rmw_op
    @tile_stub
    def atomic_and_offset(self, offset: "TileOrScalar", update: "TileOrScalar", /, *,
                          mask: Optional["Tile"] = None,
                          memory_order: "MemoryOrder" = MemoryOrder.ACQ_REL,
                          memory_scope: "MemoryScope" = MemoryScope.DEVICE) -> "TileOrScalar":
        """Bulk atomic bitwise AND on raw array memory at base_ptr + offset.

        For each offset, reads the memory element, computes the bitwise AND with ``update``,
        writes the result back, and returns the original value.
        """

    @_doc_raw_array_memory_atomic_rmw_op
    @tile_stub
    def atomic_or_offset(self, offset: "TileOrScalar", update: "TileOrScalar", /, *,
                         mask: Optional["Tile"] = None,
                         memory_order: "MemoryOrder" = MemoryOrder.ACQ_REL,
                         memory_scope: "MemoryScope" = MemoryScope.DEVICE) -> "Tile":
        """Bulk atomic bitwise OR on raw array memory at base_ptr + offset.

        For each offset, reads the memory element, computes the bitwise OR with ``update``,
        writes the result back, and returns the original value.
        """

    @_doc_raw_array_memory_atomic_rmw_op
    @tile_stub
    def atomic_xor_offset(self, offset: "TileOrScalar", update: "TileOrScalar", /, *,
                          mask: Optional["Tile"] = None,
                          memory_order: "MemoryOrder" = MemoryOrder.ACQ_REL,
                          memory_scope: "MemoryScope" = MemoryScope.DEVICE) -> "Tile":
        """Bulk atomic bitwise XOR on raw array memory at base_ptr + offset.

        For each offset, reads the memory element, computes the bitwise XOR with ``update``,
        writes the result back, and returns the original value.
        """


TileOrScalar = Union[Tile, Scalar]


def _doc_tv_atomic_store_rmw_op(*, testoutput: int):
    def decorator(f):
        op_name = f.__name__
        free_fn_name = op_name.replace("atomic_store_", "atomic_")
        f.__doc__ += f"""\

        This method does not return a value.

        For each individual element, the operation is performed atomically,
        but the operation as a whole is not atomic, and the order of individual
        writes is unspecified.

        `update`'s shape must be broadcastable to :attr:`tile_shape`.

        For a tile that partially extends beyond the tiled view boundaries,
        out-of-bound elements are ignored.
        If the tile lies entirely outside the tiled view, the behavior is
        undefined.

        Use this operation instead of ct.{free_fn_name} for better performance
        when modified value is not needed.

        Args:
            index (tuple[int,...]): An index in the |tiled view|'s tile space.
            update (Tile): The update values.

        Returns:
            None:

        Examples:

            .. testcode::
                :template: setup_only.py

                @ct.kernel
                def kernel(x):
                    tv = x.tiled_view(4)
                    update = ct.full((4,), 1, dtype=ct.int32)
                    tv.{op_name}(0, update)

                x = torch.zeros(4, dtype=torch.int32, device='cuda:0')
                ct.launch(stream, (1,), kernel, (x,))
                print(x.tolist())

            .. testoutput::

                {[testoutput] * 4}
    """
        return f
    return decorator


class TiledView:
    """Class for |tiled view| objects."""

    @property
    @function
    def dtype(self) -> "DType":
        """The data type of the elements in the |tiled view|.

        Returns:
            DType (constant):
        """

    @property
    @function
    def tile_shape(self) -> tuple[int, ...]:
        """The shape of tiles produced by each indexed access.

        Returns:
            tuple[const int,...]:
        """

    @tile_stub
    def num_tiles(self, axis) -> int:
        """The number of tiles along a |tiled view|'s given axis.

        Args:
            axis (const int): The axis of the tile index space.

        Returns:
            int32:

        """

    @property
    @function
    def traversal_steps(self) -> tuple[int, ...]:
        """Number of elements between consecutive tile origins along each axis.

        Defaults to :attr:`tile_shape` when not explicitly provided.
        If tile_shape is (), traversal_steps is (1,) * tiled view's rank.

        Returns:
            tuple[const int,...]:
        """

    @tile_stub
    def load(self, index: Shape, *,
             check_bounds: Constant[bool] = True,
             latency: Optional[int] = None,
             allow_tma: Optional[bool] = None) -> Tile:
        """Loads a tile from the |tiled view| at the given tile `index`.

        The returned tile has shape :attr:`tile_shape`.

        For a tile that partially extends beyond the tiled view boundaries, out-of-bound elements
        are filled according to the view's padding mode.
        If the tile lies entirely outside the tiled view, the behavior is undefined.

        Args:
            index (tuple[int,...]): An index in the |tiled view|'s tile space.
            check_bounds (const bool): Whether to bounds-check the tile against the view
                boundaries. When ``False``, the tile is assumed to stay fully within bounds and the
                out-of-bounds check is skipped, producing a faster load; violating this assumption
                is undefined behavior. Defaults to ``True``. Setting it to ``False`` requires
                tileiras 13.4+.
            latency (const int): A hint indicating how heavy DRAM traffic will be. It shall be an
                integer between 1 (low) and 10 (high). By default, the compiler will infer the
                latency.
            allow_tma (const bool): If False, the load will not use TMA. By default, TMA is
                allowed.

        Returns:
            Tile:

        Examples:

            .. testcode::
                :template: setup_only.py

                @ct.kernel
                def kernel(x):
                    tv = x.tiled_view(4)
                    tile = tv.load(0)
                    print(tile)

                x = torch.arange(8, device='cuda:0')
                ct.launch(stream, (1,), kernel, (x,))

            .. testoutput::

                [0, 1, 2, 3]
        """

    @tile_stub
    def store(self, index: Shape, tile: Tile, *,
              check_bounds: Constant[bool] = True,
              latency: Optional[int] = None,
              allow_tma: Optional[bool] = None) -> None:
        """Stores a `tile` into the |tiled view| at the given tile `index`.

        The `tile`'s shape must be broadcastable to :attr:`tile_shape`.
        If the `tile`'s dtype differs from the view's dtype, an implicit cast is performed.

        For a tile that partially extends beyond the tiled view boundaries, out-of-bound elements
        are ignored.
        If the tile lies entirely outside the tiled view, the behavior is undefined.

        Args:
            index (tuple[int,...]): An index in the |tiled view|'s tile space.
            tile (Tile): The tile to store.
            check_bounds (const bool): Whether to bounds-check the tile against the view
                boundaries. When ``False``, the tile is assumed to stay fully within bounds and the
                out-of-bounds check is skipped, producing a faster store; violating this assumption
                is undefined behavior. Defaults to ``True``. Setting it to ``False`` requires
                tileiras 13.4+.
            latency (const int): A hint indicating how heavy DRAM traffic will be. It shall be an
                integer between 1 (low) and 10 (high). By default, the compiler will infer the
                latency.
            allow_tma (const bool): If False, the store will not use TMA. By default, TMA is
                allowed.

        Examples:

            .. testcode::
                :template: setup_only.py

                @ct.kernel
                def kernel(x):
                    tv = x.tiled_view(4)
                    tile = ct.full((4,), 99, dtype=ct.int32)
                    tv.store(0, tile)

                x = torch.zeros(8, dtype=torch.int32, device='cuda:0')
                ct.launch(stream, (1,), kernel, (x,))
                print(x.tolist())

            .. testoutput::

                [99, 99, 99, 99, 0, 0, 0, 0]
        """

    @_doc_tv_atomic_store_rmw_op(testoutput=(0 + 1))
    @tile_stub
    def atomic_store_add(self, index: Shape, update: Tile, /) -> None:
        """Atomically adds `update` to the |tiled view| at the given tile `index`.

        If `update`'s dtype differs from the view's dtype, an implicit cast is
        performed.
        """

    @_doc_tv_atomic_store_rmw_op(testoutput=max(0, 1))
    @tile_stub
    def atomic_store_max(self, index: Shape, update: Tile, /) -> None:
        """Atomically applies element-wise maximum with update to the |tiled view|
        at the given tile `index`.

        If `update`'s dtype differs from the view's dtype, an implicit cast is
        performed.
        """

    @_doc_tv_atomic_store_rmw_op(testoutput=min(0, 1))
    @tile_stub
    def atomic_store_min(self, index: Shape, update: Tile, /) -> None:
        """Atomically applies element-wise minimum with update to the |tiled view|
        at the given tile `index`.

        If `update`'s dtype differs from the view's dtype, an implicit cast is
        performed.
        """

    @_doc_tv_atomic_store_rmw_op(testoutput=(0 & 1))
    @tile_stub
    def atomic_store_and(self, index: Shape, update: Tile, /) -> None:
        """Atomically applies bitwise AND of `update` to the |tiled view| at the given tile `index`.

        `update`'s dtype must exactly match the view's dtype; no implicit cast is
        performed.
        """

    @_doc_tv_atomic_store_rmw_op(testoutput=(0 | 1))
    @tile_stub
    def atomic_store_or(self, index: Shape, update: Tile, /) -> None:
        """Atomically applies bitwise OR of `update` to the |tiled view| at the given tile `index`.

        `update`'s dtype must exactly match the view's dtype; no implicit cast is
        performed.
        """

    @_doc_tv_atomic_store_rmw_op(testoutput=(0 ^ 1))
    @tile_stub
    def atomic_store_xor(self, index: Shape, update: Tile, /) -> None:
        """Atomically applies bitwise XOR of `update` to the |tiled view| at the given tile `index`.

        `update`'s dtype must exactly match the view's dtype; no implicit cast is
        performed.
        """


class Slice:
    """A start + length index for array dimensions.

    Used as a dense-dimension entry in :func:`load_advanced_indexing` and
    :func:`store_advanced_indexing`.  ``start`` is an integer giving the
    element-space start offset along this dimension; ``length`` is the
    tile size, and must be a power of two and must be a
    compile-time constant at the :func:`load_advanced_indexing`/:func:`store_advanced_indexing`
    call site.

    Args:
        start: Integer element-space start offset.
        length: Length in elements.
    """

    @tile_stub
    def __init__(self, start, length, /):
        pass  # implemented via @impl(ct.Slice) in ops.py


###############################################################################
# Constantness Hints


class ConstantAnnotation:
    """
    A ``typing.Annotated`` metadata class indicating that an object shall be |constant embedded|.

    If an object of this class is passed as a metadata argument to a ``typing.Annotated`` type hint
    on a parameter, then the parameter shall be a constant embedded.
    """
    def __repr__(self):
        return "ConstantAnnotation()"


T = TypeVar("T")
Constant = Annotated[T, ConstantAnnotation()]
Constant.__doc__ = """A type hint indicating that a value shall be |constant embedded|.
It can be used either with (``Constant[int]``) or without (``Constant``, meaning a constant of any
type) an underlying type hint.
"""


###############################################################################
# Type Annotations


@dataclass(frozen=True, kw_only=True)
class ArrayAnnotation:
    """A ``typing.Annotated`` metadata class for array parameters.

    Attributes:
        index_dtype: Data type for shape and stride values. Must be ``int32`` or
            ``int64``. Use ``int64`` to enable support for tensors whose shape or
            stride values exceed the range of a 32-bit integer.
        static_shape_dims: Shape dimensions to specialize to their launch-time values,
            making them compile-time constants inside the kernel.
        static_stride_dims: Stride dimensions to specialize to their launch-time values,
            making them compile-time constants inside the kernel. This is the sole source
            of static strides for the array: once any dimension is listed, the dispatcher
            stops inferring ``stride == 1`` for *every* dimension of it, so list the
            contiguous dimension explicitly to keep it a compile-time constant.

    Example::

        @ct.kernel
        def my_kernel(
            x: Annotated[ct.Array, ct.ArrayAnnotation(static_shape_dims=(0,))],
            y: Annotated[ct.Array, ct.ArrayAnnotation(static_shape_dims=(0, -1))],
            z: Annotated[ct.Array, ct.ArrayAnnotation(static_stride_dims=(0, -1))],
        ):
            # x.shape[0] is a compile-time constant
            # y.shape[0] and y.shape[-1] are compile-time constants
            # z.strides[0] and z.strides[-1] are compile-time constants
            ...

        # Reusable alias combining int64 indexing with a static dimension:
        BigStaticDim0 = Annotated[
            ct.Array, ct.ArrayAnnotation(index_dtype=ct.int64, static_shape_dims=(0,))
        ]
    """
    index_dtype: DType = int32
    static_shape_dims: tuple[int, ...] = ()
    static_stride_dims: tuple[int, ...] = ()

    def __post_init__(self):
        if self.index_dtype not in (int32, int64):
            raise ValueError(f"`index_dtype` must be int32 or int64, got {self.index_dtype}")
        for field_name in ("static_shape_dims", "static_stride_dims"):
            dims = getattr(self, field_name)
            if not isinstance(dims, tuple):
                raise TypeError(f"`{field_name}` must be a tuple of integers")
            for i, dim in enumerate(dims):
                if isinstance(dim, bool) or not isinstance(dim, int):
                    raise TypeError(
                        f"Element #{i} of `{field_name}` must be int, got {dim}")


@dataclass(frozen=True, kw_only=True)
class ScalarAnnotation:
    """A ``typing.Annotated`` metadata class for scalar parameters.

    Attributes:
        dtype: Data type of the scalar. Must be ``int32`` or ``int64``.
    """
    dtype: DType

    def __post_init__(self):
        if self.dtype not in (int32, int64):
            raise ValueError(f"`dtype` must be int32 or int64, got {self.dtype}")


@dataclass(frozen=True, kw_only=True)
class ListAnnotation:
    """A ``typing.Annotated`` metadata class for list parameters.

    Attributes:
        element: Annotation for the list's element type. Must be an
            :class:`ArrayAnnotation` or an ``Annotated`` type whose metadata
            contains an :class:`ArrayAnnotation` (e.g. :data:`IndexedWithInt64`).
    """
    element: Any

    def __post_init__(self):
        element = self.element
        if get_origin(element) is Annotated:
            array_anns = [m for m in element.__metadata__ if isinstance(m, ArrayAnnotation)]
            if not array_anns:
                raise TypeError(
                    f"`element` must contain an ArrayAnnotation,"
                    f" but no ArrayAnnotation found in {element!r}")
            if len(array_anns) > 1:
                raise TypeError(
                    f"`element` must contain exactly one ArrayAnnotation,"
                    f" but found multiple in {element!r}: {array_anns!r}")
            element = array_anns[0]
            object.__setattr__(self, 'element', element)
        if not isinstance(element, ArrayAnnotation):
            raise TypeError(
                f"`element` must be an ArrayAnnotation,"
                f" got {type(element).__name__}")


IndexedWithInt64 = Annotated[T, ArrayAnnotation(index_dtype=int64)]
IndexedWithInt64.__doc__ = """A type hint indicating that an array uses i64 for shape and stride.

Example::

    @ct.kernel
    def my_kernel(big: ct.IndexedWithInt64, small):
        # big.shape[i] is i64, small.shape[i] is i32
        ...
"""


ScalarInt64 = Annotated[T, ScalarAnnotation(dtype=int64)]
ScalarInt64.__doc__ = """A type hint indicating that a scalar integer parameter uses int64.

By default, integer kernel parameters are inferred as int32. Use this annotation to
force int64 inference for parameters that need the wider range.

Example::

    @ct.kernel
    def my_kernel(small_int, large_int: ct.ScalarInt64):
        # small_int is inferred as int32
        # large_int is inferred as int64
        ...
"""


###############################################################################
# Operations


@tile_stub
def bid(axis) -> int:
    """Gets the index of current block.

    Args:
        axis (const int): The axis of the block index space. Possible values are 0, 1, 2.

    Returns:
        int32:

    Examples:

        .. testcode::
            :template: kernel_wrapper.py

            bidx = ct.bid(0)
            bidy = ct.bid(1)
            bidz = ct.bid(2)
            print(f"Hello from block ({bidx}, {bidy}, {bidz})")

        .. testoutput::

            Hello from block (0, 0, 0)
    """


@tile_stub
def num_blocks(axis) -> int:
    """Gets the number of blocks along the axis.

    Args:
        axis (const int): The axis of the block index space. Possible values are 0, 1, 2.

    Returns:
        int32:

    Examples:

        .. testcode::
            :template: setup_only.py

            @ct.kernel
            def kernel():
                bidx = ct.bid(0)
                bidy = ct.bid(1)
                bidz = ct.bid(2)
                nx = ct.num_blocks(0)
                ny = ct.num_blocks(1)
                nz = ct.num_blocks(2)
                master_block = (bidx == 0 and bidy == 0 and bidz == 0)
                if master_block:
                    print(f"Number of tile blocks: {(nx, ny, nz)}")

            ct.launch(stream, (2, 3, 4), kernel, ())

        .. testoutput::

            Number of tile blocks: (2, 3, 4)
    """


@tile_stub
def num_tiles(array: Array, /,
              axis: int,
              shape: Constant[Shape],
              order: Constant[Order] = "C") -> int:
    """Gets the number of tiles in the |tile space| of the array along the `axis`.

    Args:
        array (Array): An array object on a cuda device.
        axis (const int): The axis of the tile partition space to get the dim size.
        shape (const int...): A sequence of const integers definining the shape of the tile.
        order ("C" or "F", or tuple[const int,...]): Order of axis mapping. See :py:func:`load`.

    Returns:
        int32

    Examples:

        .. testcode::
            :template: setup_only.py

            @ct.kernel
            def kernel(x):
                tile_shape = (4, 8)
                num_tiles_row = ct.num_tiles(x, 0, shape=tile_shape)
                num_tiles_col = ct.num_tiles(x, 1, shape=tile_shape)
                print(f"The tile space has {num_tiles_row} rows and {num_tiles_col} columns.")

            x = torch.empty(42, 64, device='cuda:0')
            ct.launch(stream, (1,), kernel, (x,))

        .. testoutput::

            The tile space has 11 rows and 8 columns.
    """


@tile_stub
def assume_divisible_by(x: Scalar, divisor: int) -> Scalar:
    """Declares that ``x`` is divisible by ``divisor``.

    The caller is responsible for the correctness of the claim;
    behavior is undefined if ``x`` is not actually divisible by
    ``divisor`` at runtime.

    Args:
        x: An integer scalar.
        divisor (const int): The assumed divisor. Must be a positive integer constant.

    Returns:
        An integer scalar. ``x`` value unchanged.

    Examples:

        .. testcode::
            :template: kernel_wrapper.py

            n = ct.bid(0) + 128
            n = ct.assume_divisible_by(n, 128)
            print(n)

        .. testoutput::

            128
    """


@tile_stub
def load(array: Array, /,
         index: Shape,
         shape: Constant[Shape], *,
         order: Constant[Order] = "C",
         padding_mode: PaddingMode = PaddingMode.UNDETERMINED,
         check_bounds: Constant[bool] = True,
         latency: Optional[int] = None,
         allow_tma: Optional[bool] = None,
         memory_order: MemoryOrder = MemoryOrder.WEAK,
         memory_scope: MemoryScope = MemoryScope.NONE) -> Tile:
    """Loads a tile from the `array` which is partitioned into a |tile space|.

    The |tile space| is the result of partitioning the `array` into a grid of equally
    sized tiles specified by `shape`.

    For example, partitoning a 2D `array` of shape ``(M, N)`` using tile shape
    ``(tm, tn)`` results in a 2D tile space of size ``(cdiv(M, tm), cdiv(N, tn))``.
    An index into this tile space using index ``(i, j)`` produces a tile of size ``(tm, tn)``::

        t = ct.load(array, (i, j), (tm, tn))  # `t` has shape (tm, tn)

    The result tile `t` will be computed according to ::

        t[x, y] = array[i * tm + x, j * tn + y]  (for all 0<=x<tm, 0<=y<tn)

    For a tile that partially extends beyond the array boundaries, out-of-bound elements
    are filled according to `padding_mode`.
    If the tile lies entirely outside the array, the behavior is undefined.

    `order` is used to map the tile axis to the array axis. The transposed example of the above call
    to `load` would be::

        ct.load(array, (j, i), shape=(tn, tm), order=(1, 0))

    The result tile `t` will be computed according to ::

        t[y, x] = array[i * tm + x, j * tn + y]



    Args:
        array (Array): The |array| to load from.
        index (tuple[int,...]): An index in the |tile space| of ``shape`` from ``array``.
        shape (tuple[const int,...]): A tuple of const integers definining the shape of the tile.
        order ("C" or "F", or tuple[const int,...]): Permutation applied to array axes before the
            logical |tile space| is constructed. Can be specified either as a tuple of constants,
            or as one of the two special string literal values:

            * "C" is an alias for ``(0, 1, 2, ...)``, i.e. no permutation applied;
            * "F" is an alias for ``(..., 2, 1, 0)``, i.e. axis order is reversed.

        padding_mode (PaddingMode): The value used to pad the tile when it extends beyond the array
            boundaries. By default, the padding value is undetermined.
        check_bounds (const bool): Whether to bounds-check the tile against the array boundaries.
            When ``False``, the tile is assumed to stay fully within bounds and the out-of-bounds
            check is skipped, producing a faster load; violating this assumption is undefined
            behavior. Since no out-of-bound elements can occur in this case, ``padding_mode`` is
            ignored. Defaults to ``True``. Setting it to ``False`` requires tileiras 13.4+.
        latency (const int): A hint indicating how heavy DRAM traffic will be. It shall be an
            integer between 1 (low) and 10 (high). By default, the compiler will infer the latency.
        allow_tma (const bool): If False, the load will not use TMA. By default, TMA is allowed.
        memory_order (MemoryOrder): Memory ordering semantics for the load.
            Defaults to ``MemoryOrder.WEAK``. Valid values: ``WEAK``, ``RELAXED``, ``ACQUIRE``.
        memory_scope (MemoryScope): The scope of threads that participate in memory
            ordering. Only meaningful when ``memory_order`` is not ``WEAK``.

    Returns:
        Tile:

    Examples:

        Load from an 1D array.

        .. testcode::
            :template: setup_only.py

            @ct.kernel
            def kernel(x):
                zero_pad = ct.PaddingMode.ZERO
                print(ct.load(x, (0,), shape=4))
                print(ct.load(x, (1,), shape=4))
                print(ct.load(x, (2,), shape=4, padding_mode=zero_pad))

            x = torch.arange(10, device='cuda:0')
            ct.launch(stream, (1,), kernel, (x,))

        .. testoutput::

            [0, 1, 2, 3]
            [4, 5, 6, 7]
            [8, 9, 0, 0]

        Load from a 2D array in transposed order.

        .. testcode::
            :template: setup_only.py

            @ct.kernel
            def kernel(x):
                print(ct.load(x, (0, 0), shape=(1, 4), order='F'))
                print(ct.load(x, (1, 0), shape=(1, 4), order='F'))
                print(ct.load(x, (2, 0), shape=(1, 4), order='F'))
                print(ct.load(x, (3, 0), shape=(1, 4), order='F'))

            x = torch.arange(16, device='cuda:0').reshape(4, 4)
            ct.launch(stream, (1,), kernel, (x,))

        .. testoutput::

            [[0, 4, 8, 12]]
            [[1, 5, 9, 13]]
            [[2, 6, 10, 14]]
            [[3, 7, 11, 15]]

        Load from a 3D array with last 2 axes transposed.

        .. testcode::
            :template: setup_only.py

            @ct.kernel
            def kernel(x):
                print(ct.load(x, (0, 0, 0), shape=(1, 2, 2), order=(0, 2, 1)))
                print(ct.load(x, (1, 0, 0), shape=(1, 2, 2), order=(0, 2, 1)))

            x = torch.arange(8, device='cuda:0').reshape(2, 2, 2)
            ct.launch(stream, (1,), kernel, (x,))

        .. testoutput::

            [[[0, 2], [1, 3]]]
            [[[4, 6], [5, 7]]]

        Load a single scalar.

        .. testcode::
            :template: setup_only.py

            @ct.kernel
            def kernel(x):
                for i in range(10):
                    tile = ct.load(x, (i,), shape=())
                    print(tile, end=" ")
                print()

            x = torch.arange(10, device='cuda:0')
            ct.launch(stream, (1,), kernel, (x,))

        .. testoutput::
            :options: +NORMALIZE_WHITESPACE

            0 1 2 3 4 5 6 7 8 9

    .. seealso::
        - :py:func:`store`
        - :py:func:`gather`
        - |Tile space|
    """


@tile_stub
def store(array: Array, /,
          index: Shape,
          tile: TileOrScalar, *,
          order: Constant[Order] = "C",
          check_bounds: Constant[bool] = True,
          latency: Optional[int] = None,
          allow_tma: Optional[bool] = None,
          memory_order: MemoryOrder = MemoryOrder.WEAK,
          memory_scope: MemoryScope = MemoryScope.NONE) -> None:
    """Stores a `tile` value into the `array` at the `index` of its |tile space|.

    The |tile space| is the result of partitioning the `array` into a grid of tiles
    with equal size defined by the shape of the `tile`.

    For example, given a tile `t` of shape ``(tm, tn)`` and array of shape ``(M, N)``::

        # tile `t` has shape (tm, tn)
        ct.store(array, (i, j), t)

    The above call to `store` will store elements according to::

        array[i * tm + x, i * tn + y] = t[x, y]  (for 0<=x<tm, 0<=y<tn)

    For a tile that partially extends beyond the array boundaries, out-of-bound elements
    are ignored.
    If the tile lies entirely outside the array, the behavior is undefined.

    Args:
        array (Array): The |array| to store to.
        index (tuple[int,...]): An index in the |tile space| of ``array``.
            ``shape`` is inferred from the ``tile`` argument.
        tile (Tile): The |tile| to store. The rank of the tile must match rank of the array,
            unless it is a scalar or 0d tile.
        order ("C" or "F", or tuple[const int,...]): Order of axis mapping. See :py:func:`load`.
        check_bounds (const bool): Whether to bounds-check the tile against the array boundaries.
            When ``False``, the tile is assumed to stay fully within bounds and the out-of-bounds
            check is skipped, producing a faster store; violating this assumption is undefined
            behavior. Defaults to ``True``. Setting it to ``False`` requires tileiras 13.4+.
        latency (int, optional): A hint indicating how heavy DRAM traffic will be. It shall be an
            integer between 1 (low) and 10 (high). By default, the compiler will infer the latency.
        allow_tma (bool, optional): If False, the store will not use TMA.
            By default, TMA is allowed.
        memory_order (MemoryOrder): Memory ordering semantics for the store.
            Defaults to ``MemoryOrder.WEAK``. Valid values: ``WEAK``, ``RELAXED``, ``RELEASE``.
        memory_scope (MemoryScope): The scope of threads that participate in memory
            ordering. Only meaningful when ``memory_order`` is not ``WEAK``.

    Examples:

        Store into 1D array, partial out of bound store is ignored.

        .. testcode::
            :template: setup_only.py

            @ct.kernel
            def kernel(x):
                tile = ct.ones((4,), dtype=x.dtype)
                ct.store(x, (0,), tile)
                ct.store(x, (1,), tile * 2)

            x = torch.zeros(6, dtype=torch.int32, device='cuda:0')
            ct.launch(stream, (1,), kernel, (x,))
            print(x.tolist())

        .. testoutput::

            [1, 1, 1, 1, 2, 2]

        When storing with a scalar (0d tile), it is broadcasted to the rank of the array.

        .. testcode::
            :template: setup_only.py

            @ct.kernel
            def kernel(x):
                ct.store(x, (0, 0), tile=0)
                ct.store(x, (0, 1), tile=1)
                ct.store(x, (1, 0), tile=2)
                ct.store(x, (1, 1), tile=3)

            x = torch.zeros(4, dtype=torch.int32, device='cuda:0').reshape(2, 2)
            ct.launch(stream, (1,), kernel, (x,))
            print(x.tolist())

        .. testoutput::

            [[0, 1], [2, 3]]

    .. seealso::
        - :py:func:`load`
        - :py:func:`scatter`
        - |Tile space|
    """


@tile_stub
def multicast_store(array: MulticastArray, index: Shape, tile: TileOrScalar, /, *,
                    check_bounds: Constant[bool] = True,
                    memory_order: MemoryOrder = MemoryOrder.RELAXED) -> None:
    """Stores a `tile` into every GPU's copy of the multicast `array` at the given
    tile `index`.

    This function does not return a value.

    The |tile space| is the result of partitioning `array` into tiles of `tile`'s shape.
    `tile`'s rank must match the array's, unless it is a scalar or 0d tile.
    If `tile`'s dtype differs from the multicast array's dtype, an implicit cast is performed.

    For a tile that partially extends beyond the array boundaries,
    out-of-bound elements are ignored.
    If the tile lies entirely outside the array, the behavior is undefined.

    The operation uses memory scope ``MemoryScope.SYS``.

    Args:
        array (MulticastArray): The multicast array to store to.
        index (tuple[int,...]): An index in the |tile space| of ``array``.
        tile (Tile): The tile to store.
        check_bounds (const bool): Whether to bounds-check the tile against the array boundaries.
            When ``False``, the tile is assumed to stay fully within bounds and the out-of-bounds
            check is skipped; violating this assumption is undefined behavior. Defaults to ``True``.
        memory_order (MemoryOrder): ``RELAXED`` or ``RELEASE``.

    Examples:

        Every rank stores `rank + 1` into its own row, so every rank's copy ends up holding
        every row:

        .. testcode::
            :template: torchrun.py
            :torchrun:
            :skipif: not supports_multicast_ops()

            @ct.kernel
            def kernel(X, rank, TILE: ct.Constant[int]):
                ct.multicast_store(X, (rank, ct.bid(0)), ct.full((1, TILE), rank + 1, X.dtype))

            group = dist.group.WORLD
            rank, n = dist.get_rank(), dist.get_world_size()
            x = symm_mem.empty((n, 16), dtype=torch.int32, device="cuda")
            symm_mem.rendezvous(x, group)

            X = ct.multicast_array_from_torch_symmetric_memory(x, group.group_name)
            ct.launch(torch.cuda.current_stream(), (4,), kernel, (X, rank, 4))
            torch.cuda.synchronize()
            dist.barrier()  # Every rank's store has landed.

            rows = torch.arange(1, n + 1, dtype=torch.int32, device="cuda")
            torch.testing.assert_close(x, rows[:, None].expand(n, 16))
    """


def _doc_multicast_atomic_store_rmw_op(*, init: str, value: str, expected: str):
    # The example's initial value and expected result are expressions of the rank count
    # `n`, and each rank's update of its `rank`.
    def decorator(f):
        op_name = f.__name__
        f.__doc__ += f"""
    This function does not return a value.

    For each individual element, the operation is performed atomically,
    but the operation as a whole is not atomic, and the order of individual
    writes is unspecified.

    The |tile space| is the result of partitioning `array` into tiles of `update`'s shape.
    `update`'s rank must match the array's, unless it is a scalar or 0d tile.

    For a tile that partially extends beyond the array boundaries,
    out-of-bound elements are ignored.
    If the tile lies entirely outside the array, the behavior is undefined.

    The operation uses memory scope ``MemoryScope.SYS``.

    Args:
        array (MulticastArray): The multicast array to update.
        index (tuple[int,...]): An index in the |tile space| of ``array``.
        update (Tile): The update values.
        check_bounds (const bool): Whether to bounds-check the tile against the array boundaries.
            When ``False``, the tile is assumed to stay fully within bounds and the out-of-bounds
            check is skipped; violating this assumption is undefined behavior. Defaults to ``True``.
        memory_order (MemoryOrder): ``RELAXED`` or ``RELEASE``.

    Examples:

        Every rank updates the whole array with a value that depends on its rank, so every
        rank's copy ends up holding the combined result:

        .. testcode::
            :template: torchrun.py
            :torchrun:
            :skipif: not supports_multicast_ops()

            @ct.kernel
            def kernel(X, value, TILE: ct.Constant[int]):
                ct.{op_name}(X, (ct.bid(0),), ct.full((TILE,), value, X.dtype))

            group = dist.group.WORLD
            rank, n = dist.get_rank(), dist.get_world_size()
            x = symm_mem.empty(16, dtype=torch.int32, device="cuda")
            symm_mem.rendezvous(x, group)
            x.fill_({init})
            torch.cuda.synchronize()
            dist.barrier()  # Every copy is initialized before any rank updates it.

            X = ct.multicast_array_from_torch_symmetric_memory(x, group.group_name)
            ct.launch(torch.cuda.current_stream(), (4,), kernel, (X, {value}, 4))
            torch.cuda.synchronize()
            dist.barrier()  # Every rank's update has landed.

            torch.testing.assert_close(x, torch.full_like(x, {expected}))
"""
        return f
    return decorator


@_doc_multicast_atomic_store_rmw_op(init="0", value="rank + 1", expected="n * (n + 1) // 2")
@tile_stub
def multicast_atomic_store_add(array: MulticastArray, index: Shape, update: TileOrScalar, /, *,
                               check_bounds: Constant[bool] = True,
                               memory_order: MemoryOrder = MemoryOrder.RELAXED) -> None:
    """Atomically adds `update` to every GPU's copy of the multicast `array` at the given
    tile `index`.

    If `update`'s dtype differs from the multicast array's dtype, an implicit cast is performed.
    """


@_doc_multicast_atomic_store_rmw_op(init="0", value="rank + 1", expected="n")
@tile_stub
def multicast_atomic_store_max(array: MulticastArray, index: Shape, update: TileOrScalar, /, *,
                               check_bounds: Constant[bool] = True,
                               memory_order: MemoryOrder = MemoryOrder.RELAXED) -> None:
    """Atomically applies element-wise maximum with `update` to every GPU's copy of the
    multicast `array` at the given tile `index`.

    If `update`'s dtype differs from the multicast array's dtype, an implicit cast is performed.
    """


@_doc_multicast_atomic_store_rmw_op(init="n + 1", value="rank + 1", expected="1")
@tile_stub
def multicast_atomic_store_min(array: MulticastArray, index: Shape, update: TileOrScalar, /, *,
                               check_bounds: Constant[bool] = True,
                               memory_order: MemoryOrder = MemoryOrder.RELAXED) -> None:
    """Atomically applies element-wise minimum with `update` to every GPU's copy of the
    multicast `array` at the given tile `index`.

    If `update`'s dtype differs from the multicast array's dtype, an implicit cast is performed.
    """


@_doc_multicast_atomic_store_rmw_op(init="2**n - 1", value="~(1 << rank)", expected="0")
@tile_stub
def multicast_atomic_store_and(array: MulticastArray, index: Shape, update: TileOrScalar, /, *,
                               check_bounds: Constant[bool] = True,
                               memory_order: MemoryOrder = MemoryOrder.RELAXED) -> None:
    """Atomically applies bitwise AND of `update` to every GPU's copy of the multicast `array`
    at the given tile `index`.

    `update`'s dtype must exactly match the multicast array's dtype; no implicit cast is performed.
    """


@_doc_multicast_atomic_store_rmw_op(init="0", value="1 << rank", expected="2**n - 1")
@tile_stub
def multicast_atomic_store_or(array: MulticastArray, index: Shape, update: TileOrScalar, /, *,
                              check_bounds: Constant[bool] = True,
                              memory_order: MemoryOrder = MemoryOrder.RELAXED) -> None:
    """Atomically applies bitwise OR of `update` to every GPU's copy of the multicast `array`
    at the given tile `index`.

    `update`'s dtype must exactly match the multicast array's dtype; no implicit cast is performed.
    """


@_doc_multicast_atomic_store_rmw_op(init="2**n - 1", value="1 << rank", expected="0")
@tile_stub
def multicast_atomic_store_xor(array: MulticastArray, index: Shape, update: TileOrScalar, /, *,
                               check_bounds: Constant[bool] = True,
                               memory_order: MemoryOrder = MemoryOrder.RELAXED) -> None:
    """Atomically applies bitwise XOR of `update` to every GPU's copy of the multicast `array`
    at the given tile `index`.

    `update`'s dtype must exactly match the multicast array's dtype; no implicit cast is performed.
    """


@tile_stub
def load_advanced_indexing(array: Array, indices, /, *,
                           padding_mode: PaddingMode = PaddingMode.UNDETERMINED,
                           latency: Optional[int] = None,
                           allow_tma: Optional[bool] = None) -> Tile:
    """Loads a tile from non-contiguous slices of `array`.

    ``indices`` is a tuple of length ``array.ndim``.  Exactly one entry must
    be a 1-D integer :class:`Tile` (the *sparse dim*); every other entry must
    be a :class:`Slice` ``(start, length)`` where ``start`` is a runtime
    element-space offset and ``length`` is a compile-time power-of-two tile
    size.

    The sparse-dim tile contains element-space indices — each value selects
    one slice of the array along that dimension.  Each dense-dim
    :class:`Slice` describes a contiguous range ``[start, start + length)``.
    The resulting tile has shape ``(len_0, ..., len_{n-1})`` where ``len_i``
    is the index-tile length for the sparse dim or ``Slice.length`` for dense
    dims.

    If the tile lies entirely outside the tiled view, the behavior is undefined.

    Args:
        array (Array): Array to load from.
        indices (tuple): Length must equal ``array.ndim``.  Exactly one entry
            is a 1-D integer :class:`Tile` (sparse dim); the rest are
            :class:`Slice` objects (dense dims).
        padding_mode (PaddingMode): Fill value for OOB elements on both
            sparse and dense dims. Defaults to ``UNDETERMINED``.
        latency (int, optional): DRAM traffic hint (1 = low, 10 = high).
        allow_tma (bool, optional): If ``False``, TMA will not be used.

    Returns:
        Tile: Shape ``(len_0, ..., len_{n-1})`` — sparse dim length equals the
        index-tile length; dense dim lengths equal the corresponding
        ``Slice.length`` values.

    Examples:

        .. testcode::
            :template: setup_only.py

            @ct.kernel
            def kernel(x, y, col_start):
                row_indices = ct.arange(4, dtype=ct.int32)
                tile = ct.load_advanced_indexing(x, (row_indices, ct.Slice(col_start, 4)),
                                        padding_mode=ct.PaddingMode.ZERO)
                ct.store(y, (0, 0), tile)

            x = torch.arange(64, device='cuda:0', dtype=torch.int32).reshape(8, 8)
            y = torch.zeros(4, 4, device='cuda:0', dtype=torch.int32)
            ct.launch(stream, (1,), kernel, (x, y, 2))
            print(y.tolist())

        .. testoutput::

            [[2, 3, 4, 5], [10, 11, 12, 13], [18, 19, 20, 21], [26, 27, 28, 29]]

    .. seealso::
        - :func:`store_advanced_indexing`
    """


@tile_stub
def store_advanced_indexing(array: Array, indices, tile: TileOrScalar, /, *,
                            latency: Optional[int] = None,
                            allow_tma: Optional[bool] = None) -> None:
    """Stores a `tile` into non-contiguous slices of `array`.

    Uses the same ``indices`` convention as :func:`load_advanced_indexing` — exactly
    one entry is a 1-D integer :class:`Tile` (sparse dim) and the rest are
    :class:`Slice` objects (dense dims).
    The tile's shape must exactly match the shape implied by the indices.

    If the tile lies entirely outside the tiled view, the behavior is undefined.

    Args:
        array (Array): Array to store into.
        indices (tuple): Same convention as :func:`load_advanced_indexing`.
        tile (Tile): Tile to store. Shape must exactly match the shape
            implied by ``indices``.
        latency (int, optional): DRAM traffic hint (1 = low, 10 = high).
        allow_tma (bool, optional): If ``False``, TMA will not be used.

    Examples:

        .. testcode::
            :template: setup_only.py

            @ct.kernel
            def kernel(y):
                row_indices = ct.arange(4, dtype=ct.int32) + 1
                tile = ct.full((4, 4), 1, dtype=y.dtype)
                ct.store_advanced_indexing(y, (row_indices, ct.Slice(0, 4)), tile)

            y = torch.zeros(6, 4, device='cuda:0', dtype=torch.int32)
            ct.launch(stream, (1,), kernel, (y,))
            print(y.tolist())

        .. testoutput::

            [[0, 0, 0, 0], [1, 1, 1, 1], [1, 1, 1, 1], [1, 1, 1, 1], [1, 1, 1, 1], [0, 0, 0, 0]]

    .. seealso::
        - :func:`load_advanced_indexing`
    """


@tile_stub
def gather(array, indices, /, *, mask=None, padding_value=0, check_bounds=True,
           latency=None) -> Tile:
    """
    Loads a tile from the `array` elements specified by `indices`.

    `indices` must be a tuple whose length equals the `array` rank.
    All elements of this tuple must be integer tiles or scalars of the same shape,
    or different shapes that are broadcastable to a common shape.

    The result shape will be the same as the broadcasted shape of indices.

    For example, consider a 2-dimensional array. In this case, indices must be a tuple
    of length 2. Suppose that ``ind0`` and ``ind1`` are integer tiles
    of shapes ``(M, N, 1)`` and ``(M, 1, K)``.
    Then the result tile will have the broadcasted shape ``(M, N, K)``::

        t = ct.gather(array, (ind0, ind1))   # `t` has shape (M, N, K)

    The result tile `t` will be computed according to ::

        t[i, j, k] = array[ind0[i, j, 0], ind1[i, 0, k]]   (for all 0<=i<M, 0<=j<N, 0<=k<K)

    If the array is 1-dimensional, `indices` can be passed as a tile rather than a tuple.
    This is a convenience notation that is strictly equivalent to passing a tuple of length 1::

        ct.gather(array, ind0)   # equivalent to ct.gather(array, (ind0,))

    A custom boolean `mask` can be provided to control which elements are loaded.
    The mask must be a scalar or a tile whose shape is broadcastable to the common shape
    of indices. Where the mask is ``False``, `padding_value` is returned instead of loading
    from the array.

    `gather()` checks that indices are within the bounds of the array. For indices
    that are out of bounds, `padding_value` will be returned (zero by default).
    It must be a scalar or a tile whose shape is broadcastable to the common shape of indices.

    If both `mask` and `check_bounds=True` are provided, the effective mask is the logical
    AND of both the custom mask and the bounds-checking mask. This means an element is only
    loaded if both the custom mask is ``True`` AND the index is within bounds.

    To disable bounds checking, set `check_bounds` to ``False``.
    In this mode, the caller is responsible for ensuring that all indices are within the bounds
    of the array, and any out-of-bounds access will result in undefined behavior.

    Negative indices are interpreted as out of bounds, i.e. they don't follow the Python's
    negative index convention.
    """


@tile_stub
def scatter(array, indices, value, /, *, mask=None, check_bounds=True, latency=None):
    """
    Stores a tile `value` into the `array` elements specified by `indices`.

    `indices` must be a tuple whose length equals the `array` rank.
    All elements of this tuple must be integer tiles or scalars of the same shape,
    or different shapes that are broadcastable to a common shape.

    `value` must be a scalar or a tile whose shape is broadcastable to the
    common shape of `indices`.

    For example, consider a 2-dimensional array. In this case, indices must be a tuple
    of length 2. Suppose that ``ind0`` and ``ind1`` are integer tiles
    of shapes ``(M, N, 1)`` and ``(M, 1, K)``, and ``value`` is a tile of shape of ``(N, K)``::

        # ind0: (M, N, 1),  ind1: (M, 1, K),  value: (N, K)
        ct.scatter(array, (ind0, ind1), value)

    The above call to `scatter` will store elements according to ::

        array[ind0[i, j, 0], ind1[i, 0, k]] = value[j, k]

    If the array is 1-dimensional, `indices` can be passed as a tile rather than a tuple.
    This is a convenience notation that is strictly equivalent to passing a tuple of length 1::

        ct.scatter(array, ind0, value)   # equivalent to ct.scatter(array, (ind0,), value)

    A custom boolean `mask` can be provided to control which elements are stored.
    The mask must be a scalar or a tile whose shape is broadcastable to the common shape
    of indices. Where the mask is ``False``, no store occurs.

    `scatter()` checks that indices are within the bounds of the array. For indices
    that are out of bounds, nothing is stored.

    If both `mask` and `check_bounds=True` are provided, the effective mask is the logical
    AND of both the custom mask and the bounds-checking mask. This means an element is only
    stored if both the custom mask is ``True`` AND the index is within bounds.

    To disable bounds checking, set `check_bounds` to ``False``. In this mode, the caller
    is responsible for ensuring that all indices are within the bounds of the array, and
    any out-of-bounds access will result in undefined behavior.
    """


# =========== Atomic ============


@tile_stub
def atomic_cas(array, indices, expected, desired, /, *,
               check_bounds=True,
               memory_order=MemoryOrder.ACQ_REL,
               memory_scope=MemoryScope.DEVICE) -> Tile:
    """Bulk atomic compare-and-swap on array elements with given indices.

    For each specified index, `atomic_cas()` compares the corresponding array element
    to the `expected` value. If it matches, it is then overwritten with the `desired` value;
    otherwise, no update is performed. In either case, the old value of the element is returned.
    For each individual element, the described compare-and-swap operation is performed atomically,
    but the operation as a whole is not atomic, and the order of individual updates is unspecified.

    `atomic_cas()` follows the same convention as :py:func:`gather()` and :py:func:`scatter()`:
    `indices` must be a tuple whose length equals the `array` rank.
    All elements of this tuple must be integer tiles or scalars of the same shape,
    or different shapes that are broadcastable to a common shape.
    If the array is 1-dimensional, `indices` can be passed as a single tile
    rather than a tuple of length 1.

    `expected` and `desired` must be scalars or tiles whose shapes are broadcastable
    to the common shape of `indices`.

    By default, `atomic_cas()` checks that indices are within the bounds of the array.
    For indices that are out of bounds, no operation is performed, and a corresponding `expected`
    value is returned. To disable bounds checking, set `check_bounds` to ``False``.
    In this mode, the caller is responsible for ensuring that all indices are within
    the bounds of the array, and any out-of-bounds access will result in undefined behavior.

    As an example, consider a 2-dimensional array. In this case, indices must be a tuple
    of length 2. Suppose that ``ind0`` and ``ind1`` are integer tiles
    of shapes ``(M, N, 1)`` and ``(M, 1, K)``, and both ``expected`` and ``desrired``
    are tiles of shape of ``(N, K)``::

        # ind0: (M, N, 1),  ind1: (M, 1, K),  expected: (N, K),  desired: (N, K)
        ct.atomic_cas(array, (ind0, ind1), expected, desired)

    The above call to `atomic_cas` will behave similarly to the following pseudocode::

        in parallel, for all (i, j, k) such that 0<=i<M, 0<=j<N, i<=k<K:
            if not check_bounds or (0 <= ind0[i, j, 0] < array.shape[0]
                                    and 0 <= ind1[i, 0, k] < array.shape[1]):
                do atomically:
                    actual = array[ind0[i, j, 0], ind1[i, 0, k]]
                    if actual == expected[j, k]:
                        array[ind0[i, j, 0], ind1[i, 0, k]] = desired[j, k]
                result[i, j, k] = actual
            else:
                result[i, j, k] = expected[j, k]

    Examples:

        .. testcode::
            :template: setup_only.py

            @ct.kernel
            def kernel(x):
                indices = ct.arange(4, dtype=ct.int32)
                expected = ct.full((4,), 0, dtype=ct.int32)
                desired = ct.full((4,), 42, dtype=ct.int32)
                old = ct.atomic_cas(x, indices, expected, desired)
                print(old)

            x = torch.tensor([0, 1, 0, 1], device='cuda:0')
            ct.launch(stream, (1,), kernel, (x,))
            print(x.tolist())

        .. testoutput::

            [0, 1, 0, 1]
            [42, 1, 42, 1]
    """


def _doc_atomic_rmw_op(f):
    op_name = f.__name__
    f.__doc__ += f"""\

    For each individual element, the operation is performed atomically,
    but the operation as a whole is not atomic, and the order of individual writes is unspecified.

    `{op_name}()` follows the same convention as :py:func:`gather()` and :py:func:`scatter()`:
    `indices` must be a tuple whose length equals the `array` rank.
    All elements of this tuple must be integer tiles or scalars of the same shape,
    or different shapes that are broadcastable to a common shape.
    If the array is 1-dimensional, `indices` can be passed as a single tile
    rather than a tuple of length 1.

    `update` must be a scalar or a tile whose shape is broadcastable to the
    common shape of `indices`.

    By default, `{op_name}()` checks that indices are within the bounds of the array.
    For indices that are out of bounds, no operation is performed, and an implementation-defined
    value is returned. To disable bounds checking, set `check_bounds` to ``False``.
    In this mode, the caller is responsible for ensuring that all indices are within
    the bounds of the array, and any out-of-bounds access will result in undefined behavior.

    Examples:

    .. testcode::
        :template: setup_only.py

        @ct.kernel
        def kernel(x):
            indices = ct.arange(4, dtype=ct.int32)
            update = ct.full((4,), 10, dtype=ct.int32)
            old = ct.{op_name}(x, indices, update)
            print(old)

        x = torch.ones(4, dtype=torch.int32, device='cuda:0')
        ct.launch(stream, (1,), kernel, (x,))

    .. testoutput::

        [1, 1, 1, 1]
    """

    return f


@tile_stub
@_doc_atomic_rmw_op
def atomic_xchg(array, indices, update, /, *,
                check_bounds=True,
                memory_order=MemoryOrder.ACQ_REL,
                memory_scope=MemoryScope.DEVICE) -> Tile:
    """Bulk atomic exchange of array elements at given indices.

    For each specified index, `atomic_xchg()` stores the corresponding `update`
    to the array element at that location, and returns the original value of the element
    before the update.
    """


@tile_stub
@_doc_atomic_rmw_op
def atomic_add(array, indices, update, /, *,
               check_bounds=True,
               memory_order=MemoryOrder.ACQ_REL,
               memory_scope=MemoryScope.DEVICE) -> Tile:
    """Bulk atomic post-increment of array elements at given indices.

    For each specified index, `atomic_add()` reads the corresponding array element,
    adds `update` to it, and writes the modified value back to the same location.
    The original value of the element before the update is returned.
    """


@tile_stub
@_doc_atomic_rmw_op
def atomic_max(array, indices, update, /, *,
               check_bounds=True,
               memory_order=MemoryOrder.ACQ_REL,
               memory_scope=MemoryScope.DEVICE) -> TileOrScalar:
    """Bulk atomic maximum value assignment on array elements at given indices.

    For each specified index, `atomic_max()` reads the corresponding array element,
    computes the maximum between its value and the corresponding value of `update`,
    and writes the modified value back to the same location.
    The original value of the element before the update is returned.
    """


@tile_stub
@_doc_atomic_rmw_op
def atomic_min(array, indices, update, /, *,
               check_bounds=True,
               memory_order=MemoryOrder.ACQ_REL,
               memory_scope=MemoryScope.DEVICE) -> TileOrScalar:
    """Bulk atomic minimum value assignment on array elements at given indices.

    For each specified index, `atomic_min()` reads the corresponding array element,
    computes the minimum between its value and the corresponding value of `update`,
    and writes the modified value back to the same location.
    The original value of the element before the update is returned.
    """


@tile_stub
@_doc_atomic_rmw_op
def atomic_and(array, indices, update, /, *,
               check_bounds=True,
               memory_order=MemoryOrder.ACQ_REL,
               memory_scope=MemoryScope.DEVICE) -> TileOrScalar:
    """Bulk atomic AND operation on array elements at given indices.

    For each specified index, `atomic_and()` reads the corresponding array element,
    computes the bitwise AND between its value and the corresponding value of `update`,
    and writes the modified value back to the same location.
    The original value of the element before the update is returned.
    """


@tile_stub
@_doc_atomic_rmw_op
def atomic_or(array, indices, update, /, *,
              check_bounds=True,
              memory_order=MemoryOrder.ACQ_REL,
              memory_scope=MemoryScope.DEVICE) -> Tile:
    """Bulk atomic OR operation on array elements at given indices.

    For each specified index, `atomic_or()` reads the corresponding array element,
    computes the bitwise OR between its value and the corresponding value of `update`,
    and writes the modified value back to the same location.
    The original value of the element before the update is returned.
    """


@tile_stub
@_doc_atomic_rmw_op
def atomic_xor(array, indices, update, /, *,
               check_bounds=True,
               memory_order=MemoryOrder.ACQ_REL,
               memory_scope=MemoryScope.DEVICE) -> Tile:
    """Bulk atomic XOR operation on array elements at given indices.

    For each specified index, `atomic_xor()` reads the corresponding array element,
    computes the bitwise XOR between its value and the corresponding value of `update`,
    and writes the modified value back to the same location.
    The original value of the element before the update is returned.
    """


# ======== Factory ==============


@tile_stub
def arange(size, /, *, dtype, start=0, step=1) -> Tile:
    """Creates a 1-D tile of length ``size`` with values
    ``start, start + step, ..., start + (size - 1) * step``.

    Args:
        size (const int): Size of the tile. Must be a constant integer that is a power of two.
        dtype (DType): Datatype of the tile.
        start: Value of the first element. Defaults to ``0``.
        step: The gap between adjacent values. Defaults to ``1``.

    Returns:
        Tile:

    Examples:

        .. testcode::
            :template: kernel_wrapper.py

            tile_0 = ct.arange(4, dtype=ct.int32)
            print(tile_0)
            tile_1 = ct.arange(8, start=2, dtype=ct.int32)
            print(tile_1)
            tile_2 = ct.arange(4, start=2, step=2, dtype=ct.int32)
            print(tile_2)
            tile_3 = ct.arange(8, start=7, step=-1, dtype=ct.int32)
            print(tile_3)

        .. testoutput::

            [0, 1, 2, 3]
            [2, 3, 4, 5, 6, 7, 8, 9]
            [2, 4, 6, 8]
            [7, 6, 5, 4, 3, 2, 1, 0]
    """


@tile_stub
def full(shape: Shape, fill_value: Scalar, dtype: DType) -> Tile:
    """Creates a tile filled with given value.

    Args:
        shape (tuple[const int,...]):  The shape of the tile.
        fill_value (int | float | bool]): Value for the tile.
        dtype (DType): The |Data type| of the tile.

    Returns:
        Tile:

    Examples:

        .. testcode::
            :template: kernel_wrapper.py

            tile = ct.full((2, 2), 3, dtype=ct.int32)
            print(tile)

        .. testoutput::

            [[3, 3], [3, 3]]
    """


@tile_stub
def ones(shape, dtype) -> Tile:
    """Creates a tile filled with ones.

    Args:
        shape (tuple[const int,...]):  The shape of the tile.
        dtype (DType): The |Data type| of the tile.

    Returns:
        Tile:

    Examples:

        .. testcode::
            :template: kernel_wrapper.py

            tile = ct.ones((2, 2), dtype=ct.int32)
            print(tile)

        .. testoutput::

            [[1, 1], [1, 1]]
    """


@tile_stub
def zeros(shape, dtype) -> Tile:
    """Creates a tile filled with zeros.

    Args:
        shape (tuple[const int,...]):  The shape of the tile.
        dtype (DType): The |Data type| of the tile.

    Returns:
        Tile:

    Examples:

        .. testcode::
            :template: kernel_wrapper.py

            tile = ct.zeros((2, 2), dtype=ct.int32)
            print(tile)

        .. testoutput::

            [[0, 0], [0, 0]]
    """


@tile_stub
def astile(value, /, *, dtype: DType) -> Tile:
    """Creates a tile from a value.

    Args:
        value (scalar | (nested) tuple of scalar): A scalar (yielding a 0-d tile),
            or a (possibly nested) tuple of scalars whose nesting determines the
            tile's shape. Every tuple's length must be a power of two, and sibling tuples
            at each level must have uniform length.
        dtype (DType): The |Data type| of the tile.

    Returns:
        Tile: A tile shaped from ``value``, with elements cast to ``dtype``.

    Examples:

        .. testcode::
            :template: kernel_wrapper.py

            x = ct.astile(((1, 2), (3, 4)), dtype=ct.int32)
            print(x)

        .. testoutput::

            [[1, 2], [3, 4]]
    """


# =========== Matmul ============


@tile_stub
def mma(x, y, /, acc, *, use_fast_acc: bool = False) -> Tile:
    """Matrix multiply-accumulate.

    Computes ``(x @ y) + acc`` as a single operation
    (where ``@`` denotes matrix multiplication).
    Preserves the dtype of `acc`.

    Args:
        x (Tile): LHS of the mma, 2D or 3D.
        y (Tile): RHS of the mma, 2D or 3D.
        acc (Tile): Accumulator of mma.
        use_fast_acc (bool): Enable fast accumulation mode, which trades accumulator
            precision for throughput. Requires fp8 input dtypes
            (``float8_e4m3fn`` or ``float8_e5m2``). Currently only has an effect on
            Hopper GPUs; silently ignored on other architectures. Default: ``False``
            (since CTK 13.3).

    Supported datatypes:

    +----------+---------------+
    | Input    |  Acc/Output   |
    +==========+===============+
    | f16      |  f16 or f32   |
    +----------+---------------+
    | bf16     |  f32          |
    +----------+---------------+
    | f32      |  f32          |
    +----------+---------------+
    | f64      |  f64          |
    +----------+---------------+
    | tf32     |  f32          |
    +----------+---------------+
    | f8e4m3fn |  f16 or f32   |
    +----------+---------------+
    | f8e5m2   |  f16 or f32   |
    +----------+---------------+
    | [u|i]8   |  i32          |
    +----------+---------------+

    If `x` and `y` have different dtype, they will NOT be promoted to common dtype.
    Shape of `x` and `y` will be broadcasted to up until the last two axes.

    Returns:
        Tile:

    Examples:

        2D x 2D with accumulation.

        .. testcode::
            :template: kernel_wrapper.py

            x = ct.ones((2, 4), dtype=ct.float32)
            y = ct.ones((4, 2), dtype=ct.float32)
            acc = ct.full((2, 2), 10.0, dtype=ct.float32)
            # (x @ y) + acc: each element = 1*4 + 10 = 14
            print(f"{ct.mma(x, y, acc):.1f}")

        .. testoutput::

            [[14.0, 14.0], [14.0, 14.0]]

        Batched: 3D x 2D with broadcast.

        .. testcode::
            :template: kernel_wrapper.py

            x = ct.ones((2, 2, 4), dtype=ct.float32)
            y = ct.ones((4, 2), dtype=ct.float32)
            acc = ct.zeros((2, 2, 2), dtype=ct.float32)
            print(f"{ct.mma(x, y, acc):.1f}")

        .. testoutput::

            [[[4.0, 4.0], [4.0, 4.0]], [[4.0, 4.0], [4.0, 4.0]]]
    """


@tile_stub
def mma_scaled(x, x_scale, y, y_scale, /, acc) -> Tile:
    """Block-scaled matrix multiply-accumulate.

    Computes a matrix multiply-accumulate where inputs are scaled by block scales
    along the K dimension before the mma::

        result[i, j] = sum(x[i, k] * x_scale[i, k // B] * y[k, j] * y_scale[k // B, j]
                           for k in range(K)) + acc[i, j]

    The scaling block size is ``B = K // K_s``, where ``K_s`` is the K dimension of the scale tile.
    ``K`` must be divisible by ``K_s``, and ``B`` must be one of the allowed values listed
    in the table below.

    Args:
        x (Tile): LHS input, 2D or 3D ``[..., M, K]``.
        x_scale (Tile): Scale factors for x, shape ``[..., M, K_s]``.
            All dimensions except K_s must match x exactly.
        y (Tile): RHS input, 2D or 3D ``[..., K, N]``.
        y_scale (Tile): Scale factors for y, shape ``[..., K_s, N]``.
            All dimensions except K_s must match y exactly.
        acc (Tile): Accumulator ``[..., M, N]``.

    Supported datatypes and scaling block sizes:

    +-------------------------------+------------+---------+--------+
    | Input (x/y)                   | Scale      | Acc/Out | B      |
    +===============================+============+=========+========+
    | f8e4m3fn, f8e5m2              | f8e8m0fnu  | f32     | 32     |
    +-------------------------------+------------+---------+--------+
    | f4e2m1fn                      | f8e8m0fnu  | f32     | 16, 32 |
    +-------------------------------+------------+---------+--------+
    | f4e2m1fn                      | f8e4m3fn   | f32     | 16     |
    +-------------------------------+------------+---------+--------+
    | f8e4m3fn or f8e5m2 with       | f8e8m0fnu  | f32     | 32     |
    | f4e2m1fn (mixed f8/f4)        |            |         |        |
    +-------------------------------+------------+---------+--------+

    Mixed f8/f4 operands target sm_120 and sm_121 and require tileiras support
    for mxf8f6f4.

    Batch dimensions of x and y are broadcast against each other (same as
    :func:`mma`). x_scale's batch dimension must match x's batch exactly,
    and y_scale's batch dimension must match y's batch exactly; both are
    then broadcast to the output batch shape.

    Returns:
        Tile:

    Examples:

        Basic usage.

        .. testcode::
            :template: kernel_wrapper.py
            :skipif: not is_blackwell_or_newer()

            tx = ct.ones((2, 64), ct.float8_e4m3fn)
            sx = ct.full((2, 2), 2.0, ct.float8_e8m0fnu)
            ty = ct.ones((64, 2), ct.float8_e4m3fn)
            sy = ct.full((2, 2), 2.0, ct.float8_e8m0fnu)
            acc = ct.zeros((2, 2), ct.float32)
            tz = ct.mma_scaled(tx, sx, ty, sy, acc)
            print(f"{tz:.1f}")

        .. testoutput::
            :skipif: not is_blackwell_or_newer()

            [[256.0, 256.0], [256.0, 256.0]]

        For best performance on sm_100.

        .. testcode::
            :template: setup_only.py
            :skipif: not is_blackwell_or_newer()

            m1, m2, k1 = 32, 4, 4

            def swizzle_32_4_4(scale):
                '''
                Prepare the original scale tensor to align with the expected tmem layout.
                With the innermost dimensions being (m1=32, m2=4, k1=4), and the outer dimensions
                being (m0=(M // m1 * m2), k0=(K_s // k1)).

                Reference: PTX ISA tcgen05.mma scale factor layout.
                https://docs.nvidia.com/cuda/parallel-thread-execution/#tcgen05-mma-scale-factor-a-layout-1x
                '''
                M, K_s = scale.shape
                m0 = M // (m1 * m2)
                k0 = K_s // k1
                scale = scale.reshape(m0, m2, m1, k0, k1).permute(0, 3, 2, 1, 4).contiguous()
                return scale.reshape(m0, k0, m1, m2 * k1)

            def unswizzle_32_4_4(tile):
                '''
                Kernel-side inverse of ``swizzle_32_4_4``: take a tile loaded
                from the host swizzled scale tensor and recover the ``(M, K_s)``
                view that ``ct.mma_scaled`` expects.
                '''
                m0, k0, _, _ = tile.shape
                m1, m2, k1 = (32, 4, 4)
                return (tile.reshape((m0, k0, m1, m2, k1))
                            .permute((0, 3, 2, 1, 4))
                            .reshape((m0 * m1 * m2, k0 * k1)))

            @ct.kernel
            def kernel(X, X_scale, Y, Y_scale, Z,
                       TM: ct.Constant[int], TN: ct.Constant[int], TK: ct.Constant[int]):
                x = ct.load(X, index=(0, 0), shape=(TM, TK))
                y = ct.load(Y, index=(0, 0), shape=(TN, TK)).transpose()
                x_s = ct.load(X_scale, index=(0, 0, 0, 0), shape=(1, 1, m1, m2 * k1))
                x_s = unswizzle_32_4_4(x_s)
                y_s = ct.load(Y_scale, index=(0, 0, 0, 0), shape=(1, 1, m1, m2 * k1))
                y_s = unswizzle_32_4_4(y_s).transpose()
                acc = ct.zeros((TM, TN), ct.float32)
                ct.store(Z, index=(0, 0),
                         tile=ct.mma_scaled(x, x_s, y, y_s, acc))

            M, N, K = 128, 128, 128
            SCALE_BLOCK_SIZE = 32
            K_s = K // SCALE_BLOCK_SIZE
            TM, TN, TK = 128, 128, 128

            X = torch.ones((M, K), device='cuda:0').to(torch.float8_e4m3fn)
            Y = torch.ones((N, K), device='cuda:0').to(torch.float8_e4m3fn)
            X_scale = torch.full((M, K_s), 2.0, device='cuda:0').to(torch.float8_e8m0fnu)
            X_scale = swizzle_32_4_4(X_scale)
            Y_scale = torch.full((N, K_s), 2.0, device='cuda:0').to(torch.float8_e8m0fnu)
            Y_scale = swizzle_32_4_4(Y_scale)
            Z = torch.zeros((M, N), dtype=torch.float32, device='cuda:0')
            ct.launch(stream, (1, 1, 1), kernel, (X, X_scale, Y, Y_scale, Z, TM, TN, TK))
            torch.cuda.synchronize()
            print(Z.unique().tolist())

        .. testoutput::
            :skipif: not is_blackwell_or_newer()

            [512.0]
    """


@tile_stub(static_eval_ok=True)
def matmul(x, y, /) -> Tile:
    """Performs matrix multiply on the given tiles.

    Args:
        x (Tile): LHS of the matmul, 1D, 2D, or 3D.
        y (Tile): RHS of the matmul, 1D, 2D, or 3D.

    Supported input datatypes: [f16, bf16, f32, f64, tf32, f8e4m3fn, f8e5m2, i8, u8]

    If `x` and `y` have different dtype, they will first be promoted to common
    dtype. The result dtype is the same as the promoted input types.
    Shape of `x` and `y` will be broadcasted to up until the last two axes.

    Returns:
        Tile:

    Examples:

        2D x 2D.

        .. testcode::
            :template: kernel_wrapper.py

            x = ct.ones((2, 4), dtype=ct.float32)
            y = ct.ones((4, 2), dtype=ct.float32)
            print(f"{x @ y:.1f}")

        .. testoutput::

            [[4.0, 4.0], [4.0, 4.0]]

        1D x 1D (dot product).

        .. testcode::
            :template: kernel_wrapper.py

            x = ct.ones(4, dtype=ct.float32)
            y = ct.ones(4, dtype=ct.float32)
            print(f"{x @ y:.1f}")

        .. testoutput::

            4.0

        Batched: 3D x 2D with broadcast.

        .. testcode::
            :template: kernel_wrapper.py

            x = ct.ones((2, 2, 4), dtype=ct.float32)
            y = ct.ones((4, 2), dtype=ct.float32)
            print(f"{x @ y:.1f}")

        .. testoutput::

            [[[4.0, 4.0], [4.0, 4.0]], [[4.0, 4.0], [4.0, 4.0]]]
    """


# ======== Shape and Dtype ==============
@tile_stub
def expand_dims(x, /, axis) -> Tile:
    """Reshapes the tile by inserting a new axis of size 1 at given position.

    This can also be done via the NumPy-style syntax: `x[:, None]` or `x[np.newaxis, :]`

    Args:
        x (Tile): input tile.
        axis (const int): axis to expand the tile dimension.

    Returns:
        Tile:

    Examples:

        .. testcode::
            :template: kernel_wrapper.py

            tx = ct.arange(4, dtype=ct.int32)
            print(ct.expand_dims(tx, 0))
            print(tx[:, None])

        .. testoutput::

            [[0, 1, 2, 3]]
            [[0], [1], [2], [3]]
    """


@tile_stub
def cat(tiles, /, axis) -> Tile:
    """Concatenates two tiles along the `axis`.

    Args:
        tiles (tuple): a pair of tiles to concatenate.
        axis (const int): axis to concatenate the tiles.

    Returns:
        Tile:

    Notes:
        Due to power-of-two assumption on all tile shapes,
        the two input tiles must have the same shape.

    Examples:

        .. testcode::
            :template: kernel_wrapper.py

            tx = ct.full((2, 2), 3, dtype=ct.int32)
            ty = ct.full((2, 2), 7, dtype=ct.int32)
            print(ct.cat((tx, ty), 0))
            print(ct.cat((tx, ty), 1))

        .. testoutput::

            [[3, 3], [3, 3], [7, 7], [7, 7]]
            [[3, 3, 7, 7], [3, 3, 7, 7]]
    """


@tile_stub
def broadcast_to(x, /, shape) -> Tile:
    """Broadcasts a tile to the specified shape
    following |Numpy broadcasting rule|.

    Args:
        x (Tile): input tile.
        shape (tuple[const int,...]): target shape.

    Returns:
        Tile:

    Examples:

        .. testcode::
            :template: kernel_wrapper.py

            tx = ct.arange(4, dtype=ct.int32)
            ty = ct.broadcast_to(tx, (2, 4))
            print(ty)

        .. testoutput::

            [[0, 1, 2, 3], [0, 1, 2, 3]]
    """


@tile_stub
def reshape(x, /, shape) -> Tile:
    """Reshapes a tile to the specified shape.

    One of the shape elements may be specified as -1 to indicate that the
    corresponding dimension is to be inferred automatically.

    For example, reshaping a ``(16, 2)`` tile to ``(8, -1)`` will
    produce a tile of shape ``(8, 4)``: as there are 32 elements in total,
    the second dimension will be computed as 32 divided by 8.

    Args:
        x (Tile): input tile.
        shape (tuple[const int,...]): target shape.

    Returns:
        Tile:

    Examples:

        .. testcode::
            :template: kernel_wrapper.py

            tx = ct.arange(8, dtype=ct.int32)
            ty = ct.reshape(tx, (2, 4))
            print(ty)

        .. testoutput::

            [[0, 1, 2, 3], [4, 5, 6, 7]]
    """


@tile_stub
def permute(x, /, axes) -> Tile:
    """Permutes the axes of the input tile.

    Args:
        x (Tile): input tile.
        axes (tuple[const int,...]): the desired axes order.

    Returns:
        Tile:

    Examples:

        .. testcode::
            :template: kernel_wrapper.py

            tx = ct.arange(8, dtype=ct.int32).reshape((2, 2, 2))
            ty = ct.permute(tx, (2, 0, 1))
            print(ty)

        .. testoutput::

            [[[0, 2], [4, 6]], [[1, 3], [5, 7]]]
    """


@tile_stub
def transpose(x, /, axis0=None, axis1=None) -> Tile:
    """Transposes two axes of the input tile with at least 2 dimensions.

    For a 2-dimensional tile, the two axes are transposed if `axis0` and `axis1` are not specified.
    For tiles with more than 2 dimensions, `axis0` and `axis1` must be explicitly specified.

    Args:
        x (Tile): input tile.
        axis0 (const int): the first axis to transpose.
        axis1 (const int): the second axis to transpose.

    Returns:
        Tile:

    Examples:

        .. testcode::
            :template: kernel_wrapper.py

            tx = ct.arange(8, dtype=ct.int32)
            tx = ct.reshape(tx, (2, 4))
            ty = ct.transpose(tx)
            print(ty)

        .. testoutput::

            [[0, 4], [1, 5], [2, 6], [3, 7]]
    """


@tile_stub
def astype(x, dtype, /, *, rounding_mode: Optional[RoundingMode] = None) -> Tile:
    """Converts a tile to the specified data type.

    Args:
        x (Tile): input tile.
        dtype (DType): target data type.
        rounding_mode (RoundingMode): optional rounding mode for explicit float to
                                      float conversions. Default is round to nearest
                                      with ties to even.

    Returns:
        Tile:

    Examples:

        .. testcode::
            :template: kernel_wrapper.py

            tx = ct.arange(4, dtype=ct.int32)
            ty = ct.astype(tx, ct.float32)
            print(f"{ty:.1f}")

        .. testoutput::

            [0.0, 1.0, 2.0, 3.0]
    """


@tile_stub
def bitcast(x, /, dtype) -> Tile:
    """Reinterpets tile as being of specified data type.

    Args:
        x (Tile): input tile.
        dtype (DType): target data type.

    Returns:
        Tile:

    Examples:

        .. testcode::
            :template: kernel_wrapper.py

            ty = ct.bitcast(1.0, ct.uint32)
            print(f"{ty:#x}")

        .. testoutput::

            0x3f800000
    """


@tile_stub
def pack_to_bytes(x, /) -> Tile:
    """Flattens a tile and reinterprets its raw bytes as uint8 elements.

    The total number of bits of the input tile must be divisible by 8.

    Args:
        x (Tile): input tile.

    Returns:
        Tile: a 1D uint8 tile with ``total_elements * bit width // 8`` elements.

    Examples:

        .. testcode::
            :template: kernel_wrapper.py

            tx = ct.full(1, 0x04030201, dtype=ct.int32)
            ty = ct.pack_to_bytes(tx)
            print(ty)

        .. testoutput::

            [1, 2, 3, 4]
    """


@tile_stub
def unpack_from_bytes(x, /, dtype) -> Tile:
    """Reinterprets a 1D uint8 byte tile as a 1D tile of the target data type.

    The inverse of :py:func:`pack_to_bytes`. The input must be a 1D tile of
    dtype uint8, and the total number of bits must be divisible by the
    target data type bit width.

    Args:
        x (Tile): a 1D tile of dtype uint8.
        dtype (DType): target data type.

    Returns:
        Tile: a 1D tile of ``dtype`` with ``num_bytes * 8 // bit width`` elements.

    Examples:

        .. testcode::
            :template: kernel_wrapper.py

            tx = ct.arange(4, dtype=ct.uint8) + 1
            ty = ct.unpack_from_bytes(tx, ct.int32)
            print(f"{ty:#x}")

        .. testoutput::

            [0x4030201]
    """


def _math_op_extra_block(f, indent):
    base = inspect.unwrap(f)
    sig = inspect.signature(base)
    extra = []
    for name in sig.parameters:
        if name == "rounding_mode":
            extra.append(
                f"{name} (RoundingMode): The rounding mode for the operation, only supported "
                "for float types, default is RoundingMode.RN when applicable."
            )
        elif name == "flush_to_zero":
            extra.append(
                f"{name} (const bool): If True, flushes subnormal inputs and results to "
                "sign-preserving zero, default is False."
            )
        elif name == "propagate_nan":
            extra.append(
                f"{name} (const bool): Float types only. If False (the default), NaN inputs "
                "are ignored. If True, NaN propagates: a NaN makes the result NaN for min/max, "
                "and argmin/argmax return the index of the first NaN."
            )
    return ("\n" + textwrap.indent("\n".join(extra), indent)) if extra else ""


# ======== Reduction ==============
def _doc_reduce_op(f):

    @functools.wraps(f)
    def wrapped(*args, **kwargs):
        return f(*args, **kwargs)

    op_name = f.__name__
    orig_doc = f.__doc__ or ""
    extra_block = _math_op_extra_block(f, indent="        ")

    wrapped.__doc__ = f"""\
Performs {op_name} reduction on tile along the `axis`.

Args:
    x (Tile): input tile.
    axis (None | const int | tuple[const int,...]): the axis for reduction.
        The default, `axis=None`, will reduce all of the elements.
        For `argmin` and `argmax`, tuple of axis is not supported.
    keepdims (const bool): If true, preserves the number of dimension
        from the input tile.{extra_block}

Returns:
    Tile:

""" + orig_doc

    return wrapped


@_doc_reduce_op
@tile_stub
def sum(x, /, axis=None, *, keepdims=False, rounding_mode: Optional[RoundingMode] = None,
        flush_to_zero: bool = False) -> Tile:
    """
    Examples:

        Reduce all axes.

        .. testcode::
            :template: kernel_wrapper.py

            tx = ct.arange(8, dtype=ct.int32).reshape((2, 4))
            print("input:", tx)
            print("reduced:", ct.sum(tx, None))

        .. testoutput::

            input: [[0, 1, 2, 3], [4, 5, 6, 7]]
            reduced: 28

        Reduce axis 1 and keepdims.

        .. testcode::
            :template: kernel_wrapper.py

            tx = ct.arange(8, dtype=ct.int32).reshape((2, 4))
            print("input:", tx)
            print("reduced:", ct.sum(tx, 1, keepdims=True))

        .. testoutput::

            input: [[0, 1, 2, 3], [4, 5, 6, 7]]
            reduced: [[6], [22]]

        Reduce axes (1, 2).

        .. testcode::
            :template: kernel_wrapper.py

            tx = ct.arange(8, dtype=ct.int32).reshape((2, 2, 2))
            print("input:", tx)
            print("reduced:", ct.sum(tx, (1, 2)))

        .. testoutput::

            input: [[[0, 1], [2, 3]], [[4, 5], [6, 7]]]
            reduced: [6, 22]
    """
    pass


@_doc_reduce_op
@tile_stub
def max(x, /, axis=None, *, keepdims=False, flush_to_zero: bool = False,
        propagate_nan: bool = False) -> Tile:
    """
    Examples:

        Reduce all axes.

        .. testcode::
            :template: kernel_wrapper.py

            tx = ct.arange(8, dtype=ct.int32).reshape((2, 4))
            print("input:", tx)
            print("reduced:", ct.max(tx, None))

        .. testoutput::

            input: [[0, 1, 2, 3], [4, 5, 6, 7]]
            reduced: 7

        Reduce axis 1 and keepdims.

        .. testcode::
            :template: kernel_wrapper.py

            tx = ct.arange(8, dtype=ct.int32).reshape((2, 4))
            print("input:", tx)
            print("reduced:", ct.max(tx, 1, keepdims=True))

        .. testoutput::

            input: [[0, 1, 2, 3], [4, 5, 6, 7]]
            reduced: [[3], [7]]

        Reduce axes (1, 2).

        .. testcode::
            :template: kernel_wrapper.py

            tx = ct.arange(8, dtype=ct.int32).reshape((2, 2, 2))
            print("input:", tx)
            print("reduced:", ct.max(tx, (1, 2)))

        .. testoutput::

            input: [[[0, 1], [2, 3]], [[4, 5], [6, 7]]]
            reduced: [3, 7]

    """
    pass


@_doc_reduce_op
@tile_stub
def min(x, /, axis=None, *, keepdims=False, flush_to_zero: bool = False,
        propagate_nan: bool = False) -> Tile:
    """
    Examples:

        Reduce all axes.

        .. testcode::
            :template: kernel_wrapper.py

            tx = ct.arange(8, dtype=ct.int32).reshape((2, 4))
            print("input:", tx)
            print("reduced:", ct.min(tx, None))

        .. testoutput::

            input: [[0, 1, 2, 3], [4, 5, 6, 7]]
            reduced: 0

        Reduce axis 1 and keepdims.

        .. testcode::
            :template: kernel_wrapper.py

            tx = ct.arange(8, dtype=ct.int32).reshape((2, 4))
            print("input:", tx)
            print("reduced:", ct.min(tx, 1, keepdims=True))

        .. testoutput::

            input: [[0, 1, 2, 3], [4, 5, 6, 7]]
            reduced: [[0], [4]]

        Reduce axes (1, 2).

        .. testcode::
            :template: kernel_wrapper.py

            tx = ct.arange(8, dtype=ct.int32).reshape((2, 2, 2))
            print("input:", tx)
            print("reduced:", ct.min(tx, (1, 2)))

        .. testoutput::

            input: [[[0, 1], [2, 3]], [[4, 5], [6, 7]]]
            reduced: [0, 4]
    """
    pass


@_doc_reduce_op
@tile_stub
def prod(x, /, axis=None, *, keepdims=False, rounding_mode: Optional[RoundingMode] = None,
         flush_to_zero: bool = False) -> Tile:
    """
    Examples:

        Reduce all axes.

        .. testcode::
            :template: kernel_wrapper.py

            tx = ct.arange(8, dtype=ct.int32).reshape((2, 4))
            print("input:", tx)
            print("reduced:", ct.prod(tx, None))

        .. testoutput::

            input: [[0, 1, 2, 3], [4, 5, 6, 7]]
            reduced: 0

        Reduce axis 1 and keepdims.

        .. testcode::
            :template: kernel_wrapper.py

            tx = ct.arange(8, dtype=ct.int32).reshape((2, 4))
            print("input:", tx)
            print("reduced:", ct.prod(tx, 1, keepdims=True))

        .. testoutput::

            input: [[0, 1, 2, 3], [4, 5, 6, 7]]
            reduced: [[0], [840]]
    """


@_doc_reduce_op
@tile_stub
def argmax(x, /, axis=None, *, keepdims=False, propagate_nan: bool = False) -> Tile:
    """
    Examples:

        Reduce all axes.

        .. testcode::
            :template: kernel_wrapper.py

            tx = ct.arange(8, dtype=ct.int32).reshape((2, 4))
            print("input:", tx)
            print("reduced:", ct.argmax(tx, None))

        .. testoutput::

            input: [[0, 1, 2, 3], [4, 5, 6, 7]]
            reduced: 7

        Reduce axis 1 and keepdims.

        .. testcode::
            :template: kernel_wrapper.py

            tx = ct.arange(8, dtype=ct.int32).reshape((2, 4))
            print("input:", tx)
            print("reduced:", ct.argmax(tx, 1, keepdims=True))

        .. testoutput::

            input: [[0, 1, 2, 3], [4, 5, 6, 7]]
            reduced: [[3], [3]]

        If there are ties, the smallest index is returned.

        .. testcode::
            :template: kernel_wrapper.py

            tx = ct.zeros(4, dtype=ct.int32)
            tx = ct.cat((tx, tx + 1), axis=0)
            print("input:", tx)
            print("reduced:", ct.argmax(tx, 0))

        .. testoutput::

            input: [0, 0, 0, 0, 1, 1, 1, 1]
            reduced: 4

        Reduce over tuple of axes is not supported for argmax.
    """
    pass


@_doc_reduce_op
@tile_stub
def argmin(x, /, axis=None, *, keepdims=False, propagate_nan: bool = False) -> Tile:
    """
    Examples:

        Reduce all axes.

        .. testcode::
            :template: kernel_wrapper.py

            tx = ct.arange(8, dtype=ct.int32).reshape((2, 4))
            print("input:", tx)
            print("reduced:", ct.argmin(tx, None))

        .. testoutput::

            input: [[0, 1, 2, 3], [4, 5, 6, 7]]
            reduced: 0

        Reduce axis 1 and keepdims.

        .. testcode::
            :template: kernel_wrapper.py

            tx = ct.arange(8, dtype=ct.int32).reshape((2, 4))
            print("input:", tx)
            print("reduced:", ct.argmin(tx, 1, keepdims=True))

        .. testoutput::

            input: [[0, 1, 2, 3], [4, 5, 6, 7]]
            reduced: [[0], [0]]

        If there are ties, the smallest index is returned.

        .. testcode::
            :template: kernel_wrapper.py

            tx = ct.zeros(4, dtype=ct.int32)
            tx = ct.cat((tx + 1, tx), axis=0)
            print("input:", tx)
            print("reduced:", ct.argmin(tx, 0))

        .. testoutput::

            input: [1, 1, 1, 1, 0, 0, 0, 0]
            reduced: 4

        Reduce over tuple of axes is not supported for argmin.
    """
    pass


@tile_stub
def reduce(x, /, axis, func, identity, *, keepdims=False):
    """
    Apply custom reduction function along axis.

    Args:
        x: input tile or a tuple of tiles to be reduced. If a tuple is provided, shapes
            of the tiles in the tuple must be broadcastable to a common shape.
        axis (int): an integer constant that specifies the axis to reduce along.
        func: function for combining two values. If `x` is a single tile, then the function
            must take two 0d tile arguments and return the combined 0d tile. For example,
            `lambda a, b: a + b` or `operator.add` can be used to implement the sum reduction.
            If `x` is a tuple of N tiles, then the function takes 2N tiles and returns a tuple
            of N combined tiles. The first N arguments correspond to one of the groups of values
            being combined, while the rest correspond to the other.
        identity: a constant scalar or a tuple of constant scalars that specifies the identity
            element of the `func`.
        keepdims (bool): True to keep the axis of size 1, False to remove the reduced axis.
            Default: False.

    Returns:
        Reduced tile, or tuple of reduced tiles, depending on the type of `x`.
    """


# ======== Scan ==============
def _doc_scan_op(f):

    @functools.wraps(f)
    def wrapped(*args, **kwargs):
        return f(*args, **kwargs)

    op_name = f.__name__
    orig_doc = f.__doc__ or ""
    extra_block = _math_op_extra_block(f, indent="        ")

    wrapped.__doc__ = f"""Performs {op_name} on tile along the `axis`.

    Args:
        x (Tile): input tile
        axis (const int): the axis for scan, default 0.
        reverse (const bool): if True, the scan is performed in the reverse direction.{extra_block}

    Returns:
        Tile:

    """ + orig_doc

    return wrapped


@_doc_scan_op
@tile_stub
def cumsum(x, /, axis=0, *, reverse=False, rounding_mode: Optional[RoundingMode] = None,
           flush_to_zero: bool = False) -> Tile:
    """
    Examples:

        Scan along axis 1.

        .. testcode::
            :template: kernel_wrapper.py

            tx = ct.arange(8, dtype=ct.int32).reshape((2, 4))
            print("input:", tx)
            print("cumsum:", ct.cumsum(tx, 1))

        .. testoutput::

            input: [[0, 1, 2, 3], [4, 5, 6, 7]]
            cumsum: [[0, 1, 3, 6], [4, 9, 15, 22]]

        Reverse scan.

        .. testcode::
            :template: kernel_wrapper.py

            tx = ct.arange(8, dtype=ct.int32).reshape((2, 4))
            print("input:", tx)
            print("reverse:", ct.cumsum(tx, 1, reverse=True))

        .. testoutput::

            input: [[0, 1, 2, 3], [4, 5, 6, 7]]
            reverse: [[6, 6, 5, 3], [22, 18, 13, 7]]
    """
    pass


@_doc_scan_op
@tile_stub
def cumprod(x, /, axis=0, *, reverse=False, rounding_mode: Optional[RoundingMode] = None,
            flush_to_zero: bool = False) -> Tile:
    """
    Examples:

        .. testcode::
            :template: kernel_wrapper.py

            tx = ct.full((2, 4), 2, dtype=ct.int32)
            print("input:", tx)
            print("cumprod:", ct.cumprod(tx, 1))

        .. testoutput::

            input: [[2, 2, 2, 2], [2, 2, 2, 2]]
            cumprod: [[2, 4, 8, 16], [2, 4, 8, 16]]
    """
    pass


@tile_stub
def scan(x, /, axis, func, identity, *, reverse=False):
    """
    Apply custom scan (inclusive prefix) function along axis.

    Args:
        x: input tile or a tuple of tiles to be scanned. If a tuple is provided, shapes
            of the tiles in the tuple must be broadcastable to a common shape.
        axis (int): an integer constant that specifies the axis to scan along.
        func: function for combining two values. If `x` is a single tile, then the function
            must take two 0d tile arguments and return the combined 0d tile. For example,
            `lambda a, b: a + b` or `operator.add` can be used to implement cumsum.
            If `x` is a tuple of N tiles, then the function takes 2N tiles and returns a tuple
            of N combined tiles. The first N arguments correspond to one of the groups of values
            being combined, while the rest correspond to the other.
        identity: a constant scalar or a tuple of constant scalars that specifies the identity
            element of the `func`.
        reverse (bool): if True, the scan is performed in the reverse direction along the axis.
            Default: False.

    Returns:
        Scanned tile, or tuple of scanned tiles, depending on the type of `x`.
    """
    pass


# ======== Math binary ==============
def _doc_binary_op(builtin_op):
    def decorator(f):
        op_name = f.__name__
        extra_block = _math_op_extra_block(f, indent="            ")

        if builtin_op in ("min", "max"):
            builtin_example = f"{builtin_op}({{}}, {{}})"
        else:
            builtin_example = f"{{}} {builtin_op} {{}}"

        orig_doc = textwrap.dedent(f.__doc__ or "")

        f.__doc__ = f"""\
Elementwise {op_name} on two tiles.

Can also use builtin operation `{builtin_example.format('x', 'y')}`.

Args:
    x (Tile): LHS tile.
    y (Tile): RHS tile.{extra_block}

The `shape` of `x` and `y` will be broadcasted and
`dtype` promoted to common dtype.

Returns:
    Tile:

""" + orig_doc
        return f
    return decorator


@_doc_binary_op('+')
@tile_stub(static_eval_ok=True)
def add(x, y, /, *, rounding_mode: Optional[RoundingMode] = None,
        flush_to_zero: bool = False) -> TileOrScalar:
    """
    Examples:

        .. testcode::
            :template: kernel_wrapper.py

            tx = ct.arange(4, dtype=ct.int32)
            print(tx + 10)

        .. testoutput::

            [10, 11, 12, 13]
    """
    pass


@_doc_binary_op('-')
@tile_stub(static_eval_ok=True)
def sub(x, y, /, *, rounding_mode: Optional[RoundingMode] = None,
        flush_to_zero: bool = False) -> TileOrScalar:
    """
    Examples:

        .. testcode::
            :template: kernel_wrapper.py

            tx = ct.arange(4, dtype=ct.int32)
            print(tx - 1)

        .. testoutput::

            [-1, 0, 1, 2]
    """
    pass


@_doc_binary_op('*')
@tile_stub(static_eval_ok=True)
def mul(x, y, /, *, rounding_mode: Optional[RoundingMode] = None,
        flush_to_zero: bool = False) -> TileOrScalar:
    """
    Examples:

        .. testcode::
            :template: kernel_wrapper.py

            tx = ct.arange(4, dtype=ct.int32)
            print(tx * 3)

        .. testoutput::

            [0, 3, 6, 9]
    """
    pass


@tile_stub(host=True)
def wrapping_add(x, y, /) -> TileOrScalar:
    """Elementwise integer addition that wraps around on overflow.

    Args:
        x (Tile): LHS tile.
        y (Tile): RHS tile.

    The `shape` of `x` and `y` will be broadcasted. Unlike :func:`add`, the dtypes are not
    promoted: `x` and `y` must have the same integer dtype, and the result is computed
    modulo 2**bitwidth of that dtype. A loosely typed constant is converted to the dtype
    of the other operand, also modulo 2**bitwidth: for example, -1 becomes 255 for uint8.

    At least one of the operands must have a concrete dtype, since loosely typed constants
    don't have a bit width. For example, ``ct.wrapping_add(1, 2)`` is an error,
    but ``ct.wrapping_add(ct.uint8(150), 110)`` is ``ct.uint8(4)``.

    Returns:
        Tile:

    Examples:

        .. testcode::
            :template: kernel_wrapper.py

            tx = ct.arange(4, dtype=ct.int8)
            print(ct.wrapping_add(tx, 126))

        .. testoutput::

            [126, 127, -128, -127]
    """
    return _binary_wrapping_arithmetic_tensorlike("wrapping_add", x, y, False)


@tile_stub(host=True)
def wrapping_sub(x, y, /) -> TileOrScalar:
    """Elementwise integer subtraction that wraps around on overflow.

    Args:
        x (Tile): LHS tile.
        y (Tile): RHS tile.

    The `shape` of `x` and `y` will be broadcasted. Unlike :func:`sub`, the dtypes are not
    promoted: `x` and `y` must have the same integer dtype, and the result is computed
    modulo 2**bitwidth of that dtype. A loosely typed constant is converted to the dtype
    of the other operand, also modulo 2**bitwidth: for example, -1 becomes 255 for uint8.

    At least one of the operands must have a concrete dtype, since loosely typed constants
    don't have a bit width. For example, ``ct.wrapping_sub(1, 2)`` is an error,
    but ``ct.wrapping_sub(ct.uint8(0), 1)`` is ``ct.uint8(255)``.

    Returns:
        Tile:

    Examples:

        .. testcode::
            :template: kernel_wrapper.py

            tx = ct.arange(4, dtype=ct.int8)
            print(ct.wrapping_sub(-127, tx))

        .. testoutput::

            [-127, -128, 127, 126]
    """
    return _binary_wrapping_arithmetic_tensorlike("wrapping_sub", x, y, False)


@tile_stub(host=True)
def wrapping_mul(x, y, /) -> TileOrScalar:
    """Elementwise integer multiplication that wraps around on overflow.

    Args:
        x (Tile): LHS tile.
        y (Tile): RHS tile.

    The `shape` of `x` and `y` will be broadcasted. Unlike :func:`mul`, the dtypes are not
    promoted: `x` and `y` must have the same integer dtype, and the result is computed
    modulo 2**bitwidth of that dtype. A loosely typed constant is converted to the dtype
    of the other operand, also modulo 2**bitwidth: for example, -1 becomes 255 for uint8.

    At least one of the operands must have a concrete dtype, since loosely typed constants
    don't have a bit width. For example, ``ct.wrapping_mul(1, 2)`` is an error,
    but ``ct.wrapping_mul(ct.uint8(16), 17)`` is ``ct.uint8(16)``.

    Returns:
        Tile:

    Examples:

        .. testcode::
            :template: kernel_wrapper.py

            tx = ct.arange(4, dtype=ct.int8)
            print(ct.wrapping_mul(tx, 64))

        .. testoutput::

            [0, 64, -128, -64]
    """
    return _binary_wrapping_arithmetic_tensorlike("wrapping_mul", x, y, False)


@_doc_binary_op('/')
@tile_stub(static_eval_ok=True)
def truediv(x, y, /, *, rounding_mode: Optional[RoundingMode] = None,
            flush_to_zero: bool = False) -> TileOrScalar:
    """
    Examples:

        .. testcode::
            :template: kernel_wrapper.py

            tx = ct.arange(4, dtype=ct.int32)
            ty = ct.full((4,), 2, dtype=ct.int32)
            print(f"{tx / ty:.1f}")

        .. testoutput::

            [0.0, 0.5, 1.0, 1.5]
    """
    pass


@tile_stub(static_eval_ok=True)
def floordiv(x, y, /) -> TileOrScalar:
    """Elementwise floordiv on two tiles.

    Can also use builtin operation ``x // y``.

    Supports both integer and floating-point operands. For float inputs,
    the result is ``floor(x / y)`` as a float (e.g. ``5.5 // 2.2 == 2.0``).

    Args:
        x (Tile): LHS tile.
        y (Tile): RHS tile.

    The ``shape`` of ``x`` and ``y`` will be broadcasted and
    ``dtype`` promoted to common dtype.

    Returns:
        Tile:

    Examples:

        .. testcode::
            :template: kernel_wrapper.py

            tx = ct.full((4,), 7, dtype=ct.int32)
            ty = ct.full((4,), 3, dtype=ct.int32)
            tz = tx // ty
            print(tz)

        .. testoutput::

            [2, 2, 2, 2]
    """
    pass


@_doc_binary_op('**')
@tile_stub(static_eval_ok=True)
def pow(x, y, /) -> TileOrScalar:
    """
    Examples:

        .. testcode::
            :template: kernel_wrapper.py

            tx = ct.full((4,), 2.0, dtype=ct.float32)
            ty = ct.arange(4, dtype=ct.float32)
            print(f"{tx ** ty:.1f}")

        .. testoutput::

            [1.0, 2.0, 4.0, 8.0]
    """
    pass


@tile_stub
def atan2(x1, x2, /) -> TileOrScalar:
    """Elementwise atan2 of two tiles.

    Computes the element-wise arc tangent of ``x1/x2`` choosing the quadrant correctly.

    Args:
        x1 (Tile): Numerator tile (y-coordinate).
        x2 (Tile): Denominator tile (x-coordinate).

    The `shape` of `x1` and `x2` will be broadcasted and
    `dtype` promoted to common dtype.

    Returns:
        Tile: The angles in radians, in the range [-pi, pi].

    Examples:

        .. testcode::
            :template: kernel_wrapper.py

            y = ct.full((4,), 1.0, dtype=ct.float32)
            x = ct.full((4,), 0.0, dtype=ct.float32)
            print(f"{ct.atan2(y, x):.4f}")

        .. testoutput::

            [1.5708, 1.5708, 1.5708, 1.5708]
    """


@_doc_binary_op('%')
@tile_stub(static_eval_ok=True)
def mod(x, y, /) -> TileOrScalar:
    """
    Examples:

        .. testcode::
            :template: kernel_wrapper.py

            tx = ct.arange(4, dtype=ct.int32)
            print(tx % 3)

        .. testoutput::

            [0, 1, 2, 0]
    """
    pass


@tile_stub(static_eval_ok=True)
def divmod(x, y, /) -> tuple[TileOrScalar, TileOrScalar]:
    """
    Elementwise ``divmod()`` on two tiles.

    For integer inputs, returns ``(x // y, x % y)``.
    For floating-point inputs, not yet implemented.

    Can also use the builtin operation `divmod(x, y)`.

    Args:
        x (Tile): dividend tile.
        y (Tile): divisor tile.

    The `shape` of `x` and `y` will be broadcasted and
    `dtype` promoted to common dtype.

    Returns:
        Tuple of two tiles (quotient and remainder).

    Examples:

        .. testcode::
            :template: kernel_wrapper.py

            tx = ct.arange(4, dtype=ct.int32)
            print(divmod(tx, 3))

        .. testoutput::

            ([0, 0, 0, 1], [0, 1, 2, 0])
    """


@_doc_binary_op('&')
@tile_stub(static_eval_ok=True)
def bitwise_and(x, y, /) -> TileOrScalar:
    """
    Examples:

        .. testcode::
            :template: kernel_wrapper.py

            tx = ct.full((4,), 7, dtype=ct.int32)
            ty = ct.full((4,), 3, dtype=ct.int32)
            print(tx & ty)

        .. testoutput::

            [3, 3, 3, 3]
    """
    pass


@_doc_binary_op('|')
@tile_stub(static_eval_ok=True)
def bitwise_or(x, y, /) -> TileOrScalar:
    """
    Examples:

        .. testcode::
            :template: kernel_wrapper.py

            tx = ct.full((4,), 5, dtype=ct.int32)
            ty = ct.full((4,), 3, dtype=ct.int32)
            print(tx | ty)

        .. testoutput::

            [7, 7, 7, 7]
    """
    pass


@_doc_binary_op('^')
@tile_stub(static_eval_ok=True)
def bitwise_xor(x, y, /) -> TileOrScalar:
    """
    Examples:

        .. testcode::
            :template: kernel_wrapper.py

            tx = ct.full((4,), 7, dtype=ct.int32)
            ty = ct.full((4,), 3, dtype=ct.int32)
            print(tx ^ ty)

        .. testoutput::

            [4, 4, 4, 4]
    """
    pass


@_doc_binary_op('<<')
@tile_stub(static_eval_ok=True)
def bitwise_lshift(x, y, /) -> TileOrScalar:
    """
    Examples:

        .. testcode::
            :template: kernel_wrapper.py

            tx = ct.arange(4, dtype=ct.int32)
            print(tx << 2)

        .. testoutput::

            [0, 4, 8, 12]
    """
    pass


@_doc_binary_op('>>')
@tile_stub(static_eval_ok=True)
def bitwise_rshift(x, y, /) -> TileOrScalar:
    """
    Examples:

        .. testcode::
            :template: kernel_wrapper.py

            tx = ct.full((4,), 8, dtype=ct.int32)
            ty = ct.arange(4, dtype=ct.int32)
            print(tx >> ty)

        .. testoutput::

            [8, 4, 2, 1]
    """
    pass


@tile_stub(static_eval_ok=True)
def bitwise_not(x, /) -> TileOrScalar:
    """Elementwise bitwise not on a tile.

    Can also use builtin operator `~x`.

    Args:
        x (Tile): input tile.

    Returns:
        Tile:

    Examples:

        .. testcode::
            :template: kernel_wrapper.py

            tx = ct.full((4,), 0, dtype=ct.int32)
            ty = ~tx
            print(ty)

        .. testoutput::

            [-1, -1, -1, -1]
    """

# TODO:  Do we support logical and, or, not?


@_doc_binary_op('min')
@tile_stub(static_eval_ok=True)
def minimum(x, y, /, *, flush_to_zero: bool = False, propagate_nan: bool = False) -> TileOrScalar:
    """
    Examples:

        .. testcode::
            :template: kernel_wrapper.py

            tx = ct.arange(4, dtype=ct.int32)
            ty = ct.full((4,), 2, dtype=ct.int32)
            print(min(tx, ty))

        .. testoutput::

            [0, 1, 2, 2]
    """
    pass


@_doc_binary_op('max')
@tile_stub(static_eval_ok=True)
def maximum(x, y, /, *, flush_to_zero: bool = False, propagate_nan: bool = False) -> TileOrScalar:
    """
    Examples:

        .. testcode::
            :template: kernel_wrapper.py

            tx = ct.arange(4, dtype=ct.int32)
            ty = ct.full((4,), 2, dtype=ct.int32)
            print(max(tx, ty))

        .. testoutput::

            [2, 2, 2, 3]
    """
    pass


@stub(host=True, tile=True, simt=True)
def cdiv(x, y, /) -> TileOrScalar:
    """Computes ceil(x / y). Can be used on the host.

    Args:
        x (Tile): int tile.
        y (Tile): int tile.

    Returns:
        Tile:

    Examples:

        .. testcode::
            :template: setup_only.py

            print(ct.cdiv(9, 4))
            print(ct.cdiv(8, 4))

        .. testoutput::

            3
            2
    """
    return -((-x) // y)


# ======== Comparison ==============

def _doc_cmp_op(builtin_op):
    def decorator(f):
        @functools.wraps(f)
        def wrapped(*args, **kwargs):
            return f(*args, **kwargs)

        orig_doc = textwrap.dedent(f.__doc__ or "")

        f.__doc__ = f"""\
Compare two tiles elementwise with `{builtin_op}`.

Can also use builtin operation `x {builtin_op} y`.

Args:
    x (Tile): LHS tile.
    y (Tile): RHS tile.

The `shape` of `x` and `y` will be broadcasted and
`dtype` promoted to common dtype.

Returns:
    Tile:

""" + orig_doc
        return f
    return decorator


@_doc_cmp_op('>')
@tile_stub(static_eval_ok=True)
def greater(x, y, /) -> TileOrScalar:
    """
    Examples:

        .. testcode::
            :template: kernel_wrapper.py

            tx = ct.arange(4, dtype=ct.int32)
            print(tx > 2)

        .. testoutput::

            [0, 0, 0, 1]
    """
    pass


@_doc_cmp_op('>=')
@tile_stub(static_eval_ok=True)
def greater_equal(x, y, /) -> TileOrScalar:
    """
    Examples:

        .. testcode::
            :template: kernel_wrapper.py

            tx = ct.arange(4, dtype=ct.int32)
            print(tx >= 2)

        .. testoutput::

            [0, 0, 1, 1]
    """
    pass


@_doc_cmp_op('<')
@tile_stub(static_eval_ok=True)
def less(x, y, /) -> TileOrScalar:
    """
    Examples:

        .. testcode::
            :template: kernel_wrapper.py

            tx = ct.arange(4, dtype=ct.int32)
            print(tx < 2)

        .. testoutput::

            [1, 1, 0, 0]
    """
    pass


@_doc_cmp_op('<=')
@tile_stub(static_eval_ok=True)
def less_equal(x, y, /) -> TileOrScalar:
    """
    Examples:

        .. testcode::
            :template: kernel_wrapper.py

            tx = ct.arange(4, dtype=ct.int32)
            print(tx <= 2)

        .. testoutput::

            [1, 1, 1, 0]
    """
    pass


@_doc_cmp_op('==')
@tile_stub(static_eval_ok=True)
def equal(x, y, /) -> TileOrScalar:
    """
    Examples:

        .. testcode::
            :template: kernel_wrapper.py

            tx = ct.arange(4, dtype=ct.int32)
            print(tx == 2)

        .. testoutput::

            [0, 0, 1, 0]
    """
    pass


@_doc_cmp_op('!=')
@tile_stub(static_eval_ok=True)
def not_equal(x, y, /) -> TileOrScalar:
    """
    Examples:

        .. testcode::
            :template: kernel_wrapper.py

            tx = ct.arange(4, dtype=ct.int32)
            print(tx != 2)

        .. testoutput::

            [1, 1, 0, 1]
    """
    pass


# ======== Math unary ==============
def _doc_unary_op(f):

    @functools.wraps(f)
    def wrapped(*args, **kwargs):
        return f(*args, **kwargs)

    op_name = f.__name__
    orig_doc = f.__doc__ or ""
    extra_block = _math_op_extra_block(f, indent="        ")

    wrapped.__doc__ = f"""
    Perform `{op_name}` on a tile.

    Args:
        x (Tile):{extra_block}

    Returns:
        Tile:

    """ + orig_doc
    return wrapped


@tile_stub
def exp(x, /, *, rounding_mode: Optional[RoundingMode] = None) -> TileOrScalar:
    """
    Perform `exp` on a tile.

    Args:
        x (Tile):
        rounding_mode (RoundingMode): Supported values:

            - ``RoundingMode.FULL`` (f32 only)
            - ``RoundingMode.APPROX`` (f32 only)

            (since CTK 13.3)

    Returns:
        Tile:

    Examples:

        .. testcode::
            :template: kernel_wrapper.py

            tx = ct.full((4,), 0.0, dtype=ct.float32)
            print(f"{ct.exp(tx):.1f}")

        .. testoutput::

            [1.0, 1.0, 1.0, 1.0]
    """
    pass


@_doc_unary_op
@tile_stub
def exp2(x, /, *, flush_to_zero: bool = False) -> TileOrScalar:
    """
    Examples:

        .. testcode::
            :template: kernel_wrapper.py

            tx = ct.full((4,), 3.0, dtype=ct.float32)
            print(f"{ct.exp2(tx):.1f}")

        .. testoutput::

            [8.0, 8.0, 8.0, 8.0]
    """
    pass


@_doc_unary_op
@tile_stub
def log(x, /) -> TileOrScalar:
    """
    Examples:

        .. testcode::
            :template: kernel_wrapper.py

            tx = ct.full((4,), 1.0, dtype=ct.float32)
            print(f"{ct.log(tx):.1f}")

        .. testoutput::

            [0.0, 0.0, 0.0, 0.0]
    """
    pass


@_doc_unary_op
@tile_stub
def log2(x, /) -> TileOrScalar:
    """
    Examples:

        .. testcode::
            :template: kernel_wrapper.py

            tx = ct.full((4,), 8.0, dtype=ct.float32)
            print(f"{ct.log2(tx):.1f}")

        .. testoutput::

            [3.0, 3.0, 3.0, 3.0]
    """
    pass


@_doc_unary_op
@tile_stub
def sqrt(x, /, *, rounding_mode: Optional[RoundingMode] = None,
         flush_to_zero: bool = False) -> TileOrScalar:
    """
    Examples:

        .. testcode::
            :template: kernel_wrapper.py

            tx = ct.full((4,), 4.0, dtype=ct.float32)
            print(f"{ct.sqrt(tx):.1f}")

        .. testoutput::

            [2.0, 2.0, 2.0, 2.0]
    """
    pass


@_doc_unary_op
@tile_stub
def rsqrt(x, /, *, flush_to_zero: bool = False) -> TileOrScalar:
    """
    Examples:

        .. testcode::
            :template: kernel_wrapper.py

            tx = ct.full((4,), 4.0, dtype=ct.float32)
            print(f"{ct.rsqrt(tx):.1f}")

        .. testoutput::

            [0.5, 0.5, 0.5, 0.5]
    """
    pass


@_doc_unary_op
@tile_stub
def sin(x, /) -> TileOrScalar:
    """
    Examples:

        .. testcode::
            :template: kernel_wrapper.py

            tx = ct.full((4,), 0.0, dtype=ct.float32)
            print(f"{ct.sin(tx):.1f}")

        .. testoutput::

            [0.0, 0.0, 0.0, 0.0]
    """
    pass


@_doc_unary_op
@tile_stub
def cos(x, /) -> TileOrScalar:
    """
    Examples:

        .. testcode::
            :template: kernel_wrapper.py

            tx = ct.full((4,), 0.0, dtype=ct.float32)
            print(f"{ct.cos(tx):.1f}")

        .. testoutput::

            [1.0, 1.0, 1.0, 1.0]
    """
    pass


@_doc_unary_op
@tile_stub
def tan(x, /) -> TileOrScalar:
    """
    Examples:

        .. testcode::
            :template: kernel_wrapper.py

            tx = ct.full((4,), 0.0, dtype=ct.float32)
            print(f"{ct.tan(tx):.1f}")

        .. testoutput::

            [0.0, 0.0, 0.0, 0.0]
    """
    pass


@_doc_unary_op
@tile_stub
def sinh(x, /) -> TileOrScalar:
    """
    Examples:

        .. testcode::
            :template: kernel_wrapper.py

            tx = ct.full((4,), 0.0, dtype=ct.float32)
            print(f"{ct.sinh(tx):.1f}")

        .. testoutput::

            [0.0, 0.0, 0.0, 0.0]
    """
    pass


@_doc_unary_op
@tile_stub
def cosh(x, /) -> TileOrScalar:
    """
    Examples:

        .. testcode::
            :template: kernel_wrapper.py

            tx = ct.full((4,), 0.0, dtype=ct.float32)
            print(f"{ct.cosh(tx):.1f}")

        .. testoutput::

            [1.0, 1.0, 1.0, 1.0]
    """
    pass


@tile_stub
def tanh(x, /, *, rounding_mode: Optional[RoundingMode] = None) -> TileOrScalar:
    """
    Perform `tanh` on a tile.

    Args:
        x (Tile):
        rounding_mode (RoundingMode): Supported values:

            - ``RoundingMode.FULL`` (f32 only)
            - ``RoundingMode.APPROX`` (f32 only)

            (since CTK 13.2)

    Returns:
        Tile:

    Examples:

        .. testcode::
            :template: kernel_wrapper.py

            tx = ct.full((4,), 0.0, dtype=ct.float32)
            print(f"{ct.tanh(tx):.1f}")

        .. testoutput::

            [0.0, 0.0, 0.0, 0.0]
    """


@_doc_unary_op
@tile_stub
def floor(x, /) -> TileOrScalar:
    """
    Examples:

        .. testcode::
            :template: kernel_wrapper.py

            tx = ct.full((4,), 3.7, dtype=ct.float32)
            print(f"{ct.floor(tx):.1f}")

        .. testoutput::

            [3.0, 3.0, 3.0, 3.0]
    """
    pass


@_doc_unary_op
@tile_stub
def ceil(x, /) -> TileOrScalar:
    """
    Examples:

        .. testcode::
            :template: kernel_wrapper.py

            tx = ct.full((4,), 3.2, dtype=ct.float32)
            print(f"{ct.ceil(tx):.1f}")

        .. testoutput::

            [4.0, 4.0, 4.0, 4.0]
    """
    pass


@_doc_unary_op
@tile_stub
def abs(x, /) -> TileOrScalar:
    """
    Examples:

        .. testcode::
            :template: kernel_wrapper.py

            tx = ct.arange(4, dtype=ct.int32) - 2
            print("input:", tx)
            print("abs:", ct.abs(tx))

        .. testoutput::

            input: [-2, -1, 0, 1]
            abs: [2, 1, 0, 1]
    """
    pass


@tile_stub(static_eval_ok=True)
def negative(x, /) -> TileOrScalar:
    """Same as `-x`.

    Args:
        x (Tile): input tile.

    Returns:
        Tile:

    Examples:

        .. testcode::
            :template: kernel_wrapper.py

            tx = ct.arange(4, dtype=ct.int32)
            ty = -tx
            print(ty)

        .. testoutput::

            [0, -1, -2, -3]
    """


@_doc_unary_op
@tile_stub
def isnan(x, /) -> TileOrScalar:
    """
    Examples:

        .. testcode::
            :template: kernel_wrapper.py

            tx = ct.full((4,), 1.0, dtype=ct.float32)
            print(ct.isnan(tx))

        .. testoutput::

            [0, 0, 0, 0]
    """
    pass


# ======== Select ==============

@tile_stub
def where(cond, x, y, /) -> Tile:
    """Returns elements chosen from x or y depending on condition.

    Args:
        cond (Tile): Boolean tile of shape `S`.
        x (Tile): Tile of shape `S` and dtype `T`, selected if `cond` is True.
        y (Tile): Tile of shape `S` and dtype `T`, selected if `cond` is False.

    Returns:
        Tile:

    Examples:

        .. testcode::
            :template: kernel_wrapper.py

            cond = ct.arange(4, dtype=ct.int32) >= 2
            x_true = ct.full((4,), 1, dtype=ct.int32)
            x_false = ct.full((4,), -1, dtype=ct.int32)
            y = ct.where(cond, x_true, x_false)
            print(y)

        .. testoutput::

            [-1, -1, 1, 1]
    """


@tile_stub
def extract(x, /, index, shape) -> Tile:
    """Extracts a smaller tile from input tile.

    Partition the input tile into a grid with subtile shape
    and return a tile given the index into the grid. Similar
    to :py:func:`load` but performed on a tile.

    Args:
        x (Tile): input tile.
        index (Shape): Index into the grid of subtiles, not element index.
            Each dimension ``i`` has ``x.shape[i] // shape[i]`` subtiles;
            valid values are ``[0, x.shape[i] // shape[i])``.
            For example, extracting shape ``(4,)`` from a ``(128,)`` tile
            gives 32 subtiles, so valid indices are 0–31.
        shape (Shape): The shape of the extracted tile. Must evenly divide
            ``x.shape`` in every dimension.

    Returns:
        Tile:

    Examples:

        1D tile.

        .. testcode::
            :template: kernel_wrapper.py

            tile = ct.arange(8, dtype=ct.int32)
            sub = ct.extract(tile, (0,), shape=(4,))
            print(f'(0,): {sub}')
            sub = ct.extract(tile, (1,), shape=(4,))
            print(f'(1,): {sub}')

        .. testoutput::

            (0,): [0, 1, 2, 3]
            (1,): [4, 5, 6, 7]

        2D tile.

        .. testcode::
            :template: kernel_wrapper.py

            tile = ct.arange(16, dtype=ct.int32).reshape((4, 4))
            sub = ct.extract(tile, (0, 0), shape=(2, 2))
            print(f'(0, 0): {sub}')
            sub = ct.extract(tile, (0, 1), shape=(2, 2))
            print(f'(0, 1): {sub}')

        .. testoutput::

            (0, 0): [[0, 1], [4, 5]]
            (0, 1): [[2, 3], [6, 7]]
    """


@tile_stub
def insert(x, /, index, value) -> Tile:
    """Stores a smaller tile into a bigger tile.

    Returns a new tile whose elements match ``x``, except in the subtile at
    the given grid ``index``, whose elements match ``value``. This is the
    inverse of :py:func:`extract`: the shape of the inserted subtile is taken
    from ``value``, and ``extract(insert(x, index, value), index,
    value.shape)`` reproduces ``value``.

    Like all tile operations, this does not mutate ``x`` in place; it returns
    a new tile.

    Args:
        x (Tile): destination tile.
        index (Shape): Index into the grid of subtiles, not element index.
            Each dimension ``i`` has ``x.shape[i] // value.shape[i]`` subtiles;
            valid values are ``[0, x.shape[i] // value.shape[i])``.
        value (Tile): subtile to store. Its shape must evenly divide
            ``x.shape`` in every dimension. A 0-d ``value`` is treated as a
            unit subtile.

    Returns:
        Tile:

    Examples:

        1D tile.

        .. testcode::
            :template: kernel_wrapper.py

            tile = ct.arange(8, dtype=ct.int32)
            sub = ct.full((4,), 99, dtype=ct.int32)
            print(f'(0,): {ct.insert(tile, (0,), sub)}')
            print(f'(1,): {ct.insert(tile, (1,), sub)}')

        .. testoutput::

            (0,): [99, 99, 99, 99, 4, 5, 6, 7]
            (1,): [0, 1, 2, 3, 99, 99, 99, 99]

        2D tile.

        .. testcode::
            :template: kernel_wrapper.py

            tile = ct.arange(16, dtype=ct.int32).reshape((4, 4))
            sub = ct.full((2, 2), 99, dtype=ct.int32)
            print(f'(0, 0): {ct.insert(tile, (0, 0), sub)}')
            print(f'(0, 1): {ct.insert(tile, (0, 1), sub)}')

        .. testoutput::

            (0, 0): [[99, 99, 2, 3], [99, 99, 6, 7], [8, 9, 10, 11], [12, 13, 14, 15]]
            (0, 1): [[0, 1, 99, 99], [4, 5, 99, 99], [8, 9, 10, 11], [12, 13, 14, 15]]
    """


# ============ Utility =================

@tile_stub
def printf(format, *args) -> None:
    """Print the values at runtime from the device

    Args:
        format (str): a c-printf style format string
            in the form of ``%[flags][width][.precision][length]specifier``,
            where specifier is limited to integer and float for now, i.e.
            ``[diuoxXeEfFgGaA]``

        *args (tuple[Tile, ...]):
            Only tile input is supported.

    Examples:

        .. testcode::
            :template: kernel_wrapper.py

            tile = ct.full((), 42, dtype=ct.int32)
            ct.printf("value: %d\\n", tile)

        .. testoutput::

            value: 42

    Notes:
        This operation has significant overhead, and should only be used
        for debugging purpose.
    """


@tile_stub
def print(*args, sep: str = ' ', end: str = '\n') -> None:
    """Print values at runtime from the device using Python-style syntax.

    Supports Python f-strings and positional arguments similar to Python's
    built-in ``print()`` function.

    Args:
        *args: Values to print. Each argument can be:
            - A string literal or f-string
            - A tile value (format inferred from dtype: int→``%d``, float→``%f``)
        sep (str): Separator inserted between arguments (default: ``' '``)
        end (str): String appended after the last argument (default: ``'\\n'``)

    Examples:

        .. testcode::
            :template: kernel_wrapper.py

            tile = ct.full((), 42, dtype=ct.int32)
            ct.print(f"value={tile}")
            print(f"value={tile}")

        .. testoutput::

            value=42
            value=42

    Notes:
        This operation has significant overhead, and should only be used
        for debugging purposes.

        F-string expressions must evaluate to tile values. Constant compile-time
        values are supported as string-formatted segments.
    """


@tile_stub
def assert_(cond, /, message=None) -> None:
    """Assert that all elements of the given tile are True.

    Args:
        cond (Tile): Boolean tile.
        message (str): Message to print if condition is false.

    Notes:
        This operation has significant overhead, and should only be used
        for debugging purpose.


    Examples:

        .. testcode::
            :template: kernel_wrapper.py

            tile = ct.full((4,), 5, dtype=ct.int32)
            ct.assert_(tile > 0)
            print("assertion passed")

        .. testoutput::

            assertion passed
    """


@stub(host=False, tile=True, simt=True)
def static_eval(expr, /):
    """Evaluates the given Python expression at compile time.

    The surrounded expression is evaluated using standard Python semantics, not Tile
    semantics. It can reference global variables and local variables from
    the surrounding tile function.

    If a referenced variable is a compile-time constant value, it will be represented
    with a corresponding Python object of that value. For example, a constant integer 3 will
    be passed as a plain ``int`` object of value 3.

    If a referenced variable has dynamic value, such as a tile or an array, it will be passed
    as a proxy object that allows querying compile-time attributes and building symbolic expressions
    from it. For example, if ``x`` is a dynamic tile, it will be represented as a ``ct.Tile``
    object. One can then use ``x.shape`` to obtain the tile shape as a tuple of integers;
    ``x + 1`` will return a new proxy object that represents the symbolic expression ``x + 1``, etc.

    The surrounded expression is allowed to return a proxy object for a dynamic value.
    For example, this can be used to select one of multiple dynamic expressions
    based on a compile-time condition: if ``N`` is an integer constant and ``x``, ``y``
    are dynamic tiles, then one can write ``res = ct.static_eval(x + 1 if N % 2 == 0 else y - 1)``
    to select either ``x + 1`` or ``y - 1`` at compile tile, depending on the parity
    of the integer constant ``N``.

    The symbolic expression building feature is limited to basic arithmetic operations.
    For example, ``ct.static_eval(ct.gather(array, 0))`` will raise an error.

    The surrounded expression must not assign to local variables
    (e.g., via the walrus operator ``:=``).

    Despite being declared as a function, `static_eval()` is treated like a keyword:
    it skips the translation of the surrounded expression according to the Tile semantics.
    Moreover, the expression is allowed to use the full Python syntax, unlike the rest
    of the Tile code, which is limited to a stricter subset of the language.
    """


@stub(host=False, tile=True, simt=True)
def static_assert(condition, message=None, /):
    """Asserts that a condition is true at compile time.

    First, `condition` is evaluated using the same rules as :py:func:`static_eval`:
    it can reference global and local variables, and use the full
    Python syntax, but must not perform any run-time operations.

    The `condition` must evaluate to a compile-time constant boolean.
    If it evaluates to ``True``, compilation continues normally,
    and the `message` expression is not evaluated.

    If `condition` evaluates to ``False``, then the `message` expression is evaluated using
    the :py:func:`static_eval` semantics. If the result of the evaluation is None,
    it is replaced with an empty string. Otherwise, it is converted to a string using
    the builtin ``str()`` function. Then, a :py:class:`StaticAssertionError` is raised
    with the evaluated message string.

    Because `message` is evaluated using the :py:func:`static_eval` semantics,
    it can include useful debug information about local variables, for example:

    .. testcode::
        :template: kernel_wrapper.py

        x = ct.ones((4,), dtype=ct.int32)
        y = ct.ones((4,), dtype=ct.float32)
        ct.static_assert(x.dtype == y.dtype,
                         f"Expected {x} and {y} to have same dtype.")

    .. testoutput::
        :options: +ELLIPSIS, +IGNORE_EXCEPTION_DETAIL

        Traceback (most recent call last):
            ...
        StaticAssertionError: ...Expected ... and ... to have same dtype.

    Since the message is automatically converted to a string, one can use any object
    in its place, for example:

    .. testcode::
        :template: kernel_wrapper.py

        x = ct.ones((4,), dtype=ct.int32)
        ct.static_assert(x.dtype == ct.float32, x)

    .. testoutput::
        :options: +ELLIPSIS, +IGNORE_EXCEPTION_DETAIL

        Traceback (most recent call last):
            ...
        StaticAssertionError: Static assertion failed: <tile[int32, (4,)]>

    Despite being declared as a function, `static_assert()` is treated like a keyword:
    it skips the translation of the surrounded expressions according to the Tile semantics.
    Moreover, the expressions are allowed to use the full Python syntax, unlike the rest
    of the Tile code, which is limited to a stricter subset of the language.
    """


@stub(host=True, tile=True, simt=True)
def static_iter(iterable):
    """Expand an iterable during compilation.

    Can only be used as the iterable of a `for` loop::

        for ... in ct.static_iter(...):
            ...

    The surrounded expression is evaluated using the same rules as :py:func:`static_eval`:
    it can reference global and local variables, and use the full Python syntax,
    but must not perform any run-time operations.

    The expression must return a Python iterable, whose length must not exceed some
    pre-defined number of iterations (currently, 1000). Before any further processing is done,
    the contents of the iterable are saved to a temporary list, and each item is checked
    to be valid, as if it were a result of a :py:func:`static_eval` expression
    (i.e., it must be a supported compile-time constant value or a proxy object
    for a dynamic value such as a tile).

    Finally, for each item of the iterable, the loop body is inlined, with the induction variable(s)
    bound to the item. Loads, stores, and arithmetic in the body retain their runtime
    semantics, subject to compiler optimization. The `break`, `continue`, and `return`
    statements are not allowed inside a `static_iter` loop.

    .. testcode::
        :template: kernel_wrapper.py

        tile = ct.zeros(4, dtype=ct.int32)
        size = 4

        states = ()
        for i in ct.static_iter(range(size)):
            states += (tile + i,)
        print(states)

        new_states = ()
        for i in ct.static_iter(range(size)):
            new_states += (states[(i + 1) % size] + states[i], )
        print(new_states)

    .. testoutput::

        ([0, 0, 0, 0], [1, 1, 1, 1], [2, 2, 2, 2], [3, 3, 3, 3])
        ([1, 1, 1, 1], [3, 3, 3, 3], [5, 5, 5, 5], [3, 3, 3, 3])
    """
    return iterable


@stub(host=True, tile=True, simt=True, compiled_host=True)
def static_exception(exc, /):
    """
    Marks an exception as compile-time.

    Can only be used to wrap the exception of a `raise` statement::

        raise ct.static_exception(...)

    The surrounded expression is evaluated at compile time, using the same rules
    as :py:func:`static_eval`: it can reference global and local variables,
    and use the full Python syntax, but must not perform any run-time operations.

    The expression must return an exception object. The returned exception is then wrapped
    in :py:class:`StaticException` and raised at compile time.

    .. testcode::
        :template: kernel_wrapper.py

        raise ct.static_exception(ValueError("test"))

    .. testoutput::
        :options: +IGNORE_EXCEPTION_DETAIL

        Traceback (most recent call last):
            ...
        StaticException: Exception was raised at compile time (ValueError: test)
    """
    return exc


@stub(host=False, tile=True, simt=True, compiled_host=True)
def ensure_constant(value, /):
    """
    Asserts that the argument is a compile-time constant and returns it.

    For example, this can be used to ensure that an `if` statement is folded at compile time:

    .. testcode::
        :template: kernel_wrapper.py

        if ct.ensure_constant(2 > 1):
             print("Two is greater than one.")
        else:
             ct.static_assert(False)  # This branch will be discarded

    .. testoutput::

        Two is greater than one.

    :py:class:`StaticAssertionError` is raised if the argument is not a compile-time constant:

    .. testcode::
        :template: kernel_wrapper.py

        ct.ensure_constant(ct.bid(0))

    .. testoutput::
        :options: +ELLIPSIS, +IGNORE_EXCEPTION_DETAIL

        Traceback (most recent call last):
            ...
        StaticAssertionError: Argument of ensure_constant() is not a compile-time constant
    """


@tile_stub
def grid_dependency_control_wait() -> None:
    """
    Wait for the preceding kernel in a programmatic dependent launch to finish.

    After the wait completes, predecessor-produced memory is visible to
    subsequent operations in the dependent kernel.
    """


@tile_stub
def grid_dependency_control_launch_dependents() -> None:
    """
    Allow a programmatically dependent successor kernel to begin scheduling.

    This operation does not imply that the producer has completed or that its
    memory writes are visible to the dependent kernel.
    """
