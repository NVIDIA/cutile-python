# SPDX-FileCopyrightText: Copyright (c) <2026> NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0
from cuda.tile import _cext
from cuda.lang._enums import (
    AxisOrder,
    SwizzleSpan,
    SwizzleAtomicity,
    TensorMapInterleave,
    TensorMapFloatOOBFill,
    TensorMapL2Promotion,
)
from cuda.lang._execution import stub, simt_stub
from cuda.lang._datatype import tensor_map_descriptor
from .types import Pointer

TensorMapDataType = _cext.TensorMapDataType


class TensorMap:
    """Immutable opaque tensor-map descriptor value.

    Created by :func:`tensor_map_tiled`. A kernel argument receives a pointer
    to its own read-only copy of this value. Descriptor fields are not exposed
    as language metadata. The referenced tensor data remains mutable.

    The caller must keep the memory referenced by the descriptor alive until
    all GPU operations using it have completed. This value does not own that memory.
    """

    __slots__ = ("_data",)

    def __new__(cls):
        raise TypeError("Use tensor_map_tiled() to create a TensorMap")

    @classmethod
    def _from_bytes(cls, data: bytes):
        if type(data) is not bytes or len(data) != _cext._TENSOR_MAP_DESCRIPTOR_BYTES:
            raise ValueError("Expected 128 descriptor bytes")
        value = object.__new__(cls)
        object.__setattr__(value, "_data", data)
        return value

    def __setattr__(self, name, value):
        raise AttributeError("TensorMap values are immutable")

    def __delattr__(self, name):
        raise AttributeError("TensorMap values are immutable")

    def __bytes__(self) -> bytes:
        return self._data

    @property
    def dtype(self):
        return tensor_map_descriptor

    @property
    def _cuda_lang_tensor_map_bytes(self):
        return self._data


@simt_stub
def tensor_map_replace(
            descriptor: Pointer,
            *,
            address: Pointer | None = None,
            interleave: TensorMapInterleave | None = None,
            fill_mode: TensorMapFloatOOBFill | None = None,
            element_type: TensorMapDataType | None = None,
            swizzle_atomicity: SwizzleAtomicity | None = None,
            swizzle_span: SwizzleSpan | None = None,
            rank: int | None = None,
            global_dim: tuple[int, int] | tuple[tuple[int, int], ...] | None = None,
            global_stride: tuple[int, int] | tuple[tuple[int, int], ...] | None = None,
            box_dim: tuple[int, int] | tuple[tuple[int, int], ...] | None = None,
            element_stride: tuple[int, int] | tuple[tuple[int, int], ...] | None = None,
) -> None:
    """Replace fields of a tiled tensor-map descriptor in place.

    This function updates the storage addressed by ``descriptor`` and returns
    ``None``. Keyword arguments set to ``None`` leave their fields unchanged.
    Enum arguments must be compile-time constants and are mapped to the
    selector encodings in the `PTX tensormap.replace reference
    <https://docs.nvidia.com/cuda/parallel-thread-execution/#data-movement-and-conversion-instructions-tensormap-replace>`_.

    Replacements are applied in parameter declaration order, regardless of
    keyword order at the call site. Within a tuple of pairs, replacements
    are applied in tuple order.

    ``global_dim``, ``global_stride``, ``box_dim``, and ``element_stride`` each
    accept a single pair or a tuple of pairs. Axis and stride
    indices must be compile-time integers in descriptor order, but replacement
    values may be runtime integers.

    :Target: Requires SM90a or a supported newer target. Some fields and values
        have additional target requirements, see the PTX reference.
    :Memory: ``descriptor`` must point to writable tiled-descriptor storage in
        :attr:`MemorySpace.GLOBAL` or block-local :attr:`MemorySpace.SHARED`.
        A descriptor passed as a kernel argument is read-only, copy its value
        into writable storage before updating it.
    :Participation: :ref:`Single-thread issue <api-participation>` per update.
    :Ordering: Updates are weak memory operations. Synchronize threads that
        modify or read the descriptor, and establish the required tensormap
        proxy ordering before TMA consumes it. Copy modified shared-memory
        descriptors to global memory before using them in a TMA copy. See
        the `CUDA guide to using modified tensor maps
        <https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/async-copies.html#usage-of-a-modified-tensor-map>`_.

    Args:
        descriptor: Pointer to writable descriptor storage.
        address: New global-memory base pointer for the described tensor,
            encoded as a 64-bit address. The pointer must satisfy the
            descriptor's alignment requirements.
        interleave (const TensorMapInterleave): Global-memory interleave
            layout. Interleaved maps require rank at least three. A 32-byte
            interleave requires 32-byte aligned global addresses and byte
            strides, and 32-byte swizzling.
        fill_mode (const TensorMapFloatOOBFill): Out of bounds fill mode,
            compatible with the descriptor's element type. See
            :class:`TensorMapFloatOOBFill` for fill-mode behavior.
        element_type (const TensorMapDataType): Element type of the described
            tensor.
        swizzle_atomicity (const SwizzleAtomicity): Atomicity within the
            shared-memory swizzle pattern. Must be compatible with
            ``swizzle_span``. Unavailable on SM90a, see the PTX reference for
            supported targets.
        swizzle_span (const SwizzleSpan): Shared-memory swizzle span. Accepts
            ``SWIZZLE_NONE``, ``SWIZZLE_32B``, ``SWIZZLE_64B``, or
            ``SWIZZLE_128B``. Select atomicity separately with
            ``swizzle_atomicity``. Other descriptor fields must remain
            compatible with the selected span.
        rank: Desired tensor rank, from 1 to 5, passed as a 32-bit integer
            operand. This function converts it to PTX's zero-based rank
            encoding. Dimension and stride fields must be valid for the
            resulting rank.
        global_dim: An ``(axis, extent)`` pair or a tuple of such pairs.
            Each extent is measured in elements and passed as a 32-bit
            integer operand.
        global_stride: An ``(axis, stride)`` pair or a tuple of such pairs.
            Axis ``i`` selects the byte stride for descriptor axis
            ``i``, descriptor axis 0 is contiguous and therefore cannot be selected.
            Each stride is passed as a 64-bit integer operand and must satisfy
            the CUDA tensor-map stride requirements.
        box_dim: An ``(axis, extent)`` pair or a tuple of such pairs. Each
            extent describes the traversal box along that descriptor axis
            and is passed as a 32-bit integer operand.
        element_stride: An ``(axis, step)`` pair or a tuple of such pairs.
            Each step is a sampling interval in elements, from 1 to 8,
            passed as a 32-bit integer operand. With
            ``interleave=TensorMapInterleave.NONE``, the step for axis zero
            is ignored. For axes where the step applies, TMA loads
            ``ceil(box_dim[axis] / step)`` elements along that axis. This
            differs from the byte pitch set by ``global_stride``.

    The caller must ensure that the updated fields describe a valid layout.
    See the `CUDA Driver API tensor-map documentation
    <https://docs.nvidia.com/cuda/cuda-driver-api/cuda_driver_api/group__CUDA__TENSOR__MEMORY.html>`_
    for layout and alignment requirements.
    """


def _normalize_order(
    order: tuple[int, ...] | AxisOrder, rank: int
) -> tuple[int, ...]:
    if order is AxisOrder.KEEP:
        return tuple(range(rank))
    if order is AxisOrder.REVERSE:
        return tuple(range(rank - 1, -1, -1))
    if not isinstance(order, tuple):
        raise TypeError("order must be an AxisOrder or an axis permutation")
    if len(order) != rank:
        raise ValueError("order must be a permutation of all array axes")

    result = []
    seen = set()
    for axis in order:
        if not isinstance(axis, int) or isinstance(axis, bool):
            raise TypeError("order must contain only integers")
        if axis < 0:
            axis += rank
        if not 0 <= axis < rank or axis in seen:
            raise ValueError("order must be a permutation of all array axes")
        result.append(axis)
        seen.add(axis)
    return tuple(result)


@stub(host=True, tile=False, simt=False, compiled_host=True)
def tensor_map_tiled(array,
                     tile_shape: int | tuple[int, ...],
                     *,
                     order: tuple[int, ...] | AxisOrder = AxisOrder.KEEP,
                     interleave: TensorMapInterleave = TensorMapInterleave.NONE,
                     swizzle_span: SwizzleSpan = SwizzleSpan.SWIZZLE_NONE,
                     swizzle_atomicity: SwizzleAtomicity = SwizzleAtomicity.SWIZZLE_ATOMICITY_16B,
                     l2_promotion: TensorMapL2Promotion =
                     TensorMapL2Promotion.NONE,
                     oob_fill: TensorMapFloatOOBFill =
                     TensorMapFloatOOBFill.NONE) -> TensorMap:
    """Create a tiled tensor-map descriptor for TMA access to a global array.

    Call this function from Python or a :func:`host_entry`, then pass the
    resulting :class:`TensorMap` to a kernel through :func:`launch`. The
    ``order``, ``interleave``, ``swizzle_span``, ``swizzle_atomicity``,
    ``l2_promotion``, and ``oob_fill`` arguments must be compile-time constants.

    Args:
        array: Global array supplying the element type, base address, shape,
            and strides. Its rank must be between one and five.
        tile_shape (int | tuple[int, ...]): Tile extents in descriptor-axis
            order: ``tile_shape[i]`` covers array axis ``order[i]``. Each extent
            is a positive integer no greater than 256. For a one-dimensional
            array, an integer is equivalent to a one-element tuple. May contain runtime
            integers inside a :func:`host_entry`.
        order (tuple[int, ...] | AxisOrder): Permutation mapping descriptor axes to
            array axes, applied to the array's shape and strides. ``tile_shape``
            and copy coordinates are supplied in the resulting descriptor order.
            Descriptor axis zero must have an array stride of one element.
            ``AxisOrder.KEEP`` selects ``(0, 1, ..., array.ndim - 1)`` and
            ``AxisOrder.REVERSE`` reverses that order. An explicit permutation such as
            ``(1, 0, 2)`` may also be used.
        interleave (TensorMapInterleave): Global-memory interleave mode.
        swizzle_span (SwizzleSpan): Shared-memory swizzle span.
        swizzle_atomicity (SwizzleAtomicity): Atomicity within the shared-memory
            swizzle pattern. Defaults to 16B; other atomicities require a 128B span.
        l2_promotion (TensorMapL2Promotion): L2-promotion size encoded in the
            descriptor.
        oob_fill (TensorMapFloatOOBFill): Floating-point out-of-bounds fill
            behavior encoded in the descriptor.

    Returns:
        TensorMap: Immutable value containing the descriptor bytes. A kernel
        launch copies the value into parameter storage and passes a pointer to
        ``tensor_map_descriptor`` for that copy.

    Notes:
        If ``order[i] == j``, descriptor axis ``i`` describes array axis ``j``.
        Descriptor axis zero is the innermost TMA dimension, so its array stride
        must be one element. Other strides must be positive and satisfy the
        CUDA tensor-map alignment requirements. With ``P = order``, array shape
        ``S``, and element strides ``T``, the descriptor encodes::

            descriptor_shape[i]  = S[P[i]]
            descriptor_stride[i] = T[P[i]]

        The ``src_coordinates`` of
        :func:`copy_async_bulk_tensor_global_to_shared` and ``dst_coordinates``
        of :func:`copy_async_bulk_tensor_shared_to_global` follow this axis
        order. Global strides describe global memory, not shared memory.

        For :data:`~cuda.lang.float4_e2m1fn_x2` arrays, TMA uses byte elements.
        ``tile_shape`` and copy coordinates count packed pairs, with two FP4
        values per byte.

        For ``interleave=TensorMapInterleave.NONE``, a descriptor coordinate
        ``d`` selects the global element offset::

            global_offset(d) = sum(
                d[i] * descriptor_stride[i] for i in range(array.ndim)
            )

        Before an optional swizzle, TMA packs the box densely in shared memory
        with descriptor axis zero fastest. For tile shape ``(T0, T1, ..., Tn)``
        and local coordinate ``(d0, d1, ..., dn)``, the logical shared-memory
        element offset is::

            d0 + T0 * (d1 + T1 * (d2 + ... + T[n - 1] * dn))

        Thus a rank-three descriptor with axes ``(D0, D1, D2)`` has
        outermost-to-innermost shared-memory nesting ``[D2][D1][D0]``.
        Swizzling changes physical shared-memory addresses, not logical tile
        coordinates or global-memory addresses. With noninterleaved data and a
        32-, 64-, or 128-byte swizzle span, the first tile extent times the element
        size must not exceed the swizzle span. The shared-memory destination
        must also meet the alignment requirements of the selected span and atomicity.

        Interleaved maps require rank at least three. The 32-byte interleave
        mode requires a 32-byte aligned base address and byte strides, and
        ``SWIZZLE_32B``. See the `PTX interleave layout
        <https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#interleave-layout>`_
        for channel-slice organization and the `CUDA Driver API tensor-map
        documentation
        <https://docs.nvidia.com/cuda/cuda-driver-api/cuda_driver_api/group__CUDA__TENSOR__MEMORY.html>`_
        for encoding restrictions.

        A valid tensor map may still produce a layout unsuitable for its
        consumer. See :class:`Tcgen05SharedMemoryDescriptor` for arranging
        swizzled matrix operands consumed by :func:`tcgen05_mma`.

    Examples:
        For an array with shape ``(M, K)`` and strides ``(K, 1)``, make K the
        first descriptor axis::

            # Descriptor axes are (K, M); TMA coordinates are (k, m).
            a_map = cl.tensor_map_tiled(
                a,
                (BLOCK_K, BLOCK_M),
                order=cl.AxisOrder.REVERSE,
            )
    """
    if not isinstance(interleave, TensorMapInterleave):
        raise TypeError(
            f"interleave must be a TensorMapInterleave, got {type(interleave).__name__}"
        )
    if not isinstance(swizzle_span, SwizzleSpan):
        raise TypeError(
            f"swizzle_span must be a SwizzleSpan, got {type(swizzle_span).__name__}"
        )
    if not isinstance(swizzle_atomicity, SwizzleAtomicity):
        raise TypeError(
            f"swizzle_atomicity must be a SwizzleAtomicity, got {type(swizzle_atomicity).__name__}"
        )
    if not isinstance(l2_promotion, TensorMapL2Promotion):
        raise TypeError(
            "l2_promotion must be a TensorMapL2Promotion, "
            f"got {type(l2_promotion).__name__}"
        )
    if not isinstance(oob_fill, TensorMapFloatOOBFill):
        raise TypeError(
            "oob_fill must be a TensorMapFloatOOBFill, "
            f"got {type(oob_fill).__name__}"
        )
    if type(tile_shape) is int:
        tile_shape = (tile_shape,)
    order = _normalize_order(order, len(tile_shape))
    data = _cext._tensor_map_tiled(
            array,
            tile_shape,
            order,
            interleave.value,
            swizzle_span.value,
            swizzle_atomicity.value,
            l2_promotion.value,
            oob_fill.value,
            )
    return TensorMap._from_bytes(data)
