.. SPDX-FileCopyrightText: Copyright (c) <2026> NVIDIA CORPORATION & AFFILIATES. All rights reserved.
..
.. SPDX-License-Identifier: Apache-2.0

.. currentmodule:: cuda.lang

.. _data-tensor-map-descriptor-pointers:

Tensor-Map Descriptor Values and Pointers
=========================================

:func:`tensor_map_tiled` returns an immutable :class:`TensorMap` value containing
the descriptor bytes. The caller must keep the memory referenced by the
descriptor alive until all kernels using it have completed.

Passing a descriptor from Python to a kernel copies the descriptor into device
parameter storage as a grid constant and passes a pointer to it as the kernel
argument. A :func:`host_entry` can create a descriptor with
:func:`tensor_map_tiled` and pass it to a kernel in the same way. Passing an
existing Python ``TensorMap`` into a ``host_entry`` is currently unsupported.
See :ref:`language-entry-arguments` for the other entry argument types.

In device code, the pointer can be used directly for an async copy. Loading
from this pointer produces an opaque descriptor value
that can be stored into another descriptor pointer. For example::

    shared_ptr = cl.shared_array(1, cl.tensor_map_descriptor, alignment=128).pointer()
    if cl.thread_index(0) == 0:
        shared_ptr[0] = tmap_ptr.load()
    cl.barrier_sync_block_aligned()


Swizzle Span and Atomicity
--------------------------

:func:`tensor_map_tiled` accepts two separate layout choices:

* ``swizzle_span`` (:class:`SwizzleSpan`) selects the span of the shared-memory
  swizzle pattern. It defaults to ``SWIZZLE_NONE``.
* ``swizzle_atomicity`` (:class:`SwizzleAtomicity`) selects the granularity of
  that pattern. It defaults to ``SWIZZLE_ATOMICITY_16B``.

Both arguments must be compile-time constants in a :func:`host_entry`. The
following combinations are accepted; target, alignment, and copy-direction
requirements still apply:

.. list-table::
   :header-rows: 1

   * - Swizzle span
     - Swizzle atomicity
   * - ``SWIZZLE_NONE``
     - ``SWIZZLE_ATOMICITY_16B`` (default; no swizzling)
   * - ``SWIZZLE_32B`` or ``SWIZZLE_64B``
     - ``SWIZZLE_ATOMICITY_16B``
   * - ``SWIZZLE_128B``
     - ``SWIZZLE_ATOMICITY_16B``, ``SWIZZLE_ATOMICITY_32B``,
       ``SWIZZLE_ATOMICITY_32B_FLIP_8B``, or ``SWIZZLE_ATOMICITY_64B``

:func:`tensor_map_replace` can update ``swizzle_span`` and
``swizzle_atomicity`` independently in writable descriptor storage. An omitted
argument leaves its field unchanged; the caller must ensure that the resulting
pair is compatible.

When MMA consumes the copied data, its :class:`Tcgen05SharedMemoryDescriptor`
must describe the same span and atomicity as the tensor map. The MMA descriptor
supports fewer combinations: 16B atomicity for every span, and 32B atomicity
with a 128B span. Its layout and element-type requirements must also be met;
see :class:`Tcgen05SharedMemoryDescriptor`.
