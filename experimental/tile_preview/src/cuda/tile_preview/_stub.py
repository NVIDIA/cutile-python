# SPDX-FileCopyrightText: Copyright (c) <2026> NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

from typing import Any, Callable, Tuple

from cuda.tile._execution import tile_stub

from ._types import (
    InputFragment, InputOutputFragment, OutputFragment, ScratchSharedMem, Synchronization, Tilelib,
)


@tile_stub
def foreign_call(
    *,
    tilelibs: Tuple[Tilelib, ...],
    symbol_name: str,
    constant_params: Tuple[Any, ...],
    inputs: Tuple[Any, ...],
    output_types: Tuple[Any, ...],
) -> Tuple[Any, ...]:
    """Calls a foreign function supplied by a TileIR library (``.tilelib`` file).

    Requires TileIR bytecode version 13.5 or later.

    Args:
        tilelibs (tuple[Tilelib, ...]): A non-empty tuple containing the TileIR
            libraries (``.tilelib`` files) needed by the call. A library's
            version must be incremented whenever it or one of its dependencies
            changes.
        symbol_name (str): Name of the function to call. Must be a non-empty
            compile-time constant string.
        constant_params (tuple): Compile-time constant arguments forwarded to
            the library to dispatch the implementation. Each element must be
            an ``int``, ``str``, or ``cuda.tile`` dtype.
        inputs (tuple): Runtime inputs passed to the callee. Each element must
            be a tile or scalar.
        output_types (tuple): Descriptors for returned values. Use a dtype for
            a scalar, or ``(dtype, shape)`` for a tile with an explicit shape.

    Returns:
        tuple: One result value per entry in `output_types`, in order.

    Examples:

        @ct.kernel
        def kernel(src, dst):
            tile = ct.load(src, (0, 0), shape=(8, 8))
            result, info = tile_preview.foreign_call(
                tilelibs=(
                    tile_preview.Tilelib(
                        path="cholesky.tilelib",
                        version="1.0.0",
                    ),
                ),
                symbol_name="cholesky",
                constant_params=("lower", ct.float32),
                inputs=(tile,),
                output_types=(
                    (ct.float32, (8, 8)),
                    ct.int32,
                ),
            )
            ct.store(dst, (0, 0), result)
    """


@tile_stub
def simt_call(
    function: Callable,
    args: Tuple[InputFragment | OutputFragment | InputOutputFragment | ScratchSharedMem, ...],
    synchronization: Synchronization = Synchronization.NONE,
) -> Tuple[Any, ...]:
    """Calls a ``cuda.lang`` SIMT function from a tile kernel.

    Requires TileIR bytecode version 13.6 or later.

    The function is compiled with ``cuda.lang`` and runs once per participating thread. Each
    entry of `args` is passed to it as one argument. A fragment is passed as a
    ``cuda.lang`` array of the thread's buffer, with the shape and strides of its memory layout;
    ``OutputFragment`` and ``InputOutputFragment`` entries are returned as results.
    A ``ScratchSharedMem`` entry is passed as an array in shared memory.

    Args:
        function: A Python function written with ``cuda.lang``. It must take
            one parameter per entry of `args`, in the same order. It must be defined outside
            the kernel, and it cannot be a lambda.
        args (tuple[InputFragment | OutputFragment | InputOutputFragment | ScratchSharedMem, ...]):
            One entry per parameter of `function`, in order. A fragment passes a tile; a
            ``ScratchSharedMem`` gives the function a buffer of shared memory as an array to
            use as scratch space, and produces no result. At least one entry must be a fragment.
        synchronization (Synchronization): The widest cooperative synchronization domain the
            function uses.

    Returns:
        tuple: One tile per ``OutputFragment`` or ``InputOutputFragment``, in order.

    Examples:

        A block-wide inclusive prefix sum (Kogge-Stone), using shared memory as scratch space:

        .. testcode::
            :template: setup_only.py

            import cuda.lang as cl
            from cuda import tile_preview

            THREADS = 128
            ROUNDS = THREADS.bit_length() - 1

            def scan_simt(
                source: cl.Array,
                destination: cl.Array,
                shared_mem: cl.Array,
            ):
                tid = cl.thread_index(0)
                shared_mem[tid] = source[0]
                cl.barrier_sync_block()
                for step in range(ROUNDS):
                    offset = 1 << step
                    value = shared_mem[tid]
                    if tid >= offset:
                        value += shared_mem[tid - offset]
                    cl.barrier_sync_block()
                    shared_mem[tid] = value
                    cl.barrier_sync_block()
                destination[0] = shared_mem[tid]

            @ct.kernel(num_worker_warps=THREADS // 32)
            def kernel(src, dst):
                tile = ct.load(src, (0,), shape=(THREADS,))
                result, = tile_preview.simt_call(
                    scan_simt,
                    (
                        tile_preview.InputFragment(
                            data=tile,
                            memory_space=tile_preview.MemorySpace.LOCAL,
                            memory_layout=((1,), (1,)),
                            fragmap=((1, THREADS, 1), (0, 1, 0))),
                        tile_preview.OutputFragment(
                            memory_space=tile_preview.MemorySpace.LOCAL,
                            memory_layout=((1,), (1,)),
                            fragmap=((1, THREADS, 1), (0, 1, 0)),
                            output_type=(ct.int32, (THREADS,))),
                        tile_preview.ScratchSharedMem(shape=(THREADS,), dtype=ct.int32),
                    ),
                    synchronization=tile_preview.Synchronization.CTA,
                )
                ct.store(dst, (0,), result)

            src = torch.ones(THREADS, dtype=torch.int32, device='cuda:0')
            dst = torch.zeros(THREADS, dtype=torch.int32, device='cuda:0')
            ct.launch(stream, (1,), kernel, (src, dst))
            print(dst[:6].tolist())

        .. testoutput::

            [1, 2, 3, 4, 5, 6]
    """


@tile_stub
def simt_map(
    function: Callable,
    tile: Any,
) -> Any:
    """Applies a ``cuda.lang`` function to every element of a tile.

    Requires TileIR bytecode version 13.6 or later.

    Every element is an independent invocation of `function`. The function is compiled with
    ``cuda.lang``.

    Args:
        function: A Python function written with ``cuda.lang``. It must take one element and
            return one element. It must be defined outside the kernel, and it cannot be a lambda.
        tile: The tile to map, of any shape and at least one dimension.

    Returns:
        A tile of the same shape and dtype as `tile`.

    Examples:

        .. testcode::
            :template: setup_only.py

            from cuda import tile_preview

            def popcount(n):
                count = 0
                while n != 0:
                    n = n & (n - 1)
                    count += 1
                return count

            @ct.kernel
            def kernel(src, dst):
                tile = ct.load(src, (ct.bid(0),), shape=(256,))
                result = tile_preview.simt_map(popcount, tile)
                ct.store(dst, (ct.bid(0),), result)

            src = torch.arange(1024, device='cuda:0', dtype=torch.int32)
            dst = torch.zeros_like(src)
            ct.launch(stream, (4,), kernel, (src, dst))
            print(dst[:10].tolist())

        .. testoutput::

            [0, 1, 1, 2, 1, 2, 2, 3, 1, 2]
    """
