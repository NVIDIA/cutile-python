# SPDX-FileCopyrightText: Copyright (c) <2025> NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

from typing import TypeVar, Generic, Optional
from dataclasses import dataclass

import cuda.lang as cl
from cuda.lang._execution import simt_stub, function
from cuda.lang._exception import TypeCheckingError
from cuda.tile._stub import (
    Array as TileArray,
    cdiv as tile_cdiv,
    static_assert,
    static_eval,
)
from cuda.lang._enums import AtomicOp, MemoryOrder, ShuffleKind
from cuda.tile._memory_model import MemoryScope, MemorySpace
from cuda.lang._datatype import DType, bool_, uint32, uint64
from .types import OpaqueValue, Pointer, Scalar, Vector
from cuda.tile._cext import _tensor_to_ir_var

T = TypeVar("T")


class LocalArrayContextManager(Generic[T]):
    @simt_stub
    def __enter__(self) -> "Array[T]": ...

    @simt_stub
    def __exit__(self, exc_type, exc_val, exc_tb): ...


class Array(TileArray, Generic[T]):
    """
    N-dimensional array type.

    Indexing every dimension with an integer accesses one element.
    Partial indexing or slices return an ``Array`` view.

    Examples:

    .. testcode::
        :template: kernel_wrapper.py

        array = cl.shared_array(4, cl.int32)

        # Integer indexing.
        array[1] = 7
        print(array[1])

        # Slice indexing returns a view.
        array_view = array[1:3]
        array_view[0] = 9
        print(array[1])

    .. testoutput::

        7
        9
    """

    @staticmethod
    @simt_stub(compiled_host=True)
    def from_parts(
        pointer: Pointer,
        shape: int | tuple[int, ...],
        strides: int | tuple[int, ...] | None = None,
    ) -> "Array[T]":
        """Create an array from a pointer, shape, and optional strides.

        The pointer sets the array data type, so the pointer must be typed.
        If ``strides`` is ``None``, the array uses contiguous row-major strides.

        Args:
            pointer: Typed pointer to the first array element.
            shape: Number of elements in each array dimension.
            strides: Step in elements for each dimension.

        Returns:
            Array that refers to the memory at ``pointer``.

        Examples:

        .. testcode::
            :template: kernel_wrapper.py

            smem_array = cl.shared_array(1, cl.int32)
            smem_array[0] = 5

            smem_ptr = smem_array.pointer()
            smem_array_2 = cl.Array.from_parts(smem_ptr, 1)

            # Assignment through the new array changes memory referenced by the
            # original array.
            smem_array_2[0] = 7
            print(smem_array[0])

        .. testoutput::

            7
        """

    @property
    @simt_stub(compiled_host=True)
    def dtype(self): ...

    @property
    @simt_stub(compiled_host=True)
    def ndim(self): ...

    @property
    @simt_stub(compiled_host=True)
    def shape(self): ...

    @property
    @simt_stub(compiled_host=True)
    def strides(self): ...

    @simt_stub(compiled_host=True)
    def pointer(
        self, index_or_indices: int | tuple[int, ...] | None = None
    ) -> "Pointer":
        """Return a pointer to an array element.

        With no index, return a pointer to the first element. With a scalar
        index or tuple of scalar indices, return a pointer to the specified
        element. This is equivalent to ``&array[index]`` in CUDA C++.
        """
        ...

    @simt_stub(compiled_host=True)
    def permute(self, dims: Optional[tuple[int, ...]] = None) -> "Array[T]":
        """Return an array view with its dimensions reordered.

        Args:
            dims: Compile time constant tuple specifying the input axis for
                  each output axis. If ``None``, reverse the order of all axes.
        """
        ...

    @simt_stub
    def __setitem__(self, indices: int | tuple[int, ...], value: T):
        """Assign ``value`` to index given by ``indices``.
        Equivalent to ``self.pointer(indices).store(value)``.
        """
        ...

    @simt_stub
    def __getitem__(self, indices: int | slice | tuple[int | slice, ...]) -> T | "Array[T]":
        """Retrieve value or view given by ``indices``.
        When every dimension is indexed by an integer, this is equivalent to
        ``self.pointer(indices).load()``.
        Partial indexing or slices return an ``Array`` view.
        """
        ...


@simt_stub(host=True, compiled_host=True)
def dtype_of(value, /) -> DType:
    """
    Returns the data type of a scalar, pointer, or vector value.
    """
    if isinstance(value, Scalar | Pointer | Vector | OpaqueValue):
        return _tensor_to_ir_var(value).get_type().tensor_dtype()
    elif isinstance(value, bool | int | float):
        from cuda.tile._ir.typing_support import dtype_of_constant_scalar
        return dtype_of_constant_scalar(value)
    else:
        raise TypeCheckingError(
            f"dtype_of() expects a scalar, pointer, or vector as the argument,"
            f" got {type(value)}"
        )


FULL_MASK = 0xFFFFFFFF


@simt_stub
def environment_register(register: int, /) -> uint32:
    """Read a driver environment register as a ``uint32``.

    Args:
        register (const int): Register index, from 0 through 31.

    The semantics of these registers is defined in the driver documentation
    """


@dataclass(frozen=True)
class _GridWorkspace:
    """
    ``valid`` is true when the workspace pointer is nonnull. Only then are
    ``workspace_size`` and ``barrier`` valid. ``barrier`` points to the shared
    counter. When invalid, the size is zero and the barrier pointer is null.
    """
    valid: bool_
    workspace_size: uint32
    barrier: Pointer


@function()
def _driver_grid_workspace() -> _GridWorkspace:
    """Read the CUDA driver's grid-wide workspace.

    This uses the driver's internal workspace layout for cooperative launches.
    """
    high = uint64(environment_register(1))
    low = uint64(environment_register(2))
    address = (high << 32) | low
    workspace = cl.bitcast(address, cl.pointer_dtype(uint32, MemorySpace.GLOBAL))
    if address == 0:
        return _GridWorkspace(bool_(False), uint32(0), workspace)
    return _GridWorkspace(bool_(True), workspace[0], workspace + 1)


@function(host=True)
def full_mask() -> int:
    """Return a warp mask with all lanes selected."""
    return FULL_MASK


@simt_stub
def thread_index(axis: int, /) -> int:
    """Gets the index of the current thread in a block.

    `axis` must be an integer constant equal to 0, 1 or 2.

    For each `axis`, the returned value is an ``int32`` guaranteed to satisfy

        0 <= thread_index(axis) < thread_count(axis).
    """


@simt_stub
def thread_count(axis: int, /) -> int:
    """Gets the number of threads in a block.

    `axis` must be an integer constant equal to 0, 1 or 2.
    Returns an ``int32``.
    """


@simt_stub
def block_index(axis: int, /) -> int:
    """Gets the index of the current block in the grid.

    `axis` must be an integer constant equal to 0, 1 or 2.

    For each `axis`, the returned value is an ``int32`` guaranteed to satisfy

        0 <= block_index(axis) < block_count(axis).
    """


@simt_stub
def block_count(axis: int, /) -> int:
    """Gets the total number of blocks in the grid.

    `axis` must be an integer constant equal to 0, 1 or 2.
    Returns an ``int32``.
    """


@function()
def lane_index() -> int:
    """
    Gets the index of the current thread within its warp.

    The returned value is an ``int32`` guaranteed to satisfy

        0 <= lane_index() < lane_count().
    """
    return nvvm.read_ptx_sreg_laneid()


@function()
def lane_count() -> int:
    """Gets the number of threads in a warp (also known as warp size).

    Returns a loosely typed constant.
    """
    return 32


@function()
def warp_index() -> int:
    """Gets the current virtual warp index within its thread block."""
    tx, ty, tz = thread_index(0), thread_index(1), thread_index(2)
    bdx, bdy = thread_count(0), thread_count(1)
    tid = tx + ty * bdx + tz * bdx * bdy
    return tid // lane_count()


@function()
def warp_count() -> int:
    bdx, bdy, bdz = thread_count(0), thread_count(1), thread_count(2)
    return (bdx * bdy * bdz - 1) // lane_count() + 1


@simt_stub
def cluster_index(axis: int, /) -> int:
    """Gets the index of the current cluster in the grid.

    `axis` must be an integer constant equal to 0, 1 or 2.

    For each `axis`, the returned value is an ``int32`` guaranteed to satisfy

        0 <= cluster_index(axis) < cluster_count(axis).
    """


@simt_stub
def cluster_count(axis: int, /) -> int:
    """Gets the total number of clusters in the grid.

    `axis` must be an integer constant equal to 0, 1 or 2.
    Returns an ``int32``.
    """


@simt_stub
def block_in_cluster_index(axis: int, /) -> int:
    """Gets the index of the current block within its cluster.

    `axis` must be an integer constant equal to 0, 1 or 2.

    For each `axis`, the returned value is an ``int32`` guaranteed to satisfy

        0 <= block_in_cluster_index(axis) < block_in_cluster_count(axis).
    """


@simt_stub
def block_in_cluster_count(axis: int, /) -> int:
    """Get the number of blocks in a cluster.

    `axis` must be an integer constant equal to 0, 1 or 2.
    Returns an ``int32``.
    """


@simt_stub
def shared_array(
    shape: int | tuple[int, ...],
    dtype: DType,
    dynamic: bool = False,
    alignment: int | None = None,
) -> Array[T]:
    """Create an on-device array in shared memory.

    Args:
        shape (int | tuple[int, ...]):
        dtype (DType):
        dynamic (bool):
        alignment (int | None):

    Shared allocations cannot occur inside runtime control flow. They can follow
    other statements, and static shared arrays can be created in helpers called
    outside runtime control flow. Their storage has the lifetime of the owning
    block.
    The optional alignment is specified in bytes and must be a positive power of
    two.

    By default, ``shape`` must be a compile-time constant, and the compiler fixes
    the allocation size per block. With ``dynamic=True``, :func:`launch` computes
    the required shared memory per block at launch time. Shape dimensions can be
    constants or direct references to ``int32`` kernel parameters.

    Static shared memory example:

    .. testcode::
        :template: setup_only.py

        @cl.kernel
        def kernel():
            shmem = cl.shared_array(32, cl.int32)
            tx = cl.thread_index(0)
            if tx == 0:
                shmem[0] = 42

            cl.barrier_sync_block_aligned()

            if tx == 1:
                print(f"thread id {tx} sees shmem[0] = {shmem[0]}")

        cl.launch(stream, (1,), (2,), kernel, ())

    .. testoutput::

        thread id 1 sees shmem[0] = 42

    Dynamic shared memory example:

    .. testcode::
        :template: setup_only.py

        @cl.kernel
        def kernel(n):
            shmem = cl.shared_array(n, cl.int32, dynamic=True)
            tx = cl.thread_index(0)
            if tx == 0:
                shmem[0] = 42

            cl.barrier_sync_block_aligned()

            if tx == 1:
                print(f"thread id {tx} sees shmem[0] = {shmem[0]}")

        cl.launch(stream, (1,), (2,), kernel, (32,))

    .. testoutput::

        thread id 1 sees shmem[0] = 42
    """


@simt_stub
def local_array(
    shape: int | tuple[int, ...],
    dtype: DType,
    alignment: int | None = None,
) -> LocalArrayContextManager:
    """Create an array with storage private to a thread.

    Its values can often remain in registers, especially when indices are known
    at compile time, so using it does not necessarily cause local-memory traffic.
    Actual storage depends on the access pattern and register requirements.
    Inspect generated code and profiling results before treating a local array
    as a performance bottleneck.

    Args:
        shape (int | tuple[int, ...]):
        dtype (DType):
        alignment (int | None):

    Local arrays must be declared in a `with` statement and have static shape.
    The array storage is only valid inside the with block.
    The optional alignment is specified in bytes and must be a positive power
    of two.

    Examples:

        .. testcode::
            :template: setup_only.py

            @cl.kernel
            def kernel(out):
                tx = cl.thread_index(0)
                with cl.local_array(shape=(2,), dtype=cl.int32) as tmp:
                    tmp[0] = tx
                    tmp[1] = tx + 10
                    out[tx] = tmp[0] + tmp[1]

            out = torch.empty(2, dtype=torch.int32, device="cuda:0")
            cl.launch(stream, (1,), (2,), kernel, (out,))
            torch.cuda.synchronize()
            print(out.cpu().tolist())

        .. testoutput::

            [10, 12]
    """


@simt_stub
def setmaxregister_increase(number_of_registers):
    """Hint to change the number of registers owned by the warp.

    Args:
        number_of_registers: Number of registers requested for this warp.
            Must be in the range [24, 256] and a multiple of 8.
    """
    pass


@simt_stub
def setmaxregister_decrease(number_of_registers):
    """Hint to change the number of registers owned by the warp.

    Args:
        number_of_registers: Number of registers requested for this warp.
            Must be in the range [24, 256] and a multiple of 8.
    """
    pass


@simt_stub
def elect_sync(membermask: int = FULL_MASK, /) -> bool:
    """Elect one leader from the warp lanes selected by ``membermask``.

    Args:
        membermask (int): Participation mask; bit ``i`` selects lane ``i``.

    Returns:
        True for the elected leader and False for the other participants.

    :Target: SM90 or newer.
    :Participation: :ref:`Masked warp <api-participation>` (``membermask``).
    :Completion: Synchronous.
    """
    pass


@simt_stub
def vote_all_sync(predicate: bool, mask: int = FULL_MASK) -> bool:
    """Return whether ``predicate`` is true for all lanes in ``mask``.

    Args:
        predicate: Per-lane boolean value.
        mask: Mask indicating membership where bit ``i`` selects lane ``i``.

    :Participation: :ref:`Masked warp <api-participation>` (``mask``).
    :Completion: Synchronous.
    """


@simt_stub
def vote_any_sync(predicate: bool, mask: int = FULL_MASK) -> bool:
    """Return whether ``predicate`` is true for one or more lanes in ``mask``.

    Args:
        predicate: Per-lane boolean value.
        mask: Mask indicating membership where bit ``i`` selects lane ``i``.

    :Participation: :ref:`Masked warp <api-participation>` (``mask``).
    :Completion: Synchronous.
    """


@simt_stub
def vote_uniform_sync(predicate: bool, mask: int = FULL_MASK) -> bool:
    """Return whether ``predicate`` has the same value in all lanes in ``mask``.

    Args:
        predicate: Per-lane boolean value.
        mask: Mask indicating membership where bit ``i`` selects lane ``i``.

    :Participation: :ref:`Masked warp <api-participation>` (``mask``).
    :Completion: Synchronous.
    """


@simt_stub
def vote_ballot_sync(predicate: bool, mask: int = FULL_MASK) -> int:
    """Return the selected lanes for which ``predicate`` is true.

    Args:
        predicate: Per-lane boolean value.
        mask: Mask indicating membership where bit ``i`` selects lane ``i``.

    :Participation: :ref:`Masked warp <api-participation>` (``mask``).
    :Completion: Synchronous.
    """


@simt_stub
def _inline_ptx(ptx_code: str, /, *args: Scalar | Pointer | DType) -> tuple:
    """Execute inline PTX.

    Args:
        ptx_code (str):
            The PTX source string. May include placeholders of the form "%N" (e.g., %0, %1, ...)
            to refer to the registers specified by `args`.
        *args:
            For each used placeholder in `ptx_code`, either a scalar/pointer that represents
            an input argument, or a DType that specifies an output.

    Returns:

        The returned tuple depends on the number of write-only input arguments:
        - no write-only outputs: `()`
        - one write-only output: `(value,)`
        - multiple write-only outputs: `(value0, value1, ...)`

    Examples:

        .. testcode::
            :template: kernel_wrapper.py

            i = 12
            j = 30

            # CUDA C++ would use:
            # asm("add.s32 %0, %1, %2;" : "=r"(result) : "r"(i), "r"(j));

            (result,) = cl._inline_ptx("add.s32 %0, %1, %2;", cl.int32, i, j)
            print(f"result: {result}")

        .. testoutput::

            result: 42

    Notes:
        - See CUDA C++ documentation for more details on the `asm` statement.
            https://docs.nvidia.com/cuda/inline-ptx-assembly/index.html
        - Constraint type strings map to data types as follows:
            - ``h``: ``cl.int16``
            - ``r``: ``cl.int32``
            - ``l``: ``cl.int64``
            - ``f``: ``cl.float32``
            - ``d``: ``cl.float64``
            - ``p``: pointer value, or a pointer dtype for an output
        - ``p`` is not in CUDA C++'s inline ptx. The compiler selects the
          correct register size for the pointer based on its address space.
        - ``cl.float16`` and ``cl.bfloat16`` inputs and outputs use 16-bit integer
          asm operands (``h``); ``cl.tfloat32`` uses 32-bit integer asm operands (``r``).
          The compiler inserts bitcasts that preserve the encodings and restores
          the requested output dtypes.
        - For non-boolean 8-bit dtypes, ``%N`` placeholders refer to local ``.b8``
          registers containing the value's bit pattern, including FP8 encodings.
          The compiler passes these values through 16-bit inline-assembly operands
          and inserts conversions to and from the local byte registers. For instructions
          requiring wider registers, use inputs and output dtypes of the required width.
        - Boolean inputs and outputs use ``.pred`` registers.
        - Use ``%0``, ``%1``, and so on for operands. Escape literal percent
          signs with a second percent sign, as in ``%%clock``.

    """


@function()
def ptx_comment(comment: str):
    _inline_ptx(cl.static_eval("// " + comment))


@function()
def clock(dtype=uint32):
    static_assert(dtype in (uint32, uint64))
    fn = static_eval(
        nvvm.read_ptx_sreg_clock if dtype is uint32 else nvvm.read_ptx_sreg_clock64
    )
    return fn()


@simt_stub
def atomic_rmw(
    op: AtomicOp,
    ptr: Pointer,
    operand: T,
    operand2: T | None = None,
    /,
    *,
    memory_order: MemoryOrder = MemoryOrder.ACQ_REL,
    memory_scope: MemoryScope = MemoryScope.DEVICE,
    alignment: int | None = None,
) -> T:
    """Atomically modify one value and return its old value.

    ``AtomicOp.CAS`` uses ``operand`` as the expected old value and
    ``operand2`` as the new value. It requires both operands. Other operations
    use only ``operand`` and require ``operand2`` to be ``None``.

    Args:
        op (AtomicOp): Operation to perform.
        ptr: Pointer to the value to modify.
        operand: Operand for the operation, or the expected value for ``CAS``.
        operand2: New value. Only valid for compare-and-swap.
        memory_order (MemoryOrder): Memory order for the operation.
        memory_scope (MemoryScope): Scope of threads that participate in memory ordering.
        alignment (const int | None): Minimum byte alignment that the compiler can assume. The
            value must be a positive power of two. If the value is ``None``,
            the natural alignment of the pointee data type is used.

    Returns:
        Original value at ``ptr`` before the operation.

    Examples:

        .. testcode::
            :template: kernel_2d_array_wrapper.py

            array[2, 3] = 7
            ptr = array.pointer((2, 3))
            prev_val = cl.atomic_rmw(cl.AtomicOp.ADD, ptr, 3)
            print(f"after: {array[2, 3]}, prev_val: {prev_val}")

        .. testoutput::

            after: 10, prev_val: 7

    :Target: Supported types and targets depend on the operation; see the `PTX atomic
        instruction reference
        <https://docs.nvidia.com/cuda/parallel-thread-execution/#parallel-synchronization-and-communication-instructions-atom>`_.
    :Participation: :ref:`Per-thread <api-participation>`.
    :Completion: Synchronous.
    """


@simt_stub
def shuffle_sync(
    kind: ShuffleKind,
    value: T,
    offset: int,
    width: int = 32,
    mask: int = FULL_MASK,
) -> tuple[T, bool]:
    """Exchange register data between threads of a warp.

    Args:
        kind (ShuffleKind): Shuffle operation.
        value: This lane's input. Must be an ``int32``, ``uint32``, or ``float32``
            scalar. The returned value has the same type.
        offset: specifies a source lane or source lane offset
            (depending on kind).
        width (const int): Sub-warp width: 1, 2, 4, 8, 16, or 32.
        mask: Integer participation mask. Defaults to all 32 lanes.

    Returns:
        ``(shuffled_value, in_range)``. ``shuffled_value`` is the result of
        the shuffle operation and ``in_range`` is a predicate indicating if
        the computed source lane index is valid.

    .. testcode::
        :template: kernel_wrapper.py

        lane = cl.lane_index()
        value, in_range = cl.shuffle_sync(cl.ShuffleKind.INDEX, lane, 0)
        cl.assert_(value == 0)
        cl.assert_(in_range)

    :Participation: :ref:`Masked warp <api-participation>` (``mask``). The source
        lane must also be active and participating. ``in_range`` describes the
        source-index calculation.
    :Completion: Synchronous.
    """


@simt_stub
def address_space_cast(value: Pointer, memory_space: MemorySpace) -> Pointer:
    """Cast a pointer to the given memory space, preserving dtype.

    Args:
        value (pointer): Pointer value to be casted.
        memory_space (MemorySpace): Address space of the resulting pointer.

    .. testcode::
        :template: kernel_wrapper.py

        smem = cl.shared_array(1, cl.int32)
        smem_ptr = smem.pointer()
        generic_ptr = cl.address_space_cast(smem_ptr, cl.MemorySpace.GENERIC)

    """


@simt_stub
def map_shared_to_cluster(pointer: Pointer, rank: int) -> Pointer:
    """
    Map a pointer in shared memory from another thread block within the same cluster
    with rank ``rank`` to this thread block.
    The pointer is expected to have memory space
    ``MemorySpace.SHARED`` and a pointer with memory space
    ``MemorySpace.SHARED_CLUSTER`` is returned.
    Corresponds to the ptx instruction ``mapa.shared::cluster``.

    Args:
        pointer: Address to be mapped.
        rank (int): Rank of the destination thread block within the cluster.
    """


@function(host=True)
def shared_cluster_leader_bit_mask() -> int:
    """
    Masks off the 24th bit of an address in shared memory.
    The shared state space is accessible to all blocks in a thread-block
    cluster and masking off the 24th bit yields an address corresponding to
    the block with an even numbered index within the cluster.
    This mask is the same as CuTe's Sm100MmaPeerBitMask.
    """
    return 0xFEFFFFFF


@simt_stub
def map_shared_to_block_pair_leader(pointer: Pointer) -> Pointer:
    """
    Map a shared-memory pointer to the same offset in the leader block of its
    two-block group while preserving the pointer type.

    Args:
        pointer: Address in shared memory to be mapped into the leader-block's
            shared memory.
    """


def nanosleep(nanoseconds: int):
    """
    Sleep for ``nanoseconds`` nanoseconds.
    """
    nvvm.nanosleep(nanoseconds)


@simt_stub
def memory_barrier(scope: MemoryScope) -> None:
    """Issue a memory fence with the given scope.

    Args:
        scope (MemoryScope): Threads that can observe the ordering effect.

    :Target: Cluster scope requires SM90 or newer.
    :Participation: :ref:`Per-thread <api-participation>`.
    :Ordering: Sequentially consistent fence at the selected scope.
    """


@simt_stub
def grid_dependency_control_wait() -> None:
    """Wait for prerequisite grids in a programmatic dependent launch."""


@simt_stub
def grid_dependency_control_launch_dependents() -> None:
    """Launch dependent grids in a programmatic dependent launch."""


@simt_stub(compiled_host=True)
def bitcast(x, /, dtype):
    """Reinterpret a value as being of specified data type.

    Pointer-to-pointer bitcasts must preserve the memory space. Use
    :func:`address_space_cast` to convert a pointer to another memory space.
    """


def assert_(condition, /, message=None) -> None:
    """Assert that ``condition`` evaluates to True.

    Args:
        condition (bool): Boolean scalar.
        message: Optional message to be shown when the assertion fails.

    Notes:
        This operation has significant overhead, and should only be used
        for debugging purpose.
    """
    if not condition:
        tid = thread_index(0), thread_index(1), thread_index(2)
        bid = block_index(0), block_index(1), block_index(2)
        print(
            "Assertion failed on thread index",
            tid,
            "block index",
            bid,
            message if message is not None else "",
        )
        nanosleep(10)
        _inline_ptx("trap;")


def cdiv(x, y, /):
    """Computes ceil(x / y). Can be used on the host.

    Args:
        x: integer scalar.
        y: integer scalar.

    Returns:
        scalar
    """
    return tile_cdiv(x, y)


# Need these imports at the end in order to overcome the circular import problem
from . import nvvm  # noqa: E402
