# SPDX-FileCopyrightText: Copyright (c) <2025> NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0
import enum
from typing import Any, Awaitable, Optional, Sequence, TypeAlias, overload

from cuda.lang._enums import MemoryOrder, VectorReduction
from cuda.tile._context import TileContextConfig
from cuda.tile._exception import FunctionDesc, Loc
from cuda.tile._memory_model import MemoryScope, MemorySpace
from cuda.tile._numeric_semantics import RoundingMode, PaddingMode
from cuda.tile._stub import Constant, RawArrayMemory, Shape, TiledView

Dim3: TypeAlias = tuple[int] | tuple[int, int] | tuple[int, int, int]


class DType:
    """A *data type* (or *dtype*) describes the type of the objects of an |array|, |tile|, or
    operation.

    |Dtypes| determine how values are stored in memory and how operations on those values are
    performed.
    """

    @property
    def bitwidth(self):
        """The number of bits in an element of the |data type|."""

    @property
    def name(self):
        """The name of the |data type|."""

    def __call__(self, value, /):
        """Construct a Scalar of this |data type| from a value."""


def is_numeric(t: DType, /) -> bool: ...
def is_boolean(t: DType, /) -> bool: ...
def is_integral(t: DType, /) -> bool: ...
def is_signed(t: DType, /) -> bool: ...
def is_float(t: DType, /) -> bool: ...
def is_unrestricted_float(t: DType, /) -> bool: ...
def is_restricted_float(t: DType, /) -> bool: ...
def is_arithmetic(t: DType, /) -> bool: ...
def _is_pointer_dtype(t: DType, /) -> bool: ...
def _is_foreign_pointer_dtype(t: DType, /) -> bool: ...

def _get_pointer_dtype(pointee_dtype: DType | None, memory_space: MemorySpace, /) -> DType: ...
def _get_foreign_pointer_dtype(pointee_dtype: DType, /) -> DType: ...
def _pointer_pointee_dtype(pointer_dtype: DType, /) -> DType: ...
def _pointer_memory_space(pointer_dtype: DType, /) -> MemorySpace: ...
def _foreign_pointer_pointee_dtype(foreign_pointer_dtype: DType, /) -> DType: ...

def integer_dtype_min(dtype: DType) -> int: ...
def integer_dtype_max(dtype: DType) -> int: ...
def _promote_dtypes(t1: DType, t2: DType, /) -> DType | None: ...
def encode_float(value: float, dtype: DType, /) -> int: ...
def decode_float(bits: int, dtype: DType, /) -> float: ...


bool_: DType
uint8: DType
uint16: DType
uint32: DType
uint64: DType
_int128: DType
int8: DType
int16: DType
int32: DType
int64: DType
float16: DType
float32: DType
float64: DType
bfloat16: DType
tfloat32: DType
float8_e4m3fn: DType
float8_e5m2: DType
float8_e8m0fnu: DType
float8_e5m3fnu: DType
float4_e2m1fn: DType
float4_e2m1fn_x2: DType
fixed8_s2f6: DType
mbarrier: DType
cluster_launch_control_token: DType
tensor_map_descriptor: DType
float6_e2m3fn: DType
float6_e3m2fn: DType


def launch(stream,
           grid: Dim3,
           kernel,
           kernel_args: tuple[Any, ...],
           /, *,
           programmatic_dependent_launch: bool = False):
    ...


def launch_extended(stream,
                    block_count: Dim3,
                    thread_count: Dim3,
                    kernel,
                    kernel_args: tuple[Any, ...],
                    /, *,
                    cooperative: bool = False,
                    block_in_cluster_count: Dim3 | None = None,
                    preferred_block_in_cluster_count: Dim3 | None = None,
                    programmatic_dependent_launch: bool = False
                    ):
    ...


def get_compute_capability(device_id: int = 0) -> tuple[int, int]:
    ...


def get_driver_version():
    ...


def _get_max_grid_size(device_id, /):
    ...


def get_parameter_constraints_from_pyargs(dispatcher, pyargs, calling_convention, /):
    ...


class ConstantKind(enum.Enum):
    ...


def classify_constant(value, /) -> ConstantKind | None:
    ...


def foreign_dtype_object_register(foreign, native):
    ...


def _multicast_array_from_torch_symmetric_memory(tensor, group, /) -> MulticastArray:
    ...


def foreign_dtype_object_to_native(foreign, /):
    ...


def dev_features_enabled():
    ...


class TileDispatcher:
    def __init__(self, parameter_annotations: Sequence):
        ...


class HostDispatcher:
    def __init__(self, parameter_annotations: Sequence):
        ...


class TileContext:
    def __init__(self, config: TileContextConfig):
        ...

    @property
    def config(self) -> TileContextConfig:
        ...

    @property
    def autotune_cache(self) -> Any | None:
        ...

    @autotune_cache.setter
    def autotune_cache(self, value: Any | None):
        ...


class CallingConvention:
    @staticmethod
    def cutile_python_v1() -> "CallingConvention":
        ...

    @staticmethod
    def cutile_python_v2() -> "CallingConvention":
        ...

    @staticmethod
    def cutile_python_v3() -> "CallingConvention":
        ...

    @staticmethod
    def from_code(code: str, /) -> "CallingConvention":
        ...

    @property
    def name(self) -> str:
        ...

    @property
    def code(self) -> str:
        ...

    @property
    def version(self) -> int:
        ...


default_tile_context: TileContext


def _synchronize_context() -> None: ...
def _create_stream() -> int: ...
def _destroy_stream(stream: int) -> None: ...
def _benchmark(stream: int,
               grid: tuple[int] | tuple[int, int] | tuple[int, int, int],
               kernel,
               pyargs_tuples: tuple[tuple[Any, ...], ...],
               flush_l2: bool = True,
               /) -> float: ...


def _export_ipc_benchmark_payload(stream: int,
                                  grid: tuple[int] | tuple[int, int] | tuple[int, int, int],
                                  kernel,
                                  pyargs_tuples: tuple[Any, ...],
                                  flush_l2: bool = True,
                                  /) -> bytes | None: ...


def _benchmark_with_ipc_payload(payload: bytes, /) -> float: ...


class TensorMapDataType(enum.Enum):
    UINT8 = ...
    UINT16 = ...
    UINT32 = ...
    INT32 = ...
    UINT64 = ...
    INT64 = ...
    FLOAT16 = ...
    FLOAT32 = ...
    FLOAT64 = ...
    BFLOAT16 = ...
    FLOAT32_FTZ = ...
    TFLOAT32 = ...
    TFLOAT32_FTZ = ...
    _16U4_ALIGN8B = ...
    _16U4_ALIGN16B = ...
    _16U6_ALIGN16B = ...


class TensorMapInterleave(enum.Enum):
    NONE = ...
    INTERLEAVE_16B = ...
    INTERLEAVE_32B = ...


class SwizzleSpan(enum.Enum):
    SWIZZLE_NONE = ...
    SWIZZLE_32B = ...
    SWIZZLE_64B = ...
    SWIZZLE_128B = ...


class SwizzleAtomicity(enum.Enum):
    SWIZZLE_ATOMICITY_16B = ...
    SWIZZLE_ATOMICITY_32B = ...
    SWIZZLE_ATOMICITY_32B_FLIP_8B = ...
    SWIZZLE_ATOMICITY_64B = ...


class TensorMapL2Promotion(enum.Enum):
    NONE = ...
    L2_64B = ...
    L2_128B = ...
    L2_256B = ...


class TensorMapFloatOOBFill(enum.Enum):
    NONE = ...
    NAN_REQUEST_ZERO_FMA = ...


class TMALoadMode(enum.Enum):
    TILE = ...
    IM2COL = ...
    IM2COL_W = ...
    IM2COL_W_128 = ...
    TILE_GATHER4 = ...


class TMAStoreMode(enum.Enum):
    TILE = ...
    IM2COL = ...
    TILE_SCATTER4 = ...


_TENSOR_MAP_DESCRIPTOR_BYTES: int
_TENSOR_MAP_DESCRIPTOR_ALIGNMENT: int
_TENSOR_MAP_MAX_RANK: int


def _tensor_map_data_type_bitwidth(data_type: int, /) -> int: ...


def _tensor_map_tiled(
    array: Any,
    tile_shape: tuple[int, ...],
    order: tuple[int, ...],
    interleave: int,
    swizzle_span: int,
    swizzle_atomicity: int,
    l2_promotion: int,
    oob_fill: int,
    /,
) -> bytes: ...


class BitstreamWriter:
    def fixed1(self, value: int) -> None: ...
    def fixed2(self, value: int) -> None: ...
    def fixed3(self, value: int) -> None: ...
    def fixed4(self, value: int) -> None: ...
    def fixed8(self, value: int) -> None: ...
    def fixed32(self, value: int) -> None: ...

    def vbr4(self, value: int) -> None: ...
    def vbr5(self, value: int) -> None: ...
    def vbr6(self, value: int) -> None: ...
    def vbr8(self, value: int) -> None: ...

    def align_to_word(self) -> int: ...
    def aligned_word(self, value: int) -> int: ...
    def patch_word(self, offset: int, value: int) -> None: ...

    def raw_blob(self, data: bytearray) -> None: ...

    def to_bytes(self) -> bytes: ...


class NVVMProgram:
    def add_module(self, contents: bytes | bytearray, name: str, /) -> None: ...
    def compile(self, options: Sequence[str], /) -> bytes: ...


class NVVM:
    def __init__(self, dll_path: str, /): ...
    def ir_version(self) -> tuple[int, int, int, int]: ...
    def version(self) -> tuple[int, int]: ...
    def create_program(self) -> NVVMProgram: ...


# ----- Tensors (cuda.tile.Tile, cuda.lang.Scalar / Vector / Pointer) -----

# A single value, e.g. an element of a vector or a value stored through a pointer
_ScalarLike: TypeAlias = "Scalar | Pointer | int | float | bool"


class Tile:
    """Class for |tile| objects."""

    @property
    def dtype(self) -> "DType":
        """The |data type| of the |tile|'s elements.

        Returns:
            DType (constant):
        """

    @property
    def shape(self) -> tuple[int, ...]:
        """The number of elements in each of the |tile|'s dimensions.

        Returns:
            tuple[const int,...]:
        """

    @property
    def ndim(self) -> int:
        """The number of dimensions in the |tile|.

        Returns:
            int (constant):
        """

    def item(self) -> "Tile":
        """Equivalent to self.reshape(()).

        Returns:
            Tile: A scalar tile.

        Examples:

            .. testcode::
                :template: setup_only.py

                @ct.kernel
                def kernel(x):
                    idx = ct.full((1,), 2, dtype=ct.int32).item()
                    tile = ct.load(x, (idx,), shape=(4,))
                    print(tile)

                x = torch.arange(16, device='cuda:0')
                ct.launch(stream, (1,), kernel, (x,))

            .. testoutput::

                [8, 9, 10, 11]
        """

    def extract(self, index, shape):
        """See :py:func:`extract`."""

    def insert(self, index, value) -> "Tile":
        """See :py:func:`insert`."""

    def reshape(self, shape) -> "Tile":
        """See :py:func:`reshape`."""

    def permute(self, axes) -> "Tile":
        """See :py:func:`permute`."""

    def transpose(self, axis0=None, axis1=None) -> "Tile":
        """See :py:func:`transpose`."""

    def astype(self, dtype, *, rounding_mode: Optional[RoundingMode] = None) -> "Tile":
        """See :py:func:`astype`."""

    def __index__(self) -> int:
        """0D Tile can be used as index in range"""

    def __getitem__(self, index) -> "Tile":
        """Syntax sugar for expand_dim"""

    def __add__(self, other) -> "Tile":
        ...

    def __sub__(self, other) -> "Tile":
        ...

    def __mul__(self, other) -> "Tile":
        ...

    def __truediv__(self, other) -> "Tile":
        ...

    def __floordiv__(self, other) -> "Tile":
        ...

    def __mod__(self, other) -> "Tile":
        ...

    def __pow__(self, other) -> "Tile":
        ...

    def __and__(self, other) -> "Tile":
        ...

    def __or__(self, other) -> "Tile":
        ...

    def __xor__(self, other) -> "Tile":
        ...

    def __radd__(self, other) -> "Tile":
        ...

    def __rsub__(self, other) -> "Tile":
        ...

    def __rmul__(self, other) -> "Tile":
        ...

    def __rtruediv__(self, other) -> "Tile":
        ...

    def __rfloordiv__(self, other) -> "Tile":
        ...

    def __rmod__(self, other) -> "Tile":
        ...

    def __rpow__(self, other) -> "Tile":
        ...

    def __rand__(self, other) -> "Tile":
        ...

    def __ror__(self, other) -> "Tile":
        ...

    def __rxor__(self, other) -> "Tile":
        ...

    def __ge__(self, other) -> "Tile":
        ...

    def __gt__(self, other) -> "Tile":
        ...

    def __le__(self, other) -> "Tile":
        ...

    def __lt__(self, other) -> "Tile":
        ...

    def __eq__(self, other) -> "Tile":
        ...

    def __ne__(self, other) -> "Tile":
        ...

    def __neg__(self) -> "Tile":
        ...

    def __invert__(self) -> "Tile":
        ...

    def __matmul__(self, other) -> "Tile":
        ...

    def __rmatmul__(self, other) -> "Tile":
        ...

    def __divmod__(self, other):
        ...

    def __rdivmod__(self, other):
        ...

    def __lshift__(self, other):
        ...

    def __rlshift__(self, other):
        ...

    def __rshift__(self, other):
        ...

    def __rrshift__(self, other):
        ...


class Scalar:

    @property
    def dtype(self) -> "DType": ...

    def __add__(self, other):
        ...

    def __sub__(self, other):
        ...

    def __mul__(self, other):
        ...

    def __truediv__(self, other):
        ...

    def __floordiv__(self, other):
        ...

    def __mod__(self, other):
        ...

    def __pow__(self, other):
        ...

    def __and__(self, other):
        ...

    def __or__(self, other):
        ...

    def __xor__(self, other):
        ...

    def __lshift__(self, other):
        ...

    def __rshift__(self, other):
        ...

    def __radd__(self, other):
        ...

    def __rsub__(self, other):
        ...

    def __rmul__(self, other):
        ...

    def __rtruediv__(self, other):
        ...

    def __rfloordiv__(self, other):
        ...

    def __rmod__(self, other):
        ...

    def __rpow__(self, other):
        ...

    def __rand__(self, other):
        ...

    def __ror__(self, other):
        ...

    def __rxor__(self, other):
        ...

    def __rlshift__(self, other):
        ...

    def __rrshift__(self, other):
        ...

    def __ge__(self, other):
        ...

    def __gt__(self, other):
        ...

    def __le__(self, other):
        ...

    def __lt__(self, other):
        ...

    def __eq__(self, other):
        ...

    def __ne__(self, other):
        ...

    def __neg__(self):
        ...

    def __invert__(self):
        ...

    def __divmod__(self, other):
        ...

    def __rdivmod__(self, other):
        ...


class Vector:
    """Fixed-size collection of values with a common element type.

    Vector operations can generate instructions that process multiple elements
    at once, including wider memory loads and stores and, where supported,
    packed arithmetic and conversions. Expressing computations directly on
    vectors can therefore reduce instruction count.

    Integer indexing accepts both compile-time constant and runtime indices.
    A constant index gives the compiler a fixed element position, enabling it
    to simplify the access. Runtime indexing may require selection instructions
    or temporary storage.

    The selected instructions depend on the operation, element type, and target
    architecture; memory operations also depend on alignment. A vector operation
    may require several instructions.
    """

    def __init__(self, *elements: _ScalarLike, dtype: DType | None = None) -> None:
        """Constructs a vector from scalar elements, optionally with an explicit dtype.

        Args:
            elements: Variable number of elements used to construct the vector.
            dtype: Data type of the vector.
        """

    @property
    def dtype(self) -> "DType": ...

    @property
    def element_count(self) -> int: ...

    def __getitem__(self, item): ...

    def __setitem__(self, key, value): ...

    def with_item(self, index: int, value: _ScalarLike) -> "Vector":
        """Return a new vector with one element replaced.

        Vectors have value semantics, so this operation does not modify the
        original vector. ``index`` must select an element of the vector.

        Args:
            index: Index in vector to replace.
            value: New value.
        """

    def astype(self, dtype: "DType") -> "Vector":
        """Convert each element to ``dtype``.

        Returns a new vector of the same length with the given dtype.

        Args:
            dtype: Target data type of the result vector.
        """

    def bitcast(self, dtype: "DType") -> "Vector":
        """Reinterpret each element's bits as ``dtype``.

        The element and target dtype must have the same bitwidth, producing a
        ``Vector`` of the same length.

        Args:
            dtype: Target element data type (same bitwidth as the current one).
        """

    def reinterpret_as_scalar(self, dtype: "DType"):
        """Reinterpret the whole vector's bits as a single scalar of ``dtype``.

        ``dtype``'s bitwidth must equal the vector's total bitwidth (element
        bitwidth times length).

        The bytes are packed **little-endian**, as if the vector were stored to
        memory and loaded back as ``dtype``.

        Args:
            dtype: Target scalar data type.
        """

    def reinterpret_as_vector(self, dtype: "DType", length: int) -> "Vector":
        """Reinterpret the whole vector's bits as ``Vector[dtype, length]``.

        ``length * dtype.bitwidth`` must equal the source vector's total
        bitwidth.

        The raw bytes are preserved and re-split **little-endian**, as if the
        vector were stored to memory and loaded back as the new vector type.

        Args:
            dtype: Target element data type of the result vector.
            length: Number of elements in the result vector.
        """

    def reduce(
        self,
        op: VectorReduction,
        /,
        *,
        propagate_nan: bool = False,
        reassociate: bool = False,
    ) -> Scalar:
        """Reduce vector ``self`` to a scalar.

        Args:
            op: Operation to apply to the vector elements.
            propagate_nan: For floating-point min and max, return NaN if any
                element is NaN.
            reassociate: Permit the compiler to change the operation order.
        """

    def __len__(self): ...

    def __add__(self, other):
        ...

    def __sub__(self, other):
        ...

    def __mul__(self, other):
        ...

    def __truediv__(self, other):
        ...

    def __floordiv__(self, other):
        ...

    def __mod__(self, other):
        ...

    def __pow__(self, other):
        ...

    def __and__(self, other):
        ...

    def __or__(self, other):
        ...

    def __xor__(self, other):
        ...

    def __lshift__(self, other):
        ...

    def __rshift__(self, other):
        ...

    def __radd__(self, other):
        ...

    def __rsub__(self, other):
        ...

    def __rmul__(self, other):
        ...

    def __rtruediv__(self, other):
        ...

    def __rfloordiv__(self, other):
        ...

    def __rmod__(self, other):
        ...

    def __rpow__(self, other):
        ...

    def __rand__(self, other):
        ...

    def __ror__(self, other):
        ...

    def __rxor__(self, other):
        ...

    def __rlshift__(self, other):
        ...

    def __rrshift__(self, other):
        ...

    def __ge__(self, other):
        ...

    def __gt__(self, other):
        ...

    def __le__(self, other):
        ...

    def __lt__(self, other):
        ...

    def __eq__(self, other):
        ...

    def __ne__(self, other):
        ...

    def __neg__(self):
        ...

    def __invert__(self):
        ...

    def __divmod__(self, other):
        ...

    def __rdivmod__(self, other):
        ...


class Pointer:
    """Address in host or CUDA device memory.

    A typed pointer identifies the data type at its address. An opaque pointer
    does not identify a data type. Pointer arithmetic and memory access require
    a typed pointer.
    Pointer offsets are given in element counts, not in bytes.
    """

    def __add__(self, other):
        """Return a pointer that is ``other`` elements after this pointer.

        Args:
            other: Integral scalar that gives the element offset.
        """

    def __radd__(self, other):
        """Return a pointer that is ``other`` elements after this pointer.

        Args:
            other: Integral scalar that gives the element offset.
        """

    def __sub__(self, other):
        """Return a pointer that is ``other`` elements before this pointer.

        Args:
            other: Integral scalar that gives the element offset.
        """

    def __getitem__(self, index):
        """Load one value at an element offset from this pointer.

        ``self[index]`` is equivalent to ``(self + index).load()``.

        Args:
            index: Integral scalar that gives the element offset.
        """

    def __setitem__(self, index, value):
        """Store one value at an element offset from this pointer.

        ``self[index] = value`` is equivalent to
        ``(self + index).store(value)``.

        Args:
            index: Integral scalar that gives the element offset.
            value: Value to store.
        """

    def load(
        self,
        *,
        count: int = 1,
        alignment: int | None = None,
    ) -> Scalar | Pointer | Vector:
        """Load one or more consecutive values from this address.

        This operation is valid only for a typed pointer.

        Args:
            count: Compile-time number of values to load. ``1``
                returns a scalar. A value greater than ``1`` returns a vector.
                For best performance, align a vector load to the total size of
                the vector in bytes.
            alignment: Minimum byte alignment that the compiler can assume.
                The value must be a positive power of two. The address must
                have this alignment. If the value is ``None``, the compiler
                does not get an alignment hint.
        """

    def store(
        self,
        value: _ScalarLike | Vector,
        *,
        alignment: int | None = None,
    ) -> None:
        """Store one or more consecutive values at this address.

        This operation is valid only for a typed pointer. A scalar value stores
        one value. A vector stores all its elements in consecutive locations.

        Args:
            value: Scalar or vector to store. The value must be compatible with
                the pointee data type.
            alignment: Minimum byte alignment that the compiler can assume.
                The value must be a positive power of two. The address must
                have this alignment. If the value is ``None``, the compiler
                does not get an alignment hint.
        """

    def atomic_load(
        self,
        *,
        count: int = 1,
        memory_order: MemoryOrder = MemoryOrder.ACQUIRE,
        memory_scope: MemoryScope = MemoryScope.DEVICE,
        mmio: bool = False,
        alignment: int | None = None,
    ) -> Scalar | Pointer | Vector:
        """Atomically load one or more consecutive values from this address.

        This operation is valid only for a typed pointer. The total access size
        must be a power-of-two number of bytes. A vector is loaded as one atomic
        value instead of atomic loads for each vector element.

        Args:
            count: Compile-time number of values to load. ``1``
                returns a scalar. A value greater than ``1`` returns a vector.
            memory_order: Memory order for the load. Supported values are
                ``MemoryOrder.RELAXED`` and ``MemoryOrder.ACQUIRE``.
            memory_scope: Scope of threads that participate in memory ordering.
            mmio: Whether to use a memory-mapped I/O access. MMIO requires
                ``MemoryOrder.RELAXED`` or ``MemoryOrder.ACQUIRE`` and
                ``MemoryScope.SYS``. The pointer must refer to global memory.
            alignment: Minimum byte alignment that the compiler can assume.
                The value must be a positive power of two. The address must
                have at least this alignment. If the value is ``None``, the
                total access size is used as the alignment.
        """

    def atomic_store(
        self,
        value: _ScalarLike | Vector,
        *,
        memory_order: MemoryOrder = MemoryOrder.RELEASE,
        memory_scope: MemoryScope = MemoryScope.DEVICE,
        mmio: bool = False,
        alignment: int | None = None,
    ) -> None:
        """Atomically store one or more consecutive values to this address.

        This operation is valid only for a typed pointer. The total access size
        must be a power-of-two number of bytes. A vector is stored as one atomic
        value instead of atomic stores for each vector element.

        Args:
            value: Scalar or vector to store. The element data type must be
                compatible with the pointee data type.
            memory_order: Memory order for the store. Supported values are
                ``MemoryOrder.RELAXED`` and ``MemoryOrder.RELEASE``.
            memory_scope: Scope of threads that participate in memory ordering.
            mmio: Whether to use a memory-mapped I/O access. MMIO requires
                ``MemoryOrder.RELAXED`` or ``MemoryOrder.RELEASE`` and
                ``MemoryScope.SYS``. The pointer must refer to global memory.
            alignment: Minimum byte alignment that the compiler can assume.
                The value must be a positive power of two. The address must
                have at least this alignment. If the value is ``None``, the
                total access size is used as the alignment.
        """

    @property
    def pointer_dtype(self) -> DType:
        """Pointer data type of this pointer.

        This value is a compile-time constant.
        """

    @property
    def opaque(self) -> bool:
        """Whether the pointer has no pointee data type.

        This value is a compile-time constant.
        """

    @property
    def pointee_dtype(self) -> DType:
        """Data type of the value at this address.

        Access to this property causes a compilation error if the pointer is
        opaque.
        """

    @property
    def memory_space(self) -> MemorySpace:
        """CUDA memory space of this pointer.

        ``GENERIC`` may also refer to host address space for compiled host code.
        """


class OpaqueValue:
    """Value of an opaque data type, such as ``mbarrier`` or ``tensor_map_descriptor``."""

    @property
    def dtype(self) -> DType:
        """Data type of this value.

        This value is a compile-time constant.
        """


# cuda.tile.Array
class _TileArray:
    """Class for |global array| objects."""

    @property
    def dtype(self) -> "DType":
        """The |data type| of the |array|'s elements.

        Returns:
            DType (constant):
        """

    @property
    def shape(self) -> tuple[int, ...]:
        """The number of elements in each of the |array|'s dimensions.

        Returns:
            tuple[int32 | int64, ...]: Uses the array's index dtype (``int32``
                by default). Dimensions may be runtime values or compile-time
                constants; see :class:`ArrayAnnotation`.
        """

    @property
    def strides(self) -> tuple[int, ...]:
        """The number of elements to step in each dimension while traversing the |array|.

        Returns:
            tuple[int32 | int64, ...]: Uses the array's index dtype (``int32``
                by default). Dimensions may be runtime values or compile-time
                constants; see :class:`ArrayAnnotation`.
        """

    @property
    def ndim(self) -> int:
        """The number of dimensions in the |array|.

        Returns:
            int (constant):
        """

    def slice(self, axis, start, stop) -> "_TileArray":
        """Creates a view of the |array| sliced along a single `axis`.

        The returned array references the same underlying memory as |array|,
        but with a restricted range from index `start` (inclusive) to `stop` (exclusive)
        along the specified axis. No data is copied.

        `axis` must be a constant integer. Negative values are supported and count
        from the last dimension (e.g., ``axis=-1`` refers to the last axis).

        `start` and `stop` must be integers (scalars or 0D tiles).
        They must satisfy ``0 <= start < N`` and ``start <= stop <= N``, where ``N``
        is the size of `array` along the sliced axis.

        For example, consider a 2-dimensional array ``A`` of shape ``(M, N)``.
        Slicing along axis 0 from `start` to `stop` produces an array of
        shape ``(stop - start, N)``:

        .. testcode::
            :template: setup_only.py

            @ct.kernel
            def kernel(x):
                sub = x.slice(axis=0, start=1, stop=3)
                print(ct.load(sub, (0, 0), shape=(2, 4)))

            x = torch.arange(16, device='cuda:0').reshape(4, 4)
            ct.launch(stream, (1,), kernel, (x,))

        .. testoutput::

            [[4, 5, 6, 7], [8, 9, 10, 11]]

        Using NumPy slice notation for illustration, this is equivalent to::

            sub = A[start:stop, :]  # NumPy notation for reference only

        The slice bounds can be dynamic (runtime values):

        .. testcode::
            :template: setup_only.py

            @ct.kernel
            def kernel(x, offset, length):
                sub = x.slice(axis=0, start=offset, stop=offset+length)
                print(ct.load(sub, (0,), shape=(4,)))
                print(ct.load(sub, (1,), shape=(4,)))

            x = torch.arange(16, device='cuda:0')
            ct.launch(stream, (1,), kernel, (x, 8, 8))

        .. testoutput::

            [8, 9, 10, 11]
            [12, 13, 14, 15]

        """

    def tiled_view(self, tile_shape: Constant[Shape], *,
                   padding_mode: PaddingMode = PaddingMode.UNDETERMINED,
                   traversal_steps: Optional[Constant[Shape]] = None) -> "TiledView":
        """Creates a |tiled view| of this array with a fixed `tile_shape`.

        The resulting :class:`TiledView` partitions this array into a grid of
        equally sized tiles.

        Args:
            tile_shape (tuple[const int,...]): The shape of each tile in the view.
                Must have the same rank as this array.
            padding_mode (PaddingMode): The value used to pad tiles that extend
                beyond the array boundaries. By default, the padding value is
                undetermined.
            traversal_steps (tuple[const int, ...], optional): Number of
                elements between consecutive tile origins along each axis. Must
                have the same rank as the array, or be ``None`` (default).

                - ``None`` or ``traversal_steps[i] == tile_shape[i]``: tiles
                  partition axis *i* with no overlap or gaps.
                - ``traversal_steps[i] < tile_shape[i]``: tiles overlap along
                  axis *i*.
                - ``traversal_steps[i] > tile_shape[i]``: gaps between tiles
                  along axis *i*.

                (Since CTK 13.3)

        Returns:
            TiledView:

        Examples:

            .. testcode::
                :template: setup_only.py

                @ct.kernel
                def kernel(x):
                    tv = x.tiled_view((2, 4))
                    print(tv.load((0, 0)))
                    print(tv.load((1, 0)))
                    # traversal_steps=(1, 4): advance 1 row per step, tiles overlap
                    tv2 = x.tiled_view((2, 4), traversal_steps=(1, 4))
                    print(tv2.load((0, 0)))
                    print(tv2.load((1, 0)))

                x = torch.arange(16, device='cuda:0').reshape(4, 4)
                ct.launch(stream, (1,), kernel, (x,))

            .. testoutput::

                [[0, 1, 2, 3], [4, 5, 6, 7]]
                [[8, 9, 10, 11], [12, 13, 14, 15]]
                [[0, 1, 2, 3], [4, 5, 6, 7]]
                [[4, 5, 6, 7], [8, 9, 10, 11]]

        .. seealso::
            :ref:`Tiled Views <data-tiled-views>`
        """

    @property
    def foreign_pointer(self) -> "Tile":
        """Returns the array base pointer as a foreign pointer.

        A foreign pointer can be passed to a foreign call or used to construct
        an array with :py:meth:`Array.from_foreign`. It does not support
        numeric or ordinary pointer operations.

        Returns:
            Tile: A scalar tile containing the foreign pointer.

        Examples:

            .. testcode::
                :template: setup_only.py

                @ct.kernel
                def kernel(x):
                    pointer = x.foreign_pointer
                    view = ct.Array.from_foreign(pointer, x.shape, x.strides)
                    print(ct.load(view, (0,), shape=(4,)))

                x = torch.arange(4, device="cuda:0")
                ct.launch(stream, (1,), kernel, (x,))

            .. testoutput::

                [0, 1, 2, 3]
        """

    @staticmethod
    def from_foreign(pointer, shape, strides) -> "_TileArray":
        """Constructs an array from a foreign pointer and metadata.

        Shape and strides must be equal-length tuples of non-negative signed integer
        scalar values.

        Args:
            pointer (Tile): Scalar foreign pointer as result array's base pointer.
            shape (tuple[const int | signed integer scalar, ...]): Number of elements in
                each dimension.
            strides (tuple[const int | signed integer scalar, ...]): Number of elements
                to step in each dimension.

        Returns:
            Array: An array with the foreign pointer's pointee dtype and the supplied metadata.

        Examples:

            .. testcode::
                :template: setup_only.py

                @ct.kernel
                def kernel(x):
                    pointer = x.foreign_pointer
                    view = ct.Array.from_foreign(pointer, x.shape, x.strides)
                    print(ct.load(view, (0,), shape=(4,)))

                x = torch.arange(4, device="cuda:0")
                ct.launch(stream, (1,), kernel, (x,))

            .. testoutput::

                [0, 1, 2, 3]
        """

    def get_raw_memory(self) -> "RawArrayMemory":
        """Returns an object that allows loading and storing by element offset.

        The returned object holds the array's base pointer. Use
        :py:meth:`RawArrayMemory.load_offset`
        and :py:meth:`RawArrayMemory.store_offset` with an offset in **elements** (no shape/stride
        index calculation). Useful when you already have memory offsets.

        Returns:
            RawArrayMemory:
        """


# cuda.lang.Array
class _LangArray:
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
    def from_parts(
        pointer: Pointer,
        shape: int | tuple[int, ...],
        strides: int | tuple[int, ...] | None = None,
    ) -> "_LangArray":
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
    def dtype(self): ...

    @property
    def ndim(self): ...

    @property
    def shape(self): ...

    @property
    def strides(self): ...

    def slice(self, axis, start, stop) -> "_LangArray":
        """Creates a view of the array sliced along a single `axis`.

        The returned array references the same memory, restricted to the range from
        index `start` (inclusive) to `stop` (exclusive) along `axis`. No data is copied.

        `axis` must be a constant integer. Negative values count from the last dimension.
        """

    def pointer(
        self, index_or_indices: int | tuple[int, ...] | None = None
    ) -> "Pointer":
        """Return a pointer to an array element.

        With no index, return a pointer to the first element. With a scalar
        index or tuple of scalar indices, return a pointer to the specified
        element. This is equivalent to ``&array[index]`` in CUDA C++.
        """
        ...

    def permute(self, dims: Optional[tuple[int, ...]] = None) -> "_LangArray":
        """Return an array view with its dimensions reordered.

        Args:
            dims: Compile time constant tuple specifying the input axis for
                  each output axis. If ``None``, reverse the order of all axes.
        """
        ...

    def __setitem__(self, indices: int | tuple[int, ...],
                    value: Scalar | Pointer | Vector | int | float | bool):
        """Assign ``value`` to index given by ``indices``.
        Equivalent to ``self.pointer(indices).store(value)``.
        """
        ...

    def __getitem__(self, indices: int | slice | tuple[int | slice, ...]
                    ) -> "Scalar | Pointer | Vector | _LangArray":
        """Retrieve value or view given by ``indices``.
        When every dimension is indexed by an integer, this is equivalent to
        ``self.pointer(indices).load()``.
        Partial indexing or slices return an ``Array`` view.
        """
        ...


# cuda.tile.MulticastArray
class MulticastArray:
    """A distributed array with address backed by an NVLink multicast object."""

    @property
    def dtype(self) -> "DType":
        """The |data type| of the multicast array's elements.

        Returns:
            DType (constant):
        """

    @property
    def ndim(self) -> int:
        """The number of dimensions in the multicast array.

        Returns:
            int (constant):
        """

    @property
    def shape(self) -> tuple[int, ...]:
        """The number of elements in each of the multicast array's dimensions.

        Returns:
            tuple[int32 | int64, ...]:
        """

    @property
    def strides(self) -> tuple[int, ...]:
        """The number of elements to step in each dimension while traversing
        the multicast array.

        Returns:
            tuple[int32 | int64, ...]:
        """


def _tensor_to_ir_var(tensor: Tile | Scalar | Vector | Pointer | OpaqueValue, /) -> Any:
    ...


def _make_symbolic_tensor(var: Any, use_tile: bool, /) \
        -> Tile | Scalar | Vector | Pointer | OpaqueValue:
    ...


def _make_symbolic_array(var: Any, /) -> _TileArray | _LangArray | MulticastArray:
    ...


def _array_to_ir_var(array: _TileArray | _LangArray | MulticastArray, /) -> Any:
    ...


def _make_constant_0d_tensor(value: int | float | bool, dtype: DType, use_tile: bool,
                             /) -> Tile | Scalar:
    ...


def _binary_arithmetic_tensorlike(fn: str, x: Any, y: Any, rounding_mode: Any,
                                  flush_to_zero: bool, propagate_nan: bool,
                                  saturate: bool = False, /) -> Any:
    ...


def _dtype_constructor(x: Any, dtype: DType, use_tile: bool, /) -> Any:
    ...


def _tensorlike_astype(x: Any, dtype: DType, rounding_mode: Optional[RoundingMode],
                       use_tile: bool, /) -> Any:
    ...


def _tile_reshape(x: Any, shape: Any, /) -> Tile:
    ...


def _tile_item(x: Any, /) -> Tile:
    ...


def _tile_getitem(x: Any, key: Any, /) -> Tile:
    ...


def _vector_getitem(x: Any, key: Any, /) -> Any:
    ...


def _vector_with_item(x: Any, index: Any, value: Any, /) -> Any:
    ...


def _tile_matmul(x: Any, y: Any, /) -> Any:
    ...


def _divmod_tensorlike(x: Any, y: Any, /) -> tuple[Any, Any]:
    ...


def _tensorlike_negative(x: Any, compile_time_errors: bool, /) -> Any:
    ...


def _tensorlike_positive(x: Any, compile_time_errors: bool, /) -> Any:
    ...


def _tensorlike_invert(x: Any, compile_time_errors: bool, /) -> Any:
    ...


def _binary_wrapping_arithmetic_tensorlike(fn: str, x: Any, y: Any,
                                           compile_time_errors: bool, /) -> Any:
    ...


def _comparison_tensorlike(fn: str, x: Any, y: Any, /) -> Any:
    ...


def _binary_bitwise_tensorlike(fn: str, x: Any, y: Any, /) -> Any:
    ...


def _bitwise_shift_tensorlike(fn: str, x: Any, y: Any, /) -> Any:
    ...


class HirValue:
    def __init__(self, value: Any, loc: Any, /): ...
    @property
    def loc(self) -> Any: ...


class HirStarred:
    def __init__(self, value: Any, /): ...


class HirLabel:
    def block_parameter(self, loc, /) -> HirValue: ...
    def num_nested_jumps(self) -> int:
        """The number of Continue, Break and Return opcodes inside the block, including those
        nested in IfElse branches."""
    def ends_with_break(self) -> bool:
        """Whether the last instruction of the (closed) block is Break."""
    @property
    def loc(self) -> Any:
        """The location of the block. For the start label, the location of the whole program."""
    def __eq__(self, other: object, /) -> bool: ...
    def __hash__(self) -> int: ...


class HirProgram:
    def block_str(self, label: HirLabel, /) -> str: ...
    def start_label(self) -> HirLabel:
        """Return the label of the whole program, which is not a nested block."""


class HirBuilder:
    def __init__(self, loc, /): ...
    def call(self, callee, args, kwargs, loc, /) -> HirValue: ...
    def load_local(self, depth: int, index: int, loc, /) -> HirValue: ...
    def store_local(self, index: int, value: HirValue, loc, /) -> None: ...
    def load_global(self, value: Any, loc, /) -> HirValue: ...
    def load_undefined_variable(self, name: str, loc, /) -> HirValue: ...
    def build_formatted_string(self, format: Any, values: tuple[HirValue, ...], loc, /
                               ) -> HirValue: ...
    def build_tuple(self, items: tuple[HirValue | HirStarred, ...], loc, /) -> HirValue: ...
    def unpack(self, iterable: HirValue, expected_len: int, loc, /) -> HirValue: ...
    def make_closure(self, func_hir: Any, default_values: tuple[HirValue, ...], loc, /
                     ) -> HirValue: ...
    def static_eval(self, expr: Any, local_values: tuple[HirValue, ...], loc, /) -> HirValue: ...
    def static_assert(self, condition: HirValue, message_block: HirLabel, loc, /
                      ) -> HirValue: ...
    def generator_yield(self, value: HirValue, loc, /) -> HirValue: ...
    def function_result(self, value: HirValue, loc, /) -> None: ...
    def if_else(self, cond: HirValue, then_block: HirLabel, else_block: HirLabel, loc, /
                ) -> HirValue: ...
    def tuple_comp_if(self, cond: HirValue, then_block: HirLabel, loc, /) -> HirValue:
        """Static-only if: rejects dynamic conditions."""
    @overload
    def loop(self, body: HirLabel, loc, /) -> HirValue:
        """Infinite loop."""
    @overload
    def loop(self, body: HirLabel, iterable: HirValue, loc, /) -> HirValue: ...
    def static_foreach(self, body: HirLabel, items: HirValue, loc, /) -> HirValue: ...
    def start_label(self) -> HirLabel:
        """Return the label of the whole program, which is not a nested block."""
    def begin_block(self, loc, /) -> HirLabel: ...
    def end_block(self, loc, /) -> None: ...

    @overload
    def end_branch(self, loc, /) -> None: ...
    @overload
    def end_branch(self, value: HirValue, loc, /) -> None: ...

    def continue_(self, loc, /) -> None: ...
    def break_(self, loc, /) -> None: ...

    @overload
    def return_(self, loc, /) -> None: ...
    @overload
    def return_(self, value: HirValue, loc, /) -> None: ...

    def is_ending_with_jump(self) -> bool: ...
    def build(self) -> HirProgram: ...


class HirFrame:
    def __init__(self, program: HirProgram, call_site_loc: Loc | None,
                 function_desc: FunctionDesc, /): ...

    @property
    def call_site_loc(self) -> Loc | None: ...

    @property
    def function_desc(self) -> FunctionDesc: ...


def hir_run(awaitable: Awaitable[Any], dump_hir_on_error: bool = False, /) -> Any: ...


class HirBlockTerminated: ...


HIR_BLOCK_TERMINATED: HirBlockTerminated


class HirGeneratorYielded:
    """The result of evaluating a block that executed GeneratorYield."""

    @property
    def value(self) -> Any:
        """The yielded value."""

    def resume(self) -> Awaitable[Any]:
        """Return a new awaitable that evaluates the rest of the block after the GeneratorYield.
        Can be called multiple times."""


@overload
def hir_eval_block(frame: HirFrame, label: HirLabel, /) -> Awaitable[Any]:
    """Evaluate the block. The result is the last value computed in the block, or
    a HirGeneratorYielded if the block executes GeneratorYield."""
@overload
def hir_eval_block(frame: HirFrame, label: HirLabel, block_parameter, /) -> Awaitable[Any]:
    """Evaluate the block with the given parameter (e.g. the loop induction variable)."""
