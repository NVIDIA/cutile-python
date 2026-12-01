# SPDX-FileCopyrightText: Copyright (c) <2026> NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

from cuda.tile._exception import UnsupportedFeatureError
from cuda.lang._target import TargetInfo
import operator

import cuda.lang._datatype as datatype
from cuda.tile._memory_model import MemoryScope
from cuda.lang._exception import TypeCheckingError
from cuda.lang._ir.ir import Operation, Var, add_operation
from cuda.lang._ir.type import (
    ArrayTy,
    ArrayValue,
    MemorySpace,
    OpaqueTy,
    PointerInfoTy,
    PointerTy,
    ScalarTy,
    Type,
    VectorTy,
    make_rank0_ty,
    SliceType,
    TupleTy,
    EllipsisType,
)
from cuda.lang._ir.atomics_support import (
    require_atomic_memory_order_and_scope,
)
from cuda.lang._ir.op_defs import (
    AtomicLoad,
    AtomicStore,
    BitCast,
    LoadPointer,
    StorePointer,
)
from cuda.lang._ir.type_checking_helpers import (
    is_none,
    require_concrete_pointer_type,
    require_optional_alignment,
    require_array_indices,
    require_pointer_type,
    require_signed_int_scalar_or_tuple,
    require_scalar_or_opaque_type,
    require_scalar_type, ensure_pointer,
    require_integral_scalar_type,
)
from cuda.tile._datatype import (
    PointerInfo,
    is_pointer_dtype,
    opaque_pointer_dtype,
    pointer_dtype,
    uint64,
)
from cuda.tile._ir.arithmetic_ops import (
    astype, binary_arithmetic_tensorlike_raw, binary_arithmetic_tensorlike
)
from cuda.tile._ir.cast_ops import address_space_cast, implicit_cast
from cuda.tile._ir.core_ops import (
    bind_method, loosely_typed_const, strictly_typed_const, build_slice, build_tuple,
)
from cuda.tile._ir.ir import add_operation_variadic, make_aggregate
from cuda.tile._ir.op_impl import (
    ImplRegistry,
    WILDCARD,
    normalize_axis,
    require_array_type,
    require_constant_bool,
    require_constant_enum,
    require_constant_pointer_info,
    require_constant_str,
    require_dtype_spec,
    require_constant_int,
    require_constant_int_tuple,
)
from cuda.tile._ir.ops import PointerOffset
from ..._stub import core_api
from ..._stub.core_api import Array
from ..._stub.types import Pointer
from ..._stub import pointer as pointer_api


_registry = ImplRegistry()
impl = _registry.impl


def pointer_impl_registry() -> ImplRegistry:
    return _registry


def contiguous_strides_from_shape(shape: tuple[int, ...]) -> tuple[int, ...]:
    stride = 1
    strides = []
    for extent in reversed(shape):
        strides.append(stride)
        stride *= extent
    return tuple(reversed(strides))


def contiguous_strides_from_shape_vars(
    shape: tuple[Var, ...], index_dtype: datatype.DType
) -> tuple[Var, ...]:
    stride = strictly_typed_const(1, ScalarTy(index_dtype))
    strides = []
    for extent in reversed(shape):
        strides.append(stride)
        stride = binary_arithmetic_tensorlike_raw("mul", stride, extent)
    return tuple(reversed(strides))


# -------------------------------------------------------------------------------------
# Pointer dtype APIs
# -------------------------------------------------------------------------------------

@impl(is_pointer_dtype)
def is_pointer_dtype_impl(dtype: Var) -> Var:
    dtype = require_dtype_spec(dtype)
    return loosely_typed_const(is_pointer_dtype(dtype))


@impl(pointer_dtype)
def pointer_dtype_impl(pointee_dtype: Var, memory_space: Var) -> Var:
    pointee_dtype = require_dtype_spec(pointee_dtype)
    memory_space = require_constant_enum(memory_space, MemorySpace)
    res = pointer_dtype(pointee_dtype, memory_space)
    return loosely_typed_const(res)


@impl(opaque_pointer_dtype)
def opaque_pointer_dtype_impl(memory_space: Var) -> Var:
    memory_space = require_constant_enum(memory_space, MemorySpace)
    res = opaque_pointer_dtype(memory_space)
    return loosely_typed_const(res)


@impl(PointerInfo)
def pointer_info_impl(dtype: Var) -> Var:
    dtype = require_dtype_spec(dtype)
    try:
        res = PointerInfo(dtype)
    except TypeError as e:
        raise TypeCheckingError(str(e))

    return loosely_typed_const(res)


@impl(getattr, overload=(PointerInfoTy, "opaque"))
def pointer_info_opaque_impl(object: Var, name: Var) -> Var:
    info = require_constant_pointer_info(object)
    return loosely_typed_const(info.opaque)


@impl(getattr, overload=(PointerInfoTy, "pointee_dtype"))
def pointer_info_pointee_dtype_impl(object: Var, name: Var) -> Var:
    info = require_constant_pointer_info(object)
    try:
        pointee_dtype = info.pointee_dtype
    except ValueError as e:
        raise TypeCheckingError(str(e))

    return loosely_typed_const(pointee_dtype)


@impl(getattr, overload=(PointerInfoTy, "memory_space"))
def pointer_info_memory_space_impl(object: Var, name: Var) -> Var:
    info = require_constant_pointer_info(object)
    return loosely_typed_const(info.memory_space)


# -------------------------------------------------------------------------------------


def array_base_pointer_type(array_ty: ArrayTy) -> PointerTy:
    return PointerTy(pointer_dtype(array_ty.dtype, array_ty.memory_space))


def _get_array_base_pointer(array: Var) -> Var:
    array_ty = require_array_type(array)
    array_val = array.get_aggregate()
    assert isinstance(array_val, ArrayValue)
    base_ptr = array_val.base_ptr
    expected_type = array_base_pointer_type(array_ty)
    if base_ptr.get_type() != expected_type:
        raise TypeCheckingError(
            "Array base pointer type does not match expected type: "
            f"{expected_type=}, got {base_ptr.get_type()}"
        )
    return base_ptr


def _array_linear_offset(array: Var, indices: tuple[Var, ...]) -> Var:
    array_val = array.get_aggregate()
    zero = strictly_typed_const(0, ScalarTy(uint64))
    offset = zero
    if len(indices) != len(array_val.strides):
        raise TypeCheckingError(
            f"Expected {len(array_val.strides)} indices but got {len(indices)}"
        )
    for index, stride in zip(indices, array_val.strides, strict=True):
        index = astype(index, datatype.uint64)
        stride = astype(stride, datatype.uint64)
        scaled = binary_arithmetic_tensorlike_raw("mul", index, stride)
        offset = binary_arithmetic_tensorlike_raw("add", offset, scaled)
    return offset


def _array_element_pointer(array: Var, indices: tuple[Var, ...]) -> Var:
    base_pointer = _get_array_base_pointer(array)
    offset = _array_linear_offset(array, indices)
    return add_operation(
        PointerOffset,
        base_pointer.get_type(),
        pointer=base_pointer,
        offset=offset,
    )


@impl(getattr, overload=(ArrayTy, "pointer"))
@impl(getattr, overload=(ArrayTy, "permute"))
def getattr_array_method(object: Var, name: Var):
    name = require_constant_str(name)
    unbound_func = getattr(Array, name)
    return bind_method(object, unbound_func)


@impl(Array.pointer)
def array_pointer_impl(self: Var, index_or_indices: Var) -> Var:
    if is_none(index_or_indices):
        return _get_array_base_pointer(self)
    indices = require_array_indices(self, index_or_indices)
    return _array_element_pointer(self, indices)


@impl(operator.getitem, overload=(PointerTy, WILDCARD))
def pointer_getitem(object: Var[PointerTy], key: Var[Type]):
    ptr_ty = require_concrete_pointer_type(object)
    pointer = pointer_with_offset(object, key)
    return add_operation(
        LoadPointer,
        make_rank0_ty(ptr_ty.pointee_dtype),
        pointer=pointer,
        alignment=None,
    )


def _require_tensor_map_descriptor_value(value: Var) -> None:
    if value.get_type() != OpaqueTy(datatype.tensor_map_descriptor):
        raise TypeCheckingError(
            "Tensor-map descriptor stores require a tensor_map_descriptor value"
        )


@impl(operator.setitem, overload=(PointerTy, WILDCARD, WILDCARD))
def pointer_setitem(object: Var[PointerTy], key: Var[Type], value: Var[Type]):
    ptr_ty = require_concrete_pointer_type(object)
    pointer = pointer_with_offset(object, key)
    if is_pointer_dtype(ptr_ty.pointee_dtype):
        require_pointer_type(value)
        value = implicit_cast(value, ptr_ty.pointee_dtype, "cast stored value")
    elif ptr_ty.pointee_dtype is datatype.tensor_map_descriptor:
        _require_tensor_map_descriptor_value(value)
    else:
        require_scalar_or_opaque_type(value)
        value = astype(value, ptr_ty.pointee_dtype)
    add_operation_variadic(
        StorePointer,
        (),
        pointer=pointer,
        value=value,
        alignment=None,
    )


@impl(operator.setitem, overload=(ArrayTy, WILDCARD, WILDCARD))
def array_setitem(object: Var, key: Var, value: Var):
    array_ty = require_array_type(object)
    if is_pointer_dtype(array_ty.dtype):
        require_pointer_type(value)
        value = implicit_cast(value, array_ty.dtype, "cast value to array dtype")
    elif array_ty.dtype is datatype.tensor_map_descriptor:
        _require_tensor_map_descriptor_value(value)
    else:
        require_scalar_or_opaque_type(value)
        value = astype(value, array_ty.dtype)
    indices = require_array_indices(object, key)
    pointer = _array_element_pointer(object, indices)
    add_operation_variadic(
        StorePointer,
        (),
        pointer=pointer,
        value=value,
        alignment=None,
    )


def _require_nonnegative_constant(var: Var, message: str) -> None:
    if var.is_constant() and var.get_constant() < 0:
        raise TypeCheckingError(message)
    return var


def _require_valid_slice_constant(start: Var, stop: Var, step: Var, array_dim: Var) -> None:
    start = _require_nonnegative_constant(start, "A non-negative slice start is required")
    stop = _require_nonnegative_constant(stop, "A non-negative slice stop is required")
    if step.is_constant() and step.get_constant() < 1:
        raise TypeCheckingError("A positive slice step is required")
    if stop.is_constant():
        stop_c = stop.get_constant()
        if start.is_constant():
            if start.get_constant() >= stop_c:
                raise TypeCheckingError("View cannot be empty")
        if array_dim.is_constant():
            array_dim_c = array_dim.get_constant()
            if stop_c > array_dim_c:
                raise TypeCheckingError(f"The provided slice stop ({stop_c}) is greater "
                                        f"than the array dimension ({array_dim_c})")
    return start, stop, step, array_dim


@impl(operator.getitem, overload=(ArrayTy, WILDCARD))
def array_getitem(object: Var, key: Var) -> Var:
    original_array_ty = require_array_type(object)
    original_array_val = object.get_aggregate()

    original_array_shape = original_array_val.shape
    original_array_strides = original_array_val.strides

    new_shape = tuple()
    new_strides = tuple()
    offset = strictly_typed_const(0, ScalarTy(uint64))

    key_ty = key.get_type()
    if isinstance(key_ty, TupleTy):
        tuple_value = key.get_aggregate()
        indices = tuple_value.items
    else:
        # Normalize everything to tuples
        indices = (key,)

    num_slices = sum(isinstance(i.get_type(), SliceType) for i in indices)
    num_ellipsis = sum(isinstance(i.get_type(), EllipsisType) for i in indices)

    if (num_ellipsis + num_slices == 0) and len(indices) == original_array_ty.ndim:
        indices = tuple(implicit_cast(var, original_array_ty.index_dtype,
                                      "Invalid array index") for var in indices)
        pointer = _array_element_pointer(object, indices)
        return add_operation(
            LoadPointer,
            make_rank0_ty(original_array_ty.dtype),
            pointer=pointer,
            alignment=None,
        )

    if num_ellipsis > 1:
        raise TypeCheckingError("An index can only have a single ellipsis ('...')")

    if (len(indices) - num_ellipsis > original_array_ty.ndim):
        raise TypeCheckingError(
            "There were more indices used in slice than there are dimensions in the array"
        )

    new_indices = []
    for index in indices:
        if isinstance(index.get_type(), EllipsisType):
            padding_size = original_array_ty.ndim - len(indices) + 1
            new_indices += [None] * padding_size
        elif isinstance(index.get_type(), SliceType):
            array_dim = original_array_shape[len(new_indices)]
            s = index.get_aggregate()
            start, stop, step = s.start, s.stop, s.step

            start = loosely_typed_const(0) if is_none(start) else start
            stop = array_dim if is_none(stop) else stop
            step = loosely_typed_const(1) if is_none(step) else step
            start, stop, step, array_dim = _require_valid_slice_constant(
                start, stop, step, array_dim
            )
            start, stop, step = (
                implicit_cast(j, original_array_ty.index_dtype, "Invalid slice index dtype")
                for j in (start, stop, step)
            )
            new_indices.append(build_slice((start, stop, step)))
        elif isinstance(index.get_type(), ScalarTy):
            new_indices.append(index)
        else:
            raise TypeCheckingError("The provided slice index is not valid")

    indices = new_indices + [None for _ in range(original_array_ty.ndim - len(new_indices))]
    for index, stride, array_dim in zip(indices, original_array_strides,
                                        original_array_shape, strict=True):
        if index is None:
            new_shape += (array_dim,)
            new_strides += (stride,)
            index = loosely_typed_const(0)
        elif isinstance(index.get_type(), SliceType):
            s = index.get_aggregate()
            start, stop, step = s.start, s.stop, s.step
            delta = binary_arithmetic_tensorlike("sub", stop, start)
            new_shape += (binary_arithmetic_tensorlike("cdiv", delta, step),)
            new_strides += (binary_arithmetic_tensorlike("mul", stride, step),)
            index = start
        elif isinstance(index.get_type(), ScalarTy):
            index = implicit_cast(index, original_array_ty.index_dtype, "Invalid array index")

        scaled = binary_arithmetic_tensorlike(
            "mul",
            astype(index, datatype.uint64),
            astype(stride, datatype.uint64)
        )

        offset = binary_arithmetic_tensorlike("add", offset, scaled)

    original_array_base_ptr = _get_array_base_pointer(object)
    pointer = add_operation(
        PointerOffset,
        original_array_base_ptr.get_type(),
        pointer=original_array_base_ptr,
        offset=offset,
    )
    return array_from_parts_impl(pointer, build_tuple(new_shape), build_tuple(new_strides))


@impl(Array.slice)
def array_slice(self: Var, axis: Var, start: Var, stop: Var) -> Var:
    array_ty = require_array_type(self)
    array_val = self.get_aggregate()
    axis = normalize_axis(require_constant_int(axis), array_ty.ndim)
    require_integral_scalar_type(start)
    require_integral_scalar_type(stop)
    _require_nonnegative_constant(start, "Slice start must be non-negative")
    _require_nonnegative_constant(stop, "Slice stop must be non-negative")
    if start.is_constant() and stop.is_constant() and stop.get_constant() < start.get_constant():
        raise TypeCheckingError("Slice stop must be greater than or equal to start")

    start = astype(start, array_ty.index_dtype)
    stop = astype(stop, array_ty.index_dtype)
    stride = array_val.strides[axis]
    offset = binary_arithmetic_tensorlike(
        "mul", astype(start, datatype.uint64), astype(stride, datatype.uint64)
    )
    base_ptr = _get_array_base_pointer(self)
    pointer = add_operation(PointerOffset, base_ptr.get_type(), pointer=base_ptr, offset=offset)
    new_shape = tuple(
        binary_arithmetic_tensorlike("sub", stop, start) if i == axis else dim
        for i, dim in enumerate(array_val.shape)
    )
    return array_from_parts_impl(pointer, build_tuple(new_shape), build_tuple(array_val.strides))


@impl(Array.permute)
def array_permute(self: Var, dims: Var) -> Var:
    original_array_ty = require_array_type(self)
    original_array_val = self.get_aggregate()

    original_array_shape = original_array_val.shape
    original_array_strides = original_array_val.strides

    if is_none(dims):
        dims_normalized = tuple(range(original_array_ty.ndim - 1, -1, -1))
    else:
        dims_val = require_constant_int_tuple(dims)
        if len(dims_val) != original_array_ty.ndim:
            raise TypeCheckingError(f"Premutation axes {dims_val} do not match array of "
                                    f"shape {original_array_shape}")
        dims_normalized = []
        for i in dims_val:
            dim = i if i >= 0 else original_array_ty.ndim + i
            if not 0 <= dim < original_array_ty.ndim:
                raise TypeCheckingError(f"axis {i} is out of bounds for array of "
                                        f"dimension {original_array_ty.ndim}")
            dims_normalized.append(dim)
        if len(dims_normalized) != len(set(dims_normalized)):
            raise TypeCheckingError("repeated axis in permute dims")

    new_strides = tuple(original_array_strides[dim] for dim in dims_normalized)
    new_shape = tuple(original_array_shape[dim] for dim in dims_normalized)

    original_array_base_ptr = _get_array_base_pointer(self)
    return array_from_parts_impl(
        original_array_base_ptr, build_tuple(new_shape), build_tuple(new_strides)
    )


def load_pointer(pointer: Var[PointerTy], count: int = 1, alignment: int | None = None):
    pointee_dtype = pointer.get_type().pointee_dtype
    if count == 1:
        result_ty = make_rank0_ty(pointee_dtype)
    else:
        result_ty = VectorTy(pointee_dtype, count)
    return add_operation(
        LoadPointer,
        result_ty,
        pointer=pointer,
        alignment=alignment,
    )


@impl(pointer_api.load)
def pointer_load(
    pointer: Var,
    count: Var,
    alignment: Var,
) -> Var:
    pointer = ensure_pointer(pointer)
    count = require_constant_int(count)
    alignment = require_optional_alignment(alignment)
    return load_pointer(pointer, count, alignment)


@impl(pointer_api.store)
def pointer_store(
    pointer: Var,
    value: Var,
    alignment: Var,
) -> None:
    pointer_ty = require_pointer_type(pointer)
    alignment = require_optional_alignment(alignment)

    pointee_dtype = pointer_ty.pointee_dtype
    if pointee_dtype is datatype.tensor_map_descriptor:
        _require_tensor_map_descriptor_value(value)
    else:
        value = implicit_cast(value, pointee_dtype,
                              "Stored value type is incompatible with pointer type")

    add_operation_variadic(
        StorePointer,
        (),
        pointer=pointer,
        value=value,
        alignment=alignment,
    )


def require_atomic_access_size(
    operation_type: type[Operation], dtype: datatype.DType, count: int = 1
) -> int:
    """Require an access with a power-of-two byte size."""
    byte_count, remainder = divmod(dtype.bitwidth, 8)
    byte_count *= count
    if remainder or byte_count <= 0 or byte_count & (byte_count - 1):
        raise TypeCheckingError(
            f"{operation_type._opcode} requires a total access size that is a "
            "power-of-two number of bytes"
        )
    if byte_count > 16:
        raise TypeCheckingError("Atomic vector accesses support at most 16 bytes")
    if byte_count > 8 and TargetInfo.get_current().major < 9:
        raise UnsupportedFeatureError(
            "Atomic loads and stores of greater than 8 bytes are only "
            "supported in Hopper and newer"
        )
    return byte_count


def require_atomic_mmio(
    operation_type: type[Operation],
    pointer_type: PointerTy,
    mmio: bool,
    memory_scope: MemoryScope,
) -> bool:
    if not mmio:
        return False
    if memory_scope is not MemoryScope.SYS:
        raise TypeCheckingError(
            f"{operation_type._opcode} with MMIO requires MemoryScope.SYS"
        )
    if pointer_type.memory_space not in (MemorySpace.GENERIC, MemorySpace.GLOBAL):
        raise TypeCheckingError(
            f"{operation_type._opcode} with MMIO requires a pointer to global memory"
        )
    return True


def atomic_integer_storage_type(byte_count: int) -> ScalarTy | OpaqueTy:
    if byte_count == 16:
        return OpaqueTy(datatype._int128)
    return ScalarTy(datatype.integer_dtype(byte_count * 8, signed=True))


@impl(pointer_api.atomic_load)
def pointer_atomic_load(
    pointer: Var,
    count: Var,
    memory_order: Var,
    memory_scope: Var,
    mmio: Var,
    alignment: Var,
) -> Var:
    pointer_type = require_pointer_type(pointer)
    pointee_dtype = pointer_type.pointee_dtype
    count = require_constant_int(count)
    result_type = (
        ScalarTy(pointee_dtype) if count == 1
        else VectorTy(pointee_dtype, count)
    )
    natural_alignment = require_atomic_access_size(
        AtomicLoad, pointee_dtype, count
    )
    mmio_value = require_constant_bool(mmio)
    memory_order, memory_scope = require_atomic_memory_order_and_scope(
        AtomicLoad,
        memory_order,
        memory_scope,
        mmio_value,
    )
    mmio_value = require_atomic_mmio(
        AtomicLoad, pointer_type, mmio_value, memory_scope
    )
    alignment = require_optional_alignment(alignment)
    if alignment is None:
        alignment = natural_alignment
    atomic_type = (
        atomic_integer_storage_type(natural_alignment)
        if isinstance(result_type, VectorTy)
        else result_type
    )
    result = add_operation(
        AtomicLoad,
        atomic_type,
        pointer=pointer,
        alignment=alignment,
        memory_order=memory_order,
        memory_scope=memory_scope,
        mmio=mmio_value,
    )
    if isinstance(result_type, VectorTy):
        result = add_operation(BitCast, result_type, x=result)
    return result


@impl(pointer_api.atomic_store)
def pointer_atomic_store(
    pointer: Var,
    value: Var,
    memory_order: Var,
    memory_scope: Var,
    mmio: Var,
    alignment: Var,
) -> None:
    pointer_type = require_pointer_type(pointer)
    pointee_dtype = pointer_type.pointee_dtype
    value_type = value.get_type()
    if not isinstance(value_type, VectorTy | ScalarTy):
        raise TypeCheckingError(f"Expected a vector or scalar but got {value_type}")
    value = implicit_cast(
        value,
        pointee_dtype,
        "Stored value type is incompatible with pointer type",
    )
    natural_alignment = require_atomic_access_size(
        AtomicStore, pointee_dtype,
        value_type.length if isinstance(value_type, VectorTy) else 1,
    )
    mmio_value = require_constant_bool(mmio)
    memory_order, memory_scope = require_atomic_memory_order_and_scope(
        AtomicStore,
        memory_order,
        memory_scope,
        mmio_value,
    )
    mmio_value = require_atomic_mmio(
        AtomicStore, pointer_type, mmio_value, memory_scope
    )
    alignment = require_optional_alignment(alignment)
    if alignment is None:
        alignment = natural_alignment
    if isinstance(value_type, VectorTy):
        value = add_operation(
            BitCast, atomic_integer_storage_type(natural_alignment), x=value
        )
    add_operation_variadic(
        AtomicStore,
        (),
        pointer=pointer,
        value=value,
        alignment=alignment,
        memory_order=memory_order,
        memory_scope=memory_scope,
        mmio=mmio_value,
    )


def pointer_with_offset(pointer: Var, offset: Var) -> Var:
    pointer_ty = require_pointer_type(pointer)
    if pointer_ty.opaque:
        raise TypeCheckingError("Opaque pointers do not support pointer arithmetic")
    ty = require_scalar_type(offset)
    if not datatype.is_integral(ty.dtype):
        raise TypeCheckingError("Only integers can be used to take the offset of a pointer")
    return add_operation(
        PointerOffset,
        pointer.get_type(),
        pointer=pointer,
        offset=offset,
    )


@impl(getattr, overload=(PointerTy, "opaque"))
def pointer_opaque_impl(object: Var[PointerTy], name: Var):
    return loosely_typed_const(object.get_type().opaque)


@impl(getattr, overload=(PointerTy, "pointer_dtype"))
def pointer_pointer_dtype_impl(object: Var[PointerTy], name: Var):
    return loosely_typed_const(object.get_type().pointer_dtype)


@impl(getattr, overload=(PointerTy, "pointee_dtype"))
def pointer_pointee_dtype_impl(object: Var[PointerTy], name: Var):
    ty = object.get_type()
    if ty.opaque:
        raise TypeCheckingError("Opaque pointers have no pointee_dtype")
    return loosely_typed_const(ty.pointee_dtype)


@impl(getattr, overload=(PointerTy, "memory_space"))
def pointer_memory_space_impl(object: Var[PointerTy], name: Var):
    return loosely_typed_const(object.get_type().memory_space)


@impl(getattr, overload=(PointerTy, "load"))
@impl(getattr, overload=(PointerTy, "store"))
@impl(getattr, overload=(PointerTy, "atomic_load"))
@impl(getattr, overload=(PointerTy, "atomic_store"))
def getattr_pointer_method(object: Var, name: Var):
    name = require_constant_str(name)
    unbound_func = getattr(Pointer, name)
    return bind_method(object, unbound_func)


@impl(Pointer.load)
def pointer_method_load(self: Var, count: Var, alignment: Var) -> Var:
    return pointer_load(self, count, alignment)


@impl(Pointer.store)
def pointer_method_store(self: Var, value: Var, alignment: Var) -> None:
    return pointer_store(self, value, alignment)


@impl(Pointer.atomic_load)
def pointer_method_atomic_load(self: Var, count: Var, memory_order: Var, memory_scope: Var,
                               mmio: Var, alignment: Var) -> Var:
    return pointer_atomic_load(self, count, memory_order, memory_scope, mmio, alignment)


@impl(Pointer.atomic_store)
def pointer_method_atomic_store(self: Var, value: Var, memory_order: Var, memory_scope: Var,
                                mmio: Var, alignment: Var) -> None:
    return pointer_atomic_store(self, value, memory_order, memory_scope, mmio, alignment)


@impl(core_api.address_space_cast)
def address_space_cast_impl(value: Var, memory_space: Var) -> Var:
    memory_space = require_constant_enum(memory_space, MemorySpace)
    return address_space_cast(value, memory_space)


@impl(Array.from_parts)
def array_from_parts_impl(pointer: Var, shape: Var, strides: Var) -> Var:
    pointer_ty = require_concrete_pointer_type(pointer)
    shape_vars = require_signed_int_scalar_or_tuple(shape)
    if is_none(strides):
        stride_vars = None
    else:
        stride_vars = require_signed_int_scalar_or_tuple(strides)
        if len(stride_vars) != len(shape_vars):
            raise TypeCheckingError(
                "Shape and strides must have the same rank, got "
                f"{len(shape_vars)} and {len(stride_vars)}"
            )

    # Descriptor-only views may have constant dimensions or element strides
    # outside signed i32. Preserve those values without widening ordinary views.
    metadata_vars = shape_vars + (() if stride_vars is None else stride_vars)
    index_dtype = (
        datatype.int64
        if any(
            (var.is_constant() and not -(1 << 31) <= var.get_constant() < (1 << 31))
            or var.get_type().dtype == datatype.int64
            for var in metadata_vars
        )
        else datatype.int32
    )
    shape_vars = tuple(
        implicit_cast(var, index_dtype, "Invalid array shape") for var in shape_vars
    )
    if stride_vars is None:
        stride_vars = contiguous_strides_from_shape_vars(shape_vars, index_dtype)
    else:
        stride_vars = tuple(
            implicit_cast(var, index_dtype, "Invalid array strides")
            for var in stride_vars
        )

    shape_values = tuple(var.get_constant() if var.is_constant() else None for var in shape_vars)
    stride_values = tuple(
        var.get_constant() if var.is_constant() else None for var in stride_vars
    )
    array_ty = ArrayTy(
        pointer_ty.pointee_dtype,
        shape=shape_values,
        strides=stride_values,
        typing_hooks=pointer.ctx.typing_hooks,
        index_dtype=index_dtype,
        memory_space=pointer_ty.memory_space,
    )
    return make_aggregate(ArrayValue(pointer, shape_vars, stride_vars), array_ty)
