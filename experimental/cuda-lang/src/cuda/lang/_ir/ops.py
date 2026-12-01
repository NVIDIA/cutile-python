# SPDX-FileCopyrightText: Copyright (c) <2026> NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0
import math
import operator
from dataclasses import dataclass

from typing_extensions import override

from cuda.lang._enums import AtomicOp, MemoryOrder, ShuffleKind
from cuda.tile._memory_model import MemoryScope
from cuda.tile._ir.op_impl import (
    require_tuple_type,
    require_constant_str,
    require_dtype_spec,
    require_constant_int_tuple,
    require_constant_int,
    require_constant_enum,
    require_array_type,
    require_constant_bool,
    ImplRegistry,
)
from cuda.tile._cext import TensorMapDataType
from cuda.tile._ir.type import TensorLikeTy, TupleTy
from cuda.tile._ir.core_ops import (
    TypedConst, core_impl_registry,
)
from cuda.tile._ir.arithmetic_ops import (
    binary_arithmetic_tensorlike,
    binary_arithmetic_tensorlike_raw,
    RawBinaryArithmeticOperation,
    RawFPowIOperation,
    RawComparisonOperation,
    RawBinaryBitwiseOperation,
    RawBitwiseShiftOperation,
    TileAsType,
    TileBroadcast,
    TileReshape,
    RawWhereOperation,
    Unary,
    arithmetic_impl_registry,
)
from cuda.tile._ir.static_eval_ops import static_eval_impl_registry
from cuda.tile._ir.ops import (
    AssumeBounded,
    AssumeDivBy,
    MakeTensorView,
    PointerOffset,
    TilePrintf,
    array_impl_registry, make_array_value_with_constants,
)
from cuda.tile._ir.arithmetic_ops import astype
from cuda.tile._ir.core_ops import (
    Assign,
    build_tuple,
    loosely_typed_const,
    strictly_typed_const,
)
from cuda.tile._ir.cast_ops import (
    AddrSpaceCast, ReinterpretPointer,
)
from cuda.tile._ir.control_flow_ops import (
    control_flow_impl_registry,
    IfElse,
    EndBranch,
    Loop,
    Continue,
    Break,
    Return,
    return_,
    MakeDummy,
)
from cuda.tile._ir.ir import MemoryEffect, make_aggregate, add_operation_variadic, Builder, \
    successor
from cuda.lang._exception import TypeCheckingError
import cuda.lang._datatype as datatype
from cuda.tile._datatype import (
    pointer_dtype,
    PointerInfo,
    int32,
    bool_,
)
from .atomics_support import (
    ATOMIC_CAS_DTYPES,
    ATOMIC_VALID_MEMORY_ORDERS,
    ATOMIC_XCHG_DTYPES,
    require_atomic_dtype,
    require_atomic_memory_order_and_scope,
    require_atomic_rmw_value,
)
from .op_defs import (  # noqa: F401
    AtomicLoad,
    AtomicStore,
    RawLLVMIntrinsic,
    CopyAsyncBulkTensorGlobalToShared,
    CopyAsyncBulkTensorSharedToGlobal,
    Fence,
    ForeignFunction,
    InlinePTX,
    MathUnaryOperation,
    Tcgen05Copy,
    VectorConstruct,
    VectorGetItem,
    VectorInsert,
    VectorReduce,
    StorePointer,
    LoadPointer,
    BitCast,
    FmaOperation,
)
from .op_impl.core_api_impl import core_api_impl_registry
from .type_checking_helpers import (
    require_optional_alignment,
    require_scalar_type,
    require_integral_scalar_type,
    require_boolean_scalar_type,
    require_pointer_type,
    require_signed_int_scalar_or_tuple,
    require_cluster_launch_control_token_type,
    is_none,
)

from .type import (
    LocalArrayContextManagerTy,
    ContextManagerState,
    ArrayValue,
    MemorySpace,
    Type,
    ArrayTy,
    ScalarTy,
    OpaqueTy,
    PointerTy,
    VectorTy,
    DTypeSpec,
    SliceValue,
    SliceType,
    make_rank0_ty,
)

from .ir import (
    Operation,
    Block,
    attribute,
    operand,
    Var,
    add_operation,
    format_var,
    LocalArrayContextManagerValue,
)
from .._llvm_bitcode import Linkage
from .._passes.ir2llvm import LLVMLoweringContext
from .._stub.cluster_launch_control import (
    cluster_launch_control_try_cancel,
    cluster_launch_control_is_canceled,
    cluster_launch_control_get_first_block_index,
)
from .._enums import (SwizzleMode, TensorMapInterleave, TensorMapFloatOOBFill,
                      TensorMapL2Promotion)
from .._stub import (
    foreign_function,
    core_api,
    tensor_map,
    types as type_stubs
)
from cuda.tile._ir import hir_stubs

from .op_impl.tcgen05_impl import tcgen05_impl_registry
from .op_impl.math_impl import math_impl_registry
from .op_impl.fence_impl import fence_impl_registry
from .op_impl.vector_impl import vector_impl_registry
from .op_impl.pointer_impl import (
    pointer_with_offset,
    array_base_pointer_type,
    contiguous_strides_from_shape,
    pointer_impl_registry,
)
from .op_impl.prefetch_impl import prefetch_impl_registry
from .op_impl.tensor_map_impl import tensor_map_impl_registry
from .op_impl.copy_async_impl import copy_async_impl_registry
from .op_impl.barrier_impl import barrier_impl_registry
from .op_impl.mbarrier_impl import mbarrier_impl_registry
from .op_impl.inline_ptx_impl import inline_ptx_impl_registry
from .op_impl.matrix_impl import matrix_impl_registry
from .op_impl.printing_impl import printing_impl_registry
from .op_impl.store_async_impl import store_async_impl_registry
from .op_impl.host_impl import host_impl_registry

cuda_lang_impl_registry = ImplRegistry()
cuda_lang_impl_registry.update(core_impl_registry())
cuda_lang_impl_registry.update(static_eval_impl_registry())
cuda_lang_impl_registry.update(arithmetic_impl_registry())
cuda_lang_impl_registry.update(control_flow_impl_registry())
cuda_lang_impl_registry.update(array_impl_registry)

cuda_lang_impl_registry.update(tcgen05_impl_registry())
cuda_lang_impl_registry.update(inline_ptx_impl_registry())
cuda_lang_impl_registry.update(core_api_impl_registry())
cuda_lang_impl_registry.update(math_impl_registry())
cuda_lang_impl_registry.update(fence_impl_registry())
cuda_lang_impl_registry.update(vector_impl_registry())
cuda_lang_impl_registry.update(pointer_impl_registry())
cuda_lang_impl_registry.update(prefetch_impl_registry())
cuda_lang_impl_registry.update(tensor_map_impl_registry())
cuda_lang_impl_registry.update(copy_async_impl_registry())
cuda_lang_impl_registry.update(barrier_impl_registry())
cuda_lang_impl_registry.update(mbarrier_impl_registry())
cuda_lang_impl_registry.update(matrix_impl_registry())
cuda_lang_impl_registry.update(printing_impl_registry())
cuda_lang_impl_registry.update(store_async_impl_registry())
cuda_lang_impl_registry.update(host_impl_registry())

impl = cuda_lang_impl_registry.impl


@impl(core_api.dtype_of)
def dtype_of_impl(value: Var):
    ty = value.get_type()
    if isinstance(ty, (ScalarTy, PointerTy, VectorTy, OpaqueTy)):
        dtype = ty.tensor_dtype()
    else:
        raise TypeCheckingError(
            f"dtype_of() expects a scalar, pointer, or vector as the argument, got {ty}"
        )
    return loosely_typed_const(dtype)


def _atomic_rmw_dispatch(
    op: AtomicOp,
    ptr: Var,
    val: Var,
    memory_order: MemoryOrder,
    memory_scope: MemoryScope,
    alignment: int,
) -> Var:
    ptr_ty = require_pointer_type(ptr)
    val, result_ty = require_atomic_rmw_value(op, ptr_ty, val)
    return add_operation(
        AtomicRMW,
        result_ty,
        kind=op,
        pointer=ptr,
        value=val,
        alignment=alignment,
        memory_order=memory_order,
        memory_scope=memory_scope,
    )


@dataclass(eq=False)
class AtomicRMW(Operation, opcode="atomic_rmw", memory_effect=MemoryEffect.STORE):
    kind: AtomicOp = attribute()
    pointer: Var = operand()
    value: Var = operand()
    alignment: int = attribute()
    memory_order: MemoryOrder = attribute()
    memory_scope: MemoryScope = attribute()

    VALID_MEMORY_ORDERS = ATOMIC_VALID_MEMORY_ORDERS


@dataclass(eq=False)
class AtomicExchange(Operation, opcode="atomic_xchg", memory_effect=MemoryEffect.STORE):
    pointer: Var = operand()
    value: Var = operand()
    alignment: int = attribute()
    memory_order: MemoryOrder = attribute()
    memory_scope: MemoryScope = attribute()

    VALID_MEMORY_ORDERS = ATOMIC_VALID_MEMORY_ORDERS


@dataclass(eq=False)
class AtomicCAS(Operation, opcode="atomic_cas", memory_effect=MemoryEffect.STORE):
    pointer: Var = operand()
    compare: Var = operand()
    value: Var = operand()
    alignment: int = attribute()
    memory_order: MemoryOrder = attribute()
    memory_scope: MemoryScope = attribute()

    VALID_MEMORY_ORDERS = ATOMIC_VALID_MEMORY_ORDERS


@impl(core_api.atomic_rmw)
def atomic_rmw_impl(
    op: Var,
    ptr: Var,
    operand: Var,
    operand2: Var,
    memory_order: Var,
    memory_scope: Var,
    alignment: Var,
) -> Var:
    op = require_constant_enum(op, AtomicOp)
    ptr_ty = require_pointer_type(ptr)
    dtype = ptr_ty.pointee_dtype
    alignment_value = require_optional_alignment(alignment)
    if alignment_value is None:
        alignment_value = dtype.bitwidth // 8
    operation_type = AtomicRMW
    if op is AtomicOp.CAS:
        operation_type = AtomicCAS
    elif op is AtomicOp.EXCH:
        operation_type = AtomicExchange
    memory_order, memory_scope = require_atomic_memory_order_and_scope(
        operation_type,
        memory_order,
        memory_scope,
    )

    if op is AtomicOp.CAS:
        if is_none(operand2):
            raise TypeCheckingError("AtomicOp.CAS requires a second operand")
        require_atomic_dtype(op, dtype, ATOMIC_CAS_DTYPES)
        compare_ty = require_scalar_type(operand)
        if dtype != compare_ty.dtype:
            raise TypeCheckingError(
                f"Expected atomic compare value of type {dtype}, got {compare_ty.dtype}"
            )
        require_scalar_type(operand2)
        value = astype(operand2, dtype)
        return add_operation(
            AtomicCAS,
            ScalarTy(dtype),
            pointer=ptr,
            compare=operand,
            value=value,
            alignment=alignment_value,
            memory_order=memory_order,
            memory_scope=memory_scope,
        )

    if not is_none(operand2):
        raise TypeCheckingError(f"AtomicOp.{op.name} does not use a second operand")
    if op is AtomicOp.EXCH:
        require_atomic_dtype(op, dtype, ATOMIC_XCHG_DTYPES)
        require_scalar_type(operand)
        value = astype(operand, dtype)
        return add_operation(
            AtomicExchange,
            ScalarTy(dtype),
            pointer=ptr,
            value=value,
            alignment=alignment_value,
            memory_order=memory_order,
            memory_scope=memory_scope,
        )

    return _atomic_rmw_dispatch(
        op, ptr, operand, memory_order, memory_scope, alignment_value
    )


def pointer_add(ptr: Var[PointerTy], offset: Var[TensorLikeTy]):
    offset_dtype = require_scalar_type(offset).dtype
    if not datatype.is_integral(offset_dtype):
        raise TypeCheckingError(f"Expected integer pointer offset, got {offset_dtype}")
    return pointer_with_offset(ptr, offset)


@impl(operator.add, overload=(TensorLikeTy, TensorLikeTy))
def add_impl(x: Var, y: Var) -> Var:
    xty, yty = x.get_type(), y.get_type()
    if isinstance(yty, PointerTy):
        x, y = y, x
        xty, yty = yty, xty
    if isinstance(xty, PointerTy):
        return pointer_add(x, y)
    return binary_arithmetic_tensorlike("add", x, y)


@impl(type_stubs.pointer_add)
def pointer_add_impl(ptr: Var, other: Var):
    require_pointer_type(ptr)
    return pointer_add(ptr, other)


def pointer_sub(pointer: Var[PointerTy], other: Var):
    offset_dtype = require_scalar_type(other).dtype
    if not datatype.is_integral(offset_dtype):
        raise TypeCheckingError(f"Expected integer pointer offset, got {offset_dtype}")
    other = astype(other, datatype.int64)
    c0 = loosely_typed_const(0)
    offset = binary_arithmetic_tensorlike('sub', c0, other)
    return pointer_with_offset(pointer, offset)


@impl(operator.sub, overload=(TensorLikeTy, TensorLikeTy))
async def sub_impl(x: Var, y: Var) -> Var:
    xty, yty = x.get_type(), y.get_type()
    if isinstance(xty, PointerTy):
        return pointer_sub(x, y)
    if isinstance(yty, PointerTy):
        raise TypeCheckingError('It is invalid to subtract a pointer from an integer')
    return binary_arithmetic_tensorlike("sub", x, y)


@impl(type_stubs.pointer_sub)
def pointer_sub_impl(ptr: Var, other: Var):
    require_pointer_type(ptr)
    return pointer_sub(ptr, other)


@impl(getattr, overload=(VectorTy, "element_count"))
def vector_element_count_impl(object: Var[VectorTy], name: Var):
    return loosely_typed_const(object.get_type().length)


@impl(getattr, overload=(VectorTy, "dtype"))
def vector_dtype_impl(object: Var[VectorTy], name: Var):
    return loosely_typed_const(object.get_type().element_dtype)


@impl(slice)
def slice_impl(start: Var, stop: Var, step: Var) -> Var:
    res = make_aggregate(
        SliceValue(start, stop, step),
        SliceType((start.get_type(), stop.get_type(), step.get_type()))
    )
    if (start.is_constant() and stop.is_constant() and step.is_constant()):
        res.set_constant(slice(start.get_constant(), stop.get_constant(), step.get_constant()))
    return res


@dataclass(eq=False)
class Branch(Operation, opcode="br", terminator=True):
    target: Block = successor()
    args: tuple[Var, ...] = operand()

    def _to_string_rhs(self) -> str:
        return f"{self.op} ^{self.target._name}({', '.join(format_var(arg) for arg in self.args)})"

    def generate_llvm(self, ctx):
        ctx.builder.uncond_br(ctx.block(self.target))


def branch(target: Block, args: tuple[Var, ...]) -> None:
    add_operation_variadic(Branch, (), target=target, args=args)


@dataclass(eq=False)
class CondBranch(Operation, opcode="cond_br", terminator=True):
    cond: Var = operand()
    true_args: tuple[Var, ...] = operand()
    false_args: tuple[Var, ...] = operand()
    true_target: Block = successor()
    false_target: Block = successor()

    def generate_llvm(self, ctx):
        ctx.builder.cond_br(ctx.value(self.cond),
                            ctx.block(self.true_target), ctx.block(self.false_target))

    def _to_string_rhs(self) -> str:
        formatted = f"{self.op} {format_var(self.cond)}"

        formatted += " ^" + self.true_target._name
        formatted += f"({', '.join(format_var(arg) for arg in self.true_args)})"

        formatted += " ^" + self.false_target._name
        formatted += f"({', '.join(format_var(arg) for arg in self.false_args)})"

        return formatted


def cond_branch(
    cond: Var,
    true_args: tuple[Var, ...],
    false_args: tuple[Var, ...],
    true_target: Block,
    false_target: Block,
) -> None:
    add_operation_variadic(
        CondBranch,
        (),
        cond=cond,
        true_args=true_args,
        false_args=false_args,
        true_target=true_target,
        false_target=false_target,
    )


@dataclass(eq=False)
class AllocLocalMemory(Operation, opcode="alloc_local_memory", memory_effect=MemoryEffect.STORE):
    count: int = attribute()
    alignment: int | None = attribute()

    @override
    def generate_llvm(self, ctx):
        # TODO: generate llvm.lifetime_start()?
        dtype = PointerInfo(self.result_var.get_type().pointer_dtype).pointee_dtype
        count_val = ctx.builder.constants.integer_constant(self.count, ctx.builder.type_table.I32)
        return ctx.builder.alloca(ctx.dtype(dtype, storage=True), count_val, self.alignment)


def alloc_local_memory(dtype: datatype.DType, count: int,
                       alignment: int | None = None) -> Var[PointerTy]:
    ty = PointerTy(pointer_dtype(dtype, MemorySpace.GENERIC))
    return add_operation(AllocLocalMemory,
                         ty,
                         count=count,
                         alignment=alignment)


@dataclass(eq=False)
class DeallocLocalMemory(Operation,
                         opcode="dealloc_local_memory",
                         memory_effect=MemoryEffect.STORE):
    ptr: Var = operand()

    @override
    def generate_llvm(self, ctx):
        # TODO: generate llvm.lifetime_end()?
        pass


def _dtype_byte_width(dtype: datatype.DType) -> int:
    assert dtype.bitwidth % 8 == 0
    return dtype.bitwidth // 8


@impl(core_api.local_array)
def local_array_impl(shape: Var, dtype: Var, alignment: Var) -> Var:
    shape = require_constant_int_tuple(shape, allow_single_int=True)
    dtype = require_dtype_spec(dtype)
    alignment = require_optional_alignment(alignment)
    dtype_byte_width = _dtype_byte_width(dtype)
    if alignment is not None and alignment < dtype_byte_width:
        raise TypeCheckingError(f"Requested {alignment=} is less than {dtype_byte_width}")

    state = ContextManagerState()
    agg_ty = LocalArrayContextManagerTy(dtype, shape, alignment, state)
    agg_val = LocalArrayContextManagerValue()
    return make_aggregate(agg_val, agg_ty)


@impl(hir_stubs.enter_context, overload=(LocalArrayContextManagerTy,))
def enter_context_local_array_impl(manager: Var):
    mgr_ty = manager.get_type()
    assert isinstance(mgr_ty, LocalArrayContextManagerTy)

    dtype_byte_width = _dtype_byte_width(mgr_ty.dtype)
    if mgr_ty.alignment is not None and mgr_ty.alignment < dtype_byte_width:
        raise TypeCheckingError(
            f"Requested alignment {mgr_ty.alignment}"
            f" is less than item size {dtype_byte_width}"
        )
    strides = contiguous_strides_from_shape(mgr_ty.shape)
    index_dtype = datatype.int32
    array_type = ArrayTy(
        mgr_ty.dtype,
        shape=mgr_ty.shape,
        strides=strides,
        typing_hooks=manager.ctx.typing_hooks,
        index_dtype=index_dtype,
        memory_space=MemorySpace.GENERIC,
    )
    size_ty = ScalarTy(index_dtype)
    shape_vars = tuple(strictly_typed_const(extent, size_ty) for extent in mgr_ty.shape)
    stride_vars = tuple(strictly_typed_const(extent, size_ty) for extent in strides)

    base_ptr = alloc_local_memory(array_type.dtype, math.prod(mgr_ty.shape),
                                  alignment=mgr_ty.alignment)

    def exit_callback():
        add_operation_variadic(DeallocLocalMemory, (), ptr=base_ptr)

    mgr_ty.state.exit_callback = exit_callback

    array_val = ArrayValue(base_ptr, shape_vars, stride_vars)
    return make_aggregate(array_val, array_type)


@dataclass(eq=False)
class GetDynSharedMemoryBasePtr(Operation, opcode="get_dyn_shared_memory_base_ptr"):
    initial_alignment = 1024


def get_dyn_shared_memory_base_ptr():
    result_ty = PointerTy(pointer_dtype(datatype.uint8, MemorySpace.SHARED))
    return add_operation(GetDynSharedMemoryBasePtr, result_ty)


@dataclass(eq=False)
class AllocStaticSharedMemory(Operation, opcode="alloc_static_shared_memory",
                              memory_effect=MemoryEffect.STORE):
    count: int = attribute()
    alignment: int | None = attribute()

    def generate_llvm(self, ctx: LLVMLoweringContext):
        result_ty = self.result_var.get_type()
        assert isinstance(result_ty, PointerTy)
        global_type_llvm = ctx.builder.type_table.array(
            ctx.dtype(result_ty.pointee_dtype, storage=True),
            self.count
        )
        sym = f"static_shared_memory_{self.result_var.name}"
        with ctx.builder.global_scope():
            initializer = ctx.builder.constants.undef(global_type_llvm)
            global_var = ctx.builder.global_variable(
                sym,
                global_type_llvm,
                linkage=Linkage.Internal,
                address_space=3,
                alignment=self.alignment,
                initializer=initializer
            )
        return global_var


@dataclass(eq=False)
class AllocDynSharedMemory(Operation, opcode="alloc_dyn_shared_memory",
                           memory_effect=MemoryEffect.STORE):
    shape: tuple[Var, ...] = operand()
    alignment: int | None = attribute()


@impl(core_api.shared_array)
def shared_array_impl(shape: Var, dtype: Var, dynamic: Var, alignment: Var) -> Operation:
    dynamic = require_constant_bool(dynamic)

    sizes = require_signed_int_scalar_or_tuple(shape)

    dtype = require_dtype_spec(dtype)
    alignment = require_optional_alignment(alignment)
    dtype_byte_width = _dtype_byte_width(dtype)
    if alignment is not None and alignment < dtype_byte_width:
        raise TypeCheckingError(f"Requested {alignment=} is less than {dtype_byte_width=}")
    index_dtype = datatype.int32
    size_ty = ScalarTy(index_dtype)

    ty_strides = []
    ty_shape = []
    total_size = 1
    total_size_var = strictly_typed_const(total_size, size_ty)
    shape_vars = []
    stride_vars = []
    for size_var in reversed(sizes):
        if size_var.is_constant():
            size = size_var.get_constant()
            size_var = strictly_typed_const(size, size_ty)
        else:
            if size_var.get_type().dtype != index_dtype:
                # TODO: allow implicit cast?
                raise TypeCheckingError(
                    f"Shared memory size must be {index_dtype},"
                    f" got {size_var.get_type().dtype}"
                )
            size = None
        ty_shape.append(size)
        shape_vars.append(size_var)
        ty_strides.append(total_size)
        stride_vars.append(total_size_var)

        if size is None or total_size is None:
            total_size = None
            total_size_var = binary_arithmetic_tensorlike_raw("mul", total_size_var, size_var)
        else:
            total_size *= size
            total_size_var = strictly_typed_const(total_size, size_ty)

    ty_shape.reverse()
    shape_vars.reverse()
    ty_strides.reverse()
    stride_vars.reverse()

    array_type = ArrayTy(
        dtype,
        shape=tuple(ty_shape),
        strides=tuple(ty_strides),
        typing_hooks=shape.ctx.typing_hooks,
        index_dtype=index_dtype,
        memory_space=MemorySpace.SHARED,
    )

    if dynamic:
        base_ptr = add_operation(AllocDynSharedMemory,
                                 array_base_pointer_type(array_type),
                                 shape=sizes,
                                 alignment=alignment)
    else:
        if total_size is None:
            raise TypeCheckingError("Shape must be constant when `dynamic` is False")

        base_ptr = add_operation(AllocStaticSharedMemory,
                                 array_base_pointer_type(array_type),
                                 count=total_size,
                                 alignment=alignment)

    array_value = ArrayValue(base_ptr=base_ptr, shape=tuple(shape_vars), strides=tuple(stride_vars))
    return make_aggregate(array_value, array_type)


@impl(core_api.elect_sync)
def elect_sync_impl(membermask) -> Var:
    mask = require_constant_int(membermask)
    mask = strictly_typed_const(mask & 0xffffffff, ScalarTy(int32))

    _, is_elected = add_operation_variadic(RawLLVMIntrinsic,
                                           (ScalarTy(int32), ScalarTy(bool_)),
                                           intrinsic="llvm.nvvm.elect.sync",
                                           operands_=(mask,))
    return is_elected


def vote_sync_impl(kind: str, predicate: Var, mask: Var) -> Var:
    assert kind in ('all', 'any', 'ballot', 'uni')
    require_boolean_scalar_type(predicate)
    require_integral_scalar_type(mask)
    mask = astype(mask, datatype.int32)
    result_dtype = datatype.uint32 if kind == "ballot" else datatype.bool_
    return add_operation(
        RawLLVMIntrinsic,
        ScalarTy(result_dtype),
        intrinsic=f"llvm.nvvm.vote.{kind}.sync",
        operands_=(mask, predicate),
    )


@impl(core_api.vote_all_sync)
def vote_all_sync_impl(predicate: Var, mask: Var) -> Var:
    return vote_sync_impl("all", predicate, mask)


@impl(core_api.vote_any_sync)
def vote_any_sync_impl(predicate: Var, mask: Var) -> Var:
    return vote_sync_impl("any", predicate, mask)


@impl(core_api.vote_uniform_sync)
def vote_uniform_sync_impl(predicate: Var, mask: Var) -> Var:
    return vote_sync_impl("uni", predicate, mask)


@impl(core_api.vote_ballot_sync)
def vote_ballot_sync_impl(predicate: Var, mask: Var) -> Var:
    return vote_sync_impl("ballot", predicate, mask)


@impl(core_api.shuffle_sync)
def shuffle_sync_impl(kind: Var, value: Var, offset: Var, width: Var, mask: Var) -> Var:
    # Use Clang's width encoding from __clang_cuda_intrinsics.h.
    kind = require_constant_enum(kind, ShuffleKind)
    valid_value_dtypes = (datatype.int32, datatype.uint32, datatype.float32)
    value_ty = require_scalar_type(
        value,
        lambda dtype: dtype in valid_value_dtypes,
        "Expected shuffle value dtype to be one of "
        + ", ".join(str(i) for i in valid_value_dtypes),
    )
    require_scalar_type(
        mask,
        datatype.is_integral,
        "Expected shuffle mask dtype to be an integer",
    )
    mask = astype(mask, datatype.int32)
    require_scalar_type(
        offset,
        datatype.is_integral,
        "Expected shuffle offset dtype to be an integer",
    )
    offset = astype(offset, datatype.int32)
    width = require_constant_int(width)
    if width not in (1, 2, 4, 8, 16, 32):
        raise TypeCheckingError(
            f"Expected shuffle width to be a power of two in [1, 32], got {width}"
        )

    WARP_SIZE = 32
    clamp = 0 if kind == ShuffleKind.UP else 0x1F
    mask_and_clamp = strictly_typed_const(
        ((WARP_SIZE - width) << 8) | clamp,
        ScalarTy(int32),
    )

    suffix = "i32" if datatype.is_integral(value_ty.dtype) else "f32"
    intrinsic = f"llvm.nvvm.shfl.sync.{kind.value}.{suffix}p"
    results = add_operation_variadic(
        RawLLVMIntrinsic,
        (value_ty, ScalarTy(bool_)),
        intrinsic=intrinsic,
        operands_=(mask, value, offset, mask_and_clamp),
    )
    return build_tuple(results)


@impl(getattr, overload=(DTypeSpec, "bitwidth"))
def getattr_dtype_bitwidth(object: Var, name: Var):
    dtype = require_dtype_spec(object)
    return loosely_typed_const(dtype.bitwidth)


@dataclass(eq=False)
class CreateTensorMap(Operation, opcode="create_tensor_map"):
    base_ptr: Var = operand()
    array_shape: tuple[Var, ...] = operand()
    array_strides: tuple[Var, ...] = operand()
    tile_shape: tuple[Var, ...] = operand()
    data_type: TensorMapDataType = attribute()
    interleave: TensorMapInterleave = attribute()
    swizzle: SwizzleMode = attribute()
    l2_promotion: TensorMapL2Promotion = attribute()
    oob_fill: TensorMapFloatOOBFill = attribute()


_dtype_to_tensor_map_type = {
    datatype.uint8: TensorMapDataType.UINT8,
    datatype.int8: TensorMapDataType.UINT8,
    datatype.float8_e4m3fn: TensorMapDataType.UINT8,
    datatype.float8_e5m2: TensorMapDataType.UINT8,
    datatype.float8_e8m0fnu: TensorMapDataType.UINT8,
    datatype.float4_e2m1fn_x2: TensorMapDataType.UINT8,
    datatype.uint16: TensorMapDataType.UINT16,
    datatype.uint32: TensorMapDataType.UINT32,
    datatype.int32: TensorMapDataType.INT32,
    datatype.uint64: TensorMapDataType.UINT64,
    datatype.int64: TensorMapDataType.INT64,
    datatype.float16: TensorMapDataType.FLOAT16,
    datatype.float32: TensorMapDataType.FLOAT32,
    datatype.float64: TensorMapDataType.FLOAT64,
    datatype.bfloat16: TensorMapDataType.BFLOAT16,
    datatype.tfloat32: TensorMapDataType.TFLOAT32,
}


def _tensor_map_data_type(dtype: datatype.DType):
    # TODO: Add explicit packed encodings tensor-map creation path.
    # Sub-byte types cannot be inferred here because
    # the same logical width has multiple CUDA tensor-map encodings.
    try:
        return _dtype_to_tensor_map_type[dtype]
    except KeyError:
        raise TypeCheckingError(
            f"Data type {dtype} is not supported by tensor map"
        ) from None


@impl(tensor_map.tensor_map_tiled)
def tensor_map_tiled_impl(
    array: Var,
    tile_shape: Var,
    order: Var,
    interleave: Var,
    swizzle: Var,
    l2_promotion: Var,
    oob_fill: Var,
) -> Var:
    array_ty = require_array_type(array)
    array_val = array.get_aggregate()
    assert isinstance(array_val, ArrayValue)

    if array.ctx.execution_space == "device":
        require_constant_int_tuple(tile_shape, allow_single_int=True)
    tile_dimensions = (tile_shape.get_aggregate().items
                       if isinstance(tile_shape.get_type(), TupleTy)
                       else (tile_shape,))
    if len(tile_dimensions) != array_ty.ndim:
        raise TypeCheckingError("tile shape must match the array rank")
    for dimension in tile_dimensions:
        require_integral_scalar_type(dimension)
    if not order.is_constant():
        raise TypeCheckingError("Expected a constant AxisOrder or integer tuple")
    try:
        order = tensor_map._normalize_order(order.get_constant(), array_ty.ndim)
    except (TypeError, ValueError) as error:
        raise TypeCheckingError(str(error)) from None
    interleave = require_constant_enum(interleave, TensorMapInterleave)
    swizzle = require_constant_enum(swizzle, SwizzleMode)
    l2_promotion = require_constant_enum(l2_promotion, TensorMapL2Promotion)
    oob_fill = require_constant_enum(oob_fill, TensorMapFloatOOBFill)
    data_type = _tensor_map_data_type(array_ty.dtype)
    map_ty = (OpaqueTy(datatype.tensor_map_descriptor)
              if array.ctx.execution_space == "host"
              else PointerTy(datatype.pointer_dtype(datatype.tensor_map_descriptor)))
    return add_operation(CreateTensorMap, map_ty,
                         base_ptr=array_val.base_ptr,
                         array_shape=tuple(array_val.shape[i] for i in order),
                         array_strides=tuple(array_val.strides[i] for i in order),
                         data_type=data_type, tile_shape=tile_dimensions,
                         interleave=interleave,
                         swizzle=swizzle, l2_promotion=l2_promotion,
                         oob_fill=oob_fill)


@impl(cluster_launch_control_try_cancel)
def cluster_launch_control_try_cancel_impl(addr: Var, mbar: Var, multicast: Var) -> None:
    addr_info = PointerInfo(require_pointer_type(addr).pointer_dtype)
    mbar_info = PointerInfo(require_pointer_type(mbar).pointer_dtype)
    multicast = require_constant_bool(multicast)

    if (
        addr_info.opaque
        or addr_info.pointee_dtype is not datatype.cluster_launch_control_token
        or addr_info.memory_space is not MemorySpace.SHARED
    ):
        raise TypeCheckingError(
            "Expected a pointer to a cluster launch control "
            f"token in shared memory, got {addr.get_type()}"
        )

    if (
        mbar_info.opaque
        or mbar_info.pointee_dtype is not datatype.mbarrier
        or mbar_info.memory_space is not MemorySpace.SHARED
    ):
        raise TypeCheckingError(
            f"Expected a pointer to an mbarrier in shared memory, got {mbar.get_type()}"
        )

    intrinsic = "llvm.nvvm.clusterlaunchcontrol.try_cancel.async"
    if multicast:
        intrinsic += ".multicast"
    intrinsic += ".shared"

    add_operation_variadic(
        RawLLVMIntrinsic,
        (),
        intrinsic=intrinsic,
        operands_=(addr, mbar),
    )


@impl(cluster_launch_control_is_canceled)
def cluster_launch_control_is_canceled_impl(token: Var) -> Var:
    require_cluster_launch_control_token_type(token)
    return add_operation(
        RawLLVMIntrinsic,
        ScalarTy(datatype.bool_),
        intrinsic="llvm.nvvm.clusterlaunchcontrol.query_cancel.is_canceled",
        operands_=(token,),
    )


@impl(cluster_launch_control_get_first_block_index)
def cluster_launch_control_get_first_block_index_impl(token: Var, axis: Var) -> Var:
    require_cluster_launch_control_token_type(token)
    if not axis.is_constant():
        raise TypeCheckingError(
            f"Expected axis to be constant int or None, but got {axis=}"
        )
    axis = axis.get_constant()
    if type(axis) not in (int, None):
        raise TypeCheckingError(
            f"Expected axis to be constant int or None, but got {axis=}"
        )
    cta_ids = tuple(
        add_operation(
            RawLLVMIntrinsic,
            ScalarTy(datatype.int32),
            intrinsic=f"llvm.nvvm.clusterlaunchcontrol.query_cancel.get_first_ctaid.{dim}",
            operands_=(token,),
        )
        for dim in ("x", "y", "z")
    )
    return build_tuple(cta_ids) if axis is None else cta_ids[axis]


def require_constant_result_dtype(dtype: Var) -> Type:
    if not dtype.is_constant():
        raise TypeCheckingError(f"Expected a dtype constructor but got {dtype}")

    const_dtype = dtype.get_constant()
    if isinstance(const_dtype, datatype.DType):
        return make_rank0_ty(const_dtype)
    else:
        raise TypeCheckingError(f"Expected a type spec but got {dtype}")


@impl(foreign_function._call_foreign_function)
def _call_foreign_function_impl(func: Var, return_type: Var, parameters: Var):
    function_name = require_constant_str(func)
    require_tuple_type(parameters)
    parameters = parameters.get_aggregate().items
    if is_none(return_type):
        add_operation_variadic(
            ForeignFunction,
            (),
            function_name=function_name,
            operands_=parameters,
        )
        return None
    else:
        result_type = require_constant_result_dtype(return_type)
        return add_operation(
            ForeignFunction,
            result_type,
            function_name=function_name,
            operands_=parameters,
        )


@cuda_lang_impl_registry.unflatten_aggregate_impl(ArrayTy)
def _unflatten_aggregate_array_impl(val: ArrayValue, ty: ArrayTy, result_var: Var | None):
    val = make_array_value_with_constants(val, ty)
    return Builder.get_current().make_aggregate(val, ty, result_var=result_var)


__all__ = (
    "AddrSpaceCast",
    "AtomicCAS",
    "AtomicExchange",
    "AtomicLoad",
    "AtomicRMW",
    "AtomicStore",
    "Assign",
    "AssumeBounded",
    "AssumeDivBy",
    "Branch",
    "BitCast",
    "InlinePTX",
    "CondBranch",
    "MakeTensorView",
    "MakeDummy",
    "Return",
    "RawBinaryArithmeticOperation",
    "RawFPowIOperation",
    "RawBinaryBitwiseOperation",
    "RawBitwiseShiftOperation",
    "RawComparisonOperation",
    "TileAsType",
    "TileReshape",
    "TileBroadcast",
    "TypedConst",
    "branch",
    "cond_branch",
    "return_",
    "IfElse",
    "EndBranch",
    "Loop",
    "Continue",
    "Break",
    "TilePrintf",
    "PointerOffset",
    "LoadPointer",
    "ReinterpretPointer",
    "StorePointer",
    "RawWhereOperation",
    "Unary",
    "RawLLVMIntrinsic",
    "CopyAsyncBulkTensorGlobalToShared",
    "CopyAsyncBulkTensorSharedToGlobal",
    "Fence",
    "FmaOperation",
    "ForeignFunction",
    "MathUnaryOperation",
    "Tcgen05Copy",
    "VectorConstruct",
    "VectorGetItem",
    "VectorInsert",
    "VectorReduce",
)
