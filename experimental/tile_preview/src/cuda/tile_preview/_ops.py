# SPDX-FileCopyrightText: Copyright (c) <2026> NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import inspect
import math
from dataclasses import dataclass
from pathlib import Path
from types import FunctionType
from typing import Optional

from cuda.tile._bytecode.version import BytecodeVersion
from cuda.tile._datatype import DType
from cuda.tile._exception import TileTypeError
from cuda.tile._ir.core_ops import build_tuple, strictly_typed_const
from cuda.tile._ir.ir import (
    Operation,
    MemoryEffect,
    Var,
    add_operation_variadic,
    attribute,
    operand,
)
from cuda.tile._ir.op_impl import (
    require_constant_int_tuple,
    require_constant_str,
    require_dataclass_type,
    require_dtype_spec,
    require_tuple_type,
)
from cuda.tile._ir.ops import tile_impl_registry
from cuda.tile._ir.type import (
    ClosureTy,
    DataclassValue,
    DTypeSpec,
    FunctionTy,
    TileTy,
    TokenTy,
    TupleTy,
)
from cuda.tile._ir2bytecode import BytecodeContext, dtype_typeid
from cuda.tile._memory_model import MemorySpace

from ._bytecode import attribute as preview_attribute
from cuda.tile._bytecode import encodings
from ._simt_provider import (
    Access, FragmentSpec, SimtProvider, Layout, ScratchSharedMemSpec, WrapperKind,
    layout_injective_size,
    layout_max_index,
    layout_size,
)
from ._stub import foreign_call, simt_call, simt_map
from ._types import (
    InputFragment, InputOutputFragment, OutputFragment, ScratchSharedMem,
    Synchronization, Tilelib,
)


def _constant_attributes(ctx: BytecodeContext, values: tuple[object, ...]):
    attrs = []
    for value in values:
        if isinstance(value, bool):
            raise TileTypeError("boolean foreign-call constant parameters are not supported")
        if isinstance(value, int):
            attrs.append(preview_attribute.SymbolicExprInt(value))
        elif isinstance(value, str):
            attrs.append(preview_attribute.SymbolicExprConstStr(value))
        elif isinstance(value, DType):
            attrs.append(preview_attribute.ConcreteType(dtype_typeid(ctx.type_table, value)))
        else:
            raise TileTypeError(
                "foreign-call constant parameters must be integers, strings, or dtypes"
            )
    return tuple(attrs)


@dataclass(eq=False)
class PreviewForeignCall(
    Operation,
    opcode="preview_foreign_call",
    memory_effect=MemoryEffect.STORE,
):
    tilelibs: tuple[tuple[Path, str], ...] = attribute()
    simt_provider: Optional[SimtProvider] = attribute(default=None)
    symbol_name: str | None = attribute()
    constant_params: tuple[object, ...] = attribute()
    inputs: tuple[Var, ...] = operand()
    token: Optional[Var] = operand(default=None)

    def generate_bytecode(self, ctx: BytecodeContext):
        assert self.symbol_name is not None, "Foreign-call symbol must be bound before emission"
        result_types = tuple(ctx.typeid_of(var) for var in self.result_vars)
        operands = tuple(ctx.get_value(var) for var in self.inputs)
        if self.token is not None:
            operands += (ctx.get_value(self.token),)
        result = encodings.encode_PreviewCallOp(
            ctx.builder,
            result_types=result_types,
            operands=operands,
            callee=self.symbol_name,
            const_args=_constant_attributes(ctx, self.constant_params),
            arg_attrs=None,
            res_attrs=None,
        )
        if result is None:
            return ()
        return result


def _parse_output_type(descriptor: Var, var_name: str) -> TileTy:
    descriptor_ty = descriptor.get_type()
    if isinstance(descriptor_ty, DTypeSpec):
        return TileTy(require_dtype_spec(descriptor), ())
    if isinstance(descriptor_ty, TupleTy):
        items = descriptor.get_aggregate().items
        if len(items) != 2:
            raise TileTypeError(f"{var_name} must be a dtype or (dtype, shape)")
        dtype = require_dtype_spec(items[0])
        shape = require_constant_int_tuple(items[1])
        if any(d < 0 for d in shape):
            raise TileTypeError(f"{var_name}.shape must be non-negative")
        return TileTy(dtype, shape)
    raise TileTypeError(f"{var_name} must be a dtype or (dtype, shape)")


@tile_impl_registry.impl(foreign_call, min_version=BytecodeVersion.V_13_5)
def foreign_call_impl(
    tilelibs: Var,
    symbol_name: Var,
    constant_params: Var,
    inputs: Var,
    output_types: Var,
) -> Var:
    # Validate tilelibs
    require_tuple_type(tilelibs)
    tilelib_values = []
    for i, item in enumerate(tilelibs.get_aggregate().items):
        if not item.is_constant():
            raise TileTypeError(f"tilelibs[{i}] must be a compile-time constant")
        value = item.get_constant()
        if not isinstance(value, Tilelib):
            raise TileTypeError(
                f"tilelibs[{i}] must be a tile_preview.Tilelib instance"
            )
        tilelib_values.append((Path(value.path), value.version))
    if not tilelib_values:
        raise TileTypeError("tilelibs must contain at least one Tilelib")

    # Validate symbol_name
    symbol_value = require_constant_str(symbol_name)
    if not symbol_value:
        raise TileTypeError("symbol_name must be a non-empty constant string")

    # Validate constant_params
    constant_values = []
    require_tuple_type(constant_params)
    for i, item in enumerate(constant_params.get_aggregate().items):
        if not item.is_constant():
            raise TileTypeError(
                f"constant_params[{i}] must be a compile-time constant"
            )
        value = item.get_constant()
        if isinstance(value, bool) or not isinstance(value, (int, str, DType)):
            raise TileTypeError(
                f"constant_params[{i}] must be an integer, string, or cuda.tile dtype;"
                f" got {type(value).__name__}"
            )
        constant_values.append(value)

    # Validate inputs
    call_inputs = []
    require_tuple_type(inputs)
    for i, item in enumerate(inputs.get_aggregate().items):
        item_ty = item.get_type()
        if isinstance(item_ty, TileTy):
            call_inputs.append(item)
        else:
            raise TileTypeError(
                f"inputs[{i}] must be a tile or scalar; got {item_ty}. "
                "Convert arrays with the foreign_pointer property"
            )

    # Validate output_types
    require_tuple_type(output_types)
    data_result_types = [
        _parse_output_type(descriptor, f"output_types[{i}]")
        for i, descriptor in enumerate(output_types.get_aggregate().items)
    ]

    # Create the operation
    results = add_operation_variadic(
        PreviewForeignCall,
        result_types=(*data_result_types, TokenTy()),
        tilelibs=tuple(tilelib_values),
        symbol_name=symbol_value,
        constant_params=tuple(constant_values),
        inputs=tuple(call_inputs),
        token=None,
    )
    return build_tuple(results[:-1])


def _require_constant_field(value: DataclassValue, field_name: str, var_name: str):
    field = value.get_field(field_name)
    if not field.is_constant():
        raise TileTypeError(f"{var_name}.{field_name} must be a compile-time constant")
    return field.get_constant()


def _validate_layout_structure(shape, stride, var_name: str):
    if isinstance(shape, tuple) and isinstance(stride, tuple):
        if len(shape) != len(stride):
            raise TileTypeError(
                f"{var_name}: shape and stride must have the same nesting structure, "
                f"but got {shape} and {stride}")
        for x, y in zip(shape, stride):
            _validate_layout_structure(x, y, var_name)
        return
    if isinstance(shape, tuple) or isinstance(stride, tuple):
        raise TileTypeError(
            f"{var_name}: shape and stride must have the same nesting structure, "
            f"but got {shape} and {stride}")
    if not isinstance(shape, int) or isinstance(shape, bool) or shape < 1:
        raise TileTypeError(
            f"{var_name}.shape entries must be positive integers, got {shape!r}")
    if not isinstance(stride, int) or isinstance(stride, bool) or stride < 0:
        raise TileTypeError(
            f"{var_name}.stride entries must be non-negative integers, got {stride!r}")


def _parse_layout(layout, var_name: str) -> Layout:
    if not (isinstance(layout, tuple) and len(layout) == 2
            and all(isinstance(x, tuple) for x in layout)):
        raise TileTypeError(f"{var_name} must be a (shape, stride) pair of tuples, "
                            f"got {layout!r}")
    _validate_layout_structure(layout[0], layout[1], var_name)
    return Layout(*layout)


_FRAGMENT_ACCESS = {
    InputFragment: Access.IN,
    OutputFragment: Access.OUT,
    InputOutputFragment: Access.INOUT,
}


def _is_power_of_two(n: int) -> bool:
    return n > 0 and n & (n - 1) == 0


def _parse_fragment_alignment(alignment, dtype, var_name: str) -> Optional[int]:
    if alignment is None:
        return None
    if not isinstance(alignment, int) or isinstance(alignment, bool):
        raise TileTypeError(f"{var_name} must be None or an integer number of bytes, "
                            f"got {alignment!r}")
    bits = alignment * 8
    if alignment <= 0 or bits % dtype.bitwidth:
        raise TileTypeError(
            f"{var_name} must be a positive multiple of the element size "
            f"({dtype.bitwidth} bits), got {alignment} bytes")
    elements = bits // dtype.bitwidth
    if not _is_power_of_two(elements):
        raise TileTypeError(
            f"{var_name} must be a power of two number of elements, got {alignment} bytes "
            f"= {elements} elements of {dtype}")
    return alignment


def _validate_fragment_layouts(
      memory_layout: Layout, fragmap: Layout, tile_ty: TileTy, var_name: str):
    # The memory_layout must be flat, because the fragment is passed as a cl.Array with one
    # dimension per mode
    if any(isinstance(mode, tuple) for mode in memory_layout.shape):
        raise TileTypeError(
            f"{var_name}.memory_layout must be flat, with one integer extent and stride per "
            f"mode and no nested modes, got {memory_layout.shape}")

    # Fragmap must have 3 modes (invocation, participant, footprint)
    if len(fragmap.shape) != 3:
        raise TileTypeError(
            f"{var_name}.fragmap must have 3 modes (invocation, participant, footprint), "
            f"got {fragmap.shape}")

    # Footprint mode size must equal the size of the memory_layout
    footprint = layout_size(fragmap.shape[2])
    elements = layout_size(memory_layout.shape)
    if footprint != elements:
        raise TileTypeError(
            f"{var_name}: the fragmap footprint mode size ({footprint}) must equal the size "
            f"of the memory_layout ({elements})")

    # Max layout index max be aligned with the size of the memory_layout
    memory_layout_max_index = layout_max_index(memory_layout.shape, memory_layout.stride)
    if memory_layout_max_index >= footprint:
        raise TileTypeError(
            f"{var_name}: the memory_layout has {elements} elements, "
            f"but the largest index is {memory_layout_max_index}")

    # Validate the fragmap covers the data tile
    invocations = layout_injective_size(fragmap.shape[0], fragmap.stride[0])
    participants = layout_injective_size(fragmap.shape[1], fragmap.stride[1])
    covered = invocations * participants * footprint
    tile_elements = math.prod(tile_ty.shape)
    if covered != tile_elements:
        raise TileTypeError(
            f"{var_name}: the fragmap covers {invocations} distinct invocation(s) * "
            f"{participants} distinct participant(s) * {footprint} footprint element(s) = "
            f"{covered}, but the tile has {tile_elements} element(s)")

    # Max fragmap index must be aligned with the size of the tile
    fragmap_max_index = layout_max_index(fragmap.shape, fragmap.stride)
    if fragmap_max_index >= tile_elements:
        raise TileTypeError(
            f"{var_name}: the fragmap largest index is {fragmap_max_index}, but the tile has "
            f"{tile_elements} element(s)")


def _parse_fragment(item: Var, var_name: str, access: Access) -> tuple[FragmentSpec, Var]:
    value = item.get_aggregate()
    assert isinstance(value, DataclassValue)

    memory_space = _require_constant_field(value, "memory_space", var_name)
    if memory_space not in (MemorySpace.LOCAL, MemorySpace.SHARED):
        raise TileTypeError(
            f"{var_name}.memory_space must be MemorySpace.LOCAL or MemorySpace.SHARED, "
            f"got {memory_space!r}")

    memory_layout_var = _require_constant_field(value, "memory_layout", var_name)
    memory_layout = _parse_layout(memory_layout_var, f"{var_name}.memory_layout")
    fragmap_var = _require_constant_field(value, "fragmap", var_name)
    fragmap = _parse_layout(fragmap_var, f"{var_name}.fragmap")

    if access is Access.OUT:
        output_type = value.get_field("output_type")
        tile_ty = _parse_output_type(output_type, f"{var_name}.output_type")
        input_var = strictly_typed_const(0, tile_ty)
    else:  # IN / INOUT
        data = value.get_field("data")
        tile_ty = data.get_type()
        if not isinstance(tile_ty, TileTy):
            raise TileTypeError(f"{var_name}.data must be a tile or scalar, got {tile_ty}")
        input_var = data

    _validate_fragment_layouts(memory_layout, fragmap, tile_ty, var_name)

    alignment = _parse_fragment_alignment(
        _require_constant_field(value, "alignment", var_name), tile_ty.dtype,
        f"{var_name}.alignment")
    spec = FragmentSpec(access, memory_space, memory_layout, fragmap,
                        tile_ty.dtype, tuple(tile_ty.shape), alignment)
    return spec, input_var


def _parse_scratch_item(item: Var, var_name: str) -> ScratchSharedMemSpec:
    value = item.get_aggregate()
    assert isinstance(value, DataclassValue)

    shape = require_constant_int_tuple(value.get_field("shape"), allow_single_int=True)
    if any(d <= 0 for d in shape):
        raise TileTypeError(
            f"{var_name}.shape must be a positive integer or a tuple of positive "
            f"integers, got {shape!r}")

    dtype = require_dtype_spec(value.get_field("dtype"))
    if dtype.bitwidth % 8:
        raise TileTypeError(
            f"{var_name}.dtype must be at least one byte wide, got {dtype} ({dtype.bitwidth} bits)")

    alignment = _require_constant_field(value, "alignment", var_name)
    if alignment is not None:
        if not isinstance(alignment, int) or isinstance(alignment, bool):
            raise TileTypeError(f"{var_name}.alignment must be None or an integer number of "
                                f"bytes, got {alignment!r}")
        element_size = dtype.bitwidth // 8
        if not _is_power_of_two(alignment) or alignment < element_size:
            raise TileTypeError(
                f"{var_name}.alignment must be a power of two of at least the element size "
                f"({element_size} bytes), got {alignment}")
    return ScratchSharedMemSpec(shape, dtype, alignment)


def _parse_args(
    args: Var,
) -> tuple[tuple[FragmentSpec | ScratchSharedMemSpec, ...], tuple[Var, ...]]:
    require_tuple_type(args)
    arg_specs, input_data = [], []
    for index, item in enumerate(args.get_aggregate().items):
        ty = require_dataclass_type(item)
        if ty.cls is ScratchSharedMem:
            arg_specs.append(_parse_scratch_item(item, f"args[{index}]"))
        elif ty.cls in _FRAGMENT_ACCESS:
            spec, input_var = _parse_fragment(item, f"args[{index}]", _FRAGMENT_ACCESS[ty.cls])
            arg_specs.append(spec)
            input_data.append(input_var)
        else:
            raise TileTypeError(
                f"args[{index}] must be a tile_preview.InputFragment, OutputFragment, "
                f"InputOutputFragment or ScratchSharedMem, got {ty}")

    # Validate fragments
    fragments = [arg for arg in arg_specs if isinstance(arg, FragmentSpec)]
    if not fragments:
        raise TileTypeError(
            "args must contain at least one InputFragment, OutputFragment or InputOutputFragment")

    participants = {layout_size(fragment.fragmap.shape[1]) for fragment in fragments}
    if len(participants) > 1:
        raise TileTypeError(
            "All fragments of one call must have the same number of participant threads, "
            f"got {sorted(participants)}")
    invocations = {layout_size(fragment.fragmap.shape[0]) for fragment in fragments}
    if len(invocations) > 1:
        raise TileTypeError(
            "All fragments of one call must have the same number of invocations, "
            f"got {sorted(invocations)}")
    return tuple(arg_specs), tuple(input_data)


def _require_python_function(function: Var) -> FunctionType:
    function_ty = function.get_type()
    if isinstance(function_ty, ClosureTy):
        raise TileTypeError("The function must be a Python function defined outside the "
                            "kernel, not a lambda or a function nested in the kernel")
    if not (isinstance(function_ty, FunctionTy) and isinstance(function_ty.func, FunctionType)):
        raise TileTypeError(f"The function must be a Python function, got {function_ty}")
    # Reject module-level lambda
    if function_ty.func.__name__ == "<lambda>":
        raise TileTypeError("A lambda cannot be used here; define the function with `def`")
    return function_ty.func


@tile_impl_registry.impl(simt_call, min_version=BytecodeVersion.V_13_6)
def simt_call_impl(
    function: Var, args: Var, synchronization: Var
) -> Var:
    # Validate function
    python_function = _require_python_function(function)

    # Parse and validate args
    arg_specs, input_data = _parse_args(args)

    # Validate synchronization
    if not synchronization.is_constant() or not isinstance(
            synchronization.get_constant(), Synchronization):
        raise TileTypeError("synchronization must be a compile-time tile_preview.Synchronization")

    # Validate the number of args matches the number of parameters in the function
    num_parameters = len(inspect.signature(python_function).parameters)
    if num_parameters != len(arg_specs):
        raise TileTypeError(
            f"SIMT function `{python_function.__name__}` takes {num_parameters} parameter(s) "
            f"but `args` has {len(arg_specs)} entr{'y' if len(arg_specs) == 1 else 'ies'}; pass "
            f"one parameter per entry, in order")

    provider = SimtProvider(python_function, WrapperKind.CALL, arg_specs,
                            synchronization.get_constant())

    # Create the operation
    result_types = tuple(TileTy(f.dtype, f.shape) for f in provider.fragments
                         if f.access is not Access.IN)
    results = add_operation_variadic(
        PreviewForeignCall,
        result_types=(*result_types, TokenTy()),
        tilelibs=(),
        symbol_name=None,
        constant_params=(),
        inputs=input_data,
        token=None,
        simt_provider=provider,
    )
    return build_tuple(results[:-1])


@tile_impl_registry.impl(simt_map, min_version=BytecodeVersion.V_13_6)
def simt_map_impl(function: Var, tile: Var) -> Var:
    # Validate the function
    python_function = _require_python_function(function)
    parameters = inspect.signature(python_function).parameters
    if len(parameters) != 1:
        raise TileTypeError(
            f"The function must take exactly one parameter as the element, "
            f"but got {len(parameters)}")

    # Validate tile
    tile_ty = tile.get_type()
    if not isinstance(tile_ty, TileTy) or tile_ty.shape == ():
        raise TileTypeError(f"simt_map needs a tile with at least one dimension, "
                            f"got {tile_ty}")

    # Build element-wise fragment spec
    spec = FragmentSpec(
        Access.INOUT, MemorySpace.LOCAL,
        memory_layout=Layout((1,), (1,)),
        fragmap=Layout((math.prod(tile_ty.shape), 1, 1), (1, 0, 0)),
        dtype=tile_ty.dtype, shape=tuple(tile_ty.shape))

    # Build and validate SimtProvider
    provider = SimtProvider(python_function, WrapperKind.MAP, (spec,),
                            Synchronization.NONE)

    # Create the operation
    results = add_operation_variadic(
        PreviewForeignCall,
        result_types=(TileTy(tile_ty.dtype, tile_ty.shape), TokenTy()),
        tilelibs=(),
        symbol_name=None,
        constant_params=(),
        inputs=(tile,),
        token=None,
        simt_provider=provider,
    )
    return results[0]
