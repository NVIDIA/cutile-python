# SPDX-FileCopyrightText: Copyright (c) <2026> NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Validated lowering of PTX scalar and packed conversions."""

from cuda.lang import _datatype as dt
from cuda.lang._target import TargetInfo
from cuda.lang._enums import RoundingMode, SaturationMode
from cuda.lang._ir.type_checking_helpers import (
    require_scalar_type, require_scalar_or_opaque_type, require_vector_type,
)
from cuda.lang._stub import convert
from enum import Enum
from cuda.tile._exception import InvalidValueError, TypeCheckingError, UnsupportedFeatureError
from cuda.tile._ir.arithmetic_ops import astype
from cuda.tile._ir.op_impl import (
    ImplRegistry,
    require_constant_bool,
    require_constant_enum,
    require_dtype_spec,
)
from cuda.tile._ir.type import NONE
from cuda.tile._ir.ops import implicit_cast

from cuda.lang._ir.type import ScalarTy, VectorTy, OpaqueTy
from cuda.tile._ir.ops import strictly_typed_const

from .core_api_impl import bitcast, reinterpret_to
from .vector_impl import vector_getitem_raw
from .inline_ptx_impl import inline_ptx

_registry = ImplRegistry()
impl = _registry.impl


def convert_impl_registry():
    return _registry


class CvtType(Enum):
    """Internal PTX scalar suffix."""

    U8 = "u8"
    U16 = "u16"
    U32 = "u32"
    U64 = "u64"
    S8 = "s8"
    S16 = "s16"
    S32 = "s32"
    S64 = "s64"
    F16 = "f16"
    BF16 = "bf16"
    F32 = "f32"
    F64 = "f64"
    TF32 = "tf32"


_WIDENED_INTEGERS = {
    CvtType.U8: dt.uint32,
    CvtType.U16: dt.uint32,
    CvtType.S8: dt.int32,
    CvtType.S16: dt.int32,
}
_SCALAR_TYPES = {
    dt.uint8: CvtType.U8,
    dt.uint16: CvtType.U16,
    dt.uint32: CvtType.U32,
    dt.uint64: CvtType.U64,
    dt.int8: CvtType.S8,
    dt.int16: CvtType.S16,
    dt.int32: CvtType.S32,
    dt.int64: CvtType.S64,
    dt.float16: CvtType.F16,
    dt.bfloat16: CvtType.BF16,
    dt.float32: CvtType.F32,
    dt.float64: CvtType.F64,
    dt.tfloat32: CvtType.TF32,
}
_FORMATS = {
    8: {dt.float8_e4m3fn: "e4m3", dt.float8_e5m2: "e5m2"},
    4: {dt.float4_e2m1fn_x2: "e2m1"},
}


def prepare_random_bits_operand(value):
    dtype = dt.uint32
    actual = require_scalar_type(value).dtype
    if actual == dtype:
        return value
    if dt.is_integral(actual) and dt.is_integral(dtype) and actual.bitwidth == dtype.bitwidth:
        return bitcast(value, dtype)
    if value.is_constant():
        return implicit_cast(value, dtype, f"Cannot cast to `random_bits` {value} to {dtype}")
    raise TypeCheckingError(f"Conversion requires {dtype} for `random_bits` but got {actual}")


def validate_conversion_target(opcode: str, target: TargetInfo):
    # Check known target restrictions; the assembler checks instruction legality.
    sm = target.major * 10 + target.minor
    parts = opcode.split(".")
    family = target.suffix in ("a", "f")
    required = None
    supported = True
    narrow_types = {"e4m3x2", "e5m2x2", "e2m1x2"}
    needs_94 = (
        "pzo" in parts
        or "scaled::n1::ue8m0" in parts
        or "ue5m3x2" in parts
        or ("rz" in parts and len(parts) >= 2 and parts[-2] in narrow_types)
    )
    cc_string = f"compute_{sm}{target.suffix or ''}"
    if needs_94:
        if not (target.major == 10 and target.minor >= 7 and family):
            raise UnsupportedFeatureError(
                "This conversion requires PTX 9.4 and an SM107a/f-family target "
                f"but got {cc_string}"
            )
    if "rs" in parts:
        supported = sm in (100, 103, 107) and target.suffix == "a"
        required = "SM100a, SM103a, or SM107a stochastic conversions"
    elif "s2f6x2" in parts:
        supported = sm in (100, 103, 107, 110, 120, 121) and target.suffix == "a"
        required = "SM100a, SM103a, SM107a, SM110a, SM120a, or SM121a"
    elif parts[-2:] in (["bf16x2", "e4m3x2"], ["bf16x2", "e5m2x2"]):
        supported = target.major in (10, 11, 12) and family
        required = "a supported SM100/110/120-family a/f target"
    elif set(parts) & {"e2m1x2", "ue8m0x2"}:
        supported = target.major in (10, 11, 12) and family
        required = "a supported SM100/110/120-family a/f target"
    if not supported:
        raise UnsupportedFeatureError(
            f"This conversion requires {required} but got {cc_string}"
        )


def conversion_ptx(opcode, operand_count):
    validate_conversion_target(opcode, TargetInfo.get_current())
    refs = ", ".join(f"%{i}" for i in range(operand_count + 1))
    return f"{opcode} {refs};"


def require_packed_float_suffix(value, size):
    dtype = require_dtype_spec(value)
    if dtype not in _FORMATS[size]:
        raise InvalidValueError(f"Expected an FP{size} format, got {dtype}")
    return _FORMATS[size][dtype]


def require_rounding_mode_suffix(value, allowed):
    mode = require_constant_enum(value, RoundingMode)
    if mode not in allowed:
        raise InvalidValueError("Unsupported conversion rounding mode: " + mode.name)
    return mode.name.lower()


@impl(convert.round)
def round_impl(a, rounding_mode):
    dtype = require_scalar_type(a).dtype
    if dtype not in (dt.float16, dt.bfloat16, dt.float32, dt.float64):
        raise TypeCheckingError("round requires a float16, bfloat16, float32, or float64 scalar")
    rounding = require_rounding_mode_suffix(
        rounding_mode, (RoundingMode.RN, RoundingMode.RZ, RoundingMode.RM, RoundingMode.RP)
    ) + "i"
    suffix = _SCALAR_TYPES[dtype].value
    (result,) = inline_ptx(f"cvt.{rounding}.{suffix}.{suffix} %0, %1;", dtype, a)
    return result


@impl(convert.convert)
def convert_impl(a, dtype, rounding_mode, flush_to_zero, saturation_mode, relu, positive_zero):
    source_dtype = require_scalar_type(a).dtype
    result_dtype = require_dtype_spec(dtype)
    if source_dtype == result_dtype:
        raise InvalidValueError(
            "convert requires different source and destination dtypes; "
            "use round to round a float while preserving its dtype"
        )
    if source_dtype not in _SCALAR_TYPES or result_dtype not in _SCALAR_TYPES:
        raise TypeCheckingError(
            f"Unsupported scalar conversion from {source_dtype} to {result_dtype}"
        )
    src = _SCALAR_TYPES[source_dtype]
    dst = _SCALAR_TYPES[result_dtype]
    if src == CvtType.TF32:
        raise InvalidValueError("TF32 is only supported as a conversion destination")
    flush = require_constant_bool(flush_to_zero)
    saturation = require_constant_enum(saturation_mode, SaturationMode)
    if saturation not in (SaturationMode.NONE, SaturationMode.SAT, SaturationMode.SATFINITE):
        raise InvalidValueError("Unsupported conversion saturation mode")
    saturate = saturation == SaturationMode.SAT
    if flush and CvtType.F32 not in (src, dst):
        raise InvalidValueError("flush_to_zero=True requires an F32 source or destination")
    src_int = src.value[0] in "us"
    dst_int = dst.value[0] in "us"
    rounding = ""
    if rounding_mode.get_type() != NONE:
        mode = require_constant_enum(rounding_mode, RoundingMode)
        if mode in (RoundingMode.RN, RoundingMode.RZ, RoundingMode.RM, RoundingMode.RP):
            rounding = mode.name.lower() + ("i" if not src_int and dst_int else "")
        elif mode == RoundingMode.RZI and not src_int and dst_int:
            rounding = "rzi"
        elif mode == RoundingMode.RA and dst == CvtType.TF32:
            rounding = "rna"
        else:
            raise InvalidValueError("Unsupported conversion rounding mode")
    if dst == CvtType.TF32:
        if src != CvtType.F32 or flush or saturate:
            raise InvalidValueError("TF32 conversion requires F32 without ftz or sat")
        rounding = rounding or "rna"
        if rounding not in ("rna", "rn", "rz"):
            raise InvalidValueError("TF32 rounding must be RN, RZ, or RA")
    if src_int and dst_int and rounding:
        raise InvalidValueError("Integer-to-integer conversion does not take rounding")
    cross_half = {src, dst} == {CvtType.F16, CvtType.BF16}
    if not rounding and (
        cross_half
        or src_int != dst_int
        or (not src_int and source_dtype.bitwidth > result_dtype.bitwidth)
    ):
        raise InvalidValueError("This conversion requires an explicit rounding mode")
    finite = saturation == SaturationMode.SATFINITE
    positive = require_constant_bool(relu)
    if finite or positive:
        if src != CvtType.F32 or dst not in (CvtType.F16, CvtType.BF16, CvtType.TF32):
            raise InvalidValueError("satfinite/relu require F32 to F16, BF16, or TF32")
        if flush or saturate:
            raise InvalidValueError("satfinite/relu cannot be combined with ftz or sat")
        if rounding not in ("rn", "rz") and not (
            dst == CvtType.TF32 and rounding == "rna" and not positive
        ):
            raise InvalidValueError("Specialized scalar conversion requires RN or RZ")
    pzo = require_constant_bool(positive_zero)
    if pzo and (
        src != CvtType.F32
        or dst not in (CvtType.F16, CvtType.BF16, CvtType.TF32)
        or flush
        or saturate
        or rounding not in ("rn", "rz")
    ):
        raise InvalidValueError(
            "positive_zero requires F32 to F16/BF16/TF32 with RN/RZ and no SAT/FTZ"
        )
    opcode = "cvt" + ("." + rounding if rounding else "")
    opcode += ".ftz" if flush else ""
    opcode += ".sat" if saturate else ""
    opcode += ".satfinite" if finite else ""
    opcode += ".relu" if positive else ""
    opcode += ".pzo" if pzo else ""
    opcode += f".{dst.value}.{src.value}"
    # BF16 instructions require exact-width integer registers, unlike the
    # relaxed register widths accepted by most scalar cvt forms.
    source_container = (
        source_dtype if dst == CvtType.BF16 else _WIDENED_INTEGERS.get(src, source_dtype)
    )
    result_container = (
        result_dtype if src == CvtType.BF16 else _WIDENED_INTEGERS.get(dst, result_dtype)
    )
    operand = astype(a, source_container) if source_dtype != source_container else a
    (result,) = inline_ptx(conversion_ptx(opcode, 1), result_container, operand)
    return astype(result, result_dtype) if result_container != result_dtype else result


def require_vector_dtype_and_length(value, dtype, length):
    ty = require_vector_type(value, length)
    if ty.element_dtype != dtype:
        raise TypeCheckingError(f"Conversion requires vector of {dtype}, got {ty}")


def extract_f32_lanes_high_first(value, length):
    require_vector_dtype_and_length(value, dt.float32, length)
    # PTX lists the high lane first; CUDA Lang vectors index the low lane first.
    return [
        vector_getitem_raw(value, strictly_typed_const(i, ScalarTy(dt.int32)))
        for i in reversed(range(length))
    ]


def reinterpret_packed_conversion_result(value, dtype, length):
    if dtype == dt.float4_e2m1fn_x2:
        if length == 2:
            return bitcast(value, dtype)
        return reinterpret_to(value, VectorTy(dtype, 2))
    return reinterpret_to(value, VectorTy(dtype, length))


def prepare_packed_source_operand(value):
    if isinstance(value.get_type(), OpaqueTy):
        return bitcast(value, dt.uint8)
    return reinterpret_to(value, ScalarTy(dt.uint16))


@impl(convert.convert_f32x2_to_f16x2, fixed_args=["f16"])
@impl(convert.convert_f32x2_to_bf16x2, fixed_args=["bf16"])
def convert_f32_pair_to_half_impl(dst, a, rounding_mode, saturation_mode, relu, positive_zero):
    rounding = require_rounding_mode_suffix(rounding_mode, (RoundingMode.RN, RoundingMode.RZ))
    saturation = require_constant_enum(saturation_mode, SaturationMode)
    if saturation not in (SaturationMode.NONE, SaturationMode.SATFINITE):
        raise InvalidValueError("Packed half conversion supports NONE or SATFINITE saturation")
    suffix = ".satfinite" if saturation == SaturationMode.SATFINITE else ""
    relu_modifier = ".relu" if require_constant_bool(relu) else ""
    positive_zero_modifier = ".pzo" if require_constant_bool(positive_zero) else ""
    opcode = f"cvt.{rounding}{relu_modifier}{suffix}{positive_zero_modifier}.{dst}x2.f32"
    (result,) = inline_ptx(conversion_ptx(opcode, 2), dt.uint32,
                           *extract_f32_lanes_high_first(a, 2))
    return reinterpret_to(result, VectorTy(dt.float16 if dst == "f16" else dt.bfloat16, 2))


@impl(convert.convert_f32x2_to_f8x2, fixed_args=[8])
@impl(convert.convert_f32x2_to_f4x2, fixed_args=[4])
def narrow_f32_impl(size, a, dtype, rounding_mode, relu, positive_zero):
    return emit_pair_to_fp8_or_fp4(
        size, "f32", extract_f32_lanes_high_first(a, 2), dtype, rounding_mode, relu, positive_zero
    )


@impl(convert.convert_f16x2_to_f8x2, fixed_args=[8, "f16x2"])
@impl(convert.convert_f16x2_to_f4x2, fixed_args=[4, "f16x2"])
@impl(convert.convert_bf16x2_to_f8x2, fixed_args=[8, "bf16x2"])
@impl(convert.convert_bf16x2_to_f4x2, fixed_args=[4, "bf16x2"])
def narrow_half_impl(size, src, a, dtype, rounding_mode, relu, positive_zero):
    require_vector_dtype_and_length(a, dt.float16 if src == "f16x2" else dt.bfloat16, 2)
    return emit_pair_to_fp8_or_fp4(
        size,
        src,
        [reinterpret_to(a, ScalarTy(dt.uint32))],
        dtype,
        rounding_mode,
        relu,
        positive_zero,
    )


def emit_pair_to_fp8_or_fp4(
    size, src, operands, dtype, rounding_mode, relu, positive_zero, scale=None
):
    rounding = require_rounding_mode_suffix(rounding_mode, (RoundingMode.RN, RoundingMode.RZ))
    scaled = ""
    if scale is not None:
        operands = [*operands, prepare_scalar_scale_operand(scale)]
        scaled = ".scaled::n1::ue8m0"
    relu_modifier = ".relu" if require_constant_bool(relu) else ""
    positive_zero_modifier = ".pzo" if require_constant_bool(positive_zero) else ""
    opcode = (
        f"cvt.{rounding}.satfinite{relu_modifier}{positive_zero_modifier}{scaled}"
        f".{require_packed_float_suffix(dtype, size)}x2.{src}"
    )
    (result,) = inline_ptx(
        conversion_ptx(opcode, len(operands)), dt.uint8 if size == 4 else dt.uint16, *operands
    )
    return reinterpret_packed_conversion_result(result, require_dtype_spec(dtype), 2)


def require_packed_conversion_source_dtype(a, size):
    if size == 4:
        dtype = require_scalar_or_opaque_type(a).dtype
    else:
        dtype = require_vector_type(a, 2).element_dtype
    if dtype not in _FORMATS[size]:
        raise TypeCheckingError(f"Expected an FP{size} conversion operand, got {a.get_type()}")
    return dtype


@impl(convert.convert_f8x2_to_f16x2, fixed_args=[8])
@impl(convert.convert_f4x2_to_f16x2, fixed_args=[4])
def convert_packed_pair_to_f16_impl(size, a, relu):
    source_dtype = require_packed_conversion_source_dtype(a, size)
    operand = prepare_packed_source_operand(a)
    relu_modifier = ".relu" if require_constant_bool(relu) else ""
    opcode = f"cvt.rn{relu_modifier}.f16x2.{_FORMATS[size][source_dtype]}x2"
    (result,) = inline_ptx(conversion_ptx(opcode, 1), dt.uint32, operand)
    return reinterpret_to(result, VectorTy(dt.float16, 2))


@impl(convert.convert_f32x4_to_f8x4_stochastic, fixed_args=[8])
@impl(convert.convert_f32x4_to_f4x4_stochastic, fixed_args=[4])
def convert_f32_quad_stochastic_impl(size, a, dtype, random_bits, relu):
    relu_modifier = ".relu" if require_constant_bool(relu) else ""
    opcode = f"cvt.rs{relu_modifier}.satfinite.{require_packed_float_suffix(dtype, size)}x4.f32"
    operands = extract_f32_lanes_high_first(a, 4)
    operands.append(prepare_random_bits_operand(random_bits))
    validate_conversion_target(opcode, TargetInfo.get_current())
    (result,) = inline_ptx(
        f"{opcode} %0, {{%1, %2, %3, %4}}, %5;",
        dt.uint16 if size == 4 else dt.uint32,
        *operands,
    )
    return reinterpret_packed_conversion_result(result, require_dtype_spec(dtype), 4)


def require_finite_saturation_modifier(value):
    mode = require_constant_enum(value, SaturationMode)
    if mode not in (SaturationMode.NONE, SaturationMode.SATFINITE):
        raise InvalidValueError("Conversion supports NONE or SATFINITE saturation")
    return ".satfinite" if mode == SaturationMode.SATFINITE else ""


def prepare_scalar_scale_operand(value):
    dtype = require_scalar_type(value).dtype
    if dtype != dt.float8_e8m0fnu:
        raise TypeCheckingError(
            f"scale requires a scalar float8_e8m0fnu but got {dtype}"
        )
    return value


def prepare_scale_pair_operand(value):
    require_vector_dtype_and_length(value, dt.float8_e8m0fnu, 2)
    return prepare_packed_source_operand(value)


def prepare_pair_conversion_operands(value, src):
    if src == "f32":
        return extract_f32_lanes_high_first(value, 2)
    require_vector_dtype_and_length(value, dt.float16 if src == "f16" else dt.bfloat16, 2)
    return [reinterpret_to(value, ScalarTy(dt.uint32))]


@impl(convert.convert_f32x2_to_f16x2_stochastic, fixed_args=["f16"])
@impl(convert.convert_f32x2_to_bf16x2_stochastic, fixed_args=["bf16"])
def stochastic_half_impl(dst, a, random_bits, saturation_mode, relu):
    operands = [*extract_f32_lanes_high_first(a, 2), prepare_random_bits_operand(random_bits)]
    relu_modifier = ".relu" if require_constant_bool(relu) else ""
    saturation_modifier = require_finite_saturation_modifier(saturation_mode)
    opcode = f"cvt.rs{relu_modifier}{saturation_modifier}.{dst}x2.f32"
    (result,) = inline_ptx(conversion_ptx(opcode, len(operands)), dt.uint32, *operands)
    return reinterpret_to(result, VectorTy(dt.float16 if dst == "f16" else dt.bfloat16, 2))


@impl(convert.convert_f32x2_to_s2f6x2_scaled, fixed_args=["f32"])
@impl(convert.convert_bf16x2_to_s2f6x2_scaled, fixed_args=["bf16"])
def narrow_s2f6_scaled_impl(src, a, scale, rounding_mode, relu):
    return emit_pair_to_s2f6(src, a, rounding_mode, relu, scale)


_SPECIAL_DTYPES = {"ue8m0": dt.float8_e8m0fnu, "s2f6": dt.fixed8_s2f6, "ue5m3": dt.float8_ue5m3}


@impl(convert.convert_f32x2_to_ue8m0x2, fixed_args=["f32"])
@impl(convert.convert_bf16x2_to_ue8m0x2, fixed_args=["bf16"])
def emit_pair_to_ue8m0(src, a, rounding_mode, saturation_mode):
    saturation = require_finite_saturation_modifier(saturation_mode)
    rounding = require_rounding_mode_suffix(rounding_mode, (RoundingMode.RZ, RoundingMode.RP))
    operands = prepare_pair_conversion_operands(a, src)
    source = "f32" if src == "f32" else src + "x2"
    opcode = f"cvt.{rounding}{saturation}.ue8m0x2.{source}"
    (result,) = inline_ptx(conversion_ptx(opcode, len(operands)), dt.uint16, *operands)
    return reinterpret_packed_conversion_result(result, dt.float8_e8m0fnu, 2)


def emit_pair_to_s2f6(src, a, rounding_mode, relu, scale=None):
    relu_modifier = ".relu" if require_constant_bool(relu) else ""
    rounding = require_rounding_mode_suffix(rounding_mode, (RoundingMode.RN, RoundingMode.RZ))
    operands = prepare_pair_conversion_operands(a, src)
    scaled = ""
    if scale is not None:
        operands.append(prepare_scale_pair_operand(scale))
        scaled = ".scaled::n2::ue8m0"
    source = "f32" if src == "f32" else src + "x2"
    opcode = f"cvt.{rounding}.satfinite{relu_modifier}{scaled}.s2f6x2.{source}"
    (result,) = inline_ptx(conversion_ptx(opcode, len(operands)), dt.uint16, *operands)
    return reinterpret_packed_conversion_result(result, dt.fixed8_s2f6, 2)


@impl(convert.convert_ue8m0x2_to_bf16x2)
def convert_ue8m0x2_to_bf16x2_impl(a):
    return emit_8bit_pair_to_f16_or_bf16("ue8m0", "bf16", a, "", "")


@impl(convert.convert_s2f6x2_to_bf16x2_scaled)
def convert_s2f6x2_to_bf16x2_scaled_impl(a, scale, saturation_mode, relu):
    saturation_modifier = require_finite_saturation_modifier(saturation_mode)
    relu_modifier = ".relu" if require_constant_bool(relu) else ""
    return emit_8bit_pair_to_f16_or_bf16(
        "s2f6", "bf16", a, saturation_modifier, relu_modifier, scale
    )


def emit_8bit_pair_to_f16_or_bf16(fmt, dst, a, saturation, relu, scale=None):
    require_vector_dtype_and_length(a, _SPECIAL_DTYPES[fmt], 2)
    operands = [prepare_packed_source_operand(a)]
    scaled = ""
    if scale is not None:
        operands.append(prepare_scale_pair_operand(scale))
        scaled = ".scaled::n2::ue8m0"
    opcode = f"cvt.rn{saturation}{relu}{scaled}.{dst}x2.{fmt}x2"
    (result,) = inline_ptx(conversion_ptx(opcode, len(operands)), dt.uint32, *operands)
    return reinterpret_to(result, VectorTy(dt.float16 if dst == "f16" else dt.bfloat16, 2))


def emit_packed_pair_to_bf16(size, scaled, a, saturation_mode, relu, scale=None):
    source_dtype = require_packed_conversion_source_dtype(a, size)
    operands = [prepare_packed_source_operand(a)]
    suffix = ""
    if scaled:
        operands.append(prepare_scale_pair_operand(scale))
        suffix = ".scaled::n2::ue8m0"
    relu_modifier = ".relu" if require_constant_bool(relu) else ""
    saturation_modifier = require_finite_saturation_modifier(saturation_mode)
    opcode = (
        f"cvt.rn{relu_modifier}{saturation_modifier}{suffix}.bf16x2"
        f".{_FORMATS[size][source_dtype]}x2"
    )
    (result,) = inline_ptx(conversion_ptx(opcode, len(operands)), dt.uint32, *operands)
    return reinterpret_to(result, VectorTy(dt.bfloat16, 2))


@impl(convert.convert_f32x2_to_f8x2_scaled, fixed_args=[8, "f32"])
@impl(convert.convert_f32x2_to_f4x2_scaled, fixed_args=[4, "f32"])
@impl(convert.convert_f16x2_to_f8x2_scaled, fixed_args=[8, "f16"])
@impl(convert.convert_f16x2_to_f4x2_scaled, fixed_args=[4, "f16"])
@impl(convert.convert_bf16x2_to_f8x2_scaled, fixed_args=[8, "bf16"])
@impl(convert.convert_bf16x2_to_f4x2_scaled, fixed_args=[4, "bf16"])
def narrow_scaled_impl(size, src, a, dtype, scale, rounding_mode, relu, positive_zero):
    source = "f32" if src == "f32" else src + "x2"
    return emit_pair_to_fp8_or_fp4(
        size, source, prepare_pair_conversion_operands(a, src), dtype,
        rounding_mode, relu, positive_zero, scale,
    )


@impl(convert.convert_f32x2_to_s2f6x2, fixed_args=["f32"])
@impl(convert.convert_bf16x2_to_s2f6x2, fixed_args=["bf16"])
def narrow_s2f6_impl(src, a, rounding_mode, relu):
    return emit_pair_to_s2f6(src, a, rounding_mode, relu)


@impl(convert.convert_s2f6x2_to_bf16x2)
def wide_s2f6_impl(a, saturation_mode, relu):
    saturation_modifier = require_finite_saturation_modifier(saturation_mode)
    relu_modifier = ".relu" if require_constant_bool(relu) else ""
    return emit_8bit_pair_to_f16_or_bf16("s2f6", "bf16", a, saturation_modifier, relu_modifier)


def emit_pair_to_ue5m3(src, scaled, a, rounding_mode, saturation_mode, scale=None):
    allowed = (
        (RoundingMode.RN, RoundingMode.RZ)
        if scaled
        else (RoundingMode.RN, RoundingMode.RZ, RoundingMode.RP)
    )
    rounding = require_rounding_mode_suffix(rounding_mode, allowed)
    operands = prepare_pair_conversion_operands(a, src)
    suffix = ""
    if scaled:
        operands.append(prepare_scalar_scale_operand(scale))
        suffix = ".scaled::n1::ue8m0"
    source = "f32" if src == "f32" else src + "x2"
    saturation_modifier = require_finite_saturation_modifier(saturation_mode)
    opcode = f"cvt.{rounding}{saturation_modifier}{suffix}.ue5m3x2.{source}"
    (result,) = inline_ptx(conversion_ptx(opcode, len(operands)), dt.uint16, *operands)
    return reinterpret_packed_conversion_result(result, dt.float8_ue5m3, 2)


@impl(convert.convert_ue5m3x2_to_f16x2)
def convert_ue5m3x2_to_f16x2_impl(a):
    return emit_8bit_pair_to_f16_or_bf16("ue5m3", "f16", a, "", "")


@impl(convert.convert_ue5m3x2_to_bf16x2)
def convert_ue5m3x2_to_bf16x2_impl(a, saturation_mode):
    return emit_8bit_pair_to_f16_or_bf16(
        "ue5m3", "bf16", a, require_finite_saturation_modifier(saturation_mode), ""
    )


@impl(convert.convert_ue5m3x2_to_bf16x2_scaled)
def convert_ue5m3x2_to_bf16x2_scaled_impl(a, scale, saturation_mode):
    return emit_8bit_pair_to_f16_or_bf16(
        "ue5m3", "bf16", a, require_finite_saturation_modifier(saturation_mode), "", scale
    )


@impl(convert.convert_f32x2_to_ue5m3x2)
def convert_f32x2_to_ue5m3x2_impl(a, rounding_mode, saturation_mode):
    return emit_pair_to_ue5m3(
        "f32", False, a=a, rounding_mode=rounding_mode, saturation_mode=saturation_mode
    )


@impl(convert.convert_f32x2_to_ue5m3x2_scaled)
def convert_f32x2_to_ue5m3x2_scaled_impl(a, scale, rounding_mode, saturation_mode):
    return emit_pair_to_ue5m3(
        "f32", True, a=a, scale=scale, rounding_mode=rounding_mode, saturation_mode=saturation_mode
    )


@impl(convert.convert_f16x2_to_ue5m3x2)
def convert_f16x2_to_ue5m3x2_impl(a, rounding_mode, saturation_mode):
    return emit_pair_to_ue5m3(
        "f16", False, a=a, rounding_mode=rounding_mode, saturation_mode=saturation_mode
    )


@impl(convert.convert_f16x2_to_ue5m3x2_scaled)
def convert_f16x2_to_ue5m3x2_scaled_impl(a, scale, rounding_mode, saturation_mode):
    return emit_pair_to_ue5m3(
        "f16", True, a=a, scale=scale, rounding_mode=rounding_mode, saturation_mode=saturation_mode
    )


@impl(convert.convert_bf16x2_to_ue5m3x2)
def convert_bf16x2_to_ue5m3x2_impl(a, rounding_mode, saturation_mode):
    return emit_pair_to_ue5m3(
        "bf16", False, a=a, rounding_mode=rounding_mode, saturation_mode=saturation_mode
    )


@impl(convert.convert_bf16x2_to_ue5m3x2_scaled)
def convert_bf16x2_to_ue5m3x2_scaled_impl(a, scale, rounding_mode, saturation_mode):
    return emit_pair_to_ue5m3(
        "bf16", True, a=a, scale=scale, rounding_mode=rounding_mode, saturation_mode=saturation_mode
    )


@impl(convert.convert_f8x2_to_bf16x2)
def convert_f8x2_to_bf16x2_impl(a, saturation_mode, relu):
    return emit_packed_pair_to_bf16(8, False, a=a, saturation_mode=saturation_mode, relu=relu)


@impl(convert.convert_f8x2_to_bf16x2_scaled)
def convert_f8x2_to_bf16x2_scaled_impl(a, scale, saturation_mode, relu):
    return emit_packed_pair_to_bf16(
        8, True, a=a, scale=scale, saturation_mode=saturation_mode, relu=relu
    )


@impl(convert.convert_f4x2_to_bf16x2)
def convert_f4x2_to_bf16x2_impl(a, saturation_mode, relu):
    return emit_packed_pair_to_bf16(4, False, a=a, saturation_mode=saturation_mode, relu=relu)


@impl(convert.convert_f4x2_to_bf16x2_scaled)
def convert_f4x2_to_bf16x2_scaled_impl(a, scale, saturation_mode, relu):
    return emit_packed_pair_to_bf16(
        4, True, a=a, scale=scale, saturation_mode=saturation_mode, relu=relu
    )
