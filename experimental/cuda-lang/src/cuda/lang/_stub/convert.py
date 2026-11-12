# SPDX-FileCopyrightText: Copyright (c) <2026> NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

from cuda.lang._execution import simt_stub
from cuda.lang._enums import RoundingMode, SaturationMode
from cuda.lang._stub.types import Vector


@simt_stub
def round(a, /, *, rounding_mode: RoundingMode = RoundingMode.RN):
    """Round a floating-point scalar to a whole value, preserving its dtype.

    Supports float16, bfloat16, float32, and float64. Rounding is RN (nearest,
    ties to even), RZ (toward zero), RM (toward negative infinity), or RP
    (toward positive infinity). The result remains a floating-point value.
    """


@simt_stub
def convert(
    a,
    /,
    dtype,
    *,
    rounding_mode: RoundingMode | None = None,
    flush_to_zero: bool = False,
    saturation_mode: SaturationMode = SaturationMode.NONE,
    relu: bool = False,
    positive_zero: bool = False,
):
    """Convert a typed scalar to the CUDA Lang dtype ``dtype``.

    The source type is inferred from ``a``. Inputs and results use their native
    types, including float16, bfloat16, int8/uint8, int16/uint16, and tfloat32.
    Use dtype constructor for literals when a particular source dtype is required.

    Matching source and destination dtypes are an error. Use ``round`` to round
    a float to a whole value while preserving its dtype.

    ``rounding_mode`` is required where PTX requires rounding. RN, RZ, RM, and RP
    select the rounding direction for float-to-integer, integer-to-float, and
    float-to-float conversions. TF32 defaults to ties-away rounding (RNA)
    and is only supported as a destination. Integer-to-integer conversions
    do not take rounding. ``flush_to_zero`` requires float32 as source or destination.
    ``saturation_mode`` selects NONE, SAT, or SATFINITE. SAT saturates to the
    destination integer range or [0, 1] for floats; SATFINITE clamps to finite range.
    SATFINITE and ``relu`` expose specialized FP32-to-half/TF32 forms.
    These forms cannot use ``flush_to_zero``; ``relu`` cannot use SAT.
    Instruction availability is checked by the PTX assembler.

    See the `PTX documentation
    <https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#data-movement-and-conversion-instructions-cvt>`__
    .
    """


@simt_stub
def convert_f32x2_to_f16x2(
    a: Vector,
    /,
    *,
    rounding_mode: RoundingMode = RoundingMode.RN,
    saturation_mode: SaturationMode = SaturationMode.NONE,
    relu: bool = False,
    positive_zero: bool = False,
) -> Vector:
    """Convert a length-two float32 vector to a length-two float16 vector.

    Element order is preserved. Rounding is RN or RZ; saturation is NONE
    or SATFINITE. ``relu`` clamps negative values to zero.
    """


@simt_stub
def convert_f32x2_to_bf16x2(
    a: Vector,
    /,
    *,
    rounding_mode: RoundingMode = RoundingMode.RN,
    saturation_mode: SaturationMode = SaturationMode.NONE,
    relu: bool = False,
    positive_zero: bool = False,
) -> Vector:
    """Convert a length-two float32 vector to a length-two bfloat16 vector.

    Element order is preserved. Rounding is RN or RZ; saturation is NONE
    or SATFINITE. ``relu`` clamps negative values to zero.
    """


@simt_stub
def convert_f32x2_to_f8x2(
    a: Vector,
    /,
    dtype,
    *,
    rounding_mode: RoundingMode = RoundingMode.RN,
    relu: bool = False,
    positive_zero: bool = False,
) -> Vector:
    """Convert a length-two f32 vector to a length-two FP8 vector.

    ``dtype`` selects a CUDA Lang FP8 dtype. Element order is preserved.
    Rounding is RN or RZ with finite saturation. RZ and positive_zero require PTX 9.4 and SM107a/f.
    FP4 and half-input conversions require Blackwell; f32 to FP8 requires sm_89+.
    """


@simt_stub
def convert_f32x2_to_f4x2(
    a: Vector,
    /,
    dtype,
    *,
    rounding_mode: RoundingMode = RoundingMode.RN,
    relu: bool = False,
    positive_zero: bool = False,
):
    """Convert a length-two f32 vector to one packed FP4 byte.

    ``dtype`` must be ``float4_e2m1fn_x2``. The low nibble holds element zero.
    Rounding is RN or RZ with finite saturation. RZ and positive_zero require PTX 9.4 and SM107a/f.
    FP4 and half-input conversions require Blackwell; f32 to FP8 requires sm_89+.
    """


@simt_stub
def convert_f16x2_to_f8x2(
    a: Vector,
    /,
    dtype,
    *,
    rounding_mode: RoundingMode = RoundingMode.RN,
    relu: bool = False,
    positive_zero: bool = False,
) -> Vector:
    """Convert a length-two f16 vector to a length-two FP8 vector.

    ``dtype`` selects a CUDA Lang FP8 dtype. Element order is preserved.
    Rounding is RN or RZ with finite saturation. RZ and positive_zero require PTX 9.4 and SM107a/f.
    FP4 and half-input conversions require Blackwell; f32 to FP8 requires sm_89+.
    """


@simt_stub
def convert_f16x2_to_f4x2(
    a: Vector,
    /,
    dtype,
    *,
    rounding_mode: RoundingMode = RoundingMode.RN,
    relu: bool = False,
    positive_zero: bool = False,
):
    """Convert a length-two f16 vector to one packed FP4 byte.

    ``dtype`` must be ``float4_e2m1fn_x2``. The low nibble holds element zero.
    Rounding is RN or RZ with finite saturation. RZ and positive_zero require PTX 9.4 and SM107a/f.
    FP4 and half-input conversions require Blackwell; f32 to FP8 requires sm_89+.
    """


@simt_stub
def convert_bf16x2_to_f8x2(
    a: Vector,
    /,
    dtype,
    *,
    rounding_mode: RoundingMode = RoundingMode.RN,
    relu: bool = False,
    positive_zero: bool = False,
) -> Vector:
    """Convert a length-two bf16 vector to a length-two FP8 vector.

    ``dtype`` selects a CUDA Lang FP8 dtype. Element order is preserved.
    Rounding is RN or RZ with finite saturation. RZ and positive_zero require PTX 9.4 and SM107a/f.
    FP4 and half-input conversions require Blackwell; f32 to FP8 requires sm_89+.
    """


@simt_stub
def convert_bf16x2_to_f4x2(
    a: Vector,
    /,
    dtype,
    *,
    rounding_mode: RoundingMode = RoundingMode.RN,
    relu: bool = False,
    positive_zero: bool = False,
):
    """Convert a length-two bf16 vector to one packed FP4 byte.

    ``dtype`` must be ``float4_e2m1fn_x2``. The low nibble holds element zero.
    Rounding is RN or RZ with finite saturation. RZ and positive_zero require PTX 9.4 and SM107a/f.
    FP4 and half-input conversions require Blackwell; f32 to FP8 requires sm_89+.
    """


@simt_stub
def convert_f8x2_to_f16x2(a: Vector, /, *, relu: bool = False) -> Vector:
    """Widen a length-two FP8 vector to a length-two float16 vector.

    The source format is inferred from ``a.dtype``. Element order is preserved.
    """


@simt_stub
def convert_f4x2_to_f16x2(a, /, *, relu: bool = False) -> Vector:
    """Widen one packed FP4 byte to a length-two float16 vector.

    The source format is inferred from ``a.dtype``. Element order is preserved.
    """


@simt_stub
def convert_f32x4_to_f8x4_stochastic(
    a: Vector, /, dtype, *, random_bits, relu: bool = False
) -> Vector:
    """Stochastically round a length-four float32 vector to an FP8 vector.

    ``dtype`` selects the result dtype. ``random_bits`` supplies the PTX uint32
    random-bit operand. Finite saturation is enabled. Element order is preserved.
    Requires a stochastic-conversion target
    (SM100a, SM103a, or SM107a).
    """


@simt_stub
def convert_f32x4_to_f4x4_stochastic(
    a: Vector, /, dtype, *, random_bits, relu: bool = False
) -> Vector:
    """Stochastically round four float32 values to two packed FP4 bytes.

    ``dtype`` selects the result dtype. ``random_bits`` supplies the PTX uint32
    random-bit operand. Finite saturation is enabled. Element order is preserved.
    Requires a stochastic-conversion target
    (SM100a, SM103a, or SM107a).
    """


@simt_stub
def convert_f32x2_to_f16x2_stochastic(
    a: Vector,
    /,
    *,
    random_bits,
    saturation_mode: SaturationMode = SaturationMode.NONE,
    relu: bool = False,
) -> Vector:
    """Stochastically convert FP32 pairs to f16 pairs using uint32 random bits.

    Lane order is preserved. Target and PTX
    version restrictions are enforced by the assembler.
    """


@simt_stub
def convert_f32x2_to_bf16x2_stochastic(
    a: Vector,
    /,
    *,
    random_bits,
    saturation_mode: SaturationMode = SaturationMode.NONE,
    relu: bool = False,
) -> Vector:
    """Stochastically convert FP32 pairs to bf16 pairs using uint32 random bits.

    Lane order is preserved. Target and PTX
    version restrictions are enforced by the assembler.
    """


@simt_stub
def convert_f32x2_to_ue8m0x2(
    a: Vector,
    /,
    *,
    rounding_mode: RoundingMode = RoundingMode.RZ,
    saturation_mode: SaturationMode = SaturationMode.NONE,
) -> Vector:
    """Convert f32 pairs to typed ue8m0 pairs.

    Lane order is preserved. Target and PTX
    version restrictions are enforced by the assembler.
    """


@simt_stub
def convert_bf16x2_to_ue8m0x2(
    a: Vector,
    /,
    *,
    rounding_mode: RoundingMode = RoundingMode.RZ,
    saturation_mode: SaturationMode = SaturationMode.NONE,
) -> Vector:
    """Convert bf16 pairs to typed ue8m0 pairs.

    Lane order is preserved. Target and PTX
    version restrictions are enforced by the assembler.
    """


@simt_stub
def convert_ue8m0x2_to_bf16x2(a: Vector, /) -> Vector:
    """Widen typed ue8m0 pairs to bf16 with fixed RN rounding.

    Lane order is preserved. Target and PTX
    version restrictions are enforced by the assembler.
    """


@simt_stub
def convert_f32x2_to_s2f6x2_scaled(
    a: Vector, *, scale, rounding_mode: RoundingMode = RoundingMode.RN, relu: bool = False
) -> Vector:
    """Convert f32 pairs to typed s2f6 pairs.
    Scale is two lane-wise UE8M0 values.

    Lane order is preserved. Target and PTX
    version restrictions are enforced by the assembler.
    """


@simt_stub
def convert_bf16x2_to_s2f6x2_scaled(
    a: Vector, *, scale, rounding_mode: RoundingMode = RoundingMode.RN, relu: bool = False
) -> Vector:
    """Convert bf16 pairs to typed s2f6 pairs.
    Scale is two lane-wise UE8M0 values.

    Lane order is preserved. Target and PTX
    version restrictions are enforced by the assembler.
    """


@simt_stub
def convert_s2f6x2_to_bf16x2_scaled(
    a: Vector, *, scale, saturation_mode: SaturationMode = SaturationMode.NONE, relu: bool = False
) -> Vector:
    """Widen typed s2f6 pairs to bf16 with fixed RN rounding.
    Scale is a length-two float8_e8m0fnu vector, multiplied after conversion.

    Lane order is preserved. Target and PTX
    version restrictions are enforced by the assembler.
    """


__all__ = (
    "convert",
    "convert_f32x2_to_f16x2_stochastic",
    "convert_f32x2_to_bf16x2_stochastic",
    "convert_f32x2_to_ue8m0x2",
    "convert_bf16x2_to_ue8m0x2",
    "convert_ue8m0x2_to_bf16x2",
    "convert_f32x2_to_s2f6x2_scaled",
    "convert_bf16x2_to_s2f6x2_scaled",
    "convert_s2f6x2_to_bf16x2_scaled",
    "round",
    "convert_f32x2_to_f16x2",
    "convert_f32x2_to_bf16x2",
    "convert_f32x2_to_f8x2",
    "convert_f32x2_to_f4x2",
    "convert_f16x2_to_f8x2",
    "convert_f16x2_to_f4x2",
    "convert_bf16x2_to_f8x2",
    "convert_bf16x2_to_f4x2",
    "convert_f8x2_to_f16x2",
    "convert_f4x2_to_f16x2",
    "convert_f32x4_to_f8x4_stochastic",
    "convert_f32x4_to_f4x4_stochastic",
)


@simt_stub
def convert_f8x2_to_bf16x2(
    a: Vector, /, *, saturation_mode: SaturationMode = SaturationMode.NONE, relu: bool = False
) -> Vector:
    """Convert two low-precision lanes to BF16, preserving lane order.

    Saturation is NONE or SATFINITE; rounding is RN. Requires PTX 9.2.
    """


@simt_stub
def convert_f8x2_to_bf16x2_scaled(
    a: Vector,
    /,
    *,
    scale,
    saturation_mode: SaturationMode = SaturationMode.NONE,
    relu: bool = False,
) -> Vector:
    """Convert two low-precision lanes to BF16, preserving lane order.

    Each UE8M0 scale lane multiplies the corresponding input.
    Saturation is NONE or SATFINITE; rounding is RN. Requires PTX 9.2.
    """


@simt_stub
def convert_f4x2_to_bf16x2(
    a, /, *, saturation_mode: SaturationMode = SaturationMode.NONE, relu: bool = False
) -> Vector:
    """Convert one packed FP4 byte to two BF16 lanes, preserving lane order.

    Saturation is NONE or SATFINITE; rounding is RN. Requires PTX 9.2.
    """


@simt_stub
def convert_f4x2_to_bf16x2_scaled(
    a,
    /,
    *,
    scale,
    saturation_mode: SaturationMode = SaturationMode.NONE,
    relu: bool = False,
) -> Vector:
    """Convert one packed FP4 byte to two BF16 lanes, preserving lane order.

    Each UE8M0 scale lane multiplies the corresponding input.
    Saturation is NONE or SATFINITE; rounding is RN. Requires PTX 9.2.
    """


@simt_stub
def convert_f32x2_to_f8x2_scaled(
    a: Vector, /, dtype, *, scale, rounding_mode=RoundingMode.RN, relu=False, positive_zero=False
) -> Vector:
    """Convert two lanes after dividing by a scalar UE8M0 scale.

    Rounding is RN or RZ with finite saturation. Requires PTX 9.4 and SM107a/f.
    positive_zero forces zero results to positive zero."""


@simt_stub
def convert_f32x2_to_f4x2_scaled(
    a: Vector, /, dtype, *, scale, rounding_mode=RoundingMode.RN, relu=False, positive_zero=False
):
    """Convert two lanes to one packed FP4 byte after division by a UE8M0 scale.

    Rounding is RN or RZ with finite saturation. Requires PTX 9.4 and SM107a/f.
    positive_zero forces zero results to positive zero."""


@simt_stub
def convert_f16x2_to_f8x2_scaled(
    a: Vector, /, dtype, *, scale, rounding_mode=RoundingMode.RN, relu=False, positive_zero=False
) -> Vector:
    """Convert two lanes after dividing by a scalar UE8M0 scale.

    Rounding is RN or RZ with finite saturation. Requires PTX 9.4 and SM107a/f.
    positive_zero forces zero results to positive zero."""


@simt_stub
def convert_f16x2_to_f4x2_scaled(
    a: Vector, /, dtype, *, scale, rounding_mode=RoundingMode.RN, relu=False, positive_zero=False
):
    """Convert two lanes to one packed FP4 byte after division by a UE8M0 scale.

    Rounding is RN or RZ with finite saturation. Requires PTX 9.4 and SM107a/f.
    positive_zero forces zero results to positive zero."""


@simt_stub
def convert_bf16x2_to_f8x2_scaled(
    a: Vector, /, dtype, *, scale, rounding_mode=RoundingMode.RN, relu=False, positive_zero=False
) -> Vector:
    """Convert two lanes after dividing by a scalar UE8M0 scale.

    Rounding is RN or RZ with finite saturation. Requires PTX 9.4 and SM107a/f.
    positive_zero forces zero results to positive zero."""


@simt_stub
def convert_bf16x2_to_f4x2_scaled(
    a: Vector, /, dtype, *, scale, rounding_mode=RoundingMode.RN, relu=False, positive_zero=False
):
    """Convert two lanes to one packed FP4 byte after division by a UE8M0 scale.

    Rounding is RN or RZ with finite saturation. Requires PTX 9.4 and SM107a/f.
    positive_zero forces zero results to positive zero."""


@simt_stub
def convert_f32x2_to_s2f6x2(a: Vector, /, *, rounding_mode=RoundingMode.RN, relu=False) -> Vector:
    """Convert two lanes to S2F6 with RN or RZ and finite saturation.

    Requires PTX 9.1 and a target supporting S2F6."""


@simt_stub
def convert_bf16x2_to_s2f6x2(a: Vector, /, *, rounding_mode=RoundingMode.RN, relu=False) -> Vector:
    """Convert two lanes to S2F6 with RN or RZ and finite saturation.

    Requires PTX 9.1 and a target supporting S2F6."""


@simt_stub
def convert_s2f6x2_to_bf16x2(
    a: Vector, /, *, saturation_mode: SaturationMode = SaturationMode.NONE, relu: bool = False
) -> Vector:
    """Convert two S2F6 lanes to BF16 with RN rounding.

    Saturation is NONE or SATFINITE."""


@simt_stub
def convert_f32x2_to_ue5m3x2(
    a: Vector, /, *, rounding_mode=RoundingMode.RN, saturation_mode=SaturationMode.NONE
) -> Vector:
    """Convert two lanes to unsigned UE5M3.

    Rounding is RN, RZ, or RP.
    Saturation is NONE or SATFINITE. Requires PTX 9.4 and SM107a/f."""


@simt_stub
def convert_f32x2_to_ue5m3x2_scaled(
    a: Vector, /, *, scale, rounding_mode=RoundingMode.RN, saturation_mode=SaturationMode.NONE
) -> Vector:
    """Convert two lanes to unsigned UE5M3.

    Divide by one scalar UE8M0 scale. Rounding is RN or RZ.
    Saturation is NONE or SATFINITE. Requires PTX 9.4 and SM107a/f."""


@simt_stub
def convert_f16x2_to_ue5m3x2(
    a: Vector, /, *, rounding_mode=RoundingMode.RN, saturation_mode=SaturationMode.NONE
) -> Vector:
    """Convert two lanes to unsigned UE5M3.

    Rounding is RN, RZ, or RP.
    Saturation is NONE or SATFINITE. Requires PTX 9.4 and SM107a/f."""


@simt_stub
def convert_f16x2_to_ue5m3x2_scaled(
    a: Vector, /, *, scale, rounding_mode=RoundingMode.RN, saturation_mode=SaturationMode.NONE
) -> Vector:
    """Convert two lanes to unsigned UE5M3.

    Divide by one scalar UE8M0 scale. Rounding is RN or RZ.
    Saturation is NONE or SATFINITE. Requires PTX 9.4 and SM107a/f."""


@simt_stub
def convert_bf16x2_to_ue5m3x2(
    a: Vector, /, *, rounding_mode=RoundingMode.RN, saturation_mode=SaturationMode.NONE
) -> Vector:
    """Convert two lanes to unsigned UE5M3.

    Rounding is RN, RZ, or RP.
    Saturation is NONE or SATFINITE. Requires PTX 9.4 and SM107a/f."""


@simt_stub
def convert_bf16x2_to_ue5m3x2_scaled(
    a: Vector, /, *, scale, rounding_mode=RoundingMode.RN, saturation_mode=SaturationMode.NONE
) -> Vector:
    """Convert two lanes to unsigned UE5M3.

    Divide by one scalar UE8M0 scale. Rounding is RN or RZ.
    Saturation is NONE or SATFINITE. Requires PTX 9.4 and SM107a/f."""


@simt_stub
def convert_ue5m3x2_to_f16x2(a: Vector, /) -> Vector:
    """Convert two UE5M3 lanes with RN rounding.

    Requires PTX 9.4 and SM107a/f."""


@simt_stub
def convert_ue5m3x2_to_bf16x2(a: Vector, /, *, saturation_mode=SaturationMode.NONE) -> Vector:
    """Convert two UE5M3 lanes with RN rounding.

    Requires PTX 9.4 and SM107a/f."""


@simt_stub
def convert_ue5m3x2_to_bf16x2_scaled(
    a: Vector, /, *, scale, saturation_mode=SaturationMode.NONE
) -> Vector:
    """Convert two UE5M3 lanes with RN rounding.

    Each UE8M0 scale lane multiplies the corresponding input. Requires PTX 9.4 and SM107a/f."""


__all__ += (
    "convert_f8x2_to_bf16x2",
    "convert_f8x2_to_bf16x2_scaled",
    "convert_f4x2_to_bf16x2",
    "convert_f4x2_to_bf16x2_scaled",
    "convert_f32x2_to_f8x2_scaled",
    "convert_f32x2_to_f4x2_scaled",
    "convert_f16x2_to_f8x2_scaled",
    "convert_f16x2_to_f4x2_scaled",
    "convert_bf16x2_to_f8x2_scaled",
    "convert_bf16x2_to_f4x2_scaled",
    "convert_f32x2_to_s2f6x2",
    "convert_bf16x2_to_s2f6x2",
    "convert_s2f6x2_to_bf16x2",
    "convert_f32x2_to_ue5m3x2",
    "convert_f32x2_to_ue5m3x2_scaled",
    "convert_f16x2_to_ue5m3x2",
    "convert_f16x2_to_ue5m3x2_scaled",
    "convert_bf16x2_to_ue5m3x2",
    "convert_bf16x2_to_ue5m3x2_scaled",
    "convert_ue5m3x2_to_f16x2",
    "convert_ue5m3x2_to_bf16x2",
    "convert_ue5m3x2_to_bf16x2_scaled",
)
