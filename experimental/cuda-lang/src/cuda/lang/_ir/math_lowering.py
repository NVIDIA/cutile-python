# SPDX-FileCopyrightText: Copyright (c) <2026> NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

from dataclasses import dataclass

from cuda.lang import _datatype as datatype
from cuda.lang._exception import TypeCheckingError
from cuda.lang._enums import RoundingMode, SaturationMode
from cuda.tile._numeric_semantics import RoundingMode as TileRoundingMode
from cuda.lang._ir.ir import Var, add_operation
from cuda.lang._ir.op_defs import (
    FmaOperation, MathUnaryOperation, call_intrinsic,
)
from cuda.lang._ir.op_impl.core_api_impl import bitcast
from cuda.lang._ir.op_impl.vector_impl import vector_elementwise_apply
from cuda.lang._ir.type import ScalarTy, VectorTy
from cuda.lang._stub import nvvm
from cuda.lang._target import TargetInfo
from cuda.tile._ir.arithmetic_ops import (
    RawBinaryArithmeticOperation,
    astype, binary_arithmetic_tensorlike_raw, binary_bitwise_tensorlike_raw,
    compare_tensorlike, promote_and_broadcast_to, unary_raw, where,
)
from cuda.tile._ir.core_ops import strictly_typed_const


_COEFFICIENTS = {
    "log2_e": float.fromhex("0x1.715476p0"),
    # CUDA's BF16 hexp uses the next larger FP32 value for its scaling coefficient.
    "log2_e_bf16": float.fromhex("0x1.715478p0"),
    "ln2": float.fromhex("0x1.62e430p-1"),
    "exp2_f16_bias": 2.0 ** -24,
    "trig_inv_pio2": 0.636619772,
    "trig_quadrant_bias": 12582912.0,
    "trig_neg_pio2_hi": -1.5707962512969971,
    "trig_neg_pio2_lo": -7.5497894158615964e-8,
}

_TRIG_POLYNOMIALS = {
    "sin": (-1.95152959e-4, 8.33216087e-3, -1.66666546e-1, 0.0),
    "cos": (2.44331571e-5, -1.38873163e-3, 4.16666457e-2, -5.0e-1),
}


def _require_math_arch(name: str, dtype, minimum: int):
    target = TargetInfo.get_current()
    actual = target.major * 10 + target.minor
    if actual < minimum:
        raise TypeCheckingError(
            f"{name} with {dtype} operands requires SM{minimum} or newer; got SM{actual}."
        )


_F32_TO_F16_DIRECTED_INTRINSICS = {
    RoundingMode.RZ: nvvm.f2h_rz,
    RoundingMode.RM: nvvm.f2h_rm,
    RoundingMode.RP: nvvm.f2h_rp,
}

_F32_TO_BF16_DIRECTED_INTRINSICS = {
    RoundingMode.RZ: nvvm.f2bf16_rz,
    RoundingMode.RM: nvvm.f2bf16_rm,
    RoundingMode.RP: nvvm.f2bf16_rp,
}

_SQRT_FTZ_INTRINSICS = {
    RoundingMode.RN: nvvm.sqrt_rn_ftz_f,
    RoundingMode.RZ: nvvm.sqrt_rz_ftz_f,
    RoundingMode.RM: nvvm.sqrt_rm_ftz_f,
    RoundingMode.RP: nvvm.sqrt_rp_ftz_f,
}

_RCP_FTZ_INTRINSICS = {
    RoundingMode.RN: nvvm.rcp_rn_ftz_f,
    RoundingMode.RZ: nvvm.rcp_rz_ftz_f,
    RoundingMode.RM: nvvm.rcp_rm_ftz_f,
    RoundingMode.RP: nvvm.rcp_rp_ftz_f,
}

_DIV_FTZ_INTRINSICS = {
    RoundingMode.RN: nvvm.div_rn_ftz_f,
    RoundingMode.RZ: nvvm.div_rz_ftz_f,
    RoundingMode.RM: nvvm.div_rm_ftz_f,
    RoundingMode.RP: nvvm.div_rp_ftz_f,
}


def _narrow_half(value: Var, dtype, rounding_mode):
    if rounding_mode in (None, RoundingMode.RN):
        return astype(value, dtype)
    if dtype == datatype.float16:
        intrinsic = _F32_TO_F16_DIRECTED_INTRINSICS[rounding_mode]
        return bitcast(call_intrinsic(intrinsic, value), dtype)
    return call_intrinsic(_F32_TO_BF16_DIRECTED_INTRINSICS[rounding_mode], value)


_ARITHMETIC_ROUNDING_FLAGS = {
    RoundingMode.RN: 1, RoundingMode.RM: 2, RoundingMode.RP: 3, RoundingMode.RZ: 4,
}


_ADD_F32_SAT_INTRINSICS = {
    (RoundingMode.RN, False): nvvm.add_rn_sat_f,
    (RoundingMode.RN, True): nvvm.add_rn_ftz_sat_f,
    (RoundingMode.RZ, False): nvvm.add_rz_sat_f,
    (RoundingMode.RZ, True): nvvm.add_rz_ftz_sat_f,
    (RoundingMode.RM, False): nvvm.add_rm_sat_f,
    (RoundingMode.RM, True): nvvm.add_rm_ftz_sat_f,
    (RoundingMode.RP, False): nvvm.add_rp_sat_f,
    (RoundingMode.RP, True): nvvm.add_rp_ftz_sat_f,
}

_FMA_F32_SAT_INTRINSICS = {
    (RoundingMode.RN, False): nvvm.fma_rn_sat_f,
    (RoundingMode.RN, True): nvvm.fma_rn_ftz_sat_f,
    (RoundingMode.RZ, False): nvvm.fma_rz_sat_f,
    (RoundingMode.RZ, True): nvvm.fma_rz_ftz_sat_f,
    (RoundingMode.RM, False): nvvm.fma_rm_sat_f,
    (RoundingMode.RM, True): nvvm.fma_rm_ftz_sat_f,
    (RoundingMode.RP, False): nvvm.fma_rp_sat_f,
    (RoundingMode.RP, True): nvvm.fma_rp_ftz_sat_f,
}

_ADD_INTRINSICS = {
    (datatype.float32, RoundingMode.RN, False): nvvm.add_rn_f,
    (datatype.float32, RoundingMode.RN, True): nvvm.add_rn_ftz_f,
    (datatype.float64, RoundingMode.RN, False): nvvm.add_rn_d,
    (datatype.float32, RoundingMode.RZ, False): nvvm.add_rz_f,
    (datatype.float32, RoundingMode.RZ, True): nvvm.add_rz_ftz_f,
    (datatype.float64, RoundingMode.RZ, False): nvvm.add_rz_d,
    (datatype.float32, RoundingMode.RM, False): nvvm.add_rm_f,
    (datatype.float32, RoundingMode.RM, True): nvvm.add_rm_ftz_f,
    (datatype.float64, RoundingMode.RM, False): nvvm.add_rm_d,
    (datatype.float32, RoundingMode.RP, False): nvvm.add_rp_f,
    (datatype.float32, RoundingMode.RP, True): nvvm.add_rp_ftz_f,
    (datatype.float64, RoundingMode.RP, False): nvvm.add_rp_d,
}

_PACKED_BINARY_INTRINSICS = {
    ("add", False): nvvm.add_packed_f32x2,
    ("add", True): nvvm.add_ftz_packed_f32x2,
    ("sub", False): nvvm.sub_packed_f32x2,
    ("sub", True): nvvm.sub_ftz_packed_f32x2,
    ("mul", False): nvvm.mul_packed_f32x2,
    ("mul", True): nvvm.mul_ftz_packed_f32x2,
}


_MUL_INTRINSICS = {
    (datatype.float32, RoundingMode.RN, False): nvvm.mul_rn_f,
    (datatype.float32, RoundingMode.RN, True): nvvm.mul_rn_ftz_f,
    (datatype.float64, RoundingMode.RN, False): nvvm.mul_rn_d,
    (datatype.float32, RoundingMode.RZ, False): nvvm.mul_rz_f,
    (datatype.float32, RoundingMode.RZ, True): nvvm.mul_rz_ftz_f,
    (datatype.float64, RoundingMode.RZ, False): nvvm.mul_rz_d,
    (datatype.float32, RoundingMode.RM, False): nvvm.mul_rm_f,
    (datatype.float32, RoundingMode.RM, True): nvvm.mul_rm_ftz_f,
    (datatype.float64, RoundingMode.RM, False): nvvm.mul_rm_d,
    (datatype.float32, RoundingMode.RP, False): nvvm.mul_rp_f,
    (datatype.float32, RoundingMode.RP, True): nvvm.mul_rp_ftz_f,
    (datatype.float64, RoundingMode.RP, False): nvvm.mul_rp_d,
}

_FMA_PLAIN_INTRINSICS = {
    (datatype.float32, RoundingMode.RN, False): nvvm.fma_rn_f,
    (datatype.float32, RoundingMode.RN, True): nvvm.fma_rn_ftz_f,
    (datatype.float64, RoundingMode.RN, False): nvvm.fma_rn_d,
    (datatype.float32, RoundingMode.RZ, False): nvvm.fma_rz_f,
    (datatype.float32, RoundingMode.RZ, True): nvvm.fma_rz_ftz_f,
    (datatype.float64, RoundingMode.RZ, False): nvvm.fma_rz_d,
    (datatype.float32, RoundingMode.RM, False): nvvm.fma_rm_f,
    (datatype.float32, RoundingMode.RM, True): nvvm.fma_rm_ftz_f,
    (datatype.float64, RoundingMode.RM, False): nvvm.fma_rm_d,
    (datatype.float32, RoundingMode.RP, False): nvvm.fma_rp_f,
    (datatype.float32, RoundingMode.RP, True): nvvm.fma_rp_ftz_f,
    (datatype.float64, RoundingMode.RP, False): nvvm.fma_rp_d,
}

_HALF_FMA_PLAIN_INTRINSICS = {
    (datatype.float16, False, 1): nvvm.fma_rn_f16,
    (datatype.float16, False, 2): nvvm.fma_rn_f16x2,
    (datatype.float16, True, 1): nvvm.fma_rn_ftz_f16,
    (datatype.float16, True, 2): nvvm.fma_rn_ftz_f16x2,
    (datatype.bfloat16, False, 1): nvvm.fma_rn_bf16,
    (datatype.bfloat16, False, 2): nvvm.fma_rn_bf16x2,
}

_HALF_SAT_INTRINSICS = {
    ("add", False, 1): nvvm.add_rn_sat_f16,
    ("add", False, 2): nvvm.add_rn_sat_v2f16,
    ("add", True, 1): nvvm.add_rn_ftz_sat_f16,
    ("add", True, 2): nvvm.add_rn_ftz_sat_v2f16,
    ("mul", False, 1): nvvm.mul_rn_sat_f16,
    ("mul", False, 2): nvvm.mul_rn_sat_v2f16,
    ("mul", True, 1): nvvm.mul_rn_ftz_sat_f16,
    ("mul", True, 2): nvvm.mul_rn_ftz_sat_v2f16,
    ("fma", False, 1): nvvm.fma_rn_sat_f16,
    ("fma", False, 2): nvvm.fma_rn_sat_f16x2,
    ("fma", True, 1): nvvm.fma_rn_ftz_sat_f16,
    ("fma", True, 2): nvvm.fma_rn_ftz_sat_f16x2,
}

_HALF_FMA_RELU_INTRINSICS = {
    (datatype.float16, False, 1): nvvm.fma_rn_relu_f16,
    (datatype.float16, False, 2): nvvm.fma_rn_relu_f16x2,
    (datatype.float16, True, 1): nvvm.fma_rn_ftz_relu_f16,
    (datatype.float16, True, 2): nvvm.fma_rn_ftz_relu_f16x2,
    (datatype.bfloat16, False, 1): nvvm.fma_rn_relu_bf16,
    (datatype.bfloat16, False, 2): nvvm.fma_rn_relu_bf16x2,
}

# CUDA FP16 post-narrowing corrections: exp/log match input bits, log2 matches
# result bits, and sin/cos match absolute input bits.
_F16_CORRECTIONS = {
    "exp": ((0x1F79, -2.0 ** -10), (0x25CF, -2.0 ** -10),
            (0xC13B, 2.0 ** -14), (0xC1EF, 2.0 ** -15)),
    "log": ((0x160D, -2.0 ** -8), (0x3BFE, -2.0 ** -20),
            (0x3C0B, -2.0 ** -17), (0x6051, 2.0 ** -8)),
    "log2": ((0xA2E2, -2.0 ** -17), (0xBF46, -2.0 ** -10)),
    "sin": ((0x32B3, 2.0 ** -13), (0x5CB0, -2.0 ** -11)),
    "cos": ((0x2B7C, 2.0 ** -11),),
}


@dataclass
class MathUnaryHalfEmulator:
    """Build half math recipes, defaulting to widen, compute in FP32, and narrow.

       Original implementation can be found in cuda_fp16.hpp  and cuda_bf16.hpp.
    """

    fn: str
    x: Var
    fast: bool = False
    ftz: bool = False
    rounding_mode: RoundingMode | None = None

    def rewrite(self):
        dtype = self.x.get_type().tensor_dtype()
        assert dtype in (datatype.float16, datatype.bfloat16)
        fast, ftz = self.fast, self.ftz
        match self.fn, dtype, self.fast:
            case "sqrt" | "reciprocal", _, False if self.rounding_mode == RoundingMode.RN:
                # CUDA's half RN recipe uses an approximate FP32 operation.
                fast, ftz = True, dtype == datatype.float16
            case "rsqrt", _, False:
                fast, ftz = True, dtype == datatype.float16
            case "sin" | "cos", datatype.float16, False:
                return self._rewrite_trig()
            case "tanh", _, True:
                return self._rewrite_tanh_fast()
            case "tanh", datatype.bfloat16, False:
                target = TargetInfo.get_current()
                fast = target.major * 10 + target.minor >= 75
            case "exp", _, False:
                return self._rewrite_exp()
            case "exp2", datatype.float16, False:
                return self._rewrite_exp2()
            case "log" | "log2", datatype.float16, False:
                return self._rewrite_log()
            case "exp2", _, True:
                return self._rewrite_exp2_fast()

        widened = astype(self.x, datatype.float32)
        result = add_operation(MathUnaryOperation, widened.get_type(), fn=self.fn, x=widened,
                               fast=fast, flush_to_zero=ftz,
                               rounding_mode=None if fast else self.rounding_mode)
        if self.rounding_mode not in (None, RoundingMode.RN):
            return vector_elementwise_apply(self._narrow_directed, result)
        return astype(result, dtype)

    def _narrow_directed(self, value: Var):
        return _narrow_half(value, self.x.get_type().tensor_dtype(), self.rounding_mode)

    def _rewrite_exp2_fast(self):
        dtype = self.x.get_type().tensor_dtype()
        minimum = 90 if dtype == datatype.bfloat16 else 75
        _require_math_arch("exp2_fast", dtype, minimum)
        intrinsic = nvvm.ex2_approx_ftz if self.ftz else nvvm.ex2_approx
        return vector_elementwise_apply(
            # width=(2, 1) enables packed f16x2, b16x2 intrinsics
            lambda value: call_intrinsic(intrinsic, value), self.x, supported_widths=(2, 1),
        )

    def _rewrite_tanh_fast(self):
        dtype = self.x.get_type().tensor_dtype()
        _require_math_arch("tanh_fast", dtype, 90 if dtype == datatype.bfloat16 else 75)
        return vector_elementwise_apply(
            lambda value: call_intrinsic(nvvm.tanh_approx, value), self.x,
            supported_widths=(2, 1),
        )

    def _rewrite_trig(self):
        # Follow cuda_fp16.hpp's hsin/hcos algorithm:
        # 1. Reduce x = k*(pi/2) + r, k=RN(x*2/pi), with r near [-pi/4, pi/4].
        # 2. Select a sine or cosine polynomial using k's low bit; cos(x) uses
        #    the next quadrant because cos(x) = sin(x + pi/2).
        # 3. Evaluate in r^2 with RN FMAs and restore the sign from k's next bit.
        # 4. Narrow to FP16 and apply CUDA's exceptional-input corrections.
        def scalar_trig(value):
            def f32(coefficient):
                return strictly_typed_const(coefficient, ScalarTy(datatype.float32))

            def u16(bits):
                return strictly_typed_const(bits, ScalarTy(datatype.uint16))

            def u32(bits):
                return strictly_typed_const(bits, ScalarTy(datatype.uint32))

            # Adding the bias rounds k to an integer and leaves k modulo 4 in
            # the low bits of rounded. This trick covers the finite FP16 range.
            widened = astype(value, datatype.float32)
            bias = f32(_COEFFICIENTS["trig_quadrant_bias"])
            rounded = call_intrinsic(nvvm.fma_rn_f, widened,
                                     f32(_COEFFICIENTS["trig_inv_pio2"]), bias)
            quadrant = bitcast(rounded, datatype.uint32)
            multiple = binary_arithmetic_tensorlike_raw("sub", rounded, bias)
            # Subtract a split pi/2 to retain precision under cancellation.
            reduced = call_intrinsic(nvvm.fma_rn_f, multiple,
                                     f32(_COEFFICIENTS["trig_neg_pio2_hi"]), widened)
            reduced = call_intrinsic(nvvm.fma_rn_f, multiple,
                                     f32(_COEFFICIENTS["trig_neg_pio2_lo"]), reduced)
            if self.fn == "cos":
                quadrant = binary_bitwise_tensorlike_raw("and_", quadrant, u32(3))
                quadrant = binary_arithmetic_tensorlike_raw("add", quadrant, u32(1))
            odd = binary_bitwise_tensorlike_raw("and_", quadrant, u32(1))
            use_cos = compare_tensorlike("ne", odd, u32(0))
            square = binary_arithmetic_tensorlike_raw("mul", reduced, reduced)
            coefficients = [where(use_cos, f32(c), f32(t)) for t, c in
                            zip(_TRIG_POLYNOMIALS["sin"], _TRIG_POLYNOMIALS["cos"])]
            result = coefficients[0]
            for coefficient in coefficients[1:]:
                result = call_intrinsic(nvvm.fma_rn_f, result, square, coefficient)
            factor = where(use_cos, square, reduced)
            base = where(use_cos, f32(1.0), reduced)
            result = call_intrinsic(nvvm.fma_rn_f, result, factor, base)
            sign = binary_bitwise_tensorlike_raw("and_", quadrant, u32(2))
            result = where(compare_tensorlike("ne", sign, u32(0)),
                           unary_raw("neg", result), result)
            result = astype(result, datatype.float16)
            absolute_input = bitcast(binary_bitwise_tensorlike_raw(
                "and_", bitcast(value, datatype.uint16), u16(0x7fff)), datatype.float16)
            if self.fn == "sin":
                # CUDA corrects sine's magnitude, then restores its original sign.
                bits = bitcast(result, datatype.uint16)
                sign = binary_bitwise_tensorlike_raw("and_", bits, u16(0x8000))
                magnitude = bitcast(binary_bitwise_tensorlike_raw(
                    "and_", bits, u16(0x7fff)), datatype.float16)
                magnitude = self._apply_corrections(
                    absolute_input, magnitude, _F16_CORRECTIONS["sin"],
                )
                return bitcast(binary_bitwise_tensorlike_raw(
                    "or_", bitcast(magnitude, datatype.uint16), sign), datatype.float16)
            return self._apply_corrections(absolute_input, result, _F16_CORRECTIONS["cos"])

        return vector_elementwise_apply(scalar_trig, self.x)

    def _rewrite_exp2(self):
        def scalar_exp2(value):
            value = astype(value, datatype.float32)
            result = call_intrinsic(nvvm.ex2_approx_ftz, value)
            # CUDA SIMT hexp2 biases the FP32 result before RN narrowing.
            bias = strictly_typed_const(_COEFFICIENTS["exp2_f16_bias"], ScalarTy(datatype.float32))
            result = call_intrinsic(nvvm.fma_rn_f, result, bias, result)
            return astype(result, datatype.float16)

        return vector_elementwise_apply(scalar_exp2, self.x)

    def _rewrite_exp(self):
        x = self.x
        dtype = x.get_type().tensor_dtype()

        def scalar_exp(value):
            widened = astype(value, datatype.float32)
            coefficient = _COEFFICIENTS[
                "log2_e_bf16" if dtype == datatype.bfloat16 else "log2_e"
            ]
            scaled = call_intrinsic(
                nvvm.fma_rn_f, widened,
                strictly_typed_const(coefficient, ScalarTy(datatype.float32)),
                strictly_typed_const(-0.0, ScalarTy(datatype.float32)),
            )
            intrinsic = nvvm.ex2_approx_ftz if dtype == datatype.float16 else nvvm.ex2_approx
            result = call_intrinsic(intrinsic, scaled)
            result = astype(result, dtype)
            if dtype == datatype.float16:
                result = self._apply_corrections(
                    value, result, _F16_CORRECTIONS["exp"],
                )

            return result

        return vector_elementwise_apply(scalar_exp, x)

    def _rewrite_log(self):
        def scalar_log(value):
            widened = astype(value, datatype.float32)
            result = call_intrinsic(nvvm.lg2_approx_ftz_f, widened)
            if self.fn == "log":
                coefficient = strictly_typed_const(
                    _COEFFICIENTS["ln2"], ScalarTy(datatype.float32),
                )
                result = binary_arithmetic_tensorlike_raw("mul", result, coefficient)
            result = astype(result, datatype.float16)
            if self.fn == "log2":
                return self._apply_corrections(
                    value, result, _F16_CORRECTIONS["log2"],
                    match_result=True,
                )
            return self._apply_corrections(
                value, result, _F16_CORRECTIONS["log"],
            )

        return vector_elementwise_apply(scalar_log, self.x)

    @staticmethod
    def _apply_corrections(value: Var, result: Var, cases, *, match_result=False):
        for bits, delta in cases:
            source = result if match_result else value
            matches = compare_tensorlike(
                "eq", bitcast(source, datatype.uint16),
                strictly_typed_const(bits, ScalarTy(datatype.uint16)),
            )
            correction = strictly_typed_const(delta, ScalarTy(datatype.float16))
            predicate = astype(matches, datatype.float16)
            result = call_intrinsic(nvvm.fma_rn_f16, predicate, correction, result)
        return result


@dataclass
class MathUnaryFtzLowering:
    """Build the NVVM recipe for a unary operation with explicit FTZ control."""

    fn: str
    x: Var
    fast: bool = False
    ftz: bool = True
    rounding_mode: RoundingMode | None = None

    def rewrite(self):
        match self.fn:
            case "sqrt":
                scalar = self._scalar_sqrt
            case "reciprocal":
                scalar = self._scalar_rcp
            case "rsqrt":
                scalar = self._scalar_rsqrt
            case "sin":
                scalar = self._scalar_sin
            case "cos":
                scalar = self._scalar_cos
            case "tanh":
                _require_math_arch("tanh_fast", self.x.get_type().tensor_dtype(), 75)
                scalar = self._scalar_tanh
            case "exp" if self.ftz:
                scalar = self._scalar_exp
            case "exp2" if self.ftz:
                scalar = self._scalar_exp2
            case "log" if self.ftz:
                scalar = self._scalar_log
            case "log2" if self.ftz:
                scalar = self._scalar_log2
            case _:
                return NotImplemented
        return vector_elementwise_apply(scalar, self.x)

    def _scalar_sqrt(self, value: Var):
        if self.fast:
            intrinsic = nvvm.sqrt_approx_ftz_f if self.ftz else nvvm.sqrt_approx_f
        else:
            intrinsic = _SQRT_FTZ_INTRINSICS[self.rounding_mode]
        return call_intrinsic(intrinsic, value)

    def _scalar_rcp(self, value: Var):
        if self.fast:
            if value.get_type().tensor_dtype() == datatype.float64:
                intrinsic = nvvm.rcp_approx_ftz_d
            else:
                intrinsic = nvvm.rcp_approx_ftz_f if self.ftz else nvvm.rcp_approx_f
        else:
            intrinsic = _RCP_FTZ_INTRINSICS[self.rounding_mode]
        return call_intrinsic(intrinsic, value)

    def _scalar_rsqrt(self, value: Var):
        if value.get_type().tensor_dtype() == datatype.float64:
            intrinsic = nvvm.rsqrt_approx_ftz_d if self.ftz else nvvm.rsqrt_approx_d
        else:
            intrinsic = nvvm.rsqrt_approx_ftz_f if self.ftz else nvvm.rsqrt_approx_f
        return call_intrinsic(intrinsic, value)

    def _scalar_sin(self, value: Var):
        intrinsic = nvvm.sin_approx_ftz_f if self.ftz else nvvm.sin_approx_f
        return call_intrinsic(intrinsic, value)

    def _scalar_cos(self, value: Var):
        intrinsic = nvvm.cos_approx_ftz_f if self.ftz else nvvm.cos_approx_f
        return call_intrinsic(intrinsic, value)

    def _scalar_tanh(self, value: Var):
        return call_intrinsic(nvvm.tanh_approx, value)

    def _scalar_exp(self, value: Var):
        coefficient = strictly_typed_const(_COEFFICIENTS["log2_e"], ScalarTy(datatype.float32))
        scaled = call_intrinsic(nvvm.mul_rn_ftz_f, value, coefficient)
        return call_intrinsic(nvvm.ex2_approx_ftz, scaled)

    def _scalar_exp2(self, value: Var):
        return call_intrinsic(nvvm.ex2_approx_ftz, value)

    def _scalar_log(self, value: Var):
        result = call_intrinsic(nvvm.lg2_approx_ftz_f, value)
        coefficient = strictly_typed_const(_COEFFICIENTS["ln2"], ScalarTy(datatype.float32))
        return call_intrinsic(nvvm.mul_rn_ftz_f, result, coefficient)

    def _scalar_log2(self, value: Var):
        return call_intrinsic(nvvm.lg2_approx_ftz_f, value)


def rewrite_sincos(operation: MathUnaryOperation):
    ty = operation.x.get_type()
    dtype = ty.tensor_dtype()
    if operation.fast or dtype in (datatype.float32, datatype.float64):
        from cuda.lang._passes.ir2llvm import libdevice_sincos
        return libdevice_sincos(operation.x, dtype, fast=operation.fast)
    # Preserve the standalone standard half recipes, including FP16 corrections.
    return tuple(add_operation(
        MathUnaryOperation, ty, fn=fn, x=operation.x,
    ) for fn in ("sin", "cos"))


def rewrite_pow(operation: RawBinaryArithmeticOperation):
    from cuda.lang._passes.ir2llvm import libdevice_math

    assert not operation.flush_to_zero
    dtype = operation.lhs.get_type().tensor_dtype()
    compute_dtype = datatype.float32 if dtype.bitwidth == 16 else dtype
    x, y = (astype(value, compute_dtype) for value in (operation.lhs, operation.rhs))
    result = libdevice_math(
        "pow", compute_dtype, x, y, fast=operation.rounding_mode == TileRoundingMode.APPROX,
    )
    return astype(result, dtype)


@dataclass
class MathDivLowering:
    """Lower shared division IR, including its internal FULL/APPROX modes."""

    x: Var
    y: Var
    rounding_mode: TileRoundingMode = TileRoundingMode.RN
    ftz: bool = False

    def rewrite(self):
        dtype = self.x.get_type().tensor_dtype()
        if dtype in (datatype.float16, datatype.bfloat16):
            if self.rounding_mode == TileRoundingMode.RN:
                scalar = self._scalar_half_rn if dtype == datatype.float16 else self._scalar_bf16_rn
                return vector_elementwise_apply(scalar, self.x, self.y)
            x = astype(self.x, datatype.float32)
            y = astype(self.y, datatype.float32)
            result = binary_arithmetic_tensorlike_raw(
                "truediv", x, y, rounding_mode=self.rounding_mode,
            )
            # The fast modes specify the approximation; half results narrow with RN.
            fast = self.rounding_mode in (TileRoundingMode.FULL, TileRoundingMode.APPROX)
            narrow_mode = None if fast else RoundingMode[self.rounding_mode.name]
            return vector_elementwise_apply(
                lambda value: _narrow_half(value, dtype, narrow_mode), result,
            )
        fast = self.rounding_mode in (TileRoundingMode.FULL, TileRoundingMode.APPROX)
        if not fast and not self.ftz:
            from cuda.lang._passes.ir2llvm import libdevice_math
            return libdevice_math(
                "div", dtype, self.x, self.y,
                rounding_mode=RoundingMode[self.rounding_mode.name],
            )
        return vector_elementwise_apply(self._scalar_native, self.x, self.y)

    def _scalar_native(self, x: Var, y: Var):
        if self.rounding_mode == TileRoundingMode.FULL:
            intrinsic = nvvm.div_full_ftz if self.ftz else nvvm.div_full
        elif self.rounding_mode == TileRoundingMode.APPROX:
            intrinsic = nvvm.div_approx_ftz_f if self.ftz else nvvm.div_approx_f
        else:
            intrinsic = _DIV_FTZ_INTRINSICS[RoundingMode[self.rounding_mode.name]]
        return call_intrinsic(intrinsic, x, y)

    def _scalar_half_rn(self, x: Var, y: Var):
        # CUDA __hdiv: use an approximate reciprocal, then refine small nonzero
        # half results by a residual FMA and a quotient-correction FMA.
        x = astype(x, datatype.float32)
        y = astype(y, datatype.float32)
        reciprocal = call_intrinsic(nvvm.rcp_approx_ftz_f, y)
        quotient = binary_arithmetic_tensorlike_raw("mul", reciprocal, x)
        result = astype(quotient, datatype.float16)
        u16 = ScalarTy(datatype.uint16)
        magnitude = binary_bitwise_tensorlike_raw(
            "and_", bitcast(result, datatype.uint16), strictly_typed_const(0x7fff, u16),
        )
        small = compare_tensorlike("lt", magnitude, strictly_typed_const(0x008f, u16))
        nonzero = compare_tensorlike("gt", magnitude, strictly_typed_const(0, u16))
        refine = binary_bitwise_tensorlike_raw("and_", small, nonzero)
        residual = call_intrinsic(nvvm.fma_rn_f, unary_raw("neg", y), quotient, x)
        corrected = call_intrinsic(nvvm.fma_rn_f, reciprocal, residual, quotient)
        return where(refine, astype(corrected, datatype.float16), result)

    def _scalar_bf16_rn(self, x: Var, y: Var):
        # div.approx has restricted denominator range. CUDA scales a large
        # denominator by 1/4 and rescales the result without FTZ, preserving
        # BF16 subnormal quotients such as 1 / 2^127.
        x = astype(x, datatype.float32)
        y = astype(y, datatype.float32)
        f32 = ScalarTy(datatype.float32)
        magnitude = call_intrinsic(nvvm.fabs, y)
        large = compare_tensorlike("ge", magnitude, strictly_typed_const(2.0 ** 126, f32))
        quarter = strictly_typed_const(0.25, f32)
        scaled = binary_arithmetic_tensorlike_raw("mul", y, quarter)
        denominator = where(large, scaled, y)
        quotient = call_intrinsic(nvvm.div_approx_f, x, denominator)
        rescaled = call_intrinsic(nvvm.fma_rn_f, quotient, quarter,
                                  strictly_typed_const(-0.0, f32))
        return astype(where(large, rescaled, quotient), datatype.bfloat16)


def _can_pack_f32_arithmetic(ty, *, saturate=False):
    return (
        isinstance(ty, VectorTy)
        and ty.tensor_dtype() == datatype.float32
        and ty.length % 2 == 0
        and TargetInfo.get_current().major >= 10
        and not saturate
    )


def rewrite_binary_arithmetic(operation: RawBinaryArithmeticOperation):
    """Legalize binary arithmetic once for both lang backends."""
    ty = operation.lhs.get_type()
    dtype = ty.tensor_dtype()
    has_modifiers = (operation.rounding_mode is not None
                     or operation.flush_to_zero or operation.saturate)
    bf16_without_native_arithmetic = (
        dtype == datatype.bfloat16 and TargetInfo.get_current().major < 9
    )
    if not has_modifiers and not bf16_without_native_arithmetic:
        return NotImplemented
    if dtype in (datatype.float16, datatype.bfloat16):
        directed_rounding = operation.rounding_mode not in (None, TileRoundingMode.RN)
        if directed_rounding or bf16_without_native_arithmetic:
            return _emulate_binary_half(operation)
        return vector_elementwise_apply(
            lambda x, y: _native_binary_arithmetic(operation, x, y),
            operation.lhs, operation.rhs, supported_widths=(2, 1),
        )
    if _can_pack_f32_arithmetic(ty, saturate=operation.saturate):
        intrinsic = _PACKED_BINARY_INTRINSICS[operation.fn, operation.flush_to_zero]
        mode = RoundingMode[(operation.rounding_mode or TileRoundingMode.RN).name]
        flags = strictly_typed_const(
            _ARITHMETIC_ROUNDING_FLAGS[mode],
            ScalarTy(datatype.int32),
        )
        return call_intrinsic(intrinsic, flags, operation.lhs, operation.rhs)
    return vector_elementwise_apply(
        lambda x, y: _native_binary_arithmetic(operation, x, y),
        operation.lhs, operation.rhs,
    )


def _emulate_binary_half(operation: RawBinaryArithmeticOperation):
    dtype = operation.lhs.get_type().tensor_dtype()
    mode = RoundingMode[operation.rounding_mode.name] if operation.rounding_mode else None
    x = astype(operation.lhs, datatype.float32)
    y = astype(operation.rhs, datatype.float32)
    # Preserve FP32 vectors so their packed lowering remains available.
    result = binary_arithmetic_tensorlike_raw(
        operation.fn, x, y, rounding_mode=operation.rounding_mode,
    )
    return vector_elementwise_apply(
        lambda value: _narrow_half(value, dtype, mode), result,
    )


def _native_binary_arithmetic(operation: RawBinaryArithmeticOperation, x: Var, y: Var):
    fn = operation.fn
    if fn == "sub":
        # Floating subtraction is addition with an exactly negated second operand.
        y, fn = unary_raw("neg", y), "add"
    dtype = x.get_type().tensor_dtype()
    width = x.get_type().length if isinstance(x.get_type(), VectorTy) else 1
    mode = RoundingMode[(operation.rounding_mode or TileRoundingMode.RN).name]
    ftz, sat = operation.flush_to_zero, operation.saturate
    if sat and dtype == datatype.float16:
        return call_intrinsic(_HALF_SAT_INTRINSICS[fn, ftz, width], x, y)
    if sat and fn == "add":
        return call_intrinsic(_ADD_F32_SAT_INTRINSICS[mode, ftz], x, y)
    if dtype == datatype.float16 and ftz:
        # The public NVVM stubs have no unsaturated half add/mul FTZ form.
        # In RN, fma(x, 1, y) is add(x, y), and fma(x, y, -0) is mul(x, y),
        # including signed zero. Native half FMA also performs logical-half FTZ.
        constant = 1.0 if fn == "add" else -0.0
        constant = promote_and_broadcast_to(
            strictly_typed_const(constant, ScalarTy(datatype.float16)), x.get_type(),
        )
        operands = (x, constant, y) if fn == "add" else (x, y, constant)
        return call_intrinsic(_HALF_FMA_PLAIN_INTRINSICS[dtype, True, width], *operands)
    if dtype in (datatype.float32, datatype.float64):
        intrinsics = _MUL_INTRINSICS if fn == "mul" else _ADD_INTRINSICS
        result = call_intrinsic(intrinsics[dtype, mode, ftz], x, y)
    else:
        result = binary_arithmetic_tensorlike_raw(fn, x, y)
    # NVVM has no dedicated FP32 mul.sat stub. Saturating the rounded product
    # preserves PTX's clamp/NaN semantics and permits instruction combining.
    return call_intrinsic(nvvm.saturate_f, result) if sat else result


@dataclass
class MathFmaLowering:
    """Preserve native half RN fusion; emulate directed half with fused FP32."""

    x: Var
    y: Var
    z: Var
    rounding_mode: RoundingMode
    ftz: bool
    saturation_mode: SaturationMode
    relu: bool
    oob: bool

    def rewrite(self):
        ty = self.x.get_type()
        dtype = ty.tensor_dtype()
        if dtype in (datatype.float16, datatype.bfloat16):
            return self._rewrite_half(dtype)
        if _can_pack_f32_arithmetic(ty, saturate=self.saturation_mode != SaturationMode.NONE):
            return self._packed_fma()
        return vector_elementwise_apply(self._native, self.x, self.y, self.z)

    def _rewrite_half(self, dtype):
        if self.rounding_mode != RoundingMode.RN:
            return self._emulate_half(dtype)
        if self.oob:
            _require_math_arch("fma(oob=True)", dtype, 90)
        elif self.relu or dtype == datatype.bfloat16:
            _require_math_arch("fma", dtype, 80)
        return vector_elementwise_apply(
            self._native, self.x, self.y, self.z, supported_widths=(2, 1),
        )

    def _emulate_half(self, dtype):
        x, y, z = (astype(value, datatype.float32) for value in (self.x, self.y, self.z))
        result = add_operation(
            FmaOperation, x.get_type(), x=x, y=y, z=z,
            rounding_mode=self.rounding_mode, flush_to_zero=False,
            saturation_mode=SaturationMode.NONE, relu=False, oob=False,
        )
        return vector_elementwise_apply(
            lambda value: _narrow_half(value, dtype, self.rounding_mode), result,
        )

    def _packed_fma(self):
        intrinsic = nvvm.fma_ftz_packed_f32x2 if self.ftz else nvvm.fma_packed_f32x2
        flags = strictly_typed_const(
            _ARITHMETIC_ROUNDING_FLAGS[self.rounding_mode], ScalarTy(datatype.int32),
        )
        return call_intrinsic(intrinsic, flags, self.x, self.y, self.z)

    def _native(self, x: Var, y: Var, z: Var):
        dtype = x.get_type().tensor_dtype()
        width = x.get_type().length if isinstance(x.get_type(), VectorTy) else 1
        if self.oob:
            intrinsic = nvvm.fma_rn_oob_relu if self.relu else nvvm.fma_rn_oob
            return call_intrinsic(intrinsic, x, y, z)
        if self.relu:
            return call_intrinsic(_HALF_FMA_RELU_INTRINSICS[dtype, self.ftz, width], x, y, z)
        if self.saturation_mode == SaturationMode.SAT:
            intrinsic = (_HALF_SAT_INTRINSICS["fma", self.ftz, width]
                         if dtype == datatype.float16 else
                         _FMA_F32_SAT_INTRINSICS[self.rounding_mode, self.ftz])
            return call_intrinsic(intrinsic, x, y, z)
        if dtype in (datatype.float16, datatype.bfloat16):
            intrinsic = _HALF_FMA_PLAIN_INTRINSICS[dtype, self.ftz, width]
        else:
            intrinsic = _FMA_PLAIN_INTRINSICS[dtype, self.rounding_mode, self.ftz]
        return call_intrinsic(intrinsic, x, y, z)
