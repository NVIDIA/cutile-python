# SPDX-FileCopyrightText: Copyright (c) <2026> NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

from dataclasses import dataclass

from cuda.lang import _datatype as datatype
from cuda.lang._exception import TypeCheckingError
from cuda.lang._enums import RoundingMode
from cuda.lang._ir.ir import Var, add_operation
from cuda.lang._ir.op_defs import MathUnaryOperation, call_intrinsic
from cuda.lang._ir.op_impl.core_api_impl import bitcast
from cuda.lang._ir.op_impl.vector_impl import vector_elementwise_apply
from cuda.lang._ir.type import ScalarTy
from cuda.lang._stub import nvvm
from cuda.lang._target import TargetInfo
from cuda.tile._ir.arithmetic_ops import (
    astype, binary_arithmetic_tensorlike_raw, binary_bitwise_tensorlike_raw,
    compare_tensorlike, unary_raw, where,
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
        dtype = self.x.get_type().tensor_dtype()
        if dtype == datatype.float16:
            intrinsic = _F32_TO_F16_DIRECTED_INTRINSICS[self.rounding_mode]
            return bitcast(call_intrinsic(intrinsic, value), dtype)
        intrinsic = _F32_TO_BF16_DIRECTED_INTRINSICS[self.rounding_mode]
        return call_intrinsic(intrinsic, value)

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
