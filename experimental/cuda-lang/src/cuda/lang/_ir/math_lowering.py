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
    astype, binary_arithmetic_tensorlike_raw, compare_tensorlike,
)
from cuda.tile._ir.core_ops import strictly_typed_const


_COEFFICIENTS = {
    "log2_e": float.fromhex("0x1.715476p0"),
    # CUDA's BF16 hexp uses the next larger FP32 value for its scaling coefficient.
    "log2_e_bf16": float.fromhex("0x1.715478p0"),
    "ln2": float.fromhex("0x1.62e430p-1"),
    "exp2_f16_bias": 2.0 ** -24,
}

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

# CUDA FP16 post-narrowing corrections. exp/log match input bits; log2 matches result bits.
_F16_CORRECTIONS = {
    "exp": ((0x1F79, -2.0 ** -10), (0x25CF, -2.0 ** -10),
            (0xC13B, 2.0 ** -14), (0xC1EF, 2.0 ** -15)),
    "log": ((0x160D, -2.0 ** -8), (0x3BFE, -2.0 ** -20),
            (0x3C0B, -2.0 ** -17), (0x6051, 2.0 ** -8)),
    "log2": ((0xA2E2, -2.0 ** -17), (0xBF46, -2.0 ** -10)),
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
        target = TargetInfo.get_current()
        actual = target.major * 10 + target.minor
        if actual < minimum:
            raise TypeCheckingError(
                f"exp2_fast with {dtype} operands requires SM{minimum} or newer; got SM{actual}."
            )
        intrinsic = nvvm.ex2_approx_ftz if self.ftz else nvvm.ex2_approx
        return vector_elementwise_apply(
            # width=(2, 1) enables packed f16x2, b16x2 intrinsics
            lambda value: call_intrinsic(intrinsic, value), self.x, supported_widths=(2, 1),
        )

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
