# SPDX-FileCopyrightText: Copyright (c) <2026> NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

import re
import subprocess

import pytest
import torch

import cuda.lang as cl
from cuda.lang._exception import InvalidValueError, TypeCheckingError, UnsupportedFeatureError
from test.util import compile_kernel, make_symbolic_tensor, require_blackwell_or_newer
from cuda.lang.compilation import KernelSignature
from cuda.lang._compile import get_compute_capability
from cuda.lang._compilers import _find_ptxas

TARGET = dict(gpu_name="sm_100a", arch="compute_100a")
SIGNATURE = KernelSignature(
    [make_symbolic_tensor((4,), cl.float32), make_symbolic_tensor((4,), cl.int64)]
)
TARGET_SM107 = dict(gpu_name="sm_107a", arch="compute_107a")


def require_stochastic_conversion():
    return pytest.mark.skipif(
        tuple(get_compute_capability()) not in ((10, 0), (10, 3), (10, 7)),
        reason="stochastic conversion requires SM100a/SM103a/SM107a",
    )


def require_toolchain(minimum=(13, 4)):
    # The wheel no longer bundles ptxas; use the same lookup as the compiler.
    version = subprocess.check_output([_find_ptxas(), "--version"], text=True)
    match = re.search(r"release (\d+)\.(\d+)", version)
    if match is None or tuple(map(int, match.groups())) < minimum:
        pytest.skip(f"requires CUDA {minimum[0]}.{minimum[1]} or newer")


# Scalar conversions


@pytest.mark.parametrize(
    "rounding_mode,expected",
    [
        (cl.RoundingMode.RN, [2, -2, 2, -2]),
        (cl.RoundingMode.RZ, [1, -1, 2, -2]),
        (cl.RoundingMode.RM, [1, -2, 2, -3]),
        (cl.RoundingMode.RP, [2, -1, 3, -2]),
    ],
)
def test_float_to_integer_rounding(rounding_mode, expected):
    @cl.kernel
    def kernel(inp, out):
        i = cl.thread_index(0)
        out[i] = cl.int64(cl.convert(inp[i], dtype=cl.int32, rounding_mode=rounding_mode))

    inp = torch.tensor([1.5, -1.5, 2.5, -2.5]).cuda(0)
    out = torch.empty(4, dtype=torch.int64).cuda(0)
    cl.launch(torch.cuda.current_stream(), (1,), (4,), kernel, (inp, out))
    assert out.tolist() == expected
    compile_kernel(
        kernel, SIGNATURE, assert_in_ptx=f"cvt.{rounding_mode.name.lower()}i.s32.f32", **TARGET
    )


@pytest.mark.parametrize("flush_to_zero", [False, True])
def test_float_to_integer_flush_instruction(flush_to_zero):
    def kernel(inp, out):
        result = cl.convert(
            inp[0], cl.int32, rounding_mode=cl.RoundingMode.RP, flush_to_zero=flush_to_zero
        )
        out[0] = cl.int64(result)

    modifier = ".ftz" if flush_to_zero else ""
    compile_kernel(
        kernel, SIGNATURE, assert_in_ptx=f"cvt.rpi{modifier}.s32.f32 ", **TARGET
    )


def test_integer_saturation():
    @cl.kernel
    def kernel(inp, out):
        i = cl.thread_index(0)
        out[i] = cl.int64(
            cl.convert(
                cl.int32(inp[i]),
                dtype=cl.int8,
                saturation_mode=cl.SaturationMode.SAT,
            )
        )

    inp = torch.tensor([-300.0, -128.0, 300.0, 42.0]).cuda(0)
    out = torch.empty(4, dtype=torch.int64).cuda(0)
    cl.launch(torch.cuda.current_stream(), (1,), (4,), kernel, (inp, out))
    assert out.tolist() == [-128, -128, 127, 42]


@pytest.mark.parametrize(
    "dtype,expected",
    [(cl.float16, 0x3E00), (cl.bfloat16, 0x3FC0), (cl.tfloat32, 0x3FC00000)],
)
@require_blackwell_or_newer()
def test_scalar_float_native_type(dtype, expected):
    @cl.kernel
    def kernel(inp, out):
        value = cl.convert(inp[0], dtype=dtype, rounding_mode=cl.RoundingMode.RN)
        result_dtype = cl.dtype_of(value)
        cl.static_assert(result_dtype == dtype)
        if dtype == cl.tfloat32:
            out[0] = cl.int64(cl.bitcast(value, cl.uint32))
        else:
            out[0] = cl.int64(cl.bitcast(value, cl.uint16))

    inp = torch.tensor([1.5, 0.0, 0.0, 0.0]).cuda(0)
    out = torch.empty(1, dtype=torch.int64).cuda(0)
    cl.launch(torch.cuda.current_stream(), (1,), (1,), kernel, (inp, out))
    assert out.item() == expected


@pytest.mark.parametrize(
    "source_dtype,dtype,rounding_mode,opcode",
    [
        (cl.float32, cl.float64, None, "cvt.f64.f32"),
        (cl.float64, cl.float32, cl.RoundingMode.RN, "cvt.rn.f32.f64"),
        (cl.float32, cl.int64, cl.RoundingMode.RN, "cvt.rni.s64.f32"),
        (cl.float32, cl.uint64, cl.RoundingMode.RN, "cvt.rni.u64.f32"),
    ],
)
def test_scalar_64bit_instruction(source_dtype, dtype, rounding_mode, opcode):
    def kernel(inp, out):
        result = cl.convert(source_dtype(inp[0]), dtype, rounding_mode=rounding_mode)
        cl.static_assert(cl.dtype_of(result) == dtype)
        out[0] = cl.int64(result)

    compile_kernel(kernel, SIGNATURE, assert_in_ptx=opcode + " ", **TARGET)


@pytest.mark.parametrize(
    "dtype,value", [(cl.int8, -127), (cl.int16, -30000), (cl.uint8, 250), (cl.uint16, 60000)]
)
def test_scalar_small_integer_source(dtype, value):
    @cl.kernel
    def kernel(inp, out):
        source = dtype(inp[0])
        result = cl.convert(source, dtype=cl.int32)
        out[0] = cl.int64(result)

    inp = torch.tensor([value], dtype=torch.int32).cuda(0)
    out = torch.empty(1, dtype=torch.int64).cuda(0)
    cl.launch(torch.cuda.current_stream(), (1,), (1,), kernel, (inp, out))
    assert out.item() == value


@pytest.mark.parametrize(
    "dtype,suffix", [(cl.int8, "s8"), (cl.uint8, "u8"), (cl.int16, "s16"), (cl.uint16, "u16")]
)
@pytest.mark.parametrize("to_bf16", [False, True])
def test_bf16_small_integer_instruction(dtype, suffix, to_bf16):
    def kernel(inp, out):
        if to_bf16:
            r = cl.convert(dtype(inp[0]), dtype=cl.bfloat16, rounding_mode=cl.RoundingMode.RN)
            out[0] = cl.int64(cl.bitcast(r, cl.uint16))
        else:
            r = cl.convert(
                cl.bfloat16(inp[0]), dtype=dtype, rounding_mode=cl.RoundingMode.RN
            )
            out[0] = cl.int64(r)

    opcode = f"cvt.rn.bf16.{suffix}" if to_bf16 else f"cvt.rni.{suffix}.bf16"
    compile_kernel(kernel, SIGNATURE, assert_in_ptx=opcode + " ", **TARGET)


@pytest.mark.parametrize("dtype", [cl.int8, cl.uint8])
@require_blackwell_or_newer()
def test_bf16_small_integer_values(dtype):
    @cl.kernel
    def kernel(inp, out, bf16_bits):
        i = cl.thread_index(0)
        value = cl.convert(dtype(inp[i]), cl.bfloat16, rounding_mode=cl.RoundingMode.RN)
        bf16_bits[i] = cl.bitcast(value, cl.uint16)
        out[i] = cl.int32(cl.convert(value, dtype, rounding_mode=cl.RoundingMode.RN))

    values = [-127, -12, 0, 127] if dtype in (cl.int8, cl.int16) else [0, 1, 128, 200]
    inp = torch.tensor(values, dtype=torch.int32).cuda(0)
    out = torch.empty_like(inp)
    bf16_bits = torch.empty(4, dtype=torch.int32).cuda(0)
    cl.launch(torch.cuda.current_stream(), (1,), (4,), kernel, (inp, out, bf16_bits))
    torch.testing.assert_close(out, inp)
    expected_bits = inp.to(torch.bfloat16).view(torch.int16).to(torch.int32) & 0xFFFF
    torch.testing.assert_close(bf16_bits, expected_bits)


@pytest.mark.parametrize("dtype", [cl.float16, cl.bfloat16, cl.tfloat32])
@pytest.mark.parametrize("rounding_mode", [cl.RoundingMode.RN, cl.RoundingMode.RZ])
@require_blackwell_or_newer()
def test_scalar_special_modifiers(dtype, rounding_mode):
    @cl.kernel
    def kernel(inp, out):
        result = cl.convert(
            inp[0],
            dtype=dtype,
            rounding_mode=rounding_mode,
            saturation_mode=cl.SaturationMode.SATFINITE,
            relu=True,
        )
        if dtype == cl.tfloat32:
            out[0] = cl.int64(cl.bitcast(result, cl.uint32))
        else:
            out[0] = cl.int64(cl.bitcast(result, cl.uint16))

    compile_kernel(kernel, SIGNATURE, assert_in_ptx=".satfinite.relu", **TARGET)


def test_tf32_rna_satfinite():
    def kernel(inp, out):
        cl.convert(
            inp[0],
            dtype=cl.tfloat32,
            rounding_mode=cl.RoundingMode.RA,
            saturation_mode=cl.SaturationMode.SATFINITE,
        )

    compile_kernel(kernel, SIGNATURE, assert_in_ptx="cvt.rna.satfinite.tf32.f32", **TARGET)


@pytest.mark.parametrize(
    "dtype,opcode",
    [
        (cl.float16, "cvt.rz.pzo.f16.f32"),
        (cl.bfloat16, "cvt.rz.pzo.bf16.f32"),
        (cl.tfloat32, "cvt.rz.pzo.tf32.f32"),
    ],
)
def test_scalar_positive_zero_instruction(dtype, opcode):
    require_toolchain()

    def kernel(inp, out):
        result = cl.convert(inp[0], dtype, rounding_mode=cl.RoundingMode.RZ, positive_zero=True)
        bits_dtype = cl.uint32 if dtype == cl.tfloat32 else cl.uint16
        out[0] = cl.int64(cl.bitcast(result, bits_dtype))

    compile_kernel(kernel, SIGNATURE, assert_in_ptx=opcode + " ", **TARGET_SM107)


# Packed conversions


@pytest.mark.parametrize("width", [2, 4])
@require_stochastic_conversion()
def test_fp4_packed_memory_round_trip(width):
    @cl.kernel
    def encode(inp, packed):
        if width == 2:
            value = cl.convert_f32x2_to_f4x2(
                cl.Vector(inp[0], inp[1]), cl.float4_e2m1fn_x2
            )
            cl.static_assert(cl.dtype_of(value) == packed.dtype)
            packed[0] = value
        else:
            value = cl.convert_f32x4_to_f4x4_stochastic(
                cl.Vector(inp[0], inp[1], inp[2], inp[3]),
                cl.float4_e2m1fn_x2,
                random_bits=cl.uint32(0),
            )
            packed.pointer().store(value)

    @cl.kernel
    def decode(packed, out):
        i = cl.thread_index(0)
        value = cl.convert_f4x2_to_f16x2(packed[i])
        out[2 * i] = cl.float32(value[0])
        out[2 * i + 1] = cl.float32(value[1])

    inp = torch.tensor([1.0, 2.0, -1.0, -2.0]).cuda(0)
    storage = torch.empty(width // 2, dtype=torch.uint8).cuda(0)
    packed = storage.view(torch.float4_e2m1fn_x2)
    out = torch.empty(width, dtype=torch.float32).cuda(0)
    stream = torch.cuda.current_stream()
    cl.launch(stream, (1,), (1,), encode, (inp, packed))
    cl.launch(stream, (1,), (width // 2,), decode, (packed, out))
    assert storage.tolist() == [0x42, 0xCA][:width // 2]
    torch.testing.assert_close(out, inp[:width])


@pytest.mark.parametrize(
    "narrow,widen,source_dtype,dtype,expected_bits",
    [
        (cl.convert_f32x2_to_f8x2, cl.convert_f8x2_to_f16x2,
         cl.float32, cl.float8_e4m3fn, 0x4038),
        (cl.convert_f32x2_to_f8x2, cl.convert_f8x2_to_f16x2,
         cl.float32, cl.float8_e5m2, 0x403C),
        (cl.convert_f32x2_to_f4x2, cl.convert_f4x2_to_f16x2,
         cl.float32, cl.float4_e2m1fn_x2, 0x42),
        (cl.convert_f16x2_to_f8x2, cl.convert_f8x2_to_f16x2,
         cl.float16, cl.float8_e4m3fn, 0x4038),
        (cl.convert_f16x2_to_f8x2, cl.convert_f8x2_to_f16x2,
         cl.float16, cl.float8_e5m2, 0x403C),
        (cl.convert_f16x2_to_f4x2, cl.convert_f4x2_to_f16x2,
         cl.float16, cl.float4_e2m1fn_x2, 0x42),
        (cl.convert_bf16x2_to_f8x2, cl.convert_f8x2_to_f16x2,
         cl.bfloat16, cl.float8_e4m3fn, 0x4038),
        (cl.convert_bf16x2_to_f8x2, cl.convert_f8x2_to_f16x2,
         cl.bfloat16, cl.float8_e5m2, 0x403C),
        (cl.convert_bf16x2_to_f4x2, cl.convert_f4x2_to_f16x2,
         cl.bfloat16, cl.float4_e2m1fn_x2, 0x42),
    ],
)
@require_blackwell_or_newer()
def test_packed_narrow_and_widen(narrow, widen, source_dtype, dtype, expected_bits):
    @cl.kernel
    def kernel(inp, out):
        source = cl.Vector(source_dtype(inp[0]), source_dtype(inp[1]))
        packed = narrow(source, dtype)
        cl.static_assert(cl.dtype_of(packed) == dtype)
        if dtype == cl.float4_e2m1fn_x2:
            out[0] = cl.int64(cl.bitcast(packed, cl.uint8))
        else:
            cl.static_assert(packed.element_count == 2)
            out[0] = cl.int64(packed.reinterpret_as_scalar(cl.uint16))
        decoded = widen(packed)
        out[1] = cl.int64(decoded[0])
        out[2] = cl.int64(decoded[1])
        out[3] = cl.int64(decoded.reinterpret_as_scalar(cl.uint32))

    inp = torch.tensor([1.0, 2.0, 0.0, 0.0]).cuda(0)
    out = torch.empty(4, dtype=torch.int64).cuda(0)
    cl.launch(torch.cuda.current_stream(), (1,), (1,), kernel, (inp, out))
    # The low packed lane represents 1, and the high lane represents 2.
    assert out.tolist() == [expected_bits, 1, 2, 0x40003C00]
    compile_kernel(kernel, SIGNATURE, assert_in_ptx="cvt.rn.satfinite", **TARGET)


@pytest.mark.parametrize(
    "convert_pair,value,nearest_bits,truncated_bits,opcode",
    [
        (cl.convert_f32x2_to_f16x2, 1.000732421875, 0xBC013C01, 0xBC003C00, "f16x2"),
        (cl.convert_f32x2_to_bf16x2, 1.005859375, 0xBF813F81, 0xBF803F80, "bf16x2"),
    ],
)
@pytest.mark.parametrize("rounding_mode", [cl.RoundingMode.RN, cl.RoundingMode.RZ])
@require_blackwell_or_newer()
def test_packed_half_rounding(
    convert_pair, value, nearest_bits, truncated_bits, opcode, rounding_mode
):
    @cl.kernel
    def kernel(inp, out):
        result = convert_pair(cl.Vector(inp[0], inp[1]), rounding_mode=rounding_mode)
        out[0] = cl.int64(result.reinterpret_as_scalar(cl.uint32))

    # Each magnitude is three quarters of an output ULP above 1. RN rounds
    # away from 1, while RZ rounds to 1. The high lane is negative.
    inp = torch.tensor([value, -value, 0.0, 0.0]).cuda(0)
    out = torch.empty(1, dtype=torch.int64).cuda(0)
    cl.launch(torch.cuda.current_stream(), (1,), (1,), kernel, (inp, out))
    expected = nearest_bits if rounding_mode == cl.RoundingMode.RN else truncated_bits
    assert out.item() == expected
    compile_kernel(
        kernel, SIGNATURE, assert_in_ptx=f"cvt.{rounding_mode.name.lower()}.{opcode}.f32", **TARGET
    )


@pytest.mark.parametrize(
    "convert_pair,opcode",
    [
        (cl.convert_f32x2_to_f16x2, "cvt.rn.relu.satfinite.f16x2.f32"),
        (cl.convert_f32x2_to_bf16x2, "cvt.rn.relu.satfinite.bf16x2.f32"),
    ],
)
def test_packed_relu_and_saturation_instruction(convert_pair, opcode):
    def kernel(inp, out):
        result = convert_pair(
            cl.Vector(inp[0], inp[1]), relu=True, saturation_mode=cl.SaturationMode.SATFINITE
        )
        out[0] = cl.int64(result.reinterpret_as_scalar(cl.uint32))

    compile_kernel(kernel, SIGNATURE, assert_in_ptx=opcode + " ", **TARGET)


@pytest.mark.parametrize(
    "convert_pair,opcode",
    [
        (cl.convert_f32x2_to_f16x2, "cvt.rn.pzo.f16x2.f32"),
        (cl.convert_f32x2_to_bf16x2, "cvt.rn.pzo.bf16x2.f32"),
    ],
)
def test_packed_half_positive_zero_instruction(convert_pair, opcode):
    require_toolchain()

    def kernel(inp, out):
        result = convert_pair(cl.Vector(inp[0], inp[1]), positive_zero=True)
        out[0] = cl.int64(result.reinterpret_as_scalar(cl.uint32))

    compile_kernel(kernel, SIGNATURE, assert_in_ptx=opcode + " ", **TARGET_SM107)


@pytest.mark.parametrize(
    "narrow,dtype,opcode",
    [
        (cl.convert_f32x2_to_f8x2, cl.float8_e4m3fn, "cvt.rz.satfinite.pzo.e4m3x2.f32"),
        (cl.convert_f32x2_to_f4x2, cl.float4_e2m1fn_x2, "cvt.rz.satfinite.pzo.e2m1x2.f32"),
    ],
)
def test_packed_narrow_positive_zero_instruction(narrow, dtype, opcode):
    require_toolchain()

    def kernel(inp, out):
        result = narrow(
            cl.Vector(inp[0], inp[1]), dtype, rounding_mode=cl.RoundingMode.RZ, positive_zero=True
        )
        if dtype == cl.float4_e2m1fn_x2:
            out[0] = cl.int64(cl.bitcast(result, cl.uint8))
        else:
            out[0] = cl.int64(result.reinterpret_as_scalar(cl.uint16))

    compile_kernel(kernel, SIGNATURE, assert_in_ptx=opcode + " ", **TARGET_SM107)


@pytest.mark.parametrize(
    "widen,dtype,opcode",
    [
        (cl.convert_f8x2_to_bf16x2, cl.float8_e4m3fn, "cvt.rn.satfinite.bf16x2.e4m3x2"),
        (cl.convert_f4x2_to_bf16x2, cl.float4_e2m1fn_x2, "cvt.rn.satfinite.bf16x2.e2m1x2"),
    ],
)
def test_packed_bf16_widen_instruction(widen, dtype, opcode):
    require_toolchain()

    def kernel(inp, out):
        if dtype == cl.float4_e2m1fn_x2:
            source = cl.bitcast(cl.uint8(inp[0]), dtype)
        else:
            source = cl.Vector(
                cl.bitcast(cl.uint8(inp[0]), dtype), cl.bitcast(cl.uint8(inp[1]), dtype)
            )
        result = widen(source, saturation_mode=cl.SaturationMode.SATFINITE)
        out[0] = cl.int64(result.reinterpret_as_scalar(cl.uint32))

    compile_kernel(kernel, SIGNATURE, assert_in_ptx=opcode + " ", **TARGET_SM107)


# Scaled conversions and scale formats


@pytest.mark.parametrize(
    "narrow,source_dtype,dtype,opcode",
    [
        (cl.convert_f32x2_to_f8x2_scaled, cl.float32, cl.float8_e4m3fn,
         "cvt.rz.satfinite.pzo.scaled::n1::ue8m0.e4m3x2.f32"),
        (cl.convert_f32x2_to_f4x2_scaled, cl.float32, cl.float4_e2m1fn_x2,
         "cvt.rz.satfinite.pzo.scaled::n1::ue8m0.e2m1x2.f32"),
        (cl.convert_f16x2_to_f8x2_scaled, cl.float16, cl.float8_e4m3fn,
         "cvt.rz.satfinite.pzo.scaled::n1::ue8m0.e4m3x2.f16x2"),
        (cl.convert_f16x2_to_f4x2_scaled, cl.float16, cl.float4_e2m1fn_x2,
         "cvt.rz.satfinite.pzo.scaled::n1::ue8m0.e2m1x2.f16x2"),
        (cl.convert_bf16x2_to_f8x2_scaled, cl.bfloat16, cl.float8_e4m3fn,
         "cvt.rz.satfinite.pzo.scaled::n1::ue8m0.e4m3x2.bf16x2"),
        (cl.convert_bf16x2_to_f4x2_scaled, cl.bfloat16, cl.float4_e2m1fn_x2,
         "cvt.rz.satfinite.pzo.scaled::n1::ue8m0.e2m1x2.bf16x2"),
    ],
)
def test_scaled_packed_narrow_instruction(narrow, source_dtype, dtype, opcode):
    require_toolchain()

    def kernel(inp, out):
        source = cl.Vector(source_dtype(inp[0]), source_dtype(inp[1]))
        # Keep scale dynamic: constant n1 scales can trigger ptxas bug 6999654.
        scale = cl.bitcast(cl.uint8(inp[2]), cl.float8_e8m0fnu)
        result = narrow(
            source, dtype, scale=scale, rounding_mode=cl.RoundingMode.RZ, positive_zero=True
        )
        if dtype == cl.float4_e2m1fn_x2:
            out[0] = cl.int64(cl.bitcast(result, cl.uint8))
        else:
            out[0] = cl.int64(result.reinterpret_as_scalar(cl.uint16))

    compile_kernel(kernel, SIGNATURE, assert_in_ptx=opcode + " ", **TARGET_SM107)


@pytest.mark.parametrize(
    "widen,dtype,opcode",
    [
        (cl.convert_f8x2_to_bf16x2_scaled, cl.float8_e4m3fn,
         "cvt.rn.satfinite.scaled::n2::ue8m0.bf16x2.e4m3x2"),
        (cl.convert_f4x2_to_bf16x2_scaled, cl.float4_e2m1fn_x2,
         "cvt.rn.satfinite.scaled::n2::ue8m0.bf16x2.e2m1x2"),
    ],
)
def test_scaled_packed_bf16_widen_instruction(widen, dtype, opcode):
    require_toolchain()

    def kernel(inp, out):
        if dtype == cl.float4_e2m1fn_x2:
            source = cl.bitcast(cl.uint8(inp[0]), dtype)
        else:
            source = cl.Vector(
                cl.bitcast(cl.uint8(inp[0]), dtype), cl.bitcast(cl.uint8(inp[1]), dtype)
            )
        scales = cl.Vector(
            cl.bitcast(cl.uint8(inp[2]), cl.float8_e8m0fnu),
            cl.bitcast(cl.uint8(inp[3]), cl.float8_e8m0fnu),
        )
        result = widen(source, scale=scales, saturation_mode=cl.SaturationMode.SATFINITE)
        out[0] = cl.int64(result.reinterpret_as_scalar(cl.uint32))

    compile_kernel(kernel, SIGNATURE, assert_in_ptx=opcode + " ", **TARGET_SM107)


@pytest.mark.parametrize(
    "narrow,source_dtype",
    [(cl.convert_f32x2_to_ue8m0x2, cl.float32), (cl.convert_bf16x2_to_ue8m0x2, cl.bfloat16)],
)
@pytest.mark.parametrize(
    "rounding_mode,expected_codes,expected_values",
    [
        (cl.RoundingMode.RZ, [126, 127], [0.5, 1.0]),
        (cl.RoundingMode.RP, [127, 128], [1.0, 2.0]),
    ],
)
@require_blackwell_or_newer()
def test_ue8m0_rounding(narrow, source_dtype, rounding_mode, expected_codes, expected_values):
    @cl.kernel
    def kernel(inp, out, codes):
        source = cl.Vector(source_dtype(inp[0]), source_dtype(inp[1]))
        encoded = narrow(source, rounding_mode=rounding_mode)
        codes[0] = cl.bitcast(encoded[0], cl.uint8)
        codes[1] = cl.bitcast(encoded[1], cl.uint8)
        decoded = cl.convert_ue8m0x2_to_bf16x2(encoded)
        out[0] = cl.float32(decoded[0])
        out[1] = cl.float32(decoded[1])

    # Both inputs lie between consecutive powers of two.
    inp = torch.tensor([0.75, 1.5]).cuda(0)
    out = torch.empty_like(inp)
    codes = torch.empty(2, dtype=torch.uint8).cuda(0)
    cl.launch(torch.cuda.current_stream(), (1,), (1,), kernel, (inp, out, codes))
    assert codes.tolist() == expected_codes
    torch.testing.assert_close(out, torch.tensor(expected_values).cuda(0))


@pytest.mark.parametrize(
    "narrow,source_dtype,opcode",
    [
        (cl.convert_f32x2_to_s2f6x2, cl.float32, "cvt.rz.satfinite.s2f6x2.f32"),
        (cl.convert_bf16x2_to_s2f6x2, cl.bfloat16, "cvt.rz.satfinite.s2f6x2.bf16x2"),
    ],
)
def test_s2f6_narrow_instruction(narrow, source_dtype, opcode):
    require_toolchain()

    def kernel(inp, out):
        source = cl.Vector(source_dtype(inp[0]), source_dtype(inp[1]))
        result = narrow(source, rounding_mode=cl.RoundingMode.RZ)
        out[0] = cl.int64(result.reinterpret_as_scalar(cl.uint16))

    compile_kernel(kernel, SIGNATURE, assert_in_ptx=opcode + " ", **TARGET_SM107)


def test_s2f6_widen_instruction():
    require_toolchain()

    def kernel(inp, out):
        source = cl.Vector(
            cl.bitcast(cl.uint8(inp[0]), cl.fixed8_s2f6),
            cl.bitcast(cl.uint8(inp[1]), cl.fixed8_s2f6),
        )
        result = cl.convert_s2f6x2_to_bf16x2(source, saturation_mode=cl.SaturationMode.SATFINITE)
        out[0] = cl.int64(result.reinterpret_as_scalar(cl.uint32))

    compile_kernel(
        kernel, SIGNATURE, assert_in_ptx="cvt.rn.satfinite.bf16x2.s2f6x2 ", **TARGET_SM107
    )


@pytest.mark.parametrize(
    "narrow,source_dtype,source_suffix",
    [
        (cl.convert_f32x2_to_s2f6x2_scaled, cl.float32, "f32"),
        (cl.convert_bf16x2_to_s2f6x2_scaled, cl.bfloat16, "bf16x2"),
    ],
)
@pytest.mark.parametrize("rounding_mode", [cl.RoundingMode.RN, cl.RoundingMode.RZ])
def test_s2f6_scaled_compile(narrow, source_dtype, source_suffix, rounding_mode):

    def kernel(inp, out):
        a = cl.Vector(source_dtype(inp[0]), source_dtype(inp[1]))
        scales = cl.Vector(
            cl.bitcast(cl.uint8(126), cl.float8_e8m0fnu),
            cl.bitcast(cl.uint8(128), cl.float8_e8m0fnu),
        )
        v = narrow(a, scale=scales, rounding_mode=rounding_mode, relu=True)
        r = cl.convert_s2f6x2_to_bf16x2_scaled(
            v, scale=scales, saturation_mode=cl.SaturationMode.SATFINITE, relu=True
        )
        out[0] = cl.int64(r[0])

    rounding = rounding_mode.name.lower()
    compile_kernel(
        kernel, SIGNATURE,
        assert_in_ptx=(
            f"cvt.{rounding}.satfinite.relu.scaled::n2::ue8m0.s2f6x2.{source_suffix} ",
            "cvt.rn.satfinite.relu.scaled::n2::ue8m0.bf16x2.s2f6x2 ",
        ),
        **TARGET_SM107,
    )


@require_blackwell_or_newer()
def test_s2f6_scaled_values():
    @cl.kernel
    def kernel(inp, out, codes):
        # UE8M0 codes 126 and 128 represent 0.5 and 2.0.
        scales = cl.Vector(
            cl.bitcast(cl.uint8(126), cl.float8_e8m0fnu),
            cl.bitcast(cl.uint8(128), cl.float8_e8m0fnu),
        )
        encoded = cl.convert_f32x2_to_s2f6x2_scaled(
            cl.Vector(inp[0], inp[1]), scale=scales
        )
        codes[0] = cl.bitcast(encoded[0], cl.uint8)
        codes[1] = cl.bitcast(encoded[1], cl.uint8)
        decoded = cl.convert_s2f6x2_to_bf16x2_scaled(encoded, scale=scales)
        out[0] = cl.float32(decoded[0])
        out[1] = cl.float32(decoded[1])

    inp = torch.tensor([0.25, 0.5]).cuda(0)
    out = torch.empty_like(inp)
    codes = torch.empty(2, dtype=torch.uint8).cuda(0)
    cl.launch(torch.cuda.current_stream(), (1,), (1,), kernel, (inp, out, codes))
    # Divide by the respective scales, then multiply by 64 for S2F6 encoding:
    # (0.25 / 0.5) * 64 = 32; (0.5 / 2.0) * 64 = 16.
    assert codes.tolist() == [32, 16]
    torch.testing.assert_close(out, inp)


@pytest.mark.parametrize(
    "narrow,source_dtype,opcode",
    [
        (cl.convert_f32x2_to_ue5m3x2, cl.float32, "cvt.rp.satfinite.ue5m3x2.f32"),
        (cl.convert_f16x2_to_ue5m3x2, cl.float16, "cvt.rp.satfinite.ue5m3x2.f16x2"),
        (cl.convert_bf16x2_to_ue5m3x2, cl.bfloat16, "cvt.rp.satfinite.ue5m3x2.bf16x2"),
    ],
)
def test_ue5m3_narrow_instruction(narrow, source_dtype, opcode):
    require_toolchain()

    def kernel(inp, out):
        source = cl.Vector(source_dtype(inp[0]), source_dtype(inp[1]))
        result = narrow(
            source, rounding_mode=cl.RoundingMode.RP, saturation_mode=cl.SaturationMode.SATFINITE
        )
        out[0] = cl.int64(result.reinterpret_as_scalar(cl.uint16))

    compile_kernel(kernel, SIGNATURE, assert_in_ptx=opcode + " ", **TARGET_SM107)


@pytest.mark.parametrize(
    "narrow,source_dtype,opcode",
    [
        (cl.convert_f32x2_to_ue5m3x2_scaled, cl.float32,
         "cvt.rz.satfinite.scaled::n1::ue8m0.ue5m3x2.f32"),
        (cl.convert_f16x2_to_ue5m3x2_scaled, cl.float16,
         "cvt.rz.satfinite.scaled::n1::ue8m0.ue5m3x2.f16x2"),
        (cl.convert_bf16x2_to_ue5m3x2_scaled, cl.bfloat16,
         "cvt.rz.satfinite.scaled::n1::ue8m0.ue5m3x2.bf16x2"),
    ],
)
def test_scaled_ue5m3_narrow_instruction(narrow, source_dtype, opcode):
    require_toolchain()

    def kernel(inp, out):
        source = cl.Vector(source_dtype(inp[0]), source_dtype(inp[1]))
        scale = cl.bitcast(cl.uint8(inp[2]), cl.float8_e8m0fnu)
        result = narrow(
            source, scale=scale, rounding_mode=cl.RoundingMode.RZ,
            saturation_mode=cl.SaturationMode.SATFINITE,
        )
        out[0] = cl.int64(result.reinterpret_as_scalar(cl.uint16))

    compile_kernel(kernel, SIGNATURE, assert_in_ptx=opcode + " ", **TARGET_SM107)


def test_ue5m3_f16_widen_instruction():
    require_toolchain()

    def kernel(inp, out):
        source = cl.Vector(
            cl.bitcast(cl.uint8(inp[0]), cl.float8_ue5m3),
            cl.bitcast(cl.uint8(inp[1]), cl.float8_ue5m3),
        )
        result = cl.convert_ue5m3x2_to_f16x2(source)
        out[0] = cl.int64(result.reinterpret_as_scalar(cl.uint32))

    compile_kernel(kernel, SIGNATURE, assert_in_ptx="cvt.rn.f16x2.ue5m3x2 ", **TARGET_SM107)


def test_ue5m3_bf16_widen_instruction():
    require_toolchain()

    def kernel(inp, out):
        source = cl.Vector(
            cl.bitcast(cl.uint8(inp[0]), cl.float8_ue5m3),
            cl.bitcast(cl.uint8(inp[1]), cl.float8_ue5m3),
        )
        result = cl.convert_ue5m3x2_to_bf16x2(source, saturation_mode=cl.SaturationMode.SATFINITE)
        out[0] = cl.int64(result.reinterpret_as_scalar(cl.uint32))

    compile_kernel(
        kernel, SIGNATURE, assert_in_ptx="cvt.rn.satfinite.bf16x2.ue5m3x2 ", **TARGET_SM107
    )


def test_scaled_ue5m3_widen_instruction():
    require_toolchain()

    def kernel(inp, out):
        source = cl.Vector(
            cl.bitcast(cl.uint8(inp[0]), cl.float8_ue5m3),
            cl.bitcast(cl.uint8(inp[1]), cl.float8_ue5m3),
        )
        scales = cl.Vector(
            cl.bitcast(cl.uint8(inp[2]), cl.float8_e8m0fnu),
            cl.bitcast(cl.uint8(inp[3]), cl.float8_e8m0fnu),
        )
        result = cl.convert_ue5m3x2_to_bf16x2_scaled(
            source, scale=scales, saturation_mode=cl.SaturationMode.SATFINITE
        )
        out[0] = cl.int64(result.reinterpret_as_scalar(cl.uint32))

    compile_kernel(
        kernel, SIGNATURE, assert_in_ptx="cvt.rn.satfinite.scaled::n2::ue8m0.bf16x2.ue5m3x2 ",
        **TARGET_SM107,
    )


# Stochastic conversions


@pytest.mark.parametrize(
    "narrow,widen,dtype",
    [
        (cl.convert_f32x4_to_f8x4_stochastic, cl.convert_f8x2_to_f16x2, cl.float8_e4m3fn),
        (cl.convert_f32x4_to_f8x4_stochastic, cl.convert_f8x2_to_f16x2, cl.float8_e5m2),
        (cl.convert_f32x4_to_f4x4_stochastic, cl.convert_f4x2_to_f16x2, cl.float4_e2m1fn_x2),
    ],
)
@require_stochastic_conversion()
def test_stochastic_x4_lane_order(narrow, widen, dtype):

    @cl.kernel
    def kernel(inp, out):
        result = narrow(cl.Vector(inp[0], inp[1], inp[2], inp[3]), dtype, random_bits=cl.uint32(0))
        result_dtype = result.dtype
        result_length = result.element_count
        cl.static_assert(result_dtype == dtype)
        if dtype == cl.float4_e2m1fn_x2:
            cl.static_assert(result_length == 2)
            low = widen(result[0])
            high = widen(result[1])
        else:
            cl.static_assert(result_length == 4)
            low = widen(cl.Vector(result[0], result[1]))
            high = widen(cl.Vector(result[2], result[3]))
        out[0] = cl.int64(low[0])
        out[1] = cl.int64(low[1])
        out[2] = cl.int64(high[0])
        out[3] = cl.int64(high[1])

    inp = torch.tensor([1.0, 2.0, -1.0, -2.0]).cuda(0)
    out = torch.empty(4, dtype=torch.int64).cuda(0)
    cl.launch(torch.cuda.current_stream(), (1,), (1,), kernel, (inp, out))
    assert out.tolist() == [1, 2, -1, -2]
    compile_kernel(kernel, SIGNATURE, assert_in_ptx="cvt.rs.satfinite", **TARGET)


@pytest.mark.parametrize(
    "convert_pair,suffix",
    [(cl.convert_f32x2_to_f16x2_stochastic, "f16x2"),
     (cl.convert_f32x2_to_bf16x2_stochastic, "bf16x2")],
)
@pytest.mark.parametrize("saturation_mode", [cl.SaturationMode.NONE, cl.SaturationMode.SATFINITE])
@pytest.mark.parametrize("relu", [False, True])
def test_stochastic_half_instruction(convert_pair, suffix, saturation_mode, relu):
    def kernel(inp, out):
        result = convert_pair(
            cl.Vector(inp[0], inp[1]), random_bits=cl.uint32(0),
            saturation_mode=saturation_mode, relu=relu,
        )
        out[0] = cl.int64(result.reinterpret_as_scalar(cl.uint32))

    saturation = ".satfinite" if saturation_mode == cl.SaturationMode.SATFINITE else ""
    opcode = f"cvt.rs{'.relu' if relu else ''}{saturation}.{suffix}.f32"
    compile_kernel(kernel, SIGNATURE, assert_in_ptx=opcode + " ", **TARGET)


@require_stochastic_conversion()
def test_stochastic_half_lane_order():
    @cl.kernel
    def kernel(inp, out):
        result = cl.convert_f32x2_to_f16x2_stochastic(
            cl.Vector(inp[0], inp[1]), random_bits=cl.uint32(0)
        )
        out[0] = cl.float32(result[0])
        out[1] = cl.float32(result[1])

    inp = torch.tensor([-1.0, 2.0]).cuda(0)
    out = torch.empty_like(inp)
    cl.launch(torch.cuda.current_stream(), (1,), (1,), kernel, (inp, out))
    torch.testing.assert_close(out, inp)


@require_stochastic_conversion()
def test_stochastic_random_bits_operand():
    @cl.kernel
    def kernel(inp, out):
        values = cl.Vector(inp[0], inp[1], inp[2], inp[3])
        zeros = cl.convert_f32x4_to_f4x4_stochastic(
            values, cl.float4_e2m1fn_x2, random_bits=cl.uint32(0)
        )
        ones = cl.convert_f32x4_to_f4x4_stochastic(
            values, cl.float4_e2m1fn_x2, random_bits=cl.uint32(0xFFFFFFFF)
        )
        out[0] = zeros.reinterpret_as_scalar(cl.uint16)
        out[1] = ones.reinterpret_as_scalar(cl.uint16)

    # One operand-forwarding check: 1.25 lies between FP4 values 1.0 (code 2)
    # and 1.5 (code 3). The two random operands must reach the instruction.
    inp = torch.full((4,), 1.25).cuda(0)
    out = torch.empty(2, dtype=torch.int64).cuda(0)
    cl.launch(torch.cuda.current_stream(), (1,), (1,), kernel, (inp, out))
    assert sorted(out.tolist()) == [0x2222, 0x3333]


# Invalid arguments and unsupported targets


@pytest.mark.parametrize(
    "case,message",
    [
        ("missing_rounding", "explicit rounding"),
        ("saturation_bool", "SaturationMode"),
        ("saturation_finite_int", "satfinite/relu require"),
        ("wrong_rounding", "Unsupported conversion rounding"),
        ("ftz", "flush_to_zero=True requires"),
        ("tf32_source", "only supported as a conversion destination"),
        ("wrong_format", "Expected an FP8 format"),
        ("wrong_operand", "requires vector of float32"),
        ("packed_rounding", "Unsupported conversion rounding"),
        ("packed_sat", "NONE or SATFINITE"),
    ],
)
def test_invalid_conversion(case, message):
    def kernel(inp, out):
        if case == "missing_rounding":
            cl.convert(inp[0], dtype=cl.int32)
        elif case == "saturation_bool":
            cl.convert(inp[0], cl.float16, rounding_mode=cl.RoundingMode.RN, saturation_mode=True)
        elif case == "saturation_finite_int":
            cl.convert(cl.int32(1), cl.int8, saturation_mode=cl.SaturationMode.SATFINITE)
        elif case == "wrong_rounding":
            cl.convert(inp[0], dtype=cl.int32, rounding_mode=cl.RoundingMode.RA)
        elif case == "ftz":
            cl.convert(cl.int32(1), dtype=cl.int64, flush_to_zero=True)
        elif case == "tf32_source":
            cl.convert(cl.bitcast(cl.uint32(1), cl.tfloat32), dtype=cl.float32)
        elif case == "wrong_format":
            cl.convert_f32x2_to_f8x2(cl.Vector(inp[0], inp[1]), cl.float16)
        elif case == "wrong_operand":
            cl.convert_f32x2_to_f16x2(cl.Vector(cl.int32(inp[0]), cl.int32(inp[1])))
        elif case == "packed_rounding":
            cl.convert_f32x2_to_f8x2(
                cl.Vector(inp[0], inp[1]), cl.float8_e4m3fn, rounding_mode=cl.RoundingMode.RM
            )
        elif case == "packed_sat":
            cl.convert_f32x2_to_f16x2(
                cl.Vector(inp[0], inp[1]), saturation_mode=cl.SaturationMode.SAT
            )

    compile_kernel(
        kernel,
        SIGNATURE,
        raises=pytest.raises((InvalidValueError, TypeCheckingError), match=message),
        **TARGET,
    )


@pytest.mark.parametrize(
    "case,message",
    [
        ("scalar", "Expected a vector"),
        ("length", "vector of length 2"),
        ("half_dtype", "vector of float16"),
        ("widen_dtype", "Expected an FP8 conversion operand"),
    ],
)
def test_invalid_vector_conversion(case, message):
    def kernel(inp, out):
        if case == "scalar":
            cl.convert_f32x2_to_f16x2(inp[0])
        elif case == "length":
            cl.convert_f32x2_to_f16x2(cl.Vector(inp[0]))
        elif case == "half_dtype":
            cl.convert_f16x2_to_f8x2(cl.Vector(inp[0], inp[1]), cl.float8_e4m3fn)
        else:
            cl.convert_f8x2_to_f16x2(cl.Vector(inp[0], inp[1]))

    compile_kernel(
        kernel,
        SIGNATURE,
        raises=pytest.raises((InvalidValueError, TypeCheckingError), match=message),
        **TARGET,
    )


@pytest.mark.parametrize("source,target", [(cl.bool_, cl.float32), (cl.float32, cl.bool_)])
def test_unsupported_scalar_dtype(source, target):
    def kernel(inp, out):
        cl.convert(source(inp[0]), dtype=target)

    compile_kernel(
        kernel,
        SIGNATURE,
        raises=pytest.raises(TypeCheckingError, match="Unsupported scalar conversion"),
        **TARGET,
    )


@pytest.mark.parametrize("dtype", [cl.int32, cl.float32])
@pytest.mark.parametrize("mode", [None, cl.RoundingMode.RN])
def test_convert_rejects_same_dtype(dtype, mode):
    def kernel(inp, out):
        cl.convert(dtype(inp[0]), dtype, rounding_mode=mode)

    compile_kernel(
        kernel, SIGNATURE,
        raises=pytest.raises(InvalidValueError, match="different source and destination dtypes"),
        **TARGET,
    )


def test_stochastic_rejects_sm120():
    def kernel(inp, out):
        cl.convert_f32x4_to_f8x4_stochastic(
            cl.Vector(inp[0], inp[1], inp[2], inp[3]), cl.float8_e4m3fn, random_bits=cl.uint32(0)
        )

    compile_kernel(
        kernel,
        SIGNATURE,
        gpu_name="sm_120a",
        arch="compute_120a",
        raises=pytest.raises(UnsupportedFeatureError, match="stochastic conversions"),
    )


@pytest.mark.parametrize(
    "narrow,dtype",
    [(cl.convert_f32x2_to_f8x2, cl.float8_e4m3fn),
     (cl.convert_f32x2_to_f4x2, cl.float4_e2m1fn_x2)],
)
def test_packed_rz_rejects_older_target(narrow, dtype):

    def kernel(inp, out):
        narrow(cl.Vector(inp[0], inp[1]), dtype, rounding_mode=cl.RoundingMode.RZ)

    compile_kernel(
        kernel, SIGNATURE, **TARGET, raises=pytest.raises(UnsupportedFeatureError, match="PTX 9.4")
    )
