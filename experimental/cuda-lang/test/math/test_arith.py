# SPDX-FileCopyrightText: Copyright (c) <2026> NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

import re

import pytest
import torch

import cuda.lang as cl
import cuda.lang._datatype as datatype
from cuda.lang._exception import TypeCheckingError
from cuda.lang.compilation import KernelSignature

from .cuda_reference import binary_reference_source, ternary_reference_source, run_reference
from ..util import compile_kernel

_DTYPES = (cl.float16, cl.bfloat16, cl.float32, cl.float64)
_MODES = (cl.RoundingMode.RN, cl.RoundingMode.RZ, cl.RoundingMode.RM, cl.RoundingMode.RP)
_SUFFIX = {cl.RoundingMode.RN: "rn", cl.RoundingMode.RZ: "rz",
           cl.RoundingMode.RM: "rd", cl.RoundingMode.RP: "ru"}


def _flush(x):
    tiny = torch.finfo(x.dtype).tiny
    return torch.where(x.abs() < tiny, torch.copysign(torch.zeros_like(x), x), x)


def _check_binary(operation, dtype, mode, expression, compile_cuda, *, ftz=False,
                  saturation=cl.SaturationMode.NONE):
    @cl.kernel
    def kernel(x, y, output):
        i = cl.thread_index(0)
        output[i] = operation(x[i], y[i], rounding_mode=mode, flush_to_zero=ftz,
                              saturation_mode=saturation)

    torch_dtype = datatype.to_torch_dtype(dtype)
    limits = torch.finfo(torch_dtype)
    eps = limits.eps
    x = torch.tensor([1 + eps, 1, -1, 0.0, -0.0, limits.max, limits.max,
                      limits.tiny, limits.tiny / 2, float("inf"), float("nan")],
                     dtype=torch_dtype, device="cuda")
    y = torch.tensor([1 - eps, eps / 2, -eps / 2, -0.0, 2, 2, -limits.max,
                      -limits.tiny / 2, 0.5, -float("inf"), 1],
                     dtype=torch_dtype, device="cuda")
    output = torch.empty_like(x)
    reference = compile_cuda(binary_reference_source(dtype, expression))
    stream = torch.cuda.current_stream()
    expected = run_reference(stream, reference, *(_flush(v) if ftz else v for v in (x, y)))
    if ftz:
        expected = _flush(expected)
    cl.launch(stream, (1,), (x.numel(),), kernel, (x, y, output))
    # Reference compatibility is exact, including rounding, SAT/NaNs and signed zeros.
    torch.testing.assert_close(output, expected, rtol=0, atol=0, equal_nan=True)
    zeros = expected == 0
    assert torch.equal(torch.signbit(output[zeros]), torch.signbit(expected[zeros]))


@pytest.mark.parametrize("dtype", _DTYPES, ids=str)
@pytest.mark.parametrize("mode", _MODES, ids=str)
def test_add(dtype, mode, compile_cuda):
    direction = _SUFFIX[mode]
    if dtype in (cl.float16, cl.bfloat16) and mode == cl.RoundingMode.RN:
        expression = "__hadd(x, y)"
    elif dtype == cl.float16:
        expression = (f"__float2half_{direction}("
                      f"__fadd_{direction}(__half2float(x), __half2float(y)))")
    elif dtype == cl.bfloat16:
        expression = (f"__float2bfloat16_{direction}("
                      f"__fadd_{direction}(__bfloat162float(x), __bfloat162float(y)))")
    elif dtype == cl.float32:
        expression = f"__fadd_{direction}(x, y)"
    else:
        expression = f"__dadd_{direction}(x, y)"
    _check_binary(cl.add, dtype, mode, expression, compile_cuda)


@pytest.mark.parametrize("dtype", _DTYPES, ids=str)
@pytest.mark.parametrize("mode", _MODES, ids=str)
def test_sub(dtype, mode, compile_cuda):
    direction = _SUFFIX[mode]
    if dtype in (cl.float16, cl.bfloat16) and mode == cl.RoundingMode.RN:
        expression = "__hsub(x, y)"
    elif dtype == cl.float16:
        expression = (f"__float2half_{direction}("
                      f"__fsub_{direction}(__half2float(x), __half2float(y)))")
    elif dtype == cl.bfloat16:
        expression = (f"__float2bfloat16_{direction}("
                      f"__fsub_{direction}(__bfloat162float(x), __bfloat162float(y)))")
    elif dtype == cl.float32:
        expression = f"__fsub_{direction}(x, y)"
    else:
        expression = f"__dsub_{direction}(x, y)"
    _check_binary(cl.sub, dtype, mode, expression, compile_cuda)


@pytest.mark.parametrize("dtype", _DTYPES, ids=str)
@pytest.mark.parametrize("mode", _MODES, ids=str)
def test_mul(dtype, mode, compile_cuda):
    direction = _SUFFIX[mode]
    if dtype in (cl.float16, cl.bfloat16) and mode == cl.RoundingMode.RN:
        expression = "__hmul(x, y)"
    elif dtype == cl.float16:
        expression = (f"__float2half_{direction}("
                      f"__fmul_{direction}(__half2float(x), __half2float(y)))")
    elif dtype == cl.bfloat16:
        expression = (f"__float2bfloat16_{direction}("
                      f"__fmul_{direction}(__bfloat162float(x), __bfloat162float(y)))")
    elif dtype == cl.float32:
        expression = f"__fmul_{direction}(x, y)"
    else:
        expression = f"__dmul_{direction}(x, y)"
    _check_binary(cl.mul, dtype, mode, expression, compile_cuda)


def _check_fma(dtype, mode, expression, compile_cuda, *, ftz=False,
               saturation=cl.SaturationMode.NONE, relu=False):
    @cl.kernel
    def kernel(x, y, z, output):
        i = cl.thread_index(0)
        output[i] = cl.fma(x[i], y[i], z[i], rounding_mode=mode, flush_to_zero=ftz,
                           saturation_mode=saturation, relu=relu)

    torch_dtype = datatype.to_torch_dtype(dtype)
    limits = torch.finfo(torch_dtype)
    eps, delta = limits.eps, 32 * limits.eps
    # The first FP16 triple is just below a half midpoint: widening to f32 FMA
    # then RN narrowing double-rounds to the wrong half. RN must remain native.
    triples = [(1 + eps, (1 - eps) * eps / 2, 1 + eps),
               (32 + delta, 32 - delta, -1024), (0.0, -1.0, -0.0),
               (float("nan"), 1, 0), (float("inf"), 0, 1),
               (limits.tiny / 2, 1, -limits.tiny / 2), (limits.max, 2, -limits.max),
               (-0.5, 1, 0), (0.25, 1, 0), (2, 1, 0)]
    inputs = tuple(torch.tensor(values, dtype=torch_dtype, device="cuda")
                   for values in zip(*triples))
    output = torch.empty_like(inputs[0])
    reference = compile_cuda(ternary_reference_source(dtype, expression))
    stream = torch.cuda.current_stream()
    expected = run_reference(stream, reference, *(_flush(v) if ftz else v for v in inputs))
    if ftz:
        expected = _flush(expected)
    cl.launch(stream, (1,), (output.numel(),), kernel, (*inputs, output))
    torch.testing.assert_close(output, expected, rtol=0, atol=0, equal_nan=True)
    zeros = expected == 0
    assert torch.equal(torch.signbit(output[zeros]), torch.signbit(expected[zeros]))


@pytest.mark.parametrize("dtype", _DTYPES, ids=str)
@pytest.mark.parametrize("mode", _MODES, ids=str)
def test_fma(dtype, mode, compile_cuda):
    direction = _SUFFIX[mode]
    if dtype in (cl.float16, cl.bfloat16) and mode == cl.RoundingMode.RN:
        expression = "__hfma(x, y, z)"
    elif dtype == cl.float16:
        expression = (f"__float2half_{direction}("
                      f"__fmaf_{direction}(__half2float(x), __half2float(y), __half2float(z)))")
    elif dtype == cl.bfloat16:
        expression = (f"__float2bfloat16_{direction}(__fmaf_{direction}("
                      "__bfloat162float(x), __bfloat162float(y), __bfloat162float(z)))")
    elif dtype == cl.float32:
        expression = f"__fmaf_{direction}(x, y, z)"
    else:
        expression = f"__fma_{direction}(x, y, z)"
    _check_fma(dtype, mode, expression, compile_cuda)


@pytest.mark.parametrize("operation", [cl.add, cl.sub, cl.mul])
@pytest.mark.parametrize("dtype", [cl.float16, cl.float32], ids=str)
def test_arithmetic_ftz(operation, dtype, compile_cuda):
    name = operation.__name__
    expression = f"__h{name}(x, y)" if dtype == cl.float16 else f"__f{name}_rn(x, y)"
    _check_binary(operation, dtype, cl.RoundingMode.RN, expression, compile_cuda, ftz=True)


@pytest.mark.parametrize("dtype", [cl.float16, cl.float32], ids=str)
def test_fma_ftz(dtype, compile_cuda):
    expression = "__hfma(x, y, z)" if dtype == cl.float16 else "__fmaf_rn(x, y, z)"
    _check_fma(dtype, cl.RoundingMode.RN, expression, compile_cuda, ftz=True)


@pytest.mark.parametrize("operation", [cl.add, cl.sub, cl.mul])
@pytest.mark.parametrize("ftz", [False, True])
@pytest.mark.parametrize("dtype,mode", [(cl.float16, cl.RoundingMode.RN)] +
                         [(cl.float32, mode) for mode in _MODES])
def test_arithmetic_sat(operation, dtype, mode, ftz, compile_cuda):
    name, direction = operation.__name__, _SUFFIX[mode]
    if dtype == cl.float16:
        expression = f"__h{name}_sat(x, y)"
    else:
        expression = f"__saturatef(__f{name}_{direction}(x, y))"
    _check_binary(operation, dtype, mode, expression, compile_cuda,
                  ftz=ftz, saturation=cl.SaturationMode.SAT)


@pytest.mark.parametrize("ftz", [False, True])
@pytest.mark.parametrize("dtype,mode", [(cl.float16, cl.RoundingMode.RN)] +
                         [(cl.float32, mode) for mode in _MODES])
def test_fma_sat(dtype, mode, ftz, compile_cuda):
    if dtype == cl.float16:
        expression = "__hfma_sat(x, y, z)"
    else:
        expression = f"__saturatef(__fmaf_{_SUFFIX[mode]}(x, y, z))"
    _check_fma(dtype, mode, expression, compile_cuda, ftz=ftz, saturation=cl.SaturationMode.SAT)


@pytest.mark.parametrize("dtype,ftz", [
    (cl.float16, False), (cl.float16, True), (cl.bfloat16, False),
])
def test_fma_relu(dtype, ftz, compile_cuda):
    expression = "__hfma_relu(x, y, z)"
    _check_fma(dtype, cl.RoundingMode.RN, expression, compile_cuda, ftz=ftz, relu=True)


@pytest.mark.parametrize("operation,dtype,arch,expected_ptx", [
    (cl.add, cl.float16, 75, "add.f16x2"),
    (cl.sub, cl.float16, 75, "sub.f16x2"),
    (cl.mul, cl.float16, 75, "mul.f16x2"),
    (cl.fma, cl.float16, 75, "fma.rn.f16x2"),
    (cl.add, cl.bfloat16, 90, "add.bf16x2"),
    (cl.sub, cl.bfloat16, 90, "sub.bf16x2"),
    (cl.mul, cl.bfloat16, 90, "mul.bf16x2"),
    (cl.fma, cl.bfloat16, 80, "fma.rn.bf16x2"),
])
@pytest.mark.parametrize("length", (2, 3, 4))
def test_arithmetic_half_packed(operation, dtype, arch, expected_ptx, length):
    is_fma = operation is cl.fma

    @cl.kernel
    def kernel(x, y, output):
        a, b = x.pointer().load(count=length), y.pointer().load(count=length)
        if is_fma:
            result = operation(a, b, a)
        else:
            result = operation(a, b)
        output.pointer().store(result)

    torch_dtype = datatype.to_torch_dtype(dtype)
    x = torch.tensor([0.5, 1, 2, -0.5][:length], dtype=torch_dtype, device="cuda")
    y = torch.tensor([0.25, 0.5, -0.5, 0.25][:length], dtype=torch_dtype, device="cuda")
    output = torch.empty_like(x)
    signature = KernelSignature.from_kernel_args(kernel, (x, y, output))
    compile_kernel(kernel, signature, arch=f"compute_{arch}", gpu_name=f"sm_{arch}",
                   filecheck_ptx=f"CHECK-COUNT-{length // 2}: {expected_ptx}")
    major, minor = torch.cuda.get_device_capability()
    if major * 10 + minor < arch:
        pytest.skip(f"PTX checked; runtime requires SM{arch}+")
    cl.launch(torch.cuda.current_stream(), (1,), (1,), kernel, (x, y, output))
    a, b = x.to(torch.float64), y.to(torch.float64)
    expected = (a * b + a if operation is cl.fma else a + b if operation is cl.add
                else a - b if operation is cl.sub else a * b)
    torch.testing.assert_close(output, expected.to(torch_dtype), rtol=0, atol=0)


@pytest.mark.parametrize("ftz", [False, True])
def test_mul_f32_packed(ftz):
    def kernel(x, output):
        a = x.pointer().load(count=4)
        output.pointer().store(cl.mul(a, a, flush_to_zero=ftz))

    from ..util import make_symbolic_tensor
    x = make_symbolic_tensor([4], cl.float32)
    expected_ptx = f"mul.rn{'.ftz' if ftz else ''}.f32x2"
    compile_kernel(kernel, KernelSignature([x, x]), arch="compute_100a", gpu_name="sm_100a",
                   assert_in_ptx=expected_ptx)


@pytest.mark.parametrize("arch,length,ftz,expected_ptx", [
    ("100a", 2, False, "fma.rn.f32x2"),
    ("100a", 4, False, "fma.rn.f32x2"),
    ("100a", 8, False, "fma.rn.f32x2"),
    ("100a", 4, True, "fma.rn.ftz.f32x2"),
    ("90", 4, False, "fma.rn.f32"),
    ("100a", 3, False, "fma.rn.f32"),
])
def test_fma_f32_target_lowering(arch, length, ftz, expected_ptx):
    def kernel():
        values = cl.shared_array(length * 2, cl.float32)
        vector = values.pointer().load(count=length * 2)[length:]
        result = cl.fma(vector, cl.float32(2.0), cl.float32(1.0), flush_to_zero=ftz)
        cl.static_assert(result.dtype == cl.float32)
        values.pointer().store(result)

    packed = expected_ptx.endswith("f32x2")
    count = length // 2 if packed else length
    # Even FP32 vectors pack on SM100+; an older PTX target or odd width uses scalars.
    compile_kernel(kernel, arch=f"compute_{arch}", gpu_name="sm_100a",
                   filecheck_ptx=f"CHECK-COUNT-{count}: {expected_ptx}",
                   assert_not_in_ptx=None if packed else "f32x2")


@pytest.mark.parametrize("dtype", [cl.float16, cl.bfloat16], ids=str)
@pytest.mark.parametrize("relu", [False, True])
def test_fma_oob_packed(dtype, relu):
    from ..util import make_symbolic_tensor

    def kernel(x, output):
        a = x.pointer().load(count=2)
        output.pointer().store(cl.fma(a, a, a, oob=True, relu=relu))

    x = make_symbolic_tensor([2], dtype)
    ptx_type = "f16x2" if dtype == cl.float16 else "bf16x2"
    expected_ptx = f"fma.rn.oob{'.relu' if relu else ''}.{ptx_type}"
    compile_kernel(kernel, KernelSignature([x, x]), arch="compute_90", gpu_name="sm_90",
                   assert_in_ptx=expected_ptx)


@pytest.mark.parametrize("operation", [cl.add, cl.sub, cl.mul])
def test_arithmetic_integer_defaults(operation):
    @cl.kernel
    def kernel(x, y, output):
        i = cl.thread_index(0)
        output[i] = operation(x[i], y[i])

    x = torch.tensor([1, -2, 3], dtype=torch.int32, device="cuda")
    y = torch.tensor([2, 3, -4], dtype=torch.int32, device="cuda")
    output = torch.empty_like(x)
    cl.launch(torch.cuda.current_stream(), (1,), (3,), kernel, (x, y, output))
    expected = x + y if operation is cl.add else x - y if operation is cl.sub else x * y
    torch.testing.assert_close(output, expected, rtol=0, atol=0)


@pytest.mark.parametrize("operation", [cl.add, cl.sub, cl.mul, cl.fma])
@pytest.mark.parametrize("dtype,mode,ftz,sat,message", [
    (cl.float32, cl.RoundingMode.RN, False, cl.SaturationMode.SATFINITE,
     "does not support saturation_mode=SATFINITE"),
    (cl.bfloat16, cl.RoundingMode.RN, True, cl.SaturationMode.NONE,
     "requires flush_to_zero=False and saturation_mode=NONE"),
    (cl.float64, cl.RoundingMode.RN, False, cl.SaturationMode.SAT,
     "requires flush_to_zero=False and saturation_mode=NONE"),
    (cl.float16, cl.RoundingMode.RZ, True, cl.SaturationMode.NONE,
     "directed half rounding requires"),
])
def test_arithmetic_reject(operation, dtype, mode, ftz, sat, message):
    is_fma = operation is cl.fma

    def kernel():
        data = cl.shared_array(1, dtype)
        if is_fma:
            data[0] = operation(data[0], data[0], data[0], rounding_mode=mode,
                                flush_to_zero=ftz, saturation_mode=sat)
        else:
            data[0] = operation(data[0], data[0], rounding_mode=mode,
                                flush_to_zero=ftz, saturation_mode=sat)

    compile_kernel(kernel, raises=pytest.raises(TypeCheckingError, match=re.escape(message)))


@pytest.mark.parametrize("dtype,options,message", [
    (cl.float32, {"relu": True}, "relu/oob require float16 or bfloat16 operands"),
    (cl.float16, {"relu": True, "saturation_mode": cl.SaturationMode.SAT},
     "SAT cannot be combined with relu or oob"),
    (cl.float16, {"oob": True, "flush_to_zero": True}, "oob=True requires flush_to_zero=False"),
    (cl.float16, {"rounding_mode": cl.RoundingMode.RZ, "relu": True},
     "directed half rounding requires"),
])
def test_fma_reject(dtype, options, message):
    mode = options.get("rounding_mode", cl.RoundingMode.RN)
    ftz = options.get("flush_to_zero", False)
    saturation = options.get("saturation_mode", cl.SaturationMode.NONE)
    relu, oob = options.get("relu", False), options.get("oob", False)

    def kernel():
        data = cl.shared_array(1, dtype)
        data[0] = cl.fma(data[0], data[0], data[0], rounding_mode=mode,
                         flush_to_zero=ftz, saturation_mode=saturation, relu=relu, oob=oob)

    compile_kernel(kernel, raises=pytest.raises(TypeCheckingError, match=re.escape(message)))


@pytest.mark.parametrize("dtype,arch,options,message", [
    (cl.bfloat16, 70, {}, "requires SM80 or newer"),
    (cl.float16, 70, {"relu": True}, "requires SM80 or newer"),
    (cl.float16, 80, {"oob": True}, "requires SM90 or newer"),
])
def test_fma_reject_arch(dtype, arch, options, message):
    relu, oob = options.get("relu", False), options.get("oob", False)

    def kernel():
        data = cl.shared_array(1, dtype)
        data[0] = cl.fma(data[0], data[0], data[0], relu=relu, oob=oob)

    compile_kernel(kernel, arch=f"compute_{arch}", gpu_name=f"sm_{arch}",
                   raises=pytest.raises(TypeCheckingError, match=re.escape(message)))


@pytest.mark.parametrize("operation", [cl.add, cl.sub, cl.mul, cl.minimum, cl.maximum])
def test_arithmetic_non_broadcastable_vector_length(operation):
    def kernel():
        v4 = cl.Vector(cl.float32(0), cl.float32(0), cl.float32(0), cl.float32(0))
        v2 = cl.Vector(cl.float32(0), cl.float32(0))
        operation(v4, v2)

    compile_kernel(kernel, raises=pytest.raises(TypeCheckingError, match="not broadcastable"))
