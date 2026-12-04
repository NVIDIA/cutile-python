# SPDX-FileCopyrightText: Copyright (c) <2026> NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

import pickle

import torch.cuda
import pytest

import cuda.lang as cl
import cuda.lang._datatype as datatype
from cuda.tile import _cext
from cuda.lang.compilation import KernelSignature
from test.util import compile_kernel, make_symbolic_tensor


def test_tensor_map_descriptor_dtype():
    dtype = cl.tensor_map_descriptor
    assert isinstance(dtype, datatype.DType)
    assert dtype is _cext.tensor_map_descriptor
    assert dtype.name == "tensor_map_descriptor"
    assert dtype.bitwidth == 8 * _cext._TENSOR_MAP_DESCRIPTOR_BYTES
    assert not datatype.is_numeric(dtype)
    assert not cl.is_pointer_dtype(dtype)
    assert pickle.loads(pickle.dumps(dtype)) is dtype

    pointer_dtype = cl.pointer_dtype(dtype)
    assert cl.PointerInfo(pointer_dtype).pointee_dtype is dtype
    assert pickle.loads(pickle.dumps(pointer_dtype)) is pointer_dtype


@pytest.mark.parametrize("dtype", datatype.arithmetic_float_dtypes)
def test_arithmetic_float_dtype(dtype):
    assert datatype.is_numeric(dtype)
    assert datatype.is_float(dtype)
    assert datatype.is_unrestricted_float(dtype)
    assert not datatype.is_restricted_float(dtype)
    assert datatype.is_arithmetic(dtype)


@pytest.mark.parametrize("dtype", datatype.non_arithmetic_float_dtypes)
def test_non_arithmetic_float_dtype(dtype):
    assert datatype.is_numeric(dtype)
    assert datatype.is_float(dtype)
    assert datatype.is_restricted_float(dtype)
    assert not datatype.is_unrestricted_float(dtype)
    assert not datatype.is_arithmetic(dtype)


def test_dtype_of():
    @cl.kernel
    def kern(x: cl.Array):
        ptr = x.pointer()
        cl.static_assert(cl.dtype_of(ptr) == cl.pointer_dtype(cl.int32))
        ptr_dtype = cl.dtype_of(ptr)
        cl.static_assert(ptr_dtype == cl.pointer_dtype(cl.int32))
        cl.static_assert(ptr_dtype.bitwidth == 64)

        val = ptr.load()
        cl.static_assert(cl.dtype_of(val) == cl.int32)
        val_dtype = cl.dtype_of(val)
        cl.static_assert(val_dtype == cl.int32)
        cl.static_assert(val_dtype.bitwidth == 32)

        cl.static_assert(cl.dtype_of(123) == cl.int32)
        int_dtype = cl.dtype_of(123)
        cl.static_assert(int_dtype == cl.int32)

        cl.static_assert(cl.dtype_of(1.5) == cl.float32)
        float_dtype = cl.dtype_of(1.5)
        cl.static_assert(float_dtype == cl.float32)
        cl.static_assert(float_dtype.bitwidth == 32)

        vec = cl.Vector(1, 2, 3, 4, dtype=cl.int8)
        cl.static_assert(cl.dtype_of(vec) == cl.int8)
        vec_dtype = cl.dtype_of(vec)
        cl.static_assert(vec_dtype == cl.int8)
        cl.static_assert(vec_dtype.bitwidth == 8)

    x = torch.zeros(10, dtype=torch.int32, device="cuda:0")
    cl.launch(torch.cuda.current_stream(), (1,), (1,), kern, (x,))


def test_dtype_helpers_in_host_entry():
    @cl.host_entry
    def inspect(value):
        cl.static_assert(cl.dtype_of(value) == cl.int32)
        dtype = cl.pointer_dtype(cl.uint16)
        cl.static_assert(cl.is_pointer_dtype(dtype))
        cl.static_assert(cl.is_pointer_dtype(cl.opaque_pointer_dtype()))
        cl.static_assert(cl.PointerInfo(dtype).pointee_dtype == cl.uint16)

    inspect(42)


@pytest.mark.parametrize(
    "memory_space, bitwidth",
    (
        (cl.MemorySpace.GENERIC, 64),
        (cl.MemorySpace.GLOBAL, 64),
        (cl.MemorySpace.SHARED, 32),
        (cl.MemorySpace.CONSTANT, 64),
        (cl.MemorySpace.LOCAL, 64),
        (cl.MemorySpace.TENSOR, 32),
        (cl.MemorySpace.SHARED_CLUSTER, 32),
    ),
)
def test_pointer_dtype_bitwidth(memory_space, bitwidth):
    def kernel():
        p = cl.shared_array(1, cl.int8).pointer()
        p = cl.address_space_cast(p, memory_space)
        dtype = cl.dtype_of(p)
        cl.static_assert(dtype.bitwidth == bitwidth)

    compile_kernel(kernel)


@pytest.mark.xfail(
    strict=True,
    reason="dtypes not yet supported in host code",
)
@pytest.mark.parametrize("value", (False, True))
@pytest.mark.parametrize("use_operator", (False, True))
def test_bitwise_not_bool_host(value, use_operator):
    x = cl.bool_(value)
    result = ~x if use_operator else cl.bitwise_not(x)
    assert result.dtype == cl.bool_
    assert bool(result) == (not value)


_INTEGER_DTYPES = (*datatype.signed_integral_dtypes, *datatype.unsigned_integral_dtypes)
_CONVERSION_DTYPES = (cl.bool_, *_INTEGER_DTYPES, *datatype.arithmetic_float_dtypes)


@pytest.mark.parametrize("from_dtype", _CONVERSION_DTYPES, ids=str)
@pytest.mark.parametrize("to_dtype", _CONVERSION_DTYPES, ids=str)
def test_type_conversions(from_dtype, to_dtype):
    @cl.kernel
    def kernel(input, output):
        i = cl.thread_index(0)
        result = to_dtype(input[i])
        cl.static_assert(result.dtype == to_dtype)
        output[i] = result

    # Boolean inputs test numeric 0/1; 1 also distinguishes FP16/BF16 casts from bitcasts.
    inputs = torch.tensor([0, 1, 2], dtype=datatype.to_torch_dtype(from_dtype), device="cuda")
    output = torch.empty_like(inputs, dtype=datatype.to_torch_dtype(to_dtype))
    expected = inputs.cpu().to(output.dtype)
    cl.launch(torch.cuda.current_stream(), (1,), (inputs.numel(),), kernel, (inputs, output))
    torch.testing.assert_close(output.cpu(), expected, rtol=0, atol=0)


@pytest.mark.parametrize("from_dtype,to_dtype,arch,expected_ptx,forbidden_ptx", [
    (cl.float16, cl.bfloat16, 80,
     ("cvt.f32.f16", "cvt.rn.bf16.f32"), "cvt.rn.bf16.f16"),
    (cl.bfloat16, cl.float16, 80,
     ("cvt.f32.bf16", "cvt.rn.f16.f32"), "cvt.rn.f16.bf16"),
    (cl.float16, cl.bfloat16, 90,
     "cvt.rn.bf16.f16", ("cvt.f32.f16", "cvt.rn.bf16.f32")),
    (cl.bfloat16, cl.float16, 90,
     "cvt.rn.f16.bf16", ("cvt.f32.bf16", "cvt.rn.f16.f32")),
])
def test_half_conversion_target_lowering(from_dtype, to_dtype, arch, expected_ptx, forbidden_ptx):
    def kernel(input, output):
        output[0] = to_dtype(input[0])

    signature = KernelSignature([
        make_symbolic_tensor([1], from_dtype), make_symbolic_tensor([1], to_dtype),
    ])
    compile_kernel(kernel, signature, arch=f"compute_{arch}", gpu_name=f"sm_{arch}",
                   assert_in_ptx=expected_ptx, assert_not_in_ptx=forbidden_ptx)


def _check_bool_conversion(dtype, values, expected):
    @cl.kernel
    def kernel(input, output):
        i = cl.thread_index(0)
        result = bool(input[i])
        cl.static_assert(result.dtype == cl.bool_)
        output[i] = result

    inputs = torch.tensor(values, dtype=datatype.to_torch_dtype(dtype), device="cuda")
    output = torch.empty_like(inputs, dtype=torch.bool)
    cl.launch(torch.cuda.current_stream(), (1,), (inputs.numel(),), kernel, (inputs, output))
    assert output.cpu().tolist() == expected


@pytest.mark.parametrize("dtype", _INTEGER_DTYPES, ids=str)
def test_bool_from_integer(dtype):
    _check_bool_conversion(dtype, [0, 2], [False, True])


@pytest.mark.parametrize("dtype", datatype.arithmetic_float_dtypes, ids=str)
def test_bool_from_float(dtype):
    _check_bool_conversion(dtype, [0.0, -0.0, 0.5, -2.5, float("nan")],
                           [False, False, True, True, True])
