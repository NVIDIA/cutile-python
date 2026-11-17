# SPDX-FileCopyrightText: Copyright (c) <2026> NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

import pytest
import cuda.lang as cl
import cuda.lang._datatype as datatype
from cuda.lang._exception import StaticAssertionError
import torch

from cuda.tile._exception import InvalidValueError
from .util import compile_kernel


@pytest.mark.parametrize("left,right", ((False, False), (False, True), (True, False), (True, True)))
def test_inline_ptx_bool(left, right):
    @cl.kernel
    def kernel(inputs, out):
        predicate = cl._inline_ptx(
            "and.pred %0, %1, %2;", cl.bool_, inputs[0], inputs[1]
        )[0]
        cl.static_assert(cl.dtype_of(predicate) == cl.bool_)
        out[()] = predicate

    inputs = torch.tensor([left, right], dtype=torch.bool).cuda(0)
    out = torch.tensor(False, dtype=torch.bool).cuda(0)
    cl.launch(torch.cuda.current_stream(), (1,), (1,), kernel, (inputs, out))
    assert out.cpu().item() == (left and right)


@pytest.mark.parametrize("dtype", (cl.int8, cl.uint8))
def test_inline_ptx_8bit_integer(dtype):
    wide_dtype = cl.int16 if dtype == cl.int8 else cl.uint16
    kind = "s" if dtype == cl.int8 else "u"

    @cl.kernel
    def kernel(inp, wide_out, narrow_out):
        i = cl.thread_index(0)
        # %0 is the byte input; %1 and %2 are the wide and byte outputs.
        wide, narrow = cl._inline_ptx(
            # Sign-extend int8 or zero-extend uint8 to the 16-bit output.
            f"cvt.{kind}16.{kind}8 %1, %0; "
            # Increment in a 16-bit temporary, then keep only the low 8 bits.
            "{ .reg .b16 next_value; cvt.u16.u8 next_value, %0; "
            "add.u16 next_value, next_value, 1; cvt.u8.u16 %2, next_value; }",
            inp[i], wide_dtype, dtype,
        )
        cl.static_assert(cl.dtype_of(wide) == wide_dtype)
        cl.static_assert(cl.dtype_of(narrow) == dtype)
        wide_out[i] = wide
        narrow_out[i] = narrow

    # Exercise every byte encoding, including negative values for int8.
    inp = torch.arange(256, device="cuda:0").to(datatype.to_torch_dtype(dtype))
    wide_out = torch.empty(256, dtype=torch.int32, device="cuda:0")
    narrow_out = torch.empty_like(inp)
    cl.launch(torch.cuda.current_stream(), (1,), (256,), kernel, (inp, wide_out, narrow_out))
    expected_wide = inp.cpu().to(torch.int32)
    torch.testing.assert_close(wide_out.cpu(), expected_wide)
    # Check wraparound: uint8(255) + 1 -> 0, int8(127) + 1 -> -128.
    torch.testing.assert_close(narrow_out.cpu(), (expected_wide + 1).to(inp.dtype))


@pytest.mark.parametrize("dtype", (cl.float8_e4m3fn, cl.float8_e5m2, cl.float8_e8m0fnu))
def test_inline_ptx_8bit_encoding(dtype):
    @cl.kernel
    def kernel(inp, out):
        i = cl.thread_index(0)
        value = cl.bitcast(inp[i], dtype)
        packed, = cl._inline_ptx("mov.b16 %0, {%1, %1};", cl.uint16, value)
        result, = cl._inline_ptx("mov.b16 {%0, _}, %1;", dtype, packed)
        cl.static_assert(cl.dtype_of(result) == dtype)
        out[i] = cl.bitcast(result, cl.uint8)

    inp = torch.arange(256, device="cuda:0").to(torch.uint8)
    out = torch.empty_like(inp)
    cl.launch(torch.cuda.current_stream(), (1,), (256,), kernel, (inp, out))
    torch.testing.assert_close(out.cpu(), inp.cpu())


def test_inline_ptx_8bit_register_scope():
    @cl.kernel
    def kernel(inp, out):
        i = cl.thread_index(0)
        # Both expansions use a byte operand at position 1, giving their local
        # registers the same name. The registers must be scoped independently.
        first, = cl._inline_ptx("cvt.u16.u8 %0, %1;", cl.uint16, inp[i])
        second, = cl._inline_ptx("cvt.u16.u8 %0, %1;", cl.uint16, inp[i])
        out[i] = first + second

    inp = torch.arange(256, device="cuda:0").to(torch.uint8)
    out = torch.empty(256, dtype=torch.int32, device="cuda:0")
    cl.launch(torch.cuda.current_stream(), (1,), (256,), kernel, (inp, out))
    torch.testing.assert_close(out.cpu(), inp.cpu().to(torch.int32) * 2)


@pytest.mark.parametrize("dtype", (cl.float16, cl.bfloat16, cl.tfloat32))
@pytest.mark.parametrize("direction", ("input", "output", "both"))
def test_inline_ptx_float_encoding(dtype, direction):
    integer_dtype = datatype.integer_dtype(dtype.bitwidth, signed=False)
    result_dtype = integer_dtype if direction == "input" else dtype
    asm = f"mov.b{dtype.bitwidth} %0, %1;"
    if dtype.bitwidth == 16:
        inp = torch.arange(1 << 16, device="cuda:0").to(torch.uint16)
    else:
        inp = torch.tensor(
            [0, 0x80000000, 1, 0x007fffff, 0x00800000, 0x3f800000,
             0x3f802000, 0x7f7fe000, 0x7f800000, 0xff800000,
             0x7fc00000, 0x7f800001, 0xffffffff],
            dtype=torch.uint32, device="cuda:0",
        )
    count = inp.numel()

    @cl.kernel
    def kernel(inp, out):
        i = cl.block_index(0) * cl.thread_count(0) + cl.thread_index(0)
        if i < count:
            value = inp[i]
            if direction != "output":
                value = cl.bitcast(value, dtype)
            result, = cl._inline_ptx(asm, result_dtype, value)
            cl.static_assert(cl.dtype_of(result) == result_dtype)
            if direction != "input":
                result = cl.bitcast(result, integer_dtype)
            out[i] = result

    out = torch.empty_like(inp)
    cl.launch(torch.cuda.current_stream(), ((count + 255) // 256,), (256,), kernel, (inp, out))
    torch.testing.assert_close(out.cpu(), inp.cpu())


def test_inline_ptx_multiple_outputs_runtime():
    @cl.kernel
    def kernel(out):
        res0, res1 = cl._inline_ptx(
            """
            add.u32 %0, %2, %3;
            sub.u32 %1, %2, %3;
            """,
            cl.uint32,
            cl.uint32,
            cl.uint32(5),
            cl.uint32(3),
        )
        out[0] = res0
        out[1] = res1

    out = torch.zeros(2, dtype=torch.int32, device="cuda:0")
    cl.launch(torch.cuda.current_stream(), (1,), (1,), kernel, (out,))
    assert out.cpu().tolist() == [8, 2]


def test_inline_ptx_pointer_load():
    @cl.kernel
    def kernel(inp, out):
        inp_ptr = inp.pointer()
        (value,) = cl._inline_ptx(
            "ld.global.u32 %0, [%1];",
            cl.int32,
            inp_ptr,
        )
        out[0] = value

    inp = torch.tensor([42], dtype=torch.int32, device="cuda:0")
    out = torch.zeros(1, dtype=torch.int32, device="cuda:0")
    cl.launch(torch.cuda.current_stream(), (1,), (1,), kernel, (inp, out))
    assert out.cpu().tolist() == [42]


def test_inline_ptx_pointer_output():
    @cl.kernel
    def kernel(inp, out):
        inp_ptr = inp.pointer()
        dtype = cl.pointer_dtype(cl.int32)
        (ptr,) = cl._inline_ptx(
            "mov.u64 %0, %1;",
            dtype,
            inp_ptr,
        )
        cl.static_assert(cl.dtype_of(ptr) == dtype)
        out[0] = ptr.load()

    inp = torch.tensor([42], dtype=torch.int32, device="cuda:0")
    out = torch.zeros(1, dtype=torch.int32, device="cuda:0")
    cl.launch(torch.cuda.current_stream(), (1,), (1,), kernel, (inp, out))
    assert out.cpu().tolist() == [42]


def test_inline_ptx_shared_pointer_output():
    @cl.kernel
    def kernel(out):
        shared = cl.shared_array(1, cl.int32)
        shared[0] = 42
        shared_ptr = shared.pointer()
        dtype = cl.pointer_dtype(cl.int32, cl.MemorySpace.SHARED)
        (result,) = cl._inline_ptx(
            "mov.u32 %0, %1;",
            dtype,
            shared_ptr
        )
        cl.static_assert(cl.dtype_of(result) == dtype)
        out[0] = result.load()

    out = torch.zeros(1, dtype=torch.int32, device="cuda:0")
    cl.launch(torch.cuda.current_stream(), (1,), (1,), kernel, (out,))
    assert out.cpu().tolist() == [42]


def test_inline_ptx_special_register_operand():
    @cl.kernel
    def kernel():
        clock = cl._nvvm.read_ptx_sreg_clock()
        cl._inline_ptx(
            "mov.u32 %0, %1;",
            cl.int32,
            clock,
        )

    compile_kernel(kernel, assert_in_ptx="%clock")


def test_inline_ptx_escaped_special_register():
    @cl.kernel
    def kernel():
        cl._inline_ptx("mov.u32 %0, %%clock;", cl.int32)

    compile_kernel(
        kernel,
        assert_in_ptx="%clock",
        assert_not_in_ptx="%%clock",
    )


class TestInlinePTXErrors:

    def test_special_register_is_not_supported(self):
        def kernel():
            cl._inline_ptx("mov.u32 %0, %clock;", cl.int32)

        compile_kernel(
            kernel,
            raises=pytest.raises(
                InvalidValueError,
                match="Literal percent signs in inline PTX must be escaped",
            ),
        )


@pytest.mark.parametrize("dtype", (cl.uint32, cl.uint64))
def test_clock(dtype):
    @cl.kernel
    def kernel():
        cl.shared_array(1, dtype)[0] = cl.clock(dtype)

    check = "%clock"
    if dtype is cl.uint64:
        check += "64"

    compile_kernel(kernel, assert_in_ptx=check)


@pytest.mark.parametrize("dtype", (cl.int16, cl.int32, cl.int64, cl.float32, cl.bool_))
def test_clock_invalid_dtype(dtype):
    @cl.kernel
    def kernel():
        cl.shared_array(1, dtype)[0] = cl.clock(dtype)

    compile_kernel(kernel, raises=pytest.raises(StaticAssertionError))
