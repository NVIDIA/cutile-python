# SPDX-FileCopyrightText: Copyright (c) <2025> NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0
from io import BytesIO
from typing import Annotated

from cuda.tile._bytecode.version import BytecodeVersion
import pytest
import torch
import cuda.tile as ct
import re

from cuda.tile._cext import CallingConvention
from cuda.tile._exception import TileTypeError, TileValueError, UnsupportedCallError, \
    TypeCheckingError
from cuda.tile._compile import get_sm_arch

from util import is_hopper_or_newer, is_blackwell_or_newer, raises_if
from conftest import get_tileiras_version


def nd_tensor(nd: int, dtype=None):
    return torch.rand((4,) * nd, dtype=dtype, device='cuda:0')


def compile(pyfunc, args):
    kernel = ct.kernel(pyfunc)
    sig = ct.compilation.KernelSignature.from_kernel_args(
            kernel, args, CallingConvention.cutile_python_v1())
    ct.compilation.export_kernel(kernel, [sig], output_file=BytesIO(),
                                 gpu_code=get_sm_arch(), output_format="cubin")


# ===== Failure cases ==========
def test_invalid_shape_rank():

    def kernel(x):
        ct.load(x, (0, 0), shape=(2, 2, 4))

    msg = re.escape('Expected shape length to be 2, got 3')
    with pytest.raises(TileTypeError, match=msg):
        compile(kernel, (nd_tensor(2),))


def test_invalid_shape_dtype():

    def kernel(x):
        ct.load(x, (0, 0), shape=(2, 2.0))

    msg = re.escape('Invalid argument "shape" of load(): Expected a tuple of integers,'
                    ' but element #1 has type Tile[float32,()]')

    with pytest.raises(TileTypeError, match=msg):
        compile(kernel, (nd_tensor(2),))


def test_invalid_shape_tuple():

    def kernel(x):
        ct.load(x, (0, 0), shape=2)

    msg = re.escape('Invalid argument "shape" of load(): Expected shape length to be 2, got 1')

    with pytest.raises(TileTypeError, match=msg):
        compile(kernel, (nd_tensor(2),))


def test_invalid_shape_sign():

    def kernel(x):
        ct.load(x, (0, 0), shape=(-1, -2))

    msg = re.escape('Invalid argument "shape" of load():'
                    ' Dimension #0 of shape (-1, -2) is not positive')
    with pytest.raises(TileTypeError, match=msg):
        compile(kernel, (nd_tensor(2),))


def test_invalid_shape_const():

    def kernel(x, i):
        ct.load(x, (0, 0), shape=(2, i))

    # TODO: improve error message to show which index is not const
    msg = re.escape(
        'Invalid argument "shape" of load(): '
        'Expected a constant integer tuple, but given value is not constant'
    )

    with pytest.raises(TileTypeError, match=msg):
        compile(kernel, (nd_tensor(2), 0))


def test_zero_shape():

    def kernel():
        ct.full((0, 0), 1, dtype=torch.float32)

    msg = re.escape('Invalid argument "shape" of full():'
                    ' Dimension #0 of shape (0, 0) is not positive')

    with pytest.raises(TileTypeError, match=msg):
        compile(kernel, ())


def test_non_power_of_2_shape():

    def kernel():
        ct.full((2, 3), 1, dtype=torch.float32)

    msg = re.escape('Invalid argument "shape" of full():'
                    ' Dimension #1 of shape (2, 3) is not a power of two')
    with pytest.raises(TileTypeError, match=msg):
        compile(kernel, ())


def test_invalid_index_rank():
    def kernel(x):
        ct.load(x, (0, 0, 0), shape=(2, 2))

    msg = re.escape('Index size 3 does not match the array rank 2')
    with pytest.raises(TileTypeError, match=msg):
        compile(kernel, (nd_tensor(2),))


def test_store_invalid_tile_rank():
    def store_1d_tile_to_2d_array(x):
        ct.store(x, (0, 0), tile=ct.full((16,), 1, dtype=torch.float32))

    msg = re.escape('Tile rank 1 does not match the array rank 2')
    with pytest.raises(TileTypeError, match=msg):
        compile(store_1d_tile_to_2d_array, (nd_tensor(2),))

    def store_2d_tile_to_1d_array(x):
        ct.store(x, (0,), tile=ct.full((4, 4), 1, dtype=torch.float32))

    msg = re.escape('Tile rank 2 does not match the array rank 1')
    with pytest.raises(TileTypeError, match=msg):
        compile(store_2d_tile_to_1d_array, (nd_tensor(1),))


def test_tiled_view_invalid_index_rank():
    def kernel(x):
        x.tiled_view((2, 2)).load((0, 0, 0))

    msg = re.escape('Index size 3 does not match the tiled view rank 2')
    with pytest.raises(TileTypeError, match=msg):
        compile(kernel, (nd_tensor(2),))


def test_invalid_order_literal():
    def kernel(x):
        ct.load(x, (0, 0), shape=(2, 2), order='A')

    msg = r'Invalid argument "order" of load\(\): Expected \'C\' or \'F\', got \'A\''
    with pytest.raises(TileTypeError, match=msg):
        compile(kernel, (nd_tensor(2),))


def test_invalid_order_range():
    def kernel(x):
        ct.load(x, (0, 0), shape=(2, 2), order=(0, 3))

    msg = re.escape('Invalid argument "order" of load(): Axis 3 is out of range for rank 2')
    with pytest.raises(TileTypeError, match=msg):
        compile(kernel, (nd_tensor(2),))


def test_invalid_tile_shape():
    def kernel(x, y):
        tx = ct.load(x, (0, 0), shape=(2, 2))
        ty = ct.load(x, (0, 0), shape=(2, 2, 2))
        tx + ty

    msg = re.escape('Invalid argument "shape" of load(): Expected shape length to be 2, got 3')
    with pytest.raises(TileTypeError, match=msg):
        compile(kernel, (nd_tensor(2), nd_tensor(3)))


def test_invalid_tile_arg():
    def kernel(x):
        ct.permute(x, (1, 0))

    msg = re.escape('Invalid argument #1 of permute(): '
                    'Expected a tile, but given value has type Array[float32,ndim=2]')
    with pytest.raises(TileTypeError, match=msg):
        compile(kernel, (nd_tensor(2),))


def test_invalid_scalar():
    def kernel(x):
        ct.full((4, 4), "foo", dtype=torch.int32)

    msg = re.escape('Invalid argument "fill_value" of full(): Expected a scalar')
    with pytest.raises(TileTypeError, match=msg):
        compile(kernel, (nd_tensor(2),))


def test_invalid_dtype():
    def kernel(x):
        ct.full((4, 4), 1, dtype="foo")

    msg = re.escape('Invalid argument "dtype" of full(): Expected a dtype constant')
    with pytest.raises(TileTypeError, match=msg):
        compile(kernel, (nd_tensor(2),))


def test_invalid_constant_arg_format():

    def kernel():
        x = ct.full((1,), 0, dtype=ct.float32)
        ct.printf(x)

    msg = re.escape("Invalid argument \"format\" of printf(): "
                    "Expected a string constant, but given value is not constant")
    with pytest.raises(TileTypeError, match=msg):
        compile(kernel, ())


def test_invalid_constant_arg_keepdims():
    def kernel(keepdims: bool):
        x = ct.full((1,), 0, dtype=ct.float32)
        ct.sum(x, 0, keepdims=keepdims)

    msg = re.escape("Invalid argument \"keepdims\" of sum(): "
                    "Expected a boolean constant, but given value is not constant")
    with pytest.raises(TileTypeError, match=msg):
        compile(kernel, (True,))


def test_arith_on_bool():
    def kernel():
        x = ct.full((1,), 0, dtype=ct.bool_)
        y = ct.full((1,), 0, dtype=ct.bool_)
        x + y

    msg = r'Binary arithmetic is not supported for booleans'
    with pytest.raises(TileTypeError, match=msg):
        compile(kernel, ())


def test_printf_format():
    def print_kernel():
        # signed
        ct.printf("%d", -1)
        ct.printf("%d", ct.int32(-1))
        ct.printf("%d", ct.int64(-1))
        ct.printf("%ld", ct.int32(-1))
        ct.printf("%lld", ct.int64(-1))
        # unsigned
        ct.printf("%u", 123)
        ct.printf("%u", ct.uint32(1))
        ct.printf("%u", ct.uint64(1))
        ct.printf("%lu", ct.uint32(-1))
        ct.printf("%llu", ct.uint64(-1))
        # float
        ct.printf("%f", 3.14)
        ct.printf("%f", ct.bfloat16(3.14))
        ct.printf("%f", ct.float16(3.14))
        ct.printf("%f", ct.float32(3.14))
        ct.printf("%f", ct.float64(3.14))
        ct.printf("%f", ct.tfloat32(3.14))
        # others
        ct.printf("escape %% %d", 123)
        ct.printf("escape %%%% %d", 123)
        ct.printf("ints %d %i %u %o %x %X",
                  1, 2, 3, 4, 5, 6)
        ct.printf("floats %f %e %E %f %F %g %G %a %A",
                  1., 2., 3., 4., 5., 6., 7., 8., 9.)
        ct.printf("floats percent %+3.5f%%", 3.14)
        ct.printf("pad zero %010d", 1977)
        ct.printf("hex %#x", 255)

    compile(print_kernel, ())

    def print_f8e4m3fn_f8e5m2fn():
        ct.printf("%f", ct.float8_e5m2(3.14))
        ct.printf("%f", ct.float8_e4m3fn(3.14))

    if is_hopper_or_newer():
        compile(print_f8e4m3fn_f8e5m2fn, ())

    def print_fe8m0fnu():
        ct.printf("%f", ct.float8_e8m0fnu(2.0))

    # Technically fe8m0fnu is introduced in 13.2, but tileiras fails when constructing
    # an fe8m0fnu constant value
    if is_blackwell_or_newer() and get_tileiras_version() >= BytecodeVersion.V_13_3:
        compile(print_fe8m0fnu, ())

    def print_f4e2m1fn():
        ct.printf("%f", ct.full((2,), -1.5, ct.float4_e2m1fn))

    if is_blackwell_or_newer() and get_tileiras_version() >= BytecodeVersion.V_13_3:
        compile(print_f4e2m1fn, ())

    # Format specifier doesn't match input tile dtype
    def mix_int_float():
        ct.printf("%d", -1.0)

    def mix_float_int():
        ct.printf("%f", 1)

    for f in [mix_int_float, mix_float_int]:
        msg = r"Format .* for arg #0 got unexpected type of .*"
        with pytest.raises(TileTypeError, match=msg):
            compile(f, ())

    # Format specifier ill-formed
    def invalid_format_1():
        ct.printf("%%%+3", 1)

    def invalid_format_2():
        ct.printf("%!")

    for f in [invalid_format_1, invalid_format_2]:
        with pytest.raises(TileTypeError, match=r'Invalid format string'):
            compile(f, ())

    # Specifier not supported
    def invalid_specifier_1():
        ct.printf("%c", 1)

    def invalid_specifier_2():
        ct.printf("%s", 1)

    def invalid_specifier_3():
        ct.printf("%p", 1)

    def invalid_specifier_4():
        ct.printf("%n", 1)

    for f in [invalid_specifier_1, invalid_specifier_2, invalid_specifier_3, invalid_specifier_4]:
        with pytest.raises(TileTypeError, match=r'Specifier .* in .* is not supported'):
            compile(f, ())

    def not_enough_args():
        ct.printf("prefix: %d, %d", 1)

    with pytest.raises(TileTypeError, match=r'Not enough arguments for format string'):
        compile(not_enough_args, ())

    def too_many_args():
        ct.printf("prefix: %d", 1, 2, 3)

    with pytest.raises(TileTypeError, match=r'Too many arguments for format string'):
        compile(too_many_args, ())


def kernel_if_else(x):
    if ct.bid(0) == 0:
        a = 1
    else:
        a = 2.0
    ct.store(x, (0,), a)


def kernel_for_loop(x):
    a = 1
    for _ in range(10):
        a *= 2.0
    ct.store(x, (0,), a)


def kernel_while_loop(x):
    a = 1
    i = 0
    while i < 10:
        a *= 2.0
        i += 1
        if i >= 5:
            break
    ct.store(x, (0,), a)


def kernel_while_loop_result_type_mismatch(x):
    i = 0
    while True:
        i += 1
        if i >= 5:
            a = 3.0
            break
        elif i >= ct.bid(0):
            a = 5
            break
    ct.store(x, (0,), a)


@pytest.mark.parametrize("kernel", [kernel_if_else, kernel_for_loop, kernel_while_loop,
                                    kernel_while_loop_result_type_mismatch])
def test_control_flow_type_mismatch(kernel):
    x = torch.zeros(1, dtype=torch.float32, device='cuda:0')
    msg = re.escape('Type of `a` depends on path taken')
    with pytest.raises(TileTypeError, match=msg):
        compile(kernel, (x, ))


def test_array_inferred_strides_unify_in_control_flow():
    def kernel(x, y, out):
        if ct.bid(0) == 0:
            a = x
        else:
            a = y
        ct.store(out, (0, 0), ct.load(a, (0, 0), shape=(4, 4)))

    x = torch.rand((4, 4), device="cuda:0")
    y = torch.rand((4, 4), device="cuda:0").T
    out = torch.empty_like(x)
    assert x.stride() == (4, 1)
    assert y.stride() == (1, 4)

    # Inferred unit strides are lowering facts, not part of ArrayTy, so the two arrays have the
    # same user-visible type and can meet at a control-flow join.
    compile(kernel, (x, y, out))


StaticShapeArray = Annotated[ct.Array, ct.ArrayAnnotation(static_shape_dims=(0,))]


@ct.kernel
def unify_static_shape_kernel(x: StaticShapeArray, y: StaticShapeArray, out):
    bid = ct.bid(0)
    if bid == 0:
        a = x
    else:
        a = y
    ct.store(out, (bid,), ct.load(a, (bid,), shape=(4,)))


def test_array_different_static_shapes_unify_in_if_else():
    x = torch.arange(8, dtype=torch.float32, device="cuda:0")
    y = torch.arange(16, dtype=torch.float32, device="cuda:0") + 100
    out = torch.zeros(8, dtype=torch.float32, device="cuda:0")
    ct.launch(torch.cuda.current_stream(), (2,), unify_static_shape_kernel, (x, y, out))
    assert out.tolist() == [0, 1, 2, 3, 104, 105, 106, 107]


@ct.kernel
def unify_same_static_shape_kernel(x: StaticShapeArray, y: StaticShapeArray, out):
    bid = ct.bid(0)
    if bid == 0:
        a = x
    else:
        a = y
    ct.static_assert(a.shape[0] == 8)
    ct.store(out, (bid,), ct.load(a, (bid,), shape=(4,)))


def test_array_same_static_shape_stays_static_after_if_else():
    x = torch.arange(8, dtype=torch.float32, device="cuda:0")
    y = torch.arange(8, dtype=torch.float32, device="cuda:0") + 100
    out = torch.zeros(8, dtype=torch.float32, device="cuda:0")
    ct.launch(torch.cuda.current_stream(), (2,), unify_same_static_shape_kernel, (x, y, out))
    assert out.tolist() == [0, 1, 2, 3, 104, 105, 106, 107]


def test_unused_type_mismatch_inside_loop():
    @ct.kernel
    def kernel(x, y):
        for i in range(2):
            if ct.bid(0) == 0:
                t = ct.gather(x, i)  # t is an int32
                ct.scatter(x, i, t + 1)
            else:
                t = ct.gather(y, i)  # t is a float32
                ct.scatter(y, i, t + 3.0)
        # There should be no type error because `t` is never used

    x = torch.tensor([10, 20], dtype=torch.int32, device="cuda:0")
    y = torch.tensor([10.0, 20.0], dtype=torch.float32, device="cuda:0")
    ct.launch(torch.cuda.current_stream(), (2,), kernel, (x, y))
    assert x.tolist() == [11, 21]
    assert y.tolist() == [13.0, 23.0]


@pytest.mark.parametrize("val, int32_raises, int64_raises, uint64_raises", [
    (5, False, False, True),
    (-2**31, False, False, True),
    (-2**31-1, True, False, True),
    (2**31, True, False, True),
    (2**63, True, True, False),
    ])
def test_typeof_constant_int_arg(val, int32_raises, int64_raises, uint64_raises):
    @ct.kernel
    def kernel(n: ct.Constant[int], x):
        t = n
        # Using `t` as a loop variable materializes the constant's type
        for i in range(2):
            t += 1
        # Attempt to store `t` in the arrays, possibly triggering an implicit cast error
        ct.scatter(x, (), t)

    def run(n, x_dtype, raises):
        x = torch.zeros((), dtype=x_dtype, device="cuda:0")
        with raises_if(raises, TileTypeError, match="cannot implicitly cast"):
            ct.launch(torch.cuda.current_stream(), (1,), kernel, (n, x))
            assert x.cpu().item() == n + 2

    # Control: `t` is at least int32, so attempting it to store in an uint16 array is an error
    run(val, torch.int16, True)

    run(val, torch.int32, int32_raises)
    run(val, torch.int64, int64_raises)
    run(val, torch.uint64, uint64_raises)


def test_typeof_constant_too_big():
    @ct.kernel
    def kernel(x):
        t = 18446744073709551616   # 2**64
        # Using `t` as a loop variable materializes the constant's type
        for i in range(2):
            t += 1
        ct.scatter(x, (), t)

    x = torch.zeros((), dtype=torch.uint64, device="cuda:0")
    with pytest.raises(TileValueError, match="is out of range of any supported integer type"):
        ct.launch(torch.cuda.current_stream(), (1,), kernel, (x,))


def test_sub_byte_dtype_not_usable_as_constructor():
    def kernel():
        ct.float4_e2m1fn(2.0)

    match = re.escape("Cannot call an object of type DTypeSpec(dtype=<DType 'float4_e2m1fn'>)")
    with pytest.raises(TileTypeError, match=match):
        compile(kernel, ())


def test_allow_type_hints_on_assignment():
    @ct.kernel
    def kernel(x):
        a: int = ct.gather(x, ())  # the hint is intentionally wrong -- should still work
        a: float
        ct.scatter(x, (), a + 3.0)

    x = torch.ones((), dtype=torch.float32, device="cuda:0")
    ct.launch(torch.cuda.current_stream(), (1,), kernel, (x,))
    assert x.item() == 4.0


def test_mixed_const_nonconst_params():
    @ct.kernel
    def kernel(x, a: ct.Constant, b, c: ct.Constant, d, y):
        ct.scatter(x, (), a * 10 + b)
        ct.scatter(y, (), c * 100 + d)

    x = torch.zeros((), dtype=torch.int32, device="cuda:0")
    y = torch.zeros((), dtype=torch.float32, device="cuda:0")
    ct.launch(torch.cuda.current_stream(), (1,), kernel, (x, 3, 4, 7.5, 8.5, y))
    assert x.item() == 34
    assert y.item() == 758.5


def test_tile_setitem():
    @ct.kernel
    def kernel():
        t = ct.ones((8,), dtype=ct.int32)
        t[0] = 7

    with pytest.raises(TileTypeError,
                       match="Tiles are immutable: item assignment is not supported"):
        ct.launch(torch.cuda.current_stream(), (1,), kernel, ())


def test_typeof_numpy_scalar():
    import numpy as np
    val = np.int16(4)

    @ct.kernel
    def kernel():
        val_dtype = val.dtype
        ct.static_assert(val_dtype == ct.int16)
        x = val
        ct.static_assert(x == 4)

    ct.launch(torch.cuda.current_stream(), (1,), kernel, ())


def test_unsupported_builtin_function():
    @ct.kernel
    def kernel():
        eval("2 + 2")

    with pytest.raises(UnsupportedCallError,
                       match=re.escape("eval() is not supported in device code")):
        ct.launch(torch.cuda.current_stream(), (1,), kernel, ())


def test_unsupported_class_constructor():
    class Foo:
        pass

    @ct.kernel
    def kernel():
        Foo()

    with pytest.raises(UnsupportedCallError,
                       match=re.escape('Creating instances of type "Foo"'
                                       ' is not supported in device code')):
        ct.launch(torch.cuda.current_stream(), (1,), kernel, ())


def test_enum_in_branch():
    @ct.kernel
    def kernel():
        if ct.bid(0) == 0:
            val = ct.MemoryOrder.RELAXED
        else:
            val = ct.MemoryOrder.WEAK

        print(val == ct.MemoryOrder.WEAK)

    with pytest.raises(TypeCheckingError,
                       match='Type of `val` depends on path taken:'
                             ' <enum constant MemoryOrder[.]WEAK> .*'
                             ' vs[.] <enum constant MemoryOrder[.]RELAXED>'):
        ct.launch(torch.cuda.current_stream(), (1,), kernel, ())
