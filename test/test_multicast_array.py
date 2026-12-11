# SPDX-FileCopyrightText: Copyright (c) <2026> NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

import gc
import io
import weakref
from dataclasses import dataclass
from typing import Annotated

import pytest
import torch
import torch.distributed._symmetric_memory as symm_mem

import cuda.tile as ct
from cuda.tile.compilation import CallingConvention, KernelSignature
from cuda.tile.compilation._signature import MulticastArrayConstraint
from cuda.tile._bytecode import BytecodeVersion
from cuda.tile._cext import cconv_v3_enabled
from conftest import requires_tileiras
from util import filecheck, get_bytecode, is_ampere_or_ada


pytestmark = [
    pytest.mark.skipif(not cconv_v3_enabled(), reason="Requires calling convention v3"),
    requires_tileiras(BytecodeVersion.V_13_5),
]


@ct.kernel
def kernel(X):
    pass


class _FakeHandle:
    def __init__(self, multicast_ptr):
        self.multicast_ptr = multicast_ptr


@pytest.fixture(autouse=True)
def fake_rendezvous(monkeypatch):
    monkeypatch.setattr(symm_mem, "rendezvous",
                        lambda t, group: _FakeHandle(t.untyped_storage().data_ptr()))


def _multicast(t):
    return ct.multicast_array_from_torch_symmetric_memory(t, "group")


def _signature(kernel, arg, cconv=None):
    return KernelSignature.from_kernel_args(
        kernel, (arg,), cconv or CallingConvention.cutile_python_v3())


def _bytecode(kernel, *args, bytecode_version=None):
    return get_bytecode(kernel, args, lambda: "sm_100", CallingConvention.cutile_python_v3(),
                        bytecode_version)


@pytest.mark.parametrize("device, handle, match", [
    ("cpu", _FakeHandle(1), "not on a CUDA device"),
    ("cuda:0", None, "must be allocated with"),
    ("cuda:0", _FakeHandle(0), "has no multicast object"),
])
def test_rejects(monkeypatch, device, handle, match):
    monkeypatch.setattr(symm_mem, "rendezvous", lambda t, group: handle)
    with pytest.raises(ValueError, match=match):
        _multicast(torch.zeros(8, device=device))


@pytest.mark.parametrize("tensor, group, match", [
    ([1, 2], "group", "tensor must be a torch.Tensor, got list"),
    (torch.zeros(8), 0, "group must be a str, got int"),
    (torch.zeros(8, dtype=torch.float16, device="cuda:0"), "group",
     "Unsupported multicast array dtype float16"),
    (torch.zeros(8, dtype=torch.bfloat16, device="cuda:0"), "group",
     "Unsupported multicast array dtype bfloat16"),
    (torch.zeros(8, dtype=torch.int8, device="cuda:0"), "group",
     "Unsupported multicast array dtype int8"),
])
def test_rejects_argument_types(tensor, group, match):
    with pytest.raises(TypeError, match=match):
        ct.multicast_array_from_torch_symmetric_memory(tensor, group)


def test_rejects_shape_and_strides_beyond_int32():
    t = torch.zeros(4, device="cuda:0").as_strided((1, 2), (2**31, 1))
    with pytest.raises(OverflowError, match="stride is too big"):
        ct.launch(torch.cuda.current_stream(), (1,), kernel, (_multicast(t),))


@pytest.mark.parametrize("cycle", [False, True])
def test_keeps_storage_and_handle_alive(monkeypatch, cycle):
    t = torch.zeros(8, device="cuda:0")
    handle = _FakeHandle(t.data_ptr())
    monkeypatch.setattr(symm_mem, "rendezvous", lambda t, group: handle)  # noqa: F821
    tensor_ref = weakref.ref(t)
    refs = (weakref.ref(t.untyped_storage()), weakref.ref(handle))
    # Only the explicit gc.collect() below may free the cycle.
    gc.disable()
    try:
        a = _multicast(t)
        if cycle:
            handle.array = a
        del t, handle
        # The tensor itself is not kept alive, only its storage.
        assert tensor_ref() is None
        assert all(r() is not None for r in refs)
        del a
        if cycle:
            assert all(r() is not None for r in refs)
            gc.collect()
        assert all(r() is None for r in refs)
    finally:
        gc.enable()


def test_only_creates_immutable_instances():
    a = _multicast(torch.zeros(8, dtype=torch.float32, device="cuda:0"))
    with pytest.raises(TypeError, match="cannot create 'cuda.tile.MulticastArray' instances"):
        ct.MulticastArray()
    with pytest.raises(AttributeError, match="not writable"):
        a.dtype = ct.float64
    with pytest.raises(AttributeError, match="has no attribute 'foo'"):
        a.foo = 1


@pytest.mark.parametrize("dtype", [torch.int32, torch.uint32, torch.int64, torch.uint64,
                                   torch.float32, torch.float64])
def test_signature(dtype):
    x = torch.zeros(8, dtype=dtype, device="cuda:0")
    c = _signature(kernel, _multicast(x)).parameters[0]
    assert isinstance(c, MulticastArrayConstraint)
    assert c.array == _signature(kernel, x).parameters[0]
    with pytest.raises(ValueError, match="version >= 3"):
        _signature(kernel, _multicast(x), CallingConvention.cutile_python_v2())
    with pytest.raises(TypeError,
                       match="Expected list items to be arrays, got cuda.tile.MulticastArray"):
        _signature(kernel, [_multicast(x)])


def test_parameter_types():
    @dataclass(frozen=True)
    class _Arrays:
        plain: object
        multicast: object

    @ct.kernel
    def kernel(X, t, d):
        ct.static_assert(isinstance(X, ct.MulticastArray))
        ct.static_assert(not isinstance(t[0], ct.MulticastArray))
        ct.static_assert(isinstance(t[1], ct.MulticastArray))
        ct.static_assert(not isinstance(d.plain, ct.MulticastArray))
        ct.static_assert(isinstance(d.multicast, ct.MulticastArray))

    x = torch.zeros(8, device="cuda:0")
    _bytecode(kernel, _multicast(x), (x, _multicast(x)), _Arrays(x, _multicast(x)))


@pytest.mark.parametrize("param_type", [
    Annotated[ct.MulticastArray,
              ct.ArrayAnnotation(static_shape_dims=(0,), static_stride_dims=(0,))],
    ct.IndexedWithInt64[ct.MulticastArray],
])
def test_array_annotation_rejected(param_type):
    @ct.kernel
    def annotated(X: param_type):
        pass

    x = _multicast(torch.zeros(8, device="cuda:0"))
    with pytest.raises(TypeError, match="Invalid kernel parameter 'X': ArrayAnnotation"
                                        "/IndexedWithInt64 can only be applied to an array"):
        ct.compilation.export_kernel(annotated, [_signature(annotated, x)], io.BytesIO(),
                                     gpu_code="sm_100", output_format="tileir_bytecode")


def test_host_multicast_array():
    a = _multicast(torch.zeros((2, 3), dtype=torch.int64, device="cuda:0"))
    assert type(a) is ct.MulticastArray
    assert not isinstance(a, ct.Array)
    assert (a.dtype, a.ndim, a.shape, a.strides) == (ct.int64, 2, (2, 3), (3, 1))
    assert repr(a) == "<multicast_array[int64, (2, 3)]>"


def test_symbolic_multicast_array():
    reprs = []

    @ct.kernel
    def k(X, out):
        ct.static_eval(reprs.append(repr(X)))
        ct.static_assert(not isinstance(X, ct.Array))
        ct.static_assert(X.dtype == ct.float32)
        ct.static_assert(X.ndim == len(X.shape) == len(X.strides) == 2)
        ct.static_assert(X.shape[0].dtype == ct.int32)
        ct.scatter(out, (0,), ct.static_eval(X.shape[0] * X.strides[0]))

    x = torch.zeros((4, 6), device="cuda:0")
    _bytecode(k, _multicast(x), torch.zeros(1, dtype=torch.int32, device="cuda:0"))
    assert reprs == ["<multicast_array[float32, (?, ?)]>"]


def test_branches_cannot_mix_plain_and_multicast():
    @ct.kernel
    def k(t):
        if ct.bid(0) == 0:
            a = t[0]
        else:
            a = t[1]
        ct.printf("%d\n", a.shape[0])

    x = torch.zeros(8, device="cuda:0")
    with pytest.raises(ct.TileTypeError, match="Type of `a` depends on path taken"):
        _bytecode(k, (x, _multicast(x)))


@pytest.mark.parametrize("attr", ["slice", "tiled_view", "get_raw_memory", "foreign_pointer"])
def test_array_only_attributes_rejected(attr):
    @ct.kernel
    def device(X):
        getattr(X, attr)

    @ct.kernel
    def static(X):
        ct.static_eval(getattr(X, attr))

    x = _multicast(torch.zeros(8, device="cuda:0"))
    with pytest.raises(ct.TileTypeError, match=f"No such attribute '{attr}'"):
        _bytecode(device, x)
    with pytest.raises(ct.TileStaticEvalError, match=f"has no attribute '{attr}'"):
        _bytecode(static, x)


def test_layout_fixed_at_creation():
    x = torch.zeros((4, 8), device="cuda:0")
    a = _multicast(x)
    x.unsqueeze_(0)
    assert _signature(kernel, a).parameters[0].array.ndim == 2


def _get_multicast_op(op):
    return ct.multicast_store if op == "store" else getattr(ct, f"multicast_atomic_store_{op}")


@pytest.mark.parametrize("dtype, index, tile_shape, order, match", [
    (torch.float32, (0,), (), ct.MemoryOrder.WEAK, "Invalid memory order"),
    (torch.float32, (0,), (), ct.MemoryOrder.ACQUIRE, "Invalid memory order"),
    (torch.int32, (0,), (), ct.MemoryOrder.RELAXED,
     "cannot implicitly cast float32 to int32"),
    (torch.float32, (0, 0), (), ct.MemoryOrder.RELAXED,
     "Index size 2 does not match the multicast array rank 1"),
    # Only a scalar or 0-d tile is broadcast.
    (torch.float64, (0,), (2, 2), ct.MemoryOrder.RELEASE,
     "Tile rank 2 does not match the multicast array rank 1"),
])
def test_store_rejected(dtype, index, tile_shape, order, match):
    @ct.kernel
    def k(X):
        ct.multicast_store(X, index, ct.full(tile_shape, 1, ct.float32),
                           memory_order=order)

    with pytest.raises(ct.TileTypeError, match=match):
        _bytecode(k, _multicast(torch.zeros(8, dtype=dtype, device="cuda:0")))


@pytest.mark.parametrize("op, dtype, index, update_shape, order, match", [
    ("add", torch.float32, (0,), (), ct.MemoryOrder.WEAK, "Invalid memory order"),
    ("max", torch.float32, (0,), (), ct.MemoryOrder.RELAXED,
     r"multicast_atomic_store_max\(\): Unsupported multicast array dtype float32"),
    ("add", torch.int32, (0,), (), ct.MemoryOrder.RELAXED,
     "cannot implicitly cast float32 to int32"),
    ("and", torch.int32, (0,), (), ct.MemoryOrder.RELAXED,
     r"update dtype \(float32\) to exactly match the target dtype \(int32\)"),
    ("add", torch.float32, (0, 0), (), ct.MemoryOrder.RELAXED,
     "Index size 2 does not match the multicast array rank 1"),
    # Only a scalar or 0-d update is broadcast.
    ("add", torch.float32, (0,), (2, 2), ct.MemoryOrder.RELEASE,
     "Tile rank 2 does not match the multicast array rank 1"),
])
def test_atomic_store_rmw_rejected(op, dtype, index, update_shape, order, match):
    reduce = _get_multicast_op(op)

    @ct.kernel
    def k(X):
        reduce(X, index, ct.full(update_shape, 1, ct.float32),
               memory_order=order)

    with pytest.raises(ct.TileTypeError, match=match):
        _bytecode(k, _multicast(torch.zeros(8, dtype=dtype, device="cuda:0")))


@pytest.mark.parametrize("op", ["store", "add", "max"])
@pytest.mark.parametrize("dtype", [torch.uint32, torch.uint64])
def test_int_literal_on_uint_array(op, dtype):
    fn = _get_multicast_op(op)

    @ct.kernel
    def k(X):
        fn(X, (0,), 1)

    _bytecode(k, _multicast(torch.zeros(8, dtype=dtype, device="cuda:0")))


@pytest.mark.use_mlir
@pytest.mark.parametrize("op, dtype, kind", [
    ("add", torch.int32, None), ("add", torch.float32, None),
    ("max", torch.int32, "max"), ("max", torch.uint32, "umax"),
    ("min", torch.int64, "min"), ("min", torch.uint64, "umin"),
    ("and", torch.int32, "and"), ("or", torch.uint32, "or"), ("xor", torch.int64, "xor"),
])
def test_atomic_store_reduction_kind(op, dtype, kind):
    reduce = _get_multicast_op(op)

    @ct.kernel
    def k(X):
        reduce(X, (0,), ct.full((4,), 1, X.dtype))

    # ADD is the default reduction kind, the printer omits it.
    check = "// CHECK: multimem_reduce_view_tko"
    check += (f" {{{{.*}}}}multimem_reduction_kind<{kind}>" if kind
              else "\n// CHECK-NOT: multimem_reduction_kind")
    filecheck(_bytecode(k, _multicast(torch.zeros(8, dtype=dtype, device="cuda:0"))), check)


def test_plain_and_multicast_arrays_not_interchangeable():
    @ct.kernel
    def multicast_op(X):
        ct.multicast_atomic_store_add(X, (0,), 1)

    @ct.kernel
    def plain_op(X):
        ct.store(X, (0,), ct.full((4,), 1, X.dtype))

    x = torch.zeros(8, device="cuda:0")
    with pytest.raises(ct.TileTypeError, match="Expected a multicast array"):
        _bytecode(multicast_op, x)
    with pytest.raises(ct.TileTypeError, match="Expected an array"):
        _bytecode(plain_op, _multicast(x))


@pytest.mark.parametrize("op", ["store", "add"])
@pytest.mark.parametrize("sm_arch", ["sm_90", "sm_120"])
def test_multicast_op_rejects_arch(op, sm_arch):
    fn = _get_multicast_op(op)

    @ct.kernel
    def k(X):
        fn(X, (0,), 1)

    x = _multicast(torch.zeros(8, device="cuda:0"))
    with pytest.raises(ct.TileUnsupportedFeatureError,
                       match=f"Multicast ops are not supported on {sm_arch}"):
        get_bytecode(k, (x,), lambda: sm_arch, CallingConvention.cutile_python_v3())


@pytest.mark.parametrize("op", ["store", "add"])
def test_multicast_op_requires_13_5(op):
    fn = _get_multicast_op(op)

    @ct.kernel
    def k(X):
        fn(X, (0,), 1)

    with pytest.raises(ct.TileUnsupportedFeatureError,
                       match=f"{fn.__name__} requires tileiras 13.5"):
        _bytecode(k, _multicast(torch.zeros(8, device="cuda:0")), bytecode_version="13.4")


@pytest.mark.skipif(not is_ampere_or_ada(), reason="Requires a GPU without multicast")
def test_launch_requires_multicast_support():
    x = torch.zeros(8, device="cuda:0")
    with pytest.raises(RuntimeError, match="does not support multicast"):
        ct.launch(torch.cuda.current_stream(), (1,), kernel, (_multicast(x),))
