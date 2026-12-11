# SPDX-FileCopyrightText: Copyright (c) <2026> NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch
import torch.nn.functional as torch_functional

import cuda.tile as ct
from cuda import tile_preview as tp
from cuda.tile._bytecode.version import BytecodeVersion
from cuda.tile._cext import CallingConvention
from cuda.tile._compile import compile_tile
from cuda.tile._exception import (
    StaticAssertionError, TileTypeError, TileUnsupportedFeatureError,
)
from cuda.tile.compilation import ArrayConstraint, KernelSignature
from cuda.tile_preview import PreviewForeignCall
from _util import SIMT_INTEROP_MIN_VERSION, get_cuda_lang_or_skip, requires_tileiras


# TODO: remove this when cuda-lang is merged into cuda-tile
cl = get_cuda_lang_or_skip()


# ========= elementwise INOUT tile. original data is not modified =========

def gelu_simt(value: cl.Array):
    x = value[0]
    value[0] = (0.5 * x * (1.0 + cl.tanh(0.7978845608 * (x + 0.044715 * x * x * x))))


@ct.kernel
def elementwise_gelu(x, output, original_input,
                     TILE_SIZE: ct.Constant[int], NUM_THREADS: ct.Constant[int]):
    tile = ct.load(x, (ct.bid(0),), shape=(TILE_SIZE,))

    result, = tp.simt_call(
        gelu_simt,
        (tp.InputOutputFragment(
            data=tile,
            memory_space=tp.MemorySpace.LOCAL,
            memory_layout=((1,), (1,)),
            fragmap=((TILE_SIZE//NUM_THREADS, NUM_THREADS, 1),
                     (NUM_THREADS, 1, 0)),
        ),),
    )

    ct.store(output, (ct.bid(0),), result)
    ct.store(original_input, (ct.bid(0),), tile)


@requires_tileiras(SIMT_INTEROP_MIN_VERSION)
@pytest.mark.parametrize("tile_size, num_threads", [(128, 128), (128, 64),])
def test_elementwise_gelu(tile_size, num_threads):
    size = 4096
    x = torch.randn(size, device="cuda", dtype=torch.float32)
    output = torch.empty_like(x)
    original_input = torch.empty_like(x)
    ct.launch(torch.cuda.current_stream(), (size // tile_size, 1, 1), elementwise_gelu,
              (x, output, original_input, tile_size, num_threads))
    expected = torch.nn.functional.gelu(x, approximate="tanh")
    torch.testing.assert_close(output, expected, rtol=2e-5, atol=2e-5)
    # INOUT doesn't modify the original input
    torch.testing.assert_close(original_input, x, rtol=2e-5, atol=2e-5)


# ========= Captures from factory function =========

TILE_SIZE = 128


def make_times(T):
    def times(value: cl.Array):
        x = value[0]
        value[0] = x * T
    return times


two_times = make_times(2)
three_times = make_times(3)


def _closure_kernel(function):
    @ct.kernel
    def kernel(x, output):
        tile = ct.load(x, (ct.bid(0),), shape=(TILE_SIZE,))
        result, = tp.simt_call(
            function,
            (tp.InputOutputFragment(
                data=tile,
                memory_space=tp.MemorySpace.LOCAL,
                memory_layout=((1,), (1,)),
                fragmap=((TILE_SIZE, 1, 1), (1, 1, 1)),
            ),),
        )
        ct.store(output, (ct.bid(0),), result)
    return kernel


@requires_tileiras(SIMT_INTEROP_MIN_VERSION)
def test_closures_run_their_own_captures():
    x = torch.randn(TILE_SIZE, device="cuda", dtype=torch.float32)
    for function, scale in ((two_times, 2), (three_times, 3)):
        output = torch.empty_like(x)
        ct.launch(torch.cuda.current_stream(), (1, 1, 1), _closure_kernel(function), (x, output))
        torch.testing.assert_close(output, x * scale, rtol=2e-5, atol=2e-5)


# ========= Same device function called on different tile shapes/dtypes =========

TILE_2D_SHAPE = (8, 16)


def plus_one(value: cl.Array):
    value[0] = value[0] + 1


def _plus_one_fragment(data):
    return tp.InputOutputFragment(
        data=data,
        memory_space=tp.MemorySpace.LOCAL,
        memory_layout=((1,), (1,)),
        fragmap=((1, TILE_SIZE, 1), (0, 1, 0)),
    )


def plus_one_2calls(input_1d, input_2d, input_1d_2, output_1d, output_2d, output_1d_2):
    tile_1d = ct.load(input_1d, (0,), shape=(TILE_SIZE,))
    result_1d, = tp.simt_call(plus_one, (_plus_one_fragment(tile_1d),))
    ct.store(output_1d, (0,), result_1d)

    # Called on a 2D tile with a different dtype
    tile_2d = ct.load(input_2d, (0, 0), shape=TILE_2D_SHAPE)
    result_2d, = tp.simt_call(plus_one, (_plus_one_fragment(tile_2d),))
    ct.store(output_2d, (0, 0), result_2d)

    # Same signature as first call, but different data
    tile_1d_2 = ct.load(input_1d_2, (0,), shape=(TILE_SIZE,))
    result_1d_2, = tp.simt_call(plus_one, (_plus_one_fragment(tile_1d_2),))
    ct.store(output_1d_2, (0,), result_1d_2)


def test_plus_one_2calls():
    def array(dtype, ndim):
        return ArrayConstraint(dtype=dtype, ndim=ndim, index_dtype=ct.int32,
                               stride_lower_bound_incl=0, alias_groups=(),
                               may_alias_internally=False)

    constraints = [array(ct.float32, 1), array(ct.uint8, 2), array(ct.float32, 1)] * 2
    signature = KernelSignature(constraints, CallingConvention.cutile_python_v2(),
                                symbol="kernel")
    result = compile_tile(plus_one_2calls, [signature], return_final_ir=True,
                          bytecode_version=SIMT_INTEROP_MIN_VERSION,
                          return_cubin=False)
    calls = [op for op in result.final_ir[0].traverse() if isinstance(op, PreviewForeignCall)]
    assert len(calls) == 3
    # The two float32 1D calls share one provider; the uint8 2D call has its own.
    assert len({call.simt_provider for call in calls}) == 2
    assert all(call.symbol_name is None for call in calls)


# ========= 2D scratch shared memory: convolution_3x3 =========

CONV_TILE_ROWS = 16
CONV_TILE_COLS = 16
CONV_BLOCK_THREADS = CONV_TILE_ROWS * CONV_TILE_COLS

CONV_MASK = (
    (1.0 / 16, 2.0 / 16, 1.0 / 16,),
    (2.0 / 16, 4.0 / 16, 2.0 / 16,),
    (1.0 / 16, 2.0 / 16, 1.0 / 16,),
)

CONV_ELEMENT_FRAGMAP = (
    (1, (CONV_TILE_COLS, CONV_TILE_ROWS), (1, 1)),
    (0, (CONV_TILE_ROWS, 1), (0, 0)),
)


def convolution_3x3_simt(
    source: cl.Array, destination: cl.Array, source_shared: cl.Array
):
    thread_idx = cl.thread_index(0)
    column = thread_idx % CONV_TILE_COLS
    row = thread_idx // CONV_TILE_COLS

    source_shared[row, column] = source[0]
    cl.barrier_sync_block()

    accumulator = cl.float32(0.0)
    for mask_row in cl.static_iter(range(3)):
        input_row = row + mask_row - 1
        for mask_column in cl.static_iter(range(3)):
            input_column = column + mask_column - 1
            if (input_row >= 0 and input_row < CONV_TILE_ROWS
                    and input_column >= 0 and input_column < CONV_TILE_COLS):
                accumulator += (
                    source_shared[input_row, input_column] * CONV_MASK[mask_row][mask_column]
                )
    destination[0] = accumulator


@ct.kernel(num_worker_warps=CONV_BLOCK_THREADS // 32)
def convolution_3x3_kernel(input_data, output_data):
    tile = ct.load(input_data, (0, 0), shape=(CONV_TILE_ROWS, CONV_TILE_COLS))
    result, = tp.simt_call(
        convolution_3x3_simt,
        (
            tp.InputFragment(
                data=tile,
                memory_space=tp.MemorySpace.LOCAL,
                memory_layout=((1,), (1,)),
                fragmap=CONV_ELEMENT_FRAGMAP,
            ),
            tp.OutputFragment(
                output_type=(ct.float32, (CONV_TILE_ROWS, CONV_TILE_COLS)),
                memory_space=tp.MemorySpace.LOCAL,
                memory_layout=((1,), (1,)),
                fragmap=CONV_ELEMENT_FRAGMAP,
            ),
            tp.ScratchSharedMem(shape=(CONV_TILE_ROWS, CONV_TILE_COLS), dtype=ct.float32),
        ),
        synchronization=tp.Synchronization.CTA,
    )
    ct.store(output_data, (0, 0), result)


@requires_tileiras(SIMT_INTEROP_MIN_VERSION)
def test_convolution_3x3():
    input_data = torch.arange(CONV_TILE_ROWS * CONV_TILE_COLS, device="cuda",
                              dtype=torch.float32).reshape(CONV_TILE_ROWS, CONV_TILE_COLS)
    output_data = torch.empty_like(input_data)
    ct.launch(torch.cuda.current_stream(), (1, 1, 1), convolution_3x3_kernel,
              (input_data, output_data))
    mask = torch.tensor(CONV_MASK, device="cuda", dtype=torch.float32)
    expected = torch_functional.conv2d(input_data[None, None], mask[None, None], padding=1)[0, 0]
    torch.testing.assert_close(output_data, expected, rtol=1e-5, atol=1e-5)


# ========= scratch shared memory: Kogge-Stone block scan =========

SCAN_BLOCK_THREADS = 128
SCAN_ROUNDS = SCAN_BLOCK_THREADS.bit_length() - 1


def kogge_stone_scan(source: cl.Array, destination: cl.Array, shared: cl.Array):
    thread_idx = cl.thread_index(0)

    shared[thread_idx] = source[0]
    cl.barrier_sync_block()

    for step in range(SCAN_ROUNDS):
        offset = 1 << step
        value = shared[thread_idx]
        if thread_idx >= offset:
            value += shared[thread_idx - offset]
        cl.barrier_sync_block()
        shared[thread_idx] = value
        cl.barrier_sync_block()

    destination[0] = shared[thread_idx]


@ct.kernel(num_worker_warps=SCAN_BLOCK_THREADS // 32)
def kogge_stone_scan_kernel(input_data, output_data):
    batch_idx = ct.bid(0)
    tile = ct.load(input_data, (batch_idx,), shape=(SCAN_BLOCK_THREADS,))
    result, = tp.simt_call(
        function=kogge_stone_scan,
        args=(
            tp.InputFragment(
                data=tile,
                memory_space=tp.MemorySpace.LOCAL,
                memory_layout=((1,), (1,)),
                fragmap=((1, SCAN_BLOCK_THREADS, 1), (0, 1, 0)),
            ),
            tp.OutputFragment(
                output_type=(ct.int32, (SCAN_BLOCK_THREADS,)),
                memory_space=tp.MemorySpace.LOCAL,
                memory_layout=((1,), (1,)),
                fragmap=((1, SCAN_BLOCK_THREADS, 1), (0, 1, 0)),
            ),
            tp.ScratchSharedMem(shape=(SCAN_BLOCK_THREADS,), dtype=ct.int32),
        ),
        synchronization=tp.Synchronization.CTA,
    )
    ct.store(output_data, (batch_idx,), result)


@requires_tileiras(SIMT_INTEROP_MIN_VERSION)
def test_kogge_stone_scan():
    batch_size = 4
    input_2d = torch.randint(-100, 100, (batch_size, SCAN_BLOCK_THREADS),
                             device="cuda", dtype=torch.int32)
    output_2d = torch.empty_like(input_2d)
    ct.launch(torch.cuda.current_stream(), (batch_size, 1, 1), kogge_stone_scan_kernel,
              (input_2d.flatten(), output_2d.flatten()))
    torch.testing.assert_close(output_2d, torch.cumsum(input_2d, dim=1, dtype=torch.int32),
                               rtol=0, atol=0)


# ========= fragment maps to 2-D array =========

def _simt_2d_array(value: cl.Array):
    cl.static_assert(value.shape == (2, 4), "unexpected shape")
    cl.static_assert(value.strides == (4, 1), "unexpected strides")
    for i in range(2):
        for j in range(4):
            value[i, j] = i + 2 * j


@ct.kernel(num_worker_warps=4)
def kernel_2d_array(input_data, output_data):
    tile = ct.load(input_data, (0,), shape=(1024,))
    result, = tp.simt_call(
        _simt_2d_array,
        (tp.InputOutputFragment(
            data=tile,
            memory_space=tp.MemorySpace.LOCAL,
            memory_layout=((2, 4), (4, 1)),
            fragmap=((1, 128, 8), (0, 8, 1)),
        ),),
    )
    ct.store(output_data, (0,), result)


@requires_tileiras(SIMT_INTEROP_MIN_VERSION)
def test_fragment_to_2d_array():
    input_data = torch.zeros(1024, device="cuda", dtype=torch.float32)
    output_data = torch.empty_like(input_data)
    ct.launch(torch.cuda.current_stream(), (1, 1, 1), kernel_2d_array,
              (input_data, output_data))
    expected = torch.tensor(range(8), dtype=torch.float32).repeat(128)
    torch.testing.assert_close(output_data.cpu(), expected)


# ========= vector load with alignment promise =========

def vector_load_with_alignment(
    source: cl.Array, destination: cl.Array, shared: cl.Array
):
    thread_idx = cl.thread_index(0)
    shared[thread_idx] = source[0]
    cl.barrier_sync_block()
    vector = cl.load(shared.pointer(), count=4, alignment=16)
    cl.store(destination.pointer(), vector, alignment=16)


def vector_load_with_two_shared_buffers(
    source: cl.Array, destination: cl.Array, shared1: cl.Array, shared2: cl.Array
):
    thread_idx = cl.thread_index(0)
    shared1[thread_idx] = source[0]
    shared2[thread_idx] = source[0]
    cl.barrier_sync_block()
    first = cl.load(shared1.pointer(), count=1, alignment=4)
    second = cl.load(shared2.pointer(), count=4, alignment=16)
    cl.store(destination.pointer(), second, alignment=16)
    cl.store(destination.pointer(), first, alignment=16)


@requires_tileiras(SIMT_INTEROP_MIN_VERSION)
@pytest.mark.parametrize(
    "function, scratch",
    [
        pytest.param(
            vector_load_with_alignment,
            (tp.ScratchSharedMem(shape=(128,), dtype=ct.float32, alignment=16),),
        ),
        pytest.param(
            vector_load_with_two_shared_buffers,
            (tp.ScratchSharedMem(shape=(129,), dtype=ct.float32, alignment=4),
             tp.ScratchSharedMem(shape=(128,), dtype=ct.float32, alignment=16)),
        ),
    ],
)
def test_vector_load_with_alignment(function, scratch):
    input_data = torch.arange(128, device="cuda", dtype=torch.float32)
    output_data = torch.empty(512, device="cuda", dtype=torch.float32)

    @ct.kernel(num_worker_warps=4)
    def vector_load_kernel(input_data, output_data):
        tile = ct.load(input_data, (0,), shape=(128,))
        result, = tp.simt_call(
            function,
            (
                tp.InputFragment(
                    data=tile,
                    memory_space=tp.MemorySpace.LOCAL,
                    memory_layout=((1,), (1,)),
                    fragmap=((1, 128, 1), (0, 1, 0)),
                    alignment=16,
                ),
                tp.OutputFragment(
                    output_type=(ct.float32, (512,)),
                    memory_space=tp.MemorySpace.LOCAL,
                    memory_layout=((4,), (1,)),
                    fragmap=((1, 128, 4), (0, 4, 1)),
                    alignment=16,
                ),
                *scratch,
            ),
            synchronization=tp.Synchronization.CTA,
        )
        ct.store(output_data, (0,), result)

    ct.launch(torch.cuda.current_stream(), (1, 1, 1), vector_load_kernel,
              (input_data, output_data))
    expected = torch.tensor([0, 1, 2, 3], device="cuda", dtype=torch.float32).repeat(128)
    torch.testing.assert_close(output_data, expected)


# ============ Validations =====================================================================

def no_param_simt():
    pass


def one_param_simt(value):
    pass


def two_params_simt(a, b):
    pass


def _compile(kernel, bytecode_version=SIMT_INTEROP_MIN_VERSION):
    constraint = ArrayConstraint(dtype=ct.float32, ndim=1, index_dtype=ct.int32,
                                 stride_lower_bound_incl=0, alias_groups=(),
                                 may_alias_internally=False)
    signature = KernelSignature([constraint], CallingConvention.cutile_python_v2(),
                                symbol="kernel")
    return compile_tile(kernel, [signature], bytecode_version=bytecode_version,
                        return_cubin=False)


def _fragment(data, threads=128):
    return tp.InputOutputFragment(
        data=data,
        memory_space=tp.MemorySpace.LOCAL,
        memory_layout=((1,), (1,)),
        fragmap=((1, threads, 1), (0, 1, 0)),
    )


def test_call_requires_bytecode_v13_6():
    def kernel(x):
        tile = ct.load(x, (0,), shape=(128,))
        tp.simt_call(one_param_simt, (_fragment(tile),))

    with pytest.raises(TileUnsupportedFeatureError):
        _compile(kernel, bytecode_version=BytecodeVersion.V_13_4)


def test_call_rejects_no_fragments():
    def kernel(x):
        tp.simt_call(no_param_simt, (tp.ScratchSharedMem(shape=128, dtype=ct.float32),))

    with pytest.raises(TileTypeError,
                       match="at least one InputFragment, OutputFragment or InputOutputFragment"):
        _compile(kernel)


@pytest.mark.parametrize("memory_space", [tp.MemorySpace.GLOBAL, tp.MemorySpace.GENERIC, "rmem"])
def test_call_rejects_an_unsupported_memory_space(memory_space):
    def kernel(x):
        tile = ct.load(x, (0,), shape=(128,))
        tp.simt_call(one_param_simt, (tp.InputOutputFragment(
            data=tile, memory_space=memory_space,
            memory_layout=((1,), (1,)), fragmap=((1, 128, 1), (0, 1, 0))),))

    with pytest.raises(TileTypeError,
                       match="memory_space must be MemorySpace.LOCAL or MemorySpace.SHARED"):
        _compile(kernel)


def test_call_rejects_an_inout_fragment_without_data():
    def kernel(x):
        tp.simt_call(one_param_simt, (tp.InputOutputFragment(
            memory_space=tp.MemorySpace.LOCAL,
            memory_layout=((1,), (1,)), fragmap=((1, 128, 1), (0, 1, 0))),))

    with pytest.raises(TileTypeError, match="missing a required argument: 'data'"):
        _compile(kernel)


def test_call_rejects_output_type_on_an_inout_fragment():
    def kernel(x):
        tile = ct.load(x, (0,), shape=(128,))
        tp.simt_call(one_param_simt, (tp.InputOutputFragment(
            data=tile, memory_space=tp.MemorySpace.LOCAL,
            memory_layout=((1,), (1,)), fragmap=((1, 128, 1), (0, 1, 0)),
            output_type=(ct.float32, (128,))),))

    with pytest.raises(TileTypeError, match="unexpected keyword argument 'output_type'"):
        _compile(kernel)


def test_call_rejects_data_on_an_output_fragment():
    def kernel(x):
        tile = ct.load(x, (0,), shape=(128,))
        tp.simt_call(one_param_simt, (tp.OutputFragment(
            data=tile, memory_space=tp.MemorySpace.LOCAL,
            memory_layout=((1,), (1,)), fragmap=((1, 128, 1), (0, 1, 0)),
            output_type=(ct.float32, (128,))),))

    with pytest.raises(TileTypeError, match="unexpected keyword argument 'data'"):
        _compile(kernel)


def test_call_rejects_an_output_fragment_without_output_type():
    def kernel(x):
        tp.simt_call(one_param_simt, (tp.OutputFragment(
            memory_space=tp.MemorySpace.LOCAL,
            memory_layout=((1,), (1,)), fragmap=((1, 128, 1), (0, 1, 0))),))

    with pytest.raises(TileTypeError, match="missing a required argument: 'output_type'"):
        _compile(kernel)


def test_call_rejects_wrong_number_of_arguments():
    def kernel(x):
        tile = ct.load(x, (0,), shape=(128,))
        tp.simt_call(one_param_simt, (_fragment(tile), _fragment(tile)))

    with pytest.raises(TileTypeError, match="takes 1 parameter"):
        _compile(kernel)


def test_call_rejects_a_lambda():
    def kernel(x):
        tile = ct.load(x, (0,), shape=(128,))
        tp.simt_call(lambda value: None, (_fragment(tile),))

    with pytest.raises(TileTypeError, match="defined outside the kernel"):
        _compile(kernel)


def test_call_rejects_a_nested_function():
    def kernel(x):
        def local_simt(value):
            pass
        tile = ct.load(x, (0,), shape=(128,))
        tp.simt_call(local_simt, (_fragment(tile),))

    with pytest.raises(TileTypeError, match="defined outside the kernel"):
        _compile(kernel)


_module_level_lambda = lambda value: None  # noqa: E731


def test_call_rejects_a_module_level_lambda():
    def kernel(x):
        tile = ct.load(x, (0,), shape=(128,))
        tp.simt_call(_module_level_lambda, (_fragment(tile),))

    with pytest.raises(TileTypeError, match="A lambda cannot be used here"):
        _compile(kernel)


@pytest.mark.parametrize("memory_layout,fragmap", [
    (((1,), (1,)), ((128, 1, 1), (1, 0, 0))),
    (((1,), (1,)), ((1, 128, 1), (0, 1, 0))),  # participants own data
    (((4, 4), (1, 4)), ((8, 1, 16), (16, 0, 1))),  # flat memory layout with two modes
    (((1,), (1,)), ((1, (4, 32), 1), (0, (32, 1), 0))),  # nested fragmaps
    (((1,), (1,)), ((1, (128, 4), 1), (0, (1, 0), 0))),  # broadcast participants
])
def test_accepted_layout_structure(memory_layout, fragmap):
    def kernel(x):
        tile = ct.load(x, (0,), shape=(128,))
        tp.simt_call(one_param_simt, (tp.InputOutputFragment(
            data=tile, memory_space=tp.MemorySpace.LOCAL,
            memory_layout=memory_layout, fragmap=fragmap),))

    _compile(kernel)


@pytest.mark.parametrize("memory_layout,fragmap,error_message", [
    (((0,), (1,)), ((128, 1, 0), (1, 0, 0)),
     "memory_layout.shape entries must be positive integers, got 0"),
    (((1,), (1,)), ((128, 1, 1), (-1, 0, 0)),
     "fragmap.stride entries must be non-negative integers, got -1"),
    (((1,), (1,)), ((128, 1, 1), (-1, 0, 0)),
     "fragmap.stride entries must be non-negative integers, got -1"),
    (((2, (2, 4)), (1, 2)), ((8, 1, 16), (16, 0, 1)),
     "memory_layout: shape and stride must have the same nesting structure"),
    (((2, 2), (1, 1)), ((32, (1, 2), 4), (4, 2, 1)),
     "fragmap: shape and stride must have the same nesting structure"),
    (((1,), (1, 2)), ((128, 1, 1), (1, 0, 0)), "same nesting structure"),
    (((1.5,), (1,)), ((128, 1, 1), (1, 0, 0)),
     "memory_layout.shape entries must be positive integers, got 1.5"),
    (((1,), (1,)), (1, 2), "pair of tuples"),
    (((1,), (1,)), ((128, 1), (1, 0)), "fragmap must have 3 modes"),
    (((2, (2, 2)), (1, (2, 4))), ((1, 16, 8), (0, 8, 1)),
     r"memory_layout must be flat, with one integer extent and stride per mode"),
    (((4,), (1,)), ((128, 1, 8), (1, 0, 1)),
     r"fragmap footprint mode size \(8\) must equal the size of the memory_layout \(4\)"),
    (((4,), (2,)), ((1, 32, 4), (0, 4, 1)),
     r"the memory_layout has 4 elements, but the largest index is 6"),
    (((8,), (1,)), ((1, 16, 8), (0, 9, 1)),
     r"the fragmap largest index is 142, but the tile has 128 element"),
    (((4,), (1,)), ((1, 128, 4), (0, 4, 1)),
     r"covers 1 distinct invocation\(s\) \* 128 distinct participant\(s\) \* 4 footprint "
     r"element\(s\) = 512, but the tile has 128 element\(s\)"),
    # Stride-zero leaves are broadcast copies, so only 2 participants are distinct.
    (((1,), (1,)), ((1, (2, 64), 1), (0, (1, 0), 0)),
     r"\* 2 distinct participant\(s\) \* 1 footprint element\(s\) = 2, but the tile has 128"),
])
def test_rejected_layout_structure(memory_layout, fragmap, error_message):
    def kernel(x):
        tile = ct.load(x, (0,), shape=(128,))
        tp.simt_call(one_param_simt, (tp.InputOutputFragment(
            data=tile, memory_space=tp.MemorySpace.LOCAL,
            memory_layout=memory_layout, fragmap=fragmap),))

    with pytest.raises(TileTypeError, match=error_message):
        _compile(kernel)


def test_call_rejects_fragments_with_different_participant_counts():
    def kernel(x):
        tile = ct.load(x, (0,), shape=(128,))
        tp.simt_call(two_params_simt, (
            tp.InputFragment(data=tile, memory_space=tp.MemorySpace.LOCAL,
                             memory_layout=((1,), (1,)), fragmap=((128, 1, 1), (1, 0, 0))),
            tp.OutputFragment(memory_space=tp.MemorySpace.LOCAL,
                              memory_layout=((1,), (1,)), fragmap=((1, 64, 1), (0, 1, 0)),
                              output_type=(ct.float32, (64,))),
        ))

    with pytest.raises(TileTypeError, match=r"same number of participant threads, got \[1, 64\]"):
        _compile(kernel)


def test_call_rejects_fragments_with_different_invocation_counts():
    def kernel(x):
        tile = ct.load(x, (0,), shape=(128,))
        tp.simt_call(two_params_simt, (
            tp.InputFragment(data=tile, memory_space=tp.MemorySpace.LOCAL,
                             memory_layout=((1,), (1,)), fragmap=((1, 128, 1), (0, 1, 0))),
            tp.OutputFragment(memory_space=tp.MemorySpace.LOCAL,
                              memory_layout=((1,), (1,)), fragmap=((2, 128, 1), (128, 1, 0)),
                              output_type=(ct.float32, (256,))),
        ))

    with pytest.raises(TileTypeError, match=r"same number of invocations, got \[1, 2\]"):
        _compile(kernel)


@pytest.mark.parametrize("scratch_mem,match", [
    ((5,), "Expected a dataclass instance"),
    ((tp.ScratchSharedMem(shape=(4, 0), dtype=ct.float32),), "must be a positive integer"),
    ((tp.ScratchSharedMem(shape=2.5, dtype=ct.float32),), "Expected an integer constant"),
    ((tp.ScratchSharedMem(shape=4, dtype=ct.float4_e2m1fn),), "at least one byte"),
    ((tp.ScratchSharedMem(shape=4, dtype=ct.float32, alignment=24),),
     "alignment must be a power of two"),
    ((tp.ScratchSharedMem(shape=4, dtype=ct.float32, alignment=2),),
     "alignment must be a power of two of at least the element size"),
    ((tp.ScratchSharedMem(shape=4, dtype=ct.float32, alignment=2.0),),
     "alignment must be None or an integer"),
])
def test_call_rejects_invalid_scratch(scratch_mem, match):
    def kernel(x):
        tile = ct.load(x, (0,), shape=(128,))
        tp.simt_call(two_params_simt, (
            tp.InputFragment(data=tile, memory_space=tp.MemorySpace.LOCAL,
                             memory_layout=((1,), (1,)), fragmap=((128, 1, 1), (1, 0, 0))),
            *scratch_mem,))

    with pytest.raises(TileTypeError, match=match):
        _compile(kernel)


@pytest.mark.parametrize("alignment,match", [
    (0, "positive multiple of the element size"),
    (-4, "positive multiple of the element size"),
    (6, "positive multiple of the element size"),
    (12, "power of two number of elements, got 12 bytes = 3 elements"),
    (4.0, "alignment must be None or an integer"),
])
def test_call_rejects_invalid_fragment_alignment(alignment, match):
    def kernel(x):
        tile = ct.load(x, (0,), shape=(128,))
        tp.simt_call(one_param_simt, (tp.InputOutputFragment(
            data=tile, memory_space=tp.MemorySpace.LOCAL, memory_layout=((1,), (1,)),
            fragmap=((1, 128, 1), (0, 1, 0)), alignment=alignment),))

    with pytest.raises(TileTypeError, match=match):
        _compile(kernel)


@requires_tileiras(SIMT_INTEROP_MIN_VERSION)
def test_simt_error_is_reported_at_the_simt_call():
    def failing_simt(value: cl.Array):
        cl.static_assert(False, "failing_simt: compile-time failure")

    def simt_kernel(x):
        tile = ct.load(x, (0,), shape=(128,))
        tp.simt_call(failing_simt, (_fragment(tile),))

    x = torch.zeros(128, device="cuda", dtype=torch.float32)
    ct_kernel = ct.kernel(simt_kernel)
    with pytest.raises(StaticAssertionError, match="failing_simt: compile-time failure") as e:
        ct.launch(torch.cuda.current_stream(), (1, 1, 1), ct_kernel, (x,))
    # Report tile kernel call site.
    message = str(e.value)
    assert "tp.simt_call(failing_simt" in message
    assert message.index("tp.simt_call(failing_simt") < message.index("__simt_wrapper")
