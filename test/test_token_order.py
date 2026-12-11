# SPDX-FileCopyrightText: Copyright (c) <2025> NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

from unittest import mock

from typing_extensions import override
from util import filecheck, get_bytecode

import pytest
import torch
import torch.distributed._symmetric_memory as symm_mem
import numpy as np

import cuda.tile as ct
from cuda.tile._cext import cconv_v3_enabled
from cuda.tile._exception import TileTypeError
from cuda.tile.compilation import CallingConvention
from cuda.tile._bytecode.version import BytecodeVersion
from conftest import requires_tileiras


class TestMemoryBehavior:

    def store_buffer(X, TILE: ct.Constant[int]):
        tx0 = ct.arange(TILE, dtype=X.dtype)
        ct.store(X, index=(0,), tile=tx0)
        # reverse so that each SIMT thread is less likely to be assigned the same address
        X_ALIAS = X
        reverse_offset = ct.arange(TILE, start=TILE - 1, step=-1, dtype=np.int32)
        tx1 = ct.gather(X_ALIAS, reverse_offset)
        ct.store(X_ALIAS, index=(0,), tile=tx1)

    def store_buffer_alternative(X, TILE: ct.Constant[int]):
        reverse_offset = ct.arange(TILE, start=TILE - 1, step=-1, dtype=np.int32)
        tx2 = ct.arange(TILE, dtype=X.dtype)
        ct.scatter(X, reverse_offset, tx2)
        tx3 = ct.load(X, index=(0,), shape=(TILE,))
        ct.store(X, index=(0,), tile=tx3)

    def serialized_for_loop(X, TILE: ct.Constant[int]):
        ct.store(X, index=(0,), tile=ct.arange(TILE, dtype=X.dtype))
        # flip the buffer 3 times
        for i in range(3):
            reverse_offset = ct.arange(TILE, start=TILE - 1, step=-1, dtype=np.int32)
            tx = ct.gather(X, reverse_offset)
            ct.store(X, index=(0,), tile=tx)

    def serialized_while_loop(X, TILE: ct.Constant[int]):
        ct.store(X, index=(0,), tile=ct.arange(TILE, dtype=X.dtype))
        # flip the buffer 3 times
        i = 0
        while i < 3:
            reverse_offset = ct.arange(TILE, start=TILE - 1, step=-1, dtype=np.int32)
            tx = ct.gather(X, reverse_offset)
            ct.store(X, index=(0,), tile=tx)
            i += 1

    @staticmethod
    @ct.kernel
    def spinning_lock(X, L):
        while ct.atomic_cas(L, (), 0, 1, memory_order=ct.MemoryOrder.ACQUIRE) == 1:
            pass
        x_scalar = ct.gather(X, ())
        x_scalar += 1
        ct.scatter(X, (), x_scalar)
        ct.atomic_xchg(L, (), 0, memory_order=ct.MemoryOrder.RELEASE)

    @pytest.mark.parametrize("kernel", [
        store_buffer, store_buffer_alternative,
        serialized_for_loop, serialized_while_loop
    ], ids=lambda f: f.__name__)
    def test_memory_behavior(self, kernel):
        tile_size = 1024
        X = torch.zeros(tile_size, device="cuda:0", dtype=torch.int32)
        expected = torch.flip(torch.arange(tile_size, device="cuda:0", dtype=torch.int32), [0])
        ct.launch(torch.cuda.current_stream(), (1,), ct.kernel(kernel), (X, tile_size))
        torch.testing.assert_close(X, expected)

    def test_spinning_lock(self):
        n = 1024
        X = torch.tensor(3.14, device="cuda:0", dtype=torch.float32)
        L = torch.tensor(0, device="cuda:0", dtype=torch.int32)
        expected = X + n
        ct.launch(torch.cuda.current_stream(), (n,), self.spinning_lock, (X, L))
        torch.testing.assert_close(X, expected)


@pytest.mark.use_mlir
class MLIRTestBase:
    def compile_kernel(self, kernel) -> str:
        raise NotImplementedError("Subclasses must implement this method")

    def test_mlir(self, kernel, check_directive: str):
        bytecode = self.compile_kernel(kernel)
        filecheck(bytecode, check_directive)


def make_cases(*tuples):
    return [pytest.param(*t, id=t[0].__name__) for t in tuples]


NoControlFlowCheckDirective = """\
// CHECK: %[[TOKEN0:.*]] = make_token
// CHECK: %[[VAL1:.*]], %[[TOKEN1:.*]] = load_view_tko {{.*}} token = %[[TOKEN0]]
// CHECK: %[[TOKEN3:.*]] = join_tokens %[[TOKEN0]], %[[TOKEN1]]
// CHECK: %[[VAL1:.*]], %[[TOKEN4:.*]] = load_view_tko {{.*}} token = %[[TOKEN0]]
// CHECK: %[[TOKEN5:.*]] = join_tokens %[[TOKEN3]], %[[TOKEN4]]
// CHECK: %[[TOKEN6:.*]] = store_view_tko {{.*}} token = %[[TOKEN5]]
// CHECK: %[[VAL7:.*]], %[[TOKEN7:.*]] = load_ptr_tko {{.*}} token=%[[TOKEN6]]
// CHECK: %[[TOKEN8:.*]] = join_tokens %[[TOKEN6]], %[[TOKEN7]]
// CHECK: %[[TOKEN9:.*]] = store_ptr_tko {{.*}} token=%[[TOKEN8]]
"""


class TestNoControlFlowMLIR(MLIRTestBase):
    def no_control_flow(X, TILE: ct.Constant[int]):
        tx1 = ct.load(X, index=(0,), shape=(TILE,))
        tx2 = ct.load(X, index=(1,), shape=(TILE,))
        ct.store(X, index=(0,), tile=tx1 + tx2)
        offset1 = ct.arange(TILE, dtype=np.int32)
        tx3 = ct.gather(X, offset1)
        offset2 = TILE + ct.arange(TILE, dtype=np.int32)
        ct.scatter(X, offset2, tx3)

    @override
    def compile_kernel(self, kernel):
        tile_size = 1024
        X = torch.ones((2 * tile_size,), device="cuda:0", dtype=torch.int32)
        bytecode = get_bytecode(kernel, (X, tile_size))
        return bytecode

    @pytest.mark.parametrize("kernel, check_directive", make_cases(
        (no_control_flow, NoControlFlowCheckDirective),
    ))
    @override
    def test_mlir(self, kernel, check_directive):
        super().test_mlir(kernel, check_directive)


IfElseLoadCheckDirective = """\
// CHECK: %[[TOKEN0:.*]] = make_token
// CHECK: %[[VAL1:.*]], %[[TOKEN1:.*]] = load_view_tko {{.*}} token = %[[TOKEN0]]
// CHECK: %[[TOKEN2:.*]] = join_tokens %[[TOKEN0]], %[[TOKEN1]]
// CHECK: %[[TOKENPAIR:.*]]:2 = if
// CHECK:     %[[VAL3:.*]], %[[TOKEN3:.*]] = load_view_tko {{.*}} token = %[[TOKEN0]]
// CHECK:     %[[TOKEN4:.*]] = join_tokens %[[TOKEN2]], %[[TOKEN3]]
// CHECK:     yield %[[VAL3:.*]], %[[TOKEN4]]
// CHECK: else
// CHECK:     yield %[[VAL1:.*]], %[[TOKEN2]]
// CHECK: %[[TOKEN5:.*]] = store_view_tko {{.*}} token = %[[TOKENPAIR]]#1
"""


IfElseLoadStoreCheckDirective = """\
// CHECK: %[[TOKEN0:.*]] = make_token
// CHECK: %[[VAL1:.*]], %[[TOKEN1:.*]] = load_view_tko {{.*}} token = %[[TOKEN0]]
// CHECK: %[[TOKEN2:.*]] = join_tokens %[[TOKEN0]], %[[TOKEN1]]
// CHECK: %[[TOKENPAIR:.*]]:2 = if
// CHECK:     %[[TOKEN3:.*]] = store_view_tko {{.*}} token = %[[TOKEN2]]
// CHECK:     %[[VAL4:.*]], %[[TOKEN4:.*]] = load_view_tko {{.*}} token = %[[TOKEN3]]
// CHECK:     %[[TOKEN5:.*]] = join_tokens %[[TOKEN3]], %[[TOKEN4]]
// CHECK:     yield %[[VAL4:.*]], %[[TOKEN5]]
// CHECK: else
// CHECK:     %[[VAL5:.*]], %[[TOKEN6:.*]] = load_view_tko {{.*}} token = %[[TOKEN0]]
// CHECK:     %[[TOKEN7:.*]] = join_tokens %[[TOKEN2]], %[[TOKEN6]]
// CHECK:     yield %[[VAL5:.*]], %[[TOKEN7]]
// CHECK: %[[TOKEN8:.*]] = store_view_tko {{.*}} token = %[[TOKENPAIR]]#1
"""


class TestIfElseMLIR(MLIRTestBase):

    def ifelse_load(X, cond, TILE: ct.Constant[int]):
        tx = ct.load(X, index=(0,), shape=(TILE,))
        if cond:
            tx = ct.load(X, index=(0,), shape=(TILE,))
        ct.store(X, index=(0,), tile=tx)

    def ifelse_load_store(X, cond, TILE: ct.Constant[int]):
        tx = ct.load(X, index=(0,), shape=(TILE,))
        if cond:
            tx += 1
            ct.store(X, index=(0,), tile=tx)
            tx = ct.load(X, index=(0,), shape=(TILE,))
        else:
            tx = ct.load(X, index=(0,), shape=(TILE,))
        ct.store(X, index=(0,), tile=tx)

    @override
    def compile_kernel(self, kernel):
        tile_size = 1024
        X = torch.arange(tile_size, device="cuda:0", dtype=torch.int32)
        bytecode = get_bytecode(kernel, (X, True, tile_size))
        return bytecode

    @pytest.mark.parametrize("kernel, check_directive", make_cases(
        (ifelse_load, IfElseLoadCheckDirective),
        (ifelse_load_store, IfElseLoadStoreCheckDirective),
    ))
    @override
    def test_mlir(self, kernel, check_directive):
        super().test_mlir(kernel, check_directive)


ForLoopLoadCheckDirective = """\
// CHECK: %[[TOKEN0:.*]] = make_token
// CHECK: %[[VAL1:.*]], %[[TOKEN1:.*]] = load_view_tko {{.*}} token = %[[TOKEN0]]
// CHECK: %[[TOKEN2:.*]] = join_tokens %[[TOKEN0]], %[[TOKEN1]]
// CHECK: %[[TOKENPAIR:.*]]:2 = for {{.*}} iter_values({{.*}}, %[[TKNARG:.*]] = %[[TOKEN2]])
// CHECK:     %[[VAL3:.*]], %[[TOKEN3:.*]] = load_view_tko {{.*}} token = %[[TOKEN0]]
// CHECK:     %[[TOKEN4:.*]] = join_tokens %[[TKNARG]], %[[TOKEN3]]
// CHECK:     continue %[[VAL3:.*]], %[[TOKEN4]]
// CHECK: %[[TOKEN5:.*]] = store_view_tko {{.*}} token = %[[TOKENPAIR]]#1
"""


ForLoopLoadStoreCheckDirective = """\
// CHECK: %[[TOKEN0:.*]] = make_token
// CHECK: %[[VAL1:.*]], %[[TOKEN1:.*]] = load_view_tko {{.*}} token = %[[TOKEN0]]
// CHECK: %[[TOKEN2:.*]] = join_tokens %[[TOKEN0]], %[[TOKEN1]]
// CHECK: %[[TOKENTRIPLET:.*]]:3 = for {{.*}} iter_values(
// CHECK-SAME: {{.*}}, %[[TKNARG0:.*]] = %[[TOKEN2]], %[[TKNARG1:.*]] = %[[TOKEN0]])
// CHECK:     %[[VAL3:.*]], %[[TOKEN3:.*]] = load_view_tko {{.*}} token = %[[TKNARG1]]
// CHECK:     %[[TOKEN4:.*]] = join_tokens %[[TKNARG0]], %[[TOKEN3]]
// CHECK:     %[[TOKEN5:.*]] = store_view_tko {{.*}} token = %[[TOKEN4]]
// CHECK:     continue {{.*}}, %[[TOKEN5]], %[[TOKEN5]]
// CHECK: %[[TOKEN6:.*]] = store_view_tko {{.*}} token = %[[TOKENTRIPLET]]#1
"""


class TestForLoopMLIR(MLIRTestBase):

    def for_loop_load(X, n: int, TILE: ct.Constant[int]):
        tx = ct.load(X, index=(0,), shape=(TILE,))
        for i in range(n):
            tx = ct.load(X, index=(i,), shape=(TILE,))
        ct.store(X, index=(0,), tile=tx)

    def for_loop_load_store(X, n: int, TILE: ct.Constant[int]):
        tx = ct.load(X, index=(0,), shape=(TILE,))
        for i in range(n):
            tx = ct.load(X, index=(0,), shape=(TILE,))
            tx += 1
            ct.store(X, index=(0,), tile=tx)
        ct.store(X, index=(0,), tile=tx)

    @override
    def compile_kernel(self, kernel):
        tile_size = 1024
        X = torch.arange(tile_size, device="cuda:0", dtype=torch.int32)
        bytecode = get_bytecode(kernel, (X, 10, tile_size))
        return bytecode

    @pytest.mark.parametrize("kernel, check_directive", make_cases(
        (for_loop_load, ForLoopLoadCheckDirective),
        (for_loop_load_store, ForLoopLoadStoreCheckDirective),
    ))
    @override
    def test_mlir(self, kernel, check_directive):
        super().test_mlir(kernel, check_directive)


ForLoopParallelStoreCheckDirective = """\
// CHECK: %[[TOKEN0:.*]] = make_token
// CHECK: %[[VAL1:.*]], %[[TOKEN1:.*]] = load_view_tko {{.*}} token = %[[TOKEN0]]
// CHECK: %[[TOKEN2:.*]] = join_tokens %[[TOKEN0]], %[[TOKEN1]]
// CHECK: %[[LOOP_TOK:.*]] = for {{.*}} iter_values(
// CHECK-SAME: %[[TKNARG0:.*]] = %[[TOKEN2]])
// CHECK:     %[[TOKEN3:.*]] = store_view_tko {{.*}} token = %[[TOKEN2]]
// CHECK:     %[[TOKEN4:.*]] = join_tokens %[[TKNARG0]], %[[TOKEN3]]
// CHECK:     continue %[[TOKEN4]]
// CHECK: %[[TOKEN5:.*]] = store_view_tko {{.*}} token = %[[LOOP_TOK]]
"""


ForLoopTwoParallelStoresCheckDirective = """\
// CHECK: %[[TOKEN0:.*]] = make_token
// CHECK: %[[VAL1:.*]], %[[XTOKEN1:.*]] = load_view_tko {{.*}} token = %[[TOKEN0]]
// CHECK: %[[XTOKEN2:.*]] = join_tokens %[[TOKEN0]], %[[XTOKEN1]]
// CHECK: for {{.*}}
// CHECK:     %[[XTOKEN3:.*]] = store_view_tko {{.*}} token = %[[XTOKEN2]]
// CHECK:     %[[YTOKEN1:.*]] = store_view_tko {{.*}} token = %[[TOKEN0]]
"""


ForLoopTwoParallelStoresNestedCheckDirective = """\
// CHECK: %[[TOKEN0:.*]] = make_token
// CHECK: %[[VAL1:.*]], %[[XTOKEN1:.*]] = load_view_tko {{.*}} token = %[[TOKEN0]]
// CHECK: %[[XTOKEN2:.*]] = join_tokens %[[TOKEN0]], %[[XTOKEN1]]
// CHECK: %[[Y_OUTER_LOOP_TOK:.*]] = for {{.*}} iter_values(
// CHECK-SAME: %[[YTKNARG0:.*]] = %[[TOKEN0]])
// CHECK:     %[[XTOKEN3:.*]] = store_view_tko {{.*}} token = %[[XTOKEN2]]
// CHECK:     %[[Y_INNER_LOOP_TOK:.*]] = for {{.*}} iter_values(
// CHECK-SAME: %[[YTKNARG2:.*]] = %[[YTKNARG0]])
// CHECK:         %[[YTOKEN1:.*]] = store_view_tko {{.*}} token = %[[YTKNARG0]]
// CHECK:         %[[YTOKEN2:.*]] = join_tokens %[[YTKNARG2]], %[[YTOKEN1]]
// CHECK:         continue %[[YTOKEN2]]
// CHECK:     continue %[[Y_INNER_LOOP_TOK]]
"""

ForLoopOneParallelOneSerialStoreCheckDirective = """\
// CHECK: %[[TOKEN0:.*]] = make_token
// CHECK: %[[VAL1:.*]], %[[XTOKEN1:.*]] = load_view_tko {{.*}} token = %[[TOKEN0]]
// CHECK: %[[XTOKEN2:.*]] = join_tokens %[[TOKEN0]], %[[XTOKEN1]]
// CHECK: %[[TOKENPAIR:.*]]:2 = for {{.*}} iter_values(
// CHECK-SAME: %[[YTKNARG0:.*]] = %[[TOKEN0]], %[[YTKNARG1:.*]] = %[[TOKEN0]])
// CHECK:     %[[XTOKEN3:.*]] = store_view_tko {{.*}} token = %[[XTOKEN2]]
// CHECK:     {{.*}}, %[[YTOKEN1:.*]] = load_view_tko {{.*}} token = %[[YTKNARG1]]
// CHECK:     %[[YTOKEN2:.*]] = join_tokens %[[YTKNARG0]], %[[YTOKEN1]]
// CHECK:     %[[YTOKEN3:.*]] = store_view_tko {{.*}} token = %[[YTOKEN2]]
// CHECK:     continue %[[YTOKEN3]], %[[YTOKEN3]]
"""


ForLoopParallelStoreAfterOverlappingStoreCheckDirective = """\
// CHECK: %[[TOKEN0:.*]] = make_token
// CHECK: %[[Z_TOKEN:.*]] = store_view_tko {{.*}} token = %[[TOKEN0]]
// CHECK: %[[JOINT:.*]] = join_tokens %[[TOKEN0]], %[[Z_TOKEN]]
// CHECK: for %loopIdx in
// CHECK:     store_view_tko {{.*}} token = %[[JOINT]]
"""


ForLoopParallelStoreAfterAcquireInLoopCheckDirective = """\
// CHECK: %[[TOKEN0:.*]] = make_token
// CHECK: for %loopIdx in
// CHECK:     %[[SPIN:.*]]:3 = loop
// CHECK:       %{{.*}}, %[[CAS_TOKEN:.*]] = atomic_cas_tko acquire
// CHECK:         break %[[CAS_TOKEN]], %[[CAS_TOKEN]], %[[CAS_TOKEN]]
// CHECK:     %[[JOINT:.*]] = join_tokens %[[TOKEN0]], %[[SPIN]]#1
// CHECK:     store_view_tko weak {{.*}} token = %[[JOINT]]
"""


class TestForLoopParallelStoreMLIR(MLIRTestBase):

    def parallel_store(X, _Y, n: int, TILE: ct.Constant[int]):
        tx = ct.load(X, index=(0,), shape=(TILE,))
        for i in range(n-1):
            ct.store(X, index=(i,), tile=tx)
        ct.store(X, index=(n-1,), tile=tx)

    def two_parallel_stores(X, Y, n: int, TILE: ct.Constant[int]):
        tx = ct.load(X, index=(0,), shape=(TILE,))
        range_n = range(n)
        for i in range_n:
            ct.store(X, index=(i,), tile=tx)
            ct.store(Y, index=(i,), tile=tx + 1)

    def two_parallel_stores_with_nested_block(X, Y, n: int, TILE: ct.Constant[int]):
        tx = ct.load(X, index=(0,), shape=(TILE,))
        for i in range(n):
            ct.store(X, index=(i,), tile=tx)
            for j in range(n):
                ct.store(Y, index=(j,), tile=tx + j)

    def one_parallel_one_serial_store(X, Y, n: int, TILE: ct.Constant[int]):
        tx = ct.load(X, index=(0,), shape=(TILE,))
        for i in range(n):
            # parallel store
            ct.store(X, index=(i,), tile=tx)
            ty = ct.load(Y, index=(i,), shape=(TILE,))
            # serial store
            ct.store(Y, index=(i,), tile=ty)

    def parallel_store_after_overlapping_store(X, Y, n: int, TILE: ct.Constant[int]):
        if n > 5:
            Z = X
        else:
            Z = Y
        ct.store(Z, index=(0,), tile=ct.full((TILE,), 7, dtype=ct.int32))
        for i in range(n):
            # Must be token ordered after the store to Z
            ct.store(X, index=(i,), tile=ct.full((TILE,), 1, dtype=ct.int32))

    def parallel_store_after_acquire_in_loop(X, F, n: int, TILE: ct.Constant[int]):
        for i in range(n):
            while ct.atomic_cas(F, i, 1, 0, memory_order=ct.MemoryOrder.ACQUIRE,
                                memory_scope=ct.MemoryScope.DEVICE) != 1:
                pass
            # Must be ordered after this iteration's acquire
            ct.store(X, index=(i,), tile=ct.full((TILE,), 1, dtype=ct.int32))

    @override
    def compile_kernel(self, kernel):
        tile_size = 1024
        n = 10
        X = torch.arange(tile_size * 10, device="cuda:0", dtype=torch.int32)
        Y = torch.arange(tile_size * 10, device="cuda:0", dtype=torch.int32)
        bytecode = get_bytecode(kernel, (X, Y, n, tile_size))
        return bytecode

    @pytest.mark.parametrize("kernel, check_directive", make_cases(
        (parallel_store, ForLoopParallelStoreCheckDirective),
        (two_parallel_stores, ForLoopTwoParallelStoresCheckDirective),
        (two_parallel_stores_with_nested_block,
         ForLoopTwoParallelStoresNestedCheckDirective),
        (one_parallel_one_serial_store,
         ForLoopOneParallelOneSerialStoreCheckDirective),
        (parallel_store_after_overlapping_store,
         ForLoopParallelStoreAfterOverlappingStoreCheckDirective),
        (parallel_store_after_acquire_in_loop,
         ForLoopParallelStoreAfterAcquireInLoopCheckDirective),
    ))
    @override
    def test_mlir(self, kernel, check_directive):
        super().test_mlir(kernel, check_directive)


ForLoopNonParallelStoreCheckDirective = """\
// CHECK: %[[TOKEN0:.*]] = make_token
// CHECK: %[[VAL1:.*]], %[[XTOKEN1:.*]] = load_view_tko {{.*}} token = %[[TOKEN0]]
// CHECK: %[[XTOKEN2:.*]] = join_tokens %[[TOKEN0]], %[[XTOKEN1]]
// CHECK: %[[TOKENPAIR:.*]]:2 = for {{.*}} iter_values(
// CHECK-SAME: %[[XTKNARG0:.*]] = %[[XTOKEN2]],
// CHECK-SAME: %[[YTKNARG0:.*]] = %[[TOKEN0]])
// CHECK:     %[[XTOKEN3:.*]] = store_view_tko {{.*}} token = %[[XTKNARG0]]
// CHECK:     %[[YTOKEN1:.*]] = store_view_tko {{.*}} token = %[[YTKNARG0]]
// CHECK:     continue %[[XTOKEN3]], %[[YTOKEN1]]
"""


ForLoopNonParallelStoreStridedViewCheckDirective = """\
// CHECK: %[[TOKEN0:.*]] = make_token
// CHECK: %[[VAL1:.*]], %[[XTOKEN1:.*]] = load_view_tko {{.*}} token = %[[TOKEN0]]
// CHECK: for {{.*}} iter_values(
// CHECK-SAME: %[[YTKNARG0:.*]] = %[[TOKEN0]])
// CHECK:     %[[YTOKEN1:.*]] = store_view_tko {{.*}} token = %[[YTKNARG0]]
// CHECK:     continue %[[YTOKEN1]]
"""


class TestForLoopNonParallelStoreMLIR(MLIRTestBase):

    def non_parallel_store_non_disjoint(X, Y, n: int, TILE: ct.Constant[int]):
        bidx = ct.bid(0)
        tx = ct.load(X, index=(bidx, 0), shape=(TILE, TILE))
        for i in range(n):
            ct.store(X, index=(bidx, i), tile=tx)
            ct.store(Y, index=(bidx, i), tile=tx + i)

    def non_parallel_store_strided_view(X, Y, n: int, TILE: ct.Constant[int]):
        bidx = ct.bid(0)
        tx = ct.load(X, index=(bidx, 0), shape=(TILE, TILE))
        tv = Y.tiled_view(tile_shape=(TILE, TILE), traversal_steps=(TILE, 1))
        for i in range(n):
            tv.store(index=(bidx, i), tile=tx + i)

    @override
    def compile_kernel(self, kernel):
        tile_size = 128
        n = 8
        # X, Y each of non-disjoint elements in memory
        X = torch.tensor(1., dtype=torch.float32, device="cuda:0").broadcast_to(
            (tile_size * n, tile_size * n))
        Y = torch.randn((tile_size * n, tile_size * n), device="cuda:0",
                        dtype=torch.float32)
        Y = torch.as_strided(Y, size=(tile_size * n, tile_size * n),
                             stride=(2, 1))
        bytecode = get_bytecode(kernel, (X, Y, n, tile_size))
        return bytecode

    @pytest.mark.parametrize("kernel, check_directive", [
        pytest.param(non_parallel_store_non_disjoint, ForLoopNonParallelStoreCheckDirective),
        pytest.param(non_parallel_store_strided_view,
                     ForLoopNonParallelStoreStridedViewCheckDirective,
                     marks=[requires_tileiras(BytecodeVersion.V_13_3)]),
    ])
    @override
    def test_mlir(self, kernel, check_directive):
        super().test_mlir(kernel, check_directive)


WhileLoopLoadCheckDirective = """\
// CHECK: %[[TOKEN0:.*]] = make_token
// CHECK: %[[VAL1:.*]], %[[TOKEN1:.*]] = load_view_tko {{.*}} token = %[[TOKEN0]]
// CHECK: %[[TOKEN2:.*]] = join_tokens %[[TOKEN0]], %[[TOKEN1]]
// CHECK: %[[TOKENTRIPLET:.*]]:3 = loop iter_values(
// CHECK-SAME: {{.*}}, {{.*}}, %[[TKNARG:.*]] = %[[TOKEN2]])
// CHECK:     else
// CHECK:         break {{.*}}, {{.*}}, %[[TKNARG]]
// CHECK:     %[[VAL3:.*]], %[[TOKEN3:.*]] = load_view_tko {{.*}} token = %[[TOKEN0]]
// CHECK:     %[[TOKEN4:.*]] = join_tokens %[[TKNARG]], %[[TOKEN3]]
// CHECK:     continue {{.*}}, %[[VAL3]], %[[TOKEN4]]
// CHECK: %[[VAL5:.*]], %[[TOKEN5:.*]] = load_view_tko {{.*}} token = %[[TOKEN0]]
// CHECK: %[[TOKEN6:.*]] = join_tokens %[[TOKENTRIPLET]]#2, %[[TOKEN5]]
// CHECK: %[[TOKEN7:.*]] = store_view_tko {{.*}} token = %[[TOKEN6]]
"""


WhileLoopLoadStoreCheckDirective = """\
// CHECK: %[[TOKEN0:.*]] = make_token
// CHECK: %[[VAL1:.*]], %[[TOKEN1:.*]] = load_view_tko {{.*}} token = %[[TOKEN0]]
// CHECK: %[[TOKEN2:.*]] = join_tokens %[[TOKEN0]], %[[TOKEN1]]
// CHECK: %[[TOKENQUARTET:.*]]:4 = loop iter_values(
// CHECK-SAME: {{.*}}, {{.*}}, %[[TKNARG0:.*]] = %[[TOKEN2]], %[[TKNARG1:.*]] = %[[TOKEN0]])
// CHECK:     else
// CHECK:         break {{.*}}, {{.*}}, %[[TKNARG0]], %[[TKNARG1]]
// CHECK:     %[[VAL3:.*]], %[[TOKEN3:.*]] = load_view_tko {{.*}} token = %[[TKNARG1]]
// CHECK:     %[[TOKEN4:.*]] = join_tokens %[[TKNARG0]], %[[TOKEN3]]
// CHECK:     %[[TOKEN5:.*]] = store_view_tko {{.*}} token = %[[TOKEN4]]
// CHECK:     continue {{.*}}, {{.*}}, %[[TOKEN5]], %[[TOKEN5]]
// CHECK: %[[TOKEN6:.*]] = store_view_tko {{.*}} token = %[[TOKENQUARTET]]#2
"""


class TestWhileLoopMLIR(MLIRTestBase):

    def while_loop_load(X, n: int, TILE: ct.Constant[int]):
        tx1 = ct.load(X, index=(0,), shape=(TILE,))
        i = 0
        while i < n:
            tx1 = ct.load(X, index=(i,), shape=(TILE,))
            i += 1
        tx2 = ct.load(X, index=(0,), shape=(TILE,))
        ct.store(X, index=(0,), tile=tx1 + tx2)

    def while_loop_load_store(X, n: int, TILE: ct.Constant[int]):
        tx = ct.load(X, index=(0,), shape=(TILE,))
        i = 0
        while i < n:
            tx = ct.load(X, index=(0,), shape=(TILE,))
            tx += 1
            ct.store(X, index=(0,), tile=tx)
            i += 1
        ct.store(X, index=(0,), tile=tx)

    @override
    def compile_kernel(self, kernel):
        tile_size = 1024
        X = torch.arange(tile_size, device="cuda:0", dtype=torch.int32)
        bytecode = get_bytecode(kernel, (X, 10, tile_size))
        return bytecode

    @pytest.mark.parametrize("kernel, check_directive", make_cases(
        (while_loop_load, WhileLoopLoadCheckDirective),
        (while_loop_load_store, WhileLoopLoadStoreCheckDirective),
    ))
    @override
    def test_mlir(self, kernel, check_directive):
        super().test_mlir(kernel, check_directive)


RelaxedNoControlFlowCheckDirective = """\
// CHECK: %[[TOKEN0:.*]] = make_token
// CHECK: %[[VAL1:.*]], %[[X_TOKEN1:.*]] = load_view_tko weak {{.*}} token = %[[TOKEN0]]
// CHECK: %[[X_TOKEN2:.*]] = join_tokens %[[TOKEN0]], %[[X_TOKEN1]]
// CHECK: %[[VAL2:.*]], %[[Y_TOKEN1:.*]] = atomic_rmw_tko relaxed {{.*}} token=%[[TOKEN0]]
// CHECK: %[[X_TOKEN3:.*]] = store_view_tko weak {{.*}} token = %[[X_TOKEN2]]
// CHECK: %[[Y_TOKEN2:.*]] = store_ptr_tko weak {{.*}} token=%[[Y_TOKEN1]]
"""  # noqa: E501

AcquireNoControlFlowCheckDirective = """\
// CHECK: %[[TOKEN0:.*]] = make_token
// CHECK: %[[VAL1:.*]], %[[X_TOKEN1:.*]] = load_view_tko weak {{.*}} token = %[[TOKEN0]]
// CHECK: %[[X_TOKEN2:.*]] = join_tokens %[[TOKEN0]], %[[X_TOKEN1]]
// CHECK: %[[VAL2:.*]], %[[Y_TOKEN1:.*]] = atomic_rmw_tko acquire {{.*}} token=%[[TOKEN0]]
// CHECK: %[[X_TOKEN3:.*]] = join_tokens %[[X_TOKEN2]], %[[Y_TOKEN1]]
// CHECK: %[[X_TOKEN4:.*]] = store_view_tko weak {{.*}} token = %[[X_TOKEN3]]
// CHECK: %[[Y_TOKEN2:.*]] = store_ptr_tko weak {{.*}} token=%[[Y_TOKEN1]]
"""  # noqa: E501

ReleaseNoControlFlowCheckDirective = """\
// CHECK: %[[TOKEN0:.*]] = make_token
// CHECK: %[[VAL1:.*]], %[[X_TOKEN1:.*]] = load_view_tko weak {{.*}} token = %[[TOKEN0]]
// CHECK: %[[X_TOKEN2:.*]] = join_tokens %[[TOKEN0]], %[[X_TOKEN1]]
// CHECK: %[[Y_TOKEN1:.*]] = join_tokens %[[TOKEN0]], %[[X_TOKEN2]]
// CHECK: %[[VAL2:.*]], %[[Y_TOKEN2:.*]] = atomic_rmw_tko release {{.*}} token=%[[Y_TOKEN1]]
// CHECK: %[[X_TOKEN3:.*]] = store_view_tko weak {{.*}} token = %[[X_TOKEN2]]
// CHECK: %[[Y_TOKEN3:.*]] = store_ptr_tko weak {{.*}} token=%[[Y_TOKEN2]]
"""  # noqa: E501


AcqRelNoControlFlowCheckDirective = """\
// CHECK: %[[TOKEN0:.*]] = make_token
// CHECK: %[[VAL1:.*]], %[[X_TOKEN1:.*]] = load_view_tko weak {{.*}} token = %[[TOKEN0]]
// CHECK: %[[X_TOKEN2:.*]] = join_tokens %[[TOKEN0]], %[[X_TOKEN1]]
// CHECK: %[[Y_TOKEN1:.*]] = join_tokens %[[TOKEN0]], %[[X_TOKEN2]]
// CHECK: %[[VAL2:.*]], %[[Y_TOKEN2:.*]] = atomic_rmw_tko acq_rel {{.*}} token=%[[Y_TOKEN1]]
// CHECK: %[[X_TOKEN3:.*]] = join_tokens %[[X_TOKEN2]], %[[Y_TOKEN2]]
// CHECK: %[[X_TOKEN4:.*]] = store_view_tko weak {{.*}} token = %[[X_TOKEN3]]
// CHECK: %[[Y_TOKEN3:.*]] = store_ptr_tko weak {{.*}} token=%[[Y_TOKEN2]]
"""  # noqa: E501


RelaxedIfElseCheckDirective = """\
// CHECK: %[[TOKEN0:.*]] = make_token
// CHECK: %[[VAL1:.*]], %[[X_TOKEN1:.*]] = load_view_tko weak {{.*}} token = %[[TOKEN0]]
// CHECK: %[[X_TOKEN2:.*]] = join_tokens %[[TOKEN0]], %[[X_TOKEN1]]
// CHECK: %[[TOKENTUPLE:.*]]:2 = if
// CHECK:     %[[VAL2:.*]], %[[Y_TOKEN1:.*]] = atomic_rmw_tko relaxed {{.*}} token=%[[TOKEN0]]
// CHECK:     yield %[[VAL2]], %[[Y_TOKEN1]]
// CHECK: else
// CHECK:     %[[VAL3:.*]], %[[Y_TOKEN2:.*]] = load_ptr_tko weak {{.*}} token=%[[TOKEN0]]
// CHECK:     %[[Y_TOKEN3:.*]] = join_tokens %[[TOKEN0]], %[[Y_TOKEN2]]
// CHECK:     yield %[[VAL3]], %[[Y_TOKEN3]]
// CHECK: %[[X_TOKEN3:.*]] = store_view_tko weak {{.*}} token = %[[X_TOKEN2]]
// CHECK: %[[Y_TOKEN4:.*]] = store_ptr_tko weak {{.*}} token=%[[TOKENTUPLE]]#1
"""  # noqa: E501


AcquireIfElseCheckDirective = """\
// CHECK: %[[TOKEN0:.*]] = make_token
// CHECK: %[[VAL1:.*]], %[[X_TOKEN1:.*]] = load_view_tko weak {{.*}} token = %[[TOKEN0]]
// CHECK: %[[X_TOKEN2:.*]] = join_tokens %[[TOKEN0]], %[[X_TOKEN1]]
// CHECK: %[[TOKENTUPLE:.*]]:3 = if
// CHECK:     %[[VAL2:.*]], %[[Y_TOKEN1:.*]] = atomic_rmw_tko acquire {{.*}} token=%[[TOKEN0]]
// CHECK:     yield %[[VAL2]], %[[Y_TOKEN1]], %[[Y_TOKEN1]]
// CHECK: else
// CHECK:     %[[VAL3:.*]], %[[Y_TOKEN2:.*]] = load_ptr_tko weak {{.*}} token=%[[TOKEN0]]
// CHECK:     %[[Y_TOKEN3:.*]] = join_tokens %[[TOKEN0]], %[[Y_TOKEN2]]
// CHECK:     yield %[[VAL3]], %[[Y_TOKEN3]], %[[TOKEN0]]
// CHECK: %[[X_TOKEN3:.*]] = join_tokens %[[X_TOKEN2]], %[[TOKENTUPLE]]#2
// CHECK: %[[X_TOKEN4:.*]] = store_view_tko weak {{.*}} token = %[[X_TOKEN3]]
// CHECK: %[[Y_TOKEN4:.*]] = join_tokens %[[TOKENTUPLE]]#1, %[[TOKENTUPLE]]#2
// CHECK: %[[Y_TOKEN5:.*]] = store_ptr_tko weak {{.*}} token=%[[Y_TOKEN4]]
"""  # noqa: E501


ReleaseIfElseCheckDirective = """\
// CHECK: %[[TOKEN0:.*]] = make_token
// CHECK: %[[VAL1:.*]], %[[X_TOKEN1:.*]] = load_view_tko weak {{.*}} token = %[[TOKEN0]]
// CHECK: %[[X_TOKEN2:.*]] = join_tokens %[[TOKEN0]], %[[X_TOKEN1]]
// CHECK: %[[TOKENTUPLE:.*]]:2 = if
// CHECK:     %[[JOINT_Y_TOKEN:.*]] = join_tokens %[[TOKEN0]], %[[X_TOKEN2]]
// CHECK:     %[[VAL2:.*]], %[[Y_TOKEN1:.*]] = atomic_rmw_tko release {{.*}} token=%[[JOINT_Y_TOKEN]]
// CHECK:     yield %[[VAL2]], %[[Y_TOKEN1]]
// CHECK: else
// CHECK:     %[[VAL3:.*]], %[[Y_TOKEN2:.*]] = load_ptr_tko weak {{.*}} token=%[[TOKEN0]]
// CHECK:     %[[Y_TOKEN3:.*]] = join_tokens %[[TOKEN0]], %[[Y_TOKEN2]]
// CHECK:     yield %[[VAL3]], %[[Y_TOKEN3]]
// CHECK: %[[X_TOKEN3:.*]] = store_view_tko weak {{.*}} token = %[[X_TOKEN2]]
// CHECK: %[[Y_TOKEN4:.*]] = store_ptr_tko weak {{.*}} token=%[[TOKENTUPLE]]#1
"""  # noqa: E501


AcqRelIfElseCheckDirective = """\
// CHECK: %[[TOKEN0:.*]] = make_token
// CHECK: %[[VAL1:.*]], %[[X_TOKEN1:.*]] = load_view_tko weak {{.*}} token = %[[TOKEN0]]
// CHECK: %[[X_TOKEN2:.*]] = join_tokens %[[TOKEN0]], %[[X_TOKEN1]]
// CHECK: %[[TOKENTUPLE:.*]]:3 = if
// CHECK:     %[[JOINT_Y_TOKEN:.*]] = join_tokens %[[TOKEN0]], %[[X_TOKEN2]]
// CHECK:     %[[VAL2:.*]], %[[Y_TOKEN1:.*]] = atomic_rmw_tko acq_rel {{.*}} token=%[[JOINT_Y_TOKEN]]
// CHECK:     yield %[[VAL2]], %[[Y_TOKEN1]], %[[Y_TOKEN1]]
// CHECK: else
// CHECK:     %[[VAL3:.*]], %[[Y_TOKEN2:.*]] = load_ptr_tko weak {{.*}} token=%[[TOKEN0]]
// CHECK:     %[[Y_TOKEN3:.*]] = join_tokens %[[TOKEN0]], %[[Y_TOKEN2]]
// CHECK:     yield %[[VAL3]], %[[Y_TOKEN3]], %[[TOKEN0]]
// CHECK: %[[X_TOKEN3:.*]] = join_tokens %[[X_TOKEN2]], %[[TOKENTUPLE]]#2
// CHECK: %[[X_TOKEN4:.*]] = store_view_tko weak {{.*}} token = %[[X_TOKEN3]]
// CHECK: %[[Y_TOKEN4:.*]] = join_tokens %[[TOKENTUPLE]]#1, %[[TOKENTUPLE]]#2
// CHECK: %[[Y_TOKEN5:.*]] = store_ptr_tko weak {{.*}} token=%[[Y_TOKEN4]]
"""  # noqa: E501


RelaxedForLoopCheckDirective = """\
// CHECK: %[[TOKEN0:.*]] = make_token
// CHECK: %[[VAL1:.*]], %[[X_TOKEN1:.*]] = load_view_tko weak {{.*}} token = %[[TOKEN0]]
// CHECK: %[[X_TOKEN2:.*]] = join_tokens %[[TOKEN0]], %[[X_TOKEN1]]
// CHECK: %[[TOKENTUPLE:.*]]:2 = for {{.*}} iter_values(
// CHECK-SAME: %[[TKNARG0:.*]] = %[[TOKEN0]], %[[STRONGARG:.*]] = %[[TOKEN0]])
// CHECK:     %[[JOINT_Y_TOKEN:.*]] = join_tokens %[[TKNARG0]], %[[STRONGARG]]
// CHECK:     %[[VAL2:.*]], %[[Y_TOKEN1:.*]] = atomic_rmw_tko relaxed {{.*}} token=%[[JOINT_Y_TOKEN]]
// CHECK:     %[[Y_TOKEN2:.*]] = store_ptr_tko weak {{.*}} token=%[[Y_TOKEN1]]
// CHECK:     continue %[[Y_TOKEN2]], %[[Y_TOKEN1]]
// CHECK: %[[X_TOKEN3:.*]] = store_view_tko weak {{.*}} token = %[[X_TOKEN2]]
"""  # noqa: E501


AcquireForLoopCheckDirective = """\
// CHECK: %[[TOKEN0:.*]] = make_token
// CHECK: %[[VAL1:.*]], %[[X_TOKEN1:.*]] = load_view_tko weak {{.*}} token = %[[TOKEN0]]
// CHECK: %[[X_TOKEN2:.*]] = join_tokens %[[TOKEN0]], %[[X_TOKEN1]]
// CHECK: %[[TOKENTUPLE:.*]]:3 = for {{.*}} iter_values(
// CHECK-SAME: %[[TKNARG0:.*]] = %[[TOKEN0]], %[[TKNARG2:.*]] = %[[TOKEN0]], %[[STRONGARG:.*]] = %[[TOKEN0]])
// CHECK:     %[[JOINT_Y_TOKEN:.*]] = join_tokens %[[TKNARG0]], %[[TKNARG2]], %[[STRONGARG]]
// CHECK:     %[[VAL2:.*]], %[[Y_TOKEN1:.*]] = atomic_rmw_tko acquire {{.*}} token=%[[JOINT_Y_TOKEN]]
// CHECK:     %[[Y_TOKEN2:.*]] = store_ptr_tko weak {{.*}} token=%[[Y_TOKEN1]]
// CHECK:     continue %[[Y_TOKEN2]], %[[Y_TOKEN1]], %[[Y_TOKEN1]]
// CHECK: %[[X_TOKEN3:.*]] = join_tokens %[[X_TOKEN2]], %[[TOKENTUPLE]]#1
// CHECK: %[[X_TOKEN4:.*]] = store_view_tko weak {{.*}} token = %[[X_TOKEN3]]
"""  # noqa: E501


ReleaseForLoopCheckDirective = """\
// CHECK: %[[TOKEN0:.*]] = make_token
// CHECK: %[[VAL1:.*]], %[[X_TOKEN1:.*]] = load_view_tko weak {{.*}} token = %[[TOKEN0]]
// CHECK: %[[X_TOKEN2:.*]] = join_tokens %[[TOKEN0]], %[[X_TOKEN1]]
// CHECK: %[[TOKENTUPLE:.*]]:2 = for {{.*}} iter_values(
// CHECK-SAME: %[[TKNARG0:.*]] = %[[TOKEN0]], %[[STRONGARG:.*]] = %[[TOKEN0]])
// CHECK:     %[[JOINT_Y_TOKEN:.*]] = join_tokens %[[TKNARG0]], %[[X_TOKEN2]], %[[STRONGARG]]
// CHECK:     %[[VAL2:.*]], %[[Y_TOKEN1:.*]] = atomic_rmw_tko release {{.*}} token=%[[JOINT_Y_TOKEN]]
// CHECK:     %[[Y_TOKEN2:.*]] = store_ptr_tko weak {{.*}} token=%[[Y_TOKEN1]]
// CHECK:     continue %[[Y_TOKEN2]], %[[Y_TOKEN1]]
// CHECK: %[[X_TOKEN3:.*]] = store_view_tko weak {{.*}} token = %[[X_TOKEN2]]
"""  # noqa: E501


AcqRelForLoopCheckDirective = """\
// CHECK: %[[TOKEN0:.*]] = make_token
// CHECK: %[[VAL1:.*]], %[[X_TOKEN1:.*]] = load_view_tko weak {{.*}} token = %[[TOKEN0]]
// CHECK: %[[X_TOKEN2:.*]] = join_tokens %[[TOKEN0]], %[[X_TOKEN1]]
// CHECK: %[[TOKENTUPLE:.*]]:3 = for {{.*}} iter_values(
// CHECK-SAME: %[[TKNARG0:.*]] = %[[TOKEN0]], %[[TKNARG1:.*]] = %[[TOKEN0]], %[[STRONGARG:.*]] = %[[TOKEN0]])
// CHECK:     %[[JOINT_Y_TOKEN:.*]] = join_tokens %[[TKNARG0]], %[[X_TOKEN2]], %[[TKNARG1]], %[[STRONGARG]]
// CHECK:     %[[VAL2:.*]], %[[Y_TOKEN1:.*]] = atomic_rmw_tko acq_rel {{.*}} token=%[[JOINT_Y_TOKEN]]
// CHECK:     %[[Y_TOKEN2:.*]] = store_ptr_tko weak {{.*}} token=%[[Y_TOKEN1]]
// CHECK:     continue %[[Y_TOKEN2]], %[[Y_TOKEN1]], %[[Y_TOKEN1]]
// CHECK: %[[X_TOKEN3:.*]] = join_tokens %[[X_TOKEN2]], %[[TOKENTUPLE]]#1
// CHECK: %[[X_TOKEN4:.*]] = store_view_tko weak {{.*}} token = %[[X_TOKEN3]]
"""  # noqa: E501


RelaxedWhileLoopCheckDirective = """\
// CHECK: %[[TOKEN0:.*]] = make_token
// CHECK: %[[VAL1:.*]], %[[X_TOKEN1:.*]] = load_view_tko weak {{.*}} token = %[[TOKEN0]]
// CHECK: %[[X_TOKEN2:.*]] = join_tokens %[[TOKEN0]], %[[X_TOKEN1]]
// CHECK: %[[VAL2:.*]], %[[X_TOKEN3:.*]] = atomic_rmw_tko relaxed {{.*}} token=%[[X_TOKEN2]]
// CHECK: %[[TOKENTUPLE:.*]]:3 = loop iter_values(
// CHECK-SAME: {{.*}}, %[[TKNARG0:.*]] = %[[TOKEN0]], %[[STRONGARG:.*]] = %[[X_TOKEN3]])
// CHECK:     else
// CHECK:         break {{.*}}, %[[TKNARG0]], %[[STRONGARG]]
// CHECK:     %[[JOINT_Y_TOKEN:.*]] = join_tokens %[[TKNARG0]], %[[STRONGARG]]
// CHECK:     %[[VAL3:.*]], %[[Y_TOKEN1:.*]] = atomic_rmw_tko relaxed {{.*}} token=%[[JOINT_Y_TOKEN]]
// CHECK:     %[[Y_TOKEN2:.*]] = store_ptr_tko weak {{.*}} token=%[[Y_TOKEN1]]
// CHECK:     continue {{.*}}, %[[Y_TOKEN2]], %[[Y_TOKEN1]]
// CHECK: %[[X_TOKEN4:.*]] = store_view_tko weak {{.*}} token = %[[X_TOKEN3]]
"""  # noqa: E501


AcquireWhileLoopCheckDirective = """\
// CHECK: %[[TOKEN0:.*]] = make_token
// CHECK: %[[VAL1:.*]], %[[X_TOKEN1:.*]] = load_view_tko weak {{.*}} token = %[[TOKEN0]]
// CHECK: %[[X_TOKEN2:.*]] = join_tokens %[[TOKEN0]], %[[X_TOKEN1]]
// CHECK: %[[VAL2:.*]], %[[X_TOKEN3:.*]] = atomic_rmw_tko acquire {{.*}} token=%[[X_TOKEN2]]
// CHECK: %[[TOKENTUPLE:.*]]:4 = loop iter_values(
// CHECK-SAME: {{.*}}, %[[TKNARG0:.*]] = %[[TOKEN0]], %[[TKNARG1:.*]] = %[[X_TOKEN3]], %[[STRONGARG:.*]] = %[[X_TOKEN3]])
// CHECK:     else
// CHECK:         break {{.*}}, %[[TKNARG0]], %[[TKNARG1]], %[[STRONGARG]]
// CHECK:     %[[JOINT_Y_TOKEN:.*]] = join_tokens %[[TKNARG0]], %[[TKNARG1]], %[[STRONGARG]]
// CHECK:     %[[VAL3:.*]], %[[Y_TOKEN1:.*]] = atomic_rmw_tko acquire {{.*}} token=%[[JOINT_Y_TOKEN]]
// CHECK:     %[[Y_TOKEN2:.*]] = store_ptr_tko weak {{.*}} token=%[[Y_TOKEN1]]
// CHECK:     continue {{.*}}, %[[Y_TOKEN2]], %[[Y_TOKEN1]], %[[Y_TOKEN1]]
// CHECK: %[[X_TOKEN4:.*]] = join_tokens %[[X_TOKEN3]], %[[TOKENTUPLE]]#2
// CHECK: %[[X_TOKEN5:.*]] = store_view_tko weak {{.*}} token = %[[X_TOKEN4]]
"""  # noqa: E501


ReleaseWhileLoopCheckDirective = """\
// CHECK: %[[TOKEN0:.*]] = make_token
// CHECK: %[[VAL1:.*]], %[[X_TOKEN1:.*]] = load_view_tko weak {{.*}} token = %[[TOKEN0]]
// CHECK: %[[X_TOKEN2:.*]] = join_tokens %[[TOKEN0]], %[[X_TOKEN1]]
// CHECK: %[[VAL2:.*]], %[[X_TOKEN3:.*]] = atomic_rmw_tko release {{.*}} token=%[[X_TOKEN2]]
// CHECK: %[[TOKENTUPLE:.*]]:3 = loop iter_values(
// CHECK-SAME: {{.*}}, %[[TKNARG0:.*]] = %[[TOKEN0]], %[[STRONGARG:.*]] = %[[X_TOKEN3]])
// CHECK:     else
// CHECK:         break {{.*}}, %[[TKNARG0]], %[[STRONGARG]]
// CHECK:     %[[JOINT_Y_TOKEN:.*]] = join_tokens %[[TKNARG0]], %[[X_TOKEN3]], %[[STRONGARG]]
// CHECK:     %[[VAL3:.*]], %[[Y_TOKEN1:.*]] = atomic_rmw_tko release {{.*}} token=%[[JOINT_Y_TOKEN]]
// CHECK:     %[[Y_TOKEN2:.*]] = store_ptr_tko weak {{.*}} token=%[[Y_TOKEN1]]
// CHECK:     continue {{.*}}, %[[Y_TOKEN2]], %[[Y_TOKEN1]]
// CHECK: %[[X_TOKEN4:.*]] = store_view_tko weak {{.*}} token = %[[X_TOKEN3]]
"""  # noqa: E501


AcqRelWhileLoopCheckDirective = """\
// CHECK: %[[TOKEN0:.*]] = make_token
// CHECK: %[[VAL1:.*]], %[[X_TOKEN1:.*]] = load_view_tko weak {{.*}} token = %[[TOKEN0]]
// CHECK: %[[X_TOKEN2:.*]] = join_tokens %[[TOKEN0]], %[[X_TOKEN1]]
// CHECK: %[[VAL2:.*]], %[[X_TOKEN3:.*]] = atomic_rmw_tko acq_rel {{.*}} token=%[[X_TOKEN2]]
// CHECK: %[[TOKENTUPLE:.*]]:4 = loop iter_values(
// CHECK-SAME: {{.*}}, %[[TKNARG0:.*]] = %[[TOKEN0]], %[[TKNARG1:.*]] = %[[X_TOKEN3]], %[[STRONGARG:.*]] = %[[X_TOKEN3]])
// CHECK:     else
// CHECK:         break {{.*}}, %[[TKNARG0]], %[[TKNARG1]], %[[STRONGARG]]
// CHECK:     %[[JOINT_Y_TOKEN:.*]] = join_tokens %[[TKNARG0]], %[[X_TOKEN3]], %[[TKNARG1]], %[[STRONGARG]]
// CHECK:     %[[VAL3:.*]], %[[Y_TOKEN1:.*]] = atomic_rmw_tko acq_rel {{.*}} token=%[[JOINT_Y_TOKEN]]
// CHECK:     %[[Y_TOKEN2:.*]] = store_ptr_tko weak {{.*}} token=%[[Y_TOKEN1]]
// CHECK:     continue {{.*}}, %[[Y_TOKEN2]], %[[Y_TOKEN1]], %[[Y_TOKEN1]]
// CHECK: %[[X_TOKEN4:.*]] = join_tokens %[[X_TOKEN3]], %[[TOKENTUPLE]]#2
// CHECK: %[[X_TOKEN5:.*]] = store_view_tko weak {{.*}} token = %[[X_TOKEN4]]
"""  # noqa: E501


class TestMemoryOrderMLIR(MLIRTestBase):

    def make_no_control_flow_kernel(memory_order):
        @ct.kernel
        def no_control_flow_kernel(X, Y, n: int, TILE: ct.Constant[int]):
            tx = ct.load(X, index=(0,), shape=(TILE,))
            y_scalar = ct.atomic_add(Y, 0, 1, memory_order=memory_order)
            ct.store(X, index=(0,), tile=tx + 1)
            ct.scatter(Y, 0, y_scalar + 1)

        return no_control_flow_kernel

    def make_if_else_kernel(memory_order: ct.MemoryOrder):
        @ct.kernel
        def if_else_kernel(X, Y, n: int, TILE: ct.Constant[int]):
            tx = ct.load(X, index=(0,), shape=(TILE,))
            if n:
                y_scalar = ct.atomic_add(Y, 0, 1, memory_order=memory_order)
            else:
                y_scalar = ct.gather(Y, 0)
            ct.store(X, index=(0,), tile=tx + 1)
            ct.scatter(Y, 0, y_scalar + 1)

        return if_else_kernel

    def make_for_loop_kernel(memory_order: ct.MemoryOrder):
        @ct.kernel
        def for_loop_kernel(X, Y, n: int, TILE: ct.Constant[int]):
            tx = ct.load(X, index=(0,), shape=(TILE,))
            for i in range(n):
                y_scalar = ct.atomic_add(Y, 0, 1, memory_order=memory_order)
                ct.scatter(Y, 0, y_scalar + 1)
            ct.store(X, index=(0,), tile=tx + 1)

        return for_loop_kernel

    def make_while_loop_kernel(memory_order: ct.MemoryOrder):
        @ct.kernel
        def while_loop_kernel(X, Y, n: int, TILE: ct.Constant[int]):
            tx = ct.load(X, index=(0,), shape=(TILE,))
            ct.atomic_add(X, 0, 1, memory_order=memory_order)
            i = 0
            while i < n:
                y_scalar = ct.atomic_add(Y, 0, 1, memory_order=memory_order)
                ct.scatter(Y, 0, y_scalar + 1)
                i += 1
            ct.store(X, index=(0,), tile=tx + 1)

        return while_loop_kernel

    kernel_directive_map = {
        "no_control_flow_kernel": {
            ct.MemoryOrder.RELAXED: RelaxedNoControlFlowCheckDirective,
            ct.MemoryOrder.ACQUIRE: AcquireNoControlFlowCheckDirective,
            ct.MemoryOrder.RELEASE: ReleaseNoControlFlowCheckDirective,
            ct.MemoryOrder.ACQ_REL: AcqRelNoControlFlowCheckDirective,
        },
        "if_else_kernel": {
            ct.MemoryOrder.RELAXED: RelaxedIfElseCheckDirective,
            ct.MemoryOrder.ACQUIRE: AcquireIfElseCheckDirective,
            ct.MemoryOrder.RELEASE: ReleaseIfElseCheckDirective,
            ct.MemoryOrder.ACQ_REL: AcqRelIfElseCheckDirective,
        },
        "for_loop_kernel": {
            ct.MemoryOrder.RELAXED: RelaxedForLoopCheckDirective,
            ct.MemoryOrder.ACQUIRE: AcquireForLoopCheckDirective,
            ct.MemoryOrder.RELEASE: ReleaseForLoopCheckDirective,
            ct.MemoryOrder.ACQ_REL: AcqRelForLoopCheckDirective,
        },
        "while_loop_kernel": {
            ct.MemoryOrder.RELAXED: RelaxedWhileLoopCheckDirective,
            ct.MemoryOrder.ACQUIRE: AcquireWhileLoopCheckDirective,
            ct.MemoryOrder.RELEASE: ReleaseWhileLoopCheckDirective,
            ct.MemoryOrder.ACQ_REL: AcqRelWhileLoopCheckDirective,
        }
    }

    @override
    def compile_kernel(self, kernel):
        tile_size = 1024
        X = torch.arange(tile_size, device="cuda:0", dtype=torch.int32)
        Y = torch.arange(tile_size, device="cuda:0", dtype=torch.int32)
        n = 10
        bytecode = get_bytecode(kernel, (X, Y, n, tile_size))
        return bytecode

    @pytest.mark.parametrize("make_kernel", [
        make_no_control_flow_kernel, make_if_else_kernel,
        make_for_loop_kernel, make_while_loop_kernel])
    @pytest.mark.parametrize("memory_order", [
        ct.MemoryOrder.RELAXED, ct.MemoryOrder.ACQUIRE,
        ct.MemoryOrder.RELEASE, ct.MemoryOrder.ACQ_REL])
    @override
    def test_mlir(self, make_kernel, memory_order):
        kernel = make_kernel(memory_order)
        check_directive = self.kernel_directive_map[kernel._pyfunc.__name__][memory_order]
        super().test_mlir(kernel, check_directive)


IfElseAliasCheckDirective = """\
// CHECK: %[[TOKEN0:.*]] = make_token
// CHECK: {{.*}}, %[[X_TOKEN1:.*]] = load_view_tko weak {{.*}} token = %[[TOKEN0]]
// CHECK: %[[X_TOKEN2:.*]] = join_tokens %[[TOKEN0]], %[[X_TOKEN1]]
// CHECK: %[[JOINT_TOKEN1:.*]] = join_tokens %[[TOKEN0]], %[[X_TOKEN2]]
// CHECK: %[[UNI_TOKEN1:.*]] = store_view_tko {{.*}} token = %[[JOINT_TOKEN1]]
// CHECK: %[[JOINT_TOKEN2:.*]] = join_tokens %[[TOKEN0]], %[[UNI_TOKEN1]]
// CHECK: %[[Y_TOKEN1:.*]] = store_view_tko {{.*}} token = %[[JOINT_TOKEN2]]
// CHECK: %[[JOINT_TOKEN3:.*]] = join_tokens %[[UNI_TOKEN1]], %[[TOKEN0]], %[[Y_TOKEN1]]
// CHECK: {{.*}}, %[[UNI_TOKEN2:.*]] = load_view_tko weak {{.*}} token = %[[JOINT_TOKEN3]]
// CHECK: %[[UNI_TOKEN3:.*]] = join_tokens %[[UNI_TOKEN1]], %[[UNI_TOKEN2]]
// CHECK: %[[JOINT_TOKEN4:.*]] = join_tokens %[[X_TOKEN2]], %[[UNI_TOKEN3]]
// CHECK: %[[X_TOKEN3:.*]] = store_view_tko {{.*}} token = %[[JOINT_TOKEN4]]
"""  # noqa: E501


ForLoopAliasCheckDirective = """\
// CHECK: %[[TOKEN0:.*]] = make_token
// CHECK: %[[X_TOKEN1:.*]] = store_view_tko {{.*}} token = %[[TOKEN0]]
// CHECK: %[[Y_TOKEN1:.*]] = store_view_tko {{.*}} token = %[[TOKEN0]]
// CHECK: %[[LOOP_RESULTS:.*]]:6 = for {{.*}} iter_values(
// CHECK-SAME: {{.*}}, {{.*}}, {{.*}}, %[[UNI_TKNARG0:.*]] = %[[TOKEN0]],
// CHECK-SAME: %[[Y_TKNARG0:.*]] = %[[Y_TOKEN1]], %[[Y_TKNARG1:.*]] = %[[Y_TOKEN1]])
// CHECK:     %[[JOINT_TOKEN2:.*]] = join_tokens %[[TOKEN0]], %[[X_TOKEN1]], %[[Y_TKNARG1]]
// CHECK:     {{.*}}, %[[UNI_TOKEN2:.*]] = load_view_tko weak {{.*}} token = %[[JOINT_TOKEN2]]
// CHECK:     %[[UNI_TOKEN3:.*]] = join_tokens %[[UNI_TKNARG0]], %[[UNI_TOKEN2]]
// CHECK:     %[[JOINT_TOKEN3:.*]] = join_tokens %[[Y_TKNARG0]], %[[UNI_TOKEN3]]
// CHECK:     %[[Y_TOKEN2:.*]] = store_view_tko {{.*}} token = %[[JOINT_TOKEN3]]
// CHECK:     continue  {{.*}}, {{.*}}, {{.*}}, %[[UNI_TOKEN3]], %[[Y_TOKEN2]], %[[Y_TOKEN2]]
// CHECK: %[[JOINT_TOKEN4:.*]] = join_tokens %[[LOOP_RESULTS]]#4, %[[LOOP_RESULTS]]#3
// CHECK: %[[Y_TOKEN3:.*]] = store_view_tko {{.*}} token = %[[JOINT_TOKEN4]]
// CHECK: %[[Z_TOKEN1:.*]] = store_view_tko {{.*}} token = %[[TOKEN0]]
"""  # noqa: E501


WhileLoopAliasCheckDirective = """
// CHECK: %[[TOKEN0:.*]] = make_token
// CHECK: %[[X_TOKEN1:.*]] = store_view_tko {{.*}} token = %[[TOKEN0]]
// CHECK: %[[Y_TOKEN1:.*]] = store_view_tko {{.*}} token = %[[TOKEN0]]
// CHECK: %[[JOINT_TOKEN2:.*]] = join_tokens %[[TOKEN0]], %[[X_TOKEN1]], %[[Y_TOKEN1]]
// CHECK: %[[UNI_TOKEN1:.*]] = store_view_tko {{.*}} token = %[[JOINT_TOKEN2]]
// CHECK: %[[JOINT_TOKEN4:.*]] = join_tokens %[[Y_TOKEN1]], %[[UNI_TOKEN1]]
// CHECK: %[[Y_TOKEN2:.*]] = store_view_tko {{.*}} token = %[[JOINT_TOKEN4]]
"""  # noqa: E501


ControlFlowTupleAliasCheckDirective = """\
// CHECK: %[[TOKEN0:.*]] = make_token
// CHECK: %[[X_TOKEN1:.*]] = store_view_tko {{.*}} token = %[[TOKEN0]]
// CHECK: %[[Y_TOKEN1:.*]] = store_view_tko {{.*}} token = %[[TOKEN0]]
// CHECK: %[[LOOP_RESULTS:.*]]:4 = for {{.*}} iter_values(
// CHECK-SAME: {{.*}}, {{.*}}, %[[Y_TKNARG0:.*]] = %[[Y_TOKEN1]], %[[Y_TKNARG1:.*]] = %[[Y_TOKEN1]])
// CHECK:     %[[IFELSE_RESULTS:.*]]:4 = if
// CHECK:         %[[Y_TOKEN2:.*]] = store_view_tko {{.*}} token = %[[Y_TKNARG0]]
// CHECK:         yield {{.*}}, {{.*}}, %[[Y_TOKEN2]], %[[Y_TOKEN2]]
// CHECK:     else
// CHECK:         %[[Y_TOKEN3:.*]] = store_view_tko {{.*}} token = %[[Y_TKNARG0]]
// CHECK:         yield {{.*}}, {{.*}}, %[[Y_TOKEN3]], %[[Y_TOKEN3]]
// CHECK:     continue {{.*}}, {{.*}}, %[[IFELSE_RESULTS]]#2, %[[IFELSE_RESULTS]]#3
// CHECK: {{.*}}, %[[Y_TOKEN4:.*]] = load_view_tko weak {{.*}} token = %[[LOOP_RESULTS]]#3
// CHECK: %[[Y_TOKEN5:.*]] = join_tokens %[[LOOP_RESULTS]]#2, %[[Y_TOKEN4]]
// CHECK: %[[Y_TOKEN6:.*]] = store_view_tko {{.*}} token = %[[Y_TOKEN5]]
// CHECK: %[[X_TOKEN2:.*]] = store_view_tko {{.*}} token = %[[X_TOKEN1]]
"""  # noqa: E501


class TestRuntimeAlias(MLIRTestBase):

    def ifelse_alias(X, Y, _Z, n: int, TILE: ct.Constant[int]):
        tx = ct.load(X, index=(0,), shape=(TILE,))
        if n:
            alias = Y
        else:
            alias = X
        ct.store(alias, index=(0,), tile=tx)
        ct.store(Y, index=(0,), tile=tx)
        ta = ct.load(alias, index=(0,), shape=(TILE,))
        ct.store(X, index=(0,), tile=ta)

    def for_loop_alias(X, Y, Z, n: int, TILE: ct.Constant[int]):
        alias = X
        ct.store(alias, index=(0,), tile=ct.full((TILE,), 1, dtype=X.dtype))
        ct.store(Y, index=(0,), tile=ct.full((TILE,), 2, dtype=X.dtype))
        ta = ct.zeros((TILE,), dtype=X.dtype)
        for i in range(n):
            alias2 = alias
            ta = ct.load(alias2, index=(i,), shape=(TILE,))
            alias = Y
            ct.store(alias, index=(i,), tile=ta)
        ct.store(Y, index=(0,), tile=ta)
        ct.store(Z, index=(0,), tile=ct.full((TILE,), 3, dtype=X.dtype))

    def while_loop_alias(X, Y, _Z, n: int, TILE: ct.Constant[int]):
        alias = X
        ct.store(alias, index=(0,), tile=ct.full((TILE,), 1, dtype=X.dtype))
        ct.store(Y, index=(0,), tile=ct.full((TILE,), 2, dtype=X.dtype))
        i = 0
        while True:
            if i == n:
                break
            alias = Y
            i += 1
        ct.store(alias, index=(0,), tile=ct.full((TILE,), 2, dtype=X.dtype))
        ct.store(Y, index=(0,), tile=ct.full((TILE,), 3, dtype=X.dtype))

    def control_flow_tuple_alias(X, Y, _Z, n: int, TILE: ct.Constant[int]):
        ct.store(X, index=(0,), tile=ct.full((TILE,), 1, dtype=X.dtype))
        ct.store(Y, index=(0,), tile=ct.full((TILE,), 2, dtype=X.dtype))
        alias = Y
        for i in range(n):
            if i:
                alias = (Y, X)[0]
                ct.store(alias, index=(i,), tile=ct.full((TILE,), 4, dtype=X.dtype))
            else:
                alias = Y
                ct.store(alias, index=(i,), tile=ct.full((TILE,), 5, dtype=X.dtype))
        ty = ct.load(Y, index=(0,), shape=(TILE,))
        ct.store(alias, index=(0,), tile=ty)
        ct.store(X, index=(0,), tile=ty)

    @override
    def compile_kernel(self, kernel):
        tile_size = 128
        X = torch.arange(tile_size, device="cuda:0", dtype=torch.int32)
        Y = torch.arange(tile_size, device="cuda:0", dtype=torch.int32)
        Z = torch.arange(tile_size, device="cuda:0", dtype=torch.int32)
        bytecode = get_bytecode(kernel, (X, Y, Z, 10, tile_size))
        return bytecode

    @pytest.mark.parametrize("kernel, check_directive", make_cases(
        (ifelse_alias, IfElseAliasCheckDirective),
        (for_loop_alias, ForLoopAliasCheckDirective),
        (while_loop_alias, WhileLoopAliasCheckDirective),
        (control_flow_tuple_alias, ControlFlowTupleAliasCheckDirective)),
    )
    @override
    def test_mlir(self, kernel, check_directive):
        super().test_mlir(kernel, check_directive)


ArrayViewLoadStoreCheckDirective = """\
// CHECK: %[[TOKEN0:.*]] = make_token
// CHECK: %[[VAL1:.*]], %[[TOKEN1:.*]] = load_view_tko {{.*}} token = %[[TOKEN0]]
// CHECK: %[[TOKEN2:.*]] = join_tokens %[[TOKEN0]], %[[TOKEN1]]
// CHECK: %[[TOKEN3:.*]] = store_view_tko {{.*}} token = %[[TOKEN2]]
// CHECK: %[[VAL2:.*]], %[[TOKEN4:.*]] = load_view_tko {{.*}} token = %[[TOKEN3]]
// CHECK: %[[TOKEN5:.*]] = join_tokens %[[TOKEN3]], %[[TOKEN4]]
// CHECK: %[[TOKEN6:.*]] = store_view_tko {{.*}} token = %[[TOKEN5]]
"""


ArrayViewForLoopCheckDirective = """\
// CHECK: %[[TOKEN0:.*]] = make_token
// CHECK: %[[TOKENPAIR:.*]]:2 = for {{.*}} iter_values(
// CHECK-SAME: %[[TKNARG0:.*]] = %[[TOKEN0]], %[[TKNARG1:.*]] = %[[TOKEN0]])
// CHECK:     %[[VAL1:.*]], %[[TOKEN1:.*]] = load_view_tko {{.*}} token = %[[TKNARG1]]
// CHECK:     %[[TOKEN2:.*]] = join_tokens %[[TKNARG0]], %[[TOKEN1]]
// CHECK:     %[[TOKEN3:.*]] = store_view_tko {{.*}} token = %[[TOKEN2]]
// CHECK:     continue %[[TOKEN3]], %[[TOKEN3]]
// CHECK: %[[TOKEN4:.*]] = store_view_tko {{.*}} token = %[[TOKENPAIR]]#0
"""


ArrayViewWhileLoopCheckDirective = """\
// CHECK: %[[TOKEN0:.*]] = make_token
// CHECK: %[[VAL1:.*]], %[[TOKEN1:.*]] = load_view_tko {{.*}} token = %[[TOKEN0]]
// CHECK: %[[TOKEN2:.*]] = join_tokens %[[TOKEN0]], %[[TOKEN1]]
// CHECK: %[[TOKENQUARTET:.*]]:4 = loop iter_values(
// CHECK-SAME: {{.*}}, {{.*}}, %[[TKNARG0:.*]] = %[[TOKEN2]], %[[TKNARG1:.*]] = %[[TOKEN0]])
// CHECK:     else
// CHECK:         break {{.*}}, {{.*}}, %[[TKNARG0]], %[[TKNARG1]]
// CHECK:     %[[VAL3:.*]], %[[TOKEN3:.*]] = load_view_tko {{.*}} token = %[[TKNARG1]]
// CHECK:     %[[TOKEN4:.*]] = join_tokens %[[TKNARG0]], %[[TOKEN3]]
// CHECK:     %[[TOKEN5:.*]] = store_view_tko {{.*}} token = %[[TOKEN4]]
// CHECK:     continue {{.*}}, {{.*}}, %[[TOKEN5]], %[[TOKEN5]]
// CHECK: %[[TOKEN6:.*]] = store_view_tko {{.*}} token = %[[TOKENQUARTET]]#2
"""


ArrayViewIfElseCheckDirective = """\
// CHECK: %[[TOKEN0:.*]] = make_token
// CHECK: %[[VAL1:.*]], %[[TOKEN1:.*]] = load_view_tko {{.*}} token = %[[TOKEN0]]
// CHECK: %[[TOKEN2:.*]] = join_tokens %[[TOKEN0]], %[[TOKEN1]]
// CHECK: %[[TOKENPAIR:.*]]:2 = if
// CHECK:     %[[VAL3:.*]], %[[TOKEN3:.*]] = load_view_tko {{.*}} token = %[[TOKEN0]]
// CHECK:     %[[TOKEN4:.*]] = join_tokens %[[TOKEN2]], %[[TOKEN3]]
// CHECK:     yield %[[VAL3:.*]], %[[TOKEN4]]
// CHECK: else
// CHECK:     yield %[[VAL1:.*]], %[[TOKEN2]]
// CHECK: %[[TOKEN5:.*]] = store_view_tko {{.*}} token = %[[TOKENPAIR]]#1
"""


class TestArrayViewMLIR(MLIRTestBase):

    def array_slice_load_store(X, _n: int, TILE: ct.Constant[int]):
        first_half = X.slice(axis=0, start=0, stop=TILE)
        second_half = X.slice(axis=0, start=TILE, stop=2*TILE)
        tx = ct.load(first_half, index=(0,), shape=(TILE,))
        ct.store(second_half, index=(0,), tile=tx + 1)

        ty = ct.load(second_half, index=(0,), shape=(TILE,))
        ct.store(first_half, index=(0,), tile=ty)

    def array_slice_for_loop(X, n: int, TILE: ct.Constant[int]):
        for i in range(n):
            chunk = X.slice(axis=0, start=i*TILE, stop=(i+1)*TILE)
            tx = ct.load(chunk, index=(0,), shape=(TILE,))
            ct.store(chunk, index=(0,), tile=tx + 1)

        first_chunk = X.slice(axis=0, start=0, stop=TILE)
        ct.store(first_chunk, index=(0,), tile=ct.full((TILE,), 0, dtype=X.dtype))

    def array_slice_ifelse(X, cond: int, TILE: ct.Constant[int]):
        chunk = X.slice(axis=0, start=0, stop=TILE)
        tx = ct.load(chunk, index=(0,), shape=(TILE,))
        if cond:
            tx = ct.load(chunk, index=(0,), shape=(TILE,))
        ct.store(X, index=(0,), tile=tx)

    def tiled_view_load_store(X, _n: int, TILE: ct.Constant[int]):
        tv = X.tiled_view(TILE)
        tx = tv.load(0)
        tv.store(1, tx + 1)
        tv2 = X.tiled_view(TILE)
        ty = tv2.load(1)
        tv2.store(0, ty)

    def tiled_view_for_loop(X, n: int, TILE: ct.Constant[int]):
        tv = X.tiled_view(TILE)
        for i in range(n):
            tx = tv.load(i)
            tv.store(i, tx + 1)
        ct.store(X, (0,), ct.full((TILE,), 0, dtype=X.dtype))

    def array_slice_while_loop(X, n: int, TILE: ct.Constant[int]):
        chunk = X.slice(axis=0, start=0, stop=TILE)
        tx = ct.load(chunk, index=(0,), shape=(TILE,))
        i = 0
        while i < n:
            tx = ct.load(chunk, index=(0,), shape=(TILE,))
            ct.store(chunk, index=(0,), tile=tx + 1)
            i += 1
        ct.store(chunk, index=(0,), tile=tx)

    def tiled_view_ifelse(X, cond: int, TILE: ct.Constant[int]):
        tv = X.tiled_view(TILE)
        tx = tv.load(0)
        if cond:
            tx = tv.load(0)
        ct.store(X, (0,), tx)

    def tiled_view_while_loop(X, n: int, TILE: ct.Constant[int]):
        tv = X.tiled_view(TILE)
        tx = tv.load(0)
        i = 0
        while i < n:
            tx = tv.load(i)
            tv.store(i, tx + 1)
            i += 1
        tv.store(0, tx)

    def tiled_view_strided_load_store(X, _n: int, TILE: ct.Constant[int],
                                      STEP: ct.Constant[int]):
        tv = X.tiled_view(TILE, traversal_steps=STEP)
        tx = tv.load(0)
        tv.store(1, tx + 1)
        tv2 = X.tiled_view(TILE, traversal_steps=STEP)
        ty = tv2.load(1)
        tv2.store(0, ty)

    def tiled_view_strided_for_loop(X, n: int, TILE: ct.Constant[int],
                                    STEP: ct.Constant[int]):
        tv = X.tiled_view(TILE, traversal_steps=STEP)
        for i in range(n):
            tx = tv.load(i)
            tv.store(i, tx + 1)
        ct.store(X, (0,), ct.full((TILE,), 0, dtype=X.dtype))

    def tiled_view_strided_while_loop(X, n: int, TILE: ct.Constant[int],
                                      STEP: ct.Constant[int]):
        tv = X.tiled_view(TILE, traversal_steps=STEP)
        tx = tv.load(0)
        i = 0
        while i < n:
            tx = tv.load(i)
            tv.store(i, tx + 1)
            i += 1
        tv.store(0, tx)

    def tiled_view_strided_ifelse(X, cond: int, TILE: ct.Constant[int],
                                  STEP: ct.Constant[int]):
        tv = X.tiled_view(TILE, traversal_steps=STEP)
        tx = tv.load(0)
        if cond:
            tx = tv.load(0)
        ct.store(X, (0,), tx)

    @override
    def compile_kernel(self, kernel):
        tile_size = 1024
        X = torch.arange(tile_size * 2, device="cuda:0", dtype=torch.int32)
        return get_bytecode(kernel, (X, 2, tile_size))

    @pytest.mark.parametrize("kernel, check_directive", make_cases(
        (array_slice_load_store, ArrayViewLoadStoreCheckDirective),
        (array_slice_for_loop, ArrayViewForLoopCheckDirective),
        (array_slice_while_loop, ArrayViewWhileLoopCheckDirective),
        (array_slice_ifelse, ArrayViewIfElseCheckDirective),
        (tiled_view_load_store, ArrayViewLoadStoreCheckDirective),
        (tiled_view_for_loop, ArrayViewForLoopCheckDirective),
        (tiled_view_while_loop, ArrayViewWhileLoopCheckDirective),
        (tiled_view_ifelse, ArrayViewIfElseCheckDirective),
    ))
    @override
    def test_mlir(self, kernel, check_directive):
        super().test_mlir(kernel, check_directive)

    @requires_tileiras(BytecodeVersion.V_13_3)
    @pytest.mark.parametrize("kernel, check_directive", make_cases(
        (tiled_view_strided_load_store, ArrayViewLoadStoreCheckDirective),
        (tiled_view_strided_for_loop, ArrayViewForLoopCheckDirective),
        (tiled_view_strided_while_loop, ArrayViewWhileLoopCheckDirective),
        (tiled_view_strided_ifelse, ArrayViewIfElseCheckDirective),
    ))
    def test_strided_view_mlir(self, kernel, check_directive):
        tile_size = 1024
        X = torch.arange(tile_size * 2, device="cuda:0", dtype=torch.int32)
        bytecode = get_bytecode(kernel, (X, 2, tile_size, tile_size // 2))
        filecheck(bytecode, check_directive)


LoadAcquireStoreReleaseCheckDirective = """\
// CHECK: %[[TOKEN0:.*]] = make_token
// CHECK: %[[VAL1:.*]], %[[X_TOKEN1:.*]] = load_view_tko acquire device {{.*}} token = %[[TOKEN0]]
// CHECK: %[[TOKEN1:.*]] = join_tokens %[[TOKEN0]], %[[X_TOKEN1]]
// CHECK: %[[TOKEN2:.*]] = join_tokens %[[TOKEN1]], %[[X_TOKEN1]]
// CHECK: %[[TOKEN3:.*]] = store_view_tko release device {{.*}} token = %[[TOKEN2]]
"""  # noqa: E501

LoadRelaxedStoreRelaxedCheckDirective = """\
// CHECK: %[[TOKEN0:.*]] = make_token
// CHECK: %[[VAL1:.*]], %[[X_TOKEN1:.*]] = load_view_tko relaxed device {{.*}} token = %[[TOKEN0]]
// CHECK: %[[TOKEN1:.*]] = join_tokens %[[TOKEN0]], %[[X_TOKEN1]]
// CHECK: %[[TOKEN2:.*]] = join_tokens %[[TOKEN1]], %[[X_TOKEN1]]
// CHECK: %[[TOKEN3:.*]] = store_view_tko relaxed device {{.*}} token = %[[TOKEN2]]
"""  # noqa: E501

LoadAcquireStoreWeakCheckDirective = """\
// CHECK: %[[TOKEN0:.*]] = make_token
// CHECK: %[[VAL1:.*]], %[[X_TOKEN1:.*]] = load_view_tko acquire device {{.*}} token = %[[TOKEN0]]
// CHECK: store_view_tko weak
"""  # noqa: E501

LoadWeakStoreReleaseCheckDirective = """\
// CHECK: %[[TOKEN0:.*]] = make_token
// CHECK: %[[VAL1:.*]], %[[X_TOKEN1:.*]] = load_view_tko weak {{.*}} token = %[[TOKEN0]]
// CHECK: store_view_tko release device
"""  # noqa: E501

LoadAcquireStoreReleaseSysCheckDirective = """\
// CHECK: %[[TOKEN0:.*]] = make_token
// CHECK: %[[VAL1:.*]], %[[X_TOKEN1:.*]] = load_view_tko acquire sys {{.*}} token = %[[TOKEN0]]
// CHECK: %[[TOKEN1:.*]] = join_tokens %[[TOKEN0]], %[[X_TOKEN1]]
// CHECK: %[[TOKEN2:.*]] = join_tokens %[[TOKEN1]], %[[X_TOKEN1]]
// CHECK: %[[TOKEN3:.*]] = store_view_tko release sys {{.*}} token = %[[TOKEN2]]
"""  # noqa: E501

LoadStoreDefaultWeakCheckDirective = """\
// CHECK: %[[TOKEN0:.*]] = make_token
// CHECK: %[[VAL1:.*]], %[[X_TOKEN1:.*]] = load_view_tko weak {{.*}} token = %[[TOKEN0]]
// CHECK: store_view_tko weak
"""  # noqa: E501


class TestLoadStoreMemoryOrderMLIR(MLIRTestBase):

    def load_acquire_store_release(X, TILE: ct.Constant[int]):
        tx = ct.load(X, index=(0,), shape=(TILE,),
                     memory_order=ct.MemoryOrder.ACQUIRE,
                     memory_scope=ct.MemoryScope.DEVICE)
        ct.store(X, index=(0,), tile=tx,
                 memory_order=ct.MemoryOrder.RELEASE,
                 memory_scope=ct.MemoryScope.DEVICE)

    def load_relaxed_store_relaxed(X, TILE: ct.Constant[int]):
        tx = ct.load(X, index=(0,), shape=(TILE,),
                     memory_order=ct.MemoryOrder.RELAXED,
                     memory_scope=ct.MemoryScope.DEVICE)
        ct.store(X, index=(0,), tile=tx,
                 memory_order=ct.MemoryOrder.RELAXED,
                 memory_scope=ct.MemoryScope.DEVICE)

    def load_acquire_store_weak(X, TILE: ct.Constant[int]):
        tx = ct.load(X, index=(0,), shape=(TILE,),
                     memory_order=ct.MemoryOrder.ACQUIRE,
                     memory_scope=ct.MemoryScope.DEVICE)
        ct.store(X, index=(0,), tile=tx)

    def load_weak_store_release(X, TILE: ct.Constant[int]):
        tx = ct.load(X, index=(0,), shape=(TILE,))
        ct.store(X, index=(0,), tile=tx,
                 memory_order=ct.MemoryOrder.RELEASE,
                 memory_scope=ct.MemoryScope.DEVICE)

    def load_acquire_store_release_sys(X, TILE: ct.Constant[int]):
        tx = ct.load(X, index=(0,), shape=(TILE,),
                     memory_order=ct.MemoryOrder.ACQUIRE,
                     memory_scope=ct.MemoryScope.SYS)
        ct.store(X, index=(0,), tile=tx,
                 memory_order=ct.MemoryOrder.RELEASE,
                 memory_scope=ct.MemoryScope.SYS)

    def load_store_default_weak(X, TILE: ct.Constant[int]):
        tx = ct.load(X, index=(0,), shape=(TILE,))
        ct.store(X, index=(0,), tile=tx)

    @override
    def compile_kernel(self, kernel):
        tile_size = 1024
        X = torch.arange(tile_size, device="cuda:0", dtype=torch.int32)
        return get_bytecode(kernel, (X, tile_size))

    @pytest.mark.parametrize("kernel, check_directive", make_cases(
        (load_acquire_store_release, LoadAcquireStoreReleaseCheckDirective),
        (load_relaxed_store_relaxed, LoadRelaxedStoreRelaxedCheckDirective),
        (load_acquire_store_weak, LoadAcquireStoreWeakCheckDirective),
        (load_weak_store_release, LoadWeakStoreReleaseCheckDirective),
        (load_acquire_store_release_sys, LoadAcquireStoreReleaseSysCheckDirective),
        (load_store_default_weak, LoadStoreDefaultWeakCheckDirective),
    ))
    @override
    def test_mlir(self, kernel, check_directive):
        super().test_mlir(kernel, check_directive)


AcquireLoadCheckDirective = """\
// CHECK: %[[TOKEN0:.*]] = make_token
// CHECK: %[[TX:.*]], %[[X_TOKEN1:.*]] = load_view_tko weak {{.*}} token = %[[TOKEN0]]
// CHECK: %[[X_TOKEN2:.*]] = join_tokens %[[TOKEN0]], %[[X_TOKEN1]]
// CHECK: %[[TY:.*]], %[[Y_TOKEN1:.*]] = load_view_tko acquire device {{.*}} token = %[[TOKEN0]]
// CHECK: %[[Y_TOKEN2:.*]] = join_tokens %[[TOKEN0]], %[[Y_TOKEN1]]
// CHECK: %[[X_TOKEN3:.*]] = join_tokens %[[X_TOKEN2]], %[[Y_TOKEN1]]
// CHECK: %[[X_TOKEN4:.*]] = store_view_tko weak {{.*}} token = %[[X_TOKEN3]]
"""  # noqa: E501

ReleaseStoreCheckDirective = """\
// CHECK: %[[TOKEN0:.*]] = make_token
// CHECK: %[[TX:.*]], %[[X_TOKEN1:.*]] = load_view_tko weak {{.*}} token = %[[TOKEN0]]
// CHECK: %[[X_TOKEN2:.*]] = join_tokens %[[TOKEN0]], %[[X_TOKEN1]]
// CHECK: %[[TY:.*]], %[[Y_TOKEN1:.*]] = load_view_tko weak {{.*}} token = %[[TOKEN0]]
// CHECK: %[[Y_TOKEN2:.*]] = join_tokens %[[TOKEN0]], %[[Y_TOKEN1]]
// CHECK: %[[X_TOKEN3:.*]] = store_view_tko weak {{.*}} token = %[[X_TOKEN2]]
// CHECK: %[[Y_TOKEN3:.*]] = join_tokens %[[Y_TOKEN2]], %[[X_TOKEN3]]
// CHECK: %[[Y_TOKEN4:.*]] = store_view_tko release device {{.*}} token = %[[Y_TOKEN3]]
"""  # noqa: E501

WeakLoadStoreCheckDirective = """\
// CHECK: %[[TOKEN0:.*]] = make_token
// CHECK: %[[TX:.*]], %[[X_TOKEN1:.*]] = load_view_tko weak {{.*}} token = %[[TOKEN0]]
// CHECK: %[[X_TOKEN2:.*]] = join_tokens %[[TOKEN0]], %[[X_TOKEN1]]
// CHECK: %[[TY:.*]], %[[Y_TOKEN1:.*]] = load_view_tko weak {{.*}} token = %[[TOKEN0]]
// CHECK: %[[Y_TOKEN2:.*]] = join_tokens %[[TOKEN0]], %[[Y_TOKEN1]]
// CHECK: %[[X_TOKEN3:.*]] = store_view_tko weak {{.*}} token = %[[X_TOKEN2]]
// CHECK: %[[Y_TOKEN4:.*]] = store_view_tko weak {{.*}} token = %[[Y_TOKEN2]]
"""  # noqa: E501


class TestLoadStoreTokenOrderMLIR(MLIRTestBase):

    def acquire_load(X, Y, TILE: ct.Constant[int]):
        tx = ct.load(X, index=(0,), shape=(TILE,))
        ty = ct.load(Y, index=(0,), shape=(TILE,),
                     memory_order=ct.MemoryOrder.ACQUIRE,
                     memory_scope=ct.MemoryScope.DEVICE)
        ct.store(X, index=(0,), tile=tx + 1)
        ct.store(Y, index=(0,), tile=ty + 1)

    def release_store(X, Y, TILE: ct.Constant[int]):
        tx = ct.load(X, index=(0,), shape=(TILE,))
        ty = ct.load(Y, index=(0,), shape=(TILE,))
        ct.store(X, index=(0,), tile=tx + 1)
        ct.store(Y, index=(0,), tile=ty + 1,
                 memory_order=ct.MemoryOrder.RELEASE,
                 memory_scope=ct.MemoryScope.DEVICE)

    def weak_load_store(X, Y, TILE: ct.Constant[int]):
        tx = ct.load(X, index=(0,), shape=(TILE,))
        ty = ct.load(Y, index=(0,), shape=(TILE,))
        ct.store(X, index=(0,), tile=tx + 1)
        ct.store(Y, index=(0,), tile=ty + 1)

    @override
    def compile_kernel(self, kernel):
        tile_size = 1024
        X = torch.arange(tile_size, device="cuda:0", dtype=torch.int32)
        Y = torch.arange(tile_size, device="cuda:0", dtype=torch.int32)
        return get_bytecode(kernel, (X, Y, tile_size))

    @pytest.mark.parametrize("kernel, check_directive", make_cases(
        (acquire_load, AcquireLoadCheckDirective),
        (release_store, ReleaseStoreCheckDirective),
        (weak_load_store, WeakLoadStoreCheckDirective),
    ))
    @override
    def test_mlir(self, kernel, check_directive):
        super().test_mlir(kernel, check_directive)


class TestLoadStoreMemoryOrderErrors:

    @pytest.mark.parametrize("memory_order", [
        ct.MemoryOrder.RELEASE,
        ct.MemoryOrder.ACQ_REL,
    ], ids=lambda o: o.name)
    def test_load_invalid_memory_order(self, memory_order):
        @ct.kernel
        def kernel(X, TILE: ct.Constant[int]):
            ct.load(X, index=(0,), shape=(TILE,), memory_order=memory_order)

        X = torch.zeros(64, device="cuda:0", dtype=torch.int32)
        with pytest.raises(TileTypeError, match="Invalid memory order for tile_load"):
            ct.launch(torch.cuda.current_stream(), (1,), kernel, (X, 64))

    @pytest.mark.parametrize("memory_order", [
        ct.MemoryOrder.ACQUIRE,
        ct.MemoryOrder.ACQ_REL,
    ], ids=lambda o: o.name)
    def test_store_invalid_memory_order(self, memory_order):
        @ct.kernel
        def kernel(X, TILE: ct.Constant[int]):
            tx = ct.load(X, index=(0,), shape=(TILE,))
            ct.store(X, index=(0,), tile=tx, memory_order=memory_order)

        X = torch.zeros(64, device="cuda:0", dtype=torch.int32)
        with pytest.raises(TileTypeError, match="Invalid memory order for tile_store"):
            ct.launch(torch.cuda.current_stream(), (1,), kernel, (X, 64))


TVAtomicCheckDirective = """\
// CHECK: %[[TOKEN0:.*]] = make_token
// CHECK: %[[TY:.*]], %[[Y_TOKEN1:.*]] = load_view_tko acquire device {{.*}} token = %[[TOKEN0]]
// CHECK: %[[Y_TOKEN2:.*]] = join_tokens %[[TOKEN0]], %[[Y_TOKEN1]]
// CHECK: %[[X_TOKEN1:.*]] = join_tokens %[[TOKEN0]], %[[Y_TOKEN1]]
// CHECK: %[[X_TOKEN2:.*]] = atomic_red_view_tko relaxed device {{.*}} token = %[[X_TOKEN1]]
// CHECK: %[[Y_TOKEN3:.*]] = join_tokens %[[Y_TOKEN2]], %[[Y_TOKEN1]], %[[X_TOKEN2]]
// CHECK: %[[Y_TOKEN4:.*]] = atomic_red_view_tko relaxed device {{.*}} token = %[[Y_TOKEN3]]
// CHECK: %[[Y_TOKEN5:.*]] = join_tokens %[[Y_TOKEN4]], %[[Y_TOKEN1]], %[[X_TOKEN2]]
// CHECK: %[[Y_TOKEN6:.*]] = store_view_tko release device {{.*}} token = %[[Y_TOKEN5]]
"""  # noqa: E501


class TestTiledViewAtomicTokenOrderMLIR(MLIRTestBase):

    def tv_atomic(X, Y, TILE: ct.Constant[int]):
        ty = ct.load(Y, index=(0,), shape=(TILE,),
                     memory_order=ct.MemoryOrder.ACQUIRE,
                     memory_scope=ct.MemoryScope.DEVICE)
        X.tiled_view((TILE,)).atomic_store_add(0, ty)
        Y.tiled_view((TILE,)).atomic_store_add(0, ty)
        ct.store(Y, index=(1,), tile=ty + 1,
                 memory_order=ct.MemoryOrder.RELEASE,
                 memory_scope=ct.MemoryScope.DEVICE)

    @override
    def compile_kernel(self, kernel):
        tile_size = 1024
        X = torch.arange(tile_size, device="cuda:0", dtype=torch.int32)
        Y = torch.arange(tile_size, device="cuda:0", dtype=torch.int32)
        return get_bytecode(kernel, (X, Y, tile_size))

    @requires_tileiras(BytecodeVersion.V_13_3)
    @pytest.mark.parametrize("kernel, check_directive", make_cases(
        (tv_atomic, TVAtomicCheckDirective),
    ))
    @override
    def test_mlir(self, kernel, check_directive):
        super().test_mlir(kernel, check_directive)


SignalThenWaitCheckDirective = """\
// CHECK: %[[TOKEN0:.*]] = make_token
// CHECK: %{{.*}}, %[[X_TOKEN:.*]] = atomic_rmw_tko release device {{.*}} token=%[[TOKEN0]]
// CHECK: = loop iter_values(%[[Y_ARG:.*]] = %[[TOKEN0]], %[[ACQ_ARG:.*]] = %[[TOKEN0]],
// CHECK-SAME: %[[STRONG_ARG:.*]] = %[[X_TOKEN]])
// CHECK:     %[[CAS_IN:.*]] = join_tokens %[[Y_ARG]], %[[STRONG_ARG]], %[[ACQ_ARG]]
// CHECK:     %{{.*}}, %[[CAS_TOKEN:.*]] = atomic_cas_tko acquire device {{.*}} token=%[[CAS_IN]]
// CHECK:     if %{{.*}} {
// CHECK:     } else {
// CHECK:       break %[[CAS_TOKEN]], %[[CAS_TOKEN]], %[[CAS_TOKEN]]
// CHECK:     }
// CHECK:     continue %[[CAS_TOKEN]], %[[CAS_TOKEN]], %[[CAS_TOKEN]]
"""

RelaxedSignalThenRelaxedPollCheckDirective = """\
// CHECK: %[[TOKEN0:.*]] = make_token
// CHECK: %{{.*}}, %[[X_TOKEN:.*]] = atomic_rmw_tko relaxed device {{.*}} token=%[[TOKEN0]]
// CHECK: = loop iter_values(%[[STRONG_ARG:.*]] = %[[X_TOKEN]])
// CHECK:     %[[LOAD_IN:.*]] = join_tokens %[[TOKEN0]], %[[STRONG_ARG]]
// CHECK:     %{{.*}}, %[[Y_TOKEN:.*]] = load_view_tko relaxed device {{.*}} token = %[[LOAD_IN]]
// CHECK:     if %{{.*}} {
// CHECK:     } else {
// CHECK:       break %[[Y_TOKEN]]
// CHECK:     }
// CHECK:     continue %[[Y_TOKEN]]
"""

RelaxedWaitThenRelaxedSignalCheckDirective = """\
// CHECK: %[[TOKEN0:.*]] = make_token
// CHECK: %[[SPIN:.*]]:2 = loop iter_values(
// CHECK-SAME: %[[X_ARG:.*]] = %[[TOKEN0]], %[[STRONG_ARG:.*]] = %[[TOKEN0]])
// CHECK:     %[[CAS_IN:.*]] = join_tokens %[[X_ARG]], %[[STRONG_ARG]]
// CHECK:     %{{.*}}, %[[CAS_TOKEN:.*]] = atomic_cas_tko relaxed device {{.*}} token=%[[CAS_IN]]
// CHECK:     if %{{.*}} {
// CHECK:     } else {
// CHECK:       break %[[CAS_TOKEN]], %[[CAS_TOKEN]]
// CHECK:     }
// CHECK:     continue %[[CAS_TOKEN]], %[[CAS_TOKEN]]
// CHECK: %[[SIGNAL_IN:.*]] = join_tokens %[[TOKEN0]], %[[SPIN]]#1
// CHECK: atomic_rmw_tko relaxed device {{.*}} token=%[[SIGNAL_IN]]
"""

# The release flag store on Y waits for the same iteration's data store on X, so it does
# not take the parallel-store shortcut. The weak data store still does: its token comes
# from before the loop.
ReleaseStoreInLoopCheckDirective = """\
// CHECK: %[[TOKEN0:.*]] = make_token
// CHECK: for %loopIdx in
// CHECK-SAME: iter_values(%[[X_ARG:.*]] = %[[TOKEN0]], %[[Y_ARG:.*]] = %[[TOKEN0]],
// CHECK-SAME: %[[STRONG_ARG:.*]] = %[[TOKEN0]])
// CHECK:     %[[DATA:.*]] = store_view_tko weak {{.*}}[%loopIdx] token = %[[TOKEN0]]
// CHECK:     %[[X_LAST:.*]] = join_tokens %[[X_ARG]], %[[DATA]]
// CHECK:     %[[FLAG_IN:.*]] = join_tokens %[[Y_ARG]], %[[X_LAST]], %[[STRONG_ARG]]
// CHECK:     %[[FLAG:.*]] = store_view_tko release device {{.*}} token = %[[FLAG_IN]]
// CHECK:     continue %[[X_LAST]], %[[FLAG]], %[[FLAG]]
"""

ReleaseStoreAfterWeakStoreOnOtherArrayCheckDirective = """\
// CHECK: %[[TOKEN0:.*]] = make_token
// CHECK: %[[Y_STORE:.*]] = store_view_tko weak {{.*}} token = %[[TOKEN0]]
// CHECK: for %loopIdx in
// CHECK-SAME: iter_values(%[[X_ARG:.*]] = %[[TOKEN0]], %[[STRONG_ARG:.*]] = %[[TOKEN0]])
// CHECK:     %[[RELEASE_IN:.*]] = join_tokens %[[X_ARG]], %[[Y_STORE]], %[[STRONG_ARG]]
// CHECK:     %[[RELEASE:.*]] = store_view_tko release device {{.*}}[%loopIdx] token = %[[RELEASE_IN]]
// CHECK:     continue %[[RELEASE]], %[[RELEASE]]
"""  # noqa: E501


class TestStrongOpOrderingMLIR(MLIRTestBase):

    def signal_then_wait(X, Y, _n: int, _TILE: ct.Constant[int]):
        ct.atomic_add(X, 0, 1, memory_order=ct.MemoryOrder.RELEASE,
                      memory_scope=ct.MemoryScope.DEVICE)
        while ct.atomic_cas(Y, 0, 1, 0, memory_order=ct.MemoryOrder.ACQUIRE,
                            memory_scope=ct.MemoryScope.DEVICE) != 1:
            pass

    def relaxed_signal_then_relaxed_poll(X, Y, _n: int, _TILE: ct.Constant[int]):
        ct.atomic_add(X, 0, 1, memory_order=ct.MemoryOrder.RELAXED,
                      memory_scope=ct.MemoryScope.DEVICE)
        while ct.load(Y, (0,), (1,), memory_order=ct.MemoryOrder.RELAXED,
                      memory_scope=ct.MemoryScope.DEVICE).item() != 1:
            pass

    def relaxed_wait_then_relaxed_signal(X, Y, _n: int, _TILE: ct.Constant[int]):
        while ct.atomic_cas(X, 0, 1, 0, memory_order=ct.MemoryOrder.RELAXED,
                            memory_scope=ct.MemoryScope.DEVICE) != 1:
            pass
        ct.atomic_add(Y, 0, 1, memory_order=ct.MemoryOrder.RELAXED,
                      memory_scope=ct.MemoryScope.DEVICE)

    def release_store_in_loop(X, Y, n: int, TILE: ct.Constant[int]):
        for i in range(n):
            ct.store(X, (i,), ct.full((TILE,), 1, dtype=ct.int32))
            ct.store(Y, (i,), ct.full((TILE,), 1, dtype=ct.int32),
                     memory_order=ct.MemoryOrder.RELEASE, memory_scope=ct.MemoryScope.DEVICE)

    def release_store_after_weak_store_on_other_array(X, Y, n: int, TILE: ct.Constant[int]):
        tile = ct.full((TILE,), 1, dtype=ct.int32)
        ct.store(Y, (0,), tile)
        for i in range(n):
            ct.store(X, (i,), tile,
                     memory_order=ct.MemoryOrder.RELEASE, memory_scope=ct.MemoryScope.DEVICE)

    @override
    def compile_kernel(self, kernel):
        X, Y = (torch.zeros(1024, device="cuda:0", dtype=torch.int32) for _ in range(2))
        return get_bytecode(kernel, (X, Y, 4, 128))

    @pytest.mark.parametrize("kernel, check_directive", make_cases(
        (signal_then_wait, SignalThenWaitCheckDirective),
        (relaxed_signal_then_relaxed_poll, RelaxedSignalThenRelaxedPollCheckDirective),
        (relaxed_wait_then_relaxed_signal, RelaxedWaitThenRelaxedSignalCheckDirective),
        (release_store_in_loop, ReleaseStoreInLoopCheckDirective),
        (release_store_after_weak_store_on_other_array,
         ReleaseStoreAfterWeakStoreOnOtherArrayCheckDirective),
    ))
    @override
    def test_mlir(self, kernel, check_directive):
        super().test_mlir(kernel, check_directive)


ReleaseReduceAfterStoreCheckDirective = """\
// CHECK: %[[TOKEN0:.*]] = make_token
// CHECK: %[[STORE:.*]] = store_view_tko weak {{.*}} token = %[[TOKEN0]]
// CHECK: %[[RELEASE_IN:.*]] = join_tokens %[[TOKEN0]], %[[STORE]]
// CHECK: %[[RELEASE:.*]] = multimem_reduce_view_tko release sys {{.*}} token = %[[RELEASE_IN]]
// CHECK: multimem_reduce_view_tko relaxed sys {{.*}} token = %[[RELEASE]]
// CHECK-SAME: inbounds = [true]
"""

MulticastBarrierCheckDirective = """\
// CHECK: %[[TOKEN0:.*]] = make_token
// CHECK: %[[ARRIVE:.*]] = multimem_reduce_view_tko relaxed sys {{.*}} token = %[[TOKEN0]]
// CHECK: loop iter_values(%[[COUNTER_ARG:.*]] = %[[TOKEN0]], %[[STRONG_ARG:.*]] = %[[ARRIVE]])
// CHECK:   %[[WAIT_IN:.*]] = join_tokens %[[COUNTER_ARG]], %[[STRONG_ARG]]
// CHECK:   %{{.*}}, %[[WAIT:.*]] = atomic_cas_tko relaxed sys {{.*}} token=%[[WAIT_IN]]
// CHECK:   continue %[[WAIT]], %[[WAIT]]
"""


StoreThenWaitCheckDirective = """\
// CHECK: %[[TOKEN0:.*]] = make_token
// CHECK: %[[STORE:.*]] = store_view_tko weak {{.*}} token = %[[TOKEN0]]
// CHECK: %[[MC:.*]] = multimem_store_view_tko relaxed sys {{.*}} token = %[[TOKEN0]]
// CHECK: %[[RELEASE_IN:.*]] = join_tokens %[[MC]], %[[STORE]]
// CHECK: %[[RELEASE:.*]] = multimem_store_view_tko release sys {{.*}} token = %[[RELEASE_IN]]
// CHECK: loop iter_values(%[[STORE_ARG:.*]] = %[[STORE]], %[[ACQUIRE_ARG:.*]] = %[[TOKEN0]],
// CHECK-SAME: %[[STRONG_ARG:.*]] = %[[RELEASE]])
// CHECK:   %[[WAIT_IN:.*]] = join_tokens %[[STORE_ARG]], %[[STRONG_ARG]], %[[ACQUIRE_ARG]]
// CHECK:   %{{.*}}, %[[WAIT:.*]] = atomic_cas_tko acquire sys {{.*}} token=%[[WAIT_IN]]
// CHECK:   continue %[[WAIT]], %[[WAIT]], %[[WAIT]]
"""

StoreInLoopCheckDirective = """\
// CHECK: %[[TOKEN0:.*]] = make_token
// CHECK: for {{.*}} iter_values(%[[STORE_ARG:.*]] = %[[TOKEN0]], %[[STRONG_ARG:.*]] = %[[TOKEN0]])
// CHECK:   %[[STORE_IN:.*]] = join_tokens %[[STORE_ARG]], %[[STRONG_ARG]]
// CHECK:   %[[STORE:.*]] = multimem_store_view_tko relaxed sys {{.*}} token = %[[STORE_IN]]
// CHECK:   continue %[[STORE]], %[[STORE]]
"""


class _FakeHandle:
    def __init__(self, multicast_ptr):
        self.multicast_ptr = multicast_ptr


@requires_tileiras(BytecodeVersion.V_13_5)
@pytest.mark.skipif(not cconv_v3_enabled(), reason="Requires calling convention v3")
class TestMulticastMLIR(MLIRTestBase):

    def release_reduce_after_store(X, Y, _n: int):
        ct.store(Y, (0,), ct.full((4,), 1, Y.dtype))
        ct.multicast_atomic_store_add(X, (ct.bid(0),), ct.full((4,), 1, X.dtype),
                                      memory_order=ct.MemoryOrder.RELEASE)
        ct.multicast_atomic_store_add(X, (0,), 1, check_bounds=False)

    def multicast_barrier(counter_mc, counter, world_size: int):
        ct.multicast_atomic_store_add(counter_mc, (0,), 1)
        while ct.atomic_cas(counter, 0, world_size, world_size,
                            memory_order=ct.MemoryOrder.RELAXED,
                            memory_scope=ct.MemoryScope.SYS) < world_size:
            pass

    def store_then_wait(X, Y, world_size: int):
        ct.store(Y, (1,), ct.full((4,), 0, Y.dtype))
        ct.multicast_store(X, (ct.bid(0),), ct.full((4,), 2, X.dtype))
        ct.multicast_store(X, (0,), 1, memory_order=ct.MemoryOrder.RELEASE)
        while ct.atomic_cas(Y, 0, 1, 1,
                            memory_order=ct.MemoryOrder.ACQUIRE,
                            memory_scope=ct.MemoryScope.SYS) != 1:
            pass

    def store_in_loop(X, Y, n: int):
        for i in range(n):
            ct.multicast_store(X, (i,), ct.full((4,), 1, X.dtype))

    @override
    def compile_kernel(self, kernel):
        x = torch.zeros(8, dtype=torch.int32, device="cuda:0")
        with mock.patch.object(symm_mem, "rendezvous",
                               lambda t, group: _FakeHandle(t.data_ptr())):
            mc = ct.multicast_array_from_torch_symmetric_memory(x, "group")
        return get_bytecode(kernel, (mc, x, 2), lambda: "sm_100",
                            CallingConvention.cutile_python_v3())

    @pytest.mark.parametrize("kernel, check_directive", make_cases(
        (release_reduce_after_store, ReleaseReduceAfterStoreCheckDirective),
        (multicast_barrier, MulticastBarrierCheckDirective),
        (store_then_wait, StoreThenWaitCheckDirective),
        (store_in_loop, StoreInLoopCheckDirective),
    ))
    @override
    def test_mlir(self, kernel, check_directive):
        super().test_mlir(kernel, check_directive)
