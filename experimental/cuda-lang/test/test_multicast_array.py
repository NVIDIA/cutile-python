# SPDX-FileCopyrightText: Copyright (c) <2026> NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0


import pytest
import torch
import torch.distributed._symmetric_memory as symm_mem

import cuda.lang as cl
import cuda.tile as ct
from cuda.lang.compilation import CallingConvention, KernelSignature
from cuda.tile._cext import cconv_v3_enabled
from cuda.tile.compilation._signature import MulticastArrayConstraint

from .util import compile_kernel
from .util.ir_utils import make_symbolic_tensor


pytestmark = pytest.mark.skipif(not cconv_v3_enabled(), reason="Requires calling convention v3")

_REJECTED = "Unsupported constraint type 'MulticastArrayConstraint'"


class _FakeHandle:
    def __init__(self, multicast_ptr):
        self.multicast_ptr = multicast_ptr


def test_compile_rejects_multicast_array_constraint():
    def kernel(x):
        pass

    constraint = MulticastArrayConstraint(make_symbolic_tensor(1, cl.float32))
    compile_kernel(
        kernel,
        signature=KernelSignature(
            (constraint,), calling_convention=CallingConvention.cutile_python_v3()),
        raises=pytest.raises(TypeError, match=_REJECTED),
    )


def test_host_entry_rejects_multicast_array(monkeypatch):
    @cl.host_entry
    def entry(x):
        pass

    monkeypatch.setattr(symm_mem, "rendezvous",
                        lambda t, group: _FakeHandle(t.data_ptr()))
    x = torch.zeros(8, device="cuda")
    with pytest.raises(TypeError, match=_REJECTED):
        entry(ct.multicast_array_from_torch_symmetric_memory(x, "group"))
