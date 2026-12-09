# SPDX-FileCopyrightText: Copyright (c) <2026> NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

import torch
import torch.distributed as dist
import torch.distributed._symmetric_memory as symm_mem
import cuda.tile as ct


def alloc_symmetric_memory(shape, dtype, *, init=0):
    t = symm_mem.empty(shape, dtype=dtype, device=torch.cuda.current_device())
    symm_mem.rendezvous(t, group=dist.group.WORLD)
    t.fill_(init)
    return t, dist.group.WORLD.group_name


def to_multicast_array(tensor, group_name):
    return ct.multicast_array_from_torch_symmetric_memory(tensor, group_name)


def sync_all_ranks():
    torch.cuda.synchronize()
    dist.barrier()
