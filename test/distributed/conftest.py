# SPDX-FileCopyrightText: Copyright (c) <2026> NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

import os

import pytest
import torch
import torch.distributed as dist


# These tests need one process per GPU, so a plain pytest run skips collecting them. Run them with
#   torchrun --nproc-per-node=<num GPUs> -m pytest test/distributed
if "WORLD_SIZE" not in os.environ:
    collect_ignore_glob = ["test_*.py"]


@pytest.fixture(autouse=True, scope="session")
def init_distributed():
    if not dist.is_initialized():
        rank = int(os.environ.get("RANK", 0))
        world_size = int(os.environ.get("WORLD_SIZE", 1))
        local_rank = int(os.environ.get("LOCAL_RANK", 0))

        torch.cuda.set_device(local_rank)
        device = torch.device(f"cuda:{local_rank}")

        dist.init_process_group(
            backend="nccl",
            world_size=world_size,
            rank=rank,
            device_id=device,
        )

    yield

    if dist.is_initialized():
        dist.destroy_process_group()


@pytest.fixture(autouse=True)
def reset_torch_device():
    # Overrides test/conftest.py's fixture, which pins every test to cuda:0.
    torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", 0)))
