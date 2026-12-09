# Run with: torchrun --nproc-per-node=<number of GPUs> example.py
import os

import torch
import torch.distributed as dist
import torch.distributed._symmetric_memory as symm_mem
import cuda.tile as ct

local_rank = int(os.environ["LOCAL_RANK"])
torch.cuda.set_device(local_rank)
dist.init_process_group("nccl", device_id=torch.device("cuda", local_rank))

# begin-snippet
{{body}}
# end-snippet

dist.destroy_process_group()
