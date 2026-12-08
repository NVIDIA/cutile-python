# SPDX-FileCopyrightText: Copyright (c) <2025> NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

import os
from typing import Literal


_DebugInfo = Literal["full", "line", "none"]


# Internal environment variables for debugging

CUDA_TILE_DUMP_TILEIR = os.environ.get('CUDA_TILE_DUMP_TILEIR', None)
CUDA_TILE_DUMP_BYTECODE = os.environ.get('CUDA_TILE_DUMP_BYTECODE', None)
CUDA_TILE_TESTING_DISABLE_DIV = (
    os.environ.get("CUDA_TILE_TESTING_DISABLE_DIV", "0") == "1")
CUDA_TILE_TESTING_DISABLE_TOKEN_ORDER = (
    os.environ.get("CUDA_TILE_TESTING_DISABLE_TOKEN_ORDER", "0") == "1")
# When 1, tileiras uses -O0, --device-debug, and a distinct disk cache key.
EXPERIMENTAL_CUDA_TILE_DEBUG_BUILD = (
    os.environ.get("EXPERIMENTAL_CUDA_TILE_DEBUG_BUILD", "0") == "1")
_DEFAULT_DEVICE_DEBUG_INFO: _DebugInfo = "full" if EXPERIMENTAL_CUDA_TILE_DEBUG_BUILD else "line"
