# SPDX-FileCopyrightText: Copyright (c) <2026> NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

import tempfile
from functools import cache

import pytest

from cuda.tile._bytecode.version import BytecodeVersion
from cuda.tile._cext import dev_features_enabled
from cuda.tile._compile import _SUPPORTED_VERSIONS, _get_max_supported_bytecode_version


# The bytecode version that introduced the SIMT interop ops.
SIMT_INTEROP_MIN_VERSION = BytecodeVersion.V_13_6


@cache
def get_tileiras_version() -> BytecodeVersion:
    return _get_max_supported_bytecode_version(tempfile.gettempdir(),
                                               allow_dev=dev_features_enabled())


def requires_tileiras(version: BytecodeVersion):
    """Skip test if tileiras version is lower than required."""

    def vstr(v):
        return f"{v.major()}.{v.minor()}"

    if version not in _SUPPORTED_VERSIONS and not dev_features_enabled():
        return pytest.mark.skip(
            reason=f"Requires dev features enabled for version {vstr(version)}"
        )

    current = get_tileiras_version()
    return pytest.mark.skipif(
        current < version,
        reason=f"Requires tileiras {vstr(version)}, found {vstr(current)}"
    )


def get_cuda_lang_or_skip():
    try:
        import cuda.lang as cuda_lang
    except ImportError:
        pytest.skip("cuda.lang not installed. Skip test.", allow_module_level=True)
    return cuda_lang
