# SPDX-FileCopyrightText: Copyright (c) <2026> NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

import pytest

import cuda.lang as cl
from cuda.tile._exception import CompilerExecutionError
from cuda.lang._compilers import compile_nvvm
from cuda.lang.compilation import KernelSignature, ScalarConstraint


def add_one(x):
    y = x + 1  # noqa: F841


def times_two(x):
    y = x * 2  # noqa: F841


def _bitcode(function):
    sig = KernelSignature((ScalarConstraint(dtype=cl.int32),))
    result = cl.compile_simt(function, [sig], arch="compute_80", direct_nvvm=True,
                             scope="function", output_format="nvvm_bitcode")
    return None, result.nvvm_bitcode


def test_compile_multiple_modules_to_ltoir():
    ltoir = compile_nvvm([_bitcode(add_one), _bitcode(times_two)], "compute_80", "ltoir")
    assert isinstance(ltoir, (bytes, bytearray))
    assert len(ltoir) > 0


def test_reject_duplicate_symbol():
    with pytest.raises(CompilerExecutionError, match="multiply defined"):
        compile_nvvm([_bitcode(add_one), _bitcode(add_one)], "compute_80", "ltoir")


def test_reject_invalid_output():
    with pytest.raises(ValueError, match="Invalid output"):
        compile_nvvm([_bitcode(add_one)], "compute_80", "lto")
