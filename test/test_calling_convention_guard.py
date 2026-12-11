# SPDX-FileCopyrightText: Copyright (c) <2026> NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

from io import BytesIO

import cuda.tile as ct
from cuda.tile.compilation import CallingConvention, KernelSignature, export_kernel


def test_development_calling_convention():
    cconv = CallingConvention.cutile_python_v3()
    assert cconv.name == "cutile_python_v3"
    assert cconv.code == "t3"
    assert cconv.version == 3
    assert CallingConvention.from_code("t3") == cconv


def test_aot_export_with_development_calling_convention():
    @ct.kernel
    def kernel():
        pass

    output = BytesIO()
    export_kernel(kernel, [KernelSignature([], CallingConvention.cutile_python_v3())], output,
                  gpu_code="sm_100", output_format="tileir_bytecode")
    assert output.getvalue()
