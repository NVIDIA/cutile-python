# SPDX-FileCopyrightText: Copyright (c) <2026> NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

import ctypes
from functools import cache
import hashlib
import json

import pytest
import torch
from cuda.bindings import driver, nvrtc
from cuda.pathfinder import find_nvidia_header_directory

import cuda.lang as cl


_CPP_TYPES = {
    cl.float16: "__half",
    cl.bfloat16: "__nv_bfloat16",
    cl.float32: "float",
    cl.float64: "double",
    cl.bool_: "bool",
    cl.int8: "signed char",
    cl.int16: "short",
    cl.int32: "int",
    cl.uint8: "unsigned char",
    cl.uint16: "unsigned short",
}
_HEADERS = """
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
"""


def unary_reference_source(dtype, expression, *, includes=()):
    """Generate a typed unary reference; expression uses the scalar `x`."""
    return _HEADERS + "".join(f"#include <{header}>\n" for header in includes) + f"""
    using T = {_CPP_TYPES[dtype]};
    extern "C" __global__ void reference(const T* input, T* output, int count) {{
        const int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i < count) {{
            const T x = input[i];
            output[i] = {expression};
        }}
    }}
    """


def binary_reference_source(dtype, expression, *, rhs_dtype=None, includes=()):
    """Generate a binary reference; RHS defaults to the input/output dtype."""
    return _HEADERS + "".join(f"#include <{header}>\n" for header in includes) + f"""
    using T = {_CPP_TYPES[dtype]};
    using R = {_CPP_TYPES[dtype if rhs_dtype is None else rhs_dtype]};
    extern "C" __global__ void reference(
        const T* lhs, const R* rhs, T* output, int count) {{
        const int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i < count) {{
            const T x = lhs[i];
            const R y = rhs[i];
            output[i] = {expression};
        }}
    }}
    """


def unary_pair_reference_source(dtype, statements):
    """Generate two outputs; statements set scalar `first` and `second` from `x`."""
    return _HEADERS + f"""
    using T = {_CPP_TYPES[dtype]};
    extern "C" __global__ void reference(
        const T* input, T* output_first, T* output_second, int count) {{
        const int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i < count) {{
            const T x = input[i];
            T first, second;
            {statements}
            output_first[i] = first;
            output_second[i] = second;
        }}
    }}
    """


def ternary_reference_source(dtype, expression):
    """Generate a typed ternary reference; expression uses scalars `x`, `y`, and `z`."""
    return _HEADERS + f"""
    using T = {_CPP_TYPES[dtype]};
    extern "C" __global__ void reference(
        const T* a, const T* b, const T* c, T* output, int count) {{
        const int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i < count) {{
            const T x = a[i], y = b[i], z = c[i];
            output[i] = {expression};
        }}
    }}
    """


def _cuda_call(function, *args):
    status, *values = function(*args)
    if status != 0:
        raise RuntimeError(f"{function.__name__} failed: {status.name}")
    return values


@pytest.fixture(scope="session")
def compile_cuda(tmp_path_factory):
    if not torch.cuda.is_available():
        pytest.skip("CUDA reference tracer requires a GPU")
    torch.cuda.init()
    include_dir = find_nvidia_header_directory("cudart")
    if include_dir is None:
        pytest.fail("CUDA runtime headers are required for the NVRTC math reference")
    # Runtime headers may come from a wheel while CCCL comes from the system toolkit.
    cccl_include_dir = find_nvidia_header_directory("cccl")
    if cccl_include_dir is None:
        pytest.fail("CUDA CCCL headers are required for the NVRTC math reference")
    nvrtc_major, nvrtc_minor = _cuda_call(nvrtc.nvrtcVersion)
    major, minor = torch.cuda.get_device_capability()
    target = f"sm_{major}{minor}"
    options = [
        "--std=c++17", "--ftz=false", "--prec-div=true", "--prec-sqrt=true",
        f"--gpu-architecture={target}", f"--include-path={include_dir}",
        f"--include-path={cccl_include_dir}",
    ]
    modules = []

    @cache
    def compiler(source_code, kernel_name="reference"):
        build_dir = tmp_path_factory.mktemp("cuda-math-reference")
        source = build_dir / "reference.cu"
        source.write_text(source_code)
        metadata = {
            "reference": kernel_name,
            "nvrtc_version": f"{nvrtc_major}.{nvrtc_minor}",
            "compile_options": options,
            "source_sha256": hashlib.sha256(source_code.encode()).hexdigest(),
            "torch": torch.__version__,
            "gpu": torch.cuda.get_device_name(),
            "target": target,
        }
        (build_dir / "reference.json").write_text(json.dumps(metadata, indent=2) + "\n")
        program, = _cuda_call(
            nvrtc.nvrtcCreateProgram, source_code.encode(), str(source).encode(), 0, [], [],
        )
        try:
            status, = nvrtc.nvrtcCompileProgram(
                program, len(options), [option.encode() for option in options],
            )
            log_size, = _cuda_call(nvrtc.nvrtcGetProgramLogSize, program)
            log = bytearray(log_size)
            _cuda_call(nvrtc.nvrtcGetProgramLog, program, log)
            log = log.rstrip(b"\0").decode()
            (build_dir / "reference.log").write_text(log)
            if status != nvrtc.nvrtcResult.NVRTC_SUCCESS:
                raise RuntimeError(f"NVRTC compilation failed ({status.name}):\n{log}")
            cubin_size, = _cuda_call(nvrtc.nvrtcGetCUBINSize, program)
            cubin = bytearray(cubin_size)
            _cuda_call(nvrtc.nvrtcGetCUBIN, program, cubin)
        finally:
            _cuda_call(nvrtc.nvrtcDestroyProgram, program)
        cubin = bytes(cubin)
        (build_dir / "reference.cubin").write_bytes(cubin)
        module, = _cuda_call(driver.cuModuleLoadData, cubin)
        modules.append(module)
        function, = _cuda_call(driver.cuModuleGetFunction, module, kernel_name.encode())
        print(f"CUDA reference artifacts: {build_dir}")
        return function

    try:
        yield compiler
    finally:
        for module in modules:
            _cuda_call(driver.cuModuleUnload, module)


def run_reference(stream, kernel, *inputs, num_outputs=1):
    """Run a reference with contiguous inputs and one or more matching outputs."""
    outputs = tuple(torch.empty_like(inputs[0]) for _ in range(num_outputs))
    tensors = (*inputs, *outputs)
    count = inputs[0].numel()
    arguments = (
        (*(tensor.data_ptr() for tensor in tensors), count),
        (ctypes.c_void_p,) * len(tensors) + (ctypes.c_int,),
    )
    _cuda_call(driver.cuLaunchKernel, kernel, (count + 31) // 32, 1, 1, 32, 1, 1,
               0, stream.cuda_stream, arguments, 0)
    return outputs[0] if num_outputs == 1 else outputs
