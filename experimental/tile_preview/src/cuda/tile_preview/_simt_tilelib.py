# SPDX-FileCopyrightText: Copyright (c) <2026> NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

import os
import tempfile
from pathlib import Path
from typing import Optional, Sequence, Tuple

from cuda.tile._bytecode import BytecodeVersion
from cuda.tile._compile import _find_compiler_bin
from cuda.tile._exception import Loc, TileError

from ._bytecode.interop import (
    ExternDecl, ExternImpl, ScratchRequest, build_extern_decl_bytecode,
    build_extern_impl_bytecode,
)
from ._simt_function_wrapper import elementwise_function_wrapper, simt_call_function_wrapper
from ._simt_provider import SimtProvider, WrapperKind


def _lang_signature(provider: SimtProvider, symbol_name: str):
    from cuda.lang.compilation import KernelSignature, PointerConstraint
    from cuda.tile._cext import CallingConvention
    from cuda.tile._memory_model import MemorySpace

    parameters = []
    for f in provider.fragments:
        space = (MemorySpace.SHARED if f.memory_space is MemorySpace.SHARED
                 else MemorySpace.GENERIC)
        parameters.append(PointerConstraint(f.dtype, space))
    if provider.scratch_shared_mem:
        # The compiler passes the whole scratch buffer as one shared pointer.
        parameters.append(PointerConstraint(provider.scratch_pointer_dtype, MemorySpace.SHARED))
    return KernelSignature(parameters, symbol=symbol_name,
                           calling_convention=CallingConvention.cutile_python_v3())


def _build_tilelib(*,
                   extern_decl: bytes,
                   extern_impl: bytes,
                   ltoir: bytes,
                   temp_dir: str | os.PathLike,
                   timeout_sec: Optional[float] = None) -> bytes:
    binary = _find_compiler_bin()
    with tempfile.TemporaryDirectory(dir=temp_dir) as dir:
        work_dir = Path(dir)
        (work_dir / "decl.tileirbc").write_bytes(extern_decl)
        (work_dir / "impl.tileirbc").write_bytes(extern_impl)
        (work_dir / "ltoir.bin").write_bytes(ltoir)
        binary.run(
            [],
            ["--preview-create-tile-lib",
             "--preview-interface", str(work_dir / "decl.tileirbc"),
             "--preview-implementation", str(work_dir / "impl.tileirbc"),
             "--preview-implementation", str(work_dir / "ltoir.bin"),
             "-o", str(work_dir / "library.tilelib")],
            timeout_sec=timeout_sec)
        return (work_dir / "library.tilelib").read_bytes()


def build_simt_tilelib(providers: Sequence[Tuple[SimtProvider, str, Loc]],
                       *,
                       sm_arch: str,
                       bytecode_version: BytecodeVersion,
                       temp_dir: str | os.PathLike,
                       timeout_sec: Optional[float] = None) -> bytes:
    from cuda.lang._compile import compile_simt
    from cuda.lang._compilers import compile_nvvm

    arch = sm_arch.replace("sm_", "compute_")
    modules = []
    for p, symbol, loc in providers:
        try:
            if p.wrapper_kind is WrapperKind.CALL:
                wrapper = simt_call_function_wrapper(p.function, p.args)
            elif p.wrapper_kind is WrapperKind.MAP:
                wrapper = elementwise_function_wrapper(p.function)
            else:
                raise ValueError(f"Unsupported wrapper kind: {p.wrapper_kind}")
            result = compile_simt(
                wrapper, [_lang_signature(p, f"{symbol}_impl")], arch=arch,
                direct_nvvm=True, scope="function", output_format="nvvm_bitcode")
        except TileError as e:
            # Add tile kernel call site to the bottom of the chain.
            e.loc = e.loc.with_outermost_call_site(loc)
            raise
        [signature] = result.kernel_signatures
        modules.append((signature.symbol, result.nvvm_bitcode))
    ltoir = compile_nvvm(modules, arch, "ltoir")
    extern_decls = [ExternDecl(symbol, p.fragments) for p, symbol, _ in providers]
    extern_impls = [
        ExternImpl(f"{symbol}_impl", symbol, p.fragments,
                   synchronization=p.synchronization,
                   scratch=(ScratchRequest(p.scratch_shared_mem_size,
                                           p.scratch_shared_mem_alignment)
                            if p.scratch_shared_mem else None))
        for p, symbol, _ in providers]
    return _build_tilelib(
        extern_decl=build_extern_decl_bytecode(extern_decls, bytecode_version),
        extern_impl=build_extern_impl_bytecode(extern_impls, bytecode_version),
        ltoir=ltoir,
        temp_dir=temp_dir,
        timeout_sec=timeout_sec)
