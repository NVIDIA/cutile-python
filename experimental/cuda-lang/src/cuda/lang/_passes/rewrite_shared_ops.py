# SPDX-FileCopyrightText: Copyright (c) <2026> NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

from cuda.tile._ir.ir import Block, Builder, Mapper, Operation


def rewrite_shared_ops(root_block: Block):
    """Run backend-independent local rewrites before either lang backend lowers IR."""
    mapper = Mapper(root_block.ctx)

    def rewrite(operations):
        new_ops = []
        for operation in operations:
            operation.remap_operands(mapper)
            for block in operation.nested_blocks:
                block[:] = rewrite(block)
            if type(operation).rewrite_for_all_backends is not Operation.rewrite_for_all_backends:
                with operation.loc, Builder(root_block.ctx, operation.loc) as builder:
                    result = operation.rewrite_for_all_backends()
                if result is not NotImplemented:
                    results = result if isinstance(result, tuple) else (result,)
                    assert len(results) == len(operation.result_vars)
                    new_ops.extend(rewrite(builder.ops))
                    for old, new in zip(operation.result_vars, results, strict=True):
                        new = mapper.get_var(new)
                        assert old.get_type() == new.get_type()
                        if old.name != new.name:
                            mapper.set_var(old, new)
                    continue
            new_ops.append(operation)
        return new_ops

    root_block[:] = rewrite(root_block)
