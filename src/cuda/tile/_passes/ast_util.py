# SPDX-FileCopyrightText: Copyright (c) <2026> NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

import ast
import dataclasses
from dataclasses import dataclass
from typing import Mapping


@dataclass(frozen=True)
class CapturedSlot:
    depth: int
    index: int


@dataclass(frozen=True)
class LocalSlot:
    index: int


ResolvedName = LocalSlot | CapturedSlot | None


@dataclass
class FunctionInfo:
    depth: int
    local_names: list[str]  # may be repeated because of comprehension variable slots
    num_regular_local_slots: int  # number of non-comprehension local variable slots
    explicit_globals: set[str]
    captures: set[CapturedSlot]
    unresolved_free_names: set[str]


class LexicalScope:
    def __init__(self,
                 function_info: FunctionInfo,
                 locals: Mapping[str, int],
                 parent: "LexicalScope | None" = None):
        self.function_info = function_info
        self._locals = locals
        self._parent = parent

    def resolve_name(self, name: str) -> ResolvedName:
        slot_idx = self._locals.get(name)
        if slot_idx is not None:
            return LocalSlot(slot_idx)

        if name in self.function_info.explicit_globals:
            return None

        scope = self._parent
        while scope is not None:
            slot_idx = scope._locals.get(name)
            if slot_idx is not None:
                if scope.function_info is self.function_info:
                    # This case occurs when `self` is a comprehension scope.
                    # Its parent is a function scope, so we are still accessing a local variable,
                    # not a captured variable.
                    return LocalSlot(slot_idx)
                else:
                    return CapturedSlot(scope.function_info.depth, slot_idx)
            scope = scope._parent

        return None


def compute_lexical_scopes(func: ast.FunctionDef | ast.Lambda) -> dict[ast.AST, LexicalScope]:
    task_queue = [_create_function_task(func, None)]
    cur_task_idx = 0
    while cur_task_idx < len(task_queue):
        _work(task_queue[cur_task_idx], task_queue)
        cur_task_idx += 1

    ret: dict[ast.AST, LexicalScope] = {}
    function_scopes = []
    for task in task_queue:
        func = task.function
        if task.is_comprehension_task():
            # Squash comprehension scopes, so that the parent of a comprehension scope
            # is always a function scope.
            parent_scope = ret[task.parent_function_task.ast_node]
            offset = (len(parent_scope.function_info.local_names)
                      - len(func.extra_comprehension_slots))
            new_locals = {name: idx + offset for name, idx in task.comprehension_vars.items()}
            function_info = parent_scope.function_info
        else:
            parent_scope = None if task.parent is None else ret[task.parent.ast_node]
            local_names = sorted(
                func.stored_names - (func.explicit_globals | func.explicit_nonlocals)
            )
            new_locals = {name: i for i, name in enumerate(local_names)}
            function_info = FunctionInfo(
                depth=func.depth,
                local_names=local_names + func.extra_comprehension_slots,
                num_regular_local_slots=len(local_names),
                explicit_globals=func.explicit_globals,
                captures=set(),
                unresolved_free_names=set()
            )
        ret[task.ast_node] = scope = LexicalScope(
            function_info=function_info,
            locals=new_locals,
            parent=parent_scope
        )
        if not task.is_comprehension_task():
            for name in func.loaded_names:
                resolved_name = scope.resolve_name(name)
                if resolved_name is None:
                    if name not in scope.function_info.explicit_globals:
                        scope.function_info.unresolved_free_names.add(name)
                elif isinstance(resolved_name, CapturedSlot):
                    scope.function_info.captures.add(resolved_name)
            function_scopes.append(scope)

    # Variables captured by a nested function are also captured by its enclosing function.
    # Same for used globals.
    for scope in reversed(function_scopes):
        if scope._parent is not None:
            parent_func = scope._parent.function_info
            parent_captures = parent_func.captures
            parent_depth = parent_func.depth
            for capture in scope.function_info.captures:
                if capture.depth < parent_depth:
                    parent_captures.add(capture)
            parent_func.unresolved_free_names.update(scope.function_info.unresolved_free_names)
    return ret


@dataclass
class _Function:
    depth: int
    stored_names: set[str] = dataclasses.field(default_factory=set)
    loaded_names: set[str] = dataclasses.field(default_factory=set)
    explicit_globals: set[str] = dataclasses.field(default_factory=set)
    explicit_nonlocals: set[str] = dataclasses.field(default_factory=set)
    extra_comprehension_slots: list[str] = dataclasses.field(default_factory=list)


@dataclass
class _Task:
    ast_node: ast.AST
    function: _Function
    parent: "_Task | None"
    parent_function_task: "_Task | None"
    comprehension_vars: dict[str, int]

    def is_comprehension_task(self):
        return self.parent_function_task is not None

    def store(self, name: str):
        if name not in self.comprehension_vars:
            self.function.stored_names.add(name)

    def load(self, name: str):
        if name not in self.comprehension_vars:
            self.function.loaded_names.add(name)


def _create_function_task(func: ast.FunctionDef | ast.AsyncFunctionDef | ast.Lambda,
                          parent_task: _Task | None) -> _Task:
    new_func = _Function(depth=0 if parent_task is None else parent_task.function.depth + 1)
    return _Task(ast_node=func,
                 function=new_func,
                 comprehension_vars=dict(),
                 parent=parent_task,
                 parent_function_task=None)


def _create_comprehension_task(expr: ast.ListComp | ast.SetComp | ast.GeneratorExp | ast.DictComp,
                               parent_task: _Task) -> _Task:
    comprehension_vars = dict(parent_task.comprehension_vars)
    slots = parent_task.function.extra_comprehension_slots
    for comp in expr.generators:
        for node in ast.walk(comp.target):
            if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
                idx = len(slots)
                name = node.id
                comprehension_vars[name] = idx
                slots.append(name)

    parent_function_task = (parent_task.parent_function_task
                            if parent_task.is_comprehension_task() else parent_task)
    return _Task(ast_node=expr,
                 function=parent_task.function,
                 comprehension_vars=comprehension_vars,
                 parent=parent_task,
                 parent_function_task=parent_function_task)


def _work(task: _Task, task_queue: list[_Task]):
    def walk(node: ast.AST):
        fields_to_skip = ()
        match type(node):
            case ast.Name:
                if isinstance(node.ctx, ast.Store | ast.Del):
                    task.store(node.id)
                else:
                    assert isinstance(node.ctx, ast.Load)
                    task.load(node.id)
            case ast.FunctionDef | ast.AsyncFunctionDef:
                task.store(node.name)
                task_queue.append(_create_function_task(node, task))
                fields_to_skip = ("body",)
            case ast.Lambda:
                task_queue.append(_create_function_task(node, task))
                fields_to_skip = ("body",)
            case ast.ClassDef:
                task.store(node.name)
                fields_to_skip = ("body",)
            case ast.Global:
                task.function.explicit_globals.update(node.names)
            case ast.Nonlocal:
                task.function.explicit_nonlocals.update(node.names)
            case ast.ExceptHandler if node.name is not None:
                task.store(node.name)
            case ast.MatchMapping if node.rest is not None:
                task.store(node.rest)
            case ast.MatchStar | ast.MatchAs if node.name is not None:
                task.store(node.name)
            case ast.Import | ast.ImportFrom:
                for alias in node.names:
                    if alias.asname is None:
                        task.store(alias.name)
                    else:
                        task.store(alias.asname)
            case ast.ListComp | ast.SetComp | ast.GeneratorExp | ast.DictComp:
                # The first iterable is evaluated in a normal scope
                walk(node.generators[0].iter)
                task_queue.append(_create_comprehension_task(node, task))
                # Don't walk any other fields. They will be handled by the new task.
                return

        assert not isinstance(node, ast.comprehension)

        for name, field in ast.iter_fields(node):
            if name not in fields_to_skip:
                if isinstance(field, ast.AST):
                    walk(field)
                elif isinstance(field, list):
                    for item in field:
                        if isinstance(item, ast.AST):
                            walk(item)

    if isinstance(task.ast_node, ast.FunctionDef | ast.AsyncFunctionDef | ast.Lambda):
        func = task.ast_node
        for arg in (*func.args.posonlyargs, *func.args.args, *func.args.kwonlyargs):
            task.store(arg.arg)
        if func.args.vararg is not None:
            task.store(func.args.vararg.arg)
        if func.args.kwarg is not None:
            task.store(func.args.kwarg.arg)

        if isinstance(func, ast.Lambda):
            walk(func.body)
        else:
            for stmt in func.body:
                walk(stmt)
    else:
        comp = task.ast_node
        assert isinstance(comp, ast.ListComp | ast.SetComp | ast.GeneratorExp | ast.DictComp)
        for i, gen in enumerate(comp.generators):
            if i > 0:  # The first generator's `iter` if evaluated in the normal scope
                walk(gen.iter)
            for x in gen.ifs:
                walk(x)

        if isinstance(comp, ast.DictComp):
            if comp.value is not None:
                walk(comp.value)
            walk(comp.key)
        else:
            walk(comp.elt)
