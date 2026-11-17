# SPDX-FileCopyrightText: Copyright (c) <2025> NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

import ast
import inspect
import operator
from collections import defaultdict
from contextlib import contextmanager
from enum import Enum, auto
from functools import lru_cache, cache
from typing import List, Sequence, Any, Dict, Type, Callable, Mapping

from cuda.tile._exception import TileSyntaxError, Loc, FunctionDesc, make_static_exception
from cuda.tile._execution import is_function_wrapper, stub_aliases
from cuda.tile._ir import hir, hir_stubs
from cuda.tile._ir.type import ClosureDefaultPlaceholder, FormattedPiece, StringFormat
from cuda.tile._passes.ast_util import compute_lexical_scopes, LocalSlot, CapturedSlot, \
    LexicalScope, FunctionInfo, ResolvedName
from cuda.tile._stub import static_eval, static_assert, static_iter, static_exception

from cuda.tile._cext import HirBuilder, HirValue, HirLabel, HirStarred


class HirMode(Enum):
    ENTRY_POINT = 0
    HELPER_FUNCTION = 1
    GENERATOR_CONTEXT_MANAGER = 2


@lru_cache
def get_function_hir(pyfunc: Callable, mode: HirMode) -> hir.Function:
    # Unwrap the @function decorator
    while is_function_wrapper(pyfunc):
        pyfunc = pyfunc.__wrapped__

    # Use findsource() instead of getsourcelines() because the latter unwraps any decorators,
    # which we don't want.
    file_source_lines, first_line = inspect.findsource(pyfunc)
    source_lines = inspect.getblock(file_source_lines[first_line:])
    first_line += 1

    # The source code of our function could be inside a class, an if-else block etc.
    # This means it can have extra indentation on the left. If we try to give it
    # to ast.parse() as is, we will get a parse error. The common workaround
    # suggested on the web is to filter the source through textwrap.dedent() to remove
    # a common amount of indentation. This is not correct though, because lines that
    # only contain spaces and comments, as well as continuation lines, are not required to
    # be indented. For example, this code is valid:
    #
    #     class A:
    #         def foo(self):
    #              return (100 +
    #     200)
    #
    # The "textwrap.dedent" method would fail to remove the extra indent because the
    # continuation line "200)" is not indented.
    #
    # To handle this properly, we resort to a hack: add one level of indentation to our
    # function and wrap it inside an "if True:" block.
    header_line = "if True:\n "
    indented_source = header_line + " ".join(source_lines)
    mod = ast.parse(indented_source)
    assert len(mod.body) == 1
    assert isinstance(mod.body[0], ast.If)
    assert len(mod.body[0].body) == 1
    func_def = mod.body[0].body[0]
    assert isinstance(func_def, ast.FunctionDef)
    _fix_line_and_column_numbers(func_def, first_line)

    func_globals = dict(pyfunc.__builtins__)
    func_globals.update(pyfunc.__globals__)
    # Add closure variables (from freevars)
    if pyfunc.__closure__:
        for name, cell in zip(pyfunc.__code__.co_freevars, pyfunc.__closure__):
            func_globals[name] = cell.cell_contents

    filename = inspect.getfile(pyfunc)
    desc = FunctionDesc(func_def.name, filename, first_line, func_def.col_offset + 1,
                        is_entry=mode == HirMode.ENTRY_POINT)
    all_scopes = compute_lexical_scopes(func_def)
    ctx = _Context(filename, first_line, desc, func_def, func_globals, all_scopes, mode, ())
    signature = inspect.signature(pyfunc)
    ret = _get_function_hir_inner(signature, ctx)
    return ret


# Translate the 1-based line and 0-based column numbers of the chunk we passed to the
# AST parser to the original line and column numbers in the file.
def _fix_line_and_column_numbers(tree: ast.AST, first_line: int):
    for node in ast.walk(tree):
        if hasattr(node, "lineno"):
            # Why -2?
            #    -1 because both first_line and node.lineno are 1-based;
            #    another -1 to account for the "if True" line that we inserted.
            node.lineno += first_line - 2
            node.end_lineno += first_line - 2

            # Subtract 1 from the column offset to correct for an extra level
            # of indentation we inserted for the dummy "if True" block.
            node.col_offset -= 1
            node.end_col_offset -= 1


def _get_function_hir_inner(signature: inspect.Signature, ctx: "_Context") -> hir.Function:
    func_def = ctx.function_ast
    assert isinstance(func_def, ast.FunctionDef | ast.Lambda)
    _ast2hir(func_def, ctx)
    all_ast_args = _get_all_parameters(func_def, ctx)
    param_names = tuple(p.arg for p in all_ast_args)
    all_local_names = tuple(ctx.lexical_scope.function_info.local_names + ctx.extra_locals_names)
    return hir.Function(
        desc=ctx.function_desc,
        program=ctx._hir_builder.build(),
        signature=signature,
        local_names=all_local_names,
        param_local_indices=tuple(_name_to_local_idx(ctx, name) for name in param_names),
        param_locs=tuple(ctx.get_loc(p) for p in all_ast_args),
        captures_by_depth=_sort_captures_by_depth(ctx.lexical_scope.function_info),
        enclosing_local_names=ctx.enclosing_local_names,
        stored_indices_by_block=dict(ctx.stored_indices_by_block),
    )


def _sort_captures_by_depth(function_info: FunctionInfo):
    return tuple(
        tuple(sorted(cap.index for cap in function_info.captures if cap.depth == d))
        for d in range(function_info.depth)
    )


def _name_to_local_idx(ctx: "_Context", name: str) -> int:
    resolved_name = ctx.lexical_scope.resolve_name(name)
    assert isinstance(resolved_name, LocalSlot)
    return resolved_name.index


class LoopKind(Enum):
    FOR = auto()
    STATIC_FOR = auto()
    WHILE = auto()


class _Context:
    def __init__(self, filename: str, first_line: int, function_desc: FunctionDesc,
                 function_ast: ast.FunctionDef | ast.Lambda,
                 frozen_globals: Mapping[str, Any],
                 all_scopes: Mapping[ast.AST, LexicalScope],
                 mode: HirMode,
                 enclosing_local_names: tuple[tuple[str, ...], ...]):
        self.filename = filename
        self.first_line = first_line
        self.function_desc = function_desc
        self.function_ast = function_ast
        self.frozen_globals = frozen_globals
        self.lexical_scope = all_scopes[function_ast]
        self.all_scopes = all_scopes
        self.mode = mode
        self.parent_loops: List[LoopKind] = []
        self.current_loc = Loc.unknown()
        self._hir_builder = HirBuilder(self._get_body_loc(function_ast))
        self._cur_block = self._hir_builder.start_label()
        self.stored_indices_by_block = defaultdict(set)
        self.has_yield = False
        self.extra_locals_names = []
        self._retval_slot: int | None = None
        self._returning_slot: int | None = None
        self.enclosing_local_names = enclosing_local_names

    def declare_extra_local(self, name: str) -> int:
        idx = len(self.lexical_scope.function_info.local_names) + len(self.extra_locals_names)
        self.extra_locals_names.append(name)
        return idx

    def retval_slot(self) -> int:
        if self._retval_slot is None:
            self._retval_slot = self.declare_extra_local("$retval")
        return self._retval_slot

    def returning_slot(self) -> int:
        if self._returning_slot is None:
            self._returning_slot = self.declare_extra_local("$returning")
        return self._returning_slot

    @contextmanager
    def change_loc(self, loc: ast.AST | Loc):
        old = self.current_loc
        self.current_loc = loc if isinstance(loc, Loc) else self.get_loc(loc)
        try:
            yield
        finally:
            self.current_loc = old

    @contextmanager
    def new_block(self):
        old_label = self._cur_block
        new_label = self._hir_builder.begin_block(self.current_loc)
        self._cur_block = new_label
        try:
            yield new_label
        finally:
            self._hir_builder.end_block(self.current_loc)
            self._cur_block = old_label

        if old_label is not None:
            self.stored_indices_by_block[old_label].update(self.stored_indices_by_block[new_label])

    def call(self, callee, args, kwargs=()) -> HirValue:
        if not isinstance(callee, HirValue):
            # A Python object, such as `operator.add`
            callee = self._hir_builder.load_global(callee, self.current_loc)
        return self._hir_builder.call(callee, args, kwargs, self.current_loc)

    def build_formatted_string(self, format: StringFormat, values) -> HirValue:
        return self._hir_builder.build_formatted_string(format, tuple(values), self.current_loc)

    def build_tuple(self, items) -> HirValue:
        return self._hir_builder.build_tuple(tuple(items), self.current_loc)

    def unpack(self, iterable, expected_len: int) -> HirValue:
        return self._hir_builder.unpack(iterable, expected_len, self.current_loc)

    def make_closure(self, func_hir: hir.Function, default_values) -> HirValue:
        return self._hir_builder.make_closure(func_hir, tuple(default_values), self.current_loc)

    def static_eval(self, expr: hir.StaticEvalExpression, local_values) -> HirValue:
        return self._hir_builder.static_eval(expr, tuple(local_values), self.current_loc)

    def static_assert(self, condition, message_block: HirLabel) -> HirValue:
        return self._hir_builder.static_assert(condition, message_block, self.current_loc)

    def generator_yield(self, value: HirValue) -> HirValue:
        return self._hir_builder.generator_yield(value, self.current_loc)

    def is_in_nested_block(self) -> bool:
        return self._cur_block != self._hir_builder.start_label()

    def if_else(self, cond, then_block: HirLabel, else_block: HirLabel) -> HirValue:
        return self._hir_builder.if_else(cond, then_block, else_block, self.current_loc)

    # Static-only if: rejects dynamic conditions
    def tuple_comp_if(self, cond, then_block: HirLabel) -> HirValue:
        return self._hir_builder.tuple_comp_if(cond, then_block, self.current_loc)

    # Infinite loop if `iterable` is not given
    def loop(self, body: HirLabel, *iterable) -> HirValue:
        return self._hir_builder.loop(body, *iterable, self.current_loc)

    def static_foreach(self, body: HirLabel, items) -> HirValue:
        return self._hir_builder.static_foreach(body, items, self.current_loc)

    def is_ending_with_jump(self) -> bool:
        return self._hir_builder.is_ending_with_jump()

    # Pass zero or one result
    def end_branch(self, *result):
        assert not self.is_ending_with_jump()
        self._hir_builder.end_branch(*result, self.current_loc)

    def continue_(self):
        assert not self.is_ending_with_jump()
        self._hir_builder.continue_(self.current_loc)

    def break_(self):
        assert not self.is_ending_with_jump()
        self._hir_builder.break_(self.current_loc)

    def function_result(self, value: HirValue):
        assert not self.is_ending_with_jump()
        self._hir_builder.function_result(value, self.current_loc)

    # Pass zero or one result
    def return_(self, *result):
        assert not self.is_ending_with_jump()
        self._hir_builder.return_(*result, self.current_loc)

    def store_local(self, index: int, value):
        self._hir_builder.store_local(index, value, self.current_loc)
        info = self.lexical_scope.function_info
        # Don't count the comprehension slots
        if not info.num_regular_local_slots <= index < len(info.local_names):
            self.stored_indices_by_block[self._cur_block].add(index)

    def store(self, var_name: str, value):
        resolved_name = self.lexical_scope.resolve_name(var_name)
        if not isinstance(resolved_name, LocalSlot):
            raise self.syntax_error(
                f"Cannot assign to '{var_name}':"
                " assignment to a global or nonlocal variable is not supported")
        self.store_local(resolved_name.index, value)

    def load_local(self, index: int) -> HirValue:
        return self._hir_builder.load_local(
                self.lexical_scope.function_info.depth, index, self.current_loc)

    def load_resolved(self, resolved_name: ResolvedName, var_name: str):
        match resolved_name:
            case LocalSlot(idx):
                return self.load_local(idx)
            case CapturedSlot(depth, idx):
                return self._hir_builder.load_local(depth, idx, self.current_loc)
            case None if var_name in self.frozen_globals:
                return self._hir_builder.load_global(
                        self.frozen_globals[var_name], self.current_loc)
            case None:
                return self._hir_builder.load_undefined_variable(var_name, self.current_loc)
            case _:
                assert False

    def load(self, var_name: str) -> HirValue:
        resolved_name = self.lexical_scope.resolve_name(var_name)
        return self.load_resolved(resolved_name, var_name)

    def get_loc(self, node: ast.AST) -> Loc:
        return Loc(node.lineno, node.col_offset, self.filename,
                   node.end_lineno, node.end_col_offset, self.function_desc)

    def _get_body_loc(self, func_def: ast.FunctionDef | ast.Lambda) -> Loc:
        # A function's body is a list of statements; a lambda's body is a single expression
        if isinstance(func_def.body, list):
            first, last = func_def.body[0], func_def.body[-1]
        else:
            first = last = func_def.body
        return Loc(first.lineno, first.col_offset, self.filename,
                   last.end_lineno, last.end_col_offset, self.function_desc)

    def syntax_error(self, message: str, loc=None) -> TileSyntaxError:
        if loc is None:
            loc = self.current_loc
        elif not isinstance(loc, Loc):
            loc = self.get_loc(loc)
        return TileSyntaxError(message, loc)

    def unsupported_syntax(self, loc=None) -> TileSyntaxError:
        return self.syntax_error("Unsupported syntax", loc=loc)


def _register(mapping, klazz):
    def decorate(f):
        mapping[klazz] = f
        return f
    return decorate


# ================================
# Expressions
# ================================
_expr_handlers: Dict[Type[ast.AST], Callable] = {}


_KEYWORD_LIKE_FUNCS = (static_eval, static_assert, static_iter, static_exception)
_KEYWORD_LIKE_FUNC_NAMES = ("static_eval", "static_assert", "static_iter", "static_exception")


# tuple(...)
def _is_builtin_tuple(expr: ast.expr, ctx: _Context) -> bool:
    if not isinstance(expr, ast.Name):
        return False
    if ctx.lexical_scope.resolve_name(expr.id) is not None:
        return False
    return ctx.frozen_globals.get(expr.id) is tuple


@_register(_expr_handlers, ast.Call)
def _call_expr(call: ast.Call, ctx: _Context) -> HirValue:
    kwd_func = _parse_keyword_like_func(call.func, ctx)
    if kwd_func is not None:
        if kwd_func == "static_eval":
            if len(call.args) != 1 or len(call.keywords) != 0:
                raise ctx.syntax_error("static_eval() expects a single expression")
            return _call_static_eval(call.args[0], hir.StaticEvalKind.STATIC_EVAL, ctx)
        elif kwd_func == "static_assert":
            if len(call.args) not in (1, 2) or len(call.keywords) != 0:
                raise ctx.syntax_error("static_assert(cond, msg=None, /)"
                                       " expects one or two positional arguments")
            with ctx.new_block() as message_block:
                if len(call.args) > 1:
                    message = _call_static_eval(call.args[1],
                                                hir.StaticEvalKind.STATIC_ASSERT_MESSAGE, ctx)
                else:
                    message = HirValue("", ctx.current_loc)
                ctx.end_branch(message)
            condition = _call_static_eval(call.args[0],
                                          hir.StaticEvalKind.STATIC_ASSERT_CONDITION, ctx)
            return ctx.static_assert(condition, message_block)
        elif kwd_func == "static_iter":
            raise TileSyntaxError("static_iter() is only allowed as iterable in a `for` loop,"
                                  " i.e. `for i in static_iter(...)`")
        elif kwd_func == "static_exception":
            raise TileSyntaxError("static_exception() is only allowed after `raise`,"
                                  " e.g. `raise static_exception(ValueError('Error'))`")
        else:
            raise TileSyntaxError(f"{kwd_func} is not expected here")
    else:
        if (len(call.keywords) == 0
                and _is_builtin_tuple(call.func, ctx)):
            if len(call.args) == 0:
                with ctx.change_loc(call):
                    return ctx.build_tuple(())
            if (len(call.args) == 1
                    and isinstance(genexp := call.args[0], ast.GeneratorExp)):
                with ctx.change_loc(call):
                    return _static_tuple_comprehension(genexp, ctx)

        callee = _expr(call.func, ctx)
        args = tuple(_starred_expr(a, ctx) for a in call.args)
        kwargs = tuple((a.arg, _expr(a.value, ctx)) for a in call.keywords)
        return ctx.call(callee, args, kwargs)


def _call_static_eval(expr: ast.expr, kind: hir.StaticEvalKind, ctx: _Context,
                      orig_raise: ast.Raise | None = None) -> HirValue:
    # Wrap the `expr` as `lambda: expr`
    inner_lambda_ast = _wrap_in_lambda(expr, (), expr)

    # Make sure the function doesn't store any locals, e.g. using the walrus operator
    inner_info = compute_lexical_scopes(inner_lambda_ast)[inner_lambda_ast].function_info
    if inner_info.num_regular_local_slots > 0:
        name = min(inner_info.local_names[:inner_info.num_regular_local_slots])
        raise TileSyntaxError(f"static_eval() expression attempted"
                              f" to modify a local variable '{name}'")

    # Prepare to pass locals as arguments to the function
    used_external_names = sorted(inner_info.unresolved_free_names)
    parameter_names = []
    arguments = []
    for name in used_external_names:
        resolved_name = ctx.lexical_scope.resolve_name(name)
        # Don't pass globals; they will be used via the globals dict
        if resolved_name is not None:
            parameter_names.append(name)
            arguments.append(ctx.load_resolved(resolved_name, name))

    if isinstance(ctx.function_ast, ast.FunctionDef):
        # Compile a function of the form
        #    def <same_name_as_current_function>(p1, p2, ...):
        #        return <expr>
        # OR
        #    def <same_name_as_current_function>(p1, p2, ...):
        #        raise __make_static_exception(<expr>)
        # Where p1, p2, ... are the names of used local variables.
        body_stmt = (_make_raise_stmt(expr, orig_raise)
                     if kind == hir.StaticEvalKind.STATIC_EXCEPTION else _make_return_stmt(expr))
        final_callable = _make_function(parameter_names, [body_stmt], ctx)
    else:
        assert isinstance(ctx.function_ast, ast.Lambda)
        assert kind != hir.StaticEvalKind.STATIC_EXCEPTION
        # Compile or a lambda of the form
        #    lambda p1, p2, ...: <expr>
        # Where p1, p2, ... are the names of used local variables.
        final_lambda_ast = _wrap_in_lambda(expr, parameter_names, ctx.function_ast)
        final_callable = _eval_ast_expr(final_lambda_ast, ctx)

    return ctx.static_eval(hir.StaticEvalExpression(final_callable, kind), arguments)


def _make_return_stmt(expr: ast.expr) -> ast.Return:
    return ast.Return(
        expr,
        lineno=expr.lineno, end_lineno=expr.end_lineno,
        col_offset=expr.col_offset, end_col_offset=expr.end_col_offset
    )


def _make_raise_stmt(expr: ast.expr, orig_raise: ast.Raise) -> ast.Raise:
    raise_loc = dict(
        lineno=orig_raise.lineno, end_lineno=orig_raise.end_lineno,
        col_offset=orig_raise.col_offset, end_col_offset=orig_raise.end_col_offset
    )
    static_exc_class = ast.Name(id="__make_static_exception", ctx=ast.Load(), **raise_loc)
    create_static_exc = ast.Call(func=static_exc_class, args=[expr], keywords=[], **raise_loc)
    return ast.Raise(exc=create_static_exc, **raise_loc)


def _make_function(param_names: Sequence[str], body: list[ast.stmt], ctx: _Context):
    orig_func = ctx.function_ast
    assert isinstance(orig_func, ast.FunctionDef)
    func_ast = ast.FunctionDef(
        name=orig_func.name, args=_make_ast_args(param_names), body=body, decorator_list=[],
        lineno=orig_func.lineno, end_lineno=orig_func.end_lineno,
        col_offset=orig_func.col_offset, end_col_offset=orig_func.end_col_offset
    )
    ast_to_eval = ast.Module(body=[func_ast], type_ignores=[])
    try:
        code = compile(ast_to_eval, ctx.filename, "exec")
    except (SyntaxError, ValueError) as e:
        # TODO: get location info from SyntaxError
        raise TileSyntaxError(str(e))
    globals_dict = dict(ctx.frozen_globals)
    globals_dict["__make_static_exception"] = make_static_exception
    locals_dict = {}
    eval(code, globals_dict, locals_dict)
    return locals_dict[ctx.function_ast.name]


def _wrap_in_lambda(expr: ast.expr, param_names: Sequence[str], loc_src: ast.AST) -> ast.Lambda:
    return ast.Lambda(args=_make_ast_args(param_names), body=expr,
                      lineno=loc_src.lineno, end_lineno=loc_src.end_lineno,
                      col_offset=loc_src.col_offset, end_col_offset=loc_src.end_col_offset)


def _make_ast_args(param_names: Sequence[str]) -> ast.arguments:
    locals_as_ast_args = [ast.arg(arg=name, lineno=0, col_offset=0) for name in param_names]
    return ast.arguments(posonlyargs=locals_as_ast_args, args=[], vararg=None,
                         kwonlyargs=[], kw_defaults=[], kwarg=None, defaults=[])


def _eval_ast_expr(expr: ast.expr, ctx: _Context):
    ast_to_eval = ast.Expression(body=expr)
    try:
        code = compile(ast_to_eval, ctx.filename, "eval")
    except (SyntaxError, ValueError) as e:
        # TODO: get location info from SyntaxError
        raise TileSyntaxError(str(e))

    return eval(code, dict(ctx.frozen_globals), {})


def _parse_keyword_like_func(expr: ast.expr, ctx: _Context) -> str | None:
    if isinstance(expr, ast.Name):
        if ctx.lexical_scope.resolve_name(expr.id) is not None:
            return None
        global_var = ctx.frozen_globals.get(expr.id)
        global_var = stub_aliases.get(global_var, global_var)
        if global_var not in _KEYWORD_LIKE_FUNCS:
            return None
        idx = _KEYWORD_LIKE_FUNCS.index(global_var)
        return _KEYWORD_LIKE_FUNC_NAMES[idx]
    elif isinstance(expr, ast.Attribute):
        if expr.attr in _KEYWORD_LIKE_FUNC_NAMES and _is_cuda_tile_or_lang_module(expr.value, ctx):
            return expr.attr
    return None


def _is_cuda_tile_or_lang_module(value: ast.expr, ctx: _Context) -> bool:
    if isinstance(value, ast.Name):
        if ctx.lexical_scope.resolve_name(value.id) is not None:
            return False
        import cuda.tile
        global_val = ctx.frozen_globals.get(value.id)
        if global_val is cuda.tile:
            return True
        cuda_lang_module = _try_get_cuda_lang_module()
        return cuda_lang_module is not None and global_val is cuda_lang_module
    elif isinstance(value, ast.Attribute):
        return value.attr in ("tile", "lang") and _is_cuda_module(value.value, ctx)
    else:
        return False


@cache
def _try_get_cuda_lang_module():
    try:
        import cuda.lang
    except ImportError:
        return None
    return cuda.lang


def _is_cuda_module(value: ast.expr, ctx: _Context) -> bool:
    if not isinstance(value, ast.Name):
        return False
    import cuda
    return ctx.frozen_globals.get(value.id) is cuda


@_register(_expr_handlers, ast.Name)
def _name_expr(name: ast.Name, ctx: Any) -> HirValue:
    if not isinstance(name.ctx, ast.Load):
        raise ctx.unsupported_syntax()
    return ctx.load(name.id)


_unary_map = {ast.Invert: operator.invert, ast.Not: operator.not_,
              ast.UAdd: operator.pos, ast.USub: operator.neg}


@_register(_expr_handlers, ast.UnaryOp)
def _unary_op(unary: ast.UnaryOp, ctx: _Context) -> HirValue:
    op_func = _unary_map.get(type(unary.op))
    if op_func is None:
        raise ctx.unsupported_syntax()

    operand = _expr(unary.operand, ctx)
    return ctx.call(op_func, (operand,))


_binop_map = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
    ast.FloorDiv: operator.floordiv, ast.Div: operator.truediv,
    ast.Mod: operator.mod, ast.Pow: operator.pow,
    ast.BitOr: operator.or_, ast.BitXor: operator.xor, ast.BitAnd: operator.and_,
    ast.LShift: operator.lshift, ast.RShift: operator.rshift,
    ast.MatMult: operator.matmul,
}


@_register(_expr_handlers, ast.BinOp)
def _binop_expr(binop: ast.BinOp, ctx: _Context) -> HirValue:
    op_func = _binop_map.get(type(binop.op))
    if op_func is None:
        raise ctx.unsupported_syntax()
    lhs = _expr(binop.left, ctx)
    rhs = _expr(binop.right, ctx)
    return ctx.call(op_func, (lhs, rhs))


_cmp_map = {
    ast.Eq: operator.eq, ast.NotEq: operator.ne, ast.Lt: operator.lt, ast.LtE: operator.le,
    ast.Gt: operator.gt, ast.GtE: operator.ge, ast.Is: operator.is_, ast.IsNot: operator.is_not,
    ast.In: hir_stubs.is_contained_in, ast.NotIn: hir_stubs.is_not_contained_in
}


@_register(_expr_handlers, ast.Compare)
def _compare_expr(cmp: ast.Compare, ctx: _Context) -> HirValue:
    """
    cond = left $op0 comparator0 $op1 comparator1 $op2 comparator2
    -->
    c0 = left $op0 comparator0
    c = if c0:
            c1 = comparator0 $op1 comparator1
            c12 = if c1:
                    c2 = comparator1 $op2 comparator2
                    yield c2
                else:
                    yield c1 # False
            yield c12
        else:
            yield c0 # False
    """
    lhs = _expr(cmp.left, ctx)
    return _compare_chain(cmp, 0, lhs, ctx)


def _compare_chain(cmp: ast.Compare, index: int, lhs: HirValue, ctx: _Context) -> HirValue:
    op_func0 = _cmp_map.get(type(cmp.ops[index]))
    if op_func0 is None:
        raise ctx.unsupported_syntax()
    rhs = _expr(cmp.comparators[index], ctx)

    cond0 = ctx.call(op_func0, (lhs, rhs))
    if index == len(cmp.ops) - 1:
        return cond0

    with ctx.new_block() as then_block:
        cond_right = _compare_chain(cmp, index + 1, rhs, ctx)
        ctx.end_branch(cond_right)

    with ctx.new_block() as else_block:
        ctx.end_branch(cond0)

    return ctx.if_else(cond0, then_block, else_block)


@_register(_expr_handlers, ast.Attribute)
def _attribute_expr(attr: ast.Attribute, ctx: _Context) -> HirValue:
    value = _expr(attr.value, ctx)
    return ctx.call(getattr, (value, attr.attr))


@_register(_expr_handlers, ast.Constant)
def _constant_expr(node: ast.Constant, ctx: _Context) -> HirValue:
    # We could just return node.value directly here, but we wrap the constant
    # in a HirValue in order to preserve location info.
    return HirValue(node.value, ctx.current_loc)


@_register(_expr_handlers, ast.JoinedStr)
def _fstring_expr(node: ast.JoinedStr, ctx: _Context) -> HirValue:
    pieces = []
    var_hirs = []
    value_idx = 0
    for part in node.values:
        with ctx.change_loc(part):
            if isinstance(part, ast.Constant):
                pieces.append(str(part.value))
            elif isinstance(part, ast.FormattedValue):
                if part.conversion != -1:
                    raise ctx.syntax_error(
                        "f-string: !r, !s, !a conversions are not supported")
                spec_node = part.format_spec
                if spec_node is None or len(spec_node.values) == 0:
                    format_spec = None
                else:
                    assert isinstance(spec_node, ast.JoinedStr)
                    if (len(spec_node.values) == 1
                            and isinstance(spec_node.values[0], ast.Constant)):
                        format_spec = str(spec_node.values[0].value)
                    else:
                        raise ctx.syntax_error(
                            "f-string: format spec must be a literal string")
                pieces.append(FormattedPiece(value_idx, format_spec))
                var_hirs.append(_expr(part.value, ctx))
                value_idx += 1
            else:
                raise ctx.syntax_error("f-string: unsupported component")
    fmt = StringFormat(tuple(pieces))
    return ctx.build_formatted_string(fmt, var_hirs)


@_register(_expr_handlers, ast.Tuple)
def _tuple_expr(tup: ast.Tuple, ctx: _Context) -> HirValue:
    items = tuple(_starred_expr(x, ctx) for x in tup.elts)
    return ctx.build_tuple(items)


@_register(_expr_handlers, ast.Subscript)
def _subscript_expr(subscript: ast.Subscript, ctx: _Context) -> HirValue:
    value = _expr(subscript.value, ctx)
    index = _expr(subscript.slice, ctx)
    return ctx.call(operator.getitem, (value, index))


@_register(_expr_handlers, ast.Slice)
def _slice_expr(slice_: ast.Slice, ctx: _Context) -> HirValue:
    def get_var(x: ast.AST | None):
        return None if x is None else _expr(x, ctx)
    lower, upper, step = map(get_var, (slice_.lower, slice_.upper, slice_.step))
    return ctx.call(slice, (lower, upper, step))


@_register(_expr_handlers, ast.Lambda)
def _lambda_expr(lamb: ast.Lambda, ctx: _Context) -> HirValue:
    return _make_closure(lamb, ctx)


def _unsupported_expr(expr: ast.AST, ctx: _Context):
    raise ctx.unsupported_syntax()


def _expr(expr: ast.expr, ctx: _Context) -> HirValue:
    """Dispatch expression node to appropriate handler"""
    handler = _expr_handlers.get(type(expr), _unsupported_expr)
    with ctx.change_loc(expr):
        return handler(expr, ctx)


def _starred_expr(expr: ast.expr, ctx: _Context) -> HirValue | HirStarred:
    if isinstance(expr, ast.Starred):
        return HirStarred(_expr(expr.value, ctx))
    else:
        return _expr(expr, ctx)


# ================================
# Statements
# ================================
_stmt_handlers: Dict[Type[ast.AST], Callable] = {}


@_register(_stmt_handlers, ast.Assign)
def _assign_stmt(assign: ast.Assign, ctx: _Context) -> None:
    value = _expr(assign.value, ctx)
    for target in reversed(assign.targets):
        _do_assign(value, target, ctx)


@_register(_stmt_handlers, ast.AnnAssign)
def _ann_assign_stmt(ann_assign: ast.AnnAssign, ctx: _Context) -> None:
    if ann_assign.value is not None:
        value = _expr(ann_assign.value, ctx)
        _do_assign(value, ann_assign.target, ctx)


def _do_assign(value: HirValue, target, ctx: _Context):
    with ctx.change_loc(target):
        if isinstance(target, ast.Name):
            ctx.store(target.id, value)
        elif isinstance(target, ast.Tuple | ast.List):
            value = ctx.unpack(value, len(target.elts))
            for i, el in enumerate(target.elts):
                item_var = ctx.call(operator.getitem, (value, i), )
                _do_assign(item_var, el, ctx)
        elif isinstance(target, ast.Subscript):
            object = _expr(target.value, ctx)
            key = _expr(target.slice, ctx)
            ctx.call(operator.setitem, (object, key, value))
        else:
            raise ctx.unsupported_syntax()


@_register(_stmt_handlers, ast.AugAssign)
def _aug_assign_stmt(aug: ast.AugAssign, ctx: _Context):
    op_func = _binop_map.get(type(aug.op))
    if op_func is None:
        raise ctx.unsupported_syntax()

    if isinstance(aug.target, ast.Name):
        lhs = ctx.load(aug.target.id)
        rhs = _expr(aug.value, ctx)
        res = ctx.call(op_func, (lhs, rhs))
        ctx.store(aug.target.id, res)
    elif isinstance(aug.target, ast.Subscript):
        object = _expr(aug.target.value, ctx)
        key = _expr(aug.target.slice, ctx)
        rhs = _expr(aug.value, ctx)
        old_value = ctx.call(operator.getitem, (object, key))
        new_value = ctx.call(op_func, (old_value, rhs))
        ctx.call(operator.setitem, (object, key, new_value))
    else:
        raise ctx.unsupported_syntax(aug.target)


@_register(_stmt_handlers, ast.Expr)
def _expr_stmt(expr: ast.Expr, ctx: _Context):
    _expr(expr.value, ctx)


def _propagate_return(ctx: _Context, body_block: HirLabel):
    if ctx.mode != HirMode.HELPER_FUNCTION:
        return
    if ctx.returning_slot() not in ctx.stored_indices_by_block[body_block]:
        return
    # In order to propagate an early return, insert the following:
    #    if $returning:
    #        break
    flag = ctx.load_local(ctx.returning_slot())
    with ctx.new_block() as then_block:
        ctx.break_()
    with ctx.new_block() as else_block:
        ctx.end_branch()
    ctx.if_else(flag, then_block, else_block)


@_register(_stmt_handlers, ast.For)
def _for_stmt(stmt: ast.For, ctx: _Context):
    if len(stmt.orelse) > 0:
        raise ctx.syntax_error("'for-else' is not supported", loc=stmt.orelse[0])

    static_iter_expr = _get_static_iter_expr(stmt.iter, ctx)
    if static_iter_expr is None:
        kind = LoopKind.FOR
        iterable = _expr(stmt.iter, ctx)
    else:
        kind = LoopKind.STATIC_FOR
        with ctx.change_loc(static_iter_expr):
            iterable = _call_static_eval(static_iter_expr,
                                         hir.StaticEvalKind.STATIC_ITER_ITERABLE, ctx)

    ctx.parent_loops.append(kind)
    with ctx.new_block() as body_block:
        _do_assign(body_block.block_parameter(ctx.get_loc(stmt.target)), stmt.target, ctx)
        if not _stmt_list(stmt.body, ctx) and static_iter_expr is None:
            ctx.continue_()
    ctx.parent_loops.pop()

    if static_iter_expr is None:
        ctx.loop(body_block, iterable)
    else:
        ctx.static_foreach(body_block, iterable)
    _propagate_return(ctx, body_block)


@_register(_stmt_handlers, ast.Raise)
def _raise_stmt(stmt: ast.Raise, ctx: _Context):
    if stmt.cause is not None:
        raise ctx.syntax_error("'raise from' syntax is not supported", loc=stmt.cause)

    exc = _get_static_exception_expr(stmt.exc, ctx)
    if exc is None:
        raise ctx.syntax_error("Raised exception must be wrapped in static_exception()")

    _call_static_eval(exc, hir.StaticEvalKind.STATIC_EXCEPTION, ctx, orig_raise=stmt)


def _get_static_exception_expr(expr: ast.expr, ctx: _Context) -> ast.expr | None:
    if not isinstance(expr, ast.Call):
        return None
    if _parse_keyword_like_func(expr.func, ctx) != "static_exception":
        return None

    if len(expr.args) != 1 or len(expr.keywords) != 0:
        raise ctx.syntax_error("static_exception() expects a single expression")

    return expr.args[0]


def _get_static_iter_expr(expr: ast.expr, ctx: _Context) -> ast.expr | None:
    if not isinstance(expr, ast.Call):
        return None
    if _parse_keyword_like_func(expr.func, ctx) != "static_iter":
        return None

    if len(expr.args) != 1 or len(expr.keywords) != 0:
        raise ctx.syntax_error("static_iter() expects a single expression")

    return expr.args[0]


def _combine_ifs(ifs: list[ast.expr]) -> ast.expr:
    if len(ifs) == 1:
        return ifs[0]
    first = ifs[0]
    return ast.BoolOp(op=ast.And(), values=list(ifs),
                      lineno=first.lineno, col_offset=first.col_offset,
                      end_lineno=ifs[-1].end_lineno, end_col_offset=ifs[-1].end_col_offset)


def _static_tuple_comprehension(genexp: ast.GeneratorExp, ctx: _Context) -> HirValue:
    if any(g.is_async for g in genexp.generators):
        raise ctx.syntax_error("async in tuple comprehension is not supported")

    new_scope = ctx.all_scopes[genexp]
    acc_slot = ctx.declare_extra_local("$acc")
    empty_tuple = ctx.build_tuple(())
    ctx.store_local(acc_slot, empty_tuple)

    old_scope = ctx.lexical_scope

    def handle_comprehension(comp_idx: int):
        if comp_idx == len(genexp.generators):
            elt_val = _expr(genexp.elt, ctx)
            singleton = ctx.build_tuple((elt_val,))
            old_acc = ctx.load_local(acc_slot)
            new_acc = ctx.call(operator.add, (old_acc, singleton))
            ctx.store_local(acc_slot, new_acc)
        else:
            comp = genexp.generators[comp_idx]
            static_iter_expr = _get_static_iter_expr(comp.iter, ctx)
            if static_iter_expr is None:
                raise ctx.syntax_error("All iterables in a tuple comprehension must be wrapped"
                                       " in ct.static_iter(),"
                                       " e.g. tuple(... for x in static_iter(...))",
                                       loc=comp.iter)

            with ctx.change_loc(static_iter_expr):
                iterable = _call_static_eval(static_iter_expr,
                                             hir.StaticEvalKind.STATIC_ITER_ITERABLE, ctx)

            # Change the scope after we evaluate the first iterable
            if comp_idx == 0:
                ctx.lexical_scope = new_scope

            with ctx.new_block() as body_block:
                _do_assign(body_block.block_parameter(ctx.get_loc(comp.target)), comp.target, ctx)
                if comp.ifs:
                    cond = _bool_expr(_combine_ifs(comp.ifs), ctx)
                    with ctx.new_block() as then_block:
                        handle_comprehension(comp_idx + 1)
                        ctx.end_branch()
                    ctx.tuple_comp_if(cond, then_block)
                else:
                    handle_comprehension(comp_idx + 1)
            ctx.static_foreach(body_block, iterable)

    try:
        handle_comprehension(0)
    finally:
        ctx.lexical_scope = old_scope

    return ctx.load_local(acc_slot)


def _bool_expr(expr: ast.AST, ctx: _Context) -> HirValue:
    val = _expr(expr, ctx)
    with ctx.change_loc(expr):
        return ctx.call(bool, (val,))


@_register(_stmt_handlers, ast.While)
def _while_stmt(stmt: ast.While, ctx: _Context):
    if len(stmt.orelse) > 0:
        raise ctx.syntax_error("'while-else' is not supported", loc=stmt.orelse[0])

    with ctx.new_block() as body_block:
        # Add "if cond: pass; else: break"
        cond = _bool_expr(stmt.test, ctx)

        with ctx.new_block() as then_block:
            ctx.end_branch()

        with ctx.new_block() as else_block:
            ctx.break_()

        ctx.if_else(cond, then_block, else_block)

        ctx.parent_loops.append(LoopKind.WHILE)
        if not _stmt_list(stmt.body, ctx):
            ctx.continue_()
        ctx.parent_loops.pop()

    ctx.loop(body_block)
    _propagate_return(ctx, body_block)


@_register(_expr_handlers, ast.BoolOp)
def _boolop_expr(boolop: ast.BoolOp, ctx: _Context) -> HirValue:
    assert len(boolop.values) >= 2
    cond0 = _bool_expr(boolop.values[0], ctx)

    if isinstance(boolop.op, ast.And):
        """
        cond = cond0() and cond1():
        -->
        c0 = cond0()
        c = if c0:
            c1 = cond1()
            yield c1
        else:
            yield c0 # False
        """
        with ctx.new_block() as then_block:
            if len(boolop.values) > 2:
                # Consecutive operations with the same operator, such as a or b or c,
                # are collapsed into one node with several values.
                boolop.values = boolop.values[1:]
                cond1 = _bool_expr(boolop, ctx)
            else:
                cond1 = _bool_expr(boolop.values[1], ctx)
            ctx.end_branch(cond1)

        with ctx.new_block() as else_block:
            ctx.end_branch(cond0)

        return ctx.if_else(cond0, then_block, else_block)
    elif isinstance(boolop.op, ast.Or):
        """
        cond = cond0() or cond1():
        -->
        c0 = cond0()
        c = if c0:
            yield c0
        else:
            c1 = cond1()
            yield c1
        """
        with ctx.new_block() as then_block:
            ctx.end_branch(cond0)

        with ctx.new_block() as else_block:
            if len(boolop.values) > 2:
                boolop.values = boolop.values[1:]
                cond1 = _bool_expr(boolop, ctx)
            else:
                cond1 = _bool_expr(boolop.values[1], ctx)
            ctx.end_branch(cond1)

        return ctx.if_else(cond0, then_block, else_block)
    else:
        raise ctx.unsupported_syntax()


@_register(_expr_handlers, ast.IfExp)
def _ifexp_expr(ifexp: ast.IfExp, ctx: _Context) -> HirValue:
    cond = _bool_expr(ifexp.test, ctx)

    with ctx.new_block() as then_block:
        then_val = _expr(ifexp.body, ctx)
        ctx.end_branch(then_val)

    with ctx.new_block() as else_block:
        else_val = _expr(ifexp.orelse, ctx)
        ctx.end_branch(else_val)

    return ctx.if_else(cond, then_block, else_block)


@_register(_expr_handlers, ast.Yield)
def _yield_stmt(stmt: ast.Yield, ctx: _Context) -> HirValue:
    if ctx.mode != HirMode.GENERATOR_CONTEXT_MANAGER:
        raise ctx.unsupported_syntax()
    # GeneratorYield suspends the EvalBlock coroutine of the function body,
    # so it can't be inside a nested block
    if ctx.is_in_nested_block():
        raise ctx.syntax_error("`yield` statement of a generator-based context manager"
                               " must be placed outside of loops and conditional statements")
    if ctx.has_yield:
        raise ctx.syntax_error("Generator-based context manager must have one `yield` statement")
    ctx.has_yield = True

    # A bare `yield` is equivalent to `yield None`
    if stmt.value is None:
        value = HirValue(None, ctx.current_loc)
    else:
        value = _expr(stmt.value, ctx)
    return ctx.generator_yield(value)


@_register(_stmt_handlers, ast.If)
def _if_stmt(stmt: ast.If, ctx: _Context) -> None:
    cond = _bool_expr(stmt.test, ctx)

    with ctx.new_block() as then_block:
        if not _stmt_list(stmt.body, ctx):
            ctx.end_branch()

    with ctx.new_block() as else_block:
        if not _stmt_list(stmt.orelse, ctx):
            ctx.end_branch()

    ctx.if_else(cond, then_block, else_block)


@_register(_stmt_handlers, ast.Continue)
def _continue_stmt(stmt: ast.Continue, ctx: _Context) -> None:
    if ctx.parent_loops and ctx.parent_loops[-1] is LoopKind.STATIC_FOR:
        raise ctx.syntax_error("Continue in a for loop with static_iter() is not supported")
    ctx.continue_()


@_register(_stmt_handlers, ast.Break)
def _break_stmt(stmt: ast.Break, ctx: _Context) -> None:
    if ctx.parent_loops and ctx.parent_loops[-1] is LoopKind.STATIC_FOR:
        raise ctx.syntax_error("Break in a for loop with static_iter() is not supported")
    ctx.break_()


@_register(_stmt_handlers, ast.Return)
def _return_stmt(stmt: ast.Return, ctx: _Context) -> None:
    if ctx.parent_loops and ctx.parent_loops[-1] is LoopKind.STATIC_FOR:
        raise ctx.syntax_error("Returning from a for loop with static_iter() is not supported")

    if stmt.value is None:
        return_val = HirValue(None, ctx.current_loc)
    else:
        return_val = _expr(stmt.value, ctx)
    if ctx.mode == HirMode.ENTRY_POINT:
        ctx.return_(return_val)
    elif ctx.mode == HirMode.GENERATOR_CONTEXT_MANAGER:
        raise ctx.syntax_error("Returning from a generator-based context manager is not supported")
    else:
        ctx.store_local(ctx.retval_slot(), return_val)
        ctx.store_local(ctx.returning_slot(), HirValue(True, ctx.current_loc))
        ctx.break_()


@_register(_stmt_handlers, ast.With)
def _with_stmt(stmt: ast.With, ctx: _Context) -> None:
    for item in stmt.items:
        manager = _expr(item.context_expr, ctx)
        val = ctx.call(hir_stubs.enter_context, (manager,))
        if item.optional_vars is not None:
            _do_assign(val, item.optional_vars, ctx)

    _stmt_list(stmt.body, ctx)

    for _ in stmt.items:
        ctx.call(hir_stubs.pop_context, ())


@_register(_stmt_handlers, ast.Pass)
def _pass_stmt(stmt: ast.Pass, ctx: _Context) -> None:
    pass


def _make_closure(node: ast.FunctionDef | ast.Lambda, ctx: _Context) -> HirValue:
    signature, default_exprs = _signature_from_ast_arguments(node.args)
    default_values = tuple(_expr(x, ctx) for x in default_exprs)
    name = None if isinstance(node, ast.Lambda) else node.name
    desc = FunctionDesc(name, ctx.filename, node.lineno, node.col_offset + 1)

    new_enclosing_local_names = (
            ctx.enclosing_local_names + (tuple(ctx.lexical_scope.function_info.local_names),)
    )
    new_ctx = _Context(ctx.filename, ctx.first_line, desc, node, ctx.frozen_globals,
                       ctx.all_scopes, HirMode.HELPER_FUNCTION,
                       new_enclosing_local_names)

    func_hir = _get_function_hir_inner(signature, new_ctx)
    return ctx.make_closure(func_hir, default_values)


@_register(_stmt_handlers, ast.FunctionDef)
def _function_def_stmt(stmt: ast.FunctionDef, ctx: _Context) -> None:
    if len(stmt.decorator_list) > 0:
        raise ctx.syntax_error("Decorators on nested functions are not supported")

    closure = _make_closure(stmt, ctx)
    ctx.store(stmt.name, closure)


def _signature_from_ast_arguments(aa: ast.arguments) \
        -> tuple[inspect.Signature, list[ast.expr]]:
    def make_default_placeholder(default_expr: ast.expr) -> ClosureDefaultPlaceholder:
        ret = ClosureDefaultPlaceholder(len(all_default_exprs))
        all_default_exprs.append(default_expr)
        return ret

    all_default_exprs: list[ast.expr] = []
    all_params = []
    for p in aa.posonlyargs:
        all_params.append((p, inspect.Parameter.POSITIONAL_ONLY))
    for p in aa.args:
        all_params.append((p, inspect.Parameter.POSITIONAL_OR_KEYWORD))

    # Defaults for POSITIONAL_ONLY & POSITIONAL_OR_KEYWORD
    num_pos_params = len(all_params)
    defaults: list[Any] = [inspect.Parameter.empty] * (num_pos_params - len(aa.defaults))
    for def_expr in aa.defaults:
        defaults.append(make_default_placeholder(def_expr))

    # *args
    if aa.vararg is not None:
        all_params.append((aa.vararg, inspect.Parameter.VAR_POSITIONAL))
        defaults.append(inspect.Parameter.empty)

    # Keyword-only parameters
    for p, def_expr in zip(aa.kwonlyargs, aa.kw_defaults, strict=True):
        all_params.append((p, inspect.Parameter.KEYWORD_ONLY))
        defaults.append(inspect.Parameter.empty if def_expr is None
                        else make_default_placeholder(def_expr))

    # **kwargs
    if aa.kwarg is not None:
        all_params.append((aa.kwarg, inspect.Parameter.VAR_KEYWORD))
        defaults.append(inspect.Parameter.empty)

    parameters = tuple(inspect.Parameter(p.arg, kind, default=default)
                       for (p, kind), default in zip(all_params, defaults, strict=True))
    return inspect.Signature(parameters), all_default_exprs


def _unsupported_stmt(stmt: ast.AST, ctx: _Context) -> None:
    raise ctx.unsupported_syntax()


def _stmt(stmt: ast.AST, ctx: _Context) -> None:
    handler = _stmt_handlers.get(type(stmt), _unsupported_stmt)
    with ctx.change_loc(stmt):
        handler(stmt, ctx)


# Returns True if the statement list ends with a jump ("continue"/"break"/"return")
def _stmt_list(statements: Sequence[ast.stmt], ctx: _Context) -> bool:
    for stmt in statements:
        _stmt(stmt, ctx)
        if ctx.is_ending_with_jump():
            # Skip the "dead" statements after the jump
            return True
    return False


def _get_all_parameters(func_def: ast.FunctionDef | ast.Lambda, ctx: _Context) -> List[ast.arg]:
    if ctx.mode == HirMode.ENTRY_POINT:
        for a in (func_def.args.vararg, func_def.args.kwarg):
            if a is not None:
                raise ctx.syntax_error("Variadic kernel parameters are not supported", a)

    all_args = []
    for arg in func_def.args.posonlyargs:
        all_args.append(arg)
    for arg in func_def.args.args:
        all_args.append(arg)
    if func_def.args.vararg is not None:
        all_args.append(func_def.args.vararg)
    for arg in func_def.args.kwonlyargs:
        all_args.append(arg)
    if func_def.args.kwarg is not None:
        all_args.append(func_def.args.kwarg)
    return all_args


def _ast2hir(func_def: ast.FunctionDef | ast.Lambda, ctx: _Context):
    with ctx.change_loc(func_def):
        if ctx.mode in (HirMode.ENTRY_POINT, HirMode.GENERATOR_CONTEXT_MANAGER):
            assert isinstance(func_def, ast.FunctionDef)
            ends_with_jump = _stmt_list(func_def.body, ctx)

            # Add a Return jump to the root block if it doesn't have one
            if not ends_with_jump and ctx.mode != HirMode.GENERATOR_CONTEXT_MANAGER:
                with ctx.change_loc(Loc.unknown()):
                    ctx.return_()
        elif isinstance(func_def, ast.FunctionDef):
            # To enable early returns in a helper function, wrap the body in a loop.
            # Thus, we can use "break" to implement the return statement.
            with ctx.new_block() as body_block:
                ctx.store_local(ctx.returning_slot(), HirValue(False, ctx.current_loc))
                if not _stmt_list(func_def.body, ctx):
                    ctx.store_local(ctx.retval_slot(), HirValue(None, ctx.current_loc))
                    ctx.break_()

            ctx.loop(body_block)
            ctx.function_result(ctx.load_local(ctx.retval_slot()))
        else:
            assert isinstance(func_def, ast.Lambda)
            ctx.function_result(_expr(func_def.body, ctx))
