# SPDX-FileCopyrightText: Copyright (c) <2026> NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

# flake8: noqa

import ast
import inspect
import textwrap

from cuda.tile._passes.ast_util import compute_lexical_scopes, LocalSlot, CapturedSlot


def deco(whatever):
    def wrap(f):
        return f
    return wrap


def func(p1, *p2, **p3):
    p1 = 2
    print([i*i for i in range(10) if (local_i := i) % 2 == 0])
    del nonexistent
    a = 123

    @deco(sneaky_1 := 6)
    def nested_func(p3, p4) -> list[...]:
        nested_var = 40
        nonlocal a
        a = 456

    async def nested_async_def(): pass

    b: list = (sneaky_2 := 8)

    c: list[...] = [sneaky_3 := 10]

    global g
    g = 45

    match p1:
        case (pat1, pat2): pass
        case {"key": pat3, **pat4}: pass
        case list() as match_alias if (walrus := 10): pass
        case (pat5, *pat6): pass
        case _: pass

    try:
        from os import getcwd
        from os import chdir as cd
    except Exception as e:
        print(e)

    print(a, b, c, sneaky_1, sneaky_2, sneaky_3, sneaky_4, local_i)


def _parse(src: str) -> ast.FunctionDef:
    return ast.parse(textwrap.dedent(src)).body[0]


def _find(root: ast.AST, node_type: type, index: int = 0) -> ast.AST:
    return [n for n in ast.walk(root) if isinstance(n, node_type)][index]


def _regular_local_names(scope) -> list[str]:
    info = scope.function_info
    return info.local_names[:info.num_regular_local_slots]


def _comprehension_slot_names(scope) -> list[str]:
    info = scope.function_info
    return info.local_names[info.num_regular_local_slots:]


def test_local_names():
    func_ast = _parse(inspect.getsource(func))
    scope = compute_lexical_scopes(func_ast)[func_ast]
    expected = ['a', 'b', 'c', 'cd', 'e', 'getcwd', 'local_i', 'match_alias', 'nested_async_def',
                'nested_func', 'nonexistent', 'p1', 'p2', 'p3',
                'pat1', 'pat2', 'pat3', 'pat4', 'pat5', 'pat6',
                'sneaky_1', 'sneaky_2', 'sneaky_3', 'walrus']
    assert _regular_local_names(scope) == expected
    assert _comprehension_slot_names(scope) == ['i']
    assert scope.function_info.explicit_globals == {"g"}
    assert scope.function_info.depth == 0
    assert scope.resolve_name("g") is None
    assert scope.resolve_name("print") is None
    assert scope.resolve_name("a") == LocalSlot(expected.index("a"))


def test_nested_function_nonlocal():
    func_ast = _parse(inspect.getsource(func))
    scopes = compute_lexical_scopes(func_ast)
    nested_ast = _find(func_ast, ast.FunctionDef, 1)
    assert nested_ast.name == "nested_func"
    nested = scopes[nested_ast]

    assert nested.function_info.depth == 1
    assert _regular_local_names(nested) == ['nested_var', 'p3', 'p4']
    outer_a = scopes[func_ast].resolve_name("a")
    assert nested.resolve_name("a") == CapturedSlot(0, outer_a.index)
    # Only loads count as captures; `a` is only stored here
    assert nested.function_info.captures == set()


def test_captures_propagate_to_enclosing_function():
    func_ast = _parse("""
        def f(x):
            def g():
                def h():
                    return x
                return h
            return g
    """)
    scopes = compute_lexical_scopes(func_ast)
    g_ast = _find(func_ast, ast.FunctionDef, 1)
    h_ast = _find(func_ast, ast.FunctionDef, 2)
    assert _regular_local_names(scopes[func_ast]) == ['g', 'x']
    x_slot = CapturedSlot(0, 1)
    assert scopes[h_ast].function_info.captures == {x_slot}
    assert scopes[g_ast].function_info.captures == {x_slot}
    assert scopes[func_ast].function_info.captures == set()


def test_comprehension_scoping():
    func_ast = _parse("""
        def f(a, b):
            return [a + b for a in range(a) for b in range(b)]
    """)
    scopes = compute_lexical_scopes(func_ast)
    comp_ast = _find(func_ast, ast.ListComp)
    func_scope = scopes[func_ast]
    comp_scope = scopes[comp_ast]

    assert _regular_local_names(func_scope) == ['a', 'b']
    assert _comprehension_slot_names(func_scope) == ['a', 'b']
    assert comp_scope.function_info is func_scope.function_info
    # Comprehension variables get their own slots, distinct from the parameters
    assert func_scope.resolve_name("a") == LocalSlot(0)
    assert comp_scope.resolve_name("a") == LocalSlot(2)
    assert comp_scope.resolve_name("b") == LocalSlot(3)


def test_nested_comprehension_target_not_leaked_to_outer():
    func_ast = _parse("""
        def f(y):
            return [(y, [y for y in g]) for x in h]
    """)
    scopes = compute_lexical_scopes(func_ast)
    outer_ast = _find(func_ast, ast.ListComp, 0)
    inner_ast = _find(func_ast, ast.ListComp, 1)
    assert _comprehension_slot_names(scopes[func_ast]) == ['x', 'y']
    assert scopes[outer_ast].resolve_name("y") == LocalSlot(0)
    assert scopes[outer_ast].resolve_name("x") == LocalSlot(1)
    assert scopes[inner_ast].resolve_name("y") == LocalSlot(2)
    assert scopes[inner_ast].resolve_name("x") == LocalSlot(1)


def test_walrus_in_comprehension_binds_in_function():
    func_ast = _parse("""
        def f():
            return [(y := x) for x in range(3)]
    """)
    scope = compute_lexical_scopes(func_ast)[func_ast]
    assert _regular_local_names(scope) == ['y']
    assert _comprehension_slot_names(scope) == ['x']


def test_lambda():
    func_ast = _parse("""
        def f(x):
            return lambda p=(d := 1): [(w := p + x) for q in r]
    """)
    scopes = compute_lexical_scopes(func_ast)
    lambda_ast = _find(func_ast, ast.Lambda)
    func_scope = scopes[func_ast]
    lambda_scope = scopes[lambda_ast]

    # The default value is evaluated in the enclosing function,
    # but the body's walrus binds in the lambda
    assert _regular_local_names(func_scope) == ['d', 'x']
    assert _regular_local_names(lambda_scope) == ['p', 'w']
    assert _comprehension_slot_names(lambda_scope) == ['q']
    assert lambda_scope.function_info.depth == 1
    assert lambda_scope.resolve_name("x") == CapturedSlot(0, 1)
    assert lambda_scope.function_info.captures == {CapturedSlot(0, 1)}


def test_lambda_in_comprehension_captures_comprehension_variable():
    func_ast = _parse("""
        def f():
            return [lambda: i for i in range(3)]
    """)
    scopes = compute_lexical_scopes(func_ast)
    lambda_ast = _find(func_ast, ast.Lambda)
    assert scopes[lambda_ast].resolve_name("i") == CapturedSlot(0, 0)
    assert scopes[lambda_ast].function_info.captures == {CapturedSlot(0, 0)}


def test_explicit_global():
    func_ast = _parse("""
        def f():
            global x
            x = 1
            def g():
                return x
            return g
    """)
    scopes = compute_lexical_scopes(func_ast)
    g_ast = _find(func_ast, ast.FunctionDef, 1)
    assert _regular_local_names(scopes[func_ast]) == ['g']
    assert scopes[func_ast].resolve_name("x") is None
    assert scopes[g_ast].resolve_name("x") is None
    assert scopes[g_ast].function_info.captures == set()


def test_unresolved_free_names():
    func_ast = _parse("""
        def f(a):
            global gl
            def g():
                return a + b + gl
            return c + [d for d in e]
    """)
    scopes = compute_lexical_scopes(func_ast)
    g_ast = _find(func_ast, ast.FunctionDef, 1)
    # `gl` is an explicit global of `f`, but not of `g`
    assert scopes[g_ast].function_info.unresolved_free_names == {"b", "gl"}
    assert scopes[func_ast].function_info.unresolved_free_names == {"b", "c", "e", "gl"}
