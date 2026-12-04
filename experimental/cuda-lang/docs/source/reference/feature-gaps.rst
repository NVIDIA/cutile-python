.. SPDX-FileCopyrightText: Copyright (c) <2026> NVIDIA CORPORATION & AFFILIATES. All rights reserved.
..
.. SPDX-License-Identifier: Apache-2.0

Feature Gaps
============

``cuda.tile`` and ``cuda.lang`` share language semantics, with differences in
supported kernel arguments and public tooling. The table summarizes current
feature availability. Outstanding ``cuda.lang`` math implementation gaps are
listed :ref:`below <lang-math-feature-gaps>`.

.. list-table::
   :header-rows: 1
   :widths: 50 25 25

   * - Feature
     - ``cuda.tile``
     - ``cuda.lang``
   * - Lists of arrays as kernel arguments
     - Supported
     - Not supported
   * - Kernel export / ahead-of-time compilation
     - Supported
     - Not supported
   * - Compiled host functions (``host_entry``)
     - Not supported
     - Supported
   * - Autotuning API (``tune``)
     - Supported
     - Not supported

Unsupported features may become available in future releases.

Lists of Arrays
---------------

Tile kernels accept non-empty Python lists whose arrays have the same rank
and dtype. The list view supports ``len`` and runtime integer indexing, and
its structure is immutable. See :doc:`/tile/data` for the argument interface.

SIMT kernels and compiled host entries currently do not support list arguments.
Both models accept tuples of arrays with a compile-time-known structure and
constant tuple indices. See :ref:`language-entry-arguments` for the entry
argument types and their conversion rules.

Kernel Export and AOT Compilation
---------------------------------

:py:func:`cuda.tile.compilation.export_kernel` exports kernels as cubin files
or Tile IR bytecode, using explicit argument signatures and constraints.
The :doc:`/tile/compilation` chapter describes these formats and calling
conventions.

``cuda.lang`` currently exposes JIT kernel execution through
:py:func:`cuda.lang.launch`; a public kernel export/AOT API is not available.

Compiled Host Functions
-----------------------

:py:obj:`cuda.lang.host_entry` compiles Python functions into CPU code that can
launch SIMT kernels. Host functions and the kernels they launch have separate
specializations. See :ref:`lang-compiled-host-functions` for the interface
and specialization rules.

Autotuning
----------

:py:func:`cuda.tile.tune.exhaustive_search` measures kernel performance over
a finite configuration space and reports measurements and the best configuration.
The :doc:`/tile/performance` chapter describes the tuning API and compiler hints.
``cuda.lang`` currently has no corresponding public autotuning API.

.. _lang-math-feature-gaps:

CUDA Lang Math
--------------

The :doc:`math guide </lang/math>` describes the intended math semantics and
how to select accuracy, rounding, and fast approximations. The following
entries record current implementation gaps to be fixed. They do not define
alternative semantics for static evaluation or constant folding: default
math operations should follow the corresponding Python semantics in those
contexts.

Constant Evaluation
~~~~~~~~~~~~~~~~~~~

Constant folding of binary arithmetic can ignore rounding, saturation,
flush-to-zero (FTZ), and fast approximation options. For example,
``cl.add(2.0, 3.0, saturation_mode=cl.SaturationMode.SAT)`` currently produces
``5.0`` when folded, while runtime operands produce the required ``1.0``.
Likewise, ``cl.pow_fast(-2.0, 3.0)`` can fold to ``-8.0``, while runtime
operands produce NaN according to the fast function's domain rules.

Constant and runtime minimum/maximum operations can also disagree on NaN and
signed-zero handling. For example, ``cl.minimum(nan, 1.0)`` currently folds
to NaN, while runtime operands produce ``1.0`` with the default
``propagate_nan=False``. Constant evaluation can ignore an explicit
``propagate_nan=True`` as well. These discrepancies affect numerical
consistency across evaluation paths.

Default Arithmetic and Contraction
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Default named arithmetic and operator expressions can differ in contraction.
``x * y + z`` may fuse into a multiply-add, while
``cl.add(cl.mul(x, y), z)`` currently enforces separate rounding even when
``rounding_mode`` is omitted. This can change both the result and instruction
count. Explicit rounding modes and :py:func:`cuda.lang.fma` provide control
over separate rounding and fusion, respectively.

Integer Exponents
~~~~~~~~~~~~~~~~~

Power uses an integer-exponent path for exponent dtypes whose entire range
fits signed int32. Wider integer dtypes, including uint32 and int64, are
converted to the base's floating dtype. This can lose the exponent's value
and parity, even when the particular value fits int32.

For example, with a runtime float32 base of ``-1.0`` and exponent value
``2**24 + 1``, :py:func:`cuda.lang.pow` returns ``-1.0`` for an int32 exponent
but ``+1.0`` for uint32 or int64. Conversion to float32 rounds the odd
exponent to an even value. The ``**`` operator has the same gap. Runtime
power with both operands of integer dtype is currently unsupported.

Floor Division and Divmod
~~~~~~~~~~~~~~~~~~~~~~~~~

Floating-point ``//`` and :py:func:`cuda.lang.floordiv` currently compute a
rounded quotient followed by ``floor``, which can differ from Python's float
floor division. With runtime float64 operands, ``1.0 // 0.1`` produces
``10.0`` instead of Python's ``9.0``. This can also make the quotient
inconsistent with the remainder returned by ``%``.

Floating-point :py:func:`cuda.lang.divmod` and builtin ``divmod`` are currently
unsupported, although floating-point ``//`` and ``%`` are available.

Builtin Math Functions
~~~~~~~~~~~~~~~~~~~~~~

For runtime operands, builtin ``abs(x)`` and ``pow(x, y)`` are currently
unsupported. Use :py:func:`cuda.lang.abs`, :py:func:`cuda.lang.pow`, or
``x ** y``. The two-argument builtins ``min(x, y)`` and ``max(x, y)`` are
supported. This difference in availability is a gap in builtin coverage.

Fast Function Defaults
~~~~~~~~~~~~~~~~~~~~~~

Some supported dtype/function combinations reject the default FTZ option:

* :py:func:`cuda.lang.exp2_fast` with bfloat16 requires explicit
  ``flush_to_zero=True`` and SM90 or newer; the default is ``False``.
* :py:func:`cuda.lang.reciprocal_fast` and
  :py:func:`cuda.lang.rsqrt_fast` with float64 require explicit
  ``flush_to_zero=True``; the default is ``False``. These functions produce
  reduced-precision approximations.

Consult each API entry for the valid dtype, option, and target combinations.
