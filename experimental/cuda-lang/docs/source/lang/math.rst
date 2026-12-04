.. SPDX-FileCopyrightText: Copyright (c) <2026> NVIDIA CORPORATION & AFFILIATES. All rights reserved.
..
.. SPDX-License-Identifier: Apache-2.0

.. currentmodule:: cuda.lang

.. _lang-math:

Math Functions
==============

``cuda.lang`` provides standard and fast math functions for scalar and vector
computations in SIMT kernels. Start with standard functions such as
:func:`exp`, :func:`sqrt`,
and :func:`pow`. When performance calls for an approximation, their ``_fast``
variants let you trade accuracy and input-range coverage for speed.

Default math operations follow the corresponding Python semantics in static
evaluation and constant folding. Evaluating an expression at compile time
preserves its meaning. Current implementation gaps are tracked in
:ref:`lang-math-feature-gaps`.

Accuracy and Dtypes
-------------------

Standard math functions designed to offer the least surprises in terms of
numerical accuracy. They follow CUDA C++ accuracy requirements. Basic
floating-point arithmetic uses round-to-nearest, ties-to-even by default.
Float32 and float64 division, square root, and reciprocal are correctly
rounded: they return the nearest representable value to the exact mathematical
result. Float16 and bfloat16 versions follow CUDA's half-precision accuracy
requirements, which can use approximations.

Functions such as :func:`exp`, :func:`sin`, :func:`log`, and :func:`rsqrt`
also follow CUDA C++ accuracy requirements, but are not generally guaranteed
to be correctly rounded. Their API entries describe accuracy using units in
the last place (ULPs), relative error, or absolute error. ULPs measure error
relative to the spacing of representable values near the result.

These accuracy bounds apply to the computation dtype. When operands have
different dtypes, :ref:`arithmetic promotion <data-arithmetic-promotion>`
determines their common dtype. For example, dividing two integer operands
with :func:`truediv` produces a float32 result. Check the computation dtype
when comparing results against a reference computed at higher precision.

Floating-point range still matters: results can overflow, underflow, or become
NaN for inputs outside a function's domain. The :ref:`math API reference
<lang-operations-math>` gives each function's accuracy, supported dtypes, and
special-value behavior. NVIDIA's `floating-point documentation
<https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/mathematical-functions.html>`_
provides further background.

.. _data-rounding-modes:
.. _lang-math-rounding:

Rounding and Fusion
-------------------

Some algorithms need a particular rounding direction. Functions that accept
``rounding_mode`` let you select one with a compile-time
:class:`RoundingMode` value:

.. list-table::
   :header-rows: 1
   :widths: 20 80

   * - Mode
     - Direction
   * - ``RN``
     - Nearest representable value, with ties to even.
   * - ``RZ``
     - Toward zero.
   * - ``RM``
     - Toward negative infinity.
   * - ``RP``
     - Toward positive infinity.

The number of rounding steps matters too. In ``x * y + z``, the compiler may
combine the multiplication and addition into a fused multiply-add (FMA).
An FMA computes the product and sum with one final rounding, avoiding the
intermediate rounding of the product. This often improves accuracy, but can
produce a different result from separately rounded multiplication and addition.

Use :func:`fma` to request fusion explicitly. To require separate rounding,
pass an explicit rounding mode to each operation:

.. code-block:: python

   expression = x * y + z  # The compiler may fuse these operations.
   fused = cl.fma(x, y, z)  # One rounding after the product and sum.

   product = cl.mul(x, y, rounding_mode=cl.RoundingMode.RN)
   separate = cl.add(product, z, rounding_mode=cl.RoundingMode.RN)

Fast Math
---------

Fast functions offer approximations with function-specific tradeoffs. These
can include a larger error, a restricted input range, or different handling
of zero, infinity, NaN, and negative inputs. Choose a fast function by checking
its input requirements and error bounds against what your algorithm needs.

For example, :func:`pow_fast` is intended for positive finite bases and
finite floating-point exponents. Use :func:`pow` for integer exponents and
standard power special-value behavior. For :func:`truediv_fast`, select
``approx_range="full"`` or ``"partial"`` according to the denominator range
covered by your inputs.

For some dtypes, the standard and fast versions use the same approximation.
A fast function may also need several machine instructions. Measure
performance in the kernel where you plan to use it;
the ``_fast`` suffix alone does not guarantee a speedup.

Subnormal Values
----------------

Floating-point dtypes represent some values smaller in magnitude than their
smallest normal value. These are called *subnormals*. Preserving them can
require additional instructions in an otherwise fast approximation.

Where supported, ``flush_to_zero=True`` (FTZ) replaces subnormal inputs and
results with zero of the same sign. This can improve performance when those
small values are unimportant to the algorithm. Fast functions that expose
this option default to ``False``; choosing a ``_fast`` function alone does
not enable FTZ.

For a runtime float32 input, the choices are:

.. code-block:: python

   standard = cl.reciprocal(x)
   approximate = cl.reciprocal_fast(x)
   approximate_ftz = cl.reciprocal_fast(x, flush_to_zero=True)

``standard`` uses the correctly rounded reciprocal. ``approximate`` accepts
approximation error while preserving subnormal handling. ``approximate_ftz`` also
allows subnormals to become zero. Select the version whose accuracy and
behavior near zero fit your algorithm. Each API entry lists the supported
combinations of dtype, FTZ, and GPU architecture.

Minimum, Maximum, and NaN
-------------------------

Decide whether NaN should propagate through a minimum or maximum.
:func:`minimum` and :func:`maximum` default to ``propagate_nan=False``:
when exactly one operand is NaN, they return the other operand. If both
operands are NaN, the result is NaN. Pass ``propagate_nan=True`` when either
NaN operand should make the result NaN.

Inside a kernel, the two-argument builtins ``min(x, y)`` and ``max(x, y)``
use the same non-propagating behavior. Min/max vector reductions also default
to ``propagate_nan=False``. The option has no effect on integer operands.

When checking numerical results, use the actual computation dtypes and input
ranges, including any relevant subnormals, signed zeros, infinities, and NaNs.
Choose tolerances from the function's documented accuracy bounds.
