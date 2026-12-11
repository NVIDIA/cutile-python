- Fixed a false ``div_by`` assumption on the stride of a size-1 dimension. The stride (the
  constant 1, or a stride passed at launch) was assumed divisible by the number of elements in
  16 bytes, which made such kernels undefined under the Tile IR specification. The stride
  passed for that dimension is now the divisor itself, which no address depends on.
