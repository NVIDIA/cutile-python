- Add a `debug_info` option to `cuda.tile.compilation.export_kernel`. The default,
  `"line"`, emits cubin line tables. `"full"` emits device debug information at
  optimization level 0. Both modes retain source debug metadata in TileIR bytecode.
  `"none"` omits debug information from both export formats.
