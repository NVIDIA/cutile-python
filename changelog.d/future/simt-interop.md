- Add a preview of SIMT interop to the `cuda-tile-preview` package. A tile kernel can
  now call a `cuda.lang` SIMT function on its tiles with
  `cuda.tile_preview.simt_call(function, args, synchronization)`. It requires TileIR
  bytecode version 13.6 or later.
- Add `cuda.tile_preview.simt_map(function, tile)`, which applies a `cuda.lang`
  function to every element of a tile. It requires TileIR bytecode version 13.6 or later.
