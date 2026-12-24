- Fixed a bug where ``ct.store`` accepted a tile whose rank differs from the array's
  and generated invalid TileIR bytecode. It now raises ``TileTypeError``.
