- Fixed a bug that ``ct.where`` raising ``InternalError`` for non-broadcastable
  shapes. It now raises ``TileTypeError``.
