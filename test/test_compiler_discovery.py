# SPDX-FileCopyrightText: Copyright (c) <2026> NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

import os
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

from cuda.tile import _compile


@pytest.mark.parametrize("installed", [(1,), (0, 1), ()], ids=["second", "both", "neither"])
def test_find_pip_tileiras_in_namespace(tmp_path, monkeypatch, installed):
    roots = [tmp_path / "first" / "nvidia" / "cu13", tmp_path / "second" / "nvidia" / "cu13"]
    cu13 = SimpleNamespace(__path__=roots)
    monkeypatch.setitem(sys.modules, "nvidia", SimpleNamespace(cu13=cu13))
    monkeypatch.setitem(sys.modules, "nvidia.cu13", cu13)
    monkeypatch.setattr(_compile.importlib.metadata, "version", lambda name: "13.5.37")

    binary = "tileiras.exe" if os.name == "nt" else "tileiras"
    candidates = [root / "bin" / binary for root in roots]
    for index in installed:
        path = candidates[index]
        path.parent.mkdir(parents=True)
        path.touch()
        path.chmod(0o755)

    if installed:
        found = _compile._find_pip_tileiras()
        assert found is not None
        assert Path(found) == candidates[installed[0]]
    else:
        with pytest.warns(UserWarning, match="Falling back to system tileiras"):
            assert _compile._find_pip_tileiras() is None
