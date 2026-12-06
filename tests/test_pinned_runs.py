"""The pinned runs' module: its ``__all__`` is its pins, and ``paths`` reads them
when called, through the module, so one patch point moves a pin."""

from __future__ import annotations

import ast
from pathlib import Path

from continuum_swr_replay import paths, pinned_runs


def test_all_lists_every_public_name_the_module_defines():
    """``pinned_runs.__all__`` is the module's public names: none missing, none stale."""
    tree = ast.parse(Path(pinned_runs.__file__).read_text())
    defined = []
    for node in tree.body:
        if isinstance(node, ast.Assign):
            defined += [t.id for t in node.targets if isinstance(t, ast.Name)]
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            defined.append(node.target.id)
        elif isinstance(node, ast.FunctionDef | ast.ClassDef):
            defined.append(node.name)
    public = {name for name in defined if not name.startswith("_")}
    assert set(pinned_runs.__all__) == public
    assert len(pinned_runs.__all__) == len(public)


def test_paths_does_not_carry_the_pins():
    for name in pinned_runs.__all__:
        assert not hasattr(paths, name), name
        assert name not in paths.__all__, name


def test_a_patched_pin_moves_the_folder_paths_gives(monkeypatch, tmp_path):
    monkeypatch.setenv(paths.PROCESSED_DATA_DIR_ENV, str(tmp_path))
    monkeypatch.setattr(pinned_runs, "RATE_SERIES_RUN", "patched")
    assert paths.rate_series_run_dir() == paths.rate_series_root() / "patched"
    monkeypatch.setattr(pinned_runs, "CONTENT_SERIES_HELDOUT", ("r", "s"))
    assert paths.series_heldout_dir("content") == (
        paths.content_series_root() / "r" / "heldout" / "s"
    )
