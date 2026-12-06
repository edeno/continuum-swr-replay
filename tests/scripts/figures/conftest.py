"""Fixtures the figure scripts' tests share."""

from __future__ import annotations

import importlib
import sys
import types

import matplotlib
import pytest

from continuum_swr_replay.visualization.figure_utilities import set_figure_defaults
from continuum_swr_replay.visualization.publication_style import set_publication_style


@pytest.fixture(scope="module", autouse=True)
def paper_style():
    """The style a figure script's ``main`` sets, for every test of a module.

    ``main`` calls ``set_figure_defaults(context="paper")`` then
    ``set_publication_style()``; a test that draws through another function of
    the script draws in the same style. Module scope, so that a module's
    drawn-once fixtures draw in it too; the previous settings come back at
    the module's end.
    """
    with matplotlib.rc_context():
        set_figure_defaults(context="paper")
        set_publication_style()
        yield


@pytest.fixture
def offline(monkeypatch):
    """Import a script with ``spyglass`` stubbed; forget it afterward."""
    common = types.ModuleType("spyglass.common")
    common.PositionIntervalMap = type("PositionIntervalMap", (), {})
    monkeypatch.setitem(sys.modules, "spyglass", types.ModuleType("spyglass"))
    monkeypatch.setitem(sys.modules, "spyglass.common", common)
    data_loaders = importlib.import_module("continuum_swr_replay.data_loaders")
    load_data_was_cached = "load_data" in vars(data_loaders)
    bound = ("continuum_swr_replay.data_loaders.bandit_task",)
    fresh_bound = [name for name in bound if name not in sys.modules]
    imported: list[str] = []

    def load(name: str):
        if name not in sys.modules:
            imported.append(name)
        return importlib.import_module(name)

    yield load

    for name in [*imported, *fresh_bound]:
        sys.modules.pop(name, None)
        parent, _, child = name.rpartition(".")
        if parent in sys.modules:
            vars(sys.modules[parent]).pop(child, None)
    if not load_data_was_cached:
        vars(data_loaders).pop("load_data", None)
