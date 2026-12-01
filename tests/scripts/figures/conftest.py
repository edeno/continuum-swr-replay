"""Fixtures the figure scripts' tests share."""

from __future__ import annotations

import importlib
import sys
import types

import matplotlib
import pytest

from continuum_swr_replay.visualization.figure_utilities import set_figure_defaults
from continuum_swr_replay.visualization.publication_style import (
    set_publication_style,
)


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


@pytest.fixture(scope="module")
def paper_figure_style():
    """The style the paper figures are saved in, for a module's tests.

    A paper figure's script sets this style when it is imported, but the suite
    starts every test in matplotlib's defaults (``tests/conftest.py``), so that
    no test draws in a style another module's import left. A module that tests
    a paper figure asks for the style by name
    (``pytestmark = pytest.mark.usefixtures("paper_figure_style")``):
    ``set_figure_defaults("paper")`` resets rcParams and
    ``set_publication_style`` sets the paper figures' sizes and turns the
    layout engine off; inside ``rc_context`` both are undone when the module's
    tests end.
    """
    with matplotlib.rc_context():
        set_figure_defaults(context="paper")
        set_publication_style()
        yield
