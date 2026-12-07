"""The paper's style for a module of drawing tests: the style a figure
script's ``main`` sets (``set_figure_defaults(context="paper")`` then
``set_publication_style()``), as the figure scripts' tests have it from their
``conftest.py``; a panel module's tests that moved from a script's tests import
:func:`paper_style` to draw in the same style."""

from __future__ import annotations

import matplotlib
import pytest

from continuum_swr_replay.visualization.figure_utilities import set_figure_defaults
from continuum_swr_replay.visualization.publication_style import set_publication_style


@pytest.fixture(scope="module", autouse=True)
def paper_style():
    """The paper's style for every test of the module that imports it; the
    previous settings come back at the module's end."""
    with matplotlib.rc_context():
        set_figure_defaults(context="paper")
        set_publication_style()
        yield
