"""Figure 1's checks of how it is drawn."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import pytest  # noqa: E402

from continuum_swr_replay.analysis.detection.simulated_run import (  # noqa: E402
    DecodedSimulation,
    simulate_and_decode,
)
from continuum_swr_replay.reported.questions import FIGURES  # noqa: E402
from scripts.figures import generate_figure01 as figure  # noqa: E402

pytestmark = pytest.mark.usefixtures("paper_figure_style")


@pytest.fixture(scope="module")
def sim() -> DecodedSimulation:
    """The simulated run the figure draws, decoded once."""
    return simulate_and_decode()


@pytest.mark.slow
class TestFigure:
    def test_the_figure_draws_its_panels_inside_the_journals_limits(self, sim):
        """The lettered panels of the question list's Figure 1, with no text or
        panel on another (``check_placement``, in :func:`generate_figure`)."""
        fig = figure.generate_figure(sim)
        assert "".join(text.get_text() for text in fig.texts) == FIGURES["1"].panels
        assert FIGURES["1"].script == "scripts/figures/generate_figure01.py"
        figure.check_journal_limits(fig)
        plt.close(fig)

    def test_the_figure_is_placed_in_the_font_of_a_machine_without_arial(self, sim):
        """In DejaVu Sans, the font matplotlib falls back to (the
        continuous-integration machine's), the letters are wider: the figure is
        still placed and no wider than the journal's page."""
        with matplotlib.rc_context({"font.family": "DejaVu Sans"}):
            fig = figure.generate_figure(sim)
            figure.check_journal_limits(fig)
        plt.close(fig)
