"""The memoryless comparison figure's checks of what it commits to."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402

from continuum_swr_replay.reported.questions import FIGURES  # noqa: E402
from scripts.figures import generate_supp_figure01 as figure  # noqa: E402

REPO = Path(__file__).resolve().parents[3]


@pytest.fixture(scope="module")
def summary() -> pd.DataFrame:
    """The committed sweep summary the figure reads."""
    return pd.read_csv(REPO / figure.SUMMARY_PATH)


def test_the_legend_settings_are_the_codes():
    figure.check_caption_settings(figure.CONFIG)


def test_committed_sweep_summary_passes(summary):
    figure.check_summary_claims(summary)


def test_a_sliding_window_report_of_a_replay_held_still_is_refused(summary):
    held_still = (
        (summary["summary"] == "detection_rate_by_path_and_duration")
        & (summary["measure"] == "sliding_matches")
        & (summary["path_cm"] == 0.0)
    )
    assert held_still.sum() > 0
    changed = summary.copy()
    changed.loc[held_still, "value"] = 0.1
    with pytest.raises(RuntimeError, match="no replay held"):
        figure.check_summary_claims(changed)


def test_the_examples_name_distinct_events_reported_ones_first():
    events = [example.event for example in figure.EXAMPLES]
    assert len(set(events)) == len(events)
    # the columns run in the order of their headings, each heading's together
    groups = [example.group for example in figure.EXAMPLES]
    assert groups == sorted(groups, key=list(figure.EXAMPLE_GROUPS).index)
    # the scattered positions are not filed with the replays
    scattered = next(e for e in figure.EXAMPLES if e.event == figure.FRAGMENTED_EVENT)
    assert scattered.group == "no_trajectory"


@pytest.fixture(scope="module")
def decoded() -> dict:
    """The labeled recording and its two decodes, made once."""
    return figure.simulate_and_decode(figure.N_NEURONS, figure.CONFIG)


@pytest.mark.slow
class TestFigure:
    def test_the_figure_draws_its_panels_inside_the_journals_limits(
        self, summary, decoded
    ):
        """The lettered panels of the question list's Figure S1, with no text or
        panel on another (``check_placement``, in :func:`make_figure`)."""
        fig = figure.make_figure(summary, decoded)
        assert "".join(text.get_text() for text in fig.texts) == FIGURES["S1"].panels
        assert FIGURES["S1"].script == "scripts/figures/generate_supp_figure01.py"
        figure.check_journal_limits(fig)
        figure.check_full_width(fig)
        plt.close(fig)

    def test_the_figure_is_placed_in_the_font_of_a_machine_without_arial(
        self, summary, decoded
    ):
        """In DejaVu Sans, the font matplotlib falls back to (the
        continuous-integration machine's), the letters are wider: the figure is
        still placed and no wider than the journal's page."""
        with matplotlib.rc_context({"font.family": "DejaVu Sans"}):
            fig = figure.make_figure(summary, decoded)
            figure.check_journal_limits(fig)
            figure.check_full_width(fig)
        plt.close(fig)

    def test_main_saves_the_figure_and_what_it_was_drawn_from(
        self, decoded, monkeypatch, tmp_path
    ):
        """The figure is saved with its record: the script, the commit, the
        simulated recording's settings and the sweep summary's sha256; the
        recording's numbers go where they are asked to."""
        from continuum_swr_replay.runs.io import sha256_file

        monkeypatch.setattr(figure, "simulate_and_decode", lambda *args: decoded)
        numbers = tmp_path / "recording.json"
        figure.main(
            ["--output-dir", str(tmp_path / "out"), "--recording-numbers", str(numbers)]
        )
        record = json.loads(
            (tmp_path / "out" / "supp_figure01.provenance.json").read_text()
        )
        assert record["produced_by"] == "scripts/figures/generate_supp_figure01.py"
        assert record["git_commit"]
        simulation = record["simulation"]
        assert simulation["n_neurons"] == figure.N_NEURONS
        assert simulation["seed"] == 0
        assert simulation["shuffle_seed"] == figure.SHUFFLE_RUN_SEED
        assert (
            simulation["sliding_window"]["window_duration_s"]
            == figure.CONFIG.window_duration_s
        )
        assert record["sweep_summary"] == {
            "path": figure.SUMMARY_PATH.name,
            "sha256": sha256_file(REPO / figure.SUMMARY_PATH),
        }
        assert numbers.exists() and (tmp_path / "out" / "supp_figure01.pdf").exists()
