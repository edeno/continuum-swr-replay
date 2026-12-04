"""The Figure 6 draft (``generate_figure06.py``): drawn from small
synthetic tables in the run's columns, its letters placed and nothing
running into anything; the held-out panel a placeholder without a summary
and filled with one."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402

from continuum_swr_replay.analysis.replay_models.mpfc import (  # noqa: E402
    event_rasters as er,
)
from continuum_swr_replay.analysis.replay_models.mpfc import (  # noqa: E402
    mpfc_series_statistics as mss,
)
from scripts.figures import generate_figure06 as fig6  # noqa: E402

LAGS = np.round(np.arange(-0.24, 0.2401, 0.01), 3)
ANIMALS = ("a1", "a2", "a3")
TERMS = ("k(E_swr)", "k(E_noswr)")


def _kernel_curves(rng) -> pd.DataFrame:
    rows = []
    for animal in ANIMALS:
        for cell in range(4):
            for term in TERMS:
                height = rng.normal(0, 0.5)
                curve = height * np.exp(-0.5 * ((LAGS - 0.05) / 0.04) ** 2)
                for lag, value in zip(LAGS, curve, strict=True):
                    rows.append(
                        {
                            "animal": animal,
                            "session_date": "20200101",
                            "epoch": "",
                            "fit_by": "day",
                            "cell_id": cell,
                            "kind": "mPFC cell",
                            "model": "Q-kinds",
                            "settings": "s",
                            "term": term,
                            "event_set": term[2:-1],
                            "weight": "",
                            "lag_s": lag,
                            "estimate": value,
                            "se": 0.1,
                            "low": value - 0.3,
                            "high": value + 0.3,
                            "why_no_value": "",
                        }
                    )
    return pd.DataFrame(rows)


def _peaks(curves: pd.DataFrame) -> pd.DataFrame:
    key = [
        c for c in curves.columns if c not in ("lag_s", "estimate", "se", "low", "high")
    ]
    top = curves.loc[curves.groupby(key)["estimate"].apply(lambda s: s.abs().idxmax())]
    return top.rename(columns={"lag_s": "peak_lag_s", "estimate": "peak_value"})[
        [*key, "peak_lag_s", "peak_value"]
    ]


def _over_and_spread() -> tuple[pd.DataFrame, pd.DataFrame]:
    over, spread = [], []
    for term in TERMS:
        for reading, level in (
            ("cell_sd", 0.3),
            ("cell_sd_noise_floor", 0.1),
            ("cell_mean", 0.0),
        ):
            for lag in LAGS:
                over.append(
                    {
                        "model": "Q-kinds",
                        "term": term,
                        "reading": reading,
                        "lag_s": lag,
                        "estimate": level,
                        "low": level - 0.05,
                        "high": level + 0.05,
                    }
                )
                for k, animal in enumerate(ANIMALS):
                    spread.append(
                        {
                            "model": "Q-kinds",
                            "term": term,
                            "reading": reading,
                            "lag_s": lag,
                            "animal": animal,
                            "day_mean": level + 0.02 * k,
                        }
                    )
    return pd.DataFrame(over), pd.DataFrame(spread)


def _shares() -> tuple[pd.DataFrame, pd.DataFrame]:
    terms = [(m, t) for _, m, t, _ in fig6.SHARE_GROUPS] + [
        (fig6.JOINT, f"k({s}:{w})")
        for _, w in fig6.DEPENDENCE_PAIRS
        for s in ("E_swr", "E_noswr")
    ]
    over = pd.DataFrame(
        [
            {
                "model": m,
                "term": t,
                "estimand_id": "share_responding",
                "estimate": 0.4,
                "low": 0.3,
                "high": 0.5,
            }
            for m, t in terms
        ]
    )
    spread = pd.DataFrame(
        [
            {
                "model": m,
                "term": t,
                "estimand_id": "share_responding",
                "animal": a,
                "day_mean": 0.3 + 0.1 * k,
            }
            for m, t in terms
            for k, a in enumerate(ANIMALS)
        ]
    )
    return over, spread


def _example(rng, pattern: str, cell: int) -> fig6.Example:
    edges = np.linspace(-0.25, 0.25, 251)
    rasters = {}
    for kind, n in (("No SWR", 40), ("SWR", 30)):
        has_row = np.ones((n, 250), dtype=bool)
        has_row[:5, :60] = False  # no data before some events
        spikes = (rng.random((n, 250)) < 0.02) & has_row
        events = pd.DataFrame({"event_id": range(n), "event_start_s": np.arange(n)})
        rasters[kind] = er.EventRaster(events, edges, spikes.astype(int), has_row, 0)
    points = np.round(np.arange(-0.24, 0.2401, 0.01), 3)
    edges = np.concatenate([[-0.25], (points[:-1] + points[1:]) / 2, [0.25]])
    cells = pd.DataFrame(
        {
            "lo": edges[:-1],
            "hi": edges[1:],
            "point": points,
            "seconds": np.full(points.size, 2.0),
            "observed": rng.poisson(10, points.size).astype(float),
            "expected": np.full(points.size, 10.0),
        }
    )
    curves = {
        kind: pd.DataFrame(
            {
                "lag_s": LAGS,
                "estimate": 0.2 * np.sin(10 * LAGS),
                "low": -0.3,
                "high": 0.4,
            }
        )
        for kind in fig6.KINDS
    }
    observed = {k: er.joined_lag_rates(cells, fig6.HISTOGRAM_CELLS) for k in fig6.KINDS}
    rates = {k: er.fitted_lag_rate(cells, curves[k]) for k in fig6.KINDS}
    return fig6.Example(
        "a1", "20200101", cell, pattern, 1234, rasters, observed, rates, curves
    )


@pytest.fixture(scope="module")
def inputs():
    rng = np.random.default_rng(0)
    curves = _kernel_curves(rng)
    peaks = _peaks(curves)
    calls = mss.responding_cells(curves)
    over, spread = _over_and_spread()
    share_over, share_spread = _shares()
    examples = [_example(rng, p, k) for k, p in enumerate(fig6.ex.PATTERNS)]
    return fig6.Inputs(
        summaries={
            "kernel_curves": curves,
            "peak_times": peaks,
            "kernel_curves__over_animals": over,
            "kernel_curves__spread_over_days": spread,
            "responding_share__over_animals": share_over,
            "responding_share__spread_over_days": share_spread,
        },
        calls=calls,
        similarity_days=mss.kind_similarity_by_day(peaks, calls),
        figure_examples=examples,
        gallery=examples,
        events_by_kind={"No SWR": 120, "SWR": 90},
    )


def test_the_draft_is_lettered_and_nothing_runs_into_anything(inputs):
    fig, panels = fig6.generate_figure(inputs)
    assert list(panels) == list("abcdefg")
    letters = {t.get_text() for t in fig.texts if t.get_text() in panels}
    assert letters == set(panels)
    # every example's raster shows its spikes, each kind in its block
    raster = panels["a"][0]
    gids = {c.get_gid() for c in raster.collections}
    assert {"No SWR|spikes", "SWR|spikes"} <= gids
    # no per-cell titles in the figure; the rate row a histogram under a line
    assert all(ax.get_title() == "" for ax in panels["a"])
    rate = panels["a"][1]
    assert {"No SWR|observed", "SWR|observed"} <= {p.get_gid() for p in rate.patches}
    assert {"No SWR|fitted", "SWR|fitted"} <= {line.get_gid() for line in rate.lines}
    assert rate.get_ylim()[0] == 0
    # every mean line of every example lies inside its axes (bands may be cut)
    for ax in panels["a"]:
        low, high = ax.get_ylim()
        for line in ax.lines:
            if (line.get_gid() or "").endswith(("|kernel", "|fitted")):
                y = np.asarray(line.get_ydata(), dtype=float)
                assert low <= np.nanmin(y) and np.nanmax(y) <= high, line.get_gid()
    # no bare "(×)" anywhere
    assert not any(
        "(\u00d7)" in t.get_text() for t in fig.findobj(matplotlib.text.Text)
    )
    plt.close(fig)


def test_without_a_heldout_summary_panel_g_says_so(inputs):
    fig, panels = fig6.generate_figure(inputs)
    texts = [t.get_text() for t in panels["g"][0].texts]
    assert any("running" in t for t in texts)
    plt.close(fig)


def _heldout() -> dict[str, pd.DataFrame]:
    """A held-out summary in the run's columns: two days per animal, each
    day's gain in ``gain_per_spike`` and the scale's name in ``value``."""
    days, summary = [], []
    for k, (_, m, a) in enumerate(fig6.HELDOUT_ENTRIES):
        for j, animal in enumerate(ANIMALS):
            for d, date in enumerate(("20200101", "20200102")):
                days.append(
                    {
                        "model": m,
                        "against": a,
                        "animal": animal,
                        "session_date": date,
                        "unit": f"{animal}/{date}",
                        "value": "gain_per_spike",
                        "gain_per_spike": 0.001 * (1 + k + j) * (1 + 2 * d),
                    }
                )
        mean = 0.001 * (1 + k + 1) * 2
        summary.append(
            {
                "model": m,
                "against": a,
                "value": "gain_per_spike",
                "estimate": mean,
                "low": mean / 2,
                "high": mean * 1.5,
                "n_units": 2 * len(ANIMALS),
                "n_animals": len(ANIMALS),
                "n_units_without_value": 0,
            }
        )
    return {"gain_summary": pd.DataFrame(summary), "day_gains": pd.DataFrame(days)}


def _write_heldout(run, settings: str, partial: bool = False) -> None:
    """The held-out summary of :func:`_heldout` written in ``run`` under one
    settings folder, with the completeness columns."""
    folder = run / "heldout" / settings / "summary"
    folder.mkdir(parents=True)
    read = "a1,a2" if partial else ",".join(ANIMALS)
    for name, table in _heldout().items():
        table.assign(
            partial=partial, animals_planned=",".join(ANIMALS), animals_read=read
        ).to_parquet(folder / f"{name}.parquet")


def test_the_heldout_summary_is_read_when_whole(tmp_path):
    assert fig6.read_heldout(tmp_path) is None
    _write_heldout(tmp_path, "folds5_a")
    heldout = fig6.read_heldout(tmp_path)
    assert set(heldout) == {"day_gains", "gain_summary"}


def test_a_partial_heldout_summary_is_refused(tmp_path):
    _write_heldout(tmp_path, "folds5_a", partial=True)
    with pytest.raises(ValueError, match="partial"):
        fig6.read_heldout(tmp_path)


def test_two_heldout_settings_folders_are_refused_by_name(tmp_path):
    _write_heldout(tmp_path, "folds5_a")
    _write_heldout(tmp_path, "folds5_b")
    with pytest.raises(ValueError, match="folds5_a.*folds5_b"):
        fig6.read_heldout(tmp_path)


EXPECTED_HELDOUT = [
    ("Non-local events vs. no events", "Q-event", "B6"),
    ("Non-local events vs. all SWRs", "Q-event", "Q-lfp"),
    ("All SWRs + No SWR vs. all SWRs", "Q-control", "Q-lfp"),
    ("Separate SWR, No SWR vs. one", "Q-kinds", "Q-event"),
    ("+ SWRs without a non-local event", "Q-lfp-only", "Q-kinds"),
    ("+ content on the current arm", "Q-content", "Q-kinds"),
    ("+ reward on this visit", "Q-reward", "Q-kinds"),
]


def test_panel_gs_comparisons_are_the_seven_rows_in_order():
    """Non-local events against SWRs alone first, then what the response
    depends on."""
    assert list(fig6.HELDOUT_ENTRIES) == EXPECTED_HELDOUT


def test_with_a_heldout_summary_panel_g_draws_each_comparison(inputs):
    """Panel g is a horizontal dot plot: a row per comparison, top to bottom
    in :data:`HELDOUT_ENTRIES`' order, named by the y tick labels, the gain
    on a symmetric log x axis. Each row's dots are its animals' gains, each
    the mean of its days' ``gain_per_spike`` (the value the summary's mean
    is taken over), and the mean over the animals is drawn with its
    interval."""
    heldout = _heldout()
    filled = fig6.Inputs(**{**inputs.__dict__, "heldout": heldout})
    fig, panels = fig6.generate_figure(filled)
    ax = panels["g"][0]
    labels = [label for label, *_ in fig6.HELDOUT_ENTRIES]
    assert [t.get_text() for t in ax.get_yticklabels()] == labels
    assert all("\n" not in label for label in labels)
    assert ax.get_xscale() == "symlog"
    assert ax.get_xlabel() == "Held-out gain (nats per spike)"
    renderer = fig.canvas.get_renderer()
    tops = [t.get_window_extent(renderer).y0 for t in ax.get_yticklabels()]
    assert tops == sorted(tops, reverse=True)
    days = heldout["day_gains"]
    for label, m, a in fig6.HELDOUT_ENTRIES:
        mine = days[(days["model"] == m) & (days["against"] == a)]
        expected = mine.groupby("animal")["gain_per_spike"].mean().sort_values()
        (dots,) = [c for c in ax.collections if c.get_gid() == f"{label}|animals"]
        drawn = np.sort(dots.get_offsets()[:, 0])
        np.testing.assert_allclose(drawn, expected.to_numpy())
    plt.close(fig)


@pytest.mark.parametrize("font", [None, "DejaVu Sans"])
def test_panel_gs_labels_keep_apart_and_inside_the_panel(inputs, font):
    """Panel g's row labels do not touch one another, stay right of panel f
    (a gap of at least 3 pt) and inside the figure, and the filled panel
    makes the figure no taller than the placeholder does (the figure is
    near the journal's height)."""
    rc = {"font.sans-serif": [font]} if font else {}
    with matplotlib.rc_context(rc):
        heights = []
        for heldout in (None, _heldout()):
            fig, panels = fig6.generate_figure(
                fig6.Inputs(**{**inputs.__dict__, "heldout": heldout})
            )
            renderer = fig.canvas.get_renderer()
            heights.append(fig.get_tightbbox(renderer).height)
            boxes = [
                t.get_window_extent(renderer) for t in panels["g"][0].get_yticklabels()
            ]
            f_right = panels["f"][0].get_tightbbox(renderer).x1
            width = fig.bbox.width
            plt.close(fig)
    assert heights[1] <= heights[0] + 1e-6
    gap_px = 3 / 72 * fig.dpi
    for k, a in enumerate(boxes):
        assert a.x0 >= f_right + gap_px, (a, f_right)
        assert a.x1 <= width
        for b in boxes[k + 1 :]:
            assert a.y1 <= b.y0 or b.y1 <= a.y0, (a, b)


def test_a_heldout_gain_outside_panel_gs_axis_is_refused(inputs):
    heldout = _heldout()
    heldout["day_gains"].loc[0, "gain_per_spike"] = 10.0
    filled = fig6.Inputs(**{**inputs.__dict__, "heldout": heldout})
    with pytest.raises(ValueError, match="outside the axis"):
        fig6.generate_figure(filled)


def test_the_gallery_has_a_page_per_pattern(inputs):
    pages = fig6.gallery_pages(inputs.gallery)
    assert len(pages) == len(fig6.ex.PATTERNS)
    for page in pages:
        plt.close(page)


def test_the_figure_is_inside_the_journals_limits_in_the_ci_font(inputs):
    from continuum_swr_replay.visualization.publication_style import (
        check_journal_limits,
    )

    with matplotlib.rc_context({"font.sans-serif": ["DejaVu Sans"]}):
        fig, _ = fig6.generate_figure(inputs)
    assert fig.get_figwidth() == pytest.approx(6.5)
    check_journal_limits(fig)
    plt.close(fig)


def test_a_summary_not_read_whole_is_refused(tmp_path):
    folder = tmp_path / "summaries"
    folder.mkdir()
    pd.DataFrame(
        {
            "model": ["Q-kinds"],
            "partial": [True],
            "animals_planned": ["a1"],
            "animals_read": ["a1"],
        }
    ).to_parquet(folder / "cells.parquet")
    with pytest.raises(ValueError, match="partial"):
        fig6._read(tmp_path, "cells", ["Q-kinds"])
