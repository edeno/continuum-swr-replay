"""The Figure 7 draft (``generate_figure07.py``): drawn from small
synthetic tables in the run's columns, its letters placed and nothing
running into anything; the held-out panels (f and h) placeholders without a
summary and filled with one."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from continuum_swr_replay.analysis.replay_models.mpfc import (
    event_rasters as er,
)
from continuum_swr_replay.analysis.replay_models.mpfc import (
    run_reader as mrr,
)
from continuum_swr_replay.analysis.replay_models.mpfc import (
    summaries as mss,
)
from continuum_swr_replay.visualization import mpfc_example_gallery as meg
from continuum_swr_replay.visualization import mpfc_series_panels as msp
from scripts.figures import generate_figure07 as fig6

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
    terms = [(m, t) for _, m, t, _ in msp.SHARE_GROUPS] + [
        (fig6.JOINT, f"k({s}:{w})")
        for _, w in msp.DEPENDENCE_PAIRS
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


def _example(rng, pattern: str, cell: int) -> msp.Example:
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
        for kind in msp.KINDS
    }
    observed = {k: er.joined_lag_rates(cells, er.HISTOGRAM_CELLS) for k in msp.KINDS}
    rates = {k: er.fitted_lag_rate(cells, curves[k]) for k in msp.KINDS}
    return msp.Example(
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
    assert list(panels) == list("abcdefgh")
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


def test_without_a_heldout_summary_panels_f_and_h_say_so(inputs):
    fig, panels = fig6.generate_figure(inputs)
    for letter in "fh":
        texts = [t.get_text() for t in panels[letter][0].texts]
        assert any("running" in t for t in texts), letter
    plt.close(fig)


def test_the_dependence_shares_are_panel_g(inputs):
    """The shares of units whose response depends on the content on the
    current arm and on reward on this visit have their own row: panel g."""
    fig, panels = fig6.generate_figure(inputs)
    titles = {k: [ax.get_title() for ax in axes] for k, axes in panels.items()}
    assert titles["g"] == ["Response depends on"]
    assert all("Response depends on" not in t for k in "abcdefh" for t in titles[k])
    labels = [t.get_text() for t in panels["g"][0].get_xticklabels()]
    assert labels == [label for label, _ in msp.DEPENDENCE_PAIRS]
    plt.close(fig)


def _heldout() -> dict[str, pd.DataFrame]:
    """A held-out summary in the run's columns: each animal's pooled gain in
    ``gain_per_spike`` (``animal_gains``, the scale's name in ``value``) and
    the summary over the animals, its estimate the mean of the animals'
    values; of the real run's size, inside the figure's held-out axis."""
    animals, summary = [], []
    entries = (*fig6.HELDOUT_KIND_ENTRIES, *fig6.HELDOUT_DEPENDENCE_ENTRIES)
    for k, (_, m, a) in enumerate(entries):
        values = [0.0001 * (1 + k + j) * (1 + j % 2) for j in range(len(ANIMALS))]
        for animal, x in zip(ANIMALS, values, strict=True):
            animals.append(
                {
                    "model": m,
                    "against": a,
                    "fit_by": "animal",
                    "base": "B6",
                    "animal": animal,
                    "unit": animal,
                    "value": "gain_per_spike",
                    "gain_per_spike": x,
                }
            )
        mean = float(np.mean(values))
        summary.append(
            {
                "model": m,
                "against": a,
                "fit_by": "animal",
                "base": "B6",
                "value": "gain_per_spike",
                "estimate": mean,
                "low": mean / 2,
                "high": mean * 1.5,
                "n_units": len(ANIMALS),
                "n_animals": len(ANIMALS),
                "n_units_without_value": 0,
            }
        )
    return {
        "gain_summary": pd.DataFrame(summary),
        "animal_gains": pd.DataFrame(animals),
    }


def _write_heldout(run, settings: str, partial: bool = False):
    """The held-out summary of :func:`_heldout` written in ``run`` under one
    settings folder, with the completeness columns; the settings folder."""
    folder = run / "heldout" / settings / "summary"
    folder.mkdir(parents=True)
    read = "a1,a2" if partial else ",".join(ANIMALS)
    for name, table in _heldout().items():
        table.assign(
            partial=partial, animals_planned=",".join(ANIMALS), animals_read=read
        ).to_parquet(folder / f"{name}.parquet")
    return folder.parent


def _read_heldout(settings):
    """The held-out summary as the figure reads it (optional)."""
    return mrr.read_heldout(settings, "optional")


def test_the_heldout_summary_is_read_when_whole(tmp_path):
    assert _read_heldout(None) is None
    assert _read_heldout(tmp_path / "heldout" / "folds5_a") is None
    heldout = _read_heldout(_write_heldout(tmp_path, "folds5_a"))
    assert set(heldout) == {"animal_gains", "gain_summary"}


def test_a_heldout_summary_without_the_animal_table_is_refused(tmp_path):
    """A summary folder made before the animal unit (2026-12-04) has no
    ``animal_gains``: it is refused with a word to rebuild it."""
    settings = _write_heldout(tmp_path, "folds5_a")
    (settings / "summary" / "animal_gains.parquet").unlink()
    with pytest.raises(ValueError, match="animal_gains.*heldout_summary"):
        _read_heldout(settings)


def test_a_partial_heldout_summary_is_refused(tmp_path):
    settings = _write_heldout(tmp_path, "folds5_a", partial=True)
    with pytest.raises(ValueError, match="partial"):
        _read_heldout(settings)


EXPECTED_HELDOUT_F = [
    ("Non-local events vs. no events", "Q-event", "B6"),
    ("Non-local events vs. all SWRs", "Q-event", "Q-lfp"),
    ("All SWRs + No SWR vs. all SWRs", "Q-control", "Q-lfp"),
    ("Separate SWR, No SWR vs. one", "Q-kinds", "Q-event"),
    ("+ SWRs without a non-local event", "Q-lfp-only", "Q-kinds"),
]
EXPECTED_HELDOUT_H = [
    ("+ content on the current arm", "Q-content", "Q-kinds"),
    ("+ reward on this visit", "Q-reward", "Q-kinds"),
]
#: Each held-out panel's letter and its comparisons.
HELDOUT_PANELS = {"f": EXPECTED_HELDOUT_F, "h": EXPECTED_HELDOUT_H}


def test_panel_fs_comparisons_are_the_five_rows_in_order():
    """Non-local events against SWRs alone first, then the kinds and the
    SWRs without a non-local event."""
    assert list(fig6.HELDOUT_KIND_ENTRIES) == EXPECTED_HELDOUT_F


def test_panel_hs_comparisons_are_content_and_reward():
    assert list(fig6.HELDOUT_DEPENDENCE_ENTRIES) == EXPECTED_HELDOUT_H


def test_each_heldout_comparison_is_in_one_panel_only():
    """The seven comparisons of the earlier single panel, each in exactly one
    of f and h."""
    seven = EXPECTED_HELDOUT_F + EXPECTED_HELDOUT_H
    drawn = [*fig6.HELDOUT_KIND_ENTRIES, *fig6.HELDOUT_DEPENDENCE_ENTRIES]
    assert sorted(drawn) == sorted(seven)
    assert len(set(drawn)) == len(seven)
    assert not set(fig6.HELDOUT_KIND_ENTRIES) & set(fig6.HELDOUT_DEPENDENCE_ENTRIES)


@pytest.mark.parametrize("letter", ["f", "h"])
def test_with_a_heldout_summary_its_panels_draw_each_comparison(inputs, letter):
    """Panels f and h are horizontal dot plots: a row per comparison, top to
    bottom in their entries' order, named by the y tick labels, the gain on a
    symmetric log x axis (linear over the figure's limits). Each row's dots are its animals' pooled gains
    (``animal_gains``' ``gain_per_spike``, the values the summary's mean is
    taken over), and the mean over the animals is drawn with its interval:
    the drawn mean is the mean of the drawn dots."""
    heldout = _heldout()
    filled = fig6.Inputs(**{**inputs.__dict__, "heldout": heldout})
    fig, panels = fig6.generate_figure(filled)
    ax = panels[letter][0]
    entries = HELDOUT_PANELS[letter]
    labels = [label for label, *_ in entries]
    assert [t.get_text() for t in ax.get_yticklabels()] == labels
    assert all("\n" not in label for label in labels)
    assert ax.get_xscale() == "symlog"
    assert ax.get_xlabel() == "Held-out gain (nats per spike)"
    renderer = fig.canvas.get_renderer()
    tops = [t.get_window_extent(renderer).y0 for t in ax.get_yticklabels()]
    assert tops == sorted(tops, reverse=True)
    animals = heldout["animal_gains"]
    gids = {c.get_gid() for c in ax.collections if c.get_gid()}
    assert gids == {f"{label}|animals" for label in labels}
    # the means, drawn as "|" marks, in the rows' order
    means = sorted(
        (line for line in ax.lines if line.get_marker() == "|"),
        key=lambda line: line.get_ydata()[0],
    )
    assert len(means) == len(entries)
    for (label, m, a), mean in zip(entries, means, strict=True):
        mine = animals[(animals["model"] == m) & (animals["against"] == a)]
        (dots,) = [c for c in ax.collections if c.get_gid() == f"{label}|animals"]
        drawn = np.sort(dots.get_offsets()[:, 0])
        np.testing.assert_allclose(drawn, np.sort(mine["gain_per_spike"].to_numpy()))
        np.testing.assert_allclose(mean.get_xdata()[0], drawn.mean())
    plt.close(fig)


@pytest.mark.parametrize("font", [None, "DejaVu Sans"])
def test_the_heldout_labels_keep_apart_and_inside_the_figure(inputs, font):
    """The row labels of f and h do not touch one another, stay right of the
    panel left of them in their row (e and g; a gap of at least 3 pt) and
    inside the figure, with the placeholders and with the filled panels (the
    figure's size with each is checked by
    ``test_the_figure_is_inside_the_journals_limits``)."""
    rc = {"font.sans-serif": [font]} if font else {}
    left_of = {"f": "e", "h": "g"}
    with matplotlib.rc_context(rc):
        for heldout in (None, _heldout()):
            fig, panels = fig6.generate_figure(
                fig6.Inputs(**{**inputs.__dict__, "heldout": heldout})
            )
            renderer = fig.canvas.get_renderer()
            boxes = {
                k: [
                    t.get_window_extent(renderer)
                    for t in panels[k][0].get_yticklabels()
                ]
                for k in left_of
            }
            rights = {
                k: panels[n][0].get_tightbbox(renderer).x1 for k, n in left_of.items()
            }
            width = fig.bbox.width
            gap_px = 3 / 72 * fig.dpi
            plt.close(fig)
    for letter, mine in boxes.items():
        for k, a in enumerate(mine):
            assert a.x0 >= rights[letter] + gap_px, (letter, a, rights[letter])
            assert a.x1 <= width
            for b in mine[k + 1 :]:
                assert a.y1 <= b.y0 or b.y1 <= a.y0, (a, b)


@pytest.mark.parametrize(
    "entry", [EXPECTED_HELDOUT_F[0], EXPECTED_HELDOUT_H[0]], ids=["f", "h"]
)
def test_a_heldout_gain_outside_its_panels_axis_is_refused(inputs, entry):
    heldout = _heldout()
    animals = heldout["animal_gains"]
    _, model, against = entry
    mine = (animals["model"] == model) & (animals["against"] == against)
    animals.loc[animals.index[mine][0], "gain_per_spike"] = 10.0
    filled = fig6.Inputs(**{**inputs.__dict__, "heldout": heldout})
    with pytest.raises(ValueError, match="outside the axis"):
        fig6.generate_figure(filled)


def test_the_gallery_is_written_only_into_a_folder_that_is_named(inputs, tmp_path):
    """Without ``--gallery-dir`` the script writes the figure and its
    provenance and nothing else; with it, the gallery and the examples table
    go into that folder. The provenance names the figure's units itself, not
    a path to the table."""
    alone = tmp_path / "alone"
    fig6.save(inputs, alone, Path("a_run"), None)
    assert sorted(path.name for path in alone.iterdir()) == [
        "figure07.pdf",
        "figure07.png",
        "figure07.provenance.json",
    ]
    assert list(tmp_path.iterdir()) == [alone]
    record = json.loads((alone / "figure07.provenance.json").read_text())
    assert "examples_table" not in record["details"]
    assert record["figure"] == "figure07"
    assert record["details"]["mpfc_series_run"] == "a_run"

    units = pd.DataFrame(
        {"animal": ["a1", "a1"], "session_date": ["20200101"] * 2, "cell_id": [3, 5]}
    )
    chosen = fig6.Inputs(
        **{**inputs.__dict__, "candidates": units, "figure_units": units.iloc[:1]}
    )
    gallery = tmp_path / "gallery"
    fig6.save(chosen, tmp_path / "with", Path("a_run"), gallery)
    names = {path.name for path in gallery.iterdir()}
    assert {
        "figure07_draft_example_gallery.pdf",
        "figure07_draft_examples.csv",
    } <= names
    table = pd.read_csv(gallery / "figure07_draft_examples.csv")
    assert list(table["in_figure"]) == [True, False]


def test_the_gallery_has_a_page_per_pattern(inputs):
    pages = meg.gallery_pages(inputs.gallery)
    assert len(pages) == len(fig6.ex.PATTERNS)
    for page in pages:
        plt.close(page)


@pytest.mark.parametrize("font", [None, "DejaVu Sans"])
@pytest.mark.parametrize("filled", [False, True])
def test_the_figure_is_inside_the_journals_limits(inputs, font, filled):
    """The saved size (17.4 by 20 cm at most), the text sizes and the line
    widths, in the paper's font and in the font of a machine without it, with
    the held-out panels as placeholders and filled (the taller of the two:
    their axis labels are the lowest thing drawn)."""
    from continuum_swr_replay.visualization.publication_style import (
        check_journal_limits,
    )

    heldout = _heldout() if filled else None
    with matplotlib.rc_context({"font.sans-serif": [font]} if font else {}):
        fig, _ = fig6.generate_figure(
            fig6.Inputs(**{**inputs.__dict__, "heldout": heldout})
        )
        check_journal_limits(fig)
    plt.close(fig)


@pytest.mark.parametrize("font", [None, "DejaVu Sans"])
def test_the_figure_is_saved_at_the_journals_full_width(inputs, font):
    """As Figures 3 to 6: the saved width is the journal's full page width
    (``publication_style.check_full_width``), in the paper's font and in the
    font of a machine without it; the kinds' legend is the figures' one, with
    each kind's number of events."""
    from continuum_swr_replay.visualization.publication_style import (
        check_full_width,
    )

    with matplotlib.rc_context({"font.sans-serif": [font]} if font else {}):
        fig, _ = fig6.generate_figure(inputs)
        check_full_width(fig)
        (legend,) = fig.legends
        labels = [t.get_text() for t in legend.get_texts()]
    assert all(label.endswith(" events)") for label in labels), labels
    assert [label.split(" (n = ")[0] for label in labels] == [
        k for k in msp.KIND_COLORS if k in inputs.events_by_kind
    ]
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
        mrr.read_run(
            tmp_path,
            None,
            {"cells": fig6.SUMMARY_TABLES["cells"]},
            heldout="optional",
        )


def test_the_figure_refuses_a_heldout_stage_made_on_other_fits(tmp_path):
    """The held-out gains of panels f and h must come from the fits the
    other panels draw: a stage whose run planned other fits is refused, as
    the summary builder refuses it."""
    from tests.support import _mpfc_stored_runs as stored

    tables = {name: stored.summary_table() for name in mrr.SUMMARY_TABLES}
    run_dir, stage = stored.write_runs(tmp_path / "same", found=tables)
    assert (
        mrr.read_run(run_dir, stage, fig6.SUMMARY_TABLES, heldout="optional").heldout
        is not None
    )
    other = {**stored.PLAN, "models": ["B6"]}
    run_dir, stage = stored.write_runs(
        tmp_path / "other", found=tables, heldout_plan=other
    )
    with pytest.raises(ValueError, match="models"):
        mrr.read_run(run_dir, stage, fig6.SUMMARY_TABLES, heldout="optional")
