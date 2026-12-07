#!/usr/bin/env python
"""Generate Figure 7: what mPFC units do around SWR and No SWR events, from
the stored tables of a run of the mPFC model series (``docs/mpfc_series.md``).
A draft: the runs are draft runs, and the values the text cites from them
(``reported/mpfc/series.py``, the mPFC summary's ``series_*`` values) are
pending.

The figure goes to ``paper/figures/figure07/`` (``figure07.png``, ``.pdf``
and ``figure07.provenance.json``, ``figure_utilities.figure_record``: the files
read and, in its details, the units drawn). With
``--gallery-dir``, a gallery of candidate example units and the table of the
chosen units are written into that folder too (an aid for choosing the
examples; not committed).

Nothing is fitted here. The script reads the run's summaries and the held-out
summary through the mPFC run reader (``analysis/replay_models/mpfc/run_reader``,
which the mpfc summary reads through too), its checks
(goodness of fit) and its cohort files (each day's rows, 2 ms spike counts and
events), and calls the analysis functions of ``analysis/replay_models/mpfc``
(``event_rasters``, ``example_cells``, ``summaries``) on them. The script
reads its inputs and lays the figure out (the grid, sizes, letters, legend
and checks); every panel is drawn by a function of
``visualization/mpfc_series_panels``. The two kinds in their
colors (``palettes.COLORS``: "SWR", "No SWR"), named once above the panels
with each kind's events: over all the run's days, the events of the set that
reach a kept row of the day (the rows ``design.prepare_day`` keeps;
``event_rasters.events_reaching_by_epoch``), counted when the cohort files
are read. A rate change is drawn as the firing rate relative to the
baseline, its ticks ``0.5×``, ``1×``, ``2×`` (2× is twice the baseline).

    a — example units (the lead's request), one column each, on one time
        axis (-250 to +250 ms from the event's start, the kernel's window):
        a raster (one row per event, the No SWR events in one block and the
        SWR events in another, each in time order, a spike a tick in the
        kind's color; a lag with no row of the unit's fit gray: no data;
        each block's number of events beside it); the unit's observed firing
        rate around each kind's events as a histogram of 20 ms bins (two of
        the checks' 10 ms lag cells joined, ``event_rasters.joined_lag_rates``;
        their observed spikes over their seconds; a row is in the lag cell of
        its nearest event of the set; the outer units are 15 ms, so the last
        bin is one 15 ms unit) under the model's smooth firing
        rate around each kind's events (``event_rasters.fitted_lag_rate``: a
        baseline times the kernel's rate change, the baseline the level that
        reproduces the ``Q-kinds`` checks' expected spikes over the lag
        units; the own history and the other terms are averaged into it),
        with the kernel's band carried onto it; the fitted kernel of each
        kind as the firing rate relative to baseline with its simultaneous
        band (``Q-kinds``). Every event is drawn (no subsampling). No titles:
        the units' identities are in the examples table and the provenance.
        The rows are ``mpfc_series_panels.EXAMPLE_ROWS``; any one can be left out.
    b — every unit's kernel as a rate change, SWR and No SWR images on one
        diverging scale centered at 1 (its ends hold the values beyond), the
        units in ONE order for both images: by the sign, then the lag of the
        unit's SWR peak (``example_cells.image_order``). The order is taken
        from the SWR image, so its diagonal is made by the ordering; the No
        SWR image in the same order is the comparison.
    c — how alike the kinds are per unit: each unit's peak log rate change
        for SWR events against No SWR events (``peak_times``, ``Q-kinds``; a
        point per unit), and per animal the share of the units responding to
        both whose peaks have one sign and the rank correlation of the two
        peaks (``summaries.kind_similarity_by_day``, a dot per
        animal: the mean of its days; the mean over the animals with its
        interval, ``values_over_animals``). A unit responds when its
        simultaneous band excludes zero at some lag (``responding_cells``
        on the stored ``kernel_curves``).
    d — the population, by lag (``kernel_curves__over_animals``, ``Q-kinds``):
        the SD over units of the log rate change (``cell_sd``) with its noise
        floor (``cell_sd_noise_floor``, dashed in the kind's color), and the
        mean over units (``cell_mean``) with its band; a thin line per animal
        (``kernel_curves__spread_over_days``' ``day_mean``); and when the
        responding units' responses peak: a histogram of each kind's peak
        times (``peak_times``' ``peak_lag_s``) over the units that respond to
        that kind (band excludes zero somewhere; a unit without a response
        has no peak time), in 20 ms bins (two points of the 10 ms reading
        grid, ``mpfc_series_panels.PEAK_EDGES``), computed per day, an animal's the mean of
        its days' shares, then averaged over the animals
        (``summaries.peak_time_histogram``); above it a dot per
        animal at its median peak time (the mean of its days' medians) and a
        bar at the mean of the animals' medians.
        The units counted per kind are in the cell's title and the
        provenance. The kernels are held at zero at -250 and +250 ms, so no
        peak sits at the window's edges. d has its own row; e and f the row
        below it; g and h, the content and reward effects, a row of their own
        (the lead, 2026-12-04).
    e — the share of units with a response (``responding_share``, a dot per
        animal from ``__spread_over_days``, the mean over the animals and its
        interval from ``__over_animals``): SWR events and No SWR events
        (``Q-kinds``), their difference (``k(E_swr) - k(E_noswr)``), and
        ripples without a non-local event (``k(E_lfp_only)``, ``Q-lfp-only``).
    f — the held-out summary: a labeled placeholder until the
        cross-validation run's summary (``--heldout-dir``, the settings
        folder ``<run>/heldout/<settings>``, its ``summary/``) exists; then
        each comparison of :data:`HELDOUT_KIND_ENTRIES`' gain in nats per held-out spike, a row
        each (non-local events against the SWRs alone, then the two kinds and
        the SWRs without a non-local event), drawn as the rate and content
        series' held-out panels turned on their side, at their animal unit: a
        dot per animal (its units' summed gain over their summed held-out
        spikes, over all its days, ``animal_gains``) and the mean over the
        animals with the plain t interval over them in black
        (``gain_summary``), on a symmetric log x axis with a dashed line at
        zero (:data:`HELDOUT_F_AXIS`).
    g — the share of units whose response depends on the content on the
        current arm and on reward on this visit, per kind (``joint``:
        ``k(E_swr:cur)``, ``k(E_noswr:cur)``, ``:rew``), drawn as e; the
        weights drawn are ``mpfc_series_panels.DEPENDENCE_PAIRS`` (event length is in the
        model, not drawn: the lead, 2026-12-03).
    h — the held-out gains of what the response depends on
        (:data:`HELDOUT_DEPENDENCE_ENTRIES`: the content on the current arm
        and reward on this visit, each against ``Q-kinds``), drawn as f on its
        own x axis (:data:`HELDOUT_H_AXIS`).

The example units (rule in ``example_cells``, the lead's decision of
2026-12-03 16:40; the chosen units with their rate, events and strength are
in the provenance and in ``figure07_draft_examples.csv``): eligible when the
``Q-kinds`` fit is kept, the unit fires at least ``example_cells.MIN_RATE_HZ``
on average over the rows of its fit and at least ``MIN_STRONG_EVENTS`` events
of each kind reach its rows; its strength for a kind is the largest
``|log rate change|`` over the simultaneous band's half-width at a lag where
the band excludes zero, and its strength is the smaller of its two kinds'.
Panel a shows three units whose response increases for both kinds and three
whose response decreases for both, the strongest, at most two from one
animal, the animals with the fewest columns first, chosen among the group's
strongest ``STRONG_PER_GROUP`` units, the gallery's (a wider cut only when
they cannot fill the columns; ``example_cells.strong_examples``), then the top "non-local only" unit (at
least ``MIN_RATE_HZ`` too; model ``joint``). The earlier patterns' candidates
stay in the gallery.

The gallery (``figure07_draft_example_gallery.pdf``, a page per pattern, and
the pages as PNG) draws the candidates exactly as panel a, labeled by animal,
date, unit id, spikes and events.

Usage
-----
    python scripts/figures/generate_figure07.py \\
        --run-dir <data root>/replay_content/models_mpfc_series/draft1__response-real
"""

from __future__ import annotations

import argparse
import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.figure import Figure

import continuum_swr_replay.visualization.figure_utilities as figure_utilities
from continuum_swr_replay.analysis.replay_models.mpfc import (
    comparison as msc,
)
from continuum_swr_replay.analysis.replay_models.mpfc import (
    design as mpfc_design,
)
from continuum_swr_replay.analysis.replay_models.mpfc import (
    event_rasters as er,
)
from continuum_swr_replay.analysis.replay_models.mpfc import (
    example_cells as ex,
)
from continuum_swr_replay.analysis.replay_models.mpfc import (
    family as msf,
)
from continuum_swr_replay.analysis.replay_models.mpfc import (
    run_reader as mrr,
)
from continuum_swr_replay.analysis.replay_models.mpfc import (
    summaries as mss,
)
from continuum_swr_replay.runs import series_pieces as sp
from continuum_swr_replay.visualization.figure_utilities import (
    figure_record,
    save_figure,
    write_figure_record,
)
from continuum_swr_replay.visualization.mpfc_series_panels import (
    DIFFERENCE,
    EXAMPLE_ROWS,
    JOINT,
    KERNELS,
    KIND_COLORS,
    KINDS_MODEL,
    LFP_ONLY_MODEL,
    RIPPLE_ONLY,
    Example,
    HeldoutAxis,
    draw_dependence,
    draw_example,
    draw_heldout,
    draw_images,
    draw_population_panel,
    draw_shares,
    draw_similarity,
    label_below,
)
from continuum_swr_replay.visualization.panel_layout import (
    fit_full_width,
    place_letters,
)
from continuum_swr_replay.visualization.publication_style import (
    FULL_WIDTH_IN,
    check_full_width,
    check_placement,
    set_publication_style,
)
from continuum_swr_replay.visualization.series_figure_standards import (
    draw_kind_legend,
)

#: The models (``KINDS_MODEL``, ``JOINT``, ``LFP_ONLY_MODEL``), each kind's
#: kernel term (``KERNELS``) and the kinds' difference (``DIFFERENCE``) are
#: the panels module's (``mpfc_series_panels``), which draws them. Each kind's
#: event set:
EVENT_SETS = {"No SWR": "E_noswr", "SWR": "E_swr"}
#: The three kinds of the ripple-only examples (model ``joint``): each one's
#: event set and kernel.
RIPPLE_SETS = {**EVENT_SETS, RIPPLE_ONLY: "E_lfp_only"}
RIPPLE_KERNELS = {**KERNELS, RIPPLE_ONLY: mss.LFP_ONLY_KERNEL}

#: The figure (in ``--output-dir``), the gallery and the examples table (in
#: ``--gallery-dir``, when one is given).
FIGURE, GALLERY, EXAMPLES = (
    "figure07",
    "figure07_draft_example_gallery",
    "figure07_draft_examples",
)
#: Lag cells of the checks (10 ms) joined into one bin of panel a's
#: histogram: 20 ms bins (at 10 ms the low-rate cells' bins hold 0 to 3
#: spikes and swing widely).
HISTOGRAM_CELLS = 2
#: Candidates per pattern in the gallery, and per group of the figure's
#: strongest examples (pages of :data:`PER_PATTERN`).
PER_PATTERN, STRONG_PER_GROUP = 5, 10
#: The held-out panels' comparisons when the held-out summary exists:
#: ``comparison.HELDOUT_KIND_ENTRIES`` (panel f) and
#: ``HELDOUT_DEPENDENCE_ENTRIES`` (panel h), declared there because the
#: mpfc summary reads the same entries.
HELDOUT_KIND_ENTRIES = msc.HELDOUT_KIND_ENTRIES
HELDOUT_DEPENDENCE_ENTRIES = msc.HELDOUT_DEPENDENCE_ENTRIES


#: Panel f's axis and panel h's, chosen from the draft run (``draft2cv``'s
#: ``gain_summary`` and ``animal_gains``) so that every animal's dot and every
#: interval is inside it and the gains of order 0.001 are resolved. f: the
#: lowest is j16's dot of ``Q-lfp-only`` (-0.079), the highest an interval's
#: end (0.028). h: from -0.0046 (content's interval) to 0.0140 (j16's dot of
#: content). (Chosen at the day unit, -0.087 to 0.045 and -0.0077 to 0.0155;
#: the animal unit's values lie inside.)
HELDOUT_F_AXIS = HeldoutAxis(
    limits=(-0.2, 0.1),
    ticks=(-0.01, 0, 0.01),
    minor=(-0.1, -0.001, 0.001, 0.1),
    group_end=2,
)
HELDOUT_H_AXIS = HeldoutAxis(
    limits=(-0.03, 0.03), ticks=(-0.01, 0, 0.01), minor=(-0.001, 0.001)
)


# --- Reading -----------------------------------------------------------------------


#: The run's summary tables the figure reads (``run_reader.read_run``), by
#: name: a table read for another model than ``Q-kinds`` is named for it
#: (``joint_cells``, ...).
SUMMARY_TABLES = {
    "cells": mrr.Table(mrr.CELLS, [KINDS_MODEL]),
    "joint_cells": mrr.Table(mrr.CELLS, [JOINT]),
    "joint_kernel_curves": mrr.Table(
        mrr.KERNEL_CURVES, [JOINT], list(RIPPLE_KERNELS.values())
    ),
    "joint_peak_times": mrr.Table(
        mrr.PEAK_TIMES, [JOINT], list(RIPPLE_KERNELS.values())
    ),
    "kernel_curves": mrr.Table(mrr.KERNEL_CURVES, [KINDS_MODEL]),
    "kernel_difference_curves": mrr.Table(mrr.KERNEL_DIFFERENCE_CURVES, [KINDS_MODEL]),
    "peak_times": mrr.Table(mrr.PEAK_TIMES, [KINDS_MODEL]),
    "kernel_curves__over_animals": mrr.Table(
        mrr.KERNEL_CURVES_OVER_ANIMALS, [KINDS_MODEL]
    ),
    "kernel_curves__spread_over_days": mrr.Table(
        mrr.KERNEL_CURVES_SPREAD, [KINDS_MODEL]
    ),
    "responding_share__over_animals": mrr.Table(
        mrr.SHARES_OVER_ANIMALS, [KINDS_MODEL, JOINT, LFP_ONLY_MODEL]
    ),
    "responding_share__spread_over_days": mrr.Table(
        mrr.SHARES_SPREAD, [KINDS_MODEL, JOINT, LFP_ONLY_MODEL]
    ),
}


def read_run(run_dir: Path, heldout_dir: Path | None) -> mrr.RunReading:
    """The run's summary tables (:data:`SUMMARY_TABLES`, each checked whole)
    and the held-out summary of ``heldout_dir``, through the run reader: the
    summary is optional (panels f and h are placeholders without it); a
    held-out stage that is read must have been made on the run's fits (the
    reader's same-fits check, as the summary builder's reading)."""
    return mrr.read_run(run_dir, heldout_dir, SUMMARY_TABLES, heldout="optional")


def checks_dir(run_dir: Path, animal: str, date: str, model: str = KINDS_MODEL) -> Path:
    """A day's checks piece of ``model``, named as the runner names it
    (``assess_mpfc_series.py``)."""
    piece = sp.Piece("checks", animal, model=model, fit_by=date)
    return Path(run_dir) / "checks" / piece.name


# --- The example cells ---------------------------------------------------------------


@dataclass
class Inputs:
    """What the figure draws: the summaries, the examples, the counts; the
    candidates' table and the figure's units (the examples table, written
    beside the gallery)."""

    summaries: dict[str, pd.DataFrame]
    calls: pd.DataFrame
    similarity_days: pd.DataFrame
    figure_examples: list[Example]
    gallery: list[Example]
    events_by_kind: dict[str, int]
    heldout: dict[str, pd.DataFrame] | None = None
    record: dict = field(default_factory=dict)
    files: tuple[Path, ...] = ()
    candidates: pd.DataFrame = field(default_factory=pd.DataFrame)
    figure_units: pd.DataFrame = field(default_factory=pd.DataFrame)


def _load_day(run_dir: Path, animal: str, date: str) -> mpfc_design.PreparedDay:
    """A day's cohort file (the runner's ``cohort_path`` and ``cohort_file``,
    which refuses a file of another format), made ready as its models were
    (the support rule on the epochs' baselines, ``design.prepare_day``)."""
    stored = msf.cohort_file(msf.cohort_path(run_dir, animal, date))
    return mpfc_design.prepare_day(stored["day"])


def _reaching_by_epoch(day: mpfc_design.PreparedDay) -> dict[str, pd.Series]:
    """Each kind's events that reach a row of the day, per epoch
    (``event_rasters.events_reaching_by_epoch``)."""
    return {
        kind: er.events_reaching_by_epoch(day.rows, day.events[s], day.slices)
        for kind, s in RIPPLE_SETS.items()
    }


def _event_counts(
    by_epoch: Mapping[str, pd.Series], cells: pd.DataFrame
) -> pd.DataFrame:
    """Each cell's events of each kind that reach a row of its fit: the
    events reaching a row per epoch (:func:`_reaching_by_epoch`), summed over
    the epochs the cell is not silent in."""
    out = []
    for _, cell in cells.iterrows():
        silent = set(er.silent_epochs(cell["silent_epochs"]))
        counts = {
            kind: int(sum(n for epoch, n in series.items() if epoch not in silent))
            for kind, series in by_epoch.items()
        }
        out.append(
            {
                "cell_id": int(cell["cell_id"]),
                "n_events_swr": counts["SWR"],
                "n_events_noswr": counts["No SWR"],
                "n_events_lfp_only": counts[RIPPLE_ONLY],
            }
        )
    return pd.DataFrame(out)


#: A unit's key in the summary tables.
KEY = ["animal", "session_date", "cell_id"]


def _by_term(table: pd.DataFrame, value: str, **pivot: object) -> pd.DataFrame:
    """``table``'s ``value`` with a column per term, a row per unit
    (``pivot_table`` with ``pivot``)."""
    return table.pivot_table(index=KEY, columns="term", values=value, **pivot)


def _with_terms(
    table: pd.DataFrame, wide: pd.DataFrame, names: Mapping[str, str]
) -> pd.DataFrame:
    """``table`` with the terms ``names`` of ``wide`` (:func:`_by_term`), each
    renamed (term -> column), joined on the unit (a unit without one: NaN)."""
    columns = wide[list(names)].rename(columns=names).reset_index()
    return table.merge(columns, on=KEY, how="left")


def _fit_kept(table: pd.DataFrame) -> pd.DataFrame:
    """``table`` with ``fit_kept`` (its ``why_no_value`` empty) in place of
    ``why_no_value``."""
    return table.assign(fit_kept=table["why_no_value"] == "").drop(
        columns="why_no_value"
    )


def example_table(
    summaries: Mapping[str, pd.DataFrame],
    calls: pd.DataFrame,
    event_counts: pd.DataFrame,
) -> pd.DataFrame:
    """One row per cell of the days with checks, in ``example_cells``' columns."""
    peaks = _by_term(summaries["peak_times"], "peak_value", dropna=False)
    wide = _by_term(calls, "call", aggfunc="first")
    table = summaries["cells"][[*KEY, "n_spikes", "why_no_value"]].merge(
        event_counts, on=KEY, how="inner", validate="one_to_one"
    )
    table = _with_terms(
        table, peaks, {KERNELS["SWR"]: "peak_swr", KERNELS["No SWR"]: "peak_noswr"}
    )
    table = _with_terms(
        table,
        wide,
        {
            KERNELS["SWR"]: "call_swr",
            KERNELS["No SWR"]: "call_noswr",
            DIFFERENCE: "call_difference",
        },
    )
    return _fit_kept(table)


def make_example(
    day: mpfc_design.PreparedDay,
    row: pd.Series,
    summaries: Mapping[str, pd.DataFrame],
    residuals: pd.DataFrame,
    ripple: bool = False,
) -> Example:
    """One cell's rasters, rates and kernels (:class:`Example`): of the two
    kinds and ``Q-kinds``, or with ``ripple`` of the three kinds and
    ``joint`` (its cells, kernels and checks), one model for every row."""
    cell = int(row["cell_id"])
    sets = RIPPLE_SETS if ripple else EVENT_SETS
    kernels = RIPPLE_KERNELS if ripple else KERNELS
    cells = summaries["joint_cells" if ripple else "cells"]
    info = cells[
        (cells["animal"] == row["animal"])
        & (cells["session_date"] == row["session_date"])
        & (cells["cell_id"] == cell)
    ].iloc[0]
    silent = er.silent_epochs(info["silent_epochs"])
    if silent:
        keep = er.rows_in_cell_fit(day.rows, silent)
        rows, counts = day.rows.loc[keep], np.asarray(day.counts)[keep, cell]
    else:  # every row of the day: no copy
        rows, counts = day.rows, np.asarray(day.counts)[:, cell]
    slices = er.cell_fit_slices(day.slices, silent)
    curves = summaries["joint_kernel_curves" if ripple else "kernel_curves"]
    mine = curves[
        (curves["animal"] == row["animal"])
        & (curves["session_date"] == row["session_date"])
        & (curves["cell_id"] == cell)
    ]
    cell_residuals = residuals[residuals["cell_id"] == cell]
    return Example(
        animal=row["animal"],
        session_date=row["session_date"],
        cell_id=cell,
        pattern=row["pattern"],
        n_spikes=int(info["n_spikes"]),
        rasters={
            kind: er.event_raster(rows, counts, day.events[s], slices=slices)
            for kind, s in sets.items()
        },
        observed={
            kind: er.joined_lag_rates(er.lag_rates(cell_residuals, s), HISTOGRAM_CELLS)
            for kind, s in sets.items()
        },
        rates={
            kind: er.fitted_lag_rate(
                er.lag_rates(cell_residuals, s), mine[mine["term"] == kernels[kind]]
            )
            for kind, s in sets.items()
        },
        curves={kind: mine[mine["term"] == t] for kind, t in kernels.items()},
    )


def ripple_table(
    summaries: Mapping[str, pd.DataFrame],
    calls: pd.DataFrame,
    event_counts: pd.DataFrame,
) -> pd.DataFrame:
    """One row per cell, in ``example_cells.ripple_patterns``' columns, from
    the ``joint`` fits."""
    names = {"No SWR": "noswr", "SWR": "swr", RIPPLE_ONLY: "lfp_only"}
    peaks = _by_term(summaries["joint_peak_times"], "peak_value", dropna=False)
    wide = _by_term(calls, "call", aggfunc="first")
    table = summaries["joint_cells"][[*KEY, "n_spikes", "why_no_value"]].merge(
        event_counts, on=KEY, how="inner", validate="one_to_one"
    )
    for kind, term in RIPPLE_KERNELS.items():
        table = _with_terms(table, peaks, {term: f"peak_{names[kind]}"})
        table = _with_terms(table, wide, {term: f"call_{names[kind]}"})
    called = [c for c in table if c.startswith("call_")]
    table[called] = table[called].fillna("")
    return _fit_kept(table)


def strong_table(
    summaries: Mapping[str, pd.DataFrame],
    event_counts: pd.DataFrame,
    rates: pd.DataFrame,
) -> pd.DataFrame:
    """One row per unit in ``example_cells.strong_eligibility``' columns, from
    the ``Q-kinds`` fits: the mean rate over the rows of its fit (the checks'
    spikes over seconds), its events of each kind, each kernel's strength and
    sign (``example_cells.response_strength`` of the stored kernel curves)."""
    strength = ex.response_strength(summaries["kernel_curves"])
    strengths = _by_term(strength, "strength", dropna=False)
    signs = _by_term(strength, "strength_sign", dropna=False)
    table = (
        summaries["cells"][[*KEY, "why_no_value"]]
        .merge(rates, on=KEY, how="left", validate="one_to_one")
        .merge(event_counts, on=KEY, how="inner", validate="one_to_one")
    )
    for kind, name in (("SWR", "swr"), ("No SWR", "noswr")):
        table = _with_terms(table, strengths, {KERNELS[kind]: f"strength_{name}"})
        table = _with_terms(table, signs, {KERNELS[kind]: f"sign_{name}"})
    return _fit_kept(table)


def read_inputs(run_dir: Path, heldout_dir: Path | None = None) -> Inputs:
    """Read the run and compute what the figure draws (nothing fitted)."""
    reading = read_run(run_dir, heldout_dir)
    # every file read: the run reader's, then each day's cohort file and each
    # checks table read below, once each, in the order read
    files = list(reading.files)

    def noted(path: Path) -> Path:
        if path not in files:
            files.append(path)
        return path

    summaries = {
        name: table.drop(columns=["response", "run_id"], errors="ignore")
        for name, table in reading.tables.items()
    }
    calls = pd.concat(
        [
            mss.responding_cells(summaries["kernel_curves"]),
            mss.responding_cells(summaries["kernel_difference_curves"]),
        ],
        ignore_index=True,
    )
    similarity_days = mss.kind_similarity_by_day(summaries["peak_times"], calls)
    days = summaries["cells"][["animal", "session_date"]].drop_duplicates()
    days = sorted(map(tuple, days.to_numpy()))
    with_checks = [
        d for d in days if (checks_dir(run_dir, *d) / "residuals.parquet").exists()
    ]
    logging.info(f"days with Q-kinds checks: {len(with_checks)} of {len(days)}")
    events_by_kind = dict.fromkeys(RIPPLE_SETS, 0)
    counts, rates = [], []
    for animal, date in days:
        noted(msf.cohort_path(run_dir, animal, date))
        day = _load_day(run_dir, animal, date)
        by_epoch = _reaching_by_epoch(day)
        for kind, reaching in by_epoch.items():
            events_by_kind[kind] += int(reaching.sum())
        if (animal, date) in with_checks:
            cells = summaries["cells"]
            mine = cells[(cells["animal"] == animal) & (cells["session_date"] == date)]
            counts.append(
                _event_counts(by_epoch, mine).assign(animal=animal, session_date=date)
            )
            for model in (KINDS_MODEL, JOINT):
                checked = pd.read_parquet(
                    noted(checks_dir(run_dir, animal, date, model) / "cells.parquet"),
                    columns=["cell_id", "n_spikes", "seconds"],
                )
                rates.append(
                    checked.assign(
                        animal=animal, session_date=date, model=model,
                        rate_hz=checked["n_spikes"] / checked["seconds"],
                    )
                )  # fmt: skip
        del day
    event_counts = pd.concat(counts, ignore_index=True)
    table = example_table(summaries, calls, event_counts)
    chosen = ex.candidates(table, per_pattern=PER_PATTERN)
    joint_calls = mss.responding_cells(summaries["joint_kernel_curves"])
    rate_table = pd.concat(rates, ignore_index=True)

    def _rate(model: str) -> pd.DataFrame:
        return rate_table.loc[rate_table["model"] == model, [*KEY, "rate_hz"]]

    ripples = ripple_table(summaries, joint_calls, event_counts).merge(
        _rate(JOINT), on=KEY, how="left", validate="one_to_one"
    )
    ripple_chosen = ex.ripple_candidates(ripples, per_pattern=PER_PATTERN)
    strong = strong_table(summaries, event_counts, _rate(KINDS_MODEL))
    groups, columns = ex.strong_examples(strong, per_group=STRONG_PER_GROUP)
    groups = groups.assign(pattern="strongest: " + groups["group"])
    columns = columns.assign(pattern="strongest: " + columns["group"])
    both = pd.concat(
        [
            chosen.assign(_ripple=False),
            groups.assign(_ripple=False),
            columns.assign(_ripple=False),
            ripple_chosen.assign(_ripple=True),
        ],
        ignore_index=True,
    ).drop_duplicates(["_ripple", *KEY])
    examples = {}
    for (animal, date), part in both.groupby(["animal", "session_date"], sort=True):
        noted(msf.cohort_path(run_dir, animal, date))
        day = _load_day(run_dir, animal, date)
        for ripple, rows in part.groupby("_ripple"):
            model = JOINT if ripple else KINDS_MODEL
            sets = RIPPLE_SETS if ripple else EVENT_SETS
            residuals = pd.read_parquet(
                noted(checks_dir(run_dir, animal, date, model) / "residuals.parquet"),
                filters=[("axis", "in", [f"lag_{s}" for s in sets.values()])],
            )
            for _, row in rows.iterrows():
                examples[(bool(ripple), animal, date, int(row["cell_id"]))] = (
                    make_example(day, row, summaries, residuals, ripple=bool(ripple))
                )
        del day

    def _pick(rows: pd.DataFrame, ripple: bool) -> list[Example]:
        return [
            replace(
                examples[(ripple, r.animal, r.session_date, int(r.cell_id))],
                pattern=r.pattern,
            )
            for r in rows.itertuples()
        ]

    order = chosen.sort_values(["pattern", "rank"], key=_pattern_order)
    ripple_order = ripple_chosen.sort_values(["pattern", "rank"], key=_pattern_order)
    gallery = _pick(groups, False) + _pick(order, False) + _pick(ripple_order, True)
    ripple_figure = ripple_chosen[
        (ripple_chosen["pattern"] == "non-local only") & (ripple_chosen["rank"] == 1)
    ]
    figure = _pick(columns, False) + _pick(ripple_figure, True)
    record = {
        "read": reading.record(),
        "days": [f"{a}/{d}" for a, d in days],
        "days_with_checks": [f"{a}/{d}" for a, d in with_checks],
        "days_without_checks": [
            f"{a}/{d}" for a, d in days if (a, d) not in with_checks
        ],
        "n_cells_in_example_table": int(len(table)),
        "n_cells_eligible": int(ex.cell_patterns(table)["eligible"].sum()),
        "rule": {
            "min_spikes": ex.MIN_SPIKES,
            "min_events_each_kind": ex.MIN_EVENTS,
            "similar_ratio": ex.SIMILAR_RATIO,
            "patterns": list(ex.PATTERNS),
            "per_pattern": PER_PATTERN,
        },
        "ripple_rule": {
            "model": JOINT,
            "min_spikes": ex.MIN_SPIKES,
            "min_ripple_only_events": ex.MIN_RIPPLE_EVENTS,
            "patterns": list(ex.RIPPLE_PATTERNS),
        },
        "ripple_pattern_counts": ex.ripple_pattern_counts(ripples).to_dict("records"),
        "n_cells_ripple_eligible": int(ex.ripple_patterns(ripples)["eligible"].sum()),
        "strong_rule": {
            "model": KINDS_MODEL,
            "min_rate_hz": ex.MIN_RATE_HZ,
            "min_events_each_kind": ex.MIN_STRONG_EVENTS,
            "strength": "largest |log rate change| over the band's half-width "
            "where the simultaneous band excludes zero; the smaller of the "
            "two kinds'",
            "groups": list(ex.STRONG_GROUPS),
            "columns_per_group": ex.COLUMNS_PER_GROUP,
            "max_columns_per_animal": ex.MAX_COLUMNS_PER_ANIMAL,
        },
        "n_units_strong_eligible_by_animal": (
            ex.strong_eligibility(strong)
            .groupby("animal")["eligible"]
            .sum()
            .astype(int)
            .to_dict()
        ),
        "figure_units": columns[
            [
                "group",
                "rank",
                *KEY,
                "rate_hz",
                "n_events_swr",
                "n_events_noswr",
                "strength_swr",
                "strength_noswr",
                "strength",
            ]
        ].to_dict("records"),
        "seventh_column": ripple_figure[[*KEY, "score"]]
        .merge(_rate(JOINT), on=KEY, how="left")
        .to_dict("records"),
    }
    return Inputs(
        summaries=summaries,
        calls=calls,
        similarity_days=similarity_days,
        figure_examples=figure,
        gallery=gallery,
        events_by_kind=events_by_kind,
        heldout=reading.heldout,
        record=record,
        files=tuple(files),
        candidates=pd.concat([groups, chosen, ripple_chosen], ignore_index=True),
        figure_units=pd.concat([columns, ripple_figure], ignore_index=True),
    )


ALL_PATTERNS = (
    *(f"strongest: {g}" for g in ex.STRONG_GROUPS),
    *ex.PATTERNS,
    *ex.RIPPLE_PATTERNS,
)


def _pattern_order(column: pd.Series) -> pd.Series:
    if column.name == "pattern":
        return column.map({p: k for k, p in enumerate(ALL_PATTERNS)})
    return column


# --- Layout ----------------------------------------------------------------------------

#: The figure's width (in), its parts' heights and gaps (in).
WIDTH = 6.5
LEFT, RIGHT = 0.075, 0.975
TOP_IN, BOTTOM_IN = 0.36, 0.42
TITLE_IN = 0.42
#: The room above panel a's columns: none in the figure (no titles), the
#: gallery's labels there.
FIGURE_TITLE_IN = 0.05
#: The height (in) of each of panel a's rows (``mpfc_series_panels.EXAMPLE_ROWS``,
#: top to bottom: any one can be left out there and the column is laid out
#: without it).
ROW_HEIGHTS = {"raster": 0.76, "rate": 0.39, "kernel": 0.39}
STACK_GAP = 0.05
ROW_B_IN, ROW_C_IN, ROW_D_IN, ROW_E_IN = 0.9, 0.66, 0.62, 0.62
GAP_AB, GAP_BC, GAP_CD, GAP_DE = 0.72, 0.74, 0.61, 0.49
#: The two lower rows' columns (shares of the width): panels e and g; the
#: held-out panels' row labels (and the gap from e and g); the held-out axes
#: of f and h.
LOWER_COLUMNS = (1.9, 2.0, 1.9)
#: The gap between example columns (a share of a column's width).
EXAMPLE_GAP = 0.5


def _stack_height() -> float:
    """Panel a's column height (in): its rows and the gaps between them."""
    return sum(ROW_HEIGHTS[r] for r in EXAMPLE_ROWS) + STACK_GAP * (
        len(EXAMPLE_ROWS) - 1
    )


def _example_axes(fig: Figure, spec, n: int) -> list[dict[str, Axes]]:
    """``n`` example columns, each an axes per row of :data:`EXAMPLE_ROWS`."""
    columns = spec.subgridspec(1, n, wspace=EXAMPLE_GAP)
    ratios = []
    for k, row in enumerate(EXAMPLE_ROWS):
        ratios += [ROW_HEIGHTS[row]] + (
            [STACK_GAP] if k < len(EXAMPLE_ROWS) - 1 else []
        )
    out = []
    for k in range(n):
        stack = columns[k].subgridspec(len(ratios), 1, hspace=0, height_ratios=ratios)
        axes: dict[str, Axes] = {}
        for j, row in enumerate(EXAMPLE_ROWS):
            first = next(iter(axes.values()), None)
            axes[row] = fig.add_subplot(stack[2 * j], sharex=first)
        out.append(axes)
    return out


def _example_title(example: Example) -> str:
    return f"{example.animal} {example.session_date}\nunit {example.cell_id}"


def draw_legend(fig: Figure, events: Mapping[str, int]) -> None:
    """The kinds in one strip above the panels with each kind's number of
    events (``events``: over the days, the events reaching a kept row), the
    kinds present, by the figures' one legend
    (``series_figure_standards.draw_kind_legend``). Call it last, after the
    letters."""
    draw_kind_legend(fig, events, {k: c for k, c in KIND_COLORS.items() if k in events})


def generate_figure(inputs: Inputs) -> tuple[Figure, dict[str, list[Axes]]]:
    """The draft figure, its letters placed and its placement checked."""
    n = len(inputs.figure_examples)
    row_a = FIGURE_TITLE_IN + _stack_height()
    height = (
        TOP_IN + row_a + GAP_AB + ROW_B_IN + GAP_BC + ROW_C_IN + GAP_CD + ROW_D_IN
        + GAP_DE + ROW_E_IN + BOTTOM_IN
    )  # fmt: skip
    fig = plt.figure(figsize=(FULL_WIDTH_IN, height), layout="none")
    grid = fig.add_gridspec(
        10, 1, left=LEFT, right=RIGHT, top=1 - TOP_IN / height,
        bottom=BOTTOM_IN / height, hspace=0,
        height_ratios=[
            FIGURE_TITLE_IN, row_a - FIGURE_TITLE_IN, GAP_AB, ROW_B_IN, GAP_BC,
            ROW_C_IN, GAP_CD, ROW_D_IN, GAP_DE, ROW_E_IN,
        ],
    )  # fmt: skip
    a = _example_axes(fig, grid[1], n)
    for k, (axes, example) in enumerate(zip(a, inputs.figure_examples, strict=True)):
        draw_example(axes, example, None, k == 0)
    if n % 2:
        middle, x = a[n // 2][EXAMPLE_ROWS[-1]], 0.5
    else:
        middle, x = a[n // 2 - 1][EXAMPLE_ROWS[-1]], 1 + EXAMPLE_GAP / 2
    middle.set_xlabel("Time from event start (ms)")
    label_below(middle, x)
    row_b = grid[3].subgridspec(
        1, 11, wspace=0,
        width_ratios=[0.8, 0.22, 0.8, 0.05, 0.06, 0.85, 1.3, 0.55, 0.42, 0.5, 0.42],
    )  # fmt: skip
    b = [
        fig.add_subplot(row_b[0]),
        fig.add_subplot(row_b[2]),
        fig.add_subplot(row_b[4]),
    ]
    c = [fig.add_subplot(row_b[k]) for k in (6, 8, 10)]
    draw_images(b, inputs)
    draw_similarity(c, inputs)
    row_c = grid[5].subgridspec(
        1, 5, wspace=0, width_ratios=[1.0, 0.75, 1.0, 1.0, 1.25],
    )  # fmt: skip
    d = [fig.add_subplot(row_c[k]) for k in (0, 2, 4)]
    # rows e, f and g, h in three columns: e and g, the held-out panels' row
    # labels, the held-out axes (f's and h's one above the other)
    row_d, row_e = (
        grid[k].subgridspec(1, 3, wspace=0, width_ratios=LOWER_COLUMNS) for k in (7, 9)
    )
    e, f = fig.add_subplot(row_d[0]), fig.add_subplot(row_d[2])
    g, h = fig.add_subplot(row_e[0]), fig.add_subplot(row_e[2])
    draw_population_panel(d, inputs)
    draw_shares(e, inputs)
    draw_heldout(f, inputs, HELDOUT_KIND_ENTRIES, HELDOUT_F_AXIS)
    draw_dependence(g, inputs)
    draw_heldout(h, inputs, HELDOUT_DEPENDENCE_ENTRIES, HELDOUT_H_AXIS)
    panels = {
        "a": [ax for column in a for ax in column.values()],
        "b": b,
        "c": c,
        "d": d,
        "e": [e],
        "f": [f],
        "g": [g],
        "h": [h],
    }
    # the figures' standards: the saved width fitted to the journal's full
    # width, then the letters, then the kinds' legend above everything drawn
    fit_full_width(fig)
    place_letters(fig, panels, ["a", "bc", "d", "ef", "gh"], ["abdeg", "fh"])
    draw_legend(fig, inputs.events_by_kind)
    check_placement(fig, panels)
    return fig, panels


def gallery_pages(examples: Sequence[Example]) -> list[Figure]:
    """The gallery: a page per pattern, its candidates drawn as panel a."""
    pages = []
    pieces = []
    for pattern in ALL_PATTERNS:
        mine = [e for e in examples if e.pattern == pattern]
        for start in range(0, len(mine), PER_PATTERN):
            pieces.append((pattern, start, mine[start : start + PER_PATTERN]))
    for pattern, start, mine in pieces:
        row_a = TITLE_IN + _stack_height()
        height = TOP_IN + 0.3 + row_a + BOTTOM_IN + 0.2
        fig = plt.figure(figsize=(WIDTH, height), layout="none")
        grid = fig.add_gridspec(
            2, 1, left=LEFT, right=RIGHT, top=1 - (TOP_IN + 0.3) / height,
            bottom=(BOTTOM_IN + 0.2) / height, hspace=0,
            height_ratios=[TITLE_IN, row_a - TITLE_IN],
        )  # fmt: skip
        columns = _example_axes(fig, grid[1], PER_PATTERN)
        for k, axes in enumerate(columns):
            if k >= len(mine):
                for ax in axes.values():
                    ax.set_visible(False)
                continue
            draw_example(
                axes,
                mine[k],
                f"{_example_title(mine[k])}\nrank {start + k + 1}",
                k == 0,
            )
            axes[EXAMPLE_ROWS[-1]].set_xlabel("Time from event start (ms)")
        # the legend above the examples' titles, then the page's title above it
        kinds = list(mine[0].rasters)
        draw_legend(
            fig,
            {kind: sum(len(e.rasters[kind].events) for e in mine) for kind in kinds},
        )
        fig.suptitle(
            f"Candidates: {pattern} (draft; rank by the rule of example_cells)",
            y=1 - 0.05 / height,
            va="top",
            fontsize=8,
        )
        pages.append(fig)
    return pages


def save_gallery(inputs: Inputs, gallery_dir: Path) -> None:
    """The gallery of candidate example units (a PDF and a PNG per page) and
    the table of the chosen units, each marked whether the figure draws it,
    in ``gallery_dir``."""
    gallery_dir.mkdir(parents=True, exist_ok=True)
    pages = gallery_pages(inputs.gallery)
    with PdfPages(gallery_dir / f"{GALLERY}.pdf") as pdf:
        for k, page in enumerate(pages, start=1):
            pdf.savefig(page)
            page.savefig(gallery_dir / f"{GALLERY}_page{k}.png", dpi=200)
            plt.close(page)
    chosen = inputs.candidates.assign(
        in_figure=lambda t: list(
            zip(t["animal"], t["session_date"], t["cell_id"], strict=True)
        )
    )
    figure_keys = set(
        zip(
            inputs.figure_units["animal"],
            inputs.figure_units["session_date"],
            inputs.figure_units["cell_id"],
            strict=True,
        )
    )
    chosen["in_figure"] = chosen["in_figure"].map(lambda k: k in figure_keys)
    chosen.to_csv(gallery_dir / f"{EXAMPLES}.csv", index=False)


def save(
    inputs: Inputs,
    output_dir: Path,
    run_dir: Path,
    gallery_dir: Path | None = None,
) -> None:
    """The figure (``save_figure``, as Figure 5's) and its provenance in
    ``output_dir``; with ``gallery_dir``, the gallery and the examples table
    in it (:func:`save_gallery`)."""
    output_dir.mkdir(parents=True, exist_ok=True)
    fig, _ = generate_figure(inputs)
    # the journal's limits and the full width, from one measurement
    check_full_width(fig)
    # the commit is read before the figure's own files are overwritten
    record = figure_record(
        FIGURE,
        __file__,
        inputs.files,
        details=inputs.record
        | {
            "mpfc_series_run": run_dir.name,
            "heldout": "drawn" if inputs.heldout is not None else "placeholder",
            # the panels the held-out summary feeds, each with its comparisons
            "heldout_panels": {
                letter: [
                    {"label": label, "model": model, "against": against}
                    for label, model, against in entries
                ]
                for letter, entries in (
                    ("f", HELDOUT_KIND_ENTRIES),
                    ("h", HELDOUT_DEPENDENCE_ENTRIES),
                )
            },
            "events_by_kind": inputs.events_by_kind,
        },
    )
    logging.info(f"Saving to {output_dir}...")
    save_figure(fig, FIGURE, base_dir=output_dir)
    plt.close(fig)
    if gallery_dir is not None:
        save_gallery(inputs, gallery_dir)
    write_figure_record(record, output_dir)


def main(argv: Sequence[str] | None = None) -> None:
    figure_utilities.set_figure_defaults(context="paper")
    set_publication_style()
    parser = argparse.ArgumentParser(
        description=__doc__.split("\n\n")[0],
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    run_dir, heldout_dir = mrr.pinned_folders()
    parser.add_argument("--run-dir", type=Path, default=run_dir)
    parser.add_argument(
        "--heldout-dir", type=Path, default=heldout_dir,
        help="The settings folder of the cross-validation run "
        "(<run>/heldout/<settings>) whose held-out summary panels f and h read "
        "(placeholders while it has none).",
    )  # fmt: skip
    parser.add_argument(
        "--output-dir", type=Path, default=Path("paper/figures/figure07")
    )
    parser.add_argument(
        "--gallery-dir",
        type=Path,
        default=None,
        help="Also write the gallery of candidate example units and the table of "
        "the chosen units into this folder (default: neither is written).",
    )
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO)
    inputs = read_inputs(args.run_dir, args.heldout_dir)
    save(inputs, args.output_dir, args.run_dir, args.gallery_dir)


if __name__ == "__main__":
    main()
