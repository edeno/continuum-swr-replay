#!/usr/bin/env python
"""Generate Figure 6: what mPFC units do around SWR and No SWR events, from
the stored tables of a run of the mPFC model series (``docs/mpfc_series.md``).
A draft: the run is a draft run and none of its values is reported.

The figure goes to ``paper/figures/figure06/`` (``figure06.png``, ``.pdf``
and ``figure06.provenance.json``); a gallery of candidate example units and
the table of the chosen units go to ``--gallery-dir`` (a research folder,
not committed). This script replaced the older Figure 6 (the ``analysis/pfc``
analysis) on 2026-12-03 (the lead).

Nothing is fitted here. The script reads the run's summaries, its checks
(goodness of fit) and its cohort files (each day's rows, 2 ms spike counts and
events), and calls the analysis functions of ``analysis/replay_models/mpfc``
(``event_rasters``, ``example_cells``, ``mpfc_series_statistics``) on them;
the drawing is ``visualization/mpfc_series_panels``. The two kinds in their
colors (``palettes.COLORS``: "SWR", "No SWR"), named once above the panels
with each kind's events: over all the run's days, the events of the set that
reach a kept row of the day (the rows ``mpfc_series.prepare_day`` keeps;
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
        The rows are :data:`EXAMPLE_ROWS`; any one can be left out.
    b — every unit's kernel as a rate change, SWR and No SWR images on one
        diverging scale centered at 1 (its ends hold the values beyond), the
        units in ONE order for both images: by the sign, then the lag of the
        unit's SWR peak (``example_cells.image_order``). The order is taken
        from the SWR image, so its diagonal is made by the ordering; the No
        SWR image in the same order is the comparison.
    c — how alike the kinds are per unit: each unit's peak log rate change
        for SWR events against No SWR events (``peak_times``, ``Q-kinds``; a
        point per unit; the peaks' rank correlation written on it: its mean
        over the animals and its range over the animals' values), and per
        animal the share of the units responding to
        both whose peaks have one sign and the rank correlation of the two
        peaks (``mpfc_series_statistics.kind_similarity_by_day``, a dot per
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
        grid, :data:`PEAK_EDGES`), computed per day, an animal's the mean of
        its days' shares, then averaged over the animals
        (``mpfc_series_statistics.peak_time_histogram``); above it a dot per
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
        cross-validation run's summary (``--heldout-run``,
        ``heldout/<settings>/summary/``) exists; then each comparison of
        :data:`HELDOUT_KIND_ENTRIES`' gain in nats per held-out spike, a row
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
        weights drawn are :data:`DEPENDENCE_PAIRS` (event length is in the
        model, not drawn: the lead, 2026-12-03).
    h — the held-out gains of what the response depends on
        (:data:`HELDOUT_DEPENDENCE_ENTRIES`: the content on the current arm
        and reward on this visit, each against ``Q-kinds``), drawn as f on its
        own x axis (:data:`HELDOUT_H_AXIS`).

The example units (rule in ``example_cells``, the lead's decision of
2026-12-03 16:40; the chosen units with their rate, events and strength are
in the provenance and in ``figure06_draft_examples.csv``): eligible when the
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

The gallery (``figure06_draft_example_gallery.pdf``, a page per pattern, and
the pages as PNG) draws the candidates exactly as panel a, labeled by animal,
date, unit id, spikes and events.

Usage
-----
    python scripts/figures/generate_figure06.py \\
        --run-dir <data root>/replay_content/models_mpfc_series/draft1__response-real
"""

from __future__ import annotations

import argparse
import logging
import sys
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.figure import Figure

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import continuum_swr_replay.visualization.figure_utilities as figure_utilities  # noqa: E402
from continuum_swr_replay import paths  # noqa: E402
from continuum_swr_replay.analysis.replay_models.mpfc import (  # noqa: E402
    event_rasters as er,
)
from continuum_swr_replay.analysis.replay_models.mpfc import (  # noqa: E402
    example_cells as ex,
)
from continuum_swr_replay.analysis.replay_models.mpfc import (  # noqa: E402
    mpfc_series as ms,
)
from continuum_swr_replay.analysis.replay_models.mpfc import (  # noqa: E402
    mpfc_series_statistics as mss,
)
from continuum_swr_replay.runs.io import write_json  # noqa: E402
from continuum_swr_replay.runs.provenance import produced_by  # noqa: E402
from continuum_swr_replay.visualization.figure_utilities import (  # noqa: E402
    save_figure,
)
from continuum_swr_replay.visualization.heldout_gain_panels import (  # noqa: E402
    MEAN_OFFSET,
    NEUTRAL_DOTS,
    draw_animal_gain,
    draw_zero_line,
)
from continuum_swr_replay.visualization.mpfc_series_panels import (  # noqa: E402
    KIND_COLORS,
    RIPPLE_ONLY,
    draw_animal_shares,
    draw_kernel_image,
    draw_kernels,
    draw_lag_rates,
    draw_peak_scatter,
    draw_peak_times,
    draw_population,
    draw_raster,
    image_norm,
    lag_axis,
)
from continuum_swr_replay.visualization.palettes import REFERENCE_COLOR  # noqa: E402
from continuum_swr_replay.visualization.panel_layout import place_letters  # noqa: E402
from continuum_swr_replay.visualization.publication_style import (  # noqa: E402
    SMALL_SIZE,
    check_journal_limits,
    check_placement,
    set_publication_style,
)
from continuum_swr_replay.visualization.rate_series_panels import (  # noqa: E402
    KINDS,
    check_complete,
    check_drawn_summary,
    set_title,
)

figure_utilities.set_figure_defaults(context="paper")
set_publication_style()

#: The model of the kinds (panels a to e) and of the weighted terms (g).
KINDS_MODEL, JOINT, LFP_ONLY_MODEL = "Q-kinds", "joint", "Q-lfp-only"
#: Each kind's kernel term and event set.
KERNELS = {"No SWR": "k(E_noswr)", "SWR": "k(E_swr)"}
EVENT_SETS = {"No SWR": "E_noswr", "SWR": "E_swr"}
DIFFERENCE = "k(E_swr) - k(E_noswr)"
#: The three kinds of the ripple-only examples (model ``joint``): each one's
#: event set and kernel.
RIPPLE_SETS = {**EVENT_SETS, RIPPLE_ONLY: "E_lfp_only"}
RIPPLE_KERNELS = {**KERNELS, RIPPLE_ONLY: "k(E_lfp_only)"}
#: The curves of panel d's spread: (model, term) -> kind.
SPREAD_KINDS = {
    (KINDS_MODEL, KERNELS["No SWR"]): "No SWR",
    (KINDS_MODEL, KERNELS["SWR"]): "SWR",
    (LFP_ONLY_MODEL, RIPPLE_KERNELS[RIPPLE_ONLY]): RIPPLE_ONLY,
}

#: The summary tables read whole, and those read for some models only.
SUMMARY_TABLES = (
    "cells",
    "kernel_curves",
    "kernel_difference_curves",
    "peak_times",
    "kernel_curves__over_animals",
    "kernel_curves__spread_over_days",
    "responding_share__over_animals",
    "responding_share__spread_over_days",
)
#: The figure (in ``--output-dir``), the gallery and the examples table (in
#: ``--gallery-dir``).
FIGURE, GALLERY, EXAMPLES = (
    "figure06",
    "figure06_draft_example_gallery",
    "figure06_draft_examples",
)
#: Lag cells of the checks (10 ms) joined into one bin of panel a's
#: histogram: 20 ms bins (at 10 ms the low-rate cells' bins hold 0 to 3
#: spikes and swing widely).
HISTOGRAM_CELLS = 2
#: Candidates per pattern in the gallery, and per group of the figure's
#: strongest examples (pages of :data:`PER_PATTERN`).
PER_PATTERN, STRONG_PER_GROUP = 5, 10
#: The bootstrap of the similarity summary over the animals.
N_DRAWS, SEED = 2_000, 0

#: Panel e's groups: label, model, term, color.
SHARE_GROUPS = (
    ("No\nSWR", KINDS_MODEL, KERNELS["No SWR"], KINDS["No SWR"]),
    ("SWR", KINDS_MODEL, KERNELS["SWR"], KINDS["SWR"]),
    ("SWR \u2260\nNo SWR", KINDS_MODEL, DIFFERENCE, NEUTRAL_DOTS),
    (
        "SWR\nwithout a\nnon-local\nevent",
        LFP_ONLY_MODEL,
        "k(E_lfp_only)",
        REFERENCE_COLOR,
    ),
)
#: Panel g's pairs: label and the weighted kernels' suffix (``k(E_swr:<suffix>)``
#: and ``k(E_noswr:<suffix>)`` of ``joint``). A weight the model gains (the
#: arm of the previous well, the arms of the other patches) is one more line.
DEPENDENCE_PAIRS = (
    ("Content on\nthe current\narm", "cur"),
    ("Reward\non this\nvisit", "rew"),
)
#: The held-out panels' comparisons when the held-out summary exists, each
#: panel's rows top to bottom: label, model, against. Panel f: first non-local
#: events against the SWRs the LFP detects alone (``Q-lfp``, every SWR, with
#: or without a non-local event), then the two kinds and the SWRs without a
#: non-local event. Panel h: what the response depends on (panel g's).
HELDOUT_KIND_ENTRIES = (
    ("Non-local events vs. no events", "Q-event", "B6"),
    ("Non-local events vs. all SWRs", "Q-event", "Q-lfp"),
    ("All SWRs + No SWR vs. all SWRs", "Q-control", "Q-lfp"),
    ("Separate SWR, No SWR vs. one", "Q-kinds", "Q-event"),
    ("+ SWRs without a non-local event", "Q-lfp-only", "Q-kinds"),
)
HELDOUT_DEPENDENCE_ENTRIES = (
    ("+ content on the current arm", "Q-content", "Q-kinds"),
    ("+ reward on this visit", "Q-reward", "Q-kinds"),
)


@dataclass(frozen=True)
class HeldoutAxis:
    """A held-out panel's symmetric log x axis (nats per held-out spike):
    linear within ``linear`` of zero, its limits, labeled ticks and unlabeled
    ``minor`` ticks (labels there would run into their neighbors on a narrow
    axis); its rows at 0, 1, ... down the y axis, with
    :data:`HELDOUT_GROUP_GAP` more room after row ``group_end`` (none when
    ``None``)."""

    limits: tuple[float, float]
    ticks: tuple[float, ...]
    minor: tuple[float, ...]
    linear: float = 0.001
    group_end: int | None = None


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
HELDOUT_GROUP_GAP = 0.5


# --- Reading -----------------------------------------------------------------------


def _read(
    run_dir: Path, name: str, models: Sequence[str] | None = None
) -> pd.DataFrame:
    """A summary table of the run, its rows of ``models`` only, checked whole."""
    path = Path(run_dir) / "summaries" / f"{name}.parquet"
    filters = [("model", "in", list(models))] if models else None
    table = pd.read_parquet(path, filters=filters)
    check_complete(table, name)
    return table.drop(columns=["response", "run_id"], errors="ignore")


def _read_terms(
    run_dir: Path, name: str, model: str, terms: Iterable[str]
) -> pd.DataFrame:
    """A summary table's rows of one model and some terms, checked whole."""
    path = Path(run_dir) / "summaries" / f"{name}.parquet"
    filters = [("model", "==", model), ("term", "in", list(terms))]
    table = pd.read_parquet(path, filters=filters)
    check_complete(table, name)
    return table.drop(columns=["response", "run_id"], errors="ignore")


def read_summaries(run_dir: Path) -> dict[str, pd.DataFrame]:
    """The run's summary tables the figure reads (:data:`SUMMARY_TABLES`)."""
    models = [KINDS_MODEL, JOINT, LFP_ONLY_MODEL]
    return {
        "cells": _read(run_dir, "cells", [KINDS_MODEL]),
        "joint_cells": _read(run_dir, "cells", [JOINT]),
        "joint_kernel_curves": _read_terms(
            run_dir, "kernel_curves", JOINT, RIPPLE_KERNELS.values()
        ),
        "joint_peak_times": _read_terms(
            run_dir, "peak_times", JOINT, RIPPLE_KERNELS.values()
        ),
        "kernel_curves": _read(run_dir, "kernel_curves", [KINDS_MODEL]),
        "kernel_difference_curves": _read(
            run_dir, "kernel_difference_curves", [KINDS_MODEL]
        ),
        "peak_times": _read(run_dir, "peak_times", [KINDS_MODEL]),
        "kernel_curves__over_animals": _read(
            run_dir, "kernel_curves__over_animals", [KINDS_MODEL, LFP_ONLY_MODEL]
        ),
        "kernel_curves__spread_over_days": _read(
            run_dir, "kernel_curves__spread_over_days", [KINDS_MODEL, LFP_ONLY_MODEL]
        ),
        "responding_share__over_animals": _read(
            run_dir, "responding_share__over_animals", models
        ),
        "responding_share__spread_over_days": _read(
            run_dir, "responding_share__spread_over_days", models
        ),
    }


def checks_dir(run_dir: Path, animal: str, date: str, model: str = KINDS_MODEL) -> Path:
    """A day's checks piece of ``model``."""
    return Path(run_dir) / "checks" / f"{animal}__{model}__{date}"


def read_heldout(heldout_run: Path | None) -> dict[str, pd.DataFrame] | None:
    """The cross-validation run's ``animal_gains`` and ``gain_summary``
    (``heldout/<settings>/summary/``), each checked whole
    (``check_complete``), or None while no summary exists.

    Raises
    ------
    ValueError
        If the run holds the summaries of more than one settings folder
        (naming them), the summary has no ``animal_gains`` (made before the
        animal unit, 2026-12-04), or a summary is partial.
    """
    if heldout_run is None:
        return None
    found = sorted(Path(heldout_run).glob("heldout/*/summary/gain_summary.parquet"))
    if not found:
        return None
    if len(found) > 1:
        names = ", ".join(p.parent.parent.name for p in found)
        raise ValueError(
            f"The held-out run {Path(heldout_run).name!r} holds the summaries of "
            f"{len(found)} settings folders ({names}): name one run with one."
        )
    folder = found[0].parent
    if not (folder / "animal_gains.parquet").exists():
        raise ValueError(
            f"The held-out summary {folder} has no animal_gains: it was made "
            "before the summary at the animal unit (2026-12-04). Rebuild it "
            "with assess_mpfc_series.py heldout_summary --overwrite."
        )
    out = {}
    for name in ("animal_gains", "gain_summary"):
        table = pd.read_parquet(folder / f"{name}.parquet")
        check_complete(table, f"heldout {name}")
        out[name] = table
    return out


# --- The example cells ---------------------------------------------------------------


@dataclass
class Example:
    """One cell as panel a draws it."""

    animal: str
    session_date: str
    cell_id: int
    pattern: str
    n_spikes: int
    rasters: dict[str, er.EventRaster]
    observed: dict[str, pd.DataFrame]
    rates: dict[str, pd.DataFrame]
    curves: dict[str, pd.DataFrame]


@dataclass
class Inputs:
    """What the figure draws: the summaries, the examples, the counts."""

    summaries: dict[str, pd.DataFrame]
    calls: pd.DataFrame
    similarity_days: pd.DataFrame
    figure_examples: list[Example]
    gallery: list[Example]
    events_by_kind: dict[str, int]
    heldout: dict[str, pd.DataFrame] | None = None
    record: dict = field(default_factory=dict)


def _day_key(animal: str, date: str) -> str:
    return f"{animal}__{date}"


def _load_day(run_dir: Path, animal: str, date: str) -> ms.PreparedDay:
    """A day's cohort file, made ready as its models were (the support rule
    on the epochs' baselines, ``mpfc_series.prepare_day``)."""
    path = Path(run_dir) / "cohorts" / f"{_day_key(animal, date)}.pkl"
    stored = pd.read_pickle(path)
    return ms.prepare_day(stored["day"])


def _event_counts(day: ms.PreparedDay, cells: pd.DataFrame) -> pd.DataFrame:
    """Each cell's events of each kind that reach a row of its fit: the
    events reaching a row per epoch, summed over the epochs the cell is not
    silent in."""
    by_epoch = {
        kind: er.events_reaching_by_epoch(day.rows, day.events[s])
        for kind, s in RIPPLE_SETS.items()
    }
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


def example_table(
    summaries: Mapping[str, pd.DataFrame],
    calls: pd.DataFrame,
    event_counts: pd.DataFrame,
) -> pd.DataFrame:
    """One row per cell of the days with checks, in ``example_cells``' columns."""
    cells = summaries["cells"]
    key = ["animal", "session_date", "cell_id"]
    peaks = summaries["peak_times"].pivot_table(
        index=key, columns="term", values="peak_value", dropna=False
    )
    wide = calls.pivot_table(index=key, columns="term", values="call", aggfunc="first")
    table = (
        cells[[*key, "n_spikes", "why_no_value"]]
        .merge(event_counts, on=key, how="inner", validate="one_to_one")
        .merge(
            peaks[[KERNELS["SWR"], KERNELS["No SWR"]]]
            .rename(
                columns={KERNELS["SWR"]: "peak_swr", KERNELS["No SWR"]: "peak_noswr"}
            )
            .reset_index(),
            on=key,
            how="left",
        )
        .merge(
            wide[[KERNELS["SWR"], KERNELS["No SWR"], DIFFERENCE]]
            .rename(
                columns={
                    KERNELS["SWR"]: "call_swr",
                    KERNELS["No SWR"]: "call_noswr",
                    DIFFERENCE: "call_difference",
                }
            )
            .reset_index(),
            on=key,
            how="left",
        )
    )
    return table.assign(fit_kept=table["why_no_value"] == "").drop(
        columns="why_no_value"
    )


def make_example(
    day: ms.PreparedDay,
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
    keep = er.rows_in_cell_fit(day.rows, er.silent_epochs(info["silent_epochs"]))
    rows = day.rows.loc[keep]
    counts = np.asarray(day.counts)[keep, cell]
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
            kind: er.event_raster(rows, counts, day.events[s])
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
    key = ["animal", "session_date", "cell_id"]
    names = {"No SWR": "noswr", "SWR": "swr", RIPPLE_ONLY: "lfp_only"}
    peaks = summaries["joint_peak_times"].pivot_table(
        index=key, columns="term", values="peak_value", dropna=False
    )
    wide = calls.pivot_table(index=key, columns="term", values="call", aggfunc="first")
    cells = summaries["joint_cells"]
    table = cells[[*key, "n_spikes", "why_no_value"]].merge(
        event_counts, on=key, how="inner", validate="one_to_one"
    )
    for kind, term in RIPPLE_KERNELS.items():
        table = table.merge(
            peaks[term].rename(f"peak_{names[kind]}").reset_index(), on=key, how="left"
        ).merge(
            wide[term].rename(f"call_{names[kind]}").reset_index(), on=key, how="left"
        )
    table[[c for c in table if c.startswith("call_")]] = table[
        [c for c in table if c.startswith("call_")]
    ].fillna("")
    return table.assign(fit_kept=table["why_no_value"] == "").drop(
        columns="why_no_value"
    )


def strong_table(
    summaries: Mapping[str, pd.DataFrame],
    event_counts: pd.DataFrame,
    rates: pd.DataFrame,
) -> pd.DataFrame:
    """One row per unit in ``example_cells.strong_eligibility``' columns, from
    the ``Q-kinds`` fits: the mean rate over the rows of its fit (the checks'
    spikes over seconds), its events of each kind, each kernel's strength and
    sign (``example_cells.response_strength`` of the stored kernel curves)."""
    key = ["animal", "session_date", "cell_id"]
    strength = ex.response_strength(summaries["kernel_curves"])
    table = (
        summaries["cells"][[*key, "why_no_value"]]
        .merge(rates, on=key, how="left", validate="one_to_one")
        .merge(event_counts, on=key, how="inner", validate="one_to_one")
    )
    for kind, name in (("SWR", "swr"), ("No SWR", "noswr")):
        mine = strength[strength["term"] == KERNELS[kind]][
            [*key, "strength", "strength_sign"]
        ].rename(
            columns={"strength": f"strength_{name}", "strength_sign": f"sign_{name}"}
        )
        table = table.merge(mine, on=key, how="left", validate="one_to_one")
    return table.assign(fit_kept=table["why_no_value"] == "").drop(
        columns="why_no_value"
    )


def read_inputs(run_dir: Path, heldout_run: Path | None = None) -> Inputs:
    """Read the run and compute what the figure draws (nothing fitted)."""
    summaries = read_summaries(run_dir)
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
        day = _load_day(run_dir, animal, date)
        for kind, s in RIPPLE_SETS.items():
            events_by_kind[kind] += int(
                er.events_reaching_by_epoch(day.rows, day.events[s]).sum()
            )
        if (animal, date) in with_checks:
            cells = summaries["cells"]
            mine = cells[(cells["animal"] == animal) & (cells["session_date"] == date)]
            counts.append(
                _event_counts(day, mine).assign(animal=animal, session_date=date)
            )
            for model in (KINDS_MODEL, JOINT):
                checked = pd.read_parquet(
                    checks_dir(run_dir, animal, date, model) / "cells.parquet",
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
    key = ["animal", "session_date", "cell_id"]

    def _rate(model: str) -> pd.DataFrame:
        return rate_table.loc[rate_table["model"] == model, [*key, "rate_hz"]]

    ripples = ripple_table(summaries, joint_calls, event_counts).merge(
        _rate(JOINT), on=key, how="left", validate="one_to_one"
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
    ).drop_duplicates(["_ripple", *key])
    examples = {}
    for (animal, date), part in both.groupby(["animal", "session_date"], sort=True):
        day = _load_day(run_dir, animal, date)
        for ripple, rows in part.groupby("_ripple"):
            model = JOINT if ripple else KINDS_MODEL
            sets = RIPPLE_SETS if ripple else EVENT_SETS
            residuals = pd.read_parquet(
                checks_dir(run_dir, animal, date, model) / "residuals.parquet",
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
                *key,
                "rate_hz",
                "n_events_swr",
                "n_events_noswr",
                "strength_swr",
                "strength_noswr",
                "strength",
            ]
        ].to_dict("records"),
        "seventh_column": ripple_figure[[*key, "score"]]
        .merge(_rate(JOINT), on=key, how="left")
        .to_dict("records"),
        "candidates": pd.concat([groups, chosen, ripple_chosen], ignore_index=True),
        "figure": pd.concat([columns, ripple_figure], ignore_index=True),
    }
    return Inputs(
        summaries=summaries,
        calls=calls,
        similarity_days=similarity_days,
        figure_examples=figure,
        gallery=gallery,
        events_by_kind=events_by_kind,
        heldout=read_heldout(heldout_run),
        record=record,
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


# --- Drawing ---------------------------------------------------------------------------

#: The figure's width (in), its parts' heights and gaps (in).
WIDTH = 6.5
LEFT, RIGHT = 0.075, 0.975
TOP_IN, BOTTOM_IN = 0.36, 0.42
TITLE_IN = 0.42
#: The room above panel a's columns: none in the figure (no titles), the
#: gallery's labels there.
FIGURE_TITLE_IN = 0.05
#: Panel a's rows, top to bottom, and each one's height (in): any one can be
#: left out of :data:`EXAMPLE_ROWS` and the column is laid out without it.
EXAMPLE_ROWS = ("raster", "rate", "kernel")
ROW_HEIGHTS = {"raster": 0.88, "rate": 0.39, "kernel": 0.39}
STACK_GAP = 0.05
ROW_B_IN, ROW_C_IN, ROW_D_IN, ROW_E_IN = 1.02, 0.74, 0.7, 0.7
GAP_AB, GAP_BC, GAP_CD, GAP_DE = 0.8, 0.74, 0.74, 0.74
#: The two lower rows' columns (shares of the width): panels e and g; the
#: held-out panels' row labels (and the gap from e and g); the held-out axes
#: of f and h.
LOWER_COLUMNS = (1.9, 2.0, 1.9)
#: Panel d's peak-time bins (s): two points of the 10 ms reading grid a bin
#: (20 ms), the last bin holding the grid's last point alone.
PEAK_EDGES = np.round(np.arange(-0.245, 0.2551, 0.02), 3)
#: The gap between example columns (a share of a column's width).
EXAMPLE_GAP = 0.5
#: The y label of every rate change, and its ticks' unit (``times_formatter``).
RELATIVE_LABEL = "Firing rate\nrelative to\nbaseline"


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


def draw_example(
    axes: Mapping[str, Axes], example: Example, title: str | None, first: bool
) -> None:
    """One example column (panel a's): its rows of :data:`EXAMPLE_ROWS`; a
    title only when ``title`` is given (the gallery); y labels on the first
    column only; time tick labels on the last row only."""
    draw = {
        "raster": lambda ax: draw_raster(ax, example.rasters),
        "rate": lambda ax: draw_lag_rates(ax, example.observed, example.rates),
        "kernel": lambda ax: draw_kernels(ax, example.curves),
    }
    labels = {
        "raster": "Events",
        "rate": "Firing\nrate (Hz)",
        "kernel": RELATIVE_LABEL,
    }
    for row, ax in axes.items():
        draw[row](ax)
        if first:
            ax.set_ylabel(labels[row], labelpad=18 if row == "raster" else None)
    top, last = axes[EXAMPLE_ROWS[0]], axes[EXAMPLE_ROWS[-1]]
    if title is not None:
        set_title(top, f"{title}\n{example.n_spikes:,} spikes")
    lag_axis(last, label=False)
    last.tick_params(labelbottom=True)


def _example_title(example: Example) -> str:
    return f"{example.animal} {example.session_date}\nunit {example.cell_id}"


def _with_kind(table: pd.DataFrame) -> pd.DataFrame:
    """Panel d's rows of :data:`SPREAD_KINDS`, each with its ``kind_label``."""
    labels = [
        SPREAD_KINDS.get(k) for k in zip(table["model"], table["term"], strict=True)
    ]
    return table.assign(kind_label=labels).dropna(subset=["kind_label"])


def draw_legend(fig: Figure, events: Mapping[str, int]) -> None:
    """The kinds in one strip above the panels with each kind's number of
    events (``events``: over the days, the events reaching a kept row), as
    ``rate_series_panels.draw_kind_legend`` draws two; the kinds present."""
    kinds = [k for k in KIND_COLORS if k in events]
    handles = [plt.Rectangle((0, 0), 1, 1, color=KIND_COLORS[k]) for k in kinds]
    labels = [f"{k} (n = {events[k]:,})" for k in kinds]
    fig.legend(
        handles, labels, frameon=False, loc="upper center",
        bbox_to_anchor=(0.5, 1.0), ncol=len(kinds), handlelength=0.8,
        columnspacing=1.5,
    )  # fmt: skip


def draw_images(axes: Sequence[Axes], inputs: Inputs) -> None:
    """Panel b: each kind's kernels of every cell in one order (the SWR
    peak's sign, then lag), a shared diverging scale and its color bar."""
    curves = inputs.summaries["kernel_curves"]
    peaks = inputs.summaries["peak_times"]
    order = ex.image_order(peaks[peaks["term"] == KERNELS["SWR"]])
    key = ["animal", "session_date", "cell_id"]
    lags = np.sort(curves["lag_s"].unique())
    limit = np.log(2.0)
    norm = image_norm(limit)
    image = None
    for ax, kind in zip(axes[:2], ("No SWR", "SWR"), strict=True):
        wide = curves[curves["term"] == KERNELS[kind]].pivot_table(
            index=key, columns="lag_s", values="estimate", dropna=False
        )
        matrix = wide.reindex(pd.MultiIndex.from_frame(order[key]))[lags].to_numpy()
        image = draw_kernel_image(ax, lags, matrix, norm)
        set_title(ax, f"{kind} events")
        ax.set_yticks([])
        ax.title.set_color(KINDS[kind])
    axes[0].set_ylabel(f"Units ({len(order):,}), by SWR peak", labelpad=10)
    axes[1].set_xlabel("")
    bar = axes[0].figure.colorbar(image, cax=axes[2])
    ticks = np.log([0.5, 0.71, 1, 1.41, 2])
    bar.set_ticks(ticks, labels=["≤0.5×", "0.7×", "1×", "1.4×", "≥2×"])
    bar.ax.set_title(RELATIVE_LABEL, fontsize=SMALL_SIZE, pad=7, loc="left")
    bar.ax.tick_params(labelsize=SMALL_SIZE)
    _label_below(axes[0], 1.14)


def _label_below(ax: Axes, x: float) -> None:
    """Place an x label shared by neighboring axes at ``x`` (axes fraction),
    as far below the axis as an x label's own place: the tick length, the
    tick pad, the tick label's size and the label pad (``rcParams``)."""
    rc = plt.rcParams
    size = rc["xtick.labelsize"]
    size = size if isinstance(size, int | float) else SMALL_SIZE
    drop_pt = (
        rc["xtick.major.size"] + rc["xtick.major.pad"] + size + rc["axes.labelpad"]
    )
    height_in = ax.get_position().height * ax.figure.get_figheight()
    ax.xaxis.set_label_coords(x, -drop_pt / 72 / height_in)


def _per_animal(spread: pd.DataFrame) -> pd.Series:
    return spread.set_index("animal")["day_mean"].sort_index()


def draw_similarity(axes: Sequence[Axes], inputs: Inputs) -> None:
    """Panel c: the peaks' scatter and, per animal, the share of cells
    responding to both with peaks of one sign and the peaks' rank correlation."""
    peaks = inputs.summaries["peak_times"]
    wide = peaks.pivot_table(
        index=["animal", "session_date", "cell_id"], columns="term", values="peak_value"
    ).dropna()
    over = mss.values_over_animals(inputs.similarity_days, n_draws=N_DRAWS, seed=SEED)
    spread = mss.spread_of_days(inputs.similarity_days)
    rho = over[over["estimand_id"] == "peak_rank_correlation"].iloc[0]
    rho_animals = _per_animal(spread[spread["estimand_id"] == "peak_rank_correlation"])
    note = (
        f"rank correlation {rho['estimate']:.2f}\n"
        f"({rho_animals.min():.2f}\u2013{rho_animals.max():.2f} over "
        f"{len(rho_animals)} animals)"
    )
    draw_peak_scatter(
        axes[0], wide[KERNELS["SWR"]].to_numpy(), wide[KERNELS["No SWR"]].to_numpy(),
        note,
    )  # fmt: skip
    set_title(axes[0], f"Each unit ({len(wide):,})")
    for ax, estimand, label, title in (
        (axes[1], "same_sign_share", "Share, same sign", "Units responding\nto both"),
        (axes[2], "peak_rank_correlation", "Rank correlation", "All units"),
    ):
        summary = over[over["estimand_id"] == estimand].iloc[0]
        animals = _per_animal(spread[spread["estimand_id"] == estimand])
        draw_animal_shares(ax, [("", animals, summary, NEUTRAL_DOTS)])
        ax.set_xticks([])
        ax.set_ylabel(label)
        set_title(ax, title)
    axes[1].set_ylim(0, 1)
    axes[1].axhline(0.5, color=REFERENCE_COLOR, lw=0.6, ls="--", zorder=0)
    axes[2].set_ylim(-1, 1)
    axes[2].axhline(0, color=REFERENCE_COLOR, lw=0.6, ls="--", zorder=0)


def draw_population_panel(axes: Sequence[Axes], inputs: Inputs) -> None:
    """Panel d: the SD over cells with its noise floor, and the mean over
    cells, by lag, both kinds."""
    over = _with_kind(inputs.summaries["kernel_curves__over_animals"])
    spread = _with_kind(inputs.summaries["kernel_curves__spread_over_days"])
    draw_population(
        axes[0], over, spread, "cell_sd", floor="cell_sd_noise_floor",
    )  # fmt: skip
    axes[0].set_ylabel("Spread over units\n(SD of log firing-\nrate change)")
    set_title(axes[0], "Spread over units\n(dashed: noise floor)")
    axes[0].set_ylim(bottom=0)
    draw_population(axes[1], over, spread, "cell_mean", ratio=True)
    axes[1].set_ylabel(RELATIVE_LABEL)
    set_title(axes[1], "Mean over units\n(of the log change)")
    # one time label under the two curve cells
    axes[1].set_xlabel("")
    gap = axes[1].get_position().x0 - axes[0].get_position().x1
    _label_below(axes[0], 1 + gap / 2 / axes[0].get_position().width)
    hist, medians = mss.peak_time_histogram(
        inputs.summaries["peak_times"], inputs.calls, PEAK_EDGES,
        terms=tuple(KERNELS.values()),
    )  # fmt: skip
    draw_peak_times(axes[2], hist, medians, KERNELS)
    axes[2].set_ylabel("Share of units\n(mean over animals)")
    counts = hist.groupby("term")["n_cells"].first()
    set_title(
        axes[2],
        "When: units with a response\n"
        + ", ".join(f"{counts[KERNELS[k]]:,} {k}" for k in KINDS),
    )
    inputs.record["peak_time_cells"] = {k: int(counts[t]) for k, t in KERNELS.items()}


def _share(inputs: Inputs, model: str, term: str) -> tuple[pd.Series, pd.Series]:
    """A share of responding cells: per animal and over the animals."""
    over = inputs.summaries["responding_share__over_animals"]
    spread = inputs.summaries["responding_share__spread_over_days"]
    pick = {"model": model, "term": term, "estimand_id": "share_responding"}
    rows = over.loc[(over[list(pick)] == pd.Series(pick)).all(axis=1)]
    if len(rows) != 1:
        raise ValueError(f"{len(rows)} summary rows of {pick}")
    animals = spread.loc[(spread[list(pick)] == pd.Series(pick)).all(axis=1)]
    return _per_animal(animals), rows.iloc[0]


def draw_shares(ax: Axes, inputs: Inputs) -> None:
    """Panel e: the share of cells with a response."""
    groups = [
        (label, *_share(inputs, model, term), color)
        for label, model, term, color in SHARE_GROUPS
    ]
    draw_animal_shares(ax, groups)
    ax.tick_params(axis="x", labelsize=SMALL_SIZE)
    ax.set_ylim(0, 1)
    ax.set_ylabel("Share of units\nwith a response")
    set_title(ax, "Units with a response")


def draw_dependence(ax: Axes, inputs: Inputs) -> None:
    """Panel g: the share of cells whose response depends on each weight,
    per kind (``joint``)."""
    groups = []
    for _, weight in DEPENDENCE_PAIRS:
        for kind, stem in (("No SWR", "E_noswr"), ("SWR", "E_swr")):
            groups.append(
                ("", *_share(inputs, JOINT, f"k({stem}:{weight})"), KINDS[kind])
            )
    draw_animal_shares(ax, groups)
    ax.set_xticks(
        [2 * k + 0.5 for k in range(len(DEPENDENCE_PAIRS))],
        [label for label, _ in DEPENDENCE_PAIRS],
        fontsize=SMALL_SIZE,
    )
    ax.set_ylim(0, 1)
    ax.set_ylabel("Share of units")
    set_title(ax, "Response depends on")


def heldout_animals(animals: pd.DataFrame) -> pd.Series:
    """Each animal's held-out gain of one comparison, indexed by animal: its
    pooled gain (``animal_gains``, the column its ``value`` names), the value
    whose mean over the animals ``gain_summary`` gives at the animal unit."""
    (column,) = animals["value"].unique()
    return animals.set_index("animal")[column].astype(float)


def draw_heldout(
    ax: Axes,
    inputs: Inputs,
    entries: Sequence[tuple[str, str, str]],
    axis: HeldoutAxis,
) -> None:
    """A held-out panel (f or h), a horizontal dot plot: a row per comparison
    of ``entries``, top to bottom, named at the axis' left, with a dot per
    animal (:func:`heldout_animals`) and the mean over the animals with its
    interval in black (``heldout_gain_panels.draw_animal_gain`` on its side),
    the gain on the symmetric log x axis ``axis`` with a dashed line at zero;
    or a labeled placeholder without a summary.
    The dots carry ``gid`` ``"<label>|animals"``.

    Raises
    ------
    ValueError
        If the summary has not one row of an entry, it is not over the
        animals drawn (``check_drawn_summary``), or a dot or a bound of an
        interval is outside the axis.
    """
    set_title(ax, "Prediction of\nheld-out spikes")
    # right-aligned to the axis, under its rows' labels
    ax.set_xlabel("Held-out gain (nats per spike)", loc="right")
    if inputs.heldout is None:
        ax.set_xticks([])
        ax.set_yticks([])
        ax.text(
            0.5, 0.5, "cross-validation\nstill running", transform=ax.transAxes,
            ha="center", va="center", fontsize=SMALL_SIZE, color=REFERENCE_COLOR,
        )  # fmt: skip
        return
    summary = inputs.heldout["gain_summary"]
    by_animal = inputs.heldout["animal_gains"]
    low, high = axis.limits
    ys = [
        k + HELDOUT_GROUP_GAP * (axis.group_end is not None and k > axis.group_end)
        for k in range(len(entries))
    ]
    for y, (label, model, against) in zip(ys, entries, strict=True):
        rows = summary[(summary["model"] == model) & (summary["against"] == against)]
        if len(rows) != 1:
            raise ValueError(
                f"{len(rows)} held-out summary rows of {model} against {against}; "
                "expected one."
            )
        mine = by_animal[
            (by_animal["model"] == model) & (by_animal["against"] == against)
        ]
        animals = heldout_animals(mine)
        check_drawn_summary(rows, len(animals), "gain_summary", "animal_gains")
        row = rows.iloc[0]
        values = [*animals, row["low"], row["high"]]
        if min(values) < low or max(values) > high:
            raise ValueError(
                f"A held-out gain of {model} against {against} is outside the "
                f"axis {axis.limits}: {min(values):.3g} to {max(values):.3g}."
            )
        mark = pd.Series(
            {
                "animals": animals.to_numpy(dtype=float),
                "animal_names": list(animals.index),
                "estimate": float(row["estimate"]),
                "ci_low": float(row["low"]),
                "ci_high": float(row["high"]),
            }
        )
        n_collections = len(ax.collections)
        draw_animal_gain(ax, y, mark, NEUTRAL_DOTS, spread=True, horizontal=True)
        ax.collections[n_collections].set_gid(f"{label}|animals")
    draw_zero_line(ax, vertical=True)
    ax.set_xscale("symlog", linthresh=axis.linear, linscale=1.0)
    ax.set_xlim(*axis.limits)
    ax.xaxis.set_major_locator(mticker.FixedLocator(axis.ticks))
    ax.xaxis.set_major_formatter(mticker.FormatStrFormatter("%g"))
    ax.xaxis.set_minor_locator(mticker.FixedLocator(axis.minor))
    ax.set_ylim(ys[-1] + MEAN_OFFSET + 0.6, -0.6)
    ax.set_yticks(
        [y + MEAN_OFFSET / 2 for y in ys],
        [label for label, *_ in entries],
        fontsize=SMALL_SIZE,
    )
    ax.tick_params(axis="y", length=0)


def generate_figure(inputs: Inputs) -> tuple[Figure, dict[str, list[Axes]]]:
    """The draft figure, its letters placed and its placement checked."""
    n = len(inputs.figure_examples)
    row_a = FIGURE_TITLE_IN + _stack_height()
    height = (
        TOP_IN + row_a + GAP_AB + ROW_B_IN + GAP_BC + ROW_C_IN + GAP_CD + ROW_D_IN
        + GAP_DE + ROW_E_IN + BOTTOM_IN
    )  # fmt: skip
    fig = plt.figure(figsize=(WIDTH, height), layout="none")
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
    _label_below(middle, x)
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
    draw_legend(fig, inputs.events_by_kind)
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
    fig.draw_without_rendering()
    place_letters(fig, panels, ["a", "bc", "d", "ef", "gh"], ["abdeg", "fh"])
    check_placement(fig, panels)
    return fig, panels


def _pull(ax: Axes, share: float) -> None:
    """Move an axes right by ``share`` of its width, narrowing it (room for
    its y label)."""
    box = ax.get_position()
    ax.set_position(
        [box.x0 + share * box.width, box.y0, (1 - share) * box.width, box.height]
    )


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
        fig.suptitle(
            f"Candidates: {pattern} (draft; rank by the rule of example_cells)",
            y=1 - 0.05 / height,
            va="top",
            fontsize=8,
        )
        kinds = list(mine[0].rasters)
        draw_legend(
            fig,
            {kind: sum(len(e.rasters[kind].events) for e in mine) for kind in kinds},
        )
        fig.legends[-1].set_bbox_to_anchor((0.5, 1 - 0.3 / height))
        pages.append(fig)
    return pages


def save(
    inputs: Inputs,
    output_dir: Path,
    run_dir: Path,
    gallery_dir: Path,
    over_limit: bool = False,
) -> None:
    """The figure (``save_figure``, as Figure 5's) and its provenance in
    ``output_dir``; the gallery and the examples table in ``gallery_dir``."""
    output_dir.mkdir(parents=True, exist_ok=True)
    gallery_dir.mkdir(parents=True, exist_ok=True)
    fig, _ = generate_figure(inputs)
    if over_limit:
        try:
            check_journal_limits(fig)
        except ValueError as error:
            logging.warning(f"Drawn over the journal's limits (draft): {error}")
    else:
        check_journal_limits(fig)
    logging.info(f"Saving to {output_dir}...")
    save_figure(fig, FIGURE, base_dir=output_dir)
    plt.close(fig)
    pages = gallery_pages(inputs.gallery)
    with PdfPages(gallery_dir / f"{GALLERY}.pdf") as pdf:
        for k, page in enumerate(pages, start=1):
            pdf.savefig(page)
            page.savefig(gallery_dir / f"{GALLERY}_page{k}.png", dpi=200)
            plt.close(page)
    chosen = inputs.record["candidates"].assign(
        in_figure=lambda t: list(
            zip(t["animal"], t["session_date"], t["cell_id"], strict=True)
        )
    )
    figure_keys = set(
        zip(
            inputs.record["figure"]["animal"],
            inputs.record["figure"]["session_date"],
            inputs.record["figure"]["cell_id"],
            strict=True,
        )
    )
    chosen["in_figure"] = chosen["in_figure"].map(lambda k: k in figure_keys)
    chosen.to_csv(gallery_dir / f"{EXAMPLES}.csv", index=False)
    record = {
        k: v for k, v in inputs.record.items() if k not in ("candidates", "figure")
    }
    record |= {
        "mpfc_series_run": run_dir.name,
        "examples_table": str(gallery_dir / f"{EXAMPLES}.csv"),
        "produced_by": produced_by(__file__),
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
    }
    write_json(
        output_dir / f"{FIGURE}.provenance.json", record, indent=2, final_newline=True
    )


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__.split("\n\n")[0],
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    root = paths.processed_data_dir() / "replay_content" / "models_mpfc_series"
    parser.add_argument("--run-dir", type=Path, default=root / "draft1__response-real")
    parser.add_argument(
        "--heldout-run", type=Path, default=root / "draft2cv__response-real",
        help="The run whose held-out summary panels f and h read (placeholders "
        "while it has none).",
    )  # fmt: skip
    parser.add_argument(
        "--output-dir", type=Path, default=Path("paper/figures/figure06")
    )
    parser.add_argument(
        "--gallery-dir",
        type=Path,
        default=Path(".claude/research/2026-12-03-mpfc-series/figure06_draft"),
        help="Where the gallery of candidate example units and the examples table go.",
    )
    parser.add_argument(
        "--draft-over-limit",
        action="store_true",
        help="Save a figure that fails the journal's limits "
        "(publication_style.check_journal_limits), with a warning; by default "
        "such a figure is refused.",
    )
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO)
    inputs = read_inputs(args.run_dir, args.heldout_run)
    save(inputs, args.output_dir, args.run_dir, args.gallery_dir, args.draft_over_limit)


if __name__ == "__main__":
    main()
