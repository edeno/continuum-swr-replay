#!/usr/bin/env python
"""Generate the FIRST DRAFT of Figure 6 (mPFC) from the stored tables of a run
of the mPFC model series (``docs/mpfc_series.md``), and a gallery of
candidate example cells. A draft: the run is a draft run and none of its
values is reported; the files are named "draft" and written outside
``paper/``. This script is the draft that is to replace
``generate_figure06.py`` (the older analysis, ``analysis/pfc``) when the
project lead agrees; that script is left as it is.

Nothing is fitted here. The script reads the run's summaries, its checks
(goodness of fit) and its cohort files (each day's rows, 2 ms spike counts and
events), and calls the analysis functions of ``analysis/replay_models/mpfc``
(``event_rasters``, ``example_cells``, ``mpfc_series_statistics``) on them;
the drawing is ``visualization/mpfc_series_panels``. The two kinds in their
colors (``palettes.COLORS``: "SWR", "No SWR"), named once above the panels
with each kind's events over the days.

    a — example cells (the lead's request), one column each, on one time
        axis (-250 to +250 ms from the event's start, the kernel's window):
        a raster (one row per event, the No SWR events in one block and the
        SWR events in another, each in time order, a spike a tick in the
        kind's color; a lag with no row of the cell's fit gray: no data);
        the observed firing rate at each 10 ms lag cell (dots) with the
        model's expected rate there (line; the checks' observed and expected
        spikes over seconds, model ``Q-kinds``; a row is in the lag cell of
        its nearest event of the set); the fitted kernel of each kind as a
        rate change with its simultaneous band (``Q-kinds``). Every event is
        drawn (no subsampling); the counts are in each column's title.
    b — every cell's kernel as a rate change, SWR and No SWR images on one
        diverging scale centered at 1 (its ends hold the values beyond), the
        cells in ONE order for both images: by the sign, then the lag of the
        cell's SWR peak (``example_cells.image_order``). The order is taken
        from the SWR image, so its diagonal is made by the ordering; the No
        SWR image in the same order is the comparison.
    c — how alike the kinds are per cell: each cell's peak log rate change
        for SWR events against No SWR events (``peak_times``, ``Q-kinds``; a
        point per cell), and per animal the share of the cells responding to
        both whose peaks have one sign and the rank correlation of the two
        peaks (``mpfc_series_statistics.kind_similarity_by_day``, a dot per
        animal: the mean of its days; the mean over the animals with its
        interval, ``values_over_animals``). A cell responds when its
        simultaneous band excludes zero at some lag (``responding_cells``
        on the stored ``kernel_curves``).
    d — the population, by lag (``kernel_curves__over_animals``, ``Q-kinds``):
        the SD over cells of the log rate change (``cell_sd``) with its noise
        floor (``cell_sd_noise_floor``, dashed in the kind's color), and the
        mean over cells (``cell_mean``) with its band; a thin line per animal
        (``kernel_curves__spread_over_days``' ``day_mean``).
    e — the share of cells with a response (``responding_share``, a dot per
        animal from ``__spread_over_days``, the mean over the animals and its
        interval from ``__over_animals``): SWR events and No SWR events
        (``Q-kinds``), their difference (``k(E_swr) - k(E_noswr)``), and
        ripples without a non-local event (``k(E_lfp_only)``, ``Q-lfp-only``).
    f — the share of cells whose response depends on the content on the
        current arm, the event's length and reward on this visit, per kind
        (``joint``: ``k(E_swr:cur)``, ``k(E_noswr:cur)``, ``:len``, ``:rew``),
        drawn as e.
    g — the held-out summary: a labeled placeholder until the
        cross-validation run's summary (``--heldout-run``,
        ``heldout/<settings>/summary/``) exists; then each comparison's gain
        in nats per held-out spike, a dot per animal (the mean of its days'
        values, ``day_gains``) and the mean over the animals with its
        interval (``gain_summary``).

The example cells (rule in ``example_cells``; the chosen cells, the rule's
settings and why each was chosen are written beside the figure,
``figure06_draft_examples.csv``): a cell is eligible when its ``Q-kinds``
fit is kept, it has at least ``example_cells.MIN_SPIKES`` spikes on its fit's
rows and at least ``MIN_EVENTS`` events of each kind reach a row of its fit;
it is put in the first pattern it matches of ``example_cells.PATTERNS``
(increase for both, decrease for both, larger for SWR events, larger for No
SWR events, similar for both, neither), ranked by the pattern's score on the
stored peaks and calls and taken round the animals; the figure shows each
pattern's first candidate from an animal no earlier column has. Only the
days whose ``Q-kinds`` checks exist give candidates (the observed and
expected rates come from them); the days without are named in the
provenance.

The gallery (``figure06_draft_example_gallery.pdf``, a page per pattern, and
the pages as PNG) draws the candidates exactly as panel a, labeled by animal,
date, cell id, spikes and events.

Usage
-----
    python scripts/figures/generate_figure06_series.py \\
        --run-dir <data root>/replay_content/models_mpfc_series/draft1__response-real
"""

from __future__ import annotations

import argparse
import logging
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import matplotlib.pyplot as plt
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
from continuum_swr_replay.visualization.heldout_gain_panels import (  # noqa: E402
    NEUTRAL_DOTS,
)
from continuum_swr_replay.visualization.mpfc_series_panels import (  # noqa: E402
    draw_animal_shares,
    draw_kernel_image,
    draw_kernels,
    draw_lag_rates,
    draw_peak_scatter,
    draw_population,
    draw_raster,
    image_norm,
    lag_axis,
)
from continuum_swr_replay.visualization.palettes import REFERENCE_COLOR  # noqa: E402
from continuum_swr_replay.visualization.panel_layout import place_letters  # noqa: E402
from continuum_swr_replay.visualization.publication_style import (  # noqa: E402
    SMALL_SIZE,
    check_placement,
    set_publication_style,
)
from continuum_swr_replay.visualization.rate_series_panels import (  # noqa: E402
    KINDS,
    check_complete,
    draw_kind_legend,
    set_title,
)

figure_utilities.set_figure_defaults(context="paper")
set_publication_style()

#: The model of the kinds (panels a to e) and of the weighted terms (f).
KINDS_MODEL, JOINT, LFP_ONLY_MODEL = "Q-kinds", "joint", "Q-lfp-only"
#: Each kind's kernel term and event set.
KERNELS = {"No SWR": "k(E_noswr)", "SWR": "k(E_swr)"}
EVENT_SETS = {"No SWR": "E_noswr", "SWR": "E_swr"}
DIFFERENCE = "k(E_swr) - k(E_noswr)"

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
#: The figure's draft outputs (in ``--output-dir``).
FIGURE, GALLERY, EXAMPLES = (
    "figure06_draft",
    "figure06_draft_example_gallery",
    "figure06_draft_examples",
)
#: Candidates per pattern in the gallery.
PER_PATTERN = 5
#: The bootstrap of the similarity summary over the animals.
N_DRAWS, SEED = 2_000, 0

#: Panel e's groups: label, model, term, color.
SHARE_GROUPS = (
    ("No\nSWR", KINDS_MODEL, KERNELS["No SWR"], KINDS["No SWR"]),
    ("SWR", KINDS_MODEL, KERNELS["SWR"], KINDS["SWR"]),
    ("Kinds\ndiffer", KINDS_MODEL, DIFFERENCE, NEUTRAL_DOTS),
    ("Ripple\nonly", LFP_ONLY_MODEL, "k(E_lfp_only)", REFERENCE_COLOR),
)
#: Panel f's pairs: label and each kind's weighted term (``joint``).
DEPENDENCE_PAIRS = (
    ("Current\narm", "cur"),
    ("Event\nlength", "len"),
    ("Reward\non visit", "rew"),
)
#: Panel g's comparisons when the held-out summary exists: label, model,
#: against.
HELDOUT_ENTRIES = (
    ("Event", "Q-event", "B6"),
    ("Two kinds", "Q-kinds", "Q-event"),
    ("Ripple only", "Q-lfp-only", "Q-kinds"),
    ("Content", "Q-content", "Q-kinds"),
    ("Length", "Q-length", "Q-kinds"),
    ("Reward", "Q-reward", "Q-kinds"),
)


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


def read_summaries(run_dir: Path) -> dict[str, pd.DataFrame]:
    """The run's summary tables the figure reads (:data:`SUMMARY_TABLES`)."""
    models = [KINDS_MODEL, JOINT, LFP_ONLY_MODEL]
    return {
        "cells": _read(run_dir, "cells", [KINDS_MODEL]),
        "kernel_curves": _read(run_dir, "kernel_curves", [KINDS_MODEL]),
        "kernel_difference_curves": _read(
            run_dir, "kernel_difference_curves", [KINDS_MODEL]
        ),
        "peak_times": _read(run_dir, "peak_times", [KINDS_MODEL]),
        "kernel_curves__over_animals": _read(
            run_dir, "kernel_curves__over_animals", [KINDS_MODEL]
        ),
        "kernel_curves__spread_over_days": _read(
            run_dir, "kernel_curves__spread_over_days", [KINDS_MODEL]
        ),
        "responding_share__over_animals": _read(
            run_dir, "responding_share__over_animals", models
        ),
        "responding_share__spread_over_days": _read(
            run_dir, "responding_share__spread_over_days", models
        ),
    }


def checks_dir(run_dir: Path, animal: str, date: str) -> Path:
    """A day's ``Q-kinds`` checks piece."""
    return Path(run_dir) / "checks" / f"{animal}__{KINDS_MODEL}__{date}"


def read_heldout(heldout_run: Path | None) -> dict[str, pd.DataFrame] | None:
    """The cross-validation run's ``day_gains`` and ``gain_summary``
    (``heldout/<settings>/summary/``), or None while it does not exist."""
    if heldout_run is None:
        return None
    found = sorted(Path(heldout_run).glob("heldout/*/summary/gain_summary.parquet"))
    if len(found) != 1:
        return None
    folder = found[0].parent
    return {
        "day_gains": pd.read_parquet(folder / "day_gains.parquet"),
        "gain_summary": pd.read_parquet(folder / "gain_summary.parquet"),
    }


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
        for kind, s in EVENT_SETS.items()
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
) -> Example:
    """One cell's rasters, rates and kernels (:class:`Example`)."""
    cell = int(row["cell_id"])
    cells = summaries["cells"]
    info = cells[
        (cells["animal"] == row["animal"])
        & (cells["session_date"] == row["session_date"])
        & (cells["cell_id"] == cell)
    ].iloc[0]
    keep = er.rows_in_cell_fit(day.rows, er.silent_epochs(info["silent_epochs"]))
    rows = day.rows.loc[keep]
    counts = np.asarray(day.counts)[keep, cell]
    curves = summaries["kernel_curves"]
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
            for kind, s in EVENT_SETS.items()
        },
        rates={kind: er.lag_rates(cell_residuals, s) for kind, s in EVENT_SETS.items()},
        curves={kind: mine[mine["term"] == t] for kind, t in KERNELS.items()},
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
    events_by_kind = dict.fromkeys(KINDS, 0)
    counts = []
    for animal, date in days:
        day = _load_day(run_dir, animal, date)
        for kind, s in EVENT_SETS.items():
            events_by_kind[kind] += int(
                er.events_reaching_by_epoch(day.rows, day.events[s]).sum()
            )
        if (animal, date) in with_checks:
            cells = summaries["cells"]
            mine = cells[(cells["animal"] == animal) & (cells["session_date"] == date)]
            counts.append(
                _event_counts(day, mine).assign(animal=animal, session_date=date)
            )
        del day
    table = example_table(summaries, calls, pd.concat(counts, ignore_index=True))
    chosen = ex.candidates(table, per_pattern=PER_PATTERN)
    figure_rows = ex.figure_examples(chosen)
    gallery, examples = [], {}
    for (animal, date), part in chosen.groupby(["animal", "session_date"], sort=True):
        day = _load_day(run_dir, animal, date)
        residuals = pd.read_parquet(
            checks_dir(run_dir, animal, date) / "residuals.parquet",
            filters=[("axis", "in", [f"lag_{s}" for s in EVENT_SETS.values()])],
        )
        for _, row in part.iterrows():
            examples[(animal, date, int(row["cell_id"]))] = make_example(
                day, row, summaries, residuals
            )
        del day
    order = chosen.sort_values(["pattern", "rank"], key=_pattern_order)
    gallery = [
        examples[(r.animal, r.session_date, int(r.cell_id))] for r in order.itertuples()
    ]
    figure = [
        examples[(r.animal, r.session_date, int(r.cell_id))]
        for r in figure_rows.itertuples()
    ]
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
        "candidates": chosen,
        "figure": figure_rows,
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


def _pattern_order(column: pd.Series) -> pd.Series:
    if column.name == "pattern":
        return column.map({p: k for k, p in enumerate(ex.PATTERNS)})
    return column


# --- Drawing ---------------------------------------------------------------------------

#: The figure's width (in), its parts' heights and gaps (in).
WIDTH = 6.5
LEFT, RIGHT = 0.07, 0.99
TOP_IN, BOTTOM_IN = 0.42, 0.42
TITLE_IN = 0.42
RASTER_IN, RATE_IN, KERNEL_IN = 1.25, 0.5, 0.5
STACK_GAP = 0.07
ROW_B_IN, ROW_C_IN = 1.45, 1.05
GAP_AB, GAP_BC = 0.62, 0.72
#: The gap between example columns (a share of a column's width).
EXAMPLE_GAP = 0.32


def _example_axes(fig: Figure, spec, n: int) -> list[list[Axes]]:
    """``n`` example columns, each a raster, a rate and a kernel axes."""
    columns = spec.subgridspec(1, n, wspace=EXAMPLE_GAP)
    out = []
    for k in range(n):
        stack = columns[k].subgridspec(
            3, 1, hspace=0,
            height_ratios=[RASTER_IN + STACK_GAP, RATE_IN + STACK_GAP, KERNEL_IN],
        )  # fmt: skip
        raster = fig.add_subplot(stack[0])
        rate = fig.add_subplot(stack[1], sharex=raster)
        kernel = fig.add_subplot(stack[2], sharex=raster)
        for ax, height in ((raster, RASTER_IN), (rate, RATE_IN)):
            box = ax.get_position()
            shrink = box.height * STACK_GAP / (height + STACK_GAP)
            ax.set_position([box.x0, box.y0 + shrink, box.width, box.height - shrink])
        out.append([raster, rate, kernel])
    return out


def draw_example(
    axes: Sequence[Axes], example: Example, title: str, first: bool
) -> None:
    """One example column (panel a's): raster, rates, kernels; y labels on the
    first column only."""
    raster, rate, kernel = axes
    draw_raster(raster, example.rasters)
    draw_lag_rates(rate, example.rates)
    draw_kernels(kernel, example.curves)
    set_title(raster, f"{title}\n{example.n_spikes:,} spikes")
    if first:
        raster.set_ylabel("Events", labelpad=9)
        rate.set_ylabel("Firing\nrate (Hz)")
        kernel.set_ylabel("Rate\nchange (×)")
    lag_axis(kernel, label=False)


def _example_title(example: Example) -> str:
    return f"{example.animal} {example.session_date}\ncell {example.cell_id}"


def _with_kind(table: pd.DataFrame) -> pd.DataFrame:
    names = {term: kind for kind, term in KERNELS.items()}
    return table.assign(kind_label=table["term"].map(names))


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
    for ax, kind in zip(axes[:2], ("SWR", "No SWR"), strict=True):
        wide = curves[curves["term"] == KERNELS[kind]].pivot_table(
            index=key, columns="lag_s", values="estimate", dropna=False
        )
        matrix = wide.reindex(pd.MultiIndex.from_frame(order[key]))[lags].to_numpy()
        image = draw_kernel_image(ax, lags, matrix, norm)
        set_title(ax, f"{kind} events")
        ax.set_yticks([])
        ax.title.set_color(KINDS[kind])
    axes[0].set_ylabel(f"Cells ({len(order):,}), by SWR peak")
    axes[1].set_xlabel("")
    bar = axes[0].figure.colorbar(image, cax=axes[2])
    ticks = np.log([0.5, 0.71, 1, 1.41, 2])
    bar.set_ticks(ticks, labels=["≤0.5", "0.7", "1", "1.4", "≥2"])
    bar.ax.set_title("Rate\nchange (×)", fontsize=SMALL_SIZE, pad=7, loc="left")
    bar.ax.tick_params(labelsize=SMALL_SIZE)
    axes[0].xaxis.set_label_coords(1.04, -0.15)


def _per_animal(spread: pd.DataFrame) -> pd.Series:
    return spread.set_index("animal")["day_mean"].sort_index()


def draw_similarity(axes: Sequence[Axes], inputs: Inputs) -> None:
    """Panel c: the peaks' scatter and, per animal, the share of cells
    responding to both with peaks of one sign and the peaks' rank correlation."""
    peaks = inputs.summaries["peak_times"]
    wide = peaks.pivot_table(
        index=["animal", "session_date", "cell_id"], columns="term", values="peak_value"
    ).dropna()
    draw_peak_scatter(
        axes[0], wide[KERNELS["SWR"]].to_numpy(), wide[KERNELS["No SWR"]].to_numpy()
    )
    set_title(axes[0], f"Each cell ({len(wide):,})")
    over = mss.values_over_animals(inputs.similarity_days, n_draws=N_DRAWS, seed=SEED)
    spread = mss.spread_of_days(inputs.similarity_days)
    for ax, estimand, label, title in (
        (axes[1], "same_sign_share", "Share, same sign", "Cells responding\nto both"),
        (axes[2], "peak_rank_correlation", "Rank correlation", "All cells"),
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
    draw_population(axes[0], over, spread, "cell_sd", floor="cell_sd_noise_floor")
    axes[0].set_ylabel("SD over cells\n(log rate change)")
    set_title(axes[0], "Spread over cells\n(dashed: noise floor)")
    axes[0].set_ylim(bottom=0)
    draw_population(axes[1], over, spread, "cell_mean")
    axes[1].axhline(0, color=REFERENCE_COLOR, lw=0.6, ls="--", zorder=0)
    axes[1].set_ylabel("Mean over cells\n(log rate change)")
    set_title(axes[1], "Mean over cells")
    # one time label, under the panel's middle
    axes[1].set_xlabel("")
    gap = axes[1].get_position().x0 - axes[0].get_position().x1
    axes[0].xaxis.set_label_coords(1 + gap / 2 / axes[0].get_position().width, -0.2)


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
    ax.set_ylabel("Share of cells\nwith a response")
    set_title(ax, "Cells with a response")


def draw_dependence(ax: Axes, inputs: Inputs) -> None:
    """Panel f: the share of cells whose response depends on each weight,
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
    ax.set_ylabel("Share of cells")
    set_title(ax, "Response depends on\n(content, length, reward)")


def draw_heldout(ax: Axes, inputs: Inputs) -> None:
    """Panel g: the held-out gains, or a labeled placeholder."""
    set_title(ax, "Prediction of\nheld-out spikes")
    ax.set_ylabel("Held-out gain\n(nats per spike)")
    if inputs.heldout is None:
        ax.set_xticks([])
        ax.set_yticks([])
        ax.text(
            0.5, 0.5, "cross-\nvalidation\nstill\nrunning", transform=ax.transAxes,
            ha="center", va="center", fontsize=SMALL_SIZE, color=REFERENCE_COLOR,
        )  # fmt: skip
        return
    summary, days = inputs.heldout["gain_summary"], inputs.heldout["day_gains"]
    groups = []
    for label, model, against in HELDOUT_ENTRIES:
        rows = summary[(summary["model"] == model) & (summary["against"] == against)]
        mine = days[(days["model"] == model) & (days["against"] == against)]
        if len(rows) != 1 or mine.empty:
            continue
        animals = (
            mine.assign(animal=mine["unit"].str.split("/").str[0])
            .groupby("animal")["value"]
            .mean()
        )
        groups.append((label, animals, rows.iloc[0], NEUTRAL_DOTS))
    if groups:
        draw_animal_shares(ax, groups)
        ax.tick_params(axis="x", labelsize=SMALL_SIZE, rotation=90)
    ax.axhline(0, color=REFERENCE_COLOR, lw=0.6, ls="--", zorder=0)


def generate_figure(inputs: Inputs) -> tuple[Figure, dict[str, list[Axes]]]:
    """The draft figure, its letters placed and its placement checked."""
    n = len(inputs.figure_examples)
    row_a = TITLE_IN + RASTER_IN + RATE_IN + KERNEL_IN + 2 * STACK_GAP
    height = TOP_IN + row_a + GAP_AB + ROW_B_IN + GAP_BC + ROW_C_IN + BOTTOM_IN
    fig = plt.figure(figsize=(WIDTH, height), layout="none")
    grid = fig.add_gridspec(
        6, 1, left=LEFT, right=RIGHT, top=1 - TOP_IN / height, bottom=BOTTOM_IN / height,
        hspace=0, height_ratios=[TITLE_IN, row_a - TITLE_IN, GAP_AB, ROW_B_IN, GAP_BC, ROW_C_IN],
    )  # fmt: skip
    a = _example_axes(fig, grid[1], n)
    for k, (axes, example) in enumerate(zip(a, inputs.figure_examples, strict=True)):
        draw_example(
            axes, example, f"{_example_title(example)}\n{example.pattern}", k == 0
        )
    a[n // 2 - 1 if n > 1 else 0][2].set_xlabel("Time from event start (ms)")
    a[n // 2 - 1 if n > 1 else 0][2].xaxis.set_label_coords(1 + EXAMPLE_GAP / 2, -0.42)
    row_b = grid[3].subgridspec(
        1, 11, wspace=0,
        width_ratios=[0.8, 0.07, 0.8, 0.05, 0.06, 0.95, 1.3, 0.55, 0.42, 0.5, 0.42],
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
        1, 9, wspace=0,
        width_ratios=[0.88, 0.85, 0.88, 0.8, 1.4, 0.55, 1.12, 0.75, 0.65],
    )  # fmt: skip
    d = [fig.add_subplot(row_c[0]), fig.add_subplot(row_c[2])]
    e, f, g = (fig.add_subplot(row_c[k]) for k in (4, 6, 8))
    draw_population_panel(d, inputs)
    draw_shares(e, inputs)
    draw_dependence(f, inputs)
    draw_heldout(g, inputs)
    draw_kind_legend(fig, inputs.events_by_kind)
    panels = {
        "a": [ax for column in a for ax in column],
        "b": b,
        "c": c,
        "d": d,
        "e": [e],
        "f": [f],
        "g": [g],
    }
    fig.draw_without_rendering()
    place_letters(fig, panels, ["a", "bc", "defg"], ["abd"])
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
    for pattern in ex.PATTERNS:
        mine = [e for e in examples if e.pattern == pattern]
        if not mine:
            continue
        row_a = TITLE_IN + RASTER_IN + RATE_IN + KERNEL_IN + 2 * STACK_GAP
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
                for ax in axes:
                    ax.set_visible(False)
                continue
            draw_example(
                axes, mine[k], f"{_example_title(mine[k])}\nrank {k + 1}", k == 0
            )
            axes[2].set_xlabel("Time from event start (ms)")
        fig.suptitle(
            f"Candidates: {pattern} (draft; rank by the rule of example_cells)",
            y=1 - 0.05 / height,
            va="top",
            fontsize=8,
        )
        draw_kind_legend(
            fig,
            {kind: sum(len(e.rasters[kind].events) for e in mine) for kind in KINDS},
        )
        fig.legends[-1].set_bbox_to_anchor((0.5, 1 - 0.3 / height))
        pages.append(fig)
    return pages


def save(inputs: Inputs, output_dir: Path, run_dir: Path) -> None:
    """The draft figure (PNG at 300 dpi, PDF), the gallery, the example
    table and the provenance."""
    output_dir.mkdir(parents=True, exist_ok=True)
    fig, _ = generate_figure(inputs)
    for suffix in ("png", "pdf"):
        fig.savefig(output_dir / f"{FIGURE}.{suffix}", dpi=300)
    plt.close(fig)
    pages = gallery_pages(inputs.gallery)
    with PdfPages(output_dir / f"{GALLERY}.pdf") as pdf:
        for k, page in enumerate(pages, start=1):
            pdf.savefig(page)
            page.savefig(output_dir / f"{GALLERY}_page{k}.png", dpi=200)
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
    chosen.to_csv(output_dir / f"{EXAMPLES}.csv", index=False)
    record = {
        k: v for k, v in inputs.record.items() if k not in ("candidates", "figure")
    }
    record |= {
        "run": str(run_dir),
        "produced_by": produced_by(__file__),
        "heldout": "drawn" if inputs.heldout is not None else "placeholder",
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
        "--heldout-run", type=Path, default=root / "draft1cv__response-real",
        help="The run whose held-out summary panel g reads (a placeholder "
        "while it has none).",
    )  # fmt: skip
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(".claude/research/2026-12-03-mpfc-series/figure06_draft"),
    )
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO)
    inputs = read_inputs(args.run_dir, args.heldout_run)
    save(inputs, args.output_dir, args.run_dir)


if __name__ == "__main__":
    main()
