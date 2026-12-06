"""The event features report's figures, drawn from its tables.

:func:`draw_figures` draws every figure of
``analysis.detector_comparison.feature_report.FIGURE_CAPTIONS`` from the tables
``feature_report.report_tables`` returns;
``scripts/detector_comparison/report_event_features.py`` calls it.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from types import MappingProxyType
from typing import Any

import matplotlib
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
import pandas as pd

from continuum_swr_replay.analysis.detector_comparison import (
    inventory_run,
    report_inputs,
)
from continuum_swr_replay.analysis.detector_comparison.feature_report import (
    DISAGREEMENTS,
    FEATURE_GROUPS,
)
from continuum_swr_replay.analysis.detector_comparison.populations import ALL
from continuum_swr_replay.analysis.detector_comparison.report_inputs import PENDING
from continuum_swr_replay.analysis.detector_comparison.schema import (
    MEMORYLESS,
    STATE_SPACE,
)
from continuum_swr_replay.analysis.detector_comparison.selection import (
    REJECTION_COHORTS,
    REJECTION_STAGES,
)
from continuum_swr_replay.visualization.palettes import detector_color

DISTRIBUTION_FEATURES = (
    ("interval_span_s", "log"),
    ("spike_rate_hz", "linear"),
    ("ripple_z_max", "linear"),
    ("mua_z_max", "linear"),
    ("evidence_dll", "linear"),
    ("ss_hpd_cm_mean", "linear"),
)
"""The features of ``feature_distributions.png``, with their axis scales."""
DECODER_PAIRS = (
    (STATE_SPACE, MEMORYLESS),
    (MEMORYLESS, STATE_SPACE),
)
"""The two decoders' pairs: (detector, B) of the populations drawn."""


def _subplots(*args: Any, **kwargs: Any) -> tuple[plt.Figure, Any]:
    """``plt.subplots`` under constrained layout, its panels and legends kept
    above the footnote's 0.32 inch strip."""
    fig, axes = plt.subplots(*args, **kwargs)
    bottom = 0.32 / fig.get_figheight()
    fig.set_layout_engine("constrained", rect=(0, bottom, 1, 1 - bottom))
    return fig, axes


def _footnote(fig: plt.Figure, run_id: str) -> None:
    """The pending note and the run, in the strip below the panels."""
    fig.text(
        0.01,
        0.005,
        f"† {PENDING}\nevent features run {run_id}",
        fontsize=6,
        va="bottom",
    )


def _no_data(ax: plt.Axes, text: str = "no events") -> None:
    ax.text(
        0.5, 0.5, text, ha="center", va="center", transform=ax.transAxes, fontsize=6
    )


def _detectors_of(frame: pd.DataFrame) -> list[str]:
    """The detectors of ``frame``, in the roster's order."""
    present = set(frame.detector)
    return [d for d in inventory_run.DETECTORS if d in present]


def _stacked(
    ax: plt.Axes,
    shares: pd.DataFrame,
    labels: Sequence[str],
    colors: Mapping[str, Any],
    hatches: Mapping[str, str] = MappingProxyType({}),
) -> None:
    """Horizontal stacked bars of ``shares`` (rows by columns, each row
    summing to 1), the share printed where its segment has room."""
    left = np.zeros(len(shares))
    for column in shares.columns:
        width = shares[column].to_numpy(np.float64)
        ax.barh(
            range(len(shares)),
            width,
            left=left,
            color=colors[column],
            edgecolor="0.2",
            linewidth=0.3,
            hatch=hatches.get(column),
            label=column,
        )
        for y, (x, w) in enumerate(zip(left, width, strict=True)):
            if w >= 0.09:
                ax.text(
                    x + w / 2,
                    y,
                    f"{w:.2f}",
                    ha="center",
                    va="center",
                    fontsize=5,
                    color="w"
                    if np.mean(matplotlib.colors.to_rgb(colors[column])) < 0.6
                    else "k",
                )
        left = left + width
    ax.set_yticks(range(len(shares)), labels, fontsize=6)
    ax.set_xlim(0, 1)
    ax.invert_yaxis()
    ax.tick_params(labelsize=6)


def draw_figures(
    out: Mapping[str, pd.DataFrame], figure_dir: Path, run_id: str
) -> list[Path]:
    """Every figure of :data:`FIGURE_CAPTIONS`, written to ``figure_dir``."""
    paths = []

    def save(fig: plt.Figure, name: str) -> None:
        _footnote(fig, run_id)
        path = figure_dir / name
        fig.savefig(path, dpi=300)
        plt.close(fig)
        paths.append(path)

    animals = sorted(out["features_timing_by_animal"].animal.unique())

    # feature distributions of the two decoders' pairs
    groups = {
        column: group for group, columns in FEATURE_GROUPS.items() for column in columns
    }
    populations = [
        (detector, f"{membership}_by:{other}")
        for detector, other in DECODER_PAIRS
        for membership in ("matched", "unmatched")
    ]
    n_rows = max(len(animals), 1)
    fig, axes = _subplots(
        n_rows,
        len(DISTRIBUTION_FEATURES),
        figsize=(7.2, 0.95 * n_rows + 0.9),
        sharex="col",
        squeeze=False,
    )
    for col, (feature, scale) in enumerate(DISTRIBUTION_FEATURES):
        table = out[f"features_{groups[feature]}_by_animal"]
        for row in range(n_rows):
            ax = axes[row, col]
            animal = animals[row] if animals else None
            counts = []
            for y, (detector, population) in enumerate(populations):
                match = table[
                    (table.animal == animal)
                    & (table.detector == detector)
                    & (table.population == population)
                ]
                counts.append(0 if match.empty else int(match.n_events.iloc[0]))
                if match.empty or not match[f"{feature}_n"].iloc[0]:
                    ax.text(
                        0.5,
                        y,
                        "no events" if match.empty else "no values",
                        ha="center",
                        va="center",
                        fontsize=5,
                        color="0.4",
                        transform=ax.get_yaxis_transform(),
                    )
                    continue
                values = match.iloc[0]
                color = detector_color(detector)
                ax.hlines(
                    y,
                    values[f"{feature}_q10"],
                    values[f"{feature}_q90"],
                    color=color,
                    lw=1,
                )
                ax.plot(
                    values[f"{feature}_median"],
                    y,
                    "o",
                    ms=3,
                    color=color,
                    mfc=color if population.startswith("matched") else "w",
                )
            ax.set_xscale(scale)
            if scale == "log":
                ax.xaxis.set_major_locator(
                    matplotlib.ticker.LogLocator(subs=(1.0, 2.0, 5.0))
                )
                ax.xaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%g"))
                ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
            else:
                # few ticks, so four-digit values (spike_rate_hz) do not run together
                ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(3))
            ax.set_ylim(len(populations) - 0.5, -0.5)
            ax.tick_params(labelsize=6)
            if col == 0:
                ax.set_yticks(
                    range(len(populations)),
                    [
                        f"{report_inputs.label(d)}\n{p.partition('_by:')[0]} by "
                        f"{report_inputs.label(p.partition('_by:')[2])} (n = {n})"
                        for (d, p), n in zip(populations, counts, strict=True)
                    ],
                    fontsize=5,
                )
            else:
                ax.set_yticks(range(len(populations)), [""] * len(populations))
            if col == len(DISTRIBUTION_FEATURES) - 1 and animal is not None:
                ax.yaxis.set_label_position("right")
                ax.set_ylabel(animal, fontsize=7)
            if row == 0:
                ax.set_title(feature, fontsize=6)
    if not animals:
        _no_data(axes[0, 0])
    save(fig, "feature_distributions.png")

    # rejection stages of the ours-only events: one cell per animal and
    # stage, each labeled by its column and printed, so a thin stage shows
    rejection = out["rejection_by_animal"]
    stages = list(REJECTION_STAGES[:-1])
    cohorts = list(REJECTION_COHORTS)
    grays = plt.get_cmap("Greys")
    fig, axes = _subplots(
        1,
        len(cohorts),
        figsize=(7.2, 0.3 * max(len(animals), 2) + 1.9),
        squeeze=False,
    )
    image = None
    for ax, cohort in zip(axes[0], cohorts, strict=True):
        rows = rejection[(rejection.cohort == cohort)].set_index(
            ["animal", "membership"]
        )
        counts = pd.DataFrame(
            [
                [
                    int(rows.loc[(a, "unmatched"), f"n_{s}"])
                    if (a, "unmatched") in rows.index
                    else 0
                    for s in stages
                ]
                for a in animals
            ],
            index=animals,
            columns=stages,
            dtype=np.float64,
        )
        totals = counts.sum(axis=1)
        unknown = [
            int(rows.loc[(a, "unknown"), "n_events"])
            if (a, "unknown") in rows.index
            else 0
            for a in animals
        ]
        shares = counts.div(totals.where(totals > 0), axis=0).to_numpy(np.float64)
        image = ax.imshow(
            shares.reshape(len(animals), len(stages)),
            vmin=0,
            vmax=1,
            cmap=grays,
            aspect="auto",
        )
        for (i, j), value in np.ndenumerate(shares):
            if not np.isfinite(value):
                continue
            text = "0" if value == 0 else "<0.01" if value < 0.005 else f"{value:.2f}"
            ax.text(
                j,
                i,
                text,
                ha="center",
                va="center",
                fontsize=5,
                color="w" if value > 0.5 else "k",
            )
        ax.set_xticks(range(len(stages)), stages, rotation=45, ha="right", fontsize=6)
        ax.set_yticks(
            range(len(animals)),
            [
                f"{a} (n = {int(t)}; unknown {u})"
                for a, t, u in zip(animals, totals, unknown, strict=True)
            ],
            fontsize=6,
        )
        ax.set_title(
            f"state_space unmatched by {report_inputs.label(cohort)}", fontsize=7
        )
        if not animals:
            _no_data(ax)
    if image is not None:
        bar = fig.colorbar(image, ax=axes[0], shrink=0.8)
        bar.set_label("fraction (of the animal's unmatched events)", fontsize=6)
        bar.ax.tick_params(labelsize=6)
    save(fig, "rejection_stages.png")

    # comparator-only classes
    comparator = out["comparator_only_by_animal"]
    # neutral grays, no family hue; missing white and hatched
    class_colors = dict(zip(DISAGREEMENTS, ["0.3", "0.6", "0.85", "w"], strict=True))
    class_hatches = {"missing": "////"}
    detectors = [d for d in _detectors_of(comparator) if d != STATE_SPACE]
    fig, axes = _subplots(
        n_rows,
        1,
        figsize=(7.2, (0.22 * max(len(detectors), 2) + 0.45) * n_rows + 0.8),
        squeeze=False,
    )
    for ax, animal in zip(axes[:, 0], animals or [None], strict=True):
        rows = comparator[comparator.animal == animal]
        counts = (
            rows.pivot(index="detector", columns="ss_disagreement", values="n_events")
            .reindex(index=detectors, columns=list(DISAGREEMENTS))
            .fillna(0)
        )
        totals = counts.sum(axis=1)
        _stacked(
            ax,
            counts.div(totals.where(totals > 0), axis=0).fillna(0),
            [
                f"{report_inputs.label(d)} (n = {int(t)})"
                for d, t in zip(detectors, totals, strict=True)
            ],
            class_colors,
            class_hatches,
        )
        ax.set_title(animal or "", fontsize=7)
        if not detectors:
            _no_data(ax)
    axes[-1, 0].set_xlabel(
        "fraction of the detector's events unmatched by state_space", fontsize=6
    )
    fig.legend(
        handles=[
            matplotlib.patches.Patch(
                facecolor=class_colors[c],
                edgecolor="0.2",
                linewidth=0.3,
                hatch=class_hatches.get(c),
                label=c,
            )
            for c in DISAGREEMENTS
        ],
        loc="outside right center",
        ncol=1,
        fontsize=6,
        frameon=False,
    )
    save(fig, "comparator_only.png")

    # evidence by duration stratum, and against spikes per row
    for table, category, xlabel, name in (
        (
            out["features_evidence_by_stratum_by_animal"],
            "duration_stratum",
            "duration stratum",
            "evidence_by_stratum.png",
        ),
        (
            out["evidence_by_spikes_by_animal"],
            "spikes_per_row_bin",
            "spikes per row",
            "evidence_by_spikes.png",
        ),
    ):
        save(_evidence_by(table, category, xlabel, animals), name)
    return paths


def _evidence_by(
    table: pd.DataFrame, category: str, xlabel: str, animals: Sequence[str]
) -> plt.Figure:
    """One panel per detector of ``evidence_dll`` by the bins of ``category``:
    each animal's median (marker) and 25th to 75th percentiles (bar), from
    ``table``'s ``all`` rows."""
    rows_of_all = table[(table.population == ALL).to_numpy()]
    detectors = _detectors_of(rows_of_all)
    labels = list(rows_of_all[category].cat.categories) if len(rows_of_all) else []
    n_cols = 4
    n_panel_rows = max(-(-len(detectors) // n_cols), 1)
    fig, axes = _subplots(
        n_panel_rows,
        n_cols,
        figsize=(7.2, 1.55 * n_panel_rows + 0.9),
        sharex=True,
        sharey=True,
        squeeze=False,
    )
    markers = dict(zip(animals, "osD^vP", strict=False))
    offsets = dict(
        zip(animals, np.linspace(-0.25, 0.25, max(len(animals), 1)), strict=False)
    )
    for ax, detector in zip(axes.flat, detectors, strict=False):
        rows = rows_of_all[rows_of_all.detector == detector]
        color = detector_color(detector)
        for animal, values in rows.groupby("animal"):
            x = values[category].cat.codes.to_numpy() + offsets[animal]
            ax.vlines(
                x, values.evidence_dll_q25, values.evidence_dll_q75, color=color, lw=0.8
            )
            ax.plot(
                x,
                values.evidence_dll_median,
                markers[animal],
                ms=2.5,
                color=color,
                linestyle="none",
                label=animal,
            )
        ax.set_title(report_inputs.label(detector), fontsize=7)
        ax.axhline(0, color="0.8", lw=0.5, zorder=0)
        ax.tick_params(labelsize=6)
    for ax in list(axes.flat)[len(detectors) :]:
        ax.axis("off")
    for index, ax in enumerate(axes.flat[: len(detectors)]):
        # the lowest panel of each column carries the bins
        if index + n_cols >= len(detectors):
            ax.xaxis.set_tick_params(labelbottom=True)
            ax.set_xticks(
                range(len(labels)), labels, rotation=45, ha="right", fontsize=6
            )
    if not detectors:
        _no_data(axes[0, 0])
    fig.supylabel("evidence_dll", fontsize=7)
    fig.supxlabel(xlabel, fontsize=7)
    fig.legend(
        handles=[
            plt.Line2D([], [], marker=markers[a], color="0.3", ls="none", ms=3, label=a)
            for a in animals
        ],
        loc="outside right center",
        ncol=1,
        fontsize=6,
        frameon=False,
    )
    return fig
