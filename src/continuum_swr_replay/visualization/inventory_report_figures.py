"""The inventory comparison report's figures, drawn from its tables.

:func:`draw_figures` draws every figure of
``analysis.detector_comparison.inventory_report.FIGURE_CAPTIONS`` from the
tables ``inventory_report.report_tables`` returns and the run's own tables;
``scripts/detector_comparison/report_inventory_comparison.py`` calls it.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
import pandas as pd

from continuum_swr_replay.analysis.detector_comparison import report_inputs
from continuum_swr_replay.analysis.detector_comparison.populations import (
    compared_events,
)
from continuum_swr_replay.analysis.detector_comparison.report_inputs import PENDING


def _footnote(fig: plt.Figure, run_id: str) -> None:
    """The pending note and the run, below the panels."""
    fig.get_layout_engine().set(rect=(0, 0.07, 1, 0.93))
    fig.text(
        0.01, 0.01, f"† {PENDING}\ninventory run {run_id}", fontsize=6, va="bottom"
    )


def _log_bins() -> np.ndarray:
    return np.logspace(-3, 1, 41)


def _clipped(values: pd.Series, bins: np.ndarray) -> np.ndarray:
    finite = values.to_numpy(dtype=np.float64)
    return np.clip(finite[np.isfinite(finite)], bins[0], bins[-1])


def _heatmap_panels(n_animals: int, width: float) -> tuple[plt.Figure, np.ndarray]:
    return plt.subplots(
        1,
        max(n_animals, 1),
        figsize=(max(width * n_animals, 3.6), width + 0.9),
        squeeze=False,
        constrained_layout=True,
    )


def draw_figures(
    out: Mapping[str, pd.DataFrame],
    tables: Mapping[str, pd.DataFrame],
    roster: Sequence[str],
    figure_dir: Path,
    run_id: str,
) -> list[Path]:
    """Every figure of :data:`FIGURE_CAPTIONS`, written to ``figure_dir``."""
    cmap = plt.get_cmap("viridis").copy()
    cmap.set_bad("0.85")
    paths = []

    def save(fig: plt.Figure, name: str) -> None:
        _footnote(fig, run_id)
        path = figure_dir / name
        fig.savefig(path, dpi=300)
        plt.close(fig)
        paths.append(path)

    # native durations
    compared = compared_events(tables["inventory"])
    bins = _log_bins()
    n_rows = -(-len(roster) // 3)
    fig, axes = plt.subplots(
        n_rows,
        3,
        figsize=(7.2, 1.7 * n_rows + 0.4),
        sharex=True,
        constrained_layout=True,
    )
    for ax, detector in zip(axes.flat, roster, strict=False):
        events = compared[compared.detector == detector]
        if events.empty:
            ax.text(
                0.5, 0.5, "no events", ha="center", transform=ax.transAxes, fontsize=6
            )
        for column, color, style in (
            ("interval_span_s", "C0", "-"),
            ("native_duration_s", "C1", "--"),
        ):
            if events.empty:
                continue
            ax.hist(
                _clipped(events[column], bins),
                bins=bins,
                histtype="step",
                color=color,
                linestyle=style,
                label=column,
            )
        ax.set_xscale("log")
        ax.set_title(f"{report_inputs.label(detector)} (n = {len(events)})", fontsize=7)
        ax.tick_params(labelsize=6)
    for ax in list(axes.flat)[len(roster) :]:
        ax.axis("off")
    axes.flat[0].legend(
        handles=[
            plt.Line2D([], [], color="C0", label="interval_span_s"),
            plt.Line2D([], [], color="C1", linestyle="--", label="native_duration_s"),
        ],
        fontsize=6,
        frameon=False,
    )
    fig.supxlabel("duration (s)", fontsize=7)
    fig.supylabel("events", fontsize=7)
    save(fig, "native_durations.png")

    # directional agreement
    directional = out["directional_by_animal"]
    animals = sorted(directional.animal.unique())
    fig, axes = _heatmap_panels(len(animals), 3.0)
    image = None
    for ax, animal in zip(axes[0], animals, strict=False):
        grid = (
            directional[directional.animal == animal]
            .pivot(
                index="source_detector",
                columns="target_detector",
                values="proportion_matched",
            )
            .reindex(index=list(roster), columns=list(roster))
        )
        image = ax.imshow(grid.to_numpy(np.float64), vmin=0, vmax=1, cmap=cmap)
        ax.set_xticks(
            range(len(roster)),
            [report_inputs.label(d) for d in roster],
            rotation=90,
            fontsize=6,
        )
        ax.set_yticks(
            range(len(roster)), [report_inputs.label(d) for d in roster], fontsize=6
        )
        ax.set_xlabel("target", fontsize=7)
        ax.set_ylabel("source", fontsize=7)
        ax.set_title(animal, fontsize=8)
    if image is None:
        axes[0, 0].text(0.5, 0.5, "no directional rows", ha="center", fontsize=7)
    else:
        bar = fig.colorbar(image, ax=axes[0], shrink=0.8)
        bar.set_label("proportion of eligible source events matched", fontsize=7)
        bar.ax.tick_params(labelsize=6)
    save(fig, "directional_agreement.png")

    # overlap distributions
    pairs = tables["pairs"]
    groups = list(pairs.groupby(["detector_a", "detector_b"]))
    fig, axes = plt.subplots(
        1,
        2,
        figsize=(7.2, 0.16 * max(len(groups), 4) + 0.9),
        sharey=True,
        constrained_layout=True,
    )
    for ax, column, scale in (
        (axes[0], "intersection_s", "log"),
        (axes[1], "iou", "linear"),
    ):
        for y, (_pair, rows) in enumerate(groups):
            low, mid, high = rows[column].quantile([0.1, 0.5, 0.9])
            ax.hlines(y, low, high, color="0.4", lw=1)
            ax.plot(mid, y, "o", color="k", ms=2.5)
        ax.set_xscale(scale)
        if scale == "log":
            ax.xaxis.set_major_locator(
                matplotlib.ticker.FixedLocator(
                    [0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1, 2, 5]
                )
            )
            ax.xaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%g"))
            ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.set_xlabel(column, fontsize=7)
        ax.tick_params(which="both", labelsize=6)
    axes[0].set_yticks(
        range(len(groups)),
        [
            f"{report_inputs.label(a)} + {report_inputs.label(b)} (n = {len(rows)})"
            for (a, b), rows in groups
        ],
    )
    axes[0].invert_yaxis()
    if not groups:
        axes[0].text(
            0.5, 0.5, "no overlapping pairs", transform=axes[0].transAxes, fontsize=7
        )
    save(fig, "overlap_distributions.png")

    # SWR matrix
    matrix = out["swr_matrix_by_animal"]
    cohorts = list(dict.fromkeys(matrix.cohort))
    definitions = list(dict.fromkeys(tables["swr_matrix"].swr_definition))
    animals = sorted(matrix.animal.unique())
    fig, axes = _heatmap_panels(len(animals), 2.4)
    image = None
    for ax, animal in zip(axes[0], animals, strict=False):
        rows = matrix[matrix.animal == animal].set_index(["cohort", "swr_definition"])
        grid = np.full((len(cohorts), len(definitions)), np.nan)
        for i, cohort in enumerate(cohorts):
            for j, definition in enumerate(definitions):
                if (cohort, definition) not in rows.index:
                    continue
                row = rows.loc[(cohort, definition)]
                grid[i, j] = row.non_swr_fraction
                ax.text(
                    j,
                    i,
                    f"{row.non_swr_fraction:.2f}",
                    ha="center",
                    va="center",
                    fontsize=5,
                    color="k" if row.non_swr_fraction > 0.6 else "w",
                )
        image = ax.imshow(grid, vmin=0, vmax=1, cmap=cmap)
        ax.set_xticks(range(len(definitions)), definitions, rotation=90, fontsize=6)
        ax.set_yticks(
            range(len(cohorts)), [report_inputs.label(c) for c in cohorts], fontsize=6
        )
        ax.set_title(animal, fontsize=8)
    if image is None:
        axes[0, 0].text(0.5, 0.5, "no matrix rows", ha="center", fontsize=7)
    else:
        bar = fig.colorbar(image, ax=axes[0], shrink=0.8)
        bar.set_label("non_swr_fraction", fontsize=7)
        bar.ax.tick_params(labelsize=6)
    save(fig, "swr_matrix.png")

    # components
    components = tables["components"]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.4), constrained_layout=True)
    largest = int(components.n_events.max()) if len(components) else 1
    axes[0].hist(components.n_events, bins=np.arange(0.5, largest + 1.5), color="0.4")
    if len(components):
        axes[0].set_yscale("log")
    axes[0].xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
    axes[0].set_xlabel("events per component", fontsize=7)
    axes[1].hist(_clipped(components.span_s, bins), bins=bins, color="0.4")
    axes[1].set_xscale("log")
    axes[1].set_xlabel("component span (s)", fontsize=7)
    for ax in axes:
        ax.set_ylabel("components", fontsize=7)
        ax.tick_params(labelsize=6)
    fig.suptitle(
        f"{len(components)} components over the eight without memoryless_criteria†",
        fontsize=8,
    )
    save(fig, "components.png")
    return paths
