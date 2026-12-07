"""The one-class-or-two run's diagnostic figures, drawn into its output folder.

``scripts/event_properties/measure_ripple_class_structure.py analyze`` saves
them under ``ripple_class_structure/figures/``: the events' ripple power by
label with the Kay threshold (:func:`plot_distributions`), a property's binned
means against ripple power by label (:func:`plot_property`) and the ripple trace
around spot-check events (:func:`plot_spot_checks`). The method is
``analysis.event_properties.class_or_continuum``'s. They are not paper figures.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from continuum_swr_replay.analysis.event_properties import (
    class_or_continuum as cc,
)
from continuum_swr_replay.visualization.palettes import COLORS


def plot_distributions(
    events: pd.DataFrame, distribution: pd.DataFrame, path: Path
) -> None:
    animals = sorted(events.animal.unique())
    fig, axes = plt.subplots(
        len(cc.RIPPLE_POWERS),
        len(animals),
        figsize=(3.0 * len(animals), 2.4 * len(cc.RIPPLE_POWERS)),
    )
    for i, (word, column) in enumerate(cc.RIPPLE_POWERS.items()):
        for j, animal in enumerate(animals):
            ax = axes[i, j]
            frame = events[(events.animal == animal) & np.isfinite(events[column])]
            x = frame[column]
            hi = np.quantile(x, 0.99)
            lo = min(np.quantile(x, 0.001), -1.0)
            bins = np.linspace(lo, hi, 80)
            ax.hist(
                [x[~frame.is_swr], x[frame.is_swr]],
                bins=bins,
                stacked=True,
                color=[COLORS["No SWR"], COLORS["SWR"]],
                label=["non-SWR", "SWR"],
            )
            ax.axvline(cc.KAY_ZSCORE_THRESHOLD, color="k", lw=1, ls="--")
            row = distribution[
                (distribution.animal == animal) & (distribution.power == word)
            ].iloc[0]
            ax.set_title(
                f"{animal}: dip p={row.dip_p:.2g}, modes={row.n_modes}", fontsize=8
            )
            ax.set_xlabel(f"ripple {word} (z)", fontsize=8)
            ax.tick_params(labelsize=7)
            if j == 0:
                ax.set_ylabel("events", fontsize=8)
    axes[0, 0].legend(fontsize=7, frameon=False)
    fig.suptitle("Event ripple power; dashed: Kay threshold (2 z)", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_property(events: pd.DataFrame, word: str, window: float, path: Path) -> None:
    """Binned means of the property against ripple power, by label, per animal."""
    animals = sorted(events.animal.unique())
    fig, axes = plt.subplots(3, len(animals), figsize=(3.0 * len(animals), 7.2))
    for i, power in enumerate(cc.RIPPLE_POWERS):
        for j, animal in enumerate(animals):
            ax = axes[i, j]
            frame = cc.property_frame(events[events.animal == animal], word)
            keep, label, low, high = cc.design_rows(frame, power, window)
            x = frame[cc.RIPPLE_POWERS[power]]
            span = (
                (low - 1.0, high + 1.0)
                if power != "criterion"
                else (low - 0.5, high + 0.5)
            )
            in_view = (x >= span[0]) & (x <= span[1])
            edges = np.quantile(x[in_view], np.linspace(0, 1, 21))
            for is_swr, name in ((False, "Non-Local"), (True, "SWR")):
                rows = frame[in_view & (frame.is_swr == is_swr)]
                bins = pd.cut(
                    rows[cc.RIPPLE_POWERS[power]], np.unique(edges), include_lowest=True
                )
                stats = rows.groupby(bins, observed=True).y.agg(["mean", "sem", "size"])
                stats = stats[stats["size"] >= 20]
                centers = [b.mid for b in stats.index]
                ax.errorbar(
                    centers,
                    stats["mean"],
                    yerr=stats["sem"],
                    color=COLORS[name],
                    marker="o",
                    ms=3,
                    lw=1,
                    label="SWR" if is_swr else "non-SWR",
                )
            ax.axvline(cc.KAY_ZSCORE_THRESHOLD, color="k", lw=1, ls="--")
            ax.axvspan(low, high, color="0.9", zorder=-1)
            ax.set_title(animal, fontsize=8)
            ax.set_xlabel(f"ripple {power} (z)", fontsize=8)
            ax.tick_params(labelsize=7)
            if j == 0:
                ax.set_ylabel(cc.STEP_PROPERTIES[word][0], fontsize=8)
    axes[0, 0].legend(fontsize=7, frameon=False)
    fig.suptitle(
        f"{cc.STEP_PROPERTIES[word][0]} by ripple power and label; gray: rows compared; "
        "dashed: Kay threshold",
        fontsize=9,
    )
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_spot_checks(
    spots: pd.DataFrame,
    windows: dict[tuple[str, str], tuple[pd.Series, pd.DataFrame]],
    path: Path,
) -> None:
    """The ripple trace around one spot-check event of each case, in one epoch
    per animal (the epoch holding most picks).

    ``windows`` holds, for each animal and case of
    ``class_or_continuum.SPOT_CHECK_TRACE_CASES`` that has an event, the event
    and its decode frame from 0.15 s before it to 0.15 s after
    (``measure_ripple_class_structure.read_spot_check_windows``); a case without
    one is an empty panel."""
    cases = cc.SPOT_CHECK_TRACE_CASES
    animals = sorted(spots.animal.unique())
    fig, axes = plt.subplots(len(animals), len(cases), figsize=(12, 2.0 * len(animals)))
    for i, animal in enumerate(animals):
        for j, case in enumerate(cases):
            ax = axes[i, j]
            if (animal, case) not in windows:
                ax.axis("off")
                continue
            event, window = windows[animal, case]
            t0 = event.event_start_s
            ax.plot(window.index - t0, window.SWR_zscore, color="k", lw=0.8)
            ax.axhline(cc.KAY_ZSCORE_THRESHOLD, color="k", ls="--", lw=0.6)
            ax.axhline(0, color="0.6", lw=0.5)
            ax.axvspan(0, event.event_end_s - t0, color=COLORS["Non-Local"], alpha=0.3)
            labels = window.SWR_event.to_numpy() > 0
            if labels.any():
                tt = window.index.to_numpy() - t0
                ax.fill_between(
                    tt, -1, 0, where=labels, color=COLORS["SWR"], alpha=0.6, step="mid"
                )
            ax.set_title(
                f"{animal} {case}\npeak {event.ripple_z_max:.1f}, criterion "
                f"{event.ripple_z_criterion:.1f}, is_swr {bool(event.is_swr)}",
                fontsize=7,
            )
            ax.tick_params(labelsize=6)
    fig.suptitle(
        "Ripple z around spot-check events (green: event; orange bar: SWR rows; "
        "dashed: 2 z); time from event start (s)",
        fontsize=8,
    )
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
