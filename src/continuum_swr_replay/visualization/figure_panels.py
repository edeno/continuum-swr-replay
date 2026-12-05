"""Reusable panel-level plotting functions for composite figures.

These functions plot individual figure panels and can accept a matplotlib Axes
object for embedding in composite layouts. When called without an ``ax``
argument, they create a standalone figure.
"""

from __future__ import annotations

import logging
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from continuum_swr_replay.analysis.constants import BINS_DURATION_MS
from continuum_swr_replay.analysis.decode_quality.quality_metrics import (
    calibration_curve_statistics,
    compute_calibration_curve,
    session_state_fractions,
    state_fraction_statistics,
)
from continuum_swr_replay.analysis.event_properties.event_analysis import (
    get_event_durations_ms,
    get_event_start_end_times,
)
from continuum_swr_replay.analysis.event_properties.triggered_analysis import (
    compute_triggered_average_curves,
)
from continuum_swr_replay.parameters import DEFAULT_NON_LOCAL_THRESHOLD
from continuum_swr_replay.visualization.figure_utilities import (
    PANEL_SINGLE,
    get_figure_size,
    save_figure,
)
from continuum_swr_replay.visualization.palettes import COLORS


def plot_event_duration_distribution(
    event_types: dict,
    output_dir: Path | None = None,
    figure_name: str | None = None,
    formats: list[str] | None = None,
    dpi: int = 300,
    ax: plt.Axes | None = None,
) -> None:
    """Plot event duration distribution comparing all vs no-SWR overlap.

    Parameters
    ----------
    event_types : dict
        Dictionary of event type DataFrames.
    output_dir, figure_name, formats, dpi :
        Standalone-mode save parameters (ignored when ``ax`` is provided).
    ax : matplotlib Axes, optional
        Axes to plot on. If None, creates standalone figure.

    """
    standalone = ax is None
    if standalone:
        fig, ax = plt.subplots(figsize=PANEL_SINGLE)

    for event_type in (
        "non_local_event_immobile",
        "non_local_event_immobile_no_overlap_SWR_event",
    ):
        event_times = get_event_start_end_times(
            event_types[event_type], event_col="non_local_event"
        )
        duration = get_event_durations_ms(event_times)

        color = (
            COLORS["No SWR"]
            if event_type == "non_local_event_immobile_no_overlap_SWR_event"
            else COLORS["All Events"]
        )
        label = "No SWR Overlap" if "no_overlap" in event_type else "All Events"
        ax.hist(
            duration,
            bins=BINS_DURATION_MS,
            color=color,
            alpha=0.7,
            edgecolor="none",
            density=True,
            label=label,
        )

    ax.set_xlabel("Event Duration (ms)")
    ax.set_ylabel("Density")
    ax.legend()

    if standalone:
        sns.despine(ax=ax)
        plt.tight_layout()
        if figure_name is not None:
            save_figure(fig, figure_name, base_dir=output_dir, dpi=dpi, formats=formats)
            logging.info(f"Saved: {figure_name}")
        plt.close(fig)


def plot_triggered_averages(
    data_over_time: pd.DataFrame,
    event_types: dict,
    output_dir: Path | None = None,
    figure_name: str | None = None,
    time_col: str = "start_time",
    formats: list[str] | None = None,
    dpi: int = 300,
    axes: list[plt.Axes] | None = None,
    signals: list[str] | None = None,
    precomputed: dict | None = None,
) -> None:
    """Plot event-triggered averages of physiological signals.

    Parameters
    ----------
    data_over_time : pd.DataFrame
        Full dataset.
    event_types : dict
        Dictionary of event type DataFrames.
    output_dir, figure_name, formats, dpi :
        Standalone-mode save parameters (ignored when ``axes`` is provided).
    time_col : str
        Column to use for alignment ('start_time' or 'end_time').
    axes : list of matplotlib Axes, optional
        Axes to draw on, one per signal in ``signals`` (in order). If
        None, a standalone figure is created with one row per signal.
    signals : list of str, optional
        Which signal columns to plot, in order top-to-bottom. Defaults
        to the full four-signal stack used in the original Figure 2
        design. For the current (reduced) Figure 2, pass
        ``["Non-Local_prob", "SWR_zscore"]``.
    precomputed : dict, optional
        Output of :func:`compute_triggered_average_curves`. When given,
        the per-event windowing is skipped and the curves are plotted
        directly from this dict (so ``data_over_time`` is unused). Lets a
        caller cache the small reduced product instead of the full
        dataset. Must cover every signal in ``signals``.

    """
    if signals is None:
        signal_types = [
            "Non-Local_prob",
            "theta_power_zscore",
            "MUA_zscore",
            "SWR_zscore",
        ]
    else:
        signal_types = list(signals)

    if precomputed is None:
        curves = compute_triggered_average_curves(
            data_over_time,
            event_types,
            signal_types,
            time_col=time_col,
        )
    else:
        curves = precomputed

    standalone = axes is None
    n_signals = len(signal_types)
    if standalone:
        fig, axes = plt.subplots(
            nrows=n_signals,
            ncols=1,
            figsize=get_figure_size(n_signals, 1),
            sharex=True,
            constrained_layout=True,
        )
        axes = list(axes.flatten())

    for i, (ax, signal_type) in enumerate(zip(axes, signal_types, strict=True)):
        curve = curves[signal_type]
        time = curve["time"]
        no_overlap_mean = curve["no_overlap_mean"]
        overlap_mean = curve["overlap_mean"]
        no_overlap_sem = curve["no_overlap_sem"]
        overlap_sem = curve["overlap_sem"]

        ax.fill_between(
            time,
            no_overlap_mean - no_overlap_sem,
            no_overlap_mean + no_overlap_sem,
            color=COLORS["No SWR"],
            alpha=0.3,
        )
        ax.fill_between(
            time,
            overlap_mean - overlap_sem,
            overlap_mean + overlap_sem,
            color=COLORS["SWR"],
            alpha=0.3,
        )

        ax.plot(
            time,
            no_overlap_mean,
            label="non-SWR non-local",
            color=COLORS["No SWR"],
        )
        ax.plot(
            time,
            overlap_mean,
            label="SWR-coincident non-local",
            color=COLORS["SWR"],
        )

        if signal_type.endswith("_zscore"):
            name = signal_type.replace("_zscore", "").replace("_", " ").title()
            if name == "Theta Power":
                name = "Theta"
            ax.set_ylabel(f"{name}\nZ-score")
            ax.axhline(
                2.0, color="lightgray", linestyle="--", alpha=0.5, linewidth=0.75
            )
        elif signal_type == "Non-Local_prob":
            ax.set_ylabel("Non-Local\nProb.")
            ax.axhline(
                DEFAULT_NON_LOCAL_THRESHOLD,
                color="lightgray",
                linestyle="--",
                alpha=0.5,
                linewidth=0.75,
            )
            ax.set_ylim(0.0, 1.0)

        ax.axvline(0.0, color="lightgray", linestyle="--", alpha=0.5, linewidth=0.75)
        ax.axhline(0.0, color="lightgray", linestyle="--", alpha=0.5, linewidth=0.75)

        if i == 0:
            ax.legend(loc="upper right")

    axes[-1].set_xlabel("Time from Event (s)")
    axes[-1].set_xlim(-1.0, 1.0)

    if standalone:
        if figure_name is not None:
            save_figure(fig, figure_name, base_dir=output_dir, dpi=dpi, formats=formats)
            logging.info(f"Saved: {figure_name}")
        plt.close(fig)


def plot_calibration_curve(
    data_over_time: pd.DataFrame,
    ax: plt.Axes | None = None,
) -> None:
    """Plot decoding error vs. local probability (calibration curve).

    Shows that higher decoder confidence corresponds to lower decoding error,
    pooled across all sessions with per-session variability.

    Parameters
    ----------
    data_over_time : pd.DataFrame
        Aggregated ``data_over_time`` DataFrame.
    ax : matplotlib Axes, optional
        Axes to plot on. If None, creates standalone figure.

    """
    standalone = ax is None
    if standalone:
        fig, ax = plt.subplots(figsize=PANEL_SINGLE)

    curve = calibration_curve_statistics(compute_calibration_curve(data_over_time))

    ax.fill_between(
        curve.index,
        curve["q25"].values,
        curve["q75"].values,
        color=COLORS["Local"],
        alpha=0.3,
    )
    ax.plot(
        curve.index,
        curve["median"].values,
        color=COLORS["Local"],
        linewidth=1.5,
        marker="o",
        markersize=3,
    )

    ax.set_xlabel("Local Probability")
    ax.set_ylabel("Median Error (cm)")
    ax.set_xlim(0, 1)
    sns.despine(ax=ax)

    if standalone:
        plt.tight_layout()


def plot_state_fractions_by_movement(
    data_over_time: pd.DataFrame,
    ax: plt.Axes | None = None,
) -> None:
    """Plot state fractions during movement vs. immobility.

    Shows stacked bars of decoder state fractions for moving and immobile
    periods, demonstrating that the model assigns mostly local during movement.
    The fractions are
    :func:`~continuum_swr_replay.analysis.decode_quality.quality_metrics.state_fraction_statistics`'s
    over :func:`~continuum_swr_replay.analysis.decode_quality.quality_metrics.session_state_fractions`:
    each session's mean state probability, each animal's mean over its
    sessions, then the mean over animals, as the
    events summary reports them.

    Parameters
    ----------
    data_over_time : pd.DataFrame
        Aggregated ``data_over_time`` DataFrame, with ``in_excluded_time``.
        Bins in excluded time are left out of both bars.
    ax : matplotlib Axes, optional
        Axes to plot on. If None, creates standalone figure.

    """
    standalone = ax is None
    if standalone:
        fig, ax = plt.subplots(figsize=PANEL_SINGLE)

    fractions = state_fraction_statistics(session_state_fractions(data_over_time))
    moving_fracs = list(fractions.loc["moving"])
    immobile_fracs = list(fractions.loc["immobile"])

    state_labels = [
        "Local",
        "No-Spike",
        "Non-Local\nContinuous",
        "Non-Local\nFragmented",
    ]
    # Colors consistent with Figure 1: WONG[5]=Blue, Gray, WONG[1]=Orange, WONG[6]=Vermillion
    state_colors = [
        COLORS["Local"],
        COLORS["No-Spike"],
        "#E69F00",  # WONG[1] Orange — Non-Local Continuous
        "#D55E00",  # WONG[6] Vermillion — Non-Local Fragmented
    ]

    x = np.arange(2)
    width = 0.6

    bottom_moving = 0.0
    bottom_immobile = 0.0
    for i, (label, color) in enumerate(zip(state_labels, state_colors, strict=True)):
        ax.bar(
            x[0],
            moving_fracs[i],
            width,
            bottom=bottom_moving,
            color=color,
            alpha=0.7,
            label=label,
        )
        ax.bar(
            x[1],
            immobile_fracs[i],
            width,
            bottom=bottom_immobile,
            color=color,
            alpha=0.7,
        )
        bottom_moving += moving_fracs[i]
        bottom_immobile += immobile_fracs[i]

    ax.set_xticks(x)
    ax.set_xticklabels(["Moving", "Immobile"])
    ax.set_ylabel("State Fraction")
    ax.set_ylim(0, 1)
    ax.legend(
        loc="upper left",
        bbox_to_anchor=(1.02, 1),
        fontsize=5,
        frameon=False,
    )
    sns.despine(ax=ax)

    if standalone:
        plt.tight_layout()
