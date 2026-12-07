"""The event figures' panels of signals around event starts: Figure 2g (ripple
power, MUA, theta and speed around event starts, :func:`draw_triggered`),
Supplementary Figure S2b (MUA around No-Spike starts, :func:`draw_no_spike_mua`)
and k (Figure 2g's traces per animal, :func:`draw_event_traces`), and
Supplementary Figure S3i and j (slow and fast gamma power around each kind's
event starts, with each band's quiet-rest and running levels,
:func:`draw_gamma`).

The curves are ``triggered_analysis.stored_triggered_curves`` of the stored
windows and the levels ``event_statistics.reference_medians``; nothing is
computed here.
"""

from __future__ import annotations

from collections.abc import Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.ticker import MaxNLocator

from continuum_swr_replay.analysis.event_properties.gamma_power import GAMMA_BANDS
from continuum_swr_replay.analysis.event_properties.triggered_analysis import (
    TRIGGERED_SIGNALS,
    WINDOW_KINDS,
)
from continuum_swr_replay.parameters import DEFAULT_IMMOBILITY_THRESHOLD_CM_PER_SEC
from continuum_swr_replay.visualization.palettes import (
    COLORS,
    EVENT_KINDS,
    REFERENCE_COLOR,
    SIGNAL_LABELS,
    readable_text_color,
)
from continuum_swr_replay.visualization.publication_style import (
    SMALL_SIZE,
)

# Each gamma panel: (band, title).
SIGNALS = tuple(
    (band, f"{name} gamma ({low:.0f}–{high:.0f} Hz)")
    for name, (band, (low, high)) in zip(
        ("Slow", "Fast"), GAMMA_BANDS.items(), strict=True
    )
)


def draw_gamma(axes, curves: dict, levels: pd.DataFrame) -> None:
    """Each band's power around event starts, each kind (``axes``: one per
    band), as Figure 2g draws ripple power and theta: the line is the mean over
    animals of each animal's median (the median over its epochs of each
    epoch's median over its events), the band the same of the quartiles
    (``curves``: ``triggered_analysis.stored_triggered_curves`` of the stored
    gamma windows). The dashed lines
    are the band's level in quiet rest (gray) and while running (black),
    each animal's median over its epochs, then the mean over animals
    (``levels``: ``event_statistics.reference_medians``)."""
    for ax, (band, title) in zip(axes, SIGNALS, strict=True):
        curve = curves[f"{band}_z"]
        t_ms = 1000 * np.asarray(curve["time"])
        for kind, is_swr in WINDOW_KINDS.items():
            color = EVENT_KINDS[is_swr][1]
            ax.fill_between(
                t_ms, curve[f"{kind}_q25"], curve[f"{kind}_q75"], color=color,
                alpha=0.25, lw=0,
            )  # fmt: skip
            ax.plot(t_ms, curve[f"{kind}_median"], color=color, lw=1.0)
        for regime, color in (("rest", REFERENCE_COLOR), ("running", "k")):
            ax.axhline(levels.loc[band, regime], color=color, lw=0.6, ls="--", zorder=3)
        ax.axvline(0, color="k", lw=0.5, ls=":")
        ax.set_xlim(t_ms[0], t_ms[-1])
        ax.set_xticks([-100, 0, 100])
        ax.set_xlabel("Time from event start (ms)")
        ax.set_title(title, fontsize=SMALL_SIZE)
    axes[0].set_ylabel("Power (z)")


C_REFERENCE = REFERENCE_COLOR
"""A reference level (panels j and k's zeros, panel g's between-events level): a neutral
gray, not the No-Spike state's."""


def draw_triggered(
    axes: Sequence[Axes], curves: dict, rest: pd.DataFrame, center: float
) -> None:
    """Panel g: ripple power, MUA, theta and head speed around event starts, in
    two rows of two strips (ripple and MUA above theta and speed).

    Every row is animal-balanced: the line is the mean over animals of each
    animal's median (the median over its epochs of each epoch's median over its
    events), the band the same of the quartiles
    (``triggered_analysis.animal_balanced_quartiles``), so
    the spread over events is seen, not only the center: ripple and MUA rise
    at the start, theta stays at
    its level between events, far below running, and the animal is still. The
    dashed "between events" line is each epoch's median in immobile bins
    outside every non-local, SWR and MUA event, each animal's median over its
    epochs, then the mean over animals (``reference_medians``). ``center`` is
    the middle of the panel in the left column's axes coordinates, where the
    legend and the x label are centered (the script's layout).
    """
    ax_rip, ax_mua, ax_theta, ax_speed = axes
    groups = [(key, *EVENT_KINDS[is_swr][::-1]) for key, is_swr in WINDOW_KINDS.items()]
    for ax, signal in (
        (ax_rip, "SWR_zscore"),
        (ax_mua, "MUA_zscore"),
        (ax_theta, "theta_power_zscore"),
        (ax_speed, "head_speed"),
    ):
        curve = curves[signal]
        t_ms = 1000 * np.asarray(curve["time"])
        for key, color, name in groups:
            ax.fill_between(
                t_ms, curve[f"{key}_q25"], curve[f"{key}_q75"], color=color,
                alpha=0.25, lw=0,
            )  # fmt: skip
            ax.plot(t_ms, curve[f"{key}_median"], color=color, lw=1.0, label=name)
    for ax, signal, word in (
        (ax_rip, "SWR_zscore", "ripple"),
        (ax_mua, "MUA_zscore", "mua"),
    ):
        curve = curves[signal]
        ax.axhline(rest.loc[word, "rest"], color=C_REFERENCE, lw=0.6, ls="--", zorder=3)
        low = min(np.nanmin(curve[f"{key}_q25"]) for key, _, _ in groups)
        top = max(np.nanmax(curve[f"{key}_q75"]) for key, _, _ in groups)
        ax.set_ylim(min(low, rest.loc[word, "rest"]) - 0.3, top + 1.2)
    ax_theta.axhline(
        rest.loc["theta", "rest"], color=C_REFERENCE, lw=0.6, ls="--", zorder=3
    )
    ax_theta.axhline(rest.loc["theta", "running"], color="k", lw=0.6, ls="--")
    ax_theta.text(
        t_ms[-1] - 5, rest.loc["theta", "running"], "running", ha="right",
        va="bottom", fontsize=SMALL_SIZE,
    )  # fmt: skip
    ax_theta.set_ylim(None, rest.loc["theta", "running"] + 1.3)
    ax_speed.axhline(DEFAULT_IMMOBILITY_THRESHOLD_CM_PER_SEC, color="k", lw=0.6, ls=":")
    ax_speed.set_ylim(0, 1.6 * DEFAULT_IMMOBILITY_THRESHOLD_CM_PER_SEC)
    ax_speed.set_yticks([0, DEFAULT_IMMOBILITY_THRESHOLD_CM_PER_SEC])
    for ax, label in zip(
        axes, (SIGNAL_LABELS[signal] for signal in TRIGGERED_SIGNALS), strict=True
    ):
        ax.axvline(0, color="k", lw=0.5, ls=":")
        ax.set_xlim(t_ms[0], t_ms[-1])
        # on white, so that the event-start line does not run through the name
        ax.text(
            0.03, 1.0, label, transform=ax.transAxes, ha="left", va="top",
            fontsize=SMALL_SIZE, zorder=5,
            bbox={"fc": "white", "ec": "none", "pad": 0.4},
        )  # fmt: skip
    for ax in (ax_rip, ax_mua):
        ax.tick_params(labelbottom=False)
    ax_speed.set_xticks([-100, 0, 100])
    # the dashed line named just above the axes, centered and narrower than
    # them, so that it stays clear of the row's panel letters; the two event
    # classes are named once, above the figure (``draw_kind_legend``)
    ax_rip.legend(
        [plt.Line2D([], [], color=C_REFERENCE, ls="--", lw=0.6)],
        ["between events"], frameon=False, loc="lower center", handlelength=0.8,
        handletextpad=0.4, borderaxespad=0.5, borderpad=0.0,
        bbox_to_anchor=(center, 1.0),
    )  # fmt: skip
    # one label under the two columns, centered between them
    ax_theta.set_xlabel("Time from event start (ms)", x=center)


NO_SPIKE_COLOR = COLORS["No-Spike"]


def draw_no_spike_mua(ax: Axes, trace: dict) -> None:
    """The No-Spike panel: MUA around No-Spike starts (``trace``:
    ``events_figure_inputs.read_traces``' ``no_spike_mua``), the animal-balanced median
    with its band as Figure 2g draws its rows, a dotted line at the start and a
    dashed line at the MUA level of immobile time outside the periods. A period
    is the non-local events' rule applied to the No-Spike state
    (``no_spike_periods.no_spike_periods``). The decoder enters the No-Spike
    state when the decoded tetrodes fall silent, so the fall in their MUA
    describes the state and is not a test of it."""
    t_ms = 1000 * np.asarray(trace["time"])
    ax.fill_between(
        t_ms, trace["q25"], trace["q75"], color=NO_SPIKE_COLOR, alpha=0.4, lw=0
    )
    ax.plot(t_ms, trace["median"], color=readable_text_color(NO_SPIKE_COLOR), lw=1.0)
    ax.axhline(trace["level"], color=REFERENCE_COLOR, lw=0.6, ls="--", zorder=3)
    # the level's name stands 2 pt above its line, not on it
    ax.annotate(
        "other times", (t_ms[-1], trace["level"]), xytext=(0, 2),
        textcoords="offset points", ha="right", va="bottom",
        fontsize=SMALL_SIZE, color=REFERENCE_COLOR,
    )  # fmt: skip
    ax.axvline(0, color="k", lw=0.5, ls=":")
    ax.set_xlim(t_ms[0], t_ms[-1])
    ax.set_xlabel("Time from No-Spike\nstart (ms)")
    ax.set_ylabel("MUA (z)")
    ax.set_title("No-Spike state", fontsize=SMALL_SIZE, pad=3)


def draw_event_traces(axes: Sequence[Axes], traces: dict) -> None:
    """The traces panel: Figure 2g's signals around event starts, one axis per
    signal, a thin line per animal and class (each animal's median over its
    epochs of each epoch's median over its events, ``traces``:
    ``events_figure_inputs.read_traces``' ``event_traces``), the
    classes in Figure 2g's colors and named past the last axis, a dotted line
    at the start."""
    t_ms = 1000 * np.asarray(traces["time"])
    for ax, signal in zip(axes, TRIGGERED_SIGNALS, strict=True):
        for kind, is_swr in WINDOW_KINDS.items():
            color = EVENT_KINDS[is_swr][1]
            ax.plot(t_ms, traces[kind][signal].to_numpy(), color=color, lw=0.5)
        ax.axvline(0, color="k", lw=0.5, ls=":")
        ax.set_xlim(t_ms[0], t_ms[-1])
        ax.set_xticks([-100, 0, 100])
        ax.set_title(SIGNAL_LABELS[signal], fontsize=SMALL_SIZE, pad=3)
        # at least three ticks inside the lines' range, so that the highest
        # line can be read
        ax.yaxis.set_major_locator(MaxNLocator(3, min_n_ticks=3))
    # the classes named past the last axis, clear of the lines
    for k, is_swr in enumerate(WINDOW_KINDS.values()):
        name, color = EVENT_KINDS[is_swr]
        axes[-1].text(
            1.08, 0.75 - 0.2 * k, name, transform=axes[-1].transAxes, ha="left",
            va="top", fontsize=SMALL_SIZE, color=readable_text_color(color),
        )  # fmt: skip
    axes[0].set_ylabel("Animals'\nmedians")
    for ax in axes:
        ax.set_xlabel("")
    axes[len(axes) // 2].set_xlabel("Time from event start (ms)", loc="left")
