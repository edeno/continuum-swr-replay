"""Where the non-local time sits in a signal: Figure 2i (ripple power,
:func:`draw_share_by_power`) and its MUA counterpart on Figure 2's supplement
(:func:`draw_nonlocal_mua`) draw it the same way (:func:`draw_share_by_signal`).

Top, how confident Local time and confident non-local time are spread over the
signal (each class's percent of its time in each signal bin; the mean over
animals, ``shared_statistics.animal_mean``, of each animal's mean over its
epochs, in the class's color), the part
of the non-local curve below the threshold shaded and the share of non-local
time below it written; bottom, the share of immobile bins decoded non-local at
each level, one thin line per animal and their mean in bold. A dashed line at
the threshold on both.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.offsetbox import AnchoredOffsetbox, HPacker, TextArea
from matplotlib.text import Text
from matplotlib.transforms import blended_transform_factory

from continuum_swr_replay.analysis.event_properties.event_statistics import (
    nonlocal_below_threshold_statistics,
)
from continuum_swr_replay.analysis.event_properties.nonlocal_by_signal import (
    DETECTION_LEVELS,
    MUA_LEVEL_Z,
)
from continuum_swr_replay.analysis.shared_statistics import animal_mean
from continuum_swr_replay.visualization.example_event_panels import C_SWR
from continuum_swr_replay.visualization.heldout_gain_panels import REFERENCE_COLOR
from continuum_swr_replay.visualization.palettes import COLORS, readable_text_color
from continuum_swr_replay.visualization.panel_layout import STACKED_YLABEL_Y, shift_text
from continuum_swr_replay.visualization.publication_style import SMALL_SIZE

STATE_STYLES = {
    "local": ("Local", COLORS["Local"]),
    "non_local": ("Non-local", COLORS["Non-Local"]),
}
"""Each state class of the top strip: its name and color."""
STRIP_TITLE = (
    ("Local", "local"),
    ("and", None),
    ("non-local", "non_local"),
    ("time", None),
)
"""The top strip's title, word by word, with the state class whose color a
word takes (the strip's two curves are named there, not on the curves)."""


def draw_strip_title(ax: Axes) -> None:
    """:data:`STRIP_TITLE` centered above ``ax``, each class's name in its color."""
    words = [
        TextArea(
            word,
            textprops={
                "fontsize": SMALL_SIZE,
                "color": "black"
                if state is None
                else readable_text_color(STATE_STYLES[state][1]),
            },
        )
        for word, state in STRIP_TITLE
    ]
    ax.add_artist(
        AnchoredOffsetbox(
            loc="lower center",
            child=HPacker(children=words, pad=0, sep=2, align="baseline"),
            frameon=False,
            pad=0.0,
            borderpad=0.25,
            bbox_to_anchor=(0.5, 1.0),
            bbox_transform=ax.transAxes,
        )
    )


SHADE_COLOR = COLORS["All Events"]
"""The non-local curve's part below the threshold, shaded."""


def draw_share_by_signal(
    ax_spread: Axes,
    ax_share: Axes,
    shares: pd.DataFrame,
    *,
    threshold: float,
    threshold_label: str,
    threshold_color: str,
    xlabel: str,
    below_note: str,
    states: pd.DataFrame,
) -> Text:
    """Where the non-local time sits in a signal, against the Local time.

    Top, confident Local and confident non-local time spread over the signal
    (``states``), each the mean over animals in the class's color, the classes
    named in their colors in the strip's title (:func:`draw_strip_title`), the
    non-local curve's part below ``threshold`` shaded and ``below_note``
    written in the non-local color (the figure's script makes it from
    ``event_statistics.nonlocal_below_threshold_statistics``, which counts the
    bins beyond the axis too). Bottom, the share of immobile bins decoded
    non-local at each level, with ``threshold_label`` beside the threshold's
    line.

    Parameters
    ----------
    ax_spread, ax_share : Axes
    shares : pd.DataFrame
        ``event_statistics.animal_signal_shares`` of the stored per-epoch counts
        (the bottom axis).
    threshold : float
        z; an edge of the signal's bins.
    threshold_label, threshold_color, xlabel : str
    below_note : str
        The share below the threshold, in words.
    states : pd.DataFrame
        ``state_by_signal.state_distribution`` of the signal: ``state``,
        ``animal``, ``signal_low``, ``signal_high`` and ``percent``.

    Returns
    -------
    matplotlib.text.Text
        The ``below_note``, at the top right of the top axis.
    """
    drawn = shares[
        np.isfinite(shares["signal_low"]) & np.isfinite(shares["signal_high"])
    ]
    width = (drawn["signal_high"] - drawn["signal_low"]).iloc[0]
    percent = drawn.assign(percent=100 * drawn["share"])
    by_animal = percent.pivot(index="signal_low", columns="animal", values="percent")
    center = by_animal.index + width / 2
    ax_share.plot(center, by_animal.to_numpy(), color="k", lw=0.5, alpha=0.5)
    ax_share.plot(
        center, animal_mean(percent, "signal_low", "percent"), color="k", lw=1.0
    )
    finite = states[
        np.isfinite(states["signal_low"]) & np.isfinite(states["signal_high"])
    ]
    for state, (_, color) in STATE_STYLES.items():
        mean = animal_mean(finite[finite["state"] == state], "signal_low", "percent")
        middle = mean.index + width / 2
        ax_spread.plot(middle, mean.to_numpy(), color=color, lw=1.0)
        if state == "non_local":
            ax_spread.fill_between(
                middle, mean.to_numpy(), where=middle < threshold, color=SHADE_COLOR,
                lw=0,
            )  # fmt: skip
    for ax in (ax_spread, ax_share):
        ax.axvline(threshold, color=threshold_color, lw=0.8, ls="--")
        ax.set_xlim(drawn["signal_low"].min(), drawn["signal_high"].max())
    note = ax_spread.text(
        0.98, 0.95, below_note, transform=ax_spread.transAxes, ha="right",
        va="top", fontsize=SMALL_SIZE,
        color=readable_text_color(STATE_STYLES["non_local"][1]),
    )  # fmt: skip
    ax_spread.set_ylim(0, None)
    ax_spread.set_ylabel(f"% per\n{width:g} z")
    draw_strip_title(ax_spread)
    ax_spread.tick_params(labelbottom=False)
    ax_share.text(
        threshold + 0.3, 5, threshold_label, fontsize=SMALL_SIZE,
        color=threshold_color, va="bottom",
    )  # fmt: skip
    ax_share.set_ylim(0, 102)
    ax_share.set_yticks([0, 50, 100])
    ax_share.set_xlabel(xlabel)
    ax_share.set_xticks([0, 5, 10])
    ax_share.set_ylabel("% of bins\nnon-local")
    return note


BELOW_NOTE_GAP_PT = 2.0
"""Panel i: the gap (pt) between the threshold's line and the note of the
non-local time below it."""


SPREAD_YLABEL_Y = 0.56
"""Panel i: where the top axis' y label is centered on its axis (axes
fraction), apart from the end of the bottom axis' label."""


def draw_share_by_power(
    ax_spread: Axes,
    ax_share: Axes,
    shares: pd.DataFrame,
    states: pd.DataFrame,
    percent_text: Callable[[float], str],
) -> None:
    """Panel i: where confident Local and confident non-local time sit in
    ripple power (top) and the share of immobile bins decoded non-local at each
    power (bottom), drawn by ``signal_share_panels.draw_share_by_signal`` with
    the share of non-local time below the SWR threshold written
    (``nonlocal_below_threshold_statistics``, the events summary's value).

    Parameters
    ----------
    ax_spread, ax_share : Axes
    shares : pd.DataFrame
        ``animal_signal_shares`` of the stored counts' ripple power.
    states : pd.DataFrame
        ``state_by_signal.state_distribution`` of ripple power.
    """
    level = DETECTION_LEVELS["ripple_power"]
    below = nonlocal_below_threshold_statistics(shares, level)
    note = draw_share_by_signal(
        ax_spread, ax_share, shares, threshold=level,
        threshold_label="SWR threshold", threshold_color=C_SWR,
        xlabel="Ripple power (z)",
        below_note=f"{percent_text(below['fraction_animal_mean'])}% "
        "below\nthreshold", states=states,
    )  # fmt: skip
    # the note starts just right of the threshold's line, where the curves are
    # low, not over them
    note.set(
        x=level, ha="left",
        transform=blended_transform_factory(ax_spread.transData, ax_spread.transAxes),
    )  # fmt: skip
    shift_text(note, BELOW_NOTE_GAP_PT)
    # the top axis' label above the end of the bottom axis' label
    ax_spread.yaxis.label.set_y(SPREAD_YLABEL_Y)


def draw_nonlocal_mua(
    ax_spread: Axes,
    ax_share: Axes,
    shares: pd.DataFrame,
    states: pd.DataFrame,
    percent_text: Callable[[float], str],
) -> None:
    """The MUA panel, drawn as Figure 2i draws ripple power
    (``signal_share_panels.draw_share_by_signal``): where confident Local and
    confident non-local time sit in MUA (top; ``states``: ``events_figure_inputs.read_supp_figure02_inputs``'
    ``nonlocal_mua``) and the share of immobile bins decoded non-local at each
    MUA level (bottom), with the MUA level of the reported values and the
    share of non-local time below it (``nonlocal_below_threshold_statistics``,
    the events summary's value; ``shares``: ``events_figure_inputs.read_supp_figure02_inputs``' ``nonlocal_mua``)."""
    level = DETECTION_LEVELS["mua"]
    below = nonlocal_below_threshold_statistics(shares, level)
    draw_share_by_signal(
        ax_spread, ax_share, shares, threshold=level,
        threshold_label=f"{MUA_LEVEL_Z:g} z", threshold_color=REFERENCE_COLOR,
        xlabel="MUA (z)",
        below_note=f"{percent_text(below['fraction_animal_mean'])}% "
        f"below\n{MUA_LEVEL_Z:g} z", states=states,
    )  # fmt: skip
    # the top axis' label above the end of the bottom axis' label
    ax_spread.yaxis.label.set_y(STACKED_YLABEL_Y)
