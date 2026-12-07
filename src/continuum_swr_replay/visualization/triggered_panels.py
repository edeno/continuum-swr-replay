"""The event figures' panels of signals around event starts: Supplementary
Figure S3i and j (slow and fast gamma power around each kind's event starts,
with each band's quiet-rest and running levels, :func:`draw_gamma`).

The curves are ``triggered_analysis.stored_triggered_curves`` of the stored
windows and the levels ``event_statistics.reference_medians``; nothing is
computed here.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from continuum_swr_replay.analysis.event_properties.gamma_power import GAMMA_BANDS
from continuum_swr_replay.analysis.event_properties.triggered_analysis import (
    WINDOW_KINDS,
)
from continuum_swr_replay.visualization.palettes import (
    EVENT_KINDS,
    REFERENCE_COLOR,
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
