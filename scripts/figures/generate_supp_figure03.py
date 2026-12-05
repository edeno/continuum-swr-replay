#!/usr/bin/env python
"""Generate Supplementary Figure S3, the supplement to Figure 3: example events
of each kind, how fast their position distribution moves, which of their
content is at a well far from the animal and in which patch, how many wells an
event represents and how many patches it spans, where its content starts and
ends, and slow and fast gamma during them.

The immobile non-local events of the canonical event table that start inside
a well visit (``cohort_selection.select_visit_context``), split by whether
they overlap an SWR. The panels follow the text of Figure 3.

a — Six example events of the example session (:data:`EXAMPLES`,
    ``parameters.EXAMPLE_EPOCH``), three with no SWR whose content stays at one
    remote place and three with an SWR whose content extends, each a column as
    in Figure 2b (``visualization.example_event_panels.draw_examples``): the
    ripple trace with the SWR threshold and the SWRs, the tetrodes' spikes with
    the event shaded, the decoded position with the animal's (magenta) and the
    linearized track, and the state probabilities.

b — How fast the position distribution moves, no-SWR against SWR events: each
    event's transport-slope speed (``event_speed.transport_slope_speed``; the
    event-speed run, ``scripts/event_properties/measure_event_speed.py``), the
    slope, at least 0, of the earth mover's distance on the track between the
    Continuous-state position distributions of two of its time bins against
    their lag, over lags of 10 to 20 ms. Figure 3c draws the speed of the MAP
    position; this one reads the whole distribution and sets aside the
    bin-to-bin difference that does not grow with the lag. The percent of a
    class's events at or below each speed (the bins of
    ``event_statistics.TRANSPORT_SPEED_BIN_EDGES_CM_S`` summed), a thin line
    per animal and their mean in bold
    (``event_statistics.property_distribution`` of the transport-slope speed), over the events that
    have a speed: one too short for three lags, or with too few time bins that
    are mostly Continuous, has none.

c — The share of each kind's content time at a well, apart for the wells far
    from the animal (remote) and the animal's own: every one of these events
    happens with the animal at a well, so content at "a well" (Figure 4b) could
    be content at the animal's. Each animal's share for no-SWR and for SWR
    events, joined by a line, and the animals' mean (a bar)
    (``content_along_arms.content_place_shares`` of the content-mass run, the
    events summary's ``*_content_remote_well_fraction`` and
    ``*_content_own_well_fraction``; a well is within 20 cm, far is more than
    20 cm from the animal along the track), with the mean's 95 % interval as a
    line beside the dots (``content_along_arms.place_share_intervals``).

d — Whether an event represents one location: the share of each kind's events
    that represent no well, one well, and two or more, where an event
    represents a well when at least a tenth of its content time
    (``content_along_arms.WELL_CONTENT_SHARE``) is within 20 cm of it; bars the
    animals' mean, dots the animals (``content_along_arms.well_count_shares``).

e — Which patch the content is in: the share of each kind's content time in
    the animal's own patch (the patch of the well it is at) and in the other
    two, which lie beyond the center junction, at the wells and off them; bars
    the animals' mean, dots the animals
    (``content_along_arms.patch_content_shares``). Content spread evenly over
    the track would put a third in the animal's patch.

f — How much of the track an event spans: the share of each kind's events
    whose content is in one patch, in two and in all three, a patch counting
    when it holds at least a tenth of the event's content time
    (``content_along_arms.event_patch_counts``, ``patch_count_shares``).

g — Where content starts and where it ends: the share of each kind's events
    whose content at the first time bin, and at the last, is near the animal
    (within 20 cm) and at a remote well (``content_along_arms.event_start_end``,
    ``start_end_shares``; the decode's most probable place at that time bin).

h — Whether the events whose content stays in one place are the ones at a
    remote well: the mean share of an event's content time at a remote well, by
    the event's spatial extent (the classes of
    ``content_along_arms.EXTENT_BIN_EDGES_CM``; Figure 3b draws the extent), a
    thin line per animal and their mean in bold
    (``content_along_arms.remote_well_share_by_extent``: event, then epoch,
    then animal).

i, j — Whether the two kinds differ in the local field potential: for each
    band of ``gamma_power.GAMMA_BANDS`` (i, slow gamma; j, fast gamma), the
    band's z-scored power around event starts, each kind, drawn as Figure 2g
    draws ripple power and theta: the line is the mean over animals of each
    animal's median (the median over its epochs of the epoch's median over its
    events), the band the same of the quartiles
    (``triggered_analysis.stored_triggered_curves`` of the windows
    ``scripts/event_properties/measure_gamma_trigger_windows.py`` stores, made
    as Figure 2g's are: a window that touches excluded time is left out). The dashed
    lines are the band's level in quiet rest inside a well visit (gray) and
    while running (black) (``event_statistics.reference_medians``). The events
    summary's ``<band>_animals_*`` counts compare each animal's level over
    whole events with windows of the events' length
    (``paper/reported/events.json``); no panel draws those.

Usage
-----
    python scripts/figures/generate_supp_figure03.py
    python scripts/figures/generate_supp_figure03.py --draft

``--draft`` renders a marked draft, as Figure 3's (``generate_figure03.py``):
the stored per-epoch event inputs were made before the canonical tables'
rebuild and hold epochs outside the cohort, which the script refuses without
it. A draft reads the events of the analyzed epochs and those epochs' part of
each input only (``scripts/figures/_draft_inputs.py``), carries the draft's
mark, and records the mark's sentence, the epochs read and why an input is
stale in ``supp_figure03.provenance.json``, beside the commit that drew it and
each input read with its sha256 or its manifest's (:data:`FIGURE_INPUTS`).

The figure follows the standards of Figures 3 to 6 (``docs/figure-pipeline.md``):
it is saved at the journal's full width (``panel_layout.fit_full_width``,
``publication_style.check_full_width``), and the two kinds are named once, in
the strip above the panels, with their numbers of events in the event table
(``series_figure_standards.draw_kind_legend``, ``events_in_table``).
"""

import argparse
import logging
import sys
import warnings
from collections.abc import Sequence
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes

import continuum_swr_replay.visualization.figure_utilities as figure_utilities
from continuum_swr_replay.analysis.event_definition.analyzed_time import (
    read_swr_table,
)
from continuum_swr_replay.analysis.event_properties.content_along_arms import (
    EXTENT_BIN_EDGES_CM,
    content_place_shares,
    patch_content_shares,
    patch_count_shares,
    place_share_intervals,
    remote_well_share_by_extent,
    start_end_shares,
    well_count_shares,
)
from continuum_swr_replay.analysis.event_properties.event_speed import (
    with_event_speed,
)
from continuum_swr_replay.analysis.event_properties.event_statistics import (
    TRANSPORT_SPEED_BIN_EDGES_CM_S,
    TRANSPORT_SPEED_COLUMN,
    property_distribution,
    reference_medians,
)
from continuum_swr_replay.analysis.event_properties.gamma_power import GAMMA_BANDS
from continuum_swr_replay.analysis.event_properties.triggered_analysis import (
    WINDOW_KINDS,
    stored_triggered_curves,
    stored_windows_of,
)
from continuum_swr_replay.data_loaders.epoch_register import (
    analyzed_epoch_files,
    analyzed_epoch_ids,
    require_analyzed_epochs,
)
from continuum_swr_replay.parameters import EXAMPLE_EPOCH, EXAMPLE_NWB_FILE
from continuum_swr_replay.reported.events.content import (
    content_mass_tables,
    with_event_start_end,
)
from continuum_swr_replay.reported.inputs import (
    EventsInputs,
    default_inputs,
    output_staleness,
    read_example_decode,
    read_gamma_trigger_windows,
)
from continuum_swr_replay.runs.io import sha256_file, write_json
from continuum_swr_replay.runs.provenance import described_commit, produced_by
from continuum_swr_replay.visualization.example_event_panels import draw_examples
from continuum_swr_replay.visualization.figure_utilities import save_figure
from continuum_swr_replay.visualization.heldout_gain_panels import (
    draw_cumulative_by_animal,
)
from continuum_swr_replay.visualization.palettes import (
    ANIMAL_LINE_COLOR,
    EVENT_KINDS,
    REFERENCE_COLOR,
)
from continuum_swr_replay.visualization.panel_layout import (
    fit_full_width,
    place_letters,
)
from continuum_swr_replay.visualization.publication_style import (
    FULL_WIDTH_IN,
    SMALL_SIZE,
    check_full_width,
    check_journal_limits,
    check_placement,
    draw_draft_mark,
    set_publication_style,
)
from continuum_swr_replay.visualization.series_figure_standards import (
    draw_kind_legend,
    events_in_table,
)

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.figures._draft_inputs import (  # noqa: E402
    DRAFT_HELP,
    draft_record,
    figure_events,
    refuse_stale,
    stored_input,
)

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%d-%b-%y %H:%M:%S"
)
figure_utilities.set_figure_defaults(context="paper")
set_publication_style()
warnings.filterwarnings("ignore")

# Inches. The figure is made ``FULL_WIDTH_IN`` wide and its saved width fitted
# to the journal's full width; the journal's page is 20 cm tall with the saving
# margin, and the kinds' legend takes the room above the panels.
HEIGHT = 7.6
KIND_LEGEND_ROOM_IN = 0.26

FIGURE_INPUTS = (
    "event_table",
    "event_speed",
    "content_mass_along_arms",
    "content_along_arms",
    "event_gamma",
    "gamma_trigger_windows",
)
"""The inputs of ``reported.inputs.EventsInputs`` the figure reads, beside
the example session (``parameters.EXAMPLE_NWB_FILE``, ``EXAMPLE_EPOCH``)."""

# Each gamma panel: (band, title).
SIGNALS = tuple(
    (band, f"{name} gamma ({low:.0f}–{high:.0f} Hz)")
    for name, (band, (low, high)) in zip(
        ("Slow", "Fast"), GAMMA_BANDS.items(), strict=True
    )
)


def read_gamma_levels(
    inputs: EventsInputs, draft: bool = False
) -> tuple[pd.DataFrame, list[str]]:
    """Each gamma band's quiet-rest and running level
    (``event_statistics.reference_medians`` of the gamma run's reference),
    over the analyzed epochs; and why the reference is stale, with ``draft``
    (``_draft_inputs.refuse_stale``).

    Raises
    ------
    ValueError
        If, unless ``draft``, the gamma reference was not made over the
        analyses' subset or from the current session cache's well visits
        (``reported.inputs.output_staleness`` over the epochs it holds); or it
        does not hold one row of each analyzed epoch, or, unless ``draft``,
        holds another epoch (``epoch_register.require_analyzed_epochs``).
    """
    path = inputs.event_gamma / "reference.parquet"
    reference = pd.read_parquet(path)
    stale = refuse_stale(
        [output_staleness(inputs.event_gamma, epoch_ids=reference["epoch_id"])], draft
    )
    if draft:
        reference = reference[reference["epoch_id"].isin(analyzed_epoch_ids())]
    require_analyzed_epochs(reference["epoch_id"], str(path), one_each=True)
    return reference_medians(reference, list(GAMMA_BANDS)), stale


def read_inputs(draft: bool = False) -> dict:
    """What each panel draws, over the events that start inside a well visit:
    the example session and events (a), the transport-speed distribution (b),
    the shares of content time by place with their intervals (c), the shares
    of events by wells, patches and where content starts and ends and of
    content time by patch (d to g), the remote-well share by extent (h), and
    gamma around event starts with each band's levels (i, j).

    Without ``draft``, every per-epoch input must hold the epoch register's
    analyzed epochs (``_draft_inputs.figure_events``,
    ``epoch_register.analyzed_epoch_files``); with it, the analyzed epochs'
    part of each is read, and the draft's record is in ``"draft"``."""
    inputs = default_inputs()
    events = figure_events(
        read_swr_table(inputs.event_table), str(inputs.event_table), draft
    )

    def files(folder: Path) -> list[Path]:
        return list(analyzed_epoch_files(folder, draft=draft).values())

    event_table_sha256 = sha256_file(inputs.event_table)
    # the per-epoch runs' manifests, as the events summary checks them (the
    # content-along-arms run, which it does not read, as its content-mass twin)
    stale = refuse_stale(
        [
            output_staleness(inputs.event_speed, event_table_sha256=event_table_sha256),
            *(
                output_staleness(
                    folder, event_table_sha256=event_table_sha256, subset=False
                )
                for folder in (
                    inputs.content_mass_along_arms,
                    inputs.content_along_arms,
                )
            ),
        ],
        draft,
    )
    with_speed = with_event_speed(events, files(inputs.event_speed))
    # c to f and h: the content-mass run, read once
    mass = content_mass_tables(events, files(inputs.content_mass_along_arms))
    along, with_places = mass["along"], mass["events"]
    # g: the decode's most probable place at each event's first and last bin
    with_ends = with_event_start_end(with_places, files(inputs.content_along_arms))
    gamma_levels, gamma_stale = read_gamma_levels(inputs, draft)
    drafted = (
        {"draft": draft_record(analyzed_epoch_ids(), [*stale, *gamma_stale])}
        if draft
        else {}
    )
    return drafted | {
        "record": {
            "example_session": {
                "nwb_file_name": EXAMPLE_NWB_FILE,
                "epoch_name": EXAMPLE_EPOCH,
            },
            "inputs": {
                name: stored_input(getattr(inputs, name)) for name in FIGURE_INPUTS
            },
        },
        "events_by_kind": events_in_table(events),
        "gamma": stored_triggered_curves(
            stored_windows_of(
                read_gamma_trigger_windows(inputs.gamma_trigger_windows, draft=draft),
                events,
            ),
            [f"{band}_z" for band in GAMMA_BANDS],
        ),
        "gamma_levels": gamma_levels,
        "speed": property_distribution(
            with_speed, TRANSPORT_SPEED_COLUMN, TRANSPORT_SPEED_BIN_EDGES_CM_S
        ),
        "places": content_place_shares(along),
        "place_intervals": place_share_intervals(along),
        "well_counts": well_count_shares(with_places, column="content_n_wells"),
        "patch_counts": patch_count_shares(with_places, column="content_n_patches"),
        "patch_content": patch_content_shares(mass["by_patch"]),
        "start_end": start_end_shares(with_ends),
        "session": read_example_decode(EXAMPLE_NWB_FILE, EXAMPLE_EPOCH),
        "examples": example_windows(events),
        "by_extent": remote_well_share_by_extent(
            with_places, column="content_remote_well"
        ),
    }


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


SPEED_TICKS_CM_S = (0, 500, 1000)


def draw_transport_speed(ax: Axes, distribution: pd.DataFrame) -> None:
    """Panel b, the speed panel: for no-SWR and SWR events, the percent of the
    class's events (with a speed) whose transport-slope speed is at most each
    speed, a thin line per animal and their mean in bold in the class's color
    (``distribution``: :func:`read_inputs`' ``speed``)."""
    draw_cumulative_by_animal(ax, distribution)
    ax.set_xlim(TRANSPORT_SPEED_BIN_EDGES_CM_S[0], TRANSPORT_SPEED_BIN_EDGES_CM_S[-1])
    ax.set_xticks(SPEED_TICKS_CM_S)
    ax.set_ylim(0, 100)
    ax.set_yticks([0, 50, 100])
    ax.set_xlabel("Speed (cm/s)")
    ax.set_ylabel("Cumulative %\nof events")
    ax.set_title("Distribution's speed", fontsize=SMALL_SIZE)


WELL_PLACES = (("remote_well", "remote well"), ("own_well", "own well"))
"""Panel c's two places and their names under the axis."""


def draw_well_shares(
    ax: Axes, shares: pd.DataFrame, intervals: pd.DataFrame | None = None
) -> None:
    """Panel c: each animal's share of no-SWR and of SWR content time at a
    remote well and at its own well, the two kinds joined by a line per animal,
    and the animals' mean as a bar (``shares``: :func:`read_inputs`'
    ``places``, indexed by ``is_swr`` and ``animal``); with ``intervals``
    (``content_along_arms.place_share_intervals``), the mean's 95 % interval
    as a line beside the dots."""
    for k, (column, _) in enumerate(WELL_PLACES):
        # one row per animal; columns no-SWR, SWR (the order of EVENT_KINDS)
        by_kind = 100 * shares[column].unstack("is_swr").to_numpy()
        x = 2.6 * k + np.arange(2)
        ax.plot(x, by_kind.T, color=ANIMAL_LINE_COLOR, lw=0.5, zorder=1)
        for i, (_, color) in enumerate(EVENT_KINDS.values()):
            ax.scatter(
                np.full(len(by_kind), x[i]), by_kind[:, i], s=9, color=color,
                edgecolors="black", linewidths=0.5, zorder=2,
            )  # fmt: skip
            if intervals is not None:
                row = intervals.loc[(("non_swr", "swr")[i], column)]
                side = x[i] + (-0.42 if i == 0 else 0.42)
                ax.plot(
                    [side, side], [100 * row["ci_low"], 100 * row["ci_high"]],
                    color=color, lw=0.8, zorder=3, gid="interval",
                )  # fmt: skip
            mean = by_kind[:, i].mean()
            ax.plot(
                [x[i] - 0.3, x[i] + 0.3], [mean, mean], color=color, lw=1.5, zorder=3
            )
    ax.set_xticks([0.5, 3.1], [name for _, name in WELL_PLACES])
    ax.set_xlim(-0.7, 4.3)
    ax.set_ylim(bottom=0)
    ax.set_ylabel("Content time (%)")
    ax.set_title("At a well", fontsize=SMALL_SIZE)


def draw_remote_well_by_extent(ax: Axes, by_extent: pd.DataFrame) -> None:
    """Panel h: the mean share of an event's content time at a remote well in
    each spatial-extent class, a thin line per animal and their mean in bold in
    the kind's color (``by_extent``: :func:`read_inputs`' ``by_extent``)."""
    n_classes = len(EXTENT_BIN_EDGES_CM) - 1
    for is_swr, (_, color) in EVENT_KINDS.items():
        by_animal = (
            100 * by_extent.loc[is_swr, "remote_well"].unstack("animal")
        ).reindex(range(n_classes))
        ax.plot(by_animal.index, by_animal.to_numpy(), color=color, lw=0.5, alpha=0.5)
        ax.plot(by_animal.index, by_animal.mean(axis=1), color=color, lw=1.2)
    edges = EXTENT_BIN_EDGES_CM
    labels = [f"<{edges[1]:g}"]
    labels += [
        f"{low:g}–{high:g}" for low, high in zip(edges[1:-2], edges[2:-1], strict=True)
    ]
    labels += [f"≥{edges[-2]:g}"]
    ax.set_xticks(range(n_classes), labels)
    ax.set_xlim(-0.3, n_classes - 0.7)
    ax.set_ylim(bottom=0)
    ax.set_xlabel("Event's spatial extent (cm)")
    ax.set_ylabel("Of the event, at a\nremote well (%)")
    ax.set_title("Remote well, by extent", fontsize=SMALL_SIZE)


def draw_class_bars(
    ax: Axes,
    shares: pd.DataFrame,
    labels: Sequence[str],
    title: str,
    ylabel: str,
    groups: Sequence[str] = (),
) -> None:
    """A share per class and kind: bars the animals' mean, dots the animals
    (``shares``: one column per class, in the order drawn, indexed by
    ``is_swr`` and ``animal``). ``groups`` names the first and the second half
    of the classes under their labels, with a line between the halves."""
    classes = list(shares.columns)
    for g, (is_swr, (_, color)) in enumerate(EVENT_KINDS.items()):
        mine = 100 * shares.loc[is_swr]
        for x, name in enumerate(classes):
            position = x + (g - 0.5) * 0.36
            ax.bar(position, mine[name].mean(), width=0.34, color=color)
            ax.scatter(
                position + np.linspace(-0.08, 0.08, len(mine)), mine[name], s=3,
                color="k", lw=0, zorder=3,
            )  # fmt: skip
    half = len(classes) / 2
    for k, name in enumerate(groups):
        ax.text(
            (k + 0.5) * half - 0.5, -0.2, name, transform=ax.get_xaxis_transform(),
            ha="center", va="top", fontsize=SMALL_SIZE, color="0.35",
        )  # fmt: skip
    if groups:
        ax.axvline(half - 0.5, color="0.8", lw=0.5, zorder=0)
    ax.set_xticks(range(len(classes)), labels)
    ax.set_xlim(-0.55, len(classes) - 0.45)
    ax.set_ylim(0, 100)
    ax.set_yticks([0, 50, 100])
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontsize=SMALL_SIZE)


# Panels d to g, each a share per class and kind: the input of
# :func:`read_inputs`, then :func:`draw_class_bars`' labels, title, y label and
# group names.
CLASS_PANELS = {
    "d": ("well_counts", ["none", "one", "two\nor more"],
          "Wells an event represents", "Events (%)", ()),
    "e": ("patch_content", ["wells", "other", "wells", "other"],
          "Content by patch", "Content time (%)", ("own patch", "other patches")),
    "f": ("patch_counts", ["one", "two", "three"],
          "Patches an event spans", "Events (%)", ()),
    "g": ("start_end", ["starts", "ends", "starts", "ends"],
          "Where content starts and ends", "Events (%)",
          ("near the animal", "at a remote well")),
}  # fmt: skip


EXAMPLES = {
    False: (7156386530554463803, 5354495646056365027, 611840950996746651),
    True: (3352114973072553739, 225761306712118988, 7036534662482105035),
}
"""Panel a's example events of the example session (``parameters.EXAMPLE_EPOCH``)
by kind, chosen by eye from a sheet of its candidates: events with no SWR whose
content stays at one remote place (extent at most 10 cm, at least nine tenths
of the content time at a remote well, HPD coverage under 30 cm, 40 ms or
longer), and events with an SWR whose content extends (extent at least 60 cm,
Fragmented under a tenth, 80 ms or longer). :func:`example_windows` checks each
one's kind."""


def example_windows(events: pd.DataFrame) -> dict[str, tuple[float, float]]:
    """Panel a's examples as (start, end) seconds by title, no-SWR ones first;
    a title is the kind's name and the event's duration.

    Raises
    ------
    AssertionError
        If an example is not one row of ``events``, or is not of its kind.
    """
    windows = {}
    for is_swr, event_ids in EXAMPLES.items():
        for event_id in event_ids:
            rows = events[events["event_id"] == event_id]
            if len(rows) != 1:
                raise AssertionError(f"event_id {event_id} matches {len(rows)} rows")
            row = rows.iloc[0]
            if bool(row["is_swr"]) != is_swr:
                raise AssertionError(f"event {event_id} is not of its kind")
            title = f"{EVENT_KINDS[is_swr][0]}, {1e3 * row['event_duration_s']:.0f} ms"
            if title in windows:
                raise AssertionError(f"two examples are titled {title!r}")
            windows[title] = (float(row["event_start_s"]), float(row["event_end_s"]))
    return windows


def generate_figure(inputs: dict):
    """Build the figure from :func:`read_inputs`: the panels, the saved width
    fitted to the journal's full width (``panel_layout.fit_full_width``), the
    letters, the kinds named above the panels with their numbers of events
    (``series_figure_standards.draw_kind_legend``) and, for a draft, the
    draft's mark under everything."""
    fig = plt.figure(figsize=(FULL_WIDTH_IN, HEIGHT))
    outer = fig.add_gridspec(
        4, 1, height_ratios=[1.5, 1.0, 1.0, 1.0], hspace=0.62,
        left=0.09, right=0.99, top=0.975 - KIND_LEGEND_ROOM_IN / HEIGHT,
        bottom=0.055,
    )  # fmt: skip
    session = inputs["session"]
    max_pos = float(np.ceil(session["data"]["position_info"].linear_position.max()))
    ax_a = draw_examples(fig, outer[0], session, inputs["examples"], max_pos)
    rows = [outer[k].subgridspec(1, 3, wspace=0.5) for k in (1, 2, 3)]
    ax_b, ax_c, ax_d, ax_e, ax_f, ax_g, ax_h, ax_i, ax_j = (
        fig.add_subplot(row[k]) for row in rows for k in range(3)
    )
    draw_transport_speed(ax_b, inputs["speed"])
    draw_well_shares(ax_c, inputs["places"], inputs["place_intervals"])
    for ax, (key, *how) in zip(
        (ax_d, ax_e, ax_f, ax_g), CLASS_PANELS.values(), strict=True
    ):
        draw_class_bars(ax, inputs[key], *how)
    draw_remote_well_by_extent(ax_h, inputs["by_extent"])
    draw_gamma((ax_i, ax_j), inputs["gamma"], inputs["gamma_levels"])
    # the dashed lines' names, in the fast-gamma panel, where the two levels
    # are apart (in slow gamma they nearly coincide)
    for regime, color in (("rest", REFERENCE_COLOR), ("running", "k")):
        ax_j.annotate(
            "quiet rest" if regime == "rest" else regime,
            (0.03, inputs["gamma_levels"].loc[SIGNALS[1][0], regime]),
            xycoords=ax_j.get_yaxis_transform(), xytext=(0, 1),
            textcoords="offset points", ha="left", va="bottom", color=color,
            fontsize=SMALL_SIZE,
        )  # fmt: skip
    # the saved width is the journal's full width: the panels take the room
    fit_full_width(fig)
    panels = {
        "a": [ax_a], "b": [ax_b], "c": [ax_c], "d": [ax_d], "e": [ax_e],
        "f": [ax_f], "g": [ax_g], "h": [ax_h], "i": [ax_i], "j": [ax_j],
    }  # fmt: skip
    place_letters(
        fig, panels, rows=["a", "bcd", "efg", "hij"], columns=["abeh", "cfi", "dgj"]
    )
    check_placement(fig, panels)
    draw_kind_legend(fig, inputs["events_by_kind"])
    if "draft" in inputs:
        draw_draft_mark(fig, inputs["draft"]["draft"])
    return fig


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--output-dir", type=Path, default=Path("paper/figures/supp_figure03")
    )
    parser.add_argument("--draft", action="store_true", help=DRAFT_HELP)
    args = parser.parse_args(argv)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    inputs = read_inputs(args.draft)
    # the commit is read before the figure's own files are overwritten
    record = {
        "produced_by": produced_by(__file__),
        "git_commit": described_commit(),
        **inputs["record"],
        **inputs.get("draft", {}),
    }
    fig = generate_figure(inputs)
    check_journal_limits(fig)
    check_full_width(fig)
    logging.info(f"Saving to {args.output_dir}...")
    save_figure(fig, "supp_figure03", base_dir=args.output_dir)
    write_json(
        args.output_dir / "supp_figure03.provenance.json",
        record,
        indent=2,
        final_newline=True,
    )
    plt.close("all")


if __name__ == "__main__":
    main()
