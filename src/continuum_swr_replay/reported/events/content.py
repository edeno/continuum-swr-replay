"""The events summary's content values (question 2d.1): where the events'
content sits along the arms, as posterior mass. The content runs are read by
``analysis.event_properties.content_runs``, which the figures share; the
statistics are computed in ``analysis.event_properties.content_along_arms``."""

from __future__ import annotations

import pandas as pd

from continuum_swr_replay.analysis.event_properties import (
    content_along_arms,
    event_statistics,
)
from continuum_swr_replay.analysis.event_properties.content_runs import (
    content_mass_along_arms,
)
from continuum_swr_replay.data_loaders.epoch_register import analyzed_epoch_files
from continuum_swr_replay.paths import repository_root
from continuum_swr_replay.reported.events.common import (
    EVENTS_SUBSET,
    TAGS,
    SummaryReads,
    per_spike_interval,
)
from continuum_swr_replay.reported.values import Value, over, pend, value_factory
from continuum_swr_replay.runs.io import file_record, files_record, rel


def content_occupancy_values(bins: pd.DataFrame, source: str) -> list[Value]:
    """Question 2d.1: where content sits against the animal and the wells.

    ``bins``: the content time of each kind at each place of each epoch (the
    events' position distributions summed over their time bins), with the
    place's track distance to the animal and to the nearest well (a track-graph
    end point) and its arm with the arm's length, as
    :func:`content_mass_along_arms` reads them. The shares at a remote well, at
    the animal's own well, on a remote path and near the animal off the wells
    (``content_along_arms.content_place_shares``): each epoch's share of its
    content time, averaged over the animal's epochs, then over animals. And the share at a well of content spread evenly over the track
    (``content_along_arms.even_content``), which those shares are read against,
    and the mean length of an arm (``content_along_arms.mean_arm_length_cm``),
    which the text reads the distance of remote content against.
    The shares at a well, at a remote well and at the animal's own each have a
    95 % interval, and so does the no-SWR minus SWR difference of each
    (``content_along_arms.place_share_intervals``).
    """
    make = value_factory(content_occupancy_values, source, TAGS["content_occupancy"])
    # The places that depend on where the animal is: the supplement's panel c
    # draws the remote well and the animal's own; the other two are in no panel.
    make_by_animal = value_factory(
        content_occupancy_values, source, TAGS["content_by_animal"]
    )
    make_well_side = value_factory(
        content_occupancy_values, source, TAGS["content_well_side"]
    )
    makers = {
        "at_well": make,
        "remote_well": make_well_side,
        "own_well": make_well_side,
    }
    statistics = content_along_arms.place_share_statistics(
        content_along_arms.content_place_shares(bins)
    )
    values = [
        make(
            "occupancy_epochs",
            bins["epoch_id"].nunique(),
            "count",
            "count",
            "epochs whose events place content on the track",
        ),
    ]
    for word, is_swr, name in (("non_swr", False, "non-SWR"), ("swr", True, "SWR")):
        for column in event_statistics.OCCUPANCY_PLACES:
            values.append(
                makers.get(column, make_by_animal)(
                    f"{word}_content_{column}_fraction",
                    statistics["means"].loc[is_swr, column],
                    "fraction",
                    "pct",
                    f"share of {name} non-local content time "
                    f"{column.replace('_', ' ')} (content time is the events' "
                    "position distributions, the posterior of the two non-local "
                    "states over the place bins, summed over their time bins; wells "
                    "are the track graph's end points; each epoch's share, averaged "
                    "over the animal's epochs, then over animals)",
                )
            )
    # the headline shares' 95 % intervals, and the no-SWR minus SWR differences
    intervals = content_along_arms.place_share_intervals(bins)
    names = {"non_swr": "non-SWR", "swr": "SWR"}
    how = (
        "nested bootstrap of the animals and their epochs, small-sample t "
        "correction over the animals"
    )
    for place in content_along_arms.INTERVAL_PLACES:
        made = makers[place]
        where = place.replace("_", " ")
        for word, name in names.items():
            row = intervals.loc[(word, place)]
            for bound in ("low", "high"):
                values.append(
                    made(
                        f"{word}_content_{place}_fraction_ci_{bound}",
                        row[f"ci_{bound}"],
                        "fraction",
                        "pct",
                        f"{'lower' if bound == 'low' else 'upper'} bound of the 95 % "
                        f"interval of the share of {name} non-local content time "
                        f"{where} ({how})",
                    )
                )
        row = intervals.loc[("difference", place)]
        text = (
            f"non-SWR minus SWR share of non-local content time {where}, in "
            "percentage points: each epoch's difference of its two shares, "
            "averaged over the animal's epochs, then over animals"
        )
        values.append(
            made(
                f"content_{place}_fraction_difference",
                row["estimate"],
                "fraction_difference",
                "pct",
                text,
            )
        )
        for bound in ("low", "high"):
            values.append(
                made(
                    f"content_{place}_fraction_difference_ci_{bound}",
                    row[f"ci_{bound}"],
                    "fraction_difference",
                    "pct",
                    f"{'lower' if bound == 'low' else 'upper'} bound of the 95 % "
                    f"interval of that difference {where} ({how})",
                )
            )
    values.append(
        make(
            "animals_non_swr_more_at_well",
            statistics["n_animals_non_swr_more_at_well"],
            "count",
            "count",
            "animals whose non-SWR content is at a well more often than their SWR "
            "content, each share the mean over the animal's epochs",
        )
    )
    values.append(
        make(
            "even_content_at_well_fraction",
            content_along_arms.even_content(bins, event_statistics.AT_WELL_CM)[
                "at_well_fraction"
            ],
            "fraction",
            "pct",
            "share of the track within "
            f"{event_statistics.AT_WELL_CM:.0f} cm of a well (a track-graph end "
            "point): the share at a well of content spread evenly over the track",
        )
    )
    values.append(
        value_factory(content_occupancy_values, source, TAGS["track"])(
            "arm_length_mean_cm",
            content_along_arms.mean_arm_length_cm(bins),
            "quantity",
            "int",
            "mean length of an arm of the track (the length the arm's place bins "
            "cover): each animal's mean over the arms of its track, then the "
            "mean over animals",
            "cm",
        )
    )
    return values


_ZONE_TEXT = {
    "center": "at the center (the trunk arms' segments nearest the center junction)",
    "trunk_middle": "in the middle of the trunk arms",
    "junction_trunk_side": "at the patch junctions, on the trunk side",
    "junction_leaf_side": "at the patch junctions, on the leaf side",
    "junction": "at the patch junctions (both sides)",
    "leaf_middle": "in the middle of the leaf arms",
    "well_end": "at the well ends of the leaf arms",
}
_ZONE_GROUPS = {"non_swr": "non-SWR", "swr": "SWR", "ratio": "SWR over non-SWR"}


def content_zone_values(bins: pd.DataFrame, source: str) -> list[Value]:
    """Question 2d.1, Figure 3e and 3f: each kind's content density in the
    named zones of the arms over the density of content spread evenly over the
    track, and SWR over non-SWR
    (``content_along_arms.zone_density_statistics``, the zones
    ``content_along_arms.ZONES`` of ``N_SEGMENTS`` segments per arm), each with
    its 95 % interval (nested bootstrap of the animals and their epochs,
    small-sample t correction over the animals) and the animals above even (for
    the ratio, on its side of 1)."""
    make = value_factory(content_zone_values, source, TAGS["content_zones"])
    statistics = content_along_arms.zone_density_statistics(bins)
    segments = content_along_arms.N_SEGMENTS
    ends = content_along_arms.ZONE_END_SEGMENTS
    middle = content_along_arms.ZONE_MIDDLE_SEGMENTS
    setting = (
        f"zones of {segments} segments per arm: an end zone the {ends} segments "
        f"at the arm's end, a middle segments {middle[0]} to {middle[-1]} "
        "(fixed settings)"
    )
    values = []
    for zone, text in _ZONE_TEXT.items():
        for group, name in _ZONE_GROUPS.items():
            row = statistics.loc[(zone, group)]
            what = (
                f"{name} content density {text}, "
                + (
                    "the ratio of the two kinds' densities (over the epochs with "
                    "both kinds)"
                    if group == "ratio"
                    else "over the density of content spread evenly over the track "
                    "(1: as dense as even)"
                )
                + "; content time is the events' position distributions summed "
                "over their time bins; each epoch's zone share of content over the "
                "zone's share of the track, averaged over the animal's epochs, then "
                f"over animals; {setting}"
            )
            key = f"content_zone_{zone}_{group}"
            values += [
                *per_spike_interval(make, key, row, what, "sig2", "ratio"),
                make(
                    f"{key}_animals_in_direction",
                    row["n_animals_in_direction"],
                    "count",
                    "count",
                    (
                        f"{what}: animals whose own ratio is on the estimate's side "
                        "of 1"
                        if group == "ratio"
                        else f"{what}: animals above even"
                    ),
                ),
                make(
                    f"{key}_animals",
                    row["n_animals"],
                    "count",
                    "count",
                    f"{what}: animals with a value",
                ),
            ]
    return values


def add_content(reads: SummaryReads) -> None:
    """Add where the events' content sits along the arms."""
    summary = reads.summary
    inputs = reads.inputs
    events = reads.events
    stale = reads.stale
    along_paths = analyzed_epoch_files(inputs.content_mass_along_arms)
    along_bins = content_mass_along_arms(events, along_paths)
    summary.add(
        *over(
            pend(
                content_occupancy_values(
                    along_bins,
                    f"{rel(inputs.content_mass_along_arms)} "
                    "(scripts/event_properties/measure_content_mass_along_arms.py)",
                ),
                stale(inputs.content_mass_along_arms),
            ),
            EVENTS_SUBSET,
        )
    )
    summary.add(
        *over(
            pend(
                content_zone_values(
                    along_bins,
                    f"{rel(inputs.content_mass_along_arms)} "
                    "(scripts/event_properties/measure_content_mass_along_arms.py)",
                ),
                stale(inputs.content_mass_along_arms),
            ),
            EVENTS_SUBSET,
        )
    )
    summary.inputs += [
        files_record("*.parquet", along_paths, repository_root()),
        file_record(
            inputs.content_mass_along_arms / "manifest.json", repository_root()
        ),
    ]
