"""The readers of the content runs: the content-mass run
(``scripts/event_properties/measure_content_mass_along_arms.py``) and the
content-along-arms run (``scripts/event_properties/measure_content_along_arms.py``),
read over the events of a table and summed into the tables that the statistics
of ``content_along_arms`` take. The events summary and the figures read them
here."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from pathlib import Path

import pandas as pd

from continuum_swr_replay.analysis.event_definition.cohort_selection import (
    select_events_in,
)
from continuum_swr_replay.analysis.event_properties import content_along_arms

_MASS_PLACE = [
    "arm",
    "arm_length_cm",
    "place_bin",
    "n_place_bins",
    "distance_to_well_cm",
    "far",
]
"""What names a place, and its side of the animal, in the content-mass run."""


def _content_mass_rows(
    events: pd.DataFrame, paths: Sequence[Path]
) -> Iterator[tuple[Path, pd.DataFrame]]:
    """Each epoch file of the content-mass run with its rows of the events of
    ``events`` (``cohort_selection.select_events_in``; the run holds every
    event of the table), each row with its event's ``animal``, ``is_swr`` and,
    when ``events`` has it, ``current_patch``."""
    kinds = events[
        [
            "event_id",
            "animal",
            "is_swr",
            *events.columns.intersection(["current_patch"]),
        ]
    ]
    columns = ["event_id", "epoch_id", *_MASS_PLACE, "weight", "distance_to_animal_cm"]
    for path in paths:
        rows = select_events_in(
            pd.read_parquet(path, columns=columns), events["event_id"]
        ).merge(kinds, on="event_id", validate="m:1")
        rows["weight"] = rows["weight"].astype(float)
        yield path, rows


def _mass_by_place(rows: pd.DataFrame) -> pd.DataFrame:
    """One epoch's content time per kind, place and side of the animal, with
    its weighted mean distance from the animal."""
    rows = rows.assign(moment=rows["weight"] * rows["distance_to_animal_cm"])
    summed = rows.groupby(
        ["epoch_id", "animal", "is_swr", *_MASS_PLACE], as_index=False
    )[["weight", "moment"]].sum()
    summed["distance_to_animal_cm"] = summed.pop("moment") / summed["weight"]
    return summed


def _mass_by_event(rows: pd.DataFrame, epoch_id: str) -> pd.DataFrame:
    """One epoch's events with their shares of content time at the wells and
    the wells and patches they hold."""
    shares = content_along_arms.event_place_shares(rows).add_prefix("content_")
    shares["content_n_wells"] = content_along_arms.event_well_counts(rows)
    shares["content_n_patches"] = content_along_arms.event_patch_counts(rows)
    shares["epoch_id"] = epoch_id
    return shares.reset_index()


def _mass_by_patch(rows: pd.DataFrame) -> pd.DataFrame:
    """One epoch's content time per kind, patch of the animal, arm and distance
    to the well."""
    return rows.groupby(
        ["epoch_id", "animal", "is_swr", "current_patch", "arm", "distance_to_well_cm"],
        as_index=False,
    )["weight"].sum()


def content_mass_along_arms(
    events: pd.DataFrame, paths: Sequence[Path]
) -> pd.DataFrame:
    """The content time of the events of ``events`` at each place, per epoch and
    kind, from the content-mass run's files ``paths`` (the analyzed epochs',
    ``epoch_register.analyzed_epoch_files``).

    The run holds every event of the table; the rows of the events in
    ``events`` are read (``cohort_selection.select_events_in``) and summed per
    epoch, kind (``is_swr``), place and side of the animal.

    Returns
    -------
    bins : pd.DataFrame
        One row per epoch, kind, place and side: ``epoch_id``, ``animal``,
        ``is_swr``, the place (``arm``, ``arm_length_cm``, ``place_bin``,
        ``n_place_bins``, ``distance_to_well_cm``), ``far``, ``weight`` (the
        content time, in time bins) and ``distance_to_animal_cm`` (its
        weighted mean), as ``content_along_arms``'s statistics take a weighted
        table.

    Raises
    ------
    ValueError
        If the rows do not cover every event of ``events``.
    """
    tables, n_events = [], 0
    for _, rows in _content_mass_rows(events, paths):
        n_events += rows["event_id"].nunique()
        tables.append(_mass_by_place(rows))
    if n_events != len(events):
        raise ValueError(
            f"the rows of {Path(paths[0]).parent} do not cover the event table's events"
        )
    return pd.concat(tables, ignore_index=True)


def content_mass_tables(
    events: pd.DataFrame, paths: Sequence[Path]
) -> dict[str, pd.DataFrame]:
    """The content-mass run's files ``paths`` (the analyzed epochs',
    ``epoch_register.analyzed_epoch_files``) read once for the supplement's
    panels.

    Returns
    -------
    tables : dict
        ``along``: :func:`content_mass_along_arms`' table. ``events``:
        ``events`` with each one's share of content time at a well, at a
        remote well and at the animal's own (``content_at_well``,
        ``content_remote_well``, ``content_own_well``:
        ``content_along_arms.event_place_shares``; the event table's own
        ``at_well`` is where the animal is), the wells it represents and the
        patches it spans (``content_n_wells``, ``content_n_patches``:
        ``event_well_counts``, ``event_patch_counts``) and its ``epoch_id``.
        ``by_patch``: the content time per epoch, kind, patch of the animal
        (``current_patch``), arm and distance to the well, as
        ``content_along_arms.patch_content_shares`` takes it.

    Raises
    ------
    ValueError
        If an event of ``events`` has no patch (``current_patch``), or an event
        has no row.
    """
    if events["current_patch"].isna().any():
        raise ValueError("an event has no current patch")
    along, by_event, by_patch = [], [], []
    for path, rows in _content_mass_rows(events, paths):
        along.append(_mass_by_place(rows))
        by_event.append(_mass_by_event(rows, path.stem))
        by_patch.append(_mass_by_patch(rows))
    joined = events.merge(
        pd.concat(by_event, ignore_index=True),
        on="event_id",
        how="left",
        validate="1:1",
    )
    if joined["content_at_well"].isna().any():
        raise ValueError("an event has no row in the content-mass run")
    return {
        "along": pd.concat(along, ignore_index=True),
        "events": joined,
        "by_patch": pd.concat(by_patch, ignore_index=True),
    }


def with_event_start_end(events: pd.DataFrame, paths: Sequence[Path]) -> pd.DataFrame:
    """``events`` with where each one's content starts and ends
    (``content_along_arms.event_start_end`` of the content-along-arms run's
    files ``paths``, the decode's most probable place at each time bin)."""
    bins = content_along_arms_bins(
        events, paths, ["time", "distance_to_animal_cm", "distance_to_well_cm"]
    )
    places = content_along_arms.event_start_end(bins)
    return events.join(places, on="event_id")


def content_along_arms_bins(
    events: pd.DataFrame, paths: Sequence[Path], columns: list[str]
) -> pd.DataFrame:
    """Every time bin of the events of ``events`` in the content-along-arms
    run's files ``paths`` (the analyzed epochs',
    ``epoch_register.analyzed_epoch_files``), with ``columns``, each with its
    event's ``animal`` and ``is_swr``. The run holds the bins of every event of
    the table; the bins of the events in ``events`` are read
    (``cohort_selection.select_events_in``).

    Raises
    ------
    ValueError
        If its bins do not cover every event of ``events``.
    """
    bins = select_events_in(
        pd.concat(
            pd.read_parquet(path, columns=["event_id", "epoch_id", *columns])
            for path in paths
        ),
        events["event_id"],
    )
    n_bins = len(bins)
    bins = bins.merge(
        events[["event_id", "animal", "is_swr"]], on="event_id", validate="m:1"
    )
    if len(bins) != n_bins or bins["event_id"].nunique() != len(events):
        raise ValueError(
            f"the bins of {Path(paths[0]).parent} do not cover the event table's events"
        )
    return bins
