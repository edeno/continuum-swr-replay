"""Every detector's events against every other detector's: the agreement matrix.

For each ordered pair of detectors (a source and a target), the share of the
source's events that an event of the target overlaps. The two directions of a
pair differ: nearly every event of a strict detector can be overlapped by a
permissive one's while most of the permissive one's are overlapped by none of
the strict one's, so agreement is read along a row and disagreement across the
diagonal.

Read from an event features run (``paths.event_features_root()``), as
``nonlocal_comparison`` reads it: each event's membership against every other
inventory (``*_pair_membership.parquet``), known only when the event lies
wholly inside the pair's shared exposure, checked against the inventory run's
directional table over every event first. The matrix is then over the events
that start inside a well visit: a non-local event when the event table's
selection keeps it (its ``event_id``), another detector's event when its first
sample is inside a visit (``nonlocal_comparison.visit_starts``).

The row and the column of the non-local detector are
``nonlocal_comparison.nonlocal_events_overlapped`` and
``nonlocal_comparison.events_overlapping_nonlocal`` (Figure 2e): the same
events, the same averaging (event -> epoch -> animal -> mean over animals).
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from itertools import permutations
from pathlib import Path

import numpy as np
import pandas as pd

from continuum_swr_replay.analysis.detector_comparison.nonlocal_comparison import (
    FIGURE_DETECTORS,
    Visits,
    visit_starts,
)
from continuum_swr_replay.analysis.detector_comparison.schema import (
    STATE_SPACE,
    native_event_keys,
)
from continuum_swr_replay.analysis.shared_statistics import animal_session_values
from continuum_swr_replay.paths import inventory_comparison_root
from continuum_swr_replay.runs.io import ok_table_paths, read_manifest

__all__ = [
    "MATRIX_DETECTORS",
    "agreement_matrix",
    "check_against_directional",
    "read_directional",
    "read_memberships",
]

MATRIX_DETECTORS = (STATE_SPACE, *FIGURE_DETECTORS)
"""The matrix's detectors, in its order: the non-local detector, then the
detectors Figure 2e compares with it (the SWR definitions, MUA and the
Widloski detector at its published settings). The Widloski replay-criteria
cohort is left out: it holds every published-settings event."""

_EVENT_KEYS = ["animal", "day", "epoch", "detector", "event_key"]
_KNOWN = ("matched", "unmatched")
_COUNTS = ["n_eligible", "n_matched"]


def read_directional(run_dir: Path) -> pd.DataFrame:
    """The directional table (by animal) of the inventory comparison run that
    the event features run in ``run_dir`` read, as
    ``nonlocal_comparison.read_comparison`` finds it."""
    inventory = read_manifest(run_dir)["settings"]["input_runs"]["inventory"]
    return pd.read_csv(
        inventory_comparison_root() / inventory / "report" / "directional_by_animal.csv"
    )


def check_against_directional(
    memberships: pd.DataFrame, directional: pd.DataFrame
) -> None:
    """Raise unless the memberships give the directional table's counts.

    Parameters
    ----------
    memberships : pd.DataFrame
        One row per event and other detector with a known membership inside
        the pair's shared exposure: ``detector``, ``other_detector`` and
        ``matched``.
    directional : pd.DataFrame
        The inventory run's directional table (by animal): for each
        ``source_detector`` and ``target_detector``, ``n_eligible`` and
        ``n_matched``.

    Raises
    ------
    ValueError
        If a pair of the memberships' detectors has other counts in the table,
        or is in only one of the two.
    """
    mine = memberships.groupby(["detector", "other_detector"])["matched"].agg(
        n_eligible="size", n_matched="sum"
    )
    detectors = set(memberships["detector"]) | set(memberships["other_detector"])
    theirs = (
        directional[
            directional["source_detector"].isin(detectors)
            & directional["target_detector"].isin(detectors)
        ]
        .groupby(["source_detector", "target_detector"])[_COUNTS]
        .sum()
    )
    theirs = theirs[theirs["n_eligible"] > 0]
    theirs.index.names = mine.index.names
    joined = theirs.join(mine, rsuffix="_events", how="outer")
    if not (
        (joined["n_eligible"] == joined["n_eligible_events"]).all()
        and (joined["n_matched"] == joined["n_matched_events"]).all()
    ):
        raise ValueError(f"memberships do not give the directional counts:\n{joined}")


def read_memberships(
    run_dir: Path,
    directional: pd.DataFrame,
    visits: Mapping[str, Visits],
    event_ids: Iterable[object],
    detectors: tuple[str, ...] = MATRIX_DETECTORS,
) -> pd.DataFrame:
    """Each event's membership against each other detector, over the events
    that start inside a well visit.

    The memberships the directional table counts (known, inside the pair's
    shared exposure) are checked against it over every event; then the events
    that start inside a well visit are kept.

    Parameters
    ----------
    run_dir : Path
        The event features run.
    directional : pd.DataFrame
        The inventory run's directional table.
    visits : Mapping
        Each ok epoch's id to its visits' ``(arrival_times, departure_times)``.
    event_ids : iterable
        The event table's ``event_id`` of the selected non-local events (a
        non-local event's native key in the run is its ``event_id``).
    detectors : tuple of str
        The detectors compared.

    Returns
    -------
    pd.DataFrame
        One row per kept event and other detector: the session columns,
        ``detector``, ``event_key``, ``other_detector`` and ``matched``.

    Raises
    ------
    ValueError
        Unless the memberships give the directional table's counts, or if a
        membership's event has no row in the run's features tables.
    """
    names = list(detectors)
    memberships = pd.concat(
        (
            pd.read_parquet(
                path,
                columns=[
                    *_EVENT_KEYS,
                    "other_detector",
                    "within_shared_exposure",
                    "membership",
                ],
                filters=[("detector", "in", names), ("other_detector", "in", names)],
            )
            for path in ok_table_paths(run_dir, "pair_membership")
        ),
        ignore_index=True,
    )
    kept = memberships[
        memberships["membership"].isin(_KNOWN)
        & memberships["within_shared_exposure"].astype(bool)
    ]
    kept = kept.assign(matched=kept["membership"] == "matched").drop(
        columns=["membership", "within_shared_exposure"]
    )
    check_against_directional(kept, directional)
    kept = kept.merge(
        visit_starts(run_dir, visits), on=_EVENT_KEYS, how="left", validate="m:1"
    )
    if kept["starts_in_well_visit"].isna().any():
        raise ValueError("a compared event has no row in the run's features tables")
    nonlocal_event = (kept["detector"] == STATE_SPACE).to_numpy()
    selected = native_event_keys(kept["event_key"]).isin(
        {str(event_id) for event_id in event_ids}
    )
    inside = np.where(
        nonlocal_event,
        selected.to_numpy(),
        kept["starts_in_well_visit"].to_numpy(dtype=bool),
    )
    return kept.loc[inside].drop(columns="starts_in_well_visit").reset_index(drop=True)


def agreement_matrix(
    memberships: pd.DataFrame, detectors: tuple[str, ...] = MATRIX_DETECTORS
) -> pd.DataFrame:
    """For each ordered pair of detectors, the share of the source's events
    that an event of the target overlaps.

    Parameters
    ----------
    memberships : pd.DataFrame
        :func:`read_memberships`: one row per event and other detector, with
        ``matched`` and the session columns.
    detectors : tuple of str
        The detectors, in the order returned.

    Returns
    -------
    matrix : pd.DataFrame, shape (n_detectors * (n_detectors - 1), 3)
        Indexed by ``source`` and ``target``, the sources in ``detectors``'
        order and each one's targets in that order: ``animal_mean``, the mean
        over animals of each animal's mean over its epochs of the epoch's
        share of the source's events that the target overlaps; ``animals``,
        those animals' shares (an array, in the animals' sorted order); and
        ``n_events``, the source's events counted. A pair with no event has a
        NaN mean and no animal.
    """
    rows = {}
    by_pair = dict(tuple(memberships.groupby(["detector", "other_detector"])))
    for source, target in permutations(detectors, 2):
        mine = by_pair.get((source, target), memberships.iloc[:0])
        animals = animal_session_values(
            mine["matched"].astype(float),
            mine["animal"],
            mine[["day", "epoch"]],
            "mean",
        )
        rows[(source, target)] = {
            "animal_mean": animals.mean() if len(animals) else np.nan,
            "animals": animals.to_numpy(),
            "n_events": len(mine),
        }
    return pd.DataFrame.from_dict(rows, orient="index").rename_axis(
        ["source", "target"]
    )
