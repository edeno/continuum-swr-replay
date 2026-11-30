"""Stable row identities: the ``event_id`` and ``stop_id`` hashes.

Both are 63-bit ``pd.util.hash_pandas_object`` digests of a natural key, so a
row keeps the same id across runs, across row orderings, and across the
independent passes that build the event tables -- which is what lets those
passes be joined on the id rather than on position. Changing what goes into a
hash renumbers every downstream table, so the two functions live here, alone,
where that consequence is visible.

A non-local event's natural key is its session and its first sample's time on
the decode grid, not its label: a label is the event's place in the epoch's
numbering and shifts when an earlier event is added or removed, so an id made
from it would name another event under another rule or cohort (until
2026-11-30 it did).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

__all__ = [
    "hash_event_id",
    "hash_stop_id",
    "validate_event_ids",
]


def hash_event_id(
    events: pd.DataFrame,
    *,
    first_sample_col: str = "event_start_s",
) -> np.ndarray:
    """63-bit stable hash of ``(animal, <session date>, epoch, first sample)``.

    The first sample is the time (s) of the event's first sample on the
    decode grid, as the frame stores it, read by its exact float64 bits. Two
    events of one epoch never share a first sample, the time does not change
    when other events are added or removed, and a frame made again from the
    same timestamps gives the same bits. The time, not the sample's index, is
    used so that the id does not depend on where the epoch's time axis starts.

    The session-date column is read by value, so the hash is identical whether
    the frame spells it ``session_date`` (canonical, repository-owned tables) or
    ``day`` (the intermediate classified event table, not covariate-stamped).
    ``pd.util.hash_pandas_object`` ignores column labels, so the two spellings
    hash to the same id and still match across the event/classified merge.

    Parameters
    ----------
    events : pd.DataFrame, shape (n_events, ...)
        ``animal``, ``session_date`` (or ``day``), ``epoch`` and
        `first_sample_col`.
    first_sample_col : str, optional
        The column of first-sample times, by default ``event_start_s``.

    Returns
    -------
    np.ndarray of uint64, shape (n_events,)
        Below ``2**63``.

    Raises
    ------
    ValueError
        If a first-sample time is not finite.
    """
    first_sample = events[first_sample_col].to_numpy(dtype=np.float64)
    if not np.isfinite(first_sample).all():
        raise ValueError(
            f"{int((~np.isfinite(first_sample)).sum())} events have no finite first "
            f"sample time ({first_sample_col!r}); an event_id needs it"
        )
    date_col = "session_date" if "session_date" in events.columns else "day"
    keys = pd.DataFrame(
        {
            "animal": events["animal"].to_numpy(),
            "date": events[date_col].to_numpy(),
            "epoch": events["epoch"].to_numpy(),
            # the exact bits of the time, so equal ids mean equal timestamps
            "first_sample_bits": first_sample.view(np.int64),
        }
    )
    return (pd.util.hash_pandas_object(keys, index=False) % (2**63)).to_numpy()


def validate_event_ids(event_table: pd.DataFrame) -> None:
    """Raise if ``event_id`` has hash collisions after cross-session concat.

    Call this after ``pd.concat`` across sessions to guard against the
    (unlikely but non-zero) birthday-paradox collision in 63-bit hashes.
    """
    n_unique = event_table["event_id"].nunique()
    n_total = len(event_table)
    if n_unique != n_total:
        raise RuntimeError(
            f"event_id hash collision: {n_total} rows but {n_unique} unique IDs"
        )


def hash_stop_id(
    animal: str,
    day: int,
    epoch: str,
    stop_idx: np.ndarray,
    *,
    brain_area: str | None = None,
    event_source: str | None = None,
) -> np.ndarray:
    """63-bit stable hash of ``(animal, day, epoch, stop_idx)`` per bout.

    Optional ``brain_area`` / ``event_source`` keywords are mixed into
    the hash when supplied. ContFrag callers pass them so SWR/MUA and
    HPC/mPFC/OFC stop tables never collide on ``stop_id``. The
    NonLocal pipeline omits both (single-area, single-source by
    construction) and keeps its existing hashes intact.
    """
    keys = pd.DataFrame(
        {
            "animal": animal,
            "day": day,
            "epoch": epoch,
            "stop_idx": np.asarray(stop_idx, dtype=np.int64),
        }
    )
    if brain_area is not None:
        keys["__brain_area"] = brain_area
    if event_source is not None:
        keys["__event_source"] = event_source
    return (pd.util.hash_pandas_object(keys, index=False) % (2**63)).to_numpy()
