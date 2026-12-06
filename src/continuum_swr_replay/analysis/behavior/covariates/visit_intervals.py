"""An epoch's well-visit intervals, from its cached port experiences, and
whether an output was made from the present ones.

:func:`well_visit_times` reads an epoch's port experiences from the session cache
(``continuum_swr_replay.session_cache``) and gives each well visit's first
poke-in and final poke-out; ``event_definition.well_visits.in_well_visit`` takes
the two arrays. :func:`time_mask_staleness` says whether an output whose content
depends on the visits was made over the analyses' subset and from the present
cache entries.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

import numpy as np

from continuum_swr_replay.analysis.event_definition.cohort_selection import (
    subset_staleness,
)
from continuum_swr_replay.session_cache import (
    cached_port_experiences,
    session_cache_staleness,
)

from .history import prepare_port_experiences

__all__ = ["time_mask_staleness", "well_visit_times"]


def well_visit_times(
    epoch_id: str, *, cache_dir: Path | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """An epoch's well visits: each one's first poke-in and final poke-out.

    A well visit is one port experience, from ``arrival_time`` (the first
    nose-poke in at a well) to ``departure_time`` (the final poke-out there),
    read from the session cache only (``session_cache.cached_port_experiences``).
    ``event_definition.well_visits.in_well_visit`` takes the two arrays.

    Parameters
    ----------
    epoch_id : str
        The epoch identifier, such as ``"chimi20200212_02_r1_HPC"``: the
        cache's key.
    cache_dir : Path, optional
        The cache folder (default ``session_cache.session_cache_dir``).

    Returns
    -------
    arrival_times, departure_times : np.ndarray, each shape (n_visits,)
        Seconds, in visit order (``arrival_times`` ascending).

    Raises
    ------
    FileNotFoundError
        If the epoch has no cache entry.
    ValueError
        If its entry is off the current behavioral-context contract.
    """
    experiences = prepare_port_experiences(
        cached_port_experiences(epoch_id, cache_dir=cache_dir)
    )
    return (
        experiences["arrival_time"].to_numpy(dtype=float),
        experiences["departure_time"].to_numpy(dtype=float),
    )


def time_mask_staleness(
    manifest: Mapping[str, Any],
    epoch_ids: Iterable[str],
    what: str,
    *,
    cache_dir: Path | None = None,
) -> str | None:
    """Why a time-masked output is not over the analyses' subset and the current
    well visits, or None: ``cohort_selection.subset_staleness`` and
    ``session_cache.session_cache_staleness`` (in ``cache_dir``, default
    ``session_cache_dir``), joined."""
    notes = [
        subset_staleness(manifest, what),
        session_cache_staleness(manifest, epoch_ids, what, cache_dir=cache_dir),
    ]
    return "; ".join(note for note in notes if note) or None
