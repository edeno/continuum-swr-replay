"""An epoch's well-visit intervals, from its cached port experiences.

:func:`well_visit_times` reads an epoch's port experiences from the session cache
(``continuum_swr_replay.session_cache``) and gives each well visit's first
poke-in and final poke-out; ``event_definition.well_visits.in_well_visit`` takes
the two arrays. Whether an output whose content depends on the visits was made
from the present cache entries is ``cohort_selection.time_mask_staleness``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from continuum_swr_replay.session_cache import (
    cached_port_experiences,
)

from .history import prepare_port_experiences

__all__ = ["well_visit_times"]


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
