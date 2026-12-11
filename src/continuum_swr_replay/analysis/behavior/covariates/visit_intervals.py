"""An epoch's well-visit intervals, from its cached port experiences.

:func:`well_visit_times` reads an epoch's port experiences from the session cache
(``continuum_swr_replay.session_cache``) and gives each well visit's first
poke-in and its end; ``event_definition.well_visits.in_well_visit`` takes the two
arrays. :func:`analyzed_visits` gives the visits of the setting
(``session_cache.VISIT_END``) with the epoch's active analysis exclusions: what
the per-sample selections (``well_visits.in_analyzed_visit_time``) take. Whether
an output whose content depends on the visits was made from the present cache
entries is ``cohort_selection.time_mask_staleness``.
"""

from __future__ import annotations

from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd

from continuum_swr_replay import session_cache
from continuum_swr_replay.analysis.event_definition.analysis_exclusions import (
    ActiveExclusions,
    active_epoch_exclusions,
)
from continuum_swr_replay.session_cache import (
    cached_port_experiences,
)

from .history import prepare_port_experiences

__all__ = [
    "AnalyzedVisits",
    "analyzed_visits",
    "prepared_port_experiences",
    "well_visit_times",
]


def prepared_port_experiences(
    epoch_id: str, *, visit_end: str, cache_dir: Path | None = None
) -> pd.DataFrame:
    """An epoch's port experiences from the session cache only, prepared
    (``prepare_port_experiences``): each visit ends at `visit_end`.

    Parameters
    ----------
    epoch_id : str
        The cache's key, such as ``"chimi20200212_02_r1_HPC"``.
    visit_end : str
        Which end defines a visit (``session_cache.VISIT_ENDS``); the callers
        pass the setting, ``session_cache.VISIT_END``.
    cache_dir : Path, optional
        The cache folder (default ``session_cache.session_cache_dir``).

    Raises
    ------
    FileNotFoundError
        If the epoch has no cache entry.
    ValueError
        If its entry is off the current behavioral-context contract.
    """
    return prepare_port_experiences(
        cached_port_experiences(epoch_id, cache_dir=cache_dir), visit_end=visit_end
    )


def well_visit_times(
    epoch_id: str, *, visit_end: str, cache_dir: Path | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """An epoch's well visits: each one's first poke-in and its end.

    A well visit is one port experience, from ``arrival_time`` (the first
    nose-poke in at a well) to its end (``visit_end``: its last nose poke, the
    end of the last bout that the turned-around rule keeps, or its final beam
    break), read from the session cache only
    (``session_cache.cached_port_experiences``) and prepared by
    ``prepare_port_experiences``. ``event_definition.well_visits.in_well_visit``
    takes the two arrays.

    Parameters
    ----------
    epoch_id : str
        The epoch identifier, such as ``"chimi20200212_02_r1_HPC"``: the
        cache's key.
    visit_end : str
        Which end defines a visit (``session_cache.VISIT_ENDS``); the callers
        pass the setting, ``session_cache.VISIT_END``.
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
    experiences = prepared_port_experiences(
        epoch_id, visit_end=visit_end, cache_dir=cache_dir
    )
    return (
        experiences["arrival_time"].to_numpy(dtype=float),
        experiences["departure_time"].to_numpy(dtype=float),
    )


class AnalyzedVisits(NamedTuple):
    """An epoch's well visits and the analysis exclusions that cut them."""

    arrival_times: np.ndarray
    """Each visit's first poke-in (s), shape (n_visits,), ascending."""
    departure_times: np.ndarray
    """Each visit's end (s), shape (n_visits,)."""
    exclusions: ActiveExclusions
    """The epoch's intervals of the active reasons."""


def analyzed_visits(epoch_id: str) -> AnalyzedVisits:
    """The epoch's well visits, each to the end the setting picks
    (:func:`well_visit_times` at ``session_cache.VISIT_END``), and its active
    analysis exclusions (``analysis_exclusions.active_epoch_exclusions``, the
    default reasons)."""
    return AnalyzedVisits(
        *well_visit_times(epoch_id, visit_end=session_cache.VISIT_END),
        exclusions=active_epoch_exclusions(epoch_id),
    )
