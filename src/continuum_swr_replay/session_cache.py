"""The behavioral session cache: the per-epoch pickle of the Spyglass trials,
port experiences and track graph that the table builders write and every
analysis that needs an epoch's well visits reads.

Where it is (:func:`session_cache_dir`, read at call time under
``paths.replay_content_dir()``; every reader takes a ``cache_dir`` that defaults
to it), the version of an entry (``tables.versions.BEHAVIORAL_CONTEXT_CACHE_VERSION``,
in the entry's path), reading and checking an entry (:func:`load_behavioral_context`,
which fetches and rewrites a missing or off-contract entry, and
:func:`cached_port_experiences`, which only reads), and the record an output
keeps of the entries it read (:func:`session_cache_record`, checked by
:func:`session_cache_staleness`). The well-visit intervals derived from an
entry are ``analysis.behavior.covariates.visit_intervals``.
"""

from __future__ import annotations

import logging
import pickle
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

import pandas as pd

from continuum_swr_replay.data_loaders.trials import (
    validate_port_experience_pump_audit,
)
from continuum_swr_replay.data_types import SessionDataKeys
from continuum_swr_replay.paths import replay_content_dir
from continuum_swr_replay.runs.io import files_sha256
from continuum_swr_replay.runs.staleness import recorded_sha256
from continuum_swr_replay.tables.io import write_atomically
from continuum_swr_replay.tables.versions import (
    BEHAVIORAL_CONTEXT_CACHE_VERSION,  # value centralized in versions.py
    assert_versions_compatible,
)


def session_cache_dir() -> Path:
    """The default session cache, ``<replay_content_dir()>/_session_cache``,
    read at call time.

    The per-session cache of the Spyglass-sourced behavioral context and track
    graph, populated on every full run and read by ``--from-cache`` to skip
    ``load_data``. Every reader of the cache takes a ``cache_dir`` that
    defaults to this folder; a command that reads another folder
    (``--behavior-cache-dir``, or the table driver's output folder's
    ``_session_cache``) passes it down.
    """
    return replay_content_dir() / "_session_cache"


PORT_EXPERIENCE_CACHE_COLUMNS = (
    "is_boundary_derived",
    "outcome_observed",
    "first_poke_in_time",
    "first_poke_out_time",
    "final_poke_out_time",
    "n_physical_poke_bouts",
)


# Written by ``load_data`` under the Comrie-aligned final-exit trial contract.
# Their absence dates a cache entry to an earlier behavioral definition. The
# versioned directory ensures those older inputs remain available for parity
# comparisons rather than being overwritten or reinterpreted.
OUTCOME_CLOCK_TRIAL_COLUMNS = (
    "reward_on_time",
    "outcome_known_time",
    "movement_start_time",
    "destination_first_poke_in_time",
    "destination_first_poke_out_time",
)


def behavioral_context_cache_path(
    session: dict, *, cache_dir: Path | None = None
) -> Path:
    """Return the versioned cache path without mutating an older cache bundle.

    ``cache_dir`` is the cache folder (default :func:`session_cache_dir`).
    """
    return (
        (session_cache_dir() if cache_dir is None else cache_dir)
        / BEHAVIORAL_CONTEXT_CACHE_VERSION
        / f"{session['session_id']}.pkl"
    )


def _behavioral_cache_version_error(cache_version: object) -> str | None:
    """Why a cache entry's stamp is unusable, or ``None`` when it is current.

    A mismatch is a cache *miss*, not an error: the entry is ignored and the
    session re-fetched. The comparison itself goes through the centralized
    version check so the cache and the covariate contract cannot drift apart.
    """
    if cache_version is None:
        return "entry carries no behavioral-context version stamp"
    try:
        assert_versions_compatible(behavioral_context_cache_version=str(cache_version))
    except ValueError as exc:
        return str(exc)
    return None


def _read_cache_entry(cache_path: Path) -> dict:
    """The pickled behavioral context at ``cache_path``."""
    with open(cache_path, "rb") as f:
        return pickle.load(f)


def _cache_entry_problem(cached: dict) -> str | None:
    """Why a cache entry is off the current behavioral-context contract, or None.

    The entry's version stamp, its trials' outcome-clock columns, its port
    experiences' columns and their pump audit are checked, in that order;
    the first that fails is named.
    """
    cache_version_error = _behavioral_cache_version_error(
        cached.get("cache_schema_version")
    )
    if cache_version_error is not None:
        return f"is off the current behavioral-context contract ({cache_version_error})"
    stale_trials = [
        column
        for column in OUTCOME_CLOCK_TRIAL_COLUMNS
        if column not in cached["trials"].columns
    ]
    if stale_trials:
        return f"predates the outcome clock (missing {', '.join(stale_trials)})"
    experiences = cached.get("port_experiences")
    stale_experiences = (
        list(PORT_EXPERIENCE_CACHE_COLUMNS)
        if experiences is None
        else [
            column
            for column in PORT_EXPERIENCE_CACHE_COLUMNS
            if column not in experiences.columns
        ]
    )
    if stale_experiences:
        return (
            "predates the physical-poke experience contract "
            f"(missing {', '.join(stale_experiences)})"
        )
    try:
        validate_port_experience_pump_audit(experiences)
    except (KeyError, ValueError) as exc:
        return f"has invalid post-recovery pump audit metadata ({exc})"
    return None


def load_behavioral_context(
    session: dict, *, from_cache: bool, cache_dir: Path | None = None
) -> tuple[pd.DataFrame | None, pd.DataFrame | None, object | None, bool]:
    """Return trials, port experiences, graph, and cache status.

    These behavioral inputs are pulled from Spyglass (the ~3 h cost of a full
    run) and pickled to
    ``cache_dir`` (default :func:`session_cache_dir`) keyed by ``session_id``
    so a covariate-only
    rebuild (``from_cache=True``) can skip ``load_data`` entirely.

    ``from_cache=True`` reads the cache when present and otherwise falls back
    to Spyglass (and refreshes the cache) so a session is never dropped for a
    missing entry. ``from_cache=False`` always queries Spyglass and rewrites
    the cache, keeping it fresh after every real regen. ``hit_cache`` reports
    whether the values came from the cache (vs Spyglass). The returned inputs
    are ``None`` when the session cannot be loaded.

    Cache paths and payloads are versioned by the behavioral derivation contract.
    A new contract writes to a new subdirectory, preserving older caches for
    explicit old/new comparison. Missing/mismatched versions or required columns
    are treated as cache misses and re-fetched from Spyglass; they are never
    silently interpreted under the current covariate definition.
    """
    cache_path = behavioral_context_cache_path(session, cache_dir=cache_dir)
    if from_cache and cache_path.exists():
        cached = _read_cache_entry(cache_path)
        problem = _cache_entry_problem(cached)
        if problem is None:
            return (
                cached["trials"],
                cached["port_experiences"],
                cached["track_graph"],
                True,
            )
        logging.warning(
            "session cache entry %s %s; ignoring it and re-fetching from Spyglass",
            cache_path.name,
            problem,
        )

    # Imported lazily: `data_loaders` imports `spyglass.common` at module top
    # level, which opens a DataJoint connection. Keeping this out of module
    # scope lets --help and tests run offline, and --from-cache (with a warm
    # cache) fetch nothing per session. Every run still reads the database
    # once, when find_sessions checks the epoch register against
    # get_epoch_info.
    from continuum_swr_replay.data_loaders import load_data

    data = load_data(
        session["nwb_file_name"],
        session["epoch_name"],
        include=frozenset({SessionDataKeys.TRIALS, SessionDataKeys.PORT_EXPERIENCES}),
    )
    trials = data.get("trials")
    port_experiences = data.get("port_experiences")
    track_graph = data.get("track_graph")
    if trials is not None and port_experiences is not None and track_graph is not None:
        validate_port_experience_pump_audit(port_experiences)
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        # Atomic write: two sibling shards can target this shared cache dir, and
        # a crash or concurrent write to the same path would otherwise leave a
        # truncated pickle that the next read fails on.
        context = {
            "cache_schema_version": BEHAVIORAL_CONTEXT_CACHE_VERSION,
            "trials": trials,
            "port_experiences": port_experiences,
            "track_graph": track_graph,
        }

        def write_cache(path: Path) -> None:
            with path.open("wb") as f:
                pickle.dump(context, f)

        write_atomically(cache_path, write_cache)
    return trials, port_experiences, track_graph, False


def cached_port_experiences(
    epoch_id: str, *, cache_dir: Path | None = None
) -> pd.DataFrame:
    """An epoch's port experiences, read from the session cache only.

    Read from the behavioral-context cache entry the table builders wrote
    (:func:`behavioral_context_cache_path`) and checked as
    :func:`load_behavioral_context` checks an entry. Only the cache is read:
    a missing or off-contract entry is refused, never re-fetched from
    Spyglass, and nothing is written.

    Parameters
    ----------
    epoch_id : str
        The epoch identifier, such as ``"chimi20200212_02_r1_HPC"``: the
        cache's key.
    cache_dir : Path, optional
        The cache folder (default :func:`session_cache_dir`).

    Returns
    -------
    pd.DataFrame
        The entry's port experiences, one row per well visit, as cached.

    Raises
    ------
    FileNotFoundError
        If the epoch has no cache entry.
    ValueError
        If its entry is off the current behavioral-context contract.
    """
    return _checked_cache_entry(epoch_id, cache_dir)["port_experiences"]


def cached_track_graph(epoch_id: str, *, cache_dir: Path | None = None) -> Any:
    """An epoch's track graph (a ``networkx.Graph``), read from the session
    cache only, as :func:`cached_port_experiences` reads its visits.

    Raises
    ------
    FileNotFoundError
        If the epoch has no cache entry.
    ValueError
        If its entry is off the current behavioral-context contract.
    """
    return _checked_cache_entry(epoch_id, cache_dir)["track_graph"]


def _checked_cache_entry(epoch_id: str, cache_dir: Path | None) -> dict:
    """The epoch's cache entry, checked; never fetched or written."""
    cache_path = behavioral_context_cache_path(
        {"session_id": epoch_id}, cache_dir=cache_dir
    )
    if not cache_path.exists():
        raise FileNotFoundError(
            f"{epoch_id} has no session cache entry ({cache_path}); the table "
            "builders write it"
        )
    cached = _read_cache_entry(cache_path)
    problem = _cache_entry_problem(cached)
    if problem is not None:
        raise ValueError(f"session cache entry {cache_path} {problem}")
    return cached


def session_cache_record(
    epoch_ids: Iterable[str], *, cache_dir: Path | None = None
) -> dict[str, object]:
    """The record a time-masked output keeps of the well visits it read.

    An output whose content depends on the visits (quiet rest, immobile time
    or bouts inside a visit) records one SHA-256 over the session-cache
    entries of the epochs it read (``runs.io.files_sha256``), under
    ``session_cache`` in its manifest, so that a refreshed cache cannot pass
    as the one it was made from (:func:`session_cache_staleness`).

    Parameters
    ----------
    epoch_ids : iterable of str
        The epochs the output read the visits of.
    cache_dir : Path, optional
        The cache folder they were read from (default
        :func:`session_cache_dir`).

    Returns
    -------
    dict
        ``path`` (the cache folder), ``n_files`` and ``sha256``.

    Raises
    ------
    FileNotFoundError
        If an epoch has no cache entry.
    """
    paths = [
        behavioral_context_cache_path({"session_id": identifier}, cache_dir=cache_dir)
        for identifier in sorted(set(epoch_ids))
    ]
    folder = session_cache_dir() if cache_dir is None else cache_dir
    return {
        "path": str(folder / BEHAVIORAL_CONTEXT_CACHE_VERSION),
        "n_files": len(paths),
        "sha256": files_sha256(paths),
    }


def session_cache_staleness(
    manifest: Mapping[str, Any],
    epoch_ids: Iterable[str],
    what: str,
    *,
    cache_dir: Path | None = None,
) -> str | None:
    """Why a time-masked output was not made from the current well visits, or None.

    Parameters
    ----------
    manifest : Mapping
        The output's manifest, with its ``session_cache`` record
        (:func:`session_cache_record`).
    epoch_ids : iterable of str
        The epochs the output holds; the current digest is taken over their
        cache entries.
    what : str
        The output, for the note.
    cache_dir : Path, optional
        The cache folder (default :func:`session_cache_dir`).

    Raises
    ------
    FileNotFoundError
        If an epoch has no cache entry.
    """
    recorded = recorded_sha256(manifest, "session_cache")
    if recorded is None:
        return f"{what} records no session-cache SHA-256; rerun it before citing"
    current = session_cache_record(epoch_ids, cache_dir=cache_dir)["sha256"]
    if recorded != current:
        return (
            f"{what} was made from other well visits than the current session "
            f"cache's (sha256 {recorded[:12]}, current {current[:12]}); rerun it "
            "before citing"
        )
    return None
