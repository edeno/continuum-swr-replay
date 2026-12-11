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

**A visit's two ends.** Each visit of an entry keeps both of its ends: its
final beam break (``departure_time``, ``final_poke_out_time``) and the end of
its last real (nose) poke bout (``last_nose_poke_out_time``), with the number
of bouts rule 1 ignored (``n_ignored_bouts``): a beam break by a turned-around
animal is not a poke (``analysis.event_definition.visit_rules``, the lead's
decision of 2026-12-07). The entry also keeps the epoch's poke bouts with the
rule's evidence (``poke_bouts``, :data:`POKE_BOUT_CACHE_COLUMNS`). Which end
defines a visit is one setting, :data:`VISIT_END` (one of :data:`VISIT_ENDS`),
read when the visits are prepared
(``analysis.behavior.covariates.history.prepare_port_experiences``) and
recorded by :func:`session_cache_record`.
"""

from __future__ import annotations

import logging
import pickle
from collections.abc import Callable, Iterable, Mapping
from pathlib import Path
from typing import Any

import numpy as np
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


VISIT_END_LAST_NOSE_POKE = "last_nose_poke"
"""A visit ends at the end of its last bout that the turned-around rule keeps
(rule 1 of ``event_definition.visit_rules``: a beam break by a turned-around
animal after a real poke of the visit is not a poke; the lead's decision of
2026-12-07). A kept bout need not be a real poke: rule 1 ignores only a far
bout pointing away with an earlier real bout in its visit. The name ("last
nose poke") is the setting's stored value."""

VISIT_END_FINAL_BEAM_BREAK = "final_beam_break"
"""A visit ends at its final beam break, whatever broke the beam (the
definition before 2026-12-07)."""

VISIT_ENDS: tuple[str, ...] = (VISIT_END_LAST_NOSE_POKE, VISIT_END_FINAL_BEAM_BREAK)
"""The two allowed values of :data:`VISIT_END`."""

VISIT_END = VISIT_END_LAST_NOSE_POKE
"""Which end defines a well visit: the one setting, read when called (as
``session_cache.VISIT_END``) where the visits are prepared
(``prepare_port_experiences``), passed explicitly by the callers that build
tables and time bins, and recorded by :func:`session_cache_record`. Changing
it is a rebuild of the tables; every output made with the other end reads as
stale (:func:`session_cache_staleness`)."""

VISIT_END_COLUMN: dict[str, str] = {
    VISIT_END_LAST_NOSE_POKE: "last_nose_poke_out_time",
    VISIT_END_FINAL_BEAM_BREAK: "final_poke_out_time",
}
"""The port-experience column that holds each end."""

VISIT_END_TEXT: dict[str, str] = {
    VISIT_END_LAST_NOSE_POKE: "a visit ends at its last nose poke (a beam break "
    "by a turned-around animal is not a poke)",
    VISIT_END_FINAL_BEAM_BREAK: "a visit ends at its final beam break",
}
"""How an output's recorded text names each end."""


def check_visit_end(visit_end: str | None = None) -> str:
    """`visit_end`, or the setting :data:`VISIT_END` (read now) when None.

    Raises
    ------
    ValueError
        If it is not one of :data:`VISIT_ENDS`.
    """
    chosen = VISIT_END if visit_end is None else visit_end
    if chosen not in VISIT_ENDS:
        raise ValueError(f"visit_end must be one of {VISIT_ENDS}, not {chosen!r}")
    return chosen


VISIT_END_PHRASE: dict[str, str] = {
    VISIT_END_LAST_NOSE_POKE: "the last nose poke",
    VISIT_END_FINAL_BEAM_BREAK: "the final beam break",
}
"""Each end in a sentence."""

TABLE_VISIT_END_ATTR = "visit_end"
"""The ``attrs`` key of a canonical table's stamp: the end its visits used
(:func:`stamp_visit_end`, kept in the parquet file by ``tables.io``)."""

UNSTAMPED_TABLE_VISIT_END = VISIT_END_FINAL_BEAM_BREAK
"""The end of a table without the stamp: every table built before 2026-12-07
ended its visits at the final beam break."""


def stamp_visit_end(frame: pd.DataFrame, visit_end: str) -> pd.DataFrame:
    """Stamp a canonical table (in place, and return it) with the end its
    visits used."""
    frame.attrs[TABLE_VISIT_END_ATTR] = check_visit_end(visit_end)
    return frame


def table_visit_end(attrs: Mapping[str, Any]) -> str:
    """The end a table's visits used: its stamp, or
    :data:`UNSTAMPED_TABLE_VISIT_END` when it has none."""
    return str(attrs.get(TABLE_VISIT_END_ATTR, UNSTAMPED_TABLE_VISIT_END))


def table_visit_end_staleness(
    attrs: Mapping[str, Any], what: str, visit_end: str | None = None
) -> str | None:
    """Why a canonical table was not built with the setting's visit end, or None.

    Parameters
    ----------
    attrs : Mapping
        The table's ``attrs`` (``tables.io.read_attrs`` reads them alone).
    what : str
        The table, for the note.
    visit_end : str, optional
        The end it must have used; default the setting :data:`VISIT_END`.
    """
    built = table_visit_end(attrs)
    setting = check_visit_end(visit_end)
    if built == setting:
        return None
    unstamped = (
        "" if TABLE_VISIT_END_ATTR in attrs else " (no stamp: built before 2026-12-07)"
    )
    return (
        f"{what} was built with the visit ending at {VISIT_END_PHRASE[built]}"
        f"{unstamped}; the setting is {VISIT_END_PHRASE[setting]} "
        "(session_cache.VISIT_END); rebuild the tables before citing"
    )


VISIT_END_LABEL = "visit_end"
"""The column :func:`with_visit_end` adds: which end ``departure_time`` holds."""


def with_visit_end(
    port_experiences: pd.DataFrame, visit_end: str | None = None
) -> pd.DataFrame:
    """The port experiences with ``departure_time`` at the chosen end: the one
    place a visit's end is chosen.

    ``departure_time`` becomes the column of `visit_end`
    (:data:`VISIT_END_COLUMN`) and :data:`VISIT_END_LABEL` names it. With
    `visit_end` None, a frame that already names its end keeps it (a frame
    prepared once is not switched again), one that holds both ends takes the
    setting :data:`VISIT_END` (read now), and one that holds neither (not an
    entry's: a hand-made frame) keeps its ``departure_time`` as its only end.

    Parameters
    ----------
    port_experiences : pd.DataFrame
        An entry's port experiences, or a frame made from them.
    visit_end : str, optional
        One of :data:`VISIT_ENDS`.

    Returns
    -------
    pd.DataFrame
        A copy.

    Raises
    ------
    ValueError
        If `visit_end` is not allowed, or its column is missing.
    """
    out = port_experiences.copy()
    if visit_end is None:
        if VISIT_END_LABEL in out.columns:
            return out
        if not set(VISIT_END_COLUMN.values()) <= set(out.columns):
            return out
    chosen = check_visit_end(visit_end)
    column = VISIT_END_COLUMN[chosen]
    if column not in out.columns:
        raise ValueError(
            f"the port experiences have no {column}: they cannot end at "
            f"{chosen}; rebuild the behavioral-context cache"
        )
    out["departure_time"] = out[column]
    out[VISIT_END_LABEL] = chosen
    return out


def final_beam_break_times(port_experiences: pd.DataFrame) -> np.ndarray:
    """Each visit's final beam break (s): ``final_poke_out_time`` when the frame
    holds it, else its ``departure_time`` (a hand-made frame's only end), the
    clock the trials (``movement_start_time``, ``end_time``) and the omission's
    outcome clock are made on."""
    column = (
        "final_poke_out_time"
        if "final_poke_out_time" in port_experiences.columns
        else "departure_time"
    )
    return port_experiences[column].to_numpy(dtype=float)


def bout_is_poke(poke_bouts: pd.DataFrame, visit_end: str | None = None) -> np.ndarray:
    """Which of an entry's poke bouts are pokes for `visit_end` (default the
    setting): every bout for the final beam break; the bouts the turned-around
    rule keeps (``is_ignored`` False) for the last nose poke."""
    if check_visit_end(visit_end) == VISIT_END_FINAL_BEAM_BREAK:
        return np.ones(len(poke_bouts), dtype=bool)
    return ~poke_bouts["is_ignored"].to_numpy(dtype=bool)


PORT_EXPERIENCE_CACHE_COLUMNS = (
    "is_boundary_derived",
    "outcome_observed",
    "first_poke_in_time",
    "first_poke_out_time",
    "final_poke_out_time",
    "last_nose_poke_out_time",
    "n_ignored_bouts",
    "n_physical_poke_bouts",
)

POKE_BOUT_CACHE_COLUMNS = (
    "experience_id",
    "port",
    "start_time",
    "end_time",
    "head_x_median",
    "head_y_median",
    "port_x_cm",
    "port_y_cm",
    "distance_from_port_cm",
    "angle_from_port_deg",
    "filled_in",
    "n_samples",
    "is_real",
    "is_ignored",
)
"""An entry's ``poke_bouts``: one row per physical poke bout of its visits, in
time order: the visit (``experience_id``), port and times (s), the head's
median position and the port point (cm), the distance (cm) and angle (degrees)
rule 1 reads, whether its position is filled in, its samples, and the rule's
calls (``visit_rules.classify_poke_bouts``)."""

ClassifyBouts = Callable[[dict, pd.DataFrame, Any], tuple[pd.DataFrame, pd.DataFrame]]
"""What turns a fetched session's port experiences and track graph into
its port experiences with both visit ends and its classified poke bouts
(``analysis.event_tables.visit_end_rule.classify_session_bouts``), the bouts'
``attrs`` holding the rule's constants (:data:`VISIT_END_RULES`)."""

VISIT_END_RULES = "visit_end_rules"
"""The key of an entry that holds the constants of the turned-around rule it
was made with (``event_definition.visit_rules.visit_end_rule_constants``, by
their lower-case names): the classifier puts them in the poke bouts' ``attrs``
and the entry keeps them. An entry without them was made before they were
recorded: it is read as usual, and an output made from it records no
``visit_end_rules`` (:func:`entries_visit_end_rules`), so it reads as stale."""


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
    rules = cached.get(VISIT_END_RULES)
    if rules is not None and not isinstance(rules, Mapping):
        return f"has malformed {VISIT_END_RULES} ({rules!r})"
    return _poke_bouts_problem(experiences, cached.get("poke_bouts"))


def bout_visit_ends(
    visit: np.ndarray, end_time: np.ndarray, is_ignored: np.ndarray
) -> pd.DataFrame:
    """Each visit's two ends from its classified poke bouts: the end of its
    last bout (``final_poke_out_time``, its final beam break), the end of its
    last bout that the turned-around rule keeps (``last_nose_poke_out_time``;
    NaN for a visit that keeps none) and its ignored bouts
    (``n_ignored_bouts``).

    Parameters
    ----------
    visit, end_time, is_ignored : np.ndarray, shape (n_bouts,)
        Each bout's visit, end (s) and whether rule 1 ignores it.

    Returns
    -------
    pd.DataFrame
        One row per visit, indexed by ``visit`` in ascending order.
    """
    ends = np.asarray(end_time, dtype=float)
    ignored = np.asarray(is_ignored, dtype=bool)
    grouped = pd.DataFrame(
        {
            "visit": np.asarray(visit, dtype=np.int64),
            "end": ends,
            "kept_end": np.where(ignored, np.nan, ends),
            "ignored": ignored.astype(np.int64),
        }
    ).groupby("visit", sort=True)
    return pd.DataFrame(
        {
            "final_poke_out_time": grouped["end"].max(),
            "last_nose_poke_out_time": grouped["kept_end"].max(),
            "n_ignored_bouts": grouped["ignored"].sum().astype(np.int64),
        }
    )


def _poke_bouts_problem(
    experiences: pd.DataFrame, bouts: pd.DataFrame | None
) -> str | None:
    """Why an entry's poke bouts do not hold its visits' two ends, or None.

    The bouts of each visit must start at its first poke-in, end at its final
    beam break, and the last bout that the turned-around rule keeps end at its
    last nose poke, with as many
    ignored bouts as the visit counts.
    """
    if bouts is None:
        return "has no classified poke bouts (poke_bouts)"
    missing = [c for c in POKE_BOUT_CACHE_COLUMNS if c not in bouts.columns]
    if missing:
        return f"has poke bouts without {', '.join(missing)}"
    visit = bouts["experience_id"].to_numpy(dtype=np.int64)
    ids = experiences["experience_id"].to_numpy(dtype=np.int64)
    if not np.array_equal(np.unique(visit), np.sort(ids)):
        return "has poke bouts of other visits than its port experiences"
    ends = bout_visit_ends(
        visit,
        bouts["end_time"].to_numpy(dtype=float),
        bouts["is_ignored"].to_numpy(dtype=bool),
    )
    by_visit = experiences.set_index("experience_id")
    checks = {
        "first_poke_in_time": pd.Series(bouts["start_time"].to_numpy(dtype=float))
        .groupby(visit)
        .min(),
        **{column: ends[column] for column in ends.columns},
    }
    for column, value in checks.items():
        stored = by_visit.loc[value.index, column].to_numpy(dtype=float)
        if not np.array_equal(stored, value.to_numpy(dtype=float)):
            return f"has poke bouts that disagree with its visits' {column}"
    return None


def load_behavioral_context(
    session: dict,
    *,
    from_cache: bool,
    cache_dir: Path | None = None,
    classify_bouts: ClassifyBouts | None = None,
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

    A fetched session's poke bouts are classified by ``classify_bouts``
    (:data:`ClassifyBouts`), which adds both visit ends to its port
    experiences; the entry written keeps both ends and the bouts. A fetch
    without it is refused.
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

    if classify_bouts is None:
        raise ValueError(
            f"{session['session_id']} must be fetched, and an entry is written "
            "only with its classified poke bouts: pass classify_bouts"
        )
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
        port_experiences, poke_bouts = classify_bouts(
            session, port_experiences, track_graph
        )
        problem = _poke_bouts_problem(port_experiences, poke_bouts)
        if problem is not None:
            raise ValueError(f"{session['session_id']}: the classified entry {problem}")
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        # Atomic write: two sibling shards can target this shared cache dir, and
        # a crash or concurrent write to the same path would otherwise leave a
        # truncated pickle that the next read fails on.
        context = {
            "cache_schema_version": BEHAVIORAL_CONTEXT_CACHE_VERSION,
            "trials": trials,
            "port_experiences": port_experiences,
            "poke_bouts": poke_bouts,
            "track_graph": track_graph,
            VISIT_END_RULES: poke_bouts.attrs.get(VISIT_END_RULES),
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
    return cached_entry(epoch_id, cache_dir=cache_dir)["port_experiences"]


def cached_poke_bouts(epoch_id: str, *, cache_dir: Path | None = None) -> pd.DataFrame:
    """An epoch's classified poke bouts (:data:`POKE_BOUT_CACHE_COLUMNS`), read
    from the session cache only, as :func:`cached_port_experiences` reads its
    visits: the evidence for each visit's last nose poke (the end of its last
    bout that the turned-around rule keeps).

    Raises
    ------
    FileNotFoundError
        If the epoch has no cache entry.
    ValueError
        If its entry is off the current behavioral-context contract.
    """
    bouts: pd.DataFrame = cached_entry(epoch_id, cache_dir=cache_dir)["poke_bouts"]
    return bouts


def cached_entry(epoch_id: str, *, cache_dir: Path | None = None) -> dict:
    """An epoch's whole session cache entry (its ``port_experiences``,
    ``poke_bouts``, ``track_graph``, ...), read once from the cache only and
    checked as :func:`cached_port_experiences` checks it: for a reader that
    needs several of its parts.

    Raises
    ------
    FileNotFoundError
        If the epoch has no cache entry.
    ValueError
        If its entry is off the current behavioral-context contract.
    """
    cache_path = behavioral_context_cache_path(
        {"session_id": epoch_id}, cache_dir=cache_dir
    )
    if not cache_path.exists():
        raise FileNotFoundError(
            f"{epoch_id} has no session cache entry ({cache_path}); rebuild the "
            "behavioral-context cache (scripts/tables/prepare_replay_content_data.py "
            "--cache-only)"
        )
    cached = _read_cache_entry(cache_path)
    problem = _cache_entry_problem(cached)
    if problem is not None:
        raise ValueError(
            f"session cache entry {cache_path} {problem}; rebuild the "
            "behavioral-context cache"
        )
    return cached


def entries_visit_end_rules(
    epoch_ids: Iterable[str], *, cache_dir: Path | None = None
) -> dict | str | None:
    """The constants of the turned-around rule that the session cache entries
    of these epochs were made with (:data:`VISIT_END_RULES`): what an output
    made from them records (``analysis_rules``, ``visit_end_rules``).

    Returns
    -------
    dict, str or None
        The entries' one set; None when an entry records none (made before
        they were recorded); a text when the entries record different sets.

    Raises
    ------
    FileNotFoundError
        If an epoch has no cache entry.
    """
    found = []
    for identifier in sorted(set(epoch_ids)):
        path = behavioral_context_cache_path(
            {"session_id": identifier}, cache_dir=cache_dir
        )
        rules = _read_cache_entry(path).get(VISIT_END_RULES)
        if rules is None:
            return None
        if dict(rules) not in found:
            found.append(dict(rules))
    if len(found) > 1:
        return "the session cache entries were made with different visit-end rules"
    return found[0] if found else None


def session_cache_record(
    epoch_ids: Iterable[str],
    *,
    cache_dir: Path | None = None,
    visit_end: str | None = None,
) -> dict[str, object]:
    """The record a time-masked output keeps of the well visits it read.

    An output whose content depends on the visits (quiet rest, immobile time
    or bouts inside a visit) records one SHA-256 over the session-cache
    entries of the epochs it read (``runs.io.files_sha256``) and which end
    defined a visit, under ``session_cache`` in its manifest, so that a
    refreshed cache or the other end cannot pass as the visits it was made
    from (:func:`session_cache_staleness`).

    Parameters
    ----------
    epoch_ids : iterable of str
        The epochs the output read the visits of.
    cache_dir : Path, optional
        The cache folder they were read from (default
        :func:`session_cache_dir`).
    visit_end : str, optional
        The end the output's visits used (:data:`VISIT_ENDS`); default the
        setting :data:`VISIT_END`.

    Returns
    -------
    dict
        ``path`` (the cache folder), ``n_files``, ``sha256`` and
        ``visit_end``.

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
        "visit_end": check_visit_end(visit_end),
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
    current = session_cache_record(epoch_ids, cache_dir=cache_dir)
    if recorded != current["sha256"]:
        return (
            f"{what} was made from other well visits than the current session "
            f"cache's (sha256 {recorded[:12]}, current {current['sha256'][:12]}); "
            "rerun it before citing"
        )
    record = manifest.get("session_cache") or manifest.get("inputs", {}).get(
        "session_cache", {}
    )
    recorded_end = record.get("visit_end")
    if recorded_end != current["visit_end"]:
        return (
            f"{what} was made with visits that end at "
            f"{recorded_end or 'an unrecorded end'}, not at the setting's "
            f"{current['visit_end']} (session_cache.VISIT_END); rerun it before "
            "citing"
        )
    return None
