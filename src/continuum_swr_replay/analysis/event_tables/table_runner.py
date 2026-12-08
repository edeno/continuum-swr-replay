"""The runner parts the table drivers share.

The drivers in ``scripts/tables`` import it.
It selects the sessions a build covers (:func:`find_sessions`), fills the
behavioral session cache without building tables
(:func:`populate_behavioral_context_cache`), builds the stop table alone for the
qvals bootstrap (:func:`build_stop_table_scope`, which refuses to overwrite a
complete one, :func:`refuse_to_clobber_complete_stop_table`), reads the
per-animal shards a split build writes (:func:`read_disjoint_shards`), checks a
full build's stops against its events (:func:`check_selected_event_sum`) and
publishes a finished table set (:func:`publish_replay_tables`). The tables
themselves are built by ``continuum_swr_replay.analysis.event_tables.prepare_data``.
(The ContFrag table build that shared these was retired on 2026-12-05.)

It sets no log format: each driver's ``main`` does.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any, TypeVar

import pandas as pd
import pyarrow.parquet as pq

from continuum_swr_replay import pinned_runs

try:  # datajoint does not connect on import; guard so offline runs still work
    from datajoint.errors import DataJointError
except ImportError:  # pragma: no cover - datajoint always present in practice

    class DataJointError(Exception):
        """Placeholder so the skip clause is well-formed without datajoint."""


from continuum_swr_replay.analysis.behavior.covariates.history import (
    prepare_port_experiences,
)
from continuum_swr_replay.analysis.detection.nonlocal_events import (
    validate_dot_event_contract,
)
from continuum_swr_replay.analysis.event_definition.analysis_exclusions import (
    table_exclusions_run,
)
from continuum_swr_replay.analysis.event_definition.analyzed_time import (
    publish_swr_table,
    read_dot_with_swr_source,
    require_swr_source,
    stamp_swr_source,
)
from continuum_swr_replay.analysis.event_definition.cohort_selection import (
    stamp_table_rules,
)
from continuum_swr_replay.analysis.event_definition.swr_source import swr_epoch_id
from continuum_swr_replay.analysis.event_tables.stop_table import build_stop_table
from continuum_swr_replay.analysis.event_tables.visit_end_rule import (
    classify_session_bouts,
)
from continuum_swr_replay.data_loaders.epoch_register import analyzed_epochs
from continuum_swr_replay.decoding.files import decode_paths
from continuum_swr_replay.decoding.identifiers import (
    parse_nwb_filename,
)
from continuum_swr_replay.paths import processed_data_dir, table_path
from continuum_swr_replay.session_cache import load_behavioral_context, table_visit_end
from continuum_swr_replay.tables.io import read_table
from continuum_swr_replay.tables.session_keys import SESSION_COLUMNS, session_key_set

T = TypeVar("T")


def find_sessions(max_per_animal: int | None = None) -> list[dict]:
    """The epoch register's analyzed epochs, each with its decode files.

    The sessions are ``analyzed_epochs()``, in ``session_id`` order within each
    animal, the animals in order; a decode on disk whose epoch the register does
    not analyze is not one. ``results.nc`` absence is recorded here as
    ``results_file=None`` and acted on in ``prepare_data.build_session_tables``,
    which refuses the session: without a posterior there is no
    ``event_sequence_table`` and no retrospective metrics.

    Parameters
    ----------
    max_per_animal : int, optional
        Only each animal's first epochs, for a smoke run.

    Returns
    -------
    list of dict
        ``nwb_file_name``, ``epoch_name``, ``session_id``, ``dot_file``,
        ``env_file`` and ``results_file`` per session.

    Raises
    ------
    FileNotFoundError
        If a selected epoch has no ``data_over_time.pkl`` or ``environment.pkl``
        under ``paths.processed_data_dir()``: the tables would otherwise cover fewer
        epochs than the register analyzes.
    """
    by_animal: dict[str, list] = {}
    decode_dir = processed_data_dir()
    for nwb_file_name, epoch in analyzed_epochs().index:
        animal = parse_nwb_filename(nwb_file_name)[0]
        session_id = swr_epoch_id(nwb_file_name, epoch)
        paths = decode_paths(session_id, decode_dir)
        by_animal.setdefault(animal, []).append(
            {
                "nwb_file_name": nwb_file_name,
                "epoch_name": epoch,
                "session_id": session_id,
                "dot_file": paths.data_over_time,
                "env_file": paths.environment,
                "results_file": paths.results if paths.results.exists() else None,
            }
        )

    selected = []
    for animal in sorted(by_animal):
        sessions = sorted(by_animal[animal], key=lambda session: session["session_id"])
        if max_per_animal is not None:
            sessions = sessions[:max_per_animal]
        selected.extend(sessions)

    missing = [
        path.name
        for session in selected
        for path in (session["dot_file"], session["env_file"])
        if not path.exists()
    ]
    if missing:
        raise FileNotFoundError(
            f"{len(missing)} decode file(s) of the epoch register's analyzed epochs "
            f"are not under {decode_dir}: {', '.join(missing[:10])}"
            + (", ..." if len(missing) > 10 else "")
        )
    return selected


def populate_behavioral_context_cache(
    sessions: list[dict], *, from_cache: bool, cache_dir: Path | None = None
) -> None:
    """Populate and validate versioned behavioral caches without building tables.

    This is the safe parallelization boundary for a full regeneration: callers
    may assign disjoint animal/session sets to independent processes because
    every cache file has a unique session key. The scientific tables are still
    assembled once, serially, after all expected caches exist.
    """
    failures: list[dict[str, str]] = []
    for index, session in enumerate(sessions, start=1):
        try:
            trials, experiences, graph, hit_cache = load_behavioral_context(
                session,
                from_cache=from_cache,
                cache_dir=cache_dir,
                classify_bouts=classify_session_bouts,
            )
        except (FileNotFoundError, OSError, ValueError, DataJointError) as exc:
            failures.append(
                {
                    "nwb_file_name": session["nwb_file_name"],
                    "epoch": session["epoch_name"],
                    "reason": str(exc),
                }
            )
            continue
        if trials is None or experiences is None or graph is None:
            failures.append(
                {
                    "nwb_file_name": session["nwb_file_name"],
                    "epoch": session["epoch_name"],
                    "reason": "behavioral context or track graph unavailable",
                }
            )
            continue
        logging.info(
            "cache [%d/%d] %s %s: %s",
            index,
            len(sessions),
            session["nwb_file_name"],
            session["epoch_name"],
            "validated existing entry" if hit_cache else "refreshed from Spyglass",
        )

    if failures:
        raise RuntimeError(
            "behavioral cache build is incomplete: "
            f"{len(failures)} of {len(sessions)} session(s) failed; "
            f"sample={failures[:10]}"
        )


_STOP_SPLIT_COLUMNS = frozenset({"n_nonlocal_swr_events", "n_nonlocal_non_swr_events"})


def refuse_to_clobber_complete_stop_table(output_dir: Path) -> None:
    """Raise if ``output_dir`` already holds a *complete* stop table.

    A complete stop table carries the SWR split columns that only the full
    build produces. The ``--stop-only`` bootstrap produces a split-less table,
    so overwriting a complete one would silently downgrade it.
    """
    target = table_path("stop_table", output_dir)
    if not target.exists():
        return
    if _STOP_SPLIT_COLUMNS.issubset(pq.read_schema(target).names):
        raise FileExistsError(
            f"{target} is a complete stop table (has the SWR split); the "
            "--stop-only bootstrap would overwrite it with a split-less table. "
            "Point --output-dir at a staging directory instead."
        )


def build_stop_table_scope(
    sessions: list[dict],
    *,
    from_cache: bool,
    output_dir: Path,
    visit_end: str,
    cache_dir: Path | None = None,
) -> pd.DataFrame:
    """Build only the qvals-authoritative stop table for one scope.

    Qvals requires current stop IDs/times, while the complete event-arm table
    requires qvals before behavioral-model columns can be standardized. This
    explicit bootstrap avoids publishing an all-NaN value block. Each visit
    ends at `visit_end` (``session_cache.VISIT_ENDS``).
    """
    # Fail fast, before any session work: this bootstrap deliberately omits the
    # SWR split (n_nonlocal_swr_events / n_nonlocal_non_swr_events), which the
    # full build adds via add_nonlocal_swr_split once the event table exists.
    # Writing it over a *complete* canonical stop table would downgrade that
    # table and desynchronize it from the event/arm tables (the atomic-set
    # invariant in CLAUDE.md), and every downstream rate fit would then KeyError
    # on the missing split columns. Refuse rather than clobber.
    refuse_to_clobber_complete_stop_table(output_dir)

    frames: list[pd.DataFrame] = []
    failures: list[dict[str, str]] = []
    for index, session in enumerate(sessions, start=1):
        try:
            dot = read_dot_with_swr_source(session["dot_file"])
            validate_dot_event_contract(dot)
            trials, experiences, graph, hit_cache = load_behavioral_context(
                session,
                from_cache=from_cache,
                cache_dir=cache_dir,
                classify_bouts=classify_session_bouts,
            )
            if trials is None or experiences is None or graph is None:
                raise ValueError("behavioral context or track graph unavailable")
            experiences = prepare_port_experiences(experiences, visit_end=visit_end)
            frames.append(build_stop_table(dot, trials, experiences, graph))
            logging.info(
                "stop [%d/%d] %s %s: behavioral context from %s",
                index,
                len(sessions),
                session["nwb_file_name"],
                session["epoch_name"],
                "cache" if hit_cache else "Spyglass",
            )
        except (FileNotFoundError, OSError, ValueError, DataJointError) as exc:
            failures.append(
                {
                    "nwb_file_name": session["nwb_file_name"],
                    "epoch": session["epoch_name"],
                    "reason": str(exc),
                }
            )

    if failures:
        raise RuntimeError(
            "stop-only build is incomplete: "
            f"{len(failures)} of {len(sessions)} session(s) failed; "
            f"sample={failures[:10]}. No stop table was written."
        )
    stop_table = pd.concat(frames, ignore_index=True)
    if stop_table["stop_id"].isna().any() or stop_table["stop_id"].duplicated().any():
        raise ValueError("stop-only build requires globally unique nonmissing stop_id")
    observed_sessions = stop_table[list(SESSION_COLUMNS)].drop_duplicates()
    if len(observed_sessions) != len(sessions):
        raise ValueError(
            f"stop-only build retained {len(observed_sessions)} of "
            f"{len(sessions)} expected sessions"
        )
    refuse_to_clobber_complete_stop_table(output_dir)  # re-check after the slow build
    output_dir.mkdir(parents=True, exist_ok=True)
    # Built above from decode frames read through the SWR source.
    stamp_swr_source(stop_table)
    stamp_table_rules(stop_table, visit_end, pinned_runs.ANALYSIS_ONLY_INTERVALS_RUN)
    path = publish_swr_table(
        stop_table,
        output_dir,
        table="stop",
        basename="stop_table",
    )
    logging.info("saved stop_table -> %s (%d rows)", path, len(stop_table))
    return stop_table


def read_disjoint_shards(
    shard_dirs: Sequence[Path],
    basenames: Mapping[str, str],
    *,
    what: str,
    expected_sessions: int,
) -> list[dict[str, pd.DataFrame]]:
    """Read per-animal table shards that together make one bundle.

    A full build can run as disjoint per-animal builds (``--animal``), each into
    its own folder; the shards are then joined into one bundle. A shard's
    sessions are those of its ``stop_table``.

    Parameters
    ----------
    shard_dirs : sequence of Path
        The shard folders.
    basenames : mapping of str to str
        Each table to read, by its name in the returned dicts, to its basename
        in a shard folder. Must include ``"stop_table"``.
    what : str
        What the shards are, for the messages (``"Replay"``).
    expected_sessions : int
        The number of sessions the shards must hold together.

    Returns
    -------
    list of dict of str to pd.DataFrame
        Each shard's tables, keyed as in `basenames`, in the order of
        `shard_dirs`.

    Raises
    ------
    ValueError
        If there is no shard, if two shards hold a session in common, or if the
        shards together hold other than `expected_sessions` sessions.
    SwrSourceError
        If a table was not built from the configured SWR source.
    """
    if not shard_dirs:
        raise ValueError("at least one shard directory is required")
    shards: list[dict[str, pd.DataFrame]] = []
    observed_sessions: set[tuple[object, ...]] = set()
    for shard_dir in shard_dirs:
        frames = {
            name: read_table(shard_dir / basename)
            for name, basename in basenames.items()
        }
        # Every shard must come from the SWR source the bundle is stamped with.
        for name, frame in frames.items():
            require_swr_source(frame, what=f"{shard_dir / basenames[name]}")
        shard_sessions = session_key_set(frames["stop_table"])
        overlap = observed_sessions & shard_sessions
        if overlap:
            raise ValueError(
                f"{what} shards overlap on {len(overlap)} session(s), e.g. "
                f"{next(iter(overlap))}"
            )
        observed_sessions |= shard_sessions
        shards.append(frames)
    if len(observed_sessions) != expected_sessions:
        raise ValueError(
            f"assembled {what} scope has {len(observed_sessions)} sessions; "
            f"expected {expected_sessions}"
        )
    return shards


def shards_stamp(
    shards: Sequence[Mapping[str, pd.DataFrame]],
    read: Callable[[Mapping[str, Any]], T],
    what: str,
) -> T:
    """The one stamp every table of the shards carries.

    Parameters
    ----------
    shards : sequence of mapping of str to pd.DataFrame
        The shards' tables.
    read : callable
        Reads the stamp from a table's ``attrs``: ``session_cache.table_visit_end``
        or ``analysis_exclusions.table_exclusions_run``.
    what : str
        How the shards differ, for the refusal ("built with different visit
        ends", "labeled by different analysis-only intervals runs").

    Raises
    ------
    ValueError
        If the shards' tables carry different stamps.
    """
    stamps = {read(frame.attrs) for shard in shards for frame in shard.values()}
    if len(stamps) != 1:
        raise ValueError(f"the shards were {what}: {sorted(stamps, key=str)}")
    return stamps.pop()


def shards_rules(
    shards: Sequence[Mapping[str, pd.DataFrame]],
) -> tuple[str, str | None]:
    """The one visit end every table of the shards was built with
    (``session_cache.table_visit_end``) and the one analysis-only intervals run
    that labeled them (``analysis_exclusions.table_exclusions_run``; None:
    none), each by :func:`shards_stamp`: what the joined tables are stamped
    with (``cohort_selection.stamp_table_rules``).

    Raises
    ------
    ValueError
        If the shards' tables were built with different ends or name different
        runs.
    """
    return (
        shards_stamp(shards, table_visit_end, "built with different visit ends"),
        shards_stamp(
            shards,
            table_exclusions_run,
            "labeled by different analysis-only intervals runs",
        ),
    )


def check_selected_event_sum(
    event_table_all: pd.DataFrame, stop_table_all: pd.DataFrame
) -> None:
    """Refuse a table set whose stops' selected events do not sum to the event
    table's rows (the cross-table gate of the full build, before anything is
    written).

    Raises
    ------
    RuntimeError
        If the stop table's ``n_selected_events`` sum to another number than
        the event table's rows.
    """
    # Cross-table invariant gate — run BEFORE saving, not after. A
    # failed check means the concatenated frames disagree across
    # tables; persisting them would publish an inconsistent dataset
    # to downstream consumers. The full invariant sweep runs in
    # tests/analysis/event_tables/test_replay_tables.py; this is a cheap end-to-end
    # guard for the concat path.
    sum_n_events = int(stop_table_all["n_selected_events"].sum())
    if sum_n_events != len(event_table_all):
        raise RuntimeError(
            "the tables disagree and are not written: the stop table's "
            f"n_selected_events sum to {sum_n_events}, the event table holds "
            f"{len(event_table_all)} events"
        )
    logging.info(
        "cross-table invariant OK: Σ n_selected_events == len(event_table) == %d",
        len(event_table_all),
    )


def publish_replay_tables(
    frames: Iterable[tuple[str, str, pd.DataFrame | None]],
    output_dir: Path,
    *,
    visit_end: str,
    exclusions_run: str | None,
) -> None:
    """Atomically publish each (basename, table_key, frame) to `output_dir`.

    ``publish_canonical`` stamps the covariate schema and writes atomically, so
    the tables cannot land unstamped; the per-table key selects the row-key
    contract. Every frame was built from decode frames read through the SWR
    source, so each is stamped with it, with the end its visits used
    (`visit_end`), and with the analysis-only intervals run whose intervals
    labeled the set (`exclusions_run`, None when none was pinned;
    ``cohort_selection.stamp_table_rules``).
    """
    for basename, table_key, frame in frames:
        if frame is None:
            logging.info("  %s: skipped (no data)", basename)
            continue
        stamp_swr_source(frame)
        stamp_table_rules(frame, visit_end, exclusions_run)
        path = publish_swr_table(
            frame,
            output_dir,
            table=table_key,
            basename=basename,
        )
        logging.info("saved %s → %s (%d rows)", basename, path, len(frame))
