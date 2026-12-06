"""Not a script: what the mPFC series' family in the shared series runner
(``analysis/replay_models/series_runner.py``, ``FAMILIES["mpfc"]``)
needs beside its entry: its pieces, where its outputs are, its real inputs and
the prepared day a worker keeps; imported by the entry (its pieces) and by
``fit_mpfc_series.py``, ``read_mpfc_series.py`` and ``assess_mpfc_series.py``.

A run of the family is a run folder of the shared runner (the plan, the
pieces' claims and status, the response, the code state, the manifest). The
family has no kinds: the two event kinds are terms of one model. Its unit of
fit is a recording day, so its pieces (:func:`pieces`) are, by stage:

- ``cohort``: one recording day (``Piece("cohort", animal, fit_by=date)``);
- ``fit``: one day and model (``Piece("fit", animal, model=model,
  fit_by=date)``), ordered by the model's depth in the plan's parent chain,
  then the day, then the table's order, so that a model's piece comes after
  its parent's of the same day; a piece depends on its parent's
  (:func:`depends_on`), and a worker takes next a free piece of the day it
  holds (the entry's ``affinity``), so that one worker makes each day ready
  once (:func:`prepared_day`);
- ``read``: one day and model;
- ``summarize``: the run;
- ``heldout``: one day and fold (``Piece("heldout", animal, fit_by=date,
  fold=k)``, the held-out scores of every compared model in fold ``k``, the
  number of folds read from the settings tag); under ``"held"`` penalties
  also, first, one day and compared model that the plan does not fit
  (``Piece("heldout", animal, model=model, fit_by=date)``: the model's
  full-day fit, :func:`heldout_full_models`), which the day's fold pieces
  depend on;
- ``heldout_summary``: the run;
- ``checks``: one day and checked model (the family's ``check_models`` among
  the plan's models);
- ``checks_summary``: the run.
"""

from __future__ import annotations

import functools
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

from continuum_swr_replay.analysis.replay_models import series_runner as rs
from continuum_swr_replay.analysis.replay_models.mpfc import mpfc_rows as mr
from continuum_swr_replay.analysis.replay_models.mpfc import mpfc_series as ms
from continuum_swr_replay.analysis.replay_models.mpfc import (
    mpfc_series_comparison as cmp,
)
from continuum_swr_replay.decoding.identifiers import nwb_file_name
from continuum_swr_replay.runs import series_pieces as sp

#: The family's name, the plan's ``family``.
NAME = "mpfc"


# --- The days and pieces -------------------------------------------------------------


def days(plan: rs.Plan) -> list[tuple[str, str]]:
    """The plan's recording days, ``(animal, session_date)``, sorted."""
    return sorted({(k[0], k[1]) for keys in plan.sessions.values() for k in keys})


def day_keys(plan: rs.Plan, animal: str, date: str) -> list[tuple[str, str, str]]:
    """The day's planned epochs, as session keys, in time order."""
    return sorted(
        tuple(k) for k in plan.sessions[animal] if (k[0], k[1]) == (animal, date)
    )


def planned_parent(plan: rs.Plan, model: str) -> str | None:
    """The model's parent when the plan fits it, else None (the fit then
    starts without a parent)."""
    parent = ms.model_of(model).parent
    return parent if parent in plan.models else None


def heldout_full_models(plan: rs.Plan, tag: str) -> list[str]:
    """The compared models of a held-out settings tag whose full-day fits a
    ``heldout`` piece of its own makes: under ``"held"`` penalties, those the
    plan does not fit (the drop-one models, a model the plan leaves out), in
    the order of the compared models (a parent before its children); under
    ``"reml"`` none (a fold's fit reads no full-day fit)."""
    if rs.tag_penalties(tag) == "reml":
        return []
    return [m for m in rs.tag_models(NAME, tag) if m not in plan.models]


def heldout_full_parent(plan: rs.Plan, model: str, tag: str) -> str | None:
    """The model whose full-day fit a full-fit piece of ``model`` starts its
    search from: its parent when the parent is among the tag's models (the
    plan's stored fit, or the parent's own full-fit piece), else None."""
    parent = cmp.model_named(model).parent
    return parent if parent in rs.tag_models(NAME, tag) else None


def depends_on(plan: rs.Plan, piece: sp.Piece, tag: str = "") -> list[sp.Piece]:
    """The pieces a piece waits for (``Family.depends_on``): a ``fit``
    piece, its parent model's fit piece of the same day when the plan fits
    the parent (:func:`planned_parent`); a ``heldout`` fold piece, the
    full-fit pieces of its day (:func:`heldout_full_models`; none under
    ``"reml"``); a ``heldout`` full-fit piece, its parent's full-fit piece of
    the same day when that is one (:func:`heldout_full_parent`); any other
    piece, none. The shared worker loop (``series_runner.run_stage``) runs
    the piece only when those are ``ok``: it waits while one is still to run
    or runs in a live worker, and fails the piece, naming the one it waits
    for, when that failed, has not run or its worker is gone."""
    if piece.stage == "fit":
        parent = planned_parent(plan, piece.model)
        if parent is not None:
            return [sp.Piece("fit", piece.animal, model=parent, fit_by=piece.fit_by)]
    if piece.stage == "heldout" and piece.fold is not None:
        return [
            sp.Piece("heldout", piece.animal, model=m, fit_by=piece.fit_by)
            for m in heldout_full_models(plan, tag)
        ]
    if piece.stage == "heldout":
        parent = heldout_full_parent(plan, piece.model, tag)
        if parent is not None and parent not in plan.models:
            return [
                sp.Piece("heldout", piece.animal, model=parent, fit_by=piece.fit_by)
            ]
    return []


def _depth(plan: rs.Plan, model: str) -> int:
    parent = planned_parent(plan, model)
    return 0 if parent is None else 1 + _depth(plan, parent)


def pieces(plan: rs.Plan, stage: str, tag: str = "") -> list[sp.Piece]:
    """The pieces of a stage of an mPFC run (module docstring); ``tag``, the
    held-out settings, sets the ``heldout`` stage's folds and full-fit
    pieces."""
    if stage in ("summarize", "heldout_summary", "checks_summary"):
        return [sp.Piece(stage)]
    if stage == "cohort":
        return [sp.Piece(stage, a, fit_by=d) for a, d in days(plan)]
    if stage == "heldout":
        full = [
            sp.Piece(stage, a, model=m, fit_by=d)
            for a, d in days(plan)
            for m in heldout_full_models(plan, tag)
        ]
        return full + [
            sp.Piece(stage, a, fit_by=d, fold=k)
            for a, d in days(plan)
            for k in range(rs.tag_folds(tag))
        ]
    order = list(ms.ALL_MODELS)
    models = sorted(plan.models, key=order.index)
    if stage == "fit":
        depths = sorted({_depth(plan, m) for m in models})
        return [
            sp.Piece(stage, a, model=m, fit_by=d)
            for depth in depths
            for a, d in days(plan)
            for m in models
            if _depth(plan, m) == depth
        ]
    if stage == "checks":
        checked = rs.FAMILIES[plan.family].check_models
        models = [m for m in models if checked is None or m in checked]
    if stage in ("read", "checks"):
        return [
            sp.Piece(stage, a, model=m, fit_by=d) for a, d in days(plan) for m in models
        ]
    return []


# --- Where the outputs are -------------------------------------------------------------


def cohort_path(run_dir: Path, animal: str, date: str) -> Path:
    """A day's rows, cells, counts and event sets."""
    return Path(run_dir) / "cohorts" / f"{sp.safe(animal)}__{date}.pkl"


#: The format of a cohort file (``fit_mpfc_series.py``'s cohort stage): 2
#: since the day holds each cell's spikes on the lead-in bins (the bins within
#: 150 ms before each stretch of rows the own history reads, M22). A file of
#: another format is refused (:func:`cohort_file`): the cohort stage is run
#: again.
COHORT_FORMAT = "mpfc_cohort_2"


def cohort_file(path: Path) -> dict:
    """A cohort file's contents (``day``, ``counts``, ``cell_choice``, ...).

    Raises
    ------
    ValueError
        If the file is not a cohort file of :data:`COHORT_FORMAT`.
    """
    import pandas as pd

    stored = pd.read_pickle(path)
    if not (isinstance(stored, dict) and stored.get("format") == COHORT_FORMAT):
        found = stored.get("format") if isinstance(stored, dict) else None
        raise ValueError(
            f"{path} is a cohort file of format {found or 'none (before the lead-in)'}"
            f", not {COHORT_FORMAT}: its day has no spikes on the lead-in bins the "
            "own history reads; run the cohort stage again (--overwrite)"
        )
    return stored


#: The truth tables of a simulated day, by name: the file's suffix.
TRUTH_PARTS: dict[str, str] = {
    "readings": "",
    "cells": ".cells",
    "population": ".population",
}


def truth_files(piece: sp.Piece) -> list[Path]:
    """The planted truth of a piece's day, relative to the run folder
    (``Family.truth_files``, the provenance's ``truth``): its ``readings``,
    ``cells`` and ``population`` tables,
    ``truth/<animal>__<session_date>{,.cells,.population}.parquet``; a piece
    of the whole run names the pattern."""
    animal = "<animal>" if piece.animal is None else sp.safe(piece.animal)
    date = piece.fit_by or "<session_date>"
    return [
        Path("truth") / f"{animal}__{date}{suffix}.parquet"
        for suffix in TRUTH_PARTS.values()
    ]


def truth_path(run_dir: Path, animal: str, date: str, part: str = "readings") -> Path:
    """A simulated day's planted truth (``mpfc_series_simulation.truth_table``):
    its ``readings``, ``cells`` or ``population`` table (:func:`truth_files`)."""
    files = truth_files(sp.Piece("cohort", animal, fit_by=date))
    return Path(run_dir) / files[list(TRUTH_PARTS).index(part)]


def fit_path(run_dir: Path, animal: str, date: str, model: str) -> Path:
    """A day and model's stored fit (``mpfc_series_io.save_day_fit``)."""
    return Path(run_dir) / "fits" / f"{sp.safe(animal)}__{date}__{sp.safe(model)}.pkl"


def heldout_full_fit_path(run_dir: Path, tag: str, piece: sp.Piece) -> Path:
    """Where a ``heldout`` full-fit piece stores its day fit:
    ``heldout/<settings>/full_fits/<animal>__<date>__<model>.pkl``."""
    name = f"{sp.safe(piece.animal)}__{piece.fit_by}__{sp.safe(piece.model)}.pkl"
    return Path(run_dir) / "heldout" / tag / "full_fits" / name


# --- The prepared day a worker keeps ------------------------------------------------

#: This process's prepared day (one at a time): the cohort file's path and
#: modification time -> ``mpfc_series.PreparedDay``.
_PREPARED: dict = {}


def prepared_day(path: Path) -> ms.PreparedDay:
    """The day of a cohort file made ready (``mpfc_series.prepare_day``),
    kept for the next piece of the same day."""
    key = (str(path), Path(path).stat().st_mtime_ns)
    if key not in _PREPARED:
        _PREPARED.clear()
        _PREPARED[key] = ms.prepare_day(cohort_file(path)["day"])
    return _PREPARED[key]


# --- The real inputs -----------------------------------------------------------------------


@dataclass
class Inputs:
    """What an mPFC run reads to make its days.

    Attributes
    ----------
    inputs : dict of str to Path
        The table files read (hashed into the plan).
    source_of : callable
        Session keys -> the record of what else their rows are read from
        (checked against the plan's at every cohort piece).
    sorted_nwb_file_names : callable
        () -> the NWB files with curated cortical spike sorting.
    day_rows : callable
        A day's session keys (its analyzed epochs, in time order) -> the day's
        ``mpfc_rows.DayRows`` with the real counts, and a record of what was
        read (JSON-ready).
    """

    inputs: dict
    source_of: Callable[[Sequence[tuple]], dict]
    sorted_nwb_file_names: Callable[[], Sequence[str]]
    day_rows: Callable[[Sequence[tuple]], tuple[mr.DayRows, dict]]


def _decode_frame_record(keys: Sequence[tuple]) -> dict:
    """Each epoch's cached decode frame: its file's size and modification time."""
    from continuum_swr_replay.decoding.files import decode_paths
    from continuum_swr_replay.decoding.identifiers import format_epoch_identifier
    from continuum_swr_replay.paths import processed_data_dir

    out = {}
    for key in keys:
        path = decode_paths(
            format_epoch_identifier(nwb_file_name(key[0], key[1]), key[2], "HPC"),
            processed_data_dir(),
        ).data_over_time
        stat = path.stat()
        out["/".join(key)] = {
            "path": str(path),
            "bytes": stat.st_size,
            "mtime_ns": stat.st_mtime_ns,
        }
    return out


def source_record(keys: Sequence[tuple]) -> dict:
    """The session cache's record of the epochs (``session_cache_record``) and
    each epoch's decode frame file (:func:`_decode_frame_record`)."""
    from continuum_swr_replay.analysis.event_tables import prepare_data
    from continuum_swr_replay.decoding.identifiers import format_epoch_identifier

    ids = [
        format_epoch_identifier(nwb_file_name(k[0], k[1]), k[2], "HPC") for k in keys
    ]
    return {
        "session_cache": prepare_data.session_cache_record(ids),
        "session_data_over_time": _decode_frame_record(keys),
    }


def _tables(cache: dict) -> dict:
    """The canonical tables (read once per process), the reference log
    duration of the content series over every analyzed epoch's events, and
    each session's excluded time."""
    if cache:
        return cache

    from continuum_swr_replay.analysis.event_definition import analyzed_time
    from continuum_swr_replay.analysis.replay_models import content_cohort as cc
    from continuum_swr_replay.data_loaders.epoch_register import analyzed_epoch_ids
    from continuum_swr_replay.decoding.identifiers import format_epoch_identifier
    from continuum_swr_replay.paths import table_path
    from continuum_swr_replay.tables.io import read_table
    from continuum_swr_replay.tables.session_keys import SESSION_COLUMNS

    tables = {}
    for name in ("stop_table", "event_table", "event_arm_table"):
        frame = analyzed_time.read_swr_table(table_path(name))
        for column in SESSION_COLUMNS:
            frame[column] = frame[column].astype(str)
        tables[name] = frame
    analyzed = set(analyzed_epoch_ids())
    arm = tables["event_arm_table"]
    sessions = arm[list(SESSION_COLUMNS)].drop_duplicates()
    sessions = sessions[
        [
            format_epoch_identifier(nwb_file_name(a, d), e, "HPC") in analyzed
            for a, d, e in sessions.itertuples(index=False)
        ]
    ]
    cache.update(
        tables=tables,
        qvals=read_table(table_path("qvals_table")),
        reference=cc.reference_log_duration(
            arm.merge(sessions, on=list(SESSION_COLUMNS))
        ),
        excluded=analyzed_time.excluded_intervals_by_session(tables["stop_table"]),
    )
    return cache


def real_day_rows(
    keys: Sequence[tuple], cache: dict, brain_area: str = "mPFC"
) -> tuple[mr.DayRows, dict]:
    """A recording day's rows, real spike counts, cells and event sets
    (``mpfc_rows.day_rows``) from the canonical tables, the session cache,
    the cached decode frames and the cortical sorting (``get_pfc_units``, the
    database read only).

    Each epoch's inputs are built as the rate and content series build
    theirs: the rate design's in-visit bins with no event counted
    (``visit_cohort.cohort_rows``) and their visit table
    (``visit_covariates``); the content rows of both kinds
    (``content_series.content_rows``, with ``len`` read against the median
    log duration over every analyzed epoch's events) less the events the rate
    design does not count (``content_cohort.leave_out_not_at_risk`` on
    ``visit_cohort.not_at_risk_starts``); the SWR source's intervals and the
    windows the analyzed-time rule dropped, from the decode frame.

    Returns
    -------
    day : mpfc_rows.DayRows
    record : dict
        The units read (count, a SHA-256 over their sort groups, ids and
        spike times) and the seconds of each step.
    """
    import hashlib

    import numpy as np
    import pandas as pd

    from continuum_swr_replay.analysis.event_definition import analyzed_time
    from continuum_swr_replay.analysis.event_tables import prepare_data
    from continuum_swr_replay.analysis.replay_models import content_cohort as cc
    from continuum_swr_replay.analysis.replay_models import visit_cohort as vc
    from continuum_swr_replay.analysis.replay_models.content import (
        content_series as cs,
    )
    from continuum_swr_replay.analysis.replay_models.visit_covariates import (
        visit_covariates,
    )
    from continuum_swr_replay.data_loaders.spikes import get_pfc_units
    from continuum_swr_replay.decoding.files import decode_paths
    from continuum_swr_replay.decoding.identifiers import format_epoch_identifier
    from continuum_swr_replay.paths import processed_data_dir
    from continuum_swr_replay.tables.session_keys import SESSION_COLUMNS

    seconds = {}
    clock = time.perf_counter()
    loaded = _tables(cache)
    tables, qvals = loaded["tables"], loaded["qvals"]
    seconds["tables"] = time.perf_counter() - clock

    def of(frame: pd.DataFrame, key: tuple) -> pd.DataFrame:
        mask = np.ones(len(frame), dtype=bool)
        for column, value in zip(SESSION_COLUMNS, key, strict=True):
            mask &= (frame[column] == value).to_numpy()
        return frame.loc[mask]

    nwb = nwb_file_name(keys[0][0], keys[0][1])
    clock = time.perf_counter()
    units = get_pfc_units(nwb, brain_area)
    seconds["units"] = time.perf_counter() - clock
    digest = hashlib.sha256()
    for group, unit, spikes in units[
        ["sort_group_id", "unit_id", "spike_times"]
    ].itertuples(index=False):
        digest.update(f"{group}/{unit}/".encode())
        digest.update(np.asarray(spikes, dtype=np.float64).tobytes())

    clock = time.perf_counter()
    epochs = []
    for key in keys:
        stops = of(tables["stop_table"], key)
        events = of(tables["event_table"], key)
        excluded = of(loaded["excluded"], key)
        experiences = prepare_data.cached_port_experiences(
            format_epoch_identifier(nwb, key[2], "HPC")
        )
        bins = vc.cohort_rows(
            stops, events.iloc[:0], experiences, kind="SWR", excluded_intervals=excluded
        ).rows
        visits = visit_covariates(bins, experiences, qvals)
        cohort = cs.content_rows(
            of(tables["event_arm_table"], key),
            {key: experiences},
            visits,
            reference_log_duration=loaded["reference"],
        )
        kept = []
        for kind in ("SWR", "No SWR"):
            starts = vc.not_at_risk_starts(
                stops, events, experiences, kind=kind, excluded_intervals=excluded
            )
            rows, _ = cc.leave_out_not_at_risk(cohort.kind_rows(kind), {key: starts})
            if key in rows:
                kept.append(rows[key])
        raw = pd.read_pickle(
            decode_paths(
                format_epoch_identifier(nwb, key[2], "HPC"), processed_data_dir()
            ).data_over_time
        )
        frame = analyzed_time.with_swr_source(raw)
        dropped = mr.artifact_dropped_events(analyzed_time.artifact_event_drops(raw))
        del raw
        epochs.append(
            mr.EpochInputs(
                session=tuple(key),
                time=frame.index.to_numpy(dtype=float),
                head_speed=frame["head_speed"].to_numpy(dtype=float),
                port_experiences=experiences,
                excluded_intervals=excluded[["start_time", "end_time"]],
                visits=visits,
                visit_bins=bins,
                content_rows=pd.concat(kept, ignore_index=True),
                swr_intervals=analyzed_time.swr_intervals(frame),
                non_local_events=events.rename(
                    columns={"event_start_s": "start_time", "event_end_s": "end_time"}
                )[["start_time", "end_time"]],
                dropped_windows=dropped,
                matched_swrs=events[
                    [
                        "event_id",
                        "matched_swr_event",
                        "matched_swr_start",
                        "n_swrs_overlapping",
                    ]
                ],
            )
        )
        del frame
    seconds["epoch_inputs"] = time.perf_counter() - clock
    clock = time.perf_counter()
    day = mr.day_rows(units, epochs)
    seconds["day_rows"] = time.perf_counter() - clock
    record = {
        "nwb_file_name": nwb,
        "brain_area": brain_area,
        "n_units": int(len(units)),
        "units_sha256": digest.hexdigest(),
        "reference_log_duration": float(loaded["reference"]),
        "seconds": seconds,
    }
    return day, record


def load_inputs() -> Inputs:
    """The real inputs under the data root (the canonical tables, the session
    cache, the decode frames) and the cortical sorting (the database, read
    only)."""
    from continuum_swr_replay.data_loaders.spikes import pfc_sorted_nwb_file_names
    from continuum_swr_replay.paths import table_path

    cache: dict = {}  # the tables, read by the first day
    return Inputs(
        inputs={
            name: table_path(name)
            for name in ("stop_table", "event_table", "event_arm_table", "qvals_table")
        },
        source_of=source_record,
        sorted_nwb_file_names=lambda: [str(n) for n in pfc_sorted_nwb_file_names()],
        day_rows=functools.partial(real_day_rows, cache=cache),
    )


@functools.cache
def inputs() -> Inputs:
    """This process's inputs (:func:`load_inputs`, made once)."""
    return load_inputs()


__all__ = [
    "COHORT_FORMAT",
    "Inputs",
    "NAME",
    "TRUTH_PARTS",
    "cohort_file",
    "cohort_path",
    "day_keys",
    "days",
    "depends_on",
    "fit_path",
    "heldout_full_fit_path",
    "heldout_full_models",
    "heldout_full_parent",
    "inputs",
    "load_inputs",
    "pieces",
    "planned_parent",
    "prepared_day",
    "real_day_rows",
    "fit_settings",
    "source_record",
    "truth_files",
    "truth_path",
]


def fit_settings(plan) -> dict:
    """The ``fit_day`` settings a plan records (``choice``, ``search``,
    ``finish``).

    Raises
    ------
    ValueError
        If the plan does not record them (a plan of an earlier form).
    """
    missing = [k for k in ("choice", "search", "finish") if k not in plan.settings]
    if missing:
        raise ValueError(
            f"the plan records no {missing}: a plan of an earlier form; plan the "
            "run again"
        )
    return {k: plan.settings[k] for k in ("choice", "search", "finish")}
