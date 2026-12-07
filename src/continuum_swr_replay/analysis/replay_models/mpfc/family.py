"""The mPFC series' part of the series' runner (``series_runner``): its
family (:data:`series_runner.FAMILIES` ``["mpfc"]``, registered here) and the
stages that make its days and fits, which its scripts
(``scripts/replay_models/mpfc/``) run; the reading and assessing stages are in
``stages``.

- the days and pieces (:func:`pieces`, :func:`depends_on`), where the outputs
  are (:func:`cohort_path`, :func:`fit_path`, the truth files), the prepared
  day a worker keeps (:func:`prepared_day`) and the real inputs
  (:func:`real_day_rows`, :func:`inputs`);
- the plan (:func:`make_plan`), the cohort stage (:func:`cohort_piece`) and
  the fit stage (:func:`fit_piece`).

The scripts' docstrings say what each stage stores.

A run of the family is a run folder of the shared runner (the plan, the
pieces' claims and status, the response, the code state, the manifest). The
family has no kinds: the two event kinds are terms of one model. Its unit of
fit is a recording day, so its pieces (:func:`pieces`) are, by stage:

- ``cohort``: one recording day (``Piece("cohort", animal, fit_by=date)``);
- ``plain``: one recording day, after its cohort piece (the observed
  responses, ``stages.plain_piece``);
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

import argparse
import collections
import dataclasses
import functools
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import pandas as pd

from continuum_swr_replay.analysis.regression.responses import device_limit
from continuum_swr_replay.data_loaders.epoch_register import read_register
from continuum_swr_replay.decoding.identifiers import (
    nwb_file_name,
    parse_nwb_filename,
)
from continuum_swr_replay.paths import mpfc_series_root
from continuum_swr_replay.runs import series_pieces as sp
from continuum_swr_replay.runs import stored_objects
from continuum_swr_replay.runs.cli import add_run_id_argument
from continuum_swr_replay.runs.fit_provenance import record_inputs

from .. import series_readings as srd
from .. import series_runner as rs
from ..series_runner import FAMILIES, SERIES_STAGES, Family, lazy, stage_scripts
from . import design as mpfc_design
from . import fit as mpfc_fit
from . import io as mio
from . import models as mpfc_models
from . import rows as mr
from . import simulation as sim

#: The family's name, the plan's ``family``.
NAME = "mpfc"
#: The same, as the stages name it.
FAMILY = NAME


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
    parent = mpfc_models.model_of(model).parent
    return parent if parent in plan.models else None


def heldout_full_models(plan: rs.Plan, tag: str) -> list[str]:
    """The compared models of a held-out settings tag whose full-day fits a
    ``heldout`` piece of its own makes: under ``"held"`` penalties, those the
    plan does not fit (a model the plan leaves out), in
    the order of the compared models (a parent before its children); under
    ``"reml"`` none (a fold's fit reads no full-day fit)."""
    if rs.tag_penalties(tag) == "reml":
        return []
    return [m for m in rs.tag_models(NAME, tag) if m not in plan.models]


def heldout_full_parent(plan: rs.Plan, model: str, tag: str) -> str | None:
    """The model whose full-day fit a full-fit piece of ``model`` starts its
    search from: its parent when the parent is among the tag's models (the
    plan's stored fit, or the parent's own full-fit piece), else None."""
    parent = mpfc_models.model_of(model).parent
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
    if stage in ("cohort", "plain"):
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
    order = list(mpfc_models.ALL_MODELS)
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


def checks_dir(run_dir: Path, animal: str, date: str, model: str) -> Path:
    """A day's and model's folder of checks, the ``checks`` stage's piece
    (``stages.checks_piece`` writes it, Figure 7 reads it)."""
    piece = sp.Piece("checks", animal, model=model, fit_by=date)
    return Path(run_dir) / "checks" / piece.name


#: The format of a cohort file (``fit_mpfc_series.py``'s cohort stage): 2
#: since the day holds each cell's spikes on the lead-in bins (the bins within
#: 150 ms before each stretch of rows the own history reads, M22); 3 since
#: each non-local event carries the shares on the previous well's arm and the
#: other patches' arms (``prev``, ``oth``: ``rows.ARM_WEIGHTS``, M36) and
#: the day holds the matched-count sets (``rows.MATCHED_EVENT_SETS``,
#: drawn with the run's seed, the lead, 2026-12-03 16:40 PST); 4 since each
#: non-local event carries its share on the trunk arms and the recency of the
#: visited other leaf arms it represents (``trunk``, ``rec``, M44) and the day
#: holds ``rec``'s center (``DayRows.recency_center``); 5 since the share
#: weights are the content figures' classes: ``oth`` and the one ``trunk``
#: share are gone, the trunk is two shares, ``trunk_cur`` and ``trunk_oth``
#: (``rows.ARM_WEIGHTS``, M44, the lead, 2026-12-04 13:31 PST). A
#: file of another format is refused (:func:`cohort_file`): the cohort stage
#: is run again.
COHORT_FORMAT = "mpfc_cohort_5"


#: What a cohort file, or its provenance, holds for a count it was made
#: without (a file made before the count was recorded, or a day without its
#: dropped windows).
NOT_RECORDED = "not recorded"


def dropped_reach_of(stored: dict) -> dict | str:
    """A cohort file's count of the dropped events whose kernel window covers
    fitted rows, per epoch (``rows.dropped_reach``, the cohort stage's
    ``dropped_reach``); :data:`NOT_RECORDED` for a file made without it."""
    return stored.get("dropped_reach", NOT_RECORDED)


def cohort_file(path: Path) -> dict:
    """A cohort file's contents (``day``, ``counts``, ``cell_choice``, ...).

    Raises
    ------
    ValueError
        If the file is not a cohort file of :data:`COHORT_FORMAT`.
    """
    stored = stored_objects.load(path)
    if not (isinstance(stored, dict) and stored.get("format") == COHORT_FORMAT):
        found = stored.get("format") if isinstance(stored, dict) else None
        raise ValueError(
            f"{path} is a cohort file of format {found or 'none (before the lead-in)'}"
            f", not {COHORT_FORMAT}: its day lacks what the models read now (the "
            "spikes on the lead-in bins since format 2, the events' shares on the "
            "previous well's arm and the other patches' arms and the matched-count "
            "sets since format 3, the recency weight since format 4, the shares "
            "on the trunk of the same patch and of the other patches in place of "
            "the other patches' leaf arms and the one trunk share since format "
            "5); run "
            "the cohort stage again (--overwrite)"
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
    """A simulated day's planted truth (``simulation.truth_table``):
    its ``readings``, ``cells`` or ``population`` table (:func:`truth_files`)."""
    files = truth_files(sp.Piece("cohort", animal, fit_by=date))
    return Path(run_dir) / files[list(TRUTH_PARTS).index(part)]


def fit_path(run_dir: Path, animal: str, date: str, model: str) -> Path:
    """A day and model's stored fit (``io.save_day_fit``)."""
    return Path(run_dir) / "fits" / f"{sp.safe(animal)}__{date}__{sp.safe(model)}.pkl"


def heldout_full_fit_path(run_dir: Path, tag: str, piece: sp.Piece) -> Path:
    """Where a ``heldout`` full-fit piece stores its day fit:
    ``heldout/<settings>/full_fits/<animal>__<date>__<model>.pkl``."""
    name = f"{sp.safe(piece.animal)}__{piece.fit_by}__{sp.safe(piece.model)}.pkl"
    return Path(run_dir) / "heldout" / tag / "full_fits" / name


# --- The prepared day a worker keeps ------------------------------------------------

#: This process's prepared day (one at a time): the cohort file's path and
#: modification time -> ``design.PreparedDay``.
_PREPARED: dict = {}


def prepared_day(path: Path) -> mpfc_design.PreparedDay:
    """The day of a cohort file made ready (``design.prepare_day``),
    kept for the next piece of the same day."""
    key = (str(path), Path(path).stat().st_mtime_ns)
    if key not in _PREPARED:
        _PREPARED.clear()
        _PREPARED[key] = mpfc_design.prepare_day(cohort_file(path)["day"])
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
        ``rows.DayRows`` with the real counts, and a record of what was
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
    from continuum_swr_replay import session_cache
    from continuum_swr_replay.decoding.identifiers import format_epoch_identifier

    ids = [
        format_epoch_identifier(nwb_file_name(k[0], k[1]), k[2], "HPC") for k in keys
    ]
    return {
        "session_cache": session_cache.session_cache_record(ids),
        "session_data_over_time": _decode_frame_record(keys),
    }


def _tables(cache: dict) -> dict:
    """The canonical tables (read once per process) and each session's
    excluded time."""
    if cache:
        return cache

    from continuum_swr_replay.analysis.event_definition import analyzed_time
    from continuum_swr_replay.paths import table_path
    from continuum_swr_replay.tables.io import read_table
    from continuum_swr_replay.tables.session_keys import SESSION_COLUMNS

    tables = {}
    for name in ("stop_table", "event_table", "event_arm_table"):
        frame = analyzed_time.read_swr_table(table_path(name))
        for column in SESSION_COLUMNS:
            frame[column] = frame[column].astype(str)
        tables[name] = frame
    cache.update(
        tables=tables,
        qvals=read_table(table_path("qvals_table")),
        excluded=analyzed_time.excluded_intervals_by_session(tables["stop_table"]),
    )
    return cache


def real_day_rows(
    keys: Sequence[tuple], cache: dict, brain_area: str = "mPFC"
) -> tuple[mr.DayRows, dict]:
    """A recording day's rows, real spike counts, cells and event sets
    (``rows.day_rows``) from the canonical tables, the session cache,
    the cached decode frames and the cortical sorting (``get_pfc_units``, the
    database read only).

    Each epoch's inputs are built as the rate and content series build
    theirs: the rate design's in-visit bins with no event counted
    (``visit_cohort.cohort_rows``) and their visit table
    (``visit_covariates``); the content rows of both kinds
    (``content_cohort.content_rows``; the series reads its events, their
    kinds, times and shares on the arms) less the events the rate
    design does not count (``content_cohort.leave_out_not_at_risk`` on
    ``visit_cohort.not_at_risk_starts``); the SWR source's intervals and the
    windows the analyzed-time rule dropped, from the decode frame.

    Returns
    -------
    day : rows.DayRows
    record : dict
        The units read (count, a SHA-256 over their sort groups, ids and
        spike times) and the seconds of each step.
    """
    import hashlib

    import numpy as np
    import pandas as pd

    from continuum_swr_replay import session_cache
    from continuum_swr_replay.analysis.event_definition import analyzed_time
    from continuum_swr_replay.analysis.replay_models import content_cohort as cc
    from continuum_swr_replay.analysis.replay_models import visit_cohort as vc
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
        experiences = session_cache.cached_port_experiences(
            format_epoch_identifier(nwb, key[2], "HPC")
        )
        bins = vc.cohort_rows(
            stops, events.iloc[:0], experiences, kind="SWR", excluded_intervals=excluded
        ).rows
        visits = visit_covariates(bins, experiences, qvals)
        cohort = cc.content_rows(
            of(tables["event_arm_table"], key),
            {key: experiences},
            visits,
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


# --- The plan -------------------------------------------------------------------------


def _cells_argument(text: str) -> tuple[str, list[int]]:
    """``<nwb file name>:<id>,<id>,...`` (an argparse type)."""
    try:
        nwb, ids = text.rsplit(":", 1)
        return nwb, sorted({int(i) for i in ids.split(",") if i})
    except ValueError as error:
        raise argparse.ArgumentTypeError(
            f"--cells takes <nwb file name>:<id>,<id>,...: {text!r}"
        ) from error


def plan_parser() -> argparse.ArgumentParser:
    """The options of ``plan``."""
    parser = argparse.ArgumentParser(description="Plan a run of the mPFC series.")
    parser.add_argument("command", choices=["plan"])
    add_run_id_argument(parser, required=True)
    parser.add_argument(
        "--response",
        type=partial(rs.Response.parse, scenarios=sim.SCENARIOS),
        required=True,
        help=f"'simulated:<scenario>:<seed>' ({rs.FAMILIES[NAME].response_help}; a "
        f"scenario of {list(sim.SCENARIOS)}) or 'real'.",
    )
    parser.add_argument(sp.ALLOW_REAL, action="store_true")
    parser.add_argument("--animals", nargs="*", default=None, help="Default: all.")
    parser.add_argument(
        "--days", nargs="*", default=None, help="NWB file names (default: all days)."
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=list(mpfc_models.ALL_MODELS),
        help="Models of MODELS and VARIANTS (default: all).",
    )
    cells = parser.add_mutually_exclusive_group()
    cells.add_argument(
        "--cells-per-day",
        type=int,
        default=None,
        help="Fit this many cells of each day, spread over their firing rates "
        "(default: every cell).",
    )
    cells.add_argument(
        "--cells",
        type=_cells_argument,
        nargs="+",
        default=None,
        help="Fit only these cells: <nwb file name>:<id>,<id>,... (the days not "
        "named fit every cell).",
    )
    parser.add_argument(
        "--cells-seed", type=int, default=0, help="The seed of --cells-per-day."
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Bands, peaks and bootstrap (default: a simulated response's seed, "
        "else 0).",
    )
    parser.add_argument("--n-draws", type=int, default=2000, help="Bootstrap draws.")
    parser.add_argument(
        "--choice",
        choices=(mpfc_fit.PER_CELL, mpfc_fit.POOLED),
        default=mpfc_fit.PER_CELL,
        help="Each cell's own smoothness by its own REML (default), or one per "
        "curve pooled over the day's cells.",
    )
    parser.add_argument(
        "--search",
        choices=(mpfc_fit.NESTED_SEARCH, mpfc_fit.INTERLEAVED_SEARCH),
        default=mpfc_fit.INTERLEAVED_SEARCH,
        help="The smoothness search (default: the interleaved iteration).",
    )
    parser.add_argument(
        "--finish",
        action="store_true",
        help="With the interleaved search: run the exact search from its answer "
        "(default: the interleaved answer alone).",
    )
    parser.add_argument(
        "--nuisance",
        choices=sorted(sim.NUISANCES),
        default="author",
        help="A simulated response's cells: the author's values, or the rate "
        "distribution measured on the real cells.",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=None,
        help="Default: <data root>/replay_content/models_mpfc_series.",
    )
    return parser


def planned_days(
    sorted_names: Sequence[str],
) -> tuple[list[tuple[str, str, str]], dict[str, list[list[str]]]]:
    """The epoch register's analyzed epochs of the NWB files with cortical
    sorting, as session keys, and those files' other epochs by register
    reason, the reasons in sorted order (the register's split,
    ``runs.series_pieces.analyzed_sessions``, of every epoch the register lists
    for those files)."""
    sorted_names = set(sorted_names)
    keys = []
    for nwb, epoch in read_register().index:
        if nwb in sorted_names:
            animal, date = parse_nwb_filename(nwb)
            keys.append((animal, str(date), str(epoch)))
    analyzed, not_analyzed = sp.analyzed_sessions(keys)
    return analyzed, dict(sorted(not_analyzed.items()))


def search_settings(args) -> dict:
    """The plan's settings of the smoothness choice and its search, as
    ``fit.fit_day`` takes them, and the name of a simulated
    response's nuisance values (``simulation.NUISANCES``)."""
    return {
        "choice": args.choice,
        "search": args.search,
        "finish": args.finish,
        "nuisance": args.nuisance,
    }


def make_plan(argv: Sequence[str]) -> Path:
    """Write an mPFC series run's plan; returns the run folder."""
    args = plan_parser().parse_args(argv)
    rs.require_response_allowed(args.response, args.allow_real_response)
    table = mpfc_models.ALL_MODELS
    unknown = sorted(set(args.models) - set(table))
    if unknown:
        raise SystemExit(f"models not in the mPFC series' table: {unknown}")
    if args.cells_per_day is not None and args.cells_per_day < 1:
        raise SystemExit("--cells-per-day must be at least 1")
    code = rs.code_state()
    if code["dirty"]:
        if args.response.real:
            raise SystemExit(
                "a plan of the real response needs a clean tree: the tree is dirty "
                "(changed files, or untracked files under src/ or scripts/)"
            )
        print("warning: the tree is dirty; the plan records it", file=sys.stderr)
    run_inputs = inputs()
    keys, not_analyzed = planned_days(run_inputs.sorted_nwb_file_names())
    if args.days is not None:
        known = {nwb_file_name(k[0], k[1]) for k in keys}
        missing = sorted(set(args.days) - known)
        if missing:
            raise SystemExit(
                f"days with no analyzed epoch and cortical sorting: {missing}"
            )
        keys = [k for k in keys if nwb_file_name(k[0], k[1]) in set(args.days)]
    if args.animals is not None:
        missing = sorted(set(args.animals) - {k[0] for k in keys})
        if missing:
            raise SystemExit(f"animals with no planned day: {missing}")
        keys = [k for k in keys if k[0] in set(args.animals)]
    planned = {nwb_file_name(k[0], k[1]) for k in keys}
    given = dict(args.cells or [])
    if set(given) - planned:
        raise SystemExit(
            f"--cells names days not planned: {sorted(set(given) - planned)}"
        )
    order = list(table)
    models = sorted(dict.fromkeys(args.models), key=order.index)
    plan = rs.Plan(
        run_id=args.run_id,
        response=args.response.text,
        sessions={
            a: [list(k) for k in keys if k[0] == a]
            for a in sorted({k[0] for k in keys})
        },
        not_analyzed={
            reason: [k for k in left if nwb_file_name(k[0], k[1]) in planned]
            for reason, left in not_analyzed.items()
            if any(nwb_file_name(k[0], k[1]) in planned for k in left)
        },
        kinds=[],
        models=models,
        fit_bys=[],
        settings={
            "cells_per_day": args.cells_per_day,
            "cells": given,
            "cells_seed": args.cells_seed,
            "visit_settings": srd.settings_id(mpfc_models.default_settings()),
            "peak_draws": mio.mss.PEAK_DRAWS,
            "likelihood": "poisson",
            **search_settings(args),
        },
        seed=args.seed
        if args.seed is not None
        else (args.response.seed if args.response.simulated else 0),
        n_draws=args.n_draws,
        inputs=record_inputs(run_inputs.inputs),
        source=run_inputs.source_of(keys),
        commit=code["commit"],
        code=code,
        created_at=datetime.now(UTC).isoformat(),
        family=FAMILY,
        model_terms={m: list(table[m].terms) for m in models},
    )
    run_dir = rs.run_folder(args.run_id, args.response, args.output_root, FAMILY)
    rs.write_plan(run_dir, plan)
    n_pieces = {
        stage: len(rs.pieces(plan, stage)) for stage in rs.FAMILIES[FAMILY].stages
    }
    print(
        f"run folder: {run_dir}\ndays: {len(days(plan))} "
        f"({sum(len(k) for k in plan.sessions.values())} epochs; left out of these "
        "days by the epoch register: "
        + ", ".join(f"{r}: {len(k)}" for r, k in plan.not_analyzed.items())
        + f")\nmodels: {len(models)}\npieces per stage: {n_pieces}",
        flush=True,
    )
    return run_dir


# --- The cohort -------------------------------------------------------------------------


def cell_choice(plan: rs.Plan, day, nwb: str) -> mio.CellChoice:
    """The plan's cells of a day (module docstring)."""
    settings = plan.settings
    if nwb in settings["cells"]:
        return mio.given_cells(day, settings["cells"][nwb])
    n = settings["cells_per_day"]
    if n is None:
        n = len(day.cells)
    return mio.choose_cells(day, n, seed=settings["cells_seed"])


def cohort_piece(plan: rs.Plan, piece: sp.Piece, run_dir: Path, args) -> list[Path]:
    """One day's rows, cells, counts and event sets (module docstring)."""
    run_inputs = inputs()
    all_keys = [tuple(k) for keys in plan.sessions.values() for k in keys]
    rs.check_inputs(
        plan,
        SimpleNamespace(
            inputs=run_inputs.inputs, source=run_inputs.source_of(all_keys)
        ),
    )
    keys = day_keys(plan, piece.animal, piece.fit_by)
    nwb = nwb_file_name(piece.animal, piece.fit_by)
    clock = time.perf_counter()
    day, read = run_inputs.day_rows(keys)
    seconds = {"day_rows": time.perf_counter() - clock}
    choice = cell_choice(plan, day, nwb)
    day = mio.subset_cells(day, choice.cell_ids)
    # the matched-count sets, drawn with the run's seed (the lead, 2026-12-03 16:40 PST)
    day = mr.with_matched_sets(day, plan.seed)
    response = plan.parsed_response
    # the dropped events in no event set whose kernel window covers the day's
    # rows: the models treat those rows as free of events
    reach = (
        NOT_RECORDED
        if day.dropped_windows is None
        else mr.dropped_reach(day.rows, day.dropped_windows)
    )
    stored = {
        "cell_choice": choice.record,
        "read": read,
        "counts": "real",
        "dropped_reach": reach,
    }
    outputs = []
    if response.simulated:
        clock = time.perf_counter()
        nuisance = plan.settings.get("nuisance", "author")
        drawn = sim.draw_response(
            day,
            response.scenario,
            seed=response.seed,
            nuisance=sim.NUISANCES[nuisance],
        )
        stored["nuisance"] = nuisance
        seconds["draw"] = time.perf_counter() - clock
        day = drawn.day
        stored |= {"counts": "drawn", "n_at_max_count": drawn.n_at_max_count}
        clock = time.perf_counter()
        # B0's only term, the epochs' baselines, has no reading and no truth
        with_readings = [
            m
            for m in plan.models
            if set(mpfc_models.model_of(m).terms) != {mpfc_models.SESSION_KEY}
        ]
        truth = (
            sim.truth_table(
                day,
                drawn.planted,
                models=with_readings,
                rows=mpfc_design.prepare_day(day).rows,
            )
            if with_readings
            else sim.TruthTables(pd.DataFrame(), pd.DataFrame(), pd.DataFrame())
        )
        seconds["truth"] = time.perf_counter() - clock
        for part in TRUTH_PARTS:
            path = truth_path(run_dir, piece.animal, piece.fit_by, part)
            rs.write_parquet(path, getattr(truth, part), plan)
            rs.provenance(plan, piece, path)
            outputs.append(path)
    path = cohort_path(run_dir, piece.animal, piece.fit_by)
    clock = time.perf_counter()
    sp.write_pickle(path, {"format": COHORT_FORMAT, "day": day, **stored})
    seconds["write"] = time.perf_counter() - clock
    rs.provenance(
        plan,
        piece,
        path,
        {
            "n_rows": int(len(day.rows)),
            "n_lead_in": int(len(day.lead_in)),
            "n_cells": int(len(day.cells)),
            "cell_ids": choice.record["cell_ids"],
            "counts": stored["counts"],
            "events": {name: int(len(e)) for name, e in day.events.items()},
            "dropped_events_reaching_rows": reach,
            "read": read,
            "seconds": seconds,
        },
    )
    outputs.append(path)
    return outputs


# --- The fit -------------------------------------------------------------------------------


def fit_piece(plan: rs.Plan, piece: sp.Piece, run_dir: Path, args) -> list[Path]:
    """One day's and model's fit over the day's cells (module docstring), with
    the day's design's collinearity (``design.design_collinearity``)
    unless ``args.collinearity`` is ``"skip"``."""
    cohort = cohort_path(run_dir, piece.animal, piece.fit_by)
    sp.require_source(
        run_dir, sp.Piece("cohort", piece.animal, fit_by=piece.fit_by), cohort
    )
    parent_name = planned_parent(plan, piece.model)
    parent, parent_path = None, None
    if parent_name is not None:
        # the worker loop ran this piece only after its parent's was ok
        # (depends_on)
        source = sp.Piece("fit", piece.animal, model=parent_name, fit_by=piece.fit_by)
        parent_path = fit_path(run_dir, piece.animal, piece.fit_by, parent_name)
        sp.require_source(run_dir, source, parent_path)
        parent = mio.load_day_fit(parent_path)
    prepared = prepared_day(cohort)
    clock = time.perf_counter()
    fit = mpfc_fit.fit_day(piece.model, prepared, parent=parent, **fit_settings(plan))
    seconds = time.perf_counter() - clock
    measured = None
    if args.collinearity == "measure":
        clock = time.perf_counter()
        fit = dataclasses.replace(
            fit, collinearity=mpfc_design.design_collinearity(fit.design)
        )
        measured = time.perf_counter() - clock
    path = fit_path(run_dir, piece.animal, piece.fit_by, piece.model)
    mio.save_day_fit(fit, path)
    rs.provenance(
        plan,
        piece,
        path,
        {
            "parent": parent_name,
            "parent_fit": None if parent_path is None else str(parent_path),
            "search": {
                "choice": fit.search.choice,
                "method": fit.search.method,
                "finish": fit.search.finish,
                "start": fit.search.start,
                "n_rounds": fit.search.n_rounds,
                "n_cells_converged": int(fit.search.converged.sum()),
                # fitted cells whose own search did not converge: not kept
                "n_cells_search_not_converged": int(
                    sum(s == mpfc_fit.SEARCH_NOT_CONVERGED for s in fit.status)
                ),
            },
            "fit_seconds": seconds,
            # the day's design's collinearity, once for its cells
            # (design.design_collinearity): "skip" leaves it out
            "collinearity": args.collinearity,
            "collinearity_seconds": measured,
            # the bytes the fitter's chunks are sized to (None on a CPU); the
            # chunk sizes it chose are not on the fit
            "device_bytes_limit": device_limit(),
            "n_cells": int(fit.cell_ids.size),
            "statuses": dict(collections.Counter(fit.status)),
            "cohort": str(cohort),
        },
    )
    return [path]


def _mpfc_models() -> Mapping:
    from continuum_swr_replay.analysis.replay_models.mpfc import models as mpfc_models

    return mpfc_models.ALL_MODELS


def _mpfc_scenarios() -> Mapping:
    from continuum_swr_replay.analysis.replay_models.mpfc import (
        simulation,
    )

    return simulation.SCENARIOS


def _mpfc_load_fit(path: Path) -> object:
    from continuum_swr_replay.analysis.replay_models.mpfc import io as mpfc_io

    return mpfc_io.load_day_fit(path)


#: The mPFC series (the plan's ``family`` ``mpfc``).
FAMILIES["mpfc"] = Family(
    "mpfc",
    # the shared stages but ``rates``, with ``plain`` after ``cohort``
    tuple(
        s
        for stage in SERIES_STAGES
        if stage != "rates"
        for s in ((stage, "plain") if stage == "cohort" else (stage,))
    ),
    (),
    _mpfc_models,
    _mpfc_scenarios,
    lambda: mpfc_series_root(),
    "mpfc_series",
    "mpfc.simulation.draw_response",
    "each cell's spikes drawn on the real rows of its day from a planted "
    "truth (mpfc.simulation)",
    (),
    kind_models=lambda kind: _mpfc_models(),
    plan_models=_mpfc_models,
    # the base and the model with every term, Q-kinds and joint on both bases
    check_models=("B6", "Q-kinds", "Q-kinds on B0", "joint", "joint on B0"),
    pins_model_terms=True,
    load_fit=_mpfc_load_fit,
    plan_script="fit_mpfc_series.py",
    # its stages are run by its own scripts' piece functions (a day's fit
    # holds every cell of the day), on this runner's pieces, claims,
    # status and provenance
    pieces=pieces,
    # a child model's fit piece waits for its parent's of the same day
    depends_on=depends_on,
    # the three truth files of the piece's day
    truth_files=truth_files,
    # a worker keeps the last day it made ready (prepared_day)
    affinity=lambda piece: (piece.animal, piece.fit_by),
    scripts=stage_scripts("mpfc"),
    compared_models=lazy(
        "continuum_swr_replay.analysis.replay_models.mpfc.comparison",
        "compared_models",
    ),
)
