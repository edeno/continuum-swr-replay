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
import hashlib
import json
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import xarray as xr

from continuum_swr_replay.analysis.event_definition.analysis_rules import (
    RULES,
    analysis_rules,
)
from continuum_swr_replay.analysis.regression.responses import device_limit
from continuum_swr_replay.data_loaders.epoch_register import read_register
from continuum_swr_replay.decoding.identifiers import (
    format_epoch_identifier,
    nwb_file_name,
    parse_nwb_filename,
)
from continuum_swr_replay.paths import mpfc_series_root, processed_data_dir, table_path
from continuum_swr_replay.runs import series_pieces as sp
from continuum_swr_replay.runs.cli import add_run_id_argument
from continuum_swr_replay.runs.fit_provenance import record_inputs
from continuum_swr_replay.runs.stored_pieces import (
    check_part,
    dumps_standard_json,
    part_entry,
    read_netcdf,
    read_stored_header,
    write_netcdf,
    write_text_atomically,
)
from continuum_swr_replay.tables.io import read_table, write_table
from continuum_swr_replay.tables.session_keys import SESSION_COLUMNS

from .. import series_form as sf
from .. import series_readings as srd
from .. import series_runner as rs
from ..series_io import (
    check_rules_selection,
    require_current_rules,
    settings_entry,
    settings_from_entry,
)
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
    """A day's stored cohort (rows, cells, counts and event sets): its header
    file ``cohorts/<animal>__<date>.cohort.json`` (:func:`save_cohort`; the
    shared runner's ``series_pieces.cohort_path`` with the date as the
    kind)."""
    return sp.cohort_path(run_dir, animal, date)


def checks_dir(run_dir: Path, animal: str, date: str, model: str) -> Path:
    """A day's and model's folder of checks, the ``checks`` stage's piece
    (``stages.checks_piece`` writes it, Figure 7 reads it)."""
    piece = sp.Piece("checks", animal, model=model, fit_by=date)
    return Path(run_dir) / "checks" / piece.name


#: The format of a stored cohort (:func:`save_cohort`): a JSON header and
#: parts in open formats, no pickle (the day holds each cell's spikes on the
#: lead-in bins the own history reads, M22, since ``mpfc_cohort_2``). 8 since
#: the stored format of rebuild's ``mpfc_cohort_7`` meets the next run's day:
#: the day holds the matched-count sets (``rows.MATCHED_EVENT_SETS``, drawn
#: with the run's seed, the lead, 2026-12-03 16:40 PST) among its event sets
#: and ``rec``'s center in the header. 9 since
#: each non-local event carries the weights of ``rows.ARM_WEIGHTS`` by the
#: content series' places (``current``, ``near_well``, ``near_trunk``,
#: ``far_trunk``, ``rec`` over the visited far wells; the lead, 2026-12-12,
#: "Follow content fully"), no longer by role (``cur``, ``prev``,
#: ``trunk_cur``, ``trunk_oth``, ``rec`` over the visited other leaf arms,
#: M44). 10 since ``rec`` is over every visited well, with a center for each
#: place (``DayRows.recency_centers``), as the content series' recency curve
#: (the lead, 2026-12-27). A cohort of another format, or of the store of pickles, is refused
#: (:func:`cohort_file`): the cohort stage is run again.
COHORT_FORMAT = "mpfc_cohort_10"

#: The tables of a day (``rows.DayRows``) a stored cohort holds, each
#: ``<stem>.<name>.parquet`` (``dropped_windows`` only when recorded).
COHORT_TABLES: tuple[str, ...] = ("cells", "rows", "lead_in", "dropped_windows")


#: What a cohort file, or its provenance, holds for a count it was made
#: without (a file made before the count was recorded, or a day without its
#: dropped windows).
NOT_RECORDED = "not recorded"


def dropped_reach_of(stored: dict) -> dict | str:
    """A cohort file's count of the dropped events whose kernel window covers
    fitted rows, per epoch (``rows.dropped_reach``, the cohort stage's
    ``dropped_reach``); :data:`NOT_RECORDED` for a file made without it."""
    return stored.get("dropped_reach", NOT_RECORDED)


def _session_list(by_session: Mapping) -> list:
    return [[list(key), value] for key, value in by_session.items()]


def save_cohort(path: Path, stored: Mapping) -> Path:
    """Store a cohort piece's day and record without pickles
    (``docs/design/2026-12-06-stored-fits-without-pickles.md``): the day's
    tables (:data:`COHORT_TABLES`) as parquet, each event set as one parquet
    file listed by name in the header (``event_sets``), the counts on the rows
    and on the lead-in bins in ``arrays.nc`` (``counts(row, cell)``,
    ``lead_in_counts(lead_in_row, cell)``, in their integer type, compressed
    and chunked one cell at a time), and the header ``path``
    (``<stem>.cohort.json``) with the format, the record's fields (every key
    of ``stored`` but ``format`` and ``day``), the day's counts by epoch
    (``left_out``, ``event_counts``) and, under ``parts``, every file the
    header owns with its sha256 (the form of a fit's header: part name ->
    ``file`` and ``sha256``); ``tables``, ``event_sets`` and ``arrays`` name
    their parts' keys.

    Parameters
    ----------
    path : Path
        The header file (:func:`cohort_path`); its folder is made.
    stored : mapping
        ``day`` (``rows.DayRows``), ``settings`` (the run's
        ``VisitRateSettings``, :func:`visit_settings`: stored as
        ``series_io.settings_entry`` writes it, every field) and the record
        (``cell_choice``, ``read``, ``counts``, ...), JSON. The header also
        holds the record of the rules the day is made under (``rules``,
        ``analysis_rules.analysis_rules`` of these settings, read now).

    Returns
    -------
    Path
        ``path``.

    Raises
    ------
    ValueError
        If the counts are not of an integer type, or a field cannot be stored
        as JSON.
    """
    path = Path(path)
    if not path.name.endswith(sp.COHORT_HEADER):
        raise ValueError(f"{path}: a cohort's header ends in {sp.COHORT_HEADER}")
    if not isinstance(stored.get("settings"), sf.VisitRateSettings):
        raise ValueError(f"{path}: a cohort is stored with its run's settings")
    path.parent.mkdir(parents=True, exist_ok=True)
    day = stored["day"]
    counts, lead = np.asarray(day.counts), np.asarray(day.lead_in_counts)
    for what, values in (("counts", counts), ("lead-in counts", lead)):
        if values.dtype.kind not in "iu":
            raise ValueError(f"{path}: the {what} are {values.dtype}, not integers")
    parts: dict[str, dict] = {}
    tables = {}
    for name in COHORT_TABLES:
        table = getattr(day, name)
        if table is None:
            continue
        part = f"{name}.parquet"
        write_table(table, sp.part_path(path, part))
        parts[part] = part_entry(sp.part_path(path, part))
        tables[name] = part
    event_sets = []
    for i, (name, frame) in enumerate(day.events.items()):
        part = f"event_set_{i}.parquet"
        write_table(frame, sp.part_path(path, part))
        parts[part] = part_entry(sp.part_path(path, part))
        event_sets.append({"name": name, "part": part})
    arrays = sp.part_path(path, "arrays.nc")
    dataset = xr.Dataset(
        {
            "counts": (("row", "cell"), counts),
            "lead_in_counts": (("lead_in_row", "cell"), lead),
        }
    )
    # one cell per chunk: a reader takes a cell at a time
    write_netcdf(
        arrays,
        dataset,
        chunks={
            name: (variable.shape[0], 1)
            for name, variable in dataset.data_vars.items()
            if variable.size
        },
    )
    parts["arrays.nc"] = part_entry(arrays)
    header = {
        "format": COHORT_FORMAT,
        "settings": settings_entry(stored["settings"]),
        RULES: analysis_rules(stored["settings"]),
        "fields": {
            k: v for k, v in stored.items() if k not in ("format", "day", "settings")
        },
        "left_out": _session_list(day.left_out),
        "event_counts": _session_list(day.event_counts),
        "recency_centers": dict(day.recency_centers),
        "tables": tables,
        "event_sets": event_sets,
        "arrays": "arrays.nc",
        "parts": parts,
    }
    write_text_atomically(path, dumps_standard_json(header, indent=1) + "\n")
    return path


def cohort_format_staleness(run_dir: Path) -> str | None:
    """Why a run's values are pending because its stored days are of another
    format than :data:`COHORT_FORMAT` (their columns have another meaning), or
    None."""
    formats = {
        json.loads(path.read_text()).get("format")
        for path in (Path(run_dir) / "cohorts").glob("*.cohort.json")
    }
    others = sorted(str(f) for f in formats - {COHORT_FORMAT})
    if not others:
        return None
    return (
        f"the run's days are stored as {', '.join(others)}, not {COHORT_FORMAT}; "
        "run the series again"
    )


def cohort_file(path: Path) -> dict:
    """A stored cohort (:func:`save_cohort`), each part checked by its
    sha256: ``format``, ``day`` (``rows.DayRows``), ``settings`` (the
    ``VisitRateSettings`` the cohort was made with, every field as stored,
    ``series_io.settings_from_entry``), ``rules`` (the record of the rules it
    was made under, whose selection must agree with the settings,
    ``series_io.check_rules_selection``) and the record's fields
    (``cell_choice``, ``read``, ``counts``, ...).

    Raises
    ------
    ValueError
        If the cohort is of the store of pickles or not of
        :data:`COHORT_FORMAT`, a part is missing or has changed since it was
        written, its header lacks the settings, a field of them or the record
        of the rules (written before they were stored), or that record's
        selection disagrees with the settings.
    """
    path = Path(path)
    mio.refuse_pickle(path, "cohort")
    header = read_stored_header(path, COHORT_FORMAT, "mPFC cohort")
    if "settings" not in header:
        raise ValueError(
            f"{path}: the cohort stores no settings: written before they were "
            "stored; run the cohort stage again"
        )
    check_rules_selection(header, path)
    settings = settings_from_entry(header["settings"])
    parts = header["parts"]
    tables = {
        name: read_table(check_part(path, parts[part]))
        for name, part in header["tables"].items()
    }
    events = {
        entry["name"]: read_table(check_part(path, parts[entry["part"]]))
        for entry in header["event_sets"]
    }
    arrays = read_netcdf(check_part(path, parts[header["arrays"]]))
    day = mr.DayRows(
        cells=tables["cells"],
        rows=tables["rows"],
        counts=arrays["counts"].values,
        events=events,
        lead_in=tables["lead_in"],
        lead_in_counts=arrays["lead_in_counts"].values,
        left_out={tuple(key): value for key, value in header["left_out"]},
        event_counts={tuple(key): value for key, value in header["event_counts"]},
        dropped_windows=tables.get("dropped_windows"),
        recency_centers=dict(header["recency_centers"]),
    )
    return {
        "format": COHORT_FORMAT,
        "day": day,
        "settings": settings,
        RULES: header[RULES],
        **header["fields"],
    }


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
    """A day and model's stored fit: its header file
    ``fits/<animal>__<date>__<model>.fit.json`` (``io.save_day_fit``)."""
    name = f"{sp.safe(animal)}__{date}__{sp.safe(model)}{sp.FIT_HEADER}"
    return Path(run_dir) / "fits" / name


def heldout_full_fit_path(run_dir: Path, tag: str, piece: sp.Piece) -> Path:
    """Where a ``heldout`` full-fit piece stores its day fit (``io.save_day_fit``):
    ``heldout/<settings>/full_fits/<animal>__<date>__<model>.fit.json``."""
    name = f"{sp.safe(piece.animal)}__{piece.fit_by}__{sp.safe(piece.model)}"
    return Path(run_dir) / "heldout" / tag / "full_fits" / f"{name}{sp.FIT_HEADER}"


# --- The prepared day a worker keeps ------------------------------------------------

#: This process's prepared day (one at a time): the cohort file's path and
#: modification time -> ``design.PreparedDay``.
_PREPARED: dict = {}


def prepared_day(path: Path) -> mpfc_design.PreparedDay:
    """The day of a stored cohort made ready (``design.prepare_day``) with
    the cohort's stored settings and rules (never the code's defaults),
    kept for the next piece of the same day."""
    key = (str(path), Path(path).stat().st_mtime_ns)
    if key not in _PREPARED:
        _PREPARED.clear()
        stored = cohort_file(path)
        _PREPARED[key] = mpfc_design.prepare_day(
            stored["day"], stored["settings"], stored["rules"]
        )
    return _PREPARED[key]


def read_cohort(path: Path) -> dict:
    """A stored cohort as the shared runner reads it (``Family.read_cohort``,
    ``series_runner.verify_fits``): :func:`cohort_file`'s contents and
    ``cohort``, the day made ready (:func:`prepared_day`), which the fits'
    readers take (``io.load_day_fit``, ``io.load_checked_day_fit``)."""
    return {**cohort_file(path), "cohort": prepared_day(path)}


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
        A day's session keys (its analyzed epochs, in time order) and the
        run's settings (:func:`visit_settings`: the cap on the time since
        arrival and the analysis exclusions) -> the day's ``rows.DayRows``
        with the real counts, and a record of what was read (JSON-ready).
    """

    inputs: dict
    source_of: Callable[[Sequence[tuple]], dict]
    sorted_nwb_file_names: Callable[[], Sequence[str]]
    day_rows: Callable[[Sequence[tuple], sf.VisitRateSettings], tuple[mr.DayRows, dict]]


def _decode_frame_record(keys: Sequence[tuple]) -> dict:
    """Each epoch's cached decode frame: its file's size and modification time."""
    from continuum_swr_replay.decoding.files import decode_paths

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
    """The session cache's record of the epochs (``session_cache_record``), the
    rules of the visits it gives (``analysis_rules``, as the rate and content
    series' tables record them, ``visit_tables``) and each epoch's decode
    frame file (:func:`_decode_frame_record`)."""
    from continuum_swr_replay import session_cache

    ids = [
        format_epoch_identifier(nwb_file_name(k[0], k[1]), k[2], "HPC") for k in keys
    ]
    return {
        "session_cache": session_cache.session_cache_record(ids),
        # a change refuses the run's cohort stage (series_runner.check_inputs)
        "rules": analysis_rules(selects=False, visits_of=ids),
        "session_data_over_time": _decode_frame_record(keys),
    }


def _tables(cache: dict) -> dict:
    """The canonical tables (read once per process), the reference log
    duration of the content series
    (``visit_tables.register_reference_log_duration``), and each session's
    excluded time."""
    if cache:
        return cache

    from continuum_swr_replay.analysis.event_definition import analyzed_time
    from continuum_swr_replay.analysis.replay_models import visit_tables as vt

    tables = {
        name: vt.read_session_table(table_path(name))
        for name in ("stop_table", "event_table", "event_arm_table")
    }
    cache.update(
        tables=tables,
        qvals=read_table(table_path("qvals_table")),
        reference=vt.register_reference_log_duration(tables["event_arm_table"]),
        excluded=analyzed_time.excluded_intervals_by_session(tables["stop_table"]),
    )
    return cache


def epoch_nonlocal_rows(
    cohort,
    stops: pd.DataFrame,
    events: pd.DataFrame,
    experiences: pd.DataFrame,
    key: tuple[str, str, str],
    *,
    excluded_intervals: pd.DataFrame,
    settings: sf.VisitRateSettings,
    artifact_dropped: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """One epoch's content rows of both kinds less the events the rate design
    does not count, and the windows of the events in no event set.

    Parameters
    ----------
    cohort : content_cohort.ContentCohort
        The epoch's content rows (``content_cohort.content_rows``).
    stops, events : pd.DataFrame
        The epoch's stops and events (the stop and event tables' rows).
    experiences : pd.DataFrame
        The epoch's port experiences.
    key : (animal, session_date, epoch)
    excluded_intervals : pd.DataFrame
        The epoch's excluded time.
    settings : VisitRateSettings
        The run's settings (the cap, the analysis exclusions).
    artifact_dropped : pd.DataFrame
        The windows the analyzed-time rule dropped
        (``rows.artifact_dropped_events``).

    Returns
    -------
    content_rows : pd.DataFrame
        Both kinds' rows less the events listed by
        ``visit_cohort.not_at_risk_starts`` with the run's cap and analysis
        exclusions (``content_cohort.leave_out_not_at_risk``).
    dropped_windows : pd.DataFrame
        ``artifact_dropped`` (``start_time``, ``end_time``, ``reason``) and,
        after it, the events left out for a reason of
        ``rows.LEFT_OUT_AS_DROPPED`` (an active analysis exclusion, the cap),
        each with its start, its end (its last sample) and that reason, in
        start order (the lead's decision of 2026-12-08: such an event is
        treated as an event the analyzed-time rule dropped). An event left out
        only for starting with no at-risk time is not among them.
    """
    from continuum_swr_replay.analysis.replay_models import content_cohort as cc
    from continuum_swr_replay.analysis.replay_models import visit_cohort as vc

    kept, left = [], []
    for kind in ("SWR", "No SWR"):
        starts = vc.not_at_risk_starts(
            stops,
            events,
            experiences,
            kind=kind,
            excluded_intervals=excluded_intervals,
            visit_time_cap_s=settings.visit_time_cap_s,
            active_exclusions=settings.analysis_exclusions,
        )
        rows = cohort.kind_rows(kind)
        # the reasons of rows.LEFT_OUT_AS_DROPPED one at a time, to know each
        # event's, then every other reason
        for reason in mr.LEFT_OUT_AS_DROPPED:
            before = rows
            rows, _ = cc.leave_out_not_at_risk(
                rows, {key: starts}, lambda r, reason=reason: r == reason
            )
            if key in before:
                gone = before[key].loc[
                    ~before[key]["event_id"].isin(rows[key]["event_id"])
                ]
                left.append(
                    gone.groupby("event_id", sort=False)[
                        ["event_start_s", "event_end_s"]
                    ]
                    .first()
                    .assign(reason=reason)
                )
        rows, _ = cc.leave_out_not_at_risk(
            rows, {key: starts}, lambda r: r not in mr.LEFT_OUT_AS_DROPPED
        )
        if key in rows:
            kept.append(rows[key])
    columns = ["start_time", "end_time", "reason"]
    left_out = (
        pd.concat(left)
        .rename(columns={"event_start_s": "start_time", "event_end_s": "end_time"})
        .sort_values("start_time", kind="stable")[columns]
        if left
        else pd.DataFrame(columns=columns)
    )
    dropped = pd.concat(
        [artifact_dropped[columns], left_out], ignore_index=True
    ).astype({"start_time": float, "end_time": float, "reason": object})
    return pd.concat(kept, ignore_index=True), dropped


def real_day_rows(
    keys: Sequence[tuple],
    settings: sf.VisitRateSettings,
    cache: dict,
    brain_area: str = "mPFC",
) -> tuple[mr.DayRows, dict]:
    """A recording day's rows, real spike counts, cells and event sets
    (``rows.day_rows``) from the canonical tables, the session cache,
    the cached decode frames and the cortical sorting (``get_pfc_units``, the
    database read only).

    Each epoch's inputs are built as the rate and content series build
    theirs, with the run's settings (``settings``): the rate design's
    in-visit bins with no event counted and no cap
    (``visit_cohort.cohort_rows(..., visit_time_cap_s=None,
    active_exclusions=settings.analysis_exclusions)``; the rows apply the cap
    themselves, ``rows.epoch_rows``) and the covariates of every visit
    (``visit_cohort.session_visit_covariates``, with no cap and no analysis
    exclusion cut out, as the content series makes them; the rate series makes
    its own from the bins the exclusions cut); the content rows of both kinds
    (``content_cohort.content_rows``, with ``len`` read against the median
    log duration over every analyzed epoch's analyzed events, as the content
    series asks; the mPFC series reads the events, their kinds, times and
    shares on the arms, not ``len``) less the events
    the rate design does not count (``content_cohort.leave_out_not_at_risk``
    on ``visit_cohort.not_at_risk_starts`` with the run's cap and analysis
    exclusions); the SWR source's intervals and the windows the analyzed-time
    rule dropped, from the decode frame; the epoch's active analysis
    exclusions (``analysis_exclusions.active_epoch_exclusions``, none while
    no run of them is pinned).

    Returns
    -------
    day : rows.DayRows
    record : dict
        The units read (count, a SHA-256 over their sort groups, ids and
        spike times) and the seconds of each step.
    """

    from continuum_swr_replay.analysis.event_definition import (
        analysis_exclusions,
        analyzed_time,
    )
    from continuum_swr_replay.analysis.replay_models import content_cohort as cc
    from continuum_swr_replay.analysis.replay_models import visit_cohort as vc
    from continuum_swr_replay.analysis.replay_models import visit_tables as vt
    from continuum_swr_replay.data_loaders.spikes import get_pfc_units
    from continuum_swr_replay.decoding.files import decode_paths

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
        experiences = vt.cached_experiences(key)
        bins = vc.cohort_rows(
            stops,
            events.iloc[:0],
            experiences,
            kind="SWR",
            excluded_intervals=excluded,
            visit_time_cap_s=None,
            active_exclusions=settings.analysis_exclusions,
        ).rows
        # every visit, also one an exclusion covers: its events are joined to it
        # before they are left out (epoch_nonlocal_rows)
        visits = vc.session_visit_covariates(
            stops, events, experiences, qvals, excluded_intervals=excluded
        )
        cohort = cc.content_rows(
            of(tables["event_arm_table"], key),
            {key: experiences},
            visits,
            reference_log_duration=loaded["reference"],
        )
        raw = pd.read_pickle(
            decode_paths(
                format_epoch_identifier(nwb, key[2], "HPC"), processed_data_dir()
            ).data_over_time
        )
        frame = analyzed_time.with_swr_source(raw)
        content, dropped = epoch_nonlocal_rows(
            cohort,
            stops,
            events,
            experiences,
            key,
            excluded_intervals=excluded,
            settings=settings,
            artifact_dropped=mr.artifact_dropped_events(
                analyzed_time.artifact_event_drops(raw)
            ),
        )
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
                content_rows=content,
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
                exclusions=analysis_exclusions.active_epoch_exclusions(
                    format_epoch_identifier(nwb, key[2], "HPC"),
                    settings.analysis_exclusions,
                ),
            )
        )
        del frame
    seconds["epoch_inputs"] = time.perf_counter() - clock
    clock = time.perf_counter()
    day = mr.day_rows(units, epochs, visit_time_cap_s=settings.visit_time_cap_s)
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


#: The plan's settings of the visit rules (``VisitRateSettings`` fields), on
#: the plan's command line as the rate and content series take them
#: (``series_runner.plan_parser``; ``series_runner.plan_settings`` leaves out
#: ``analysis_exclusions`` at its default while no run of them is pinned).
VISIT_SETTINGS: tuple[str, ...] = (
    "visit_time_cap_s",
    "arrival_range_s",
    "analysis_exclusions",
)


def visit_settings(plan: rs.Plan) -> sf.VisitRateSettings:
    """The run's settings of the series: the series' defaults
    (``models.default_settings``: its weak prior) with the plan's cap on the
    time since arrival, arrival range and analysis exclusions
    (:data:`VISIT_SETTINGS`).

    Raises
    ------
    ValueError
        If the plan records no cap or no arrival range (a plan of an earlier
        form, made before the cap: its rows had none).
    """
    missing = [
        k for k in ("visit_time_cap_s", "arrival_range_s") if k not in plan.settings
    ]
    if missing:
        raise ValueError(
            f"the plan records no {missing}: a plan of an earlier form; plan the "
            "run again"
        )
    given = {k: plan.settings[k] for k in VISIT_SETTINGS if k in plan.settings}
    return dataclasses.replace(mpfc_models.default_settings(), **given)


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
    # the visit rules' settings, as the rate and content series' plans take
    # them (series_runner.plan_parser)
    defaults = mpfc_models.default_settings()
    for name in VISIT_SETTINGS:
        parser.add_argument(
            f"--{name.replace('_', '-')}",
            type=sf.SETTING_TYPES.get(name, float),
            default=getattr(defaults, name),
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
    visit = rs.plan_settings(args, VISIT_SETTINGS)
    settings = dataclasses.replace(mpfc_models.default_settings(), **visit)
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
            "visit_settings": srd.settings_id(settings),
            **visit,
            "peak_draws": mio.mss.PEAK_DRAWS,
            "likelihood": "poisson",
            **search_settings(args),
        },
        rules=analysis_rules(settings),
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
    settings = visit_settings(plan)
    clock = time.perf_counter()
    day, read = run_inputs.day_rows(keys, settings)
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
        "settings": settings,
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
            arrival_range_s=settings.arrival_range_s,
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
                settings=settings,
                rows=mpfc_design.prepare_day(day, settings).rows,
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
    save_cohort(path, {"day": day, **stored})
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
    prepared = prepared_day(cohort)
    # a run is fitted only under its own rules (the shared fit stage's rule)
    require_current_rules(prepared, cohort, plan.settings)
    if parent_path is not None:
        parent = mio.load_day_fit(parent_path, prepared)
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
    mio.save_day_fit(fit, path, prepared)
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
    return mpfc_models.ALL_MODELS


def _mpfc_scenarios() -> Mapping:
    return sim.SCENARIOS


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
    # a fit read with its day's cohort made ready (read_cohort's "cohort"):
    # a read checks the names and bases, the full check the rows' sums too
    load_fit=mio.load_day_fit,
    load_checked_fit=mio.load_checked_day_fit,
    read_cohort=read_cohort,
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
