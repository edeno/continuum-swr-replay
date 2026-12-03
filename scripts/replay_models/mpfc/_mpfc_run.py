"""Not a script: what the mPFC series' family in the shared series runner
(``scripts/replay_models/rate/_rate_series_run.py``, ``FAMILIES["mpfc"]``)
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
  then the day, then the table's order, so that a model's piece is taken after
  its parent's of the same day, and a worker that takes the pieces in turn
  makes each day ready once per depth (:func:`prepared_day`);
- ``read``: one day and model;
- ``summarize``: the run;
- ``heldout``: one day (the held-out scores of every compared model);
- ``heldout_summary``: the run;
- ``checks``: one day and checked model (the family's ``check_models`` among
  the plan's models);
- ``checks_summary``: the run.
"""

from __future__ import annotations

import os
import re
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from continuum_swr_replay.analysis.replay_models.mpfc import mpfc_rows as mr
from continuum_swr_replay.analysis.replay_models.mpfc import mpfc_series as ms
from continuum_swr_replay.analysis.replay_models.mpfc import (
    mpfc_series_simulation as sim,
)
from scripts.replay_models.rate import _rate_series_run as rs

#: The family's name, the plan's ``family``.
NAME = "mpfc"


def all_models() -> dict[str, ms.MpfcModel]:
    """Every model a plan can name: ``mpfc_series.MODELS`` and ``VARIANTS``,
    in the table's order (a parent before its children)."""
    return {**ms.MODELS, **ms.VARIANTS}


# --- The days and pieces -------------------------------------------------------------


def days(plan: rs.Plan) -> list[tuple[str, str]]:
    """The plan's recording days, ``(animal, session_date)``, sorted."""
    return sorted({(k[0], k[1]) for keys in plan.sessions.values() for k in keys})


def day_keys(plan: rs.Plan, animal: str, date: str) -> list[tuple[str, str, str]]:
    """The day's planned epochs, as session keys, in time order."""
    return sorted(
        tuple(k) for k in plan.sessions[animal] if (k[0], k[1]) == (animal, date)
    )


def nwb_of(animal: str, date: str) -> str:
    """The NWB file of a recording day."""
    return f"{animal}{date}_.nwb"


def planned_parent(plan: rs.Plan, model: str) -> str | None:
    """The model's parent when the plan fits it, else None (the fit then
    starts without a parent)."""
    parent = ms.model_of(model).parent
    return parent if parent in plan.models else None


def _depth(plan: rs.Plan, model: str) -> int:
    parent = planned_parent(plan, model)
    return 0 if parent is None else 1 + _depth(plan, parent)


def pieces(plan: rs.Plan, stage: str) -> list[rs.Piece]:
    """The pieces of a stage of an mPFC run (module docstring)."""
    if stage in ("summarize", "heldout_summary", "checks_summary"):
        return [rs.Piece(stage)]
    if stage in ("cohort", "heldout"):
        return [rs.Piece(stage, a, fit_by=d) for a, d in days(plan)]
    order = list(all_models())
    models = sorted(plan.models, key=order.index)
    if stage == "fit":
        depths = sorted({_depth(plan, m) for m in models})
        return [
            rs.Piece(stage, a, model=m, fit_by=d)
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
            rs.Piece(stage, a, model=m, fit_by=d) for a, d in days(plan) for m in models
        ]
    return []


# --- Where the outputs are -------------------------------------------------------------


def _safe(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]", "_", text)


def cohort_path(run_dir: Path, animal: str, date: str) -> Path:
    """A day's rows, cells, counts and event sets."""
    return Path(run_dir) / "cohorts" / f"{_safe(animal)}__{date}.pkl"


#: The truth tables of a simulated day, by name: the file's suffix.
TRUTH_PARTS: dict[str, str] = {
    "readings": "",
    "cells": ".cells",
    "population": ".population",
}


def truth_path(run_dir: Path, animal: str, date: str, part: str = "readings") -> Path:
    """A simulated day's planted truth (``mpfc_series_simulation.truth_table``):
    its ``readings``, ``cells`` or ``population`` table."""
    return (
        Path(run_dir) / "truth" / f"{_safe(animal)}__{date}{TRUTH_PARTS[part]}.parquet"
    )


def fit_path(run_dir: Path, animal: str, date: str, model: str) -> Path:
    """A day and model's stored fit (``mpfc_series_io.save_day_fit``)."""
    return Path(run_dir) / "fits" / f"{_safe(animal)}__{date}__{_safe(model)}.pkl"


def provenance(plan: rs.Plan, piece: rs.Piece, output: Path, extra=None) -> None:
    """The shared runner's sidecar and record of an output
    (``_rate_series_run.provenance``), with the truth's files named as this
    family stores them (per day)."""
    extra = dict(extra or {})
    response = plan.parsed_response
    if response.simulated:
        import dataclasses

        extra["simulated"] = {
            "scenario": response.scenario,
            "seed": response.seed,
            **dataclasses.asdict(sim.SCENARIOS[response.scenario]),
            "truth": "truth/<animal>__<session_date>{,.cells,.population}.parquet",
            "drawn_by": rs.FAMILIES[NAME].drawn_by,
        }
    rs.provenance(plan, piece, output, extra)


# --- The prepared day a worker keeps ------------------------------------------------

#: This process's prepared day (one at a time): the cohort file's path and
#: modification time -> ``mpfc_series.PreparedDay``.
_PREPARED: dict = {}


def prepared_day(path: Path) -> ms.PreparedDay:
    """The day of a cohort file made ready (``mpfc_series.prepare_day``),
    kept for the next piece of the same day."""
    import pandas as pd

    key = (str(path), Path(path).stat().st_mtime_ns)
    if key not in _PREPARED:
        _PREPARED.clear()
        _PREPARED[key] = ms.prepare_day(pd.read_pickle(path)["day"])
    return _PREPARED[key]


# --- A running parent ---------------------------------------------------------------------

#: Seconds between two looks at a parent fit piece that another worker runs.
PARENT_POLL_S = 5.0


def _claim_alive(claim: Path) -> bool:
    """Whether a claim's process may still run: True for a claim of another
    host (which cannot be checked from here) or of a live process here."""
    try:
        parts = claim.read_text().split()
    except FileNotFoundError:
        return False
    if len(parts) != 2 or not parts[1].isdigit():
        return False
    if parts[0] != os.uname().nodename:
        return True
    try:
        os.kill(int(parts[1]), 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def wait_while_running(
    run_dir: Path, source: rs.Piece, poll_s: float = PARENT_POLL_S
) -> None:
    """Wait while another worker runs ``source`` (its status ``running`` and
    its claim's process alive); return as soon as it is not running, whatever
    its status (the caller's ``require_source`` then refuses one that is not
    ``ok``)."""
    import json

    status_file = rs.status_path(run_dir, source)
    while True:
        if not status_file.exists():
            return
        status = json.loads(status_file.read_text())
        if status.get("status") != "running":
            return
        if not _claim_alive(rs.claim_path(run_dir, source)):
            return
        time.sleep(poll_s)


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
    cache: dict = field(default_factory=dict)


def _decode_frame_record(keys: Sequence[tuple]) -> dict:
    """Each epoch's cached decode frame: its file's size and modification time."""
    from continuum_swr_replay.analysis.pfc.canonical_events import (
        session_data_over_time_path,
    )

    out = {}
    for key in keys:
        path = session_data_over_time_path(nwb_of(key[0], key[1]), key[2])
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

    ids = [format_epoch_identifier(nwb_of(k[0], k[1]), k[2], "HPC") for k in keys]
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
    from continuum_swr_replay.analysis.replay_models.content import (
        content_series as cs,
    )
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
            format_epoch_identifier(nwb_of(a, d), e, "HPC") in analyzed
            for a, d, e in sessions.itertuples(index=False)
        ]
    ]
    cache.update(
        tables=tables,
        qvals=read_table(table_path("qvals_table")),
        reference=cs.reference_log_duration(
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
    (``visit_rate.cohort_rows``) and their visit table
    (``visit_covariates``); the content rows of both kinds
    (``content_series.content_rows``, with ``len`` read against the median
    log duration over every analyzed epoch's events) less the events the rate
    design does not count (``content_series.leave_out_not_at_risk`` on
    ``visit_rate.not_at_risk_starts``); the SWR source's intervals and the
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
    from continuum_swr_replay.analysis.pfc.canonical_events import (
        session_data_over_time_path,
    )
    from continuum_swr_replay.analysis.pfc.matched_control import (
        artifact_dropped_events,
    )
    from continuum_swr_replay.analysis.replay_models.content import (
        content_series as cs,
    )
    from continuum_swr_replay.analysis.replay_models.rate import visit_rate as vr
    from continuum_swr_replay.analysis.replay_models.visit_covariates import (
        visit_covariates,
    )
    from continuum_swr_replay.data_loaders.spikes import get_pfc_units
    from continuum_swr_replay.decoding.identifiers import format_epoch_identifier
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

    nwb = nwb_of(keys[0][0], keys[0][1])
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
        bins = vr.cohort_rows(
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
            starts = vr.not_at_risk_starts(
                stops, events, experiences, kind=kind, excluded_intervals=excluded
            )
            rows, _ = cs.leave_out_not_at_risk(cohort.kind_rows(kind), {key: starts})
            if key in rows:
                kept.append(rows[key])
        raw = pd.read_pickle(session_data_over_time_path(nwb, key[2]))
        frame = analyzed_time.with_swr_source(raw)
        dropped = artifact_dropped_events(analyzed_time.artifact_event_drops(raw))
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

    inputs = Inputs(
        inputs={
            name: table_path(name)
            for name in ("stop_table", "event_table", "event_arm_table", "qvals_table")
        },
        source_of=source_record,
        sorted_nwb_file_names=lambda: [str(n) for n in pfc_sorted_nwb_file_names()],
        day_rows=lambda keys: None,
    )
    inputs.day_rows = lambda keys: real_day_rows(keys, inputs.cache)
    return inputs


#: This process's inputs (made once).
_INPUTS: list = []


def inputs() -> Inputs:
    """This process's inputs (:func:`load_inputs`, made once)."""
    if not _INPUTS:
        _INPUTS.append(load_inputs())
    return _INPUTS[0]


__all__ = [
    "Inputs",
    "NAME",
    "PARENT_POLL_S",
    "TRUTH_PARTS",
    "all_models",
    "cohort_path",
    "day_keys",
    "days",
    "fit_path",
    "inputs",
    "load_inputs",
    "nwb_of",
    "pieces",
    "planned_parent",
    "prepared_day",
    "provenance",
    "real_day_rows",
    "fit_settings",
    "source_record",
    "truth_path",
    "wait_while_running",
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
