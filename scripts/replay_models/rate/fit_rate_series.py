#!/usr/bin/env python
"""Fit the models of the visit rate series, and store the fits.

The series is ``visit_rate.MODELS`` (``docs/rate_series.md``); the kind given
an event is ``event_kind_model.KIND_MODELS``. This script plans a run, makes
each animal's cohort rows once (every kind), and fits each animal, kind and
model at each unit of the fit; the readings are made from the stored fits by
``read_rate_series.py``, the held-out comparison and the checks by
``assess_rate_series.py``. ``launch_rate_series.py`` runs the stages in tmux
with many workers.

Commands:

- ``plan``: write the run's ``run.json`` (the response, the animals and their
  sessions: the tables' sessions that the epoch register analyzes, the others
  listed by their register reason in ``not_analyzed``; the kinds, the models,
  the units, the settings, the input tables' hashes, the code: its commit and whether the tree is dirty; a plan of the
  real response refuses a dirty tree). The run folder is ``<data root>/replay_content/models_rate_series/
  <run id>__response-<real | simulated-<scenario>-<seed>>``
  (``paths.rate_series_root``).
- ``cohort``: per animal, each session's cohort rows of SWR and of No SWR
  (``visit_rate.cohort_rows`` with ``qvals_table``) and the kind model's rows
  from them (``series_io.kind_cohort_from``); with a simulated response the
  rows are made from events drawn on the real visits
  (``_rate_series_run.simulated_cohort``) and the planted truth is stored.
  Also each bin's room to its limit and the events' durations (the event
  rule's drop, ``event_rule_drop``). Stored as
  ``cohorts/<animal>__<kind>.pkl``: a dict with ``cohort`` (session key ->
  ``CohortRows``), ``rooms`` and ``durations``.
- ``fit``: per animal, kind and model, the fit at each unit of the run, the
  animal first: a day's fit holds the penalties of the animal fit of the same
  run (``visit_rate.fit_visit_rate`` with ``animal_fit``). A worker keeps one
  design cache for the animal it fits (``visit_rate.PreparedCohort``, both
  rate kinds): the pieces of one animal that it takes one after another
  compute each design column once, with the same numbers. One worker per
  animal shares the most. Stored as
  ``fits/<animal>__<kind>__<model>__<unit>.pkl`` (``series_io.save_fit``:
  the ``VisitRateFit`` whole, with its designs) and its records as JSON lines
  beside it. ``--collinearity skip`` (synthetic responses only) leaves the
  records' collinearity out (each term's entry says it was not computed); the
  piece status (``options``) and the provenance say so.
- ``manifest``: what ran (``manifest.json``).
- ``clear-claims``: remove a stage's claims (only when none of its workers
  runs).

THE RESPONSE (``--response``): ``simulated:<scenario>:<seed>`` fits events drawn forward in time
on the real visits from a planted scenario (``simulated_response``; the
cohort step rebuilds the rows from the drawn events, and the cohort stage
also writes the planted truth, ``truth/<animal>.parquet``:
:func:`simulated_cohort_piece`); ``real`` fits the real event starts and is refused unless
``--allow-real-response`` is given too (at ``plan`` and at every stage). The
choice is in the folder's name, in ``run.json`` and in every output's
``.provenance.json`` (``response``, ``response_is_real``).

Each output has a ``.provenance.json`` sidecar; each piece writes its status
(``pieces/<stage>/<piece>.json``: ok or failed with the error, its time, the
process's peak memory, the device). A finished piece is skipped unless
``--overwrite``.

Usage (from the repository root, with the data root set)::

    python scripts/replay_models/rate/fit_rate_series.py plan \\
        --run-id try1 --response simulated:nothing_planted:1 --animals chimi \\
        --kinds swr --models B6 joint
    python scripts/replay_models/rate/fit_rate_series.py cohort \\
        --run-dir <run folder>
    python scripts/replay_models/rate/fit_rate_series.py fit \\
        --run-dir <run folder> --device cpu
"""

from __future__ import annotations

import argparse
import sys
import time
from collections.abc import Sequence
from functools import partial
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from continuum_swr_replay.analysis.replay_models.rate import (  # noqa: E402
    event_kind_model as ekm,
)
from continuum_swr_replay.analysis.replay_models.rate import (  # noqa: E402
    event_rule_drop as erd,
)
from continuum_swr_replay.analysis.replay_models.rate import series_io  # noqa: E402
from continuum_swr_replay.analysis.replay_models.rate import (  # noqa: E402
    simulated_response as sr,
)
from continuum_swr_replay.analysis.replay_models.rate import (  # noqa: E402
    visit_rate as vr,
)
from scripts.replay_models.rate import _rate_series_run as rs  # noqa: E402

#: The stages this script runs.
STAGES = ("cohort", "fit")

#: The cohort rows of the last animal and kind read, kept for the next piece.
_COHORT: dict = {}

#: The design cache of the last animal fitted (both kinds share it: their
#: rows are the same bins), kept for the animal's next pieces.
_DESIGNS: dict = {}


def plan_parser(family: str = "rate") -> argparse.ArgumentParser:
    """The options of ``plan`` (``_rate_series_run.plan_parser``)."""
    return rs.plan_parser(family)


def make_plan(argv: Sequence[str]) -> Path:
    """Write a rate series run's plan (``_rate_series_run.make_plan``);
    returns the run folder."""
    return rs.make_plan(argv)


# --- The stages -------------------------------------------------------------------

#: This process's tables (read once).
_TABLES: list = []


def _tables() -> rs.Tables:
    if not _TABLES:
        _TABLES.append(rs.load_tables())
    return _TABLES[0]


def cohort_piece(plan: rs.Plan, piece: rs.Piece, run_dir: Path) -> list[Path]:
    """Every kind's cohort rows of one animal, the bins' rooms and the
    events' durations."""
    tables = _tables()
    rs.check_inputs(plan, tables)
    response = plan.parsed_response
    if response.simulated:
        return simulated_cohort_piece(plan, piece, run_dir)
    by_kind: dict[str, dict] = {k: {} for k in rs.KINDS}
    rooms, durations = {}, {}
    for key in plan.session_keys(piece.animal):
        stops, events, experiences, excluded = tables.session(key)
        rate = {
            kind: vr.cohort_rows(
                stops,
                events,
                experiences,
                kind=kind,
                excluded_intervals=excluded,
                qvals=tables.qvals,
            )
            for kind in ("SWR", "No SWR")
        }
        by_kind["swr"][key] = rate["SWR"]
        by_kind["no_swr"][key] = rate["No SWR"]
        by_kind["kind"][key] = series_io.kind_cohort_from(rate["SWR"], rate["No SWR"])
        rooms[key] = erd.bin_rooms(rate["SWR"].rows, stops, excluded)
        durations[key] = {
            kind: erd.event_durations(events, kind) for kind in ("SWR", "No SWR")
        }
    outputs = []
    for kind in plan.kinds:
        path = rs.cohort_path(run_dir, piece.animal, kind)
        stored = {"cohort": by_kind[kind]}
        if kind in rs.RATE_KINDS:
            stored |= {
                "rooms": rooms,
                "durations": {k: d[rs.KINDS[kind]] for k, d in durations.items()},
            }
        rs.write_pickle(path, stored)
        rs.provenance(
            plan,
            piece,
            path,
            {
                "n_sessions": len(by_kind[kind]),
                "n_rows": int(sum(len(c.rows) for c in by_kind[kind].values())),
            },
        )
        outputs.append(path)
    return outputs


def simulated_cohort_piece(plan: rs.Plan, piece: rs.Piece, run_dir: Path) -> list[Path]:
    """The cohort piece of a simulated response: every kind's cohort rows of
    one animal made from events drawn on its real visits
    (``_rate_series_run.simulated_cohort``), the bins' rooms, the drawn
    events' durations, and the planted truth (``truth/<animal>.parquet``).
    No real event is read."""
    tables = _tables()
    response = plan.parsed_response
    keys = plan.session_keys(piece.animal)
    sessions = {key: tables.session(key) for key in keys}
    no_events = next(iter(tables.events.values())).iloc[:0]
    rate, events, truth = rs.simulated_cohort(
        {key: (s[0], s[2], s[3]) for key, s in sessions.items()},
        no_events,
        tables.qvals,
        response,
        animal=piece.animal,
        fit_bys=plan.fit_bys,
        settings=plan.visit_settings("animal"),
    )
    path = rs.truth_path(run_dir, piece.animal)
    events_path = path.with_suffix(".events.pkl")
    rs.write_pickle(events_path, events)
    rs.record_output(events_path)
    rs.write_parquet(
        path, truth.assign(scenario=response.scenario, seed=response.seed), plan=plan
    )
    counts = {
        name: {"/".join(k): e.attrs[name] for k, e in events.items()}
        for name in ("n_dropped_by_event_rule", "n_starts_on_piece_end_not_kept")
    }
    rs.provenance(plan, piece, path, counts)
    outputs = [events_path, path]
    by_kind = {
        "swr": rate["SWR"],
        "no_swr": rate["No SWR"],
        "kind": {
            key: series_io.kind_cohort_from(rate["SWR"][key], rate["No SWR"][key])
            for key in keys
        },
    }
    for kind in plan.kinds:
        path = rs.cohort_path(run_dir, piece.animal, kind)
        stored = {"cohort": by_kind[kind]}
        if kind in rs.RATE_KINDS:
            stored |= {
                "rooms": {
                    key: erd.bin_rooms(rate["SWR"][key].rows, s[0], s[3])
                    for key, s in sessions.items()
                },
                "durations": {
                    key: erd.event_durations(
                        sr.table_events(events[key]), rs.KINDS[kind]
                    )
                    for key in keys
                },
            }
        rs.write_pickle(path, stored)
        rs.provenance(
            plan,
            piece,
            path,
            {
                "n_sessions": len(by_kind[kind]),
                "n_rows": int(sum(len(c.rows) for c in by_kind[kind].values())),
            },
        )
        outputs.append(path)
    return outputs


def load_cohort(run_dir: Path, animal: str, kind: str) -> dict:
    """An animal's stored cohort rows of a kind, kept for the next piece."""
    path = rs.cohort_path(run_dir, animal, kind)
    key = (path, path.stat().st_mtime_ns)
    if _COHORT.get("key") != key:
        _COHORT.clear()
        _COHORT.update(key=key, value=pd.read_pickle(path))
    return _COHORT["value"]


def prepared_cohort(run_dir: Path, animal: str, kind: str) -> vr.PreparedCohort:
    """An animal's cohort rows of a kind with the animal's design cache: the
    pieces of one animal that a worker takes one after another (``pieces``
    orders them so) compute each design column once. The cache is dropped
    when the worker moves to another animal. The fits are those of the
    plain cohort, to the bit (``visit_rate.PreparedCohort``); a cohort file
    written again is read again (:func:`load_cohort`), and its columns are
    keyed by their values, so nothing of the old file is read for it."""
    if _DESIGNS.get("animal") != animal:
        _DESIGNS.clear()
        _DESIGNS.update(animal=animal, cache=vr.DesignCache())
    cohort = load_cohort(run_dir, animal, kind)["cohort"]
    return vr.prepare_cohort(cohort, cache=_DESIGNS["cache"])


def fit_one(
    cohort: dict,
    kind: str,
    model: str,
    settings: vr.VisitRateSettings,
    table_sha256: dict,
    animal_fit: vr.VisitRateFit | None,
    collinearity: bool = True,
) -> vr.VisitRateFit:
    """One model's fit of one kind at one unit (the runner calls no other
    model code); ``collinearity`` False: the records' collinearity is not
    measured (each term says so)."""
    if kind == "kind":
        return ekm.fit_event_kind(
            cohort,
            model=model,
            settings=settings,
            table_sha256=table_sha256,
            animal_fit=animal_fit,
            collinearity=collinearity,
        )
    return vr.fit_visit_rate(
        cohort,
        model=model,
        kind=rs.KINDS[kind],
        settings=settings,
        table_sha256=table_sha256,
        animal_fit=animal_fit,
        collinearity=collinearity,
    )


#: The fit stage's ``--collinearity`` choices.
COLLINEARITY = ("measure", "skip")


def fit_piece(
    plan: rs.Plan, piece: rs.Piece, run_dir: Path, collinearity: str = "measure"
) -> list[Path]:
    """One animal's, kind's and model's fits at each unit of the run, the
    animal's first; with ``collinearity`` "skip", the records' collinearity
    is not measured (refused for the real response)."""
    require_collinearity_allowed(plan, collinearity)
    rs.require_source(
        run_dir,
        rs.Piece("cohort", piece.animal),
        rs.cohort_path(run_dir, piece.animal, piece.kind),
    )
    cohort = (
        load_cohort(run_dir, piece.animal, piece.kind)["cohort"]
        if piece.kind == "kind"
        else prepared_cohort(run_dir, piece.animal, piece.kind)
    )
    animal_fit, outputs = None, []
    for fit_by in plan.fit_bys:
        clock = time.perf_counter()
        fit = fit_one(
            cohort,
            piece.kind,
            piece.model,
            plan.visit_settings(fit_by),
            rs.input_hashes(plan),
            animal_fit if fit_by != "animal" else None,
            collinearity == "measure",
        )
        seconds = time.perf_counter() - clock
        path = rs.fit_path(run_dir, piece.animal, piece.kind, piece.model, fit_by)
        path.parent.mkdir(parents=True, exist_ok=True)
        series_io.save_fit(fit, path)
        rs.provenance(
            plan,
            piece,
            path,
            {
                "fit_by": fit_by,
                "fit_seconds": seconds,
                "statuses": [r.status for r in fit.records],
                "collinearity": collinearity,
                "cohort": str(rs.cohort_path(run_dir, piece.animal, piece.kind)),
            },
        )
        outputs.append(path)
        if fit_by == "animal":
            animal_fit = fit
    return outputs


def require_collinearity_allowed(plan: rs.Plan, collinearity: str) -> None:
    """Refuse an unknown ``--collinearity``, and ``skip`` for the real
    response: the paper's fits keep the collinearity record.

    Raises
    ------
    SystemExit
    """
    if collinearity not in COLLINEARITY:
        raise SystemExit(f"--collinearity must be one of {COLLINEARITY}")
    if collinearity == "skip" and plan.parsed_response.real:
        raise SystemExit(
            "--collinearity skip is for synthetic responses: the fits of the real "
            "response keep the collinearity record"
        )


WORK = {"cohort": cohort_piece, "fit": fit_piece}


def main(argv: Sequence[str] | None = None) -> None:
    argv = sys.argv[1:] if argv is None else list(argv)
    if argv and argv[0] == "plan":
        make_plan(argv)
        return
    if rs.run_admin(argv):
        return
    parser = rs.stage_parser(__doc__.splitlines()[0], STAGES)
    parser.add_argument(
        "--collinearity",
        choices=COLLINEARITY,
        default="measure",
        help="fit: 'skip' leaves the records' collinearity out (synthetic "
        "responses only; each term's entry says it was not computed).",
    )
    args = parser.parse_args(argv)
    plan = rs.start_stage(args)
    options = {}
    work = partial(WORK[args.stage], run_dir=args.run_dir)
    if args.stage == "fit":
        require_collinearity_allowed(plan, args.collinearity)
        options = {"collinearity": args.collinearity}
        work = partial(work, collinearity=args.collinearity)
    counts = rs.run_stage(
        args.run_dir,
        args.stage,
        work,
        only=args.piece,
        overwrite=args.overwrite,
        overwrite_before=args.overwrite_before,
        options=options,
    )
    rs.exit_on_failure(counts)


if __name__ == "__main__":
    main()
