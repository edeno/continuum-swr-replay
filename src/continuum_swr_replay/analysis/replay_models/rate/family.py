"""The rate series' part of the series' runner (``series_runner``): its
family (:data:`series_runner.FAMILIES` ``["rate"]``, registered here) and its
own stages, which its scripts (``scripts/replay_models/rate/``) run.

- the cohort stage (:func:`cohort_piece`): every kind's cohort rows of one
  animal, the bins' rooms and the events' durations (``rate.io.save_cohort``);
  with a simulated response, made from events drawn on the real visits
  (:func:`simulated_cohort_piece`), with the planted truth and the drawn
  events (:func:`save_drawn_events`);
- the fit (:func:`rate_fit`): one model's fit of one kind at one unit, with
  the animal's design cache (:func:`design_cohort`);
- the readings of a stored fit (:func:`reading_tables`, the curve tables of
  :data:`CURVE_TABLES`), the ``rates`` stage (:func:`rates_piece`: the plain
  rates, the observed rates, the event rasters and the event rule's drop,
  :func:`drop_table`) and the readings over units (:func:`summaries`).

The scripts' docstrings say what each stage stores.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

import numpy as np
import pandas as pd

from continuum_swr_replay.paths import rate_series_root
from continuum_swr_replay.runs import series_pieces as sp
from continuum_swr_replay.runs.series_pieces import Piece
from continuum_swr_replay.tables.io import write_table
from continuum_swr_replay.tables.session_keys import unit_fields, unit_key

from .. import observed_cells, series_readings
from .. import series_runner as rs
from .. import visit_cohort as vc
from .. import visit_tables as vt
from ..series_runner import (
    FAMILIES,
    KINDS,
    SERIES_STAGES,
    Family,
    fit_statuses,
    heldout_parents,
    lazy,
    stage_scripts,
)
from . import comparison as rsc
from . import event_kind_model as ekm
from . import event_rasters as er
from . import event_rule_drop as erd
from . import fit as rate_fitting
from . import io as rate_io
from . import models as rate_models
from . import plain_rates as pr
from . import simulation as sr
from . import summaries as vst
from .models import VisitRateSettings

#: The design cache of the last animal a rate fit was made for (both rate
#: kinds share it: their rows are the same bins), kept for its next pieces.
_DESIGNS: dict = {}


def design_cohort(animal: str, cohort: Mapping) -> rate_fitting.PreparedCohort:
    """A rate kind's cohort rows with the animal's design cache: the fits of
    one animal that a worker makes one after another (:func:`pieces` orders
    them so) compute each design column once. The cache is dropped when the
    worker moves to another animal. The fits are those of the plain cohort,
    to the bit (``fit.PreparedCohort``); the columns are keyed by
    their values, so nothing of an older cohort file is read for them."""
    if _DESIGNS.get("animal") != animal:
        _DESIGNS.clear()
        _DESIGNS.update(animal=animal, cache=rate_models.DesignCache())
    return rate_fitting.prepare_cohort(cohort, cache=_DESIGNS["cache"])


def rate_fit(
    cohort: Mapping,
    piece: Piece,
    settings: rate_models.VisitRateSettings,
    table_sha256: Mapping,
    animal_fit: rate_fitting.VisitRateFit | None,
    collinearity: bool = True,
) -> rate_fitting.VisitRateFit:
    """One rate series model's fit of one kind at one unit (the rate family's
    :attr:`Family.fit`): the kind given an event
    (``event_kind_model.fit_event_kind``) or a rate
    (``fit.fit_visit_rate``, with the animal's design cache). A day whose fit
    ends at the step limit is recorded without a value."""
    if piece.kind == "kind":
        return ekm.fit_event_kind(
            cohort,
            model=piece.model,
            settings=settings,
            table_sha256=table_sha256,
            animal_fit=animal_fit,
            collinearity=collinearity,
            record_step_limit=True,
        )
    return rate_fitting.fit_visit_rate(
        design_cohort(piece.animal, cohort),
        model=piece.model,
        kind=KINDS[piece.kind],
        settings=settings,
        table_sha256=table_sha256,
        animal_fit=animal_fit,
        collinearity=collinearity,
        record_step_limit=True,
    )


def cohort_piece(plan: rs.Plan, piece: sp.Piece, run_dir: Path) -> list[Path]:
    """Every kind's cohort rows of one animal, the bins' rooms and the
    events' durations."""
    tables = vt.load_tables()
    rs.check_inputs(plan, tables)
    response = plan.parsed_response
    if response.simulated:
        return simulated_cohort_piece(plan, piece, run_dir)
    rate: dict[str, dict] = {"SWR": {}, "No SWR": {}}
    rooms, durations = {}, {}
    settings = plan.visit_settings(plan.fit_bys[0])
    cap = settings.visit_time_cap_s
    for key in plan.session_keys(piece.animal):
        stops, events, experiences, excluded = tables.session(key)
        for kind in rate:
            rate[kind][key] = vc.cohort_rows(
                stops,
                events,
                experiences,
                kind=kind,
                excluded_intervals=excluded,
                qvals=tables.qvals,
                visit_time_cap_s=cap,
                active_exclusions=settings.analysis_exclusions,
            )
        # the rule-drop check on the time and the events the run analyzes
        rooms[key], durations[key] = _rule_drop_inputs(
            rate["SWR"][key].rows, stops, excluded, events, settings
        )
    return write_cohorts(plan, piece, run_dir, rate, rooms, durations)


def _rule_drop_inputs(
    rows: pd.DataFrame,
    stops: pd.DataFrame,
    excluded: pd.DataFrame | None,
    events: pd.DataFrame,
    settings: VisitRateSettings,
) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    """One session's input to the rule-drop check, on the time and the events
    the run analyzes: the bins' rooms (``event_rule_drop.bin_rooms``, at the
    run's excluded time) and each kind's event durations
    (``event_rule_drop.event_durations``, under the settings' cap and active
    analysis exclusions)."""
    rooms = erd.bin_rooms(
        rows, stops, vc.run_excluded_time(stops, excluded, settings.analysis_exclusions)
    )
    durations = {
        kind: erd.event_durations(
            events,
            kind,
            cap_s=settings.visit_time_cap_s,
            active_exclusions=settings.analysis_exclusions,
        )
        for kind in ("SWR", "No SWR")
    }
    return rooms, durations


def simulated_cohort_piece(plan: rs.Plan, piece: sp.Piece, run_dir: Path) -> list[Path]:
    """The cohort piece of a simulated response: every kind's cohort rows of
    one animal made from events drawn on its real visits
    (``simulation.simulated_cohort``), the bins' rooms, the drawn
    events' durations, and the planted truth (``truth/<animal>.parquet``).
    No real event is read."""
    tables = vt.load_tables()
    response = plan.parsed_response
    keys = plan.session_keys(piece.animal)
    sessions = {key: tables.session(key) for key in keys}
    no_events = next(iter(tables.events.values())).iloc[:0]
    rate, events, truth = sr.simulated_cohort(
        {key: (s[0], s[2], s[3]) for key, s in sessions.items()},
        no_events,
        tables.qvals,
        response.scenario,
        response.seed,
        animal=piece.animal,
        fit_bys=plan.fit_bys,
        settings=plan.visit_settings("animal"),
    )
    path = sp.truth_path(run_dir, piece.animal)
    events_path = save_drawn_events(path.with_suffix(".events.parquet"), events)
    sp.record_output(events_path)
    rs.write_parquet(
        path, truth.assign(scenario=response.scenario, seed=response.seed), plan=plan
    )
    counts = {
        name: {"/".join(k): e.attrs[name] for k, e in events.items()}
        for name in ("n_dropped_by_event_rule", "n_starts_on_piece_end_not_kept")
    }
    rs.provenance(plan, piece, path, counts)
    settings = plan.visit_settings("animal")
    rooms, durations = {}, {}
    for key, s in sessions.items():
        rooms[key], durations[key] = _rule_drop_inputs(
            rate["SWR"][key].rows,
            s[0],
            s[3],
            sr.table_events(events[key]),
            settings,
        )
    return [
        events_path,
        path,
        *write_cohorts(plan, piece, run_dir, rate, rooms, durations),
    ]


#: The index level of :func:`save_drawn_events`' table that names each
#: event's session (``animal/session_date/epoch``).
SESSION_LEVEL = "session_key"


def save_drawn_events(path: Path, events: Mapping[tuple, pd.DataFrame]) -> Path:
    """Store the events a simulated cohort drew (session key -> table, each
    with its counts in ``attrs``) as one parquet table: indexed by
    :data:`SESSION_LEVEL` (``animal/session_date/epoch``) and each table's own
    index, with each session's ``attrs`` in the table's ``attrs`` by that
    name. Returns the file."""
    table = pd.concat(
        {"/".join(key): frame for key, frame in events.items()},
        names=[SESSION_LEVEL],
    )
    table.attrs = {"/".join(key): dict(frame.attrs) for key, frame in events.items()}
    return write_table(table, path)


def write_cohorts(
    plan: rs.Plan,
    piece: sp.Piece,
    run_dir: Path,
    rate: dict[str, dict],
    rooms: dict,
    durations: dict,
) -> list[Path]:
    """Store one animal's cohort of every kind of the run: the two rates'
    rows (``rate``: ``"SWR"`` and ``"No SWR"`` -> session key -> CohortRows),
    the kind model's rows made from them (``rate_io.kind_cohort_from``),
    and with a rate kind's the bins' rooms and the events' durations
    (``durations``: session key -> kind -> durations)."""
    by_kind = {
        "swr": rate["SWR"],
        "no_swr": rate["No SWR"],
        "kind": {
            key: rate_io.kind_cohort_from(rate["SWR"][key], rate["No SWR"][key])
            for key in rate["SWR"]
        },
    }
    outputs = []
    for kind in plan.kinds:
        given: dict = {}
        if kind in rs.RATE_KINDS:
            given = {
                "rooms": rooms,
                "durations": {k: d[rs.KINDS[kind]] for k, d in durations.items()},
            }

        def write(
            path: Path, rules: dict, cohort: dict = by_kind[kind], given: dict = given
        ):
            return rate_io.save_cohort(path, cohort, **given, rules=rules)

        extra = {
            "n_sessions": len(by_kind[kind]),
            "n_rows": int(sum(len(c.rows) for c in by_kind[kind].values())),
        }
        outputs.append(rs.write_cohort(plan, piece, run_dir, kind, write, extra))
    return outputs


#: The curve tables: name -> (the term keys of which the model needs one, the
#: function of the fit that makes it).
CURVE_TABLES = {
    "clock_curves": (
        (rate_models.ARRIVAL_KEY, rate_models.LEAVING_KEY),
        vst.clock_curves,
    ),
    "reward_effect_curves": (
        (rate_models.REWARD_EFFECT_KEY,),
        vst.reward_effect_curves,
    ),
    "lag_curves": ((rate_models.REWARD_HISTORY_KEY,), vst.lag_curves),
    "history_curves": (
        (rate_models.HISTORY_SELF_KEY, rate_models.HISTORY_OTHER_KEY),
        vst.history_curves,
    ),
    "drift_curves": ((rate_models.DRIFT_KEY,), vst.drift_curves),
    "value_curves": ((rate_models.VALUE_SMOOTH_KEY,), vst.value_curves),
    "recency_curves": ((rate_models.RECENCY_KEY,), vst.recency_curves),
    **{
        series_readings.count_effect_table(count): (
            (key,),
            lambda fit, seed, count=count: vst.count_effect_curves(
                fit, count, seed=seed
            ),
        )
        for key, count in rate_models.COUNT_TERMS.items()
    },
    **{
        series_readings.count_shape_table(count): (
            (key,),
            lambda fit, seed, count=count: vst.count_shape_curves(
                fit, count, seed=seed
            ),
        )
        for key, count in rate_models.COUNT_TERMS.items()
    },
}


def reading_tables(
    fit: rate_fitting.VisitRateFit,
    seed: int,
    cohort: dict[tuple, rate_models.CohortRows],
) -> dict[str, pd.DataFrame]:
    """Every unit table of one fit (module docstring), by name; ``cohort``:
    the cohort rows the fit was made from (session key -> ``CohortRows``)."""
    terms = set(fit.spec.terms)
    out = {
        "units": series_readings.units_table(fit),
        "axis_counts": vst.axis_count_table(fit),
    }
    values = [
        vst.unit_estimands(fit, estimand, scale=scale, cohort=cohort)
        for estimand in vst.model_estimands(fit)
        for scale in vst.SCALES
    ]
    if values:
        out["values"] = pd.concat(values, ignore_index=True)
    for name, (keys, make) in CURVE_TABLES.items():
        if terms & set(keys):
            out[name] = make(fit, seed=seed)
    return out


def _units(cohort: dict, fit_by: str) -> dict[tuple, list[tuple]]:
    out: dict[tuple, list[tuple]] = {}
    for key in sorted(cohort):
        out.setdefault(unit_key(key, fit_by), []).append(key)
    return out


def drop_table(
    stored: dict, kind: str, settings: rate_models.VisitRateSettings
) -> pd.DataFrame:
    """The event rule's drop on the leaving curve's cells in each unit of
    ``settings.fit_by``, plain and centered (``event_rule_drop``)."""
    cohort, rooms = stored["cohort"], stored["rooms"]
    parts = []
    for unit, keys in _units(cohort, settings.fit_by).items():
        rows = pd.concat(
            [pd.concat([cohort[k].rows, rooms[k]], axis=1) for k in keys],
            ignore_index=True,
        )
        durations = pd.concat(
            [pd.Series(stored["durations"][k], dtype=float) for k in keys]
        ).to_numpy()
        fields = dict(
            zip(("animal", "session_date", "epoch"), unit_fields(unit), strict=True)
        )
        for center in (False, True):
            drop = erd.expected_drop(rows, durations, settings=settings, center=center)
            parts.append(
                drop.assign(
                    **fields,
                    fit_by=settings.fit_by,
                    kind=kind,
                    centered=center,
                    n_durations=len(durations),
                )
            )
    return pd.concat(parts, ignore_index=True)


def rates_piece(plan: rs.Plan, piece: sp.Piece, run_dir: Path, args) -> list[Path]:
    path = sp.cohort_path(run_dir, piece.animal, piece.kind)
    sp.require_source(run_dir, sp.Piece("cohort", piece.animal), path)
    stored = rs.read_cohort(plan, run_dir, piece.animal, piece.kind)
    folder = Path(run_dir) / "readings" / piece.name
    # the observed rates by the visits around a patch switch (Figure 4c) need
    # the visit covariates, which the cohort carries when a planned model
    # reads one (visit_cohort.cohort_rows' counts["visit_covariates"]); a run
    # without them stores no such table, and the figure refuses it by name
    with_visits = all("visit_covariates" in c.counts for c in stored["cohort"].values())
    counted = (
        {
            "observed_count_rates": pd.concat(
                [
                    pr.observed_count_rates(stored["cohort"], count)
                    for count in pr.PATCH_COUNTS
                ],
                ignore_index=True,
            ).assign(fit_by="animal")
        }
        if with_visits
        else {}
    )
    tables = {
        **counted,
        "plain_rates": pr.plain_rates(stored["cohort"]),
        "observed_rates": pd.concat(
            [
                pr.observed_rates(stored["cohort"], axis=axis)
                for axis in observed_cells.AXES
            ],
            ignore_index=True,
        ).assign(fit_by="animal"),
        **dict(
            zip(
                ("raster_visits", "raster_events"),
                (t.assign(fit_by="animal") for t in er.visit_events(stored["cohort"])),
                strict=True,
            )
        ),
        "event_rule_drop": pd.concat(
            [
                drop_table(stored, rs.KINDS[piece.kind], plan.visit_settings(f))
                for f in plan.fit_bys
            ],
            ignore_index=True,
        ),
    }
    return rs.write_tables(plan, piece, folder, tables)


def summaries(tables: dict[str, pd.DataFrame], plan: rs.Plan) -> tuple[dict, dict]:
    """The readings over units (module docstring), and the errors by name
    (``series_readings.summaries`` with the rate series' curve tables and
    its plain rates)."""
    draws = {"n_draws": plan.n_draws, "seed": plan.seed}

    def plain_rates(name, fit_by, part, table):
        if name == "raster_events":
            visits = tables["raster_visits"].drop_duplicates(
                ["animal", "session_date", "epoch", "visit"]
            )
            return {
                f"raster_density__{clock}": lambda c=clock: er.pool_density(
                    visits, part, c
                )
                for clock in er.CLOCKS
            }
        if name == "observed_rates":
            return {
                f"observed_rates__over_animals__{fit_by}": lambda: (
                    pr.summarize_observed_rates(part)
                )
            }
        if name == "observed_count_rates":
            return {
                f"observed_count_rates__over_animals__{fit_by}": lambda: (
                    pr.summarize_observed_count_rates(part)
                )
            }
        if name != "plain_rates":
            return {}
        return {
            f"plain_rates__over_animals__{fit_by}": lambda: pr.summarize_plain_rates(
                table, fit_by=fit_by, **draws
            )
        }

    return series_readings.summaries(
        tables, CURVE_TABLES, plain_rates, n_draws=plan.n_draws, seed=plan.seed
    )


#: The rate series (the plan's ``family`` ``rate``).
FAMILIES["rate"] = Family(
    "rate",
    SERIES_STAGES,
    tuple(KINDS),
    lambda: {**rate_models.ALL_MODELS, **ekm.KIND_MODELS},
    lambda: sr.SCENARIOS,
    lambda: rate_series_root(),
    "visit_rate_series",
    "simulation.draw_session",
    "events drawn forward on the real visits from a planted truth (simulation)",
    (
        "weak_prior_sd",
        "axis_constant_s",
        "history_axis_constant_s",
        "visit_time_cap_s",
        "arrival_range_s",
        "analysis_exclusions",
    ),
    # the rate's table and the variants of its joint model; the kind model
    # has the table's models only
    kind_models=lambda kind: ekm.KIND_MODELS
    if kind == "kind"
    else rate_models.ALL_MODELS,
    plan_models=lambda: rate_models.ALL_MODELS,
    pins_model_terms=True,
    heldout=lambda: rsc.RATE,
    load_fit=rate_io.load_fit,
    load_checked_fit=rate_io.load_checked_fit,
    read_cohort=rate_io.read_cohort,
    scripts=stage_scripts("rate"),
    compared_models=lambda: rsc.RATE.compared_models(),
    fit=rate_fit,
    depends_on=heldout_parents,
    fit_record=fit_statuses,
    save_fit=rate_io.save_fit,
    reading_tables=reading_tables,
    summaries=summaries,
    checks=lazy(
        "continuum_swr_replay.analysis.replay_models.rate.checks",
        "series_checks",
    ),
    check_tables=lambda: ("time_rescaling", "residuals", "visit_influence"),
)
