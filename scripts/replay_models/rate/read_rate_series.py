#!/usr/bin/env python
"""Read the stored fits of a rate series run: the unit tables and the
readings over units, without a new fit.

Commands (each runs the pieces of one stage, as ``fit_rate_series.py``):

- ``read``: per animal, kind, model and unit of the fit, from the stored fit
  (``series_io.load_fit``) and the animal's stored cohort rows of the kind
  (where the events are), the unit tables of ``visit_rate_statistics``
  (``readings/<piece>/<table>.parquet``): ``units`` (each unit's fit:
  status, ``no_fit``, rows, events, penalties, edf), ``axis_counts``
  (``axis_count_table``), ``values`` (``unit_estimands`` of every simple
  coefficient the model has, on every scale of ``SCALES``; with ``rew:value``
  also the value slope in rewarded time, in unrewarded time and their
  difference on the value's scales, ``VALUE_IN_REWARDED_TIME``,
  ``VALUE_IN_UNREWARDED_TIME``, ``VALUE_REWARDED_LESS_UNREWARDED``; with the
  well term each well's level, the SD of the levels and its noise floor,
  ``WELL_LEVEL_ESTIMANDS``, ``WELL_SD``, ``WELL_SD_NOISE_FLOOR``; with the
  reward-effect curve the reward effect at the times events of the kind
  start, ``REWARD_AT_EVENT_TIMES``, read from the cohort rows), and each curve
  table the model has: ``clock_curves``, ``reward_effect_curves``,
  ``lag_curves``, ``history_curves``, ``drift_curves``,
  ``count_effect_curves_<count>``. Every table has ``why_no_value``; the kind
  model's tables are made the same way.
- ``rates``: per animal and rate kind, from the stored cohort rows: the plain
  rates (``plain_rates.plain_rates``) and the drop of the log rate before
  leaving that the event rule gives (``event_rule_drop.expected_drop`` on the
  leaving curve's cells, at each unit of the plan, plain and centered), both
  design counts of the rows with the run's response.
- ``summarize``: the whole run (``summaries/``): every unit table of every
  piece in one table (``<table>.parquet``); each curve over the animals
  (``<table>__over_animals__<unit>.parquet``, ``curve_over_animals``) and
  its spread over days (``<table>__spread_over_days.parquet``); the values
  over the animals for each kind and their difference
  (``values__over_animals__<unit>.parquet``, ``summarize_estimands``, per
  model; the rate kinds only, as it needs both) and their spread over days;
  the plain rates over the animals (``plain_rates__over_animals__<unit>``).
  The curves of every kind, the kind model's among them, are read over the
  animals and over days; the kind model's simple coefficients have no value
  over the animals (``summarize_estimands`` is of the two rate kinds). It
  reads every planned ``read`` and ``rates`` piece and refuses when one is
  not ok, unless ``--allow-partial``; every summary table carries
  ``partial``, ``animals_planned`` and ``animals_read``. A table that cannot
  be summarized is listed with its error in ``summaries/errors.json``, and
  the piece fails.

A piece reads only a source piece that is ok, finished before it started and
unchanged (``_rate_series_run.require_source``). Every output has a
``.provenance.json`` sidecar with the run's response; every table carries
``response`` and ``run_id``.

Usage::

    python scripts/replay_models/rate/read_rate_series.py read --run-dir <run folder>
    python scripts/replay_models/rate/read_rate_series.py rates --run-dir <run folder>
    python scripts/replay_models/rate/read_rate_series.py summarize --run-dir <run folder>
"""

from __future__ import annotations

import json
import sys
from collections.abc import Sequence
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from continuum_swr_replay.analysis.replay_models.rate import (  # noqa: E402
    event_rule_drop as erd,
)
from continuum_swr_replay.analysis.replay_models.rate import (  # noqa: E402
    plain_rates as pr,
)
from continuum_swr_replay.analysis.replay_models.rate import series_io  # noqa: E402
from continuum_swr_replay.analysis.replay_models.rate import (  # noqa: E402
    visit_rate as vr,
)
from continuum_swr_replay.analysis.replay_models.rate import (  # noqa: E402
    visit_rate_statistics as vst,
)
from continuum_swr_replay.runs.io import json_ready, write_json  # noqa: E402
from continuum_swr_replay.tables.session_keys import (  # noqa: E402
    unit_fields,
    unit_key,
)
from scripts.replay_models.rate import _rate_series_run as rs  # noqa: E402

STAGES = ("read", "rates", "summarize")

#: The curve tables: name -> (the term keys of which the model needs one, the
#: function of the fit that makes it).
CURVE_TABLES = {
    "clock_curves": ((vr.ARRIVAL_KEY, vr.LEAVING_KEY), vst.clock_curves),
    "reward_effect_curves": ((vr.REWARD_EFFECT_KEY,), vst.reward_effect_curves),
    "lag_curves": ((vr.REWARD_HISTORY_KEY,), vst.lag_curves),
    "history_curves": (
        (vr.HISTORY_SELF_KEY, vr.HISTORY_OTHER_KEY),
        vst.history_curves,
    ),
    "drift_curves": ((vr.DRIFT_KEY,), vst.drift_curves),
    **{
        f"count_effect_curves_{count}": (
            (key,),
            lambda fit, seed, count=count: vst.count_effect_curves(
                fit, count, seed=seed
            ),
        )
        for key, count in vr.COUNT_TERMS.items()
    },
}


def units_table(fit: vr.VisitRateFit) -> pd.DataFrame:
    """One row per unit of a fit: its key, the fit's status and counts, and
    its penalties and edf (JSON)."""
    rows = []
    for record in fit.records:
        rows.append(
            {
                **vr.unit_columns(record),
                "kind": fit.kind,
                "model": fit.model,
                "settings": vst.settings_id(fit.settings),
                "status": record.status,
                "no_fit": record.no_fit,
                "n_rows": record.n_rows,
                "n_units": record.n_units,
                "n_events": float(record.n_events),
                "n_sessions": len(record.sessions),
                "newton_decrement": float(record.newton_decrement),
                "n_iter": record.n_iter,
                "left_out": json.dumps(json_ready(record.left_out)),
                "log_penalty": json.dumps(json_ready(record.log_penalty)),
                "edf": json.dumps(json_ready(record.edf)),
            }
        )
    return pd.DataFrame(rows)


def reading_tables(
    fit: vr.VisitRateFit, seed: int, cohort: dict[tuple, vr.CohortRows]
) -> dict[str, pd.DataFrame]:
    """Every unit table of one fit (module docstring), by name; ``cohort``:
    the cohort rows the fit was made from (session key -> ``CohortRows``)."""
    terms = set(fit.spec.terms)
    out = {"units": units_table(fit), "axis_counts": vst.axis_count_table(fit)}
    values = [
        vst.unit_estimands(fit, estimand, scale=scale, cohort=cohort)
        for estimand, (_, key) in vst.ESTIMANDS.items()
        if key in terms
        for scale in vst.SCALES
    ]
    if values:
        out["values"] = pd.concat(values, ignore_index=True)
    for name, (keys, make) in CURVE_TABLES.items():
        if terms & set(keys):
            out[name] = make(fit, seed=seed)
    return out


def read_piece(plan: rs.Plan, piece: rs.Piece, run_dir: Path, args) -> list[Path]:
    path = rs.fit_path(run_dir, piece.animal, piece.kind, piece.model, piece.fit_by)
    rs.require_source(
        run_dir, rs.Piece("fit", piece.animal, piece.kind, piece.model), path
    )
    fit = series_io.load_fit(path)
    rows = rs.cohort_path(run_dir, piece.animal, piece.kind)
    rs.require_source(run_dir, rs.Piece("cohort", piece.animal), rows)
    cohort = pd.read_pickle(rows)["cohort"]
    folder = Path(run_dir) / "readings" / piece.name
    outputs = []
    for name, table in reading_tables(fit, plan.seed, cohort).items():
        path = folder / f"{name}.parquet"
        rs.write_parquet(path, table, plan)
        rs.provenance(plan, piece, path)
        outputs.append(path)
    return outputs


def _units(cohort: dict, fit_by: str) -> dict[tuple, list[tuple]]:
    out: dict[tuple, list[tuple]] = {}
    for key in sorted(cohort):
        out.setdefault(unit_key(key, fit_by), []).append(key)
    return out


def drop_table(stored: dict, kind: str, settings: vr.VisitRateSettings) -> pd.DataFrame:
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


def rates_piece(plan: rs.Plan, piece: rs.Piece, run_dir: Path, args) -> list[Path]:
    path = rs.cohort_path(run_dir, piece.animal, piece.kind)
    rs.require_source(run_dir, rs.Piece("cohort", piece.animal), path)
    stored = pd.read_pickle(path)
    folder = Path(run_dir) / "readings" / piece.name
    tables = {
        "plain_rates": pr.plain_rates(stored["cohort"]),
        "event_rule_drop": pd.concat(
            [
                drop_table(stored, rs.KINDS[piece.kind], plan.visit_settings(f))
                for f in plan.fit_bys
            ],
            ignore_index=True,
        ),
    }
    outputs = []
    for name, table in tables.items():
        path = folder / f"{name}.parquet"
        rs.write_parquet(path, table, plan)
        rs.provenance(plan, piece, path)
        outputs.append(path)
    return outputs


def gathered(run_dir: Path, sources: list[rs.Piece]) -> dict[str, pd.DataFrame]:
    """Every table of the given pieces' readings (the outputs their status
    records), concatenated by name, without the label columns."""
    tables: dict[str, list] = {}
    for source in sources:
        status = rs.require_source(run_dir, source)
        for entry in status["outputs"]:
            path = Path(entry["path"])
            if path.suffix == ".parquet":
                table = rs.without_labels(pd.read_parquet(path))
                tables.setdefault(path.stem, []).append(table)
    return {
        name: pd.concat([p for p in parts if len(p)], ignore_index=True)
        if any(len(p) for p in parts)
        else parts[0]
        for name, parts in tables.items()
    }


def summaries(tables: dict[str, pd.DataFrame], plan: rs.Plan) -> tuple[dict, dict]:
    """The readings over units (module docstring), and the errors by name."""
    out, errors = {}, {}
    draws = {"n_draws": plan.n_draws, "seed": plan.seed}

    def attempt(name, make):
        try:
            out[name] = make()
        except Exception as error:  # listed; the other summaries are made
            errors[name] = f"{type(error).__name__}: {error}"

    for name, table in tables.items():
        out[name] = table
        if not len(table) or "fit_by" not in table:
            continue
        for fit_by, part in table.groupby("fit_by"):
            if name in CURVE_TABLES:
                attempt(
                    f"{name}__over_animals__{fit_by}",
                    lambda p=part: vst.curve_over_animals(p, **draws),
                )
            elif name == "values":
                rate = part[part["kind"].isin([rs.KINDS[k] for k in rs.RATE_KINDS])]
                for model, values in rate.groupby("model"):
                    if set(values["kind"]) != {"SWR", "No SWR"}:
                        continue  # the summary is of both kinds and their difference
                    attempt(
                        f"values__over_animals__{fit_by}__{model}",
                        lambda v=values: vst.summarize_estimands(v, **draws),
                    )
            elif name == "plain_rates":
                attempt(
                    f"plain_rates__over_animals__{fit_by}",
                    lambda f=fit_by, t=table: pr.summarize_plain_rates(
                        t, fit_by=f, **draws
                    ),
                )
            if fit_by == "day" and (name in CURVE_TABLES or name == "values"):
                attempt(
                    f"{name}__spread_over_days",
                    lambda p=part: vst.spread_over_days(p),
                )
    return out, errors


def summarize_piece(plan: rs.Plan, piece: rs.Piece, run_dir: Path, args) -> list[Path]:
    read, complete = rs.completeness(
        run_dir, plan, ("read", "rates"), args.allow_partial
    )
    made, errors = summaries(gathered(run_dir, read), plan)
    folder = Path(run_dir) / "summaries"
    outputs = []
    for name, table in made.items():
        path = folder / f"{name}.parquet"
        rs.write_parquet(path, table.assign(**complete["columns"]), plan)
        rs.provenance(
            plan,
            piece,
            path,
            {
                "partial": complete["columns"]["partial"],
                "pieces_not_read": complete["pieces_not_read"],
            },
        )
        outputs.append(path)
    write_json(folder / "errors.json", errors, indent=2)
    rs.record_output(folder / "errors.json")
    if errors:
        raise RuntimeError(f"{len(errors)} summaries failed: {sorted(errors)}")
    return outputs


WORK = {"read": read_piece, "rates": rates_piece, "summarize": summarize_piece}


def main(argv: Sequence[str] | None = None) -> None:
    argv = sys.argv[1:] if argv is None else list(argv)
    args = rs.stage_parser(__doc__.splitlines()[0], STAGES).parse_args(argv)
    rs.start_stage(args)
    counts = rs.run_stage(
        args.run_dir,
        args.stage,
        lambda plan, piece: WORK[args.stage](plan, piece, args.run_dir, args),
        only=args.piece,
        overwrite=args.overwrite,
        overwrite_before=args.overwrite_before,
    )
    rs.exit_on_failure(counts)


if __name__ == "__main__":
    main()
