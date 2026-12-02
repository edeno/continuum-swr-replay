#!/usr/bin/env python
"""Read the stored fits of a content series run: the unit tables and the
readings over units, without a new fit.

Commands (each runs the pieces of one stage, as ``fit_content_series.py``):

- ``read``: per animal, kind, model and unit of the fit, from the stored fit,
  the unit tables of ``content_series_statistics``
  (``readings/<piece>/<table>.parquet``): ``units`` (each unit's fit, as the
  rate series' ``units`` table), ``values`` (``unit_estimands`` of every
  simple coefficient the model has, on every scale of ``SCALES``; a role level
  of an animal's fit is the mean of its day copies, with ``copies_left_out``;
  the reward effect at the times the unit's events start,
  ``REWARD_AT_EVENT_TIMES``, read from the cohort rows),
  ``day_levels`` (each day's copy of the role levels, for a model with them),
  and each curve table the model has: ``clock_curves``,
  ``reward_effect_curves`` (``rew:cur`` plus the reward-effect curve, from
  C4 on), ``drift_curves``,
  ``lag_curves``, ``familiarity_curves``, ``recency_curves``,
  ``count_effect_curves_<count>``. Every
  table has ``why_no_value``.
- ``summarize``: the whole run (``summaries/``), as the rate series' summary
  (``_rate_series_run.summaries``): every unit table of every piece in one
  table; each curve over the animals and its spread over days; the values
  over the animals for each kind and their difference, per model; and, when
  the run has ``joint`` and ``joint:prev``, every reading of the one beside
  the other (``<table>__joint_vs_joint_prev``, :func:`model_comparisons`). It reads
  every planned ``read`` piece and refuses when one is not ok, unless
  ``--allow-partial``.

The checks are ``assess_content_series.py``; the held-out comparison is not
built yet.

Usage::

    python scripts/replay_models/content/read_content_series.py read --run-dir <run>
    python scripts/replay_models/content/read_content_series.py summarize --run-dir <run>
"""

from __future__ import annotations

import sys
from collections.abc import Sequence
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from continuum_swr_replay.analysis.replay_models.content import (  # noqa: E402
    content_series as cs,
)
from continuum_swr_replay.analysis.replay_models.content import (  # noqa: E402
    content_series_statistics as css,
)
from continuum_swr_replay.runs.io import write_json  # noqa: E402
from scripts.replay_models.rate import _rate_series_run as rs  # noqa: E402

FAMILY = "content"
STAGES = ("read", "summarize")

#: The curve tables: name -> (the term keys of which the model needs one, the
#: function of the fit that makes it).
CURVE_TABLES = {
    "clock_curves": ((cs.ARRIVAL_KEY, cs.LEAVING_KEY), css.clock_curves),
    "reward_effect_curves": ((cs.REWARD_EFFECT_KEY,), css.reward_effect_curves),
    "drift_curves": ((cs.DRIFT_KEY,), css.drift_curves),
    "lag_curves": ((cs.HISTORY_KEY,), css.lag_curves),
    "familiarity_curves": ((cs.FAMILIARITY_KEY,), css.familiarity_curves),
    "recency_curves": ((cs.RECENCY_KEY,), css.recency_curves),
    **{
        f"count_effect_curves_{count}": (
            (key,),
            lambda fit, seed, count=count: css.count_effect_curves(
                fit, count, seed=seed
            ),
        )
        for key, count in (
            (cs.RULE_CHANGE_KEY, cs.SINCE_RULE_CHANGE),
            (cs.PATCH_SWITCH_KEY, cs.SINCE_PATCH_SWITCH),
        )
    },
}


def reading_tables(
    fit: cs.ContentSeriesFit, seed: int, cohort: dict[tuple, pd.DataFrame]
) -> dict[str, pd.DataFrame]:
    """Every unit table of one fit (module docstring), by name; ``cohort``:
    the rows of the fit's kind it was made from (session key -> rows)."""
    terms = set(fit.spec.terms)
    out = {"units": rs.units_table(fit)}
    values = [
        css.unit_estimands(fit, estimand, scale=scale, cohort=cohort)
        for estimand, (_, _, key) in css.ESTIMANDS.items()
        if key in terms
        for scale in css.SCALES
    ]
    if values:
        out["values"] = pd.concat(values, ignore_index=True)
    if cs.ROLE_KEY in terms:
        days = [css.day_levels(fit, e) for e in ("role_current", "role_previous")]
        if any(len(d) for d in days):
            out["day_levels"] = pd.concat(days, ignore_index=True)
    for name, (keys, make) in CURVE_TABLES.items():
        if terms & set(keys):
            out[name] = make(fit, seed=seed)
    return out


def read_piece(plan: rs.Plan, piece: rs.Piece, run_dir: Path, args) -> list[Path]:
    path = rs.fit_path(run_dir, piece.animal, piece.kind, piece.model, piece.fit_by)
    rs.require_source(
        run_dir, rs.Piece("fit", piece.animal, piece.kind, piece.model), path
    )
    fit = pd.read_pickle(path)
    rows = rs.cohort_path(run_dir, piece.animal, piece.kind)
    rs.require_source(run_dir, rs.Piece("cohort", piece.animal), rows)
    cohort = pd.read_pickle(rows)["cohort"]
    folder = Path(run_dir) / "readings" / piece.name
    outputs = []
    for name, table in reading_tables(fit, plan.seed, cohort).items():
        out = folder / f"{name}.parquet"
        rs.write_parquet(out, table, plan)
        rs.provenance(plan, piece, out)
        outputs.append(out)
    return outputs


def summarize_piece(plan: rs.Plan, piece: rs.Piece, run_dir: Path, args) -> list[Path]:
    read, complete = rs.completeness(run_dir, plan, ("read",), args.allow_partial)
    made, errors = rs.summaries(rs.gathered(run_dir, read), plan, CURVE_TABLES)
    made.update(model_comparisons(made, errors))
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


#: The alternative full model compared with its parent at the summarize stage.
COMPARED = ("joint", "joint:prev")


def model_comparisons(made: dict, errors: dict) -> dict[str, pd.DataFrame]:
    """Every reading of ``joint`` beside the same reading of ``joint:prev``
    (:data:`COMPARED`; ``content_series_statistics.compare_models``): each
    summary table that holds both models (a values or curve table per unit,
    a curve table over the animals), and each pair of values tables over the
    animals (one per model, ``values__over_animals__<unit>__<model>``), as
    ``<name>__joint_vs_joint_prev``. A table with no estimate or no
    uncertainty (``se``, ``sd``) is not compared; a comparison that fails is
    listed in ``errors``."""
    base, variant = COMPARED
    tables = {}
    for name, table in made.items():
        if name.endswith(f"__{base}") and f"{name}{variant[len(base) :]}" in made:
            pair = [
                table.assign(model=base),
                made[f"{name}{variant[len(base) :]}"].assign(model=variant),
            ]
            tables[name.removesuffix(f"__{base}")] = pd.concat(pair, ignore_index=True)
        elif "model" in table and set(COMPARED) <= set(table["model"]):
            tables[name] = table
    out = {}
    for name, table in tables.items():
        if "estimate" not in table or not {"se", "sd"} & set(table.columns):
            continue
        compared = f"{name}__joint_vs_joint_prev"
        try:
            out[compared] = css.compare_models(table, *COMPARED)
        except Exception as error:  # listed; the other summaries are made
            errors[compared] = f"{type(error).__name__}: {error}"
    return out


WORK = {"read": read_piece, "summarize": summarize_piece}


def main(argv: Sequence[str] | None = None) -> None:
    argv = sys.argv[1:] if argv is None else list(argv)
    args = rs.stage_parser(__doc__.splitlines()[0], STAGES).parse_args(argv)
    rs.start_stage(args, FAMILY)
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
