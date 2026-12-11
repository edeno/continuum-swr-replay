#!/usr/bin/env python
"""The collinearity gate of the rate series' covariates, on the analyzed visits.

For every session of the canonical stop table, lays the in-visit bins
(``replay_models.visit_design.visit_timebins`` with no events: the behavior
only), keeps them by ``select_analyzed_events`` (the analyzed visits: those
with a bin), and gives each visit its covariates
(``replay_models.visit_covariates.visit_covariates``, from
``qvals_table`` and the session's port experiences, read from the
behavioral-context cache only) and its outcome, ten earlier outcomes and
visit index (``series_form.outcome_columns`` at the visit's first bin, the
model's own columns). Then ``visit_covariate_gate.collinearity_gate``
reports, per animal and for all animals, on the set: value, uncertainty,
this visit's outcome, outcome x value, the ten earlier outcomes, the
recording day (linear), and the visit index, the trials since the rule
change and the visits since the patch entry (curves, on the model's bases).

Two parameterizations, each its own rows (``parameterization``): ``model``,
the product of the outcome and the value centered on the animal's mean over
its visits (the form the model fits, ``models.REW_X_VALUE``, at the unit
animal), and ``raw_product``, the outcome times the raw value.

The gate weights each visit once and reads the whole-visit outcome; the
model weights its bins by at-risk seconds and reads ``rew`` on the bin clock
(0 before the pump onset). A visit with a missing covariate (no qvals row:
mostly the session's final visit, an omission) is left out of the gate's
measures and counted; the model keeps it at the neutral value.

No event is read and nothing is fitted: the tables are counts and
correlations of the design.

Outputs, under the replay-content root
(``$CSR_PROCESSED_DATA_DIR/replay_content``),
``models_convention/checks/``: ``visit_covariate_gate_terms.parquet`` (one
row per parameterization, scope and covariate) and
``visit_covariate_gate_pairs.parquet`` (one row per parameterization, scope
and pair), each with its ``.provenance.json`` sidecar: the input tables'
SHA-256, the commit and command line, the subset
(its record of the rules, ``analysis_rules.analysis_rules``), the session-cache digest
(``session_cache.session_cache_record``), the visits with a missing covariate
by animal and reason with their rewarded share, the visits whose reward
disagrees with ``qvals_table``, and each covariate's mean and SD over the
analyzed visits (the project's rule; the tables keep the raw units). With
``--max-per-animal`` the files end in ``_smoke``.

Usage:
    uv run python scripts/replay_models/rate/check_visit_covariate_collinearity.py
    uv run python scripts/replay_models/rate/check_visit_covariate_collinearity.py \
        --max-per-animal 1
"""

from __future__ import annotations

import argparse
import logging
import sys
from collections.abc import Sequence
from functools import partial
from pathlib import Path

from continuum_swr_replay import session_cache
from continuum_swr_replay.analysis.event_definition.analysis_rules import analysis_rules
from continuum_swr_replay.analysis.event_definition.analyzed_time import (
    excluded_intervals_by_session,
)
from continuum_swr_replay.analysis.replay_models.rate import models as rate_models
from continuum_swr_replay.analysis.replay_models.rate.visit_covariate_gate import (
    CURVES,
    LINEAR,
    add_products,
    check_in_visit_timing,
    gate_tables,
    missing_by_reason,
    missing_counts,
    scale_reference,
    session_visits,
)
from continuum_swr_replay.analysis.replay_models.visit_covariates import (
    VALUE,
    VISIT_COVARIATES,
)
from continuum_swr_replay.analysis.replay_models.visit_tables import (
    cached_experiences,
    epoch_id,
    read_session_table,
)
from continuum_swr_replay.paths import replay_content_dir, table_path
from continuum_swr_replay.runs.device import default_jax_platforms
from continuum_swr_replay.runs.fit_provenance import (
    record_inputs,
    write_fit_provenance,
)
from continuum_swr_replay.runs.io import json_ready
from continuum_swr_replay.tables.io import read_table, write_parquet_atomically
from continuum_swr_replay.tables.session_keys import (
    SESSION_COLUMNS,
    subset_max_per_animal,
)

logger = logging.getLogger(__name__)


def input_paths() -> dict[str, Path]:
    """The tables the gate reads, under ``paths.replay_content_dir()``."""
    return {
        "stop_table": table_path("stop_table"),
        "qvals_table": table_path("qvals_table"),
    }


def output_paths(smoke: bool) -> dict[str, Path]:
    """The gate's two tables, under ``paths.replay_content_dir()``."""
    suffix = "_smoke" if smoke else ""
    folder = replay_content_dir() / "models_convention" / "checks"
    return {
        name: folder / f"visit_covariate_gate_{name}{suffix}.parquet"
        for name in ("terms", "pairs")
    }


def main(argv: Sequence[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    default_jax_platforms("cpu")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--max-per-animal",
        type=int,
        default=None,
        help="Smoke mode: keep only the first N sessions per animal.",
    )
    parser.add_argument(
        "--behavior-cache-dir",
        type=Path,
        default=None,
        help=(
            "The behavioral-context cache root the port experiences are read "
            "from; default the table builders' (replay_content/_session_cache)."
        ),
    )
    argv = sys.argv[1:] if argv is None else list(argv)
    args = parser.parse_args(argv)
    # The cache the port experiences are read from, passed down to every read.
    cache_dir = (
        None if args.behavior_cache_dir is None else args.behavior_cache_dir.resolve()
    )

    # Every covariate is known on every bin inside the visit.
    check_in_visit_timing(
        [
            *VISIT_COVARIATES,
            rate_models.TRIAL,
            *rate_models.PAST_OUTCOME_COLUMNS,
            f"{rate_models.REWARD}:{VALUE}",
        ]
    )

    inputs = input_paths()
    stops = read_session_table(inputs["stop_table"])
    qvals = read_table(inputs["qvals_table"])
    table_records = record_inputs(inputs)
    if args.max_per_animal is not None:
        stops = subset_max_per_animal(stops, args.max_per_animal)
    sessions = stops[list(SESSION_COLUMNS)].drop_duplicates()
    logger.info("Building the visits of %d sessions...", len(sessions))
    visits, session_counts = session_visits(
        stops,
        qvals,
        excluded_intervals_by_session(stops),
        experiences_of=partial(cached_experiences, cache_dir=cache_dir),
    )
    n_without_excluded = sum(c["n_excluded_intervals"] == 0 for c in session_counts)
    logger.info(
        "%d of %d sessions have no excluded time (no row in the excluded-time table)",
        n_without_excluded,
        len(session_counts),
    )
    visits = add_products(visits)
    terms, pairs, gate_counts = gate_tables(visits)
    epoch_ids = [epoch_id(tuple(row)) for row in sessions.itertuples(index=False)]
    extra = json_ready(
        {
            "rules": analysis_rules(visits_of=epoch_ids, cache_dir=cache_dir),
            "analyzed_visits": (
                "the well visits with an in-visit bin of visit_timebins (no events "
                "read) kept by select_analyzed_events, in the analyzed epochs of "
                "the canonical stop table"
            ),
            "session_cache": session_cache.session_cache_record(
                epoch_ids,
                cache_dir=cache_dir,
            ),
            "weighting": (
                "each visit once, with its whole-visit outcome; the model weights "
                "bins by at-risk seconds and reads rew on the bin clock"
            ),
            "parameterizations": {
                "model": "the outcome times the value less the animal's mean value "
                "over its visits (models.REW_X_VALUE at the unit animal)",
                "raw_product": "the outcome times the raw value",
            },
            "curve_bases": "the model's (visit_covariate_gate.model_curve_bases); "
            "the count curves from the session's start",
            "n_sessions": len(session_counts),
            "n_sessions_without_excluded_time": n_without_excluded,
            "n_visits": len(visits),
            "linear": list(LINEAR),
            "curves": list(CURVES),
            "missing_by_animal": missing_counts(visits)
            .reset_index()
            .to_dict(orient="records"),
            "missing_reason_and_outcome": missing_by_reason(visits),
            "missingness_depends_on_the_outcome": (
                "the visits with no qvals row are mostly each session's final "
                "analyzed visit, nearly all omissions"
            ),
            "n_visits_with_stops_of_two_trials": int(
                sum(c["n_visits_with_stops_of_two_trials"] for c in session_counts)
            ),
            "n_reward_disagrees_with_qvals": int(
                sum(c["n_reward_disagrees_with_qvals"] for c in session_counts)
            ),
            "gate_counts": gate_counts,
            "scale_reference": scale_reference(visits),
        }
    )
    outputs = output_paths(smoke=args.max_per_animal is not None)
    outputs["terms"].parent.mkdir(parents=True, exist_ok=True)
    for name, table in (("terms", terms), ("pairs", pairs)):
        write_parquet_atomically(table, outputs[name])
        write_fit_provenance(
            outputs[name],
            table_records,
            "covariate_collinearity",
            [sys.argv[0], *argv],
            extra=extra,
        )
    logger.info(
        "Saved the gate of %d visits (%d sessions) to %s",
        len(visits),
        len(session_counts),
        outputs["terms"].parent,
    )


if __name__ == "__main__":
    main()
