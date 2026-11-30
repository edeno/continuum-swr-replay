#!/usr/bin/env python
"""The collinearity gate of the rate series' covariates, on the analyzed visits.

For every session of the canonical stop table, lays the in-visit bins
(``replay_models.visit_design.visit_timebins`` with no events: the behavior
only), keeps them by ``select_visit_context`` (the analyzed visits: those
with a bin), and gives each visit its covariates
(``replay_models.rate.visit_covariates.visit_covariates``, from
``qvals_table`` and the session's port experiences, read from the
behavioral-context cache only) and its outcome and ten earlier outcomes
(``visit_covariate_gate.visit_outcome_columns``). Then
``visit_covariate_gate.collinearity_gate`` reports, per animal and for all
animals, on the set: value, uncertainty, this visit's outcome, outcome x
value, the ten earlier outcomes, the recording day (linear), and the visit
index, the trials since the rule change and the visits since the patch entry
(curves).

No event is read and nothing is fitted: the tables are counts and
correlations of the design. Nothing is dropped by the gate; a visit with a
missing covariate is counted.

Outputs, under the replay-content root
(``$CSR_PROCESSED_DATA_DIR/replay_content``),
``models_convention/checks/``: ``visit_covariate_gate_terms.parquet`` (one
row per scope and covariate) and ``visit_covariate_gate_pairs.parquet`` (one
row per scope and pair), each with its ``.provenance.json`` sidecar: the
input tables' SHA-256, the commit and command line, the rules for the first
block and patch, the visits with a missing covariate by animal and reason,
and the standardization reference of each covariate over the analyzed visits
(the project's rule; the raw units stay in the tables). With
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
from pathlib import Path

import pandas as pd

from continuum_swr_replay.analysis.event_definition.analyzed_time import (
    excluded_intervals_by_session,
    read_swr_table,
)
from continuum_swr_replay.analysis.event_definition.cohort_selection import (
    select_visit_context,
)
from continuum_swr_replay.analysis.event_tables import prepare_data
from continuum_swr_replay.analysis.replay_models.rate.visit_covariate_gate import (
    DAY,
    OUTCOME,
    PAST_OUTCOME_COLUMNS,
    collinearity_gate,
    recording_day_index,
    visit_outcome_columns,
)
from continuum_swr_replay.analysis.replay_models.rate.visit_covariates import (
    FIRST_SEGMENT_RULES,
    SINCE_PATCH_SWITCH,
    SINCE_RULE_CHANGE,
    TRIAL,
    UNCERTAINTY,
    VALUE,
    VISIT_COVARIATES,
    check_in_visit_timing,
    missing_counts,
    standardize_visit_covariates,
    visit_covariates,
)
from continuum_swr_replay.analysis.replay_models.visit_design import visit_timebins
from continuum_swr_replay.decoding.identifiers import (
    format_epoch_identifier,
    nwb_file_name,
)
from continuum_swr_replay.paths import replay_content_dir, table_path
from continuum_swr_replay.runs.device import default_jax_platforms
from continuum_swr_replay.runs.fit_provenance import (
    record_inputs,
    write_fit_provenance,
)
from continuum_swr_replay.runs.io import json_ready
from continuum_swr_replay.tables.io import read_table, write_atomically
from continuum_swr_replay.tables.session_keys import (
    SESSION_COLUMNS,
    subset_max_per_animal,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
logger = logging.getLogger(__name__)

#: The product of this visit's outcome and the value.
OUTCOME_X_VALUE = f"{OUTCOME}:{VALUE}"
#: The covariates entered as one column.
LINEAR: tuple[str, ...] = (
    VALUE,
    UNCERTAINTY,
    OUTCOME,
    OUTCOME_X_VALUE,
    *PAST_OUTCOME_COLUMNS,
    DAY,
)
#: The covariates of the curve terms.
CURVES: tuple[str, ...] = (TRIAL, SINCE_RULE_CHANGE, SINCE_PATCH_SWITCH)

_EVENT_COLUMNS = (
    "event_start_s",
    "event_end_s",
    "visit_context",
    "well_visit_id",
    "time_since_visit_start_s",
    "time_until_visit_end_s",
)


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


def _no_events() -> pd.DataFrame:
    """An event frame with no rows: the bins of the behavior only."""
    frame = pd.DataFrame({column: pd.Series(dtype=float) for column in _EVENT_COLUMNS})
    for column in (*SESSION_COLUMNS, "visit_context"):
        frame[column] = pd.Series(dtype=object)
    return frame


def session_visits(
    stops: pd.DataFrame,
    qvals: pd.DataFrame,
    *,
    first_block: str,
    first_patch: str,
) -> tuple[pd.DataFrame, list[dict]]:
    """The analyzed visits of every session with their covariates.

    Returns
    -------
    visits : pd.DataFrame
        One row per analyzed visit: ``visit_covariates``' columns and
        ``visit_outcome_columns``'.
    counts : list of dict
        Per session: ``visit_covariates``' ``attrs["counts"]``.
    """
    keys = list(SESSION_COLUMNS)
    excluded = excluded_intervals_by_session(stops)
    excluded_by_session = dict(tuple(excluded.groupby(keys, sort=False, observed=True)))
    events = _no_events()
    parts, counts = [], []
    for key, session_stops in stops.groupby(keys, sort=True, observed=True):
        experiences = prepare_data.cached_port_experiences(
            format_epoch_identifier(nwb_file_name(key[0], key[1]), key[2], "HPC")
        )
        bins = visit_timebins(
            session_stops,
            events,
            experiences,
            kind=None,
            excluded_intervals=excluded_by_session.get(key, excluded.iloc[:0]),
        )
        visits = visit_covariates(
            select_visit_context(bins),
            experiences,
            qvals,
            first_block=first_block,
            first_patch=first_patch,
        )
        counts.append({**dict(zip(keys, key, strict=True)), **visits.attrs["counts"]})
        parts.append(
            pd.concat([visits, visit_outcome_columns(visits, experiences)], axis=1)
        )
    return pd.concat(parts, ignore_index=True), counts


def main(argv: Sequence[str] | None = None) -> None:
    default_jax_platforms("cpu")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--max-per-animal",
        type=int,
        default=None,
        help="Smoke mode: keep only the first N sessions per animal.",
    )
    parser.add_argument(
        "--first-block",
        choices=FIRST_SEGMENT_RULES,
        default=FIRST_SEGMENT_RULES[0],
        help="How the trials of a session's first contingency block are counted.",
    )
    parser.add_argument(
        "--first-patch",
        choices=FIRST_SEGMENT_RULES,
        default=FIRST_SEGMENT_RULES[0],
        help="How the visits of a session's first patch are counted.",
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
    if args.behavior_cache_dir is not None:
        prepare_data.SESSION_CACHE_DIR = args.behavior_cache_dir.resolve()

    # Every covariate is known on every bin inside the visit.
    check_in_visit_timing([*VISIT_COVARIATES, f"reward_this_visit:{VALUE}"])

    inputs = input_paths()
    stops = read_swr_table(inputs["stop_table"])
    qvals = read_table(inputs["qvals_table"])
    table_records = record_inputs(inputs)
    if args.max_per_animal is not None:
        stops = subset_max_per_animal(stops, args.max_per_animal)
    for column in SESSION_COLUMNS:
        stops[column] = stops[column].astype(str)
    logger.info(
        "Building the visits of %d sessions...",
        len(stops[list(SESSION_COLUMNS)].drop_duplicates()),
    )
    visits, session_counts = session_visits(
        stops, qvals, first_block=args.first_block, first_patch=args.first_patch
    )
    visits[OUTCOME_X_VALUE] = visits[OUTCOME] * visits[VALUE]
    visits[DAY] = recording_day_index(visits)
    result = collinearity_gate(visits, linear=list(LINEAR), curves=list(CURVES))
    _, reference = standardize_visit_covariates(visits)

    reasons = (
        visits.groupby("animal")["qvals_missing_reason"]
        .value_counts()
        .rename("n_visits")
        .reset_index()
    )
    extra = json_ready(
        {
            "analyzed_subset": (
                "the well visits with an in-visit bin of visit_timebins (no events "
                "read) kept by select_visit_context, in the analyzed epochs of "
                "the canonical stop table"
            ),
            "n_sessions": len(session_counts),
            "n_visits": len(visits),
            "first_block": args.first_block,
            "first_patch": args.first_patch,
            "linear": list(LINEAR),
            "curves": list(CURVES),
            "missing_by_animal": missing_counts(visits)
            .reset_index()
            .to_dict(orient="records"),
            "qvals_missing_by_animal_and_reason": reasons.to_dict(orient="records"),
            "n_visits_with_stops_of_two_trials": int(
                sum(c["n_visits_with_stops_of_two_trials"] for c in session_counts)
            ),
            "gate_counts": result.counts,
            "standardization_reference": reference,
        }
    )
    outputs = output_paths(smoke=args.max_per_animal is not None)
    outputs["terms"].parent.mkdir(parents=True, exist_ok=True)
    for name, table in (("terms", result.terms), ("pairs", result.pairs)):
        write_atomically(
            outputs[name], lambda path, t=table: t.to_parquet(path, index=False)
        )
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
