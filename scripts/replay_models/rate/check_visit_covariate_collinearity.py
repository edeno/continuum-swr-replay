#!/usr/bin/env python
"""The collinearity gate of the rate series' covariates, on the analyzed visits.

For every session of the canonical stop table, lays the in-visit bins
(``replay_models.visit_design.visit_timebins`` with no events: the behavior
only), keeps them by ``select_visit_context`` (the analyzed visits: those
with a bin), and gives each visit its covariates
(``replay_models.rate.visit_covariates.visit_covariates``, from
``qvals_table`` and the session's port experiences, read from the
behavioral-context cache only) and its outcome, ten earlier outcomes and
visit index (``visit_rate.outcome_columns`` at the visit's first bin, the
model's own columns). Then ``visit_covariate_gate.collinearity_gate``
reports, per animal and for all animals, on the set: value, uncertainty,
this visit's outcome, outcome x value, the ten earlier outcomes, the
recording day (linear), and the visit index, the trials since the rule
change and the visits since the patch entry (curves, on the model's bases).

Two parameterizations, each its own rows (``parameterization``): ``model``,
the product of the outcome and the value centered on the animal's mean over
its visits (the form the model fits, ``visit_rate.REW_X_VALUE``, at the unit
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
(``cohort_selection.ANALYZED_SUBSET``), the session-cache digest
(``prepare_data.session_cache_record``), the visits with a missing covariate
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
from collections.abc import Callable, Sequence
from pathlib import Path

import pandas as pd

from continuum_swr_replay.analysis.event_definition.analyzed_time import (
    excluded_intervals_by_session,
    read_swr_table,
)
from continuum_swr_replay.analysis.event_definition.cohort_selection import (
    ANALYZED_SUBSET,
    select_visit_context,
)
from continuum_swr_replay.analysis.event_tables import prepare_data
from continuum_swr_replay.analysis.replay_models.rate import visit_rate as vr
from continuum_swr_replay.analysis.replay_models.rate.visit_covariate_gate import (
    DAY,
    collinearity_gate,
    model_curve_bases,
    recording_day_index,
)
from continuum_swr_replay.analysis.replay_models.rate.visit_covariates import (
    SINCE_PATCH_SWITCH,
    SINCE_RULE_CHANGE,
    UNCERTAINTY,
    VALUE,
    VISIT_COVARIATES,
    check_in_visit_timing,
    missing_counts,
    scale_reference,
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

#: This visit's outcome (1 rewarded, 0 not), the model's column.
OUTCOME = vr.VISIT_REWARDED
#: The outcome times the raw value.
OUTCOME_X_VALUE = f"{OUTCOME}:{VALUE}"
#: The outcome times the value centered on the animal's mean over its visits.
OUTCOME_X_VALUE_CENTERED = vr.REW_X_VALUE
#: The two parameterizations of the product, by name.
PRODUCTS: dict[str, str] = {
    "model": OUTCOME_X_VALUE_CENTERED,
    "raw_product": OUTCOME_X_VALUE,
}
#: The covariates entered as one column, the product left out.
LINEAR: tuple[str, ...] = (
    VALUE,
    UNCERTAINTY,
    OUTCOME,
    *vr.PAST_OUTCOME_COLUMNS,
    DAY,
)
#: The covariates of the curve terms.
CURVES: tuple[str, ...] = (vr.TRIAL, SINCE_RULE_CHANGE, SINCE_PATCH_SWITCH)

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


def epoch_id(key: Sequence[str]) -> str:
    """A session's HPC epoch identifier, the key of its session-cache entry."""
    return format_epoch_identifier(nwb_file_name(key[0], key[1]), key[2], "HPC")


def cached_experiences(key: Sequence[str]) -> pd.DataFrame:
    """One session's port experiences, from the session cache only."""
    return prepare_data.cached_port_experiences(epoch_id(key))


def _no_events() -> pd.DataFrame:
    """An event frame with no rows: the bins of the behavior only."""
    frame = pd.DataFrame({column: pd.Series(dtype=float) for column in _EVENT_COLUMNS})
    for column in (*SESSION_COLUMNS, "visit_context"):
        frame[column] = pd.Series(dtype=object)
    return frame


def session_visits(
    stops: pd.DataFrame,
    qvals: pd.DataFrame,
    excluded: pd.DataFrame,
    experiences_of: Callable[[tuple], pd.DataFrame] = cached_experiences,
) -> tuple[pd.DataFrame, list[dict]]:
    """The analyzed visits of every session with their covariates.

    Parameters
    ----------
    stops : pd.DataFrame
        The stop table (string session columns).
    qvals : pd.DataFrame
        ``qvals_table``.
    excluded : pd.DataFrame
        The excluded time of the sessions (``excluded_intervals_by_session``).
        A session without artifacts has no row, so it has no excluded time;
        a row whose session is not one of `stops` is refused.
    experiences_of : callable
        Session key -> its port experiences (default: the session cache).

    Returns
    -------
    visits : pd.DataFrame
        One row per analyzed visit: ``visit_covariates``' columns and
        ``visit_rate.outcome_columns``' at the visit's first bin.
    counts : list of dict
        Per session: ``visit_covariates``' ``attrs["counts"]`` and
        ``n_excluded_intervals``, the session's rows of `excluded` (0 for a
        session with no excluded time).

    Raises
    ------
    ValueError
        If a session of `excluded` is not a session of `stops` (another key or
        another dtype), so that its excluded time would be lost.
    """
    keys = list(SESSION_COLUMNS)
    excluded_by_session = dict(tuple(excluded.groupby(keys, sort=False, observed=True)))
    stop_sessions = set(
        stops[keys].drop_duplicates().itertuples(index=False, name=None)
    )
    unmatched = sorted(map(str, set(excluded_by_session) - stop_sessions))
    if unmatched:
        raise ValueError(
            f"{len(unmatched)} sessions of the excluded-time table are no session "
            f"of the stop table (a key or dtype mismatch): {unmatched[:5]}"
        )
    events = _no_events()
    parts, counts = [], []
    for key, session_stops in stops.groupby(keys, sort=True, observed=True):
        experiences = experiences_of(key)
        bins = select_visit_context(
            visit_timebins(
                session_stops,
                events,
                experiences,
                kind=None,
                excluded_intervals=excluded_by_session.get(key, excluded.iloc[:0]),
            )
        )
        n_excluded = len(excluded_by_session.get(key, excluded.iloc[:0]))
        visits = visit_covariates(bins, experiences, qvals)
        first_bins = (
            bins.sort_values("bin_start_s", kind="stable")
            .drop_duplicates("well_visit_id")
            .sort_values("well_visit_id")
            .reset_index(drop=True)
        )
        outcomes = vr.outcome_columns(first_bins, experiences)
        if not (
            first_bins["well_visit_id"].to_numpy() == visits["well_visit_id"].to_numpy()
        ).all():
            raise ValueError("the visits and their first bins are not one to one")
        columns = [OUTCOME, *vr.PAST_OUTCOME_COLUMNS, vr.TRIAL]
        counts.append(
            {
                **dict(zip(keys, key, strict=True)),
                **visits.attrs["counts"],
                "n_excluded_intervals": n_excluded,
            }
        )
        parts.append(pd.concat([visits, outcomes[columns]], axis=1))
    return pd.concat(parts, ignore_index=True), counts


def add_products(visits: pd.DataFrame) -> pd.DataFrame:
    """The two products of the outcome and the value, and the recording day:
    the model's centers the value on the animal's mean over its visits."""
    out = visits.copy()
    center = out.groupby("animal")[VALUE].transform("mean")
    out[OUTCOME_X_VALUE] = out[OUTCOME] * out[VALUE]
    out[OUTCOME_X_VALUE_CENTERED] = out[OUTCOME] * (out[VALUE] - center)
    out[DAY] = recording_day_index(out)
    return out


def missing_by_reason(visits: pd.DataFrame) -> list[dict]:
    """Per animal and reason: the visits with no qvals row and their rewarded
    share, beside every visit's rewarded share."""
    rows = []
    for animal, part in [*visits.groupby("animal"), ("all", visits)]:
        rows.append(
            {
                "animal": animal,
                "reason": "every analyzed visit",
                "n_visits": len(part),
                "rewarded_share": float(part[OUTCOME].mean()),
            }
        )
        for reason, group in part.groupby("qvals_missing_reason"):
            rows.append(
                {
                    "animal": animal,
                    "reason": reason,
                    "n_visits": len(group),
                    "rewarded_share": float(group[OUTCOME].mean()),
                }
            )
    return rows


def gate_tables(visits: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """The gate in each parameterization (:data:`PRODUCTS`), as one table of
    terms and one of pairs with a ``parameterization`` column."""
    terms, pairs, counts = [], [], {}
    for name, product in PRODUCTS.items():
        result = collinearity_gate(
            visits,
            linear=[*LINEAR[:3], product, *LINEAR[3:]],
            curves={c: model_curve_bases()[c] for c in CURVES},
        )
        terms.append(result.terms.assign(parameterization=name))
        pairs.append(result.pairs.assign(parameterization=name))
        counts[name] = result.counts
    return (
        pd.concat(terms, ignore_index=True),
        pd.concat(pairs, ignore_index=True),
        counts,
    )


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
    check_in_visit_timing(
        [*VISIT_COVARIATES, vr.TRIAL, *vr.PAST_OUTCOME_COLUMNS, f"{vr.REWARD}:{VALUE}"]
    )

    inputs = input_paths()
    stops = read_swr_table(inputs["stop_table"])
    qvals = read_table(inputs["qvals_table"])
    table_records = record_inputs(inputs)
    if args.max_per_animal is not None:
        stops = subset_max_per_animal(stops, args.max_per_animal)
    for column in SESSION_COLUMNS:
        stops[column] = stops[column].astype(str)
    sessions = stops[list(SESSION_COLUMNS)].drop_duplicates()
    logger.info("Building the visits of %d sessions...", len(sessions))
    visits, session_counts = session_visits(
        stops, qvals, excluded_intervals_by_session(stops)
    )
    n_without_excluded = sum(c["n_excluded_intervals"] == 0 for c in session_counts)
    logger.info(
        "%d of %d sessions have no excluded time (no row in the excluded-time table)",
        n_without_excluded,
        len(session_counts),
    )
    visits = add_products(visits)
    terms, pairs, gate_counts = gate_tables(visits)
    extra = json_ready(
        {
            "subset": ANALYZED_SUBSET,
            "analyzed_visits": (
                "the well visits with an in-visit bin of visit_timebins (no events "
                "read) kept by select_visit_context, in the analyzed epochs of "
                "the canonical stop table"
            ),
            "session_cache": prepare_data.session_cache_record(
                [epoch_id(tuple(row)) for row in sessions.itertuples(index=False)]
            ),
            "weighting": (
                "each visit once, with its whole-visit outcome; the model weights "
                "bins by at-risk seconds and reads rew on the bin clock"
            ),
            "parameterizations": {
                "model": "the outcome times the value less the animal's mean value "
                "over its visits (visit_rate.REW_X_VALUE at the unit animal)",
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
