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
  ``current_arm_clock_curves`` (the current role's level plus each clock's
  curve, ``content_series_statistics.current_arm_clock_curves``),
  ``reward_effect_curves`` (``rew:cur`` plus the reward-effect curve, from
  C4 on), ``drift_curves``,
  ``lag_curves``, ``familiarity_curves``, ``recency_curves``, ``value_curves``,
  ``count_effect_curves_<count>``. Every
  table has ``why_no_value``.
- ``rates``: per animal and kind, nothing fitted (``readings/<animal>__<kind>/``):
  ``observed_shares``, each event's observed share on each class of arm by
  the cell of the time since arrival, of the time until leaving and of the
  event's length (``plain_shares.observed_shares`` on the stored cohort rows,
  the three axes in one table), and ``content_weighted_rates``, the events' summed share on
  the current arm and on the remote arms, and on each class, per at-risk
  second of the rate design's bins, on both clocks
  (``rate.content_weighted_rates.content_weighted_rates``). The bins are the
  rate series' cohort rows of the session and kind, made again from the
  rate series' tables (``visit_tables.load_tables``), refused when a
  table is not the bytes the plan recorded (:func:`bins_source`); every
  event of the
  cohort must match a start the bins count. And ``observed_recency_shares``,
  each visited other well arm's share per arm by the trials since its last
  visit (``plain_shares.observed_recency_shares``). And
  ``observed_shares_by_second``, the shares by the time since arrival in
  cells of ``plain_shares.WIDE_ARRIVAL_CELL_S`` (Figure 5c); the previous
  well's arm against another well arm by the time since arrival
  (``previous_arm_ratio``) and the overlap of successive events of a kind
  by the time between them (``successive_overlap``). Every table carries
  ``fit_by`` ``"animal"``.
- ``summarize``: the whole run (``summaries/``), as the rate series' summary
  (``series_readings.summaries``): every unit table of every piece in one
  table; each curve over the animals and its spread over days; the values
  over the animals for each kind and their difference, per model; and, when
  the run has ``joint`` and ``joint:prev``, every reading of the one beside
  the other (``<table>__joint_vs_joint_prev``, :func:`model_comparisons`); and
  the ``rates`` stage's tables over the animals
  (``observed_shares__over_animals__animal``,
  ``plain_shares.summarize_observed_shares``;
  ``content_weighted_rates__over_animals__animal``,
  ``summarize_content_weighted_rates``;
  ``observed_recency_shares__over_animals__animal``,
  ``summarize_observed_recency_shares``). It reads every planned ``read`` and
  ``rates`` piece and refuses when one is not ok, unless ``--allow-partial``.

The checks are ``assess_content_series.py``; the held-out comparison is not
built yet.

Usage::

    python scripts/replay_models/content/read_content_series.py read --run-dir <run>
    python scripts/replay_models/content/read_content_series.py rates --run-dir <run>
    python scripts/replay_models/content/read_content_series.py summarize --run-dir <run>
"""

from __future__ import annotations

import sys
from collections.abc import Sequence
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from continuum_swr_replay.analysis.replay_models import (  # noqa: E402
    series_readings,
)
from continuum_swr_replay.analysis.replay_models import (  # noqa: E402
    series_runner as rs,
)
from continuum_swr_replay.analysis.replay_models.content import (  # noqa: E402
    content_series as cs,
)
from continuum_swr_replay.analysis.replay_models.content import (  # noqa: E402
    content_series_checks as checks,
)
from continuum_swr_replay.analysis.replay_models.content import (  # noqa: E402
    plain_shares as ps,
)
from continuum_swr_replay.analysis.replay_models.content.content_series_readings import (  # noqa: E402
    CURVE_TABLES,
    RATES_FIT_BY,
    _share_tables,
    model_comparisons,
)
from continuum_swr_replay.analysis.replay_models.rate import (  # noqa: E402
    content_weighted_rates as cwr,
)
from continuum_swr_replay.analysis.replay_models.rate import (  # noqa: E402
    visit_rate as vr,
)
from continuum_swr_replay.analysis.replay_models.rate import (  # noqa: E402
    visit_tables as vt,
)
from continuum_swr_replay.analysis.replay_models.rate.visit_rate import (  # noqa: E402
    CohortRows,
)
from continuum_swr_replay.runs import series_pieces as sp  # noqa: E402
from scripts.replay_models import _series_families  # noqa: E402, F401

FAMILY = "content"


STAGES = ("read", "rates", "summarize")


def event_shares(rows: pd.DataFrame) -> pd.DataFrame:
    """One session's events of one kind: ``event_id``, ``event_start_s`` and
    the share on each class of arm (``plain_shares.event_class_shares``), as
    ``content_weighted_rates`` reads them."""
    shares = ps.event_class_shares(rows)
    start = rows.groupby(cs.UNIT)[cs.EVENT_START].first()
    shares[cs.EVENT_START] = start.reindex(shares[cs.UNIT]).to_numpy()
    return shares


def rate_tables(
    cohort: dict[tuple, pd.DataFrame],
    bins: dict[tuple, CohortRows],
) -> dict[str, pd.DataFrame]:
    """The ``rates`` stage's tables of one animal and kind (module docstring).

    Parameters
    ----------
    cohort : dict of (animal, session_date, epoch) to pd.DataFrame
        The content rows of one kind (the cohort stage's ``cohort``).
    bins : dict of (animal, session_date, epoch) to CohortRows
        The rate design's bins of the same sessions and kind.

    Returns
    -------
    dict of str to pd.DataFrame
        ``observed_shares`` (both clocks and the length) and
        ``content_weighted_rates`` (both clocks),
        ``observed_recency_shares``, ``observed_shares_by_second`` (the
        time since arrival in cells of ``plain_shares.WIDE_ARRIVAL_CELL_S``),
        ``previous_arm_ratio`` (``plain_shares.previous_arm_ratio``) and
        ``successive_overlap`` (``content_series_checks.successive_overlap``),
        with ``fit_by`` ``"animal"``.
    """
    shares = {key: event_shares(rows) for key, rows in cohort.items()}
    observed = _share_tables(cohort, cs.RESPONSE)
    return {
        "observed_shares": observed["shares"],
        "content_weighted_rates": pd.concat(
            [
                cwr.content_weighted_rates(bins, shares, ps.ARM_CLASSES, axis=axis)
                for axis in cwr.AXES
            ],
            ignore_index=True,
        ).assign(fit_by=RATES_FIT_BY),
        "observed_recency_shares": observed["recency_shares"],
        "observed_shares_by_second": observed["shares_by_second"],
        "previous_arm_ratio": ps.previous_arm_ratio(cohort).assign(fit_by=RATES_FIT_BY),
        "successive_overlap": checks.successive_overlap(cohort).assign(
            fit_by=RATES_FIT_BY
        ),
    }


def session_bins(tables: vt.Tables, key: tuple, kind: str) -> CohortRows:
    """A session's bins of ``kind`` as the rate series' cohort step makes them
    (``visit_rate.cohort_rows`` on its tables of the session; the visits'
    value covariates are not read, as no bin's count or time depends on them)."""
    stops, events, experiences, excluded = tables.session(key)
    return vr.cohort_rows(
        stops, events, experiences, kind=kind, excluded_intervals=excluded
    )


def bins_source(plan: rs.Plan):
    """(session key, kind) -> the rate design's bins (:func:`session_bins`)
    on the rate series' tables under the data root (read once per process),
    once the content series' tables are the bytes the plan recorded
    (``series_runner.check_inputs``, the tables only).

    Raises
    ------
    ValueError
        If a table is not the bytes the plan recorded.
    """
    rs.check_inputs(plan, vt.load_content_tables(), sources=False)
    tables = vt.load_tables()
    return lambda key, kind: session_bins(tables, key, kind)


def rates_piece(plan: rs.Plan, piece: sp.Piece, run_dir: Path, args) -> list[Path]:
    path = sp.cohort_path(run_dir, piece.animal, piece.kind)
    sp.require_source(run_dir, sp.Piece("cohort", piece.animal), path)
    cohort = sp.read_cohort(run_dir, piece.animal, piece.kind)["cohort"]
    bins_of = bins_source(plan)
    kind = rs.KINDS[piece.kind]
    bins = {key: bins_of(key, kind) for key in cohort}
    folder = Path(run_dir) / "readings" / piece.name
    return rs.write_tables(plan, piece, folder, rate_tables(cohort, bins))


#: The ``rates`` stage's tables and the function that reads each over the
#: animals.
RATE_SUMMARIES = {
    "observed_shares": ps.summarize_observed_shares,
    "observed_shares_by_second": ps.summarize_observed_shares,
    "fitted_shares": ps.summarize_observed_shares,
    "fitted_shares_by_second": ps.summarize_observed_shares,
    "fitted_recency_shares": ps.summarize_observed_recency_shares,
    "previous_arm_ratio": ps.summarize_previous_arm_ratio,
    "successive_overlap": checks.summarize_successive_overlap,
    "content_weighted_rates": cwr.summarize_content_weighted_rates,
    "observed_recency_shares": ps.summarize_observed_recency_shares,
}


def rate_summaries(name: str, fit_by: str, part: pd.DataFrame, table) -> dict:
    """The ``rates`` stage's tables over the animals (``series_readings.summaries``'
    ``more``)."""
    if name not in RATE_SUMMARIES:
        return {}
    return {f"{name}__over_animals__{fit_by}": lambda: RATE_SUMMARIES[name](part)}


def summaries(tables: dict[str, pd.DataFrame], plan: rs.Plan) -> tuple[dict, dict]:
    """The readings over units (module docstring), and the errors by name
    (``series_readings.summaries`` with the content series' curve tables and
    the ``rates`` stage's summaries, then :func:`model_comparisons`)."""
    made, errors = series_readings.summaries(
        tables, CURVE_TABLES, rate_summaries, n_draws=plan.n_draws, seed=plan.seed
    )
    made.update(model_comparisons(made, errors))
    return made, errors


def main(argv: Sequence[str] | None = None) -> None:
    rs.stage_main(
        argv,
        FAMILY,
        STAGES,
        {"rates": rates_piece},
        description=__doc__.splitlines()[0],
    )


if __name__ == "__main__":
    main()
