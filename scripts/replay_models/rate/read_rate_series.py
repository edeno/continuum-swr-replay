#!/usr/bin/env python
"""Read the stored fits of a rate series run: the unit tables and the
readings over units, without a new fit.

Commands (each runs the pieces of one stage, as ``fit_rate_series.py``):

- ``read``: per animal, kind, model and unit of the fit, from the stored fit
  (``rate.io.load_fit``) and the animal's stored cohort rows of the kind
  (where the events are), the unit tables of ``summaries``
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
  ``count_effect_curves_<count>``, ``count_shape_curves_<count>``,
  ``value_curves`` (``joint:value-smooth``), ``recency_curves``.
  Every table has ``why_no_value``; the kind
  model's tables are made the same way.
- ``rates``: per animal and rate kind, from the stored cohort rows: the plain
  rates (``plain_rates.plain_rates``) and the drop of the log rate before
  leaving that the event rule gives (``event_rule_drop.expected_drop`` on the
  leaving curve's cells, at each unit of the plan, plain and centered), both
  design counts of the rows with the run's response; and each animal's
  observed rates by reward state on both visit clocks
  (``plain_rates.observed_rates``: equal cells on a linear axis,
  ``fit_by`` ``"animal"``) and by the visits until and since a patch switch
  (``plain_rates.observed_count_rates``); and each visit and each counted start for the
  event rasters (``event_rasters.visit_events``: ``raster_visits``,
  ``raster_events``).
- ``summarize``: the whole run (``summaries/``): every unit table of every
  piece in one table (``<table>.parquet``); each curve over the animals
  (``<table>__over_animals__<unit>.parquet``, ``curve_over_animals``) and,
  in a run with day fits, its spread over days
  (``<table>__spread_over_days.parquet``); the values
  over the animals for each kind and their difference
  (``values__over_animals__<unit>.parquet``, ``summarize_estimands``, per
  model; the rate kinds only, as it needs both) and their spread over days;
  the plain rates over the animals (``plain_rates__over_animals__<unit>``)
  and the observed rates (``observed_rates__over_animals__animal``,
  ``summarize_observed_rates``); every visit of every animal pooled into
  the density images of the event rasters, on both clocks
  (``raster_density__<clock>``, ``event_rasters.pool_density``).
  The curves of every kind, the kind model's among them, are read over the
  animals and over days; the kind model's simple coefficients have no value
  over the animals (``summarize_estimands`` is of the two rate kinds). It
  reads every planned ``read`` and ``rates`` piece and refuses when one is
  not ok, unless ``--allow-partial``; every summary table carries
  ``partial``, ``animals_planned`` and ``animals_read``. A table that cannot
  be summarized is listed with its error in ``summaries/errors.json``, and
  the piece fails.

A piece reads only a source piece that is ok, finished before it started and
unchanged (``series_pieces.require_source``). Every output has a
``.provenance.json`` sidecar with the run's response; every table carries
``response`` and ``run_id``.

Usage::

    python scripts/replay_models/rate/read_rate_series.py read --run-dir <run folder>
    python scripts/replay_models/rate/read_rate_series.py rates --run-dir <run folder>
    python scripts/replay_models/rate/read_rate_series.py summarize --run-dir <run folder>
"""

from __future__ import annotations

from collections.abc import Sequence

from continuum_swr_replay.analysis.replay_models import families  # noqa: F401
from continuum_swr_replay.analysis.replay_models import (
    series_runner as rs,
)
from continuum_swr_replay.analysis.replay_models.rate import (
    family as rate,
)

STAGES = ("read", "rates", "summarize")


def main(argv: Sequence[str] | None = None) -> None:
    rs.stage_main(
        argv,
        "rate",
        STAGES,
        {"rates": rate.rates_piece},
        description=__doc__.splitlines()[0],
    )


if __name__ == "__main__":
    main()
