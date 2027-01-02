#!/usr/bin/env python
"""Read the stored fits of a content series run: the unit tables and the
readings over units, without a new fit.

Commands (each runs the pieces of one stage, as ``fit_content_series.py``):

- ``read``: per animal, kind, model and unit of the fit, from the stored fit,
  the unit tables of ``content.summaries``
  (``readings/<piece>/<table>.parquet``): ``units`` (each unit's fit, as the
  rate series' ``units`` table), ``values`` (``unit_estimands`` of every
  simple coefficient the model has, on every scale of ``SCALES``; a place
  level of an animal's fit is the mean of its day copies, with
  ``copies_left_out``; the reward effect at the times the unit's events
  start, ``rew_at_event_times:<place>``, and the fitted shares of the places,
  ``share_<place>``, read from the cohort rows),
  ``day_levels`` (each day's copy of the place levels, for a model with them),
  and each curve table the model has, each by place: ``clock_curves``,
  ``place_clock_curves`` (a coded place's level plus each clock's curve,
  ``content.summaries.place_clock_curves``),
  ``reward_effect_curves`` (``rew:<place>`` plus the reward-effect curve, from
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
  (``content.content_weighted_rates.content_weighted_rates``). The bins are the
  rate series' cohort rows of the session and kind, made again from the
  rate series' tables (``visit_tables.load_tables``), refused when a
  table is not the bytes the plan recorded (``content.family.bins_source``); every
  event of the
  cohort must match a start the bins count. And ``observed_recency_shares``,
  the share on each visited well arm of another patch, per arm, by the
  trials since its last visit (``plain_shares.observed_recency_shares``). And
  ``observed_shares_by_second``, the shares by the time since arrival in
  cells of ``plain_shares.WIDE_ARRIVAL_CELL_S`` (Figure 5c); the overlap
  of an event's content with the previous event of each kind in its visit,
  less chance, by the time between them (``successive_overlap``, with
  ``past_kind``; ``checks.successive_overlap``: the piece reads the
  animal's cohort of the other kind too, Figure 6e); and
  ``observed_count_shares``, the shares by the visits since and until a
  patch switch, over the visits each count applies to
  (``plain_shares.observed_count_shares``, Figure 5a, S5t); and
  ``well_replay_rates`` and ``well_replay_slopes``, how often a well of another
  patch is replayed per at-risk second by the visits since its last visit
  (``content.well_replay_rates``). Every table carries
  ``fit_by`` ``"animal"``.
- ``summarize``: the whole run (``summaries/``), as the rate series' summary
  (``series_readings.summaries``): every unit table of every piece in one
  table; each curve over the animals and (in a run with day fits) its
  spread over days; the values
  over the animals for each kind and their difference, per model; and, when
  the run has ``joint`` and ``joint:prev``, every reading of the one beside
  the other (``<table>__joint_vs_joint_prev``, :func:`model_comparisons`); and
  the ``rates`` stage's tables over the animals
  (``observed_shares__over_animals__animal``,
  ``plain_shares.summarize_observed_shares``;
  ``content_weighted_rates__over_animals__animal``,
  ``summarize_content_weighted_rates``;
  ``observed_recency_shares__over_animals__animal``,
  ``summarize_observed_recency_shares``;
  ``observed_count_shares__over_animals__animal``,
  ``summarize_observed_count_shares``;
  ``successive_overlap__over_animals__animal``,
  ``checks.summarize_successive_overlap``, by kind and past kind). It reads every planned ``read`` and
  ``rates`` piece and refuses when one is not ok, unless ``--allow-partial``.

The checks are ``assess_content_series.py``; the held-out comparison is not
built yet.

Usage::

    python scripts/replay_models/content/read_content_series.py read --run-dir <run>
    python scripts/replay_models/content/read_content_series.py rates --run-dir <run>
    python scripts/replay_models/content/read_content_series.py summarize --run-dir <run>
"""

from __future__ import annotations

from collections.abc import Sequence

from continuum_swr_replay.analysis.replay_models import families  # noqa: F401
from continuum_swr_replay.analysis.replay_models import (
    series_runner as rs,
)
from continuum_swr_replay.analysis.replay_models.content import (
    family as content,
)

STAGES = ("read", "rates", "summarize")


def main(argv: Sequence[str] | None = None) -> None:
    rs.stage_main(
        argv,
        content.FAMILY,
        STAGES,
        {"rates": content.rates_piece},
        description=__doc__.splitlines()[0],
    )


if __name__ == "__main__":
    main()
