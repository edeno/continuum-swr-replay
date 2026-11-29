"""The behavior summary's stop-table values: how long the analyzed immobility
lasts after a rewarded and after an omitted outcome, and the share of stops
still immobile 2 s and 4 s after they began. The statistics are computed in
``analysis.replay_models.rate.stop_statistics``."""

from __future__ import annotations

import pandas as pd

from continuum_swr_replay.analysis.event_definition.cohort_selection import (
    select_stop_cohort,
)
from continuum_swr_replay.analysis.replay_models.rate import (
    stop_statistics,
)
from continuum_swr_replay.reported.behavior.common import TAGS
from continuum_swr_replay.reported.values import (
    Value,
    value_factory,
)


def stop_table_values(stops: pd.DataFrame, source: str) -> list[Value]:
    """Dwell by outcome on the well-anchored cohort (the analyzed immobility: the
    stop's span less the excluded time inside it), and survival past 2 s and 4 s
    (from the stop's start, excluded time not taken out)."""
    make = value_factory(stop_table_values, source, TAGS["dwell"])
    anchored, _ = select_stop_cohort(stops, cohort="at_well")
    dwell = stop_statistics.dwell_statistics(anchored)
    analyzed = "analyzed immobility (the stop's span less the excluded time inside it)"
    values = [
        make(
            "stop_duration_mean_rewarded",
            dwell["mean_rewarded_s"],
            "quantity",
            "sig2",
            f"well-anchored stops with a rewarded outcome: mean {analyzed}",
            "s",
        ),
        make(
            "stop_duration_mean_unrewarded",
            dwell["mean_omitted_s"],
            "quantity",
            "sig2",
            f"well-anchored stops with an omitted outcome: mean {analyzed}",
            "s",
        ),
        make(
            "stop_duration_mean_ratio",
            dwell["mean_ratio"],
            "quantity",
            "sig2",
            "ratio of those means",
            "ratio",
        ),
        make(
            "stop_duration_median_rewarded",
            dwell["median_rewarded_s"],
            "quantity",
            "sig2",
            f"well-anchored stops with a rewarded outcome: median {analyzed}",
            "s",
        ),
        make(
            "stop_duration_median_unrewarded",
            dwell["median_omitted_s"],
            "quantity",
            "sig2",
            f"well-anchored stops with an omitted outcome: median {analyzed}",
            "s",
        ),
        make(
            "stop_duration_median_ratio",
            dwell["median_ratio"],
            "quantity",
            "sig2",
            "ratio of those medians",
            "ratio",
        ),
    ]
    values += [
        make(
            f"stop_survival_{word}_s",
            stop_statistics.still_immobile_fraction(anchored, at_s),
            "fraction",
            "pct",
            f"share of well-anchored stops still immobile {at_s} s after they began "
            f"(stop_end - stop_start at least {at_s} s; excluded time inside the "
            "stop is not taken out)",
        )
        for word, at_s in (("two", 2), ("four", 4))
    ]
    return values
