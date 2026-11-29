"""How long the animal stays immobile at a stop, by the outcome of its trial.

Each function takes the canonical stop table (one row per stop) and returns
named numbers. Times are in seconds. A stop is well-anchored when its
``occupancy_state`` is ``at_well`` or ``mixed``
(:func:`~continuum_swr_replay.analysis.event_definition.cohort_selection.select_stop_cohort`).
"""

from __future__ import annotations

import pandas as pd


def dwell_statistics(stops: pd.DataFrame) -> dict[str, float]:
    """How long the analyzed immobility lasts after a rewarded and an omitted outcome.

    The duration is the stop's analyzed immobility, ``immobility_duration_s``:
    its span, ``stop_end - stop_start``, less the excluded time inside it. It
    is shorter than the span for a stop that holds excluded time, and zero for
    a stop of one sample or wholly inside excluded time.

    Parameters
    ----------
    stops : pd.DataFrame
        Stops with ``is_rewarded_outcome`` (1 rewarded, 0 omitted; a stop
        without a known outcome is left out) and ``immobility_duration_s``.

    Returns
    -------
    statistics : dict
        ``mean_rewarded_s`` and ``mean_omitted_s``, the mean analyzed
        immobility, in seconds, over all the stops with each outcome (those of
        zero duration included), and ``mean_ratio``, rewarded over omitted;
        ``median_rewarded_s``, ``median_omitted_s`` and ``median_ratio``, the
        same of the medians.
    """
    duration = stops.groupby("is_rewarded_outcome")["immobility_duration_s"]
    means, medians = duration.mean(), duration.median()
    return {
        "mean_rewarded_s": means[1.0],
        "mean_omitted_s": means[0.0],
        "mean_ratio": means[1.0] / means[0.0],
        "median_rewarded_s": medians[1.0],
        "median_omitted_s": medians[0.0],
        "median_ratio": medians[1.0] / medians[0.0],
    }


def still_immobile_fraction(stops: pd.DataFrame, at_s: float) -> float:
    """The share of stops still immobile a given time after they began.

    The time is measured from the start of the stop, so excluded time inside a
    stop is not taken out of it.

    Parameters
    ----------
    stops : pd.DataFrame
        Stops with ``stop_start`` and ``stop_end``, in seconds.
    at_s : float
        The time since the stop began, in seconds.

    Returns
    -------
    fraction : float
        The share, of all the stops, of those whose span, ``stop_end -
        stop_start``, is at least ``at_s`` seconds.
    """
    return float((stops["stop_end"] - stops["stop_start"] >= at_s).mean())
