"""The events summary's builder tests' shared helpers: the values by key and the
hand-made inputs more than one builder's tests read.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from continuum_swr_replay.data_loaders.epoch_register import analyzed_animals
from continuum_swr_replay.reported.events import (
    class_structure,
    signals,
)
from continuum_swr_replay.reported.events.properties import (
    _PROPERTIES,
)
from continuum_swr_replay.reported.values import Value
from tests.support._restriction_tables import time_sums

NAN = np.nan


def _by_key(values: list[Value]) -> dict[str, Value]:
    by_key = {value.key: value for value in values}
    assert len(by_key) == len(values)
    return by_key


def _numbers(values: list[Value]) -> dict[str, float]:
    return {key: value.value for key, value in _by_key(values).items()}


def _events() -> pd.DataFrame:
    """Thirteen events of three animals in four epochs, as
    (animal, epoch, overlap_class, start offset, end offset): 7 non-SWR, 2
    SWR-contained and 4 SWR-partial. Animal a is 3/4 non-SWR, b 2/5, c 2/4."""
    rows = [
        ("a", "e1", "non_swr", NAN, NAN),
        ("a", "e1", "non_swr", NAN, NAN),
        ("a", "e2", "non_swr", NAN, NAN),
        ("a", "e2", "swr_contained", 0.01, -0.01),
        ("b", "e1", "non_swr", NAN, NAN),
        ("b", "e1", "non_swr", NAN, NAN),
        ("b", "e1", "swr_partial", 0.005, -0.005),
        ("b", "e1", "swr_partial", 0.03, -0.03),
        ("b", "e1", "swr_partial", 0.05, -0.04),
        ("c", "e1", "non_swr", NAN, NAN),
        ("c", "e1", "non_swr", NAN, NAN),
        ("c", "e1", "swr_contained", 0.06, -0.05),
        ("c", "e1", "swr_partial", 0.30, 0.90),
    ]
    frame = pd.DataFrame(
        rows, columns=["animal", "epoch", "overlap_class", "start", "end"]
    )
    return pd.DataFrame(
        {
            "animal": frame["animal"],
            "session_date": "d1",
            "epoch": frame["epoch"],
            "overlap_class": frame["overlap_class"],
            "whole_event_speed_eligible": True,
            "is_swr": frame["overlap_class"] != "non_swr",
            # an overlapping event's SWR spans [10, 11]; the others have none
            # the last event, whose end is 900 ms after its SWR's, spans two SWRs
            "n_swrs_overlapping": frame["start"].notna().astype(int)
            + (frame["end"] > 0.5).astype(int),
            "matched_swr_start": np.where(frame["start"].notna(), 10.0, NAN),
            "matched_swr_end": np.where(frame["end"].notna(), 11.0, NAN),
            "event_start_s": 10.0 + frame["start"].fillna(0.0),
            "event_end_s": 11.0 + frame["end"].fillna(0.0),
        }
    )


def _signal_tables() -> tuple[pd.DataFrame, pd.DataFrame]:
    """One animal, one epoch, two non-SWR and two SWR events. Signal number k
    (theta 0, ripple 1, MUA 2, slow gamma 3, fast gamma 4) has non-SWR values
    10k + 1 and 10k + 2, SWR values 10k + 3 and 10k + 7, a running level of
    10k + 4 and a quiet-rest level of 10k + 1.8. In windows as long as each
    class's events the levels are higher, the more so for the longer SWR
    events: rest 10k + 1.2 (non-SWR) and 10k + 5.5 (SWR), running 10k + 4.5 and
    10k + 4.8."""
    events = pd.DataFrame(
        {
            "animal": "a",
            "session_date": "d1",
            "epoch": "e1",
            "is_swr": [False, False, True, True],
        }
    )
    reference = pd.DataFrame({"animal": ["a"], "session_date": "d1", "epoch": "e1"})
    for k, (signal, column) in enumerate(signals._SIGNAL_EVENT_COLUMNS.items()):
        events[column] = 10.0 * k + np.array([1.0, 2.0, 3.0, 7.0])
        reference[f"{signal}_running_median"] = 10.0 * k + 4.0
        reference[f"{signal}_rest_median"] = 10.0 * k + 1.8
        reference[f"{signal}_rest_matched_non_swr"] = 10.0 * k + 1.2
        reference[f"{signal}_rest_matched_swr"] = 10.0 * k + 5.5
        reference[f"{signal}_running_matched_non_swr"] = 10.0 * k + 4.5
        reference[f"{signal}_running_matched_swr"] = 10.0 * k + 4.8
    return events, reference


def _state_calibration() -> tuple[pd.DataFrame, pd.DataFrame]:
    """The in-visit calibration's bins and trends: each state's estimate k + bin
    index (k = 0, 1, 2 for Local, Continuous, Fragmented), intervals 0.5 either
    side, 100 windows a bin over 242 epochs; slopes 1, 2, 3 with intervals 0.4
    either side."""
    from continuum_swr_replay.analysis.event_evidence.state_evidence import (
        IN_VISIT_CALIBRATION_METRICS,
        PROBABILITY_BIN_LABELS,
    )

    bins, trends = [], []
    for k, (state, (metric,)) in enumerate(IN_VISIT_CALIBRATION_METRICS.items()):
        for j, label in enumerate(PROBABILITY_BIN_LABELS):
            bins.append(
                {
                    "regime": "immobile", "state": state, "metric": metric,
                    "pbin": label, "n": 100, "n_epochs": 242,
                    "animal_estimate": k + j, "animal_ci_lo": k + j - 0.5,
                    "animal_ci_hi": k + j + 0.5,
                }
            )  # fmt: skip
        trends.append(
            {
                "regime": "immobile", "state": state, "metric": metric,
                "slope_animal_estimate": k + 1.0,
                "slope_animal_ci_lo": k + 0.6, "slope_animal_ci_hi": k + 1.4,
            }
        )  # fmt: skip
    return pd.DataFrame(bins), pd.DataFrame(trends)


def step_fits() -> pd.DataFrame:
    """Step fits of every analyzed animal at the main settings: 1 animal with a
    step in duration, 3 in spatial extent and in replay speed, 2 in spike
    evidence, none in the other properties; spike evidence's shares are
    0.5, -0.1, 0.3, 0.2, 0.9 (median 0.3, 4 positive)."""
    animals = list(analyzed_animals())
    with_step = {"duration": 1, "extent": 3, "speed": 3, "evidence": 2}
    evidence_shares = [0.5, -0.1, 0.3, 0.2, 0.9]
    rows = []
    for prop in [*class_structure.OTHER_STEP_PROPERTIES, "evidence"]:
        for i, animal in enumerate(animals):
            share = evidence_shares[i] if prop == "evidence" else -1.0
            rows.append((prop, animal, i < with_step.get(prop, 0), share))
    return pd.DataFrame(
        rows, columns=["property", "animal", "has_step", "step_share_overall"]
    ).assign(
        n_knots=class_structure.STEP_KNOTS,
        power="criterion",
        window_z=class_structure.STEP_WINDOW_Z,
        covariate="none",
    )


def _property_events() -> pd.DataFrame:
    """One animal, two non-SWR events and one SWR event. Property number i has
    non-SWR values i + 1 and i + 3 and the SWR value i + 10."""
    events = pd.DataFrame(
        {
            "animal": "a",
            "session_date": "d1",
            "epoch": "e1",
            "is_swr": [False, False, True],
        }
    )
    for i, (_, column, *_) in enumerate(_PROPERTIES):
        events[column] = i + np.array([1.0, 3.0, 10.0])
    return events


def _restriction_windows() -> pd.DataFrame:
    """Animals a, b, c (k = 1, 2, 3), one epoch each, one window of 2 spikes per
    kind and group, with ``none`` 0 and per spike: no-SWR events ``full - swr``
    2k; SWR events ``swr - none`` 3k, ``full - none`` 2.5k, ``full - swr``
    -0.5k; no-SWR controls ``full - swr`` -0.1k, SWR controls 0.1k. The
    two-sided scores are twice the filter scores. Animal a has one more no-SWR
    control, without spikes.

    Outside SWRs, over half a second and 2 spikes (inside a well visit too):
    ``full - swr`` per second 4k in no-SWR events and k in SWR events (0 in
    controls), so per spike k and k / 4; the two-sided scores twice those. Each
    window is its own event's (a control's event id is its event's); the
    summary selects the windows of the events that start inside a well visit
    before the builders see them (``tests/reported/test_events_summary_planted.py``)."""
    sums = {
        ("event", "no SWR"): (0.0, 4.0),
        ("event", "SWR"): (6.0, 5.0),
        ("control", "no SWR"): (0.0, -0.2),
        ("control", "SWR"): (0.0, 0.2),
    }
    rows = []
    for k, animal in enumerate("abc", start=1):
        for (kind, group), (swr, full) in sums.items():
            rows.append((animal, kind, group, 2, k * swr, k * full, f"{animal}{group}"))
    rows.append(("a", "control", "no SWR", 0, 0.0, 1.0, "aextra"))
    table = pd.DataFrame(
        rows,
        columns=["animal", "kind", "group", "n_spikes", "swr", "full", "event_id"],
    )
    k = table["animal"].map({"a": 1.0, "b": 2.0, "c": 3.0})
    per_s = np.select(
        [
            (table["kind"] == "event") & (table["group"] == "no SWR"),
            (table["kind"] == "event") & (table["group"] == "SWR"),
        ],
        [4 * k, k],
        0.0,
    )
    outside = {
        "none": 0.0,
        "swr": 0.0,
        "full": 0.5 * per_s,
        "none_two_sided": 0.0,
        "swr_two_sided": 0.0,
        "full_two_sided": per_s,
    }
    return table.assign(
        epoch_id=table["animal"] + "1",
        n_bins_excluded=0,
        duration_s=1.0,
        none=0.0,
        none_two_sided=0.0,
        swr_two_sided=2 * table["swr"],
        full_two_sided=2 * table["full"],
        n_bins_outside_swr=1,
        duration_outside_swr_s=0.5,
        **{f"{model}_outside_swr": value for model, value in outside.items()},
        n_spikes_outside_swr=2,
        n_bins_outside_swr_in_visit=1,
        n_spikes_outside_swr_in_visit=2,
        **{f"{model}_outside_swr_in_visit": value for model, value in outside.items()},
    )


def _immobile_time_sums() -> pd.DataFrame:
    """Animals a, b, c, one epoch each, 10 immobile bins of 1 s inside a well
    visit (5 in SWRs) with 20 spikes; ``swr - none`` and ``full - none`` over
    them 20 and 30, 24 and 32, 21 and 30 (two-sided twice that); moving bins
    and time outside a visit do not count."""
    rows = []
    for epoch, swr, full in (
        ("a1", 20.0, 30.0),
        ("b1", 24.0, 32.0),
        ("c1", 21.0, 30.0),
    ):
        rows += [
            (epoch, "immobile_in_swr", True, True, 5, 10, swr, full - 5.0),
            (epoch, "immobile_outside_swr", True, False, 5, 10, 0.0, 5.0),
            (epoch, "immobile_outside_swr", False, False, 5, 10, 0.0, 500.0),
            (epoch, "moving", True, False, 50, 10, 1000.0, 0.0),
        ]
    return time_sums(rows)


def _swr_allowed_inputs() -> tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    """:func:`_immobile_time_sums` with the fourth decoder: ``swr_allowed`` is
    ``swr`` plus 1 nat in SWRs and ``swr`` outside them (two-sided twice that).
    So per epoch (a, b, c): inside SWRs (10 spikes, 5 s) ``full -
    swr_allowed`` 4, 2, 3 and ``swr_allowed - swr`` 1; outside SWRs (10
    spikes, 5 s) ``full - swr_allowed`` 5 and ``swr_allowed - swr`` 0; and the
    held-out events of :func:`_restriction_windows` with ``swr_allowed`` a
    quarter of ``full`` outside SWRs, so ``full - swr_allowed`` there is three
    quarters of ``full - swr``. Returns the time sums, the time steps and the
    events."""
    sums = _immobile_time_sums()
    in_swr = (sums["category"] == "immobile_in_swr").to_numpy()
    sums["swr_allowed"] = sums["swr"] + np.where(in_swr, 1.0, 0.0)
    sums["swr_allowed_two_sided"] = 2 * sums["swr_allowed"]
    windows = _restriction_windows()
    events = windows[windows["kind"] == "event"].copy()
    events["swr_allowed"] = events["swr"]
    events["swr_allowed_two_sided"] = events["swr_two_sided"]
    for suffix in ("", "_two_sided"):
        for where in ("_outside_swr", "_outside_swr_in_visit"):
            events[f"swr_allowed{suffix}{where}"] = (
                0.25 * events[f"full{suffix}{where}"]
            )
    return sums, pd.Series(1.0, index=["a1", "b1", "c1"]), events
