"""The drop of the rate before leaving that the event rule alone gives
(``rate/event_rule_drop.py``).

Every number here is a design count of made-up bins and durations; no event
count is read.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from continuum_swr_replay.analysis.replay_models.rate import models as rate_models
from continuum_swr_replay.analysis.replay_models.rate.event_rule_drop import (
    ROOM_END,
    ROOM_START,
    bin_rooms,
    drop_over_animals,
    event_durations,
    expected_drop,
    lost_share,
)


def test_the_lost_share_by_hand() -> None:
    """A bin whose room to the limit runs from 0.2 s down to 0.1 s: an event
    of 0.05 s always ends in time, one of 0.15 s is lost from half the bin,
    one of 0.3 s from all of it; the mean over the three is 1/2. A bin with
    10 s of room loses nothing."""
    share = lost_share(
        np.array([0.2, 10.0]), np.array([0.1, 9.9]), np.array([0.05, 0.15, 0.3])
    )
    assert share == pytest.approx([0.5, 0.0])


def test_the_lost_share_equals_the_mean_over_durations() -> None:
    """The closed form equals the mean over the durations of each duration's
    lost share (the form the design counts were first made with)."""
    rng = np.random.default_rng(0)
    width = rng.uniform(0.001, 0.015, 500)
    r_end = rng.uniform(0.0, 0.6, 500)
    r_start = r_end + width
    durations = rng.gamma(2.0, 0.05, 200)
    loop = np.mean([np.clip(d - r_end, 0.0, width) / width for d in durations], axis=0)
    assert lost_share(r_start, r_end, durations) == pytest.approx(loop, abs=1e-12)


def test_the_expected_drop_by_hand() -> None:
    """In each cell of the leaving clock the drop is log(1 - the at-risk
    weighted lost share); a cell with no bin has none."""
    rows = pd.DataFrame(
        {
            rate_models.LEAVING: [0.05, 0.05, 2.0],
            rate_models.EXPOSURE: [0.01, 0.03, 0.015],
            ROOM_START: [0.2, 0.2, 10.0],
            ROOM_END: [0.1, 0.1, 9.9],
        }
    )
    # shares 0.5 (both bins of the first cell) and 0
    durations = np.array([0.05, 0.15, 0.3])
    out = expected_drop(rows, durations, edges=np.array([0.0, 0.1, 1.0, np.inf]))
    assert list(out["bins"]) == [2, 0, 1]
    assert out["at_risk_s"].to_numpy() == pytest.approx([0.04, 0.0, 0.015])
    assert out["log_rate_drop"].iloc[0] == pytest.approx(np.log(0.5))
    assert np.isnan(out["log_rate_drop"].iloc[1])
    assert out["log_rate_drop"].iloc[2] == pytest.approx(0.0)


def test_the_default_cells_are_the_leaving_curves_grid() -> None:
    """With no edges given, the cells are those of the leaving clock
    (``series_form.clock_cells``), so the drop joins the fitted leaving curve
    on its points; a bin beyond the clock's range is in the last cell."""
    settings = rate_models.VisitRateSettings()
    points, edges = rate_models.clock_cells(rate_models.LEAVING, settings)
    rows = pd.DataFrame(
        {
            rate_models.LEAVING: [points[0], edges[-1] + 5.0],
            rate_models.EXPOSURE: [0.015, 0.015],
            ROOM_START: [1.0, 1.0],
            ROOM_END: [0.985, 0.985],
        }
    )
    out = expected_drop(rows, np.array([0.1]), settings=settings)
    assert out["point"].to_numpy() == pytest.approx(points)
    assert out["bins"].iloc[0] == 1 and out["bins"].iloc[-1] == 1


def test_the_rooms_end_at_the_stop_or_at_excluded_time() -> None:
    """A bin's limit is its stop's end or the start of the next excluded
    time, whichever comes first."""
    rows = pd.DataFrame(
        {
            "stop_id": [1, 1, 2],
            "bin_start_s": [10.0, 10.015, 20.0],
            "bin_end_s": [10.015, 10.03, 20.015],
        }
    )
    stops = pd.DataFrame({"stop_id": [1, 2], "stop_end": [12.0, 25.0]})
    excluded = pd.DataFrame({"start_time": [5.0, 21.0], "end_time": [6.0, 22.0]})
    rooms = bin_rooms(rows, stops, excluded)
    assert rooms[ROOM_START].to_numpy() == pytest.approx([2.0, 1.985, 1.0])
    assert rooms[ROOM_END].to_numpy() == pytest.approx([1.985, 1.97, 0.985])
    no_excluded = bin_rooms(rows, stops, excluded.iloc[:0])
    assert no_excluded[ROOM_END].iloc[2] == pytest.approx(4.985)


def test_the_durations_are_of_the_kinds_analyzed_events() -> None:
    """The durations are end less start of the events of the kind that
    start inside a visit (``in_visit`` or ``spans_visit_end``) no later than
    the cap after its first poke-in."""
    events = pd.DataFrame(
        {
            "is_swr": [True, True, False, True],
            "visit_context": ["in_visit", "spans_visit_end", "in_visit", "on_track"],
            "event_start_s": [1.0, 2.0, 3.0, 4.0],
            "event_end_s": [1.1, 2.3, 3.05, 4.2],
            "time_since_visit_start_s": [1.0, 2.0, 3.0, float("nan")],
        }
    )
    run = {"cap_s": 60.0, "active_exclusions": None}
    assert event_durations(events, "SWR", **run) == pytest.approx([0.1, 0.3])
    assert event_durations(events, "No SWR", **run) == pytest.approx([0.05])


def test_the_durations_are_of_the_events_the_run_analyzes(tmp_path, monkeypatch):
    """The durations take the run's cap and active exclusions: an event later
    than the run's cap is left out (kept with no cap), and, while a run of
    analysis exclusions is pinned, an event that carries an active reason is
    left out (kept when no reason is active)."""
    from continuum_swr_replay.analysis.event_definition import (
        analysis_exclusions as ax,
    )
    from tests.support._swr_inventory_fixtures import (
        use_analysis_only_run,
        write_analysis_only_run,
    )

    events = pd.DataFrame(
        {
            "is_swr": [True, True, True],
            "visit_context": ["in_visit"] * 3,
            "event_start_s": [1.0, 2.0, 30.0],
            "event_end_s": [1.1, 2.3, 30.2],
            "time_since_visit_start_s": [1.0, 2.0, 30.0],
        }
    )
    assert event_durations(
        events, "SWR", cap_s=20.0, active_exclusions=None
    ) == pytest.approx([0.1, 0.3])
    assert event_durations(
        events, "SWR", cap_s=None, active_exclusions=None
    ) == pytest.approx([0.1, 0.3, 0.2])

    use_analysis_only_run(
        monkeypatch, write_analysis_only_run(tmp_path, {"x_02_r1_HPC": []})
    )
    labeled = events.assign(**{ax.LABEL_COLUMN: ["", "camera_gap", ""]})
    assert event_durations(
        labeled, "SWR", cap_s=None, active_exclusions=None
    ) == pytest.approx([0.1, 0.2])
    assert event_durations(
        labeled, "SWR", cap_s=None, active_exclusions=()
    ) == pytest.approx([0.1, 0.3, 0.2])


def test_the_rooms_end_at_the_runs_active_exclusions(tmp_path, monkeypatch):
    """The run's excluded time (``visit_cohort.run_excluded_time``, which the
    rate cohort stage gives ``bin_rooms``) holds the active reasons' intervals
    while a run of them is pinned: a bin's room ends at one of them; with no
    reason active, or no run pinned, it does not."""
    from continuum_swr_replay.analysis.replay_models import visit_cohort as vc
    from tests.support._swr_inventory_fixtures import (
        use_analysis_only_run,
        write_analysis_only_run,
    )

    key = {"animal": "chimi", "session_date": "20200101", "epoch": "02_r1"}
    rows = pd.DataFrame(
        {"stop_id": [1], "bin_start_s": [20.0], "bin_end_s": [20.015]}
    ).assign(**key)
    stops = pd.DataFrame({"stop_id": [1], "stop_end": [25.0]}).assign(**key)
    excluded = pd.DataFrame({"start_time": [5.0], "end_time": [6.0]}).assign(**key)

    def room(active):
        time = vc.run_excluded_time(stops, excluded, active)
        return bin_rooms(rows, stops, time)[ROOM_END].iloc[0]

    assert room(None) == pytest.approx(4.985)  # no run pinned
    use_analysis_only_run(
        monkeypatch,
        write_analysis_only_run(
            tmp_path, {"chimi20200101_02_r1_HPC": [(22.0, 23.0, "camera_gap")]}
        ),
    )
    assert room(None) == pytest.approx(1.985)
    assert room(("camera_gap",)) == pytest.approx(1.985)
    assert room(()) == pytest.approx(4.985)


def test_an_excluded_start_on_the_bin_edge_is_the_limit() -> None:
    """Excluded time that starts exactly at a bin's end, or within the
    tolerance (1e-5 s) before it, is that bin's limit."""
    rows = pd.DataFrame(
        {"stop_id": [1, 1], "bin_start_s": [10.0, 20.0], "bin_end_s": [10.015, 20.015]}
    )
    stops = pd.DataFrame({"stop_id": [1], "stop_end": [30.0]})
    excluded = pd.DataFrame(
        {"start_time": [10.015, 20.015 - 5e-6], "end_time": [11.0, 21.0]}
    )
    rooms = bin_rooms(rows, stops, excluded)
    assert rooms[ROOM_END].to_numpy() == pytest.approx([0.0, -5e-6], abs=1e-9)
    assert rooms[ROOM_START].to_numpy() == pytest.approx([0.015, 0.015 - 5e-6])


def test_the_cell_share_weighs_each_bin_by_its_at_risk_seconds() -> None:
    """Two bins of one cell with lost shares 1/2 and 0 and at-risk seconds
    0.01 and 0.03: the cell's share is 0.125 and its drop log(0.875), the
    log of the weighted mean share (not a mean of logs, not unweighted)."""
    rows = pd.DataFrame(
        {
            rate_models.LEAVING: [0.05, 0.06],
            rate_models.EXPOSURE: [0.01, 0.03],
            ROOM_START: [0.2, 10.0],
            ROOM_END: [0.1, 9.9],
        }
    )
    out = expected_drop(rows, np.array([0.05, 0.15, 0.3]), edges=np.array([0.0, 1.0]))
    assert out["lost_share"].iloc[0] == pytest.approx(0.125)
    assert out["log_rate_drop"].iloc[0] == pytest.approx(np.log(0.875))


def test_a_value_on_a_cell_edge_is_in_the_cell_it_starts() -> None:
    """Cell ``j`` is ``[edges[j], edges[j + 1])``: a leaving clock exactly
    on an inner edge is in the cell to its right."""
    rows = pd.DataFrame(
        {
            rate_models.LEAVING: [0.1],
            rate_models.EXPOSURE: [0.015],
            ROOM_START: [1.0],
            ROOM_END: [0.985],
        }
    )
    out = expected_drop(rows, np.array([0.1]), edges=np.array([0.0, 0.1, 1.0]))
    assert list(out["bins"]) == [0, 1]


def _simulated_visits(rate_kind, rate_other, lost_block, seed, n_visits=40000):
    """Synthetic visits (simulation): events of two kinds drawn forward in
    time at constant rates until the stop's end, each with a gamma duration;
    no event starts while one is ongoing. An event that does not end by the
    stop's end is lost (not analyzed); with ``lost_block`` it still occupies
    its time, as a real event that the rule drops does. The bins (15 ms from
    the first poke-in to the final poke-out, which is before the stop's end)
    have the at-risk seconds the design gives them: the bin less the time
    inside an ANALYZED event. Returns the bins with their counts of analyzed
    starts of the kind, the durations of the kind's analyzed events and
    those of all its events."""
    rng = np.random.default_rng(seed)
    total = rate_kind + rate_other
    frames, kept, every = [], [], []
    for _ in range(n_visits):
        visit_end = rng.uniform(0.6, 1.2)
        stop_end = visit_end + rng.exponential(0.2)
        bins = np.arange(0.0, visit_end, 0.015)
        ends = np.minimum(bins + 0.015, visit_end)
        exposure, count = ends - bins, np.zeros(bins.size)
        t = 0.0
        while True:
            t += rng.exponential(1.0 / total)
            if t >= stop_end:
                break
            of_kind = rng.random() < rate_kind / total
            d = rng.gamma(2.0, 0.05) + 0.012
            analyzed = t + d <= stop_end
            if of_kind and t < visit_end:
                every.append(d)
            if analyzed and t < visit_end:
                exposure -= np.clip(
                    np.minimum(t + d, ends) - np.maximum(t, bins), 0, None
                )
                if of_kind:
                    count[int(t // 0.015)] += 1
                    kept.append(d)
            if analyzed or lost_block:
                t += d
        frames.append(
            pd.DataFrame(
                {
                    rate_models.LEAVING: visit_end - (bins + ends) / 2,
                    rate_models.EXPOSURE: exposure,
                    ROOM_START: stop_end - bins,
                    ROOM_END: stop_end - ends,
                    "count": count,
                }
            )
        )
    rows = pd.concat(frames, ignore_index=True)
    return rows[rows[rate_models.EXPOSURE] > 1e-5], np.asarray(kept), np.asarray(every)


DROP_EDGES = np.array([0.0, 0.1, 0.25, np.inf])


def _observed_drop(rows, rate_kind):
    cell = np.minimum(
        np.searchsorted(DROP_EDGES, rows[rate_models.LEAVING], side="right") - 1, 2
    )
    grouped = rows.groupby(cell)
    events, seconds = grouped["count"].sum(), grouped[rate_models.EXPOSURE].sum()
    return np.log(events / seconds / rate_kind).to_numpy(), events.to_numpy()


@pytest.mark.slow
def test_the_drop_covers_lost_starts_not_the_time_lost_events_hold() -> None:
    """What the function covers, in simulation (40,000 visits; standard
    errors of the observed drop about 0.015 within 0.1 s of the poke-out).

    - When an event the rule drops does not hold its time, the function
      with the durations of every event of the kind gives the observed drop
      of analyzed starts in the last 0.1 s and at 0.1 to 0.25 s, within
      three standard errors.
    - In the real data a dropped event is not in the event table, so its
      time stays at risk while no analyzed event can start in it, and only
      the durations of analyzed events are known. With events of both kinds
      lost and holding their time, and the durations of analyzed events,
      the observed drop within 0.1 s is larger than the function's by more
      than three standard errors: the function gives a lower bound of the
      drop's size."""
    rows, _, every = _simulated_visits(2.0, 0.0, lost_block=False, seed=1)
    observed, events = _observed_drop(rows, 2.0)
    expected = expected_drop(rows, every, edges=DROP_EDGES)["log_rate_drop"]
    for j in (0, 1):
        assert abs(observed[j] - expected.iloc[j]) < 3 / np.sqrt(events[j]), j
    rows, kept, _ = _simulated_visits(2.0, 4.0, lost_block=True, seed=2)
    observed, events = _observed_drop(rows, 2.0)
    expected = expected_drop(rows, kept, edges=DROP_EDGES)["log_rate_drop"]
    assert observed[0] < expected.iloc[0] - 3 / np.sqrt(events[0])
    assert expected.iloc[0] < -0.2  # the function still gives most of the drop


def test_the_centered_drop_sums_to_zero_over_the_bins() -> None:
    """With ``center``, the drop is less its mean over the bins, each bin
    once at its cell's value: the leaving curve's centering."""
    rows = pd.DataFrame(
        {
            rate_models.LEAVING: [0.05, 0.05, 2.0],
            rate_models.EXPOSURE: [0.01, 0.03, 0.015],
            ROOM_START: [0.2, 0.2, 10.0],
            ROOM_END: [0.1, 0.1, 9.9],
        }
    )
    durations = np.array([0.05, 0.15, 0.3])
    edges = np.array([0.0, 0.1, 1.0, np.inf])
    out = expected_drop(rows, durations, edges=edges, center=True)
    shift = 2 * np.log(0.5) / 3
    assert out["log_rate_drop"].iloc[0] == pytest.approx(np.log(0.5) - shift)
    assert out["log_rate_drop"].iloc[2] == pytest.approx(-shift)
    assert np.isnan(out["log_rate_drop"].iloc[1])
    plain = expected_drop(rows, durations, edges=edges)
    assert plain["log_rate_drop"].iloc[0] == pytest.approx(np.log(0.5))
    assert (plain["bins_not_centered"] == 0).all()


def test_a_cell_that_loses_every_start_is_kept_and_not_centered() -> None:
    """With ``center``, a cell whose lost share is 1 (a drop of ``-inf``)
    keeps its value, the others are centered over the bins of the cells with
    a finite drop, and the bins left out of the mean are counted; a cell of
    bins with no at-risk second is left out of the mean too."""
    rows = pd.DataFrame(
        {
            rate_models.LEAVING: [0.05, 0.5, 0.5, 2.0, 2.0],
            rate_models.EXPOSURE: [0.015, 0.0, 0.0, 0.015, 0.015],
            ROOM_START: [0.015, 5.0, 5.0, 10.0, 10.0],
            ROOM_END: [0.0, 4.985, 4.985, 9.985, 9.985],
        }
    )
    # every event of 1 s that starts in the first bin ends past its limit
    durations = np.array([1.0])
    edges = np.array([0.0, 0.1, 1.0, np.inf])
    out = expected_drop(rows, durations, edges=edges, center=True)
    assert out["lost_share"].iloc[0] == pytest.approx(1.0)
    assert out["log_rate_drop"].iloc[0] == -np.inf
    assert np.isnan(out["log_rate_drop"].iloc[1])
    assert out["log_rate_drop"].iloc[2] == pytest.approx(0.0)
    assert list(out["bins_not_centered"]) == [1, 2, 0]


def test_a_stop_with_two_rows_is_refused() -> None:
    """The stop table has one row per stop: a stop listed twice is refused,
    not joined twice."""
    rows = pd.DataFrame({"stop_id": [1], "bin_start_s": [10.0], "bin_end_s": [10.015]})
    stops = pd.DataFrame({"stop_id": [1, 1], "stop_end": [12.0, 13.0]})
    excluded = pd.DataFrame({"start_time": [], "end_time": []})
    with pytest.raises(pd.errors.MergeError):
        bin_rooms(rows, stops, excluded)


def _stored_drops() -> pd.DataFrame:
    """Drops as the summary stores them: two animals and a day unit, both
    centerings, two kinds, two points."""
    rows = []
    for unit, fit_by, base in (("a", "animal", -0.1), ("b", "animal", -0.3)):
        for kind, shift in (("SWR", 0.0), ("No SWR", 1.0)):
            for centered in (True, False):
                for point, step in ((0.01, -1.0), (1.0, 0.0)):
                    rows.append(
                        {
                            "animal": unit,
                            "fit_by": fit_by,
                            "kind": kind,
                            "centered": centered,
                            "point": point,
                            "log_rate_drop": base + step + shift + 5 * (not centered),
                        }
                    )
    rows.append(
        {
            "animal": "a",
            "fit_by": "day",
            "kind": "SWR",
            "centered": True,
            "point": 0.01,
            "log_rate_drop": 100.0,
        }
    )
    return pd.DataFrame(rows)


def test_the_drop_over_animals_is_the_mean_of_the_animals_centered_drops() -> None:
    """At each point the mean over the animal units of the kind's centered
    drop; the uncentered drops and the day units are not read."""
    mean = drop_over_animals(_stored_drops(), "SWR")
    assert mean.index.tolist() == [0.01, 1.0]
    assert mean.to_numpy() == pytest.approx([-1.2, -0.2])
    assert drop_over_animals(_stored_drops(), "No SWR").to_numpy() == pytest.approx(
        [-0.2, 0.8]
    )


def test_a_drop_that_is_not_finite_is_not_left_out_of_the_mean() -> None:
    drops = _stored_drops()
    drops.loc[
        (drops["animal"] == "b")
        & (drops["kind"] == "SWR")
        & drops["centered"]
        & (drops["point"] == 0.01),
        "log_rate_drop",
    ] = -np.inf
    assert drop_over_animals(drops, "SWR").iloc[0] == -np.inf


def test_the_drop_over_animals_refuses_a_kind_without_drops_or_doubled_rows() -> None:
    with pytest.raises(ValueError, match="No centered drop"):
        drop_over_animals(_stored_drops(), "MUA")
    drops = _stored_drops()
    with pytest.raises(ValueError, match="more than one"):
        drop_over_animals(pd.concat([drops, drops]), "SWR")


def test_the_drop_over_animals_refuses_an_animal_missing_at_a_point() -> None:
    """The mean at a point over fewer animals than the others is another
    mean; it is refused, naming the point and the animal."""
    drops = _stored_drops()
    missing = (
        (drops["animal"] == "b")
        & (drops["kind"] == "SWR")
        & drops["centered"]
        & (drops["point"] == 1.0)
    )
    with pytest.raises(ValueError, match=r"'b'.*1\.0|1\.0.*'b'"):
        drop_over_animals(drops[~missing], "SWR")


def test_the_drop_contrast_is_each_animal_s_difference_then_the_mean():
    from continuum_swr_replay.analysis.replay_models.rate.event_rule_drop import (
        drop_contrast,
    )

    drop = pd.DataFrame(
        [
            {"animal": a, "fit_by": "animal", "kind": "SWR", "centered": True,
             "point": x, "log_rate_drop": value}
            for a, (late, early) in (("rat0", (-0.5, 0.1)), ("rat1", (-0.3, 0.1)))
            for x, value in ((0.2, late), (2.0, early))
        ]
    )  # fmt: skip
    got = drop_contrast(drop, "SWR", 0.2, 2.0)
    assert got["estimate"] == pytest.approx(-0.5)
    assert (got["lowest"], got["highest"]) == pytest.approx((-0.6, -0.4))
    assert got["n_animals"] == 2
    with pytest.raises(ValueError, match="0 rows at 1"):
        drop_contrast(drop, "SWR", 1.0, 2.0)
