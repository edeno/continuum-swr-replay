"""The observed firing around events and matched control windows, and the
theta-phase modulation, on synthetic days."""

from __future__ import annotations

import dataclasses
import io
import warnings

import numpy as np
import pandas as pd
import pytest

from continuum_swr_replay.analysis.event_definition.immobility import is_running
from continuum_swr_replay.analysis.replay_models import series_form as sf
from continuum_swr_replay.analysis.replay_models.mpfc import models as mpfc_models
from continuum_swr_replay.analysis.replay_models.mpfc import plain_responses as pr
from continuum_swr_replay.analysis.replay_models.mpfc import rows as mr
from continuum_swr_replay.analysis.replay_models.mpfc import (
    simulation as sim,
)
from continuum_swr_replay.analysis.replay_models.mpfc import (
    summaries as mst,
)
from continuum_swr_replay.analysis.replay_models.mpfc.validation import (
    synthetic_days as md,
)
from continuum_swr_replay.parameters import DECODE_SAMPLE_S

H = mpfc_models.KERNEL_HALF_WIDTH_S
FLAT = dict.fromkeys(("arrival", "rew", "reward_curve", "leaving", "well"), 0.0)


def _sparse_day(seed: int, n_cells: int = 4) -> mr.DayRows:
    """Visits of 3 s with one non-local event each: room for control windows."""
    return md.day_rows(
        seed, n_visits=30, visit_s=3.0, events_per_visit=1, n_cells=n_cells
    )


# --- Matched windows ---------------------------------------------------------------


def test_matched_windows_keep_their_rules():
    day = _sparse_day(0)
    found = pr.matched_windows(day, seed=3)
    windows = found.windows
    placed = windows[windows["why_no_window"] == ""]
    assert len(placed) > 0.5 * len(windows)
    rows = day.rows
    every = pd.concat(
        [
            e.assign(_set=name, _start=e[mpfc_models.KernelTerm(name).start_column])
            for name, e in day.events.items()
        ]
    )
    for w in placed.itertuples(index=False):
        # the event's duration
        assert w.window_end_s - w.window_start_s == pytest.approx(w.duration_s)
        # within the rows of the event's visit, on consecutive rows
        mine = rows[(rows["epoch"] == w.epoch) & (rows[sf.UNIT] == w.well_visit_id)]
        covered = mine[
            (mine["bin_end_s"] > w.window_start_s + 1e-9)
            & (mine["bin_start_s"] < w.window_end_s - 1e-9)
        ]
        assert covered["bin_start_s"].iloc[0] == pytest.approx(w.window_start_s)
        assert covered["bin_end_s"].iloc[-1] >= w.window_end_s - 1e-9
        assert (np.diff(covered["bin"]) == 1).all()
        # clear of every event of every set and of its kernel window
        same = every[every["epoch"] == w.epoch]
        for start_column in ("event_start_s", "_start"):
            s = same[start_column].to_numpy(dtype=float)
            ok = np.isfinite(s)
            lo = s[ok] - H
            hi = np.maximum(same["event_end_s"].to_numpy(dtype=float)[ok], s[ok] + H)
            assert not np.any((lo < w.window_end_s) & (hi > w.window_start_s))


def _with_dropped(day: mr.DayRows) -> mr.DayRows:
    """The day with one dropped event (in no event set) of 0.95 s in each
    visit of 3 s, on the side of the visit away from its non-local event."""
    rows, events = day.rows, day.events["E_nonlocal"]
    out = []
    for (epoch, visit), mine in rows.groupby(["epoch", sf.UNIT]):
        arrival = mine["bin_start_s"].min()
        event = events[(events["epoch"] == epoch) & (events[sf.UNIT] == visit)]
        late = event["event_start_s"].min() > arrival + 1.5
        start = arrival + (0.05 if late else 2.0)
        out.append(
            {
                "animal": mine["animal"].iloc[0],
                "session_date": mine["session_date"].iloc[0],
                "epoch": epoch,
                "start_time": start,
                "end_time": start + 0.95,
            }
        )
    return dataclasses.replace(day, dropped_windows=pd.DataFrame(out))


def _overlapping_dropped(windows: pd.DataFrame, dropped: pd.DataFrame) -> int:
    placed = windows[windows["why_no_window"] == ""]
    n = 0
    for w in placed.itertuples(index=False):
        same = dropped[dropped["epoch"] == w.epoch]
        n += bool(
            np.any(
                (same["start_time"] < w.window_end_s)
                & (same["end_time"] > w.window_start_s)
            )
        )
    return n


def test_a_matched_window_never_overlaps_a_dropped_event():
    """The events the analyzed-time rule dropped are in no event set; a
    control window keeps clear of their spans too (the day's
    ``dropped_windows``)."""
    day = _with_dropped(_sparse_day(0))
    found = pr.matched_windows(day, seed=3)
    windows = found.windows
    assert (windows["why_no_window"] == "").sum() > 0.5 * len(windows)
    assert _overlapping_dropped(windows, day.dropped_windows) == 0
    # given apart from the day, the same
    given = pr.matched_windows(
        dataclasses.replace(day, dropped_windows=None),
        seed=3,
        dropped_windows=day.dropped_windows,
    )
    pd.testing.assert_frame_equal(given.windows, windows)
    # a day without dropped windows draws as before
    plain = _sparse_day(0)
    pd.testing.assert_frame_equal(
        pr.matched_windows(plain, seed=3).windows,
        pr.matched_windows(
            plain, seed=3, dropped_windows=day.dropped_windows.iloc[:0]
        ).windows,
    )


def test_the_windows_of_a_real_days_id_types_are_one_column_that_can_be_stored():
    """On a real day the non-local sets carry unsigned 64-bit hashes as event
    ids and the LFP sets small signed ones. The windows of every set are one
    table: its ``event_id`` is one unsigned column (not Python objects of two
    types, which parquet refuses), and the windows are the same ones."""
    day = _sparse_day(0)
    expected = pr.matched_windows(day, seed=3).windows
    big = np.uint64(2**63) + np.uint64(5)
    events = {
        name: table.assign(
            event_id=table["event_id"].to_numpy().astype(np.uint64) + big
            if not name.startswith("E_lfp")
            else table["event_id"].to_numpy().astype(np.int64)
        )
        for name, table in day.events.items()
    }
    windows = pr.matched_windows(
        dataclasses.replace(day, events=events), seed=3
    ).windows
    assert windows["event_id"].dtype == np.uint64
    windows.to_parquet(io.BytesIO(), index=False)
    lfp = windows["event_set"].str.startswith("E_lfp").to_numpy()
    assert (windows.loc[~lfp, "event_id"] >= big).all()
    np.testing.assert_array_equal(
        windows.loc[lfp, "event_id"], expected.loc[lfp, "event_id"]
    )
    assert expected["event_id"].dtype == np.uint64


def test_a_matched_window_is_as_long_as_its_event():
    """An event's end is its last sample, so its duration, and its window's,
    is one sample more than its end less its start."""
    day = _sparse_day(0)
    windows = pr.matched_windows(day, seed=3, sets=["E_swr"]).windows
    placed = windows[windows["why_no_window"] == ""]
    assert len(placed)
    events = day.events["E_swr"].set_index("event_id")
    span = (events["event_end_s"] - events["event_start_s"]).reindex(placed["event_id"])
    np.testing.assert_allclose(
        placed["window_end_s"] - placed["window_start_s"],
        span.to_numpy() + DECODE_SAMPLE_S,
    )


def test_an_event_occupies_its_last_samples_interval():
    """A control window may not overlap an event's span, which runs to its end
    (its last sample) plus one sample."""
    day = _sparse_day(0)
    occupied = pr._occupied(day, 0.0)
    sessions, _ = mr.epoch_codes(day.rows)
    events = day.events["E_noswr"]
    epoch = mr.event_epochs(events, sessions)
    n_exact = 0
    for k, spans in occupied.items():
        ends = events.loc[epoch == k, "event_end_s"].to_numpy() + DECODE_SAMPLE_S
        covered = (spans[None, :, 0] <= ends[:, None]) & (
            ends[:, None] <= spans[None, :, 1] + 1e-12
        )
        assert covered.any(axis=1).all()
        n_exact += int(np.isin(np.round(ends, 9), np.round(spans[:, 1], 9)).sum())
    assert n_exact > 0


def test_matched_windows_are_seeded_and_reproducible():
    day = _sparse_day(1)
    a = pr.matched_windows(day, seed=7).windows
    b = pr.matched_windows(day, seed=7).windows
    c = pr.matched_windows(day, seed=8).windows
    pd.testing.assert_frame_equal(a, b)
    both = (a["why_no_window"] == "") & (c["why_no_window"] == "")
    assert (a.loc[both, "window_start_s"] != c.loc[both, "window_start_s"]).any()
    # an event's draw does not depend on the other sets drawn
    alone = pr.matched_windows(day, seed=7, sets=["E_noswr"]).windows
    pd.testing.assert_frame_equal(
        alone.reset_index(drop=True),
        a[a["event_set"] == "E_noswr"].reset_index(drop=True),
    )


def test_an_event_without_a_legal_window_is_counted(capsys):
    crowded = md.day_rows(2, n_visits=10, visit_s=1.2, events_per_visit=4)
    events = dict(crowded.events)
    stray = events["E_noswr"].iloc[:1].assign(**{sf.UNIT: 999, "event_id": 10_000})
    events["E_noswr"] = pd.concat([events["E_noswr"], stray], ignore_index=True)
    day = dataclasses.replace(crowded, events=events)
    found = pr.matched_windows(day, seed=0)
    counts = found.counts.set_index("event_set")
    with capsys.disabled():
        print(
            "\n[synthetic, 4 events in 1.2 s visits] share without a window: "
            + ", ".join(
                f"{k} {v:.2f}" for k, v in counts["share_without_window"].items()
            )
        )
    sparse = pr.matched_windows(_sparse_day(0), seed=3).counts
    with capsys.disabled():
        print(
            "[synthetic, 1 event in 3 s visits] share without a window: "
            + ", ".join(
                f"{k} {v:.2f}"
                for k, v in sparse.set_index("event_set")[
                    "share_without_window"
                ].items()
            )
        )
    windows = found.windows
    assert counts.loc["E_noswr", "n_no_row_in_the_events_visit"] == 1
    assert counts.loc["E_nonlocal", "n_no_legal_onset_in_the_events_visit"] > 0
    assert (
        counts["n_with_window"]
        + counts["n_no_start"]
        + counts["n_no_row_in_the_events_visit"]
        + counts["n_no_legal_onset_in_the_events_visit"]
        == counts["n_events"]
    ).all()
    unplaced = windows[windows["why_no_window"] != ""]
    assert unplaced["window_start_s"].isna().all()
    assert set(unplaced["why_no_window"]) <= set(pr.NO_WINDOW_REASONS)


# --- The rates around events ---------------------------------------------------------


def _tiny_day() -> mr.DayRows:
    """One epoch, one visit of 400 rows, two E_swr events 100 ms apart (so
    some rows are near both) and one E_noswr event; cell 0 fires on every
    seventh row, cell 1 on rows 150 to 160."""
    n = 400
    bins = 1000 + np.arange(n)
    start = bins * md.STEP
    rows = pd.DataFrame(
        {
            "animal": md.DAY[0],
            "session_date": md.DAY[1],
            "epoch": md.EPOCHS[0],
            "bin": bins,
            "bin_start_s": start,
            "bin_end_s": start + md.STEP,
            sf.UNIT: 0,
            sf.ARRIVAL: start - start[0] + md.STEP / 2,
            sf.LEAVING: start[-1] + md.STEP - start - md.STEP / 2,
            sf.REWARD: 0.0,
            sf.VISIT_REWARDED: 0.0,
            sf.WELL: 1,
        }
    )
    counts = np.zeros((n, 2), dtype=np.uint8)
    counts[::7, 0] = 1
    counts[150:161, 1] = 2

    def events(times):
        return pd.DataFrame(
            {
                "animal": md.DAY[0],
                "session_date": md.DAY[1],
                "epoch": md.EPOCHS[0],
                "event_id": np.arange(len(times)),
                "event_start_s": times,
                "event_end_s": np.asarray(times) + 0.03,
                sf.UNIT: 0,
            }
        )

    sets = {"E_swr": events([2.3011, 2.4011]), "E_noswr": events([2.7003])}
    cells = pd.DataFrame(
        {mr.CELL: [0, 1], "sort_group_id": 0, "unit_id": [0, 1], "n_spikes_day": 0}
    )
    return mr.DayRows(cells, rows, counts, sets, **md.spikeless_lead_in(rows, 2))


def test_the_rates_around_events_by_hand():
    day = _tiny_day()
    windows = pr.matched_windows(day, seed=0)
    rates = pr.peri_event_rates(day, windows)
    got = rates[
        (rates["event_set"] == "E_swr")
        & (rates["state"] == "all")
        & (rates["events"] == "all")
        & (rates["side"] == "event")
    ]
    edges = np.concatenate(
        [
            [-H],
            (mpfc_models.KERNEL_GRID_S[:-1] + mpfc_models.KERNEL_GRID_S[1:]) / 2,
            [H],
        ]
    )
    center = (day.rows["bin_start_s"] + day.rows["bin_end_s"]).to_numpy() / 2
    for cell in (0, 1):
        spikes = np.zeros(mpfc_models.KERNEL_GRID_S.size)
        pairs = np.zeros(mpfc_models.KERNEL_GRID_S.size)
        n_events = np.zeros(mpfc_models.KERNEL_GRID_S.size)
        for t in day.events["E_swr"]["event_start_s"]:
            seen = np.zeros(mpfc_models.KERNEL_GRID_S.size, dtype=bool)
            for j in range(len(center)):
                lag = center[j] - t
                if abs(lag) < H:
                    k = np.searchsorted(edges, lag, side="right") - 1
                    spikes[k] += day.counts[j, cell]
                    pairs[k] += 1
                    seen[k] = True
            n_events += seen
        mine = got[got[mr.CELL] == cell]
        np.testing.assert_array_equal(mine["spikes"], spikes)
        np.testing.assert_array_equal(mine["n_rows"], pairs)
        np.testing.assert_array_equal(mine["n_events"], n_events)
        np.testing.assert_allclose(mine["seconds"], pairs * md.STEP)
        with np.errstate(invalid="ignore"):
            np.testing.assert_allclose(mine["rate_hz"], spikes / (pairs * md.STEP))
    # rows between the two events are counted at each
    assert got["n_rows"].sum() > len(center)


def _slow_side(day, events, starts, chosen):
    """The counts of one side at each lag cell, the plain way: every chosen
    event of every epoch in turn, every row of its epoch whose center lies
    strictly within the half-width of its start, one at a time."""
    points, edges = mpfc_models.lag_cells()
    rows = day.rows
    center = (rows["bin_start_s"] + rows["bin_end_s"]).to_numpy() / 2
    seconds = (rows["bin_end_s"] - rows["bin_start_s"]).to_numpy()
    counts = np.asarray(day.counts, dtype=float)
    n_lags = points.size
    out = {
        "n_events": np.zeros(n_lags, dtype=np.int64),
        "n_rows": np.zeros(n_lags, dtype=np.int64),
        "seconds": np.zeros(n_lags),
        "spikes": np.zeros((n_lags, counts.shape[1])),
    }
    row_epoch = rows["epoch"].to_numpy()
    event_epoch = events["epoch"].to_numpy()
    for epoch in dict.fromkeys(row_epoch):
        mine = np.flatnonzero(row_epoch == epoch)
        for e in range(len(events)):
            s = starts[e]
            if event_epoch[e] != epoch or not chosen[e] or not np.isfinite(s):
                continue
            seen = np.zeros(n_lags, dtype=bool)
            for j in mine:
                if not (s - H < center[j] < s + H):
                    continue
                k = min(
                    np.searchsorted(edges, center[j] - s, side="right") - 1, n_lags - 1
                )
                out["n_rows"][k] += 1
                out["seconds"][k] += seconds[j]
                out["spikes"][k] += counts[j]
                seen[k] = True
            out["n_events"] += seen
    return out


def test_the_rates_around_events_equal_a_plain_reference():
    """Every table of the rates (set, state, events, side) equals, to the last
    bit, a plain loop over events and rows, on a day of crowded events (rows
    near several events) with spikes in every cell."""
    crowded = md.day_rows(2, n_visits=10, visit_s=1.2, events_per_visit=4)
    day = md.with_counts(crowded, lambda b: np.log(0.05 * (b + 1)), 3, seed=11)
    windows = pr.matched_windows(day, seed=0)
    rates = pr.peri_event_rates(day, windows)
    n_lags = mpfc_models.KERNEL_GRID_S.size
    cell_ids = day.cells[mr.CELL].to_numpy()
    n_tables = 0
    for event_set, events in day.events.items():
        column = mpfc_models.start_column_of(event_set)
        starts = events[column].to_numpy(dtype=float)
        mine = windows.windows[windows.windows["event_set"] == event_set]
        matchable = (mine["why_no_window"] == "").to_numpy()
        controls = mine["window_start_s"].to_numpy(dtype=float)
        state = pr.event_states(day, events, column)
        for which in ("all", *sf.STATES):
            in_state = np.ones(len(events), bool) if which == "all" else state == which
            for events_label, side, s, chosen in (
                ("all", "event", starts, in_state),
                ("matchable", "event", starts, in_state & matchable),
                ("matchable", "control", controls, in_state & matchable),
            ):
                got = rates[
                    (rates["event_set"] == event_set)
                    & (rates["state"] == which)
                    & (rates["events"] == events_label)
                    & (rates["side"] == side)
                ]
                want = _slow_side(day, events, s, chosen)
                assert len(got) == n_lags * cell_ids.size
                for c, cell in enumerate(cell_ids):
                    one = got[got[mr.CELL] == cell]
                    np.testing.assert_array_equal(one["n_events"], want["n_events"])
                    np.testing.assert_array_equal(one["n_rows"], want["n_rows"])
                    np.testing.assert_array_equal(one["seconds"], want["seconds"])
                    np.testing.assert_array_equal(one["spikes"], want["spikes"][:, c])
                n_tables += 1
    assert n_tables * n_lags * cell_ids.size == len(rates)
    assert rates["spikes"].sum() > 0


def test_with_nothing_planted_the_difference_is_within_its_band(capsys):
    nuisance = sim.Nuisance(own_history=None, visit_sd=FLAT, median_rate_hz=10.0)
    raw = _sparse_day(3, n_cells=12)
    day = sim.draw_response(raw, "nothing", seed=3, nuisance=nuisance).day
    diff = pr.plain_differences(
        pr.peri_event_rates(day, pr.matched_windows(day, seed=3))
    )
    part = diff[(diff["state"] == "all") & (diff["events"] == "matchable")]
    part = part[part["why_no_value"] == ""]
    beyond = (
        (part["difference_hz"].abs() > 1.96 * part["se"])
        .groupby([part[mr.CELL], part["event_set"]])
        .mean()
    )
    with capsys.disabled():
        print(
            f"\n[simulation, nothing planted] share of lags beyond the band, per "
            f"cell and set: median {beyond.median():.3f}, mean {beyond.mean():.3f},"
            f" largest {beyond.max():.3f}"
        )
    assert beyond.mean() < 0.12
    assert (beyond < 0.2).mean() >= 0.8


def test_a_planted_response_has_its_sign_at_its_lag(capsys):
    nuisance = sim.Nuisance(
        own_history=None,
        visit_sd=FLAT,
        median_rate_hz=10.0,
        share_responding=1.0,
        response_median=1.0,
    )
    raw = _sparse_day(4, n_cells=12)
    drawn = sim.draw_response(raw, "noswr_only", seed=4, nuisance=nuisance)
    response = drawn.planted.responses[sim.PlantedResponse("E_noswr")]
    diff = pr.plain_differences(
        pr.peri_event_rates(drawn.day, pr.matched_windows(drawn.day, seed=4))
    )
    part = diff[
        (diff["event_set"] == "E_noswr")
        & (diff["state"] == "all")
        & (diff["events"] == "matchable")
    ]
    signs = []
    for b, cell in enumerate(drawn.day.cells[mr.CELL]):
        mine = part[part[mr.CELL] == cell]
        at = mine.iloc[np.argmin(np.abs(mine["lag_s"].to_numpy() - response.peak_s[b]))]
        signs.append(np.sign(at["difference_hz"]) == np.sign(response.size[b]))
    with capsys.disabled():
        print(
            f"\n[simulation, No SWR response planted in every cell] the "
            f"difference has the planted sign at the planted peak in "
            f"{int(np.sum(signs))}/{len(signs)} cells"
        )
    assert np.mean(signs) >= 0.8


def test_the_plain_curves_reduce_over_cells():
    day = _tiny_day()
    diff = pr.plain_differences(
        pr.peri_event_rates(day, pr.matched_windows(day, seed=0))
    )
    curves = pr.plain_curves(diff)
    by_day = mst.cell_curves_by_day(curves)
    mine = by_day[by_day["term"] == "difference_hz(E_swr; all; all events)"]
    assert len(mine) == mpfc_models.KERNEL_GRID_S.size
    assert (mine["n_cells"] + mine["n_cells_without_value"] == 2).all()


# --- Theta-phase modulation ---------------------------------------------------------


def test_theta_phase_modulation_of_phase_locked_spikes():
    rng = np.random.default_rng(0)
    time = np.arange(0, 400, md.STEP)
    running = (time // 10) % 2 == 1
    speed = np.where(running, 20.0, 1.0)
    lfp_time = np.arange(0, 400, 1 / 1000)
    phase = np.angle(np.exp(1j * 2 * np.pi * 8.0 * lfp_time))
    theta = pd.Series(phase, index=lfp_time)
    phase_on_bins = np.angle(np.exp(1j * 2 * np.pi * 8.0 * (time + md.STEP / 2)))
    kappa, preferred = 0.8, 1.0
    locked = 10.0 * np.exp(kappa * np.cos(phase_on_bins - preferred))
    spikes = []
    for rate in (locked, np.full(time.size, 10.0)):
        n = rng.poisson(rate * md.STEP)
        spikes.append(np.repeat(time, n) + rng.uniform(0, md.STEP, n.sum()))
    spikes.append(np.zeros(0))
    cells = pd.DataFrame(
        {
            mr.CELL: [0, 1, 2],
            "sort_group_id": 0,
            "unit_id": [0, 1, 2],
            "n_spikes_day": 0,
        }
    )
    out = pr.theta_phase_modulation(
        cells, spikes, (*md.DAY, md.EPOCHS[0]), time, speed, theta
    ).set_index(mr.CELL)
    assert out.loc[0, "theta_mod"] == pytest.approx(kappa, abs=0.1)
    assert out.loc[0, "theta_preferred_phase"] == pytest.approx(preferred, abs=0.1)
    assert out.loc[1, "theta_mod"] < 0.1
    assert np.isnan(out.loc[2, "theta_mod"]) and out.loc[2, "why_no_value"]
    assert (out["n_running_bins"] == running.sum()).all()


def test_running_is_the_shared_rule_and_a_bin_with_no_speed_is_not_running():
    """Running is ``immobility.is_running``: a finite speed above 4 cm/s. A
    speed exactly at 4 cm/s is still, and a bin whose speed is missing is
    neither running nor still (before the rule, both were running bins)."""
    time = np.arange(0, 20, md.STEP)
    speed = np.full(time.size, 1.0)
    speed[2000:4000] = 20.0
    speed[4000:5000] = np.nan
    speed[5000:5500] = 4.0
    lfp_time = np.arange(0, 20, 1 / 1000)
    theta = pd.Series(np.angle(np.exp(1j * 2 * np.pi * 8.0 * lfp_time)), index=lfp_time)
    cells = pd.DataFrame(
        {mr.CELL: [0], "sort_group_id": 0, "unit_id": [0], "n_spikes_day": 0}
    )
    out = pr.theta_phase_modulation(
        cells, [time[::7]], (*md.DAY, md.EPOCHS[0]), time, speed, theta
    )
    assert out["n_running_bins"].tolist() == [2000]


# --- Theta-phase modulation: the fit -----------------------------------------------

_THETA_FS = 500.0


@pytest.fixture
def theta_time_axis():
    """10-second epoch at 500 Hz."""
    return np.arange(0, 10, 1.0 / _THETA_FS)


@pytest.fixture
def theta_running(theta_time_axis):
    """Still most of the time, running from 4 s to 5 s
    (``immobility.is_running``)."""
    speed = np.ones(len(theta_time_axis)) * 2.0
    speed[2000:2500] = 10.0
    return pd.Series(is_running(speed), index=theta_time_axis)


@pytest.fixture
def theta_phase(theta_time_axis):
    """Synthetic theta phase: 8 Hz oscillation."""
    phase = np.mod(2 * np.pi * 8 * theta_time_axis, 2 * np.pi) - np.pi
    return pd.Series(phase, index=theta_time_axis)


@pytest.fixture
def theta_spike_count(theta_time_axis):
    """A Poisson spike train at ~5 Hz, binned on the time axis."""
    from continuum_swr_replay.intervals import get_spikecount_per_time_bin

    rng = np.random.default_rng(42)
    dt = np.median(np.diff(theta_time_axis))
    spikes = theta_time_axis[rng.random(len(theta_time_axis)) < 5.0 * dt]
    return get_spikecount_per_time_bin(spikes, theta_time_axis)


class TestFitThetaModulation:
    def test_returns_a_depth_and_a_phase(
        self, theta_phase, theta_running, theta_spike_count
    ):
        mod, phase = pr.fit_theta_modulation(
            theta_phase,
            theta_running,
            theta_spike_count,
        )
        assert mod >= 0
        assert -np.pi <= phase <= np.pi

    def test_unmodulated_neuron_has_low_modulation(
        self, theta_running, theta_time_axis
    ):
        """A neuron with uniform firing should show weak theta modulation."""
        rng = np.random.default_rng(123)
        # Constant rate, no theta modulation
        spike_count = rng.poisson(0.01, len(theta_time_axis))
        theta_phase = pd.Series(
            np.mod(2 * np.pi * 8 * theta_time_axis, 2 * np.pi) - np.pi,
            index=theta_time_axis,
        )

        mod, phase = pr.fit_theta_modulation(
            theta_phase,
            theta_running,
            spike_count,
        )
        # A function returning a constant 0 would pass ``mod < 0.5`` on its
        # own, so require a usable preferred phase beside the modest depth.
        assert mod < 0.5, f"mod={mod:.3f}"
        assert np.isfinite(phase)

    def test_the_regularized_theta_fit_is_statsmodels(
        self, theta_phase, theta_running, theta_spike_count
    ):
        """``theta_mod`` comes from the elastic net.

        statsmodels' ``fit_regularized(alpha=1e-20, L1_wt=0)`` lands ~1e-4 from
        the unregularized MLE, so substituting one for the other would move a
        shipped column. No hypothesis test is taken off it, so the depth and
        phase come from this estimator alone.
        """
        import statsmodels.api as sm

        modulation, preferred_phase = pr.fit_theta_modulation(
            theta_phase, theta_running, theta_spike_count
        )
        joint_mask, design = pr.build_theta_design(theta_phase, theta_running)
        regularized = sm.GLM(
            theta_spike_count[joint_mask], design, family=sm.families.Poisson()
        ).fit_regularized(alpha=1e-20, L1_wt=0.0)

        assert modulation == pytest.approx(
            np.hypot(regularized.params[1], regularized.params[2])
        )
        assert preferred_phase == pytest.approx(
            np.arctan2(regularized.params[2], regularized.params[1])
        )


# --- Theta-phase modulation: the nearest-sample reindex ----------------------------


class TestReindexByTolerance:
    """Test tolerance parameter in reindex_by."""

    def test_reindex_without_tolerance_matches_distant_points(self):
        """Without tolerance, nearest neighbor matches even distant points."""
        data = pd.Series([1.0, 2.0, 3.0], index=[0.0, 1.0, 2.0])
        new_index = pd.Index([0.5, 1.5, 5.0])  # 5.0 is far from any point

        # Suppress expected warning for this test
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            result = pr.reindex_by(data, new_index, tolerance=None)

        assert len(result) == 3
        # All values should be present (5.0 matches to 2.0)
        assert not np.isnan(result.iloc[2]), (
            "Without tolerance, distant point should match"
        )

    def test_reindex_with_tolerance_rejects_distant_points(self):
        """With tolerance, distant points should become NaN."""
        data = pd.Series([1.0, 2.0, 3.0], index=[0.0, 1.0, 2.0])
        # Use unambiguous distances: 0.1 from 0.0, 1.1 from 1.0, 5.0 is far from all
        new_index = pd.Index([0.1, 1.1, 5.0])

        result = pr.reindex_by(data, new_index, tolerance=0.5)

        assert len(result) == 3
        # Close points should match (0.1 -> 0.0, 1.1 -> 1.0)
        assert result.iloc[0] == 1.0, "0.1 should match to 0.0 (distance 0.1)"
        assert result.iloc[1] == 2.0, "1.1 should match to 1.0 (distance 0.1)"
        # Distant point should be NaN
        assert np.isnan(result.iloc[2]), (
            "5.0 should be NaN (distance 3.0 > tolerance 0.5)"
        )

    def test_reindex_tolerance_exact_match(self):
        """Exact matches should always work regardless of tolerance."""
        data = pd.Series([10.0, 20.0, 30.0], index=[0.0, 1.0, 2.0])
        new_index = pd.Index([0.0, 1.0, 2.0])  # Exact matches

        result = pr.reindex_by(data, new_index, tolerance=0.001)

        np.testing.assert_array_equal(result.values, [10.0, 20.0, 30.0])

    def test_reindex_tolerance_with_dataframe(self):
        """Tolerance should work with DataFrames too."""
        data = pd.DataFrame(
            {
                "a": [1.0, 2.0, 3.0],
                "b": [10.0, 20.0, 30.0],
            },
            index=[0.0, 1.0, 2.0],
        )
        new_index = pd.Index([0.1, 0.9, 5.0])

        result = pr.reindex_by(data, new_index, tolerance=0.2)

        assert result.shape == (3, 2)
        # Close points match
        assert result.iloc[0]["a"] == 1.0
        assert result.iloc[1]["a"] == 2.0
        # Distant point is NaN
        assert np.isnan(result.iloc[2]["a"])
        assert np.isnan(result.iloc[2]["b"])

    def test_reindex_tolerance_zero_rejects_all_non_exact(self):
        """Zero tolerance should only allow exact matches."""
        data = pd.Series([1.0, 2.0, 3.0], index=[0.0, 1.0, 2.0])
        new_index = pd.Index([0.0001, 1.0, 2.0001])

        result = pr.reindex_by(data, new_index, tolerance=0.0)

        assert np.isnan(result.iloc[0]), "0.0001 should be NaN (not exact match)"
        assert result.iloc[1] == 2.0, "1.0 should match exactly"
        assert np.isnan(result.iloc[2]), "2.0001 should be NaN (not exact match)"

    def test_reindex_preserves_column_order(self):
        """DataFrame columns should be preserved after reindexing."""
        data = pd.DataFrame(
            {
                "col_z": [1.0, 2.0],
                "col_a": [3.0, 4.0],
                "col_m": [5.0, 6.0],
            },
            index=[0.0, 1.0],
        )
        new_index = pd.Index([0.5])

        result = pr.reindex_by(data, new_index, tolerance=0.6)

        assert list(result.columns) == ["col_z", "col_a", "col_m"]

    def test_reindex_empty_input(self):
        """Empty input should return empty output."""
        data = pd.Series([], dtype=float)
        new_index = pd.Index([0.0, 1.0])

        result = pr.reindex_by(data, new_index, tolerance=0.1)

        assert len(result) == 2
        assert np.all(np.isnan(result))

    def test_reindex_typical_neuroscience_use_case(self):
        """Test typical use case: resampling spike counts to position time.

        Spike counts live at well-separated times; the position grid
        samples some bins close to a spike, others far from any
        spike. Tolerance ``0.5`` s. The fixture is chosen so all
        nearest-neighbor distances are unambiguously above or below
        tolerance — the close→match, far→NaN contract holds without
        depending on float roundoff at the tolerance boundary.

            position_time | nearest spike (dist) | value
            ------------- | --------------------- | -----
            0.0           | 0.0 (exact)           | 1.0
            1.0           | 1.2 (0.2 ≤ tol)       | 4.0
            2.0           | 2.3 (0.3 ≤ tol)       | 9.0
            3.0           | 2.3 (0.7 > tol)       | NaN
            4.0           | 4.4 (0.4 ≤ tol)       | 16.0
            5.0           | 4.4 (0.6 > tol)       | NaN
            6.0           | 6.1 (0.1 ≤ tol)       | 36.0

        Pinning the full expected vector catches:
        - A regression that drops the ``<=`` boundary (tolerance
          becomes strict ``<``): row at distance exactly ``tol``
          would flip to NaN, but no row here sits at the boundary,
          so the test stays robust to that detail.
        - A regression that loosens the comparator (``<=`` ->
          ``<= 1.5*tol``): distant rows (3.0, 5.0) would stop being
          NaN.
        - A regression that swaps tie-break direction in
          ``method='nearest'`` for asymmetric-distance bins: would
          shift values across rows.
        """
        spike_counts = pd.Series(
            [1.0, 4.0, 9.0, 16.0, 36.0],
            index=[0.0, 1.2, 2.3, 4.4, 6.1],
        )
        position_time = pd.Index(np.arange(0.0, 7.0, 1.0))

        result = pr.reindex_by(spike_counts, position_time, tolerance=0.5)

        assert len(result) == len(position_time)
        expected = np.array([1.0, 4.0, 9.0, np.nan, 16.0, np.nan, 36.0])
        np.testing.assert_array_equal(result.to_numpy(), expected)

    def test_reindex_without_tolerance_raises_warning(self):
        """Calling with tolerance=None should raise a UserWarning."""
        data = pd.Series([1.0, 2.0, 3.0], index=[0.0, 1.0, 2.0])
        new_index = pd.Index([0.5, 1.5, 2.5])

        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            pr.reindex_by(data, new_index, tolerance=None)

            assert len(w) == 1
            assert issubclass(w[0].category, UserWarning)
            assert "tolerance=None" in str(w[0].message)
            assert "arbitrarily distant" in str(w[0].message)

    def test_reindex_with_tolerance_no_warning(self):
        """Calling with explicit tolerance should not raise a warning."""
        data = pd.Series([1.0, 2.0, 3.0], index=[0.0, 1.0, 2.0])
        new_index = pd.Index([0.5, 1.5, 2.5])

        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            pr.reindex_by(data, new_index, tolerance=0.5)

            # Filter out any unrelated warnings
            tolerance_warnings = [
                warning for warning in w if "tolerance=None" in str(warning.message)
            ]
            assert len(tolerance_warnings) == 0
