"""The observed firing around events and matched control windows, and the
theta-phase modulation, on synthetic days."""

from __future__ import annotations

import dataclasses

import numpy as np
import pandas as pd
import pytest

from continuum_swr_replay.analysis.replay_models import series_form as sf
from continuum_swr_replay.analysis.replay_models.mpfc import mpfc_rows as mr
from continuum_swr_replay.analysis.replay_models.mpfc import mpfc_series as ms
from continuum_swr_replay.analysis.replay_models.mpfc import (
    mpfc_series_simulation as sim,
)
from continuum_swr_replay.analysis.replay_models.mpfc import (
    mpfc_series_statistics as mst,
)
from continuum_swr_replay.analysis.replay_models.mpfc import plain_responses as pr

from . import mpfc_days as md

H = ms.KERNEL_HALF_WIDTH_S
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
            e.assign(_set=name, _start=e[ms.KernelTerm(name).start_column])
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
        [[-H], (ms.KERNEL_GRID_S[:-1] + ms.KERNEL_GRID_S[1:]) / 2, [H]]
    )
    center = (day.rows["bin_start_s"] + day.rows["bin_end_s"]).to_numpy() / 2
    for cell in (0, 1):
        spikes = np.zeros(ms.KERNEL_GRID_S.size)
        pairs = np.zeros(ms.KERNEL_GRID_S.size)
        n_events = np.zeros(ms.KERNEL_GRID_S.size)
        for t in day.events["E_swr"]["event_start_s"]:
            seen = np.zeros(ms.KERNEL_GRID_S.size, dtype=bool)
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
    assert len(mine) == ms.KERNEL_GRID_S.size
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
