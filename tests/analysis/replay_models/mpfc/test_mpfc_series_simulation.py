"""The mPFC series' simulated response: the forward draw, the scenarios'
common random numbers and the truth of every reading, on synthetic days."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
from scipy.stats import poisson

from continuum_swr_replay.analysis.replay_models import series_form as sf
from continuum_swr_replay.analysis.replay_models.mpfc import mpfc_rows as mr
from continuum_swr_replay.analysis.replay_models.mpfc import mpfc_series as ms
from continuum_swr_replay.analysis.replay_models.mpfc import (
    mpfc_series_simulation as sim,
)
from tests.analysis.replay_models.mpfc import mpfc_days as md

#: Cells with no base, no own history and a known rate.
QUIET = sim.Nuisance(
    median_rate_hz=20.0,
    rate_log_sd=0.0,
    epoch_log_sd=0.0,
    own_history=None,
    visit_sd=dict.fromkeys(("arrival", "rew", "reward_curve", "leaving", "well"), 0.0),
)


@pytest.fixture(scope="module")
def day() -> mr.DayRows:
    return md.day_rows(0, n_visits=12, n_cells=6)


# --- The draw ---------------------------------------------------------------------------


def test_the_quantile_is_the_poisson_quantile():
    rng = np.random.default_rng(0)
    u = rng.random(20000)
    mu = np.exp(rng.uniform(np.log(1e-4), np.log(3.0), u.size))
    np.testing.assert_array_equal(
        sim.poisson_quantile(u, mu), poisson.ppf(u, mu).astype(np.int64)
    )


def test_with_no_own_history_the_draw_is_the_quantile_of_the_cells_stream(day):
    drawn = sim.draw_response(
        day, "swr_only", seed=3, nuisance=sim.Nuisance(own_history=None)
    )
    eta = sim.log_rate_without_history(day, drawn.planted)
    u = np.column_stack(
        [
            sim.spike_uniforms(3, md.DAY, int(c), len(day.rows))
            for c in drawn.planted.cell_ids
        ]
    )
    independent = poisson.ppf(u, np.exp(eta))
    np.testing.assert_array_equal(drawn.day.counts, independent)
    # the forward scan with a zero own history gives the same counts
    lags, new_piece = sim.own_history_lags(day.rows)
    np.testing.assert_array_equal(
        sim.forward_counts(eta, u, new_piece, np.zeros(lags.size)), independent
    )


def test_the_bernoulli_count_is_the_poisson_count_capped_at_one(day):
    nuisance = sim.Nuisance(own_history=None, median_rate_hz=80.0)
    p = sim.draw_response(day, "every_effect", seed=5, nuisance=nuisance)
    b = sim.draw_response(
        day, "every_effect", seed=5, nuisance=nuisance, likelihood="bernoulli"
    )
    assert (p.day.counts > 1).any()
    np.testing.assert_array_equal(b.day.counts, np.minimum(p.day.counts, 1))


def test_a_hard_refractory_period_leaves_no_two_spikes_closer_than_it(day):
    hard = sim.OwnHistoryShape(refractory_size=0.0, hard_refractory_s=0.006)
    drawn = sim.draw_response(
        day,
        "nothing",
        seed=7,
        nuisance=sim.Nuisance(own_history=hard, median_rate_hz=100.0, rate_log_sd=0.3),
        likelihood="bernoulli",
    )
    _, new_piece = sim.own_history_lags(day.rows)
    piece = np.cumsum(new_piece)
    n_close = 0
    for b in range(drawn.day.counts.shape[1]):
        spikes = np.flatnonzero(drawn.day.counts[:, b])
        same_piece = piece[spikes[1:]] == piece[spikes[:-1]]
        gaps = np.diff(spikes)[same_piece] * md.STEP
        n_close += int((gaps <= 0.006 + 1e-9).sum())
        assert gaps.size > 100
    assert n_close == 0
    # without it, at 100 Hz, such pairs occur
    free = sim.draw_response(
        day,
        "nothing",
        seed=7,
        nuisance=sim.Nuisance(own_history=None, median_rate_hz=100.0, rate_log_sd=0.3),
        likelihood="bernoulli",
    )
    spikes = np.flatnonzero(free.day.counts[:, 0])
    assert (np.diff(spikes) * md.STEP <= 0.006 + 1e-9).sum() > 10


def test_the_own_history_the_draw_used_is_the_models_own_columns(day):
    basis, Z, _ = ms.own_basis()
    theta = np.linspace(-2.0, 1.0, Z.shape[1])

    def in_basis(lag: np.ndarray) -> np.ndarray:
        return basis.design(np.log(lag + ms.OWN_AXIS_CONSTANT_S)) @ Z @ theta

    drawn = sim.draw_response(
        day,
        "nothing",
        seed=9,
        nuisance=sim.Nuisance(own_history=in_basis, median_rate_hz=30.0),
        return_history=True,
    )
    own = ms.OwnHistory(day.rows, drawn.day.counts)
    assert drawn.day.counts.sum() > 1000
    for b in range(drawn.day.counts.shape[1]):
        np.testing.assert_allclose(
            own.columns(b) @ theta, drawn.own_history[:, b], atol=1e-9
        )


def test_the_rate_around_events_is_the_planted_response():
    day = md.day_rows(1, n_visits=400, visit_s=1.0, events_per_visit=1, n_cells=8)
    scenario = sim.Scenario("test", "test", (sim.PlantedResponse("E_swr"),))
    nuisance = replace(QUIET, share_responding=1.0)
    drawn = sim.draw_response(day, scenario, seed=11, nuisance=nuisance)
    bumps = drawn.planted.responses[scenario.responses[0]]
    rows = day.rows
    center = ((rows["bin_start_s"] + rows["bin_end_s"]) / 2).to_numpy()
    base = np.log(20.0 * md.STEP)
    # the lag of each row from the one SWR event of its visit (one event per
    # visit: no two responses overlap)
    events = day.events["E_swr"]
    start = events.set_index(["epoch", sf.UNIT])["event_start_s"]
    keyed = pd.MultiIndex.from_frame(rows[["epoch", sf.UNIT]])
    lag = center - start.reindex(keyed).to_numpy()
    edges = np.arange(-0.25, 0.2501, 0.02)
    which = np.digitize(lag, edges) - 1
    inside = (which >= 0) & (which < edges.size - 1) & (np.abs(lag) < 0.25)
    power = []
    for b in range(drawn.day.counts.shape[1]):
        f = bumps(lag[inside], np.array([b]))[:, 0]
        expected = np.bincount(
            which[inside], weights=np.exp(base + f), minlength=edges.size - 1
        )
        observed = np.bincount(
            which[inside],
            weights=drawn.day.counts[inside, b],
            minlength=edges.size - 1,
        )
        z = (observed - expected) / np.sqrt(expected)
        assert np.all(np.abs(z) < 4.5), (b, z)
        # the planted response is large against the count's noise
        flat = np.bincount(which[inside], minlength=edges.size - 1) * np.exp(base)
        power.append(np.max(np.abs(expected - flat) / np.sqrt(flat)))
    # for every cell with a response of 0.4 or more at its peak
    large = np.abs(bumps.size) >= 0.4
    assert large.sum() >= 3
    assert np.min(np.asarray(power)[large]) > 5


def _brute(day, events, start, weights, f) -> np.ndarray:
    """``sum_e w_e f(center - start_e)`` over the events of the row's epoch
    within 250 ms of its center, by a loop over the events."""
    rows = day.rows
    center = ((rows["bin_start_s"] + rows["bin_end_s"]) / 2).to_numpy()
    epoch = rows["epoch"].to_numpy()
    out = np.zeros(len(rows))
    for e, w in zip(events.itertuples(index=False), weights, strict=True):
        t = getattr(e, start)
        if np.isfinite(t) and np.isfinite(w):
            near = (epoch == e.epoch) & (np.abs(center - t) < 0.25)
            out[near] += w * f(center[near] - t)
    return out


def test_the_planted_events_and_lags_are_those_of_the_models_kernel(day):
    swr_at_lfp = sim.PlantedResponse("E_swr@lfp")
    swr_cur = sim.PlantedResponse("E_swr", "cur")
    scenario = sim.Scenario("test", "test", (swr_at_lfp, swr_cur))
    planted = sim.plant_day(
        day, scenario, seed=1, nuisance=replace(QUIET, share_responding=1.0)
    )
    eta = sim.log_rate_without_history(day, planted) - np.log(20.0 * md.STEP)
    events = day.events["E_swr"]
    cur = events["cur"].to_numpy(dtype=float)
    assert planted.weight_means[swr_cur] == pytest.approx(cur.mean())
    for b in range(eta.shape[1]):
        expected = _brute(
            day,
            events,
            "lfp_start_s",
            np.ones(len(events)),
            lambda lag, b=b: planted.responses[swr_at_lfp](lag, [b])[:, 0],
        ) + _brute(
            day,
            events,
            "event_start_s",
            cur - cur.mean(),
            lambda lag, b=b: planted.responses[swr_cur](lag, [b])[:, 0],
        )
        np.testing.assert_allclose(eta[:, b], expected, atol=1e-10)
    # a response in the kernel's basis is the kernel's columns times its
    # coefficients
    basis, Z, _ = ms.kernel_basis()
    theta = np.linspace(-1.0, 1.0, Z.shape[1])
    columns = ms.kernel_columns(day.rows, events, ms.KernelTerm("E_swr", "cur"))
    np.testing.assert_allclose(
        columns.values @ theta,
        _brute(
            day,
            events,
            "event_start_s",
            cur - cur.mean(),
            lambda lag: basis.design(lag) @ Z @ theta,
        ),
        atol=1e-10,
    )


def test_a_weighted_response_is_centered_as_the_model_centers_its_kernel(day):
    """The planted centering is the model's (``mpfc_series.centered_weights``
    on the rows the fit keeps): with half of ``E_swr``'s events out of reach
    of every row, the planted mean is the mean over the events that reach a
    row, the kernel's ``weight_mean``, not the mean over every event."""
    events = dict(day.events)
    gaps = events["E_swr"].copy()
    gaps["event_start_s"] += 1.5  # in the 3 s between visits of 1.2 s
    gaps["cur"] = 2.0
    events["E_swr"] = pd.concat([events["E_swr"], gaps], ignore_index=True)
    far = mr.DayRows(cells=day.cells, rows=day.rows, counts=day.counts, events=events)
    response = sim.PlantedResponse("E_swr", "cur")
    planted = sim.plant_day(
        far, sim.Scenario("test", "test", (response,)), seed=1, nuisance=QUIET
    )
    kernel = ms.prepare_day(far).kernel(response.term)
    assert kernel.counts["n_reaching_a_row"] == len(day.events["E_swr"])
    assert planted.weight_means[response] == pytest.approx(kernel.counts["weight_mean"])
    assert planted.weight_means[response] == pytest.approx(
        day.events["E_swr"]["cur"].mean()
    )


def test_the_truth_is_planted_through_the_models_pairs_and_weights(day, monkeypatch):
    """The simulation reads the model's own rules (``kernel_pairs``,
    ``centered_weights``), not copies of them."""
    called = {"kernel_pairs": 0, "centered_weights": 0}
    for name in called:
        real = getattr(ms, name)

        def spy(*args, real=real, name=name, **kwargs):
            called[name] += 1
            return real(*args, **kwargs)

        monkeypatch.setattr(ms, name, spy)
    response = sim.PlantedResponse("E_swr", "cur")
    planted = sim.plant_day(
        day, sim.Scenario("test", "test", (response,)), seed=1, nuisance=QUIET
    )
    sim.log_rate_without_history(day, planted)
    assert called["kernel_pairs"] >= 1
    assert called["centered_weights"] >= 1


# --- The scenarios ------------------------------------------------------------------


def test_scenarios_share_every_draw_where_their_rates_agree(day):
    a = sim.draw_response(day, "nothing", seed=13, return_history=True)
    b = sim.draw_response(day, "swr_only", seed=13, return_history=True)
    # the base is the same draw in both
    for name, values in a.planted.visit.items():
        np.testing.assert_array_equal(values, b.planted.visit[name])
    np.testing.assert_array_equal(a.planted.log_rate_hz, b.planted.log_rate_hz)
    rate_a = sim.log_rate_without_history(day, a.planted) + a.own_history
    rate_b = sim.log_rate_without_history(day, b.planted) + b.own_history
    agree = rate_a == rate_b
    assert agree.mean() > 0.3 and (~agree).any()
    np.testing.assert_array_equal(a.day.counts[agree], b.day.counts[agree])
    assert (a.day.counts[~agree] != b.day.counts[~agree]).any()
    # a response planted in two scenarios is the same draw in both
    every = sim.plant_day(day, "every_effect", seed=13)
    swr = sim.PlantedResponse("E_swr")
    np.testing.assert_array_equal(
        every.responses[swr].size, b.planted.responses[swr].size
    )


@pytest.mark.parametrize("name", list(sim.SCENARIOS))
def test_each_scenario_is_drawn_with_a_truth(day, name):
    drawn = sim.draw_response(day, name, seed=2)
    assert drawn.day.counts.shape == (len(day.rows), len(day.cells))
    assert drawn.n_at_max_count == 0
    truth = sim.truth_table(drawn.day, drawn.planted, models=["Q-kinds"]).readings
    assert set(truth["scenario"]) == {name}
    assert sim.SCENARIOS[name].tests and sim.SCENARIOS[name].failure


# --- The truth ------------------------------------------------------------------------


def _truth_of(table: pd.DataFrame, model: str, term: str) -> pd.DataFrame:
    return table[(table["model"] == model) & (table["term"] == term)]


def test_lfp_truth_and_nonlocal_truth_plant_the_same_cells_responses(day):
    """The assessment review's F9: the two scenarios drew their responders
    from different streams, so different cells responded in each. They are
    paired mirrors now: the same cells respond, with the same sign, size,
    peak and width, on the LFP's SWRs in one and on the non-local events in
    the other."""
    lfp = sim.plant_day(day, "lfp_truth", seed=4).responses
    nonlocal_ = sim.plant_day(day, "nonlocal_truth", seed=4).responses
    (on_lfp,) = lfp.values()
    (on_nonlocal,) = nonlocal_.values()
    for field in ("size", "peak_s", "width_s"):
        np.testing.assert_array_equal(
            getattr(on_lfp, field), getattr(on_nonlocal, field)
        )
    assert (on_lfp.size != 0).any()


def test_a_response_on_a_set_the_model_lacks_has_no_truth(day):
    for scenario, model, term, has in (
        ("nonlocal_truth", "Q-lfp", "k(E_lfp)", False),
        ("nonlocal_truth", "Q-kinds", "k(E_swr)", True),
        ("nonlocal_truth", "Q-lfp-start", "k(E_noswr)", False),
        ("lfp_truth", "Q-lfp", "k(E_lfp)", True),
        ("lfp_truth", "Q-event", "k(E_nonlocal)", False),
        ("lfp_truth", "Q-kinds", "k(E_swr)", False),
        ("lfp_truth", "Q-kinds", "k(E_noswr)", True),
        ("lfp_truth", "Q-control", "k(E_lfp)", True),
        ("lfp_truth", "Q-lfp-only", "k(E_lfp_only)", False),
    ):
        planted = sim.plant_day(day, scenario, seed=4)
        table = sim.truth_table(day, planted, models=[model]).readings
        part = _truth_of(table, model, term)
        assert len(part) == len(day.cells) * ms.KERNEL_GRID_S.size
        if has:
            assert (part["why_no_truth"] == "").all(), (scenario, model, term)
            assert part["truth"].notna().all()
        else:
            assert part["truth"].isna().all(), (scenario, model, term)
            assert part["why_no_truth"].str.startswith("no truth").all()
    planted = sim.plant_day(day, "nonlocal_truth", seed=4)
    table = sim.truth_table(day, planted, models=["Q-kinds"]).readings
    response = planted.responses[sim.PlantedResponse("E_nonlocal")]
    for term in ("k(E_swr)", "k(E_noswr)"):
        values = _truth_of(table, "Q-kinds", term)["truth"].to_numpy()
        np.testing.assert_allclose(
            values.reshape(len(day.cells), -1), response(ms.KERNEL_GRID_S).T
        )
    lfp = sim.plant_day(day, "lfp_truth", seed=4)
    noswr = _truth_of(
        sim.truth_table(day, lfp, models=["Q-kinds"]).readings, "Q-kinds", "k(E_noswr)"
    )
    assert (noswr["truth"] == 0).all()


def test_the_truth_has_a_row_for_every_reading_of_every_model():
    """Every reading of a fit of each model (held penalties) has a truth row,
    with a value or the reason why not; the truth has no row without one."""
    raw = md.day_rows(5, n_visits=10, epochs=("02_r1",), n_cells=2)
    drawn = sim.draw_response(raw, "every_effect", seed=1)
    prepared = ms.prepare_day(drawn.day)
    table = sim.truth_table(drawn.day, drawn.planted).readings
    for name in [*ms.MODELS, *ms.VARIANTS]:
        design = ms.build_day_design(name, prepared)
        held = {
            n: 5.0
            for n, h in zip(design.block_names, design.held, strict=True)
            if not h
        }
        fit = ms.fit_day(name, prepared, log_penalties=held)
        model = fit.model
        readings = [ms.kernel_curves(fit), ms.clock_curves(fit)]
        if ms.OWN_KEY in model.terms:
            readings.append(ms.own_history_curves(fit))
        if {ms.kernel_key("E_swr"), ms.kernel_key("E_noswr")} <= set(model.terms):
            readings.append(ms.kernel_difference_curves(fit))
        frames = [
            r.assign(point=r["lag_s"] if "lag_s" in r else r["point"])
            for r in readings
            if len(r)
        ]
        simple = ms.simple_values(fit)
        if len(simple):
            frames.append(
                simple.rename(columns={"estimand_id": "term"}).assign(point=np.nan)
            )
        key = [mr.CELL, "term", "point"]
        truth = table[table["model"] == name][
            [mr.CELL, "term", "point", "truth", "why_no_truth"]
        ]
        if not frames:  # B0: no reading
            assert truth.empty, name
            continue
        got = pd.concat(frames, ignore_index=True)[key]
        got["point"] = got["point"].round(9)
        truth = truth.assign(point=truth["point"].round(9))
        joined = got.merge(truth, on=key, how="outer", indicator=True)
        assert (joined["_merge"] == "both").all(), (
            name,
            joined[joined["_merge"] != "both"].head(),
        )
        assert (joined["truth"].notna() | (joined["why_no_truth"] != "")).all(), name


def test_the_true_model_recovers_the_planted_kernel_for_most_cells():
    """One seeded check: on a drawn day of 20 cells that all respond to SWR
    events, with no base and no own history planted, Q-kinds on the session
    base is the true model (it holds every planted term).

    Measured on this seed (reported, not asserted; knots every 25 ms, each
    cell's own smoothness, 2026-12-02): the simultaneous band holds the
    whole planted SWR curve for 7 of the 20 cells (0.35), and the band of
    the kernel with nothing planted holds zero for all 20. The default bumps
    are 15 to 40 ms wide, and the penalized kernel shrinks their peaks
    (``docs/mpfc_series.md``, "Each cell's own smoothness against the pooled
    choice"). Asserted: the band of the kernel with nothing planted holds
    zero, and the sign at the planted peak."""
    raw = md.day_rows(21, n_visits=20, visit_s=1.0, events_per_visit=4, n_cells=20)
    nuisance = replace(
        QUIET, median_rate_hz=15.0, rate_log_sd=0.5, share_responding=1.0
    )
    drawn = sim.draw_response(raw, "swr_only", seed=21, nuisance=nuisance)
    model = "Q-kinds on B0"
    truth = sim.truth_table(drawn.day, drawn.planted, models=[model]).readings
    assert truth["specified"].all()
    fit = ms.fit_day(model, ms.prepare_day(drawn.day))
    assert fit.kept.all()
    curves = ms.kernel_curves(fit)
    joined = curves.merge(
        truth[[mr.CELL, "term", "point", "truth"]].rename(columns={"point": "lag_s"}),
        on=[mr.CELL, "term", "lag_s"],
        validate="one_to_one",
    )
    assert len(joined) == len(curves)
    inside = (joined["low"] <= joined["truth"]) & (joined["truth"] <= joined["high"])
    covered = inside.groupby([joined["term"], joined[mr.CELL]]).all()
    share = covered.groupby(level=0).mean()
    print("whole-curve coverage of the simultaneous band:", share.to_dict())
    assert share["k(E_noswr)"] >= 0.8
    swr = joined[joined["term"] == "k(E_swr)"]
    at_peak = swr.loc[swr["truth"].abs().groupby(swr[mr.CELL]).idxmax()]
    same_sign = np.sign(at_peak["estimate"]) == np.sign(at_peak["truth"])
    assert same_sign.mean() >= 0.8
