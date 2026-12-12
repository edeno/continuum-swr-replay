"""The mPFC series' simulated response: the forward draw, the scenarios'
common random numbers and the truth of every reading, on synthetic days."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
from scipy.stats import poisson

from continuum_swr_replay.analysis.replay_models import series_form as sf
from continuum_swr_replay.analysis.replay_models.mpfc import design as mpfc_design
from continuum_swr_replay.analysis.replay_models.mpfc import fit as mpfc_fit
from continuum_swr_replay.analysis.replay_models.mpfc import models as mpfc_models
from continuum_swr_replay.analysis.replay_models.mpfc import readings as mpfc_readings
from continuum_swr_replay.analysis.replay_models.mpfc import rows as mr
from continuum_swr_replay.analysis.replay_models.mpfc import (
    simulation as sim,
)
from continuum_swr_replay.analysis.replay_models.mpfc import (
    summaries as mpfc_summaries,
)
from continuum_swr_replay.analysis.replay_models.mpfc.validation import (
    synthetic_days as md,
)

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
    # the rows' counts are the quantiles of the rows' stream (as before the
    # lead-in was drawn: it has a stream of its own), the lead-in's of its own
    np.testing.assert_array_equal(drawn.day.counts, independent)
    support = sim.history_support(day)
    u_lead = np.column_stack(
        [
            sim.lead_in_uniforms(3, md.DAY, int(c), len(day.lead_in))
            for c in drawn.planted.cell_ids
        ]
    )
    rate = np.exp(
        support.lead_in_offset[:, None]
        + drawn.planted.log_rate_hz[:, support.lead_in_epoch].T
    )
    np.testing.assert_array_equal(drawn.day.lead_in_counts, poisson.ppf(u_lead, rate))
    # the forward scan with a zero own history gives the same counts
    support = sim.history_support(day)
    new_run = support.new_run[support.row_position]
    np.testing.assert_array_equal(
        sim.forward_counts(eta, u, new_run, np.zeros(support.lags.size)), independent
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
    # over the history support (the rows and the lead-in bins), in each run
    support = sim.history_support(day)
    run = np.cumsum(support.new_run)
    n_close = 0
    for b in range(drawn.day.counts.shape[1]):
        y = np.zeros(support.n_support, dtype=np.uint8)
        y[support.row_position] = drawn.day.counts[:, b]
        y[support.lead_in_position] = drawn.day.lead_in_counts[:, b]
        spikes = np.flatnonzero(y)
        same_run = run[spikes[1:]] == run[spikes[:-1]]
        gaps = np.diff(spikes)[same_run] * md.STEP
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
    basis, Z, _ = mpfc_models.own_basis()
    theta = np.linspace(-2.0, 1.0, Z.shape[1])

    def in_basis(lag: np.ndarray) -> np.ndarray:
        return basis.design(np.log(lag + mpfc_models.OWN_AXIS_CONSTANT_S)) @ Z @ theta

    drawn = sim.draw_response(
        day,
        "nothing",
        seed=9,
        nuisance=sim.Nuisance(own_history=in_basis, median_rate_hz=30.0),
        return_history=True,
    )
    own = mpfc_design.OwnHistory(
        day.rows, drawn.day.counts, day.lead_in, drawn.day.lead_in_counts
    )
    assert drawn.day.lead_in_counts.sum() > 100
    assert drawn.day.counts.sum() > 1000
    for b in range(drawn.day.counts.shape[1]):
        np.testing.assert_allclose(
            own.columns(b) @ theta, drawn.own_history[:, b], atol=1e-9
        )


def _reference_draw(day, planted, b: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """One cell's draw in plain NumPy, bin by bin over the epoch's bins in
    time order (the rows and the lead-in bins): the planted log rate without
    the own history (the rows': ``log_rate_without_history``; a lead-in
    bin's: its length and the epoch's rate), plus ``h(k STEP)`` for each
    spike ``k`` = 1 to 75 bins before in the same epoch, at the cell's two
    streams' uniforms; returns its counts on the rows and the lead-in bins."""
    cell = int(planted.cell_ids[b])
    sessions = planted.sessions
    eta_rows = sim.log_rate_without_history(day, planted, [b])[:, 0]
    u_rows = sim.spike_uniforms(seed, md.DAY, cell, len(day.rows))
    u_lead = sim.lead_in_uniforms(seed, md.DAY, cell, len(day.lead_in))
    bins = []
    for j, r in enumerate(day.rows[["epoch", "bin"]].itertuples(index=False)):
        bins.append((r.epoch, int(r.bin), eta_rows[j], u_rows[j], "row", j))
    for j, r in enumerate(day.lead_in.itertuples(index=False)):
        e = sessions.index((r.animal, r.session_date, r.epoch))
        eta = np.log(r.bin_end_s - r.bin_start_s) + planted.log_rate_hz[b, e]
        bins.append((r.epoch, int(r.bin), eta, u_lead[j], "lead", j))
    order = {key[2]: i for i, key in enumerate(sessions)}
    bins.sort(key=lambda x: (order[x[0]], x[1]))
    h = planted.own_history(np.arange(1, 76) * md.STEP)
    drawn: dict[tuple, int] = {}
    rows = np.zeros(len(day.rows), dtype=np.int64)
    lead = np.zeros(len(day.lead_in), dtype=np.int64)
    for epoch, t, eta, u, kind, j in bins:
        history = sum(h[k - 1] * drawn.get((epoch, t - k), 0) for k in range(1, 76))
        y = int(poisson.ppf(u, np.exp(eta + history)))
        drawn[(epoch, t)] = y
        (rows if kind == "row" else lead)[j] = y
    return rows, lead


def test_the_forward_draw_over_the_support_is_a_plain_draw_bin_by_bin():
    """Test 5 of M22: on a day whose visits are 60 ms apart (each visit's
    lead-in holds the gap and the end of the visit before), the forward draw
    of one cell equals a plain NumPy draw bin by bin, on the rows and on the
    lead-in bins."""
    day = md.close_visits(
        md.day_rows(3, n_visits=6, visit_s=0.4, events_per_visit=2, n_cells=3), 0.06
    )
    nuisance = replace(QUIET, own_history=sim.STRONG_OWN_HISTORY, median_rate_hz=40.0)
    drawn = sim.draw_response(day, "swr_only", seed=4, nuisance=nuisance)
    rows, lead = _reference_draw(day, drawn.planted, 1, seed=4)
    assert rows.sum() > 50 and lead.sum() > 5
    np.testing.assert_array_equal(drawn.day.counts[:, 1], rows)
    np.testing.assert_array_equal(drawn.day.lead_in_counts[:, 1], lead)
    # a cell's draw does not depend on the other cells drawn
    alone = sim.draw_response(
        _with_cells(day, [1]), "swr_only", seed=4, nuisance=nuisance
    )
    np.testing.assert_array_equal(alone.day.counts[:, 0], rows)
    np.testing.assert_array_equal(alone.day.lead_in_counts[:, 0], lead)


def _with_cells(day: mr.DayRows, keep: list[int]) -> mr.DayRows:
    """The day with only the cells at positions ``keep``."""
    return replace(
        day,
        cells=day.cells.iloc[keep].reset_index(drop=True),
        counts=day.counts[:, keep],
        lead_in_counts=day.lead_in_counts[:, keep],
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
    swr_cur = sim.PlantedResponse("E_swr", "current")
    scenario = sim.Scenario("test", "test", (swr_at_lfp, swr_cur))
    planted = sim.plant_day(
        day, scenario, seed=1, nuisance=replace(QUIET, share_responding=1.0)
    )
    eta = sim.log_rate_without_history(day, planted) - np.log(20.0 * md.STEP)
    events = day.events["E_swr"]
    cur = events["current"].to_numpy(dtype=float)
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
    basis, Z, _ = mpfc_models.kernel_basis()
    theta = np.linspace(-1.0, 1.0, Z.shape[1])
    columns = mpfc_design.kernel_columns(
        day.rows, events, mpfc_models.KernelTerm("E_swr", "current")
    )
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
    """The planted centering is the model's (``design.centered_weights``
    on the rows the fit keeps): with half of ``E_swr``'s events out of reach
    of every row, the planted mean is the mean over the events that reach a
    row, the kernel's ``weight_mean``, not the mean over every event."""
    events = dict(day.events)
    gaps = events["E_swr"].copy()
    gaps["event_start_s"] += 1.5  # in the 3 s between visits of 1.2 s
    gaps["current"] = 2.0
    events["E_swr"] = pd.concat([events["E_swr"], gaps], ignore_index=True)
    far = replace(day, events=events)
    response = sim.PlantedResponse("E_swr", "current")
    planted = sim.plant_day(
        far, sim.Scenario("test", "test", (response,)), seed=1, nuisance=QUIET
    )
    kernel = mpfc_design.prepare_day(far).kernel(response.term)
    assert kernel.counts["n_reaching_a_row"] == len(day.events["E_swr"])
    assert planted.weight_means[response] == pytest.approx(kernel.counts["weight_mean"])
    assert planted.weight_means[response] == pytest.approx(
        day.events["E_swr"]["current"].mean()
    )


def test_the_truth_is_planted_through_the_models_pairs_and_weights(day, monkeypatch):
    """The simulation reads the model's own rules (``kernel_pairs``,
    ``centered_weights``), not copies of them."""
    called = {"kernel_pairs": 0, "centered_weights": 0}
    for name in called:
        real = getattr(mpfc_design, name)

        def spy(*args, real=real, name=name, **kwargs):
            called[name] += 1
            return real(*args, **kwargs)

        monkeypatch.setattr(mpfc_design, name, spy)
    response = sim.PlantedResponse("E_swr", "current")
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
        assert len(part) == len(day.cells) * mpfc_models.KERNEL_GRID_S.size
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
            values.reshape(len(day.cells), -1), response(mpfc_models.KERNEL_GRID_S).T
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
    prepared = mpfc_design.prepare_day(drawn.day)
    table = sim.truth_table(drawn.day, drawn.planted).readings
    for name in [*mpfc_models.MODELS, *mpfc_models.VARIANTS]:
        design = mpfc_design.build_day_design(name, prepared)
        held = {
            n: 5.0
            for n, h in zip(design.block_names, design.held, strict=True)
            if not h
        }
        fit = mpfc_fit.fit_day(name, prepared, log_penalties=held)
        model = fit.model
        readings = [mpfc_readings.kernel_curves(fit), mpfc_readings.clock_curves(fit)]
        if mpfc_models.OWN_KEY in model.terms:
            readings.append(mpfc_readings.own_history_curves(fit))
        if {mpfc_models.kernel_key("E_swr"), mpfc_models.kernel_key("E_noswr")} <= set(
            model.terms
        ):
            readings.append(mpfc_readings.kernel_difference_curves(fit))
        frames = [
            r.assign(point=r["lag_s"] if "lag_s" in r else r["point"])
            for r in readings
            if len(r)
        ]
        simple = mpfc_readings.simple_values(fit)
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
    fit = mpfc_fit.fit_day(model, mpfc_design.prepare_day(drawn.day))
    assert fit.kept.all()
    curves = mpfc_readings.kernel_curves(fit)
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


def test_q_content_recovers_a_near_well_response_and_invents_no_other():
    """One seeded check of the place weights (plan row M36): on a drawn day of
    20 cells that all respond to the share on the arm of the other well of
    the current patch, on both kinds, with no base and no own history
    planted, Q-content on the session base holds every planted term.
    Asserted: the sign at the planted peak of the two ``near_well`` kernels
    for most cells, and the bands of the ``current``, ``near_trunk`` and
    ``far_trunk`` kernels (nothing planted) holding zero for most cells.
    Every event has a near well: no event leaves the ``near_well`` kernels."""
    raw = md.day_rows(23, n_visits=20, visit_s=1.0, events_per_visit=4, n_cells=20)
    assert raw.events["E_swr"]["near_well"].notna().all()
    nuisance = replace(
        QUIET,
        median_rate_hz=15.0,
        rate_log_sd=0.5,
        share_responding=1.0,
        weight_median={**QUIET.weight_median, "near_well": 6.0},
    )
    drawn = sim.draw_response(raw, "near_well_only", seed=23, nuisance=nuisance)
    model = "Q-content on B0"
    truth = sim.truth_table(drawn.day, drawn.planted, models=[model]).readings
    assert truth["specified"].all()
    fit = mpfc_fit.fit_day(model, mpfc_design.prepare_day(drawn.day))
    assert fit.kept.all()
    curves = mpfc_readings.kernel_curves(fit)
    joined = curves.merge(
        truth[[mr.CELL, "term", "point", "truth"]].rename(columns={"point": "lag_s"}),
        on=[mr.CELL, "term", "lag_s"],
        validate="one_to_one",
    )
    assert len(joined) == len(curves)
    inside = (joined["low"] <= 0) & (0 <= joined["high"])
    holds_zero = inside.groupby([joined["term"], joined[mr.CELL]]).all()
    share = holds_zero.groupby(level=0).mean()
    print("share of cells whose band holds zero:", share.to_dict())
    for kind in ("E_swr", "E_noswr"):
        for weight in ("current", "near_trunk", "far_trunk"):
            assert share[f"k({kind}:{weight})"] >= 0.8
        near = joined[joined["term"] == f"k({kind}:near_well)"]
        at_peak = near.loc[near["truth"].abs().groupby(near[mr.CELL]).idxmax()]
        same_sign = np.sign(at_peak["estimate"]) == np.sign(at_peak["truth"])
        print(kind, "near_well: same sign at the planted peak", same_sign.mean())
        assert same_sign.mean() >= 0.8


def test_every_effect_plants_the_five_content_weights_on_both_kinds():
    """``every_effect`` plants every weight of Q-content and the joint model:
    the five content weights (the content series' places against the far
    wells, and the recency of the visited far wells) and reward, on both
    kinds; no ``far_well`` and no ``prev`` weight."""
    planted = {(r.event_set, r.weight) for r in sim.SCENARIOS["every_effect"].responses}
    assert {w for _, w in planted} == {
        None,
        "current",
        "near_well",
        "near_trunk",
        "far_trunk",
        "rec",
        "rew",
    }
    for weight in ("current", "near_well", "near_trunk", "far_trunk", "rec", "rew"):
        for kind in ("E_swr", "E_noswr"):
            assert (kind, weight) in planted
    only = sim.SCENARIOS["recency_only"].responses
    assert {(r.event_set, r.weight) for r in only} == {
        ("E_swr", "rec"),
        ("E_noswr", "rec"),
    }


def test_q_content_recovers_a_recency_response_and_invents_no_other():
    """One seeded check of the recency weight (plan row M44), as the
    near-well check above: 20 cells that all respond to ``rec`` on both
    kinds, no base and no own history planted; Q-content on the session base
    holds every planted term. Asserted: the sign at the planted peak of the
    two ``rec`` kernels for most cells, and the bands of the ``current``,
    ``near_well``, ``near_trunk`` and ``far_trunk`` kernels (nothing planted)
    holding zero for most cells. The events with no visited far well have
    ``rec`` 0 and stay in the kernel."""
    raw = md.day_rows(23, n_visits=20, visit_s=1.0, events_per_visit=4, n_cells=20)
    assert (raw.events["E_swr"]["rec"] == 0).any()
    nuisance = replace(
        QUIET,
        median_rate_hz=15.0,
        rate_log_sd=0.5,
        share_responding=1.0,
        # rec spans about -1.8 to 1.8 here, wider than a share: 6 per unit (the
        # near-well check's) drives a cell's rate past a finite fit
        weight_median={**QUIET.weight_median, "rec": 3.0},
    )
    drawn = sim.draw_response(raw, "recency_only", seed=23, nuisance=nuisance)
    model = "Q-content on B0"
    truth = sim.truth_table(drawn.day, drawn.planted, models=[model]).readings
    assert truth["specified"].all()
    fit = mpfc_fit.fit_day(model, mpfc_design.prepare_day(drawn.day))
    assert fit.kept.all()
    curves = mpfc_readings.kernel_curves(fit)
    joined = curves.merge(
        truth[[mr.CELL, "term", "point", "truth"]].rename(columns={"point": "lag_s"}),
        on=[mr.CELL, "term", "lag_s"],
        validate="one_to_one",
    )
    assert len(joined) == len(curves)
    inside = (joined["low"] <= 0) & (0 <= joined["high"])
    holds_zero = inside.groupby([joined["term"], joined[mr.CELL]]).all()
    share = holds_zero.groupby(level=0).mean()
    print("share of cells whose band holds zero:", share.to_dict())
    for kind in ("E_swr", "E_noswr"):
        for weight in ("current", "near_well", "near_trunk", "far_trunk"):
            assert share[f"k({kind}:{weight})"] >= 0.8
        rec = joined[joined["term"] == f"k({kind}:rec)"]
        at_peak = rec.loc[rec["truth"].abs().groupby(rec[mr.CELL]).idxmax()]
        same_sign = np.sign(at_peak["estimate"]) == np.sign(at_peak["truth"])
        print(kind, "rec: same sign at the planted peak", same_sign.mean())
        assert same_sign.mean() >= 0.8


def _shares(fit: mpfc_fit.DayFit) -> pd.Series:
    """The share of the fit's cells whose band excludes zero, per kernel."""
    calls = mpfc_summaries.responding_cells(mpfc_readings.kernel_curves(fit))
    return (calls["call"] != "none").groupby(calls["term"]).mean()


def test_the_matched_count_control_equals_the_shares_of_an_equal_response():
    """The lead, 2026-12-03 16:40 PST; one seeded check: 40 cells, half of them with the SAME response
    (one draw, ``equal_kinds``) to SWR events, No SWR events and the LFP's
    SWRs with no non-local event; three of each kind of non-local event per
    visit against one ripple-only event. On every event (Q-lfp-only, session
    base) the non-local kernels rest on three times the events and call more
    cells; in the matched-count control (same base) the three matched kernels
    rest on as many events each and call about as many. With nothing planted
    the five kernels of the control call few cells."""
    raw = md.day_rows(31, n_visits=20, visit_s=1.0, events_per_visit=6, n_cells=40)
    for matched, rest in mr.MATCHED_SETS.values():
        n_matched, n_only = len(raw.events[matched]), len(raw.events["E_lfp_only"])
        assert n_matched == n_only and len(raw.events[rest]) == 2 * n_only
    nuisance = replace(QUIET, share_responding=0.5)
    drawn = sim.draw_response(raw, "equal_kinds", seed=31, nuisance=nuisance)
    prepared = mpfc_design.prepare_day(drawn.day)
    full = _shares(mpfc_fit.fit_day(mpfc_models.on_base("Q-lfp-only", "B0"), prepared))
    control = mpfc_models.on_base(mpfc_models.MATCHED, "B0")
    truth = sim.truth_table(drawn.day, drawn.planted, models=[control]).readings
    assert truth["specified"].all()
    matched = _shares(mpfc_fit.fit_day(control, prepared))
    print("share of cells called, every event:", full.round(3).to_dict())
    print("share of cells called, matched count:", matched.round(3).to_dict())
    three = matched[["k(E_swr_matched)", "k(E_noswr_matched)", "k(E_lfp_only)"]]
    assert three.max() - three.min() <= 0.15
    non_local = ["k(E_swr)", "k(E_noswr)"]
    assert full[non_local].mean() > full["k(E_lfp_only)"] + 0.1
    assert full[non_local].mean() > three.mean() + 0.1
    nothing = sim.draw_response(raw, "nothing", seed=31, nuisance=nuisance)
    called = _shares(mpfc_fit.fit_day(control, mpfc_design.prepare_day(nothing.day)))
    print("share of cells called, nothing planted:", called.round(3).to_dict())
    assert len(called) == 5 and (called <= 0.1).all()


@pytest.mark.slow
def test_reading_the_lead_in_removes_the_own_curves_bias_on_short_stops(capsys):
    """Test 6 of M22: 2 epochs of 200 stops of 0.35 s (the real days' median
    stretch; 43 % of these rows are within 150 ms of a stretch's start), 20
    cells near 20 Hz with a slow planted suppression (-1.5 exp(-lag / 30 ms)),
    the epochs' baselines and the own history fitted. Read without the
    lead-in (its counts set to zero: on these days, whose stretches are 3 s
    apart, that is the rule before M22) the curve is biased upward over 2 to
    60 ms (+0.054 on this seed; +0.034 to +0.054 on seeds 1 to 5), with it
    not (-0.002; -0.018 to +0.000). Simulation numbers from a scratch script
    that is not kept in the repository; for the
    author's default and the strong own history (4 and 6 ms) the error at
    short lags did not differ beyond the seeds' spread."""
    shape = sim.OwnHistoryShape(refractory_size=-1.5, refractory_tau_s=0.03)
    nuisance = replace(QUIET, own_history=shape, rate_log_sd=0.3, epoch_log_sd=0.2)
    base = md.day_rows(2, n_visits=200, visit_s=0.35, events_per_visit=1, n_cells=20)
    drawn = sim.draw_response(base, "nothing", seed=2, nuisance=nuisance).day
    before = replace(drawn, lead_in_counts=np.zeros_like(drawn.lead_in_counts))
    model = mpfc_models.MpfcModel(
        "own", "question", "x", (mpfc_models.SESSION_KEY, mpfc_models.OWN_KEY), None
    )
    mid = mpfc_models.OWN_GRID_S <= 0.060 + 1e-9
    bias = {}
    for rule, day in (("lead_in", drawn), ("before", before)):
        fit = mpfc_fit.fit_day(model, mpfc_design.prepare_day(day))
        assert fit.kept.all()
        est = (
            mpfc_readings.own_history_curves(fit)["estimate"].to_numpy().reshape(20, -1)
        )
        bias[rule] = float(np.mean(est[:, mid] - shape(mpfc_models.OWN_GRID_S[mid])))
    with capsys.disabled():
        print(f"\nown curve's bias over 2-60 ms: {bias}")
    assert bias["before"] > 0.03
    assert abs(bias["lead_in"]) < 0.015


# --- The place models (the project lead, 2026-12-11) ---------------------------------


def _place_fit(scenario: str, model: str, seed: int, nuisance: sim.Nuisance):
    """A drawn day of 20 cells (no base, no own history planted), the fit of
    ``model`` on it, and its kernel curves joined to their truth."""
    raw = md.day_rows(seed, n_visits=30, visit_s=1.0, events_per_visit=6, n_cells=20)
    drawn = sim.draw_response(raw, scenario, seed=seed, nuisance=nuisance)
    truth = sim.truth_table(drawn.day, drawn.planted, models=[model]).readings
    fit = mpfc_fit.fit_day(model, mpfc_design.prepare_day(drawn.day))
    curves = mpfc_readings.kernel_curves(fit)
    joined = curves.merge(
        truth[[mr.CELL, "term", "point", "truth"]].rename(columns={"point": "lag_s"}),
        on=[mr.CELL, "term", "lag_s"],
        validate="one_to_one",
    )
    assert len(joined) == len(curves)
    return fit, truth, joined


def test_the_place_scenario_plants_one_draw_per_kind_scaled_by_arm(day):
    """``place``: each kind's nine arm responses are the cell's one drawn
    response to the kind times the arm's scale (``PLACE_SCALES``), on the
    share, not centered; ``place_only``: a plain and a ``current`` response
    on each kind."""
    planted = sim.plant_day(day, "place", seed=4)
    for kind in ("E_swr", "E_noswr"):
        base = planted.responses[sim.PlantedResponse(kind, "arm_1", stream=kind)]
        for w, scale in sim.PLACE_SCALES.items():
            r = sim.PlantedResponse(kind, w, stream=kind, scale=scale)
            assert r.is_share
            np.testing.assert_allclose(planted.responses[r].size, base.size * scale)
            np.testing.assert_array_equal(planted.responses[r].peak_s, base.peak_s)
    assert sim.PLACE_SCALES["arm_0"] == sim.PLACE_SCALES["arm_7"] == 3.0
    only = {(r.event_set, r.weight) for r in sim.SCENARIOS["place_only"].responses}
    assert only == {
        ("E_swr", None),
        ("E_noswr", None),
        ("E_swr", "current"),
        ("E_noswr", "current"),
    }
    # in Q-place the kind's kernel is the arms' equal-weight mean, an arm's
    # difference its response less that mean, and an arm's response g + d_a
    # the planted arm response; the plain kernel of Q-kinds reads the arms'
    # responses at their mean shares
    table = sim.truth_table(day, planted, models=["Q-place", "Q-kinds"]).readings
    n = len(day.cells)
    arm = {
        w: planted.responses[sim.PlantedResponse("E_swr", w, stream="E_swr", scale=s)](
            mpfc_models.KERNEL_GRID_S
        ).T
        for w, s in sim.PLACE_SCALES.items()
    }
    mean = sum(arm.values()) / len(arm)
    g = _truth_of(table, "Q-place", "k(E_swr)")["truth"].to_numpy().reshape(n, -1)
    np.testing.assert_allclose(g, mean)
    for w in ("arm_0", "arm_4"):
        k = _truth_of(table, "Q-place", f"k(E_swr:{w})")["truth"].to_numpy()
        np.testing.assert_allclose(k.reshape(n, -1), arm[w])
        d = _truth_of(table, "Q-place", f"d(E_swr:{w})")["truth"].to_numpy()
        np.testing.assert_allclose(d.reshape(n, -1), arm[w] - mean)
    total = sum(
        _truth_of(table, "Q-place", f"d(E_swr:{w})")["truth"].to_numpy()
        for w in sim.PLACE_SCALES
    )
    np.testing.assert_allclose(total, 0.0, atol=1e-12)
    mix = sum(
        planted.weight_means[r] * planted.responses[r](mpfc_models.KERNEL_GRID_S).T
        for r in planted.responses
        if r.event_set == "E_swr"
    )
    plain = _truth_of(table, "Q-kinds", "k(E_swr)")["truth"].to_numpy()
    np.testing.assert_allclose(plain.reshape(len(day.cells), -1), mix)
    assert not _truth_of(table, "Q-kinds", "k(E_swr)")["specified"].any()
    assert _truth_of(table, "Q-place", "k(E_swr:arm_0)")["specified"].all()


@pytest.mark.slow
def test_q_place_recovers_the_planted_arm_responses():
    """``place`` on a drawn day of 20 cells that all respond (no base, no own
    history planted), Q-place on the session base, which holds every planted
    term. Reported, not asserted: the share of cells whose simultaneous band
    holds the whole planted curve, per arm's response ``g + d_a`` and
    difference ``d_a``, and the mean estimate at the planted peak. Asserted:
    every cell's fit is kept with finite curves, and the arms with the
    larger planted response (arms 0 and 7, three times the others) read
    larger at the planted peak than the other arms, on average over the
    cells."""
    nuisance = replace(
        QUIET, median_rate_hz=15.0, rate_log_sd=0.5, share_responding=1.0
    )
    fit, truth, joined = _place_fit("place", "Q-place on B0", 41, nuisance)
    assert truth["specified"].all()
    assert fit.kept.all()
    assert np.isfinite(joined["estimate"]).all()
    inside = (joined["low"] <= joined["truth"]) & (joined["truth"] <= joined["high"])
    covered = inside.groupby([joined["term"], joined[mr.CELL]]).all()
    print(
        "\nwhole-curve coverage per curve:",
        covered.groupby(level=0).mean().round(2).to_dict(),
    )
    peak = joined.loc[
        joined["truth"].abs().groupby([joined["term"], joined[mr.CELL]]).idxmax()
    ]
    size = (peak["estimate"] * np.sign(peak["truth"])).groupby(peak["term"]).mean()
    print(
        "mean estimate at the planted peak, signed by the truth:",
        size.round(3).to_dict(),
    )
    for kind in ("E_swr", "E_noswr"):
        large = size[[f"k({kind}:arm_0)", f"k({kind}:arm_7)"]].mean()
        others = size[[f"k({kind}:arm_{a})" for a in (1, 2, 3, 4, 5, 6, 8)]].mean()
        assert large > others


@pytest.mark.slow
def test_q_place_content_puts_a_current_arm_response_in_current_not_in_the_arms():
    """``place_only`` (a plain response and a ``current`` response on each
    kind), Q-place-content on the session base, which holds every planted
    term: the arm differences ``d_a`` of a kind have truth zero, and the
    ``current`` kernel holds the change. Reported: the share of the (cell,
    lag) points where a difference's band holds zero, and the largest
    difference at a lag. Asserted: the truths are zero, and the sign of the
    ``current`` kernel at its planted peak for most cells (the check of the
    other weights above)."""
    nuisance = replace(
        QUIET,
        median_rate_hz=15.0,
        rate_log_sd=0.5,
        share_responding=1.0,
        weight_median={**QUIET.weight_median, "current": 6.0},
    )
    fit, truth, joined = _place_fit("place_only", "Q-place-content on B0", 43, nuisance)
    assert truth["specified"].all()
    assert fit.kept.all()
    for kind in ("E_swr", "E_noswr"):
        arms = joined[joined["term"].str.startswith(f"d({kind}:arm_")]
        assert len(arms) and (arms["truth"] == 0).all()
        inside = (arms["low"] <= 0) & (0 <= arms["high"])
        print(
            f"\n{kind}: share of (cell, lag) points whose band holds zero:",
            inside.groupby(arms["term"]).mean().round(2).to_dict(),
            "largest |d_a|:",
            round(float(arms["estimate"].abs().max()), 3),
        )
        cur = joined[joined["term"] == f"k({kind}:current)"]
        at_peak = cur.loc[cur["truth"].abs().groupby(cur[mr.CELL]).idxmax()]
        same_sign = np.sign(at_peak["estimate"]) == np.sign(at_peak["truth"])
        print(kind, "current: same sign at the planted peak", same_sign.mean())
        assert same_sign.mean() >= 0.8


def test_q_place_content_is_identified_on_a_day_at_several_wells():
    """On the full base, with REML, the design of Q-place-content on a day
    whose visits are at the six wells is identified: the fit converges for
    every cell and its coefficients and curves are finite."""
    raw = md.day_rows(45, n_visits=24, visit_s=1.0, events_per_visit=6, n_cells=3)
    assert raw.rows[sf.WELL].nunique() == 6
    drawn = sim.draw_response(raw, "place", seed=45)
    prepared = mpfc_design.prepare_day(drawn.day)
    fit = mpfc_fit.fit_day(mpfc_models.PLACE_CONTENT, prepared)
    assert not fit.design.left_out
    assert fit.kept.all()
    assert np.isfinite(fit.beta).all()
    assert np.isfinite(mpfc_readings.kernel_curves(fit)["estimate"]).all()
