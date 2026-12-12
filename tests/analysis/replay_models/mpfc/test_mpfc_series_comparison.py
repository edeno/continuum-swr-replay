"""The mPFC series' held-out comparison: the folds, the score, the gains and
their reduction, on synthetic days."""

from __future__ import annotations

import dataclasses
import json

import numpy as np
import pandas as pd
import pytest
from scipy.special import gammaln

from continuum_swr_replay.analysis.regression.interleaved import InterleavedControl
from continuum_swr_replay.analysis.replay_models import series_comparison as sc
from continuum_swr_replay.analysis.replay_models import series_form as sf
from continuum_swr_replay.analysis.replay_models.mpfc import (
    comparison as mc,
)
from continuum_swr_replay.analysis.replay_models.mpfc import (
    design as mpfc_design,
)
from continuum_swr_replay.analysis.replay_models.mpfc import (
    fit as mpfc_fit,
)
from continuum_swr_replay.analysis.replay_models.mpfc import (
    models as mpfc_models,
)
from continuum_swr_replay.analysis.replay_models.mpfc import rows as mr
from continuum_swr_replay.analysis.replay_models.mpfc import (
    simulation as sim,
)
from continuum_swr_replay.analysis.replay_models.mpfc.validation import (
    synthetic_days as md,
)

# --- The comparisons ------------------------------------------------------------------


def test_the_comparisons_are_the_plans_on_both_bases():
    table = mc.comparison_table()
    for base in mc.BASES:
        names = set(table.loc[table["base"] == base, "name"])

        def on(x, base=base):
            return x if base == "B6" or x == base else f"{x} on {base}"

        expected = {
            f"{on('Q-event')} against {on(base)}",
            f"{on('Q-event')} against {on('Q-lfp')}",
            f"{on('Q-control')} against {on('Q-lfp')}",
            f"{on('Q-lfp-only')} against {on('Q-kinds')}",
            f"{on('Q-kinds')} against {on('Q-lfp-start')}",
            f"{on('Q-kinds')} against {on('Q-event')}",
            f"{on('Q-kinds')} against {on('Q-lfp')}",
            *(f"{on(q)} against {on('Q-kinds')}" for q in ("Q-content", "Q-reward")),
            f"{on('Q-place')} against {on('Q-kinds')}",
            f"{on('Q-place-content')} against {on('Q-content')}",
        }
        # only these: no "joint without one term" model (the lead, 2026-12-03 16:40 PST)
        steps = set(table.loc[table["reading"] == "step", "name"])
        assert expected == names - steps
    steps = table[table["reading"] == "step"]
    assert list(steps["name"]) == [f"B{i} against B{i - 1}" for i in range(1, 7)]
    headline = table[table["role"] == "headline rival"]
    assert set(headline["reading"]) == {"rival"} and len(headline) == 2


def test_a_comparison_that_is_not_a_rival_is_nested_and_each_rival_is_not():
    """Nested once the replaced terms (``Comparison.replaced``: the smaller
    model's terms the larger holds in another form, Q-content's ``far_trunk``
    kernels in Q-place-content) are set aside; a replaced term is the smaller
    model's only."""
    for c in mc.COMPARISONS:
        a = set(mpfc_models.model_of(c.model).terms)
        b = set(mpfc_models.model_of(c.against).terms)
        replaced = set(c.replaced)
        if c.reading == "rival":
            assert not b <= a and not a <= b and not replaced, c.name
        else:
            assert replaced <= b - a, c.name
            assert b - replaced < a, c.name
    assert {c.name for c in mc.COMPARISONS if c.replaced} == {
        f"{q}{base} against {against}{base}"
        for q, against in (("Q-place-content", "Q-content"),)
        for base in ("", " on B0")
    }


def test_the_compared_models_are_the_tables_and_its_variants():
    """No comparison-only model is left (the lead, 2026-12-03 16:40 PST): every compared model is a
    model of the table or a variant, and neither the joint model nor the
    matched-count control is compared."""
    names = [m.name for m in mc.compared_models()]
    assert set(names) <= set(mpfc_models.ALL_MODELS)
    assert not {"joint", "joint on B0", mpfc_models.MATCHED} & set(names)


# --- The folds -------------------------------------------------------------------------


@pytest.fixture(scope="module")
def small_day() -> mr.DayRows:
    return md.with_counts(
        md.day_rows(3, n_visits=26, visit_s=0.6, events_per_visit=2),
        lambda b: np.full(1, np.log(20.0 * md.STEP)),
        3,
        seed=3,
    )


def test_every_row_of_a_visit_is_in_one_fold_and_every_fold_has_every_epoch(small_day):
    rows = small_day.rows
    folds = mc.day_folds(rows)
    per_visit = pd.DataFrame(
        {"epoch": rows["epoch"], "visit": rows[sf.UNIT], "fold": folds}
    ).groupby(["epoch", "visit"])["fold"]
    assert (per_visit.nunique() == 1).all()
    for epoch, part in pd.DataFrame({"epoch": rows["epoch"], "fold": folds}).groupby(
        "epoch"
    ):
        assert set(part["fold"]) == set(range(sc.N_FOLDS)), epoch
    # blocks of 5 consecutive visits
    first = rows.groupby(["epoch", sf.UNIT], sort=False).head(1).index
    by_visit = pd.Series(
        folds[first],
        index=pd.MultiIndex.from_frame(rows.loc[first, ["epoch", sf.UNIT]]),
    )
    for _, f in by_visit.groupby(level=0):
        f = f.to_numpy()
        assert (f[:25].reshape(5, 5) == f[:25].reshape(5, 5)[:, :1]).all()


def _close_day(seed: int = 5) -> mr.DayRows:
    """Two epochs of 15 visits of 0.4 s, 0.1 s apart (so each visit's
    lead-in holds the last 25 rows of the visit before, whatever its fold),
    three cells near 20 Hz, Poisson spikes on the rows and the lead-in bins."""
    day = md.close_visits(
        md.day_rows(seed, n_visits=15, visit_s=0.4, events_per_visit=2, n_cells=3),
        0.1,
    )
    rng = np.random.default_rng(seed)
    p = 20.0 * md.STEP
    return dataclasses.replace(
        day,
        counts=rng.poisson(p, day.counts.shape).astype(np.uint16),
        lead_in_counts=rng.poisson(p, day.lead_in_counts.shape).astype(np.uint16),
    )


#: The session baselines and the own history alone.
_OWN = mpfc_models.MpfcModel(
    "own", "question", "x", (mpfc_models.SESSION_KEY, mpfc_models.OWN_KEY), None
)


def _read_by_training(rows: pd.DataFrame, train: np.ndarray) -> np.ndarray:
    """True on a row some training row's own history reads (a training row
    of its epoch within 75 bins after it)."""
    out = np.zeros(len(rows), dtype=bool)
    for _, where in rows.groupby("epoch").groups.items():
        where = np.asarray(where)
        bins = rows.loc[where, "bin"].to_numpy()
        later = np.sort(bins[train[where]])
        after = np.searchsorted(later, bins, side="right")
        nxt = later[np.minimum(after, later.size - 1)]
        out[where] = (after < later.size) & (nxt - bins <= 75)
    return out


def test_a_rows_own_columns_are_the_days_in_every_fold():
    """Test 4 of M22: the own columns of a fold's training rows (on the
    training day, ``_training_day``) and of its held-out rows (``_HeldOut``)
    are those of the whole day at those rows."""
    day = _close_day()
    prepared = mpfc_design.prepare_day(day)
    whole = prepared.own_history()
    folds = mc.day_folds(prepared.rows)
    n_read = 0
    for k in range(sc.N_FOLDS):
        train = folds != k
        training = mc._training_day(prepared, train)
        assert len(training.rows) == train.sum()
        held = mc._HeldOut(
            prepared, training, ~train, np.zeros(len(prepared.rows), bool)
        )
        assert held.scored_rows.all()
        n_read += int((_read_by_training(prepared.rows, train) & ~train).sum())
        for b in range(3):
            np.testing.assert_allclose(
                training.own_history().columns(b),
                whole.columns(b)[train],
                rtol=0,
                atol=1e-12,
            )
            np.testing.assert_allclose(
                held.own_columns(b), whole.columns(b)[~train], rtol=0, atol=1e-12
            )
    # held-out rows that training rows read (25 rows before each training
    # visit that follows a held-out one)
    assert n_read > 0


def test_a_folds_training_fit_holds_out_the_outcome_not_the_spikes_before_it():
    """Test 4 of M22, the stated rule: replacing the held-out rows' counts
    that no training row's history reads changes the fold's scores, not its
    training fit; a held-out spike within 150 ms before a training row
    enters that row's own columns (only the outcome is held out; the spikes
    before a row are an observed covariate, as a kernel's events are)."""
    day = _close_day()
    prepared = mpfc_design.prepare_day(day)
    folds = mc.day_folds(prepared.rows)
    train = folds != 0
    read = _read_by_training(prepared.rows, train)
    replace = ~train & ~read
    counts = day.counts.copy()
    counts[replace] = np.random.default_rng(99).poisson(0.2, counts[replace].shape)
    other = dataclasses.replace(day, counts=counts)
    fits = [
        mpfc_fit.fit_day(_OWN, mc._training_day(mpfc_design.prepare_day(d), train))
        for d in (day, other)
    ]
    np.testing.assert_array_equal(fits[0].beta, fits[1].beta)
    scores = [mc.heldout_scores(d, [_OWN], folds=[0]) for d in (day, other)]
    assert not np.allclose(
        scores[0]["log_likelihood"], scores[1]["log_likelihood"], rtol=0, atol=1e-6
    )
    # a spike on a held-out row read by a training row enters its columns
    assert len(prepared.rows) == len(day.rows)
    j = int(np.flatnonzero(~train & read)[-1])  # a held-out visit's last row
    nxt = j + 1  # the first row of the training visit 0.1 s later
    bins = prepared.rows["bin"].to_numpy()
    assert train[nxt] and bins[nxt] - bins[j] == 51
    counts = day.counts.copy()
    counts[j, 0] += 1
    moved = mc._training_day(
        mpfc_design.prepare_day(dataclasses.replace(day, counts=counts)), train
    ).own_history()
    before = mc._training_day(prepared, train).own_history()
    at = int(train[:nxt].sum())
    np.testing.assert_allclose(
        moved.columns(0)[at] - before.columns(0)[at],
        before.G[50],
        rtol=1e-9,
        atol=1e-12,
    )


def _brute_force_crossings(rows, events, folds, start_column):
    center = ((rows["bin_start_s"] + rows["bin_end_s"]) / 2).to_numpy()
    visit_fold = {
        (e, v): f for e, v, f in zip(rows["epoch"], rows[sf.UNIT], folds, strict=True)
    }
    out = np.zeros((sc.N_FOLDS, 2), dtype=int)
    for ev in events.itertuples(index=False):
        t = getattr(ev, start_column)
        if not np.isfinite(t):
            continue
        near = np.flatnonzero(
            (rows["epoch"].to_numpy() == ev.epoch) & (np.abs(center - t) < 0.25)
        )
        fe = visit_fold[(ev.epoch, getattr(ev, sf.UNIT))]
        for k in range(sc.N_FOLDS):
            out[k, 0] += int(np.sum((folds[near] != k) & (fe == k)))
            out[k, 1] += int(np.sum((folds[near] == k) & (fe != k)))
    return out


def test_the_kernel_pairs_that_cross_a_fold_boundary_are_counted():
    # visits 0.1 s apart, so an event near a visit's edge reaches the next visit
    day = md.day_rows(5, n_visits=12, visit_s=0.4, events_per_visit=2)
    rows = day.rows.copy()
    shift = rows[sf.UNIT].to_numpy() * (3.0 - 0.1)
    rows["bin_start_s"] -= shift
    rows["bin_end_s"] -= shift
    rows["bin"] = np.round(rows["bin_start_s"] / md.STEP).astype(int)
    events = {}
    for name, ev in day.events.items():
        ev = ev.copy()
        for c in ("event_start_s", "event_end_s", "lfp_start_s"):
            if c in ev:
                ev[c] = ev[c] - ev[sf.UNIT].to_numpy() * (3.0 - 0.1)
        events[name] = ev
    folds = mc.day_folds(rows)
    counts = mc.fold_boundary_counts(rows, events, folds)
    for name, ev in events.items():
        expected = _brute_force_crossings(
            rows, ev, folds, mpfc_models.KernelTerm(name).start_column
        )
        found = counts[counts["event_set"] == name].sort_values("fold")
        np.testing.assert_array_equal(
            found["n_training_row_heldout_event"], expected[:, 0]
        )
        np.testing.assert_array_equal(
            found["n_heldout_row_training_event"], expected[:, 1]
        )
    assert counts["n_training_row_heldout_event"].sum() > 0
    # the synthetic days of the other tests are 3 s apart: no pair crosses
    far = mc.fold_boundary_counts(day.rows, day.events, mc.day_folds(day.rows))
    assert far["n_training_row_heldout_event"].sum() == 0
    assert far["n_heldout_row_training_event"].sum() == 0


# --- The training design at the held-out rows -------------------------------------------


def test_the_held_out_design_has_the_training_rows_constants():
    day = md.with_counts(
        md.day_rows(7, n_visits=20, visit_s=1.0, events_per_visit=3),
        lambda b: np.full(1, np.log(20.0 * md.STEP)),
        2,
        seed=7,
    )
    prepared = mpfc_design.prepare_day(day)
    folds = mc.day_folds(prepared.rows)
    train = mc._training_day(prepared, folds != 0)
    design = mpfc_design.build_day_design("joint", train)
    # at the training rows themselves: the design itself
    np.testing.assert_allclose(
        mpfc_design.design_at(design, train, train.rows), design.X, rtol=0, atol=1e-12
    )
    held_rows = prepared.rows.loc[folds == 0].reset_index(drop=True)
    X = mpfc_design.design_at(design, train, held_rows)
    # a weighted kernel is centered at the training events' mean, not the
    # held-out rows' or the day's
    key = mpfc_models.kernel_key("E_swr", "far_trunk")
    events = day.events["E_swr"]
    in_train = set(zip(train.rows["epoch"], train.rows[sf.UNIT], strict=True))
    mask = np.array(
        [
            (e, v) in in_train
            for e, v in zip(events["epoch"], events[sf.UNIT], strict=True)
        ]
    )
    mean = float(events.loc[mask, "far_trunk"].mean())
    assert design.kernel_counts["k(E_swr:far_trunk)"]["weight_mean"] == pytest.approx(
        mean
    )
    assert mean != pytest.approx(float(events["far_trunk"].mean()))
    by_hand = mpfc_design.kernel_columns(
        held_rows, events, mpfc_models.KernelTerm("E_swr", "far_trunk"), mean
    )
    np.testing.assert_allclose(
        X[:, design.term_columns[key]], by_hand.values, atol=1e-12
    )
    # a curve keeps the training rows' centering: at the early rows of the
    # held-out visits its columns are those rows' columns at all the held-out
    # rows, and do not sum to zero as they do over the training rows
    arrival = f"s({sf.LOG_CLOCK[sf.ARRIVAL]})."
    curve = [j for j, n in enumerate(design.coef_names) if n.startswith(arrival)]
    assert curve
    assert np.abs(design.X[:, curve].sum(axis=0)).max() < 1e-8
    early = (held_rows[sf.ARRIVAL] < 0.3).to_numpy()
    X_early = mpfc_design.design_at(
        design, train, held_rows.loc[early].reset_index(drop=True)
    )
    np.testing.assert_allclose(X_early, X[early], rtol=0, atol=1e-12)
    assert np.abs(X_early[:, curve].sum(axis=0)).max() > 1.0


def test_the_designs_of_a_fold_share_one_set_of_rows_and_are_unchanged(small_day):
    prepared = mpfc_design.prepare_day(small_day)
    folds = mc.day_folds(prepared.rows)
    models = [
        mpfc_models.MODELS["joint"],
        mpfc_models.MODELS["Q-event"],
        mpfc_models.MODELS["B0"],
    ]
    train = mc._training_day(prepared, folds != 0)
    held_rows = prepared.rows.loc[folds == 0].reset_index(drop=True)
    at = mpfc_design.RowsAt(train, held_rows)
    kernels = set()
    for spec in models:
        design = mpfc_design.build_day_design(spec, train)
        np.testing.assert_array_equal(
            mpfc_design.design_at(design, train, at),
            mpfc_design.design_at(design, train, held_rows),
        )
        kernels |= {k for k in design.kernel_counts if k not in design.left_out}
    # each kernel's columns built once for the fold, whatever the models
    assert len(at.kernels) == len(kernels) >= 2


# --- The score -----------------------------------------------------------------------------


def test_the_score_is_the_poisson_log_likelihood_at_the_training_baselines(small_day):
    """B0 has a free baseline per epoch and nothing else: its training fit is
    log(spikes / seconds) of each epoch's training rows, and the held-out score
    is sum(y (b + log dt) - exp(b) dt - log y!) over the held-out rows."""
    scores = mc.heldout_scores(small_day, ["B0"])
    rows, counts = small_day.rows, small_day.counts
    folds = mc.day_folds(rows)
    dt = (rows["bin_end_s"] - rows["bin_start_s"]).to_numpy()
    for (epoch, cell, fold), ll in scores.set_index(["epoch", mr.CELL, "fold"])[
        "log_likelihood"
    ].items():
        in_epoch = rows["epoch"].to_numpy() == epoch
        train, held = in_epoch & (folds != fold), in_epoch & (folds == fold)
        b = np.log(counts[train, cell].sum() / dt[train].sum())
        y = counts[held, cell].astype(float)
        expected = np.sum(
            y * (b + np.log(dt[held])) - np.exp(b) * dt[held] - gammaln(y + 1)
        )
        assert ll == pytest.approx(expected, rel=1e-6, abs=1e-6)
    assert scores["scored"].all()


def test_the_event_window_is_the_rows_within_any_kernels_reach_of_any_event():
    """A hand-made epoch of four rows and one event at 1.0 s (``E_swr``, its
    ripple, ``E_swr@lfp``, at 3.0 s): a row whose center is strictly within
    250 ms of the event's start (0.9 s) or of the ripple's start (3.1 s) is in
    the window; one 300 ms away (1.3 s) and one far away (2.0 s) are
    not; an event of another epoch reaches no row."""
    key = {"animal": "a1", "session_date": "20200101"}
    centers = np.array([0.9, 1.3, 2.0, 3.1])
    rows = pd.DataFrame(
        {**key, "epoch": "02_r1", "bin_start_s": centers - 0.001}
    ).assign(bin_end_s=lambda f: f["bin_start_s"] + 0.002)
    event = pd.DataFrame(
        {**key, "epoch": ["02_r1", "04_r2"], "event_start_s": [1.0, 2.0]}
    ).assign(lfp_start_s=[3.0, 2.0])
    events = dict.fromkeys(mr.EVENT_SETS, event.iloc[:0])
    events["E_swr"] = events["E_swr@lfp"] = event
    np.testing.assert_array_equal(
        mc.event_window(rows, events), [True, False, False, True]
    )
    with pytest.raises(KeyError):
        mc.event_window(rows, {"E_swr": event})


def test_the_event_window_and_the_rest_add_up_to_the_scores_totals(small_day):
    """Each score row's two regions add up to its totals (rows and spikes
    exactly, seconds and log likelihood to rounding); the window's rows are
    those within 250 ms of an event of any set (counted by brute force); and
    the regions' gains add up to the gain."""
    scores = mc.heldout_scores(small_day, ["B0", "Q-event on B0"])
    a, b = "_event_window", "_outside_event_window"
    for c in ("n_rows", "n_spikes"):
        assert (scores[c + a] + scores[c + b] == scores[c]).all()
    for c in ("held_out_s", "log_likelihood"):
        np.testing.assert_allclose(scores[c + a] + scores[c + b], scores[c], rtol=1e-12)
    rows = small_day.rows
    center = ((rows["bin_start_s"] + rows["bin_end_s"]) / 2).to_numpy()
    near = np.zeros(len(rows), dtype=bool)
    for name, ev in small_day.events.items():
        for e, t in zip(
            ev["epoch"], ev[mpfc_models.start_column_of(name)], strict=True
        ):
            near |= (rows["epoch"].to_numpy() == e) & (np.abs(center - t) < 0.25)
    assert 0 < near.sum() < len(rows)
    folds = mc.day_folds(rows)
    one = scores[(scores["model"] == "B0") & (scores[mr.CELL] == 0)]
    for epoch, fold, n in zip(
        one["epoch"], one["fold"], one["n_rows_event_window"], strict=True
    ):
        held = (rows["epoch"].to_numpy() == epoch) & (folds == fold)
        assert n == (near & held).sum()
    comparison = [c for c in mc.COMPARISONS if c.name == "Q-event on B0 against B0"]
    gains = mc.heldout_gains(scores, comparison)
    np.testing.assert_allclose(
        gains["gain_nats" + a] + gains["gain_nats" + b], gains["gain_nats"], rtol=1e-9
    )
    np.testing.assert_allclose(
        gains["gain_per_spike" + a],
        gains["gain_nats" + a] / gains["n_events" + a],
    )
    assert (gains["n_events" + a] + gains["n_events" + b] == gains["n_events"]).all()
    days = mc.day_gains(gains)
    for region in (a, b):
        has = np.isfinite(gains["gain_nats" + region]) & (gains["why_no_gain"] == "")
        np.testing.assert_allclose(
            days["gain_per_spike" + region],
            gains.loc[has, "gain_nats" + region].sum()
            / gains.loc[has, "n_events" + region].sum(),
        )
    summary = mc.gain_summary(gains, n_draws=50, seed=0)
    for region in (a, b):
        for c in ("estimate", "low", "high", "n_animals_positive"):
            assert f"gain_per_spike{region}_{c}" in summary
    assert summary["gain_per_spike" + a + "_estimate"].iloc[0] == pytest.approx(
        days["gain_per_spike" + a].iloc[0]
    )


def _hand_gains() -> pd.DataFrame:
    """One day's cells of one comparison, by hand: a cell with many spikes
    and a small gain, two with a few spikes, one of them with a large loss,
    and a cell without a gain (its training fit failed)."""
    group = dict.fromkeys(mc._GROUP, "x")
    nats = np.array([50.0, -4.0, 1.0, np.nan])
    spikes = np.array([10_000.0, 17.0, 40.0, 30.0])
    seconds = np.array([600.0, 500.0, 400.0, 300.0])
    window_nats = np.array([30.0, -3.0, 0.5, np.nan])
    window_spikes = np.array([2_000.0, 5.0, 10.0, 8.0])
    rows = []
    for k in range(4):
        rows.append(
            {
                **group,
                "animal": "a1",
                "session_date": "20200101",
                mr.CELL: k,
                "why_no_gain": mc.TRAINING_FIT_FAILED if k == 3 else "",
                "gain_nats": nats[k],
                "gain_per_spike": nats[k] / spikes[k],
                "gain_per_second": nats[k] / seconds[k],
                "n_events": spikes[k],
                "held_out_s": seconds[k],
                "n_rows": 100,
                "n_session_folds": 5,
                "n_session_folds_with_gain": 0 if k == 3 else 5,
                "n_session_folds_without_gain": 5 if k == 3 else 0,
                "n_rows_not_common": 0,
                "n_train_rows_not_common": 0,
                "gain_nats_event_window": window_nats[k],
                "gain_per_spike_event_window": window_nats[k] / window_spikes[k],
                "n_events_event_window": window_spikes[k],
                "gain_nats_outside_event_window": nats[k] - window_nats[k],
                "gain_per_spike_outside_event_window": (nats[k] - window_nats[k])
                / (spikes[k] - window_spikes[k]),
                "n_events_outside_event_window": spikes[k] - window_spikes[k],
            }
        )
    return pd.DataFrame(rows)


@pytest.mark.parametrize("value", list(mc.VALUES))
def test_a_days_gain_is_its_cells_pooled_gain_and_its_share_is_per_cell(value):
    """The day's value on a ratio scale is the day's summed gain in nats over
    its summed held-out spikes (or seconds), over the cells with a value; in
    nats it is the sum. One cell with few spikes and a large loss does not
    set it. The share above zero stays the share of the cells."""
    gains = _hand_gains()
    has = gains["why_no_gain"] == ""
    total = gains.loc[has, "gain_nats"].sum()
    expected = {
        "gain_nats": total,
        "gain_per_spike": total / gains.loc[has, "n_events"].sum(),
        "gain_per_second": total / gains.loc[has, "held_out_s"].sum(),
    }[value]
    day = mc.day_gains(gains, value).iloc[0]
    assert day[value] == pytest.approx(expected)
    assert day["share_positive"] == pytest.approx(2 / 3)
    assert day["n_cells"] == 3 and day["n_cells_without_value"] == 1
    assert day["n_events"] == gains.loc[has, "n_events"].sum()
    for r in mc.REGIONS:
        assert day[f"gain_per_spike{r}"] == pytest.approx(
            gains.loc[has, f"gain_nats{r}"].sum() / gains.loc[has, f"n_events{r}"].sum()
        )
        assert day[f"share_positive{r}"] == pytest.approx(2 / 3)
    # the per-cell mean, which the pooled value replaced, is negative here
    if value == "gain_per_spike":
        assert gains.loc[has, value].mean() < 0 < day[value]


def _two_cells_one_silent_in_the_window() -> pd.DataFrame:
    """Two cells of one day with a gain: A +1 nat over 10 spikes in the
    event window, B -5 nats there with no spike in the window."""
    rows = []
    for k, (gw, sw, go, so) in enumerate(
        ((1.0, 10.0, 0.5, 50.0), (-5.0, 0.0, 0.2, 30.0))
    ):
        row = {
            **dict.fromkeys(mc._GROUP, "x"),
            "animal": "a1",
            "session_date": "20200101",
            mr.CELL: k,
            "why_no_gain": "",
            "gain_nats": gw + go,
            "n_events": sw + so,
            "held_out_s": 100.0,
            "n_rows": 100,
            "n_session_folds": 5,
            "n_session_folds_with_gain": 5,
            "n_session_folds_without_gain": 0,
            "n_rows_not_common": 0,
            "n_train_rows_not_common": 0,
        }
        row["gain_per_spike"] = row["gain_nats"] / row["n_events"]
        row["gain_per_second"] = row["gain_nats"] / row["held_out_s"]
        for r, g, s in (("_event_window", gw, sw), ("_outside_event_window", go, so)):
            row[f"gain_nats{r}"] = g
            row[f"gain_per_spike{r}"] = g / s if s > 0 else np.nan
            row[f"n_events{r}"] = s
        rows.append(row)
    return pd.DataFrame(rows)


def test_a_cell_with_a_gain_in_a_region_but_no_spike_there_counts_in_its_nats():
    """A cell's gain in nats in a region enters the day's sum there even
    when it has no held-out spike there: (1 - 5) / 10 = -0.4, not +0.1;
    so the two regions' nats add up to the day's nats."""
    gains = _two_cells_one_silent_in_the_window()
    day = mc.day_gains(gains).iloc[0]
    a, b = "_event_window", "_outside_event_window"
    assert day["gain_per_spike" + a] == pytest.approx(-0.4)
    assert day["n_cells" + a] == 2 and day["n_events" + a] == 10
    assert day["share_positive" + a] == pytest.approx(1.0)
    total = mc.day_gains(gains, "gain_nats").iloc[0]["gain_nats"]
    assert day["gain_nats" + a] + day["gain_nats" + b] == pytest.approx(total)
    assert day["gain_per_spike" + a] * day["n_events" + a] + day[
        "gain_per_spike" + b
    ] * day["n_events" + b] == pytest.approx(total)


def test_a_cell_with_a_gain_but_no_held_out_spike_counts_in_the_days_pooled_value():
    """Under every scale the day pools the nats of every cell with a gain:
    a cell with -5.2 nats and no held-out spike is in the sum per spike,
    (1.5 - 5.2) / 60, as it is in nats; the share and the cells with a value
    stay per cell, and the cell is counted as in the sum without a value."""
    gains = _two_cells_one_silent_in_the_window()
    gains.loc[1, ["n_events", "gain_per_spike"]] = [0.0, np.nan]
    gains.loc[1, "n_events_outside_event_window"] = 0.0
    nats = gains["gain_nats"].sum()
    day = mc.day_gains(gains, "gain_per_spike").iloc[0]
    assert day["gain_per_spike"] == pytest.approx(nats / 60.0)
    assert day["share_positive"] == pytest.approx(1.0)
    assert day["n_cells"] == 1 and day["n_cells_without_value"] == 1
    assert day["n_cells_without_value_no_held_out_event"] == 1
    assert day["n_cells_in_sum_without_value"] == 1
    assert day["n_events"] == 60.0
    assert mc.day_gains(gains, "gain_nats").iloc[0]["gain_nats"] == pytest.approx(nats)
    second = mc.day_gains(gains, "gain_per_second").iloc[0]
    assert second["gain_per_second"] == pytest.approx(nats / 200.0)
    assert second["n_cells_in_sum_without_value"] == 0


def test_a_region_with_no_spike_of_the_cells_with_a_gain_has_no_value():
    gains = _two_cells_one_silent_in_the_window()
    gains["n_events_event_window"] = 0.0
    gains["gain_per_spike_event_window"] = np.nan
    day = mc.day_gains(gains).iloc[0]
    assert np.isnan(day["gain_per_spike_event_window"])
    assert np.isnan(day["share_positive_event_window"])


def _cell(
    animal: str,
    date: str,
    k: int,
    nats: float,
    spikes: float,
    window: tuple[float, float],
    why: str = "",
) -> dict:
    """One cell's gains of one comparison, by hand: ``window`` its nats and
    spikes in the event window, the rest outside it; 100 s held out."""
    row = {
        **dict.fromkeys(mc._GROUP, "x"),
        "animal": animal,
        "session_date": date,
        mr.CELL: k,
        "why_no_gain": why,
        "gain_nats": nats,
        "gain_per_spike": nats / spikes if spikes > 0 else np.nan,
        "gain_per_second": nats / 100.0,
        "n_events": spikes,
        "held_out_s": 100.0,
        "n_rows": 100,
        "n_session_folds": 5,
        "n_session_folds_with_gain": 0 if why else 5,
        "n_session_folds_without_gain": 5 if why else 0,
        "n_rows_not_common": 2,
        "n_train_rows_not_common": 3,
    }
    for r, g, s in (
        ("_event_window", *window),
        ("_outside_event_window", nats - window[0], spikes - window[1]),
    ):
        row[f"gain_nats{r}"] = g
        row[f"gain_per_spike{r}"] = g / s if s > 0 else np.nan
        row[f"n_events{r}"] = s
    return row


def _three_animals() -> pd.DataFrame:
    """Three animals' cells of one comparison. a1 has two days of different
    spike counts: day 1 two cells with many spikes and a small gain, day 2
    one cell with few spikes and a loss; so a1's pooled value (9 / 2010) is
    positive and the mean of its days' values (0.006 and -0.3) negative. a1
    also has a cell without a gain on day 2."""
    return pd.DataFrame(
        [
            _cell("a1", "20200101", 0, 10.0, 1000.0, (6.0, 200.0)),
            _cell("a1", "20200101", 1, 2.0, 1000.0, (1.0, 100.0)),
            _cell("a1", "20200102", 0, -3.0, 10.0, (-2.0, 5.0)),
            _cell(
                "a1", "20200102", 1, np.nan, 30.0, (np.nan, 8.0), "training fit failed"
            ),
            _cell("a2", "20200101", 0, 4.0, 400.0, (3.0, 100.0)),
            _cell("a2", "20200101", 1, -1.0, 100.0, (-1.0, 20.0)),
            _cell("a3", "20200103", 0, 1.0, 1000.0, (0.5, 300.0)),
        ]
    )


@pytest.mark.parametrize("value", list(mc.VALUES))
def test_an_animals_gain_is_pooled_over_its_cells_of_every_day(value):
    """The animal's value is the sum of its cells' nats over their summed
    held-out spikes (or seconds) over all its days, not the mean of its
    days' values; the share and the counts are over its cells."""
    gains = _three_animals()
    animals = mc.animal_gains(gains, value).set_index("animal")
    a1 = animals.loc["a1"]
    expected = {"gain_nats": 9.0, "gain_per_spike": 9.0 / 2010, "gain_per_second": 0.03}
    assert a1[value] == pytest.approx(expected[value])
    assert a1["fit_by"] == "animal" and a1["unit"] == "a1"
    assert a1["session_date"] == "" and a1["epoch"] == ""
    assert a1["share_positive"] == pytest.approx(2 / 3)
    assert a1["n_cells"] == 3 and a1["n_cells_without_value"] == 1
    assert a1["n_cells_without_value_training_fit_failed"] == 1
    assert a1["n_days"] == 2
    assert a1["n_events"] == 2010.0 and a1["n_rows"] == 300
    assert a1["n_session_folds"] == 20 and a1["n_session_folds_with_gain"] == 15
    # the day's not-common rows are those of one cell, summed over the days
    assert a1["n_rows_not_common"] == 4 and a1["n_train_rows_not_common"] == 6
    days = mc.day_gains(gains, "gain_per_spike")
    mean_of_days = days.loc[days["animal"] == "a1", "gain_per_spike"].mean()
    if value == "gain_per_spike":
        assert mean_of_days < 0 < a1[value]
    for r in mc.REGIONS:
        has = (gains["animal"] == "a1") & (gains["why_no_gain"] == "")
        assert a1[f"gain_per_spike{r}"] == pytest.approx(
            gains.loc[has, f"gain_nats{r}"].sum() / gains.loc[has, f"n_events{r}"].sum()
        )
    assert list(animals.index) == ["a1", "a2", "a3"]


def test_the_animals_regions_add_up_to_its_nats():
    animals = mc.animal_gains(_three_animals()).set_index("animal")
    nats = mc.animal_gains(_three_animals(), "gain_nats").set_index("animal")
    a, b = "_event_window", "_outside_event_window"
    np.testing.assert_allclose(
        animals["gain_nats" + a] + animals["gain_nats" + b], nats["gain_nats"]
    )


def test_a_cell_with_a_gain_but_no_held_out_spike_counts_in_the_animals_nats():
    """a1's day-2 cell has -3 nats and no held-out spike: it stays in the
    animal's sum per spike, (10 + 2 - 3) / 2000."""
    gains = _three_animals()
    silent = (gains["animal"] == "a1") & (gains["session_date"] == "20200102")
    silent &= gains[mr.CELL] == 0
    gains.loc[silent, ["n_events", "gain_per_spike"]] = [0.0, np.nan]
    gains.loc[silent, "n_events_event_window"] = 0.0
    gains.loc[silent, "n_events_outside_event_window"] = 0.0
    a1 = mc.animal_gains(gains).set_index("animal").loc["a1"]
    assert a1["gain_per_spike"] == pytest.approx(9.0 / 2000)
    assert a1["n_cells"] == 2 and a1["n_cells_in_sum_without_value"] == 1
    assert a1["n_cells_without_value_no_held_out_event"] == 1


def test_the_summary_is_the_animals_mean_with_the_plain_t_interval():
    """The summary is at the animal unit, as the rate and content series':
    the mean of the animals' pooled values with
    ``shared_statistics.animal_mean_interval``; the day-level columns are
    NaN there. The share and the regions are summarized the same way."""
    from continuum_swr_replay.analysis.shared_statistics import animal_mean_interval

    gains = _three_animals()
    animals = mc.animal_gains(gains).set_index("animal")
    row = mc.gain_summary(gains, n_draws=50, seed=0).iloc[0]
    want = animal_mean_interval(animals["gain_per_spike"])
    for c in ("estimate", "low", "high"):
        assert row[c] == pytest.approx(want[c])
    assert row["fit_by"] == "animal"
    assert row["n_units"] == 3 and row["n_animals"] == 3
    assert np.isnan(row["n_days"]) and np.isnan(row["day_p"])
    assert row["n_animals_positive"] == int((animals["gain_per_spike"] > 0).sum())
    share = animal_mean_interval(animals["share_positive"])
    for c in ("estimate", "low", "high"):
        assert row[f"share_positive_{c}"] == pytest.approx(share[c])
    for r in mc.REGIONS:
        region = animal_mean_interval(animals[f"gain_per_spike{r}"])
        for c in ("estimate", "low", "high"):
            assert row[f"gain_per_spike{r}_{c}"] == pytest.approx(region[c])
        assert row[f"gain_per_spike{r}_n_units"] == 3
    assert row["n_cells"] == 6 and row["n_cells_without_value"] == 1
    assert row["role"] == "x" and row["base"] == "x"


def _cell_in_one_fold(day: mr.DayRows, fold: int, epoch_only: str | None) -> mr.DayRows:
    """The day with a 4th cell that fires only in the visits of one fold
    (of one epoch when ``epoch_only``)."""
    folds = mc.day_folds(day.rows)
    rng = np.random.default_rng(11)
    where = folds == fold
    if epoch_only is not None:
        where &= day.rows["epoch"].to_numpy() == epoch_only
    extra = np.where(where, rng.poisson(0.05, len(day.rows)), 0)
    counts = np.column_stack([day.counts, extra]).astype(np.uint16)
    cells = pd.DataFrame(
        {
            mr.CELL: np.arange(counts.shape[1]),
            "sort_group_id": 0,
            "unit_id": np.arange(counts.shape[1]),
            "n_spikes_day": counts.sum(axis=0),
        }
    )
    return mr.DayRows(
        cells=cells,
        rows=day.rows,
        counts=counts,
        events=day.events,
        **md.spikeless_lead_in(day.rows, counts.shape[1]),
    )


def test_a_cell_whose_training_fit_fails_in_a_fold_is_recorded_and_the_rest_scored(
    small_day,
):
    day = _cell_in_one_fold(small_day, fold=2, epoch_only=None)
    scores = mc.heldout_scores(day, ["B0", "Q-event on B0"])
    failed = scores[(scores[mr.CELL] == 3) & (scores["fold"] == 2)]
    assert not failed["scored"].any()
    assert failed["reason"].str.startswith(f"{sc.TRAINING_FIT_FAILED}: ").all()
    assert failed["reason"].str.contains(mpfc_fit.NO_SPIKE).all()
    others = scores[~((scores[mr.CELL] == 3) & (scores["fold"] == 2))]
    assert others["scored"].all()
    refused = mc.refused_cells(scores)
    assert set(
        zip(refused["model"], refused["fold"], refused["n_cells"], strict=True)
    ) == {
        ("B0", 2, 1),
        ("Q-event on B0", 2, 1),
    }
    gains = mc.heldout_gains(
        scores, [c for c in mc.COMPARISONS if c.name == "Q-event on B0 against B0"]
    )
    cell = gains.set_index(mr.CELL).loc[3]
    assert cell["n_session_folds_without_gain"] == 2  # two epochs of fold 2
    assert json.loads(cell["why_no_gain_by_session_fold"])
    assert np.isfinite(cell["gain_nats"])  # from its other folds
    assert (
        gains.set_index(mr.CELL)
        .loc[[0, 1, 2], "n_session_folds_without_gain"]
        .eq(0)
        .all()
    )


def test_a_cell_whose_screen_fit_stays_at_the_step_limit_is_set_aside_in_the_fold(
    small_day, monkeypatch
):
    """The fold of 2026-12-03 (j16 20210709 fold 3, cell 20): one cell's fit
    at its starting log penalties ends at Newton's step limit (forced here: a
    one-step fit, with no continuation). The fold finishes: that cell is set
    aside, its rows not scored with the status and steps in the reason, and
    the other cells' scores are those of the fold without it."""
    from continuum_swr_replay.analysis.regression import (
        newton,
        per_response,
        response_start,
    )
    from continuum_swr_replay.analysis.replay_models.mpfc import io as mpfc_io

    monkeypatch.setattr(response_start, "SCREEN_CONTINUATION_ROUNDS", 0)
    real = per_response._fit_each

    def cell_2_at_the_step_limit(o, indices, rho, starts, summaries=False):
        """Cell 2's fits from zero (its screen fit, and its fit as a set-aside
        cell) take one Newton step."""
        if o.n_responses != 3 or starts is not None:
            return real(o, indices, rho, starts, summaries)
        if list(indices) == [2]:
            with monkeypatch.context() as patch:
                patch.setattr(newton, "NEWTON_MAX_STEPS", 1)
                return real(o, indices, rho, starts, summaries)
        fits = real(o, indices, rho, starts, summaries)
        fits[2] = cell_2_at_the_step_limit(o, np.array([2]), rho[[2]], None)[0]
        return fits

    monkeypatch.setattr(per_response, "_fit_each", cell_2_at_the_step_limit)
    model = ["Q-event on B0"]
    scores = mc.heldout_scores(small_day, model, folds=[2])
    cell = scores[scores[mr.CELL] == 2]
    assert not cell["scored"].any()
    assert set(cell["fold_status"]) == {newton.STEP_LIMIT}
    assert (
        cell["reason"]
        .str.startswith(
            f"{sc.TRAINING_FIT_FAILED}: {newton.STEP_LIMIT}; {newton.STEP_LIMIT} after 1 "
            "Newton steps at its reference log penalties ["
        )
        .all()
    )
    assert cell["reason"].str.endswith(": no search").all()
    others = scores[scores[mr.CELL] != 2].reset_index(drop=True)
    assert others["scored"].all()
    without = mc.heldout_scores(
        mpfc_io.subset_cells(small_day, [0, 1]), model, folds=[2]
    )
    np.testing.assert_allclose(
        others["log_likelihood"], without["log_likelihood"], rtol=1e-9, atol=0
    )


def test_a_cell_silent_in_an_epochs_training_rows_is_not_scored_there(small_day):
    day = _cell_in_one_fold(small_day, fold=1, epoch_only=md.EPOCHS[0])
    scores = mc.heldout_scores(day, ["B0"])
    cell = scores[scores[mr.CELL] == 3]
    # its spikes are in fold 1's visits of epoch 0: fold 1's training rows
    # hold none (its fit is not kept); in the other folds it is silent in
    # epoch 1's training rows (no baseline there) and scored in epoch 0
    in_fold = cell[cell["fold"] == 1]
    assert in_fold["reason"].str.startswith(sc.TRAINING_FIT_FAILED).all()
    other = cell[(cell["fold"] != 1)]
    epoch1 = other[other["epoch"] == md.EPOCHS[1]]
    assert epoch1["reason"].str.contains(mpfc_fit.SILENT_EPOCH, regex=False).all()
    epoch0 = other[other["epoch"] == md.EPOCHS[0]]
    assert epoch0["scored"].all()


def test_a_kernel_without_data_on_a_cells_training_rows_gives_that_cell_no_gain():
    """The model review's F2 in a fold: ``E_lfp_only``'s events lie in epoch 2
    only and cell 3 is silent there, so the kernel is out of cell 3's
    training fits (``DayFit.cell_terms_left_out``): its score rows carry the
    term in ``terms_left_out`` and the comparison of Q-lfp-only against
    Q-kinds has no gain for it (``term not fitted``), not a gain of 0; the
    other cells have theirs."""
    day = md.day_rows(41, n_visits=20, visit_s=1.0, events_per_visit=4)
    events = dict(day.events)
    lo = events["E_lfp_only"]
    events["E_lfp_only"] = lo[lo["epoch"] == md.EPOCHS[1]].reset_index(drop=True)
    day = dataclasses.replace(day, events=events)
    rates = np.random.default_rng(2).uniform(10, 30, 4)
    day = md.with_counts(day, lambda b: np.full(1, np.log(rates[b] * md.STEP)), 4, 9)
    counts = day.counts.copy()
    counts[day.rows["epoch"].to_numpy() == md.EPOCHS[1], 3] = 0
    day = dataclasses.replace(day, counts=counts, events=events)
    comparison = [
        c for c in mc.COMPARISONS if c.name == "Q-lfp-only on B0 against Q-kinds on B0"
    ]
    scores = mc.heldout_scores(day, mc.models_of(comparison))
    key = mpfc_models.kernel_key("E_lfp_only")
    larger = scores[scores["model"] == "Q-lfp-only on B0"]
    left = larger.set_index(mr.CELL)["terms_left_out"].map(json.loads)
    assert all(left.loc[3].map(lambda d: d == {key: mpfc_fit.KERNEL_ZERO_ON_CELL_ROWS}))
    assert all(left.loc[[0, 1, 2]].map(lambda d: d == {}))
    gains = mc.heldout_gains(scores, comparison).set_index(mr.CELL)
    assert np.isnan(gains.loc[3, "gain_nats"])
    # epoch 2 is not scored (cell 3 silent there); epoch 1 has no gain
    assert gains.loc[3, "why_no_gain"].split("; ") == [
        sc.NOT_SCORED,
        sc.TERM_NOT_FITTED,
    ]
    assert np.isfinite(gains.loc[[0, 1, 2], "gain_nats"]).all()


def test_a_fold_whose_smoothness_search_did_not_converge_gives_no_score(monkeypatch):
    """The assessment review's F2 (2026-12-02, its E1(a): with the
    interleaved iteration cut to 2 steps, all 10 cells' fold searches stopped
    at the iteration limit with their log penalties equal to the full fit's
    and a converged Newton fit, so all 10 would be scored). A cell whose fold
    search did not converge is not scored in that fold ("training fit
    failed", with the search's reason); a model with no search (B0) is
    scored."""
    day = sim.draw_response(
        md.day_rows(41, n_visits=20, visit_s=1.0, events_per_visit=4, n_cells=4),
        "nonlocal_truth",
        seed=41,
    ).day
    real = mpfc_fit.fit_day

    def cut_short(*args, **kwargs):
        return real(*args, **kwargs, control=InterleavedControl(max_iterations=1))

    monkeypatch.setattr(mpfc_fit, "fit_day", cut_short)
    scores = mc.heldout_scores(day, ["B0", "Q-event on B0"])
    assert scores.loc[scores["model"] == "B0", "scored"].all()
    fitted = scores[scores["model"] == "Q-event on B0"]
    assert not fitted["scored"].any()
    assert fitted["reason"].str.startswith(f"{sc.TRAINING_FIT_FAILED}: ").all()
    assert fitted["reason"].str.contains(mpfc_fit.SEARCH_NOT_CONVERGED).all()
    assert fitted["reason"].str.contains("iteration limit").all()
    assert set(fitted["fold_status"]) == {mpfc_fit.SEARCH_NOT_CONVERGED}
    gains = mc.heldout_gains(
        scores, [c for c in mc.COMPARISONS if c.name == "Q-event on B0 against B0"]
    )
    assert gains["gain_nats"].isna().all()
    assert set(gains["why_no_gain"]) == {sc.TRAINING_FIT_FAILED}


def test_a_folds_reml_fit_takes_nothing_from_the_full_day_fit():
    """The assessment review's F1: each fold's search started at the full-day
    fit's log penalties, and the interleaved iteration does not move a block
    in its penalty's null space, so a kernel the full fit (which saw the
    held-out rows) shrank flat stayed flat in every fold. Under ``"reml"`` a
    fold's fit now starts where a fit with no parent starts: the scores are
    the same whatever log penalties the full-day fits hold, and with none."""
    day = sim.draw_response(
        md.day_rows(2, n_visits=20, visit_s=1.0, events_per_visit=3, n_cells=4),
        "nonlocal_truth",
        seed=2,
    ).day
    models = ["Q-event on B0"]
    prepared = mpfc_design.prepare_day(day)
    full = mpfc_fit.fit_day("Q-event on B0", prepared)
    rng = np.random.default_rng(0)
    other = dataclasses.replace(full, rho=rng.uniform(-8.0, 8.0, full.rho.shape))
    alone = mc.heldout_scores(day, models)
    given = mc.heldout_scores(day, models, full_fits={"Q-event on B0": full})
    moved = mc.heldout_scores(day, models, full_fits={"Q-event on B0": other})
    pd.testing.assert_frame_equal(given, alone)
    pd.testing.assert_frame_equal(moved, alone)
    assert set(alone["fold_search"]) == {"initial start"}
    assert alone["scored"].all()


def _recorded_fits(monkeypatch) -> list[dict]:
    """Every ``fit_day`` call: the model, the training day, the parent given
    and the fit returned."""
    calls = []
    real = mpfc_fit.fit_day

    def recorded(model, prepared, **kwargs):
        fit = real(model, prepared, **kwargs)
        calls.append(
            {
                "model": fit.model.name,
                "day": prepared,
                "parent": kwargs.get("parent"),
                "fit": fit,
            }
        )
        return fit

    monkeypatch.setattr(mpfc_fit, "fit_day", recorded)
    return calls


def _parent_day():
    return sim.draw_response(
        md.day_rows(2, n_visits=20, visit_s=1.0, events_per_visit=3, n_cells=4),
        "nonlocal_truth",
        seed=2,
    ).day


def test_with_parent_starts_each_fold_fit_starts_from_its_parents_fit_in_the_fold(
    monkeypatch,
):
    """``fold_starts="parent"``: a fold's fits are made parents first, and
    each child's search starts from its parent's fit of the SAME fold (the
    fit on the same training rows), never from another fold's or a full-day
    fit; a model with no parent (B0) or whose parent is not compared starts
    cold. Under ``"cold"`` (the default) no fit is given a parent. The scores
    and every table record the start."""
    day = _parent_day()
    models = ["Q-lfp-only on B0", "Q-kinds on B0", "B0"]
    calls = _recorded_fits(monkeypatch)
    scores = mc.heldout_scores(day, models, folds=[0, 2], fold_starts="parent")
    assert [c["model"] for c in calls] == [
        "B0",
        "Q-kinds on B0",
        "Q-lfp-only on B0",
    ] * 2
    for fold in range(2):
        b0, kinds, lfp_only = calls[3 * fold : 3 * fold + 3]
        assert b0["parent"] is None
        assert kinds["parent"] is b0["fit"] and lfp_only["parent"] is kinds["fit"]
        assert b0["day"] is kinds["day"] is lfp_only["day"]  # the fold's rows
    assert calls[0]["day"] is not calls[3]["day"]
    search = scores.groupby("model")["fold_search"].unique()
    assert list(search["Q-lfp-only on B0"]) == ["parent start"]
    assert set(scores["fold_starts"]) == {"parent"}
    # a model whose parent is not compared starts cold
    calls.clear()
    alone = mc.heldout_scores(
        day, ["Q-lfp-only on B0"], folds=[0], fold_starts="parent"
    )
    assert calls[0]["parent"] is None
    assert set(alone["fold_search"]) == {"initial start"}
    # the default: cold, in the order given
    calls.clear()
    cold = mc.heldout_scores(day, models, folds=[0])
    assert [c["model"] for c in calls] == models
    assert all(c["parent"] is None for c in calls)
    assert set(cold["fold_starts"]) == {"cold"}
    comparison = [
        c for c in mc.COMPARISONS if c.name == "Q-lfp-only on B0 against Q-kinds on B0"
    ]
    gains = mc.heldout_gains(scores, comparison)
    for table in (
        gains,
        mc.day_gains(gains),
        mc.gain_summary(gains, n_draws=20, seed=0),
    ):
        assert set(table["fold_starts"]) == {"parent"}
    with pytest.raises(ValueError, match="fold_starts"):
        mc.heldout_gains(pd.concat([scores, cold], ignore_index=True), comparison)


def test_a_fold_start_is_refused_unless_cold_or_parent_and_parent_under_held():
    day = _parent_day()
    with pytest.raises(ValueError, match="fold_starts"):
        mc.heldout_scores(day, ["B0"], fold_starts="full")
    with pytest.raises(ValueError, match="held"):
        mc.heldout_scores(
            day,
            ["B0"],
            heldout=sc.HeldoutSettings(penalties="held"),
            fold_starts="parent",
        )


@pytest.mark.parametrize("fold_starts", ["cold", "parent"])
def test_with_either_fold_start_a_folds_reml_fit_takes_nothing_from_full_day_fits(
    fold_starts,
):
    """Under ``"reml"`` the full-day fits are not read with either start:
    arbitrary log penalties in them change no score."""
    day = _parent_day()
    models = ["Q-kinds on B0", "Q-lfp-only on B0"]
    prepared = mpfc_design.prepare_day(day)
    full = {"Q-kinds on B0": mpfc_fit.fit_day("Q-kinds on B0", prepared)}
    full["Q-lfp-only on B0"] = mpfc_fit.fit_day(
        "Q-lfp-only on B0", prepared, parent=full["Q-kinds on B0"]
    )
    rng = np.random.default_rng(1)
    other = {
        k: dataclasses.replace(f, rho=rng.uniform(-8.0, 8.0, f.rho.shape))
        for k, f in full.items()
    }

    def scores(full_fits):
        return mc.heldout_scores(
            day, models, folds=[1], full_fits=full_fits, fold_starts=fold_starts
        )

    alone = scores(None)
    pd.testing.assert_frame_equal(scores(full), alone)
    pd.testing.assert_frame_equal(scores(other), alone)


@pytest.mark.parametrize("penalties", ["reml", "held"])
def test_the_folds_scored_apart_put_together_are_the_whole_days_scores(
    small_day, penalties
):
    """A fold is cut from the whole day with the same rotation whichever
    folds are scored: the folds scored one at a time, put together in fold
    order, are the scores of every fold at once."""
    heldout = sc.HeldoutSettings(penalties=penalties)
    models = ["B0", "Q-event on B0"]
    prepared = mpfc_design.prepare_day(small_day)
    full = {"B0": mpfc_fit.fit_day("B0", prepared)}
    full["Q-event on B0"] = mpfc_fit.fit_day(
        "Q-event on B0", prepared, parent=full["B0"]
    )

    def scores(folds=None):
        return mc.heldout_scores(
            small_day, models, heldout=heldout, full_fits=full, offset=1, folds=folds
        )

    whole = scores()
    parts = [scores([k]) for k in range(heldout.n_folds)]
    for k, part in enumerate(parts):
        assert set(part["fold"]) == {k}
    pd.testing.assert_frame_equal(pd.concat(parts, ignore_index=True), whole)
    # several folds: their rows of the whole call, in its order
    pd.testing.assert_frame_equal(
        scores([3, 1]), whole[whole["fold"].isin([1, 3])].reset_index(drop=True)
    )
    with pytest.raises(ValueError, match="fold"):
        scores([heldout.n_folds])


# --- Progress ---------------------------------------------------------------------------------


def test_each_models_fold_fit_reports_its_progress_as_it_finishes(
    small_day, monkeypatch
):
    """``progress`` is called once per model and fold, right after that
    model's fold fit and score (before the next fit starts), with the day,
    the fold, the model, its place, the seconds of the fit and of the score,
    and the cells fitted and not converged; the scores are those of a call
    without it."""
    models = ["B0", "Q-event on B0"]
    plain = mc.heldout_scores(small_day, models, folds=[1, 3])
    fits = []
    real = mpfc_fit.fit_day

    def counted(*args, **kwargs):
        fits.append(1)
        return real(*args, **kwargs)

    monkeypatch.setattr(mpfc_fit, "fit_day", counted)
    seen = []

    def progress(record):
        seen.append(record | {"fits_so_far": len(fits)})

    scores = mc.heldout_scores(small_day, models, folds=[1, 3], progress=progress)
    pd.testing.assert_frame_equal(scores, plain)
    assert [
        (r["fold"], r["model"], r["place"], r["n_models"], r["fits_so_far"])
        for r in seen
    ] == [
        (1, "B0", 1, 2, 1),
        (1, "Q-event on B0", 2, 2, 2),
        (3, "B0", 1, 2, 3),
        (3, "Q-event on B0", 2, 2, 4),
    ]
    for r in seen:
        assert (r["animal"], r["session_date"]) == md.DAY
        assert r["fit_s"] >= 0 and r["score_s"] >= 0
        assert (r["n_cells"], r["n_cells_fitted"], r["n_cells_not_converged"]) == (
            3,
            3,
            0,
        )
        assert r["refused"] == ""
    # a cell not converged is counted
    day = _cell_in_one_fold(small_day, fold=2, epoch_only=None)
    seen.clear()
    mc.heldout_scores(day, ["B0"], folds=[2], progress=progress)
    assert (seen[0]["n_cells"], seen[0]["n_cells_fitted"]) == (4, 3)
    assert mc.progress_line(seen[0]).startswith(
        f"{md.DAY[0]}/{md.DAY[1]} fold 2: model 1/1 B0: fit "
    )


# --- Settings ---------------------------------------------------------------------------------


@pytest.mark.parametrize("penalties", ["held", "reml"])
def test_held_and_reml_penalties_run_and_every_table_records_the_settings(penalties):
    day = sim.draw_response(
        md.day_rows(2, n_visits=20, visit_s=1.0, events_per_visit=3, n_cells=4),
        "nonlocal_truth",
        seed=2,
    ).day
    comparison = [c for c in mc.COMPARISONS if c.name == "Q-event on B0 against B0"]
    heldout = sc.HeldoutSettings(penalties=penalties)
    scores = mc.heldout_scores(day, mc.models_of(comparison), heldout=heldout)
    gains = mc.heldout_gains(scores, comparison)
    days = mc.day_gains(gains)
    summary = mc.gain_summary(gains, n_draws=50, seed=0)
    for table in (scores, gains, days, summary):
        assert set(table["penalties"]) == {penalties}
        assert set(table["n_folds"]) == {sc.N_FOLDS}
        assert set(table["block_visits"]) == {sc.BLOCK_VISITS}
    for table in (scores, gains, days):
        assert table["settings"].nunique() == 1
    fitted = scores[scores["model"] == "Q-event on B0"]
    expected = 1 if penalties == "reml" else 0
    assert set(fitted["n_blocks_reml_in_fold_fit"]) == {expected}
    assert summary.loc[0, "role"] == "alone" and summary.loc[0, "base"] == "B0"
    assert summary.loc[0, "n_units"] == 1


# --- Simulated directions (slow) ---------------------------------------------------------------

#: The simulated day of the direction tests: 2 epochs of 40 visits of 1.5 s,
#: 4 events per visit (alternately SWR and No SWR; each SWR event's ripple
#: 20 ms before it; one LFP-only ripple per visit), 6 cells, every cell
#: responding to the planted response (median size 1, log rate ratio). Each
#: cell chooses its own smoothness (``fit_day``'s default); the same
#: directions with a minority of responders are the ``_minority`` tests below.
_NUISANCE = sim.Nuisance(response_median=1.0, share_responding=1.0)


def _simulated(scenario: str, seed: int) -> sim.SimulatedDay:
    day = md.day_rows(seed, n_visits=40, visit_s=1.5, events_per_visit=4, n_cells=6)
    return sim.draw_response(day, scenario, seed=seed, nuisance=_NUISANCE)


def _gains(
    scenario: str, seed: int, names: list[str]
) -> tuple[pd.DataFrame, sim.SimulatedDay]:
    drawn = _simulated(scenario, seed)
    comparisons = [c for c in mc.COMPARISONS if c.name in names]
    scores = mc.heldout_scores(drawn.day, mc.models_of(comparisons))
    return mc.heldout_gains(scores, comparisons), drawn


def _pivot(gains: pd.DataFrame) -> pd.DataFrame:
    return gains.pivot(index=mr.CELL, columns="comparison", values="gain_per_spike")


_ALONE = "Q-event on B0 against B0"
_ALONE_ONLY = [c for c in mc.COMPARISONS if c.name == "Q-event on B0 against B0"]
_RIVAL = "Q-event on B0 against Q-lfp on B0"
_CONTROL = "Q-control on B0 against Q-lfp on B0"


@pytest.mark.slow
def test_with_nothing_planted_q_event_gains_nothing_beyond_its_noise():
    """Simulation numbers (``nothing``, the session base, 6 cells, the default
    held-out path: each cell's own REML choice in each fold, from mgcv's
    starting values; mean over cells of Q-event's gain over B0 in nats per
    held-out spike, its SE over cells; 2026-12-02): seed 21 +0.0004 (SE
    0.0004), seed 22 -0.0001 (0.0003), seed 23 -0.0025 (0.0017, one cell
    -0.0105); seeds 24 and 25 (not run here) -0.0002 (0.0001) and -0.0001
    (0.0001). The session base lacks the planted visit terms, which a kernel
    can partly take. One-sided: the mean is below twice its SE."""
    for seed in (21, 22, 23):
        gains, _ = _gains("nothing", seed, [_ALONE])
        x = _pivot(gains)[_ALONE].dropna()
        assert x.size == 6
        assert x.mean() < 2 * x.std(ddof=1) / np.sqrt(x.size), (
            seed,
            x.round(4).tolist(),
        )


@pytest.mark.slow
@pytest.mark.parametrize("fold_starts", ["cold", "parent"])
def test_with_nothing_planted_the_folds_own_choice_gains_nothing(fold_starts):
    """The assessment review's E5 (2026-12-02): nothing planted, 10 cells, 2
    epochs of 40 visits of 1.5 s, seeds 31 to 35, Q-event on B0 against B0,
    gain per held-out spike. With each fold's search started at the full
    fit's log penalties the day means were +0.00031, +0.00048, -0.00035,
    -0.00030, +0.00056 (mean +0.00014; every kernel the full fit shrank flat
    stayed flat in all 140 fold fits); started at mgcv's initial values
    +0.00031, -0.00013, -0.00225, -0.00062, +0.00055 (mean -0.00043). The
    mean over the 50 cells is not above zero by more than its standard
    error, with each fold's search started cold (the default) and from the
    parent's fit in the same fold (``fold_starts="parent"``; B0, Q-event on
    B0's parent, has no smoothness of its own, so the kernel starts at its
    mgcv starting values under both)."""
    gains = []
    for seed in (31, 32, 33, 34, 35):
        raw = md.day_rows(
            seed, n_visits=40, visit_s=1.5, events_per_visit=4, n_cells=10
        )
        day = sim.draw_response(raw, "nothing", seed=seed).day
        scores = mc.heldout_scores(
            day, mc.models_of(_ALONE_ONLY), fold_starts=fold_starts
        )
        x = _pivot(mc.heldout_gains(scores, _ALONE_ONLY))[_ALONE]
        assert x.notna().all()
        gains.append(x.to_numpy())
    x = np.concatenate(gains)
    mean, se = x.mean(), x.std(ddof=1) / np.sqrt(x.size)
    print(
        f"{fold_starts}: mean gain per held-out spike {mean:+.5f} (SE {se:.5f}, "
        f"{x.size} cells)"
    )
    assert mean < se, (mean, se)


@pytest.mark.slow
def test_a_response_on_the_nonlocal_events_favors_q_event_over_the_base_and_q_lfp():
    gains, drawn = _gains("nonlocal_truth", 31, [_ALONE, _RIVAL])
    table = _pivot(gains)
    (response,) = drawn.planted.responses.values()
    responding = response.size != 0
    assert (table.loc[responding, _ALONE] > 0).mean() > 0.5
    assert table.loc[responding, _RIVAL].mean() > 0
    assert mc.day_gains(gains).set_index("comparison").loc[_RIVAL, "gain_per_spike"] > 0


@pytest.mark.slow
def test_a_response_on_the_lfps_swrs_favors_q_lfp_in_the_rival():
    gains, drawn = _gains("lfp_truth", 31, [_RIVAL])
    table = _pivot(gains)
    (response,) = drawn.planted.responses.values()
    responding = response.size != 0
    assert table.loc[responding, _RIVAL].mean() < 0
    assert mc.day_gains(gains).set_index("comparison").loc[_RIVAL, "gain_per_spike"] < 0


@pytest.mark.slow
def test_a_response_on_the_no_swr_events_alone_gives_q_control_a_gain_over_q_lfp():
    gains, drawn = _gains("noswr_only", 31, [_CONTROL])
    table = _pivot(gains)
    (response,) = drawn.planted.responses.values()
    responding = response.size != 0
    assert (table.loc[responding, _CONTROL] > 0).mean() > 0.5
    assert (
        mc.day_gains(gains).set_index("comparison").loc[_CONTROL, "gain_per_spike"] > 0
    )


#: Each SWR event's ripple lead over its start (s), drawn per event: the
#: timing comparison (Q-kinds against Q-lfp-start) reads something only when
#: the lead varies from event to event (a constant lead shifts the kernel).
_JITTER = (-0.04, 0.08)
_TIMING = "Q-kinds on B0 against Q-lfp-start on B0"
_HEADLINE_B6 = "Q-event against Q-lfp"


def test_a_jittered_ripple_lead_moves_only_the_ripples():
    """``mpfc_days.day_rows(ripple_lead_s=(low, high))`` draws each SWR
    event's ripple lead from a stream of its own: the rows, the non-local
    events and the LFP-only ripples are those of the constant day (whose
    default is the 20 ms of the earlier days), and only the SWR events'
    ripples move, by a lead within the range."""
    plain = md.day_rows(31, n_visits=6, visit_s=1.5, events_per_visit=4)
    same = md.day_rows(
        31, n_visits=6, visit_s=1.5, events_per_visit=4, ripple_lead_s=0.02
    )
    moved = md.day_rows(
        31, n_visits=6, visit_s=1.5, events_per_visit=4, ripple_lead_s=_JITTER
    )
    for name in plain.events:
        pd.testing.assert_frame_equal(plain.events[name], same.events[name])
    pd.testing.assert_frame_equal(plain.rows, moved.rows)
    keep = [c for c in plain.events["E_swr"] if c != "lfp_start_s"]
    pd.testing.assert_frame_equal(
        plain.events["E_swr"][keep], moved.events["E_swr"][keep]
    )
    pd.testing.assert_frame_equal(
        plain.events["E_lfp_only"], moved.events["E_lfp_only"]
    )
    swr = moved.events["E_swr"]
    lead = (swr["event_start_s"] - swr["lfp_start_s"]).to_numpy()
    assert lead.min() >= _JITTER[0] - 1e-9 and lead.max() <= _JITTER[1] + 1e-9
    assert np.ptp(lead) > 0.05
    ripples = moved.events["E_lfp"].merge(
        swr[["epoch", "lfp_start_s"]],
        left_on=["epoch", "event_start_s"],
        right_on=["epoch", "lfp_start_s"],
    )
    assert len(ripples) == len(swr)
    np.testing.assert_allclose(
        ripples["event_end_s"] - ripples["event_start_s"], 0.08, atol=1e-9
    )


def _jittered_gains(scenario: str, seed: int, names: list[str]):
    day = md.day_rows(
        seed,
        n_visits=40,
        visit_s=1.5,
        events_per_visit=4,
        n_cells=6,
        ripple_lead_s=_JITTER,
    )
    drawn = sim.draw_response(day, scenario, seed=seed, nuisance=_NUISANCE)
    comparisons = [c for c in mc.COMPARISONS if c.name in names]
    scores = mc.heldout_scores(drawn.day, mc.models_of(comparisons))
    return mc.heldout_gains(scores, comparisons), drawn


@pytest.mark.slow
def test_with_jittered_ripples_a_response_on_the_lfps_swrs_favors_q_lfp_start():
    """The assessment review's F3: with every ripple 20 ms before its event the
    timing comparison read about 0 under both truths. With each ripple's lead
    drawn over -40 to +80 ms (seed 31, every cell responding, B0; simulation
    numbers, ``lfp_truth`` paired with ``nonlocal_truth``): the gain of
    Q-kinds over Q-lfp-start per held-out spike, day mean -0.017, 2 of 6
    cells above 0 (+0.0001 with the constant lead)."""
    gains, drawn = _jittered_gains("lfp_truth", 31, [_TIMING])
    table = _pivot(gains)
    (response,) = drawn.planted.responses.values()
    responding = response.size != 0
    assert table.loc[responding, _TIMING].mean() < 0
    assert (
        mc.day_gains(gains).set_index("comparison").loc[_TIMING, "gain_per_spike"] < 0
    )


@pytest.mark.slow
def test_with_jittered_ripples_a_response_on_the_nonlocal_events_favors_q_kinds():
    """The mirror (seed 31, as above): the gain of Q-kinds over Q-lfp-start,
    day mean +0.010, 4 of 6 cells above 0 (+0.0001 with the constant lead)."""
    gains, drawn = _jittered_gains("nonlocal_truth", 31, [_TIMING])
    table = _pivot(gains)
    (response,) = drawn.planted.responses.values()
    responding = response.size != 0
    assert table.loc[responding, _TIMING].mean() > 0
    assert (
        mc.day_gains(gains).set_index("comparison").loc[_TIMING, "gain_per_spike"] > 0
    )


@pytest.mark.slow
def test_on_the_full_base_a_response_on_the_nonlocal_events_favors_q_event():
    """The headline rival on the full base B6 (the other direction tests are
    on B0; seed 31, every cell responding): the gain of Q-event over Q-lfp,
    day mean +0.047, 6 of 6 cells above 0 (simulation numbers)."""
    gains, drawn = _gains("nonlocal_truth", 31, [_HEADLINE_B6])
    table = _pivot(gains)
    (response,) = drawn.planted.responses.values()
    responding = response.size != 0
    assert table.loc[responding, _HEADLINE_B6].mean() > 0
    assert (
        mc.day_gains(gains).set_index("comparison").loc[_HEADLINE_B6, "gain_per_spike"]
        > 0
    )


#: The minority case: 10 cells, each responding with probability 0.3 (median
#: size 1), each cell its own smoothness.
_MINORITY = sim.Nuisance(response_median=1.0, share_responding=0.3)


def _minority_gains(scenario: str, seed: int, names: list[str]):
    day = md.day_rows(seed, n_visits=40, visit_s=1.5, events_per_visit=4, n_cells=10)
    drawn = sim.draw_response(day, scenario, seed=seed, nuisance=_MINORITY)
    comparisons = [c for c in mc.COMPARISONS if c.name in names]
    scores = mc.heldout_scores(drawn.day, mc.models_of(comparisons))
    table = _pivot(mc.heldout_gains(scores, comparisons))
    responding = np.zeros(table.shape[0], dtype=bool)
    for response in drawn.planted.responses.values():
        responding |= response.size != 0
    return table, responding


@pytest.mark.slow
def test_minority_a_response_on_the_nonlocal_events_favors_q_event():
    table, responding = _minority_gains("nonlocal_truth", 31, [_ALONE, _RIVAL])
    assert responding.sum() >= 2
    assert (table.loc[responding, _ALONE] > 0).mean() > 0.5
    assert table.loc[responding, _RIVAL].mean() > 0


@pytest.mark.slow
def test_minority_a_response_on_the_lfps_swrs_favors_q_lfp():
    table, responding = _minority_gains("lfp_truth", 31, [_RIVAL])
    assert responding.sum() >= 2
    assert table.loc[responding, _RIVAL].mean() < 0


@pytest.mark.slow
def test_minority_a_response_on_the_no_swr_events_gives_q_control_a_gain():
    table, responding = _minority_gains("noswr_only", 31, [_CONTROL])
    assert responding.sum() >= 2
    assert (table.loc[responding, _CONTROL] > 0).mean() > 0.5


# --- The time since arrival of the held-out rows (rule 5) --------------------------


def test_the_held_out_rows_are_clamped_to_the_folds_training_range():
    """``clamp_arrival`` is the shared clamp (``series_comparison.
    clamp_arrival_to_training``) with the day as the unit of the fit: a
    held-out row later than every training row of the day in the fold is
    read at the training rows' largest time since arrival; the others are
    unchanged, and each epoch counts its rows clamped and the largest
    clamp."""
    prepared = mpfc_design.prepare_day(md.day_rows(0, n_visits=6, n_cells=2))
    t = prepared.rows[sf.ARRIVAL].to_numpy()
    # fold 1: the rows later than 0.8 s after arrival, and in the second
    # epoch's last visit every row (so that epoch has held-out rows inside
    # the training range too); the day's training rows end at 0.8 s
    second = prepared.session_index == 1
    last_visit = second & (prepared.rows[sf.UNIT].to_numpy() == 5)
    folds = np.where((t > 0.8) | last_visit, 1, 0)
    held, clamps = mc.clamp_arrival(prepared, folds, 1)
    top = t[folds == 0].max()
    assert top <= 0.8
    assert len(held) == int((folds == 1).sum())
    np.testing.assert_allclose(held[sf.ARRIVAL], np.minimum(t[folds == 1], top))
    for e, key in enumerate(prepared.sessions):
        mine = t[(folds == 1) & (prepared.session_index == e)]
        late = mine > top
        assert late.any() and (~late).any() if e == 1 else late.all()
        assert clamps[key] == {
            "n_arrival_clamped": int(late.sum()),
            "max_arrival_clamp_s": pytest.approx(float((mine - top).max())),
        }
    # the other columns are the rows' own
    pd.testing.assert_frame_equal(
        held.drop(columns=sf.ARRIVAL).reset_index(drop=True),
        prepared.rows.loc[folds == 1].drop(columns=sf.ARRIVAL).reset_index(drop=True),
    )


def test_the_score_rows_record_the_clamp():
    day = md.with_counts(
        md.day_rows(5, n_visits=12, visit_s=0.4, events_per_visit=2),
        lambda b: np.log(20.0 * md.STEP),
        2,
        seed=1,
    )
    scores = mc.heldout_scores(day, ["B0", "B1"], folds=[0])
    assert {"n_arrival_clamped", "max_arrival_clamp_s"} <= set(scores.columns)
    assert (scores["n_arrival_clamped"] >= 0).all()
    assert scores["max_arrival_clamp_s"].notna().all()


def test_the_arrival_basis_is_the_runs_range():
    """The arrival curve's basis spans 0 to the settings' arrival range
    (``series_form.clock_basis``): 51 functions to 60 s by default, 43 to
    20 s (the basis before the cap)."""
    for hi, n in ((60.0, 51), (20.0, 43)):
        settings = dataclasses.replace(
            mpfc_models.default_settings(), arrival_range_s=hi
        )
        for key in (mpfc_models.ARRIVAL_KEY, mpfc_models.REWARD_EFFECT_KEY):
            (term,) = mpfc_models.TERMS[key].build(settings)
            assert term.lo == pytest.approx(np.log(settings.axis_constant_s))
            assert term.hi == pytest.approx(np.log(hi + settings.axis_constant_s))
            assert term.n_basis == n
