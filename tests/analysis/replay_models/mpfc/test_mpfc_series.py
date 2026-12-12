"""The mPFC series: its table of models, the design of a day, the fit over a
day's cells and the readings of one fit, on synthetic days."""

from __future__ import annotations

from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
import pytest

from continuum_swr_replay.analysis.regression import collinearity, newton
from continuum_swr_replay.analysis.regression.bands import simultaneous_band
from continuum_swr_replay.analysis.regression.interleaved import InterleavedControl
from continuum_swr_replay.analysis.regression.likelihoods import Poisson
from continuum_swr_replay.analysis.regression.penalty_search import (
    select_penalties,
)
from continuum_swr_replay.analysis.regression.reml import (
    PenaltyBlock,
    SessionData,
)
from continuum_swr_replay.analysis.regression.responses import fit_responses
from continuum_swr_replay.analysis.regression.runtime import in_float64
from continuum_swr_replay.analysis.replay_models import series_form as sf
from continuum_swr_replay.analysis.replay_models import series_readings as sr
from continuum_swr_replay.analysis.replay_models.mpfc import design as mpfc_design
from continuum_swr_replay.analysis.replay_models.mpfc import fit as mpfc_fit
from continuum_swr_replay.analysis.replay_models.mpfc import (
    io as mio,
)
from continuum_swr_replay.analysis.replay_models.mpfc import models as mpfc_models
from continuum_swr_replay.analysis.replay_models.mpfc import readings as mpfc_readings
from continuum_swr_replay.analysis.replay_models.mpfc import rows as mr
from continuum_swr_replay.analysis.replay_models.mpfc import (
    simulation as sim,
)
from continuum_swr_replay.analysis.replay_models.mpfc import (
    summaries as mss,
)
from continuum_swr_replay.analysis.replay_models.mpfc.validation import (
    synthetic_days as md,
)

BASELINE = float(np.log(20.0 * md.STEP))


# --- The table of models ---------------------------------------------------------


def _table() -> dict[str, mpfc_models.MpfcModel]:
    return {**mpfc_models.MODELS, **mpfc_models.VARIANTS}


@pytest.mark.parametrize("name", list(_table()))
def test_each_model_is_its_parents_terms_and_its_own(name):
    table = _table()
    model = table[name]
    if model.parent is None:
        assert model.terms == (mpfc_models.SESSION_KEY,)
        return
    parent = table[model.parent]
    added = model.added(table)
    assert model.terms == (*parent.terms, *added)
    assert added


def test_the_table_has_the_plans_models():
    assert list(mpfc_models.MODELS) == [
        *(f"B{i}" for i in range(7)),
        "Q-event",
        "Q-kinds",
        "Q-lfp",
        "Q-control",
        "Q-lfp-only",
        "Q-lfp-only matched",
        "Q-lfp-start",
        "Q-content",
        "Q-reward",
        "Q-place",
        "Q-place-content",
        "joint",
    ]
    assert mpfc_models.MODELS["Q-control"].added(mpfc_models.MODELS) == (
        mpfc_models.kernel_key("E_noswr"),
    )
    # the event's length is in no model (the lead, 2026-12-03 16:40 PST)
    assert mpfc_models.WEIGHTS == (
        "current",
        "near_well",
        "near_trunk",
        "far_trunk",
        "rec",
        "rew",
    )
    assert set(mpfc_models.MODELS["joint"].terms) - set(
        mpfc_models.MODELS["Q-kinds"].terms
    ) == {
        mpfc_models.kernel_key("E_lfp_only"),
        *(
            mpfc_models.kernel_key(s, w)
            for s in ("E_swr", "E_noswr")
            for w in mpfc_models.WEIGHTS
        ),
    }
    # every question and the joint model on the session base but the
    # matched-count control; Q-kinds on B5
    questions = [
        n
        for n, m in mpfc_models.MODELS.items()
        if m.layer != "base" and n != "Q-lfp-only matched"
    ]
    assert set(mpfc_models.VARIANTS) == {f"{n} on B0" for n in questions} | {
        "Q-kinds on B5"
    }


def test_q_content_holds_the_five_content_weights_on_both_kinds():
    """Q-content (and so the joint model) carries the content series' places
    (the lead, 2026-12-12, "Follow content fully"): the shares on the current
    well's arm, the other well of the current patch, the current patch's
    trunk and the other patches' trunks, and the recency of the visited far
    wells, each on both kinds, in that order. The far wells are the
    reference place: no ``far_well`` weight, and no ``prev``."""
    ten = tuple(
        mpfc_models.kernel_key(s, w)
        for w in ("current", "near_well", "near_trunk", "far_trunk", "rec")
        for s in ("E_swr", "E_noswr")
    )
    assert tuple(mpfc_models.kernel_key("E_swr", w) for w in mr.ARM_WEIGHTS) == ten[::2]
    assert mpfc_models.MODELS["Q-content"].added(mpfc_models.MODELS) == ten
    assert set(ten) <= set(mpfc_models.MODELS["joint"].terms)


def test_the_matched_count_control_has_a_kernel_for_every_event():
    """The lead, 2026-12-03 16:40 PST: five kernels on the full base: each kind's matched events and the
    rest, and the ripple-only events; no kernel on the kinds' whole sets."""
    model = mpfc_models.MODELS["Q-lfp-only matched"]
    assert model.parent == mpfc_models.BASE
    assert model.added(mpfc_models.MODELS) == tuple(
        mpfc_models.kernel_key(s)
        for s in (
            "E_swr_matched",
            "E_swr_rest",
            "E_noswr_matched",
            "E_noswr_rest",
            "E_lfp_only",
        )
    )


@pytest.mark.parametrize("name", list(mpfc_models.VARIANTS))
def test_a_variant_differs_from_its_model_only_in_the_base(name):
    model_name, base = name.split(" on ")
    variant, model = mpfc_models.VARIANTS[name], mpfc_models.MODELS[model_name]
    full = set(mpfc_models.MODELS[mpfc_models.BASE].terms)
    assert (
        set(variant.terms) - set(mpfc_models.MODELS[base].terms)
        == set(model.terms) - full
    )
    assert set(variant.terms) & full == set(mpfc_models.MODELS[base].terms)


def test_every_fitted_model_is_in_one_table():
    assert list(mpfc_models.ALL_MODELS) == [*mpfc_models.MODELS, *mpfc_models.VARIANTS]
    for name, spec in mpfc_models.ALL_MODELS.items():
        assert mpfc_models.model_of(name) is spec
    with pytest.raises(ValueError, match="model must be one of"):
        mpfc_models.model_of("Q-kinds on B4")


# --- The design of a day -------------------------------------------------------------


@pytest.fixture(scope="module")
def prepared() -> mpfc_design.PreparedDay:
    day = md.with_counts(md.day_rows(0), lambda b: BASELINE, 3, seed=4)
    return mpfc_design.prepare_day(day)


@pytest.mark.parametrize("name", list(_table()))
def test_each_models_design_has_exactly_its_terms_columns(prepared, name):
    design = mpfc_design.build_day_design(name, prepared)
    model = _table()[name]
    assert design.left_out == {}
    assert set(design.term_columns) == set(model.terms)
    every = np.sort(np.concatenate(list(design.term_columns.values())))
    np.testing.assert_array_equal(every, np.arange(design.n_columns))
    assert len(design.coef_names) == design.n_columns
    # the own history is each cell's own block, after the shared columns
    assert (design.n_own > 0) == (mpfc_models.OWN_KEY in model.terms)
    if design.n_own:
        np.testing.assert_array_equal(
            design.term_columns[mpfc_models.OWN_KEY],
            np.arange(design.n_shared, design.n_columns),
        )
    # every block is one term's; the weak priors (a simple coefficient, a
    # curve's null space) are held, the curves' penalized directions free
    for block, key in zip(design.blocks, design.block_terms, strict=True):
        assert set(block.columns) <= set(design.term_columns[key])
    for name_, held in zip(design.block_names, design.held, strict=True):
        assert held == (
            not name_.startswith(("s(", "k(", "h(", "d("))
            or name_.endswith(mpfc_models.NULL_SPACE_SUFFIX)
        )


def test_the_two_bases_share_the_kernels_columns(prepared):
    full = mpfc_design.build_day_design("Q-kinds", prepared)
    session = mpfc_design.build_day_design("Q-kinds on B0", prepared)
    for key in (mpfc_models.kernel_key("E_swr"), mpfc_models.kernel_key("E_noswr")):
        np.testing.assert_array_equal(
            full.X[:, full.term_columns[key]], session.X[:, session.term_columns[key]]
        )
    np.testing.assert_array_equal(
        full.X[:, full.term_columns[mpfc_models.SESSION_KEY]],
        session.X[:, session.term_columns[mpfc_models.SESSION_KEY]],
    )
    assert set(full.term_columns) - set(session.term_columns) == set(
        mpfc_models.MODELS[mpfc_models.BASE].terms
    ) - {mpfc_models.SESSION_KEY}


# --- The kernel's columns ---------------------------------------------------------------


def _rows(bins: np.ndarray, epoch: str = "02_r1") -> pd.DataFrame:
    start = bins * md.STEP
    return pd.DataFrame(
        {
            "animal": md.DAY[0],
            "session_date": md.DAY[1],
            "epoch": epoch,
            "bin": bins,
            "bin_start_s": start,
            "bin_end_s": start + md.STEP,
            sf.UNIT: 0,
        }
    )


def _events(starts, **columns) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "animal": md.DAY[0],
            "session_date": md.DAY[1],
            "epoch": "02_r1",
            "event_start_s": np.asarray(starts, dtype=float),
            **columns,
        }
    )


def _basis_at(lag: np.ndarray) -> np.ndarray:
    basis, Z, _ = mpfc_models.kernel_basis()
    return basis.design(lag) @ Z


def test_one_event_gives_the_basis_at_its_rows():
    rows = _rows(np.arange(400))
    kc = mpfc_design.kernel_columns(
        rows, _events([0.4]), mpfc_models.KernelTerm("E_swr")
    )
    center = rows["bin_start_s"].to_numpy() + md.STEP / 2
    near = np.abs(center - 0.4) < 0.25
    np.testing.assert_allclose(
        kc.values[near], _basis_at(center[near] - 0.4), atol=1e-12
    )
    assert not kc.values[~near].any()
    np.testing.assert_array_equal(kc.reach, near.astype(float))
    assert kc.counts["n_pairs"] == near.sum() == 250


def test_two_overlapping_events_add():
    rows = _rows(np.arange(500))
    term = mpfc_models.KernelTerm("E_swr")
    one = mpfc_design.kernel_columns(rows, _events([0.40]), term).values
    two = mpfc_design.kernel_columns(rows, _events([0.47]), term).values
    both = mpfc_design.kernel_columns(rows, _events([0.40, 0.47]), term)
    np.testing.assert_allclose(both.values, one + two, atol=1e-12)
    assert both.reach.max() == 2


def test_an_event_near_a_gap_reaches_only_the_rows_that_exist():
    # rows to 0.2 s, then none until 0.5 s: an event at 0.3 s
    bins = np.r_[np.arange(100), np.arange(250, 400)]
    rows = _rows(bins)
    kc = mpfc_design.kernel_columns(
        rows, _events([0.3]), mpfc_models.KernelTerm("E_swr")
    )
    center = rows["bin_start_s"].to_numpy() + md.STEP / 2
    near = np.abs(center - 0.3) < 0.25
    assert kc.values.shape == (rows.shape[0], 21)
    np.testing.assert_allclose(
        kc.values[near], _basis_at(center[near] - 0.3), atol=1e-12
    )
    assert not kc.values[~near].any()
    # the rows on both sides of the gap that the event reaches
    assert near[:100].sum() == 75 and near[100:].sum() == 25


def test_the_kernel_is_zero_at_both_ends():
    np.testing.assert_allclose(_basis_at(np.array([-0.25, 0.25])), 0.0, atol=1e-13)
    # and no shape of it is left unpenalized
    _, _, S = mpfc_models.kernel_basis()
    assert np.linalg.matrix_rank(S) == S.shape[0]


def test_an_event_of_another_epoch_or_without_a_start_reaches_no_row():
    rows = _rows(np.arange(400))
    events = _events([0.4, 0.4, np.nan])
    events.loc[1, "epoch"] = "04_r2"
    kc = mpfc_design.kernel_columns(rows, events, mpfc_models.KernelTerm("E_swr"))
    alone = mpfc_design.kernel_columns(
        rows, _events([0.4]), mpfc_models.KernelTerm("E_swr")
    )
    np.testing.assert_array_equal(kc.values, alone.values)
    assert kc.counts["n_without_start"] == 1
    assert kc.counts["n_reaching_a_row"] == 1


def test_a_weighted_kernel_is_centered_and_an_event_without_a_weight_is_left_out():
    rows = _rows(np.arange(1000))
    events = _events([0.4, 1.2, 1.6], current=[0.2, 0.6, np.nan])
    kc = mpfc_design.kernel_columns(
        rows, events, mpfc_models.KernelTerm("E_swr", "current")
    )
    plain = mpfc_design.kernel_columns(
        rows, events.iloc[[0]], mpfc_models.KernelTerm("E_swr")
    ).values
    later = mpfc_design.kernel_columns(
        rows, events.iloc[[1]], mpfc_models.KernelTerm("E_swr")
    ).values
    # centered on the mean 0.4 of the events with a weight
    np.testing.assert_allclose(kc.values, -0.2 * plain + 0.2 * later, atol=1e-12)
    assert kc.counts["n_without_weight"] == 1
    assert kc.counts["weight_mean"] == pytest.approx(0.4)


def test_the_kernel_pairs_are_the_rows_of_the_events_epoch_strictly_in_reach():
    day = md.day_rows(4, n_visits=6, visit_s=0.8, events_per_visit=3)
    rows, events = day.rows, day.events["E_nonlocal"].copy()
    events.loc[0, "event_start_s"] = np.nan
    events.loc[1, "epoch"] = "06_r3"  # an epoch with no row
    start = events["event_start_s"].to_numpy()
    row, event, lag = mpfc_design.kernel_pairs(rows, events, start)
    center = ((rows["bin_start_s"] + rows["bin_end_s"]) / 2).to_numpy()
    expected = set()
    for e, ev in enumerate(events.itertuples(index=False)):
        near = (rows["epoch"].to_numpy() == ev.epoch) & (
            np.abs(center - ev.event_start_s) < mpfc_models.KERNEL_HALF_WIDTH_S
        )
        expected |= {(int(j), e) for j in np.flatnonzero(near)}
    assert set(zip(row.tolist(), event.tolist(), strict=True)) == expected
    assert len(expected) == row.size  # each pair once
    assert not np.isin(event, [0, 1]).any()
    np.testing.assert_array_equal(lag, center[row] - start[event])
    # the model's columns are built on these pairs
    kc = mpfc_design.kernel_columns(rows, events, mpfc_models.KernelTerm("E_nonlocal"))
    np.testing.assert_array_equal(kc.reach, np.bincount(row, minlength=len(rows)))


def test_a_weighted_kernels_weights_are_centered_over_the_events_reaching_its_rows():
    rows = _rows(np.arange(1000))  # 0 to 2 s
    events = _events([0.4, 1.2, 1.6, np.nan, 5.0], current=[0.2, 0.6, np.nan, 0.9, 3.0])
    term = mpfc_models.KernelTerm("E_swr", "current")
    weight, use, mean = mpfc_design.centered_weights(events, term, rows=rows)
    np.testing.assert_array_equal(use, [True, True, False, False, True])
    # the event at 5 s reaches no row: in the kernel, not in its mean
    assert mean == pytest.approx(0.4)
    np.testing.assert_allclose(weight, [-0.2, 0.2, 0.0, 0.0, 2.6])
    # over other rows (a fold's training rows, 0.8 to 2 s): only the event
    # at 1.2 s reaches one
    _, _, part = mpfc_design.centered_weights(
        events, term, rows=_rows(np.arange(400, 1000))
    )
    assert part == pytest.approx(0.6)
    # or given
    weight, _, given = mpfc_design.centered_weights(events, term, weight_mean=0.3)
    assert given == 0.3
    np.testing.assert_allclose(weight, [-0.1, 0.3, 0.0, 0.0, 2.7])
    with pytest.raises(ValueError, match="needs the rows"):
        mpfc_design.centered_weights(events, term)
    # equal weights: every weight zero; unweighted: 1 for an event with a start
    equal = mpfc_design.centered_weights(events.assign(current=0.5), term, rows=rows)[0]
    assert not equal.any()
    weight, use, mean = mpfc_design.centered_weights(
        events, mpfc_models.KernelTerm("E_swr")
    )
    np.testing.assert_array_equal(weight, [1.0, 1.0, 1.0, 0.0, 1.0])
    assert np.isnan(mean)


def test_a_weighted_kernel_is_centered_over_the_events_that_reach_a_kept_row():
    """The model review's F3 (2026-12-02, its E6 day: 8 visits per epoch,
    epoch 2 cut to 4 visits so ``prepare_day`` drops it, its events' weight
    raised by 2; the review used ``len``, here ``far_trunk``): the mean was taken
    over all 32 events of the set, while the kernel's columns are built from
    the 16 that reach a kept row."""
    day = md.day_rows(0, n_visits=8, events_per_visit=4)
    rows = day.rows
    keep = (rows["epoch"] == md.EPOCHS[0]) | (rows[sf.UNIT] < 4)
    events = dict(day.events)
    for name in ("E_swr", "E_noswr", "E_nonlocal"):
        e = events[name].copy()
        e.loc[e["epoch"] == md.EPOCHS[1], "far_trunk"] += 2.0
        events[name] = e
    day = mr.DayRows(
        cells=day.cells,
        rows=rows.loc[keep].reset_index(drop=True),
        counts=day.counts[keep.to_numpy()],
        events=events,
        **md.spikeless_lead_in(rows.loc[keep], len(day.cells)),
    )
    prepared = mpfc_design.prepare_day(day)
    assert prepared.sessions == [(*md.DAY, md.EPOCHS[0])]
    kc = prepared.kernel(mpfc_models.KernelTerm("E_swr", "far_trunk"))
    e = events["E_swr"]
    _, reaching, _ = mpfc_design.kernel_pairs(
        prepared.rows, e, e["event_start_s"].to_numpy(), slices=prepared.slices
    )
    reaching = np.unique(reaching)
    assert (kc.counts["n_used"], kc.counts["n_reaching_a_row"]) == (32, 16)
    assert kc.counts["weight_mean"] == pytest.approx(
        e["far_trunk"].to_numpy()[reaching].mean()
    )
    assert kc.counts["weight_mean"] < e["far_trunk"].mean() - 0.5


def test_the_unweighted_kernel_beside_a_weighted_one_is_the_response_at_its_mean():
    """The model review's F3 with a planted truth: half the events of
    ``E_swr`` lie between visits, out of reach of every row, with ``far_trunk``
    3.0 (the others shares, 0 to 1). Each cell's log rate is
    ``f(lag) + (far_trunk - m) g(lag)`` summed over the events that reach a row,
    with ``m`` their mean ``far_trunk``: the response at the mean of the events the
    kernel is built from. Centered over every event of the set (the earlier
    rule, a mean near 1.7), the unweighted kernel would read ``f + (m_all -
    m) g``, about 1.2 at the peak, not 0.8."""
    f = md.bump(0.05, 0.04, 0.8)
    g = md.bump(0.05, 0.04, 0.3)
    day = md.day_rows(17, n_visits=30, visit_s=1.0, events_per_visit=4, n_cells=1)
    swr = day.events["E_swr"]
    gaps = swr.copy()
    # 1.15 s or more from every row (visits of 1 s, 3 s apart)
    gaps["event_start_s"] = gaps["event_start_s"] + 2.0
    gaps["event_end_s"] = gaps["event_start_s"] + 0.05
    gaps["far_trunk"] = 3.0
    events = dict(day.events)
    events["E_swr"] = pd.concat([swr, gaps], ignore_index=True)
    day = replace(day, events=events)
    rows = day.rows
    start = events["E_swr"]["event_start_s"].to_numpy()
    row, event, lag = mpfc_design.kernel_pairs(rows, events["E_swr"], start)
    reaching = np.unique(event)
    assert reaching.size == swr.shape[0]  # none of the added events reaches
    weight = events["E_swr"]["far_trunk"].to_numpy()
    m = weight[reaching].mean()
    term = np.bincount(
        row, weights=f(lag) + (weight[event] - m) * g(lag), minlength=len(rows)
    )
    rates = np.random.default_rng(3).uniform(15.0, 30.0, 8)
    day = md.with_counts(day, lambda b: np.log(rates[b] * md.STEP) + term, 8, 4)
    prepared = mpfc_design.prepare_day(day)
    kc = prepared.kernel(mpfc_models.KernelTerm("E_swr", "far_trunk"))
    assert kc.counts["weight_mean"] == pytest.approx(m)
    model = mpfc_models.MpfcModel(
        "E_swr and its share on the other patches' trunks",
        "question",
        "x",
        (
            mpfc_models.SESSION_KEY,
            mpfc_models.kernel_key("E_swr"),
            mpfc_models.kernel_key("E_swr", "far_trunk"),
        ),
        None,
    )
    curves = mpfc_readings.kernel_curves(mpfc_fit.fit_day(model, prepared))
    plain = curves[(curves["term"] == "k(E_swr)") & np.isclose(curves["lag_s"], 0.05)]
    assert plain["estimate"].mean() == pytest.approx(0.8, abs=0.15)


def test_a_weighted_kernel_with_equal_weights_is_left_out_not_fitted():
    day = md.day_rows(0)
    for name in ("E_swr", "E_noswr", "E_nonlocal"):
        day.events[name]["current"] = 0.5
    prepared = mpfc_design.prepare_day(day)
    kc = prepared.kernel(mpfc_models.KernelTerm("E_swr", "current"))
    assert not kc.values.any()
    design = mpfc_design.build_day_design("Q-content on B0", prepared)
    assert design.left_out == {
        "k(E_swr:current)": "support",
        "k(E_noswr:current)": "support",
    }
    assert mpfc_models.kernel_key("E_swr", "current") not in design.term_columns
    assert "k(E_swr:current)" not in design.block_names
    assert design.support["k(E_swr:current)"]["n_low"] == 0


# --- The own history --------------------------------------------------------------------


def _by_hand(rows, counts, lead, lead_counts, cell: int) -> np.ndarray:
    """A row's own columns by brute force: ``sum G[k - 1] y[t - k]`` over the
    bins ``t - k`` (k = 1 to 75, ``t - k >= 0``) of the row's epoch, read from
    the rows and the lead-in bins (a bin in neither is an error), shape
    ``(n_rows, q)``."""
    basis, Z, _ = mpfc_models.own_basis()
    y = {}
    for frame, c in ((rows, counts), (lead, lead_counts)):
        for (epoch, b), value in zip(
            zip(frame["epoch"], frame["bin"], strict=True), c[:, cell], strict=True
        ):
            y[(epoch, int(b))] = int(value)
    out = np.zeros((len(rows), Z.shape[1]))
    for j, (epoch, t) in enumerate(zip(rows["epoch"], rows["bin"], strict=True)):
        for k in range(1, 76):
            if t - k < 0:
                break
            g = (
                basis.design(np.log([k * md.STEP + mpfc_models.OWN_AXIS_CONSTANT_S]))
                @ Z
            )
            out[j] += y[(epoch, int(t - k))] * g[0]
    return out


def _own_rows() -> tuple[pd.DataFrame, np.ndarray, pd.DataFrame, np.ndarray]:
    """Three pieces: bins 0-199 of visit 0, bins 210-329 of visit 0 (after a
    gap of 10 bins, its lead-in), bins 330-429 of visit 1 (no gap in time,
    another visit); spikes on the rows and the lead-in bins."""
    bins = np.r_[np.arange(200), np.arange(210, 330), np.arange(330, 430)]
    rows = _rows(bins)
    rows[sf.UNIT] = np.r_[np.zeros(320, int), np.ones(100, int)]
    rng = np.random.default_rng(7)
    counts = rng.poisson(0.15, size=(len(rows), 3))
    lead = md.lead_in(rows)
    assert lead["bin"].tolist() == list(range(200, 210))
    lead_counts = rng.poisson(0.5, size=(len(lead), 3))
    return rows, counts, lead, lead_counts


def test_the_own_block_reads_the_cells_counts_in_the_bins_before_each_row():
    rows, counts, lead, lead_counts = _own_rows()
    own = mpfc_design.OwnHistory(rows, counts, lead, lead_counts)
    for b in range(3):
        np.testing.assert_allclose(
            own.columns(b), _by_hand(rows, counts, lead, lead_counts, b), atol=1e-12
        )
    # the first row (the epoch's first bin) has none; the rows after the gap
    # read the lead-in and the rows before it; the next visit continues
    assert not own.columns(1)[0].any()
    assert own.reach[own.row_position[[200, 320]]].tolist() == [210, 330]


def test_two_stops_60_ms_apart_the_gap_and_the_first_stop_reach_the_second():
    """Test 1 of M22: stop 1 at bins 1000-1099, a 60 ms gap (bins 1100-1129,
    the animal moving), stop 2 from bin 1130, one visit. A spike in the gap
    (bin 1110) and one on the last row of stop 1 (bin 1099) both reach the
    first rows of stop 2, at lags 20 and 31 bins at its first row. (Before
    M22 the history of stop 2's first rows was empty: zero.)"""
    rows = _rows(np.r_[np.arange(1000, 1100), np.arange(1130, 1230)])
    lead = md.lead_in(rows)
    assert lead["bin"].tolist() == [*range(925, 1000), *range(1100, 1130)]
    counts = np.zeros((len(rows), 1), dtype=np.uint8)
    counts[99, 0] = 1  # bin 1099, the last row of stop 1
    lead_counts = np.zeros((len(lead), 1), dtype=np.uint8)
    lead_counts[lead["bin"].to_numpy() == 1110, 0] = 2  # in the gap
    own = mpfc_design.OwnHistory(rows, counts, lead, lead_counts)
    G = own.G
    columns = own.columns(0)
    first = 100  # bin 1130
    np.testing.assert_allclose(columns[first], 2 * G[19] + G[30], rtol=1e-12, atol=0)
    np.testing.assert_allclose(
        columns[first + 1], 2 * G[20] + G[31], rtol=1e-12, atol=0
    )
    # bin 1099 reaches the rows up to bin 1174 (lag 75, where the curve is
    # held at zero), not bin 1175
    np.testing.assert_allclose(
        columns[first + 43], 2 * G[62] + G[73], rtol=1e-12, atol=0
    )
    np.testing.assert_allclose(columns[first + 45], 2 * G[64], rtol=1e-12, atol=0)
    np.testing.assert_allclose(
        columns, _by_hand(rows, counts, lead, lead_counts, 0), atol=1e-12
    )


def test_the_history_stops_at_the_epochs_first_bin():
    """Test 2 of M22: an epoch's first row at bin 10 reads at most 10 lags,
    the bins 0 to 9; no bin before the epoch's first exists or is read."""
    rows = _rows(np.arange(10, 60))
    lead = md.lead_in(rows)
    assert lead["bin"].tolist() == list(range(10))
    counts = np.zeros((len(rows), 1), dtype=np.uint8)
    lead_counts = np.zeros((10, 1), dtype=np.uint8)
    lead_counts[[0, 9], 0] = 1
    own = mpfc_design.OwnHistory(rows, counts, lead, lead_counts)
    assert own.reach[own.row_position[0]] == 10
    np.testing.assert_allclose(
        own.columns(0)[0], own.G[0] + own.G[9], rtol=1e-12, atol=0
    )
    # a support without the bins before the first row is refused
    with pytest.raises(ValueError, match="lack some of the 75 bins"):
        mpfc_design.OwnHistory(rows, counts, lead.iloc[1:], lead_counts[1:])


def test_a_lead_in_that_overlaps_an_earlier_piece_counts_each_spike_once():
    """Test 3 of M22: a gap of 3 bins between two pieces; the second's 75
    bins before it are the gap, rows of the first piece and the first's own
    lead-in. Each bin is in the support once and each spike counted once."""
    rows = _rows(np.r_[np.arange(1000, 1050), np.arange(1053, 1100)])
    lead = md.lead_in(rows)
    assert lead["bin"].tolist() == [*range(925, 1000), 1050, 1051, 1052]
    counts = np.zeros((len(rows), 1), dtype=np.uint8)
    counts[40, 0] = 1  # bin 1040, a row of piece 1
    lead_counts = np.zeros((len(lead), 1), dtype=np.uint8)
    lead_counts[lead["bin"].to_numpy() == 990, 0] = 1  # both pieces' lead-in
    lead_counts[lead["bin"].to_numpy() == 1051, 0] = 1  # the gap
    own = mpfc_design.OwnHistory(rows, counts, lead, lead_counts)
    G = own.G
    np.testing.assert_allclose(
        own.columns(0)[50], G[12] + G[62] + G[1], rtol=1e-12, atol=0
    )
    np.testing.assert_allclose(
        own.columns(0), _by_hand(rows, counts, lead, lead_counts, 0), atol=1e-12
    )
    # a bin listed twice (a lead-in bin that is a row) is refused
    twice = pd.concat([lead, rows.iloc[[3]][list(mr.LEAD_IN_COLUMNS)]])
    with pytest.raises(ValueError, match="listed twice"):
        mpfc_design.OwnHistory(rows, counts, twice, np.zeros((len(twice), 1), np.uint8))


def test_the_own_block_by_chunks_is_the_block_of_each_cell():
    own = mpfc_design.OwnHistory(*_own_rows())
    together = own(np.array([2, 0, 1]))
    for k, b in enumerate([2, 0, 1]):
        np.testing.assert_array_equal(together[k], own(np.array([b]))[0])
    # at some rows: those rows of the block
    at = np.array([5, 250, 201, 0])
    np.testing.assert_array_equal(
        own(np.array([1, 2]), at), np.asarray(together)[[2, 0]][:, at]
    )


def test_the_own_block_is_made_on_the_device_and_equals_each_cells_columns():
    rows, counts, lead, lead_counts = _own_rows()
    own = mpfc_design.OwnHistory(rows, counts, lead, lead_counts)
    block = own(np.array([2, 0]))
    assert isinstance(block, jax.Array)
    assert block.dtype == np.float64 and block.shape == (2, len(rows), own.q)
    for k, b in enumerate([2, 0]):
        np.testing.assert_allclose(
            np.asarray(block[k]), own.columns(b), rtol=1e-12, atol=1e-15
        )


def test_the_own_blocks_program_holds_no_array_larger_than_its_output():
    """The device function's compiled temporary memory (XLA's memory
    analysis on the CPU) is small against its output: the lags are summed in
    one pass, with no ``(k, n_support, q)`` or ``(k, n_rows, K)`` array."""
    k, n_support, n_rows = 4, 120_000, 100_000
    rows = np.sort(np.random.default_rng(0).choice(n_support, n_rows, replace=False))
    G = mpfc_design.OwnHistory(*_own_rows()).G
    with jax.enable_x64(True):
        compiled = (
            mpfc_design._own_history_block.lower(
                jnp.zeros((k, n_support), jnp.uint8),
                jnp.zeros(n_support, jnp.int32),
                jnp.asarray(rows, jnp.int32),
                jnp.asarray(G),
            )
            .compile()
            .memory_analysis()
        )
    output = k * n_rows * G.shape[1] * 8
    assert compiled.output_size_in_bytes == output
    assert compiled.temp_size_in_bytes < 0.25 * output


def test_the_own_curve_is_zero_at_its_far_end():
    basis, Z, S = mpfc_models.own_basis()
    at_end = (
        basis.design(
            np.log([mpfc_models.OWN_MAX_LAG_S + mpfc_models.OWN_AXIS_CONSTANT_S])
        )
        @ Z
    )
    np.testing.assert_allclose(at_end, 0.0, atol=1e-13)
    assert np.linalg.matrix_rank(S) == S.shape[0] - 1


# --- The fit ------------------------------------------------------------------------------


def _share_within_band(table: pd.DataFrame, truth) -> float:
    inside = (table["low"] <= truth(table["lag_s"])) & (
        truth(table["lag_s"]) <= table["high"]
    )
    return float(inside.groupby(table[mr.CELL]).all().mean())


def test_a_planted_kernel_is_recovered_within_the_band_for_most_cells():
    f = md.bump(0.05, 0.04, 1.0)
    day = md.planted_day(11, lambda d: md.summed_kernel(d, "E_nonlocal", f))
    fit = mpfc_fit.fit_day("Q-event on B0", mpfc_design.prepare_day(day))
    assert fit.kept.all()
    curves = mpfc_readings.kernel_curves(fit)
    assert set(curves["why_no_value"]) == {""}
    assert _share_within_band(curves, f) >= 0.85
    # the band is not so wide that it holds zero
    assert _share_within_band(curves, lambda lag: 0.0 * lag) <= 0.1


def test_with_nothing_planted_the_band_holds_zero_for_most_cells():
    day = md.planted_day(12, lambda d: 0.0)
    fit = mpfc_fit.fit_day("Q-event on B0", mpfc_design.prepare_day(day))
    curves = mpfc_readings.kernel_curves(fit)
    assert _share_within_band(curves, lambda lag: 0.0 * lag) >= 0.85


def test_q_kinds_recovers_two_kernels_and_their_difference():
    f_swr = md.bump(0.03, 0.04, 0.9)
    f_noswr = md.bump(0.10, 0.05, -0.6)
    day = md.planted_day(
        13,
        lambda d: md.summed_kernel(d, "E_swr", f_swr)
        + md.summed_kernel(d, "E_noswr", f_noswr),
    )
    fit = mpfc_fit.fit_day("Q-kinds on B0", mpfc_design.prepare_day(day))
    curves = mpfc_readings.kernel_curves(fit)
    swr = curves[curves["term"] == "k(E_swr)"]
    noswr = curves[curves["term"] == "k(E_noswr)"]
    # a narrow kernel's peak is shrunk a little by the penalty: the whole-curve
    # coverage of the simultaneous band is below its nominal 0.95 here
    assert _share_within_band(swr, f_swr) >= 0.75
    assert _share_within_band(noswr, f_noswr) >= 0.75
    difference = mpfc_readings.kernel_difference_curves(fit)
    assert _share_within_band(difference, lambda x: f_swr(x) - f_noswr(x)) >= 0.85
    assert _share_within_band(difference, lambda x: 0.0 * x) <= 0.1
    # the difference's estimate is the difference of the two curves
    np.testing.assert_allclose(
        difference["estimate"].to_numpy(),
        swr["estimate"].to_numpy() - noswr["estimate"].to_numpy(),
        atol=1e-10,
    )


#: A small model with a kernel and the own history on the session baselines.
_SMALL = mpfc_models.MpfcModel(
    "small",
    "question",
    "a kernel and the own history",
    (
        mpfc_models.SESSION_KEY,
        mpfc_models.kernel_key("E_nonlocal"),
        mpfc_models.OWN_KEY,
    ),
    None,
)


def _small_day(seed: int = 21, n_cells: int = 3) -> mpfc_design.PreparedDay:
    f = md.bump(0.05, 0.04, 0.8)
    day = md.planted_day(
        seed,
        lambda d: md.summed_kernel(d, "E_nonlocal", f),
        n_cells=n_cells,
        n_visits=12,
        epochs=("02_r1",),
    )
    return mpfc_design.prepare_day(day)


def _cell_sessions(fit, prepared):
    own = prepared.own_history()
    return [
        SessionData(
            np.column_stack([fit.design.X, own.columns(b)]),
            prepared.counts[:, b].astype(float),
            prepared.offset,
        )
        for b in range(prepared.counts.shape[1])
    ]


def test_each_cells_penalties_are_select_penalties_on_that_cell_alone():
    prepared = _small_day()
    fit = mpfc_fit.fit_day(_SMALL, prepared, response_chunk=2, finish=True)
    assert fit.search.choice == mpfc_fit.PER_CELL
    assert fit.search.method == "interleaved" and fit.search.finish
    assert fit.search.start == "initial start"
    assert fit.search.converged.all()
    assert fit.rho.shape == (3, len(fit.design.blocks))
    # the own history's null-space block is held at the weak prior
    held = {
        int(j): float(fit.design.log_penalties[j])
        for j in np.flatnonzero(fit.design.held)
    }
    assert held
    for b, session in enumerate(_cell_sessions(fit, prepared)):
        theirs = in_float64(select_penalties)(
            Poisson(), [session], list(fit.design.blocks), held=held
        )
        off = ~fit.in_null_space[b]
        np.testing.assert_allclose(fit.rho[b][off], theirs.rho[off], rtol=0, atol=1e-5)
        np.testing.assert_allclose(
            fit.beta[b],
            theirs.sessions[0].fit.beta,
            atol=1e-5 * np.abs(theirs.sessions[0].fit.beta).max(),
        )
    # the cells chose differently: the choice is not one vector for the day
    assert np.ptp(fit.rho[:, ~fit.design.held], axis=0).max() > 0.1
    # held at each cell's own penalties, the cells' coefficients are the same
    held = mpfc_fit.fit_day(
        _SMALL,
        prepared,
        log_penalties=dict(zip(fit.design.block_names, fit.rho.T, strict=True)),
    )
    assert held.search.start == "none"
    assert set(held.penalty_set) == {"held_log_penalties"}
    np.testing.assert_array_equal(held.rho, fit.rho)
    np.testing.assert_allclose(held.beta, fit.beta, rtol=0, atol=1e-6)
    records = fit.records()
    assert records[1].log_penalty[mpfc_models.OwnHistoryTerm().name]["chosen_by"] == (
        "REML of the cell alone"
    )
    assert records[1].model_settings["search"]["choice"] == mpfc_fit.PER_CELL


def test_per_cell_held_penalties_beside_free_blocks_are_refused():
    prepared = _small_day()
    design = mpfc_design.build_day_design(_SMALL, prepared)
    name = design.block_names[0]
    with pytest.raises(ValueError, match="beside free blocks"):
        mpfc_fit.fit_day(
            _SMALL, prepared, log_penalties={name: np.array([1.0, 2.0, 3.0])}
        )
    with pytest.raises(ValueError, match="one per cell"):
        mpfc_fit.fit_day(_SMALL, prepared, log_penalties={name: np.array([1.0, 2.0])})


def test_the_days_penalties_are_select_penalties_over_its_cells():
    prepared = _small_day()
    fit = mpfc_fit.fit_day(
        _SMALL, prepared, response_chunk=2, choice=mpfc_fit.POOLED, finish=True
    )
    assert fit.search.choice == mpfc_fit.POOLED
    design = fit.design
    own = prepared.own_history()
    sessions = [
        SessionData(
            np.column_stack([design.X, own.columns(b)]),
            prepared.counts[:, b].astype(float),
            prepared.offset,
        )
        for b in range(prepared.counts.shape[1])
    ]
    held = {int(j): float(design.log_penalties[j]) for j in np.flatnonzero(design.held)}
    theirs = in_float64(select_penalties)(
        Poisson(), sessions, list(design.blocks), held=held
    )
    # the day's one vector, on every cell's row
    np.testing.assert_array_equal(fit.rho, np.tile(fit.rho[0], (3, 1)))
    np.testing.assert_allclose(fit.rho[0], theirs.rho, rtol=0, atol=1e-5)
    for b, session in enumerate(theirs.sessions):
        np.testing.assert_allclose(
            fit.beta[b], session.fit.beta, atol=1e-5 * np.abs(session.fit.beta).max()
        )
    # held at the chosen penalties, the cells' coefficients are the same
    held = mpfc_fit.fit_day(
        _SMALL,
        prepared,
        log_penalties=dict(zip(design.block_names, fit.rho[0], strict=True)),
        choice=mpfc_fit.POOLED,
    )
    assert held.search.start == "none"
    assert set(held.penalty_set) == {"held_log_penalties"}
    np.testing.assert_allclose(held.beta, fit.beta, rtol=0, atol=1e-6)
    # entries near zero are compared on the covariance's own scale
    np.testing.assert_allclose(
        held.covariance,
        fit.covariance,
        rtol=1e-6,
        atol=1e-7 * np.abs(fit.covariance).max(),
    )
    # the own history's curve is read per cell
    own_curves = mpfc_readings.own_history_curves(fit)
    assert own_curves.shape[0] == 3 * mpfc_models.OWN_GRID_S.size
    assert set(own_curves["why_no_value"]) == {""}


def test_a_silent_cell_is_kept_with_its_status_and_does_not_break_the_day():
    prepared = _small_day(seed=22, n_cells=4)
    prepared.counts[:, 2] = 0
    # cell 3's one spike is on the last row of a piece, 3 s before the next
    # row: its own history is zero on every row
    last = int(np.flatnonzero(np.diff(prepared.own_history().piece))[0])
    prepared.counts[:, 3] = 0
    prepared.counts[last, 3] = 1
    prepared.own = None
    # without the own history: the silent cell is not fitted
    fit = mpfc_fit.fit_day("Q-event on B0", prepared)
    assert fit.status[2] == newton.NO_FINITE_MAXIMUM
    assert fit.why_not_fitted == {2: mpfc_fit.NO_SPIKE}
    assert np.isnan(fit.beta[2]).all()
    assert [fit.status[b] for b in (0, 1, 3)] == [newton.CONVERGED] * 3
    curves = mpfc_readings.kernel_curves(fit)
    silent = curves[curves[mr.CELL] == 2]
    assert silent["estimate"].isna().all()
    assert silent["why_no_value"].str.startswith(sf.FIT_NOT_KEPT).all()
    assert mpfc_fit.NO_SPIKE in silent["why_no_value"].iloc[0]
    assert len(fit.records()) == 4
    assert fit.records()[2].kept is False
    # with the own history: the silent cell as before; cell 3's own columns
    # are zero, it is not fitted
    fit = mpfc_fit.fit_day(_SMALL, prepared)
    assert fit.status[2] == newton.NO_FINITE_MAXIMUM
    assert fit.status[3] == newton.NOT_IDENTIFIED
    assert fit.why_not_fitted == {2: mpfc_fit.NO_SPIKE, 3: mpfc_fit.OWN_ZERO}
    assert [fit.status[b] for b in (0, 1)] == [newton.CONVERGED] * 2
    assert mpfc_fit.OWN_ZERO in fit.why_no_value(3)


def test_why_a_fit_is_not_kept_is_one_text_for_the_fit_and_the_held_out_score():
    """``DayFit.why_not_kept``: the status and its cause, the reason a cell
    was not fitted before why it was set aside, the search's reason only for
    a search that did not converge; ``why_no_value`` and the held-out score's
    reason are that text with their own prefixes."""
    from continuum_swr_replay.analysis.replay_models.mpfc import (
        comparison as mc,
    )

    prepared = _small_day(seed=22, n_cells=4)
    prepared.counts[:, 3] = 0
    fit = mpfc_fit.fit_day("B0", prepared)
    assert fit.why_not_fitted == {3: mpfc_fit.NO_SPIKE}
    fit = replace(
        fit,
        status=[
            newton.CONVERGED,
            mpfc_fit.SEARCH_NOT_CONVERGED,
            newton.STEP_LIMIT,
            fit.status[3],
        ],
        set_aside={2: "set aside: no search", 3: "never read"},
        search=replace(
            fit.search, reason=("not read", "iteration limit", "not read", "not read")
        ),
    )
    assert [fit.why_not_kept(b) for b in range(4)] == [
        newton.CONVERGED,
        f"{mpfc_fit.SEARCH_NOT_CONVERGED}; iteration limit",
        f"{newton.STEP_LIMIT}; set aside: no search",
        f"{newton.NO_FINITE_MAXIMUM}; {mpfc_fit.NO_SPIKE}",
    ]
    assert fit.why_no_value(0) == ""
    for b in (1, 2, 3):
        assert fit.why_no_value(b) == sf.no_value(sf.FIT_NOT_KEPT, fit.why_not_kept(b))
        assert mc._cell_reason(fit, b) == (
            f"{mc.TRAINING_FIT_FAILED}: {fit.why_not_kept(b)}"
        )


def test_a_cell_silent_in_one_epoch_is_fitted_without_that_epoch():
    f = md.bump(0.05, 0.04, 0.8)
    day = md.planted_day(23, lambda d: md.summed_kernel(d, "E_nonlocal", f), n_cells=6)
    prepared = mpfc_design.prepare_day(day)
    second = prepared.session_index == 1
    prepared.counts[second, 4] = 0
    fit = mpfc_fit.fit_day("Q-event on B0", prepared)
    assert fit.kept.all()
    epoch = "/".join(prepared.sessions[1])
    assert fit.silent_epochs == {4: {epoch: int(second.sum())}}
    assert fit.records()[4].model_settings["silent_epochs"] == {
        epoch: int(second.sum())
    }
    baselines = fit.design.term_columns[mpfc_models.SESSION_KEY]
    assert np.isnan(fit.beta[4, baselines[1]])
    assert np.isfinite(fit.beta[4, baselines[0]])
    assert np.isfinite(np.delete(fit.beta[4], baselines[1])).all()
    curves = mpfc_readings.kernel_curves(fit)
    cell = curves[curves[mr.CELL] == 4]
    assert set(cell["why_no_value"]) == {""}
    assert cell["estimate"].notna().all()
    # the cell's fit is its fit on the first epoch's rows alone, at its
    # penalties
    first = ~second
    alone = mpfc_fit.fit_day(
        "Q-event on B0",
        mpfc_design.prepare_day(
            mr.DayRows(
                cells=day.cells.iloc[[4]].reset_index(drop=True),
                rows=day.rows.loc[first].reset_index(drop=True),
                counts=prepared.counts[first][:, [4]],
                events=day.events,
                **md.spikeless_lead_in(day.rows.loc[first], 1),
            )
        ),
        log_penalties=dict(zip(fit.design.block_names, fit.rho[4], strict=True)),
    )
    kernel = fit.design.term_columns[mpfc_models.kernel_key("E_nonlocal")]
    np.testing.assert_allclose(
        fit.beta[4, kernel],
        alone.beta[0, alone.design.term_columns[mpfc_models.kernel_key("E_nonlocal")]],
        rtol=0,
        atol=1e-8,
    )


def test_every_start_of_the_search_ends_at_the_grids_optimum():
    f = md.bump(0.05, 0.04, 0.8)
    day = md.planted_day(24, lambda d: md.summed_kernel(d, "E_lfp", f), n_cells=8)
    prepared = mpfc_design.prepare_day(day)
    pooled = {"choice": mpfc_fit.POOLED, "search": "nested"}
    parent = mpfc_fit.fit_day(
        "Q-lfp on B0", prepared, grid_subset=None, first_start="grid", **pooled
    )
    grid = mpfc_fit.fit_day(
        "Q-control on B0", prepared, grid_subset=None, first_start="grid", **pooled
    )
    started = mpfc_fit.fit_day("Q-control on B0", prepared, parent=parent, **pooled)
    subset = mpfc_fit.fit_day(
        "Q-control on B0", prepared, grid_subset=3, first_start="grid", **pooled
    )
    # the default without a parent: the starting values of mgcv's rule
    initial = mpfc_fit.fit_day("Q-control on B0", prepared, **pooled)
    assert tuple(f.search.start for f in (grid, started, subset, initial)) == (
        "grid",
        "parent start",
        "grid on a subset",
        "initial start",
    )
    assert subset.grid_cells.size == 3 and grid.grid_cells.size == 8
    for other in (started, subset, initial):
        np.testing.assert_allclose(other.rho, grid.rho, rtol=0, atol=1e-5)
        np.testing.assert_allclose(
            other.beta, grid.beta, rtol=0, atol=1e-6 * np.abs(grid.beta).max()
        )


def test_an_epoch_with_too_few_visits_leaves_every_model_of_the_day():
    day = md.day_rows(0, n_visits=8)
    rows = day.rows
    # the second epoch keeps four visits
    keep = (rows["epoch"] == md.EPOCHS[0]) | (rows[sf.UNIT] < 4)
    day = mr.DayRows(
        cells=day.cells,
        rows=rows.loc[keep].reset_index(drop=True),
        counts=day.counts[keep.to_numpy()],
        events=day.events,
        **md.spikeless_lead_in(rows.loc[keep], len(day.cells)),
    )
    prepared = mpfc_design.prepare_day(day)
    name = f"(Intercept)@{'/'.join((*md.DAY, md.EPOCHS[1]))}"
    assert prepared.rows_dropped == {name: 4 * 600}
    assert prepared.sessions == [(*md.DAY, md.EPOCHS[0])]
    assert set(prepared.rows["epoch"]) == {md.EPOCHS[0]}


def test_the_simple_values_read_rew_and_the_well_levels():
    day = md.planted_day(
        31,
        lambda d: 0.4 * d.rows[sf.REWARD].to_numpy()
        + np.array([0.3, -0.3, 0.2, -0.2, 0.1, -0.1])[d.rows[sf.WELL].to_numpy()],
        n_cells=6,
    )
    prepared = mpfc_design.prepare_day(day)
    # the curves held (REML over three clock curves is slow here; the
    # readings, not the choice, are tested)
    design = mpfc_design.build_day_design("Q-kinds on B5", prepared)
    held = {
        n: 4.0 for n, h in zip(design.block_names, design.held, strict=True) if not h
    }
    fit = mpfc_fit.fit_day("Q-kinds on B5", prepared, log_penalties=held)
    assert fit.kept.all()
    values = mpfc_readings.simple_values(fit)
    assert set(values["estimand_id"]) == {
        sf.REWARD,
        *mpfc_readings.WELL_LEVEL_ESTIMANDS.values(),
    }
    wells = values[values["estimand_id"].str.startswith("well_level")]
    # the levels of a cell sum to zero over its wells
    np.testing.assert_allclose(wells.groupby(mr.CELL)["estimate"].sum(), 0.0, atol=1e-8)
    truth = {
        f"well_level_{w}": v for w, v in enumerate([0.3, -0.3, 0.2, -0.2, 0.1, -0.1])
    }
    z = (wells["estimate"] - wells["estimand_id"].map(truth)) / wells["se"]
    assert (np.abs(z) < 3.5).mean() >= 0.9
    clocks = mpfc_readings.clock_curves(fit)
    assert set(clocks["term"]) == {
        "s(log_time_since_visit_start)",
        "reward_effect",
        "s(log_time_until_visit_end)",
    }
    assert set(clocks["why_no_value"]) == {""}
    # each curve is banded inside its clock's drawn range (the shared rule,
    # series_form.in_drawn_range): the critical value is the simultaneous
    # band's over the drawn points, the same at every point of the curve
    assert clocks.groupby("axis")[sr.DRAWN_END].unique().map(list).to_dict() == {
        sf.ARRIVAL: [sf.drawn_clock_end_s(sf.ARRIVAL)],
        sf.LEAVING: [sf.drawn_clock_end_s(sf.LEAVING)],
    }
    name = "s(log_time_since_visit_start)"
    cell = int(fit.cell_ids[0])
    one = clocks[(clocks["term"] == name) & (clocks[mr.CELL] == cell)]
    grid = one["point"].to_numpy()
    inside = sf.in_drawn_range(grid, sf.drawn_clock_end_s(sf.ARRIVAL))
    assert 0 < inside.sum() < grid.size
    C = mpfc_readings._smooth_rows(fit.design, name, fit.settings.axis(grid))
    drawn = simultaneous_band(C[inside], fit.beta[0], fit.covariance[0], seed=0)
    whole = simultaneous_band(C, fit.beta[0], fit.covariance[0], seed=0)
    assert one["critical"].nunique() == 1
    assert one["critical"].iloc[0] == pytest.approx(drawn.critical, rel=1e-12)
    assert drawn.critical != whole.critical
    np.testing.assert_allclose(
        one["high"] - one["estimate"], drawn.critical * one["se"], rtol=1e-12
    )
    np.testing.assert_allclose(
        one["estimate"] - one["low"], drawn.critical * one["se"], rtol=1e-12
    )


def test_a_cell_silent_in_one_epoch_has_its_simple_values_and_its_day_summary():
    """The model review's F1 (2026-12-02, its E1 day: seed 31, 2 epochs, 4
    cells, cell 2's counts zero in epoch 2, Q-kinds on B5 at held penalties):
    the silent epoch's baseline is NaN, and a contrast over the whole
    coefficient vector made cell 2's ``rew`` and its 6 well levels NaN with
    an empty ``why_no_value``; ``cell_values_by_day`` then refused the day.
    Each contrast reads only its own columns: the values are those of the
    same design fitted on the cell's active rows alone, without the silent
    epoch's baseline column, at the same penalties."""
    day = md.day_rows(31, n_visits=20, visit_s=1.0, events_per_visit=4)
    rates = np.random.default_rng(1).uniform(10, 30, 4)
    term = 0.4 * day.rows[sf.REWARD].to_numpy()
    day = md.with_counts(day, lambda b: np.log(rates[b] * md.STEP) + term, 4, 5)
    prepared = mpfc_design.prepare_day(day)
    second = prepared.session_index == 1
    prepared.counts[second, 2] = 0
    design = mpfc_design.build_day_design("Q-kinds on B5", prepared)
    held = {
        n: 4.0 for n, h in zip(design.block_names, design.held, strict=True) if not h
    }
    fit = mpfc_fit.fit_day("Q-kinds on B5", prepared, log_penalties=held)
    assert fit.kept.all()
    assert fit.silent_epochs == {2: {"/".join(prepared.sessions[1]): int(second.sum())}}
    values = mpfc_readings.simple_values(fit)
    cell = values[values[mr.CELL] == 2].set_index("estimand_id")
    assert len(cell) == 7
    assert np.isfinite(cell["estimate"]).all() and np.isfinite(cell["se"]).all()
    assert set(cell["why_no_value"]) == {""}
    # the same design on the cell's active rows, the silent baseline left out
    silent_baseline = mpfc_fit.baseline_columns(design, prepared)[1]
    keep = np.delete(np.arange(design.n_shared), silent_baseline)
    new_of_old = {old: new for new, old in enumerate(keep.tolist())}
    blocks = [
        PenaltyBlock(np.array([new_of_old[j] for j in b.columns.tolist()]), b.S)
        for b in design.blocks
    ]
    alone = in_float64(fit_responses)(
        Poisson(),
        design.X[~second][:, keep],
        prepared.counts[~second][:, [2]].T.astype(float),
        prepared.offset[~second],
        blocks,
        fit.rho[2],
    )
    beta, cov = alone.fits[0].beta, alone.covariance[0]
    np.testing.assert_allclose(
        np.delete(fit.beta[2], silent_baseline), beta, rtol=0, atol=1e-6
    )
    names = [n for j, n in enumerate(design.coef_names) if j != silent_baseline]
    for estimand, row in cell.iterrows():
        c = np.zeros(len(names))
        if estimand == sf.REWARD:
            c[names.index(sf.REWARD)] = 1.0
        else:
            w = int(estimand.rsplit("_", 1)[1])
            for v in mpfc_models.WELLS:
                c[names.index(mpfc_models.WELL_COLUMNS[v])] -= 1.0 / len(
                    mpfc_models.WELLS
                )
            c[names.index(mpfc_models.WELL_COLUMNS[w])] += 1.0
        assert row["estimate"] == pytest.approx(float(c @ beta), abs=1e-6)
        assert row["se"] == pytest.approx(float(np.sqrt(c @ cov @ c)), rel=1e-5)
    # and the day's summary of simple values is made over the 4 cells
    by_day = mss.cell_values_by_day(values)
    assert (by_day["n_cells"] == 4).all()
    assert (by_day["n_cells_without_value"] == 0).all()
    # the model review's F8: the session term's edf counts the baselines in
    # each cell's fit (the silent epoch's is not in cell 2's)
    np.testing.assert_array_equal(
        fit.edf[mpfc_models.SESSION_KEY], [2.0, 2.0, 1.0, 2.0]
    )


def _kernel_in_one_epoch_day() -> tuple[mpfc_design.PreparedDay, mpfc_models.MpfcModel]:
    """The model review's E3 day: seed 41, 2 epochs of 20 visits, 4 cells,
    ``E_lfp_only``'s events kept only in epoch 2 with a bump planted on them,
    cell 3 silent in epoch 2; the model the session baselines and that one
    kernel."""
    day = md.day_rows(41, n_visits=20, visit_s=1.0, events_per_visit=4)
    events = dict(day.events)
    lo = events["E_lfp_only"]
    events["E_lfp_only"] = lo[lo["epoch"] == md.EPOCHS[1]].reset_index(drop=True)
    day = replace(day, events=events)
    planted = md.summed_kernel(day, "E_lfp_only", md.bump(0.05, 0.04, 1.0))
    rates = np.random.default_rng(2).uniform(10, 30, 4)
    day = md.with_counts(day, lambda b: np.log(rates[b] * md.STEP) + planted, 4, 9)
    prepared = mpfc_design.prepare_day(day)
    prepared.counts[prepared.session_index == 1, 3] = 0
    model = mpfc_models.MpfcModel(
        "lfp-only alone",
        "question",
        "x",
        (mpfc_models.SESSION_KEY, mpfc_models.kernel_key("E_lfp_only")),
        None,
    )
    return prepared, model


def test_a_kernel_without_data_on_a_cells_rows_has_no_value_for_that_cell():
    """The model review's F2 (2026-12-02, its E3 day): the support rule passed
    the kernel on the day's shared design, but its events reach only epoch 2,
    where cell 3 is silent, so its columns are zero on every row of cell 3's
    fit. Before: cell 3's kernel read exactly 0 at every lag with a standard
    error up to 1,911 and no reason (its log penalty at the lower bound -10,
    ``in_null_space`` True); ``responding_cells`` called it ``none``, the
    responding share was 0.75 over 4 cells (3 of 3 cells with data respond),
    and the noise floor of the SD over cells was 735 (0.155 without cell 3).
    Now the kernel's columns are out of cell 3's fit: its readings are NaN
    with the reason, and the summaries count it among the cells without a
    value."""
    prepared, model = _kernel_in_one_epoch_day()
    fit = mpfc_fit.fit_day(model, prepared)
    key = mpfc_models.kernel_key("E_lfp_only")
    assert fit.design.left_out == {}
    assert fit.kept.all()
    assert fit.cell_terms_left_out == {3: {key: mpfc_fit.KERNEL_ZERO_ON_CELL_ROWS}}
    cols = fit.design.term_columns[key]
    j = fit.design.block_names.index("k(E_lfp_only)")
    assert np.isnan(fit.beta[3, cols]).all() and np.isnan(fit.rho[3, j])
    assert np.isnan(fit.covariance[3][cols]).all()
    assert np.isnan(fit.edf[key][3]) and np.isfinite(fit.edf[key][:3]).all()
    # the cell's baseline of epoch 1 is the fit of that epoch's rows alone
    base = fit.design.term_columns[mpfc_models.SESSION_KEY][0]
    first = prepared.session_index == 0
    rate = prepared.counts[first, 3].sum() / np.exp(prepared.offset[first]).sum()
    assert fit.beta[3, base] == pytest.approx(np.log(rate), abs=1e-6)
    curves = mpfc_readings.kernel_curves(fit)
    cell = curves[curves[mr.CELL] == 3]
    assert cell["estimate"].isna().all() and cell["se"].isna().all()
    assert set(cell["why_no_value"]) == {
        sf.no_value(sf.TERM_LEFT_OUT, f"{key}: {mpfc_fit.KERNEL_ZERO_ON_CELL_ROWS}")
    }
    others = curves[curves[mr.CELL] != 3]
    assert set(others["why_no_value"]) == {""}
    responding = mss.responding_cells(curves)
    share = mss.responding_share_by_day(responding).set_index("estimand_id")
    assert share.loc["share_responding", "estimate"] == 1.0
    assert share.loc["share_responding", "n_cells"] == 3
    assert share.loc["share_responding", "n_cells_without_value"] == 1
    sd = mss.cell_sd_by_day(curves)
    floor = sd[sd["reading"] == "cell_sd_noise_floor"]["estimate"]
    assert floor.median() < 0.5
    peaks = mss.peak_times(fit, n_draws=200)
    assert peaks.loc[peaks[mr.CELL] == 3, "peak_lag_s"].isna().all()
    assert (peaks.loc[peaks[mr.CELL] == 3, "why_no_value"] != "").all()
    penalties = mio.penalty_table(fit)
    assert (penalties.loc[penalties[mr.CELL] == 3, "why_no_value"] != "").all()
    assert fit.records()[3].model_settings["terms_left_out"] == {
        key: mpfc_fit.KERNEL_ZERO_ON_CELL_ROWS
    }


def test_a_cell_whose_smoothness_search_did_not_converge_is_not_read():
    """The model review's F4 and the assessment review's F2: a cell whose own
    smoothness search stopped short (here the interleaved iteration cut to 5
    steps, ``InterleavedControl(max_iterations=5)``, on a day where the
    default needs 5 to 10) had a converged Newton fit at the log penalties
    where its search stopped and was read like any other cell. Its fit is not
    kept now: status ``SEARCH_NOT_CONVERGED``, NaN coefficients, covariance
    and edf, every reading NaN with the reason, counted among the cells
    without a value; a cell whose search converged is read as before."""
    day = md.day_rows(41, n_visits=20, visit_s=1.0, events_per_visit=4, n_cells=6)
    day = sim.draw_response(day, "nonlocal_truth", seed=41).day
    prepared = mpfc_design.prepare_day(day)
    full = mpfc_fit.fit_day("Q-event on B0", prepared)
    assert full.search.converged.all() and full.kept.all()
    cut = mpfc_fit.fit_day(
        "Q-event on B0", prepared, control=InterleavedControl(max_iterations=5)
    )
    stopped = ~cut.search.converged
    assert stopped.sum() == 5 and not stopped[1]
    assert set(np.array(cut.status)[stopped]) == {mpfc_fit.SEARCH_NOT_CONVERGED}
    assert cut.status[1] == newton.CONVERGED
    assert np.isnan(cut.beta[stopped]).all()
    assert np.isnan(cut.covariance[stopped]).all()
    key = mpfc_models.kernel_key("E_nonlocal")
    assert np.isnan(cut.edf[key][stopped]).all()
    assert np.isfinite(cut.rho[stopped][:, ~cut.design.held]).all()
    np.testing.assert_allclose(cut.beta[1], full.beta[1], rtol=0, atol=1e-6)
    curves = mpfc_readings.kernel_curves(cut)
    for b in np.flatnonzero(stopped).tolist():
        why = set(curves.loc[curves[mr.CELL] == b, "why_no_value"])
        assert why == {cut.why_no_value(b)}
        (entry,) = why
        assert entry.startswith(sf.FIT_NOT_KEPT)
        assert mpfc_fit.SEARCH_NOT_CONVERGED in entry and "iteration limit" in entry
    assert curves.loc[curves[mr.CELL] == 1, "estimate"].notna().all()
    share = mss.responding_share_by_day(mss.responding_cells(curves))
    assert (share["n_cells"] == 1).all()
    assert (share["n_cells_without_value"] == 5).all()
    cells = mio.cell_table(cut)
    assert (cells["status"] == mpfc_fit.SEARCH_NOT_CONVERGED).sum() == 5
    assert not cells.loc[stopped, "search_converged"].any()
    records = cut.records()
    assert records[0].kept is False and records[1].kept is True


def test_each_cell_starts_from_its_parent_fit_and_ends_at_its_own_optimum():
    """Per cell: the parent's log penalties of each cell start that cell's
    search for the blocks the two models share (mgcv's start of the cell for
    the new block), and the search ends where the start from mgcv's values
    ends."""
    f = md.bump(0.05, 0.04, 0.8)
    day = md.planted_day(24, lambda d: md.summed_kernel(d, "E_lfp", f), n_cells=6)
    prepared = mpfc_design.prepare_day(day)
    parent = mpfc_fit.fit_day("Q-lfp on B0", prepared)
    started = mpfc_fit.fit_day("Q-control on B0", prepared, parent=parent)
    initial = mpfc_fit.fit_day("Q-control on B0", prepared)
    assert (started.search.start, initial.search.start) == (
        "parent start",
        "initial start",
    )
    off = ~initial.in_null_space
    np.testing.assert_array_equal(started.in_null_space, initial.in_null_space)
    np.testing.assert_allclose(started.rho[off], initial.rho[off], rtol=0, atol=1e-5)
    np.testing.assert_allclose(
        started.beta, initial.beta, rtol=0, atol=1e-5 * np.abs(initial.beta).max()
    )
    with pytest.raises(ValueError, match="chose by"):
        mpfc_fit.fit_day(
            "Q-control on B0", prepared, parent=parent, choice=mpfc_fit.POOLED
        )


# --- The collinearity of a day's design --------------------------------------------

_CUR = mpfc_models.kernel_key("E_swr", "current")
_REW_W = mpfc_models.kernel_key("E_swr", "rew")


def _weights_day(rew_of_cur) -> mpfc_design.PreparedDay:
    """A day whose events' ``rew`` weight is ``rew_of_cur(events)``."""
    day = md.planted_day(31, lambda d: 0.0, n_cells=2)
    events = {
        name: frame.assign(rew=rew_of_cur(frame)) if "current" in frame else frame
        for name, frame in day.events.items()
    }
    return mpfc_design.prepare_day(replace(day, events=events))


def _nearly_cur(frame: pd.DataFrame) -> np.ndarray:
    noise = np.random.default_rng(7).normal(0.0, 0.01, len(frame))
    return frame["current"].to_numpy() + noise


def test_nearly_collinear_weights_are_recorded_as_not_separable():
    design = mpfc_design.build_day_design("joint on B0", _weights_day(_nearly_cur))
    found = mpfc_design.design_collinearity(design)
    terms = found["terms"]
    assert set(terms) == set(design.term_columns) - {mpfc_models.SESSION_KEY}
    separable = collinearity.separable(terms)
    assert not separable[_CUR] and not separable[_REW_W]
    # against each other alone, after the epochs' baselines
    assert found["pairs"][_CUR][_REW_W]["estimate"] > collinearity.MAX_EXPLAINED
    assert found["pairs"][_REW_W][_CUR]["estimate"] > collinearity.MAX_EXPLAINED
    # a kernel's measures read no cell's coefficients: observed is not computed
    assert np.isnan(terms[_CUR]["observed"])


def _independent_shares_day() -> mpfc_design.PreparedDay:
    """The day of :func:`_weights_day` with each content weight drawn on its
    own (uniform): the synthetic day's four shares are parts of one whole
    (with the reference place they sum to 1, as on a real day), so together
    they explain ``current`` beyond ``MAX_EXPLAINED``;
    drawn apart they are the independent weights this test is about."""
    day = md.planted_day(31, lambda d: 0.0, n_cells=2)
    events = {}
    for k, (name, frame) in enumerate(day.events.items()):
        if "current" in frame:
            rng = np.random.default_rng([31, k])
            drawn = {
                w: rng.uniform(size=len(frame)) for w in mr.ARM_WEIGHTS if w != "rec"
            }
            frame = frame.assign(**drawn)
        events[name] = frame
    return mpfc_design.prepare_day(replace(day, events=events))


def test_independent_weights_are_recorded_as_separable():
    design = mpfc_design.build_day_design("joint on B0", _independent_shares_day())
    found = mpfc_design.design_collinearity(design)
    separable = collinearity.separable(found["terms"])
    weighted = {
        mpfc_models.kernel_key(s, w): (s, w)
        for s in ("E_swr", "E_noswr")
        for w in mpfc_models.WEIGHTS
    }
    assert all(separable[k] for k in weighted)
    for term, (event_set, weight) in weighted.items():
        pairs = found["pairs"][term]
        # each weighted kernel against its set's unweighted kernel and each
        # other weight's kernel of its set
        assert set(pairs) == {
            mpfc_models.kernel_key(event_set),
            *(
                mpfc_models.kernel_key(event_set, w)
                for w in mpfc_models.WEIGHTS
                if w != weight
            ),
        }
        assert all(p["estimate"] < collinearity.MAX_EXPLAINED for p in pairs.values())


def test_a_days_collinearity_is_every_cells_record_and_absent_is_empty():
    prepared = _weights_day(_nearly_cur)
    fit = mpfc_fit.fit_day("Q-content on B0", prepared)
    # not measured (a fit of --collinearity skip, or stored before): empty
    assert fit.collinearity is None
    assert all(r.collinearity == {} for r in fit.records())
    measured = replace(fit, collinearity=mpfc_design.design_collinearity(fit.design))
    for record in measured.records():
        assert record.collinearity == measured.collinearity["terms"]
        assert (
            record.model_settings["collinearity_pairs"]
            == (measured.collinearity["pairs"])
        )
        assert (
            record.model_settings["collinearity_rule"] == mpfc_design.COLLINEARITY_RULE
        )


def test_the_collinearity_is_mgcvs_concurvity_of_the_design_with_baselines_out():
    """On the design itself (unit weights): a one-column term's r2 is its R^2
    on the others after each epoch's baseline is taken out, the others'
    directions below the collinearity module's cut (``RANK_TOL``) left out."""
    design = mpfc_design.build_day_design(
        "Q-kinds on B5", _weights_day(lambda f: f["rew"])
    )
    found = mpfc_design.design_collinearity(design)
    X = design.X
    base = X[:, design.term_columns[mpfc_models.SESSION_KEY]]
    out = X - base @ np.linalg.lstsq(base, X, rcond=None)[0]
    own = design.term_columns[mpfc_models.REWARD_KEY]
    rest = np.setdiff1d(
        np.arange(X.shape[1]), [*own, *design.term_columns[mpfc_models.SESSION_KEY]]
    )
    y = out[:, own[0]]
    cut = np.sqrt(collinearity.RANK_TOL)
    fitted = out[:, rest] @ np.linalg.lstsq(out[:, rest], y, rcond=cut)[0]
    r2 = fitted @ fitted / (y @ y)
    np.testing.assert_allclose(
        found["terms"][mpfc_models.REWARD_KEY]["r2"], r2, rtol=1e-6
    )
    assert found["terms"][mpfc_models.REWARD_KEY]["vif"] == pytest.approx(1 / (1 - r2))
