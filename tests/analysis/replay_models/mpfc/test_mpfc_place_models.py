"""The place models of the mPFC series (the project lead's decisions of
2026-12-11): Q-place (Q-kinds and each kind's place-difference term) and
Q-place-content, the term's sum-to-zero contrast and single penalty, the arms
left out by support, the readings and the held-out comparisons. Synthetic
days only."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from continuum_swr_replay.analysis.regression.support import MIN_UNITS
from continuum_swr_replay.analysis.replay_models import content_cohort as cc
from continuum_swr_replay.analysis.replay_models.mpfc import comparison as mc
from continuum_swr_replay.analysis.replay_models.mpfc import design as mpfc_design
from continuum_swr_replay.analysis.replay_models.mpfc import fit as mpfc_fit
from continuum_swr_replay.analysis.replay_models.mpfc import io as mio
from continuum_swr_replay.analysis.replay_models.mpfc import models as mpfc_models
from continuum_swr_replay.analysis.replay_models.mpfc import readings as mpfc_readings
from continuum_swr_replay.analysis.replay_models.mpfc import rows as mr
from continuum_swr_replay.analysis.replay_models.mpfc import summaries as mss
from continuum_swr_replay.analysis.replay_models.mpfc.validation import (
    synthetic_days as md,
)

KINDS = ("E_swr", "E_noswr")
SHARES = mpfc_models.SHARE_WEIGHTS


def _key(event_set: str, weight: str | None = None) -> str:
    return mpfc_models.kernel_key(event_set, weight)


@pytest.fixture(scope="module")
def day() -> mr.DayRows:
    return md.with_counts(
        md.day_rows(5, n_visits=24, events_per_visit=4),
        lambda b: np.full(1, np.log(20.0 * md.STEP)),
        2,
        seed=5,
    )


def _moved_to_arm_0(day: mr.DayRows, arms: tuple[str, ...], visits: int) -> mr.DayRows:
    """The day with the shares of every SWR event on ``arms`` moved to arm 0,
    but on the events of the first ``visits`` visits of each epoch."""
    events = dict(day.events)
    swr = events["E_swr"].copy()
    keep = swr["well_visit_id"].to_numpy() < visits
    for arm in arms:
        moved = np.where(keep, 0.0, swr[arm].to_numpy())
        swr["arm_0"] = swr["arm_0"] + moved
        swr[arm] = swr[arm] - moved
    events["E_swr"] = swr
    return mr.DayRows(
        cells=day.cells,
        rows=day.rows,
        counts=day.counts,
        events=events,
        lead_in=day.lead_in,
        lead_in_counts=day.lead_in_counts,
    )


# --- The table ----------------------------------------------------------------------


def test_q_place_is_q_kinds_and_one_place_difference_term_per_kind():
    models = mpfc_models.MODELS
    place = models[mpfc_models.PLACE]
    assert place.parent == "Q-kinds"
    assert place.added(models) == tuple(mpfc_models.place_key(s) for s in KINDS)
    # Q-place contains Q-kinds: the kinds' plain kernels are kept
    assert set(models["Q-kinds"].terms) < set(place.terms)
    assert {_key(s) for s in KINDS} <= set(place.terms)
    assert SHARES == tuple(f"arm_{a}" for a in range(9))
    assert place.question == (
        "Does a unit respond differently depending on which arm the event represents?"
    )
    (term,) = mpfc_models.TERMS[mpfc_models.place_key("E_swr")].build(
        mpfc_models.default_settings()
    )
    assert term == mpfc_models.PlaceTerm("E_swr")
    assert term.name == "d(E_swr:arm)"
    assert term.arm_name("arm_3") == "d(E_swr:arm_3)"
    assert term.response_name("arm_3") == "k(E_swr:arm_3)"


def test_q_place_content_adds_the_content_weights_but_far_trunk():
    models = mpfc_models.MODELS
    spec = models[mpfc_models.PLACE_CONTENT]
    assert spec.parent == mpfc_models.PLACE
    assert mpfc_models.PLACE_CONTENT_OMITS == "far_trunk"
    assert spec.added(models) == tuple(
        _key(s, w) for w in ("current", "near_well", "near_trunk", "rec") for s in KINDS
    )
    assert not {_key(s, "far_trunk") for s in KINDS} & set(spec.terms)
    # Q-content is unchanged and the joint model has no place-difference term
    assert models["Q-content"].added(models) == tuple(
        _key(s, w) for w in mr.ARM_WEIGHTS for s in KINDS
    )
    assert not {mpfc_models.place_key(s) for s in KINDS} & set(models["joint"].terms)


def test_the_place_models_have_their_session_base_variants():
    variants = mpfc_models.VARIANTS
    for name in (mpfc_models.PLACE, mpfc_models.PLACE_CONTENT):
        variant = variants[f"{name} on B0"]
        added = set(mpfc_models.MODELS[name].terms) - set(
            mpfc_models.MODELS[mpfc_models.BASE].terms
        )
        assert set(variant.terms) == set(mpfc_models.MODELS["B0"].terms) | added
    assert variants[f"{mpfc_models.PLACE} on B0"].parent == "Q-kinds on B0"
    assert variants[f"{mpfc_models.PLACE_CONTENT} on B0"].parent == (
        f"{mpfc_models.PLACE} on B0"
    )


def test_a_kernel_takes_no_share_weight_and_a_place_term_only_a_kind():
    with pytest.raises(ValueError, match="weight must be one of"):
        mpfc_models.KernelTerm("E_swr", "arm_3")
    with pytest.raises(ValueError, match="event set must be one of"):
        mpfc_models.PlaceTerm("E_nonlocal")


@pytest.mark.parametrize("m", [2, 3, 8, 9])
def test_the_contrast_is_orthonormal_and_sums_to_zero(m):
    C = mpfc_models.place_contrast(m)
    assert C.shape == (m, m - 1)
    np.testing.assert_allclose(C.sum(axis=0), 0.0, atol=1e-15)
    np.testing.assert_allclose(C.T @ C, np.eye(m - 1), atol=1e-15)
    # with the mean: an orthonormal basis of every arm vector
    full = np.column_stack([np.full(m, 1 / np.sqrt(m)), C])
    np.testing.assert_allclose(full @ full.T, np.eye(m), atol=1e-15)


def test_the_contrast_needs_two_arms():
    np.testing.assert_allclose(
        mpfc_models.place_contrast(2)[:, 0], np.array([1.0, -1.0]) / np.sqrt(2)
    )
    with pytest.raises(ValueError, match="at least 2 arms"):
        mpfc_models.place_contrast(1)


# --- The design -----------------------------------------------------------------------


def test_the_synthetic_shares_sum_to_one_and_agree_with_the_place_weights(day):
    events = day.events["E_nonlocal"]
    shares = events[list(SHARES)].to_numpy()
    np.testing.assert_allclose(shares.sum(axis=1), 1.0)
    assert (shares >= 0).all()
    current = events["well_visit_id"].to_numpy() % 6
    # each arm's place as the content rows assign it
    place = np.stack(
        [cc.assign_places(np.full(len(events), a), current) for a in range(9)], axis=1
    )
    for name in cc.EFFECT_PLACES:
        np.testing.assert_allclose(
            np.where(place == name, shares, 0.0).sum(axis=1), events[name]
        )
    np.testing.assert_allclose(
        shares[np.arange(len(events)), current], events["current"]
    )
    np.testing.assert_allclose(
        shares[:, 6:].sum(axis=1), events["near_trunk"] + events["far_trunk"]
    )


def test_the_nine_share_columns_add_up_to_the_plain_kernel(day):
    """Not centered: an arm's share columns are the plain kernel's with each
    event weighted by its share, so the nine of a kind sum to the kind's
    plain kernel (the shares of an event sum to 1)."""
    prepared = mpfc_design.prepare_day(day)
    for kind in KINDS:
        term = mpfc_models.PlaceTerm(kind)
        plain = prepared.kernel(mpfc_models.KernelTerm(kind))
        arms = [prepared.share_kernel(term, w) for w in SHARES]
        np.testing.assert_allclose(
            sum(a.values for a in arms), plain.values, rtol=0, atol=1e-12
        )
        np.testing.assert_allclose(sum(a.reach for a in arms), plain.reach, atol=1e-12)
        events = prepared.events[kind]
        for w, a in zip(SHARES, arms, strict=True):
            assert "weight_mean" not in a.counts
            assert a.counts["share_sum"] == pytest.approx(
                events[w].to_numpy()[np.isfinite(events["event_start_s"])].sum()
            )
        # by hand: one arm's columns are the pairs' basis rows times the share
        basis, Z, _ = mpfc_models.kernel_basis()
        row, event, lag = mpfc_design.kernel_pairs(
            prepared.rows, events, events["event_start_s"].to_numpy()
        )
        values = (
            np.asarray(basis.design(lag) @ Z) * events["arm_2"].to_numpy()[event, None]
        )
        by_hand = np.zeros_like(plain.values)
        np.add.at(by_hand, row, values)
        np.testing.assert_allclose(arms[2].values, by_hand, atol=1e-12)


def test_the_term_is_the_contrast_of_the_share_columns_with_one_penalty(day):
    """The term's columns are ``[X_1 ... X_9] (C kron I_K)``, its block one
    penalty ``I_8 kron S`` (``S`` a kernel's), and Q-place's other columns are
    Q-kinds' unchanged."""
    prepared = mpfc_design.prepare_day(day)
    place = mpfc_design.build_day_design(mpfc_models.PLACE, prepared)
    kinds = mpfc_design.build_day_design("Q-kinds", prepared)
    # the shared columns (the own history's are each cell's, not in X)
    for key in set(kinds.term_columns) - {mpfc_models.OWN_KEY}:
        np.testing.assert_array_equal(
            place.X[:, place.term_columns[key]], kinds.X[:, kinds.term_columns[key]]
        )
    C = mpfc_models.place_contrast(9)
    _, Z, S = mpfc_models.kernel_basis()
    K = Z.shape[1]
    for kind in KINDS:
        term = mpfc_models.PlaceTerm(kind)
        assert mpfc_design.place_arms(place, term) == SHARES
        cols = place.term_columns[mpfc_models.place_key(kind)]
        assert len(cols) == 8 * K
        X = np.concatenate(
            [prepared.share_kernel(term, w).values for w in SHARES], axis=1
        )
        np.testing.assert_allclose(
            place.X[:, cols], X @ np.kron(C, np.eye(K)), rtol=0, atol=1e-12
        )
        (j,) = [i for i, n in enumerate(place.block_names) if n == term.name]
        block = place.blocks[j]
        np.testing.assert_array_equal(block.columns, cols)
        assert block.rank == 8 * K
        np.testing.assert_allclose(block.S, np.kron(np.eye(8), S))
        assert not place.held[j]
        assert place.coef_names[cols[0]] == f"{term.name}.0.0"
        assert place.coef_names[cols[-1]] == f"{term.name}.7.{K - 1}"
        for w in SHARES:
            assert place.kernel_counts[term.arm_name(w)]["in_term"]
    assert [n for n in place.block_names if n.startswith("d(")] == [
        "d(E_swr:arm)",
        "d(E_noswr:arm)",
    ]


def test_the_held_out_columns_are_the_training_columns(day):
    """``design_at`` on the day's own rows rebuilds the term's columns."""
    prepared = mpfc_design.prepare_day(day)
    design = mpfc_design.build_day_design(mpfc_models.PLACE, prepared)
    X = mpfc_design.design_at(design, prepared, prepared.rows)
    for kind in KINDS:
        cols = design.term_columns[mpfc_models.place_key(kind)]
        np.testing.assert_allclose(X[:, cols], design.X[:, cols], rtol=0, atol=1e-12)


def test_an_arm_that_fails_support_is_left_out_of_the_term(day):
    """An arm whose share reaches fewer than ``MIN_UNITS`` visits is out of
    the term, which is built over the eight that remain; the share of the
    kind's content on it is recorded (``design.place_shares_left_out``)."""
    assert MIN_UNITS > 2
    few = _moved_to_arm_0(day, ("arm_8",), 2)
    prepared = mpfc_design.prepare_day(few)
    design = mpfc_design.build_day_design(mpfc_models.PLACE, prepared)
    term = mpfc_models.PlaceTerm("E_swr")
    assert not design.kernel_counts[term.arm_name("arm_8")]["in_term"]
    assert mpfc_design.place_arms(design, term) == SHARES[:8]
    assert term.name not in design.left_out
    assert mpfc_models.place_key("E_swr") not in design.terms_left_out
    _, Z, S = mpfc_models.kernel_basis()
    K = Z.shape[1]
    cols = design.term_columns[mpfc_models.place_key("E_swr")]
    assert len(cols) == 7 * K
    X = np.concatenate(
        [prepared.share_kernel(term, w).values for w in SHARES[:8]], axis=1
    )
    np.testing.assert_allclose(
        design.X[:, cols],
        X @ np.kron(mpfc_models.place_contrast(8), np.eye(K)),
        rtol=0,
        atol=1e-12,
    )
    left = mpfc_design.place_shares_left_out(design)
    assert left["E_swr"]["arms_left_out"] == ["arm_8"]
    assert left["E_swr"]["term_left_out"] == ""
    assert left["E_noswr"]["arms_left_out"] == []
    events = prepared.events["E_swr"]
    on_few = events["well_visit_id"].to_numpy() < 2
    assert left["E_swr"]["share_left_out"] == pytest.approx(
        events.loc[on_few, "arm_8"].sum()
    )
    assert left["E_swr"]["share_left_out"] > 0
    assert left["E_swr"]["share_total"] == pytest.approx(
        design.kernel_counts["k(E_swr)"]["n_reaching_a_row"]
    )
    assert 0 < left["E_swr"]["fraction_left_out"] < 1
    # the held-out columns are over the same eight arms
    at = mpfc_design.design_at(design, prepared, prepared.rows)
    np.testing.assert_allclose(at[:, cols], design.X[:, cols], rtol=0, atol=1e-12)
    # a model without the term records nothing
    assert (
        mpfc_design.place_shares_left_out(
            mpfc_design.build_day_design("Q-kinds", prepared)
        )
        == {}
    )


def test_the_term_is_left_out_with_fewer_than_two_arms(day):
    few = _moved_to_arm_0(day, SHARES[1:], 2)
    prepared = mpfc_design.prepare_day(few)
    design = mpfc_design.build_day_design(mpfc_models.PLACE, prepared)
    term = mpfc_models.PlaceTerm("E_swr")
    assert "1 arm(s) pass the support rule" in design.left_out[term.name]
    assert mpfc_models.place_key("E_swr") in design.terms_left_out
    assert mpfc_models.place_key("E_swr") not in design.term_columns
    assert term.name not in design.block_names
    assert mpfc_design.place_arms(design, term) == ()
    left = mpfc_design.place_shares_left_out(design)["E_swr"]
    assert left["arms_left_out"] == list(SHARES)
    assert left["fraction_left_out"] == pytest.approx(1.0)
    assert "support rule" in left["term_left_out"]
    # the other kind's term is in
    assert mpfc_design.place_arms(design, mpfc_models.PlaceTerm("E_noswr")) == SHARES


def test_the_readings_give_each_arms_difference_and_response(day):
    """Per kind and arm, ``d_a`` (``d(<set>:arm_<a>)``) and ``g + d_a``
    (``k(<set>:arm_<a>)``), labeled with the arm; the nine differences sum to
    zero at every lag; an arm left out of the term has no difference and its
    response is the kind's kernel ``g``."""
    few = _moved_to_arm_0(day, ("arm_8",), 2)
    prepared = mpfc_design.prepare_day(few)
    name = mpfc_models.PLACE + " on B0"
    design = mpfc_design.build_day_design(name, prepared)
    held = {
        n: 5.0 for n, h in zip(design.block_names, design.held, strict=True) if not h
    }
    fit = mpfc_fit.fit_day(name, prepared, log_penalties=held)
    curves = mpfc_readings.kernel_curves(fit)
    labels = curves.drop_duplicates("term").set_index("term")["place"]
    assert labels["k(E_swr:arm_3)"] == "arm 3 (leaf arm, well 3)"
    assert labels["d(E_noswr:arm_6)"] == "arm 6 (trunk arm, patch 1)"
    assert labels["k(E_swr)"] == ""
    by = {t: g.sort_values([mr.CELL, "lag_s"]) for t, g in curves.groupby("term")}
    for kind in KINDS:
        g = by[f"k({kind})"]["estimate"].to_numpy()
        assert np.isfinite(g).all()
        arms = SHARES[:8] if kind == "E_swr" else SHARES
        total = sum(by[f"d({kind}:{w})"]["estimate"].to_numpy() for w in arms)
        np.testing.assert_allclose(total, 0.0, atol=1e-10)
        for w in arms:
            d = by[f"d({kind}:{w})"]
            k = by[f"k({kind}:{w})"]
            assert (d["weight"] == w).all() and (d["event_set"] == kind).all()
            np.testing.assert_allclose(
                k["estimate"].to_numpy(), g + d["estimate"].to_numpy(), atol=1e-10
            )
            assert np.isfinite(k["se"]).all()
    out = by["d(E_swr:arm_8)"]
    assert out["estimate"].isna().all()
    assert out["why_no_value"].str.contains("not in the term", regex=False).all()
    k8 = by["k(E_swr:arm_8)"]
    g = by["k(E_swr)"]
    for column in ("estimate", "se", "low", "high"):
        np.testing.assert_allclose(k8[column].to_numpy(), g[column].to_numpy())
    # the design table records the content on the arm left out
    recorded = mio.design_table(fit)["place_share_left_out"]
    assert recorded.nunique() == 1
    assert json.loads(recorded.iloc[0])["E_swr"]["arms_left_out"] == ["arm_8"]


# --- The peaks of the place curves ------------------------------------------------------


def _fit_held(name: str, prepared: mpfc_design.PreparedDay) -> mpfc_fit.DayFit:
    design = mpfc_design.build_day_design(name, prepared)
    held = {
        n: 5.0 for n, h in zip(design.block_names, design.held, strict=True) if not h
    }
    return mpfc_fit.fit_day(name, prepared, log_penalties=held)


@pytest.fixture(scope="module")
def place_fits(day) -> dict[str, mpfc_fit.DayFit]:
    """Q-place on B0 and Q-kinds on B0 on the day with arm 8 of the SWR
    events failing the support rule."""
    prepared = mpfc_design.prepare_day(_moved_to_arm_0(day, ("arm_8",), 2))
    return {
        name: _fit_held(name, prepared)
        for name in (mpfc_models.PLACE + " on B0", "Q-kinds on B0")
    }


_PEAK_SEED, _PEAK_DRAWS = 3, 200


def test_the_peaks_cover_the_place_curves_of_kernel_curves(place_fits):
    """``peak_times`` has a row per unit for every curve of ``kernel_curves``,
    with the same identity and the same reason for no value; arm 8's
    difference of the SWR events (out of the term) has NaN and the reason,
    and its response has a peak."""
    fit = place_fits[mpfc_models.PLACE + " on B0"]
    peaks = mss.peak_times(fit, n_draws=_PEAK_DRAWS, seed=_PEAK_SEED)
    curves = mpfc_readings.kernel_curves(fit)
    identity = [mr.CELL, "term", "event_set", "weight", "place"]
    first = curves.drop_duplicates([mr.CELL, "term"])[[*identity, "why_no_value"]]
    pd.testing.assert_frame_equal(
        peaks[[*identity, "why_no_value"]]
        .sort_values([mr.CELL, "term"])
        .reset_index(drop=True),
        first.sort_values([mr.CELL, "term"]).reset_index(drop=True),
    )
    place = peaks[peaks["place"] != ""]
    assert len(place) == fit.cell_ids.size * 2 * 2 * len(SHARES)
    for kind in KINDS:
        for w in SHARES:
            for term in (f"d({kind}:{w})", f"k({kind}:{w})"):
                rows = place[place["term"] == term]
                assert len(rows) == fit.cell_ids.size
                assert (rows["weight"] == w).all()
                assert (rows["event_set"] == kind).all()
                assert (rows["place"] == mpfc_models.SHARE_LABELS[w]).all()
    by = peaks.set_index(["term", mr.CELL])
    out = by.loc["d(E_swr:arm_8)"]
    assert out["peak_lag_s"].isna().all()
    assert out["why_no_value"].str.contains("not in the term", regex=False).all()
    response = by.loc["k(E_swr:arm_8)"]
    assert np.isfinite(response["peak_lag_s"]).all()
    assert (response["why_no_value"] == "").all()
    # an arm in the term has both peaks
    assert np.isfinite(by.loc["d(E_noswr:arm_8)", "peak_lag_s"]).all()


def test_a_place_curves_peak_is_peak_of_curve_on_its_rows(place_fits):
    """A place curve's peak is ``peak_of_curve`` of the curve's full-width
    rows (``readings._place_rows``) with the fit's whole coefficients and
    covariance, seeded after every kernel of the model."""
    fit = place_fits[mpfc_models.PLACE + " on B0"]
    peaks = mss.peak_times(fit, n_draws=_PEAK_DRAWS, seed=_PEAK_SEED)
    grid = mpfc_models.KERNEL_GRID_S
    n_kernels = (peaks["place"] == "").sum() // fit.cell_ids.size
    places = mpfc_readings._places_of(fit)
    columns = ["peak_lag_s", "peak_sign", "peak_value", "peak_lag_low", "peak_lag_high"]
    for p, (_, piece) in enumerate(places):
        for w in ("arm_0", "arm_5"):
            i = SHARES.index(w)
            d, response = mpfc_readings._place_rows(fit.design, piece, w, grid)
            for j, (term, C) in enumerate(
                ((piece.arm_name(w), d), (piece.response_name(w), response))
            ):
                k = n_kernels + 2 * (p * len(SHARES) + i) + j
                for b, cell in enumerate(fit.cell_ids.tolist()):
                    expected = mss.peak_of_curve(
                        C,
                        fit.beta[b],
                        fit.covariance[b],
                        grid,
                        n_draws=_PEAK_DRAWS,
                        seed=mss._cell_seed(_PEAK_SEED, int(cell), k),
                    )
                    row = peaks[(peaks["term"] == term) & (peaks[mr.CELL] == cell)]
                    assert row[columns].iloc[0].to_dict() == expected


def test_the_peaks_by_day_join_the_place_curves_responding_units(place_fits):
    fit = place_fits[mpfc_models.PLACE + " on B0"]
    peaks = mss.peak_times(fit, n_draws=_PEAK_DRAWS, seed=_PEAK_SEED)
    responding = mss.responding_cells(mpfc_readings.kernel_curves(fit))
    by_day = mss.peak_times_by_day(peaks, responding)
    assert set(by_day["term"]) == set(peaks["term"])
    assert {"k(E_swr:arm_3)", "d(E_noswr:arm_6)"} <= set(by_day["term"])


@pytest.mark.parametrize("name", [mpfc_models.PLACE + " on B0", "Q-kinds on B0"])
def test_the_kernels_peaks_are_unchanged_by_the_place_curves(place_fits, name):
    """Each kernel's peaks are those of the rule before the place curves were
    added: ``peak_of_curve`` on the kernel's own columns, seeded with ``k``
    the kernel's place in the model; the place curves come after."""
    fit = place_fits[name]
    peaks = mss.peak_times(fit, n_draws=_PEAK_DRAWS, seed=_PEAK_SEED)
    basis, Z, _ = mpfc_models.kernel_basis(fit.design.kernel_constraint)
    grid = mpfc_models.KERNEL_GRID_S
    kernels = [
        (key, piece)
        for key in fit.model.terms
        for piece in mpfc_models.TERMS[key].build(fit.settings)
        if isinstance(piece, mpfc_models.KernelTerm)
    ]
    expected = []
    for k, (key, piece) in enumerate(kernels):
        columns = fit.design.term_columns[key]
        for b, cell in enumerate(fit.cell_ids.tolist()):
            expected.append(
                {
                    mr.CELL: int(cell),
                    "term": piece.name,
                    **mss.peak_of_curve(
                        basis.design(grid) @ Z,
                        fit.beta[b, columns],
                        fit.covariance[b][np.ix_(columns, columns)],
                        grid,
                        n_draws=_PEAK_DRAWS,
                        seed=mss._cell_seed(_PEAK_SEED, int(cell), k),
                    ),
                }
            )
    expected = pd.DataFrame(expected)
    kernel_rows = peaks.iloc[: len(expected)].reset_index(drop=True)
    assert (kernel_rows["place"] == "").all()
    assert (peaks.iloc[len(expected) :]["place"] != "").all()
    pd.testing.assert_frame_equal(
        kernel_rows[expected.columns], expected, check_exact=True
    )


# --- The held-out comparisons -----------------------------------------------------------


def test_q_place_is_nested_and_q_place_content_replaces_far_trunk():
    by_name = {c.name: c for c in mc.COMPARISONS}
    for base in ("", " on B0"):
        a = by_name[f"Q-place{base} against Q-kinds{base}"]
        assert a.reading == "alone"
        assert a.replaced == ()
        assert set(mpfc_models.model_of(a.against).terms) < set(
            mpfc_models.model_of(a.model).terms
        )
        b = by_name[f"Q-place-content{base} against Q-content{base}"]
        assert b.reading == "alone"
        assert set(b.replaced) == {
            _key("E_swr", "far_trunk"),
            _key("E_noswr", "far_trunk"),
        }
        larger = set(mpfc_models.model_of(b.model).terms)
        smaller = set(mpfc_models.model_of(b.against).terms)
        assert smaller - set(b.replaced) < larger
        assert set(b.replaced) <= smaller - larger
    names = {m.name for m in mc.compared_models()}
    assert {"Q-place", "Q-place-content", "Q-place on B0"} <= names


def test_a_replaced_term_is_the_smaller_models_own_in_the_gain():
    """Q-place-content against Q-content is read as nested with Q-content's
    ``far_trunk`` kernels replaced (``Comparison.replaced``): the gain is the
    larger model's held-out log likelihood less the smaller's, a session-fold
    where a replaced term is out of Q-content's training fit has no gain, and
    the pair without ``replaced`` is refused (its terms are not nested). The
    scores are those of two cheap models relabeled, so that only the reading
    of the pair is tested."""
    small = md.with_counts(
        md.day_rows(3, n_visits=26, visit_s=0.6, events_per_visit=2),
        lambda b: np.full(1, np.log(20.0 * md.STEP)),
        2,
        seed=3,
    )
    scores = mc.heldout_scores(small, ["B0", "Q-event on B0"])
    content, place = "Q-content on B0", "Q-place-content on B0"
    relabeled = scores.assign(
        model=scores["model"].map({"B0": content, "Q-event on B0": place}),
        model_terms=scores["model"].map(
            {
                "B0": json.dumps(list(mpfc_models.model_of(content).terms)),
                "Q-event on B0": json.dumps(list(mpfc_models.model_of(place).terms)),
            }
        ),
    )
    (comparison,) = [
        c for c in mc.COMPARISONS if c.name == f"{place} against {content}"
    ]
    gains = mc.heldout_gains(relabeled, [comparison]).set_index(mr.CELL)
    assert (gains["why_no_gain"] == "").all()
    assert np.allclose(
        gains["gain_nats"], gains["log_likelihood"] - gains["log_likelihood_against"]
    )
    # a replaced term out of Q-content's training fit: that session-fold has no gain
    trunk = _key("E_swr", "far_trunk")
    first = (relabeled["model"] == content) & (relabeled["fold"] == 0)
    relabeled.loc[first, "terms_left_out"] = json.dumps({trunk: "support"})
    gains = mc.heldout_gains(relabeled, [comparison])
    assert gains["why_no_gain_by_session_fold"].str.contains(trunk, regex=False).all()
    with pytest.raises(ValueError, match="not all terms"):
        mc.heldout_gains(relabeled, [comparison._replace(replaced=())])
