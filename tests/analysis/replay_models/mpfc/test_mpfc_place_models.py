"""The place models of the mPFC series (the project lead's decisions of
2026-12-11): Q-place and Q-place-content, their share weights (not centered),
the support record of the arms left out, their readings and their held-out
comparisons. Synthetic days only."""

from __future__ import annotations

import json

import numpy as np
import pytest

from continuum_swr_replay.analysis.regression.support import MIN_UNITS
from continuum_swr_replay.analysis.replay_models.mpfc import comparison as mc
from continuum_swr_replay.analysis.replay_models.mpfc import design as mpfc_design
from continuum_swr_replay.analysis.replay_models.mpfc import fit as mpfc_fit
from continuum_swr_replay.analysis.replay_models.mpfc import io as mio
from continuum_swr_replay.analysis.replay_models.mpfc import models as mpfc_models
from continuum_swr_replay.analysis.replay_models.mpfc import readings as mpfc_readings
from continuum_swr_replay.analysis.replay_models.mpfc import rows as mr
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


# --- The table ----------------------------------------------------------------------


def test_q_place_replaces_each_kinds_kernel_by_nine_arm_kernels():
    models = mpfc_models.MODELS
    place = models[mpfc_models.PLACE]
    assert place.parent == mpfc_models.BASE
    arms = tuple(_key(s, w) for s in KINDS for w in SHARES)
    assert place.added(models) == arms
    assert not {_key(s) for s in KINDS} & set(place.terms)
    assert SHARES == tuple(f"arm_{a}" for a in range(9))
    assert place.question == (
        "Does a unit respond differently depending on which arm the event represents?"
    )


def test_q_place_content_adds_the_content_weights_but_trunk_oth():
    """``trunk_cur + trunk_oth`` is the share on the three trunk arms, a sum
    of the arm weights: with the nine arm kernels ``trunk_oth`` is not
    identified, so Q-place-content leaves it out."""
    models = mpfc_models.MODELS
    spec = models[mpfc_models.PLACE_CONTENT]
    assert spec.parent == mpfc_models.PLACE
    assert spec.added(models) == tuple(
        _key(s, w) for w in ("cur", "prev", "trunk_cur", "rec") for s in KINDS
    )
    assert not {_key(s, "trunk_oth") for s in KINDS} & set(spec.terms)
    # Q-content is unchanged and the joint model has no place kernel
    assert models["Q-content"].added(models) == tuple(
        _key(s, w) for w in mr.ARM_WEIGHTS for s in KINDS
    )
    assert not {_key(s, w) for s in KINDS for w in SHARES} & set(models["joint"].terms)


def test_the_place_models_have_their_session_base_variants():
    variants = mpfc_models.VARIANTS
    for name in (mpfc_models.PLACE, mpfc_models.PLACE_CONTENT):
        variant = variants[f"{name} on B0"]
        added = set(mpfc_models.MODELS[name].terms) - set(
            mpfc_models.MODELS[mpfc_models.BASE].terms
        )
        assert set(variant.terms) == set(mpfc_models.MODELS["B0"].terms) | added
    assert variants[f"{mpfc_models.PLACE_CONTENT} on B0"].parent == (
        f"{mpfc_models.PLACE} on B0"
    )


def test_only_a_share_weight_is_not_centered():
    term = mpfc_models.kernel_term("E_swr", "arm_3")
    assert not term.centered and term.name == "k(E_swr:arm_3)"
    assert mpfc_models.kernel_term("E_swr", "cur").centered
    assert mpfc_models.kernel_term("E_swr").centered
    with pytest.raises(ValueError, match="share weight"):
        mpfc_models.KernelTerm("E_swr", "arm_3")
    with pytest.raises(ValueError, match="share weight"):
        mpfc_models.KernelTerm("E_swr", "cur", centered=False)
    # every kernel of the models before the place models is centered as before
    for name, spec in mpfc_models.ALL_MODELS.items():
        if mpfc_models.PLACE in name:
            continue
        for key in spec.terms:
            for p in mpfc_models.TERMS[key].build(mpfc_models.default_settings()):
                if isinstance(p, mpfc_models.KernelTerm):
                    assert p.centered and p.weight not in SHARES, (name, key)
    assert mpfc_models.kernel_label(term) == "arm 3 (leaf arm, well 3)"
    assert (
        mpfc_models.kernel_label(mpfc_models.kernel_term("E_swr", "arm_7"))
        == "arm 7 (trunk arm, patch 2)"
    )
    assert mpfc_models.kernel_label(mpfc_models.kernel_term("E_swr", "cur")) == ""


# --- The design -----------------------------------------------------------------------


def test_the_synthetic_shares_sum_to_one_and_agree_with_the_class_weights(day):
    events = day.events["E_nonlocal"]
    shares = events[list(SHARES)].to_numpy()
    np.testing.assert_allclose(shares.sum(axis=1), 1.0)
    assert (shares >= 0).all()
    current = events["well_visit_id"].to_numpy() % 6
    np.testing.assert_allclose(shares[np.arange(len(events)), current], events["cur"])
    np.testing.assert_allclose(
        shares[:, 6:].sum(axis=1), events["trunk_cur"] + events["trunk_oth"]
    )


def test_the_nine_arm_kernels_add_up_to_the_plain_kernel(day):
    """Not centered: a place kernel's columns are the share-weighted plain
    kernel's, so the nine of a kind sum to the kind's plain kernel (the
    shares of an event sum to 1), and each arm's are the plain columns built
    with each event weighted by its share."""
    prepared = mpfc_design.prepare_day(day)
    for kind in KINDS:
        plain = prepared.kernel(mpfc_models.kernel_term(kind))
        arms = [prepared.kernel(mpfc_models.kernel_term(kind, w)) for w in SHARES]
        np.testing.assert_allclose(
            sum(a.values for a in arms), plain.values, rtol=0, atol=1e-12
        )
        np.testing.assert_allclose(sum(a.reach for a in arms), plain.reach, atol=1e-12)
        for w, a in zip(SHARES, arms, strict=True):
            assert "weight_mean" not in a.counts
            assert a.counts["share_sum"] == pytest.approx(
                prepared.events[kind][w]
                .to_numpy()[np.isfinite(prepared.events[kind]["event_start_s"])]
                .sum()
            )
        # by hand: one arm's columns are the pairs' basis rows times the share
        basis, Z, _ = mpfc_models.kernel_basis()
        events = prepared.events[kind]
        row, event, lag = mpfc_design.kernel_pairs(
            prepared.rows, events, events["event_start_s"].to_numpy()
        )
        values = (
            np.asarray(basis.design(lag) @ Z) * events["arm_2"].to_numpy()[event, None]
        )
        by_hand = np.zeros_like(plain.values)
        np.add.at(by_hand, row, values)
        np.testing.assert_allclose(arms[2].values, by_hand, atol=1e-12)


def test_the_existing_weighted_kernels_are_still_centered(day):
    prepared = mpfc_design.prepare_day(day)
    term = mpfc_models.kernel_term("E_swr", "cur")
    kc = prepared.kernel(term)
    events = prepared.events["E_swr"]
    assert kc.counts["weight_mean"] == pytest.approx(events["cur"].mean())
    assert "share_sum" not in kc.counts


def _one_arm_on_few_visits(day: mr.DayRows, arm: str, visits: int) -> mr.DayRows:
    """The day with ``arm``'s share of every SWR event moved to arm 0, but on
    the events of the first ``visits`` visits of each epoch."""
    events = dict(day.events)
    swr = events["E_swr"].copy()
    keep = swr["well_visit_id"].to_numpy() < visits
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


def test_an_arm_left_out_by_support_is_recorded_with_its_content(day):
    """An arm kernel that fails the support rule (its content on fewer than
    ``MIN_UNITS`` visits) is left out of the day's design and recorded as any
    kernel; the share of the kind's content on it is recorded too
    (``design.place_shares_left_out``): that content has no kernel."""
    few = _one_arm_on_few_visits(day, "arm_8", 2)
    prepared = mpfc_design.prepare_day(few)
    design = mpfc_design.build_day_design(mpfc_models.PLACE, prepared)
    name = mpfc_models.kernel_term("E_swr", "arm_8").name
    assert name in design.left_out
    assert _key("E_swr", "arm_8") in design.terms_left_out
    assert _key("E_swr", "arm_7") not in design.terms_left_out
    left = mpfc_design.place_shares_left_out(design)
    assert left["E_swr"]["arms_left_out"] == ["arm_8"]
    assert left["E_noswr"]["arms_left_out"] == []
    events = prepared.events["E_swr"]
    on_few = events["well_visit_id"].to_numpy() < 2
    assert left["E_swr"]["share_left_out"] == pytest.approx(
        events.loc[on_few, "arm_8"].sum()
    )
    assert left["E_swr"]["share_left_out"] > 0
    assert left["E_swr"]["share_total"] == pytest.approx(
        design.kernel_counts[mpfc_models.kernel_term("E_swr", "arm_0").name][
            "n_reaching_a_row"
        ]
    )
    assert 0 < left["E_swr"]["fraction_left_out"] < 1
    # a model without place kernels records nothing
    assert (
        mpfc_design.place_shares_left_out(
            mpfc_design.build_day_design("Q-kinds", prepared)
        )
        == {}
    )
    assert MIN_UNITS > 2


def test_the_readings_name_each_arm_and_survive_an_arm_left_out(day):
    few = _one_arm_on_few_visits(day, "arm_8", 2)
    prepared = mpfc_design.prepare_day(few)
    design = mpfc_design.build_day_design(mpfc_models.PLACE + " on B0", prepared)
    held = {
        n: 5.0 for n, h in zip(design.block_names, design.held, strict=True) if not h
    }
    fit = mpfc_fit.fit_day(mpfc_models.PLACE + " on B0", prepared, log_penalties=held)
    curves = mpfc_readings.kernel_curves(fit)
    labels = curves.drop_duplicates("term").set_index("term")["place"]
    assert labels["k(E_swr:arm_3)"] == "arm 3 (leaf arm, well 3)"
    assert labels["k(E_noswr:arm_6)"] == "arm 6 (trunk arm, patch 1)"
    out = curves[curves["term"] == "k(E_swr:arm_8)"]
    assert out["estimate"].isna().all()
    assert out["why_no_value"].str.contains("left out").all()
    kept = curves[curves["term"] == "k(E_swr:arm_3)"]
    assert np.isfinite(kept["estimate"]).all()
    assert (curves.loc[~curves["term"].str.contains(":arm_"), "place"] == "").all()
    # the design table records the content with no kernel
    recorded = mio.design_table(fit)["place_share_left_out"]
    assert recorded.nunique() == 1
    assert json.loads(recorded.iloc[0])["E_swr"]["arms_left_out"] == ["arm_8"]


# --- The held-out comparisons -----------------------------------------------------------


def test_the_place_comparisons_are_read_as_nested_with_the_terms_they_replace():
    by_name = {c.name: c for c in mc.COMPARISONS}
    for base in ("", " on B0"):
        a = by_name[f"Q-place{base} against Q-kinds{base}"]
        assert a.reading == "alone"
        assert set(a.replaced) == {_key("E_swr"), _key("E_noswr")}
        b = by_name[f"Q-place-content{base} against Q-content{base}"]
        assert b.reading == "alone"
        assert set(b.replaced) == {
            _key("E_swr"),
            _key("E_noswr"),
            _key("E_swr", "trunk_oth"),
            _key("E_noswr", "trunk_oth"),
        }
        for c in (a, b):
            larger = set(mpfc_models.model_of(c.model).terms)
            smaller = set(mpfc_models.model_of(c.against).terms)
            assert smaller - set(c.replaced) < larger
            assert set(c.replaced) <= smaller - larger
    names = {m.name for m in mc.compared_models()}
    assert {"Q-place", "Q-place-content", "Q-place on B0"} <= names


def test_a_replaced_term_is_the_smaller_models_own_in_the_gain():
    """Q-place against Q-kinds is read as nested with the kinds' plain
    kernels replaced (``Comparison.replaced``): the gain is the larger
    model's held-out log likelihood less the smaller's, a session-fold where
    a replaced term is out of Q-kinds' training fit has no gain, and the
    pair without ``replaced`` is refused (its terms are not nested). The
    scores are those of two cheap models relabeled, so that only the reading
    of the pair is tested."""
    small = md.with_counts(
        md.day_rows(3, n_visits=26, visit_s=0.6, events_per_visit=2),
        lambda b: np.full(1, np.log(20.0 * md.STEP)),
        2,
        seed=3,
    )
    scores = mc.heldout_scores(small, ["B0", "Q-event on B0"])
    kinds, place = "Q-kinds on B0", "Q-place on B0"
    relabeled = scores.assign(
        model=scores["model"].map({"B0": kinds, "Q-event on B0": place}),
        model_terms=scores["model"].map(
            {
                "B0": json.dumps(list(mpfc_models.model_of(kinds).terms)),
                "Q-event on B0": json.dumps(list(mpfc_models.model_of(place).terms)),
            }
        ),
    )
    (comparison,) = [c for c in mc.COMPARISONS if c.name == f"{place} against {kinds}"]
    gains = mc.heldout_gains(relabeled, [comparison]).set_index(mr.CELL)
    assert (gains["why_no_gain"] == "").all()
    assert np.allclose(
        gains["gain_nats"], gains["log_likelihood"] - gains["log_likelihood_against"]
    )
    # a replaced term out of Q-kinds' training fit: that session-fold has no gain
    first = (relabeled["model"] == kinds) & (relabeled["fold"] == 0)
    relabeled.loc[first, "terms_left_out"] = json.dumps({_key("E_swr"): "support"})
    gains = mc.heldout_gains(relabeled, [comparison])
    assert (
        gains["why_no_gain_by_session_fold"]
        .str.contains(_key("E_swr"), regex=False)
        .all()
    )
    with pytest.raises(ValueError, match="not all terms"):
        mc.heldout_gains(relabeled, [comparison._replace(replaced=())])
