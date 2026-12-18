"""The mpfc summary's series values, read from a tiny made-up run of the mPFC
model series and its cross-validation: each share from its model, term and
estimand; the similarity and the peak times through the figure's functions;
each held-out gain from its entry's row, whole and in each region of the
held-out rows; a missing table, a partial table or a held-out run of other fits
refuses; a value is pending for its tables, not as a draft."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from continuum_swr_replay.analysis.replay_models.mpfc import (
    comparison as msc,
)
from continuum_swr_replay.analysis.replay_models.mpfc import (
    models as mpfc_models,
)
from continuum_swr_replay.reported.emit import macro_name
from continuum_swr_replay.reported.formatting import formatted
from continuum_swr_replay.reported.mpfc import series as s
from continuum_swr_replay.reported.mpfc.common import TAGS
from continuum_swr_replay.reported.questions import tag_problems
from tests.support._mpfc_stored_runs import place_gains, place_scores

ANIMALS = ("a1", "a2", "a3")
WHOLE = {
    "partial": False,
    "animals_planned": ",".join(ANIMALS),
    "animals_read": ",".join(ANIMALS),
}
PLAN = {
    "sessions": {a: [[a, "20200101", "02_r1"]] for a in ANIMALS},
    "kinds": [],
    "models": ["B6", "Q-kinds"],
    "settings": {"choice": "per_response"},
    "fit_bys": [],
    "response": "real",
    "inputs": {"event_table": {"sha256": "e"}},
}
LAGS = np.round(np.arange(-0.24, 0.2401, 0.01), 3)
#: Each cell's peak height for SWR and No SWR events: cells 0 to 2 respond
#: to both (the band is the curve +- 0.3), two of them with one sign; cell 3
#: responds to neither.
HEIGHTS = ((0.8, 0.6), (-0.8, -0.5), (0.8, -0.6), (0.05, 0.05))


def _kernel_curves() -> pd.DataFrame:
    """Q-kinds' kernels, one day per animal; the SWR peaks at 50 ms, the No
    SWR peaks at 20, 30 and 40 ms in the three animals; and a decoy model."""
    rows = []
    for k, animal in enumerate(ANIMALS):
        for cell, heights in enumerate(HEIGHTS):
            for term, height, center in (
                ("k(E_swr)", heights[0], 0.05),
                ("k(E_noswr)", heights[1], 0.02 + 0.01 * k),
            ):
                for model in ("Q-kinds", "joint"):
                    scale = 1.0 if model == "Q-kinds" else -3.0
                    curve = (
                        scale * height * np.exp(-0.5 * ((LAGS - center) / 0.04) ** 2)
                    )
                    for lag, value in zip(LAGS, curve, strict=True):
                        rows.append(
                            {
                                "animal": animal, "session_date": "20200101",
                                "epoch": "", "fit_by": "day", "cell_id": cell,
                                "kind": "mPFC cell", "model": model,
                                "settings": "s", "term": term,
                                "event_set": term[2:-1], "weight": "",
                                "lag_s": lag, "estimate": value, "se": 0.1,
                                "low": value - 0.3, "high": value + 0.3,
                                "why_no_value": "",
                            }
                        )  # fmt: skip
    return pd.DataFrame(rows).assign(**WHOLE)


def _peak_times(curves: pd.DataFrame) -> pd.DataFrame:
    key = [
        c
        for c in curves.columns
        if c not in ("lag_s", "estimate", "se", "low", "high", *WHOLE)
    ]
    top = curves.loc[curves.groupby(key)["estimate"].apply(lambda x: x.abs().idxmax())]
    return top.rename(columns={"lag_s": "peak_lag_s", "estimate": "peak_value"})[
        [*key, "peak_lag_s", "peak_value", *WHOLE]
    ]


#: The shares over the animals: (model, term, estimand) -> estimate.
SHARES = {
    ("Q-kinds", "k(E_swr)", "share_responding"): 0.6,
    ("Q-kinds", "k(E_swr)", "share_above_only"): 0.3,
    ("Q-kinds", "k(E_swr)", "share_below_only"): 0.2,
    ("Q-kinds", "k(E_noswr)", "share_responding"): 0.5,
    ("Q-kinds", "k(E_swr) - k(E_noswr)", "share_responding"): 0.35,
    ("Q-lfp-only", "k(E_lfp_only)", "share_responding"): 0.15,
    ("Q-lfp-only", "k(E_swr)", "share_responding"): 0.99,
    ("joint", "k(E_swr:current)", "share_responding"): 0.21,
    ("joint", "k(E_noswr:current)", "share_responding"): 0.22,
    ("joint", "k(E_swr:rew)", "share_responding"): 0.05,
    ("joint", "k(E_noswr:rew)", "share_responding"): 0.06,
    ("joint", "k(E_swr:near_well)", "share_responding"): 0.11,
    ("joint", "k(E_noswr:near_well)", "share_responding"): 0.12,
    ("joint", "k(E_swr:near_trunk)", "share_responding"): 0.13,
    ("joint", "k(E_noswr:near_trunk)", "share_responding"): 0.14,
    ("joint", "k(E_swr:far_trunk)", "share_responding"): 0.15,
    ("joint", "k(E_noswr:far_trunk)", "share_responding"): 0.16,
    ("joint", "k(E_swr:rec)", "share_responding"): 0.17,
    ("joint", "k(E_noswr:rec)", "share_responding"): 0.18,
}
#: The direction of each weighted kernel of the joint model: this part of
#: its responding share is above zero only, and this part below zero only.
DIRECTIONS = {"share_above_only": 0.6, "share_below_only": 0.3}
SHARES |= {
    (model, term, estimand): share * part
    for (model, term, _), share in list(SHARES.items())
    if model == "joint"
    for estimand, part in DIRECTIONS.items()
}


def _share_tables() -> tuple[pd.DataFrame, pd.DataFrame]:
    over = pd.DataFrame(
        [
            {
                "model": m, "term": t, "estimand_id": e, "cells": "all",
                "estimate": x, "low": x - 0.05, "high": x + 0.1,
                "n_animals": len(ANIMALS), "n_days": 7, "fit_by": "day",
                "n_units_without_value": 0,
            }
            for (m, t, e), x in SHARES.items()
        ]
    ).assign(**WHOLE)  # fmt: skip
    spread = pd.DataFrame(
        [
            {
                "model": m, "term": t, "estimand_id": e, "animal": a,
                "day_mean": (0.4, 0.02, 0.06)[k] if t == "k(E_lfp_only)" else 0.5,
            }
            for (m, t, e) in SHARES
            for k, a in enumerate(ANIMALS)
        ]
    ).assign(**WHOLE)  # fmt: skip
    return over, spread


ENTRIES = (
    *msc.HELDOUT_KIND_ENTRIES,
    *msc.HELDOUT_DEPENDENCE_ENTRIES,
    *msc.HELDOUT_PLACE_ENTRIES,
)
#: The entries whose rows the stage's summary holds; the others are made from
#: its stored scores (``comparison.COMPARISONS_FROM_SCORES``).
FROM_SCORES = {(c.model, c.against) for c in msc.COMPARISONS_FROM_SCORES}
STORED = tuple(e for e in ENTRIES if (e[1], e[2]) not in FROM_SCORES)
#: Q-place-content's held-out log likelihood less Q-place's in every unit and
#: fold of the stored scores, by animal (``place_scores``).
STEPS = {"a1": 0.5, "a2": 0.25, "a3": -0.125}
#: Each region's gain is the entry's whole gain plus this.
REGION_SHIFT = {"_event_window": 0.01, "_outside_event_window": -0.01}


def _heldout() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Each entry's summary row (its own estimate, ``0.001 * (k + 1)``; the
    first 0.00086) with a row of the same models on base B0, the animals'
    gains, and the same in each region (the whole gain plus
    :data:`REGION_SHIFT`, one more animal with a positive gain inside the
    window and one fewer outside it)."""
    summary, animals = [], []
    for k, (_, model, against) in enumerate(STORED):
        estimate = 0.00086 if k == 0 else 0.001 * (k + 1)
        regions = {
            f"gain_per_spike{r}{suffix}": value
            for r, shift in REGION_SHIFT.items()
            for suffix, value in (
                ("_estimate", estimate + shift),
                ("_low", estimate + shift - 0.0005),
                ("_high", estimate + shift + 0.0007),
                ("_n_animals_positive", 1 + k % 3 + (1 if shift > 0 else -1)),
                ("_n_units", len(ANIMALS)),
            )
        }
        for base, x in (("B6", estimate), ("B0", 9.0)):
            summary.append(
                {
                    "fit_by": "animal", "model": model, "against": against,
                    "base": base, "comparison": f"{model} against {against}",
                    "value": "gain_per_spike", "estimate": x,
                    "low": x - 0.0005, "high": x + 0.0007,
                    "n_animals": len(ANIMALS), "n_animals_positive": 1 + k % 3,
                    "n_units_without_value": 0, "n_folds": 5, "block_visits": 5,
                    "penalties": "reml", "n_draws": 2000, "seed": 0, **regions,
                }
            )  # fmt: skip
        animals += [
            {
                "fit_by": "animal", "model": model, "against": against,
                "base": "B6", "animal": a, "value": "gain_per_spike",
                "gain_per_spike": estimate,
                **{f"gain_per_spike{r}": estimate + x for r, x in REGION_SHIFT.items()},
            }
            for a in ANIMALS
        ]  # fmt: skip
    return pd.DataFrame(summary).assign(**WHOLE), pd.DataFrame(animals).assign(**WHOLE)


def tables() -> dict[str, pd.DataFrame]:
    curves = _kernel_curves()
    over, spread = _share_tables()
    return {
        s.KERNEL_CURVES: curves,
        s.PEAK_TIMES: _peak_times(curves),
        s.SHARES_OVER_ANIMALS: over,
        s.SHARES_SPREAD: spread,
    }


def write_runs(root, found=None, heldout=None, heldout_plan=None):
    """The fit's run and the cross-validation run under ``root``; the held-out
    stage's folder is returned with the fit's."""
    run_dir, cv = root / "fit__response-real", root / "cv__response-real"
    (run_dir / "summaries").mkdir(parents=True)
    for name, table in (tables() if found is None else found).items():
        table.to_parquet(run_dir / "summaries" / f"{name}.parquet")
    (run_dir / "run.json").write_text(json.dumps(PLAN))
    stage = cv / "heldout" / "folds5_block5_reml_models0"
    (stage / "summary").mkdir(parents=True)
    (cv / "run.json").write_text(json.dumps(heldout_plan or PLAN))
    summary, animals = _heldout() if heldout is None else heldout
    summary.to_parquet(stage / "summary" / "gain_summary.parquet")
    animals.to_parquet(stage / "summary" / "animal_gains.parquet")
    place_scores(STEPS, WHOLE).to_parquet(stage / "summary" / "scores.parquet")
    return run_dir, stage


def build(tmp_path, **kwargs):
    run = s.read_series_run(*write_runs(tmp_path, **kwargs))
    return {v.key: v for v in s.series_values(run)}


def test_each_share_is_read_from_its_model_term_and_estimand(tmp_path):
    values = build(tmp_path)
    got = {k: v.value for k, v in values.items()}
    assert got["series_responding_share_swr"] == pytest.approx(0.6)
    assert got["series_responding_share_swr_low"] == pytest.approx(0.55)
    assert got["series_responding_share_swr_high"] == pytest.approx(0.7)
    assert got["series_responding_share_no_swr"] == pytest.approx(0.5)
    assert got["series_responding_share_kind_difference"] == pytest.approx(0.35)
    assert got["series_responding_share_kind_difference_high"] == pytest.approx(0.45)
    assert got["series_increase_share_swr"] == pytest.approx(0.3)
    assert got["series_decrease_share_swr"] == pytest.approx(0.2)
    # the model without the non-local event's own term, not Q-lfp-only's SWR
    assert got["series_responding_share_swr_without_nonlocal"] == pytest.approx(0.15)
    assert got["series_responding_share_swr_without_nonlocal_animal_min"] == (
        pytest.approx(0.02)
    )
    assert got["series_responding_share_swr_without_nonlocal_animal_max"] == (
        pytest.approx(0.4)
    )
    assert got["series_depends_share_content_swr"] == pytest.approx(0.21)
    assert got["series_depends_share_content_no_swr"] == pytest.approx(0.22)
    assert got["series_depends_share_reward_swr"] == pytest.approx(0.05)
    assert got["series_depends_share_reward_no_swr"] == pytest.approx(0.06)
    assert formatted(values["series_responding_share_swr"], latex=True) == "60"


def test_every_weight_s_share_is_read_and_only_the_drawn_ones_name_figure_7g(
    tmp_path,
):
    """The joint model's weighted kernels: every weight of the series has its
    share for each kind; Figure 7g draws the current arm's content and reward
    only."""
    values = build(tmp_path)
    got = {k: v.value for k, v in values.items()}
    assert {weight for _, weight, _, _ in s.DEPENDENCE_WEIGHTS} == set(
        mpfc_models.WEIGHTS
    )
    for word, swr, no_swr in (
        ("near_well", 0.11, 0.12),
        ("near_trunk", 0.13, 0.14),
        ("far_trunk", 0.15, 0.16),
        ("not_visited_recently", 0.17, 0.18),
    ):
        key = f"series_depends_share_content_{word}"
        assert got[f"{key}_swr"] == pytest.approx(swr)
        assert got[f"{key}_no_swr"] == pytest.approx(no_swr)
        assert values[f"{key}_swr"].questions == ("4.4",)
        assert values[f"{key}_swr"].figures == ()
    assert "k(E_noswr:rec)" in (
        values["series_depends_share_content_not_visited_recently_no_swr"].description
    )
    assert values["series_depends_share_content_swr"].figures == ("7g",)
    assert values["series_depends_share_reward_no_swr"].figures == ("7g",)


def test_each_weight_s_share_is_split_by_the_direction_of_the_change(tmp_path):
    """The units whose weighted kernel is above zero only (a higher rate with
    more of the weight) and below zero only, for every weight and kind; no
    figure draws them."""
    values = build(tmp_path)
    for word, weight, _, _ in s.DEPENDENCE_WEIGHTS:
        for kind, event_set in (("swr", "E_swr"), ("no_swr", "E_noswr")):
            key = f"series_depends_share_{word}_{kind}"
            share = SHARES[("joint", f"k({event_set}:{weight})", "share_responding")]
            assert values[f"{key}_increase"].value == pytest.approx(share * 0.6)
            assert values[f"{key}_decrease"].value == pytest.approx(share * 0.3)
            for direction in ("increase", "decrease"):
                assert values[f"{key}_{direction}"].questions == ("4.4",)
                assert values[f"{key}_{direction}"].figures == ()
    up = values["series_depends_share_content_swr_increase"].description
    down = values["series_depends_share_content_swr_decrease"].description
    assert "above zero" in up and "higher rate" in up
    assert "below zero" in down and "lower rate" in down


def test_the_similarity_and_the_peak_times_are_the_figure_s(tmp_path):
    got = {k: v.value for k, v in build(tmp_path).items()}
    # four cells with both peaks in each animal (panel c's count)
    assert got["series_units"] == 12
    assert got["series_days"] == 3 and got["series_animals"] == 3
    # of the three cells responding to both, two have one sign
    assert got["series_same_sign_share"] == pytest.approx(2 / 3)
    assert got["series_same_sign_share_low"] == pytest.approx(2 / 3)
    # the peaks' ranks (3.5, 1, 3.5, 2) and (4, 2, 1, 3): r = 0.5 / sqrt(22.5)
    assert got["series_peak_rank_correlation"] == pytest.approx(0.5 / np.sqrt(22.5))
    # the responding cells' median peak, the animals' mean: 50 ms; 20, 30, 40
    assert got["series_peak_time_median_swr_ms"] == pytest.approx(50.0)
    assert got["series_peak_time_median_no_swr_ms"] == pytest.approx(30.0)


def test_each_heldout_gain_is_its_entry_s_row_on_the_full_base(tmp_path):
    values = build(tmp_path)
    got = {k: v.value for k, v in values.items()}
    assert set(s.HELDOUT_WORDS) == {(m, a) for _, m, a in ENTRIES}
    for k, (_, model, against) in enumerate(STORED):
        key = f"series_heldout_{s.HELDOUT_WORDS[(model, against)][0]}"
        estimate = 0.00086 if k == 0 else 0.001 * (k + 1)
        assert got[key] == pytest.approx(estimate)
        assert got[f"{key}_low"] == pytest.approx(estimate - 0.0005)
        assert got[f"{key}_high"] == pytest.approx(estimate + 0.0007)
        assert got[f"{key}_animals_positive"] == 1 + k % 3
    first = values["series_heldout_events_vs_none"]
    assert formatted(first) == "+0.00086"
    assert first.unit == "nats per held-out spike"
    assert values["series_heldout_reward"].figures == ("7h",)
    assert values["series_heldout_swr_without_nonlocal"].questions == ("4.2", "4.3")
    # the place models' gains are read and are in no figure
    for word in ("place", "place_beyond_relation"):
        assert values[f"series_heldout_{word}"].questions == ("4.4",)
        assert values[f"series_heldout_{word}"].figures == ()
    assert "Q-place against Q-kinds" in values["series_heldout_place"].description
    assert "Q-place-content against Q-content" in (
        values["series_heldout_place_beyond_relation"].description
    )


def test_each_heldout_gain_is_also_read_in_each_region_of_the_held_out_rows(
    tmp_path,
):
    """Inside and outside the event window: the region's own columns of the
    entry's row, with the entry's questions and no figure."""
    values = build(tmp_path)
    got = {k: v.value for k, v in values.items()}
    for k, (_, model, against) in enumerate(STORED):
        whole = f"series_heldout_{s.HELDOUT_WORDS[(model, against)][0]}"
        estimate = 0.00086 if k == 0 else 0.001 * (k + 1)
        for region, shift in REGION_SHIFT.items():
            key = f"{whole}{region}"
            assert got[key] == pytest.approx(estimate + shift)
            assert got[f"{key}_low"] == pytest.approx(estimate + shift - 0.0005)
            assert got[f"{key}_high"] == pytest.approx(estimate + shift + 0.0007)
            assert got[f"{key}_animals_positive"] == (
                1 + k % 3 + (1 if shift > 0 else -1)
            )
            assert got[f"{key}_animals"] == len(ANIMALS)
            assert values[key].questions == values[whole].questions
            assert values[key].figures == ()
    inside = values["series_heldout_content_current_arm_event_window"]
    outside = values["series_heldout_content_current_arm_outside_event_window"]
    assert "within 250 ms" in inside.description
    assert "outside" in outside.description and "outside" not in inside.description


def test_the_gain_the_stage_did_not_make_is_made_from_its_stored_scores(tmp_path):
    """Q-place-content against Q-place: the mean over the animals of each
    animal's summed difference of the two models' stored held-out log
    likelihoods over its held-out spikes, whole and in each region."""
    assert FROM_SCORES == {("Q-place-content", "Q-place")}
    values = build(tmp_path)
    key = "series_heldout_relation_beyond_place"
    for region, positive in (
        ("", 2),
        ("_event_window", 2),
        ("_outside_event_window", 0),
    ):
        gains = (
            dict.fromkeys(STEPS, 0.0)
            if region == "_outside_event_window"
            else place_gains(STEPS, region)
        )
        estimate = np.mean(list(gains.values()))
        assert values[f"{key}{region}"].value == pytest.approx(estimate)
        assert values[f"{key}{region}_animals_positive"].value == positive
        assert values[f"{key}{region}_animals"].value == len(ANIMALS)
        if region != "_outside_event_window":
            assert (
                values[f"{key}{region}_low"].value
                < estimate
                < values[f"{key}{region}_high"].value
            )
        assert values[f"{key}{region}"].questions == ("4.4",)
        assert values[f"{key}{region}"].figures == ()
    assert "Q-place-content against Q-place" in values[key].description
    assert "scores.parquet" in values[key].source
    assert "scores.parquet" not in values["series_heldout_place"].source


def test_a_region_without_every_animal_s_gain_refuses(tmp_path):
    summary, animals = _heldout()
    reward = (animals["model"] == "Q-reward") & (animals["animal"] == "a2")
    animals.loc[reward, "gain_per_spike_event_window"] = np.nan
    with pytest.raises(ValueError, match="Q-reward against Q-kinds.*event window"):
        build(tmp_path, heldout=(summary, animals))


def test_a_series_value_is_pending_for_its_tables_not_as_a_draft(tmp_path):
    values = build(tmp_path)
    assert not hasattr(s, "DRAFT_NOTE")
    assert not any("draft" in (v.pending or "") for v in values.values())
    assert "has no provenance record" in values["series_units"].pending


def test_a_run_without_a_stored_cohort_and_fit_is_pending_to_be_refitted(tmp_path):
    """The run's own staleness (``series_run_reader.series_run_staleness``,
    with the mPFC store's formats) enters every value's note: a run whose
    folder holds no cohort or fit header records no visit rules."""
    run = s.read_series_run(*write_runs(tmp_path))
    assert run.run_note is not None
    assert "stores no cohort or fit header" in run.run_note
    for value in s.series_values(run):
        assert run.run_note in value.pending


def test_a_missing_or_partial_table_refuses(tmp_path):
    found = tables()
    del found[s.PEAK_TIMES]
    with pytest.raises(FileNotFoundError, match="peak_times"):
        build(tmp_path / "a", found=found)
    found = tables()
    found[s.SHARES_SPREAD].loc[0, "partial"] = True
    with pytest.raises(ValueError, match="is partial"):
        build(tmp_path / "b", found=found)
    summary, animals = _heldout()
    animals["animals_read"] = "a1,a2"
    with pytest.raises(ValueError, match="'animal_gains' is over the animals a1,a2"):
        build(tmp_path / "c", heldout=(summary, animals))


def test_a_heldout_run_of_other_fits_refuses(tmp_path):
    with pytest.raises(ValueError, match="differ in models"):
        build(tmp_path, heldout_plan={**PLAN, "models": ["B6"]})


def test_the_tags_are_known_and_the_macros_are_the_draft_s():
    for tags in TAGS.values():
        assert tag_problems(tags.questions, tags.figures) == []
    assert macro_name(
        "mpfc", "series_responding_share_swr_without_nonlocal_animal_min"
    ) == ("MpfcSeriesRespondingShareSwrWithoutNonlocalAnimalMin")
