"""The behavior summary's content series values, read from a tiny made-up
content series run: each odds ratio from its table, row and scale; each
observed share in its cell, merged as Figure 5b and 5c merge it; a missing table or
a partial run refuses; every value is pending as a draft."""

from __future__ import annotations

import itertools
import json

import numpy as np
import pandas as pd
import pytest

from continuum_swr_replay.analysis.replay_models.content import checks
from continuum_swr_replay.analysis.replay_models.content import (
    comparison as csc,
)
from continuum_swr_replay.analysis.replay_models.content import plain_shares as ps
from continuum_swr_replay.analysis.replay_models.content.models import ALL_MODELS
from continuum_swr_replay.analysis.replay_models.series_run_reader import (
    only_heldout_dir,
)
from continuum_swr_replay.reported.behavior import content_series as c
from continuum_swr_replay.reported.behavior.common import TAGS
from continuum_swr_replay.reported.questions import tag_problems

ANIMALS = "a1,a2"
WHOLE = {"partial": False, "animals_planned": ANIMALS, "animals_read": ANIMALS}
PLAN = {
    "sessions": {"a1": [["a1", "20200101", "02_r1"]]},
    "model_terms": {m: list(ALL_MODELS[m].terms) for m in c.VALUE_TABLES},
}


def _value_tables() -> dict[str, pd.DataFrame]:
    """Every estimand at both scales; the raw unit's log value 0.1, the
    other scale's 7 (a value read at the wrong scale shows)."""
    out = {}
    for model, name in c.VALUE_TABLES.items():
        rows = [
            {
                "estimand_id": e.estimand,
                "scale": scale,
                "tested": tested,
                "estimate": value,
                "low": value - 0.1,
                "high": value + 0.2,
                "n_animals": 2,
                "n_animals_same_sign": 2,
                "n_units_without_value": 0,
                **WHOLE,
            }
            for e in c.ESTIMANDS
            if e.model == model
            for scale, value in (("per_raw_unit", 0.1), ("per_row_sd", 7.0))
            for tested in ("SWR", "No SWR", "SWR minus No SWR")
        ]
        # an estimand read at both scales (value_arm) is one row per scale
        out[name] = pd.DataFrame(rows).drop_duplicates(
            ["estimand_id", "scale", "tested"]
        )
    return out


def _observed_shares() -> pd.DataFrame:
    """Two animals' shares in cells of 0.5 s to 8 s after arrival. SWR events
    are few in the first four cells (merged into 0 to 2 s), No SWR events
    are many everywhere. Each event has its share on the current arm (1 arm)
    and on the other patches' four well arms (the place far_well), none on
    the other places."""
    rows = []
    for animal in ("a1", "a2"):
        for kind in ("SWR", "No SWR"):
            for j in range(16):
                events = 4 if (kind == "SWR" and j < 4) else 20
                current = 0.05 * (j + 1) if animal == "a1" else 0.2
                row = {
                    "animal": animal, "kind": kind, "state": "all",
                    "axis": "arrival", "cell": str(j), "point": 0.5 * j + 0.25,
                    "cell_start_s": 0.5 * j, "cell_end_s": 0.5 * j + 0.5,
                    "events": events, "visits": events, "why_no_value": "",
                }  # fmt: skip
                for klass in ps.ARM_CLASSES:
                    share = {"current": current, "far_well": 1 - current}
                    arms = {"current": 1.0, "far_well": 4.0}
                    has = klass in share
                    row[f"share_{klass}"] = share.get(klass, np.nan)
                    row[f"share_per_arm_{klass}"] = (
                        share[klass] / arms[klass] if has else np.nan
                    )
                    row[f"arms_{klass}"] = arms.get(klass, np.nan)
                    row[f"events_with_{klass}"] = events if has else 0
                    row[f"events_without_{klass}"] = 0 if has else events
                rows.append(row)
    return pd.DataFrame(rows).assign(**WHOLE)


#: The recency curve's grid read (the model's count; 1, 2, 20 and 31 visits
#: since the arm's last visit) and each kind's simultaneous band there: SWR's
#: excludes 0 at the counts 2 and 21 and at 32 (past the drawn range), No
#: SWR's nowhere. The count 21, 20 visits since, is the drawn range's last.
RECENCY_POINTS = (2.0, 3.0, 21.0, 32.0)
RECENCY_BANDS = {
    "SWR": [(0.1, 0.9), (-0.1, 0.5), (0.05, 0.3), (0.2, 0.4)],
    "No SWR": [(-0.5, 0.5)] * 4,
    "SWR minus No SWR": [(-0.3, 0.7)] * 4,
}


def _recency_curves() -> pd.DataFrame:
    """The recency curves over the animals: the joint model's on the place
    far_well for each kind and the difference, its estimate at the count 2
    0.4 (SWR), -0.2 (No SWR), 0.6 (the difference), its pointwise interval
    +/- 0.1 there; and another model's line, which is not read."""
    first = {"SWR": 0.4, "No SWR": -0.2, "SWR minus No SWR": 0.6}
    rows = []
    for model in ("joint", "joint:prev"):
        for kind, bands in RECENCY_BANDS.items():
            for j, (point, (low, high)) in enumerate(
                zip(RECENCY_POINTS, bands, strict=True)
            ):
                estimate = first[kind] if j == 0 else (low + high) / 2
                rows.append(
                    {
                        "model": model,
                        "kind": kind,
                        "place": "far_well",
                        "point": point,
                        "estimate": estimate + (model != "joint"),
                        "pointwise_low": estimate - 0.1,
                        "pointwise_high": estimate + 0.1,
                        "low": low,
                        "high": high,
                        "n_animals": 2,
                        "n_animals_same_sign": 1 if kind == "No SWR" else 2,
                        "n_units_without_value": 0,
                    }
                )
    return pd.DataFrame(rows).assign(**WHOLE)


QUESTIONS = {comparison.name: comparison.question for comparison in csc.COMPARISONS}


def _gains(
    partial: bool = False, difference: bool = True
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The held-out stage's gains and summary: every entry read
    (``READ_ENTRIES``: those of ``HELDOUT_ENTRIES``, the first-visit step and
    the previous event's two terms)
    and one comparison the builder does not read, the
    animal fits' rows, each with its own number, and in the summary SWR less
    No SWR (without ``difference``, as a summary made before it existed);
    with ``partial``, as a stage whose day units were not scored."""
    stage = {**WHOLE, "partial": partial, "animals_read": "" if partial else ANIMALS}
    comparisons = [comparison for _, comparison in c.READ_ENTRIES]
    comparisons.append("joint:unc against joint")
    gains, summary = [], []
    kinds = ("SWR", "No SWR", "SWR minus No SWR")[: 3 if difference else 2]
    for i, comparison in enumerate(comparisons):
        for k, kind in enumerate(kinds):
            estimate = 0.001 * (i + 1) + 0.0001 * k
            shared = {
                "fit_by": "animal",
                "comparison": comparison,
                "kind": kind,
                "question": QUESTIONS[comparison],
                **stage,
            }
            summary.append(
                {
                    **shared,
                    "reading": "step",
                    "n_folds": 5,
                    "block_visits": 5,
                    "penalties": "reml",
                    "estimate": estimate,
                    "low": estimate - 0.0005,
                    "high": estimate + 0.0007,
                    "n_animals": 2,
                    "n_animals_positive": 1 + k,
                    "n_units_without_value": 0,
                }
            )
            gains += [
                {**shared, "animal": animal, "gain_per_event": estimate}
                for animal in ANIMALS.split(",")
                if k < 2
            ]
    return pd.DataFrame(gains), pd.DataFrame(summary)


def write_run(root, found, heldout=None):
    run_dir = root / "run"
    (run_dir / "summaries").mkdir(parents=True)
    for name, table in found.items():
        table.to_parquet(run_dir / "summaries" / f"{name}.parquet")
    (run_dir / "run.json").write_text(json.dumps(PLAN))
    gains, summary = _gains() if heldout is None else heldout
    stage = run_dir / "heldout" / "folds5_block5_reml_models0" / "summary"
    stage.mkdir(parents=True)
    gains.to_parquet(stage / "gains.parquet")
    summary.to_parquet(stage / "gain_summary.parquet")
    return run_dir


#: Figure 6e's difference from chance by pairing (kind, past kind) and cell,
#: the same for both animals but for -0.01 (a1) and +0.01 (a2): a cell's t
#: interval is its value +/- t(0.975, 1) * 0.01, so 0.3 lies wholly away from 0.
_SUCCESSIVE_DIFFERENCE = {
    ("SWR", "SWR"): {0: -0.3, 1: -0.3, 2: -0.3, 3: -0.3, 9: -0.3},
    ("No SWR", "No SWR"): {0: 0.3},
}


def _successive() -> dict[str, pd.DataFrame]:
    """Each animal's overlap of successive events for the four pairings in
    the cells of 0.25 s to 3 s and the open one, chance 0.2 (a1) and 0.4
    (a2) with 100 and 300 chance pairs, 10 pairs in each cell; and its
    summary over the animals."""
    rows = []
    for a, (animal, reference, n_reference) in enumerate(
        (("a1", 0.2, 100), ("a2", 0.4, 300))
    ):
        for kind in ("SWR", "No SWR"):
            for past in ("SWR", "No SWR"):
                for cell in range(13):
                    difference = _SUCCESSIVE_DIFFERENCE.get((kind, past), {}).get(
                        cell, 0.0
                    ) + (0.02 * a - 0.01)
                    rows.append(
                        {
                            "animal": animal,
                            "kind": kind,
                            "past_kind": past,
                            "cell": cell,
                            "point": np.nan if cell == 12 else 0.125 + 0.25 * cell,
                            "cell_start_s": 0.25 * cell,
                            "cell_end_s": np.inf if cell == 12 else 0.25 * (cell + 1),
                            "n_pairs": 10,
                            "n_visits": 5,
                            "overlap": reference + difference,
                            "reference": reference,
                            "n_reference_pairs": n_reference,
                            "difference": difference,
                            "fit_by": "animal",
                            **WHOLE,
                        }
                    )
    animals = pd.DataFrame(rows)
    summary = checks.summarize_successive_overlap(animals).assign(**WHOLE)
    return {c.SUCCESSIVE: animals, c.SUCCESSIVE_SUMMARY: summary}


def _observed_count_shares() -> pd.DataFrame:
    """Each animal's shares on the first three visits since a patch switch
    (read with the rate series' count rates, ``test_content_rates.py``)."""
    rows = []
    for animal in ("a1", "a2"):
        for kind in ("SWR", "No SWR"):
            for n in range(3):
                row = {"animal": animal, "kind": kind, "events": 2.0, "visits": 2,
                       "count": "visits_since_patch_entry", "n": float(n)}  # fmt: skip
                for klass in ps.ARM_CLASSES:
                    row[f"share_{klass}"] = 1 / len(ps.ARM_CLASSES)
                    row[f"events_with_{klass}"] = 2.0
                rows.append(row)
    return pd.DataFrame(rows).assign(**WHOLE)


def tables():
    return {
        c.OBSERVED_SHARES: _observed_shares(),
        c.OBSERVED_COUNT_SHARES: _observed_count_shares(),
        # read by the values of the content rates (test_content_rates)
        c.WELL_REPLAY_RATES: pd.DataFrame([WHOLE]),
        c.WELL_REPLAY_SLOPES: pd.DataFrame([WHOLE]),
        c.RECENCY_TABLE: _recency_curves(),
        **_value_tables(),
        **_successive(),
    }


def build(tmp_path, found=None, heldout=None):
    run_dir = write_run(tmp_path, tables() if found is None else found, heldout)
    run = c.read_content_run(run_dir, only_heldout_dir(run_dir))
    return {v.key: v for v in c.content_series_values(run)}


def test_a_run_of_models_with_other_terms_is_pending(tmp_path, monkeypatch):
    """A run made before a model's terms changed: every value is kept and says
    why it is pending, so that it is not read as the new model's."""
    plan = json.loads(json.dumps(PLAN))
    plan["model_terms"]["joint"] = plan["model_terms"]["joint"][:-1]
    monkeypatch.setitem(globals(), "PLAN", plan)
    values = build(tmp_path)
    note = values["content_series_current_arm_swr"].pending
    assert "the run's models have other terms than now: ['joint']" in note


def test_each_odds_ratio_is_exp_of_its_raw_unit_row(tmp_path):
    values = build(tmp_path)
    got = {k: v.value for k, v in values.items()}
    for e in c.ESTIMANDS:
        stored = 0.1 if e.scale == "per_raw_unit" else 7.0
        for word in ("swr", "no_swr", "difference"):
            key = f"content_series_{e.word}_{word}"
            assert got[key] == pytest.approx(np.exp(stored))
            assert got[f"{key}_low"] == pytest.approx(np.exp(stored - 0.1))
            assert got[f"{key}_high"] == pytest.approx(np.exp(stored + 0.2))
            assert got[f"{key}_animals_same_sign"] == 2
            assert values[key].figures == e.tags.figures
    assert values["content_series_previous_event_same_kind_swr"].figures == ("6f",)
    # the levels of the current patch's other places: S5u, the recency
    # question; the current arm's level beside them, the visit's question
    for word in ("near_well", "near_trunk"):
        for kind in ("no_swr", "swr", "difference"):
            near = values[f"content_series_{word}_{kind}"]
            assert near.figures == ("S5u",) and near.questions == ("3.23",)
            assert f"content_series_{word}_{kind}_animals_same_sign" in values
    level = values["content_series_current_arm_swr"]
    assert level.figures == ("S5u",) and level.questions == ("3.22",)
    assert values["content_series_leaving_swr"].figures == ("5b",)
    assert values["content_series_reward_swr"].figures == ("S5v",)


def test_the_observed_shares_are_read_in_the_merged_cell_that_holds_them(tmp_path):
    got = {k: v.value for k, v in build(tmp_path).items()}
    # No SWR: the first cell holds 5 % of its events alone, so 1.5 to 2 s is
    # its own cell (cell 3): a1 0.2, a2 0.2 on the current arm
    assert got["content_series_share_current_arm_early_no_swr"] == pytest.approx(0.2)
    assert got["content_series_share_current_arm_early_no_swr_cell_start"] == 1.5
    assert got["content_series_share_other_patches_early_no_swr"] == pytest.approx(0.8)
    # SWR: 32 of 512 events in the first four cells: merged to 0 to 2 s; a1's
    # mean over its four events (0.05 to 0.2), a2's 0.2
    assert got["content_series_share_current_arm_early_swr_cell_start"] == 0.0
    assert got["content_series_share_current_arm_early_swr_cell_end"] == 2.0
    assert got["content_series_share_current_arm_early_swr"] == pytest.approx(
        (0.125 + 0.2) / 2
    )
    # 5.5 to 6 s is cell 11: a1 0.6, a2 0.2
    assert got["content_series_share_current_arm_later_swr"] == pytest.approx(0.4)
    assert got["content_series_share_current_arm_later_no_swr_animals"] == 2
    # the even share: every event of both kinds, the four far wells over nine
    assert got["content_series_share_other_patches_even"] == pytest.approx(4 / 9)


def test_a_content_series_value_is_pending_for_its_tables_not_as_a_draft(tmp_path):
    values = build(tmp_path)
    assert not hasattr(c, "DRAFT_NOTE")
    assert not any("draft" in (v.pending or "") for v in values.values())
    assert "has no provenance record" in values["content_series_reward_swr"].pending


def test_a_partial_table_or_a_missing_one_refuses(tmp_path):
    found = tables()
    found[c.OBSERVED_SHARES].loc[0, "partial"] = True
    with pytest.raises(ValueError, match="'observed_shares' is partial"):
        build(tmp_path / "a", found)
    found = tables()
    del found[c.VALUE_TABLES[c.PREVIOUS_EVENT]]
    with pytest.raises(FileNotFoundError, match="joint:prev"):
        build(tmp_path / "b", found)


def test_the_tags_are_known():
    for key, tags in TAGS.items():
        if key.startswith("content_series_"):
            assert tag_problems(tags.questions, tags.figures) == []


def test_the_heldout_gains_are_the_animal_fits_of_each_entry(tmp_path):
    values = build(tmp_path)
    got = {k: v.value for k, v in values.items()}
    # each entry's own row, in the order of HELDOUT_ENTRIES
    assert got["content_series_heldout_place_swr"] == pytest.approx(0.001)
    assert got["content_series_heldout_place_no_swr"] == pytest.approx(0.0011)
    assert got["content_series_heldout_place_swr_low"] == pytest.approx(0.0005)
    assert got["content_series_heldout_place_swr_high"] == pytest.approx(0.0017)
    assert got["content_series_heldout_place_no_swr_animals_positive"] == 2
    assert got["content_series_heldout_previous_event_swr"] == pytest.approx(0.009)
    assert got["content_series_heldout_not_visited_recently_swr"] == pytest.approx(
        0.005
    )
    assert got["content_series_heldout_entries_not_stored"] == 0
    # SWR less No SWR: the summary's own row
    assert got["content_series_heldout_place_difference"] == pytest.approx(0.0012)
    assert got["content_series_heldout_place_difference_low"] == pytest.approx(0.0007)
    assert got["content_series_heldout_place_difference_high"] == pytest.approx(0.0019)
    assert got["content_series_heldout_place_difference_animals_positive"] == 3
    assert got["content_series_heldout_differences_not_stored"] == 0
    assert "each animal's difference in held-out gain" in (
        values["content_series_heldout_place_difference"].description
    )
    # Figure 5 draws one entry in each panel; place is in S5p only
    assert values["content_series_heldout_place_difference"].figures == ("S5p",)
    for word, panel in (
        ("until_leaving", "5b"),
        ("since_arrival", "5c"),
        ("not_visited_recently", "5d"),
    ):
        entry = values[f"content_series_heldout_{word}_difference"]
        assert entry.figures == (panel, "S5p"), word
    assert values["content_series_heldout_first_visit_difference"].figures == ("5a",)
    # one word per entry, and no value of a comparison the builder does not read
    assert set(c.HELDOUT_WORDS) == {comp for _, comp in c.READ_ENTRIES}
    words = [k for k in got if k.startswith("content_series_heldout_")]
    assert len(words) == 2 + len(c.READ_ENTRIES) * 3 * 5
    # the two previous-event terms together are drawn in S5p only; 6g draws
    # each term apart
    assert values["content_series_heldout_previous_event_swr"].figures == ("S5p",)
    assert values["content_series_heldout_previous_event_same_kind_swr"].figures == (
        "6g",
    )
    assert values["content_series_heldout_value_swr"].questions == ("3.26",)
    assert "animal fits" in values["content_series_heldout_value_swr"].description
    assert (
        c.PARTIAL_STAGE_NOTE not in values["content_series_heldout_value_swr"].pending
    )


def test_an_entry_stored_with_another_question_is_counted_and_named(tmp_path):
    gains, summary = _gains()
    old = summary["comparison"] == csc.NOT_VISITED_RECENTLY
    summary.loc[old, "question"] = "an older group of three terms"
    values = build(tmp_path, heldout=(gains, summary))
    missing = values["content_series_heldout_entries_not_stored"]
    assert missing.value == 1
    assert "Recent visits and patch switch" in missing.description
    assert "content_series_heldout_not_visited_recently_swr" not in values
    assert "content_series_heldout_place_swr" in values


def test_a_summary_without_the_difference_is_read_with_it_counted(tmp_path):
    """A summary made before the difference existed: the kinds' values are
    read, the differences are counted and named, as an entry not stored."""
    values = build(tmp_path, heldout=_gains(difference=False))
    missing = values["content_series_heldout_differences_not_stored"]
    assert missing.value == len(c.READ_ENTRIES)
    assert "(C1 against C0)" in missing.description
    assert "content_series_heldout_place_swr" in values
    assert not [
        k for k in values if k.startswith("content_series_heldout_place_difference")
    ]


def test_the_recency_curve_is_read_at_its_first_point_and_over_the_drawn_range(
    tmp_path,
):
    values = build(tmp_path)
    got = {k: v.value for k, v in values.items()}
    # the joint model's line at the count 2, its pointwise interval, as odds,
    # read at 1 visit since the arm's last visit
    for word, at in (("swr", 0.4), ("no_swr", -0.2), ("difference", 0.6)):
        key = f"content_series_recency_first_point_{word}"
        assert got[key] == pytest.approx(np.exp(at))
        assert got[f"{key}_low"] == pytest.approx(np.exp(at - 0.1))
        assert got[f"{key}_high"] == pytest.approx(np.exp(at + 0.1))
        assert got[f"{key}_visits"] == 1
        assert f"{key}_trials" not in got
        assert values[key].figures == ("5d",) and values[key].questions == ("3.23",)
    assert got["content_series_recency_first_point_no_swr_animals_same_sign"] == 1
    assert got["content_series_recency_first_point_swr_animals_same_sign"] == 2
    # within the drawn range (to 20 visits since): 1, 2 and 20 visits (the
    # counts 2, 3 and 21); SWR's band excludes 1 at 1 and 20 (not at 31, past
    # the range), No SWR's nowhere
    assert got["content_series_recency_band_points_swr"] == 3
    assert got["content_series_recency_band_excludes_one_swr"] == 2
    assert got["content_series_recency_band_excludes_one_no_swr"] == 0
    assert "content_series_recency_band_excludes_one_difference" not in got


def test_a_stage_without_its_day_units_is_read_pending(tmp_path):
    values = build(tmp_path, heldout=_gains(partial=True))
    assert c.PARTIAL_STAGE_NOTE in values["content_series_heldout_reward_swr"].pending
    assert c.PARTIAL_STAGE_NOTE not in values["content_series_reward_swr"].pending


def test_a_partial_stage_missing_an_animal_s_gain_refuses(tmp_path):
    gains, summary = _gains(partial=True)
    gains = gains.drop(index=gains.index[0])
    with pytest.raises(ValueError, match="not every planned animal"):
        build(tmp_path, heldout=(gains, summary))
    gains, summary = _gains(partial=True)
    summary.loc[0, "n_units_without_value"] = 1
    with pytest.raises(ValueError, match="not over every planned animal"):
        build(tmp_path / "b", heldout=(gains, summary))


def test_a_whole_stage_over_fewer_animals_refuses(tmp_path):
    gains, summary = _gains()
    summary["animals_read"] = "a1"
    with pytest.raises(ValueError, match="'gain_summary' is over the animals a1"):
        build(tmp_path, heldout=(gains, summary))


def test_the_value_slopes_are_read_from_each_model_at_both_scales(tmp_path):
    values = build(tmp_path)
    alone, joint_sd = (
        values["content_series_value_alone_swr"],
        values["content_series_value_joint_per_sd_difference"],
    )
    assert alone.value == pytest.approx(np.exp(0.1))
    assert joint_sd.value == pytest.approx(np.exp(7.0))
    assert "Q-value" in alone.description and "value 1 against value 0" in (
        alone.description
    )
    assert "per SD of its column over the unit's rows" in joint_sd.description
    assert alone.figures == ("S5q",) and alone.questions == ("3.26",)


def test_the_first_visit_steps_are_read_from_their_model_by_place(tmp_path):
    """Figure 5a: the step on the first visit after a patch switch on each
    place, from joint:first-visit, as an odds ratio with its interval and its
    animals, for SWR, No SWR and SWR over No SWR (the lead, 2026-12-13)."""
    values = build(tmp_path)
    places = ("current", "near_well", "near_trunk", "far_trunk", "left_patch")
    for place in places:
        for kind in ("swr", "no_swr", "difference"):
            key = f"content_series_first_visit_{place}_{kind}"
            assert values[key].value == pytest.approx(np.exp(0.1))
            assert values[f"{key}_low"].value == pytest.approx(np.exp(0.0))
            assert values[f"{key}_high"].value == pytest.approx(np.exp(0.3))
            assert values[f"{key}_animals_same_sign"].value == 2
            assert values[f"{key}_animals"].value == 2
            assert values[key].figures == ("5a",)
            assert values[key].questions == ("3.27",)
            assert f"first_visit:{place}" in values[key].description
            assert "joint:first-visit" in values[key].description
    assert c.VALUE_TABLES["joint:first-visit"] == (
        "values__over_animals__animal__joint:first-visit"
    )


def test_the_wells_whose_recency_changes_are_also_read_without_the_curve(tmp_path):
    """The whole step on the patch just left, the current well and the other
    well of its patch, from the model with the steps alone (Q-first-visit):
    its own table, not the joint model's, and no figure."""
    found = tables()
    alone = found[c.VALUE_TABLES["Q-first-visit"]]
    places = ("current", "near_well", "left_patch")
    assert set(alone["estimand_id"]) == {f"first_visit:{p}" for p in places}
    found[c.VALUE_TABLES["Q-first-visit"]] = alone.assign(
        estimate=-0.5, low=-0.75, high=-0.25
    )
    values = build(tmp_path, found)
    for place, kind in itertools.product(places, ("swr", "no_swr", "difference")):
        key = f"content_series_first_visit_{place}_alone_{kind}"
        assert values[key].value == pytest.approx(np.exp(-0.5))
        assert values[f"{key}_low"].value == pytest.approx(np.exp(-0.75))
        assert values[f"{key}_high"].value == pytest.approx(np.exp(-0.25))
        assert values[key].figures == () and values[key].questions == ("3.27",)
        assert "Q-first-visit" in values[key].description
        # the joint model's step keeps its own table's value
        joint = values[f"content_series_first_visit_{place}_{kind}"]
        assert joint.value == pytest.approx(np.exp(0.1))


def test_the_previous_events_two_terms_are_read_with_their_differences(tmp_path):
    """Figure 6g's two terms, the arms the previous event of the same kind and
    of the other kind represented (joint:prev against joint:prev without the
    term), each its own row with SWR less No SWR, tagged with 6g only (S5p
    draws the two together); the two together keep their own values."""
    values = build(tmp_path)
    got = {k: v.value for k, v in values.items()}
    order = [comp for _, comp in c.READ_ENTRIES]
    for which, column in (("same", "prev_self_arm"), ("other", "prev_other_arm")):
        i = order.index(f"joint:prev against joint:prev without {column}")
        for k, word in enumerate(("swr", "no_swr", "difference")):
            key = f"content_series_heldout_previous_event_{which}_kind_{word}"
            assert got[key] == pytest.approx(0.001 * (i + 1) + 0.0001 * k)
            assert got[f"{key}_low"] == pytest.approx(got[key] - 0.0005)
            assert got[f"{key}_high"] == pytest.approx(got[key] + 0.0007)
            assert got[f"{key}_animals_positive"] == 1 + k
            assert values[key].questions == ("3.25", "3.26")
            assert values[key].figures == ("6g",)
        description = values[
            f"content_series_heldout_previous_event_{which}_kind_swr"
        ].description
        assert description.startswith(
            f"held-out gain of the arms the previous event of the {which} kind "
            f"represented (joint:prev against joint:prev without {column}"
        )
    i = order.index("joint:prev against joint")
    assert got["content_series_heldout_previous_event_swr"] == pytest.approx(
        0.001 * (i + 1)
    )
    assert values["content_series_heldout_previous_event_swr"].description.startswith(
        "held-out gain of arms the previous event represented (joint:prev against joint"
    )


def test_the_first_visit_steps_held_out_gain_is_read_with_its_difference(tmp_path):
    """The held-out gain of the first-visit steps (joint:first-visit against
    the joint model without the patch-switch curves), its own row, with SWR
    less No SWR; tagged with the content after a patch switch, Figure 5a's
    held-out cell."""
    values = build(tmp_path)
    got = {k: v.value for k, v in values.items()}
    i = [comp for _, comp in c.READ_ENTRIES].index(csc.FIRST_VISIT_STEP.name)
    for k, word in enumerate(("swr", "no_swr", "difference")):
        key = f"content_series_heldout_first_visit_{word}"
        assert got[key] == pytest.approx(0.001 * (i + 1) + 0.0001 * k)
        assert values[key].questions == ("3.26", "3.27")
        assert values[key].figures == ("5a",)
    assert "joint:first-visit against joint without the patch-switch curves" in (
        values["content_series_heldout_first_visit_swr"].description
    )


def test_figure_6e_s_chance_first_cell_and_cells_beside_chance(tmp_path):
    values = build(tmp_path)
    got = {k: v.value for k, v in values.items()}
    half = 12.706204736174698 * 0.1  # t(0.975, 1) * SD(0.2, 0.4) / sqrt(2)
    for word in ("swr_after_swr", "no_swr_after_swr", "swr_after_no_swr"):
        key = f"content_series_successive_chance_{word}"
        assert got[key] == pytest.approx(0.3)
        assert got[f"{key}_low"] == pytest.approx(0.3 - half)
        assert got[f"{key}_high"] == pytest.approx(0.3 + half)
        assert got[f"{key}_animals"] == 2 and got[f"{key}_pairs"] == 400
        assert values[key].figures == ("6e",) and values[key].questions == ("3.25",)
    # the first cell and the cells beside chance: the two pairings of one kind
    first = "content_series_successive_first_cell_swr_after_swr"
    assert got[first] == pytest.approx(-0.3)
    assert got[f"{first}_high"] == pytest.approx(-0.3 + 12.706204736174698 * 0.01)
    assert got[f"{first}_end"] == pytest.approx(0.25)
    assert got[f"{first}_pairs"] == 20
    # SWR after SWR: four cells below chance up to 2 s (the fifth, 2.25 to 2.5 s,
    # lies past the drawn end); No SWR after No SWR: one cell above
    cells = "content_series_successive_cells_"
    assert got[f"{cells}swr_after_swr"] == 8
    assert (got[f"{cells}swr_after_swr_below"], got[f"{cells}swr_after_swr_above"]) == (
        4,
        0,
    )
    assert (
        got[f"{cells}no_swr_after_no_swr_below"],
        got[f"{cells}no_swr_after_no_swr_above"],
    ) == (0, 1)
    assert f"{first.replace('swr_after_swr', 'swr_after_no_swr')}" not in got
