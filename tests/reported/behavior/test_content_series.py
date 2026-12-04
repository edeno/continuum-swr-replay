"""The behavior summary's content series values, read from a tiny made-up
content series run: each odds ratio from its table, row and scale; each
observed share in its cell, merged as Figure 4d merges it; a missing table or
a partial run refuses; every value is pending as a draft."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from continuum_swr_replay.analysis.replay_models.content import plain_shares as ps
from continuum_swr_replay.reported.behavior import content_series as c
from continuum_swr_replay.reported.behavior.common import TAGS
from continuum_swr_replay.reported.questions import tag_problems

ANIMALS = "a1,a2"
WHOLE = {"partial": False, "animals_planned": ANIMALS, "animals_read": ANIMALS}
PLAN = {"sessions": {"a1": [["a1", "20200101", "02_r1"]]}}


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
        out[name] = pd.DataFrame(rows)
    return out


def _observed_shares() -> pd.DataFrame:
    """Two animals' shares in cells of 0.5 s to 8 s after arrival. SWR events
    are few in the first four cells (merged into 0 to 2 s), No SWR events
    are many everywhere. Each event has a current arm (1 arm) and the
    other patches' arms (4 arms, 3 for a2)."""
    rows = []
    for animal, other_arms in (("a1", 4.0), ("a2", 3.0)):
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
                    share = {"current": current, "leaf_other_patches": 1 - current}
                    arms = {"current": 1.0, "leaf_other_patches": other_arms}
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


def write_run(root, found):
    run_dir = root / "run"
    (run_dir / "summaries").mkdir(parents=True)
    for name, table in found.items():
        table.to_parquet(run_dir / "summaries" / f"{name}.parquet")
    (run_dir / "run.json").write_text(json.dumps(PLAN))
    return run_dir


def tables():
    return {c.OBSERVED_SHARES: _observed_shares(), **_value_tables()}


def build(tmp_path, found=None):
    run = c.read_content_run(write_run(tmp_path, tables() if found is None else found))
    return {v.key: v for v in c.content_series_values(run)}


def test_each_odds_ratio_is_exp_of_its_raw_unit_row(tmp_path):
    values = build(tmp_path)
    got = {k: v.value for k, v in values.items()}
    for e in c.ESTIMANDS:
        for word in ("swr", "no_swr", "difference"):
            key = f"content_series_{e.word}_{word}"
            assert got[key] == pytest.approx(np.exp(0.1))
            assert got[f"{key}_low"] == pytest.approx(np.exp(0.0))
            assert got[f"{key}_high"] == pytest.approx(np.exp(0.3))
            assert got[f"{key}_animals_same_sign"] == 2
            assert values[key].figures == e.tags.figures
    assert values["content_series_previous_event_same_kind_swr"].figures == ("5d",)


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
    # the even share: every event of both kinds, (4 + 3) / 2 arms over nine
    assert got["content_series_share_other_patches_even"] == pytest.approx(3.5 / 9)


def test_every_content_series_value_carries_the_draft_note(tmp_path):
    values = build(tmp_path)
    assert all(c.DRAFT_NOTE in v.pending for v in values.values())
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


def test_the_drawn_ranges_are_the_figure_s_and_the_tags_are_known():
    from continuum_swr_replay.visualization.content_series_panels import (
        SHARE_RANGES,
    )

    assert c.DRAWN_RANGES == SHARE_RANGES[c.OBSERVED_SHARES]
    for key, tags in TAGS.items():
        if key.startswith("content_series_"):
            assert tag_problems(tags.questions, tags.figures) == []
