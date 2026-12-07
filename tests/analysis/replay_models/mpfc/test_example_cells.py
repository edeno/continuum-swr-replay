"""The rule that picks Figure 7's example cells, on tables small enough to
check by hand."""

from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np
import pandas as pd
import pytest

from continuum_swr_replay.analysis.replay_models.mpfc import event_rasters as er
from continuum_swr_replay.analysis.replay_models.mpfc import example_cells as ex


def _table(rows: list[tuple]) -> pd.DataFrame:
    """(animal, cell, peak SWR, call SWR, peak No SWR, call No SWR, call of the
    difference), each cell eligible with 5,000 spikes and 200 events of each
    kind."""
    return pd.DataFrame(
        [
            {
                "animal": animal,
                "session_date": "d1",
                "cell_id": cell,
                "n_spikes": 5000,
                "n_events_swr": 200,
                "n_events_noswr": 200,
                "peak_swr": p1,
                "call_swr": c1,
                "peak_noswr": p2,
                "call_noswr": c2,
                "call_difference": cd,
                "fit_kept": True,
            }
            for animal, cell, p1, c1, p2, c2, cd in rows
        ]
    )


def test_each_cell_gets_the_first_pattern_it_matches():
    table = _table(
        [
            ("a", 0, 0.5, "above", 0.4, "above", "none"),  # up for both, similar
            ("a", 1, -0.5, "below", -0.4, "below", "none"),  # down for both
            ("a", 2, 1.0, "above", 0.1, "none", "above"),  # larger for SWR
            ("a", 3, 0.1, "none", -0.9, "below", "below"),  # larger for No SWR
            ("a", 4, 0.01, "none", -0.02, "none", "none"),  # neither
            ("a", 5, 0.3, "above", -0.3, "below", "above"),  # opposite: none
        ]
    )
    patterns = ex.cell_patterns(table)
    assert patterns["patterns"].tolist() == [
        ["increase for both", "similar for both"],
        ["decrease for both", "similar for both"],
        ["larger for SWR events"],
        ["larger for No SWR events"],
        ["neither"],
        [],
    ]


def test_similar_needs_sizes_within_the_ratio():
    table = _table([("a", 0, 0.6, "above", 0.3, "above", "none")])
    assert ex.cell_patterns(table)["patterns"].iloc[0] == ["increase for both"]


def test_a_cell_short_of_spikes_events_or_a_kept_fit_is_not_eligible():
    table = _table([("a", k, 0.5, "above", 0.4, "above", "none") for k in range(4)])
    table.loc[1, "n_spikes"] = ex.MIN_SPIKES - 1
    table.loc[2, "n_events_noswr"] = ex.MIN_EVENTS - 1
    table.loc[3, "fit_kept"] = False
    out = ex.cell_patterns(table)
    assert out["eligible"].tolist() == [True, False, False, False]
    assert out.loc[1, "why_not_eligible"] == f"fewer than {ex.MIN_SPIKES} spikes"
    assert out.loc[2, "why_not_eligible"] == (
        f"fewer than {ex.MIN_EVENTS} No SWR events"
    )
    assert out.loc[3, "why_not_eligible"] == "fit not kept"
    assert out.loc[1:, "patterns"].map(len).tolist() == [0, 0, 0]


def test_candidates_go_round_the_animals_by_score_and_take_each_cell_once():
    # increase for both: scores (the smaller peak) a: 0.9, 0.8, 0.7; b: 0.5
    table = _table(
        [
            ("a", 0, 0.9, "above", 1.0, "above", "none"),
            ("a", 1, 0.8, "above", 0.9, "above", "none"),
            ("a", 2, 0.7, "above", 0.7, "above", "none"),
            ("b", 0, 0.5, "above", 0.6, "above", "none"),
        ]
    )
    chosen = ex.candidates(table, per_pattern=3)
    up = chosen[chosen["pattern"] == "increase for both"]
    # the best of each animal first (a 0.9, then b 0.5), then a's second
    assert list(zip(up["animal"], up["cell_id"], strict=True)) == [
        ("a", 0),
        ("b", 0),
        ("a", 1),
    ]
    assert up["rank"].tolist() == [1, 2, 3]
    assert up["score"].tolist() == pytest.approx([0.9, 0.5, 0.8])
    # "similar for both" comes later in the order: it takes only the cell left
    similar = chosen[chosen["pattern"] == "similar for both"]
    assert list(zip(similar["animal"], similar["cell_id"], strict=True)) == [("a", 2)]
    assert not chosen.duplicated(["animal", "session_date", "cell_id"]).any()
    assert (chosen["why"].str.len() > 0).all()


def test_the_candidates_of_two_patterns_are_taken_round_the_animals():
    table = _table(
        [
            ("a", 0, 0.9, "above", 1.0, "above", "none"),
            ("b", 0, 0.5, "above", 0.6, "above", "none"),
            ("a", 1, -0.9, "below", -1.0, "below", "none"),
            ("b", 1, -0.3, "below", -0.4, "below", "none"),
        ]
    )
    chosen = ex.candidates(table, per_pattern=2)
    assert (
        chosen["pattern"].tolist()
        == ["increase for both"] * 2 + ["decrease for both"] * 2
    )
    assert chosen["rank"].tolist() == [1, 2, 1, 2]
    assert list(zip(chosen["animal"], chosen["cell_id"], strict=True)) == [
        ("a", 0),
        ("b", 0),
        ("a", 1),
        ("b", 1),
    ]


def test_the_image_order_is_by_the_sign_then_the_time_of_the_swr_peak():
    peaks = pd.DataFrame(
        {
            "animal": "a",
            "session_date": "d1",
            "cell_id": [0, 1, 2, 3, 4],
            "peak_lag_s": [0.1, -0.05, 0.02, -0.2, np.nan],
            "peak_value": [0.5, 0.3, -0.4, -0.1, np.nan],
        }
    )
    order = ex.image_order(peaks)
    # positive peaks by time (1 at -0.05, 0 at 0.1), then negative (3, 2);
    # the cell without a peak is left out
    assert order["cell_id"].tolist() == [1, 0, 3, 2]


def _ripple_table(rows: list[tuple]) -> pd.DataFrame:
    """(animal, cell, peak SWR, call, peak No SWR, call, peak ripple-only,
    call, ripple-only events), 5,000 spikes, a kept fit."""
    return pd.DataFrame(
        [
            {
                "animal": animal,
                "session_date": "d1",
                "cell_id": cell,
                "n_spikes": 5000,
                "n_events_lfp_only": n_lfp,
                "peak_swr": p1,
                "call_swr": c1,
                "peak_noswr": p2,
                "call_noswr": c2,
                "peak_lfp_only": p3,
                "call_lfp_only": c3,
                "fit_kept": True,
            }
            for animal, cell, p1, c1, p2, c2, p3, c3, n_lfp in rows
        ]
    )


def test_the_ripple_patterns_and_their_scores():
    table = _ripple_table(
        [
            # non-local only: min(0.8, 0.6) - 0.1 = 0.5
            ("a", 0, 0.8, "above", 0.6, "above", 0.1, "none", 200),
            # opposite signs: not non-local only
            ("a", 1, 0.8, "above", -0.6, "below", 0.1, "none", 200),
            # ripple-only too: score its |peak| 0.7
            ("a", 2, 0.5, "above", 0.1, "none", -0.7, "below", 200),
            # too few ripple-only events
            ("a", 3, 0.8, "above", 0.6, "above", 0.1, "none", ex.MIN_RIPPLE_EVENTS - 1),
        ]
    )
    chosen = ex.ripple_candidates(table, per_pattern=5)
    got = {(r.pattern, r.cell_id): r.score for r in chosen.itertuples(index=False)}
    assert got == pytest.approx(
        {("non-local only", 0): 0.5, ("ripple-only too", 2): 0.7}
    )
    found = ex.ripple_patterns(table)
    assert found.loc[3, "why_not_eligible"] == (
        f"fewer than {ex.MIN_RIPPLE_EVENTS} SWRs without a non-local event"
    )
    counts = ex.ripple_pattern_counts(table)
    assert counts.set_index(["animal", "pattern"])["n_cells"].to_dict() == {
        ("a", "non-local only"): 1,
        ("a", "ripple-only too"): 1,
    }


def test_the_strength_is_the_largest_clear_change_over_the_bands_half_width():
    curves = pd.DataFrame(
        {
            "animal": "a",
            "session_date": "d1",
            "cell_id": 0,
            "term": "k(E_swr)",
            "lag_s": [-0.01, 0.0, 0.01],
            # band excludes zero at 0.0 (0.2..0.6, half-width 0.2) and 0.01
            # (0.1..0.9, half-width 0.4); not at -0.01
            "estimate": [0.8, 0.4, 0.5],
            "low": [-0.2, 0.2, 0.1],
            "high": [1.8, 0.6, 0.9],
        }
    )
    out = ex.response_strength(curves).iloc[0]
    # 0.4 / 0.2 = 2.0 at 0.0 against 0.5 / 0.4 = 1.25 at 0.01
    assert out["strength"] == pytest.approx(2.0)
    assert out["strength_lag_s"] == pytest.approx(0.0)
    assert out["strength_sign"] == 1.0
    flat = curves.assign(low=-1.0, high=1.0)
    assert ex.response_strength(flat).iloc[0]["strength"] == 0.0


def _strong_table(rows: list[tuple]) -> pd.DataFrame:
    """(animal, cell, SWR strength, sign, No SWR strength, sign), each eligible."""
    return pd.DataFrame(
        [
            {
                "animal": animal,
                "session_date": "d1",
                "cell_id": cell,
                "rate_hz": 5.0,
                "n_events_swr": 300,
                "n_events_noswr": 300,
                "strength_swr": s1,
                "sign_swr": g1,
                "strength_noswr": s2,
                "sign_noswr": g2,
                "fit_kept": True,
            }
            for animal, cell, s1, g1, s2, g2 in rows
        ]
    )


def test_strong_groups_rank_by_the_weaker_kind_and_need_both():
    table = _strong_table(
        [
            ("a", 0, 5.0, 1, 3.0, 1),  # increase, strength 3
            ("a", 1, 9.0, 1, 0.0, 0),  # no No SWR response: none
            ("b", 0, 4.0, -1, 6.0, -1),  # decrease, strength 4
            ("b", 1, 4.0, 1, 6.0, -1),  # opposite signs: none
        ]
    )
    slow = table.iloc[0].to_dict() | {"cell_id": 9, "rate_hz": ex.MIN_RATE_HZ - 0.1}
    table = pd.concat([table, pd.DataFrame([slow])], ignore_index=True)
    groups = ex.strong_groups(table)
    got = {(r.group, r.animal, r.cell_id): r.strength for r in groups.itertuples()}
    assert got == {
        ("increase for both", "a", 0): 3.0,
        ("decrease for both", "b", 0): 4.0,
    }
    found = ex.strong_eligibility(table)
    assert found.loc[4, "why_not_eligible"] == f"below {ex.MIN_RATE_HZ:g} Hz"


def test_the_six_columns_take_at_most_two_a_animal_covering_animals_first():
    rows = []
    # increase: a has the three strongest, b and c weaker
    rows += [("a", k, 10.0 - k, 1, 10.0 - k, 1) for k in range(3)]
    rows += [("b", 10, 5.0, 1, 5.0, 1), ("c", 20, 4.0, 1, 4.0, 1)]
    # decrease: a strongest again, then b
    rows += [("a", 30, 9.0, -1, 9.0, -1), ("b", 31, 8.0, -1, 8.0, -1)]
    rows += [("b", 32, 7.0, -1, 7.0, -1), ("c", 33, 1.0, -1, 1.0, -1)]
    columns = ex.strong_columns(ex.strong_groups(_strong_table(rows)))
    assert (
        columns["group"].tolist()
        == ["increase for both"] * 3 + ["decrease for both"] * 3
    )
    picked = list(zip(columns["animal"], columns["cell_id"], strict=True))
    # increase: a's best, b, c (new animals before a second from a);
    # decrease: the least used animal first among the strongest: a (1 so far)
    assert picked[:3] == [("a", 0), ("b", 10), ("c", 20)]
    assert columns["animal"].value_counts().max() <= 2
    assert picked[3:] == [("a", 30), ("b", 31), ("c", 33)]


def test_the_cut_is_widened_when_a_group_cannot_fill_its_columns():
    """The ten strongest increase units all of one animal and one eligible
    unit of another: the group still gives three columns (two of the first
    animal, then the other's, ranked 11th); the gallery keeps the ten."""
    rows = [("w", k, 10.0 - 0.1 * k, 1, 10.0 - 0.1 * k, 1) for k in range(10)]
    rows += [("c", 99, 3.0, 1, 3.0, 1)]
    rows += [(f"d{k}", 200 + k, 4.0, -1, 4.0, -1) for k in range(3)]
    gallery, columns = ex.strong_examples(_strong_table(rows), per_group=10)
    assert (gallery["group"] == "increase for both").sum() == 10
    assert "c" not in set(gallery["animal"])
    increase = columns[columns["group"] == "increase for both"]
    assert list(zip(increase["animal"], increase["cell_id"], strict=True)) == [
        ("w", 0),
        ("c", 99),
        ("w", 1),
    ]
    assert increase["rank"].tolist() == [1, 11, 2]
    assert (columns["group"] == "decrease for both").sum() == 3


def test_the_columns_are_the_strongest_when_the_cut_fills_them():
    """The ten strongest increase units come from two animals and fill the
    three columns; a weaker unit of a third animal, beyond the cut, does not
    replace one of them."""
    rows = [("w", k, 10.0 - 0.1 * k, 1, 10.0 - 0.1 * k, 1) for k in range(5)]
    rows += [("j", 50 + k, 9.0 - 0.1 * k, 1, 9.0 - 0.1 * k, 1) for k in range(5)]
    rows += [("c", 99, 3.0, 1, 3.0, 1)]
    rows += [(f"d{k}", 200 + k, 4.0, -1, 4.0, -1) for k in range(3)]
    _, columns = ex.strong_examples(_strong_table(rows), per_group=10)
    increase = columns[columns["group"] == "increase for both"]
    assert list(zip(increase["animal"], increase["cell_id"], strict=True)) == [
        ("w", 0),
        ("j", 50),
        ("w", 1),
    ]


def test_a_ripple_example_below_the_rate_is_not_eligible():
    table = _ripple_table([("a", 0, 0.8, "above", 0.6, "above", 0.1, "none", 200)])
    table["rate_hz"] = ex.MIN_RATE_HZ - 0.5
    found = ex.ripple_patterns(table)
    assert found.loc[0, "why_not_eligible"] == f"below {ex.MIN_RATE_HZ:g} Hz"


# --- Figure 7's tables of units and its selection --------------------------------------


def test_a_cells_events_are_summed_over_the_epochs_it_is_not_silent_in():
    by_epoch = {
        kind: pd.Series({("a", "d", "e1"): n1, ("a", "d", "e2"): n2})
        for kind, (n1, n2) in {
            "SWR": (3, 4),
            "No SWR": (5, 6),
            er.RIPPLE_ONLY: (1, 2),
        }.items()
    }
    cells = pd.DataFrame(
        {"cell_id": [0, 1], "silent_epochs": ["{}", json.dumps({"a/d/e2": 3})]}
    )
    counts = ex.cell_event_counts(by_epoch, cells)
    assert counts.to_dict("records") == [
        {"cell_id": 0, "n_events_swr": 7, "n_events_noswr": 11, "n_events_lfp_only": 3},
        {"cell_id": 1, "n_events_swr": 3, "n_events_noswr": 5, "n_events_lfp_only": 1},
    ]


def _unit(cell: int, **values) -> dict:
    return {"animal": "a", "session_date": "d", "cell_id": cell, **values}


def test_the_example_table_has_each_units_peaks_calls_and_kept_fit():
    swr, noswr = er.KERNELS["SWR"], er.KERNELS["No SWR"]
    summaries = {
        "cells": pd.DataFrame(
            [
                _unit(0, n_spikes=100, why_no_value=""),
                _unit(1, n_spikes=50, why_no_value="not converged"),
            ]
        ),
        "peak_times": pd.DataFrame(
            [
                _unit(0, term=swr, peak_value=0.5),
                _unit(0, term=noswr, peak_value=-0.2),
                _unit(1, term=swr, peak_value=np.nan),
            ]
        ),
    }
    calls = pd.DataFrame(
        [
            _unit(0, term=swr, call="above"),
            _unit(0, term=noswr, call="none"),
            _unit(0, term=er.DIFFERENCE, call="above"),
        ]
    )
    counts = pd.DataFrame(
        [
            _unit(c, n_events_swr=10, n_events_noswr=20, n_events_lfp_only=5)
            for c in (0, 1)
        ]
    )
    table = ex.example_table(summaries, calls, counts).set_index("cell_id")
    assert table.loc[0, "peak_swr"] == 0.5
    assert table.loc[0, "peak_noswr"] == -0.2
    assert table.loc[0, ["call_swr", "call_noswr", "call_difference"]].tolist() == [
        "above",
        "none",
        "above",
    ]
    assert table["fit_kept"].tolist() == [True, False]
    assert "why_no_value" not in table
    # a unit without a call or a peak: NaN, as the rule reads it
    assert np.isnan(table.loc[1, "peak_noswr"]) and pd.isna(table.loc[1, "call_swr"])
    # the table is what the gallery's rule takes
    ex.cell_patterns(table.reset_index())


def test_the_ripple_table_calls_a_unit_without_a_call_empty():
    kernels = er.RIPPLE_KERNELS
    summaries = {
        "joint_cells": pd.DataFrame(
            [_unit(c, n_spikes=100, why_no_value="") for c in (0, 1)]
        ),
        "joint_peak_times": pd.DataFrame(
            [
                _unit(0, term=t, peak_value=0.1 * k)
                for k, t in enumerate(kernels.values())
            ]
        ),
    }
    # unit 0 has a call of each kernel, unit 1 none (no reading)
    calls = pd.DataFrame(
        [
            _unit(0, term=t, call=c)
            for t, c in zip(kernels.values(), ("none", "above", "below"), strict=True)
        ]
    )
    counts = pd.DataFrame(
        [
            _unit(c, n_events_swr=10, n_events_noswr=20, n_events_lfp_only=5)
            for c in (0, 1)
        ]
    )
    table = ex.ripple_table(summaries, calls, counts).set_index("cell_id")
    assert table.loc[0, ["peak_noswr", "peak_swr", "peak_lfp_only"]].tolist() == [
        0.0,
        0.1,
        0.2,
    ]
    assert table.loc[0, ["call_noswr", "call_swr", "call_lfp_only"]].tolist() == [
        "none",
        "above",
        "below",
    ]
    assert table.loc[1, ["call_noswr", "call_swr", "call_lfp_only"]].tolist() == [
        "",
        "",
        "",
    ]
    assert np.isnan(table.loc[1, "peak_swr"])
    assert table["fit_kept"].all()


def test_the_strong_table_has_each_kinds_strength_and_sign_and_the_rate():
    def curve(cell, term, estimate):
        return [
            _unit(cell, term=term, lag_s=lag, estimate=e, low=e - 0.1, high=e + 0.1)
            for lag, e in zip((-0.01, 0.0), estimate, strict=True)
        ]

    swr, noswr = er.KERNELS["SWR"], er.KERNELS["No SWR"]
    curves = pd.DataFrame(curve(0, swr, (0.05, 0.3)) + curve(0, noswr, (-0.05, -0.2)))
    summaries = {
        "cells": pd.DataFrame([_unit(0, why_no_value="")]),
        "kernel_curves": curves,
    }
    counts = pd.DataFrame([_unit(0, n_events_swr=300, n_events_noswr=400)])
    rates = pd.DataFrame([_unit(0, rate_hz=3.0)])
    row = ex.strong_table(summaries, counts, rates).iloc[0]
    # the clearest lag: |0.3| over the half-width 0.1; |-0.2| over 0.1
    assert row["strength_swr"] == pytest.approx(3.0)
    assert row["strength_noswr"] == pytest.approx(2.0)
    assert (row["sign_swr"], row["sign_noswr"]) == (1.0, -1.0)
    assert row["rate_hz"] == 3.0 and row["fit_kept"]


def test_the_gallerys_pages_are_in_the_order_of_every_pattern():
    column = pd.Series(
        ["non-local only", "neither", "strongest: decrease for both"], name="pattern"
    )
    assert ex.pattern_order(column).tolist() == [
        ex.ALL_PATTERNS.index("non-local only"),
        ex.ALL_PATTERNS.index("neither"),
        1,
    ]
    ranks = pd.Series([3, 1], name="rank")
    assert ex.pattern_order(ranks).tolist() == [3, 1]


def _selection(**tables) -> ex.ExampleSelection:
    empty = pd.DataFrame(columns=[*ex.KEY, "pattern", "rank", "group"])
    return ex.ExampleSelection(
        **{
            name: tables.get(name, empty)
            for name in (
                "table",
                "chosen",
                "ripples",
                "ripple_chosen",
                "strong",
                "groups",
                "columns",
                "ripple_figure",
                "rates",
            )
        }
    )


def test_each_unit_drawn_is_read_once_per_model_and_put_in_its_places():
    def rows(*cells, pattern, rank=None):
        return pd.DataFrame(
            [
                _unit(c, pattern=pattern, rank=k + 1 if rank is None else rank)
                for k, c in enumerate(cells)
            ]
        )

    strongest = "strongest: increase for both"
    selection = _selection(
        groups=rows(0, 1, pattern=strongest),
        columns=rows(1, pattern=strongest),
        chosen=rows(2, 0, pattern="neither"),
        ripple_chosen=rows(0, pattern="non-local only"),
        ripple_figure=rows(0, pattern="non-local only"),
    )
    wanted = selection.wanted()
    # unit 0 as a strongest, a pattern's and a ripple-only example: read once
    # for Q-kinds and once for joint
    assert sorted(zip(wanted["_ripple"], wanted["cell_id"], strict=True)) == [
        (False, 0),
        (False, 1),
        (False, 2),
        (True, 0),
    ]
    examples = {
        (r, "a", "d", c): _Example(cell_id=c, ripple=r, pattern="")
        for r, c in [(False, 0), (False, 1), (False, 2), (True, 0)]
    }
    gallery = selection.gallery(examples)
    assert [(e.cell_id, e.ripple, e.pattern) for e in gallery] == [
        (0, False, strongest),
        (1, False, strongest),
        (2, False, "neither"),
        (0, False, "neither"),
        (0, True, "non-local only"),
    ]
    figure = selection.figure(examples)
    assert [(e.cell_id, e.ripple) for e in figure] == [(1, False), (0, True)]
    assert len(selection.candidates) == 5 and len(selection.figure_units) == 2


@dataclass
class _Example:
    """An example as the selection handles it: a dataclass with a pattern."""

    cell_id: int
    ripple: bool
    pattern: str
