"""The content covariate diagram of the supplement to Figure 5: each strip
draws the column it names, the outcome's cells are the events' shares in the
posterior axis's arm order, close events are spread in order and tied to
their times, and rows that cannot be drawn are refused."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from matplotlib.collections import PathCollection
from matplotlib.colors import to_rgba
from matplotlib.lines import Line2D

from continuum_swr_replay.analysis.replay_models import (
    content_cohort as cc,
)
from continuum_swr_replay.visualization import (
    content_covariate_diagram as ccd,
)
from continuum_swr_replay.visualization import (
    rate_covariate_diagram as diagram,
)
from tests.support._content_rows import (
    EVENT_ARMS,
    content_rows,
    posterior,
)
from tests.support._covariate_rows import session_behavior, stretch

WIDTH, HEIGHT = 6.5, 6.5


@pytest.fixture(scope="module")
def made_up():
    the_stretch = stretch()
    behavior = session_behavior()
    return (
        the_stretch,
        content_rows(the_stretch),
        behavior,
        posterior(behavior, the_stretch),
    )


def draw(made_up, rows=None):
    the_stretch, made_rows, behavior, the_posterior = made_up
    fig = plt.figure(figsize=(WIDTH, HEIGHT))
    axes = diagram.figure_axes(fig, 0.2, 1.3, 4.3, 0.03, tracks=ccd.TRACKS)
    ccd.draw_content_stretch(
        axes, the_stretch, made_rows if rows is None else rows, behavior, the_posterior
    )
    return fig, axes


def patches(ax, prefix: str) -> dict[str, tuple]:
    """Each patch whose gid starts with ``prefix``: its face color."""
    return {
        p.get_gid(): to_rgba(p.get_facecolor())
        for p in ax.patches
        if p.get_gid() and p.get_gid().startswith(prefix)
    }


def strip_faces(axes) -> dict[str, dict]:
    return {strip: patches(axes[strip], f"{strip}|") for strip in ccd.STRIPS}


def test_each_strip_draws_its_column_and_no_other(made_up):
    """Change one value of one strip's column on one arm of one visit: that
    strip's cell changes and no other strip's does."""
    the_stretch, rows, _, _ = made_up
    fig, axes = draw(made_up)
    before = strip_faces(axes)
    plt.close(fig)
    visit = int(rows[cc.VISIT].iloc[0])
    other = (rows[cc.VISIT] == visit) & (rows[cc.ROLE] == "other_leaf")
    arm = int(rows.loc[other, cc.ARM].iloc[0])
    at = (rows[cc.VISIT] == visit) & (rows[cc.ARM] == arm)
    changes = {
        "reward": (cc.ARM_REWARD_LAGS[0], 0.5 if rows.loc[at, cc.ARM_REWARD_LAGS[0]].iloc[0] != 0.5 else -0.5),
        "since_visit": (cc.SINCE_VISIT, np.log(150.0)),
        "value": (cc.VALUE_ARM, 0.97),
        "uncertainty": (cc.UNCERT_ARM, 0.001),
        "left_patch": (cc.LEFT_PATCH, 1.0 - rows.loc[at, cc.LEFT_PATCH].iloc[0]),
        "familiarity": (cc.ARM_VISIT_LAGS[-1], 1.0 - rows.loc[at, cc.ARM_VISIT_LAGS[-1]].iloc[0]),
    }  # fmt: skip
    for strip, (column, value) in changes.items():
        changed = rows.copy()
        changed.loc[at, column] = value
        fig, axes = draw(made_up, changed)
        after = strip_faces(axes)
        plt.close(fig)
        gid = f"{strip}|{visit}|{arm}"
        assert after[strip][gid] != before[strip][gid], strip
        for name in ccd.STRIPS:
            unchanged = {
                g: c for g, c in after[name].items() if not (name == strip and g == gid)
            }
            expected = {
                g: c
                for g, c in before[name].items()
                if not (name == strip and g == gid)
            }
            if name == "uncertainty" and strip == "uncertainty":
                continue  # the scale's top may move with the largest value
            assert unchanged == expected, (strip, name)


def test_the_role_strip_draws_each_role_in_its_tint(made_up):
    the_stretch, rows, _, _ = made_up
    fig, axes = draw(made_up)
    faces = patches(axes["role"], "role|")
    plt.close(fig)
    for row in rows.drop_duplicates([cc.VISIT, cc.ARM]).itertuples():
        gid = f"role|{int(getattr(row, cc.VISIT))}|{getattr(row, cc.ARM)}"
        assert faces[gid] == to_rgba(ccd.ROLE_COLORS[getattr(row, cc.ROLE)])


def test_the_current_and_previous_arms_are_not_used_in_the_other_arm_strips(made_up):
    _, rows, _, _ = made_up
    fig, axes = draw(made_up)
    first = rows.drop_duplicates([cc.VISIT, cc.ARM])
    for strip in ccd.OTHER_ARMS_ONLY:
        hatched = {
            p.get_gid() for p in axes[strip].patches if p.get_gid() and p.get_hatch()
        }
        expected = {
            f"{strip}|{int(getattr(r, cc.VISIT))}|{getattr(r, cc.ARM)}"
            for r in first.itertuples()
            if getattr(r, cc.ROLE) in ("current", "previous")
        }
        assert hatched == expected, strip
    plt.close(fig)


def test_trunk_arms_have_no_cell_in_the_well_strips(made_up):
    fig, axes = draw(made_up)
    for strip in ccd.STRIPS:
        arms = {int(g.split("|")[2]) for g in patches(axes[strip], f"{strip}|")}
        assert bool(arms & {6, 7, 8}) == (strip == "role"), strip
    plt.close(fig)


def test_the_outcome_cells_are_the_shares_at_the_posterior_axis_arm_places(made_up):
    the_stretch, rows, behavior, _ = made_up
    fig, axes = draw(made_up)
    arms = behavior.arms.set_index("arm")
    cmap = plt.get_cmap(ccd.SHARE_CMAP)
    cells = {
        p.get_gid(): p
        for p in axes["outcome"].patches
        if p.get_gid() and p.get_gid().count("|") == 2 and "kind" not in p.get_gid()
    }
    assert len(cells) == len(rows)
    for row in rows.itertuples():
        cell = cells[f"outcome|{getattr(row, cc.UNIT)}|{getattr(row, cc.ARM)}"]
        assert to_rgba(cell.get_facecolor()) == to_rgba(cmap(getattr(row, cc.RESPONSE)))
        arm = arms.loc[getattr(row, cc.ARM)]
        assert cell.get_y() == pytest.approx(arm["start_cm"])
        assert cell.get_height() == pytest.approx(arm["end_cm"] - arm["start_cm"])
    # the posterior's axis is the same: its streak for the first event lies on
    # the arm whose cell is darkest
    assert axes["outcome"].get_ylim()[0] == axes["posterior"].get_ylim()[0] == 0.0
    event = rows.groupby(cc.UNIT).first().sort_values(cc.ARRIVAL).index[0]
    darkest = rows.loc[rows[cc.UNIT] == event].sort_values(cc.RESPONSE).iloc[-1]
    assert darkest[cc.ARM] in EVENT_ARMS
    plt.close(fig)


def test_close_events_are_spread_in_order_and_tied_to_their_times():
    times = np.array([0.0, 0.2, 0.3, 5.0, 10.0, 10.1])
    places = ccd.spread_columns(times, 1.0)
    assert np.all(np.diff(places) >= 1.0 - 1e-12)
    assert places[3] == pytest.approx(5.0)  # alone: at its time
    assert places[:3].mean() == pytest.approx(times[:3].mean())
    assert places[4:].mean() == pytest.approx(times[4:].mean())
    assert np.array_equal(ccd.spread_columns(np.array([1.0, 4.0]), 1.0), [1.0, 4.0])
    with pytest.raises(ValueError, match="in order"):
        ccd.spread_columns(np.array([1.0, 0.0]), 1.0)


def test_each_column_stands_at_its_start_with_a_kind_mark_and_no_line(made_up):
    """A column stands at its event's start where it fits and is spread in
    time order where it would overlap; above it the kind's mark; no line
    joins the start ticks to the columns."""
    the_stretch, rows, _, _ = made_up
    fig, axes = draw(made_up)
    events = ccd.event_times(rows, the_stretch.visits)
    zero = float(the_stretch.visits["start_s"].iloc[0])
    kinds = {
        p.get_gid(): p for p in axes["outcome"].patches
        if (p.get_gid() or "").startswith("outcome|kind|")
    }  # fmt: skip
    centers = []
    for event in events.itertuples():
        mark = kinds[f"outcome|kind|{getattr(event, cc.UNIT)}"]
        assert to_rgba(mark.get_facecolor()) == to_rgba(
            ccd.COLORS[getattr(event, cc.KIND)]
        )
        centers.append(mark.get_x() + mark.get_width() / 2)
    starts = events["start_s"].to_numpy() - zero
    assert np.allclose(centers, ccd.spread_columns(starts, ccd.COLUMN_PITCH_S))
    assert np.all(np.diff(centers) >= ccd.COLUMN_PITCH_S - 1e-9)
    alone = np.r_[np.inf, np.diff(starts)] >= ccd.COLUMN_PITCH_S
    alone &= np.r_[np.diff(starts), np.inf] >= ccd.COLUMN_PITCH_S
    assert np.allclose(np.asarray(centers)[alone], starts[alone])
    for name in ("events", "outcome"):
        assert not [
            line
            for line in axes[name].lines
            if not line.get_gid().startswith("events|")
        ], name
    plt.close(fig)


def test_the_position_is_points_on_the_posterior(made_up):
    fig, axes = draw(made_up)
    ax = axes["posterior"]
    animal = [c for c in ax.collections if c.get_gid() == "position|animal"]
    assert len(animal) == 1 and isinstance(animal[0], PathCollection)
    assert not [line for line in ax.lines if isinstance(line, Line2D)]
    (image,) = [i for i in ax.images if i.get_gid() == "posterior"]
    assert image.get_cmap().name.startswith("bone_r")
    assert image.get_zorder() < animal[0].get_zorder()
    plt.close(fig)


def test_visits_without_events_leave_their_blocks_empty(made_up):
    the_stretch, rows, _, _ = made_up
    fig, axes = draw(made_up)
    with_events = set(rows[cc.VISIT].astype(int))
    without = set(the_stretch.visits["well_visit_id"].astype(int)) - with_events
    assert without
    for strip in ccd.STRIPS:
        drawn = {int(g.split("|")[1]) for g in patches(axes[strip], f"{strip}|")}
        assert drawn == with_events, strip
    plt.close(fig)


def test_an_event_without_a_row_for_an_arm_is_refused(made_up):
    _, rows, _, _ = made_up
    event = rows[cc.UNIT].iloc[0]
    short = rows.drop(rows.index[(rows[cc.UNIT] == event) & (rows[cc.ARM] == 7)])
    with pytest.raises(ValueError, match=r"missing arm\(s\) \[7\]"):
        draw(made_up, short)
    plt.close("all")


def test_a_non_finite_share_is_refused(made_up):
    _, rows, _, _ = made_up
    bad = rows.copy()
    bad.loc[bad.index[3], cc.RESPONSE] = np.nan
    with pytest.raises(ValueError, match="not finite"):
        draw(made_up, bad)
    plt.close("all")


def test_events_of_one_visit_that_disagree_on_an_arm_covariate_are_refused(made_up):
    _, rows, _, _ = made_up
    bad = rows.copy()
    bad.loc[bad.index[0], cc.VALUE_ARM] += 0.1
    with pytest.raises(ValueError, match="differ in"):
        ccd.visit_arm_values(bad)


# --- The content stretch -------------------------------------------------------


def hand_visits(**changes) -> pd.DataFrame:
    """Eight visits of 5 s, 7 s apart (five span 33 s, six 40 s), wells
    2, 3, 2, 3, 4, 5, 4, 5 (a patch change after the fourth), rewarded every
    other one."""
    visits = pd.DataFrame(
        {
            "animal": "aa",
            "session_date": "20200101",
            "epoch": "02_r1",
            "well_visit_id": np.arange(8),
            "visit_index": np.arange(8, dtype=float),
            "well": [2, 3, 2, 3, 4, 5, 4, 5],
            "patch": [2, 2, 2, 2, 3, 3, 3, 3],
            "rewarded": [1.0, 0.0] * 4,
            "start_s": np.arange(8) * 7.0,
        }
    )
    visits["end_s"] = visits["start_s"] + 5.0
    visits["duration_s"] = 5.0
    return visits.assign(**changes)


def hand_events(visits=(0, 1, 2, 3, 4, 5, 6, 7), spread_visits=(4, 5)) -> pd.DataFrame:
    """An SWR event at 1 s and a No SWR event at 3 s after each poke-in of
    ``visits``; the SWR events of ``spread_visits`` have spread content."""
    rows = [
        {
            "animal": "aa", "session_date": "20200101", "epoch": "02_r1",
            cc.UNIT: 10 * v + k, cc.KIND: kind, "well_visit_id": v,
            cc.ARRIVAL: t, "max_share": 0.5 if kind == "SWR" and v in spread_visits
            else 1.0,
        }
        for v in visits
        for k, (kind, t) in enumerate((("SWR", 1.0), ("No SWR", 3.0)))
    ]  # fmt: skip
    events = pd.DataFrame(rows)
    events["spread"] = events["max_share"] < ccd.SPREAD_BELOW
    return events


def hand_history(visits=(0, 1, 2, 3, 4, 5, 6, 7), **changes) -> pd.DataFrame:
    """Each visit's history strips: every leaf arm visited before, the
    familiarity values 2 to 6 and the recency 2 to 20 trials, a patch just
    left; ``changes`` set columns."""
    history = pd.DataFrame(
        {
            "animal": "aa", "session_date": "20200101", "epoch": "02_r1",
            "well_visit_id": list(visits), "all_leaf_visited": True,
            "familiarity": [(2, 4, 6)] * len(visits), "recency_min": 2.0,
            "recency_max": 20.0, "has_left_patch": True, "events_agree": True,
        }
    )  # fmt: skip
    for column, value in changes.items():
        history[column] = value
    return history


def choose(visits=None, events=None, history=None, **settings):
    return ccd.choose_content_stretch(
        hand_visits() if visits is None else visits,
        hand_events() if events is None else events,
        hand_history() if history is None else history,
        ccd.StretchSettings(**settings),
    )


def test_the_stretch_with_the_most_spread_events_is_taken_earliest_first():
    window, candidates = choose()
    assert list(window["well_visit_id"]) == [0, 1, 2, 3, 4, 5]
    assert len(candidates) > 1
    assert candidates["n_spread"].is_monotonic_decreasing
    assert candidates.iloc[0]["first_visit"] == 0


def test_a_visit_without_an_event_disqualifies_a_candidate():
    keep = [0, 1, 3, 4, 5, 6, 7]
    window, candidates = choose(
        events=hand_events(visits=keep), history=hand_history(visits=keep)
    )
    assert 2 not in set(window["well_visit_id"])
    assert list(window["well_visit_id"]) == [3, 4, 5, 6, 7]
    assert len(candidates) == 1


def test_the_history_criteria_disqualify_empty_histories():
    history = hand_history()
    history.loc[history["well_visit_id"] < 3, "all_leaf_visited"] = False
    window, _ = choose(history=history)
    assert window["well_visit_id"].iloc[0] >= 3
    with pytest.raises(ValueError, match="no stretch"):
        choose(history=hand_history(familiarity=[(3, 3)] * 8))
    with pytest.raises(ValueError, match="no stretch"):
        choose(history=hand_history(recency_max=8.0))
    with pytest.raises(ValueError, match="no stretch"):
        choose(history=hand_history(has_left_patch=False))
    disagree = hand_history()
    disagree.loc[disagree["well_visit_id"] == 2, "events_agree"] = False
    window, _ = choose(history=disagree)
    assert 2 not in set(window["well_visit_id"])


def test_the_settings_set_the_thresholds():
    events = hand_events(spread_visits=())
    with pytest.raises(ValueError, match="no stretch"):
        choose(events=events)
    window, _ = choose(events=events, min_spread=0)
    assert list(window["well_visit_id"]) == [0, 1, 2, 3, 4]
    assert [r for r, _ in ccd.RELAXATIONS][0] == "at least 2 SWR events"


def test_the_visit_history_reads_the_strips_columns(made_up):
    _, rows, _, _ = made_up
    history = ccd.visit_history(rows)
    assert set(history["well_visit_id"]) == set(rows[cc.VISIT].astype(int))
    for visit in history.itertuples():
        familiarity = ccd.strip_cells(
            rows[rows[cc.VISIT] == visit.well_visit_id], "familiarity"
        )
        used = familiarity[familiarity["used"]]
        assert visit.familiarity == tuple(sorted(used["value"].astype(int)))


def test_the_recency_strip_holds_the_visits_since_the_last_visit(made_up):
    """The recency strip's cells are the model's count less 1, the visits
    since the arm's last visit (``content.design.visits_since_last_visit``;
    the lead, 2026-12-13): an arm whose stored count is 2 reads 1."""
    _, rows, _, _ = made_up
    cells = ccd.strip_cells(rows, "since_visit")
    stored = ccd.visit_arm_values(rows).set_index([cc.VISIT, cc.ARM])[cc.SINCE_VISIT]
    assert len(cells) > 0
    for visit, arm, value in cells[[cc.VISIT, cc.ARM, "value"]].itertuples(index=False):
        assert value == pytest.approx(np.exp(stored.loc[(visit, arm)]) - 1)


def test_the_event_summary_marks_spread_content(made_up):
    _, rows, _, _ = made_up
    events = ccd.event_summary(rows)
    assert len(events) == rows[cc.UNIT].nunique()
    expected = rows.groupby(cc.UNIT)[cc.RESPONSE].max() < ccd.SPREAD_BELOW
    assert events.set_index(cc.UNIT)["spread"].equals(expected.loc[events[cc.UNIT]])
