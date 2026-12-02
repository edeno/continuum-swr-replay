"""The content covariate diagram of the supplement to Figure 5: each strip
draws the column it names, the outcome's cells are the events' shares in the
posterior axis's arm order, close events are spread in order and tied to
their times, and rows that cannot be drawn are refused."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402
from matplotlib.collections import PathCollection  # noqa: E402
from matplotlib.colors import to_rgba  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

from continuum_swr_replay.analysis.replay_models.content import (  # noqa: E402
    content_series as cs,
)
from continuum_swr_replay.visualization import (  # noqa: E402
    content_covariate_diagram as ccd,
)
from tests.support._content_rows import (  # noqa: E402
    EVENT_ARMS,
    content_rows,
    posterior,
)
from tests.support._covariate_rows import session_behavior, stretch  # noqa: E402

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
    axes = ccd.figure_axes(fig, 0.2, 1.3, 4.3)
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
    visit = int(rows[cs.VISIT].iloc[0])
    other = (rows[cs.VISIT] == visit) & (rows[cs.ROLE] == "other_leaf")
    arm = int(rows.loc[other, cs.ARM].iloc[0])
    at = (rows[cs.VISIT] == visit) & (rows[cs.ARM] == arm)
    changes = {
        "reward": (cs.ARM_REWARD_LAGS[0], 0.5 if rows.loc[at, cs.ARM_REWARD_LAGS[0]].iloc[0] != 0.5 else -0.5),
        "since_visit": (cs.SINCE_VISIT, np.log(150.0)),
        "value": (cs.VALUE_ARM, 0.97),
        "uncertainty": (cs.UNCERT_ARM, 0.001),
        "left_patch": (cs.LEFT_PATCH, 1.0 - rows.loc[at, cs.LEFT_PATCH].iloc[0]),
        "familiarity": (cs.ARM_VISIT_LAGS[-1], 1.0 - rows.loc[at, cs.ARM_VISIT_LAGS[-1]].iloc[0]),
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
    for row in rows.drop_duplicates([cs.VISIT, cs.ARM]).itertuples():
        gid = f"role|{int(getattr(row, cs.VISIT))}|{getattr(row, cs.ARM)}"
        assert faces[gid] == to_rgba(ccd.ROLE_COLORS[getattr(row, cs.ROLE)])


def test_the_current_and_previous_arms_are_not_used_in_the_other_arm_strips(made_up):
    _, rows, _, _ = made_up
    fig, axes = draw(made_up)
    first = rows.drop_duplicates([cs.VISIT, cs.ARM])
    for strip in ccd.OTHER_ARMS_ONLY:
        hatched = {
            p.get_gid() for p in axes[strip].patches if p.get_gid() and p.get_hatch()
        }
        expected = {
            f"{strip}|{int(getattr(r, cs.VISIT))}|{getattr(r, cs.ARM)}"
            for r in first.itertuples()
            if getattr(r, cs.ROLE) in ("current", "previous")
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
        cell = cells[f"outcome|{getattr(row, cs.UNIT)}|{getattr(row, cs.ARM)}"]
        assert to_rgba(cell.get_facecolor()) == to_rgba(cmap(getattr(row, cs.RESPONSE)))
        arm = arms.loc[getattr(row, cs.ARM)]
        assert cell.get_y() == pytest.approx(arm["start_cm"])
        assert cell.get_height() == pytest.approx(arm["end_cm"] - arm["start_cm"])
    # the posterior's axis is the same: its streak for the first event lies on
    # the arm whose cell is darkest
    assert axes["outcome"].get_ylim()[0] == axes["posterior"].get_ylim()[0] == 0.0
    event = rows.groupby(cs.UNIT).first().sort_values(cs.ARRIVAL).index[0]
    darkest = rows.loc[rows[cs.UNIT] == event].sort_values(cs.RESPONSE).iloc[-1]
    assert darkest[cs.ARM] in EVENT_ARMS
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


def test_each_column_has_a_hairline_from_its_start_and_a_kind_mark(made_up):
    the_stretch, rows, _, _ = made_up
    fig, axes = draw(made_up)
    events = ccd.event_times(rows, the_stretch.visits)
    zero = float(the_stretch.visits["start_s"].iloc[0])
    ties = {line.get_gid(): line for line in axes["outcome"].lines}
    kinds = patches(axes["outcome"], "outcome|kind|")
    centers = []
    for event in events.itertuples():
        event_id = getattr(event, cs.UNIT)
        x = ties[f"outcome|tie|{event_id}"].get_xdata()
        assert x[0] == pytest.approx(event.start_s - zero)
        centers.append(x[1])
        assert kinds[f"outcome|kind|{event_id}"] == to_rgba(
            ccd.COLORS[getattr(event, cs.KIND)]
        )
    assert np.all(np.diff(centers) >= ccd.COLUMN_PITCH_S - 1e-9)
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
    with_events = set(rows[cs.VISIT].astype(int))
    without = set(the_stretch.visits["well_visit_id"].astype(int)) - with_events
    assert without
    for strip in ccd.STRIPS:
        drawn = {int(g.split("|")[1]) for g in patches(axes[strip], f"{strip}|")}
        assert drawn == with_events, strip
    plt.close(fig)


def test_an_event_without_a_row_for_an_arm_is_refused(made_up):
    _, rows, _, _ = made_up
    event = rows[cs.UNIT].iloc[0]
    short = rows.drop(rows.index[(rows[cs.UNIT] == event) & (rows[cs.ARM] == 7)])
    with pytest.raises(ValueError, match=r"missing arm\(s\) \[7\]"):
        draw(made_up, short)
    plt.close("all")


def test_a_non_finite_share_is_refused(made_up):
    _, rows, _, _ = made_up
    bad = rows.copy()
    bad.loc[bad.index[3], cs.RESPONSE] = np.nan
    with pytest.raises(ValueError, match="not finite"):
        draw(made_up, bad)
    plt.close("all")


def test_events_of_one_visit_that_disagree_on_an_arm_covariate_are_refused(made_up):
    _, rows, _, _ = made_up
    bad = rows.copy()
    bad.loc[bad.index[0], cs.VALUE_ARM] += 0.1
    with pytest.raises(ValueError, match="differ in"):
        ccd.visit_arm_values(bad)
