"""The covariate diagram of the supplement to Figure 4: the stretch it chooses,
that each covariate track draws the cohort column it names, and the animal's
behavior drawn from the tables it is given."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

from dataclasses import replace  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402

from continuum_swr_replay.analysis.replay_models.rate import (
    visit_rate as vr,  # noqa: E402
)
from continuum_swr_replay.visualization import (
    rate_covariate_diagram as diagram,  # noqa: E402
)
from tests.support._covariate_rows import (  # noqa: E402
    EDGE_ORDER,
    SPACING_CM,
    session_behavior,
    session_rows,
    track_graph,
)


def hand_visits(n: int = 8, **changes) -> pd.DataFrame:
    """A session of ``n`` visits that qualifies as a stretch of ``n`` with
    the patch move at visit 4 and no rule change; ``changes`` set columns."""
    visits = pd.DataFrame(
        {
            "animal": "aa",
            "session_date": "20200101",
            "epoch": "02_r1",
            vr.UNIT: np.arange(n),
            "visit_index": np.arange(n, dtype=float),
            "well": [2, 3, 2, 3, 4, 5, 4, 5][:n],
            "patch": [2, 2, 2, 2, 3, 3, 3, 3][:n],
            "duration_s": [8.0, 2.0] * (n // 2),
            "rewarded": [1.0, 0.0] * (n // 2),
            "pump_s": [1.0, np.nan] * (n // 2),
            "n_swr": [1.0, 0.0] * (n // 2),
            "n_no_swr": [1.0, 0.0] * (n // 2),
            "value": 0.5,
            "uncertainty": 0.05,
            "since_patch_switch": [10, 11, 12, 13, 0, 1, 2, 3][:n],
            "since_rule_change": np.arange(20, 20 + n, dtype=float),
            "start_s": np.arange(n) * 20.0,
        }
    )
    for column, value in changes.items():
        visits[column] = value
    return visits


def session(visits: pd.DataFrame, **key) -> pd.DataFrame:
    return visits.assign(**key)


def test_a_qualifying_stretch_is_chosen():
    chosen = diagram.choose_stretch(hand_visits(), n_visits=8)
    assert list(chosen[vr.UNIT]) == list(range(8))
    assert not diagram.one_rule_change(chosen)


def test_the_first_in_animal_day_epoch_order_is_taken():
    visits = pd.concat(
        [
            session(hand_visits(), animal="bb"),
            session(hand_visits(), session_date="20200102"),
            session(hand_visits(), epoch="04_r2"),
        ]
    )
    chosen = diagram.choose_stretch(visits, n_visits=8)
    assert tuple(chosen.iloc[0][list(diagram.SESSION_KEY)]) == (
        "aa",
        "20200101",
        "04_r2",
    )


def test_a_stretch_with_one_rule_change_is_preferred_to_an_earlier_one():
    changed = hand_visits(since_rule_change=[50.0, 51, 52, 0, 1, 2, 3, 4])
    visits = pd.concat([hand_visits(), session(changed, animal="bb")])
    chosen = diagram.choose_stretch(visits, n_visits=8)
    assert chosen["animal"].iloc[0] == "bb"
    assert diagram.one_rule_change(chosen)


@pytest.mark.parametrize(
    "changes",
    [
        {"duration_s": [8.0, 2.0, 8.0, 2.0, 20.0, 2.0, 8.0, 2.0]},  # a long visit
        {"rewarded": 1.0, "pump_s": 1.0},  # no unrewarded visit
        {"n_no_swr": 0.0},  # no No SWR event
        {"patch": 2},  # no patch move
        {"patch": [2, 2, 3, 3, 2, 2, 2, 2]},  # two moves
        {"patch": [2, 3, 3, 3, 3, 3, 3, 3]},  # the move at the stretch's edge
        {"visit_index": [0.0, 1, 2, 3, 5, 6, 7, 8]},  # not consecutive
        {"value": [0.5, np.nan, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5]},  # a missing value
        {"pump_s": np.nan},  # a rewarded visit without its pump onset
    ],
)
def test_a_session_with_no_qualifying_stretch_is_refused(changes):
    with pytest.raises(ValueError, match="no stretch of 8 consecutive visits"):
        diagram.choose_stretch(hand_visits(**changes), n_visits=8)


def test_the_visit_table_reads_the_rows():
    swr, no_swr = session_rows()
    visits = diagram.visit_table(swr, no_swr)
    assert len(visits) == 14
    first = visits.iloc[0]
    assert first["start_s"] == pytest.approx(1000.0)
    assert first["duration_s"] == pytest.approx(8.0)
    assert first["pump_s"] == pytest.approx(1001.0)
    assert (first["n_swr"], first["n_no_swr"]) == (2, 2)
    assert visits["patch"].tolist()[6:8] == [2, 3]


def test_rows_of_other_bins_are_refused():
    swr, no_swr = session_rows()
    with pytest.raises(ValueError, match="not the same bins"):
        diagram.visit_table(swr, no_swr.iloc[1:])


def _draw(stretch: diagram.Stretch, behavior: diagram.Behavior) -> plt.Figure:
    fig = plt.figure(figsize=(6.5, 4.0))
    axes = diagram.figure_axes(fig, 0.3, 1.3, 4.7)
    diagram.draw_stretch(axes, stretch, behavior)
    return fig


def _axes(fig: plt.Figure, track: str):
    (ax,) = [ax for ax in fig.axes if ax.get_label() == f"a|{track}"]
    return ax


def _track_data(fig: plt.Figure, track: str) -> dict[str, list]:
    """What a track draws, by gid: its lines' points, its patches' corners
    and colors, its texts and its collections' paths."""
    ax = _axes(fig, track)
    data: dict[str, list] = {}

    def add(artist, value) -> None:
        data.setdefault(artist.get_gid() or "", []).append(np.asarray(value))

    for line in ax.lines:
        add(line, np.column_stack([line.get_xdata(), line.get_ydata()]))
    for patch in ax.patches:
        add(patch, [*patch.get_bbox().bounds, *patch.get_facecolor()])
    for text in ax.texts:
        add(text, [hash(text.get_text()), *text.get_position()])
    for collection in ax.collections:
        add(collection, np.concatenate([p.vertices for p in collection.get_paths()]))
    return data


def _same(first: dict, second: dict) -> bool:
    return first.keys() == second.keys() and all(
        len(first[k]) == len(second[k])
        and all(
            np.array_equal(a, b, equal_nan=True)
            for a, b in zip(first[k], second[k], strict=True)
        )
        for k in first
    )


def _stretch(swr: pd.DataFrame, no_swr: pd.DataFrame) -> diagram.Stretch:
    return diagram.stretch_of(
        swr, no_swr, diagram.choose_stretch(diagram.visit_table(swr, no_swr))
    )


ALL_TRACKS = [name for name, _, _ in diagram.TRACKS]
COVARIATE_TRACKS = [
    "visits",
    "reward",
    "arrival",
    "leaving",
    "value",
    "uncertainty",
    "visit_number",
    "patch_switch",
    "rule_change",
]


@pytest.mark.parametrize("track", COVARIATE_TRACKS)
def test_each_covariate_track_draws_the_column_it_names(track):
    """A change of a track's column over one visit (after the rule change,
    where every count applies) changes that track's drawing and no other
    track's."""
    swr, no_swr = session_rows()
    visits = diagram.choose_stretch(diagram.visit_table(swr, no_swr))
    behavior = session_behavior(swr)
    column = diagram.TRACK_COLUMNS[track]
    before = _draw(diagram.stretch_of(swr, no_swr, visits), behavior)
    changed = swr.copy()
    in_visit = changed[vr.UNIT] == 6
    changed.loc[in_visit, column] = changed.loc[in_visit, column] + 1
    after = _draw(diagram.stretch_of(changed, no_swr, visits), behavior)
    for name in ALL_TRACKS:
        same = _same(_track_data(before, name), _track_data(after, name))
        assert same == (name != track), name
    plt.close("all")


def test_the_event_ticks_are_the_bins_with_a_start_of_each_kind():
    stretch = _stretch(*session_rows())
    fig = _draw(stretch, session_behavior())
    data = _track_data(fig, "events")
    assert len(data["events|SWR"][0]) == int(stretch.rows[vr.RESPONSE].sum())
    assert len(data["events|No SWR"][0]) == int(stretch.rows["no_swr_count"].sum())
    names = [t.get_text() for t in _axes(fig, "events").get_yticklabels()]
    assert names == ["No SWR start", "SWR start"]
    plt.close(fig)


def test_a_reward_moves_one_row_back_at_each_new_visit():
    """The made-up session alternates rewarded and unrewarded visits: a
    rewarded visit fills row 1 of the next visit and row 2 of the one after,
    an unrewarded one leaves them open, and the first visits have no cell for
    the visits before the session."""
    swr, no_swr = session_rows()
    stretch = _stretch(swr, no_swr)
    cells = diagram.lag_cells(stretch).set_index([vr.UNIT, "lag"])["rewarded"]
    assert cells.loc[(1, 1)] and cells.loc[(2, 2)]  # visit 0 rewarded
    assert not cells.loc[(2, 1)] and not cells.loc[(3, 2)]  # visit 1 not
    assert 0 not in cells.index.get_level_values(vr.UNIT)
    assert sorted(cells.loc[1].index) == [1]
    drawn = _track_data(_draw(stretch, session_behavior()), "earlier")
    assert "earlier|1|1|rewarded" in drawn and "earlier|2|1|not" in drawn
    assert len([gid for gid in drawn if gid.startswith("earlier|")]) == len(cells)
    plt.close("all")


def test_the_pokes_and_pump_onsets_are_drawn_from_the_dio_table():
    stretch = _stretch(*session_rows())
    zero = stretch.visits["start_s"].iloc[0]
    behavior = session_behavior()
    behavior = diagram.Behavior(
        position=behavior.position,
        pokes=pd.DataFrame(
            {
                "start_time": zero + np.array([0.0, 2.0]),
                "end_time": zero + 1.5 + 2.0 * np.arange(2),
                "well": 2,
            }
        ),
        pumps=pd.DataFrame({"start_time": [zero + 1.0], "well": [2]}),
        track_graph=behavior.track_graph,
        edge_order=behavior.edge_order,
        edge_spacing=behavior.edge_spacing,
        head_position=behavior.head_position,
        decode=behavior.decode,
    )
    fig = _draw(stretch, behavior)
    ax = _axes(fig, "ports")
    (bars,) = [c for c in ax.collections if c.get_gid() == "ports|poke"]
    starts = sorted(p.vertices[:, 0].min() for p in bars.get_paths())
    widths = sorted(np.ptp(p.vertices[:, 0]) for p in bars.get_paths())
    np.testing.assert_allclose(starts, [0.0, 2.0])
    np.testing.assert_allclose(widths, [1.5, 1.5])
    (pumps,) = _track_data(fig, "ports")["ports|pump"]
    np.testing.assert_allclose(pumps[:, 0], [1.0])
    assert [t.get_text() for t in ax.get_yticklabels()] == [
        "Nose in port",
        "Reward pump",
    ]
    plt.close(fig)


def _animal_points(fig: plt.Figure):
    (points,) = [c for c in _axes(fig, "position").collections
                 if c.get_gid() == "position|animal"]  # fmt: skip
    return points


def test_the_position_is_the_animals_with_the_track_strip_as_its_key():
    """The animal's position as magenta points, one per
    :data:`POSITION_STEP_S` of time, keyed by the linearized track at its
    left: one segment per arm in the position row's edge order and spacing,
    on the position row's y limits. No hand-made well numbers or leaders."""
    stretch = _stretch(*session_rows())
    behavior = session_behavior()
    fig = _draw(stretch, behavior)
    zero = stretch.visits["start_s"].iloc[0]
    lo, hi = diagram.time_window(stretch)
    shown = behavior.position.loc[lo:hi]
    kept = diagram.thin_by_time(shown.index.to_numpy(), diagram.POSITION_STEP_S)
    points = _animal_points(fig)
    np.testing.assert_allclose(points.get_offsets()[:, 0], shown.index[kept] - zero)
    np.testing.assert_allclose(
        points.get_offsets()[:, 1], shown["linear_position"].to_numpy()[kept]
    )
    assert 0 < kept.sum() < len(shown)
    assert matplotlib.colors.same_color(points.get_facecolor()[0], diagram.ANIMAL_COLOR)
    assert points.get_rasterized()
    ax = _axes(fig, "position")
    assert len(ax.lines) == 0
    assert ax.get_ylabel() == ""
    (strip,) = [c for c in ax.child_axes if c.get_label() == "a|position|strip"]
    assert strip.get_ylim() == pytest.approx(ax.get_ylim())
    arms = diagram.arm_ranges(track_graph(), EDGE_ORDER, SPACING_CM)
    segments = sorted(
        tuple(line.get_ydata()) for line in strip.lines if len(line.get_ydata()) == 2
    )
    np.testing.assert_allclose(segments, arms[["start_cm", "end_cm"]].to_numpy())
    assert ax.get_ylim() == pytest.approx((0.0, arms["end_cm"].max()))
    assert strip.get_ylabel() == "Position on\nthe track"
    assert list(strip.get_yticks()) == []
    strip_left = strip.get_position().x0
    assert strip.get_position().x1 <= ax.get_position().x0 + 1e-9
    assert ax.get_position().x0 - strip_left < 0.03
    (speed,) = _track_data(fig, "speed")["speed"]
    assert speed.size
    plt.close(fig)


def test_thinning_keeps_the_first_sample_of_each_step():
    time = np.array([0.0, 0.004, 0.011, 0.019, 0.02, 0.05, 0.051])
    kept = diagram.thin_by_time(time, 0.02)
    np.testing.assert_array_equal(time[kept], [0.0, 0.02, 0.05])


def test_a_jump_between_arms_is_not_joined():
    """The animal crosses a junction: its linear position jumps from one
    arm's range to another's. Only points are drawn; no artist spans the
    gap between the two arms."""
    stretch = _stretch(*session_rows())
    behavior = session_behavior()
    arms = diagram.arm_ranges(track_graph(), EDGE_ORDER, SPACING_CM)
    low = arms["end_cm"].iloc[0] - 1.0
    high = arms["start_cm"].iloc[-1] + 1.0
    position = behavior.position.copy()
    half = len(position) // 2
    position.iloc[:half, position.columns.get_loc("linear_position")] = low
    position.iloc[half:, position.columns.get_loc("linear_position")] = high
    fig = _draw(stretch, replace(behavior, position=position))
    ax = _axes(fig, "position")
    assert len(ax.lines) == 0
    y = _animal_points(fig).get_offsets()[:, 1]
    assert not ((y > low + 1e-9) & (y < high - 1e-9)).any()
    for collection in ax.collections:
        for path in collection.get_paths():
            if collection.get_gid() == "position|animal":
                continue
            span = np.ptp(path.vertices[:, 1])
            assert span < high - low
    plt.close(fig)


def test_the_patch_bands_cover_each_arm_in_its_patch_tint():
    """Each arm's range on the linear axis as a light band in its patch's
    tint, behind the points, and each patch named at the right."""
    fig = _draw(_stretch(*session_rows()), session_behavior())
    ax = _axes(fig, "position")
    arms = diagram.arm_ranges(track_graph(), EDGE_ORDER, SPACING_CM)
    bands = {p.get_gid(): p for p in ax.patches if p.get_gid()}
    for arm in arms.itertuples():
        band = bands[f"position|arm|{arm.arm}"]
        y = band.get_path().transformed(band.get_patch_transform()).vertices[:, 1]
        assert (y.min(), y.max()) == pytest.approx((arm.start_cm, arm.end_cm))
        assert matplotlib.colors.same_color(
            band.get_facecolor()[:3], diagram.PATCH_COLORS[arm.patch]
        )
        assert band.get_zorder() < _animal_points(fig).get_zorder()
    names = {t.get_gid(): t.get_text() for t in ax.texts}
    for patch in (1, 2, 3):
        assert names[f"position|patch|{patch}"] == f"patch {patch}"
    plt.close(fig)


def test_the_track_map_numbers_each_well_beside_its_node():
    """The 2D track over the session's head positions, each well's number
    placed just outside its node, pointing away from its junction."""
    graph = track_graph()
    fig = _draw(_stretch(*session_rows()), session_behavior())
    (track_map,) = [c for c in _axes(fig, "position").child_axes
                    if c.get_label() == "a|position|map"]  # fmt: skip
    numbers = {t.get_gid(): t for t in track_map.texts}
    assert sorted(numbers) == [f"map|well|{w}" for w in range(6)]
    for well in range(6):
        text = numbers[f"map|well|{well}"]
        assert text.get_text() == str(well)
        np.testing.assert_allclose(text.xy, graph.nodes[well]["pos"])
        (junction,) = graph.neighbors(well)
        away = np.subtract(graph.nodes[well]["pos"], graph.nodes[junction]["pos"])
        offset = np.asarray(text.xyann)
        assert np.dot(offset, away) > 0
        assert 3.0 <= np.hypot(*offset) <= 8.0  # points
    plt.close(fig)


def test_the_visit_boxes_are_one_neutral_color():
    """The arm colors are the track keys' alone: every visit box, at any
    well, is the one neutral color, and carries its well's number."""
    swr, no_swr = session_rows()
    fig = _draw(_stretch(swr, no_swr), session_behavior())
    ax = _axes(fig, "visits")
    boxes = [p for p in ax.patches if (p.get_gid() or "").startswith("visits|")]
    assert len(boxes) == 12
    expected = matplotlib.colors.to_rgba(diagram.VISIT_BOX)
    assert {tuple(b.get_facecolor()) for b in boxes} == {expected}
    wells = [t.get_text() for t in ax.texts if t.get_gid() == "visits|well"]
    assert set(wells) == {"2", "3", "4", "5"}
    plt.close(fig)


def test_a_count_is_not_written_before_it_applies():
    """Before the session's first rule change (visits 0 to 4) no count is
    written, and the words say so once; after it each visit has its count."""
    stretch = _stretch(*session_rows())
    data = _track_data(_draw(stretch, session_behavior()), "rule_change")
    assert len(data["rule_change|not yet"]) == 1
    assert sorted(
        int(g.split("|")[1]) for g in data if g.split("|")[-1].isdigit()
    ) == list(range(5, 12))
    plt.close("all")


def test_no_text_says_held_at():
    fig = _draw(_stretch(*session_rows()), session_behavior())
    fig.draw_without_rendering()
    texts = [t.get_text() for t in fig.findobj(matplotlib.text.Text)]
    assert texts and not [t for t in texts if "held" in t.lower()]
    plt.close(fig)


def test_the_arms_lie_in_edge_order_with_their_spacing():
    arms = diagram.arm_ranges(track_graph(), EDGE_ORDER, SPACING_CM)
    np.testing.assert_allclose(arms["start_cm"], 65.0 * np.arange(9))
    np.testing.assert_allclose(arms["end_cm"], 65.0 * np.arange(9) + 50.0)
    assert arms["arm"].tolist() == [6, 0, 1, 7, 2, 3, 8, 4, 5]
    assert arms["patch"].tolist() == [1, 1, 1, 2, 2, 2, 3, 3, 3]
    assert arms["well"].tolist() == [-1, 0, 1, -1, 2, 3, -1, 4, 5]
    np.testing.assert_allclose(arms.set_index("well").loc[0, "well_cm"], 115.0)
    assert np.isnan(arms["well_cm"].iloc[0])


def test_the_stretch_record_names_the_session_and_visits():
    record = _stretch(*session_rows()).record()
    assert (record["animal"], record["session_date"], record["epoch"]) == (
        "aa",
        "20200101",
        "02_r1",
    )
    assert record["visit_indices"] == list(range(30, 42))


DECODE_TRACKS = [
    ("nonlocal", "Non-Local_Continuous_prob"),
    ("nonlocal", "Non-Local_Fragmented_prob"),
    ("ripple", "SWR_zscore"),
    ("ripple", "SWR_event"),
]


@pytest.mark.parametrize(("track", "column"), DECODE_TRACKS)
def test_each_decode_track_draws_the_column_it_names(track, column):
    """A change of one decode column over one visit changes that track's
    drawing and no other track's."""
    stretch = _stretch(*session_rows())
    behavior = session_behavior()
    assert diagram.DECODE_COLUMNS[track] == (
        ("Non-Local_Continuous_prob", "Non-Local_Fragmented_prob")
        if track == "nonlocal"
        else ("SWR_zscore", "SWR_event")
    )
    before = _draw(stretch, behavior)
    visit = stretch.visits.iloc[6]
    decode = behavior.decode.copy()
    inside = (decode.index >= visit["start_s"]) & (decode.index < visit["end_s"])
    decode.loc[inside, column] += 0.01
    after = _draw(stretch, replace(behavior, decode=decode))
    for name in ALL_TRACKS:
        same = _same(_track_data(before, name), _track_data(after, name))
        assert same == (name != track), name
    plt.close("all")


def test_the_decode_tracks_draw_the_summed_probability_and_the_ripple_power():
    """The non-local track fills Continuous plus Fragmented with the event
    rule's 0.8 line, the ripple track draws the z-score with the SWR
    detector's threshold, both rasterized."""
    stretch = _stretch(*session_rows())
    behavior = session_behavior()
    fig = _draw(stretch, behavior)
    zero = stretch.visits["start_s"].iloc[0]
    lo, hi = diagram.time_window(stretch)
    shown = behavior.decode.loc[lo:hi]
    t, p = diagram.max_in_windows(
        shown.index.to_numpy(),
        (
            shown["Non-Local_Continuous_prob"] + shown["Non-Local_Fragmented_prob"]
        ).to_numpy(),
        diagram.WINDOW_S,
    )
    (fill,) = [c for c in _axes(fig, "nonlocal").collections
               if c.get_gid() == "nonlocal"]  # fmt: skip
    assert fill.get_rasterized()
    top = fill.get_paths()[0].vertices
    assert top[:, 1].max() == pytest.approx(p.max())
    assert top[:, 0].min() == pytest.approx(t[0] - zero)
    (rule,) = _track_data(fig, "nonlocal")["nonlocal|threshold"]
    np.testing.assert_allclose(rule[:, 1], 0.8)
    data = _track_data(fig, "ripple")
    (trace,) = data["ripple"]
    t, z = diagram.max_in_windows(
        shown.index.to_numpy(), shown["SWR_zscore"].to_numpy(), diagram.WINDOW_S
    )
    np.testing.assert_allclose(trace[:, 0], t - zero)
    np.testing.assert_allclose(trace[:, 1], z)
    _, detected = diagram.max_in_windows(
        shown.index.to_numpy(),
        (shown["SWR_event"] > 0).to_numpy(dtype=float),
        diagram.WINDOW_S,
    )
    (bars,) = data["ripple|swr"]
    np.testing.assert_allclose(np.unique(bars[:, 0]), t[detected > 0] - zero)
    (threshold,) = data["ripple|threshold"]
    np.testing.assert_allclose(threshold[:, 1], 2.0)
    assert next(
        line for line in _axes(fig, "ripple").lines if line.get_gid() == "ripple"
    ).get_rasterized()
    labels = {name: _axes(fig, name).get_ylabel() for name in ("nonlocal", "ripple")}
    assert labels == {
        "nonlocal": "Non-local probability",
        "ripple": "Ripple power (z)",
    }
    plt.close(fig)


def test_the_max_in_a_window_keeps_a_one_sample_event():
    time = np.arange(100) * 0.002
    values = np.zeros(100)
    values[37] = 1.0
    values[90] = np.nan
    t, peak = diagram.max_in_windows(time, values, 0.02)
    np.testing.assert_allclose(t, time[::10])
    np.testing.assert_allclose(peak, [0, 0, 0, 1, 0, 0, 0, 0, 0, 0])
    t, peak = diagram.max_in_windows(time[:95], values[:95], 0.02)
    assert t.size == peak.size == 10  # the last, shorter window is kept


def test_every_track_is_clipped_to_the_stretch():
    """The made-up behavior runs 5 s before the first visit and after the
    last; every track draws only from the first poke-in less the margin to
    the final poke-out plus the margin, the same window on every track."""
    stretch = _stretch(*session_rows())
    behavior = session_behavior()
    early = behavior.pokes.iloc[[0]].assign(
        start_time=stretch.visits["start_s"].iloc[0] - 3.0,
        end_time=stretch.visits["start_s"].iloc[0] - 2.5,
    )
    behavior = replace(behavior, pokes=pd.concat([early, behavior.pokes]))
    fig = _draw(stretch, behavior)
    zero = stretch.visits["start_s"].iloc[0]
    lo, hi = (t - zero for t in diagram.time_window(stretch))
    assert lo == pytest.approx(-diagram.MARGIN_S)
    assert hi == pytest.approx(
        stretch.visits["end_s"].iloc[-1] - zero + diagram.MARGIN_S
    )
    for name in ALL_TRACKS:
        ax = _axes(fig, name)
        assert ax.get_xlim() == pytest.approx((lo, hi)), name
        for line in ax.lines:
            x = np.asarray(line.get_xdata(), dtype=float)
            if line.get_transform() is ax.transData and x.size:
                assert lo - 1e-9 <= x.min() and x.max() <= hi + 1e-9, (name, line)
        for collection in ax.collections:
            for path in collection.get_paths():
                x = path.vertices[:, 0]
                assert lo - 1e-9 <= x.min() and x.max() <= hi + 1e-9, name
    (bars,) = [c for c in _axes(fig, "ports").collections
               if c.get_gid() == "ports|poke"]  # fmt: skip
    assert min(p.vertices[:, 0].min() for p in bars.get_paths()) >= 0.0
    plt.close(fig)


def test_the_visit_shading_runs_from_the_well_visit_row_down():
    """One light column per visit, from the top of the well-visit row (its
    key) to the bottom of the last track, behind the tracks."""
    stretch = _stretch(*session_rows())
    fig = _draw(stretch, session_behavior())
    shades = [p for p in fig.artists if (p.get_gid() or "").startswith("shade|")]
    assert len(shades) == len(stretch.visits)
    fig.canvas.draw()
    top = _axes(fig, "visits").get_window_extent().y1
    bottom = _axes(fig, "earlier").get_window_extent().y0
    for shade in shades:
        extent = shade.get_window_extent()
        assert extent.y1 == pytest.approx(top, abs=0.5)
        assert extent.y0 == pytest.approx(bottom, abs=0.5)
    names = [name for name, _, _ in diagram.TRACKS]
    assert names.index("visits") == names.index("position") + 1
    assert names.index("nonlocal") < names.index("ripple") < names.index("events")
    assert names.index("events") - names.index("ripple") == 1
    plt.close(fig)


# --- The event history inset -------------------------------------------------


def hand_rows(
    visits: list[tuple[bool, list[tuple[str, float, float]]]],
) -> pd.DataFrame:
    """Rows of 0.05 s bins over made-up visits of 10 s, 20 s apart: for each
    visit whether it is rewarded and its events (kind, start and end in s
    from its poke-in); each bin's lags read at its left edge from the events
    of its visit that ended by it, up to 5 s back."""
    rows = []
    for visit, (rewarded, events) in enumerate(visits):
        t0 = 100.0 + 20.0 * visit
        for left in np.round(np.arange(0.0, 10.0, 0.05), 6):
            row = {
                vr.UNIT: visit,
                vr.VISIT_REWARDED: float(rewarded),
                "bin_start_s": t0 + left,
                "bin_end_s": t0 + left + 0.05,
                "risk_start_s": t0 + left,
            }
            for kind, column, lags in (
                ("SWR", vr.RESPONSE, "history_lags_same_kind_s"),
                ("No SWR", "no_swr_count", "history_lags_other_kind_s"),
            ):
                mine = [(s, e) for k, s, e in events if k == kind]
                row[column] = float(any(left <= s < left + 0.05 for s, _ in mine))
                row[lags] = [left - e for _, e in mine if 0 < left - e <= 5.0]
            rows.append(row)
    return pd.DataFrame(rows)


def test_the_events_run_from_their_start_bin_to_the_end_their_lags_give():
    rows = hand_rows([(True, [("SWR", 1.0, 1.1), ("No SWR", 2.0, 2.06)])])
    events = diagram.event_intervals(rows)
    assert list(events["kind"]) == ["SWR", "No SWR"]
    assert events["start_s"].to_numpy() == pytest.approx([101.0, 102.0])
    assert events["end_s"].to_numpy() == pytest.approx([101.1, 102.06])


def test_the_history_window_is_the_fewest_events_with_a_past_event_of_each_kind():
    """Of the moments whose history holds a past event of each kind, the
    window with the fewest events; the first in time on ties; an unrewarded
    visit, and a window over the 3 s limit, are not taken."""
    three = [("SWR", 1.0, 1.1), ("No SWR", 1.5, 1.6), ("SWR", 2.0, 2.1)]
    four = [("No SWR", 0.5, 0.6), ("No SWR", 1.0, 1.1), ("SWR", 1.5, 1.6),
            ("No SWR", 2.0, 2.1)]  # fmt: skip
    long = [("SWR", 1.0, 1.1), ("No SWR", 2.5, 2.6), ("SWR", 4.5, 4.6)]
    rows = hand_rows([(True, long), (True, four), (False, three), (True, three),
                      (True, three)])  # fmt: skip
    window = diagram.choose_history_window(rows)
    assert int(window.now[vr.UNIT]) == 3
    assert window.now["risk_start_s"] == pytest.approx(100.0 + 60.0 + 2.0)
    assert list(window.events["kind"]) == ["SWR", "No SWR", "SWR"]
    assert window.start_s == pytest.approx(161.0 - diagram.HISTORY_PAD_S)
    assert window.end_s == pytest.approx(162.1 + diagram.HISTORY_PAD_S)
    with pytest.raises(ValueError, match="no moment"):
        diagram.choose_history_window(hand_rows([(True, long), (False, three)]))


def _inset(fig: plt.Figure):
    (ax,) = [ax for ax in fig.axes if ax.get_label() == "a|history"]
    return ax


def _gid(ax, prefix: str) -> list:
    artists = [*ax.patches, *ax.lines, *ax.texts, *ax.collections]
    return [a for a in artists if (a.get_gid() or "").startswith(prefix)]


def test_the_inset_draws_each_event_from_its_start_to_its_end():
    stretch = _stretch(*session_rows())
    fig = _draw(stretch, session_behavior())
    window = diagram.choose_history_window(stretch.rows)
    zero = float(window.now["risk_start_s"])
    bars = sorted((b.get_x() + zero, b.get_x() + b.get_width() + zero,
                   b.get_gid()) for b in _gid(_inset(fig), "history|bar|"))  # fmt: skip
    expected = window.events.sort_values("start_s")
    assert [b[2] for b in bars] == [f"history|bar|{k}" for k in expected["kind"]]
    assert [b[0] for b in bars] == pytest.approx(list(expected["start_s"]))
    assert [b[1] for b in bars] == pytest.approx(list(expected["end_s"]))
    # the made-up session: SWR at 2 and 4 s, No SWR at 3 s, events of 0.1 s
    first = float(stretch.rows.loc[stretch.rows[vr.UNIT] == window.now[vr.UNIT],
                                   "bin_start_s"].min())  # fmt: skip
    assert expected["start_s"].to_numpy() - first == pytest.approx([2.0, 3.0, 4.0])
    assert expected["end_s"].to_numpy() - first == pytest.approx([2.1, 3.1, 4.1])
    plt.close(fig)


def test_the_arrows_are_the_stored_lags_at_the_now_bin():
    """Each arrow runs from a past event's end to the now line; their lengths
    are the lags the now bin stores, the SWR rows' same-kind lags for the
    past SWR events and their other-kind lags for the past No SWR events."""
    stretch = _stretch(*session_rows())
    fig = _draw(stretch, session_behavior())
    window = diagram.choose_history_window(stretch.rows)
    ax = _inset(fig)
    (now,) = _gid(ax, "history|now")
    assert set(now.get_xdata()) == {0.0}
    for kind, column in (("SWR", "history_lags_same_kind_s"),
                         ("No SWR", "history_lags_other_kind_s")):  # fmt: skip
        arrows = _gid(ax, f"history|arrow|{kind}")
        assert all(a.xy[0] == 0.0 for a in arrows)
        lengths = sorted(a.xy[0] - a.xyann[0] for a in arrows)
        assert lengths == pytest.approx(sorted(window.now[column]), abs=1e-9)
        assert len(lengths) == 1
    texts = " ".join(t.get_text().replace("\n", " ") for t in ax.texts)
    assert "since a past SWR event" in texts
    assert "since a past No SWR event" in texts
    assert "counted up to 5 s back" in texts
    plt.close(fig)


def test_the_inset_is_linked_to_its_window_on_the_event_rows():
    """A box on the event rows over the window's time, the same box around
    the inset's bars, and two leader lines from one to the other; the
    inset's two levels at the heights of the rows' two levels."""
    stretch = _stretch(*session_rows())
    fig = _draw(stretch, session_behavior())
    window = diagram.choose_history_window(stretch.rows)
    events, inset = _axes(fig, "events"), _inset(fig)
    zero = float(stretch.visits["start_s"].iloc[0])
    (box,) = _gid(events, "history|window")
    assert box.get_x() == pytest.approx(window.start_s - zero)
    assert box.get_x() + box.get_width() == pytest.approx(window.end_s - zero)
    assert (box.get_y(), box.get_y() + box.get_height()) == pytest.approx(
        events.get_ylim()
    )
    leaders = [a for a in fig.artists if a.get_gid() == "history|leader"]
    assert len(leaders) == 2
    fig.canvas.draw()
    for y in (0.0, 1.0):
        at_rows = events.transData.transform((0.0, y))[1]
        at_inset = inset.transData.transform((0.0, y))[1]
        assert at_inset == pytest.approx(at_rows, abs=0.01)
    assert inset.get_window_extent().x0 > events.get_window_extent().x1
    plt.close(fig)
