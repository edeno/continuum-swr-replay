"""The covariate diagram of the supplement to Figure 4: the stretch it chooses
and that each track draws the cohort column it names."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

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
from tests.support._covariate_rows import session_rows  # noqa: E402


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


def _draw(stretch: diagram.Stretch) -> plt.Figure:
    fig = plt.figure(figsize=(6.5, 3.0))
    a_axes, b_axes, history_ax, map_ax = diagram.figure_axes(
        fig, 0.3, 1.3, 3.5, 0.35, 1.25
    )
    diagram.draw_stretch(a_axes, stretch)
    diagram.draw_track_map(map_ax)
    diagram.draw_inside_visit(
        b_axes, history_ax, stretch, diagram.choose_visit(stretch)
    )
    return fig


def _track_data(fig: plt.Figure, axes_label: str) -> dict[str, list]:
    (ax,) = [ax for ax in fig.axes if ax.get_label() == axes_label]
    data: dict[str, list] = {}
    for line in ax.lines:
        data.setdefault(line.get_gid() or "", []).append(
            np.column_stack([line.get_xdata(), line.get_ydata()])
        )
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


TRACKS = [
    name for name, _, _ in diagram.TRACKS if name not in ("well", "events", "earlier")
]


@pytest.mark.parametrize("track", TRACKS)
def test_each_track_draws_the_column_it_names(track):
    """A change of one value of a track's column moves that track's line and
    no other track's."""
    swr, no_swr = session_rows()
    column = diagram.TRACK_COLUMNS[track]
    before = _draw(_stretch(swr, no_swr))
    changed = swr.copy()
    row = changed.index[changed[vr.UNIT] == 2][3]  # not the first: it sets the start
    changed.loc[row, column] = changed.loc[row, column] + 0.5
    after = _draw(_stretch(changed, no_swr))
    for name in TRACKS:
        same = _same(_track_data(before, f"a|{name}"), _track_data(after, f"a|{name}"))
        assert same == (name != track), name
    plt.close("all")


def test_the_event_ticks_are_the_bins_with_a_start_of_each_kind():
    stretch = _stretch(*session_rows())
    fig = _draw(stretch)
    data = _track_data(fig, "a|events")
    assert len(data["events|SWR"][0]) == int(stretch.rows[vr.RESPONSE].sum())
    assert len(data["events|No SWR"][0]) == int(stretch.rows["no_swr_count"].sum())
    plt.close(fig)


def test_the_earlier_visits_are_marked_by_the_last_visits_past_outcomes():
    """Lag k's mark is filled for +1/2 and open for -1/2, read from the last
    visit's rows: changing lag 1 there flips its mark."""
    swr, no_swr = session_rows()
    stretch = _stretch(swr, no_swr)
    last = stretch.visits[vr.UNIT].iloc[-1]
    data = _track_data(_draw(stretch), "a|earlier")
    marks = {gid.split("|")[2]: gid.split("|")[3] for gid in data if "|lag|" in gid}
    assert len(marks) == 10
    lag_1 = swr.loc[swr[vr.UNIT] == last, "past_visit_reward_lag_1"].iloc[0]
    assert marks["1"] == f"{lag_1:+g}"
    changed = swr.copy()
    changed.loc[changed[vr.UNIT] == last, "past_visit_reward_lag_1"] = -lag_1
    data = _track_data(_draw(_stretch(changed, no_swr)), "a|earlier")
    marks = {gid.split("|")[2]: gid.split("|")[3] for gid in data if "|lag|" in gid}
    assert marks["1"] == f"{-lag_1:+g}"
    plt.close("all")


def test_the_history_draws_the_lags_of_the_moment():
    """Panel b's past-event ends are the moment's bin less its lags of each
    kind, the moment at least 5 s after the poke-in."""
    stretch = _stretch(*session_rows())
    visit = diagram.choose_visit(stretch)
    moment = diagram.choose_moment(stretch, visit)
    assert moment[vr.ARRIVAL] >= 5.0
    data = _track_data(_draw(stretch), "b|history")
    start = stretch.visits.set_index(vr.UNIT).loc[visit, "start_s"]
    at = moment["risk_start_s"] - start
    for kind, column in (
        ("SWR", "history_lags_same_kind_s"),
        ("No SWR", "history_lags_other_kind_s"),
    ):
        (points,) = data[f"history|{kind}"]
        np.testing.assert_allclose(
            np.sort(points[:, 0]), np.sort(at - np.asarray(moment[column]))
        )
    plt.close("all")


def test_the_stretch_record_names_the_session_and_visits():
    record = _stretch(*session_rows()).record()
    assert (record["animal"], record["session_date"], record["epoch"]) == (
        "aa",
        "20200101",
        "02_r1",
    )
    assert record["visit_indices"] == list(range(30, 42))
    assert record["enlarged_visit"] == 0
