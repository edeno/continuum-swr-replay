"""The goodness-of-fit checks of the content series (``content.checks``).

Hand cases for each formula; then outcomes drawn from the series' own model
with one multinomial draw per event (the checks near their references), and
planted violations, each seen by its own check.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from continuum_swr_replay.analysis.regression.support import Removed
from continuum_swr_replay.analysis.replay_models import content_cohort, visit_covariates
from continuum_swr_replay.analysis.replay_models.content import (
    checks as cc,
)
from continuum_swr_replay.analysis.replay_models.content import design as content_design
from continuum_swr_replay.analysis.replay_models.content import fit as content_fit
from continuum_swr_replay.analysis.replay_models.content import models as content_models
from continuum_swr_replay.analysis.replay_models.content import readings
from continuum_swr_replay.analysis.replay_models.rate import models as rate_models
from tests.support._content_series_tables import softmax_shares, synthetic_sessions

N_ARMS = 9

# --- Hand cases ------------------------------------------------------------------------


def test_the_clustered_ratio_is_the_sandwich_over_visits():
    a = np.array([1.0, 3.0, 2.0, 6.0])
    b = np.array([1.0, 1.0, 1.0, 1.0])
    cluster = np.array([0, 0, 1, 1])
    estimate, se, n = cc.clustered_ratio(a, b, cluster)
    assert estimate == pytest.approx(3.0)
    # A = (4, 8), B = (2, 2): A - R B = (-2, 2); sqrt(2 / 1 * 8) / 4 = 1
    assert se == pytest.approx(1.0)
    assert n == 2
    assert np.isnan(cc.clustered_ratio(a, b, np.zeros(4))[1])


def _frame(y, p, *, visits, places=None, arms=None, wells=None, length=0.0):
    """Hand rows: events of nine arms (or as many as ``y`` has per event)."""
    y, p = np.asarray(y, float), np.asarray(p, float)
    n_events, k = y.shape
    arms = np.tile(np.arange(k) if arms is None else arms, n_events)
    event = np.repeat(np.arange(n_events), k)
    places = np.tile(
        ["current", "near_well", *["far_well"] * (k - 2)] if places is None else places,
        n_events,
    )
    well = np.repeat(np.zeros(n_events, int) if wells is None else wells, k)
    return pd.DataFrame(
        {
            "animal": "a1",
            "session_date": "20200101",
            "epoch": "02_r1",
            content_cohort.UNIT: event + 1,
            content_cohort.VISIT: np.repeat(visits, k),
            content_cohort.ARM: arms,
            content_cohort.PLACE: places,
            content_cohort.RESPONSE: y.ravel(),
            cc.PREDICTED: p.ravel(),
            cc.RESIDUAL: (y - p).ravel(),
            cc.EVENT: event,
            cc.VISIT_KEY: np.repeat(visits, k),
            cc.WELL: well,
            content_cohort.LEN: length,
            content_cohort.ARRIVAL: np.repeat(np.arange(n_events, dtype=float), k),
        }
    )


def test_a_cell_gives_means_difference_and_the_visit_clustered_se():
    y = [[1, 0], [1, 0], [0, 1], [1, 0]]
    p = [[0.5, 0.5]] * 4
    rows = _frame(y, p, visits=[0, 0, 1, 1], arms=[0, 1])
    applies = np.ones(len(rows), bool)
    codes = (rows[content_cohort.ARM] == 0).astype(
        int
    ).to_numpy() - 1  # arm 0 in cell 0
    axis = cc.CellAxis("arm0", "all", False, applies, codes, [("a", 0, 1, 0.5)])
    (row,) = cc.cell_differences(rows, [axis]).itertuples()
    # arm 0 rows: y = 1, 1, 0, 1; r = .5, .5, -.5, .5; D = 0.25
    assert (row.observed, row.predicted, row.difference) == (0.75, 0.5, 0.25)
    # S_v = (1, 0), n_v = (2, 2): S - n D = (.5, -.5); sqrt(2 * .5) / 4
    assert row.se == pytest.approx(0.25)
    assert row.standardized == pytest.approx(1.0)
    assert (row.n_rows, row.n_events, row.n_visits) == (4, 4, 2)
    assert row.rows_in_no_cell == 4  # the arm 1 rows


def test_a_cell_without_rows_or_with_one_visit_says_why():
    rows = _frame([[1, 0]], [[0.5, 0.5]], visits=[0], arms=[0, 1])
    applies = np.ones(2, bool)
    labels = [("x", 0, 1, 0), ("y", 1, 2, 1)]
    axis = cc.CellAxis("a", "all", True, applies, np.array([0, 0]), labels)
    table = cc.cell_differences(rows, [axis])
    assert table["why_no_value"].tolist() == [
        "fewer than two visits",
        "no row in the cell",
    ]
    assert table["n_rows"].tolist() == [2, 0]


def test_calibration_puts_rows_in_cells_of_p_and_weights_the_gap():
    y = [[1, 0, 0], [0, 1, 0], [1, 0, 0], [0, 0, 1]]
    p = [[0.7, 0.2, 0.1]] * 4
    rows = _frame(y, p, visits=[0, 1, 2, 3], arms=[0, 1, 2])
    table, summary = cc.calibration(rows)
    by = table.set_index("cell")
    assert by.loc["10", "n_rows"] == 4  # p = 0.7: [0.7, 0.8)
    assert by.loc["10", "observed"] == pytest.approx(0.5)
    # gaps: 0.5 - 0.7 at 0.7 (4 rows), 0.25 - 0.2 (4), 0.25 - 0.1 (4)
    assert summary["weighted_mean_absolute_gap"] == pytest.approx(
        (0.2 + 0.05 + 0.15) / 3
    )
    assert summary["n_rows"] == 12


def test_calibration_counts_the_cells_without_a_standardized_value_apart():
    # every event in one visit: no clustered SE, no standardized value
    y = [[1, 0, 0], [0, 1, 0], [1, 0, 0], [0, 0, 1]]
    p = [[0.7, 0.2, 0.1]] * 4
    rows = _frame(y, p, visits=[0, 0, 0, 0], arms=[0, 1, 2])
    table, summary = cc.calibration(rows)
    has = table[table["n_rows"] > 0]
    assert has["standardized"].isna().all() and len(has) == 3
    assert summary["n_cells_without_value"] == 3
    assert summary["n_cells"] == 0  # none is within the band
    assert summary["n_cells_beyond_band"] == 0
    # with a value in every cell (four visits) none is without one
    rows = _frame(y, p, visits=[0, 1, 2, 3], arms=[0, 1, 2])
    _, summary = cc.calibration(rows)
    assert summary["n_cells"] == 3 and summary["n_cells_without_value"] == 0


def test_the_pearson_statistic_of_a_one_hot_event_is_one_over_p_less_one():
    p = np.array([[0.5, 0.25, 0.25]])
    rows = _frame([[0, 1, 0]], p, visits=[0], arms=[0, 1, 2])
    table = cc.dispersion(rows).set_index(["by", "cell"])
    # (1 - .25)^2 / .25 + .5 + .25 = 3 = 1 / p_k - 1; expected K - 1 = 2
    assert table.loc[("all", "all"), "mean_pearson"] == pytest.approx(3.0)
    assert table.loc[("all", "all"), "ratio"] == pytest.approx(1.5)
    assert table.loc[("top_place", "current"), "n_events"] == 1


def test_the_one_draw_expectation_of_the_pearson_statistic_by_simulation():
    """E[X] = K - 1 for one draw, (K - 1) / n for n draws; one-hot events
    whose probabilities vary about p still give K - 1 (the bound)."""
    rng = np.random.default_rng(0)
    n_events = 20_000
    p = rng.dirichlet(np.full(N_ARMS, 2.0), n_events)
    one = np.array([rng.multinomial(1, q) for q in p])
    ten = np.array([rng.multinomial(10, q) for q in p]) / 10
    spread = np.array([rng.multinomial(1, rng.dirichlet(3 * q)) for q in p])
    for y, expected in ((one, 8.0), (ten, 0.8), (spread, 8.0)):
        x = np.sum((y - p) ** 2 / p, axis=1)
        assert x.mean() == pytest.approx(expected, rel=0.03)


def test_event_dependence_pairs_successive_events_and_a_cross_visit_reference():
    # visit 0: events 0, 1 (in order); visit 1: event 2; one session, one well
    y = [[1, 0], [1, 0], [0, 1]]
    p = [[0.5, 0.5]] * 3
    rows = _frame(y, p, visits=[0, 0, 1], arms=[0, 1])
    table = cc.event_dependence(rows).set_index("lag")
    # r = (.5, -.5), (.5, -.5), (-.5, .5)
    assert table.loc[1, "n_pairs"] == 1
    assert table.loc[1, "inner_product"] == pytest.approx(0.5)
    # cross-visit ordered pairs: (0, 2), (1, 2) and back: each -0.5
    assert table.loc[1, "n_reference_pairs"] == 4
    assert table.loc[1, "reference"] == pytest.approx(-0.5)
    assert table.loc[1, "excess"] == pytest.approx(1.0)
    assert table.loc[1, "same_top"] == 1.0
    assert table.loc[1, "same_top_one_draw"] == pytest.approx(0.5)
    assert table.loc[1, "same_top_reference"] == 0.0
    assert table.loc[2, "why_no_value"] == "no pair at this lag"


def test_the_pairs_of_arms_take_their_relation_on_the_track():
    assert cc.pair_class(0, 1) == "same_patch_leaves"
    assert cc.pair_class(2, 7) == "leaf_own_trunk"
    assert cc.pair_class(6, 8) == "trunk_trunk"
    assert cc.pair_class(0, 7) == "different_patches"
    assert cc.pair_class(1, 3) == "different_patches"


def test_one_hot_events_of_every_arm_at_uniform_p_have_no_arm_excess():
    """Nine events, one on each arm, at p = 1/9: the observed second moment
    is diag(p) - p p' exactly, so the excess is zero for every pair."""
    y = np.eye(N_ARMS)
    p = np.full((N_ARMS, N_ARMS), 1 / N_ARMS)
    rows = _frame(y, p, visits=np.arange(N_ARMS))
    pairs, classes = cc.arm_dependence(rows)
    assert len(pairs) == 36
    assert np.allclose(pairs["implied"], -1 / 8)
    assert np.allclose(pairs["excess"], 0.0, atol=1e-12)
    assert classes.set_index("pair_class")["n_pairs"].to_dict() == {
        "same_patch_leaves": 3,
        "leaf_own_trunk": 6,
        "trunk_trunk": 3,
        "different_patches": 24,
    }


# --- Simulated units ----------------------------------------------------------------------

#: Arm effects, place levels and the reward slope of the drawn model.
ARM_EFFECTS = np.array([0.0, 0.2, -0.1, 0.3, -0.2, 0.1, -0.5, -0.3, -0.4])
SETTINGS = rate_models.VisitRateSettings(fit_by="animal")
#: An arm adjacent to each arm on the track: a leaf's own trunk; a trunk's
#: first leaf.
ADJACENT = np.array([6, 6, 7, 7, 8, 8, 0, 2, 4])


@pytest.fixture(scope="module")
def unit_rows() -> pd.DataFrame:
    keys = (("a1", "20200101", "02_r1"), ("a1", "20200102", "02_r1"))
    table, pe, visits = synthetic_sessions(keys, n_visits=150, swr_share=0.0, seed=3)
    cohort = content_cohort.content_rows(
        table,
        pe,
        visits,
        reference_log_duration=content_cohort.reference_log_duration(table),
    )
    return pd.concat(list(cohort.kind_rows("No SWR").values()), ignore_index=True)


def _eta(rows: pd.DataFrame) -> np.ndarray:
    place = rows[content_cohort.PLACE].to_numpy()
    return (
        ARM_EFFECTS[rows[content_cohort.ARM].to_numpy()]
        + 0.8 * (place == "current")
        + 0.4 * (place == "near_well")
        + 0.5 * rows[content_cohort.REW_X_PLACE["current"]].to_numpy()
    )


def _one_hot(p: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    k = np.minimum((rng.random(len(p))[:, None] > np.cumsum(p, axis=1)).sum(1), 8)
    return np.eye(N_ARMS)[k]


def _visit_codes(rows: pd.DataFrame) -> np.ndarray:
    keys = rows[["session_date", "epoch", content_cohort.VISIT]]
    return pd.MultiIndex.from_frame(keys).factorize()[0]


def _avoiding(rows: pd.DataFrame, p: np.ndarray, rng) -> np.ndarray:
    """One draw per event, the arm of the visit's previous event made
    ``exp(-3)`` times less likely."""
    first = rows.iloc[::N_ARMS]
    visit = _visit_codes(rows)[::N_ARMS]
    order = np.lexsort((first[content_cohort.ARRIVAL].to_numpy(), visit))
    y = np.zeros(p.shape)
    last_visit, last_arm = -1, -1
    for e in order:
        log_p = np.log(p[e])
        if visit[e] == last_visit:
            log_p[last_arm] -= 3.0
        q = np.exp(log_p - log_p.max())
        last_arm = int(rng.choice(N_ARMS, p=q / q.sum()))
        last_visit = visit[e]
        y[e, last_arm] = 1.0
    return y


def _small(name: str, *keys: str) -> content_models.ContentModel:
    """The smallest model of a check: the session's arm effects, the places
    and ``keys``."""
    return content_models.ContentModel(
        name,
        "question",
        "a test's smallest model of its terms",
        (content_models.ARM_SESSION_KEY, content_models.PLACE_KEY, *keys),
        None,
    )


#: The model of :func:`_eta`'s form: the places and the reward on this visit
#: by place.
PLANTED = _small("planted", *content_models.REW_KEYS.values())
#: :data:`PLANTED` with the value slope.
PLANTED_VALUE = _small(
    "planted_value", *content_models.REW_KEYS.values(), content_models.VALUE_KEY
)


def _checks(rows, how="one", *, seed=1, model=PLANTED, value_slope=0.0):
    """Draw the shares of ``rows`` (one draw per event, or a planted
    violation), fit ``model`` (default :data:`PLANTED`, the form of
    :func:`_eta`) and return its checks."""
    rng = np.random.default_rng(seed)
    eta = _eta(rows) + value_slope * content_design.within_event_deviation(
        rows, content_cohort.VALUE_ARM
    )
    if how == "visit":
        deviation = rng.normal(0.0, 1.0, (_visit_codes(rows).max() + 1, N_ARMS))
        eta = eta + deviation[_visit_codes(rows), rows[content_cohort.ARM].to_numpy()]
    p = softmax_shares(rows, eta).reshape(-1, N_ARMS)
    if how == "many":
        y = np.array([rng.multinomial(50, q) for q in p]) / 50
    elif how == "spread_probabilities":
        y = _one_hot(np.array([rng.dirichlet(3.0 * q) for q in p]), rng)
    elif how == "avoid":
        y = _avoiding(rows, p, rng)
    elif how == "adjacent":
        y = _one_hot(p, rng)
        top = y.argmax(axis=1)
        y = 0.6 * y
        y[np.arange(len(y)), ADJACENT[top]] += 0.4
    else:
        y = _one_hot(p, rng)
    sessions = content_cohort.session_rows(
        rows.assign(**{content_cohort.RESPONSE: y.ravel()})
    )
    fit = content_fit.fit_content_series(
        sessions, model=model, kind="No SWR", settings=SETTINGS, collinearity=False
    )
    assert fit.records[0].status == "converged"
    return cc.content_checks(fit, sessions)


def _ratio(checks) -> float:
    table = checks.dispersion
    return float(table.loc[table["by"] == "all", "ratio"].iloc[0])


def _arm_z(checks) -> dict:
    return checks.arm_classes.set_index("pair_class")["standardized"].to_dict()


#: A cell's standardized difference is read where it has this many visits
#: (below it the clustered standard error is too small: 14 % of the cells
#: with 2 to 19 visits were beyond 1.96 in eight data sets).
MIN_VISITS = 20
#: The tolerance on the share of cells beyond the band (nominal 0.05).
CELL_TOLERANCE = 0.03
#: Beyond this many standard errors a dependence excess is read as there.
DETECTED = 3.5


def test_the_fitted_rows_are_the_fits_rows_and_p_sums_to_one(unit_rows):
    rng = np.random.default_rng(0)
    p = softmax_shares(unit_rows, _eta(unit_rows)).reshape(-1, N_ARMS)
    rows = unit_rows.assign(**{content_cohort.RESPONSE: _one_hot(p, rng).ravel()})
    sessions = content_cohort.session_rows(rows)
    fit = content_fit.fit_content_series(
        sessions, model="C1", kind="No SWR", settings=SETTINGS, collinearity=False
    )
    (frame,) = cc.fitted_rows(fit, sessions).values()
    assert len(frame) == fit.records[0].n_rows
    sums = frame.groupby(cc.EVENT)[cc.PREDICTED].sum()
    assert np.allclose(sums, 1.0)
    key = next(iter(sessions))
    short = dict(sessions)
    short[key] = sessions[key].iloc[N_ARMS:]  # one event fewer
    with pytest.raises(ValueError, match="not the one fitted"):
        cc.fitted_rows(fit, short)


def test_an_arm_without_share_in_an_epoch_has_the_fitted_share_zero(unit_rows):
    """No event of one epoch has share on arm 0: the arm's level has no finite
    maximum there, and its rows leave the fit, the current arm's row of the
    events at arm 0 among them. The fitted shares read those rows with the
    share 0, the limit; the fit's other rows keep theirs."""
    rng = np.random.default_rng(0)
    p = softmax_shares(unit_rows, _eta(unit_rows)).reshape(-1, N_ARMS)
    day = unit_rows["session_date"].to_numpy().reshape(-1, N_ARMS)[:, 0] == "20200101"
    arm = unit_rows[content_cohort.ARM].to_numpy().reshape(-1, N_ARMS)
    p[(arm == 0) & day[:, None]] = 0.0
    p /= p.sum(axis=1, keepdims=True)
    rows = unit_rows.assign(**{content_cohort.RESPONSE: _one_hot(p, rng).ravel()})
    sessions = content_cohort.session_rows(rows)
    fit = content_fit.fit_content_series(
        sessions, model=PLANTED, kind="No SWR", settings=SETTINGS, collinearity=False
    )
    (record,) = fit.records
    assert record.left_out == {
        f"{content_cohort.ARM}[0]@a1/20200101/02_r1": Removed.NO_FINITE_MAXIMUM
    }
    (of_fit,) = cc.fitted_rows(fit, sessions).values()
    (shown,) = cc.fitted_rows(fit, sessions, zero_share_rows=True).values()
    assert len(of_fit) == record.n_rows == len(shown) - day.sum()
    by = [content_cohort.UNIT, content_cohort.ARM]
    added = shown.merge(of_fit[by], on=by, how="left", indicator=True)
    added = added[added["_merge"] == "left_only"]
    assert set(added[content_cohort.ARM]) == {0}
    assert (added[cc.PREDICTED] == 0).all() and (added[cc.RESIDUAL] == 0).all()
    assert (added[content_cohort.CUR] == 1).any()  # the events at arm 0
    same = of_fit.merge(shown[[*by, cc.PREDICTED]], on=by, suffixes=("", "_shown"))
    np.testing.assert_array_equal(same[cc.PREDICTED], same[f"{cc.PREDICTED}_shown"])

    # the fitted share tables the read stage makes of the joint model's fit
    # (``readings.reading_tables``), made here of this fit's
    tables = readings.fitted_share_tables(
        cc.fitted_rows(fit, sessions, zero_share_rows=True)
    )
    observed = readings.share_tables(sessions, content_cohort.RESPONSE)
    for name, table in observed.items():
        fitted = tables[f"fitted_{name}"]
        counts = [c for c in table if c.startswith("arms_") or c in ("events", "rows")]
        assert counts, name
        pd.testing.assert_frame_equal(fitted[counts], table[counts])


def test_a_session_of_a_kept_unit_without_fitted_rows_is_skipped_and_counted(
    unit_rows,
):
    """Every event of one session has no share (its rows leave the fit): the
    checks run on the other session, and the units table counts the session
    and its events without fitted rows."""
    rng = np.random.default_rng(0)
    p = softmax_shares(unit_rows, _eta(unit_rows)).reshape(-1, N_ARMS)
    rows = unit_rows.assign(**{content_cohort.RESPONSE: _one_hot(p, rng).ravel()})
    sessions = content_cohort.session_rows(rows)
    empty, other = sessions
    sessions[empty] = sessions[empty].assign(**{content_cohort.RESPONSE: 0.0})
    fit = content_fit.fit_content_series(
        sessions, model="C1", kind="No SWR", settings=SETTINGS, collinearity=False
    )
    (record,) = fit.records
    assert record.kept
    entry = {(e["session_date"], e["epoch"]): e for e in record.sessions}
    assert entry[empty[1:]]["n_rows"] == 0
    checks = cc.content_checks(fit, sessions)
    (unit,) = checks.units.itertuples()
    assert unit.why_no_check == ""
    assert unit.n_sessions_without_fitted_rows == 1
    assert (
        unit.n_events_without_fitted_rows
        == sessions[empty][content_cohort.UNIT].nunique()
    )
    assert not checks.dispersion.empty
    (frame,) = cc.fitted_rows(fit, sessions).values()
    assert set(frame["session_date"]) == {other[1]}
    assert len(frame) == record.n_rows


def test_one_draw_per_event_keeps_every_check_at_its_reference(unit_rows):
    """Four data sets of the model's own form: the cells beyond 1.96 at the
    nominal rate, the dispersion ratio about 1, the excesses about 0."""
    cells, ratios, event_z, arm_z = [], [], [], []
    for seed in range(4):
        checks = _checks(unit_rows, seed=seed)
        cells.append(checks.cells)
        ratios.append(_ratio(checks))
        event_z += checks.event_dependence["standardized"].tolist()
        arm_z += list(_arm_z(checks).values())
    table = pd.concat(cells)
    read = table[table["n_visits"] >= MIN_VISITS]
    beyond = (read["standardized"].abs() > cc.sf.RESIDUAL_BAND).mean()
    assert beyond <= 0.05 + CELL_TOLERANCE, beyond
    assert len(read) > 400
    assert np.allclose(ratios, 1.0, atol=0.05), ratios
    assert np.max(np.abs(event_z)) < DETECTED, event_z
    assert abs(np.mean(event_z)) < 1.0
    assert np.max(np.abs(arm_z)) < DETECTED, arm_z


def test_many_draws_per_event_show_in_the_dispersion_only(unit_rows):
    checks = _checks(unit_rows, "many")
    assert _ratio(checks) < 0.05  # about 1 / 50
    assert checks.event_dependence["standardized"].abs().max() < DETECTED
    assert max(abs(z) for z in _arm_z(checks).values()) < DETECTED


def test_one_hot_events_with_spread_probabilities_stay_at_a_ratio_of_one(unit_rows):
    """Each event one-hot about probabilities drawn from a Dirichlet about p
    (the calibrated noise's one-draw part with extra spread): a share in
    [0, 1] with the right mean cannot vary more than one draw."""
    checks = _checks(unit_rows, "spread_probabilities")
    assert _ratio(checks) == pytest.approx(1.0, abs=0.06)
    assert checks.event_dependence["standardized"].abs().max() < DETECTED


def test_a_visit_level_deviation_shows_as_events_that_repeat(unit_rows):
    checks = _checks(unit_rows, "visit")
    # the cells' standard error is clustered by visit: still about nominal
    read = checks.cells[checks.cells["n_visits"] >= MIN_VISITS]
    beyond = (read["standardized"].abs() > cc.sf.RESIDUAL_BAND).mean()
    assert beyond <= 0.05 + 2 * CELL_TOLERANCE, beyond
    lag = checks.event_dependence.set_index("lag")
    assert lag.loc[1, "standardized"] > DETECTED
    assert lag.loc[1, "same_top"] > lag.loc[1, "same_top_reference"]
    assert _ratio(checks) == pytest.approx(1.0, abs=0.06)
    assert max(abs(z) for z in _arm_z(checks).values()) < DETECTED


def test_events_that_avoid_the_previous_arm_show_a_negative_excess(unit_rows):
    checks = _checks(unit_rows, "avoid")
    lag = checks.event_dependence.set_index("lag")
    assert lag.loc[1, "standardized"] < -DETECTED
    assert lag.loc[1, "same_top"] < lag.loc[1, "same_top_reference"]
    assert abs(lag.loc[3, "standardized"]) < DETECTED  # only the next event
    assert max(abs(z) for z in _arm_z(checks).values()) < DETECTED


def test_content_spread_onto_the_adjacent_arm_shows_between_those_arms(unit_rows):
    checks = _checks(unit_rows, "adjacent")
    classes = checks.arm_classes.set_index("pair_class")
    assert classes.loc["leaf_own_trunk", "mean_excess"] > 0.3
    assert classes.loc["leaf_own_trunk", "standardized"] > DETECTED
    others = classes.drop(index="leaf_own_trunk")["mean_excess"]
    assert (others < 0).all()  # read against each other (function docstring)
    assert checks.event_dependence["standardized"].abs().max() < DETECTED


def test_a_missing_value_slope_shows_on_the_value_axis_only_without_its_term(
    unit_rows,
):
    axis = f"{content_cohort.VALUE_ARM}_within_event"

    def value_cells(model):
        checks = _checks(unit_rows, model=model, value_slope=-6.0)
        cells = checks.cells
        return cells[(cells["axis"] == axis) & (cells["n_rows"] > 0)]

    without = value_cells(PLANTED)
    assert not without["in_model"].any()
    assert without["standardized"].abs().max() > DETECTED
    # high value, represented less: the lowest decile above its prediction,
    # the upper half below
    assert without["standardized"].iloc[0] > DETECTED
    assert (without["difference"].iloc[5:10] < 0).all()
    with_term = value_cells(PLANTED_VALUE)
    assert with_term["in_model"].all()
    assert with_term["standardized"].abs().max() < cc.sf.RESIDUAL_BAND + 1.0


def test_the_recency_axes_are_on_the_visited_rows_of_each_place(unit_rows):
    """The recency curve acts on every visited well, and each place whose arms
    end in a well has its own axis, so that a misfit on the first visits after
    a patch switch (the long counts of the current patch's wells) is not
    pooled with the far wells'. No axis has a cell of a never-visited arm (a
    far one's level is read on the axis of the earlier visits, whose cell 0
    holds it)."""
    every = cc.residual_axes(unit_rows, {content_models.RECENCY_KEY}, SETTINGS)
    axes = {a.name: a for a in every}
    recency = {a.rows: a for a in every if a.name == "trials_since_last_visit"}
    assert set(recency) == {"far_well_visited", "near_well_visited", "current_visited"}
    visited = unit_rows[content_cohort.WELL_VISITED].to_numpy() == 1
    place = unit_rows[content_cohort.PLACE].to_numpy()
    for where, axis in recency.items():
        on = visited & (place == where.removesuffix("_visited"))
        assert on.any()
        np.testing.assert_array_equal(axis.applies, on)
        assert axis.in_model and (axis.codes[on] >= 0).all()
        assert "never" not in [label for label, *_ in axis.labels]
    earlier = axes["earlier_visits"]
    never = unit_rows[content_cohort.NEVER_X_OTH].to_numpy() == 1
    far = (unit_rows[content_cohort.PLACE] == content_cohort.REFERENCE_PLACE).to_numpy()
    assert (never & far).any() and (earlier.codes[never & far] == 0).all()
    assert (earlier.applies == far).all()


def test_the_axes_by_place(unit_rows):
    """The clocks, the reward, the drift and the count after a rule change
    have one axis per place, on that place's rows, in the model with its
    place's key; the patch-switch axis one per place it acts on."""
    keys = set(content_models.MODELS["joint"].terms)
    axes = cc.residual_axes(unit_rows, keys, SETTINGS)
    place = unit_rows[content_cohort.PLACE].to_numpy()
    for p in content_cohort.EFFECT_PLACES:
        for name in (
            content_cohort.ARRIVAL,
            content_cohort.LEAVING,
            content_cohort.REWARD,
            content_cohort.TRIAL,
        ):
            (axis,) = [a for a in axes if a.name == name and a.rows == p]
            np.testing.assert_array_equal(axis.applies, place == p)
            assert axis.in_model, (name, p)
    switch = [a for a in axes if a.name == visit_covariates.SINCE_PATCH_SWITCH]
    assert {a.rows for a in switch} == {
        f"patch_switch_{p}" for p in content_cohort.SWITCH_PLACES
    }
    assert all(a.in_model for a in switch)
    (well,) = [a for a in axes if a.name == "well"]
    assert well.in_model and (well.applies == (place == "current")).all()
    # the length is a check only: no model has a length term
    assert not any(a.in_model for a in axes if a.name == content_cohort.LEN)


def _successive_rows(event, visit, well, shares, start, end, kind="SWR"):
    """Nine rows of one event: its arms' shares, its well's arm current."""
    arms = list(range(9))
    return pd.DataFrame(
        {
            content_cohort.UNIT: event,
            content_cohort.VISIT: float(visit),
            content_cohort.ARM: arms,
            content_cohort.ROLE: [
                "current" if a == well else "other_leaf" for a in arms
            ],
            content_cohort.RESPONSE: shares,
            content_cohort.KIND: kind,
            content_cohort.EVENT_START: start,
            content_cohort.EVENT_END: end,
        }
    )


SESSION = ("a1", "20200101", "02_r1")


def _by_kind(*events: pd.DataFrame) -> dict[str, dict]:
    """The events' rows with the previous event's columns, as the cohort
    stage stores them (``design.previous_event_shares`` over both kinds),
    split by kind: kind -> {session: rows}."""
    rows = pd.concat(events, ignore_index=True)
    rows = rows.join(content_design.previous_event_shares(rows))
    return {
        kind: {SESSION: part.reset_index(drop=True)}
        for kind, part in rows.groupby(content_cohort.KIND)
    }


def test_successive_overlap_by_hand():
    """Two visits at well 0, every event SWR. Visit 0: A and B all on arm 0,
    B 0.2 s after A's end (overlap 1, the first cell). Visit 1: C half on
    arm 0 and half on arm 2, D on arm 2, 0.6 s after C's end (overlap 0.5,
    the third cell of 0.25 s). The reference: the cross-visit pairs A-C, A-D,
    B-C, B-D (each both ways): (0.5 + 0 + 0.5 + 0) / 4 = 0.25. No event of
    the other kind: its past kind has no pair and no reference."""
    one = np.eye(9)
    cohort = _by_kind(
        _successive_rows(1, 0, 0, one[0], 10.0, 10.1),
        _successive_rows(2, 0, 0, one[0], 10.3, 10.4),
        _successive_rows(3, 1, 0, 0.5 * one[0] + 0.5 * one[2], 50.0, 50.1),
        _successive_rows(4, 1, 0, one[2], 50.7, 50.8),
    )["SWR"]
    full = cc.successive_overlap(cohort, {})
    other = full[full["past_kind"] == "No SWR"]
    assert (other["n_pairs"] == 0).all() and other["reference"].isna().all()
    table = full[full["past_kind"] == "SWR"].set_index("cell")
    assert table.loc[0, "n_pairs"] == 1 and table.loc[0, "overlap"] == pytest.approx(1)
    assert table.loc[2, "n_pairs"] == 1 and table.loc[2, "overlap"] == pytest.approx(
        0.5
    )
    np.testing.assert_allclose(table["reference"], 0.25)
    assert table.loc[0, "difference"] == pytest.approx(0.75)
    assert table.loc[2, "difference"] == pytest.approx(0.25)
    assert table.loc[1, "n_pairs"] == 0 and np.isnan(table.loc[1, "overlap"])
    # 12 cells of 0.25 s to 3 s and the open one
    assert len(table) == 13 and np.isnan(table["point"].iloc[-1])
    summary = cc.summarize_successive_overlap(full).set_index(["past_kind", "cell"])
    assert summary.loc[("SWR", 0), "difference"] == pytest.approx(0.75)


def test_the_chance_overlap_is_the_mean_of_one_reference_per_animal():
    """Two animals, one pairing, two cells each: the references 0.2 and 0.4
    (each the same in both cells) give the mean 0.3 with the t interval of two
    values, 0.3 +/- t(0.975, 1) * 0.1; the reference pairs are summed once
    per animal. A reference that differs between cells is refused."""
    rows = pd.DataFrame(
        {
            "animal": ["a", "a", "b", "b"],
            "kind": "SWR",
            "past_kind": "SWR",
            "cell": [0, 1, 0, 1],
            "reference": [0.2, 0.2, 0.4, 0.4],
            "n_reference_pairs": [10, 10, 30, 30],
        }
    )
    got = cc.successive_overlap_chance(rows).iloc[0]
    half = 12.706204736174698 * 0.1
    assert got["chance"] == pytest.approx(0.3)
    assert got["chance_low"] == pytest.approx(0.3 - half)
    assert got["chance_high"] == pytest.approx(0.3 + half)
    assert got["n_animals_with_value"] == 2 and got["n_reference_pairs"] == 40
    changed = rows.assign(reference=[0.2, 0.25, 0.4, 0.4])
    with pytest.raises(ValueError, match="differs between cells"):
        cc.successive_overlap_chance(changed)


def test_the_cells_beside_chance_count_intervals_wholly_below_or_above_zero():
    """Cells ending at 0.25, 0.5, 0.75 and 1 s: below, above, across 0 and
    without an interval; read up to 0.75 s, the last cell is left out."""
    summary = pd.DataFrame(
        {
            "kind": "No SWR",
            "past_kind": "No SWR",
            "cell_end_s": [0.25, 0.5, 0.75, 1.0],
            "difference_low": [-0.3, 0.1, -0.1, np.nan],
            "difference_high": [-0.1, 0.3, 0.1, np.nan],
        }
    )
    got = cc.successive_cells_beside_chance(summary, upto=0.75).iloc[0]
    assert (got["n_cells"], got["n_below"], got["n_above"]) == (3, 1, 1)
    whole = cc.successive_cells_beside_chance(summary, upto=1.0).iloc[0]
    assert (whole["n_cells"], whole["n_below"], whole["n_above"]) == (4, 1, 1)
    with pytest.raises(ValueError, match="ends by"):
        cc.successive_cells_beside_chance(summary, upto=0.1)


def test_successive_overlap_pairs_each_kind_with_the_previous_event_of_each_kind():
    """Visit 0 at well 0: A (SWR, arm 0) ends 10.1; B (No SWR, half arm 0,
    half arm 1) 10.3 to 10.4; C (SWR, arm 1) starts 10.6. Visit 1 at well 0:
    D (SWR, arm 1) ends 50.1; E (No SWR, arm 2) starts 50.7. Visit 2 at
    well 2: F (SWR, arm 1), alone at its well, in no reference pair.

    SWR after SWR: C with A, 0.5 s (third cell), overlap 0; chance over
    A-D, C-D both ways: (0 + 1 + 0 + 1) / 4 = 0.5.
    SWR after No SWR: C with B, 0.2 s (first cell), overlap 0.5; chance
    over A-E, C-E, D-B: (0 + 0 + 0.5) / 3.
    No SWR after SWR: B with A, 0.2 s, overlap 0.5; E with D, 0.6 s,
    overlap 0; chance over B-D, E-A, E-C: (0.5 + 0 + 0) / 3.
    No SWR after No SWR: no pair (B and E are each their visit's first);
    chance over B-E both ways: 0."""
    one = np.eye(9)
    by_kind = _by_kind(
        _successive_rows(1, 0, 0, one[0], 10.0, 10.1, "SWR"),
        _successive_rows(2, 0, 0, 0.5 * one[0] + 0.5 * one[1], 10.3, 10.4, "No SWR"),
        _successive_rows(3, 0, 0, one[1], 10.6, 10.7, "SWR"),
        _successive_rows(4, 1, 0, one[1], 50.0, 50.1, "SWR"),
        _successive_rows(5, 1, 0, one[2], 50.7, 50.8, "No SWR"),
        _successive_rows(6, 2, 2, one[1], 90.0, 90.1, "SWR"),
    )
    table = (
        pd.concat(
            [
                cc.successive_overlap(by_kind["SWR"], by_kind["No SWR"]),
                cc.successive_overlap(by_kind["No SWR"], by_kind["SWR"]),
            ]
        )
        .set_index(["kind", "past_kind", "cell"])
        .sort_index()
    )
    expected = {
        # (kind, past kind): reference, reference pairs, {cell: (pairs, overlap)}
        ("SWR", "SWR"): (0.5, 4, {2: (1, 0.0)}),
        ("SWR", "No SWR"): (0.5 / 3, 3, {0: (1, 0.5)}),
        ("No SWR", "SWR"): (0.5 / 3, 3, {0: (1, 0.5), 2: (1, 0.0)}),
        ("No SWR", "No SWR"): (0.0, 2, {}),
    }
    for (kind, past), (reference, n_reference, pairs) in expected.items():
        part = table.loc[(kind, past)]
        np.testing.assert_allclose(part["reference"], reference)
        assert (part["n_reference_pairs"] == n_reference).all()
        assert part["n_pairs"].sum() == sum(n for n, _ in pairs.values())
        for cell, (n, overlap) in pairs.items():
            assert part.loc[cell, "n_pairs"] == n
            assert part.loc[cell, "overlap"] == pytest.approx(overlap)
            assert part.loc[cell, "difference"] == pytest.approx(overlap - reference)
    with pytest.raises(ValueError, match="cohort's kind"):
        cc.successive_overlap(by_kind["SWR"], by_kind["SWR"])


def test_the_visit_influence_table_holds_every_visit_and_term(unit_rows):
    """One row per visit and term of the design; the visits' rows and events
    are the fit's, and their leverages sum to the fit's edf (the record's)."""
    rng = np.random.default_rng(0)
    p = softmax_shares(unit_rows, _eta(unit_rows)).reshape(-1, N_ARMS)
    rows = unit_rows.assign(**{content_cohort.RESPONSE: _one_hot(p, rng).ravel()})
    sessions = content_cohort.session_rows(rows)
    fit = content_fit.fit_content_series(
        sessions, model="C1", kind="No SWR", settings=SETTINGS, collinearity=False
    )
    (record,) = fit.records
    table = cc.content_checks(fit, sessions).visit_influence
    full = fit.design_of(record).for_sessions(record.session_keys)
    assert set(table["term"]) == set(full.term_columns)
    visits = table[table["term"] == table["term"].iloc[0]]
    assert len(visits) == len(
        rows.drop_duplicates(["session_date", content_cohort.VISIT])
    )
    assert visits["rows"].sum() == record.n_rows
    assert visits["events"].sum() == record.n_events
    assert visits["seconds"].isna().all()
    free = [j for j in full.projected_columns if np.isfinite(record.coef[j])]
    edf = sum(record.edf[t] for t in full.term_columns) + len(free)
    assert visits["leverage"].sum() == pytest.approx(edf, rel=1e-6)
    assert (visits["reason"] == "").all() and np.isfinite(table["shift_se"]).all()
