"""The collinearity gate of the rate series' covariates, on synthetic tables."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from continuum_swr_replay.analysis.event_definition import analysis_exclusions as ax
from continuum_swr_replay.analysis.event_definition.swr_source import (
    swr_epoch_id_of_session,
)
from continuum_swr_replay.analysis.regression.pspline import PSplineBasis
from continuum_swr_replay.analysis.replay_models import series_form as sf
from continuum_swr_replay.analysis.replay_models.rate import models as rate_models
from continuum_swr_replay.analysis.replay_models.rate import (
    visit_covariate_gate as gate,
)
from continuum_swr_replay.analysis.replay_models.rate.visit_covariate_gate import (
    DAY,
    check_in_visit_timing,
    collinearity_gate,
    missing_counts,
    model_curve_bases,
    recording_day_index,
    scale_reference,
)
from continuum_swr_replay.analysis.replay_models.visit_covariates import (
    PORT_BELIEFS,
    PORT_VARIANCES,
    SINCE_WELL_VISIT,
    TRIAL,
    VALUE,
    VISIT_COVARIATES,
    visit_covariates,
)
from tests.analysis.replay_models.test_visit_covariates import (
    _bins,
    _experiences,
    _qvals,
)
from tests.support._swr_inventory_fixtures import (
    use_analysis_only_run,
    write_analysis_only_run,
)
from tests.support._visit_design_session import (
    EXCLUDED,
    SESSION,
    hand_port_experiences,
    hand_stop_table,
)

#: The synthetic curve covariate's basis.
U_BASIS = {"u": lambda x: PSplineBasis(-1.0, 1.0, 6).constrained(x).design}


def _table(seed: int = 0, n_sessions: int = 6, n_visits: int = 300) -> pd.DataFrame:
    """Two animals; ``a`` and ``b`` a planted collinear pair; ``c`` independent
    of them but mostly between sessions; ``d`` a curve of ``u`` that a line
    does not see; ``day`` constant in each session."""
    rng = np.random.default_rng(seed)
    parts = []
    for s in range(n_sessions):
        a = rng.normal(size=n_visits)
        u = rng.uniform(-1, 1, size=n_visits)
        parts.append(
            pd.DataFrame(
                {
                    "animal": "A" if s < n_sessions // 2 else "B",
                    "session_date": f"2020010{s}",
                    "epoch": "02_r1",
                    "well_visit_id": np.arange(n_visits),
                    "a": a,
                    "b": a + 0.1 * rng.normal(size=n_visits),
                    "c": 10.0 * s + 0.3 * rng.normal(size=n_visits),
                    "u": u,
                    "d": u**2 + 0.05 * rng.normal(size=n_visits),
                    "day": float(s),
                }
            )
        )
    return pd.concat(parts, ignore_index=True)


def _row(result, scope, covariate):
    terms = result.terms.set_index(["scope", "covariate"])
    return terms.loc[(scope, covariate)]


def test_the_gate_reports_a_planted_collinear_pair():
    result = collinearity_gate(
        _table(), linear=["a", "b", "c", "d", "day"], curves=U_BASIS
    )
    for scope in ("A", "B", "all"):
        assert _row(result, scope, "a")["r2_linear"] > 0.95
        assert _row(result, scope, "a")["vif_linear"] > 20
        pairs = result.pairs.set_index(["scope", "a", "b"])
        assert pairs.loc[(scope, "a", "b"), "r_within_session"] > 0.95
        assert abs(pairs.loc[(scope, "a", "c"), "r_within_session"]) < 0.1


def test_an_independent_covariate_is_reported_separable():
    result = collinearity_gate(
        _table(), linear=["a", "b", "c", "d", "day"], curves=U_BASIS
    )
    assert _row(result, "all", "c")["r2_linear"] < 0.05
    # Most of c's variance is between sessions; little of a's.
    assert _row(result, "all", "c")["between_session_share"] > 0.99
    assert _row(result, "all", "a")["between_session_share"] < 0.05


def test_a_curve_basis_sees_a_relation_a_line_does_not():
    result = collinearity_gate(
        _table(), linear=["a", "b", "c", "d", "day"], curves=U_BASIS
    )
    d = _row(result, "all", "d")
    assert d["r2_linear"] < 0.05  # d is u squared: no line in u
    assert d["r2_with_curves"] > 0.9
    u = _row(result, "all", "u")
    assert u["curve_worst"] > 0.9
    assert u["curve"]
    assert np.isnan(_row(result, "all", "a")["curve_estimate"])


def test_a_covariate_constant_in_each_session_is_all_between():
    result = collinearity_gate(_table(), linear=["a", "day"], curves={})
    day = _row(result, "all", "day")
    assert day["between_session_share"] == pytest.approx(1.0)
    assert np.isnan(day["r2_linear"])
    assert day["not_measured"]


def test_rows_with_a_missing_covariate_are_counted_not_hidden():
    table = _table()
    table.loc[[0, 1, 2], "a"] = np.nan
    result = collinearity_gate(table, linear=["a", "b"], curves={})
    assert result.counts["all"] == {"n_visits": len(table), "n_missing_any": 3}
    assert _row(result, "all", "a")["n_visits"] == len(table) - 3
    assert _row(result, "A", "a")["n_sessions"] == 3


def test_a_scope_with_no_visit_of_every_covariate_is_skipped_and_counted():
    """An animal none of whose visits has every covariate has no measures:
    its scope is skipped and counted, and the other scopes are measured."""
    table = _table()
    table.loc[table["animal"] == "A", "a"] = np.nan
    result = collinearity_gate(table, linear=["a", "b"], curves={})
    assert set(result.terms["scope"]) == {"B", "all"}
    assert result.counts["A"] == {
        "n_visits": int((table["animal"] == "A").sum()),
        "n_missing_any": int((table["animal"] == "A").sum()),
        "skipped": "no visit has every covariate",
    }
    assert "skipped" not in result.counts["B"]


def test_the_curve_bases_are_the_models():
    """The gate's basis of each curve covariate is the model's: the drift's
    on the visit index, each count's on log(1 + n), clamped and summing to
    zero over the rows."""
    bases = model_curve_bases()
    assert set(bases) == {
        rate_models.TRIAL,
        *rate_models.COUNT_TERMS.values(),
        SINCE_WELL_VISIT,
    }
    del bases[SINCE_WELL_VISIT]  # its count starts at 2: the test below
    x = np.arange(0.0, 150.0)
    for column, basis in bases.items():
        columns = basis(x)
        lo, hi, n = (
            rate_models.DRIFT_BASIS
            if column == rate_models.TRIAL
            else rate_models.COUNT_BASES[column]
        )
        assert columns.shape == (x.size, n - 1)
        np.testing.assert_allclose(columns.sum(axis=0), 0.0, atol=1e-9)
    count = rate_models.SINCE_RULE_CHANGE
    beyond = bases[count](np.array([100.0, 140.0, 0.0, 1.0]))
    np.testing.assert_allclose(beyond[0], beyond[1])  # clamped at 100


def test_the_curve_bases_equal_the_model_terms_bases_by_hand():
    """Each gate basis equals the basis of the model's own ``Smooth`` built
    by hand: the drift's ``DRIFT_BASIS`` on the visit index, a count's
    ``COUNT_BASES`` on ``log(1 + n)``, each clamped and constrained to sum to
    zero over the rows given."""
    from continuum_swr_replay.analysis.regression.pspline import PSplineBasis

    x = np.r_[np.arange(0.0, 150.0), 400.0]
    bases = model_curve_bases()
    lo, hi, n = rate_models.DRIFT_BASIS
    np.testing.assert_allclose(
        bases[rate_models.TRIAL](x),
        PSplineBasis(lo, hi, n).constrained(np.clip(x, lo, hi)).design,
        rtol=0,
        atol=1e-12,
    )
    for column in rate_models.COUNT_TERMS.values():
        lo, hi, n = rate_models.COUNT_BASES[column]
        by_hand = (
            PSplineBasis(np.log1p(lo), np.log1p(hi), n)
            .constrained(np.log1p(np.clip(x, lo, hi)))
            .design
        )
        np.testing.assert_allclose(bases[column](x), by_hand, rtol=0, atol=1e-12)


def test_the_recency_basis_is_on_the_log_count_by_hand():
    """The trials since the well's previous visit on their log, over 0 to
    log 200 with 10 functions, clamped at 200."""
    x = np.r_[np.arange(2.0, 150.0), 200.0, 400.0]
    got = model_curve_bases()[SINCE_WELL_VISIT](x)
    by_hand = (
        PSplineBasis(0.0, np.log(200.0), 10)
        .constrained(np.log(np.clip(x, 1.0, 200.0)))
        .design
    )
    np.testing.assert_allclose(got, by_hand, rtol=0, atol=1e-12)
    np.testing.assert_array_equal(got[-1], got[-2])
    assert (sf.RECENCY_BASIS[1], sf.RECENCY_GRID[-1]) == (np.log(200.0), 200)


def test_recording_day_index_counts_days_within_animal():
    visits = pd.DataFrame(
        {
            "animal": ["x", "x", "x", "y"],
            "session_date": ["20200105", "20200101", "20200105", "20200301"],
        }
    )
    np.testing.assert_array_equal(recording_day_index(visits), [2, 1, 2, 1])
    assert DAY == "recording_day_index"


def test_missing_counts_by_covariate_and_animal():
    a = visit_covariates(_bins(), _experiences(), _qvals())
    b = a.assign(animal="other")
    b[VALUE] = np.nan
    table = missing_counts(pd.concat([a, b], ignore_index=True))
    assert table.loc["rat", VALUE] == 1
    assert table.loc["other", VALUE] == 7
    assert table.loc["rat", "n_visits"] == 7
    assert table.loc["all", VALUE] == 8


def test_the_scale_reference_is_the_pooled_rule():
    visits = visit_covariates(_bins(), _experiences(), _qvals())
    reference = scale_reference(visits)
    for column in VISIT_COVARIATES:
        values = visits[column].dropna()
        assert reference[column]["mean"] == pytest.approx(values.mean())
        assert reference[column]["std"] == pytest.approx(values.std(ddof=0))
        assert reference[column]["support"] == "analyzed_well_visits"
        assert reference[column]["n_reference_rows"] == len(values)
    assert not any(c.endswith("_z") for c in visits)


def test_timing_accepts_the_covariates_and_the_outcome_product_in_a_visit():
    check_in_visit_timing(
        [*VISIT_COVARIATES, TRIAL, f"reward_this_visit:{VALUE}", "reward_this_visit"]
    )


def test_timing_refuses_a_post_outcome_column_on_a_bin_before_the_outcome():
    with pytest.raises(ValueError, match="post-outcome"):
        check_in_visit_timing(["rpe_postoutcome"])
    with pytest.raises(ValueError, match="post-outcome"):
        check_in_visit_timing(["reward_this_visit:rpe_postoutcome"])


# --- the visits the gate reads, on a hand-built session
def test_the_gate_reads_every_covariate_of_the_series_once():
    for product in gate.PRODUCTS.values():
        names = [*gate.LINEAR, product, *gate.CURVES]
        assert len(names) == len(set(names))
        assert set(VISIT_COVARIATES) <= set(names)
    assert {gate.OUTCOME, DAY, *rate_models.PAST_OUTCOME_COLUMNS} <= set(gate.LINEAR)
    assert set(gate.CURVES) == {
        "visit_index",
        "trials_since_block_change",
        "visits_since_patch_entry",
        "trials_since_previous_visit_to_well",
    }
    assert gate.PRODUCTS["model"] == rate_models.REW_X_VALUE


def test_the_series_covariates_pass_the_in_visit_timing_check():
    check_in_visit_timing([c for c in gate.LINEAR if c in VISIT_COVARIATES])
    check_in_visit_timing(list(gate.CURVES))


def _hand_qvals() -> pd.DataFrame:
    """The hand-built session's stops in two trials: the stops of visit 0
    (well 1) in trial 0, those of visit 1 (well 2) in trial 1."""
    return pd.DataFrame(
        {
            "stop_id": [100, 101, 102, 104],
            "trial_number_by_epoch": [0, 0, 0, 1],
            "chosen_arm": [1, 1, 1, 2],
            "trial_reward": [0, 0, 0, 1],
            VALUE: [0.4, 0.4, 0.4, 0.7],
            "reward_belief_variance_chosen_arm_preoutcome": [0.05] * 3 + [0.03],
            "trials_since_block_change": [0, 0, 0, 1],
            **dict.fromkeys(PORT_BELIEFS, 0.5),
            **dict.fromkeys(PORT_VARIANCES, 0.05),
        }
    )


def test_session_visits_on_a_hand_built_session():
    """From the stops to one row per visit, with the model's outcome columns
    at the visit's first bin and the products of the outcome and the value."""
    stops = hand_stop_table().astype(dict.fromkeys(SESSION, str))
    visits, counts = gate.session_visits(
        stops,
        _hand_qvals(),
        EXCLUDED,
        experiences_of=lambda key: hand_port_experiences(),
    )
    assert visits["well_visit_id"].tolist() == [0, 1]
    np.testing.assert_array_equal(visits[gate.OUTCOME], [0.0, 1.0])
    np.testing.assert_array_equal(
        visits[rate_models.PAST_OUTCOME_COLUMNS[0]], [0.0, -0.5]
    )
    np.testing.assert_array_equal(visits[rate_models.TRIAL], [0.0, 1.0])
    np.testing.assert_allclose(visits[VALUE], [0.4, 0.7])
    assert counts[0]["n_visits"] == 2
    out = gate.add_products(visits)
    np.testing.assert_allclose(out[gate.OUTCOME_X_VALUE], [0.0, 0.7])
    np.testing.assert_allclose(out[gate.OUTCOME_X_VALUE_CENTERED], [0.0, 0.15])
    np.testing.assert_array_equal(out[DAY], [1, 1])


def test_a_visit_an_active_interval_covers_is_not_read(tmp_path, monkeypatch):
    """While a run of analysis-only intervals is pinned, the visits are those
    of the rate rows: one an active reason covers whole is left out."""
    stops = hand_stop_table().astype(dict.fromkeys(SESSION, str))
    visit = hand_port_experiences().iloc[1]
    interval = (
        float(visit["arrival_time"]) - 0.05,
        float(visit["departure_time"]) + 0.05,
        ax.DEFAULT_ACTIVE_REASONS[0],
    )
    key = tuple(str(SESSION[k]) for k in ("animal", "session_date", "epoch"))
    run = write_analysis_only_run(tmp_path, {swr_epoch_id_of_session(*key): [interval]})
    use_analysis_only_run(monkeypatch, run)
    visits, _ = gate.session_visits(
        stops,
        _hand_qvals(),
        EXCLUDED,
        experiences_of=lambda key: hand_port_experiences(),
    )
    assert visits["well_visit_id"].tolist() == [0]


def test_each_session_counts_its_excluded_intervals():
    """A session absent from the excluded-time table has no excluded time (the
    table has no row for a session without artifacts); each session's counts
    say how many intervals it took, so the sessions with none are counted."""
    stops = hand_stop_table().astype(dict.fromkeys(SESSION, str))
    for excluded, expected in ((EXCLUDED, 1), (EXCLUDED.iloc[:0], 0)):
        _, counts = gate.session_visits(
            stops,
            _hand_qvals(),
            excluded,
            experiences_of=lambda key: hand_port_experiences(),
        )
        assert counts[0]["n_excluded_intervals"] == expected


def test_an_excluded_session_that_matches_no_stop_session_is_refused():
    """An excluded-time key that is no session of the stop table (here a date
    of another dtype) would leave its session with no excluded time: refused."""
    stops = hand_stop_table().astype(dict.fromkeys(SESSION, str))
    excluded = EXCLUDED.assign(session_date=int(SESSION["session_date"]))
    with pytest.raises(ValueError, match="no session of the stop table"):
        gate.session_visits(
            stops,
            _hand_qvals(),
            excluded,
            experiences_of=lambda key: hand_port_experiences(),
        )
