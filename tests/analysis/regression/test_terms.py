"""Model terms, the design they build, standardization and the design check."""

from __future__ import annotations

import re

import numpy as np
import pandas as pd
import pyarrow as pa
import pytest

from continuum_swr_replay.analysis.regression.constants import (
    LOG_PENALTY_BOUNDS,
    check_log_penalty,
)
from continuum_swr_replay.analysis.regression.contrasts import evaluate_contrast
from continuum_swr_replay.analysis.regression.likelihoods import (
    Bernoulli,
    GroupedSoftmax,
    Poisson,
)
from continuum_swr_replay.analysis.regression.pspline import PSplineBasis
from continuum_swr_replay.analysis.regression.reml import (
    PenaltyBlock,
    SessionData,
    fit_at_penalties,
)
from continuum_swr_replay.analysis.regression.terms import (
    INTERCEPT,
    SMALLEST_COLUMN_SIZE,
    Category,
    DesignTerm,
    LinearFunctional,
    Offset,
    Slope,
    Smooth,
    SmoothSum,
    _refuse_small,
    _small_terms,
    build_design,
    copy_name,
    design_names,
    log_penalty_from_prior_sd,
    standardization,
    term_name,
    with_penalty,
)

from .conftest import N_LAGS, ROLE, ROLES, draw_response

LAGS = tuple(range(1, N_LAGS + 1))
LAG_COLUMNS = tuple(f"lag_{lag}" for lag in LAGS)


def _rate_terms(penalty: float | str = 2.0) -> list:
    return [
        Smooth("time_since_s", 0.0, 20.0, 12, penalty),
        Slope("last_rewarded", "none"),
        Slope("x", "none"),
        LinearFunctional(LAG_COLUMNS, LAGS, 0.0, float(np.log(10)), 8, penalty),
        Offset("exposure"),
    ]


def _content_terms() -> list:
    return [
        ROLE,
        Slope(
            "reward_fraction", "none", by=ROLE, levels=("current", "previous", "other")
        ),
        Smooth("clock_s", 0.0, 20.0, 8, 4.0, by=ROLE, levels=("current",)),
    ]


def test_smooth_penalty_is_required() -> None:
    """A smooth takes its penalty as given: no default, ``"none"`` or a log
    penalty in the bounds."""
    with pytest.raises(TypeError):
        Smooth("x", 0.0, 1.0, 8)  # type: ignore[call-arg]
    with pytest.raises(ValueError, match="penalty"):
        Smooth("x", 0.0, 1.0, 8, "reml")
    with pytest.raises(ValueError, match="outside the bounds"):
        Smooth("x", 0.0, 1.0, 8, 50.0)


def test_simple_term_penalty_is_required() -> None:
    """A slope and a category take their penalty as a smooth does: no
    default, ``"none"`` or a log penalty in the bounds."""
    with pytest.raises(TypeError):
        Slope("x")  # type: ignore[call-arg]
    with pytest.raises(TypeError):
        Category("g", ("a", "b"), reference="a")  # type: ignore[call-arg]
    for bad in ("reml", True):
        with pytest.raises(ValueError, match="penalty"):
            Slope("x", bad)
        with pytest.raises(ValueError, match="penalty"):
            Category("g", ("a", "b"), reference="a", penalty=bad)
    with pytest.raises(ValueError, match="outside the bounds"):
        Slope("x", -11.0)


def test_one_check_of_a_log_penalty() -> None:
    """Every log penalty given to the fitter passes one check: a real number,
    not a bool, finite and inside the bounds (the bounds themselves pass)."""
    lo, hi = LOG_PENALTY_BOUNDS
    for good in (lo, hi, 0, np.float64(1.5), np.int64(2)):
        assert check_log_penalty(good, "p") == float(good)
    for bad in (lo - 1e-9, hi + 1.0, np.nan, np.inf, True, "1", None):
        with pytest.raises(ValueError, match=r"^p .* outside the bounds"):
            check_log_penalty(bad, "p")


def test_prior_sd_and_log_penalty() -> None:
    """A Normal prior of SD ``s`` on a coefficient is the log penalty
    ``log(1 / s**2)``, and back; an SD that is not positive and finite is
    refused."""
    for sd in (0.5, 1.0, 2.0, 4.0):
        rho = log_penalty_from_prior_sd(sd)
        assert rho == pytest.approx(np.log(1.0 / sd**2), abs=1e-15)
        assert np.exp(-0.5 * rho) == pytest.approx(sd, rel=1e-15)
    assert log_penalty_from_prior_sd(1.0) == 0.0
    for bad in (0.0, -1.0, np.inf, np.nan):
        with pytest.raises(ValueError, match="prior SD"):
            log_penalty_from_prior_sd(bad)


def test_penalized_simple_terms_get_identity_blocks(content_sessions) -> None:
    """A penalized slope, a penalized slope by a category (one block per
    level) and a penalized category (one block per coded level) each get the
    identity on their own column at their log penalty, in column order; an
    unpenalized simple term has no block; the record names every term's
    penalty."""
    pooled = pd.concat(content_sessions.values(), ignore_index=True)
    pooled["noise"] = np.random.default_rng(0).normal(size=len(pooled))
    role = Category("role", ROLES, reference="other", penalty=-1.0)
    design = build_design(
        [
            role,
            Slope("reward_fraction", -2.0, by=role, levels=("current", "previous")),
            Slope("clock_s", 0.5),
            Slope("noise", "none"),
            Smooth("clock_s", 0.0, 20.0, 8, 4.0, by=role, levels=("current",)),
        ],
        pooled,
        intercept=False,
    )
    penalized = [
        "role[current]",
        "role[previous]",
        "role[trunk]",
        "reward_fraction:role=current",
        "reward_fraction:role=previous",
        "clock_s",
    ]
    assert [t.name for t in design.terms if t.block is not None] == [
        *penalized,
        "s(clock_s):role=current",
    ]
    assert design.by_name["noise"].block is None
    for k, name in enumerate(penalized):
        block = design.blocks[design.by_name[name].block]
        assert design.by_name[name].block == k
        np.testing.assert_array_equal(block.columns, design.by_name[name].columns)
        np.testing.assert_array_equal(block.S, np.eye(1))
    np.testing.assert_array_equal(
        design.log_penalties, [-1.0, -1.0, -1.0, -2.0, -2.0, 0.5, 4.0]
    )
    assert design.log_penalty_record() == {
        "role": {"set": "fixed", "log_penalty": -1.0},
        "reward_fraction:role=current": {"set": "fixed", "log_penalty": -2.0},
        "reward_fraction:role=previous": {"set": "fixed", "log_penalty": -2.0},
        "clock_s": {"set": "fixed", "log_penalty": 0.5},
        "noise": {"set": "none", "log_penalty": None},
        "s(clock_s):role=current": {"set": "fixed", "log_penalty": 4.0},
    }


def test_the_penalty_acts_in_the_reported_unit(content_sessions) -> None:
    """A penalized continuous slope reads its covariate per pooled SD, so the
    penalty is on the coefficient per SD: the covariate given in units 1000
    times larger builds the same columns, to rounding."""
    pooled = pd.concat(content_sessions.values(), ignore_index=True)
    terms = [
        Slope("clock_s", 0.0),
        Slope("clock_s", 0.0, by=ROLE, levels=("current",)),
    ]
    X, _ = build_design(terms, pooled, intercept=False).session(pooled)
    big = pooled.assign(clock_s=pooled["clock_s"] * 1000.0)
    X_big, _ = build_design(terms, big, intercept=False).session(big)
    np.testing.assert_allclose(X_big, X, rtol=1e-12, atol=1e-13)
    clock = pooled["clock_s"].to_numpy()
    np.testing.assert_allclose(X[:, 0], clock / np.std(clock), rtol=1e-14)


def test_fixed_knots_and_pooled_constraint(rate_sessions) -> None:
    """Two sessions with different ranges get the same knots and the same
    constraint (computed once on the pooled rows), and a session's curve equals
    the pooled design's curve at the same coefficients."""
    frames = list(rate_sessions.values())
    short = frames[0][frames[0]["time_since_s"] < 1.0].reset_index(drop=True)
    long = frames[1]
    pooled = pd.concat([short, long], ignore_index=True)
    design = build_design(
        [Smooth("time_since_s", 0.0, 20.0, 12, 2.0)], pooled, intercept=True
    )

    basis = PSplineBasis(0.0, 20.0, 12)
    Z = basis.constrained(pooled["time_since_s"].to_numpy()).constraint
    record = design.basis_record()["s(time_since_s)"]
    np.testing.assert_array_equal(record["knots"], basis.knots)
    np.testing.assert_array_equal(record["constraint"], Z)
    # The constraint is the pooled one, not either session's.
    alone = basis.constrained(short["time_since_s"].to_numpy()).constraint
    assert not np.allclose(np.abs(alone), np.abs(Z))

    beta = np.random.default_rng(0).normal(size=12)
    X_pooled, _ = design.session(pooled)
    X_short, _ = design.session(short)
    X_long, _ = design.session(long)
    np.testing.assert_allclose(
        X_short @ beta, (X_pooled @ beta)[: len(short)], atol=1e-14
    )
    np.testing.assert_allclose(
        X_long @ beta, (X_pooled @ beta)[len(short) :], atol=1e-14
    )
    np.testing.assert_allclose(X_short[:, 1:], basis.design(short["time_since_s"]) @ Z)


def test_clamp_beyond_range(rate_sessions) -> None:
    """A value above ``hi`` gives the basis row at ``hi``, below ``lo`` the row
    at ``lo``."""
    pooled = next(iter(rate_sessions.values()))
    design = build_design(
        [Smooth("time_since_s", 0.0, 3.0, 8, "none")], pooled, intercept=False
    )
    rows = pd.DataFrame({"time_since_s": [3.0, 7.5, 0.0, -1.0]})
    X, offset = design.session(rows)
    assert offset is None
    # Rows of one matrix product: equal but for the last digit on a machine
    # whose kernel treats rows differently by their place (the basis rows
    # themselves are equal bit for bit, test_pspline).
    np.testing.assert_allclose(X[1], X[0], rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(X[3], X[2], rtol=1e-12, atol=1e-14)
    assert design.blocks == ()


def test_linear_functional_matches_explicit_sum(rate_sessions) -> None:
    """Model D's column ``b`` is ``sum_l B_b(log l) r_l``, summed by a loop."""
    rows = next(iter(rate_sessions.values())).iloc[:50].reset_index(drop=True)
    term = LinearFunctional(LAG_COLUMNS, LAGS, 0.0, float(np.log(10)), 8, 1.0)
    design = build_design([term], rows, intercept=False)
    X, _ = design.session(rows)
    basis = PSplineBasis(0.0, float(np.log(10)), 8)
    expected = np.zeros((len(rows), 8))
    for i in range(len(rows)):
        for b in range(8):
            for lag, column in zip(LAGS, LAG_COLUMNS, strict=True):
                at = basis.design(np.array([np.log(lag)]))[0, b]
                expected[i, b] += at * rows.loc[i, column]
    np.testing.assert_allclose(X, expected, atol=1e-14)
    (block,) = design.blocks
    np.testing.assert_array_equal(block.columns, np.arange(8))
    np.testing.assert_array_equal(design.log_penalties, [1.0])
    assert design.basis_record()["lf(lag_1..lag_10)"]["constraint"] is None


def _lists(values: list[list[float] | None]) -> pd.Series:
    """A column of lists of floats (``pyarrow``), None a missing row."""
    return pd.Series(
        pd.arrays.ArrowExtensionArray(pa.array(values, type=pa.list_(pa.float64())))
    )


def test_a_smooth_sum_is_the_sum_of_the_basis_over_each_rows_values() -> None:
    """Column ``b`` of a smooth sum is ``sum_x B_b(x)`` over the row's values:
    zero for a row with none, the basis row for one value, the sum of the two
    basis rows for two, the range's ends included; a missing list is a
    missing row. There is no constraint; the penalty is the difference
    penalty of the basis."""
    values = [[], [0.3], [1.7], [0.3, 1.7], [0.0, 2.0], None]
    rows = pd.DataFrame({"h": _lists(values), "exposure": 1.0})
    term = SmoothSum("h", 0.0, 2.0, 7, 1.5)
    design = build_design([term, Offset("exposure")], rows, intercept=False)
    built = design.build(rows)
    X = built.X
    basis = PSplineBasis(0.0, 2.0, 7)
    np.testing.assert_array_equal(X[0], np.zeros(7))
    np.testing.assert_allclose(X[1], basis.design(np.array([0.3]))[0], atol=1e-15)
    np.testing.assert_allclose(X[3], X[1] + X[2], atol=1e-15)
    np.testing.assert_allclose(X[4], basis.design(np.array([0.0, 2.0])).sum(axis=0))
    np.testing.assert_array_equal(built.missing, [False] * 5 + [True])
    assert design.columns == ("h", "exposure")
    assert design.coef_names == tuple(f"lf(h).{b}" for b in range(7))
    (term_built,) = design.terms
    assert term_built.kind == "lag" and term_built.name == "lf(h)"
    (block,) = design.blocks
    np.testing.assert_array_equal(block.S, basis.penalty())
    np.testing.assert_array_equal(design.log_penalties, [1.5])
    record = design.basis_record()["lf(h)"]
    assert record["kind"] == "smooth_sum" and record["constraint"] is None
    assert record["clamp"] is False and record["zero_at"] is None
    # a subset of the rows (a sliced column) gives the subset's rows
    part = rows.iloc[2:5].reset_index(drop=True)
    np.testing.assert_allclose(design.build(part).X, X[2:5], atol=1e-15)


def test_a_smooth_sum_needs_a_column_of_lists() -> None:
    rows = pd.DataFrame({"h": [0.1, 0.2]})
    with pytest.raises(ValueError, match="lists"):
        build_design([SmoothSum("h", 0.0, 1.0, 5, 1.0)], rows, intercept=False)


@pytest.mark.parametrize("value", [-1e-9, 2.0 + 1e-9, 9.0])
def test_a_smooth_sum_refuses_a_value_outside_its_range(value) -> None:
    """A value outside ``[lo, hi]`` is refused, not clamped."""
    rows = pd.DataFrame({"h": _lists([[0.5], [value]])})
    with pytest.raises(ValueError, match="outside the smooth sum's range"):
        build_design([SmoothSum("h", 0.0, 2.0, 7, 1.0)], rows, intercept=False)


def test_a_smooth_sum_held_at_zero_at_a_point() -> None:
    """With ``zero_at`` the curve is zero there for every coefficient vector:
    the constraint is absorbed (one column fewer, ``B Z`` and ``Z' P Z``), and
    the penalty keeps one free direction, the straight line through zero at
    that point. A row's columns are still the sum over its values."""
    rows = pd.DataFrame({"h": _lists([[], [0.3], [1.7], [0.3, 1.7], [2.0]])})
    term = SmoothSum("h", 0.0, 2.0, 9, 1.0, zero_at=2.0)
    design = build_design([term], rows, intercept=False)
    X = design.build(rows).X
    assert X.shape == (5, 8)
    np.testing.assert_allclose(X[3], X[1] + X[2], atol=1e-14)
    np.testing.assert_allclose(X[4], 0.0, atol=1e-14)  # f(2) = 0 for any beta
    (block,) = design.blocks
    assert block.rank == 8 - 1  # one free direction
    (null,) = block.null_space.T
    # the free direction is a straight line in the original coefficients,
    # through zero at the point
    record = design.basis_record()["lf(h)"]
    Z = np.asarray(record["constraint"])
    line = Z @ null
    np.testing.assert_allclose(np.diff(line, 2), 0.0, atol=1e-12)
    basis = PSplineBasis(0.0, 2.0, 9)
    assert basis.design(np.array([2.0]))[0] @ line == pytest.approx(0.0, abs=1e-12)
    assert record["zero_at"] == 2.0
    with pytest.raises(ValueError, match="zero_at"):
        SmoothSum("h", 0.0, 2.0, 9, 1.0, zero_at=3.0)


def test_standardization_ddof0_and_centering(content_sessions) -> None:
    """The pooled SD has ``ddof = 0``; a slope in an interaction is centered at
    the pooled mean of the rows it reads, a slope alone is not, and a 0/1
    column is neither centered nor scaled."""
    values = np.array([0.0, 1.0, 3.0, 4.0])
    scale = standardization(values)
    assert scale.sd == pytest.approx(np.std(values, ddof=0))
    assert scale.reference == pytest.approx(2.0)
    assert standardization(np.array([0.0, 1.0, 1.0])) is None

    pooled = pd.concat(content_sessions.values(), ignore_index=True)
    design = build_design(_content_terms(), pooled, intercept=False)
    leaf = pooled["role"] != "trunk"
    fraction = pooled.loc[leaf, "reward_fraction"].to_numpy()
    record = design.standardization_record()
    assert record == {
        "reward_fraction": {
            "sd": pytest.approx(np.std(fraction, ddof=0)),
            "ddof": 0,
            "reference": pytest.approx(np.mean(fraction)),
            "centered": [
                "reward_fraction:role=current",
                "reward_fraction:role=previous",
                "reward_fraction:role=other",
            ],
        }
    }
    X, _ = design.session(pooled)
    j = design.coef_names.index("reward_fraction:role=current")
    current = (pooled["role"] == "current").to_numpy()
    expected = (pooled["reward_fraction"] - fraction.mean()) / np.std(fraction)
    np.testing.assert_allclose(X[current, j], expected[current])
    assert np.all(X[~current, j] == 0.0)

    rate = pd.concat([pd.DataFrame({"r": [0.0, 1.0, 1.0, 0.0], "x": values})])
    by = Category("r", (0.0, 1.0), reference=0.0, penalty="none")
    built = build_design(
        [Slope("r", "none"), Slope("x", "none", by=by)], rate, intercept=True
    )
    assert built.coef_names == ("(Intercept)", "r", "x:r=0.0", "x:r=1.0")
    X, _ = built.session(rate)
    np.testing.assert_array_equal(X[:, 1], rate["r"])  # 0/1: as it is


def test_one_scale_per_covariate_across_its_terms(content_sessions) -> None:
    """Two slopes on one covariate (one per group of roles; or one alone and
    one by a role) share one SD and one reference, computed over the pooled
    rows of every level any of them reads; only the slopes by a category are
    centered, and the record names them."""
    pooled = pd.concat(content_sessions.values(), ignore_index=True)
    pooled.loc[pooled["role"] == "previous", "reward_fraction"] *= 0.3
    design = build_design(
        [
            ROLE,
            Slope("reward_fraction", "none", by=ROLE, levels=("current",)),
            Slope("reward_fraction", "none", by=ROLE, levels=("previous", "other")),
        ],
        pooled,
        intercept=False,
    )
    leaf = pooled.loc[pooled["role"] != "trunk", "reward_fraction"]
    (record,) = design.standardization_record().values()
    assert record["sd"] == pytest.approx(np.std(leaf, ddof=0))
    assert record["reference"] == pytest.approx(np.mean(leaf))
    X, _ = design.session(pooled)
    for level in ("current", "previous"):
        rows = (pooled["role"] == level).to_numpy()
        j = design.coef_names.index(f"reward_fraction:role={level}")
        expected = (pooled.loc[rows, "reward_fraction"] - leaf.mean()) / np.std(leaf)
        np.testing.assert_allclose(X[rows, j], expected)

    both = build_design(
        [
            ROLE,
            Slope("clock_s", "none"),
            Slope("clock_s", "none", by=ROLE, levels=("current",)),
        ],
        pooled,
        intercept=False,
    )
    clock = pooled["clock_s"]
    record = both.standardization_record()["clock_s"]
    assert record["sd"] == pytest.approx(np.std(clock, ddof=0))
    assert record["centered"] == ["clock_s:role=current"]
    X, _ = both.session(pooled)
    np.testing.assert_allclose(
        X[:, both.coef_names.index("clock_s")], clock / np.std(clock)
    )


def test_an_uncoded_level_has_no_column_and_stays_a_level_for_a_by(
    content_sessions,
) -> None:
    """A level declared ``uncoded`` has no column in its category's term (its
    rows are at the reference there); the other names are as before, and a
    term by the category can still be fitted for it."""
    pooled = pd.concat(content_sessions.values(), ignore_index=True)
    role = Category(
        "role", ROLES, reference="other", penalty="none", uncoded=("trunk",)
    )
    trunk_slope = Slope("clock_s", "none", by=role, levels=("trunk",))
    coded = build_design([ROLE, Slope("clock_s", "none", by=ROLE, levels=("trunk",))],
                         pooled, intercept=False)  # fmt: skip
    design = build_design([role, trunk_slope], pooled, intercept=False)
    assert design.coef_names == tuple(n for n in coded.coef_names if n != "role[trunk]")
    assert design.coef_names == (
        "role[current]",
        "role[previous]",
        "clock_s:role=trunk",
    )
    assert design.categories == (role,)
    X, _ = design.session(pooled)
    trunk = (pooled["role"] == "trunk").to_numpy()
    assert np.all(X[trunk][:, :2] == 0.0)
    slope = X[:, design.coef_names.index("clock_s:role=trunk")]
    assert np.all(slope[~trunk] == 0.0) and np.any(slope[trunk] != 0.0)
    assert design.by_name["clock_s:role=trunk"].level == ("role", "trunk")
    # With the default, nothing is uncoded.
    assert ROLE.uncoded == ()


@pytest.mark.parametrize(
    ("uncoded", "message"),
    [
        (("next",), "not among the levels"),
        (("other",), "the reference"),
        (("trunk", "trunk"), "repeat"),
        (("current", "previous", "trunk"), "no coded level"),
    ],
)
def test_uncoded_levels_are_checked(uncoded, message) -> None:
    with pytest.raises(ValueError, match=message):
        Category("role", ROLES, reference="other", penalty="none", uncoded=uncoded)


def test_category_and_by_terms(content_sessions) -> None:
    """A category has one column per level but the reference; a term by a
    category is zero off its levels, whose values it does not read (the
    trunk's missing reward fraction); a value outside the levels is refused."""
    pooled = pd.concat(content_sessions.values(), ignore_index=True)
    design = build_design(_content_terms(), pooled, intercept=False)
    assert design.coef_names[:3] == ("role[current]", "role[previous]", "role[trunk]")
    assert [t.level for t in design.terms[:3]] == [
        ("role", "current"),
        ("role", "previous"),
        ("role", "trunk"),
    ]
    assert [t.kind for t in design.terms[:4]] == ["level", "level", "level", "slope"]
    assert design.terms[3].level == ("role", "current")
    # The terms fitted for a level leave a session with it.
    assert design.by_name["role[current]"].dependents == (
        "reward_fraction:role=current",
        "s(clock_s):role=current",
    )
    assert design.by_name["role[trunk]"].dependents == ()
    assert not design.missing_rows(pooled).any()
    X, _ = design.session(pooled)
    smooth = design.term_columns["s(clock_s):role=current"]
    assert np.all(X[(pooled["role"] != "current").to_numpy()][:, smooth] == 0.0)
    (block,) = design.blocks
    np.testing.assert_array_equal(block.columns, smooth)

    bad = pooled.copy()
    bad.loc[0, "role"] = "unknown"
    with pytest.raises(ValueError, match="values outside the levels"):
        design.session(bad)


def test_missing_values_are_found_and_refused(rate_sessions) -> None:
    """A row with a value the design reads missing (or an exposure that is not
    positive) is found by ``missing_rows`` and refused by ``session``."""
    rows = next(iter(rate_sessions.values())).copy()
    design = build_design(_rate_terms(), rows, intercept=True)
    rows.loc[3, "lag_4"] = np.nan
    rows.loc[5, "exposure"] = 0.0
    np.testing.assert_array_equal(np.flatnonzero(design.missing_rows(rows)), [3, 5])
    with pytest.raises(ValueError, match="2 rows with missing values"):
        design.session(rows)


def _scaled_session(family: str, scale: float) -> tuple[object, SessionData, list]:
    """A simulated session of 600 rows (an intercept, three N(0,1) columns, a
    P-spline of 7 columns) with its first N(0,1) column multiplied by
    ``scale``."""
    rng = np.random.default_rng(0)
    n = 600
    x = rng.normal(size=(n, 3))
    smooth = PSplineBasis(0.0, 10.0, 8).constrained(rng.uniform(0.0, 10.0, n))
    X = np.column_stack([np.ones(n), x, smooth.design])
    beta = np.r_[-0.5, 0.8, -0.6, 0.4, 0.3 * rng.normal(size=7)]
    if family == "softmax":
        X, beta = X[:, 1:], beta[1:]
        groups = np.repeat(np.arange(n // 4), 4)
        y = draw_response(rng, "counts", X @ beta, total=5)
        lik, aux, column = GroupedSoftmax(), groups, 0
    elif family == "poisson":
        offset = np.log(rng.uniform(0.5, 2.0, n))
        y = draw_response(rng, "poisson", X @ beta + offset)
        lik, aux, column = Poisson(), offset, 1
    else:
        y = draw_response(rng, "bernoulli", X @ beta)
        lik, aux, column = Bernoulli(), None, 1
    X = X.copy()
    X[:, column] *= scale
    block = PenaltyBlock(np.arange(X.shape[1] - 7, X.shape[1]), smooth.penalty)
    return lik, SessionData(X, y, aux), [block]


@pytest.mark.parametrize("family", ["poisson", "bernoulli", "softmax"])
def test_tiny_column_is_refused(family: str) -> None:
    """A column multiplied by 1e-4 makes the fit end at the step limit, and the
    design check refuses it, naming it; multiplied by 1e-2 it is accepted and
    the fit converges."""
    lik, tiny, blocks = _scaled_session(family, 1e-4)
    with pytest.raises(ValueError, match="step limit reached"):
        fit_at_penalties(lik, [tiny], blocks, [2.0])
    p = tiny.X.shape[1]
    terms = [DesignTerm(f"c{j}", f"c{j}", "slope", np.array([j])) for j in range(p - 7)]
    terms.append(DesignTerm("smooth", "smooth", "smooth", np.arange(p - 7, p)))
    column = 0 if family == "softmax" else 1
    with pytest.raises(ValueError, match=re.escape(f"c{column} (")):
        _refuse_small(_small_terms(tiny.X, terms))

    lik, small, blocks = _scaled_session(family, 1e-2)
    _refuse_small(_small_terms(small.X, terms))
    assert fit_at_penalties(lik, [small], blocks, [2.0]).sessions[0].fit.converged
    # A column zero on every row is left to the support rule, not refused.
    zero = np.column_stack([small.X, np.zeros(len(small.y))])
    _refuse_small(
        _small_terms(zero, [*terms, DesignTerm("z", "z", "slope", np.array([p]))])
    )


def test_a_smooth_is_measured_as_one_term(rate_sessions) -> None:
    """In a session that covers a small part of a smooth's range one of its
    columns is below the threshold, but the term is not: the check measures
    the smooth's columns together, and refuses the term only when all are
    small."""
    frames = list(rate_sessions.values())
    short = frames[0][frames[0]["time_since_s"] < 1.0].reset_index(drop=True)
    pooled = pd.concat([short, frames[1]], ignore_index=True)
    design = build_design(
        [Smooth("time_since_s", 0.0, 20.0, 12, 2.0)], pooled, intercept=True
    )
    X, _ = design.session(short)
    assert np.max(np.abs(X[:, 1:]), axis=0).min() < SMALLEST_COLUMN_SIZE
    assert design.small_terms(X) == {}
    assert list(design.small_terms(X * 1e-3)) == ["s(time_since_s)"]
    with pytest.raises(ValueError, match=re.escape("s(time_since_s) (")):
        _refuse_small(design.small_terms(X * 1e-3))


def test_every_built_column_passes_the_design_check(
    rate_sessions, content_sessions
) -> None:
    """Every column the terms build (0/1 terms, pooled-SD slopes, constrained
    spline columns, model D's functional, a smooth by a category) is at least
    ``SMALLEST_COLUMN_SIZE`` in every synthetic session (or zero)."""
    for sessions, terms, intercept in (
        (rate_sessions, _rate_terms(), True),
        (content_sessions, _content_terms(), False),
    ):
        pooled = pd.concat(sessions.values(), ignore_index=True)
        design = build_design(terms, pooled, intercept=intercept)
        for rows in sessions.values():
            X, _ = design.session(rows)
            size = np.max(np.abs(X), axis=0)
            for term in design.terms:
                largest = size[term.columns].max()
                assert largest == 0.0 or largest >= SMALLEST_COLUMN_SIZE, term.name


def test_a_missing_category_value_is_a_missing_row(content_sessions) -> None:
    """A category value that is missing (None or NaN) makes its row missing,
    for the category's own columns and for the terms by it; a value outside
    the levels is still refused."""
    pooled = pd.concat(content_sessions.values(), ignore_index=True)
    design = build_design(_content_terms(), pooled, intercept=False)
    rows = next(iter(content_sessions.values())).copy()
    rows["role"] = rows["role"].astype(object)
    rows.loc[0, "role"] = None
    rows.loc[5, "role"] = np.nan
    np.testing.assert_array_equal(np.flatnonzero(design.missing_rows(rows)), [0, 5])
    by_only = build_design(
        [Slope("clock_s", "none", by=ROLE)],
        pooled,
        intercept=False,
    )
    np.testing.assert_array_equal(np.flatnonzero(by_only.missing_rows(rows)), [0, 5])
    rows.loc[1, "role"] = "unknown"
    with pytest.raises(ValueError, match="values outside the levels"):
        design.missing_rows(rows)


def test_a_column_too_small_on_the_pooled_rows_is_refused_at_construction(
    rate_sessions,
) -> None:
    """A term whose columns are all below the threshold on the pooled rows is
    the caller's error (a units problem): building the design raises, naming
    the term; in one session the same is left to the support rule."""
    pooled = pd.concat(rate_sessions.values(), ignore_index=True)
    tiny = pooled.assign(**{c: pooled[c] * 1e-4 for c in LAG_COLUMNS})
    term = LinearFunctional(LAG_COLUMNS, LAGS, 0.0, float(np.log(10)), 8, 1.0)
    with pytest.raises(ValueError, match=re.escape("lf(lag_1..lag_10) (")):
        build_design([term], tiny, intercept=True)
    # A missing value in one pooled row does not hide the check: it is made
    # on the rows that are not missing.
    tiny.loc[0, "lag_3"] = np.nan
    with pytest.raises(ValueError, match=re.escape("lf(lag_1..lag_10) (")):
        build_design([term], tiny, intercept=True)
    design = build_design([term], pooled, intercept=True)
    X, _ = design.session(tiny.iloc[1:101])
    assert np.abs(X[:, 1:]).max() < SMALLEST_COLUMN_SIZE
    assert design.small_terms(X) == {
        "lf(lag_1..lag_10)": pytest.approx(np.abs(X[:, 1:]).max())
    }


def test_a_missing_level_is_not_the_reference(content_sessions) -> None:
    """A category with no term by it: a missing value makes its row missing
    (NaN in the level columns), not a row of the reference level (zeros)."""
    pooled = pd.concat(content_sessions.values(), ignore_index=True)
    design = build_design(
        [ROLE, Slope("clock_s", "none")],
        pooled,
        intercept=False,
    )
    rows = next(iter(content_sessions.values())).copy()
    rows["role"] = rows["role"].astype(object)
    rows.loc[2, "role"] = None
    np.testing.assert_array_equal(np.flatnonzero(design.missing_rows(rows)), [2])
    X = design.build(rows).X
    assert np.isnan(X[2, :3]).all()


def test_a_slope_is_measured_after_its_standardization(rate_sessions) -> None:
    """A slope's units do not reach the design: its raw values scaled by 1e-6
    build, and give the same standardized column (to rounding). A
    standardized slope is still measured, because it can be small on the
    pooled rows that are not missing: when it shares its scale with a slope
    of the covariate on another level, and when its spread lies on rows
    missing for another term. Both are refused, naming the term."""
    pooled = pd.concat(rate_sessions.values(), ignore_index=True)
    by = Category("last_rewarded", (0.0, 1.0), reference=0.0, penalty="none")
    for terms in ([Slope("x", "none")], [by, Slope("x", "none", by=by)]):
        tiny = pooled.assign(x=pooled["x"] * 1e-6)
        X, _ = build_design(terms, pooled, intercept=True).session(pooled)
        X_tiny, _ = build_design(terms, tiny, intercept=True).session(tiny)
        np.testing.assert_allclose(X_tiny, X, rtol=1e-12, atol=1e-15)

    rng = np.random.default_rng(0)
    level = np.where(np.arange(400) < 200, "a", "b")
    spread = 5.0 + 100.0 * np.where(np.arange(400) % 2 == 0, 1.0, -1.0)
    x = np.where(level == "a", 5.0 + 1e-4 * rng.normal(size=400), spread)
    rows = pd.DataFrame({"g": level, "x": x})
    g = Category("g", ("a", "b"), reference="a", penalty="none")
    shared = [
        g,
        Slope("x", "none", by=g, levels=("a",)),
        Slope("x", "none", by=g, levels=("b",)),
    ]
    with pytest.raises(ValueError, match=re.escape("x:g=a (")):
        build_design(shared, rows, intercept=True)

    z = 1e-3 * rng.normal(size=400)
    z[:5] = [50.0, -50.0, 40.0, -40.0, 30.0]
    h = np.where(np.arange(400) % 2 == 0, "u", "v").astype(object)
    h[:5] = None  # the rows holding z's spread are missing
    rows = pd.DataFrame({"z": z, "h": h})
    with pytest.raises(ValueError, match=re.escape("z (")):
        build_design(
            [
                Category("h", ("u", "v"), reference="u", penalty="none"),
                Slope("z", "none"),
            ],
            rows,
            intercept=True,
        )


def test_the_columns_a_design_reads(rate_sessions, content_sessions) -> None:
    """``Design.columns`` names every column the build reads, each once:
    built on those columns alone, the design is the same."""
    for terms, sessions, intercept, expected in (
        (
            _rate_terms(),
            rate_sessions,
            True,
            ("time_since_s", "last_rewarded", "x", *LAG_COLUMNS, "exposure"),
        ),
        (
            _content_terms(),
            content_sessions,
            False,
            ("role", "reward_fraction", "clock_s"),
        ),
    ):
        pooled = pd.concat(sessions.values(), ignore_index=True)
        design = build_design(terms, pooled, intercept=intercept)
        assert design.columns == expected
        full, only = design.build(pooled), design.build(pooled[list(expected)])
        np.testing.assert_array_equal(full.X, only.X)
        np.testing.assert_array_equal(full.missing, only.missing)
        if full.offset is not None:
            np.testing.assert_array_equal(full.offset, only.offset)


def test_baseline_copies_per_session() -> None:
    """In a fit of two sessions the intercept and each coded level of a
    baseline category have one copy per session, named by the session, zero
    on the other session's rows; the shared terms are the design's own. In a
    fit of one session nothing is copied."""
    rows = pd.DataFrame(
        {
            "arm": ["a", "b", "c", "a", "b", "c"],
            "x": [0.5, 1.0, 2.0, 1.5, -1.0, 0.0],
        }
    )
    arm = Category("arm", ("a", "b", "c"), reference="a", penalty="none")
    design = build_design(
        [arm, Slope("x", 0.0)], rows, intercept=True, baseline=("(Intercept)", "arm")
    )
    keys = [("an", "d1", "e1"), ("an", "d1", "e2")]
    assert design.for_sessions(keys[:1]) is design
    unit = design.for_sessions(keys)
    s1, s2 = "an/d1/e1", "an/d1/e2"
    assert unit.coef_names == (
        f"(Intercept)@{s1}",
        f"(Intercept)@{s2}",
        f"arm[b]@{s1}",
        f"arm[b]@{s2}",
        f"arm[c]@{s1}",
        f"arm[c]@{s2}",
        "x",
    )
    session = np.array([0, 0, 0, 1, 1, 1])
    built = unit.build(rows, session)
    base = design.build(rows).X
    expected = np.column_stack(
        [
            session == 0,
            session == 1,
            base[:, 1] * (session == 0),
            base[:, 1] * (session == 1),
            base[:, 2] * (session == 0),
            base[:, 2] * (session == 1),
            base[:, 3],
        ]
    ).astype(float)
    np.testing.assert_array_equal(built.X, expected)
    copies = [t for t in unit.terms if t.group is not None]
    assert [t.kind for t in copies] == ["level"] * 6
    assert all(t.dependents == () for t in copies)
    np.testing.assert_array_equal(
        built.level_rows[("arm", "b", keys[1])],
        [False, False, False, False, True, False],
    )
    np.testing.assert_array_equal(
        built.level_rows[("(Intercept)", keys[0])], session == 0
    )
    assert {k: v.tolist() for k, v in unit.term_columns.items()} == {"x": [6]}
    assert unit.projected_columns == [0, 1, 2, 3, 4, 5]
    assert unit.session_baselines() == {
        keys[0]: [f"(Intercept)@{s1}", f"arm[b]@{s1}", f"arm[c]@{s1}"],
        keys[1]: [f"(Intercept)@{s2}", f"arm[b]@{s2}", f"arm[c]@{s2}"],
    }
    assert [b.columns.tolist() for b in unit.blocks] == [[6]]
    with pytest.raises(ValueError, match="session"):
        unit.build(rows)


def test_a_baseline_is_the_intercept_or_a_category() -> None:
    rows = pd.DataFrame({"arm": ["a", "b"], "x": [0.5, 1.0]})
    arm = Category("arm", ("a", "b"), reference="a", penalty="none")
    for baseline, intercept in ((("x",), True), (("(Intercept)",), False)):
        with pytest.raises(ValueError, match="a baseline is the intercept"):
            build_design(
                [arm, Slope("x", 0.0)], rows, intercept=intercept, baseline=baseline
            )


def test_a_term_by_a_baseline_category_is_refused() -> None:
    """A term fitted for a level of a baseline category would have to leave
    one session's rows when that session's copy of the level fails, which a
    shared term cannot: build_design refuses it. A penalized baseline is
    refused too (a copy carries no penalty block)."""
    rows = pd.DataFrame({"arm": ["a", "b", "a", "b"], "x": [0.5, 1.0, 2.0, -1.0]})
    arm = Category("arm", ("a", "b"), reference="a", penalty="none")
    with pytest.raises(ValueError, match="by the baseline category"):
        build_design(
            [arm, Slope("x", 0.0, by=arm)], rows, intercept=True, baseline=("arm",)
        )
    weak = Category("arm", ("a", "b"), reference="a", penalty=0.0)
    with pytest.raises(ValueError, match="no penalty"):
        build_design([weak], rows, intercept=True, baseline=("arm",))
    # Not a baseline: both are allowed.
    build_design([arm, Slope("x", 0.0, by=arm)], rows, intercept=True)


def test_a_copy_is_named_by_its_session() -> None:
    key = ("an", "d1", "e1")
    assert copy_name("arm[b]", key) == "arm[b]@an/d1/e1"
    assert copy_name(INTERCEPT, key) == "(Intercept)@an/d1/e1"


def test_a_contrast_on_a_unit_fit() -> None:
    """A contrast over the design's coefficients, mapped onto a unit fit's
    coefficients by name; a contrast that reads a baseline is refused."""
    rows = pd.DataFrame({"x": [0.5, 1.0, 2.0, -1.0], "z": [1.0, 0.0, 1.0, 0.0]})
    design = build_design(
        [Slope("x", 0.0), Slope("z", 0.0)], rows, intercept=True, baseline=(INTERCEPT,)
    )
    keys = [("an", "d1", "e1"), ("an", "d1", "e2")]
    unit = design.for_sessions(keys)
    c = np.array([0.0, 1.0, -2.0])  # x - 2 z over (Intercept), x, z
    np.testing.assert_array_equal(design.contrast_on(c, unit.coef_names), [0, 0, 1, -2])
    np.testing.assert_array_equal(design.contrast_on(c, design.coef_names), c)
    assert design.baseline_read(c) == []
    assert design.baseline_read(np.array([1.0, 0.0, 0.0])) == [INTERCEPT]
    with pytest.raises(ValueError, match="reads the baseline"):
        design.contrast_on(np.array([1.0, 1.0, 0.0]), unit.coef_names)


def test_one_rule_names_every_term_and_its_design_terms() -> None:
    """``term_name`` and ``design_names`` give the names ``build_design``
    gives its design terms, for every kind of term; ``term_of`` maps a
    coefficient back to its design term."""
    group = Category("g", ("a", "b", "c"), "a", 0.0)
    smooth = Smooth("x", 0.0, 1.0, 6, 1.0)
    by_smooth = Smooth("x", 0.0, 1.0, 6, 1.0, by=group, levels=("b",))
    slope = Slope("z", 0.0)
    by_slope = Slope("w", 0.0, by=group)
    lag = LinearFunctional(("r1", "r2"), (1, 2), 0.0, 1.0, 5, 1.0)
    terms = [group, smooth, by_smooth, slope, by_slope, lag, Offset("e")]
    rng = np.random.default_rng(0)
    n = 300
    rows = pd.DataFrame(
        {
            "g": rng.choice(["a", "b", "c"], n),
            "x": rng.uniform(0, 1, n),
            "z": rng.normal(size=n),
            "w": rng.integers(0, 2, n).astype(float),
            "r1": rng.integers(0, 2, n).astype(float),
            "r2": rng.integers(0, 2, n).astype(float),
            "e": 1.0,
        }
    )
    design = build_design(terms, rows, intercept=True)
    named = [n for t in terms for n in design_names(t)]
    assert named == [t.name for t in design.terms[1:]]
    assert named == [
        "g[b]",
        "g[c]",
        "s(x)",
        "s(x):g=b",
        "z",
        "w:g=a",
        "w:g=b",
        "w:g=c",
        "lf(r1..r2)",
    ]
    assert term_name(group) == "g" and term_name(by_slope) == "w"
    with pytest.raises(ValueError, match="no by"):
        term_name(slope, "a")
    with pytest.raises(ValueError, match="not a design term"):
        term_name(Offset("e"))
    for coef in design.coef_names:
        assert (
            design.term_of(coef).columns.tolist().count(design.coef_names.index(coef))
            == 1
        )
    assert design.term_of("s(x).2").name == "s(x)"
    with pytest.raises(KeyError):
        design.term_of("nothing")


def test_a_term_at_another_penalty() -> None:
    """``with_penalty`` keeps everything but the penalty, with or without a
    ``by``."""
    group = Category("g", ("a", "b"), "a", "none")
    for term in (
        Smooth("x", 0.0, 1.0, 6, 1.0),
        Smooth("x", 0.0, 1.0, 6, 1.0, by=group, levels=("b",)),
        Slope("z", 0.0),
        SmoothSum("v", 0.0, 1.0, 5, 1.0),
    ):
        moved = with_penalty(term, 3.5)
        assert moved.penalty == 3.5
        assert with_penalty(moved, term.penalty) == term
    with pytest.raises(ValueError, match="outside the bounds"):
        with_penalty(Slope("z", 0.0), 99.0)


def test_the_sd_of_a_slopes_column() -> None:
    """A standardized column's SD is its standardization's; a 0/1 column
    enters as it is, SD 1; a column no slope reads is refused."""
    rng = np.random.default_rng(1)
    rows = pd.DataFrame(
        {"z": rng.normal(2.0, 3.0, 200), "b": rng.integers(0, 2, 200).astype(float)}
    )
    design = build_design([Slope("z", 0.0), Slope("b", 0.0)], rows, intercept=True)
    assert design.column_sd("z") == pytest.approx(np.std(rows["z"], ddof=0))
    assert design.column_sd("b") == 1.0
    with pytest.raises(ValueError, match="no slope"):
        design.column_sd("x")


def test_a_continuous_slope_without_its_sd_is_not_read_as_sd_1(monkeypatch) -> None:
    """A continuous slope whose SD is missing from the standardization
    record is an error that says so ("no SD"), not SD 1 and not "no slope";
    a 0/1 column keeps SD 1."""
    rng = np.random.default_rng(1)
    rows = pd.DataFrame(
        {"z": rng.normal(2.0, 3.0, 200), "b": rng.integers(0, 2, 200).astype(float)}
    )
    design = build_design([Slope("z", 0.0), Slope("b", 0.0)], rows, intercept=True)
    monkeypatch.setattr(type(design), "standardization_record", lambda self: {})
    with pytest.raises(
        ValueError, match="'z' is read by a continuous slope but has no SD"
    ):
        design.column_sd("z")
    assert design.column_sd("b") == 1.0
    with pytest.raises(ValueError, match="no slope of the design reads 'x'"):
        design.column_sd("x")


def _cache_rows(seed: int, n: int = 400) -> pd.DataFrame:
    """Rows of two sessions read by every kind of term: a clock, a 0/1
    category with a missing value, a continuous slope, lag columns, a column
    of lists and the exposure."""
    rng = np.random.default_rng(seed)
    lists = [list(rng.uniform(0.0, 2.0, rng.integers(0, 3))) for _ in range(n)]
    rows = pd.DataFrame(
        {
            "clock": rng.uniform(0.0, 5.0, n),
            "rew": rng.integers(0, 2, n).astype(float),
            "x": rng.normal(size=n),
            "lag_1": rng.integers(0, 2, n).astype(float),
            "lag_2": rng.integers(0, 2, n).astype(float),
            "h": _lists(lists),
            "exposure": rng.uniform(0.5, 1.0, n),
        }
    )
    rows.loc[3, "rew"] = np.nan
    return rows


def _cache_terms(penalty: float = 2.0) -> list:
    rew = Category("rew", (0.0, 1.0), 0.0, "none")
    return [
        Smooth("clock", 0.0, 5.0, 8, penalty),
        Smooth("clock", 0.0, 5.0, 8, penalty, by=rew, levels=(1.0,)),
        Slope("x", 1.0, by=rew),
        LinearFunctional(("lag_1", "lag_2"), (1, 2), 0.0, float(np.log(2)), 5, 1.0),
        SmoothSum("h", 0.0, 2.0, 7, 1.5, zero_at=2.0),
        Offset("exposure"),
    ]


def test_a_design_built_with_a_cache_is_the_design_built_without_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With a cache, each term's columns and each smooth's constraint are
    computed once for rows of the same values (the pooled check and the fit's
    design, a second design of other penalties): the designs, with baseline
    copies or not, equal those built without it, to the bit. Rows of other
    values compute their own. The cached pieces are read-only; the design
    built is not."""
    from continuum_swr_replay.analysis.regression import terms as terms_module

    computed = []
    values = terms_module._Built._values
    monkeypatch.setattr(
        terms_module._Built,
        "_values",
        lambda self, *a: computed.append(self.name) or values(self, *a),
    )
    rows = _cache_rows(1)
    session = np.repeat([0, 1], len(rows) // 2)
    keys = [("rat", "20200101", "02_r1"), ("rat", "20200101", "04_r2")]
    plain = build_design(_cache_terms(), rows, intercept=True, baseline=["(Intercept)"])
    n_plain = len(computed)
    cache = terms_module.DesignCache()
    cached = build_design(
        _cache_terms(),
        rows.copy(),
        intercept=True,
        baseline=["(Intercept)"],
        cache=cache,
    )
    n_first = len(computed) - n_plain
    assert n_first == n_plain  # the pooled check: once each, as without
    for design in (plain, cached):
        assert design.basis_record() == plain.basis_record()
    for with_copies in (False, True):
        a = plain.for_sessions(keys) if with_copies else plain
        b = cached.for_sessions(keys) if with_copies else cached
        before = len(computed)
        got = b.build(rows.copy(), session, cache)
        assert len(computed) == before  # read from the cache
        want = a.build(rows, session)
        np.testing.assert_array_equal(got.X, want.X)
        np.testing.assert_array_equal(got.offset, want.offset)
        np.testing.assert_array_equal(got.missing, want.missing)
        assert got.level_rows.keys() == want.level_rows.keys()
        for level in want.level_rows:
            np.testing.assert_array_equal(got.level_rows[level], want.level_rows[level])
        assert got.X.flags.writeable
    # Other penalties: the same columns, read from the cache.
    before = len(computed)
    other = build_design(
        _cache_terms(penalty=5.0), rows, intercept=True, cache=cache
    ).build(rows, cache=cache)
    assert len(computed) == before
    np.testing.assert_array_equal(other.X, plain.build(rows).X)
    # Rows of other values: computed again, and the design of those rows.
    moved = _cache_rows(2)
    before = len(computed)
    again = build_design(_cache_terms(), moved, intercept=True, cache=cache)
    assert len(computed) > before
    fresh = build_design(_cache_terms(), moved, intercept=True)
    assert again.basis_record() == fresh.basis_record()
    np.testing.assert_array_equal(
        again.build(moved, cache=cache).X, fresh.build(moved).X
    )
    assert len(cache) and cache.nbytes > 0
    for piece in cache._values.values():
        assert not piece.flags.writeable
    cache.clear()
    assert len(cache) == 0


# --- per-day copies of a tested category's levels ----------------------------------

DAY_KEYS = [
    ("an", "d1", "e1"),
    ("an", "d1", "e2"),
    ("an", "d2", "e1"),
    ("an", "d2", "e2"),
]


def _per_day_rows() -> pd.DataFrame:
    """Twelve rows, three per session of :data:`DAY_KEYS`: an arm (a baseline),
    a role (tested, weak) and a covariate ``x``."""
    return pd.DataFrame(
        {
            "arm": ["a", "b", "c"] * 4,
            "role": ["oth", "cur", "prev", "cur", "oth", "prev"] * 2,
            "x": np.linspace(-1.0, 2.0, 12),
        }
    )


WEAK_ROLE = Category(
    "role", ("cur", "prev", "oth"), "oth", log_penalty_from_prior_sd(8.0)
)


def _per_day_design(rows: pd.DataFrame, per_day=("role",)):
    return build_design(
        [
            Category("arm", ("a", "b", "c"), reference="a", penalty="none"),
            WEAK_ROLE,
            Slope("x", log_penalty_from_prior_sd(2.0), by=WEAK_ROLE, levels=("cur",)),
        ],
        rows,
        intercept=False,
        baseline=("arm",),
        per_day=per_day,
    )


def test_per_day_copies_named_and_penalized() -> None:
    """In a fit of two days, each coded level of a per-day category has one
    copy per day, named by the day, zero on the other day's rows, each in its
    own penalty block at the base level's log penalty; the copies are columns
    of the category's term, not projected out and not baselines. A term by the
    category stays shared. Within one day nothing of the category is
    copied."""
    rows = _per_day_rows()
    design = _per_day_design(rows)
    assert design.per_day == ("role",)
    unit = design.for_sessions(DAY_KEYS)
    sessions = ["/".join(k) for k in DAY_KEYS]
    assert unit.coef_names == (
        *(f"arm[b]@{s}" for s in sessions),
        *(f"arm[c]@{s}" for s in sessions),
        "role[cur]@an/d1",
        "role[cur]@an/d2",
        "role[prev]@an/d1",
        "role[prev]@an/d2",
        "x:role=cur",
    )
    copies = [t for t in unit.terms if t.term == "role"]
    assert [t.group for t in copies] == [("an", "d1"), ("an", "d2")] * 2
    assert all(t.kind == "level" and t.dependents == () for t in copies)
    assert [t.group for t in unit.terms if t.term == "arm"] == DAY_KEYS * 2
    rho_role = log_penalty_from_prior_sd(8.0)
    np.testing.assert_array_equal(
        unit.log_penalties, [rho_role] * 4 + [log_penalty_from_prior_sd(2.0)]
    )
    assert [b.columns.tolist() for b in unit.blocks] == [[8], [9], [10], [11], [12]]
    assert all(np.array_equal(b.S, np.eye(1)) for b in unit.blocks)
    assert [t.block for t in copies] == [0, 1, 2, 3]
    assert {k: v.tolist() for k, v in unit.term_columns.items()} == {
        "role": [8, 9, 10, 11],
        "x:role=cur": [12],
    }
    assert unit.projected_columns == list(range(8))
    assert unit.session_baselines() == {
        key: [f"arm[b]@{s}", f"arm[c]@{s}"]
        for key, s in zip(DAY_KEYS, sessions, strict=True)
    }
    session = np.repeat(np.arange(4), 3)
    built = unit.build(rows, session)
    base = design.build(rows)
    day1 = session < 2
    cur, prev = (
        design.coef_names.index("role[cur]"),
        design.coef_names.index("role[prev]"),
    )
    np.testing.assert_array_equal(built.X[:, 8], base.X[:, cur] * day1)
    np.testing.assert_array_equal(built.X[:, 9], base.X[:, cur] * ~day1)
    np.testing.assert_array_equal(built.X[:, 11], base.X[:, prev] * ~day1)
    np.testing.assert_array_equal(built.X[:, 12], base.X[:, -1])
    np.testing.assert_array_equal(
        built.level_rows[("role", "cur", ("an", "d2"))],
        (rows["role"] == "cur").to_numpy() & ~day1,
    )
    # One day: the arms are copied, the role is not.
    one_day = design.for_sessions(DAY_KEYS[:2])
    assert [n for n in one_day.coef_names if "@" not in n] == [
        "role[cur]",
        "role[prev]",
        "x:role=cur",
    ]
    np.testing.assert_array_equal(one_day.log_penalties, design.log_penalties)
    assert design.for_sessions(DAY_KEYS[:1]) is design
    # Without per_day the role is never copied.
    shared = _per_day_design(rows, per_day=()).for_sessions(DAY_KEYS)
    assert shared.per_day == () and "role[cur]" in shared.coef_names


def test_contrast_on_mean_of_active_copies() -> None:
    """A contrast's entry on a per-day level reads the plain mean of the fit's
    active copies of it: weight 1/n on each of the n copies not left out; with
    every copy left out, 1/n on all of them, so the estimate is NaN; the
    variance is the exact c'Vc. A baseline is still refused, a name neither in
    the fit nor copied there is an error, and a fit without copies maps by
    name as before."""
    keys = [("an", d, "e1") for d in ("d1", "d2", "d3")]
    rows = pd.concat([_per_day_rows().iloc[:6]] * 2, ignore_index=True)
    design = _per_day_design(rows)
    unit = design.for_sessions(keys)
    copies = ["role[cur]@an/d1", "role[cur]@an/d2", "role[cur]@an/d3"]
    assert design.copies_of("role[cur]", unit.coef_names) == copies
    assert design.copies_of("x:role=cur", unit.coef_names) == []
    c = np.zeros(len(design.coef_names))
    c[design.coef_names.index("role[cur]")] = 1.0
    names = list(unit.coef_names)

    def weights(mapped):
        return {n: w for n, w in zip(names, mapped, strict=True) if w}

    assert weights(design.contrast_on(c, names)) == dict.fromkeys(copies, 1 / 3)
    assert weights(design.contrast_on(c, names, {copies[1]: "support"})) == {
        copies[0]: 0.5,
        copies[2]: 0.5,
    }
    every = dict.fromkeys(copies, "support")
    assert weights(design.contrast_on(c, names, every)) == dict.fromkeys(copies, 1 / 3)
    rng = np.random.default_rng(3)
    A = rng.normal(size=(len(names), len(names)))
    vcov = A @ A.T
    coef = rng.normal(size=len(names))
    got = evaluate_contrast(design.contrast_on(c, names), coef, vcov)
    j = [names.index(n) for n in copies]
    assert got.estimate == pytest.approx(coef[j].mean(), abs=1e-14)
    assert got.se**2 == pytest.approx(vcov[np.ix_(j, j)].sum() / 9, rel=1e-12)
    coef[j] = np.nan
    assert np.isnan(
        evaluate_contrast(design.contrast_on(c, names, every), coef, vcov).estimate
    )
    # A shared entry beside it maps by name.
    c2 = c.copy()
    c2[design.coef_names.index("x:role=cur")] = -2.0
    assert weights(design.contrast_on(c2, names)) == {
        **dict.fromkeys(copies, 1 / 3),
        "x:role=cur": -2.0,
    }
    arm = np.zeros(len(design.coef_names))
    arm[design.coef_names.index("arm[b]")] = 1.0
    with pytest.raises(ValueError, match="reads the baseline"):
        design.contrast_on(arm, names)
    with pytest.raises(ValueError, match=r"'x:role=cur' is neither a coefficient"):
        design.contrast_on(c2, [n for n in names if n != "x:role=cur"])
    np.testing.assert_array_equal(design.contrast_on(c2, design.coef_names), c2)


def test_build_design_refuses_bad_per_day() -> None:
    """``per_day`` names only the column of a penalized category term that is
    not a baseline, once, in a design without '@' in its names; anything else
    (a slope, a smooth, the intercept, an unpenalized category, a baseline, an
    unknown name, a repeat) is refused, naming it. ``with_per_day`` is the one
    check: the same design declares it either way."""
    rows = _per_day_rows()
    for per_day, match in (
        (("x:role=cur",), "only the coded levels of a penalized Category"),
        (("x",), "only the coded levels of a penalized Category"),
        (("arm",), "a baseline"),
        (("role", "role"), "repeat"),
        (("nothing",), "only the coded levels of a penalized Category"),
    ):
        with pytest.raises(ValueError, match=match):
            _per_day_design(rows, per_day=per_day)
    unpenalized = Category("role", ("cur", "prev", "oth"), "oth", "none")
    with pytest.raises(
        ValueError, match="only the coded levels of a penalized Category"
    ):
        build_design([unpenalized], rows, intercept=True, per_day=("role",))
    with pytest.raises(
        ValueError, match="only the coded levels of a penalized Category"
    ):
        build_design(
            [WEAK_ROLE, Smooth("x", -1.0, 2.0, 5, 1.0)],
            rows,
            intercept=True,
            per_day=("s(x)",),
        )
    with pytest.raises(
        ValueError, match="only the coded levels of a penalized Category"
    ):
        build_design([WEAK_ROLE], rows, intercept=True, per_day=(INTERCEPT,))
    at = rows.assign(role=rows["role"].replace({"cur": "c@1"}))
    weak_at = Category("role", ("c@1", "prev", "oth"), "oth", 0.0)
    with pytest.raises(ValueError, match="'@'"):
        build_design([weak_at], at, intercept=True, per_day=("role",))
    plain = _per_day_design(rows, per_day=())
    later = plain.with_per_day(("role",))
    assert later.per_day == ("role",) and plain.per_day == ()
    assert later.coef_names == plain.coef_names
    assert later.for_sessions(DAY_KEYS).coef_names == (
        _per_day_design(rows).for_sessions(DAY_KEYS).coef_names
    )
    with pytest.raises(ValueError, match="a baseline"):
        plain.with_per_day(("arm",))
    with pytest.raises(ValueError, match="design of the pooled rows"):
        later.for_sessions(DAY_KEYS).with_per_day(("role",))


def test_a_slope_by_a_category_counted_by_zero_split_is_refused() -> None:
    """A slope by a category is centered at the pooled mean, so its column is
    0 on no row and the zero-split support rule could never pass."""
    by = Category("grp", ("a", "b"), reference="a", penalty="none")
    with pytest.raises(ValueError, match="support"):
        Slope("x", "none", by=by, support="has_x")


def test_one_session_whose_stated_reference_differs_is_refused() -> None:
    """A fit of one session copies nothing, so its design codes the
    category's own reference: a session stated with another is refused,
    not silently fitted at the category's."""
    rows = pd.DataFrame(
        {"arm": np.tile(np.arange(3), 20), "x": np.linspace(0.0, 1.0, 60)}
    )
    key = ("sim", "20260101", "02_r1")
    design = build_design(
        [Category("arm", (0, 1, 2), reference=0, penalty="none")],
        rows,
        intercept=False,
        baseline=("arm",),
    )
    assert design.with_baseline_references("arm", {key: 0}).for_sessions([key])
    with pytest.raises(ValueError, match="reference"):
        design.with_baseline_references("arm", {key: 2}).for_sessions([key])
