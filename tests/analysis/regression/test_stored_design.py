"""A design built again with a fit's stored constraints, and the check of a
rebuilt design against the fit's record (``design.build_design(...,
stored_basis=...)``, ``sessions.replay_unit``, ``stored_design``)."""

from __future__ import annotations

import dataclasses
import re
import warnings

import numpy as np
import pandas as pd
import pytest

from continuum_swr_replay.analysis.regression import design as regression_design
from continuum_swr_replay.analysis.regression.design import (
    DesignCache,
    build_design,
    pooled_constraints,
)
from continuum_swr_replay.analysis.regression.likelihoods import (
    GroupedSoftmax,
    Poisson,
)
from continuum_swr_replay.analysis.regression.sessions import (
    fit_sessions,
    fit_units,
    replay_unit,
)
from continuum_swr_replay.analysis.regression.stored_design import (
    RebuiltDesignMismatch,
    check_rebuilt_design,
    check_rebuilt_terms,
    column_sums_of,
    constraint_spans,
)
from continuum_swr_replay.analysis.regression.support import Removed
from continuum_swr_replay.analysis.regression.terms import (
    Category,
    LinearFunctional,
    Offset,
    Slope,
    Smooth,
    SmoothSum,
    log_penalty_from_prior_sd,
)

from .conftest import N_LAGS, ROLE, by_session, cohort, content_rows, rate_rows

LAGS = tuple(range(1, N_LAGS + 1))
LAG_COLUMNS = tuple(f"lag_{lag}" for lag in LAGS)
WEAK = log_penalty_from_prior_sd(2.0)
ADVICE = "read it with the code of its commit (its provenance), or fit it again"


def _rate_terms() -> list:
    """A smooth, a smooth by a category, a lag functional, a slope and an
    offset: every kind of curve with a constraint, and one without."""
    by = Category("last_rewarded", (0.0, 1.0), 0.0, "none")
    return [
        Smooth("time_since_s", 0.0, 20.0, 12, 2.0),
        Smooth("x", -3.0, 3.0, 8, 3.0, by=by, levels=(1.0,)),
        LinearFunctional(LAG_COLUMNS, LAGS, 0.0, float(np.log(10)), 8, 2.0),
        Slope("last_rewarded", WEAK),
        Slope("x", WEAK),
        Offset("exposure"),
    ]


def _lists(values: list[list[float]]) -> pd.Series:
    import pyarrow as pa

    return pd.Series(pd.arrays.ArrowExtensionArray(pa.array(values)))


def _day_sessions(n: int = 3) -> dict:
    """``n`` rate sessions of one recording day."""
    return cohort(
        rate_rows,
        animals=["sim"],
        days=["20260101"],
        epochs=[f"0{2 * s + 2}_r{s + 1}" for s in range(n)],
        seed=lambda a, d, e: e,
    )


def _day_fit(sessions: dict, terms: list | None = None):
    """A day fit of the rate terms (Poisson, ``count`` of ``well_visit_id``),
    the intercept the baseline; its one ``UnitFit``."""
    pooled = pd.concat(sessions.values(), ignore_index=True)
    design = build_design(
        terms or _rate_terms(), pooled, intercept=True, baseline=("(Intercept)",)
    )
    (unit,) = fit_units(
        design,
        sessions,
        Poisson(),
        model="test",
        kind="SWR",
        response="count",
        unit="well_visit_id",
        table_sha256={"t": "0" * 64},
        fit_by="day",
    )
    return design, unit


def _stored_sums(unit) -> dict:
    """The column sums the fit would store: its design at its kept rows."""
    replay = replay_unit(
        unit.design,
        unit.sessions,
        Poisson(),
        unit.record,
        response="count",
        unit="well_visit_id",
    )
    return column_sums_of(replay.design.coef_names, replay.X)


def _check(design, record, sessions, **kw):
    return check_rebuilt_design(
        design,
        record,
        sessions,
        Poisson(),
        response="count",
        unit="well_visit_id",
        fit="the test fit",
        **kw,
    )


# --- The design built with the stored constraints ---------------------------------


@pytest.mark.parametrize("cached", [False, True])
def test_a_design_built_with_its_stored_basis_is_the_design(rate_sessions, cached):
    """Given the basis record of a design, ``build_design`` reads each curve's
    constraint from it and computes none: the design (its names, bases,
    standardizations, penalty blocks and its matrix at the rows) is the
    design that computed them, to the bit; with a design cache too."""
    pooled = pd.concat(rate_sessions.values(), ignore_index=True)
    terms = _rate_terms()
    computed = build_design(terms, pooled, intercept=True)
    cache = DesignCache() if cached else None
    stored = build_design(
        terms,
        pooled,
        intercept=True,
        cache=cache,
        stored_basis=computed.basis_record(),
    )
    assert stored.coef_names == computed.coef_names
    assert stored.basis_record() == computed.basis_record()
    assert stored.standardization_record() == computed.standardization_record()
    np.testing.assert_array_equal(stored.log_penalties, computed.log_penalties)
    for a, b in zip(stored.blocks, computed.blocks, strict=True):
        np.testing.assert_array_equal(a.columns, b.columns)
        np.testing.assert_array_equal(a.S, b.S)
    np.testing.assert_array_equal(
        stored.build(pooled, cache=cache).X, computed.build(pooled).X
    )


def test_a_smooth_sums_point_constraint_is_read_from_the_stored_basis():
    """A smooth sum held at zero at a point: its point constraint is read
    from the stored basis, the same design to the bit."""
    rows = pd.DataFrame({"h": _lists([[], [0.3], [1.7], [0.3, 1.7], [2.0]])})
    terms = [SmoothSum("h", 0.0, 2.0, 9, 1.0, zero_at=2.0)]
    computed = build_design(terms, rows, intercept=False)
    stored = build_design(
        terms, rows, intercept=False, stored_basis=computed.basis_record()
    )
    assert stored.basis_record() == computed.basis_record()
    np.testing.assert_array_equal(stored.build(rows).X, computed.build(rows).X)


def test_a_stored_basis_without_the_curve_or_of_another_shape_is_refused(
    rate_sessions,
):
    pooled = pd.concat(rate_sessions.values(), ignore_index=True)
    terms = _rate_terms()
    basis = build_design(terms, pooled, intercept=True).basis_record()
    missing = {k: v for k, v in basis.items() if k != "s(time_since_s)"}
    with pytest.raises(ValueError, match=r"s\(time_since_s\): the stored basis has no"):
        build_design(terms, pooled, intercept=True, stored_basis=missing)
    short = dict(basis)
    short["s(time_since_s)"] = {
        **basis["s(time_since_s)"],
        "constraint": np.asarray(basis["s(time_since_s)"]["constraint"])[
            :, :-1
        ].tolist(),
    }
    with pytest.raises(ValueError, match=r"shape \(12, 10\), not \(12, 11\)"):
        build_design(terms, pooled, intercept=True, stored_basis=short)


def test_a_stored_basis_with_an_unknown_entry_or_an_extra_constraint_is_refused(
    rate_sessions,
):
    """A given stored basis is used whole: an entry for no curve of the
    design, or a constraint for a curve that has none, is refused, named."""
    pooled = pd.concat(rate_sessions.values(), ignore_index=True)
    terms = _rate_terms()
    basis = build_design(terms, pooled, intercept=True).basis_record()
    unknown = {**basis, "s(nothing)": basis["s(time_since_s)"]}
    with pytest.raises(ValueError, match=r"entries for no curve .*'s\(nothing\)'"):
        build_design(terms, pooled, intercept=True, stored_basis=unknown)
    lag = f"lf(lag_1..lag_{N_LAGS})"
    extra = {**basis, lag: {**basis[lag], "constraint": [[1.0]]}}
    with pytest.raises(ValueError, match=re.escape(f"curves without one: ['{lag}']")):
        build_design(terms, pooled, intercept=True, stored_basis=extra)


def _rotation(n: int, seed: int = 3) -> np.ndarray:
    """An orthogonal ``n`` by ``n`` matrix, not the identity."""
    Q, _ = np.linalg.qr(np.random.default_rng(seed).normal(size=(n, n)))
    return Q


def test_a_rotated_recomputed_constraint_does_not_change_a_reading(
    rate_sessions, monkeypatch
):
    """A complete QR may give another orthonormal basis of the constraint's
    space on another machine. Its design misreads the stored coefficients
    with no error (the names are the same); the design built with the stored
    constraint reads them as the fit did, the curve to the bit."""
    pooled = pd.concat(rate_sessions.values(), ignore_index=True)
    terms = _rate_terms()
    fitted = build_design(terms, pooled, intercept=True)
    beta = np.random.default_rng(0).normal(size=len(fitted.coef_names))
    columns = fitted.by_name["s(time_since_s)"].columns
    grid = pd.DataFrame(0.0, index=np.arange(50), columns=list(fitted.columns))
    grid["time_since_s"] = np.linspace(0.0, 20.0, 50)

    def curve(design) -> np.ndarray:
        return design.build(grid).X[:, columns] @ beta[columns]

    original = regression_design.sum_to_zero_constraint
    monkeypatch.setattr(
        regression_design,
        "sum_to_zero_constraint",
        lambda B: original(B) @ _rotation(B.shape[1] - 1),
    )
    rotated = build_design(terms, pooled, intercept=True)
    assert rotated.coef_names == fitted.coef_names
    assert np.max(np.abs(curve(rotated) - curve(fitted))) > 1e-3
    spans = constraint_spans(fitted.basis_record(), pooled_constraints(terms, pooled))
    assert max(spans.values()) < 1e-10  # the same space, another basis
    stored = build_design(
        terms, pooled, intercept=True, stored_basis=fitted.basis_record()
    )
    np.testing.assert_array_equal(curve(stored), curve(fitted))


# --- The loop's rows and columns found again --------------------------------------


def test_the_replay_finds_a_session_without_events_dropped():
    """A session with no event: the fit's refit leaves its intercept copy
    out (no finite maximum) and drops its rows; the replay, which reads that
    from the record, gives the record's columns left out, support and rows."""
    sessions = _day_sessions()
    empty = list(sessions)[2]
    sessions[empty] = sessions[empty].assign(count=0.0)
    terms = [Slope("last_rewarded", WEAK), Offset("exposure")]
    design, unit = _day_fit(sessions, terms)
    record = unit.record
    copy = f"(Intercept)@{'/'.join(empty)}"
    assert record.left_out[copy] == Removed.NO_FINITE_MAXIMUM
    replay = replay_unit(
        design, sessions, Poisson(), record, response="count", unit="well_visit_id"
    )
    assert replay.left_out == record.left_out
    assert replay.support == record.support
    assert int(replay.kept.sum()) == record.n_rows == replay.X.shape[0]
    assert replay.no_fit == ""


def test_the_replay_finds_a_role_without_a_finite_maximum_dropped():
    """Under the grouped softmax, a role with no share: its level is left
    out for no finite maximum at round 1, its rows dropped and the slope by
    it leaves with it; the replay gives the same, with the level's counts
    from before it was removed."""
    rows = [content_rows(s) for s in (0, 1)]
    previous = rows[0]["role"] == "previous"
    rows[0].loc[previous, "share"] = 0.0
    sessions = by_session(rows)
    design = build_design(
        [
            ROLE,
            Slope(
                "reward_fraction",
                "none",
                by=ROLE,
                levels=("current", "previous", "other"),
            ),
            Smooth("clock_s", 0.0, 20.0, 8, 4.0),
        ],
        pd.concat(sessions.values(), ignore_index=True),
        intercept=False,
    )
    records = fit_sessions(
        design,
        sessions,
        GroupedSoftmax(),
        model="test",
        kind="SWR",
        response="share",
        unit="event_id",
        table_sha256={"t": "0" * 64},
    )
    record = records[0]
    assert record.left_out["role[previous]"] == Removed.NO_FINITE_MAXIMUM
    own = {record.session_keys[0]: sessions[record.session_keys[0]]}
    replay = replay_unit(
        design, own, GroupedSoftmax(), record, response="share", unit="event_id"
    )
    assert replay.left_out == record.left_out
    assert replay.support == record.support
    assert int(replay.kept.sum()) == record.n_rows


# --- The check ----------------------------------------------------------------------


def test_a_rebuilt_design_passes_the_check():
    """The round trip: the unit's design built again with its record's basis
    passes the check, with the column sums of the fit's own design, and the
    rows kept are the fit's."""
    sessions = _day_sessions()
    _, unit = _day_fit(sessions)
    pooled = pd.concat(unit.sessions.values(), ignore_index=True)
    rebuilt = build_design(
        _rate_terms(),
        pooled,
        intercept=True,
        baseline=("(Intercept)",),
        stored_basis=unit.record.basis,
    )
    sums = _stored_sums(unit)
    assert unit.record.column_sums == sums
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        replay = _check(
            rebuilt,
            unit.record,
            unit.sessions,
            recomputed_constraints=pooled_constraints(_rate_terms(), pooled),
        )
    assert int(replay.kept.sum()) == unit.record.n_rows
    assert column_sums_of(replay.design.coef_names, replay.X) == sums


def _mismatch(match: str):
    return pytest.raises(
        RebuiltDesignMismatch,
        match=r"^the test fit, unit sim/20260101: the design rebuilt from the cohort "
        r"rows is not the stored fit's: " + match + r".*" + re.escape(ADVICE) + "$",
    )


@pytest.fixture(scope="module")
def day_unit():
    sessions = _day_sessions()
    design, unit = _day_fit(sessions)
    return design, unit


def test_the_check_refuses_other_sessions(day_unit):
    design, unit = day_unit
    reordered = dict(reversed(list(unit.sessions.items())))
    with _mismatch(r"its sessions \['sim/20260101/06_r3'"):
        _check(design, unit.record, reordered)


def test_the_check_refuses_another_support_entry(day_unit):
    """A support count that differs is refused first, naming the term and
    both entries."""
    design, unit = day_unit
    support = dict(unit.record.support)
    entry = dict(support["last_rewarded"])
    entry["n_low"] += 1
    support["last_rewarded"] = entry
    record = dataclasses.replace(unit.record, support=support)
    with _mismatch(r"support 'last_rewarded': stored \{'n_low': \d+"):
        _check(design, record, unit.sessions)


def test_the_check_refuses_another_left_out(day_unit):
    design, unit = day_unit
    record = dataclasses.replace(
        unit.record, left_out={**unit.record.left_out, "last_rewarded": "support"}
    )
    with _mismatch(r"left_out 'last_rewarded': stored 'support', not in the rebuilt"):
        _check(design, record, unit.sessions)


def test_the_check_refuses_other_coefficient_names(day_unit):
    """A design with another term: the first coefficient that differs."""
    _, unit = day_unit
    pooled = pd.concat(unit.sessions.values(), ignore_index=True)
    terms = [t for t in _rate_terms() if not isinstance(t, LinearFunctional)]
    other = build_design(
        terms,
        pooled,
        intercept=True,
        baseline=("(Intercept)",),
        stored_basis={
            k: v for k, v in unit.record.basis.items() if not k.startswith("lf(")
        },
    )
    with _mismatch(r"coefficient \d+: stored 'lf\(lag_1\.\.lag_\d+\)\.0', rebuilt"):
        _check(other, unit.record, unit.sessions)


def test_the_check_refuses_another_basis(day_unit):
    """A knot that differs: the basis entry of the curve is named."""
    design, unit = day_unit
    basis = {k: dict(v) for k, v in unit.record.basis.items()}
    basis["s(time_since_s)"]["knots"] = [
        *basis["s(time_since_s)"]["knots"][:-1],
        99.0,
    ]
    record = dataclasses.replace(unit.record, basis=basis)
    with _mismatch(r"basis 's\(time_since_s\)': stored \{'kind': 'pspline'"):
        _check(design, record, unit.sessions)


def test_the_check_refuses_another_standardization_and_takes_a_rounding(day_unit):
    """An SD that differs by a relative 1e-6 is refused; by 1e-12 it reads as
    the same (the tolerance is a relative 1e-9)."""
    design, unit = day_unit
    (covariate,) = unit.record.standardization
    for factor, refused in ((1 + 1e-6, True), (1 + 1e-12, False)):
        entry = dict(unit.record.standardization[covariate])
        entry["sd"] *= factor
        record = dataclasses.replace(unit.record, standardization={covariate: entry})
        if refused:
            with _mismatch(rf"standardization '{covariate}': stored"):
                _check(design, record, unit.sessions)
        else:
            _check(design, record, unit.sessions)


def test_a_reference_is_compared_at_the_scale_of_its_column(day_unit):
    """A standardization's reference (a pooled mean) is compared within 1e-9
    of the column's scale (its SD): a centered column's mean of 1e-17 stored
    reads as the same as 3e-17 rebuilt (a relative difference of 2, at
    rounding level); a real shift of the mean by 1e-6 of the SD is refused,
    on the stored fit's design."""
    from continuum_swr_replay.analysis.regression.stored_design import (
        _standardization_equal,
    )

    entry = {"sd": 2.5, "ddof": 0, "reference": 1e-17, "centered": ["x"]}
    assert _standardization_equal("x", entry, {**entry, "reference": 3e-17})
    assert not _standardization_equal(
        "x", entry, {**entry, "reference": 1e-17 + 1e-6 * 2.5}
    )

    design, unit = day_unit
    (covariate,) = unit.record.standardization
    stored = unit.record.standardization[covariate]
    for shift, refused in ((1e-6, True), (1e-12, False)):
        entry = {**stored, "reference": stored["reference"] + shift * stored["sd"]}
        record = dataclasses.replace(unit.record, standardization={covariate: entry})
        if refused:
            with _mismatch(rf"standardization '{covariate}': stored"):
                _check(design, record, unit.sessions)
        else:
            _check(design, record, unit.sessions)


def test_the_check_refuses_another_column_sum(day_unit):
    """An integer-valued sum is compared exactly; a float sum within 1e-9
    times the column's sum of absolute values; a column whose sum of
    absolute values is 0 must sum to exactly the stored value; a column
    without a stored sum is refused."""
    design, unit = day_unit
    sums = unit.record.column_sums

    def check(changed: dict) -> None:
        _check(
            design,
            dataclasses.replace(unit.record, column_sums=changed),
            unit.sessions,
        )

    def shifted(name: str, by: float, **entry) -> dict:
        return {**sums, name: {**sums[name], "sum": sums[name]["sum"] + by, **entry}}

    copy = next(k for k in sums if k.startswith("(Intercept)@"))
    assert float(sums[copy]["sum"]).is_integer()
    with _mismatch(
        re.escape(f"column sum '{copy}': stored {shifted(copy, 1.0)[copy]!r}")
    ):
        check(shifted(copy, 1.0))
    curve = f"lf(lag_1..lag_{N_LAGS}).0"
    scale = sums[curve]["sum_abs"]
    assert scale > 0
    check(shifted(curve, 0.5e-9 * scale))
    far = shifted(curve, 2e-9 * scale)
    with _mismatch(re.escape(f"column sum '{curve}': stored {far[curve]!r}")):
        check(far)
    assert sums[curve]["sum"] != 0.0
    zero = {**sums, curve: {"sum": 0.0, "sum_abs": 0.0}}
    with _mismatch(re.escape(f"column sum '{curve}': stored {zero[curve]!r}")):
        check(zero)
    with _mismatch(re.escape(f"column sum '{curve}': rebuilt")):
        check({k: v for k, v in sums.items() if k != curve})


def test_a_recomputed_constraint_of_another_span_is_a_warning(day_unit):
    """Step 4: a constraint computed again whose span differs is named in a
    warning, not refused; one rotated inside the span is not named."""
    design, unit = day_unit
    Z = np.asarray(unit.record.basis["s(time_since_s)"]["constraint"])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _check(
            design,
            unit.record,
            unit.sessions,
            recomputed_constraints={"s(time_since_s)": Z @ _rotation(Z.shape[1])},
        )
    other = np.linalg.qr(np.random.default_rng(1).normal(size=Z.shape))[0]
    with pytest.warns(UserWarning, match=r"spans another space .*s\(time_since_s\)"):
        _check(
            design,
            unit.record,
            unit.sessions,
            recomputed_constraints={"s(time_since_s)": other},
        )


def test_the_terms_check_compares_what_needs_no_matrix(day_unit):
    """``check_rebuilt_terms`` (a read): it passes the rebuilt design and
    refuses another knot or another coefficient name; another support entry
    or column sum, which need the matrix of the rows, it does not compare
    (``check_rebuilt_design`` refuses them)."""
    design, unit = day_unit
    copied = check_rebuilt_terms(design, unit.record, unit.sessions, fit="the test fit")
    assert list(copied.coef_names) == list(unit.record.coef_names)
    basis = {k: dict(v) for k, v in unit.record.basis.items()}
    basis["s(time_since_s)"]["knots"] = [*basis["s(time_since_s)"]["knots"][:-1], 99.0]
    with _mismatch(r"basis 's\(time_since_s\)'"):
        check_rebuilt_terms(
            design,
            dataclasses.replace(unit.record, basis=basis),
            unit.sessions,
            fit="the test fit",
        )
    names = [*unit.record.coef_names[:-1], "another"]
    with _mismatch(r"coefficient \d+: stored 'another'"):
        check_rebuilt_terms(
            design,
            dataclasses.replace(unit.record, coef_names=names),
            unit.sessions,
            fit="the test fit",
        )
    support = {k: dict(v) for k, v in unit.record.support.items()}
    support["last_rewarded"]["n_low"] += 1
    sums = dict(unit.record.column_sums)
    first = next(iter(sums))
    sums[first] = {**sums[first], "sum": sums[first]["sum"] + 1.0}
    changed = dataclasses.replace(unit.record, support=support, column_sums=sums)
    check_rebuilt_terms(design, changed, unit.sessions, fit="the test fit")
    with _mismatch("support 'last_rewarded'"):
        _check(design, changed, unit.sessions)
