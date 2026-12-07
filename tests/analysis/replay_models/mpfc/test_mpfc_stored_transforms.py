"""A day's design built with stored transforms (``design.DayTransforms``).

The transforms that decide the basis of a day design's coefficients (the
kernel constraint, each clock curve's rotation into the eigenbasis of its
penalty, the own history's constraint) are computed by a complete QR or an
eigen-decomposition, defined only up to a rotation inside their space. A
reader builds the design again with the transforms stored at the fit, so the
stored coefficients are read in their own basis
(``docs/design/2026-12-06-stored-fits-without-pickles.md``).
"""

from __future__ import annotations

import dataclasses
import re

import numpy as np
import pytest

from continuum_swr_replay.analysis.replay_models.mpfc import checks as mpfc_checks
from continuum_swr_replay.analysis.replay_models.mpfc import (
    comparison as mpfc_comparison,
)
from continuum_swr_replay.analysis.replay_models.mpfc import design as mpfc_design
from continuum_swr_replay.analysis.replay_models.mpfc import fit as mpfc_fit
from continuum_swr_replay.analysis.replay_models.mpfc import models as mpfc_models
from continuum_swr_replay.analysis.replay_models.mpfc.validation import (
    mgcv_comparison,
)
from continuum_swr_replay.analysis.replay_models.mpfc.validation import (
    synthetic_days as md,
)

BASELINE = float(np.log(20.0 * md.STEP))
MODELS = ("B6", "Q-kinds", "joint", "Q-kinds on B0")


@pytest.fixture(scope="module")
def prepared() -> mpfc_design.PreparedDay:
    day = md.with_counts(md.day_rows(0), lambda b: BASELINE, 3, seed=4)
    return mpfc_design.prepare_day(day)


def _assert_same_design(a: mpfc_design.DayDesign, b: mpfc_design.DayDesign) -> None:
    np.testing.assert_array_equal(a.X, b.X)
    assert a.coef_names == b.coef_names
    assert a.n_own == b.n_own
    assert a.term_columns.keys() == b.term_columns.keys()
    for key in a.term_columns:
        np.testing.assert_array_equal(a.term_columns[key], b.term_columns[key])
    assert len(a.blocks) == len(b.blocks)
    for x, y in zip(a.blocks, b.blocks, strict=True):
        np.testing.assert_array_equal(x.columns, y.columns)
        np.testing.assert_array_equal(x.S, y.S)
    assert a.block_names == b.block_names
    assert a.block_terms == b.block_terms
    np.testing.assert_array_equal(a.log_penalties, b.log_penalties)
    np.testing.assert_array_equal(a.held, b.held)
    assert a.left_out == b.left_out
    assert a.support == b.support
    assert a.kernel_counts == b.kernel_counts
    assert a.terms_left_out == b.terms_left_out
    assert a.rotations.keys() == b.rotations.keys()
    for name in a.rotations:
        np.testing.assert_array_equal(a.rotations[name][0], b.rotations[name][0])
        np.testing.assert_array_equal(a.rotations[name][1], b.rotations[name][1])
    for field in ("kernel_constraint", "own_constraint"):
        x, y = getattr(a, field), getattr(b, field)
        assert (x is None) == (y is None)
        if x is not None:
            np.testing.assert_array_equal(x, y)


@pytest.mark.parametrize("name", MODELS)
def test_without_transforms_the_design_is_the_default_one(prepared, name):
    default = mpfc_design.build_day_design(name, prepared)
    _assert_same_design(
        default, mpfc_design.build_day_design(name, prepared, transforms=None)
    )
    # the design records the transforms it was built with: today's
    model = mpfc_models.model_of(name)
    has_kernel = any(k.startswith("s(lag, by = E") for k in model.terms)
    if has_kernel:
        np.testing.assert_array_equal(
            default.kernel_constraint, mpfc_models.kernel_basis()[1]
        )
    else:
        assert default.kernel_constraint is None
    if default.n_own:
        np.testing.assert_array_equal(
            default.own_constraint, mpfc_models.own_basis()[1]
        )
    else:
        assert default.own_constraint is None


@pytest.mark.parametrize("name", MODELS)
def test_a_design_built_with_its_own_transforms_is_the_same_design(prepared, name):
    default = mpfc_design.build_day_design(name, prepared)
    transforms = mpfc_design.design_transforms(default)
    rebuilt = mpfc_design.build_day_design(name, prepared, transforms=transforms)
    _assert_same_design(default, rebuilt)
    again = mpfc_design.design_transforms(rebuilt)
    for x, y in (
        (again.kernel, transforms.kernel),
        *zip(again.own or (None, None), transforms.own or (None, None), strict=True),
    ):
        assert (x is None) == (y is None)
        if x is not None:
            np.testing.assert_array_equal(x, y)
    assert again.curves.keys() == transforms.curves.keys()
    for name, (V, eigenvalues) in transforms.curves.items():
        np.testing.assert_array_equal(again.curves[name][0], V)
        np.testing.assert_array_equal(again.curves[name][1], eigenvalues)
    own = prepared.own_history()
    if default.n_own:
        np.testing.assert_array_equal(
            prepared.own_history(transforms.own[0]).columns(1), own.columns(1)
        )


def test_the_transforms_of_a_design_are_its_rotations_and_constraints(prepared):
    d = mpfc_design.build_day_design("joint", prepared)
    t = mpfc_design.design_transforms(d)
    np.testing.assert_array_equal(t.kernel, mpfc_models.kernel_basis()[1])
    _, Z_own, S_own = mpfc_models.own_basis()
    np.testing.assert_array_equal(t.own[0], Z_own)
    np.testing.assert_array_equal(t.own[1], np.diag(S_own))
    assert set(t.curves) == set(d.rotations)
    assert t.curves
    for name, (V, eigenvalues) in t.curves.items():
        np.testing.assert_array_equal(V, d.rotations[name][1])
        assert eigenvalues.shape == (V.shape[0],)
        assert eigenvalues[0] == 0.0
        assert np.all(eigenvalues[1:] > 0)


def _orthogonal(n: int, seed: int) -> np.ndarray:
    Q, _ = np.linalg.qr(np.random.default_rng(seed).normal(size=(n, n)))
    return Q


def test_a_rotated_transform_is_taken_and_reads_its_coefficients_the_same(prepared):
    """Built with transforms rotated within their spaces, the design's columns
    are the default's rotated the same way: coefficients stored in the rotated
    basis give the default's fitted values, which the default design does not
    give from those coefficients."""
    default = mpfc_design.build_day_design("joint", prepared)
    t = mpfc_design.design_transforms(default)
    # the kernel constraint's free columns rotated; a curve's rotation with a
    # column's sign flipped; the own constraint's odd columns' signs flipped
    # (its penalty stays diagonal in the stored eigenvalues)
    R_kernel = _orthogonal(t.kernel.shape[1], seed=1)
    curve = sorted(t.curves)[0]
    V, eigenvalues = t.curves[curve]
    flip = np.ones(V.shape[1])
    flip[1] = -1.0
    R_own = np.diag(np.where(np.arange(t.own[0].shape[1]) % 2, -1.0, 1.0))
    given = mpfc_design.DayTransforms(
        base=t.base,
        kernel=t.kernel @ R_kernel,
        curves={**t.curves, curve: (V * flip, eigenvalues)},
        own=(t.own[0] @ R_own, t.own[1]),
    )
    d = mpfc_design.build_day_design("joint", prepared, transforms=given)
    assert d.coef_names == default.coef_names
    # the map from the default's coefficients to the given basis's, shape (p, p)
    M = np.eye(default.n_shared)
    kernel_keys = [k for k in d.term_columns if k.startswith("s(lag, by = E")]
    assert kernel_keys
    for key in kernel_keys:
        cols = d.term_columns[key]
        M[np.ix_(cols, cols)] = R_kernel
    cols = default.rotations[curve][0]
    M[cols, cols] = flip
    np.testing.assert_allclose(d.X, default.X @ M, rtol=0, atol=1e-12)
    np.testing.assert_array_equal(d.rotations[curve][1], V * flip)
    np.testing.assert_array_equal(d.kernel_constraint, t.kernel @ R_kernel)
    # the own columns, each cell's
    own_given = prepared.own_history(d.own_constraint).columns(0)
    own_default = prepared.own_history().columns(0)
    np.testing.assert_allclose(own_given, own_default @ R_own, rtol=0, atol=1e-12)
    # fitted values: beta stored in the given basis
    rng = np.random.default_rng(3)
    beta_default = rng.normal(scale=0.1, size=default.n_shared)
    beta_own = rng.normal(scale=0.1, size=default.n_own)
    beta_given = M.T @ beta_default  # M orthogonal: X M M' beta = X beta
    beta_own_given = R_own.T @ beta_own
    eta_default = default.X @ beta_default + own_default @ beta_own
    eta_given = d.X @ beta_given + own_given @ beta_own_given
    np.testing.assert_allclose(eta_given, eta_default, rtol=0, atol=1e-10)
    # the default rebuild misreads the coefficients stored in the given basis
    eta_misread = default.X @ beta_given + own_default @ beta_own_given
    assert np.max(np.abs(eta_misread - eta_default)) > 1e-3
    # the penalties are those of the given basis
    by_name = dict(zip(d.block_names, d.blocks, strict=True))
    default_by_name = dict(zip(default.block_names, default.blocks, strict=True))
    for key in kernel_keys:
        name = mpfc_models.TERMS[key].build(prepared.settings)[0].name
        np.testing.assert_allclose(
            by_name[name].S,
            R_kernel.T @ default_by_name[name].S @ R_kernel,
            rtol=0,
            atol=1e-10,
        )
    np.testing.assert_array_equal(by_name[curve].S, default_by_name[curve].S)
    # the design at other rows is built with the design's transforms too
    np.testing.assert_allclose(
        mpfc_design.design_at(d, prepared, prepared.rows), d.X, rtol=0, atol=1e-12
    )


def _with(t: mpfc_design.DayTransforms, **change) -> mpfc_design.DayTransforms:
    return dataclasses.replace(t, **change)


def test_a_wrong_or_unknown_transform_is_refused_by_name(prepared):
    d = mpfc_design.build_day_design("joint", prepared)
    t = mpfc_design.design_transforms(d)
    curve = sorted(t.curves)[0]
    V, eigenvalues = t.curves[curve]
    cases = {
        "kernel": _with(t, kernel=t.kernel[:, :-1]),
        curve: _with(t, curves={**t.curves, curve: (V[:, :-1], eigenvalues)}),
        "s(nothing)": _with(t, curves={**t.curves, "s(nothing)": (V, eigenvalues)}),
        mpfc_models.OwnHistoryTerm().name: _with(t, own=(t.own[0][:-1], t.own[1])),
    }
    for name, given in cases.items():
        with pytest.raises(
            ValueError, match=name.replace("(", r"\(").replace(")", r"\)")
        ):
            mpfc_design.build_day_design("joint", prepared, transforms=given)
    # a transform the design needs and is not given is refused, not computed
    missing = {k: v for k, v in t.curves.items() if k != curve}
    with pytest.raises(ValueError, match=curve.replace("(", r"\(").replace(")", r"\)")):
        mpfc_design.build_day_design(
            "joint", prepared, transforms=_with(t, curves=missing)
        )
    with pytest.raises(ValueError, match="kernel"):
        mpfc_design.build_day_design(
            "joint", prepared, transforms=_with(t, kernel=None)
        )
    with pytest.raises(ValueError, match=r"no constraint of h\(own_spikes\)"):
        mpfc_design.build_day_design("joint", prepared, transforms=_with(t, own=None))
    # a transform of a piece the model does not have is refused
    b0 = mpfc_design.design_transforms(mpfc_design.build_day_design("B0", prepared))
    with pytest.raises(ValueError, match="kernel"):
        mpfc_design.build_day_design(
            "B0", prepared, transforms=_with(b0, kernel=t.kernel)
        )
    with pytest.raises(ValueError, match=r"h\(own_spikes\)"):
        mpfc_design.build_day_design("B0", prepared, transforms=_with(b0, own=t.own))
    with pytest.raises(ValueError, match=r"h\(own_spikes\)"):
        prepared.own_history(t.own[0][:, :-1])


def test_a_rotated_base_constraint_is_taken_by_the_shared_builder(prepared):
    """The clock curves' sum-to-zero constraint is the shared fitter's. Given
    rotated within its space (``Z R``) with the rotation that belongs to it
    (``R' V``), the curve's columns are the default ones (``B Z R R' V``).
    The rotated constraint with the default's rotation is refused, because the
    penalty in the rotated basis is not diagonal in it: so the constraint was
    taken, not computed."""
    default = mpfc_design.build_day_design("B6", prepared)
    t = mpfc_design.design_transforms(default)
    curve = next(iter(default.rotations))
    cols, V = default.rotations[curve]
    eigenvalues = t.curves[curve][1]
    Z = np.array(t.base[curve]["constraint"], float)
    R = _orthogonal(Z.shape[1], seed=3)
    base = {**t.base, curve: {**t.base[curve], "constraint": (Z @ R).tolist()}}
    given = _with(t, base=base, curves={**t.curves, curve: (R.T @ V, eigenvalues)})
    d = mpfc_design.build_day_design("B6", prepared, transforms=given)
    np.testing.assert_allclose(d.X[:, cols], default.X[:, cols], rtol=0, atol=1e-10)
    np.testing.assert_array_equal(d.rotations[curve][1], R.T @ V)
    other = np.setdiff1d(np.arange(default.X.shape[1]), cols)
    np.testing.assert_array_equal(d.X[:, other], default.X[:, other])
    with pytest.raises(ValueError, match="does not diagonalize"):
        mpfc_design.build_day_design("B6", prepared, transforms=_with(t, base=base))
    with pytest.raises(ValueError, match="does not diagonalize"):
        mpfc_design.build_day_design(
            "B6", prepared, transforms=_with(given, base=t.base)
        )
    # the day's cache does not hand the rotated curve to a later default build
    again = mpfc_design.build_day_design("B6", prepared)
    np.testing.assert_array_equal(again.X, default.X)


def test_transforms_without_a_curve_s_base_constraint_are_refused(prepared):
    default = mpfc_design.build_day_design("B6", prepared)
    t = mpfc_design.design_transforms(default)
    curve = next(iter(default.rotations))
    base = {k: v for k, v in t.base.items() if k != curve}
    with pytest.raises(ValueError, match=re.escape(curve)):
        mpfc_design.build_day_design("B6", prepared, transforms=_with(t, base=base))


def test_a_transform_that_is_not_its_penalty_s_is_refused(prepared):
    """A given transform of the right shape that does not belong to the
    design (transposed, scaled, paired with other eigenvalues, not zero where
    the constraint makes the curve zero) is refused: the penalty is taken
    from the stored eigenvalues, so it would not be the columns' penalty."""
    d = mpfc_design.build_day_design("joint", prepared)
    t = mpfc_design.design_transforms(d)
    curve = sorted(t.curves)[0]
    V, eigenvalues = t.curves[curve]
    Z_own, eig_own = t.own
    swapped = eigenvalues.copy()
    swapped[[0, 1]] = swapped[[1, 0]]
    V_swapped = V.copy()
    V_swapped[:, [0, 1]] = V_swapped[:, [1, 0]]
    q_kernel = t.kernel.shape[1]
    cases = {
        "a transposed rotation": (
            _with(t, curves={**t.curves, curve: (V.T, eigenvalues)}),
            "does not diagonalize",
        ),
        "a scaled rotation": (
            _with(t, curves={**t.curves, curve: (3.0 * V, eigenvalues)}),
            "not orthonormal",
        ),
        "no zero eigenvalue": (
            _with(t, curves={**t.curves, curve: (V, eigenvalues + 1.0)}),
            "null space",
        ),
        "the null space not first": (
            _with(t, curves={**t.curves, curve: (V_swapped, swapped)}),
            "null space",
        ),
        "other eigenvalues": (
            _with(t, curves={**t.curves, curve: (V, 2.0 * eigenvalues)}),
            "does not diagonalize",
        ),
        "a kernel constraint not zero at the ends": (
            _with(t, kernel=np.eye(t.kernel.shape[0])[:, :q_kernel]),
            "not zero at the kernel's ends",
        ),
        "a scaled kernel constraint": (
            _with(t, kernel=2.0 * t.kernel),
            "not orthonormal",
        ),
        "an own constraint rotated against its eigenvalues": (
            _with(t, own=(Z_own @ _orthogonal(Z_own.shape[1], seed=2), eig_own)),
            "does not diagonalize",
        ),
        "an own constraint not zero at the largest lag": (
            _with(t, own=(np.eye(Z_own.shape[0])[:, 1:], eig_own)),
            "not zero at the largest lag",
        ),
    }
    for what, (given, message) in cases.items():
        with pytest.raises(ValueError, match=message):
            mpfc_design.build_day_design("joint", prepared, transforms=given)
            pytest.fail(f"{what} was accepted")
    with pytest.raises(ValueError, match="not zero at the largest lag"):
        prepared.own_history(np.eye(Z_own.shape[0])[:, 1:])


def test_a_design_does_not_share_the_given_arrays(prepared):
    d = mpfc_design.build_day_design("joint", prepared)
    t = mpfc_design.design_transforms(d)
    given = mpfc_design.DayTransforms(
        base=t.base,
        kernel=t.kernel.copy(),
        curves={k: (V.copy(), e.copy()) for k, (V, e) in t.curves.items()},
        own=(t.own[0].copy(), t.own[1].copy()),
    )
    built = mpfc_design.build_day_design("joint", prepared, transforms=given)
    assert not np.shares_memory(built.kernel_constraint, given.kernel)
    assert not np.shares_memory(built.own_constraint, given.own[0])
    for name, (V, _) in given.curves.items():
        assert not np.shares_memory(built.rotations[name][1], V)
        assert not built.rotations[name][1].flags.writeable
    assert not built.kernel_constraint.flags.writeable


def test_rows_built_once_keep_each_kernel_constraint_s_columns(prepared):
    """One ``RowsAt`` is read by several designs: a kernel built with one
    constraint is not handed to a design with another."""
    default = mpfc_design.build_day_design("joint", prepared)
    t = mpfc_design.design_transforms(default)
    R = _orthogonal(t.kernel.shape[1], seed=5)
    rotated = mpfc_design.build_day_design(
        "joint", prepared, transforms=_with(t, kernel=t.kernel @ R)
    )
    at = mpfc_design.RowsAt(prepared, prepared.rows)
    first = mpfc_design.design_at(default, prepared, at)
    second = mpfc_design.design_at(rotated, prepared, at)
    np.testing.assert_allclose(first, default.X, rtol=0, atol=1e-12)
    np.testing.assert_allclose(second, rotated.X, rtol=0, atol=1e-12)
    assert not np.allclose(first, second, atol=1e-6)


def test_a_fit_s_readers_take_the_own_columns_of_its_design_s_constraint(prepared):
    """A fit whose design was built with a stored own constraint is read with
    that constraint: the same fit written in another basis of the own history
    (the constraint's odd columns' signs flipped, the coefficients with them)
    gives the same expected counts and linear predictor. Read with the
    computed constraint it would not."""
    fit = mpfc_fit.fit_day("B6", prepared)
    d = fit.design
    t = mpfc_design.design_transforms(d)
    flip = np.where(np.arange(d.n_own) % 2, -1.0, 1.0)
    rotated = mpfc_design.build_day_design(
        "B6", prepared, transforms=_with(t, own=(t.own[0] * flip, t.own[1]))
    )
    np.testing.assert_array_equal(rotated.X, d.X)
    beta = fit.beta.copy()
    beta[:, d.n_shared :] *= flip
    other = dataclasses.replace(fit, design=rotated, beta=beta)
    assert prepared.own_history(d.own_constraint) is prepared.own_history()
    for b in range(fit.cell_ids.size):
        mu, in_fit = mpfc_checks.expected_counts(fit, prepared, b)
        mu_other, in_fit_other = mpfc_checks.expected_counts(other, prepared, b)
        np.testing.assert_array_equal(in_fit, in_fit_other)
        np.testing.assert_allclose(mu_other, mu, rtol=1e-12, atol=0)
        # the misreading the design's constraint prevents
        wrong = d.X @ beta[b, : d.n_shared] + prepared.offset
        wrong = np.exp(
            wrong + prepared.own_history().columns(b) @ beta[b, d.n_shared :]
        )
        assert np.nanmax(np.abs(wrong[in_fit] / mu[in_fit] - 1.0)) > 1e-6
    np.testing.assert_allclose(
        mgcv_comparison.linear_predictor(other, prepared),
        mgcv_comparison.linear_predictor(fit, prepared),
        rtol=0,
        atol=1e-12,
    )


def test_held_out_own_columns_follow_the_training_design_s_constraint(prepared):
    held = np.zeros(len(prepared.rows), dtype=bool)
    held[: len(held) // 3] = True
    window = np.ones(len(prepared.rows), dtype=bool)
    fold = mpfc_comparison._HeldOut(prepared, prepared, held, window)
    _, Z, _ = mpfc_models.own_basis()
    flip = np.where(np.arange(Z.shape[1]) % 2, -1.0, 1.0)
    default = fold.own_columns(0)
    assert fold.own_columns(0, Z) is default
    np.testing.assert_allclose(
        fold.own_columns(0, Z * flip), default * flip, rtol=0, atol=1e-12
    )
    assert fold.own_columns(0) is default
