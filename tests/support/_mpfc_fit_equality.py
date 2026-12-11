"""Field-by-field equality of two mPFC day fits and of their designs, for the
tests of the mPFC store (``mpfc.io.save_day_fit``, ``load_day_fit``)."""

from __future__ import annotations

import numpy as np

from continuum_swr_replay.analysis.replay_models.mpfc import design as mpfc_design
from continuum_swr_replay.analysis.replay_models.mpfc import fit as mpfc_fit


def same(a, b) -> bool:
    """Exact equality of nested mappings, sequences and numbers, NaN equal to
    NaN (a field such as ``collinearity`` may hold one); a mapping's keys in
    any order."""
    if isinstance(a, dict) or isinstance(b, dict):
        return (
            isinstance(a, dict)
            and isinstance(b, dict)
            and a.keys() == b.keys()
            and all(same(a[k], b[k]) for k in a)
        )
    if isinstance(a, list | tuple) or isinstance(b, list | tuple):
        return (
            type(a) is type(b)
            and len(a) == len(b)
            and all(same(x, y) for x, y in zip(a, b, strict=True))
        )
    if isinstance(a, float) and isinstance(b, float) and a != a and b != b:
        return True
    return a == b


def _array(a, b, what: str) -> None:
    a, b = np.asarray(a), np.asarray(b)
    assert a.shape == b.shape, f"{what}: shape {a.shape} != {b.shape}"
    assert a.dtype == b.dtype, f"{what}: dtype {a.dtype} != {b.dtype}"
    assert np.array_equal(a, b, equal_nan=a.dtype.kind == "f"), what


def assert_same_design(
    a: mpfc_design.DayDesign, b: mpfc_design.DayDesign, *, matrix: bool = True
) -> None:
    """Every field equal: arrays exactly (NaN equal to NaN), the base and
    pooled designs by their names, bases and standardizations; ``X`` when
    ``matrix``."""
    if matrix:
        _array(a.X, b.X, "X")
    assert a.model == b.model
    assert a.coef_names == b.coef_names
    assert a.n_own == b.n_own
    assert list(a.term_columns) == list(b.term_columns)
    for key in a.term_columns:
        _array(a.term_columns[key], b.term_columns[key], f"term_columns[{key}]")
    assert len(a.blocks) == len(b.blocks)
    for i, (x, y) in enumerate(zip(a.blocks, b.blocks, strict=True)):
        _array(x.columns, y.columns, f"block {i} columns")
        _array(x.S, y.S, f"block {i} S")
    assert a.block_names == b.block_names
    assert a.block_terms == b.block_terms
    _array(a.log_penalties, b.log_penalties, "log_penalties")
    _array(a.held, b.held, "held")
    assert a.left_out == b.left_out
    assert a.support == b.support
    assert a.kernel_counts == b.kernel_counts
    assert a.terms_left_out == b.terms_left_out
    assert list(a.rotations) == list(b.rotations)
    for name in a.rotations:
        _array(a.rotations[name][0], b.rotations[name][0], f"rotation {name} columns")
        _array(a.rotations[name][1], b.rotations[name][1], f"rotation {name} V")
    for field in ("kernel_constraint", "own_constraint"):
        x, y = getattr(a, field), getattr(b, field)
        assert (x is None) == (y is None), field
        if x is not None:
            _array(x, y, field)
    for which in ("base", "pooled"):
        x, y = getattr(a, which), getattr(b, which)
        assert list(x.coef_names) == list(y.coef_names), which
        assert x.basis_record() == y.basis_record(), which
        assert x.standardization_record() == y.standardization_record(), which


#: The array fields of a ``DayFit``.
ARRAYS = (
    "cell_ids",
    "beta",
    "covariance",
    "n_iter",
    "newton_decrement",
    "rho",
    "at_boundary",
    "in_null_space",
    "in_choice",
    "grid_cells",
    "n_spikes",
)

#: The ``DaySearch`` arrays.
SEARCH_ARRAYS = ("converged", "n_steps", "n_evaluations", "n_iterations")


def assert_same_fit(
    a: mpfc_fit.DayFit, b: mpfc_fit.DayFit, *, matrix: bool = True
) -> None:
    """Every field of two day fits equal (module docstring), the design by
    :func:`assert_same_design`."""
    for field in ARRAYS:
        _array(getattr(a, field), getattr(b, field), field)
    for field in SEARCH_ARRAYS:
        _array(getattr(a.search, field), getattr(b.search, field), f"search.{field}")
    for field in ("choice", "method", "finish", "start", "reason", "n_rounds"):
        assert getattr(a.search, field) == getattr(b.search, field), field
    assert a.search.interleaved_stop == b.search.interleaved_stop
    assert list(a.edf) == list(b.edf)
    for key in a.edf:
        _array(a.edf[key], b.edf[key], f"edf[{key}]")
    for field in (
        "model",
        "day",
        "status",
        "penalty_set",
        "set_aside",
        "why_not_fitted",
        "silent_epochs",
        "cell_terms_left_out",
        "settings",
        "rows_dropped",
        "sessions",
        "n_rows",
        "n_visits",
        "collinearity",
    ):
        x, y = getattr(a, field), getattr(b, field)
        assert x == y if field == "settings" else same(x, y), field
    assert_same_design(a.design, b.design, matrix=matrix)
