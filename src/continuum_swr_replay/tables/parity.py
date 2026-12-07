"""Keyed table-to-table parity checks shared across the pipeline.

One implementation of "does this table match that table, row for row" so the
regeneration manifest's baseline gate and the golden-baseline refactor check
speak the same language instead of forking parity engines. A table is compared
against a reference on its registered row key: structural drift (differing key
set, row count, or schema) always raises; per-column value drift raises unless
the column is in an explicitly declared allowlist.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from continuum_swr_replay.paths import BASENAME_TO_TABLE, CANONICAL_TABLE_BASENAMES
from continuum_swr_replay.tables.covariate_registry import row_keys
from continuum_swr_replay.tables.io import read_table

__all__ = [
    "TableParity",
    "compare_table_roots",
    "diff_table",
    "table_problems",
]


def diff_table(
    candidate: pd.DataFrame,
    baseline: pd.DataFrame,
    *,
    keys: list[str],
    label: str,
    expected_drift_columns: frozenset[str] = frozenset(),
    expected_added_columns: Sequence[str] = (),
    atol: float = 1e-9,
) -> dict[str, object]:
    """Diff `candidate` against `baseline` on `keys`; raise on undeclared drift.

    Structural drift (column set, row count, key set) always raises. Float
    columns are compared with absolute tolerance `atol` (0.0 for exact) and
    must agree on NaN positions; integer, boolean, and object columns are
    compared exactly, because a float cast silently loses integer precision
    above 2**53 (`stop_id` is a uint64 hash, so almost every value is above it).
    A column that drifts and is not in `expected_drift_columns` raises. Returns
    the per-column drift report.

    `expected_added_columns` names columns a *new* table version may carry that
    the baseline does not -- the case where a pipeline gains a covariate and the
    frozen baseline must stay frozen. Those columns are excluded from the
    comparison; any other candidate-only column, and any baseline-only column,
    still raises. Declaring a column that the candidate does not actually carry
    is not an error, so one declaration can cover a multi-table gate where only
    one table gained the columns.
    """
    added = set(expected_added_columns)
    candidate_only = set(candidate.columns) - set(baseline.columns)
    baseline_only = set(baseline.columns) - set(candidate.columns)
    if baseline_only or (candidate_only - added):
        raise ValueError(
            f"{label}: column set differs from baseline "
            f"(candidate-only={sorted(candidate_only - added)}, "
            f"baseline-only={sorted(baseline_only)}); "
            f"declared additions={sorted(added)}"
        )
    candidate = candidate.drop(columns=sorted(candidate_only))
    if len(candidate) != len(baseline):
        raise ValueError(f"{label}: {len(candidate)} rows vs baseline {len(baseline)}")
    cand = candidate.set_index(keys).sort_index()
    base = baseline.set_index(keys).sort_index()
    if not cand.index.equals(base.index):
        raise ValueError(f"{label}: {keys} key set differs from baseline")
    base = base[cand.columns]
    drifted: dict[str, object] = {}
    for column in cand.columns:
        cseries = cand[column]
        bseries = base[column]
        if pd.api.types.is_float_dtype(cseries) and pd.api.types.is_float_dtype(
            bseries
        ):
            cvals = cseries.to_numpy(dtype=float, na_value=np.nan)
            bvals = bseries.to_numpy(dtype=float, na_value=np.nan)
            nan_mismatch = int((np.isnan(cvals) != np.isnan(bvals)).sum())
            diff = np.abs(cvals - bvals)
            max_abs = float(np.nanmax(diff)) if diff.size else 0.0
            if max_abs > atol or nan_mismatch:
                drifted[column] = {
                    "max_abs_diff": max_abs,
                    "nan_position_mismatch": nan_mismatch,
                }
        else:
            # Integer/boolean/object: compared exactly. Integers must not go
            # through the float path -- above 2**53 the cast is lossy and a
            # one-unit change compares equal. NaN, None, and pd.NA all read as
            # missing and must compare equal to each other, so missing entries
            # are normalized to None first (pd.NA also propagates through `!=`
            # and would make the comparison raise).
            c_missing = cseries.isna().to_numpy()
            b_missing = bseries.isna().to_numpy()
            c_obj = cseries.astype(object).to_numpy()
            b_obj = bseries.astype(object).to_numpy()
            c_obj[c_missing] = None
            b_obj[b_missing] = None
            mismatch = int((c_obj != b_obj).sum())
            missing_mismatch = int((c_missing != b_missing).sum())
            if mismatch:
                drifted[column] = {
                    "n_mismatch": mismatch,
                    "missing_position_mismatch": missing_mismatch,
                }
    undeclared = sorted(set(drifted) - expected_drift_columns)
    if undeclared:
        raise ValueError(
            f"{label}: drifted from baseline in undeclared columns {undeclared}; "
            "declare them if the change is intended, otherwise this is a regression"
        )
    return drifted


@dataclass(frozen=True)
class TableParity:
    """One table of two roots compared (:func:`compare_table_roots`).

    Attributes
    ----------
    drift : dict
        :func:`diff_table`'s report: the declared columns that drifted.
    problems : tuple of str
        Every way the table differs (:func:`table_problems`); empty when it
        matches.
    n_rows : int
        The candidate's rows.
    attrs_moved : tuple of str
        The ``attrs`` keys whose values differ (only with ``attrs=True``).
    missing : str or None
        Why the table could not be read under one of the roots (only with
        ``collect=True``; otherwise the ``FileNotFoundError`` is raised).
    """

    drift: dict[str, object] = field(default_factory=dict)
    problems: tuple[str, ...] = ()
    n_rows: int = 0
    attrs_moved: tuple[str, ...] = ()
    missing: str | None = None


def table_problems(
    cand: pd.DataFrame,
    ref: pd.DataFrame,
    *,
    keys: list[str],
    label: str,
    expected_drift_columns: frozenset[str] = frozenset(),
    expected_added_columns: Sequence[str] = (),
    atol: float = 1e-9,
    layout: bool = False,
) -> tuple[dict[str, object], list[str]]:
    """Every way `cand` differs from `ref`, and :func:`diff_table`'s drift report.

    The values are compared by :func:`diff_table` on the sorted row key; its
    error, when it raises, is one problem (and the drift report is then empty).
    With `layout`, this also requires the same columns in the same order, the
    same dtype per column, and the same rows in the same on-disk order, so a
    change that turns an int column into float, reorders columns or rows, or
    casts to category is a difference too.

    Returns
    -------
    drift : dict
        :func:`diff_table`'s report.
    problems : list of str
        Empty when the tables are the same.
    """
    problems = []
    if layout:
        if list(cand.columns) != list(ref.columns):
            problems.append(
                f"column list/order differs: candidate {list(cand.columns)} "
                f"vs reference {list(ref.columns)}"
            )
        dtypes = [
            f"{c}: {cand[c].dtype} vs {ref[c].dtype}"
            for c in cand.columns
            if c in ref.columns and cand[c].dtype != ref[c].dtype
        ]
        if dtypes:
            problems.append(f"dtype differs: {dtypes}")
    drift: dict[str, object] = {}
    try:
        drift = diff_table(
            cand,
            ref,
            keys=keys,
            label=label,
            expected_drift_columns=expected_drift_columns,
            expected_added_columns=expected_added_columns,
            atol=atol,
        )
    except ValueError as error:
        problems.append(str(error))
    else:
        if layout:
            cand_keys = cand[keys].reset_index(drop=True)
            ref_keys = ref[keys].reset_index(drop=True)
            if not cand_keys.astype(object).equals(ref_keys.astype(object)):
                problems.append(f"row order differs on {keys}")
    return drift, problems


def compare_table_roots(
    candidate_root: Path,
    baseline_root: Path,
    table_basenames: Sequence[str] = CANONICAL_TABLE_BASENAMES,
    *,
    expected_drift_columns: frozenset[str] = frozenset(),
    expected_added_columns: Sequence[str] = (),
    atol: float = 1e-9,
    keys: Mapping[str, Sequence[str]] | None = None,
    layout: bool = False,
    attrs: bool = False,
    restrict: Callable[[pd.DataFrame], pd.DataFrame] | None = None,
    label_prefix: str = "baseline parity: ",
    collect: bool = False,
) -> dict[str, TableParity]:
    """Compare every named canonical table under two roots, keyed by its row key.

    Both roots share the flat layout every pipeline root and frozen baseline
    has (``paths.table_path``): each table is ``read_table(root / basename)``.
    Each table is compared by :func:`table_problems`.

    Parameters
    ----------
    candidate_root, baseline_root : Path
    table_basenames : sequence of str
        The tables, compared in this order.
    expected_drift_columns, expected_added_columns, atol
        As :func:`diff_table` takes them. ``expected_drift_columns`` applies to
        *every* table; if you need to allow a column to move in one table but
        not another, call this per table rather than declaring it globally.
        ``expected_added_columns`` is global in the same way, but harmless to
        over-declare: a name the table does not carry is simply not matched,
        so declaring one table's new columns does not weaken the check on the
        others.
    keys : mapping of str to sequence of str, optional
        Each table's key columns; default its registered row key
        (``covariate_registry.row_keys``).
    layout : bool
        As :func:`table_problems` takes it: also the column order, the dtypes
        and the on-disk row order.
    attrs : bool
        Also list the ``attrs`` keys whose values differ (``attrs_moved``),
        against the baseline as read (before `restrict`); they are listed, not
        counted as problems.
    restrict : callable, optional
        Applied to each baseline table before the comparison (its index then
        reset), such as a cut to a slice's sessions.
    label_prefix : str
        Put before the table's name in its messages.
    collect : bool
        Compare every table and report each one's problems, and a table that
        cannot be read. By default a table absent under either root raises
        ``FileNotFoundError`` (via ``read_table``) rather than being skipped --
        a partial baseline is a hard error, not a pass -- and the first table
        with a problem raises ``ValueError`` with its problems.

    Returns
    -------
    dict of str to TableParity
        By table name, in the order of `table_basenames`.
    """
    report: dict[str, TableParity] = {}
    for basename in table_basenames:
        table_keys = list(
            row_keys(table=BASENAME_TO_TABLE[basename])
            if keys is None
            else keys[basename]
        )
        try:
            cand = read_table(candidate_root / basename)
            base_all = read_table(baseline_root / basename)
        except FileNotFoundError as error:
            if not collect:
                raise
            report[basename] = TableParity(missing=str(error))
            continue
        base = (
            base_all if restrict is None else restrict(base_all).reset_index(drop=True)
        )
        drift, problems = table_problems(
            cand,
            base,
            keys=table_keys,
            label=f"{label_prefix}{basename}",
            expected_drift_columns=expected_drift_columns,
            expected_added_columns=expected_added_columns,
            atol=atol,
            layout=layout,
        )
        if problems and not collect:
            raise ValueError("; ".join(problems))
        moved = (
            sorted(
                k
                for k in set(cand.attrs) | set(base_all.attrs)
                if cand.attrs.get(k) != base_all.attrs.get(k)
            )
            if attrs
            else []
        )
        report[basename] = TableParity(
            drift=drift,
            problems=tuple(problems),
            n_rows=len(cand),
            attrs_moved=tuple(moved),
        )
    return report
