"""The contract of the per-event content response.

A content fit asks how an event's non-local mass is distributed over the nine
candidate arms. The response is the per-event share: ``arm_fraction`` divides
the event's decoded time bins on each arm by its real-arm bin total, so every
event contributes exactly 1.0 however long it ran (the reason is in
``docs/content_series.md``, "The form").

:func:`validate_fraction_response` enforces that contract where the event x arm
table is read (``table_contracts``).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from pandas.api.types import is_bool_dtype, is_numeric_dtype

from continuum_swr_replay.tables.columns import require_columns

__all__ = [
    "FRACTION_SUM_TOLERANCE",
    "validate_fraction_response",
]


#: How far an event's candidate fractions may sum from 1.0. The builder divides
#: exact integer counts by one event-level integer total, so the only admissible
#: departure is float rounding over at most nine terms.
FRACTION_SUM_TOLERANCE = 1e-9


def validate_fraction_response(
    frame: pd.DataFrame,
    response_col: str,
    *,
    event_col: str = "event_id",
    table_label: object = "the content table",
    tolerance: float = FRACTION_SUM_TOLERANCE,
) -> None:
    """Enforce the fraction contract on the loaded table, before any fit.

    Every event either has the response defined on all of its candidates, where
    the values lie in [0, 1] and sum to 1.0, or has it undefined on all of them
    (the event decoded to junction bins only, and is dropped by the common
    cohort). An event with the response defined on some candidates and not
    others would be fit as a partial allocation whose total is neither 1 nor
    zero, so it raises rather than being silently rescaled.

    Parameters
    ----------
    frame : pd.DataFrame
        Long-format candidate rows, one row per event x candidate.
    response_col : str
        The fraction column to check.
    event_col : str, optional
        Event grouping key.
    table_label : object, optional
        Table path or name, quoted in the error messages.
    tolerance : float, optional
        Absolute tolerance on the per-event sum and on the [0, 1] bounds.

    Raises
    ------
    ValueError
        If the column is absent, non-numeric, out of bounds, partially defined
        within an event, or does not sum to 1.0 within ``tolerance``.
    """
    require_columns(
        frame,
        [response_col],
        f"canonical content table {table_label} (regenerate it with the current "
        "prepare script, or pass --response hard_count)",
    )
    series = frame[response_col]
    if not is_numeric_dtype(series) or is_bool_dtype(series):
        raise ValueError(
            f"Canonical content table {table_label} requires {response_col} to "
            f"be numeric, got dtype {series.dtype}"
        )

    values = series.to_numpy(dtype=float)
    defined = np.isfinite(values)
    if (~defined & ~np.isnan(values)).any():
        raise ValueError(
            f"Canonical content table {table_label} has non-finite "
            f"{response_col} values that are not missing"
        )
    out_of_range = defined & ((values < -tolerance) | (values > 1.0 + tolerance))
    if out_of_range.any():
        raise ValueError(
            f"Canonical content table {table_label} has {int(out_of_range.sum())} "
            f"{response_col} value(s) outside [0, 1]; worst is "
            f"{values[out_of_range][np.argmax(np.abs(values[out_of_range] - 0.5))]:.6g}"
        )

    per_event = (
        pd.DataFrame({event_col: frame[event_col].to_numpy(), "_value": values})
        .groupby(event_col, observed=True, sort=False)["_value"]
        .agg(["size", "count", "sum"])
    )
    partial = per_event["count"].gt(0) & per_event["count"].lt(per_event["size"])
    if partial.any():
        raise ValueError(
            f"Canonical content table {table_label} defines {response_col} on "
            f"only some candidates of {int(partial.sum())} event(s) "
            f"(e.g. {list(per_event.index[partial][:3])}); the fraction must be "
            "defined for every candidate of an event or for none of it"
        )
    complete = per_event["count"].eq(per_event["size"])
    deviation = (per_event.loc[complete, "sum"] - 1.0).abs()
    off = deviation > tolerance
    if off.any():
        worst = deviation[off].idxmax()
        raise ValueError(
            f"Canonical content table {table_label} has {int(off.sum())} event(s) "
            f"whose {response_col} does not sum to 1.0 within {tolerance:g}; "
            f"worst is event {worst!r} at {per_event.loc[worst, 'sum']:.12g}"
        )
