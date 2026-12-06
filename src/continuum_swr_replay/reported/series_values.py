"""How the builders of a series run's summaries make their values: one row of a
summary table, and the values a row gives (an estimate, its bounds and the
animals behind it). The rate, the content and the mPFC series builders share
them."""

from __future__ import annotations

from collections.abc import Callable, Mapping

import numpy as np
import pandas as pd

from continuum_swr_replay.analysis.replay_models.series_readings import as_ratio
from continuum_swr_replay.reported.values import Tags, Value


def rows_where(table: pd.DataFrame, **where: object) -> pd.DataFrame:
    """The rows of ``table`` with the columns ``where``."""
    mask = np.ones(len(table), dtype=bool)
    for column, wanted in where.items():
        mask &= (table[column] == wanted).to_numpy()
    return table[mask]


def one_row(table: pd.DataFrame, name: str, **where: object) -> pd.Series:
    """The one row of ``table`` with the columns ``where``; refuse none or many."""
    rows = rows_where(table, **where)
    if len(rows) != 1:
        raise ValueError(
            f"The summary table {name!r} has {len(rows)} rows with {where}; "
            "the builder reads exactly one."
        )
    return rows.iloc[0]


def finite(row: pd.Series, columns: tuple[str, ...], what: str) -> None:
    bad = [c for c in columns if not np.isfinite(float(row[c]))]
    if bad:
        raise ValueError(f"{what}: {bad} not finite in the stored summary.")


def without_value_note(row: pd.Series, what: str) -> str | None:
    """Why a value read from a summary row with units of the fit without a
    value is pending, or None."""
    n = int(row.get("n_units_without_value", 0))
    if n == 0:
        return None
    reasons = [
        f"{c.removeprefix('n_without_value_').replace('_', ' ')} {int(row[c])}"
        for c in row.index
        if c.startswith("n_without_value_") and row[c] > 0
    ]
    return f"{what}: {n} units of the fit have no value ({', '.join(reasons)})"


def not_stored_value(
    make: Callable[..., Value],
    key: str,
    what: str,
    items: list[str],
    tags: Tags | None = None,
) -> Value:
    """The count of ``items`` (each a name) a run does not hold, named in the
    description after ``what``."""
    return make(
        key,
        len(items),
        "count",
        "count",
        f"{what}: " + (", ".join(items) or "none"),
        tags=tags,
    )


def summary_values(
    make: Callable[..., Value],
    key: str,
    row: pd.Series,
    what: str,
    interval: str,
    unit: str,
    tags: Tags,
    *,
    positive: bool = False,
    ratio: bool = False,
) -> list[Value]:
    """The estimate, the two bounds, the animals with the estimate's sign (with
    ``positive``, the animals with a positive value) and the animals with a
    value of one summary row, each described by ``what``; with ``ratio``, the
    estimate and bounds as ratios (``series_readings.as_ratio``). A row with
    units of the fit without a value makes pending values."""
    finite(row, ("estimate", "low", "high"), what)
    note = without_value_note(row, what)
    style = "sig2s"
    if ratio:
        row = pd.Series({**row.to_dict(), **as_ratio(row)})
        style = "sig2"
    if positive:
        counted, column, word = (
            "animals with a positive value (a gain above zero)",
            "n_animals_positive",
            "animals_positive",
        )
    else:
        counted, column, word = (
            "animals whose own value has the estimate's sign"
            + (" (is on the estimate's side of 1)" if ratio else ""),
            "n_animals_same_sign",
            "animals_same_sign",
        )
    shared = {"tags": tags, "pending": note}
    return [
        make(key, row["estimate"], "quantity", style, what, unit, **shared),
        make(
            f"{key}_low",
            row["low"],
            "quantity",
            style,
            f"{what}: lower bound of {interval}",
            unit,
            **shared,
        ),
        make(
            f"{key}_high",
            row["high"],
            "quantity",
            style,
            f"{what}: upper bound of {interval}",
            unit,
            **shared,
        ),
        make(
            f"{key}_{word}",
            row[column],
            "count",
            "count",
            f"{what}: {counted}",
            **shared,
        ),
        make(
            f"{key}_animals",
            row["n_animals"],
            "count",
            "count",
            f"{what}: animals with a value",
            **shared,
        ),
    ]


def bounded(
    make: Callable[..., Value],
    key: str,
    numbers: Mapping[str, float],
    what: str,
    interval: str,
    unit: str,
    tags: Tags,
) -> list[Value]:
    """A positive number (a rate or a ratio) and its two bounds, ``sig2``."""
    finite(pd.Series(numbers), ("estimate", "low", "high"), what)
    return [
        make(key, numbers["estimate"], "quantity", "sig2", what, unit, tags=tags),
        *(
            make(
                f"{key}_{bound}",
                numbers[bound],
                "quantity",
                "sig2",
                f"{what}: {word} bound of {interval}",
                unit,
                tags=tags,
            )
            for bound, word in (("low", "lower"), ("high", "upper"))
        ),
    ]
