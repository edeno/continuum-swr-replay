"""What every part of the behavior summary shares: the tags of its values,
the note a value read through a refusing per-term gate carries, the checks
that refuse a build, and how the rate and the content series builders read a
series run's summary tables and name their rows' values."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from continuum_swr_replay.analysis.replay_models.contrast_aggregation import (
    MAX_UNIDENTIFIED_SHARE,
    MIN_SESSIONS_PER_TERM,
)
from continuum_swr_replay.analysis.replay_models.series_readings import as_ratio
from continuum_swr_replay.data_loaders.epoch_register import analyzed_animals
from continuum_swr_replay.reported.formatting import format_number
from continuum_swr_replay.reported.values import Tags, Value

TAGS = {
    "dwell": Tags(("3.11",)),
    "anchoring": Tags(("3.1",)),
    "estimators": Tags(("3.1", "3.6", "3.7"), ("content_estimators",)),
    "estimators_anchoring": Tags(("3.1",), ("content_estimators",)),
    "leaf_ladder": Tags(("3.7",), ("uncertainty_content",)),
    "choice": Tags(("3.4",)),
    "stay_leave": Tags(("3.5",)),
    "ripple_power": Tags(("3.8",)),
    "content_reward": Tags(("3.2",)),
    "content_value": Tags(("3.6",)),
    "content_uncertainty": Tags(("3.7",)),
    "content_reward_value": Tags(("3.2", "3.6")),
    "content_reward_uncertainty": Tags(("3.2", "3.7")),
    "rate_cohort": Tags(("3.12",), ("6",)),
    "rate_reward": Tags(("3.13",), ("3g",)),
    "rate_reward_curve": Tags(("3.13",), ("S4b",)),
    "rate_visit_time": Tags(("3.14",), ("S4c",)),
    "rate_leaving": Tags(("3.14",), ("S4m",)),
    "rate_after_swr": Tags(("3.15",), ("6a",)),
    "rate_after_no_swr": Tags(("3.15",), ("6a",)),
    "rate_next_kind": Tags(("3.16",), ("6b",)),
    "rate_reward_history": Tags(("3.3",), ("S4n",)),
    "rate_drift": Tags(("3.17",), ("S4o",)),
    "rate_rule_change": Tags(("3.17",), ("S4f",)),
    "rate_patch_stay": Tags(("3.17",), ("S4g",)),
    "rate_value_only": Tags(("3.18",), ("S4d",)),
    "rate_value_joint": Tags(("3.18",)),
    "rate_uncertainty": Tags(("3.19",), ("S4e",)),
    "rate_wells": Tags(("3.20",), ("S4h",)),
    "rate_heldout": Tags(("3.21",), ("S4p",)),
    "rate_heldout_visit_time": Tags(("3.14", "3.21"), ("3h", "S4p")),
    "rate_heldout_reward": Tags(("3.13", "3.21"), ("3h", "S4p")),
    "rate_heldout_clustering": Tags(("3.15", "3.21"), ("6e", "S4p")),
    "rate_heldout_wells": Tags(("3.20", "3.21"), ("S4p",)),
    "rate_heldout_slow": Tags(("3.17", "3.21"), ("S4p",)),
    "rate_heldout_reward_history": Tags(("3.3", "3.21"), ("S4p",)),
    "rate_heldout_value": Tags(("3.18", "3.21"), ("S4p",)),
    "rate_heldout_uncertainty": Tags(("3.19", "3.21"), ("S4i",)),
    "rate_heldout_value_smooth": Tags(("3.18", "3.21"), ("S4i",)),
    "rate_heldout_evidence": Tags(("3.19", "3.21"), ("S4i",)),
    "rate_heldout_variants": Tags(("3.21",), ("S4i",)),
    "rate_heldout_rival": Tags(("3.3", "3.18", "3.21")),
    "rate_observed": Tags(("3.14",), ("3e",)),
    "rate_kind_clock": Tags(("3.14",)),
    "rate_clock_arrival": Tags(("3.14",), ("S4c",)),
    "rate_clock_leaving": Tags(("3.14",), ("S4m",)),
    "content_series_where": Tags(("3.22",), ("5a",)),
    "content_series_even": Tags(("3.22",), ("5b",)),
    "content_series_current": Tags(("3.22",), ("5c",)),
    "content_series_previous": Tags(("3.23",), ("5d",)),
    "content_series_reward": Tags(("3.24",), ("5e",)),
    "content_series_successive": Tags(("3.25",), ("6d",)),
    "content_series_value": Tags(("3.26",), ("S5q",)),
    "content_series_heldout": Tags(("3.26",), ("S5p",)),
    "content_series_heldout_arm_role": Tags(("3.22", "3.23", "3.26"), ("5f", "S5p")),
    "content_series_heldout_visit_time": Tags(("3.22", "3.26"), ("5f", "S5p")),
    "content_series_heldout_reward": Tags(("3.24", "3.26"), ("5f", "S5p")),
    "content_series_heldout_recency": Tags(("3.23", "3.26"), ("5f", "S5p")),
    "content_series_heldout_previous_event": Tags(("3.25", "3.26"), ("6e", "S5p")),
}
"""Each group of values: the questions it answers and the figures that show it."""


def _gate_note(statistics: Mapping[str, Any], term: str) -> str | None:
    """Why the values read from a gated statistic are pending, or None.

    The per-term session gate refuses a term when it keeps too few sessions or
    leaves out too large a share of them
    (:attr:`~continuum_swr_replay.analysis.replay_models.contrast_aggregation.TermSessionGate.refusal`),
    and the audited aggregates publish no row for such a term. The values read
    here over the kept sessions are then kept and marked pending.
    """
    if not statistics["gate_refuses"]:
        return None
    return (
        f"the per-term session gate refuses {term}: it keeps fewer than "
        f"{MIN_SESSIONS_PER_TERM} sessions, or leaves out more than "
        f"{format_number(MAX_UNIDENTIFIED_SHARE, 'pct')} of the sessions with a fit"
    )


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _require_every_animal(n_animals: float, what: str) -> None:
    """Refuse a statistic that does not span every analyzed animal."""
    expected = len(analyzed_animals())
    _require(
        n_animals == expected,
        f"{what}: {n_animals} animals, not the {expected} analyzed",
    )


# --- reading a series run's summaries (the rate and the content series) ------------

BY_ANIMAL, BY_DAY = "animal", "day"
JOINT, VALUE_ONLY = "joint", "Q-value"
"""The model with every term and the value-only model (value alone on the base)."""

COMPLETENESS = ("partial", "animals_planned", "animals_read")
"""The columns every summary table of a run carries that say whether it was
read whole."""

#: The summaries' ``tested`` labels of a value over the animals, by key word.
TESTED = {"swr": "SWR", "no_swr": "No SWR", "difference": "SWR minus No SWR"}
TESTED_TEXT = {
    "swr": "SWR events",
    "no_swr": "No SWR events",
    "difference": "SWR less No SWR (each animal's difference, then summarized)",
}
KIND_WORDS = ("swr", "no_swr")
"""The key words of the two kinds of event (:data:`TESTED`'s, less the
difference)."""

ESTIMATE_TEXT = {
    BY_ANIMAL: "the mean over the animals of the animal fits' values",
    BY_DAY: "the animal-balanced mean of the day fits' values",
}
FIT_BY_TEXT = {
    BY_ANIMAL: (
        "one fit per animal; the mean over the animals with the t interval on "
        "A - 1 degrees of freedom (95 %)"
    ),
    BY_DAY: (
        "one fit per recording day; the animal-balanced mean over the days with "
        "the 95 % interval of the nested bootstrap (animals, then their days), "
        "t-corrected over the animals"
    ),
}


def _require_whole(table: pd.DataFrame, name: str) -> None:
    """Refuse a summary table that was not made from every planned piece."""
    missing = [c for c in COMPLETENESS if c not in table.columns]
    if missing:
        raise ValueError(f"The summary table {name!r} lacks {missing}.")
    if table["partial"].astype(bool).any():
        raise ValueError(
            f"The summary table {name!r} is partial: a planned piece of the "
            "run was not read, so it is not over the whole run."
        )
    for planned, read in (
        table[["animals_planned", "animals_read"]].drop_duplicates().itertuples(False)
    ):
        if planned != read:
            raise ValueError(
                f"The summary table {name!r} is over the animals {read}, not "
                f"every planned animal ({planned})."
            )


def read_series_summaries(
    folder: Path, names: Iterable[str], optional: Iterable[str] = ()
) -> dict[str, pd.DataFrame]:
    """The summary tables ``names`` of a series run's ``folder``, and those of
    ``optional`` it holds, each read whole (:func:`_require_whole`).

    Raises
    ------
    FileNotFoundError
        Naming every table of ``names`` the folder lacks.
    ValueError
        If a table is partial or not over every planned animal.
    """
    files = {name: folder / f"{name}.parquet" for name in names}
    missing = [str(p) for p in files.values() if not p.is_file()]
    if missing:
        raise FileNotFoundError(f"The summaries lack {', '.join(missing)}.")
    files |= {
        name: path
        for name in optional
        if (path := folder / f"{name}.parquet").is_file()
    }
    tables = {name: pd.read_parquet(path) for name, path in files.items()}
    for name, table in tables.items():
        _require_whole(table, name)
    return tables


def _rows_where(table: pd.DataFrame, **where: object) -> pd.DataFrame:
    """The rows of ``table`` with the columns ``where``."""
    mask = np.ones(len(table), dtype=bool)
    for column, wanted in where.items():
        mask &= (table[column] == wanted).to_numpy()
    return table[mask]


def _one_row(table: pd.DataFrame, name: str, **where: object) -> pd.Series:
    """The one row of ``table`` with the columns ``where``; refuse none or many."""
    rows = _rows_where(table, **where)
    if len(rows) != 1:
        raise ValueError(
            f"The summary table {name!r} has {len(rows)} rows with {where}; "
            "the builder reads exactly one."
        )
    return rows.iloc[0]


def _finite(row: pd.Series, columns: tuple[str, ...], what: str) -> None:
    bad = [c for c in columns if not np.isfinite(float(row[c]))]
    if bad:
        raise ValueError(f"{what}: {bad} not finite in the stored summary.")


def _without_value_note(row: pd.Series, what: str) -> str | None:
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


def _not_stored_value(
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


def _summary_values(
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
    _finite(row, ("estimate", "low", "high"), what)
    note = _without_value_note(row, what)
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


def _bounded(
    make: Callable[..., Value],
    key: str,
    numbers: Mapping[str, float],
    what: str,
    interval: str,
    unit: str,
    tags: Tags,
) -> list[Value]:
    """A positive number (a rate or a ratio) and its two bounds, ``sig2``."""
    _finite(pd.Series(numbers), ("estimate", "low", "high"), what)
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
