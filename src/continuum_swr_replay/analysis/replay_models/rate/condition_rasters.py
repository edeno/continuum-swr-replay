"""Event rasters of the well visits for each question of the rate series, with
the observed rates under them: working views of a rate series run for the lab,
not a paper figure. Nothing is modeled or adjusted.

The input is a run's cohort rows of the two rate kinds (the in-visit bins at
risk the rate models are fitted on, ``visit_cohort.cohort_rows``), one animal
at a time. From them, :func:`animal_tables` and :func:`join_animals` make the
named tables of :data:`TABLES`:

- ``visits``: one row per well visit (``v`` its number), with its length and
  pump onset (``event_rasters.visit_events``), its seconds at risk and the
  visit covariates of the rate models (:data:`VISIT_FIELDS`), the same on
  each of its bins;
- ``events``: one row per counted start (``event`` its number), with its
  visit, kind and clocks (``event_rasters.visit_events``);
- ``exposure_arrival``, ``exposure_leaving``: each visit's seconds at risk in
  cells of :data:`CELL_S` (0.25 s) of the time since arrival (up to 15 s) and
  of the time until leaving (up to 8 s); later bins are not stored;
- ``after_event_references``: one row per past event with time at risk
  within :data:`LAG_END_S` after its end (``reference`` its number), its
  kind, its end in time since arrival and the time from its end to the end
  of the visit. The past events and their lags are the rate models' own:
  the rows' lists of lags (``visit_cohort.SAME_KIND_LAGS`` and
  ``OTHER_KIND_LAGS`` of the SWR rows), the time from a past event's end to
  the start of a bin's time at risk;
- ``after_event_pairs``: each pair of a start and a past event whose end lies
  within :data:`LAG_END_S` before it (a start after two past events is two
  pairs; ``start`` is the start's bin, numbered over every animal's rows);
- ``after_event_exposure``: per animal and kind of the past event, the
  seconds at risk in cells of :data:`LAG_CELL_S` of the time since a past
  event's end (a bin's seconds go to the cells its time at risk covers, at
  most two) and the starts of each kind expected in them from the time since
  arrival and the visit's reward alone (``expected_<kind>``: the seconds
  times the animal's rate in the bin's cell of :data:`BASELINE_CELL_S` of the
  time since arrival, on rewarded or on unrewarded visits).

The rows' clocks (time since arrival, time until leaving) are those of the
middle of a bin; a start is placed at its bin's clocks. A bin's time at risk
must be one stretch (no ``split_at_risk`` bin): the lags are read at its
start and a start ends it.

The pages (:func:`condition_pages`) are the questions' conditions as masks
over the visits, defined here once: the reward of this visit, of the
previous visit, the well's expected reward (thirds and halves of each
animal's visits), the uncertainty about it, the place in the session
(quarters of each session's visit numbers), the trials since a rule change,
the visits since and until a move to another patch, and the well. The axes
end 10 s after arrival (8 s on the two pages of a move between patches) and
6 s before leaving, in rate cells of 0.5 s; the rate after a past event
reaches :data:`LAG_END_S` (3 s) in rate cells of 0.1 s. Their limits
(:meth:`RasterPage.n_on_no_row` counts the visits a page leaves out):

- visits with no expected reward (no behavioral-model row) are on no page of
  the value, the uncertainty, the surprise or the rule change, and an
  epoch's first visit, which has no previous visit, is not on the
  previous-reward page; the visits before a session's first move to another
  patch are not on the page after a move, and those of its last patch are
  not on the page before a move;
- a rate (:func:`condition_rates`, :func:`after_event_rates`) is the starts
  over the seconds at risk of every visit of a condition; the mean of the
  animals (:func:`mean_of_animals`) is given only where every animal has
  time at risk, so a line ends where one animal's time does;
- a raster shows a sample of the visits (:func:`sample_visits`, seeded), and
  with thousands of rows its marks overdraw each other.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Literal, NamedTuple

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc

from continuum_swr_replay.analysis.regression.sessions import SessionKey
from continuum_swr_replay.columns import require_columns
from continuum_swr_replay.data_loaders.constants import WELL_PATCH_MAPPING
from continuum_swr_replay.decoding.identifiers import nwb_file_name, session_name
from continuum_swr_replay.tables.session_keys import SESSION_COLUMNS

from ..series_form import (
    ARRIVAL,
    LEAVING,
    PAST_OUTCOME_COLUMNS,
    TRIAL,
    UNIT,
    VISIT_REWARDED,
    WELL,
)
from ..visit_cohort import (
    EXPOSURE,
    OTHER_KIND_LAGS,
    RESPONSE,
    SAME_KIND_LAGS,
    CohortRows,
)
from ..visit_covariates import (
    AFTER_PATCH_SWITCH,
    AFTER_RULE_CHANGE,
    BEFORE_PATCH_SWITCH,
    SINCE_PATCH_SWITCH,
    SINCE_RULE_CHANGE,
    UNCERTAINTY,
    UNTIL_PATCH_SWITCH,
    VALUE,
)
from .event_rasters import visit_events

__all__ = [
    "AfterEventRates",
    "AnimalTables",
    "BASELINE_CELL_S",
    "CELL_S",
    "CLOCK_COLUMNS",
    "ConditionRates",
    "DARKEST",
    "DRAWN_ENDS_S",
    "KINDS",
    "LAG_CELL_S",
    "LAG_END_S",
    "PER_ANIMAL",
    "RasterPage",
    "SEED",
    "TABLES",
    "VISIT_FIELDS",
    "after_event_pairs_of",
    "after_event_rates",
    "animal_codes",
    "animal_tables",
    "condition_pages",
    "condition_rates",
    "count_starts",
    "join_animals",
    "lag_cells",
    "mean_of_animals",
    "past_event_ends",
    "sample_past_events",
    "sample_visits",
    "value_steps",
    "within_animal_parts",
]

#: The kinds, in the order the pages draw them.
KINDS: tuple[str, ...] = ("No SWR", "SWR")
#: Each kind's name in a column name (``expected_<name>``).
_KIND_NAMES = {"No SWR": "no_swr", "SWR": "swr"}
#: The kind of the past events each list of lags of the SWR rows holds.
_HISTORY = {"SWR": SAME_KIND_LAGS, "No SWR": OTHER_KIND_LAGS}

#: The width (s) of the cells the exposure tables store, on both clocks, and
#: how far each clock's stored cells reach (s).
CELL_S = 0.25
_STORED_ENDS_S = {"arrival": 15.0, "leaving": 8.0}
#: The cells of a rate: this many stored cells each (0.5 s).
RATE_CELLS = 2
#: Where each clock's axis ends on a page (s), unless a page sets another
#: arrival end (:attr:`RasterPage.arrival_end_s`).
DRAWN_ENDS_S: dict[str, float] = {"arrival": 10.0, "leaving": 6.0}
#: The clocks: the column of the events table that holds each.
CLOCK_COLUMNS: dict[str, str] = {"arrival": "since_s", "leaving": "until_s"}
#: The cells (s) of the time since arrival that the expected rate after a
#: past event reads (each animal's rate in a cell, rewarded and unrewarded).
BASELINE_CELL_S = 0.5
#: The cells (s) of the time since a past event's end, how far they reach,
#: and how many make a cell of a rate.
LAG_CELL_S, LAG_END_S, LAG_RATE_CELLS = 0.05, 3.0, 2
#: The visits of each animal a raster shows, and the seed of the sample.
PER_ANIMAL, SEED = 400, 0

#: The bins' columns (``visit_design.VISIT_BIN_COLUMNS``) that no constant names.
_BIN_START, _BIN_END, _RISK_START = "bin_start_s", "bin_end_s", "risk_start_s"
#: The two forms of a progression of conditions (:attr:`RasterPage.darkest`).
DARKEST = ("first", "last")
#: Two ends of past events of one visit within this (s) are one event's end,
#: seen from two bins (the lags carry rounding).
_SAME_END_S = 5e-4
#: Past events of one kind of one visit end at least this far apart (s):
#: closer than 0.01 s is less than any event's length.
_MIN_END_GAP_S = 0.01
#: The rounding (s) by which a past event's end may precede its visit's arrival.
_ARRIVAL_ROUNDING_S = 1e-6
#: The bins' column that marks a bin whose time at risk is in two pieces.
_SPLIT_AT_RISK = "split_at_risk"

#: A visit's covariate columns (the same on each of its bins) and their
#: names in the visits table.
VISIT_FIELDS: dict[str, str] = {
    VISIT_REWARDED: "rewarded",
    WELL: "well",
    TRIAL: "visit_index",
    SINCE_RULE_CHANGE: "trials_since_rule_change",
    AFTER_RULE_CHANGE: "after_first_rule_change",
    SINCE_PATCH_SWITCH: "visits_since_switch",
    AFTER_PATCH_SWITCH: "after_first_switch",
    UNTIL_PATCH_SWITCH: "visits_until_switch",
    BEFORE_PATCH_SWITCH: "before_a_switch",
    VALUE: "value",
    UNCERTAINTY: "uncertainty",
    **{column: f"previous_reward_{j}" for j, column in enumerate(PAST_OUTCOME_COLUMNS[:3], 1)},
}  # fmt: skip

#: The named tables of :func:`join_animals`.
TABLES: tuple[str, ...] = (
    "visits",
    "events",
    "exposure_arrival",
    "exposure_leaving",
    "after_event_references",
    "after_event_pairs",
    "after_event_exposure",
)

_VISIT_KEYS = [*SESSION_COLUMNS, UNIT]


# --- The tables ----------------------------------------------------------------


def _animal_rows(cohort: Mapping[SessionKey, CohortRows], kind: str) -> pd.DataFrame:
    """One kind's rows of one animal, its sessions in the stored order."""
    other = {key: rows.kind for key, rows in cohort.items() if rows.kind != kind}
    if other or not cohort:
        raise ValueError(
            f"the cohort rows of {kind!r} only: {len(other)} sessions are of "
            f"another kind ({other})"
        )
    return pd.concat([rows.rows for rows in cohort.values()], ignore_index=True)


def lag_cells(
    lag: np.ndarray, seconds: np.ndarray, n_cells: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Split each bin's seconds at risk over the cells of the lag they cover.

    A bin's time at risk is one stretch, from ``lag`` to ``lag + seconds``
    after a past event's end, no longer than a cell (:data:`LAG_CELL_S`), so
    it covers at most two cells. A bin whose time at risk is in two pieces
    (``split_at_risk``) is refused before (:func:`animal_tables`).

    Parameters
    ----------
    lag, seconds : np.ndarray, shape (n_pairs,)
        The lag (s) at the start of each bin's time at risk, and its seconds
        at risk.
    n_cells : int
        The cells kept (from 0).

    Returns
    -------
    cell : np.ndarray of int, shape (n_parts,)
    part : np.ndarray, shape (n_parts,)
        The seconds in that cell (positive).
    pair : np.ndarray of int, shape (n_parts,)
        The bin's place in ``lag``.
    """
    first = (lag / LAG_CELL_S).astype(int)
    in_first = np.minimum(seconds, (first + 1) * LAG_CELL_S - lag)
    cell = np.r_[first, first + 1]
    part = np.r_[in_first, seconds - in_first]
    pair = np.r_[np.arange(len(lag)), np.arange(len(lag))]
    keep = (part > 0) & (cell < n_cells)
    return cell[keep], part[keep], pair[keep]


def past_event_ends(
    visit: np.ndarray,
    ended: np.ndarray,
    name: Callable[[int], str] = lambda v: f"visit {v}",
) -> tuple[np.ndarray, np.ndarray]:
    """Group the (bin, lag) pairs into past events: one per end of a visit.

    The pairs of one past event, seen from its visit's later bins, have one
    end (on the recording's clock) within rounding (:data:`_SAME_END_S`).

    Parameters
    ----------
    visit, ended : np.ndarray, shape (n_pairs,)
        Each pair's visit and its past event's end (s).
    name : callable
        A visit's name in a refusal, from its number.

    Returns
    -------
    order : np.ndarray of int, shape (n_pairs,)
        The pairs sorted by visit, then end (stable).
    new : np.ndarray of bool, shape (n_pairs,)
        In that order, True at the first pair of each past event.

    Raises
    ------
    ValueError
        If two past events of one visit end closer than an event's length
        (:data:`_MIN_END_GAP_S`): the grouping would not be safe.
    """
    order = np.lexsort((ended, visit))
    visit, ended = visit[order], ended[order]
    step = np.diff(visit) != 0
    gap = np.diff(ended)
    new = np.ones(len(visit), bool)
    new[1:] = step | (gap > _SAME_END_S)
    close = np.flatnonzero(new[1:] & ~step & (gap <= _MIN_END_GAP_S))
    if close.size:
        raise ValueError(
            f"{name(int(visit[close[0] + 1]))}: two past events end within "
            f"{_MIN_END_GAP_S} s of each other ({close.size} such pairs of ends in "
            f"{np.unique(visit[close + 1]).size} visits)"
        )
    return order, new


def _flattened(lists: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    """A column of arrow lists: its values and each value's row."""
    arrow = pa.array(lists.array)
    if isinstance(arrow, pa.ChunkedArray):
        arrow = arrow.combine_chunks()
    return (
        pc.list_flatten(arrow).to_numpy(),
        pc.list_parent_indices(arrow).to_numpy(),
    )


class AnimalTables(NamedTuple):
    """One animal's tables (:func:`animal_tables`).

    Attributes
    ----------
    tables : dict of str to pd.DataFrame
        The tables of :data:`TABLES`, numbered from 0.
    n_bins : int
        The animal's bins (the pairs' ``start`` numbers them).
    """

    tables: dict[str, pd.DataFrame]
    n_bins: int


def animal_tables(
    swr: Mapping[SessionKey, CohortRows], no_swr: Mapping[SessionKey, CohortRows]
) -> AnimalTables:
    """The tables of :data:`TABLES` of one animal, numbered from 0 (visits,
    events, past events and bins); :func:`join_animals` numbers them over
    the animals.

    Parameters
    ----------
    swr, no_swr : mapping of (animal, session_date, epoch) to CohortRows
        The animal's stored cohort rows of each kind, in the stored order:
        one set of bins for both kinds (the bins, their visits and their
        seconds at risk agree row by row).

    Returns
    -------
    AnimalTables

    Raises
    ------
    ValueError
        If a cohort holds rows of another kind, a column is missing
        (``columns.require_columns``), the rows are of more than one animal,
        the two kinds' bins differ, a bin's time at risk is in two pieces
        (``split_at_risk``), a bin holds two starts of a kind, a visit's
        reward is not 0 or 1, a visit's covariate changes within it, the
        cohort's session keys do not match its rows', or a past event of the
        lists ends before its visit's arrival or within 0.01 s of another.
        Each message names the session (and the visit, column and count where
        they apply).
    """
    rows = _animal_rows(swr, "SWR")
    other = _animal_rows(no_swr, "No SWR")
    needed = [*_VISIT_KEYS, _BIN_START, _BIN_END, _RISK_START, EXPOSURE, RESPONSE]
    require_columns(
        rows,
        [*needed, ARRIVAL, LEAVING, _SPLIT_AT_RISK, *VISIT_FIELDS, *_HISTORY.values()],
        "the SWR cohort rows",
    )  # fmt: skip
    require_columns(other, needed, "the No SWR cohort rows")
    animals = rows[SESSION_COLUMNS[0]].value_counts().sort_index()
    if len(animals) != 1:
        raise ValueError(
            f"the rows of one animal, not {len(animals)} (rows by animal: "
            f"{animals.to_dict()})"
        )
    animal = str(animals.index[0])
    if len(rows) != len(other):
        raise ValueError(
            f"{animal}: the SWR and No SWR rows are not one set of bins "
            f"({len(rows)} and {len(other)} rows)"
        )
    for column in (*_VISIT_KEYS, _BIN_START, EXPOSURE):
        differ = ~(
            (rows[column] == other[column]).fillna(False)
            | (rows[column].isna() & other[column].isna())
        ).to_numpy(dtype=bool)
        if differ.any():
            raise ValueError(
                f"{_where(rows, int(np.flatnonzero(differ)[0]))}: the SWR and No SWR "
                f"rows are not one set of bins ({column!r} differs in "
                f"{int(differ.sum())} rows)"
            )
    split = rows[_SPLIT_AT_RISK].to_numpy(dtype=bool)
    if split.any():
        raise ValueError(
            f"{_where(rows, int(np.flatnonzero(split)[0]))}: a bin's time at risk is "
            f"in two pieces ({_SPLIT_AT_RISK!r} in {int(split.sum())} bins); the lags "
            "and the pairs read one stretch per bin"
        )
    reward = rows[VISIT_REWARDED].to_numpy(dtype=float)
    odd = ~np.isin(reward, (0.0, 1.0))
    if odd.any():
        raise ValueError(
            f"{_where(rows, int(np.flatnonzero(odd)[0]))}: {VISIT_REWARDED!r} is not "
            f"0 or 1 in {int(odd.sum())} bins"
        )

    lags = {kind: _flattened(rows[column]) for kind, column in _HISTORY.items()}
    rows = rows.assign(**{"SWR": rows[RESPONSE], "No SWR": other[RESPONSE].to_numpy()})
    for kind in KINDS:
        two = rows[kind].to_numpy() > 1
        if two.any():
            raise ValueError(
                f"{_where(rows, int(np.flatnonzero(two)[0]))}: a bin holds two starts "
                f"of {kind!r} ({RESPONSE!r} above 1 in {int(two.sum())} bins)"
            )
    rows["stored_row"] = np.arange(len(rows))
    rows = rows.sort_values([*_VISIT_KEYS, _BIN_START], kind="stable")
    rows = rows.reset_index(drop=True)
    rows["v"] = rows.groupby(_VISIT_KEYS, sort=False).ngroup().to_numpy()

    by_visit = rows.groupby("v", sort=False)
    changing = by_visit[list(VISIT_FIELDS)].nunique(dropna=False) != 1
    if changing.to_numpy().any():
        column = changing.columns[changing.any().to_numpy()][0]
        first = int(np.flatnonzero(changing[column].to_numpy())[0])
        raise ValueError(
            f"{_where(rows, int(np.flatnonzero(rows['v'].to_numpy() == first)[0]))}: "
            f"a visit's covariate {column!r} changes within the visit (in "
            f"{int(changing[column].sum())} visits)"
        )
    visits = (
        by_visit[[*_VISIT_KEYS, *VISIT_FIELDS]].first().rename(columns=VISIT_FIELDS)
    )
    raster_visits, raster_events = visit_events(swr)
    keyed = raster_visits.rename(columns={"visit": UNIT}).astype({UNIT: "int64"})
    joined = (
        visits[_VISIT_KEYS]
        .astype({UNIT: "int64"})
        .merge(keyed, on=_VISIT_KEYS, how="left", validate="one_to_one", indicator=True)
    )
    _require_matched(joined)
    visits["length_s"] = joined["length_s"].to_numpy()
    visits["pump_s"] = joined["pump_s"].to_numpy()
    visits["at_risk_s"] = by_visit[EXPOSURE].sum()
    visits = visits.reset_index().astype({UNIT: "int64"})

    numbers = visits[["v", *_VISIT_KEYS]]
    starts = pd.concat(
        [visit_events(no_swr)[1], raster_events], ignore_index=True
    ).rename(columns={"visit": UNIT})
    starts = starts.astype({UNIT: "int64"}).merge(
        numbers, on=_VISIT_KEYS, how="left", validate="many_to_one", indicator=True
    )
    _require_matched(starts)
    order = np.lexsort((starts["since_s"].to_numpy(), starts["v"].to_numpy()))
    events = starts.iloc[order][["v", "since_s", "until_s", "kind"]]
    events = events.reset_index(drop=True)
    events.insert(0, "event", np.arange(len(events)))
    events.insert(1, "animal", animal)

    exposure = {}
    for clock, column in (("arrival", ARRIVAL), ("leaving", LEAVING)):
        inside = rows[rows[column] < _STORED_ENDS_S[clock]]
        cell = np.floor(inside[column] / CELL_S).astype(int)
        exposure[f"exposure_{clock}"] = (
            inside.groupby([inside["v"], cell.rename("cell")])[EXPOSURE]
            .sum()
            .reset_index()
            .assign(animal=animal)
        )

    references, pairs, lag_exposure = _after_event(rows, lags, animal)
    tables = {
        "visits": visits,
        "events": events,
        **exposure,
        "after_event_references": references,
        "after_event_pairs": pairs,
        "after_event_exposure": lag_exposure,
    }
    return AnimalTables(tables, len(rows))


def _where(rows: pd.DataFrame, i: int) -> str:
    """Row ``i``'s session and well visit, for a refusal."""
    row = rows.iloc[i]
    session = " ".join(str(row[c]) for c in SESSION_COLUMNS)
    return f"session {session}, well visit {row[UNIT]}"


def _require_matched(merged: pd.DataFrame) -> None:
    """Refuse a merge on the visits' keys that left a row unmatched."""
    unmatched = (merged["_merge"] != "both").to_numpy()
    if unmatched.any():
        raise ValueError(
            f"{_where(merged, int(np.flatnonzero(unmatched)[0]))}: the cohort's "
            f"session keys do not match the keys of its rows ({int(unmatched.sum())} "
            "rows unmatched)"
        )


def _after_event(
    rows: pd.DataFrame,
    lags: Mapping[str, tuple[np.ndarray, np.ndarray]],
    animal: str,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """The past events, the pairs and the time at risk after a past event of
    one animal's sorted rows (:func:`animal_tables`)."""
    place = np.empty(len(rows), int)
    place[rows["stored_row"].to_numpy()] = np.arange(len(rows))
    risk_start = rows[_RISK_START].to_numpy()
    since = rows[ARRIVAL].to_numpy()
    middle = (rows[_BIN_START] + rows[_BIN_END]).to_numpy() / 2
    since_risk = since - (middle - risk_start)  # the clock where the lags are read
    # the stratum: the visit's reward (0 or 1) and its cell of the time since
    # arrival, numbered above every cell
    cell_of = np.floor(since / BASELINE_CELL_S).astype(int)
    stratum = (
        rows[VISIT_REWARDED].to_numpy().astype(int) * (cell_of.max(initial=0) + 1)
        + cell_of
    )
    at_risk = np.bincount(stratum, weights=rows[EXPOSURE].to_numpy())
    baseline = {
        kind: np.bincount(
            stratum, weights=rows[kind].to_numpy(), minlength=len(at_risk)
        )
        / np.where(at_risk > 0, at_risk, np.nan)
        for kind in KINDS
    }
    n_cells = round(LAG_END_S / LAG_CELL_S)
    visit = rows["v"].to_numpy()
    seconds_all = rows[EXPOSURE].to_numpy()
    length = (rows[ARRIVAL] + rows[LEAVING]).to_numpy()
    # each visit's first bin, which names it in a refusal
    first_bin = np.full(visit.max(initial=-1) + 1, -1)
    first_bin[visit[::-1]] = np.arange(len(visit))[::-1]
    references, pairs, exposure = [], [], []
    n_references = 0
    for reference_kind in _HISTORY:
        lag, parent = lags[reference_kind]
        at = place[parent]
        at, lag = at[lag < LAG_END_S], lag[lag < LAG_END_S]
        # in the sorted bins' order, so that equal ends are taken in it and
        # not in the stored rows' order
        by_bin = np.argsort(at, kind="stable")
        at, lag = at[by_bin], lag[by_bin]
        order, new = past_event_ends(
            visit[at],
            risk_start[at] - lag,
            lambda v: _where(rows, int(first_bin[v])),
        )
        at, lag = at[order], lag[order]
        ended = since_risk[at] - lag  # in time since arrival
        early = ended <= -_ARRIVAL_ROUNDING_S
        if early.any():
            raise ValueError(
                f"{_where(rows, int(at[early][0]))}: a past {reference_kind} event "
                f"ends before its visit's arrival (in {int(early.sum())} bins' lags, "
                f"{_HISTORY[reference_kind]!r})"
            )
        reference = n_references + np.cumsum(new) - 1
        n_references += int(new.sum())
        seconds = seconds_all[at]
        cell, part, pair = lag_cells(lag, seconds, n_cells)
        table = pd.DataFrame(
            {"reference_kind": reference_kind, "cell": cell, "exposure": part}
        )
        for kind in KINDS:
            table[f"expected_{_KIND_NAMES[kind]}"] = (
                part * baseline[kind][stratum[at[pair]]]
            )
        exposure.append(
            table.groupby(["reference_kind", "cell"])
            .sum()
            .reset_index()
            .assign(animal=animal)
        )
        references.append(
            pd.DataFrame(
                {
                    "reference": reference[new],
                    "animal": animal,
                    "kind": reference_kind,
                    "v": visit[at][new],
                    "ended_since_s": ended[new],
                    "left_s": (length[at] - ended)[new],
                }
            )
        )
        for kind in KINDS:
            hit = rows[kind].to_numpy()[at] > 0
            start_lag = lag[hit] + seconds[hit]  # the start ends the bin's time at risk
            pairs.append(
                pd.DataFrame(
                    {
                        "animal": animal,
                        "reference": reference[hit],
                        "lag_s": start_lag,
                        "kind": kind,
                        "start": at[hit],
                    }
                )[start_lag < LAG_END_S]
            )
    return (
        pd.concat(references, ignore_index=True),
        pd.concat(pairs, ignore_index=True),
        pd.concat(exposure, ignore_index=True),
    )


def join_animals(parts: Sequence[AnimalTables]) -> dict[str, pd.DataFrame]:
    """The animals' tables (:func:`animal_tables`, in the order given) as one
    set: visits, events and past events numbered over the animals, and each
    pair's ``start`` numbered over every animal's bins.

    Returns
    -------
    dict of str to pd.DataFrame
        The tables of :data:`TABLES`; ``visits`` with ``epoch_id``, the
        area-less session name ``{animal}{date}_{epoch}``
        (``decoding.identifiers.session_name``).
    """
    out: dict[str, list[pd.DataFrame]] = {name: [] for name in TABLES}
    n_visits = n_events = n_references = n_bins = 0
    for part, n_part_bins in parts:
        shift = {
            "visits": {"v": n_visits},
            "events": {"event": n_events, "v": n_visits},
            "exposure_arrival": {"v": n_visits},
            "exposure_leaving": {"v": n_visits},
            "after_event_references": {"reference": n_references, "v": n_visits},
            "after_event_pairs": {"reference": n_references, "start": n_bins},
            "after_event_exposure": {},
        }
        for name in TABLES:
            table = part[name].copy()
            for column, by in shift[name].items():
                table[column] = table[column] + by
            out[name].append(table)
        n_visits += len(part["visits"])
        n_events += len(part["events"])
        n_references += len(part["after_event_references"])
        n_bins += n_part_bins
    tables = {
        name: pd.concat(frames, ignore_index=True) for name, frames in out.items()
    }
    visits = tables["visits"]
    visits["epoch_id"] = [
        session_name(nwb_file_name(a, d), e)
        for a, d, e in zip(*(visits[c] for c in SESSION_COLUMNS), strict=True)
    ]
    return tables


# --- The conditions -------------------------------------------------------------


def animal_codes(visits: pd.DataFrame) -> tuple[list[str], np.ndarray]:
    """The animals (sorted) and each visit's animal's place among them,
    shape ``(n_visits,)``."""
    animals = sorted(visits["animal"].unique())
    return animals, visits["animal"].map(
        {a: i for i, a in enumerate(animals)}
    ).to_numpy()


def within_animal_parts(
    values: np.ndarray, n: int, among: np.ndarray, animal: np.ndarray
) -> list[np.ndarray]:
    """``n`` parts of equal numbers of visits by ``values``, within each
    animal, among the visits ``among`` with a finite value; the parts' sizes
    differ by at most one.

    The animal's ``N`` visits are ranked ``r = 1 .. N`` by value, equal
    values in the visits' order (``method="first"``), and the visit of rank
    ``r`` is in part ``((r - 1) n) // N`` (integer arithmetic). Part ``k``
    then holds ``ceil((k + 1) N / n) - ceil(k N / n)`` visits: when ``N`` is
    not a multiple of ``n`` the ``N mod n`` parts one larger are spread
    evenly, the first part always one of them (1000 visits into thirds: 334,
    333, 333; 6 into quarters: 2, 1, 2, 1). With fewer visits than parts,
    the higher parts of that animal are empty.

    Parameters
    ----------
    values : np.ndarray, shape (n_visits,)
    n : int
    among : np.ndarray of bool, shape (n_visits,)
    animal : np.ndarray of int, shape (n_visits,)
        Each visit's animal (:func:`animal_codes`).

    Returns
    -------
    list of np.ndarray of bool, each shape (n_visits,)
        The parts from the lowest values to the highest.
    """
    part = np.full(len(values), -1)
    for a in np.unique(animal):
        of = among & (animal == a) & np.isfinite(values)
        rank = pd.Series(values[of]).rank(method="first").to_numpy().astype(int)
        part[of] = ((rank - 1) * n) // of.sum()
    return [part == i for i in range(n)]


def value_steps(
    values: np.ndarray, edges: Sequence[tuple[float, float]], among: np.ndarray
) -> list[np.ndarray]:
    """The visits of ``among`` with ``lo <= values < hi``, for each
    ``(lo, hi)`` of ``edges``; each mask shape ``(n_visits,)``."""
    return [among & (values >= lo) & (values < hi) for lo, hi in edges]


@dataclass(frozen=True, eq=False)
class RasterPage:
    """One page of rasters: a question's conditions.

    Attributes
    ----------
    name : str
        The page's file name (``raster_<name>``).
    title : str
        The question.
    conditions : tuple of (str, np.ndarray)
        Each condition's title and its visits, a mask of shape
        ``(n_visits,)`` over the visits table, in the order drawn.
    clocks : tuple of str
        The clocks drawn (:data:`CLOCK_COLUMNS`).
    kinds_in_rows : bool
        The kinds in rows and a column per condition and clock, with a line
        per animal; otherwise the kinds (on each clock) in columns and a row
        per condition.
    ordered : bool
        The conditions are steps in an order (drawn on one color scale).
    darkest : {"first", "last"} or None
        The conditions are a progression toward or from an event, drawn in
        shades of each kind's color, darkest at that row (:data:`DARKEST`).
    arrival_end_s : float
        Where the axis of the time since arrival ends (s).
    """

    name: str
    title: str
    conditions: tuple[tuple[str, np.ndarray], ...]
    clocks: tuple[str, ...] = ("arrival",)
    kinds_in_rows: bool = False
    ordered: bool = True
    darkest: Literal["first", "last"] | None = None
    arrival_end_s: float = DRAWN_ENDS_S["arrival"]

    def __post_init__(self) -> None:
        if self.darkest is not None and self.darkest not in DARKEST:
            raise ValueError(
                f"page {self.name!r}: darkest is one of {DARKEST} or None, not "
                f"{self.darkest!r}"
            )

    def ends_s(self) -> dict[str, float]:
        """The end (s) of each clock's axis on this page."""
        return {**DRAWN_ENDS_S, "arrival": self.arrival_end_s}

    def n_on_no_row(self) -> int:
        """The visits that are in none of the page's conditions."""
        masks = np.array([np.asarray(mask, bool) for _, mask in self.conditions])
        return int((~masks.any(axis=0)).sum())


def condition_pages(visits: pd.DataFrame) -> list[RasterPage]:
    """The pages of the visits' conditions, in the order drawn.

    Parameters
    ----------
    visits : pd.DataFrame
        The ``visits`` table of :func:`join_animals`.

    Returns
    -------
    list of RasterPage
    """
    _, animal = animal_codes(visits)
    every = np.ones(len(visits), bool)
    rewarded = (visits["rewarded"] == 1).to_numpy()
    previous = visits["previous_reward_1"].to_numpy()
    value = visits["value"].to_numpy()
    uncertainty = visits["uncertainty"].to_numpy()
    reward_word = {True: "rewarded", False: "unrewarded"}

    progress = (
        visits["visit_index"]
        / visits.groupby("epoch_id")["visit_index"].transform("max").clip(lower=1)
    ).to_numpy()
    quarters = [
        (progress >= i / 4) & ((progress < (i + 1) / 4) | (i == 3)) for i in range(4)
    ]
    trials = visits["trials_since_rule_change"].to_numpy()
    after_rule = (visits["after_first_rule_change"] == 1).to_numpy()
    since = visits["visits_since_switch"].to_numpy()
    after_switch = (visits["after_first_switch"] == 1).to_numpy()
    until = visits["visits_until_switch"].to_numpy()
    before_switch = (visits["before_a_switch"] == 1).to_numpy()
    below, above = within_animal_parts(value, 2, every, animal)

    def thirds(values: np.ndarray) -> tuple[tuple[str, np.ndarray], ...]:
        names = ("lowest third", "middle third", "highest third")
        return tuple(
            zip(names, within_animal_parts(values, 3, every, animal), strict=True)
        )

    rule_steps = value_steps(
        trials, [(0, 5), (5, 15), (15, 30), (30, np.inf)], after_rule
    )
    return [
        RasterPage("over_visit", "Rate over the visit (B1, B4)",
                   (("every visit", every),), ("arrival", "leaving"), kinds_in_rows=True),
        RasterPage("reward", "Rate after a reward on this visit (B2, B3)",
                   (("unrewarded visits", ~rewarded), ("rewarded visits", rewarded)),
                   ("arrival", "leaving"), ordered=False),
        RasterPage("previous_reward", "Rate by the reward on the previous visit (Q-history, lag 1)",
                   tuple((f"previous visit {reward_word[a]}\nthis visit {reward_word[b]}",
                          (previous > 0 if a else previous < 0) & (rewarded if b else ~rewarded))
                         for b in (False, True) for a in (False, True)),
                   ordered=False),
        RasterPage("value", "Rate by the well's expected reward before the outcome (Q-value); "
                   "thirds of each animal's visits", thirds(value)),
        RasterPage("surprise", "Rate by reward and the well's expected reward (Q-surprise); "
                   "halves of each animal's visits",
                   (("unrewarded,\nexpected reward low", ~rewarded & below),
                    ("unrewarded,\nexpected reward high", ~rewarded & above),
                    ("rewarded,\nexpected reward low", rewarded & below),
                    ("rewarded,\nexpected reward high", rewarded & above)),
                   ordered=False),
        RasterPage("uncertainty", "Rate by the uncertainty about the well (Q-uncertainty); "
                   "thirds of each animal's visits", thirds(uncertainty)),
        RasterPage("session", "Rate over the session (Q-drift); quarters of each session's visits",
                   tuple(zip((f"{w} quarter" for w in ("first", "second", "third", "last")),
                             quarters, strict=True))),
        RasterPage("rule_change", "Rate after the reward rule changes (Q-rule-change); "
                   "trials since the change",
                   (("before the first\nchange", (visits["after_first_rule_change"] == 0).to_numpy()),
                    *zip(("trials 0 to 4\nafter a change", "trials 5 to 14", "trials 15 to 29",
                          "trials 30\nor more"), rule_steps, strict=True))),
        RasterPage("patch_switch", "Rate after the animal moves to a new patch "
                   "(Q-patch-switch, Q-first-visit); visits since the move",
                   (("first visit\nafter the move", after_switch & (since == 0)),
                    ("second visit\nafter the move", after_switch & (since == 1)),
                    ("third or later\nafter the move", after_switch & (since >= 2))),
                   darkest="first", arrival_end_s=8.0),
        RasterPage("before_switch", "Rate over the last visits before the animal moves to "
                   "another patch (joint:before-switch); visits until the move",
                   (("earlier visits\nbefore the move", before_switch & (until >= 2)),
                    ("the visit\nbefore the last", before_switch & (until == 1)),
                    ("last visit\nbefore the move", before_switch & (until == 0))),
                   darkest="last", arrival_end_s=8.0),
        RasterPage("wells", "Rate at each well (B7)",
                   tuple((f"well {w}", (visits["well"] == w).to_numpy())
                         for w in sorted(WELL_PATCH_MAPPING)),
                   ordered=False),
    ]  # fmt: skip


# --- What a page draws -----------------------------------------------------------


def sample_visits(
    visits: pd.DataFrame, mask: np.ndarray, rng: np.random.Generator, per_animal: int
) -> np.ndarray:
    """``per_animal`` visits of each animal from ``mask`` (all it has when
    fewer), drawn without replacement, sorted by length (stable).

    Parameters
    ----------
    visits : pd.DataFrame
        The ``visits`` table (``v`` numbered from 0 in its order).
    mask : np.ndarray of bool, shape (n_visits,)
    rng : np.random.Generator
        Drawn from in the animals' order; a page draws its conditions one
        after another from one generator.
    per_animal : int

    Returns
    -------
    np.ndarray of int, shape (n_shown,)
        The visits' numbers, from the shortest.
    """
    animals, code = animal_codes(visits)
    chosen = []
    for a in range(len(animals)):
        of_animal = np.flatnonzero(mask & (code == a))
        chosen.append(
            rng.choice(of_animal, min(per_animal, len(of_animal)), replace=False)
        )
    shown = np.concatenate(chosen)
    return shown[np.argsort(visits["length_s"].to_numpy()[shown], kind="stable")]


def count_starts(
    events: pd.DataFrame, mask: np.ndarray, kind: str, clock: str, end_s: float
) -> int:
    """The starts of ``kind`` in the visits of ``mask`` (shape
    ``(n_visits,)``) before ``end_s`` on ``clock``."""
    return int(
        (
            mask[events["v"].to_numpy()]
            & (events["kind"] == kind).to_numpy()
            & (events[CLOCK_COLUMNS[clock]].to_numpy() < end_s)
        ).sum()
    )


class ConditionRates(NamedTuple):
    """The observed rates of a condition on one clock.

    Attributes
    ----------
    x : np.ndarray, shape (n_cells,)
        The cells' middles (s; negative on the leaving clock).
    rates : dict of str to np.ndarray, each shape (n_animals, n_cells)
        Each kind's starts per second at risk, per animal (sorted); NaN where
        the animal has no time at risk.
    """

    x: np.ndarray
    rates: dict[str, np.ndarray]


def condition_rates(
    tables: Mapping[str, pd.DataFrame], mask: np.ndarray, clock: str, end_s: float
) -> ConditionRates:
    """Each animal's starts per second at risk in cells of ``RATE_CELLS *
    CELL_S`` of ``clock`` up to ``end_s``, over every visit of ``mask``.

    A bin's seconds and starts are in the cell of its clock (the middle of
    the bin).

    Parameters
    ----------
    tables : mapping of str to pd.DataFrame
        :func:`join_animals`' tables.
    mask : np.ndarray of bool, shape (n_visits,)
    clock : {"arrival", "leaving"}
    end_s : float
        A whole number of the rate's cells, within the stored cells.

    Returns
    -------
    ConditionRates

    Raises
    ------
    ValueError
        If ``end_s`` is not a whole number of the rate's cells, or lies past
        the stored cells of ``clock``.
    """
    width = CELL_S * RATE_CELLS
    if not (
        0 < end_s <= _STORED_ENDS_S[clock]
        and np.isclose(end_s / width, round(end_s / width))
    ):
        raise ValueError(
            f"the {clock} axis ends at a whole number of {width} s cells within "
            f"the stored {_STORED_ENDS_S[clock]} s, not at {end_s} s"
        )
    visits, events = tables["visits"], tables["events"]
    exposure = tables[f"exposure_{clock}"]
    animals, code = animal_codes(visits)
    n = round(end_s / CELL_S)
    keep = mask[exposure["v"].to_numpy()] & (exposure["cell"].to_numpy() < n)
    at = code[exposure["v"].to_numpy()[keep]] * n + exposure["cell"].to_numpy()[keep]
    seconds = np.bincount(
        at, weights=exposure[EXPOSURE].to_numpy()[keep], minlength=len(animals) * n
    ).reshape(len(animals), n)
    seconds = seconds.reshape(len(animals), -1, RATE_CELLS).sum(axis=2)
    rates = {}
    t = events[CLOCK_COLUMNS[clock]].to_numpy()
    for kind in KINDS:
        keep = (
            mask[events["v"].to_numpy()]
            & (events["kind"].to_numpy() == kind)
            & (t < end_s)
        )
        at = code[events["v"].to_numpy()[keep]] * n + (t[keep] / CELL_S).astype(int)
        starts = np.bincount(at, minlength=len(animals) * n).reshape(
            len(animals), -1, RATE_CELLS
        )
        starts = starts.sum(axis=2)
        with np.errstate(divide="ignore", invalid="ignore"):
            rates[kind] = np.where(seconds > 0, starts / seconds, np.nan)
    centers = (np.arange(n // RATE_CELLS) + 0.5) * CELL_S * RATE_CELLS
    return ConditionRates(centers if clock == "arrival" else -centers, rates)


def mean_of_animals(rates: np.ndarray) -> np.ndarray:
    """The mean over the animals (rows) of ``rates``, shape ``(n_animals,
    n_cells)``, in the cells where every animal has a finite rate; NaN in
    the others. Shape ``(n_cells,)``."""
    with np.errstate(invalid="ignore"):
        return np.where(np.isfinite(rates).all(axis=0), rates.mean(axis=0), np.nan)


def sample_past_events(
    references: pd.DataFrame,
    kind: str,
    rng: np.random.Generator,
    per_animal: int,
) -> np.ndarray:
    """``per_animal`` past events of ``kind`` of each animal (all it has when
    fewer), drawn without replacement in the animals' order, sorted by the
    time left in the visit after their end (stable).

    Returns
    -------
    np.ndarray of int, shape (n_shown,)
        The past events' ``reference`` numbers; empty when there is none of
        ``kind``.
    """
    of = references[references["kind"] == kind]
    shown = np.concatenate(
        [np.zeros(0, int)]
        + [
            rng.choice(g.to_numpy(), min(per_animal, len(g)), replace=False)
            for _, g in of.groupby("animal")["reference"]
        ]
    )
    left = references["left_s"].to_numpy()
    return shown[np.argsort(left[shown], kind="stable")]


def after_event_pairs_of(
    tables: Mapping[str, pd.DataFrame], reference_kind: str, kind: str
) -> pd.DataFrame:
    """The pairs (``after_event_pairs``) of a start of ``kind`` and a past
    event of ``reference_kind``."""
    pairs = tables["after_event_pairs"]
    past = tables["after_event_references"]["kind"].to_numpy()
    of = past[pairs["reference"].to_numpy()] == reference_kind
    return pairs[of & (pairs["kind"] == kind).to_numpy()]


class AfterEventRates(NamedTuple):
    """The rates after a past event of one kind.

    Attributes
    ----------
    x : np.ndarray, shape (n_cells,)
        The cells' middles (s since the past event's end).
    at_risk : np.ndarray, shape (n_animals, n_cells)
        Each animal's seconds at risk.
    rates, expected : dict of str to np.ndarray, each shape (n_animals, n_cells)
        Each kind's starts per second at risk, observed and expected from the
        time since arrival and the visit's reward alone (not finite where the
        animal has no time at risk).
    """

    x: np.ndarray
    at_risk: np.ndarray
    rates: dict[str, np.ndarray]
    expected: dict[str, np.ndarray]


def after_event_rates(
    tables: Mapping[str, pd.DataFrame], reference_kind: str
) -> AfterEventRates:
    """Each animal's rate of starts of each kind by the time since the end of
    a past event of ``reference_kind``, in cells of ``LAG_RATE_CELLS *
    LAG_CELL_S`` up to :data:`LAG_END_S`, and the rate expected there
    (``after_event_exposure``'s ``expected_<kind>`` over its seconds).

    Parameters
    ----------
    tables : mapping of str to pd.DataFrame
        :func:`join_animals`' tables.
    reference_kind : {"No SWR", "SWR"}

    Returns
    -------
    AfterEventRates
    """
    animals, _ = animal_codes(tables["visits"])
    code = {a: i for i, a in enumerate(animals)}
    n = round(LAG_END_S / LAG_CELL_S)
    exposure = tables["after_event_exposure"]
    of = exposure[exposure["reference_kind"] == reference_kind]

    def per_animal(column: str) -> np.ndarray:
        total = np.bincount(
            of["animal"].map(code) * n + of["cell"],
            weights=of[column],
            minlength=len(animals) * n,
        )
        return total.reshape(len(animals), -1, LAG_RATE_CELLS).sum(axis=2)

    at_risk = per_animal(EXPOSURE)
    rates, expected = {}, {}
    for kind in KINDS:
        these = after_event_pairs_of(tables, reference_kind, kind)
        cell = np.minimum((these["lag_s"] / LAG_CELL_S).astype(int), n - 1)
        starts = np.bincount(
            these["animal"].map(code) * n + cell, minlength=len(animals) * n
        )
        with np.errstate(divide="ignore", invalid="ignore"):
            rates[kind] = (
                starts.reshape(len(animals), -1, LAG_RATE_CELLS).sum(axis=2) / at_risk
            )
            expected[kind] = per_animal(f"expected_{_KIND_NAMES[kind]}") / at_risk
    x = (np.arange(n // LAG_RATE_CELLS) + 0.5) * LAG_CELL_S * LAG_RATE_CELLS
    return AfterEventRates(x, at_risk, rates, expected)
