"""The observed rate of content by place: how much content of each kind falls
on each place per at-risk second. Nothing is modeled.

The rate series counts how often events start; the content series says where
the content of each event lies. Their observed tables are over the same events
and the same cells, so the two multiply: the *content* on a place in a cell is
the sum, over the events of the cell, of each event's share on the place (an
event with half of its content on a place counts one half there), and its
*rate* is that sum over the cell's at-risk seconds. The places hold the nine
arms and an event's shares sum to 1, so the places' rates sum to the rate of
events.

- :func:`observed_content_rates`: by cell of a visit clock (the time since
  arrival, the time until leaving), from ``rate.plain_rates.observed_rates``
  and ``content.plain_shares.observed_shares``. Its rows have the columns of
  the observed rates with ``place``, so the readers of those (a cell's rate
  over another cell's) read one place's rows as they read the events'.
- :func:`observed_count_content_rates`: by value of a visit count (the visits
  since a patch switch), from ``rate.plain_rates.observed_count_rates`` and
  ``content.plain_shares.observed_count_shares``.
- :func:`count_rate_ratios`: each animal's rate at one value of a count over
  its rate at every other value, with the lowest and the highest animal.

**One event, two clocks.** The content series places an event in a cell by the
event's own time and the rate series by the time of the bin it starts in, so a
few events sit in the neighboring cell of the other table (their totals are the
same, which is checked). The content of a cell is the content series' and the
at-risk seconds are the rate series'.

The functions take the tables and the names of the places; this module imports
neither series.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from continuum_swr_replay.columns import require_columns

__all__ = [
    "CONTENT",
    "PLACE",
    "count_rate_ratios",
    "observed_content_rates",
    "observed_count_content_rates",
]

#: The column that names the place (a class of arm) of a row.
PLACE = "place"
#: The column of the content on the place: the summed shares of the events.
CONTENT = "content"

_CELL = ["animal", "kind", "axis", "state", "cell_start_s", "cell_end_s"]
_COUNT = ["animal", "kind", "count", "n"]


def _require_same_events(
    rates: pd.DataFrame, shares: pd.DataFrame, by: list[str]
) -> None:
    """Refuse two tables that do not count the same events in each group."""
    of_rate = rates.groupby(by)["events"].sum()
    of_content = shares.groupby(by)["events"].sum().reindex(of_rate.index).fillna(0)
    differ = of_rate.index[~np.isclose(of_rate, of_content)]
    if len(differ):
        raise ValueError(
            "The rate table and the content table do not count the same events "
            f"(by {by}): {list(differ[:5])}. They are of different cohorts."
        )


def _content_on(merged: pd.DataFrame, place: str) -> np.ndarray:
    """The summed share on ``place`` of the events of each row: the mean share
    over the events that have the place, times those events."""
    events = merged[f"events_with_{place}"].fillna(0).to_numpy(dtype=float)
    share = merged[f"share_{place}"].to_numpy(dtype=float)
    if np.any((events > 0) & ~np.isfinite(share)):
        raise ValueError(
            f"A row with events has no share on {place!r}: the shares were made "
            "with a minimum number of events; the content needs every event."
        )
    return events * np.where(events > 0, share, 0.0)


def _by_place(
    merged: pd.DataFrame, keep: list[str], places: Sequence[str]
) -> pd.DataFrame:
    """One row per row of ``merged`` and place, with the content and its rate
    (NaN where the rate table has no rate)."""
    with_rate = merged["rate"].notna().to_numpy()
    parts = []
    for place in places:
        content = _content_on(merged, place)
        with np.errstate(divide="ignore", invalid="ignore"):
            rate = content / merged["at_risk_s"].to_numpy(dtype=float)
        part = merged[keep].copy()
        part[PLACE] = place
        part[CONTENT] = content
        part["rate"] = np.where(with_rate, rate, np.nan)
        parts.append(part)
    return pd.concat(parts, ignore_index=True)


def _share_columns(places: Sequence[str]) -> list[str]:
    return [f"{stem}_{place}" for place in places for stem in ("share", "events_with")]


def observed_content_rates(
    rates: pd.DataFrame, shares: pd.DataFrame, places: Sequence[str]
) -> pd.DataFrame:
    """Each animal's observed rate of content on each place, by kind, reward
    state and cell of a visit clock.

    Parameters
    ----------
    rates : pd.DataFrame
        ``rate.plain_rates.observed_rates`` of both kinds: each animal's
        events and at-risk seconds in each cell.
    shares : pd.DataFrame
        ``content.plain_shares.observed_shares``, made with every event (a
        minimum of one event): each animal's mean share on each place in the
        same cells. Its rows of an axis the rates do not have (the event's
        length) are not read.
    places : sequence of str
        The places (``content.plain_shares.ARM_CLASSES``).

    Returns
    -------
    pd.DataFrame
        One row per animal, kind, axis, state, cell and place: the rates'
        ``animal``, ``kind``, ``axis``, ``state``, ``cell``, ``point``,
        ``cell_start_s``, ``cell_end_s``, ``at_risk_s`` and ``why_no_rate``;
        ``events`` (the content series' events in the cell), ``place``,
        ``content`` (the summed shares of those events on the place) and
        ``rate`` (``content`` per at-risk second; NaN where the rates have
        none).

    Raises
    ------
    ValueError
        If a column is missing, the two tables do not have the same cells or
        do not count the same events in each animal, kind, axis and state, or
        a cell with events has no share.
    """
    require_columns(
        rates,
        [*_CELL, "cell", "point", "at_risk_s", "events", "rate", "why_no_rate"],
        "the observed rates",
    )
    require_columns(
        shares, [*_CELL, "events", *_share_columns(places)], "the observed shares"
    )
    shares = shares[shares["axis"].isin(rates["axis"].unique())]
    _require_same_events(rates, shares, ["animal", "kind", "axis", "state"])
    merged = rates.drop(columns="events").merge(
        shares[[*_CELL, "events", *_share_columns(places)]],
        on=_CELL,
        how="outer",
        validate="one_to_one",
        indicator=True,
    )
    if (merged["_merge"] != "both").any():
        raise ValueError(
            "The rate table and the content table do not have the same cells: "
            f"{int((merged['_merge'] != 'both').sum())} rows are in one only."
        )
    keep = [*_CELL[:4], "cell", "point", *_CELL[4:], "at_risk_s", "why_no_rate"]
    return _by_place(merged, [*keep, "events"], places)


def observed_count_content_rates(
    rates: pd.DataFrame, shares: pd.DataFrame, places: Sequence[str]
) -> pd.DataFrame:
    """Each animal's observed rate of content on each place, by kind and value
    of a visit count.

    Parameters
    ----------
    rates : pd.DataFrame
        ``rate.plain_rates.observed_count_rates`` of both kinds: each animal's
        events and at-risk seconds at each value of a count.
    shares : pd.DataFrame
        ``content.plain_shares.observed_count_shares``, made with every event:
        each animal's mean share on each place at each value with an event.
    places : sequence of str
        The places.

    Returns
    -------
    pd.DataFrame
        One row per animal, kind, count, value and place: ``animal``,
        ``kind``, ``count``, ``n``, ``at_risk_s``, ``why_no_rate``, ``events``
        (0 at a value with at-risk time and no event), ``place``, ``content``
        and ``rate`` (as :func:`observed_content_rates`).

    Raises
    ------
    ValueError
        If a column is missing, the content table has a value of a count the
        rate table lacks, the two do not count the same events in each animal,
        kind and count, or a value with events has no share.
    """
    require_columns(
        rates,
        [*_COUNT, "at_risk_s", "events", "rate", "why_no_rate"],
        "the observed count rates",
    )
    require_columns(
        shares,
        [*_COUNT, "events", *_share_columns(places)],
        "the observed count shares",
    )
    _require_same_events(rates, shares, ["animal", "kind", "count"])
    merged = rates.drop(columns="events").merge(
        shares[[*_COUNT, "events", *_share_columns(places)]],
        on=_COUNT,
        how="outer",
        validate="one_to_one",
        indicator=True,
    )
    if (merged["_merge"] == "right_only").any():
        raise ValueError(
            "The content table has values of a count with no at-risk time in "
            "the rate table."
        )
    merged["events"] = merged["events"].fillna(0)
    return _by_place(merged, [*_COUNT, "at_risk_s", "why_no_rate", "events"], places)


def count_rate_ratios(
    rates: pd.DataFrame, count: str, value: float, amount: str = CONTENT
) -> pd.DataFrame:
    """Each animal's rate at one value of a visit count over its rate at every
    other value, and the lowest and highest animal, by kind and place.

    An animal's rate over several values is its amount summed over them, over
    its at-risk seconds summed over them.

    Parameters
    ----------
    rates : pd.DataFrame
        :func:`observed_count_content_rates`, or a table with its columns
        ``animal``, ``kind``, ``place``, ``count``, ``n``, ``at_risk_s`` and
        ``amount`` (the observed count rates of the events, with one place
        and the events as the amount).
    count : str
        The count's name (the ``count`` column).
    value : float
        The value of the count read against every other value.
    amount : str
        The column that is counted: :data:`CONTENT` by default.

    Returns
    -------
    pd.DataFrame
        One row per kind and place: ``kind``, ``place``, ``lowest``,
        ``highest`` (the animals' ratios), ``lowest_animal``,
        ``highest_animal``, ``n_animals`` (with at-risk time at the value and
        a positive rate at the other values) and ``n_animals_below_one``.

    Raises
    ------
    ValueError
        If a column is missing, the count has no row, or no animal of a kind
        and place has a ratio.
    """
    require_columns(
        rates,
        ["animal", "kind", PLACE, "count", "n", "at_risk_s", amount],
        "the rates by a count",
    )
    rows = rates[rates["count"] == count]
    if rows.empty:
        raise ValueError(f"No row of the count {count!r}.")
    at_value = np.isclose(rows["n"].to_numpy(dtype=float), value)
    keys = ["kind", PLACE, "animal"]
    parts = {
        name: part.groupby(keys)[[amount, "at_risk_s"]].sum()
        for name, part in (("value", rows[at_value]), ("others", rows[~at_value]))
    }
    rate = {
        name: (part[amount] / part["at_risk_s"].where(part["at_risk_s"] > 0))
        for name, part in parts.items()
    }
    ratio = (rate["value"] / rate["others"].where(rate["others"] > 0)).dropna()
    out = []
    for (kind, place), group in ratio.groupby(level=["kind", PLACE], sort=False):
        by_animal = group.droplevel(["kind", PLACE])
        out.append(
            {
                "kind": kind,
                PLACE: place,
                "lowest": float(by_animal.min()),
                "highest": float(by_animal.max()),
                "lowest_animal": by_animal.idxmin(),
                "highest_animal": by_animal.idxmax(),
                "n_animals": len(by_animal),
                "n_animals_below_one": int((by_animal < 1).sum()),
            }
        )
    wanted = rows[["kind", PLACE]].drop_duplicates()
    if len(out) != len(wanted):
        raise ValueError(
            f"No animal has a ratio at {count} = {value:g} for some kind and place."
        )
    return pd.DataFrame(out)
