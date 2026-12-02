"""Content-weighted rates: the observed event rate split by what the events
represent. Nothing is modeled.

The rate series counts when events start (events per at-risk second); the
content series reads what each event represents (its share of content on each
arm). In each cell of a visit clock and each reward state, the
content-weighted rate of a class of arm is the sum, over the events that start
in the cell, of their share on that class, divided by the cell's at-risk
seconds. In point-process terms it is the empirical mark-specific intensity:
the event rate (the ground intensity) split by the events' marks. An event's
shares sum to one, so the classes' rates add up to the cell's event rate,
which is :func:`plain_rates.observed_rates`' rate on the arrival clock.

The rate side is the rate series' cohort rows (``visit_rate.cohort_rows``):
the at-risk seconds, the visits and the counted starts of each bin, as
``visit_rate.axis_counts`` counts them for the observed rates. The content side
is one row per event, with its start and its shares on the classes (for the
paper's classes, ``content.plain_shares.event_class_shares``; this module does
not import the content series, by the package's layering). An event is matched
to the bin that counts its start by the rate design's own rule
(``visit_design.visit_timebins``): the bin whose start is before the event's
start by more than ``visit_design.TIME_TOLERANCE_S`` and whose end is no
earlier than the start less that tolerance. Each event takes its bin's cell
and reward state, so an event at a cell's edge falls where the rate side
counts it. Every event must match a bin that counts a start, and every counted
start exactly one event; otherwise the two sides are not the same events, and
the function raises.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd

from continuum_swr_replay.analysis.regression.sessions import SessionKey
from continuum_swr_replay.analysis.shared_statistics import animal_mean_interval
from continuum_swr_replay.columns import require_columns

from ..series_form import (
    ARRIVAL,
    LEAVING,
    STATES,
    VisitRateSettings,
    cell_index,
    clock_cells,
    state_index,
)
from ..visit_design import EVENT_KINDS, TIME_TOLERANCE_S
from .plain_rates import (
    MIN_AT_RISK_S,
    OBSERVED_STATES,
    no_rate_reasons,
)
from .visit_rate import EXPOSURE, RESPONSE, UNIT, CohortRows

__all__ = [
    "AXES",
    "CURRENT",
    "GROUPINGS",
    "REMOTE",
    "SUM_TOLERANCE",
    "axis_cells",
    "content_weighted_rates",
    "match_events_to_bins",
    "summarize_content_weighted_rates",
]

#: The axes: name -> the clock column of the cohort rows.
AXES: dict[str, str] = {"arrival": ARRIVAL, "leaving": LEAVING}
#: The two groupings of the content: the two-way split and the classes.
GROUPINGS: tuple[str, str] = ("two_way", "classes")
#: The two parts of the two-way split: the current arm and everything else.
CURRENT, REMOTE = "current", "remote"
#: The most a cell's summed content may differ from its number of events.
SUM_TOLERANCE = 1e-8
#: The event's start (s) on the content side.
EVENT_START = "event_start_s"
#: The event's identifier on the content side.
EVENT_ID = "event_id"

#: Each place in ``series_form.STATES`` -> its name in ``OBSERVED_STATES``.
_STATE_NAMES = {STATES.index(v): k for k, v in OBSERVED_STATES.items()}


def axis_cells(
    axis: str, settings: VisitRateSettings | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """An axis' points and cells (s), as ``plain_rates.arrival_cells`` makes
    the arrival clock's: the clock's cells (``series_form.clock_cells``) with
    the last cell's end set to ``inf`` (it also holds every row beyond the
    clock's range, so it has no defined end).

    Parameters
    ----------
    axis : {"arrival", "leaving"}
    settings : VisitRateSettings, optional
        The run's settings; by default the series'.

    Returns
    -------
    points : np.ndarray, shape (n_cells,)
    edges : np.ndarray, shape (n_cells + 1,)
    """
    if axis not in AXES:
        raise ValueError(f"axis must be one of {sorted(AXES)}: {axis!r}")
    points, edges = clock_cells(AXES[axis], settings or VisitRateSettings())
    edges = edges.copy()
    edges[-1] = np.inf
    return points, edges


def match_events_to_bins(
    bins: pd.DataFrame, events: pd.DataFrame, *, where: str = ""
) -> np.ndarray:
    """The bin of each event: the bin that counts its start.

    Parameters
    ----------
    bins : pd.DataFrame, shape (n_bins, ...)
        One session's cohort rows of one kind (``bin_start_s``,
        ``bin_end_s``, ``count``), the bins not overlapping.
    events : pd.DataFrame, shape (n_events, ...)
        The same session's events of the kind (``event_id``,
        ``event_start_s``).
    where : str
        The session, for the messages.

    Returns
    -------
    np.ndarray of int, shape (n_events,)
        Each event's row position in ``bins``.

    Raises
    ------
    ValueError
        If an event's start lies in no bin, or in a bin that counts no start;
        if a bin counts another number of starts than the events matched to
        it; or if an event is listed twice.
    """
    require_columns(bins, ["bin_start_s", "bin_end_s", RESPONSE], "the cohort rows")
    require_columns(events, [EVENT_ID, EVENT_START], "the events")
    if events[EVENT_ID].duplicated().any():
        raise ValueError(f"{where}: an event is listed twice")
    start = bins["bin_start_s"].to_numpy(dtype=float)
    end = bins["bin_end_s"].to_numpy(dtype=float)
    count = bins[RESPONSE].to_numpy(dtype=float)
    order = np.argsort(start, kind="stable")
    if np.any(start[order][1:] < end[order][:-1] - TIME_TOLERANCE_S):
        raise ValueError(f"{where}: the bins overlap")
    t = events[EVENT_START].to_numpy(dtype=float)
    if not len(bins) and len(events):
        raise ValueError(
            f"{where}: {len(events)} event(s) match no bin that counts a start "
            "(the session has no bins); the rate side does not count them"
        )
    # the last bin whose start is before the event's by more than the tolerance
    k = np.searchsorted(start[order] + TIME_TOLERANCE_S, t, side="left") - 1
    found = k >= 0
    position = np.where(found, order[np.clip(k, 0, None)], -1)
    found &= t <= end[np.clip(position, 0, None)] + TIME_TOLERANCE_S
    found &= count[np.clip(position, 0, None)] > 0
    if not found.all():
        missed = events.loc[~found, EVENT_ID].tolist()
        raise ValueError(
            f"{where}: {len(missed)} event(s) match no bin that counts a start "
            f"(first {missed[:3]}); the rate side does not count them"
        )
    matched = np.bincount(position, minlength=len(bins))
    differ = np.flatnonzero(matched != count)
    if differ.size:
        raise ValueError(
            f"{where}: {differ.size} bin(s) count another number of starts than "
            f"the events matched to them (counted {count[differ][:3].tolist()}, "
            f"matched {matched[differ][:3].tolist()})"
        )
    return position


def _session_events(
    key: SessionKey,
    rows: CohortRows,
    shares: pd.DataFrame,
    classes: Sequence[str],
    edges: np.ndarray,
    clock: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """One session's bins and events, each with its cell and state."""
    where = "session " + "/".join(key)
    bins = rows.rows
    require_columns(bins, [EXPOSURE, UNIT, clock], "the cohort rows")
    cell = cell_index(bins[clock].to_numpy(dtype=float), edges, name=clock)
    state = state_index(bins)
    position = match_events_to_bins(bins, shares, where=where)
    at_bins = pd.DataFrame(
        {
            "cell": cell,
            "state": state,
            "visit": bins[UNIT].to_numpy(),
            "at_risk_s": bins[EXPOSURE].to_numpy(dtype=float),
            "events": bins[RESPONSE].to_numpy(dtype=float),
        }
    )
    events = pd.DataFrame(
        {
            "cell": cell[position],
            "state": state[position],
            **{c: shares[c].to_numpy(dtype=float) for c in classes},
        }
    )
    return at_bins, events


def content_weighted_rates(
    cohort: Mapping[SessionKey, CohortRows],
    shares: Mapping[SessionKey, pd.DataFrame],
    classes: Sequence[str],
    *,
    current: str = CURRENT,
    axis: str = "arrival",
    min_at_risk_s: float = MIN_AT_RISK_S,
    settings: VisitRateSettings | None = None,
) -> pd.DataFrame:
    """Each animal's content-weighted rate by kind, reward state, cell of a
    visit clock and class of content: the events' summed share on the class
    per at-risk second.

    The at-risk seconds, events and visits of a cell are those that
    ``plain_rates.observed_rates`` reads (``visit_rate.axis_counts`` of the
    same rows). An animal's rate is given wherever it has at-risk time in
    the cell (no threshold by default: the lines run to the arrival and the
    leaving point, the lead, 2026-12-02; ``min_at_risk_s`` sets one), and not
    in the last, open-ended cell; the reasons are those of
    ``observed_rates``. No row is left out.

    Parameters
    ----------
    cohort : mapping of (animal, session_date, epoch) to CohortRows
        Each session's cohort rows of one event kind (the rate series'
        ``cohorts/<animal>__<kind>.pkl``).
    shares : mapping of (animal, session_date, epoch) to pd.DataFrame
        The same sessions' events of the kind, one row per event:
        ``event_id``, ``event_start_s`` and one column per class of
        ``classes``, the event's share on it (summing to one).
    classes : sequence of str
        The classes of content, in order; they partition the arms.
    current : str
        The class of the current arm; the two-way split is it and the sum of
        the others (:data:`REMOTE`).
    axis : {"arrival", "leaving"}
        The visit clock (:data:`AXES`).
    min_at_risk_s : float
        ``plain_rates.MIN_AT_RISK_S`` by default.
    settings : VisitRateSettings, optional
        The clock's axis constant (the series' default).

    Returns
    -------
    pd.DataFrame
        One row per animal, state (``plain_rates.OBSERVED_STATES``), cell,
        grouping (:data:`GROUPINGS`) and content (``current`` and
        :data:`REMOTE` in ``"two_way"``; each class in ``"classes"``):
        ``animal``, ``kind``, ``axis``, ``state``, ``cell``, ``point``,
        ``cell_start_s``, ``cell_end_s``, ``grouping``, ``content``,
        ``at_risk_s``, ``visits`` (each session's visits apart), ``events``
        (the cell's counted starts), ``content_events`` (the events' summed
        share on the content), ``event_rate`` and ``rate`` (``events`` and
        ``content_events`` per at-risk second; NaN without a rate) and
        ``why_no_rate`` (``""`` with a rate).

    Raises
    ------
    ValueError
        If the sessions are not of one event kind; the two sides do not hold
        the same sessions; ``current`` is not a class; an event is not matched
        to exactly one counted start or a start to one event
        (:func:`match_events_to_bins`); or a cell's summed content differs
        from its number of events by more than :data:`SUM_TOLERANCE`.
    """
    kinds = sorted({rows.kind for rows in cohort.values()})
    if len(kinds) != 1 or kinds[0] not in EVENT_KINDS:
        raise ValueError(f"the sessions of one event kind, not {kinds}")
    if set(cohort) != set(shares):
        raise ValueError(
            "the cohort and the shares hold other sessions: "
            f"{sorted(set(cohort) ^ set(shares))[:3]}"
        )
    classes = list(classes)
    if current not in classes:
        raise ValueError(f"current ({current!r}) must be one of {classes}")
    remote = [c for c in classes if c != current]
    points, edges = axis_cells(axis, settings)
    n_cells = points.size
    out = []
    for animal in sorted({key[0] for key in cohort}):
        keys = [key for key in cohort if key[0] == animal]
        bins, events = [], []
        for key in keys:
            b, e = _session_events(
                key, cohort[key], shares[key], classes, edges, AXES[axis]
            )
            bins.append(b.assign(session=len(bins)))
            events.append(e)
        b, e = pd.concat(bins), pd.concat(events)
        e[REMOTE] = e[remote].sum(axis=1)
        full = pd.MultiIndex.from_product(
            [range(len(STATES)), range(n_cells)], names=["state", "cell"]
        )
        at = b.groupby(["state", "cell"])[["at_risk_s", "events"]].sum()
        at = at.reindex(full, fill_value=0.0)
        visits = (
            b.groupby(["state", "cell", "session"])["visit"]
            .nunique()
            .groupby(["state", "cell"])
            .sum()
            .reindex(full, fill_value=0)
        )
        mass = e.groupby(["state", "cell"])[[*classes, REMOTE]].sum()
        mass = mass.reindex(full, fill_value=0.0)
        gap = np.abs(mass[classes].sum(axis=1) - at["events"])
        if (gap > SUM_TOLERANCE).any():
            raise ValueError(
                f"{animal}: a cell's summed content differs from its number of "
                f"events by {float(gap.max()):.3g}"
            )
        frame = pd.DataFrame(
            {
                "state": [_STATE_NAMES[s] for s in full.get_level_values("state")],
                "cell": full.get_level_values("cell"),
                "at_risk_s": at["at_risk_s"].to_numpy(),
                "visits": visits.to_numpy(dtype=int),
                "events": at["events"].to_numpy(),
            }
        )
        cell = frame["cell"].to_numpy()
        frame["point"] = points[cell]
        frame["cell_start_s"] = edges[cell]
        frame["cell_end_s"] = edges[cell + 1]
        for grouping, names in zip(
            GROUPINGS, ([current, REMOTE], classes), strict=True
        ):
            for name in names:
                out.append(
                    frame.assign(
                        animal=animal,
                        grouping=grouping,
                        content=name,
                        content_events=mass[name].to_numpy(),
                    )
                )
    table = pd.concat(out, ignore_index=True)
    at_risk = table["at_risk_s"].to_numpy(dtype=float)
    open_ended = ~np.isfinite(table["cell_end_s"].to_numpy(dtype=float))
    table["why_no_rate"] = no_rate_reasons(at_risk, open_ended, min_at_risk_s)
    has = table["why_no_rate"].to_numpy() == ""
    for column, numerator in (("event_rate", "events"), ("rate", "content_events")):
        table[column] = np.divide(
            table[numerator].to_numpy(dtype=float),
            at_risk,
            out=np.full(len(table), np.nan),
            where=has,
        )
    table["kind"] = kinds[0]
    table["axis"] = axis
    return table[
        [
            "animal",
            "kind",
            "axis",
            "state",
            "cell",
            "point",
            "cell_start_s",
            "cell_end_s",
            "grouping",
            "content",
            "at_risk_s",
            "visits",
            "events",
            "content_events",
            "event_rate",
            "rate",
            "why_no_rate",
        ]
    ]


def summarize_content_weighted_rates(rates: pd.DataFrame) -> pd.DataFrame:
    """The content-weighted rate over the animals, by the rule of
    ``plain_rates.summarize_observed_rates``: the mean of the rates of the
    animals that have one, with the t interval over them
    (``shared_statistics.animal_mean_interval``; NaN with fewer than two),
    and their number (``n_animals_with_value``).

    Parameters
    ----------
    rates : pd.DataFrame
        :func:`content_weighted_rates` of one kind or more, concatenated.

    Returns
    -------
    pd.DataFrame
        One row per kind, axis, state, cell, grouping and content: those
        columns, ``point``, ``cell_start_s``, ``cell_end_s``, ``estimate``,
        ``low``, ``high`` (NaN where no animal has a rate), ``n_animals`` and
        ``n_animals_with_value`` (with a rate), ``n_animals_without_rate``,
        ``animals_without_rate``
        (comma-separated), and ``at_risk_s``, ``events`` and
        ``content_events`` summed over the animals.
    """
    animals = sorted(rates["animal"].unique())
    keys = ["kind", "axis", "state", "cell", "grouping", "content"]
    first = ["point", "cell_start_s", "cell_end_s"]
    out = []
    for key, rows in rates.groupby(keys, sort=False):
        rate = rows.set_index("animal")["rate"]
        has = rate.index[np.isfinite(rate.to_numpy(dtype=float))]
        without = sorted(set(animals) - set(has))
        summary = animal_mean_interval(rate)
        out.append(
            {
                **dict(zip(keys, key, strict=True)),
                **{c: rows[c].iloc[0] for c in first},
                **{c: summary[c] for c in ("estimate", "low", "high")},
                "n_animals": len(animals) - len(without),
                "n_animals_with_value": len(animals) - len(without),
                "n_animals_without_rate": len(without),
                "animals_without_rate": ",".join(without),
                "at_risk_s": rows["at_risk_s"].sum(),
                "events": rows["events"].sum(),
                "content_events": rows["content_events"].sum(),
            }
        )
    return pd.DataFrame(out)
