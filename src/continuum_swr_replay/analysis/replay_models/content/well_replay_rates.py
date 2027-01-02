"""How often each well is replayed, by the visits since the animal was last
there. Nothing is modeled.

The rate series says how often events start at the animal's well, and the
content series how an event's content divides among the arms. How often a
*well* is replayed is the two together: the summed share of the events on the
well's arm per second at risk (an event with half of its content on an arm
counts one half there). It is the quantity of Gillespie et al. (2021, Figure
7), who counted the replays of each arm per trial by the trials since its last
visit; here it is per second, at the wells, for each kind of event.

It is read on the wells of the other patches (the place ``far_well``): the
current well and the other well of its patch are visited in turn while the
animal stays, and their content is about more than how long ago they were
visited. Each well is compared with itself: at each visit the replay expected
of a well is its own rate in the session (its content over the seconds at risk
of the visits when it is a visited far well) times the visit's seconds at
risk, so neither a preferred well nor a session with many events makes a
trend. Every analyzed visit counts, also one without an event.

- :func:`well_visits`: the wells of the other patches at each analyzed visit of
  a session: the content, the seconds at risk and the visits since.
- :func:`well_replay_rates`: each animal's observed over expected replay in
  the cells of :data:`CELLS`.
- :func:`well_replay_slopes`: each animal's change of the rate per doubling of
  the visits since, over every visit (a Poisson regression on the log of the
  visits since, one level for each well of each session).
- :func:`summarize_well_replay_rates`, :func:`summarize_well_replay_slopes`:
  the same over the animals.
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pandas as pd

from continuum_swr_replay.analysis.regression.sessions import SessionKey
from continuum_swr_replay.analysis.shared_statistics import animal_mean_interval
from continuum_swr_replay.columns import require_columns
from continuum_swr_replay.data_loaders.constants import WELL_ARMS, WELL_PATCH_MAPPING

from .. import content_cohort as cc
from .. import declared_tests as dt
from ..observed_cells import animals_without, cells_over_animals, interval_columns
from ..visit_cohort import CohortRows

__all__ = [
    "CELLS",
    "DIFFERENCE",
    "summarize_well_replay_rates",
    "summarize_well_replay_slopes",
    "well_replay_rates",
    "well_replay_slopes",
    "well_visits",
]

#: The cells of the visits since the well's last visit (1: the visit just
#: before the present one): each cell's first and last count, about even on a
#: log axis; the last is open.
CELLS: tuple[tuple[int, float], ...] = (
    (1, 1),
    (2, 2),
    (3, 5),
    (6, 10),
    (11, 20),
    (21, 40),
    (41, np.inf),
)

_WELL = ["session", "well"]


def well_visits(
    bins: pd.DataFrame, content: pd.DataFrame, port: np.ndarray
) -> pd.DataFrame:
    """One session's visited wells of the other patches at each analyzed visit.

    Parameters
    ----------
    bins : pd.DataFrame
        The rate design's bins of one kind (``visit_cohort.CohortRows.rows``):
        ``well_visit_id`` and ``exposure`` (s).
    content : pd.DataFrame
        The content rows of the same kind: ``well_visit_id``,
        ``candidate_arm`` and ``arm_fraction``.
    port : np.ndarray of int, shape (n_experiences,)
        The well of every visit of the session, in order.

    Returns
    -------
    pd.DataFrame
        One row per visit with time at risk and well of another patch visited
        before: ``visit``, ``well``, ``since`` (the visits since its last
        visit, 1 for the visit just before), ``at_risk_s`` (the visit's) and
        ``content`` (the visit's summed share on the well's arm).
    """
    require_columns(bins, ["well_visit_id", "exposure"], "the bins")
    require_columns(content, [cc.VISIT, cc.ARM, cc.RESPONSE], "the content rows")
    port = np.asarray(port, dtype=np.int64)
    at_risk = bins.groupby(bins["well_visit_id"].astype(np.int64))["exposure"].sum()
    summed = content.groupby(
        [content[cc.VISIT].astype(np.int64), content[cc.ARM].astype(np.int64)]
    )[cc.RESPONSE].sum()
    if not summed.index.get_level_values(0).isin(at_risk.index).all():
        raise ValueError("an event is in a visit with no time at risk")
    visit = at_risk.index.to_numpy()
    patch = np.array([WELL_PATCH_MAPPING[w] for w in port[visit]])
    parts = []
    for well in WELL_ARMS:  # well w's arm is arm w
        visits = np.flatnonzero(port == well)
        earlier = np.searchsorted(visits, visit, side="left")
        far = (patch != WELL_PATCH_MAPPING[well]) & (earlier > 0)
        index = pd.MultiIndex.from_product([visit[far], [well]])
        parts.append(
            pd.DataFrame(
                {
                    "visit": visit[far],
                    "well": well,
                    "since": visit[far] - visits[earlier[far] - 1],
                    "at_risk_s": at_risk.to_numpy()[far],
                    "content": summed.reindex(index, fill_value=0.0).to_numpy(),
                }
            )
        )
    return pd.concat(parts, ignore_index=True)


def _animal_visits(
    bins: Mapping[SessionKey, CohortRows],
    cohort: Mapping[SessionKey, pd.DataFrame],
    ports: Mapping[SessionKey, np.ndarray],
) -> dict[tuple[str, str], pd.DataFrame]:
    """(animal, kind) -> :func:`well_visits` of its sessions with an event,
    ``session`` beside, and each well's own rate in the session
    (``own_rate``); a well never replayed in the session has no rate to
    compare with and is left out."""
    parts: dict[tuple[str, str], list] = {}
    for key, rows in cohort.items():
        of = well_visits(bins[key].rows, rows, ports[key])
        of = of.assign(session="/".join(key[1:]))
        parts.setdefault((key[0], bins[key].kind), []).append(of)
    out = {}
    for unit, tables in parts.items():
        table = pd.concat(tables, ignore_index=True)
        wells = table.groupby(_WELL)
        total = wells["content"].transform("sum")
        table["own_rate"] = total / wells["at_risk_s"].transform("sum")
        out[unit] = table[total > 0].reset_index(drop=True)
    return out


def well_replay_rates(
    bins: Mapping[SessionKey, CohortRows],
    cohort: Mapping[SessionKey, pd.DataFrame],
    ports: Mapping[SessionKey, np.ndarray],
) -> pd.DataFrame:
    """Each animal's replay of a well of another patch by the visits since its
    last visit, against the well's own rate in the session (module docstring).

    Parameters
    ----------
    bins, cohort : mapping of (animal, session_date, epoch)
        The rate design's bins and the content rows of one kind.
    ports : mapping of (animal, session_date, epoch) to np.ndarray
        The well of every visit of each session, in order.

    Returns
    -------
    pd.DataFrame
        One row per animal and cell of :data:`CELLS`: ``animal``, ``kind``,
        ``cell``, ``first``, ``last`` (its counts), ``content`` (the summed
        shares), ``well_seconds`` (the seconds at risk summed over the wells),
        ``well_visits``, ``expected`` (the content at the wells' own rates),
        ``log_ratio`` (the log of the content over the expected; NaN with none
        of either) and ``why_no_value``.
    """
    out = []
    for (animal, kind), table in _animal_visits(bins, cohort, ports).items():
        for cell, (first, last) in enumerate(CELLS):
            on = table[table["since"].between(first, last)]
            content = float(on["content"].sum())
            expected = float((on["own_rate"] * on["at_risk_s"]).sum())
            has = content > 0 and expected > 0
            out.append(
                {
                    "animal": animal,
                    "kind": kind,
                    "cell": cell,
                    "first": float(first),
                    "last": float(last),
                    "content": content,
                    "well_seconds": float(on["at_risk_s"].sum()),
                    "well_visits": len(on),
                    "expected": expected,
                    "log_ratio": np.log(content / expected) if has else np.nan,
                    "why_no_value": "" if has else "no content or no time at risk",
                }
            )
    return pd.DataFrame(out)


def _slope(table: pd.DataFrame) -> float:
    """The slope ``b`` of ``content ~ Poisson(at_risk_s * exp(a[well of a
    session] + b * log2(since)))`` by maximum likelihood (Newton's method on
    ``b``, each ``a`` at its maximum given it)."""
    group = pd.factorize(pd.MultiIndex.from_frame(table[_WELL]))[0]
    x = np.log2(table["since"].to_numpy(dtype=float))
    y = table["content"].to_numpy(dtype=float)
    seconds = table["at_risk_s"].to_numpy(dtype=float)
    totals = np.bincount(group, y)
    b = 0.0
    for _ in range(100):
        weight = seconds * np.exp(b * x)
        mean = weight * (totals / np.bincount(group, weight))[group]
        centered = x - (np.bincount(group, mean * x) / totals)[group]
        information = float((mean * centered**2).sum())
        if information <= 1e-9 * y.sum():
            return np.nan  # no well was seen at two counts
        step = float((centered * (y - mean)).sum()) / information
        b += step
        if abs(step) < 1e-10:
            return b
    raise RuntimeError("the slope of the replay on the visits since did not converge")


def well_replay_slopes(
    bins: Mapping[SessionKey, CohortRows],
    cohort: Mapping[SessionKey, pd.DataFrame],
    ports: Mapping[SessionKey, np.ndarray],
) -> pd.DataFrame:
    """Each animal's change of the log rate of replay of a well of another
    patch per doubling of the visits since its last visit (``log_ratio``),
    each well of each session with its own level: one row per animal
    (``animal``, ``kind``, ``log_ratio``, ``why_no_value``). The parameters
    are :func:`well_replay_rates`'."""
    out = []
    for (animal, kind), table in _animal_visits(bins, cohort, ports).items():
        slope = _slope(table) if len(table) else np.nan
        out.append(
            {
                "animal": animal,
                "kind": kind,
                "log_ratio": slope,
                "why_no_value": "" if np.isfinite(slope) else "no well at two counts",
            }
        )
    return pd.DataFrame(out)


#: The kind of the rows of SWR events less no-SWR events, each animal's own
#: difference.
DIFFERENCE = f"{dt.KINDS[0]} minus {dt.KINDS[1]}"


def _with_difference(table: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    """``table`` and, for the animals with a value of both kinds in a cell of
    ``keys``, their difference of ``log_ratio`` (kind :data:`DIFFERENCE`)."""
    on = ["animal", *keys]
    swr, no_swr = (
        table[table["kind"] == kind].set_index(on)["log_ratio"] for kind in dt.KINDS
    )
    difference = (swr - no_swr).rename("log_ratio").reset_index()
    return pd.concat([table, difference.assign(kind=DIFFERENCE)], ignore_index=True)


def _over_animals(table: pd.DataFrame, cells: list[str]) -> list:
    """Each kind (and their difference) and cell over the animals: the mean of
    the animals' ``log_ratio`` with its t interval, the animals with a value
    and those above 0."""
    animals = sorted(table["animal"].unique())
    out = []
    table = _with_difference(table, cells)
    for entry, rows in cells_over_animals(table, ["kind", *cells], sort=True):
        ratio = rows["log_ratio"]
        has = ratio.index[np.isfinite(ratio.to_numpy(dtype=float))]
        out.append(
            (
                {
                    **entry,
                    **interval_columns(animal_mean_interval(ratio), "log_ratio"),
                    **animals_without(animals, has),
                    "n_animals_above_zero": int((ratio > 0).sum()),
                },
                rows,
            )
        )
    return out


def summarize_well_replay_rates(rates: pd.DataFrame) -> pd.DataFrame:
    """:func:`well_replay_rates` over the animals: one row per kind (SWR less no SWR
    among them, :data:`DIFFERENCE`) and cell (``log_ratio``, ``log_ratio_low``, ``log_ratio_high``, the mean of the
    animals' and its t interval, ``n_animals``, ``n_animals_with_value``,
    ``n_animals_above_zero``), with the content, the seconds and the visits
    summed over the animals (0 for the difference)."""
    summed = ["content", "expected", "well_seconds", "well_visits"]
    return pd.DataFrame(
        [
            {**entry, **{c: rows[c].sum() for c in summed}}
            for entry, rows in _over_animals(rates, ["cell", "first", "last"])
        ]
    )


def summarize_well_replay_slopes(slopes: pd.DataFrame) -> pd.DataFrame:
    """:func:`well_replay_slopes` over the animals: one row per kind, in the
    columns of :func:`summarize_well_replay_rates`."""
    return pd.DataFrame([e for e, _ in _over_animals(slopes, [])])
