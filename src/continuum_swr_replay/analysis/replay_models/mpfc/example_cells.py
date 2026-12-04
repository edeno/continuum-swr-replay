"""Which mPFC cells Figure 6 shows, by a stated rule (the draft,
``scripts/figures/generate_figure06_series.py``): the example cells of
panel a and the gallery of candidates, and the order of the cells in the
images of panel b.

The rule, on the readings of the model with one kernel per kind of event
(``Q-kinds``), per cell:

1. **Eligible**: its fit is kept, it has at least :data:`MIN_SPIKES` spikes on
   the rows of its fit, and at least :data:`MIN_EVENTS` events of each kind
   reach a row of its fit.
2. **Patterns** (:data:`PATTERNS`, a cell can match several): a kernel
   "responds" when its simultaneous band excludes zero at some lag
   (``mpfc_series_statistics.responding_cells``' ``call`` other than
   ``none``); its peak is its value at the lag of its largest absolute value
   (``peak_times``' ``peak_value``, log rate change).

   - *increase for both*: both kernels respond, both peaks above zero;
     score: the smaller peak;
   - *decrease for both*: both respond, both peaks below zero; score: the
     smaller absolute peak;
   - *larger for SWR events*: the SWR kernel responds, the difference SWR
     less No SWR responds, and the SWR peak is the larger in absolute value;
     score: the difference of the absolute peaks;
   - *larger for No SWR events*: the mirror;
   - *similar for both*: both respond, peaks of one sign, the difference does
     not respond, the larger absolute peak at most :data:`SIMILAR_RATIO` times
     the smaller; score: the smaller absolute peak;
   - *neither*: neither kernel responds; score: the cell's spikes (the best
     sampled cells first, so that "no response" is not just few spikes).

3. **Candidates** (:func:`candidates`): per pattern, in the order of
   :data:`PATTERNS`, the eligible cells that match it and were not taken by an
   earlier pattern, ranked within their animal by score (ties by date and
   cell id), then taken round the animals: every animal's best (in the order
   of those cells' scores), then every animal's second best, and so on, up to
   ``per_pattern``. Nothing is random.
4. **The figure** (:func:`figure_examples`): per pattern, the first candidate
   whose animal no earlier pattern's figure cell has, else the first
   candidate.

The ripple-only examples (:func:`ripple_candidates`), on the readings of
the model with every term (``joint``, which has the three kernels and their
checks): eligible when its fit is kept, it has at least :data:`MIN_SPIKES`
spikes and at least :data:`MIN_RIPPLE_EVENTS` SWRs without a non-local event
reach a row of its fit (so that "no response" is not just no data).
*non-local only*: it responds to SWR and to No SWR events with peaks of one
sign and its ripple-only band holds zero at every lag; score: the smaller
non-local absolute peak less the ripple-only absolute peak. *ripple-only
too*: it responds to SWR events and its ripple-only band excludes zero
somewhere; score: the ripple-only absolute peak. Taken round the animals as
above (:func:`ripple_pattern_counts` counts the eligible cells per pattern
and animal).

The order of the images (:func:`image_order`): the cells with a positive SWR
peak first, then those with a negative one, each by the lag of its SWR peak.
The No SWR image takes the same order, so the SWR image's diagonal is made by
the ordering, and the No SWR image in that order is the comparison.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from continuum_swr_replay.columns import require_columns

__all__ = [
    "MIN_EVENTS",
    "MIN_RIPPLE_EVENTS",
    "RIPPLE_PATTERNS",
    "MIN_SPIKES",
    "PATTERNS",
    "SIMILAR_RATIO",
    "candidates",
    "cell_patterns",
    "figure_examples",
    "image_order",
    "ripple_candidates",
    "ripple_pattern_counts",
    "ripple_patterns",
]

#: The fewest spikes on the rows of a cell's fit for an example.
MIN_SPIKES = 1_000
#: The fewest events of each kind reaching a row of a cell's fit.
MIN_EVENTS = 50
#: The most the larger absolute peak may be over the smaller for "similar".
SIMILAR_RATIO = 1.5

#: The fewest SWRs without a non-local event reaching a row of a cell's fit
#: for a ripple-only example.
MIN_RIPPLE_EVENTS = 150
#: The ripple-only patterns, in the order candidates are taken.
RIPPLE_PATTERNS = ("non-local only", "ripple-only too")

#: The patterns, in the order candidates are taken.
PATTERNS = (
    "increase for both",
    "decrease for both",
    "larger for SWR events",
    "larger for No SWR events",
    "similar for both",
    "neither",
)

_RESPONDS = ("above", "below", "both")
_KEY = ["animal", "session_date", "cell_id"]
_COLUMNS = [
    *_KEY,
    "n_spikes",
    "n_events_swr",
    "n_events_noswr",
    "peak_swr",
    "call_swr",
    "peak_noswr",
    "call_noswr",
    "call_difference",
    "fit_kept",
]


def _eligibility(row: pd.Series) -> str:
    """Why a cell is not eligible (``""`` when it is)."""
    if not row["fit_kept"]:
        return "fit not kept"
    if row["n_spikes"] < MIN_SPIKES:
        return f"fewer than {MIN_SPIKES} spikes"
    for column, kind in (("n_events_swr", "SWR"), ("n_events_noswr", "No SWR")):
        if row[column] < MIN_EVENTS:
            return f"fewer than {MIN_EVENTS} {kind} events"
    return ""


def _scores(row: pd.Series) -> dict[str, float]:
    """Each pattern a cell matches and its score."""
    p1, p2 = float(row["peak_swr"]), float(row["peak_noswr"])
    r1, r2 = row["call_swr"] in _RESPONDS, row["call_noswr"] in _RESPONDS
    rd = row["call_difference"] in _RESPONDS
    a1, a2 = abs(p1), abs(p2)
    out = {}
    if r1 and r2 and p1 > 0 and p2 > 0:
        out["increase for both"] = min(p1, p2)
    if r1 and r2 and p1 < 0 and p2 < 0:
        out["decrease for both"] = min(a1, a2)
    if r1 and rd and a1 > a2:
        out["larger for SWR events"] = a1 - a2
    if r2 and rd and a2 > a1:
        out["larger for No SWR events"] = a2 - a1
    if (
        r1
        and r2
        and not rd
        and np.sign(p1) == np.sign(p2)
        and max(a1, a2) <= SIMILAR_RATIO * min(a1, a2)
    ):
        out["similar for both"] = min(a1, a2)
    if row["call_swr"] == "none" and row["call_noswr"] == "none":
        out["neither"] = float(row["n_spikes"])
    return out


def cell_patterns(table: pd.DataFrame) -> pd.DataFrame:
    """Each cell's eligibility and the patterns it matches.

    Parameters
    ----------
    table : pd.DataFrame
        One row per cell: ``animal``, ``session_date``, ``cell_id``,
        ``n_spikes``, ``n_events_swr``, ``n_events_noswr``, ``peak_swr``,
        ``peak_noswr`` (log rate change), ``call_swr``, ``call_noswr``,
        ``call_difference`` (``responding_cells``' ``call``) and ``fit_kept``.

    Returns
    -------
    pd.DataFrame
        ``table`` with ``eligible``, ``why_not_eligible``, ``patterns`` (the
        patterns matched, in :data:`PATTERNS`' order; empty when not
        eligible) and ``scores`` (pattern -> score).
    """
    require_columns(table, _COLUMNS, "the cells' table")
    table = table.reset_index(drop=True)
    why = table.apply(_eligibility, axis=1)
    scores = [
        _scores(row) if not w else {}
        for (_, row), w in zip(table.iterrows(), why, strict=True)
    ]
    return table.assign(
        eligible=why == "",
        why_not_eligible=why,
        patterns=[[p for p in PATTERNS if p in s] for s in scores],
        scores=scores,
    )


def _why(pattern: str, row: pd.Series) -> str:
    """A candidate's reason, in words."""
    peaks = f"SWR peak {row['peak_swr']:+.2f}, No SWR peak {row['peak_noswr']:+.2f}"
    if pattern == "neither":
        return f"neither band excludes zero; {int(row['n_spikes'])} spikes; {peaks}"
    return f"{pattern}; {peaks} (log rate change); score {row['score']:.3f}"


def candidates(table: pd.DataFrame, per_pattern: int = 5) -> pd.DataFrame:
    """The candidate cells of each pattern (module docstring, step 3).

    Parameters
    ----------
    table : pd.DataFrame
        As :func:`cell_patterns` takes it.
    per_pattern : int, optional

    Returns
    -------
    pd.DataFrame
        One row per candidate: ``pattern``, ``rank`` (1 first), the table's
        columns, ``score`` and ``why``; each cell at most once.
    """
    found = cell_patterns(table)
    taken: set[tuple] = set()
    out = []
    for pattern in PATTERNS:
        match = found[found["patterns"].map(lambda p, q=pattern: q in p)]
        match = match[[tuple(k) not in taken for k in match[_KEY].to_numpy()]]
        if match.empty:
            continue
        match = match.assign(score=[s[pattern] for s in match["scores"]])
        match = _round_animals(match, per_pattern).assign(pattern=pattern)
        match = match.assign(why=[_why(pattern, row) for _, row in match.iterrows()])
        taken |= {tuple(k) for k in match[_KEY].to_numpy()}
        out.append(match.drop(columns=["scores", "patterns"]))
    columns = ["pattern", "rank", *_COLUMNS, "score", "why"]
    if not out:
        return pd.DataFrame(columns=columns)
    return pd.concat(out, ignore_index=True)[columns]


def _round_animals(match: pd.DataFrame, n: int) -> pd.DataFrame:
    """The ``n`` first of ``match`` (with ``score``) taken round the animals:
    every animal's best by score (ties by date and cell id), in the order of
    those scores, then every animal's second best, ...; with ``rank``."""
    match = match.sort_values(
        ["score", "session_date", "cell_id"], ascending=[False, True, True]
    )
    match = match.assign(_within=match.groupby("animal").cumcount())
    match = match.sort_values(
        ["_within", "score", "animal", "session_date", "cell_id"],
        ascending=[True, False, True, True, True],
    ).head(n)
    return match.assign(rank=np.arange(1, len(match) + 1)).drop(columns="_within")


def figure_examples(chosen: pd.DataFrame) -> pd.DataFrame:
    """One candidate per pattern for the figure (module docstring, step 4).

    Parameters
    ----------
    chosen : pd.DataFrame
        :func:`candidates`.

    Returns
    -------
    pd.DataFrame
        One row per pattern that has a candidate, in :data:`PATTERNS`' order.
    """
    used: set[str] = set()
    out = []
    for pattern in PATTERNS:
        rows = chosen[chosen["pattern"] == pattern].sort_values("rank")
        if rows.empty:
            continue
        fresh = rows[~rows["animal"].isin(used)]
        row = (fresh if len(fresh) else rows).iloc[0]
        used.add(row["animal"])
        out.append(row)
    return pd.DataFrame(out).reset_index(drop=True)


def image_order(peaks: pd.DataFrame) -> pd.DataFrame:
    """The cells in the images' order (module docstring).

    Parameters
    ----------
    peaks : pd.DataFrame
        One row per cell of the SWR kernel's peaks: ``animal``,
        ``session_date``, ``cell_id``, ``peak_lag_s``, ``peak_value``.

    Returns
    -------
    pd.DataFrame
        The cells with a finite peak, positive peaks first, then negative,
        each by its peak lag (ties by animal, date and cell id).
    """
    require_columns(peaks, [*_KEY, "peak_lag_s", "peak_value"], "the SWR peaks")
    has = peaks[np.isfinite(peaks["peak_value"]) & np.isfinite(peaks["peak_lag_s"])]
    return (
        has.assign(_negative=has["peak_value"] < 0)
        .sort_values(["_negative", "peak_lag_s", *_KEY])
        .drop(columns="_negative")
        .reset_index(drop=True)
    )


_RIPPLE_COLUMNS = [
    *_KEY,
    "n_spikes",
    "n_events_lfp_only",
    "peak_swr",
    "call_swr",
    "peak_noswr",
    "call_noswr",
    "peak_lfp_only",
    "call_lfp_only",
    "fit_kept",
]


def ripple_patterns(table: pd.DataFrame) -> pd.DataFrame:
    """Each cell's eligibility for a ripple-only example and its pattern
    (module docstring).

    Parameters
    ----------
    table : pd.DataFrame
        One row per cell: ``animal``, ``session_date``, ``cell_id``,
        ``n_spikes``, ``n_events_lfp_only``, the peaks and calls of the
        three kernels (``peak_swr``, ``call_swr``, ``peak_noswr``,
        ``call_noswr``, ``peak_lfp_only``, ``call_lfp_only``) and
        ``fit_kept``.

    Returns
    -------
    pd.DataFrame
        ``table`` with ``eligible``, ``why_not_eligible``, ``pattern`` (``""``
        for none) and ``score``.
    """
    require_columns(table, _RIPPLE_COLUMNS, "the cells' table")
    table = table.reset_index(drop=True)
    why, pattern, score = [], [], []
    for _, row in table.iterrows():
        if not row["fit_kept"]:
            w = "fit not kept"
        elif row["n_spikes"] < MIN_SPIKES:
            w = f"fewer than {MIN_SPIKES} spikes"
        elif row["n_events_lfp_only"] < MIN_RIPPLE_EVENTS:
            w = f"fewer than {MIN_RIPPLE_EVENTS} SWRs without a non-local event"
        else:
            w = ""
        why.append(w)
        p1, p2, p3 = (
            float(row[c]) for c in ("peak_swr", "peak_noswr", "peak_lfp_only")
        )
        r1, r2 = row["call_swr"] in _RESPONDS, row["call_noswr"] in _RESPONDS
        r3 = row["call_lfp_only"] in _RESPONDS
        if w:
            pattern.append("")
            score.append(np.nan)
        elif (
            r1 and r2 and np.sign(p1) == np.sign(p2) and row["call_lfp_only"] == "none"
        ):
            pattern.append("non-local only")
            score.append(min(abs(p1), abs(p2)) - abs(p3))
        elif r1 and r3:
            pattern.append("ripple-only too")
            score.append(abs(p3))
        else:
            pattern.append("")
            score.append(np.nan)
    return table.assign(
        eligible=[w == "" for w in why],
        why_not_eligible=why,
        pattern=pattern,
        score=score,
    )


def ripple_candidates(table: pd.DataFrame, per_pattern: int = 5) -> pd.DataFrame:
    """The ripple-only candidates of each pattern, taken round the animals.

    Returns
    -------
    pd.DataFrame
        One row per candidate: ``pattern``, ``rank``, the table's columns,
        ``score`` and ``why``.
    """
    found = ripple_patterns(table)
    out = []
    for pattern in RIPPLE_PATTERNS:
        match = found[found["pattern"] == pattern]
        if match.empty:
            continue
        match = _round_animals(match, per_pattern)
        why = [
            f"{pattern}; peaks SWR {r.peak_swr:+.2f}, No SWR {r.peak_noswr:+.2f}, "
            f"SWR without a non-local event {r.peak_lfp_only:+.2f} (log rate change); "
            f"{int(r.n_events_lfp_only)} such events"
            for r in match.itertuples()
        ]
        out.append(match.assign(why=why))
    columns = ["pattern", "rank", *_RIPPLE_COLUMNS, "score", "why"]
    if not out:
        return pd.DataFrame(columns=columns)
    return pd.concat(out, ignore_index=True)[columns]


def ripple_pattern_counts(table: pd.DataFrame) -> pd.DataFrame:
    """The eligible cells of each ripple-only pattern per animal, with the
    eligible cells of the animal (``n_eligible``)."""
    found = ripple_patterns(table)
    eligible = found[found["eligible"]]
    totals = eligible.groupby("animal").size()
    counts = (
        eligible[eligible["pattern"] != ""]
        .groupby(["animal", "pattern"])
        .size()
        .rename("n_cells")
        .reset_index()
    )
    return counts.assign(n_eligible=counts["animal"].map(totals))
