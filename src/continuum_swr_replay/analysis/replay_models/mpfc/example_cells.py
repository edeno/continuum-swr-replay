"""Which mPFC cells Figure 7 shows, by a stated rule (the draft,
``scripts/figures/generate_figure07.py``): the example cells of
panel a and the gallery of candidates, and the order of the cells in the
images of panel b.

The gallery's rule, on the readings of the model with one kernel per kind of
event (``Q-kinds``), per cell:

1. **Eligible**: its fit is kept, it has at least :data:`MIN_SPIKES` spikes on
   the rows of its fit, and at least :data:`MIN_EVENTS` events of each kind
   reach a row of its fit.
2. **Patterns** (:data:`PATTERNS`, a cell can match several): a kernel
   "responds" when its simultaneous band excludes zero at some lag
   (``summaries.responding_cells``' ``call`` other than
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

The ripple-only examples (:func:`ripple_candidates`), on the readings of
the model with every term (``joint``, which has the three kernels and their
checks): eligible when its fit is kept, it has at least :data:`MIN_SPIKES`
spikes, a mean rate of at least :data:`MIN_RATE_HZ` when the table gives
``rate_hz`` (the lead, 2026-12-03 16:40), and at least :data:`MIN_RIPPLE_EVENTS` SWRs without a non-local event
reach a row of its fit (so that "no response" is not just no data).
*non-local only*: it responds to SWR and to No SWR events with peaks of one
sign and its ripple-only band holds zero at every lag; score: the smaller
non-local absolute peak less the ripple-only absolute peak. *ripple-only
too*: it responds to SWR events and its ripple-only band excludes zero
somewhere; score: the ripple-only absolute peak. Taken round the animals as
above (:func:`ripple_pattern_counts` counts the eligible cells per pattern
and animal).

The figure's examples, its six units (the lead, 2026-12-03 16:40: "good ones
that show strong effect, not too low of firing on average";
:func:`strong_eligibility`, :func:`strong_groups`, :func:`strong_columns`):

1. **Eligible**: a kept fit, a mean rate of at least :data:`MIN_RATE_HZ` over
   the rows of its fit (its spikes over their seconds) and at least
   :data:`MIN_STRONG_EVENTS` events of each kind reaching a row of its fit.
2. **Strength** of a kernel (:func:`response_strength`): over the lags where
   its simultaneous band excludes zero, the largest ``|estimate|`` divided by
   the band's half-width there (``(high - low) / 2``): how many half-widths
   the response stands from zero at its clearest lag; 0 when the band holds
   zero everywhere. Its sign is the estimate's at that lag.
3. **Groups**: *increase for both* (both kinds' strengths above 0, both signs
   positive) and *decrease for both* (both negative); a unit's strength is the
   smaller of its two kinds' (so both must be clear), ranked from the
   strongest (ties by animal, date and unit).
4. **Columns**: three of each group, increase first; each column is the
   strongest unit of its group among the animals that have the fewest
   columns so far, an animal at most two, chosen among the strongest units of
   each group (the gallery's cut); only when a group cannot fill its three
   columns from them is the cut widened, one unit at a time
   (:func:`strong_examples`).

The order of the images (:func:`image_order`): the cells with a positive SWR
peak first, then those with a negative one, each by the lag of its SWR peak.
The No SWR image takes the same order, so the SWR image's diagonal is made by
the ordering, and the No SWR image in that order is the comparison.
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pandas as pd

from continuum_swr_replay.columns import require_columns

from . import event_rasters as er
from .event_rasters import DIFFERENCE, KERNELS, RIPPLE_KERNELS, RIPPLE_ONLY

__all__ = [
    "ALL_PATTERNS",
    "KEY",
    "PER_PATTERN",
    "STRONG_PER_GROUP",
    "MIN_EVENTS",
    "MIN_RATE_HZ",
    "MIN_STRONG_EVENTS",
    "STRONG_GROUPS",
    "MIN_RIPPLE_EVENTS",
    "RIPPLE_PATTERNS",
    "MIN_SPIKES",
    "PATTERNS",
    "SIMILAR_RATIO",
    "candidates",
    "cell_event_counts",
    "cell_patterns",
    "example_table",
    "image_order",
    "ripple_candidates",
    "ripple_pattern_counts",
    "pattern_order",
    "ripple_patterns",
    "ripple_table",
    "response_strength",
    "strong_columns",
    "strong_eligibility",
    "strong_groups",
    "strong_table",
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
#: The figure's examples: the lowest mean rate (Hz), the fewest events of each
#: kind, the groups in column order, the columns per group and per animal.
MIN_RATE_HZ = 2.0
MIN_STRONG_EVENTS = 200
STRONG_GROUPS = ("increase for both", "decrease for both")
COLUMNS_PER_GROUP, MAX_COLUMNS_PER_ANIMAL = 3, 2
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
#: A unit's key in the summary tables.
KEY = ["animal", "session_date", "cell_id"]
_KEY = KEY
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
    """The candidate cells of each pattern (module docstring, the gallery's
    rule, step 3).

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
        elif "rate_hz" in row and not row["rate_hz"] >= MIN_RATE_HZ:
            w = f"below {MIN_RATE_HZ:g} Hz"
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


def response_strength(curves: pd.DataFrame) -> pd.DataFrame:
    """Each kernel's strength (module docstring): over the lags where its
    simultaneous band excludes zero, the largest ``|estimate|`` over the
    band's half-width.

    Parameters
    ----------
    curves : pd.DataFrame
        ``kernel_curves`` rows: ``animal``, ``session_date``, ``cell_id``,
        ``term``, ``lag_s``, ``estimate``, ``low``, ``high``.

    Returns
    -------
    pd.DataFrame
        One row per unit and term: ``strength`` (0 when the band holds zero
        everywhere), ``strength_lag_s`` and ``strength_sign`` (NaN and 0
        then).
    """
    require_columns(
        curves, [*_KEY, "term", "lag_s", "estimate", "low", "high"], "curves"
    )
    clear = (curves["low"] > 0) | (curves["high"] < 0)
    ratio = curves["estimate"].abs() / ((curves["high"] - curves["low"]) / 2)
    scored = curves.assign(_ratio=ratio.where(clear, -np.inf))
    best = scored.loc[scored.groupby([*_KEY, "term"])["_ratio"].idxmax()]
    has = np.isfinite(best["_ratio"].to_numpy(float))
    return pd.DataFrame(
        {
            **{c: best[c].to_numpy() for c in [*_KEY, "term"]},
            "strength": np.where(has, best["_ratio"], 0.0),
            "strength_lag_s": np.where(has, best["lag_s"], np.nan),
            "strength_sign": np.where(has, np.sign(best["estimate"]), 0.0),
        }
    )


_STRONG_COLUMNS = [
    *_KEY,
    "rate_hz",
    "n_events_swr",
    "n_events_noswr",
    "strength_swr",
    "sign_swr",
    "strength_noswr",
    "sign_noswr",
    "fit_kept",
]


def strong_eligibility(table: pd.DataFrame) -> pd.DataFrame:
    """Each unit's eligibility for the figure's examples (module docstring):
    ``table`` (:data:`_STRONG_COLUMNS`) with ``eligible`` and
    ``why_not_eligible``."""
    require_columns(table, _STRONG_COLUMNS, "the units' table")
    table = table.reset_index(drop=True)
    why = []
    for _, row in table.iterrows():
        if not row["fit_kept"]:
            why.append("fit not kept")
        elif not row["rate_hz"] >= MIN_RATE_HZ:
            why.append(f"below {MIN_RATE_HZ:g} Hz")
        elif min(row["n_events_swr"], row["n_events_noswr"]) < MIN_STRONG_EVENTS:
            why.append(f"fewer than {MIN_STRONG_EVENTS} events of a kind")
        else:
            why.append("")
    return table.assign(eligible=[w == "" for w in why], why_not_eligible=why)


def strong_groups(table: pd.DataFrame) -> pd.DataFrame:
    """Every eligible unit of each group, ranked from the strongest (module
    docstring).

    Parameters
    ----------
    table : pd.DataFrame
        The units (:data:`_STRONG_COLUMNS`).

    Returns
    -------
    pd.DataFrame
        One row per unit: ``group``, ``rank`` (1 strongest), the table's
        columns and ``strength`` (the smaller of the two kinds').
    """
    found = strong_eligibility(table)
    found = found[found["eligible"]]
    strength = np.minimum(found["strength_swr"], found["strength_noswr"])
    out = []
    for group, sign in zip(STRONG_GROUPS, (1, -1), strict=True):
        mine = found[
            (found["sign_swr"] == sign) & (found["sign_noswr"] == sign) & (strength > 0)
        ].assign(strength=strength)
        mine = mine.sort_values(
            ["strength", "animal", "session_date", "cell_id"],
            ascending=[False, True, True, True],
        )
        out.append(mine.assign(group=group, rank=np.arange(1, len(mine) + 1)))
    columns = ["group", "rank", *_STRONG_COLUMNS, "strength"]
    return pd.concat(out, ignore_index=True)[columns]


def strong_columns(groups: pd.DataFrame) -> pd.DataFrame:
    """The figure's six columns (module docstring, the figure's examples,
    step 4), in order."""
    counts: dict[str, int] = {}
    out = []
    for group in STRONG_GROUPS:
        mine = groups[groups["group"] == group].sort_values("rank")
        taken: set[tuple] = set()
        for _ in range(COLUMNS_PER_GROUP):
            left = mine[
                [
                    tuple(k) not in taken
                    and counts.get(k[0], 0) < MAX_COLUMNS_PER_ANIMAL
                    for k in mine[_KEY].to_numpy()
                ]
            ]
            if left.empty:
                break
            fewest = left["animal"].map(lambda a: counts.get(a, 0))
            row = left[fewest == fewest.min()].iloc[0]
            taken.add(tuple(row[_KEY]))
            counts[row["animal"]] = counts.get(row["animal"], 0) + 1
            out.append(row)
    return pd.DataFrame(out).reset_index(drop=True)


def strong_examples(
    table: pd.DataFrame, per_group: int = 10
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The gallery's strongest units and the figure's six columns.

    Parameters
    ----------
    table : pd.DataFrame
        The units (:data:`_STRONG_COLUMNS`).
    per_group : int
        The gallery's units per group, the strongest.

    Returns
    -------
    gallery : pd.DataFrame
        :func:`strong_groups` cut to ``per_group`` units per group.
    columns : pd.DataFrame
        :func:`strong_columns` over the gallery's units: the strongest come
        first, as the lead asked. When a group cannot fill its columns from
        them (its strongest units come from one or two animals), the cut is
        widened one unit at a time until it can or no unit is left.
    """
    ranked = strong_groups(table)
    largest = int(ranked["rank"].max()) if len(ranked) else 0
    cut = per_group
    while True:
        columns = strong_columns(ranked[ranked["rank"] <= cut])
        filled = columns.groupby("group").size() if len(columns) else pd.Series()
        short = any(filled.get(group, 0) < COLUMNS_PER_GROUP for group in STRONG_GROUPS)
        if not short or cut >= largest:
            break
        cut += 1
    return ranked[ranked["rank"] <= per_group].reset_index(drop=True), columns


# --- Figure 7's tables of units ---------------------------------------------------------

#: Candidates per pattern in the gallery, and per group of the figure's
#: strongest examples (pages of :data:`PER_PATTERN`).
PER_PATTERN, STRONG_PER_GROUP = 5, 10
#: Every pattern of the gallery, in its pages' order: the strongest units'
#: groups, the patterns, the ripple-only patterns.
ALL_PATTERNS = (
    *(f"strongest: {g}" for g in STRONG_GROUPS),
    *PATTERNS,
    *RIPPLE_PATTERNS,
)


def pattern_order(column: pd.Series) -> pd.Series:
    if column.name == "pattern":
        return column.map({p: k for k, p in enumerate(ALL_PATTERNS)})
    return column


def cell_event_counts(
    by_epoch: Mapping[str, pd.Series], cells: pd.DataFrame
) -> pd.DataFrame:
    """Each cell's events of each kind that reach a row of its fit: the
    events reaching a row per epoch (``event_rasters.kinds_reaching_by_epoch``), summed over
    the epochs the cell is not silent in."""
    out = []
    for _, cell in cells.iterrows():
        silent = set(er.silent_epochs(cell["silent_epochs"]))
        counts = {
            kind: int(sum(n for epoch, n in series.items() if epoch not in silent))
            for kind, series in by_epoch.items()
        }
        out.append(
            {
                "cell_id": int(cell["cell_id"]),
                "n_events_swr": counts["SWR"],
                "n_events_noswr": counts["No SWR"],
                "n_events_lfp_only": counts[RIPPLE_ONLY],
            }
        )
    return pd.DataFrame(out)


def _by_term(table: pd.DataFrame, value: str, **pivot: object) -> pd.DataFrame:
    """``table``'s ``value`` with a column per term, a row per unit
    (``pivot_table`` with ``pivot``)."""
    return table.pivot_table(index=KEY, columns="term", values=value, **pivot)


def _with_terms(
    table: pd.DataFrame, wide: pd.DataFrame, names: Mapping[str, str]
) -> pd.DataFrame:
    """``table`` with the terms ``names`` of ``wide`` (:func:`_by_term`), each
    renamed (term -> column), joined on the unit (a unit without one: NaN)."""
    columns = wide[list(names)].rename(columns=names).reset_index()
    return table.merge(columns, on=KEY, how="left")


def _fit_kept(table: pd.DataFrame) -> pd.DataFrame:
    """``table`` with ``fit_kept`` (its ``why_no_value`` empty) in place of
    ``why_no_value``."""
    return table.assign(fit_kept=table["why_no_value"] == "").drop(
        columns="why_no_value"
    )


def example_table(
    summaries: Mapping[str, pd.DataFrame],
    calls: pd.DataFrame,
    event_counts: pd.DataFrame,
) -> pd.DataFrame:
    """One row per cell of the days with checks, in ``example_cells``' columns."""
    peaks = _by_term(summaries["peak_times"], "peak_value", dropna=False)
    wide = _by_term(calls, "call", aggfunc="first")
    table = summaries["cells"][[*KEY, "n_spikes", "why_no_value"]].merge(
        event_counts, on=KEY, how="inner", validate="one_to_one"
    )
    table = _with_terms(
        table, peaks, {KERNELS["SWR"]: "peak_swr", KERNELS["No SWR"]: "peak_noswr"}
    )
    table = _with_terms(
        table,
        wide,
        {
            KERNELS["SWR"]: "call_swr",
            KERNELS["No SWR"]: "call_noswr",
            DIFFERENCE: "call_difference",
        },
    )
    return _fit_kept(table)


def ripple_table(
    summaries: Mapping[str, pd.DataFrame],
    calls: pd.DataFrame,
    event_counts: pd.DataFrame,
) -> pd.DataFrame:
    """One row per cell, in ``example_cells.ripple_patterns``' columns, from
    the ``joint`` fits."""
    names = {"No SWR": "noswr", "SWR": "swr", RIPPLE_ONLY: "lfp_only"}
    peaks = _by_term(summaries["joint_peak_times"], "peak_value", dropna=False)
    wide = _by_term(calls, "call", aggfunc="first")
    table = summaries["joint_cells"][[*KEY, "n_spikes", "why_no_value"]].merge(
        event_counts, on=KEY, how="inner", validate="one_to_one"
    )
    for kind, term in RIPPLE_KERNELS.items():
        table = _with_terms(table, peaks, {term: f"peak_{names[kind]}"})
        table = _with_terms(table, wide, {term: f"call_{names[kind]}"})
    called = [c for c in table if c.startswith("call_")]
    table[called] = table[called].fillna("")
    return _fit_kept(table)


def strong_table(
    summaries: Mapping[str, pd.DataFrame],
    event_counts: pd.DataFrame,
    rates: pd.DataFrame,
) -> pd.DataFrame:
    """One row per unit in ``example_cells.strong_eligibility``' columns, from
    the ``Q-kinds`` fits: the mean rate over the rows of its fit (the checks'
    spikes over seconds), its events of each kind, each kernel's strength and
    sign (``example_cells.response_strength`` of the stored kernel curves)."""
    strength = response_strength(summaries["kernel_curves"])
    strengths = _by_term(strength, "strength", dropna=False)
    signs = _by_term(strength, "strength_sign", dropna=False)
    table = (
        summaries["cells"][[*KEY, "why_no_value"]]
        .merge(rates, on=KEY, how="left", validate="one_to_one")
        .merge(event_counts, on=KEY, how="inner", validate="one_to_one")
    )
    for kind, name in (("SWR", "swr"), ("No SWR", "noswr")):
        table = _with_terms(table, strengths, {KERNELS[kind]: f"strength_{name}"})
        table = _with_terms(table, signs, {KERNELS[kind]: f"sign_{name}"})
    return _fit_kept(table)
