"""The non-local restriction models summed over event windows.

The per-bin scores of the three models (``none``, ``swr``, ``full``;
:mod:`.nonlocal_restriction`) summed over windows. The canonical windows are
each canonical non-local event and its matched Local-rest control window: the
windows of the held-out tetrode score (``state_evidence.windows.epoch_windows``),
so the two methods are read on the same bins and summarized by the same
statistic (``likelihood_advantage.likelihood_advantage_statistics``: one value
per animal, their mean and its nested-bootstrap interval). The same functions
sum the windows of the events detected from the held-out decode
(``scripts/event_evidence/detect_heldout_events.py``), which Figure 2k draws.
Both runs are held out in folds of whole trials; the window step checks only
the held-out tetrode run's fold design (``fold_design`` in its manifest
settings).

A window's contrast ``a - b`` (:data:`.restriction_contrasts.CONTRASTS`) is its
sum of ``a``'s per-bin score less its sum of ``b``'s, in nats, for each score
family (:data:`.restriction_contrasts.FAMILY_SUFFIX`). It is read two ways:

- per spike: divided by the window's spike count over every tetrode (from the
  per-bin facts, :mod:`.bin_facts`; for the canonical windows the window runner
  checks it against the held-out tetrode run's ``n_spikes``, summed over
  tetrodes), NaN without spikes, as ``tetrode_holdout.window_scores`` does;
- per second: divided by the window's duration, its bins times the decode's
  time step (``intervals.sample_step`` of the per-bin table's time).

A contrast is also read over a part of the window (:data:`PARTS`): its bins
outside SWRs only (:func:`outside_swr_bins`: the category
``immobile_outside_swr`` where SWR detection was observed, the per-bin facts'
``swr_observed``; a bin where it was not is not known to be outside an SWR and
is counted apart, ``n_bins_outside_swr_not_observed``), per spike in them (the spikes of
every tetrode the decoder put in those bins, from the per-bin facts,
:mod:`.bin_facts`; NaN without spikes) and per second of them (the window
table's ``*_outside_swr`` columns). In an event that overlaps an SWR these are
its bins outside the SWR, where ``swr`` may not use the non-local states; in an
event without an SWR, all its bins but the few inside an SWR the ``swr`` model
used. Figure 2k's second axis reads ``full - swr`` there, per spike, over the
windows of the events detected from the held-out decode
(``scripts/event_evidence/detect_heldout_events.py`` sums them with the same
functions).

The per-bin facts also give each window's sums over its bins outside SWRs
inside a well visit (:func:`window_bin_fact_sums`,
:data:`BIN_FACT_COLUMNS`): the numerators of the shares of
``restriction_totals.epoch_outside_swr_gains``, on the same bins as their
denominator.

``full - swr`` in events without an SWR is what the non-local states buy outside
SWRs, where ``swr`` may not use them; in the Local-rest controls it is the same
contrast where the decoder saw no non-local activity; ``swr - none`` in events
that overlap an SWR is what calling the SWR's bins non-local buys. "Without an
SWR" is the event table's class (strict overlap with a kept SWR), not the
``swr`` model's bins: an event that only shares an edge bin with an SWR, or
that lies in an SWR the cohort drops for speed, is without an SWR and still
holds bins where ``swr`` is forced non-local. The table counts them
(``n_bins_in_swr``) and the runner's records total them
(``n_no_swr_events_with_in_swr_bins``, ``n_in_swr_bins_of_no_swr_events``).

The filter family's window sum is the window's share of the model's log
likelihood; the two-sided family's is a sum of scores that do not add up to a
likelihood (:mod:`.nonlocal_restriction`), read the same way.

One epoch of the window run (``scripts/event_evidence/sum_nonlocal_restriction_windows.py``,
whose docstring lists its files) is :func:`run_epoch`: it reads the epoch's
per-bin table and checks its time against the decode frame's, builds the
epoch's windows (``state_evidence.windows.epoch_windows``), sums them
(:func:`window_table`), checks the per-bin facts' spikes in each window against
the held-out tetrode run's (:func:`window_spike_counts`), writes the window
table and returns the epoch's record.

**Windows with an excluded bin or a score that is not finite.** The sums are
taken over every bin of the window whatever its category, and the table counts
its bins in excluded time (``n_bins_excluded``), its bins outside the immobile
categories (``n_bins`` less ``n_bins_immobile``) and its bins with any score that
is not finite (``n_bins_not_finite``). A score that is not finite makes that
column's sum NaN; it is not replaced. :func:`window_contrasts` gives a window
with an excluded bin NaN in every contrast, so the statistics leave it out and
count it (``n_events`` less ``n_scored``); neither happens in the canonical
windows, which lie outside excluded time by the analyzed-time rule, and whose
bins the restriction run scored finite (its sums raise otherwise).
"""

from __future__ import annotations

import time as clock
from collections.abc import Collection, Mapping, Sequence
from pathlib import Path

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray

from continuum_swr_replay.analysis.event_definition.analyzed_time import (
    read_swr_table,
)
from continuum_swr_replay.analysis.event_evidence.bin_facts import (
    require_swr_observed,
)
from continuum_swr_replay.analysis.event_evidence.likelihood_advantage import (
    likelihood_advantage_statistics,
)
from continuum_swr_replay.analysis.event_evidence.per_event_run import (
    WINDOW_EVENT_COLUMNS,
    decode_time,
    file_input,
    restriction_bin_columns,
)
from continuum_swr_replay.analysis.event_evidence.restriction_contrasts import (
    ALL_CONTRASTS,
    CONTRASTS,
    FAMILY_SUFFIX,
    IMMOBILE_IN_SWR,
    IMMOBILE_OUTSIDE_SWR,
    SCORE_COLUMNS,
    table_contrasts,
    table_score_columns,
)
from continuum_swr_replay.analysis.event_evidence.state_evidence.windows import (
    epoch_windows,
)
from continuum_swr_replay.analysis.event_evidence.tetrode_holdout import (
    window_rows,
    window_sums,
)
from continuum_swr_replay.decoding.identifiers import parse_epoch_identifier
from continuum_swr_replay.intervals import sample_step
from continuum_swr_replay.paths import (
    BIN_FACTS_NAME,
    EVENT_BIN_FACTS_DIR,
    EVENT_NONLOCAL_RESTRICTION_DIR,
    EVENT_PARTICIPATION_DIR,
    EVENT_TETRODE_HOLDOUT_DIR,
    NONLOCAL_RESTRICTION_BINS_NAME,
    NONLOCAL_RESTRICTION_WINDOWS_NAME,
    PARTICIPATION_NAME,
    TETRODE_HOLDOUT_NAME,
)
from continuum_swr_replay.runs.io import json_ready, output_path
from continuum_swr_replay.tables.io import write_table

UNITS = {"per_spike": "n_spikes", "per_s": "duration_s"}
"""Each unit of a contrast and the window's column it is divided by."""

OUTSIDE_SWR_SUFFIX = "_outside_swr"
"""The suffix of a window's columns over its bins outside SWRs only
(:func:`outside_swr_bins`, :func:`restriction_window_sums`)."""


OUTSIDE_SWR_COLUMNS = (
    "n_bins_outside_swr",
    "duration_outside_swr_s",
    *(f"{column}{OUTSIDE_SWR_SUFFIX}" for column in SCORE_COLUMNS),
)
"""The window table's columns over the bins outside SWRs (the canonical
run's)."""

PARTS = ("whole", "outside_swr")
"""Each part of a window a contrast is read over, in both units: the whole
window, or only its bins outside SWRs (:func:`outside_swr_bins`), per spike in
them (``n_spikes_outside_swr``) and per second of them."""

IN_VISIT_SUFFIX = "_outside_swr_in_visit"
"""The suffix of a window's columns over its bins outside SWRs
(:func:`outside_swr_bins`) that are inside a well visit
(:func:`window_bin_fact_sums`)."""


def bin_fact_columns(score_columns: Sequence[str] = SCORE_COLUMNS) -> tuple:
    """The window table's columns from the per-bin facts
    (:func:`window_bin_fact_sums`), for a per-bin table with
    ``score_columns``."""
    return (
        "n_spikes_outside_swr",
        "n_bins_outside_swr_in_visit",
        "n_spikes_outside_swr_in_visit",
        *(f"{column}{IN_VISIT_SUFFIX}" for column in score_columns),
    )


BIN_FACT_COLUMNS = bin_fact_columns()
"""The window table's columns from the per-bin facts
(:func:`window_bin_fact_sums`; the canonical run's)."""

WINDOW_KEYS = ("window_id", "event_id", "kind", "group")
"""The columns that name a window (``epoch_windows``)."""

WINDOW_BIN_COLUMNS = ("time", *SCORE_COLUMNS, "in_swr", "category")
"""The per-bin table's columns :func:`window_table` reads; it also reads the
score columns of any other model the table holds
(``restriction_contrasts.table_score_columns``)."""

EVENT_TABLE_NOTE = "event_table_note"
"""The window run's settings key of the note it records when the event table it
read is not the one the held-out tetrode run read: ``event_table_sha256`` (the
window run's) and ``tetrode_holdout_event_table_sha256`` (the held-out tetrode
run's). The windows are still matched to the held-out tetrode run's
(:func:`window_spike_counts`), and the events summary marks every value read
from a run with the note pending."""


def outside_swr_bins(category: ArrayLike, swr_observed: ArrayLike) -> NDArray[np.bool_]:
    """Which bins (or rows of sums keyed by both) are outside an SWR: in the
    category ``immobile_outside_swr`` where SWR detection was observed.

    The restriction run's category (``nonlocal_restriction.bin_categories``)
    puts an immobile analyzed bin outside every SWR of the source in
    ``immobile_outside_swr`` whether or not detection was observed there; a bin
    where it was not is not known to be outside an SWR. This is the one rule
    every sum "outside SWRs" uses: the window sums
    (``restriction_windows``) and the time sums (``restriction_totals``).

    Parameters
    ----------
    category : array_like of str, shape (n,)
        Each bin's (or row's) category.
    swr_observed : array_like of bool, shape (n,)
        Whether SWR detection was observed there (the per-bin facts'
        ``swr_observed``).

    Returns
    -------
    np.ndarray of bool, shape (n,)
    """
    category = np.asarray(category).astype(str)
    swr_observed = np.asarray(swr_observed, dtype=bool)
    if swr_observed.shape != category.shape:
        raise ValueError("swr_observed is not one value per bin of the category")
    return (category == IMMOBILE_OUTSIDE_SWR) & swr_observed


def not_observed_outside_swr_bins(
    category: ArrayLike, swr_observed: ArrayLike
) -> NDArray[np.bool_]:
    """Which bins (or rows of sums keyed by both) :func:`outside_swr_bins`
    leaves out: in the category ``immobile_outside_swr`` where SWR detection was
    not observed.

    Parameters
    ----------
    category, swr_observed : array_like, shape (n,)
        As :func:`outside_swr_bins` takes them.

    Returns
    -------
    np.ndarray of bool, shape (n,)
    """
    category = np.asarray(category).astype(str)
    return (category == IMMOBILE_OUTSIDE_SWR) & ~outside_swr_bins(
        category, swr_observed
    )


def restriction_window_sums(
    bins: pd.DataFrame, windows: pd.DataFrame, *, swr_observed: ArrayLike
) -> pd.DataFrame:
    """Each window's bins and summed scores of the three models.

    Parameters
    ----------
    bins : pd.DataFrame
        The epoch's per-bin table of the restriction run, one row per decode
        bin in time order: ``time`` (s), the score columns
        (:data:`.restriction_contrasts.SCORE_COLUMNS`, and those of any other
        model the table holds, ``restriction_contrasts.table_score_columns``),
        ``in_swr`` and ``category``.
    windows : pd.DataFrame
        The epoch's windows (``epoch_windows``): :data:`WINDOW_KEYS` and the
        first and last bin ``s`` and ``e`` (inclusive), positions in ``bins``.
    swr_observed : array_like of bool, shape (n_bins,)
        Whether SWR detection was observed at each bin of ``bins`` (the
        per-bin facts' ``swr_observed``).

    Returns
    -------
    pd.DataFrame
        One row per window, in ``windows``' order: :data:`WINDOW_KEYS`, ``s``,
        ``e``, ``n_bins``, ``n_bins_in_swr`` (bins with ``in_swr``),
        ``n_bins_immobile`` (bins in an immobile category), ``n_bins_excluded``
        (bins in excluded time), ``n_bins_not_finite`` (bins with any score
        that is not finite), ``n_bins_outside_swr_not_observed`` (bins in the
        category ``immobile_outside_swr`` where SWR detection was not observed:
        left out of the bins outside SWRs), ``duration_s`` (``n_bins`` times
        the time grid's step) and the float64 sum of each score column (NaN
        where a bin of the window has that score not finite); then the same
        over the window's bins outside SWRs only (:func:`outside_swr_bins`,
        :data:`OUTSIDE_SWR_COLUMNS`): ``n_bins_outside_swr``,
        ``duration_outside_swr_s`` and each score's float64 sum over them,
        ``<score>_outside_swr`` (0 without such bins, NaN where one of them has
        that score not finite).

    Raises
    ------
    ValueError
        If a window is empty or reaches outside ``bins``, or ``swr_observed``
        is not one value per bin.
    """
    s, e = window_bounds(windows, len(bins))
    rows = window_rows(s, e)
    columns = table_score_columns(bins.columns)
    scores = bins[list(columns)].to_numpy(dtype=np.float64)[rows]
    finite = np.isfinite(scores)
    every_category = bins["category"].astype(str).to_numpy()
    outside = outside_swr_bins(every_category, swr_observed)[rows]
    category = every_category[rows]
    counts = {
        "n_bins_in_swr": bins["in_swr"].to_numpy(dtype=bool)[rows],
        "n_bins_immobile": np.isin(category, [IMMOBILE_IN_SWR, IMMOBILE_OUTSIDE_SWR]),
        "n_bins_excluded": category == "excluded",
        "n_bins_not_finite": ~finite.all(axis=1),
        "n_bins_outside_swr_not_observed": not_observed_outside_swr_bins(
            every_category, swr_observed
        )[rows],
        "n_bins_outside_swr": outside,
    }
    # every bin, then the bins outside SWRs only: the bins with a score not
    # finite, and the scores summed over the finite ones
    within = outside[:, np.newaxis]
    summed = _block_sums(
        {
            **counts,
            "not_finite": ~finite,
            "scores": np.where(finite, scores, 0.0),
            "not_finite_outside_swr": ~finite & within,
            "scores_outside_swr": np.where(finite & within, scores, 0.0),
        },
        rows,
        s,
        e,
    )
    counted = {name: np.rint(summed[name][:, 0]).astype(np.int64) for name in counts}
    whole = summed["scores"]
    whole[summed["not_finite"] > 0] = np.nan
    outside_sums = summed["scores_outside_swr"]
    outside_sums[summed["not_finite_outside_swr"] > 0] = np.nan
    n_bins = e - s + 1
    step = sample_step(bins["time"].to_numpy(dtype=float))
    # the columns of the whole window first, then those over the bins outside
    # SWRs
    out = windows[[*WINDOW_KEYS, "s", "e"]].reset_index(drop=True)
    out["n_bins"] = n_bins
    for name in (
        "n_bins_in_swr",
        "n_bins_immobile",
        "n_bins_excluded",
        "n_bins_not_finite",
        "n_bins_outside_swr_not_observed",
    ):
        out[name] = counted[name]
    out["duration_s"] = n_bins * step
    for j, column in enumerate(columns):
        out[column] = whole[:, j]
    out["n_bins_outside_swr"] = counted["n_bins_outside_swr"]
    out["duration_outside_swr_s"] = counted["n_bins_outside_swr"] * step
    for j, column in enumerate(columns):
        out[f"{column}{OUTSIDE_SWR_SUFFIX}"] = outside_sums[:, j]
    return out


def window_bin_fact_sums(
    bins: pd.DataFrame, facts: pd.DataFrame, windows: pd.DataFrame
) -> pd.DataFrame:
    """Each window's spikes, and its sums over its bins outside SWRs inside a
    well visit, from the epoch's per-bin facts.

    Parameters
    ----------
    bins : pd.DataFrame
        The epoch's per-bin table of the restriction run, as
        :func:`restriction_window_sums` takes it.
    facts : pd.DataFrame
        The epoch's per-bin facts (``bin_facts.bin_facts``), one row per bin of
        the same time grid: ``time``, ``n_spikes``, ``in_well_visit`` and
        ``swr_observed``.
    windows : pd.DataFrame
        The epoch's windows, as :func:`restriction_window_sums` takes them.

    Returns
    -------
    pd.DataFrame
        One row per window, in ``windows``' order: ``n_spikes_bins`` (the
        window's spikes over all its bins; the window runner checks them
        against the held-out tetrode run's ``n_spikes``) and
        :data:`BIN_FACT_COLUMNS`:
        ``n_spikes_outside_swr`` (spikes in its bins outside SWRs,
        :func:`outside_swr_bins`), ``n_bins_outside_swr_in_visit`` and
        ``n_spikes_outside_swr_in_visit`` (bins and spikes of those inside a
        well visit) and each score's float64 sum over the latter,
        ``<score>_outside_swr_in_visit`` (0 without such bins; the restriction
        run's scores are finite, its sums raise otherwise).

    Raises
    ------
    ValueError
        If the facts' time is not the per-bin table's, the facts have no
        ``swr_observed``, or a window is empty or reaches outside ``bins``.
    """
    check_facts_time(bins, facts)
    require_swr_observed(facts)
    s, e = window_bounds(windows, len(bins))
    rows = window_rows(s, e)
    spikes = facts["n_spikes"].to_numpy(dtype=np.float64)[rows]
    outside = outside_swr_bins(
        bins["category"].astype(str).to_numpy(), facts["swr_observed"].to_numpy()
    )[rows]
    in_visit = outside & facts["in_well_visit"].to_numpy(dtype=bool)[rows]
    columns = table_score_columns(bins.columns)
    scores = bins[list(columns)].to_numpy(dtype=np.float64)[rows]
    counts = {
        "n_spikes_bins": spikes,
        "n_spikes_outside_swr": spikes * outside,
        "n_bins_outside_swr_in_visit": in_visit,
        "n_spikes_outside_swr_in_visit": spikes * in_visit,
    }
    summed = _block_sums(
        {
            **counts,
            "scores_in_visit": np.where(in_visit[:, np.newaxis], scores, 0.0),
        },
        rows,
        s,
        e,
    )
    out = pd.DataFrame(
        {name: np.rint(summed[name][:, 0]).astype(np.int64) for name in counts}
    )
    for j, column in enumerate(columns):
        out[f"{column}{IN_VISIT_SUFFIX}"] = summed["scores_in_visit"][:, j]
    return out


def window_table(
    bins: pd.DataFrame, facts: pd.DataFrame, windows: pd.DataFrame
) -> pd.DataFrame:
    """Each window's summed scores (:func:`restriction_window_sums`), its
    spikes and its sums from the per-bin facts (:func:`window_bin_fact_sums`).

    Parameters
    ----------
    bins, facts, windows : pd.DataFrame
        As :func:`window_bin_fact_sums` takes them.

    Returns
    -------
    pd.DataFrame
        :func:`restriction_window_sums`' columns, then ``n_spikes`` (the
        window's spikes over all its bins, from the per-bin facts) and
        :data:`BIN_FACT_COLUMNS`.

    Raises
    ------
    ValueError
        As :func:`restriction_window_sums` and :func:`window_bin_fact_sums`.
    """
    from_facts = window_bin_fact_sums(bins, facts, windows)
    table = restriction_window_sums(
        bins, windows, swr_observed=facts["swr_observed"].to_numpy()
    )
    table["n_spikes"] = from_facts["n_spikes_bins"].to_numpy()
    for column in bin_fact_columns(table_score_columns(bins.columns)):
        table[column] = from_facts[column].to_numpy()
    return table


def window_bounds(windows: pd.DataFrame, n_bins: int) -> tuple[NDArray, NDArray]:
    """The windows' first and last bins, ``s`` and ``e`` (int64).

    Raises
    ------
    ValueError
        If a window is empty or reaches outside a per-bin table of ``n_bins``
        rows.
    """
    s = windows["s"].to_numpy(dtype=np.int64)
    e = windows["e"].to_numpy(dtype=np.int64)
    if (e < s).any() or (s < 0).any() or (e >= n_bins).any():
        raise ValueError("a window is empty or reaches outside the per-bin table")
    return s, e


def check_facts_time(bins: pd.DataFrame, facts: pd.DataFrame) -> None:
    """Raise a ValueError unless the per-bin facts' time is the per-bin table's."""
    if not np.array_equal(
        facts["time"].to_numpy(dtype=float), bins["time"].to_numpy(dtype=float)
    ):
        raise ValueError("the per-bin facts' time is not the per-bin table's")


def _block_sums(
    blocks: Mapping[str, NDArray], rows: NDArray, starts: NDArray, ends: NDArray
) -> dict[str, NDArray]:
    """Each window's sums of each named block of per-bin columns.

    The blocks, each aligned with ``rows`` and of one column (shape
    ``(n_rows,)``) or several (``(n_rows, n_columns)``), are summed side by side,
    in the order given, in one :func:`~.tetrode_holdout.window_sums` call.

    Returns
    -------
    dict
        Each block's window sums, float64, shape ``(n_windows, n_columns)``.
    """
    columns = [
        block if block.ndim == 2 else block[:, np.newaxis]
        for block in map(np.asarray, blocks.values())
    ]
    summed = window_sums(np.column_stack(columns), rows, starts, ends)
    edges = np.cumsum([0, *(column.shape[1] for column in columns)])
    return {
        name: summed[:, first:last]
        for name, first, last in zip(blocks, edges[:-1], edges[1:], strict=True)
    }


def outside_swr_window_counts(windows: pd.DataFrame) -> pd.DataFrame:
    """Per kind and group, the windows, those with bins outside SWRs, those with
    such bins but no spike in them (no value per spike there), and those with
    such bins outside a well visit (a window that runs past the final poke-out
    of its visit, or lies outside one).

    Parameters
    ----------
    windows : pd.DataFrame
        :func:`restriction_window_sums`' rows with :data:`BIN_FACT_COLUMNS`,
        ``kind`` and ``group``.

    Returns
    -------
    pd.DataFrame
        Indexed by ``kind`` and ``group``: ``n_windows``,
        ``n_with_bins_outside_swr``, ``n_without_spikes_outside_swr`` and
        ``n_with_bins_outside_swr_outside_visit``.
    """
    with_bins = windows["n_bins_outside_swr"] > 0
    return (
        windows.assign(
            n_windows=1,
            n_with_bins_outside_swr=with_bins,
            n_without_spikes_outside_swr=with_bins
            & (windows["n_spikes_outside_swr"] == 0),
            n_with_bins_outside_swr_outside_visit=windows["n_bins_outside_swr"]
            > windows["n_bins_outside_swr_in_visit"],
        )
        .groupby(["kind", "group"], sort=True)[
            [
                "n_windows",
                "n_with_bins_outside_swr",
                "n_without_spikes_outside_swr",
                "n_with_bins_outside_swr_outside_visit",
            ]
        ]
        .sum()
        .astype(np.int64)
    )


def window_spike_counts(holdout: pd.DataFrame, windows: pd.DataFrame) -> pd.Series:
    """Each window's spike count over every tetrode, from the held-out tetrode
    run's rows of the same epoch.

    Parameters
    ----------
    holdout : pd.DataFrame
        The epoch's ``tetrode_holdout`` table, one row per window and tetrode:
        :data:`WINDOW_KEYS`, ``tetrode``, ``n_bins`` and ``n_spikes``.
    windows : pd.DataFrame
        The epoch's windows (``epoch_windows``).

    Returns
    -------
    pd.Series
        ``n_spikes`` (int), indexed by ``window_id`` in ``windows``' order.

    Raises
    ------
    ValueError
        If the two runs' windows differ by id, event, kind, group or length
        (the held-out tetrode table does not hold a window's first bin, so a
        window of the same length at another place is not seen here; the
        runner stops unless both runs read the same participation tables, and
        records a note, :data:`EVENT_TABLE_NOTE`, when they read different
        event tables), or if a window does not have one row for each of the table's
        tetrodes (its spike count would miss a tetrode).
    """
    keys = list(WINDOW_KEYS)
    by_window = holdout.groupby(keys, sort=False)
    tetrodes = by_window["tetrode"].agg(["size", "nunique"])
    n_tetrodes = holdout["tetrode"].nunique()
    if not (tetrodes.to_numpy() == n_tetrodes).all():
        raise ValueError(
            "a window of the held-out tetrode run does not have one row per tetrode"
        )
    held = by_window["n_spikes"].sum().reset_index()
    held["n_bins"] = by_window["n_bins"].max().to_numpy()
    if not (by_window["n_bins"].nunique() == 1).all():
        raise ValueError("a window of the held-out tetrode run has two lengths")
    ours = windows[keys].assign(n_bins=windows["e"] - windows["s"] + 1)
    merged = ours.merge(
        held, on=[*keys, "n_bins"], how="outer", indicator=True, validate="one_to_one"
    )
    unmatched = merged[merged["_merge"] != "both"]
    if len(unmatched):
        raise ValueError(
            f"{len(unmatched)} windows are not the held-out tetrode run's: "
            f"{unmatched[keys + ['n_bins', '_merge']].head().to_dict('records')}"
        )
    spikes = merged.set_index("window_id")["n_spikes"].astype(np.int64)
    return spikes.reindex(windows["window_id"].to_numpy())


def contrast_column(contrast: str, family: str, unit: str, part: str = "whole") -> str:
    """The name of a window's contrast column, e.g. ``full_minus_swr_per_spike``,
    ``full_minus_swr_two_sided_per_s`` or, over the bins outside SWRs,
    ``full_minus_swr_outside_swr_per_s``."""
    where = OUTSIDE_SWR_SUFFIX if part == "outside_swr" else ""
    return f"{contrast}{FAMILY_SUFFIX[family]}{where}_{unit}"


def window_contrasts(
    windows: pd.DataFrame, parts: Sequence[str] = PARTS
) -> pd.DataFrame:
    """Each window's contrasts, per spike and per second, in both families,
    over the whole window and over its bins outside SWRs.

    Parameters
    ----------
    windows : pd.DataFrame
        :func:`restriction_window_sums`' rows with ``n_spikes``.
    parts : sequence of str, optional
        The parts of the window (:data:`PARTS`); by default both. The part
        ``"outside_swr"`` reads the columns :data:`OUTSIDE_SWR_COLUMNS` and
        :data:`BIN_FACT_COLUMNS`.

    Returns
    -------
    pd.DataFrame
        ``windows`` with one column per part, contrast, family and unit
        (:func:`contrast_column`), for every contrast whose two models the
        windows hold (``restriction_contrasts.table_contrasts``: the canonical
        three, and those of the fourth model when its columns are there). Over the whole window: the contrast's window
        sum (nats) divided by ``n_spikes`` (NaN without spikes) or by
        ``duration_s``. So the two units do not cover the same windows: a
        window without spikes has a value per second and none per spike (the
        statistics' ``n_scored`` counts the windows with a value). Outside SWRs: the contrast summed over the
        window's bins outside SWRs (:func:`outside_swr_bins`) divided by their
        spikes,
        ``n_spikes_outside_swr`` (NaN without a spike there), or by their
        duration, ``duration_outside_swr_s``; NaN for a window with no such bin
        (an event wholly inside its SWR). Every contrast of a window with a bin
        in excluded time is NaN.
    """
    out = windows.copy()
    kept = out["n_bins_excluded"].to_numpy() == 0
    for part in _chosen(parts, PARTS, "part"):
        if part == "outside_swr":
            seconds = out["duration_outside_swr_s"]
            spikes = out["n_spikes_outside_swr"]
            divisors = {
                "per_spike": spikes.where(spikes > 0).to_numpy(float),
                "per_s": seconds.where(seconds > 0).to_numpy(float),
            }
            where = OUTSIDE_SWR_SUFFIX
        else:
            divisors = {
                "per_spike": out["n_spikes"].where(out["n_spikes"] > 0).to_numpy(float),
                "per_s": out["duration_s"].to_numpy(float),
            }
            where = ""
        for contrast, (a, b) in table_contrasts(out.columns).items():
            for family, suffix in FAMILY_SUFFIX.items():
                difference = (
                    out[f"{a}{suffix}{where}"].to_numpy()
                    - out[f"{b}{suffix}{where}"].to_numpy()
                )
                for unit in UNITS:
                    out[contrast_column(contrast, family, unit, part)] = np.where(
                        kept, difference / divisors[unit], np.nan
                    )
    return out


def restriction_window_statistics(
    windows: pd.DataFrame,
    *,
    n_boot: int = 1000,
    seed: int = 0,
    families: Sequence[str] | None = None,
    contrasts: Sequence[str] | None = None,
    units: Sequence[str] | None = None,
    kinds: Sequence[str] | None = None,
    parts: Sequence[str] = ("whole",),
) -> pd.DataFrame:
    """Each contrast's per-animal values, their mean and its interval, by
    score family, unit, kind of window, group and part of the window.

    For each part of the window, family, contrast and unit
    (:func:`window_contrasts`' columns) and each kind of window (``"event"``,
    ``"control"``):
    ``likelihood_advantage_statistics`` over that kind's windows, per group
    (an animal's value is the median over its epochs of each epoch's median
    window; the estimate is the mean over animals; the 95 % interval is from
    the nested bootstrap of animals, epochs and windows), as the held-out
    tetrode figure's ``tetrode_holdout.holdout_statistics`` does.

    Parameters
    ----------
    windows : pd.DataFrame
        The cohort's windows: :func:`restriction_window_sums`' rows with
        ``n_spikes``, ``epoch_id`` and ``animal``.
    n_boot, seed : int, optional
        The bootstrap's replicates and seed, the same for every row.
    families, contrasts, units, kinds : sequence of str, optional
        Only these score families (:data:`.restriction_contrasts.FAMILY_SUFFIX`),
        contrasts (of :data:`.restriction_contrasts.ALL_CONTRASTS`), units
        (:data:`UNITS`) and kinds of window; each defaults to all of them,
        except the contrasts, which default to the canonical three
        (:data:`.restriction_contrasts.CONTRASTS`). A contrast of the fourth
        model needs windows of a run that scored it. Each row's bootstrap starts from ``seed``
        on its own, so a row is the same whichever others are computed.
    parts : sequence of str, optional
        The parts of the window (:data:`PARTS`): ``"whole"`` (the
        default) and ``"outside_swr"``, the window's bins outside SWRs
        (:func:`outside_swr_bins`), read per spike in them and per second. A
        window with no such bin, or (per spike) no spike in them, has no value
        there and is counted in ``n_events`` but not in ``n_scored``
        (:func:`outside_swr_window_counts` counts the two apart).

    Returns
    -------
    pd.DataFrame
        One row per chosen family, contrast, unit, kind, group and part: those
        keys, ``estimate``, ``ci_low``, ``ci_high``, ``animals`` (the animals'
        values), ``animal_names``, ``n_events`` (windows), ``n_scored``
        (windows with a value), ``n_animals`` and ``n_animals_positive``
        (animals whose value is above zero).

    Raises
    ------
    ValueError
        If a choice is unknown, a chosen contrast's models are not in the
        windows, or no window is of a chosen kind.
    """
    families = _chosen(families, FAMILY_SUFFIX, "family")
    contrasts = _chosen(
        list(CONTRASTS) if contrasts is None else contrasts, ALL_CONTRASTS, "contrast"
    )
    if missing := sorted(set(contrasts) - set(table_contrasts(windows.columns))):
        raise ValueError(
            f"the windows do not hold the models of contrasts {missing}: they "
            "are of a run that did not score them"
        )
    units = _chosen(units, UNITS, "unit")
    parts = _chosen(parts, PARTS, "part")
    scored = window_contrasts(windows, parts)
    if kinds is not None:
        missing = set(kinds) - set(scored["kind"])
        if missing:
            raise ValueError(f"no windows of kind {sorted(missing)}")
        scored = scored[scored["kind"].isin(kinds)]
    rows = []
    for part in parts:
        for family in families:
            for contrast in contrasts:
                for unit in units:
                    column = contrast_column(contrast, family, unit, part)
                    for kind, mine in scored.groupby("kind", sort=True):
                        statistics = likelihood_advantage_statistics(
                            mine, column=column, n_boot=n_boot, seed=seed
                        ).reset_index()
                        rows.append(
                            statistics.assign(
                                family=family,
                                contrast=contrast,
                                unit=unit,
                                kind=kind,
                                part=part,
                            )
                        )
    table = pd.concat(rows, ignore_index=True)
    table["n_animals_positive"] = [int((a > 0).sum()) for a in table["animals"]]
    keys = ["family", "contrast", "unit", "kind", "group", "part"]
    return table[keys + [c for c in table.columns if c not in keys]]


def _chosen(
    chosen: Sequence[str] | None, known: Collection[str], name: str
) -> list[str]:
    """``chosen`` in ``known``'s order, or all of ``known`` when None.

    Raises
    ------
    ValueError
        If ``chosen`` names one that ``known`` does not hold.
    """
    if chosen is None:
        return list(known)
    unknown = set(chosen) - set(known)
    if unknown:
        raise ValueError(f"unknown {name}: {sorted(unknown)}")
    return [key for key in known if key in chosen]


# --- one epoch of the window run ---------------------------------------------

HOLDOUT_COLUMNS = [*WINDOW_KEYS, "tetrode", "n_bins", "n_spikes"]
"""The held-out tetrode table's columns :func:`run_epoch` reads."""


def run_epoch(
    epoch_id: str,
    event_table: Path,
    data_dir: Path,
    output: Path,
    restriction_dir: Path | None = None,
    facts_dir: Path | None = None,
) -> dict:
    """Sum one epoch's windows, write its table and return its record.

    ``restriction_dir`` is the restriction run read, by default
    ``data_dir / EVENT_NONLOCAL_RESTRICTION_DIR``, and ``facts_dir`` the
    per-bin facts run, by default ``data_dir / EVENT_BIN_FACTS_DIR``.

    Raises
    ------
    ValueError
        If the per-bin table's time is not the decode frame's, the per-bin
        facts' time is not the per-bin table's, the windows are not the
        held-out tetrode run's, or the per-bin facts' spikes in a window are
        not the held-out tetrode run's.
    """
    started = clock.time()
    restriction_dir = restriction_dir or data_dir / EVENT_NONLOCAL_RESTRICTION_DIR
    facts_dir = facts_dir or data_dir / EVENT_BIN_FACTS_DIR
    bins_path = output_path(epoch_id, restriction_dir, NONLOCAL_RESTRICTION_BINS_NAME)
    facts_path = output_path(epoch_id, facts_dir, BIN_FACTS_NAME)
    holdout_path = output_path(
        epoch_id, data_dir / EVENT_TETRODE_HOLDOUT_DIR, TETRODE_HOLDOUT_NAME
    )
    participation_path = output_path(
        epoch_id, data_dir / EVENT_PARTICIPATION_DIR, PARTICIPATION_NAME
    )
    bins = pd.read_parquet(
        bins_path, columns=restriction_bin_columns(bins_path, WINDOW_BIN_COLUMNS)
    )
    time = decode_time(epoch_id, data_dir)
    if not np.array_equal(bins["time"].to_numpy(dtype=float), time):
        raise ValueError("the per-bin table's time is not the decode frame's")
    windows = epoch_windows(
        time,
        read_swr_table(event_table, columns=WINDOW_EVENT_COLUMNS),
        pd.read_parquet(participation_path),
    )
    facts = pd.read_parquet(facts_path)
    table = window_table(bins, facts, windows)
    held_out_spikes = window_spike_counts(
        pd.read_parquet(holdout_path, columns=HOLDOUT_COLUMNS), windows
    ).to_numpy()
    differ = table["n_spikes"].to_numpy() != held_out_spikes
    if differ.any():
        raise ValueError(
            f"{int(differ.sum())} windows' spikes in the per-bin facts are not the "
            "held-out tetrode run's"
        )
    animal = parse_epoch_identifier(epoch_id).animal
    table.insert(0, "animal", animal)
    table.insert(0, "epoch_id", epoch_id)
    write_table(table, output_path(epoch_id, output, NONLOCAL_RESTRICTION_WINDOWS_NAME))

    no_swr_events = (table["kind"] == "event") & (table["group"] == "no SWR")
    return json_ready(
        {
            "status": "ok",
            "n_windows": len(table),
            "n_windows_by_kind_group": {
                f"{kind}, {group}": int(n)
                for (kind, group), n in table.groupby(["kind", "group"]).size().items()
            },
            "n_windows_with_excluded_bins": int((table["n_bins_excluded"] > 0).sum()),
            "n_windows_with_bins_not_immobile": int(
                (table["n_bins_immobile"] < table["n_bins"]).sum()
            ),
            "n_windows_not_finite": int((table["n_bins_not_finite"] > 0).sum()),
            "n_windows_without_spikes": int((table["n_spikes"] == 0).sum()),
            "n_no_swr_events_with_in_swr_bins": int(
                (no_swr_events & (table["n_bins_in_swr"] > 0)).sum()
            ),
            "n_in_swr_bins_of_no_swr_events": int(
                table.loc[no_swr_events, "n_bins_in_swr"].sum()
            ),
            "n_events_without_bins_outside_swr": int(
                ((table["kind"] == "event") & (table["n_bins_outside_swr"] == 0)).sum()
            ),
            "n_events_without_spikes_outside_swr": int(
                (
                    (table["kind"] == "event")
                    & (table["n_bins_outside_swr"] > 0)
                    & (table["n_spikes_outside_swr"] == 0)
                ).sum()
            ),
            "n_bins_outside_swr_not_observed": int(
                table["n_bins_outside_swr_not_observed"].sum()
            ),
            "n_spikes": int(facts["n_spikes"].sum()),
            "bin_s": sample_step(time),
            "epoch_inputs": {
                "bins": file_input(bins_path),
                "bin_facts": file_input(facts_path),
                "tetrode_holdout": file_input(holdout_path),
                "participation": file_input(participation_path),
            },
            "seconds": round(clock.time() - started, 1),
        }
    )
