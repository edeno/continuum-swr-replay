"""The mpfc summary's series values: what mPFC units do around SWR and No SWR
events, read from the stored tables of a run of the mPFC model series
(``docs/mpfc_series.md``; ``pinned_runs.MPFC_SERIES_RUN``) and of its
cross-validation (``pinned_runs.MPFC_SERIES_HELDOUT``), as Figure 7 draws them
(``scripts/figures/generate_figure07.py``).

Every number is read from a table the runs already hold, through the mPFC
run reader that Figure 7 reads through too
(:mod:`~continuum_swr_replay.analysis.replay_models.mpfc.run_reader`: every
table whole and over every planned animal, the held-out stage's run made with
the same fits).
The statistics are functions of ``analysis.replay_models.mpfc``, called as
the figure calls them: ``summaries`` (``responding_cells``,
``kind_similarity_by_day``, ``values_over_animals``,
``peak_time_histogram``) and the held-out entries of
``comparison`` (``HELDOUT_KIND_ENTRIES``,
``HELDOUT_DEPENDENCE_ENTRIES``, ``HELDOUT_PLACE_ENTRIES``). This module
selects rows and names the values.

- :func:`share_values`: the share of units with a response to each kind, to
  the difference of the two, to SWRs without a non-local event, and whose
  response depends on the content on the current arm or on reward (Figure 7
  b, e and g; ``responding_share__over_animals`` and
  ``__spread_over_days``), and on each other content weight of the joint
  model (no figure), each with the shares whose rate is only higher and only
  lower with more of the weight (no figure);
- :func:`similarity_values`: the units of panel c, the share of the units
  responding to both kinds whose two peaks have one sign, the peaks' rank
  correlation (panel c) and the responding units' median peak time (panel
  d);
- :func:`heldout_values`: the held-out gain of each entry of panels f and h
  and of the place models (no figure; one of them, Q-place-content against
  Q-place, is made from the stage's stored scores, no stage made it:
  ``comparison.COMPARISONS_FROM_SCORES``), in nats per held-out spike, at the
  animal unit, over every held-out row and over each region of them (inside
  and outside the event window; no figure).

A value read from a table made on other tables than the current ones is
pending (:func:`~continuum_swr_replay.reported.behavior.inputs.fit_staleness`),
and so is one whose summary row has a unit without a value, or one of a run
whose own record is stale (``SeriesRun.run_note``). The run itself is no longer
marked as a draft: it is the rebuild's run (the lead, 2026-12-14).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from continuum_swr_replay.analysis.replay_models.mpfc import (
    comparison as msc,
)
from continuum_swr_replay.analysis.replay_models.mpfc import (
    io as msio,
)
from continuum_swr_replay.analysis.replay_models.mpfc import (
    run_reader as mrr,
)
from continuum_swr_replay.analysis.replay_models.mpfc import (
    summaries as mss,
)
from continuum_swr_replay.analysis.replay_models.mpfc.rows import (
    KERNEL_HALF_WIDTH_S,
)
from continuum_swr_replay.analysis.replay_models.mpfc.summaries import (
    JOINT,
    KINDS_MODEL,
    LFP_ONLY_KERNEL,
    LFP_ONLY_MODEL,
)
from continuum_swr_replay.analysis.replay_models.series_run_reader import (
    series_run_staleness,
)
from continuum_swr_replay.reported.behavior.common import (
    BY_DAY,
    ESTIMATE_TEXT,
    FIT_BY_TEXT,
)
from continuum_swr_replay.reported.behavior.inputs import fit_staleness
from continuum_swr_replay.reported.formatting import milliseconds
from continuum_swr_replay.reported.mpfc.common import TAGS
from continuum_swr_replay.reported.series_values import (
    finite,
    one_row,
    summary_values,
    without_value_note,
)
from continuum_swr_replay.reported.values import Tags, Value, pend, value_factory
from continuum_swr_replay.runs.io import rel

KERNELS = {"swr": mss.SWR_KERNEL, "no_swr": mss.NO_SWR_KERNEL}
"""Each kind's kernel by its key word (the models and terms are declared in
``summaries``, as Figure 7 reads them)."""
RESPONDING = "share_responding"

#: The direction of a dependence (no figure): key word, the estimand of the
#: weighted kernel's responding share (``summaries.responding_share_by_day``),
#: and what it says. A weighted kernel is the change in the log rate per unit
#: of its weight, so above zero is a higher rate with more of the weight.
DEPENDENCE_DIRECTIONS: tuple[tuple[str, str, str], ...] = (
    (
        "increase",
        "share_above_only",
        "as an increase only (the weighted kernel above zero at some lag, never "
        "below: a higher rate with more of it)",
    ),
    (
        "decrease",
        "share_below_only",
        "as a decrease only (the weighted kernel below zero at some lag, never "
        "above: a lower rate with more of it)",
    ),
)

KERNEL_CURVES, PEAK_TIMES = mrr.KERNEL_CURVES, mrr.PEAK_TIMES
SHARES_OVER_ANIMALS, SHARES_SPREAD = mrr.SHARES_OVER_ANIMALS, mrr.SHARES_SPREAD
#: The summary tables read, with the models read of each (None: every model),
#: asked of the run reader (``mpfc.run_reader``).
TABLE_MODELS: dict[str, list[str] | None] = {
    KERNEL_CURVES: [KINDS_MODEL],
    PEAK_TIMES: [KINDS_MODEL],
    SHARES_OVER_ANIMALS: None,
    SHARES_SPREAD: None,
}
#: What the response of ``joint`` may depend on, every weight of the series
#: (``models.WEIGHTS``): key word, the weight of the weighted kernels
#: ``k(E_swr:<weight>)``, ``k(E_noswr:<weight>)``, what it is, and its tags
#: (Figure 7g draws the content on the current arm and reward; the other
#: content weights, ``rows.ARM_WEIGHTS``, are in no figure). A content
#: share's kernel is the change in the response per unit of content moved
#: from the far wells' arms to its place.
DEPENDENCE_WEIGHTS: tuple[tuple[str, str, str, Tags], ...] = (
    (
        "content",
        mss.CONTENT_WEIGHT,
        "the share of the event's content on the arm of the current well",
        TAGS["series_dependence"],
    ),
    (
        "content_near_well",
        "near_well",
        "the share of the event's content on the arm of the other well of the "
        "current patch",
        TAGS["series_dependence_not_drawn"],
    ),
    (
        "content_near_trunk",
        "near_trunk",
        "the share of the event's content on the current patch's trunk arm",
        TAGS["series_dependence_not_drawn"],
    ),
    (
        "content_far_trunk",
        "far_trunk",
        "the summed share of the event's content on the trunk arms of the two "
        "other patches",
        TAGS["series_dependence_not_drawn"],
    ),
    (
        "content_not_visited_recently",
        "rec",
        "the recency of the event's content on the arms of the visited far "
        "wells (the share-weighted log of the trials since each arm's well was "
        "last visited, less the day's center: arms not visited recently)",
        TAGS["series_dependence_not_drawn"],
    ),
    ("reward", mss.REWARD_WEIGHT, "reward on this visit", TAGS["series_dependence"]),
)

_KIND_TEXT = {"swr": "SWR events", "no_swr": "No SWR events"}
_SHARE_INTERVAL = f"the 95 % interval ({FIT_BY_TEXT[BY_DAY]})"
_HELDOUT_INTERVAL = (
    "the plain t interval over the animals on A - 1 degrees of freedom (95 %)"
)
_ONE_BIN = np.array([-np.inf, np.inf])
"""One bin over every lag: the medians of ``peak_time_histogram`` do not
depend on its bins (Figure 7d draws the histogram over its ``PEAK_EDGES``)."""


@dataclass(frozen=True)
class SeriesRun:
    """What the builder reads of an mPFC series run and its cross-validation.

    Attributes
    ----------
    tables : dict of str to pd.DataFrame
        The summary tables read (:data:`TABLE_MODELS`), by name.
    heldout : dict of str to pd.DataFrame
        The held-out stage's ``gain_summary`` and ``animal_gains``, with the
        rows of ``comparison.COMPARISONS_FROM_SCORES`` made from its scores.
    planned : list of str
        The run's planned animals.
    paths : tuple of Path
        Every file read (``run_reader.RunReading.files``).
    source, heldout_source, heldout_scores_source : str
        The run's summaries folder, the held-out summary and the held-out
        stage's stored scores, for the values' sources.
    run_note : str or None
        Why the run's values are pending, or None: stale for the rules of
        the visits, or its fits not verified
        (``series_run_reader.series_run_staleness``).
    """

    tables: dict[str, pd.DataFrame]
    heldout: dict[str, pd.DataFrame]
    planned: list[str]
    paths: tuple[Path, ...]
    source: str
    heldout_source: str
    heldout_scores_source: str
    run_note: str | None = None


def read_series_run(run_dir: Path, heldout_dir: Path) -> SeriesRun:
    """Read the summary tables of the mPFC series run ``run_dir`` and the
    held-out summary of the stage ``heldout_dir``
    (``<cross-validation run>/heldout/<settings>``) through the run reader
    (``run_reader.read_run``: the held-out summary required, the stage's run
    checked to have the same fits).

    Raises
    ------
    FileNotFoundError
        Naming every file the run or the stage lacks.
    ValueError
        If a table is partial or not over every planned animal, or the
        held-out stage's run has other fits than ``run_dir`` (days, models,
        settings, response or input tables).
    """
    reading = mrr.read_run(
        run_dir,
        heldout_dir,
        {name: mrr.Table(name, models) for name, models in TABLE_MODELS.items()},
        heldout="required",
        heldout_from_scores=msc.COMPARISONS_FROM_SCORES,
    )
    tables = reading.tables
    (planned,) = tables[SHARES_OVER_ANIMALS]["animals_planned"].unique()
    summary = reading.heldout_summary_dir
    return SeriesRun(
        run_note=series_run_staleness(run_dir),
        tables=tables,
        heldout=reading.heldout,
        planned=planned.split(","),
        paths=reading.files,
        source=f"{rel(reading.summaries_dir)} (the mPFC series run's summaries)",
        heldout_source=(
            f"{rel(summary / 'gain_summary.parquet')} and "
            f"{rel(summary / 'animal_gains.parquet')} (the held-out gains at the "
            "animal unit)"
        ),
        heldout_scores_source=(
            f"{rel(summary / 'scores.parquet')} (the held-out scores of each "
            "model, unit and fold, from which the gains of a comparison the "
            "stage did not make are made at the animal unit: "
            "comparison.COMPARISONS_FROM_SCORES, io.heldout_summary_from_scores)"
        ),
    )


# --- the shares of units with a response -------------------------------------------


def share_values(run: SeriesRun) -> list[Value]:
    """The share of units with a response (a unit responds where its
    simultaneous band excludes zero somewhere on the lag grid), as Figure 7
    draws it: the animal-balanced mean over the recording days with its
    stored interval (``responding_share__over_animals``), for SWR events, No
    SWR events and their difference (``Q-kinds``, e), the shares of SWR
    responses that are an increase only and a decrease only (b), the SWRs
    without a non-local event (``Q-lfp-only``, e, with the lowest and
    highest animal of ``__spread_over_days``) and the weighted kernels of
    ``joint``, one per weight and kind (:data:`DEPENDENCE_WEIGHTS`; g draws
    the content on the current arm and reward), each also split by the
    direction of the change (:data:`DEPENDENCE_DIRECTIONS`; no figure)."""
    make = value_factory(share_values, run.source, TAGS["series_shares"])
    over = run.tables[SHARES_OVER_ANIMALS]

    def row(model: str, term: str, estimand: str = RESPONDING) -> pd.Series:
        return one_row(
            over, SHARES_OVER_ANIMALS, model=model, term=term, estimand_id=estimand
        )

    def text(model: str, term: str, what: str) -> str:
        return (
            f"the share of mPFC units {what} ({model}, {term}; a unit responds where "
            "its simultaneous band excludes zero at some lag); "
            f"{ESTIMATE_TEXT[BY_DAY]}"
        )

    values = []
    shares = [
        ("responding_share_swr", KERNELS["swr"], "with a response to SWR events"),
        (
            "responding_share_no_swr",
            KERNELS["no_swr"],
            "with a response to No SWR events",
        ),
        (
            "responding_share_kind_difference",
            mss.KIND_DIFFERENCE,
            "whose responses to SWR and No SWR events differ (the difference of "
            "the two kernels)",
        ),
    ]
    for word, term, what in shares:
        r = row(KINDS_MODEL, term)
        described = text(KINDS_MODEL, term, what)
        finite(r, ("estimate", "low", "high"), described)
        values += pend(
            [
                make(f"series_{word}", r["estimate"], "fraction", "pct", described),
                make(f"series_{word}_low", r["low"], "fraction", "pct",
                     f"{described}: lower bound of {_SHARE_INTERVAL}"),
                make(f"series_{word}_high", r["high"], "fraction", "pct",
                     f"{described}: upper bound of {_SHARE_INTERVAL}"),
            ],
            without_value_note(r, described),
        )  # fmt: skip
    for word, estimand, what in (
        ("increase", "share_above_only", "an increase only (above zero, never below)"),
        ("decrease", "share_below_only", "a decrease only (below zero, never above)"),
    ):
        r = row(KINDS_MODEL, KERNELS["swr"], estimand)
        described = text(
            KINDS_MODEL, KERNELS["swr"], f"whose response to SWR events is {what}"
        )
        finite(r, ("estimate",), described)
        values.append(
            make(
                f"series_{word}_share_swr",
                r["estimate"],
                "fraction",
                "pct",
                described,
                tags=TAGS["series_signs"],
                pending=without_value_note(r, described),
            )
        )
    r = row(LFP_ONLY_MODEL, LFP_ONLY_KERNEL)
    described = text(
        LFP_ONLY_MODEL,
        LFP_ONLY_KERNEL,
        "with a response to SWRs without a non-local event",
    )
    finite(r, ("estimate",), described)
    spread = run.tables[SHARES_SPREAD]
    animals = spread[
        (spread["model"] == LFP_ONLY_MODEL)
        & (spread["term"] == LFP_ONLY_KERNEL)
        & (spread["estimand_id"] == RESPONDING)
    ].set_index("animal")["day_mean"]
    if sorted(animals.index) != sorted(run.planned) or not np.isfinite(animals).all():
        raise ValueError(
            f"{described}: the animals' values are of {sorted(animals.index)}, not "
            f"every planned animal ({sorted(run.planned)}) with a value."
        )
    note = without_value_note(r, described)
    tags = TAGS["series_without_nonlocal"]
    values += [
        make("series_responding_share_swr_without_nonlocal", r["estimate"],
             "fraction", "pct", described, tags=tags, pending=note),
        make("series_responding_share_swr_without_nonlocal_animal_min",
             animals.min(), "fraction", "pct",
             f"{described}: the lowest animal's value (the mean of its days' "
             f"shares, {SHARES_SPREAD}; Figure 7e's dots)", tags=tags, pending=note),
        make("series_responding_share_swr_without_nonlocal_animal_max",
             animals.max(), "fraction", "pct",
             f"{described}: the highest animal's value (the mean of its days' "
             f"shares, {SHARES_SPREAD}; Figure 7e's dots)", tags=tags, pending=note),
    ]  # fmt: skip
    for word, weight, what, tags in DEPENDENCE_WEIGHTS:
        for kind_word, term in KERNELS.items():
            weighted = mss.weighted_term(term, weight)
            r = row(JOINT, weighted)
            described = text(
                JOINT,
                weighted,
                f"whose response to {_KIND_TEXT[kind_word]} changes with {what}",
            )
            finite(r, ("estimate",), described)
            values.append(
                make(
                    f"series_depends_share_{word}_{kind_word}",
                    r["estimate"],
                    "fraction",
                    "pct",
                    described,
                    tags=tags,
                    pending=without_value_note(r, described),
                )
            )
            for direction, estimand, how in DEPENDENCE_DIRECTIONS:
                r = row(JOINT, weighted, estimand)
                toward = f"{described}, {how}"
                finite(r, ("estimate",), toward)
                values.append(
                    make(
                        f"series_depends_share_{word}_{kind_word}_{direction}",
                        r["estimate"],
                        "fraction",
                        "pct",
                        toward,
                        tags=TAGS["series_dependence_not_drawn"],
                        pending=without_value_note(r, toward),
                    )
                )
    return values


# --- how alike the kinds are, and when the responses peak --------------------------


def similarity_values(run: SeriesRun) -> list[Value]:
    """Figure 7c and the peak times of 7d, from ``Q-kinds``' stored kernels
    and peaks, computed as the figure computes them: each unit's response
    (``summaries.responding_cells``), per day the share of the
    units responding to both kinds whose two peaks have one sign and the
    rank correlation of the two peaks over the units
    (``kind_similarity_by_day``), summarized over the animals
    (``values_over_animals``, :data:`~summaries.SIMILARITY_DRAWS`
    draws); the units with both peaks (panel c's count), its days and
    animals; and each kind's median peak time of the responding units, an
    animal's the mean of its days' medians, averaged over the animals
    (``peak_time_histogram``)."""
    make = value_factory(similarity_values, run.source, TAGS["series_similarity"])
    peaks = run.tables[PEAK_TIMES]
    calls = mss.responding_cells(run.tables[KERNEL_CURVES])
    over = mss.values_over_animals(
        mss.kind_similarity_by_day(peaks, calls),
        n_draws=mss.SIMILARITY_DRAWS,
        seed=mss.SIMILARITY_SEED,
    )
    interval = (
        "the 95 % interval of values_over_animals (the days as day fits: the "
        "animal-balanced mean with the nested bootstrap's interval over the "
        "animals, then their days)"
    )
    values = []
    rho = one_row(over, "the similarity", estimand_id="peak_rank_correlation")
    cohort = "of Q-kinds' fits with a peak for both SWR and No SWR events"
    values += [
        make("series_units", rho["n_cells"], "count", "count",
             f"mPFC units {cohort}, summed over the recording days (Figure 7c's "
             "count)", tags=TAGS["series_cohort"]),
        make("series_days", rho["n_days"], "count", "count",
             f"recording days with mPFC units {cohort}",
             tags=TAGS["series_cohort"]),
        make("series_animals", rho["n_animals"], "count", "count",
             f"animals with mPFC units {cohort}", tags=TAGS["series_cohort"]),
    ]  # fmt: skip
    for key, estimand, kind, style, what in (
        (
            "series_same_sign_share",
            "same_sign_share",
            "fraction",
            "pct",
            "among the mPFC units responding to both SWR and No SWR events, the "
            "share whose two peaks (the largest absolute log rate change) have "
            "one sign (Q-kinds)",
        ),
        (
            "series_peak_rank_correlation",
            "peak_rank_correlation",
            "quantity",
            "dec2",
            "the rank correlation over the mPFC units of the peak log rate change "
            "for SWR events and for No SWR events (Q-kinds)",
        ),
    ):
        r = one_row(over, "the similarity", estimand_id=estimand)
        described = f"{what}; per recording day, then the animal-balanced mean"
        finite(r, ("estimate", "low", "high"), described)
        values += pend(
            [
                make(key, r["estimate"], kind, style, described),
                make(f"{key}_low", r["low"], kind, style,
                     f"{described}: lower bound of {interval}"),
                make(f"{key}_high", r["high"], kind, style,
                     f"{described}: upper bound of {interval}"),
            ],
            without_value_note(r, described),
        )  # fmt: skip
    _, medians = mss.peak_time_histogram(peaks, calls, _ONE_BIN)
    for kind_word, term in KERNELS.items():
        rows = medians[medians["term"] == term]
        described = (
            f"the median time of the peak of the responses to {_KIND_TEXT[kind_word]} "
            "after the event's start, over the mPFC units that respond to them "
            "(Q-kinds); an animal's the mean of its days' medians, then the mean "
            f"over the {len(rows)} animals with such a unit (Figure 7d's bar)"
        )
        if rows.empty:
            raise ValueError(f"{described}: no animal has a responding unit.")
        values.append(
            make(
                f"series_peak_time_median_{kind_word}_ms",
                milliseconds(rows["mean_over_animals"].iloc[0]),
                "quantity",
                "int",
                described,
                "ms",
                tags=TAGS["series_peak_times"],
            )
        )
    return values


# --- held-out prediction ------------------------------------------------------------

_KINDS = (TAGS["series_heldout_kinds"], TAGS["series_heldout_kinds_regions"])
_DEPENDENCE = (
    TAGS["series_heldout_dependence"],
    TAGS["series_heldout_dependence_regions"],
)
_PLACE = (TAGS["series_heldout_place"], TAGS["series_heldout_place"])
#: Each held-out entry, by its (model, against): its key word, its tags, and
#: the tags of its gains over one region of the held-out rows (no figure).
HELDOUT_WORDS: dict[tuple[str, str], tuple[str, Tags, Tags]] = {
    ("Q-event", "B6"): ("events_vs_none", *_KINDS),
    ("Q-event", "Q-lfp"): ("events_vs_all_swrs", *_KINDS),
    ("Q-control", "Q-lfp"): ("no_swr_beside_all_swrs", *_KINDS),
    ("Q-kinds", "Q-event"): ("two_kinds_vs_one", *_KINDS),
    ("Q-lfp-only", "Q-kinds"): (
        "swr_without_nonlocal",
        TAGS["series_heldout_without_nonlocal"],
        TAGS["series_heldout_without_nonlocal_regions"],
    ),
    ("Q-content", "Q-kinds"): ("content_current_arm", *_DEPENDENCE),
    ("Q-reward", "Q-kinds"): ("reward", *_DEPENDENCE),
    ("Q-place", "Q-kinds"): ("place", *_PLACE),
    ("Q-place-content", "Q-content"): ("place_beyond_relation", *_PLACE),
    ("Q-place-content", "Q-place"): ("relation_beyond_place", *_PLACE),
}
_REACH = f"{milliseconds(KERNEL_HALF_WIDTH_S):g} ms"
#: The two regions of the held-out rows (``comparison.REGIONS``, the suffix
#: of a region's key and columns): where its rows are.
REGION_TEXT: dict[str, str] = {
    "_event_window": (
        f"in the event window (a row whose center is within {_REACH} of the "
        "start of an event of any event set, comparison.event_window)"
    ),
    "_outside_event_window": (
        f"outside the event window (a row whose center is not within {_REACH} "
        "of the start of an event of any event set, comparison.event_window)"
    ),
}


def heldout_values(run: SeriesRun) -> list[Value]:
    """The held-out gain of each entry of Figure 7f and 7h
    (``comparison.HELDOUT_KIND_ENTRIES``,
    ``HELDOUT_DEPENDENCE_ENTRIES``) and of the place models
    (``HELDOUT_PLACE_ENTRIES``, no figure) on the full base, in nats per
    held-out spike: the mean over the animals of each animal's gain (its
    units' summed gain over their summed held-out spikes, every day), its
    interval, the animals with a positive gain and the animals. An entry
    whose comparison the stage did not make
    (``comparison.COMPARISONS_FROM_SCORES``) is read from the rows the run
    reader made from the stage's stored scores, and names the scores as its
    source. Each entry has the same values over each region of the held-out rows
    (:data:`REGION_TEXT`; no figure), an animal's gain there its units'
    summed gain on the region's rows over their held-out spikes on them. Each
    entry's animals must be every planned animal, each with a finite gain,
    over every row and in each region."""
    stored = value_factory(
        heldout_values, run.heldout_source, TAGS["series_heldout_kinds"]
    )
    from_scores = value_factory(
        heldout_values, run.heldout_scores_source, TAGS["series_heldout_place"]
    )
    made_from_scores = {(c.model, c.against) for c in msc.COMPARISONS_FROM_SCORES}

    def every_planned_animal(gains: pd.Series, what: str) -> None:
        if sorted(gains.index) != sorted(run.planned) or not np.isfinite(gains).all():
            raise ValueError(
                f"The held-out gains of {what} are of the animals "
                f"{sorted(gains.index)}, not every planned animal "
                f"({sorted(run.planned)}) with a gain."
            )

    values = []
    for label, model, against in (
        *msc.HELDOUT_KIND_ENTRIES,
        *msc.HELDOUT_DEPENDENCE_ENTRIES,
        *msc.HELDOUT_PLACE_ENTRIES,
    ):
        word, tags, region_tags = HELDOUT_WORDS[(model, against)]
        make = from_scores if (model, against) in made_from_scores else stored
        rows, gains = msio.heldout_comparison(run.heldout, model, against)
        row = rows.iloc[0]
        every_planned_animal(gains, f"{model} against {against}")
        described = (
            f"held-out gain of {label!r} ({model} against {against}, on the full "
            f"base {msio.HELDOUT_BASE}: the first model's held-out log likelihood less the "
            "second's, per held-out spike); the mean over the animals of each "
            "animal's gain (its units' summed gain over their summed held-out "
            f"spikes, every day), {row['n_folds']} folds of blocks of "
            f"{row['block_visits']} visits in a row, penalties {row['penalties']}"
        )
        values += summary_values(
            make,
            f"series_heldout_{word}",
            row,
            described,
            _HELDOUT_INTERVAL,
            "nats per held-out spike",
            tags,
            positive=True,
        )
        for region in msc.REGIONS:
            where = REGION_TEXT[region]
            row, gains = msio.heldout_region(run.heldout, model, against, region)
            every_planned_animal(gains, f"{model} against {against} {where}")
            values += summary_values(
                make,
                f"series_heldout_{word}{region}",
                row,
                f"{described}; here over the held-out rows {where} only, the "
                "gain and the held-out spikes of those rows",
                _HELDOUT_INTERVAL,
                "nats per held-out spike",
                region_tags,
                positive=True,
            )
    return values


def series_values(run: SeriesRun) -> list[Value]:
    """Every series value of ``run``, pending for the staleness of the tables
    read and of the run (its visit rules and the verify record of its fits,
    ``SeriesRun.run_note``)."""
    values = [*share_values(run), *similarity_values(run), *heldout_values(run)]
    stale = fit_staleness(*(p for p in run.paths if p.suffix == ".parquet"))
    return pend(values, stale, run.run_note)
