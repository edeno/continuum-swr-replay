"""The mpfc summary's series values: what mPFC units do around SWR and No SWR
events, read from the stored tables of a run of the mPFC model series
(``docs/mpfc_series.md``; ``paths.MPFC_SERIES_RUN``) and of its
cross-validation (``paths.MPFC_SERIES_HELDOUT``), as Figure 6 draws them
(``scripts/figures/generate_figure06.py``).

Every number is read from a table the runs already hold, with the run-reading
discipline of the behavior summary's series values
(:mod:`~continuum_swr_replay.reported.behavior.rate`: every table whole and
over every planned animal, the held-out stage's run made with the same fits).
The statistics are functions of ``analysis.replay_models.mpfc``, called as
the figure calls them: ``mpfc_series_statistics`` (``responding_cells``,
``kind_similarity_by_day``, ``values_over_animals``,
``peak_time_histogram``) and the held-out entries of
``mpfc_series_comparison`` (``HELDOUT_KIND_ENTRIES``,
``HELDOUT_DEPENDENCE_ENTRIES``). This module selects rows and names the
values.

- :func:`share_values`: the share of units with a response to each kind, to
  the difference of the two, to SWRs without a non-local event, and whose
  response depends on the content on the current arm or on reward (Figure 6
  b, e and g; ``responding_share__over_animals`` and
  ``__spread_over_days``);
- :func:`similarity_values`: the units of panel c, the share of the units
  responding to both kinds whose two peaks have one sign, the peaks' rank
  correlation (panel c) and the responding units' median peak time (panel
  d);
- :func:`heldout_values`: the held-out gain of each entry of panels f and h,
  in nats per held-out spike, at the animal unit.

Every value is pending (:data:`DRAFT_NOTE`): the runs are drafts. A value
read from a table made on other tables than the current ones is pending as
well (:func:`~continuum_swr_replay.reported.behavior.inputs.fit_staleness`),
and so is one whose summary row has a unit without a value.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from continuum_swr_replay.analysis.replay_models.mpfc import (
    mpfc_series_comparison as msc,
)
from continuum_swr_replay.analysis.replay_models.mpfc import (
    mpfc_series_statistics as mss,
)
from continuum_swr_replay.reported.behavior.inputs import fit_staleness
from continuum_swr_replay.reported.behavior.rate import (
    BY_DAY,
    ESTIMATE_TEXT,
    FIT_BY_TEXT,
    _finite,
    _one_row,
    _plan_fits,
    _require_whole,
    _summary_values,
    _without_value_note,
)
from continuum_swr_replay.reported.formatting import milliseconds
from continuum_swr_replay.reported.mpfc.common import TAGS
from continuum_swr_replay.reported.values import Tags, Value, pend, rel, value_factory

DRAFT_NOTE = (
    "a draft: the mPFC series run (paths.MPFC_SERIES_RUN) and its "
    "cross-validation (paths.MPFC_SERIES_HELDOUT) are draft runs that predate "
    "the planned rebuild of the tables"
)
"""The pending note every series value carries until the rebuilt tables are
fitted."""

KINDS_MODEL, LFP_ONLY_MODEL, JOINT = "Q-kinds", "Q-lfp-only", "joint"
"""The model of the kinds (Figure 6 a to e), the model with the SWRs without
a non-local event (e) and the model of what the response depends on (g)."""
KERNELS = {"swr": "k(E_swr)", "no_swr": "k(E_noswr)"}
DIFFERENCE = "k(E_swr) - k(E_noswr)"
LFP_ONLY_KERNEL = "k(E_lfp_only)"
RESPONDING = "share_responding"
BASE = "B6"
"""The full base, on which the held-out entries are read."""

KERNEL_CURVES, PEAK_TIMES = "kernel_curves", "peak_times"
SHARES_OVER_ANIMALS = "responding_share__over_animals"
SHARES_SPREAD = "responding_share__spread_over_days"
#: The summary tables read, with the models read of each (None: every model).
TABLE_MODELS: dict[str, list[str] | None] = {
    KERNEL_CURVES: [KINDS_MODEL],
    PEAK_TIMES: [KINDS_MODEL],
    SHARES_OVER_ANIMALS: None,
    SHARES_SPREAD: None,
}
HELDOUT_TABLES = ("gain_summary", "animal_gains")
#: What the response of ``joint`` may depend on (Figure 6g): key word, the
#: weight of the weighted kernels ``k(E_swr:<weight>)``, ``k(E_noswr:<weight>)``,
#: and what it is.
DEPENDENCE_WEIGHTS = (
    (
        "content",
        "cur",
        "the share of the event's content on the arm of the current well",
    ),
    ("reward", "rew", "reward on this visit"),
)

_KIND_TEXT = {"swr": "SWR events", "no_swr": "No SWR events"}
_SHARE_INTERVAL = f"the 95 % interval ({FIT_BY_TEXT[BY_DAY]})"
_HELDOUT_INTERVAL = (
    "the plain t interval over the animals on A - 1 degrees of freedom (95 %)"
)
_ONE_BIN = np.array([-np.inf, np.inf])
"""One bin over every lag: the medians of ``peak_time_histogram`` do not
depend on its bins (Figure 6d draws the histogram over its ``PEAK_EDGES``)."""


@dataclass(frozen=True)
class SeriesRun:
    """What the builder reads of an mPFC series run and its cross-validation.

    Attributes
    ----------
    plan : dict
        The run's ``run.json``.
    tables : dict of str to pd.DataFrame
        The summary tables read (:data:`TABLE_MODELS`), by name.
    heldout : dict of str to pd.DataFrame
        The held-out stage's ``gain_summary`` and ``animal_gains``.
    planned : list of str
        The run's planned animals.
    paths : tuple of Path
        Every file read.
    source, heldout_source : str
        The run's summaries folder and the held-out summary, for the values'
        sources.
    """

    plan: dict[str, Any]
    tables: dict[str, pd.DataFrame]
    heldout: dict[str, pd.DataFrame]
    planned: list[str]
    paths: tuple[Path, ...]
    source: str
    heldout_source: str


def read_series_run(run_dir: Path, heldout_dir: Path) -> SeriesRun:
    """Read the summary tables of the mPFC series run ``run_dir`` and the
    held-out summary of the stage ``heldout_dir``
    (``<cross-validation run>/heldout/<settings>``).

    Raises
    ------
    FileNotFoundError
        Naming every file the run or the stage lacks.
    ValueError
        If a table is partial or not over every planned animal, or the
        held-out stage's run has other fits than ``run_dir`` (days, models,
        settings, response or input tables).
    """
    run_dir, heldout_dir = Path(run_dir), Path(heldout_dir)
    folder, summary = run_dir / "summaries", heldout_dir / "summary"
    heldout_run = heldout_dir.parents[1]
    files = {name: folder / f"{name}.parquet" for name in TABLE_MODELS}
    heldout_files = {name: summary / f"{name}.parquet" for name in HELDOUT_TABLES}
    needed = [
        run_dir / "run.json",
        heldout_run / "run.json",
        *files.values(),
        *heldout_files.values(),
    ]
    missing = [str(p) for p in needed if not p.is_file()]
    if missing:
        raise FileNotFoundError(
            "The mPFC series values cannot be read: the run "
            f"{run_dir.name!r} or its held-out stage lacks {', '.join(missing)}."
        )
    plan = json.loads((run_dir / "run.json").read_text())
    other = json.loads((heldout_run / "run.json").read_text())
    fits, other_fits = (
        _plan_fits(plan, run_dir.name),
        _plan_fits(other, heldout_run.name),
    )
    differ = [key for key in fits if fits[key] != other_fits[key]]
    if differ:
        raise ValueError(
            f"The held-out stage's run {heldout_run.name!r} and the mPFC series run "
            f"{run_dir.name!r} differ in {', '.join(differ)}: they are not the same "
            "fits."
        )
    tables = {
        name: pd.read_parquet(
            path,
            filters=[("model", "in", TABLE_MODELS[name])]
            if TABLE_MODELS[name]
            else None,
        )
        for name, path in files.items()
    }
    heldout = {name: pd.read_parquet(path) for name, path in heldout_files.items()}
    for name, table in [*tables.items(), *heldout.items()]:
        _require_whole(table, name)
    (planned,) = tables[SHARES_OVER_ANIMALS]["animals_planned"].unique()
    return SeriesRun(
        plan=plan,
        tables=tables,
        heldout=heldout,
        planned=planned.split(","),
        paths=tuple(needed),
        source=f"{rel(folder)} (the mPFC series run's summaries)",
        heldout_source=(
            f"{rel(summary / 'gain_summary.parquet')} and "
            f"{rel(summary / 'animal_gains.parquet')} (the held-out gains at the "
            "animal unit)"
        ),
    )


# --- the shares of units with a response -------------------------------------------


def share_values(run: SeriesRun) -> list[Value]:
    """The share of units with a response (a unit responds where its
    simultaneous band excludes zero somewhere on the lag grid), as Figure 6
    draws it: the animal-balanced mean over the recording days with its
    stored interval (``responding_share__over_animals``), for SWR events, No
    SWR events and their difference (``Q-kinds``, e), the shares of SWR
    responses that are an increase only and a decrease only (b), the SWRs
    without a non-local event (``Q-lfp-only``, e, with the lowest and
    highest animal of ``__spread_over_days``) and the weighted kernels of
    ``joint`` (g)."""
    make = value_factory(share_values, run.source, TAGS["series_shares"])
    over = run.tables[SHARES_OVER_ANIMALS]

    def row(model: str, term: str, estimand: str = RESPONDING) -> pd.Series:
        return _one_row(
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
            DIFFERENCE,
            "whose responses to SWR and No SWR events differ (the difference of "
            "the two kernels)",
        ),
    ]
    for word, term, what in shares:
        r = row(KINDS_MODEL, term)
        described = text(KINDS_MODEL, term, what)
        _finite(r, ("estimate", "low", "high"), described)
        values += pend(
            [
                make(f"series_{word}", r["estimate"], "fraction", "pct", described),
                make(f"series_{word}_low", r["low"], "fraction", "pct",
                     f"{described}: lower bound of {_SHARE_INTERVAL}"),
                make(f"series_{word}_high", r["high"], "fraction", "pct",
                     f"{described}: upper bound of {_SHARE_INTERVAL}"),
            ],
            _without_value_note(r, described),
        )  # fmt: skip
    for word, estimand, what in (
        ("increase", "share_above_only", "an increase only (above zero, never below)"),
        ("decrease", "share_below_only", "a decrease only (below zero, never above)"),
    ):
        r = row(KINDS_MODEL, KERNELS["swr"], estimand)
        described = text(
            KINDS_MODEL, KERNELS["swr"], f"whose response to SWR events is {what}"
        )
        _finite(r, ("estimate",), described)
        values.append(
            make(
                f"series_{word}_share_swr",
                r["estimate"],
                "fraction",
                "pct",
                described,
                tags=TAGS["series_signs"],
                pending=_without_value_note(r, described),
            )
        )
    r = row(LFP_ONLY_MODEL, LFP_ONLY_KERNEL)
    described = text(
        LFP_ONLY_MODEL,
        LFP_ONLY_KERNEL,
        "with a response to SWRs without a non-local event",
    )
    _finite(r, ("estimate",), described)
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
    note = _without_value_note(r, described)
    tags = TAGS["series_without_nonlocal"]
    values += [
        make("series_responding_share_swr_without_nonlocal", r["estimate"],
             "fraction", "pct", described, tags=tags, pending=note),
        make("series_responding_share_swr_without_nonlocal_animal_min",
             animals.min(), "fraction", "pct",
             f"{described}: the lowest animal's value (the mean of its days' "
             f"shares, {SHARES_SPREAD}; Figure 6e's dots)", tags=tags, pending=note),
        make("series_responding_share_swr_without_nonlocal_animal_max",
             animals.max(), "fraction", "pct",
             f"{described}: the highest animal's value (the mean of its days' "
             f"shares, {SHARES_SPREAD}; Figure 6e's dots)", tags=tags, pending=note),
    ]  # fmt: skip
    for word, weight, what in DEPENDENCE_WEIGHTS:
        for kind_word, term in KERNELS.items():
            weighted = f"{term[:-1]}:{weight})"
            r = row(JOINT, weighted)
            described = text(
                JOINT,
                weighted,
                f"whose response to {_KIND_TEXT[kind_word]} changes with {what}",
            )
            _finite(r, ("estimate",), described)
            values.append(
                make(
                    f"series_depends_share_{word}_{kind_word}",
                    r["estimate"],
                    "fraction",
                    "pct",
                    described,
                    tags=TAGS["series_dependence"],
                    pending=_without_value_note(r, described),
                )
            )
    return values


# --- how alike the kinds are, and when the responses peak --------------------------


def similarity_values(run: SeriesRun) -> list[Value]:
    """Figure 6c and the peak times of 6d, from ``Q-kinds``' stored kernels
    and peaks, computed as the figure computes them: each unit's response
    (``mpfc_series_statistics.responding_cells``), per day the share of the
    units responding to both kinds whose two peaks have one sign and the
    rank correlation of the two peaks over the units
    (``kind_similarity_by_day``), summarized over the animals
    (``values_over_animals``, :data:`~mpfc_series_statistics.SIMILARITY_DRAWS`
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
    rho = _one_row(over, "the similarity", estimand_id="peak_rank_correlation")
    cohort = "of Q-kinds' fits with a peak for both SWR and No SWR events"
    values += [
        make("series_units", rho["n_cells"], "count", "count",
             f"mPFC units {cohort}, summed over the recording days (Figure 6c's "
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
        r = _one_row(over, "the similarity", estimand_id=estimand)
        described = f"{what}; per recording day, then the animal-balanced mean"
        _finite(r, ("estimate", "low", "high"), described)
        values += pend(
            [
                make(key, r["estimate"], kind, style, described),
                make(f"{key}_low", r["low"], kind, style,
                     f"{described}: lower bound of {interval}"),
                make(f"{key}_high", r["high"], kind, style,
                     f"{described}: upper bound of {interval}"),
            ],
            _without_value_note(r, described),
        )  # fmt: skip
    _, medians = mss.peak_time_histogram(
        peaks, calls, _ONE_BIN, terms=tuple(KERNELS.values())
    )
    for kind_word, term in KERNELS.items():
        rows = medians[medians["term"] == term]
        described = (
            f"the median time of the peak of the responses to {_KIND_TEXT[kind_word]} "
            "after the event's start, over the mPFC units that respond to them "
            "(Q-kinds); an animal's the mean of its days' medians, then the mean "
            f"over the {len(rows)} animals with such a unit (Figure 6d's bar)"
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

#: The key word and tags of each held-out entry, by its (model, against).
HELDOUT_WORDS: dict[tuple[str, str], tuple[str, Tags]] = {
    ("Q-event", "B6"): ("events_vs_none", TAGS["series_heldout_kinds"]),
    ("Q-event", "Q-lfp"): ("events_vs_all_swrs", TAGS["series_heldout_kinds"]),
    ("Q-control", "Q-lfp"): ("no_swr_beside_all_swrs", TAGS["series_heldout_kinds"]),
    ("Q-kinds", "Q-event"): ("two_kinds_vs_one", TAGS["series_heldout_kinds"]),
    ("Q-lfp-only", "Q-kinds"): (
        "swr_without_nonlocal",
        TAGS["series_heldout_without_nonlocal"],
    ),
    ("Q-content", "Q-kinds"): (
        "content_current_arm",
        TAGS["series_heldout_dependence"],
    ),
    ("Q-reward", "Q-kinds"): ("reward", TAGS["series_heldout_dependence"]),
}


def heldout_values(run: SeriesRun) -> list[Value]:
    """The held-out gain of each entry of Figure 6f and 6h
    (``mpfc_series_comparison.HELDOUT_KIND_ENTRIES``,
    ``HELDOUT_DEPENDENCE_ENTRIES``) on the full base, in nats per held-out
    spike: the mean over the animals of each animal's gain (its units' summed
    gain over their summed held-out spikes, every day), its interval, the
    animals with a positive gain and the animals. Each entry's animals must
    be every planned animal, each with a finite gain."""
    make = value_factory(
        heldout_values, run.heldout_source, TAGS["series_heldout_kinds"]
    )
    summary, animals = run.heldout["gain_summary"], run.heldout["animal_gains"]
    values = []
    for label, model, against in (
        *msc.HELDOUT_KIND_ENTRIES,
        *msc.HELDOUT_DEPENDENCE_ENTRIES,
    ):
        word, tags = HELDOUT_WORDS[(model, against)]
        row = _one_row(summary, "gain_summary", model=model, against=against, base=BASE)
        if row["value"] != "gain_per_spike":
            raise ValueError(
                f"The held-out gain of {model} against {against} is {row['value']}, "
                "not the gain per held-out spike."
            )
        mine = animals[
            (animals["model"] == model)
            & (animals["against"] == against)
            & (animals["base"] == BASE)
        ]
        gains = mine.set_index("animal")["gain_per_spike"].astype(float)
        if sorted(gains.index) != sorted(run.planned) or not np.isfinite(gains).all():
            raise ValueError(
                f"The held-out gains of {model} against {against} are of the "
                f"animals {sorted(gains.index)}, not every planned animal "
                f"({sorted(run.planned)}) with a gain."
            )
        values += _summary_values(
            make,
            f"series_heldout_{word}",
            row,
            f"held-out gain of {label!r} ({model} against {against}, on the full "
            f"base {BASE}: the first model's held-out log likelihood less the "
            "second's, per held-out spike); the mean over the animals of each "
            "animal's gain (its units' summed gain over their summed held-out "
            f"spikes, every day), {row['n_folds']} folds of blocks of "
            f"{row['block_visits']} visits in a row, penalties {row['penalties']}",
            _HELDOUT_INTERVAL,
            "nats per held-out spike",
            tags,
            positive=True,
        )
    return values


def series_values(run: SeriesRun) -> list[Value]:
    """Every series value of ``run``, each pending (:data:`DRAFT_NOTE`, and the
    staleness of the tables read)."""
    values = [*share_values(run), *similarity_values(run), *heldout_values(run)]
    stale = fit_staleness(*(p for p in run.paths if p.suffix == ".parquet"))
    return pend(values, DRAFT_NOTE, stale)
