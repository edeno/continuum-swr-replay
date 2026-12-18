"""The held-out comparison of the mPFC series' models: per cell, on blocks of visits.

Each compared model (``models.MODELS`` and its variants on the session
base) is fitted
again on the training folds of a recording day, for all the day's cells at
once (``fit.fit_day`` on the training rows), and each cell's fit
scores the cell's held-out rows. From the scores come the gains of
:data:`COMPARISONS`, on the full base (``B6``) and on the session base
(``B0``).

**The folds** (:func:`day_folds`): in each epoch of the day the visits, in
their order in time, are cut into blocks of ``HeldoutSettings.block_visits``
consecutive visits and the blocks are dealt to the folds in turn (the shared
``series_comparison.visit_folds``; an epoch's rotation starts at its place
among the day's epochs plus the day's ``offset``). Every row of a visit is in
one fold, and an epoch of ``n_folds`` visits or more has rows in every fold.

**What a training row reads of a held-out visit** (the rules at the fold
boundary, :func:`fold_boundary_counts` counts them):

- The own history of a row reads the cell's OBSERVED spikes in the 150 ms
  before it on the day's history support (its rows and lead-in bins,
  ``design.OwnHistory``), whatever fold those bins belong to: a fold's
  training rows and its held-out rows take their own-history columns from
  the day's counts (``rows.keep_rows`` makes the other fold's rows
  lead-in bins of the training day), so a row's columns are the same on the
  whole day, on the training rows and on the held-out rows. Only the outcome
  on the held-out rows is held out: a training row's history can read a spike
  in a held-out visit's time (a held-out row or a lead-in bin within 150 ms
  before it), as a kernel reads an event of a held-out visit (the project
  lead's decision M22, 2026-12-03).
- A kernel's columns read the events of the row's epoch within 250 ms of the
  row, whatever their visit (``design.kernel_columns``): a training row
  near the edge of a visit can read an event that starts in a held-out visit,
  and a held-out row one of a training visit. These events are observed
  covariates and are used as they are (the rate series' rule for the outcomes
  of earlier visits); only the outcome (the cell's spikes) is held out. The
  pairs are counted (:func:`fold_boundary_counts`).

**The training fits** (:func:`heldout_scores`): the training rows of a fold
are made ready as a day of their own (``design.prepare_day``: the
support rule of the epochs' baselines on the training rows), and each model
is fitted there (``fit_day``). The design's constants come from the training
rows and are applied unchanged to the held-out rows
(``design.design_at``): each curve's centering and constraints and a
slope's scale (the base's ``Design``), and a weighted kernel's centering
constant, the mean of the weight over the set's events that reach a kept
training row. The curves' log penalties are chosen again by REML on the
fold's training rows (``penalties="reml"``, the default of
``series_comparison.HeldoutSettings``, the project lead's decision M19 for
this series and C13 for every series), with the fit's settings
(``fit_settings``: the choice, each cell its own log penalties or the day's
pooled ones, the search and its finish): the fold's fit takes nothing from
the full-day fit, which has seen the held-out rows. Each cell's search starts
where a fit with no parent starts, at its own mgcv starting values (the
pooled choice: mgcv's starting values pooled over the cells), the same in
every fold. The earlier start at the full fit's log penalties carried the
full fit's choice into the fold: the interleaved iteration does not move a
block in its penalty's null space, so a kernel the full fit shrank flat
stayed flat in every fold (the assessment review of 2026-12-02, F1). Or the
log penalties are held at the values the full-day fit chose (``"held"``:
each cell at its own; one fit at fixed
penalties per fold and model, with the full fit's choice and search). Under
``"held"`` the full fit has seen the held-out rows, so the stiffness is not
held out, and with each cell's own smoothness the leak gives a positive gain
where nothing is planted (docs/mpfc_series.md). The full-day fits are read
only under ``"held"``. An option, off by default
(``heldout_scores(fold_starts="parent")``, :data:`FOLD_STARTS`): the fold's
models are fitted parents first and each child's search starts from its
parent's fit on the same fold's training rows (never a full-day fit or
another fold's); a shared curve flat in the parent's fold fit then stays
flat in the child's.

**The held-out rows' time since arrival** (:func:`clamp_arrival`): before any
model reads them, a held-out row's time since arrival is clamped at the
largest of the day's training rows in the fold, the shared rule
(``series_comparison.clamp_arrival_to_training``, the unit of the fit a day):
past the last training row the arrival curve is held by its penalty alone, so
a held-out row there would score an extrapolation. The score rows count the
rows clamped and the largest clamp per epoch.

**The score**: per cell, epoch and fold, the Poisson log likelihood of the
cell's held-out rows with the offset (``log`` of the row's length; the full
probability, with ``-log y!``), summed, at the training fit's linear
predictor. The predictor includes the cell's own-history columns computed
from its OBSERVED spikes: each held-out row is predicted given the cell's real
spikes in the 150 ms before it (rows or lead-in bins), a one-step-ahead
prediction, not a prediction of a whole held-out visit drawn from the model.
Each score is also split in two regions, the held-out rows in the event
window (:func:`event_window`: within 250 ms of an event of any set) and the
others, which add up to it. A cell is not
scored, with the reason, where its training fit is not kept (``"training fit
failed"``, the fitter's status, or ``fit.SEARCH_NOT_CONVERGED`` with
the search's reason: a cell is never scored at the log penalties where a
search that did not converge stopped), where it had no spike in an epoch's training
rows (no baseline of that epoch in its fit), or where the epoch is not in the
training fit (its baseline failed the support rule on the training rows); a
whole day's training fit that the fitter refuses
(``series_comparison.FOLD_FIT_REFUSALS``) leaves every cell of that model and
fold unscored with the message, and the other models and folds go on.

**The gain** (:func:`heldout_gains`): the larger (or, for a rival, the first)
model's held-out log likelihood less the other's, per cell, summed over the
cell's session-folds (one epoch, one fold) that have a gain. A session-fold
has a gain under the shared rule (``series_comparison``): both models scored
there, the larger model's training fit has each own term (for a rival, each
model has each of its own terms), and each term of both models is in both
fits or in neither; else no gain, not a gain of 0, with the reason. A
comparison with ``replaced`` terms (``series_comparison.Comparison.replaced``:
terms of the smaller model that the larger holds in another form, as a
special case) is read as nested, the replaced terms the smaller model's own:
each must be in its training fit. Q-place-content against Q-content is
such a pair: ``far_trunk``'s kernels of Q-content are represented in
Q-place-content by the place-difference term (``d_a = h (1[a trunk] -
1/3)``), a shift of the kind's kernel and the ``near_trunk`` kernel (the near
and far trunks' shares sum to the share on the three trunk arms). Q-place against Q-kinds is plainly
nested (Q-place adds the place-difference terms). The gain
is given in nats, in nats per held-out spike (``gain_per_spike``, the
default) and in nats per held-out second (``gain_per_second``). Per spike is
the default because it is the rate and content series' scale (nats per
held-out event, the event being one count of the outcome); per second is the
information a cell's model gains per unit of time, which grows with the
cell's rate.

**The reduction** (:func:`animal_gains`, :func:`gain_summary`), at the animal
unit of the rate and content series' held-out summaries: an animal's value is
its pooled gain over its cells with a gain on all its days (each cell once):
in nats, the sum of their gains; per held-out spike (or second), that sum over
the sum of their held-out spikes (or seconds), as the rate and content
series' animal unit sums its session-folds' gains over its held-out events.
Beside it stand the share of its cells with a positive gain (a per-cell
statistic) and the cells without a value, counted by reason; then over the
animals by the shared summary (``series_comparison.gain_summary`` at the
animal: the mean over the animals with the plain t interval over them, the
number of animals with a positive gain). The same pooled value per day
(:func:`day_gains`) is kept for the spread over the days of an animal.

**Choices that set what a gain means** (each the simplest reading consistent
with the rate series; the alternative named):

- Events of other visits within 250 ms are kept in a row's kernel columns
  (alternative: drop the (row, event) pairs that cross a fold boundary).
- A weighted kernel's centering constant in a fold is the mean over the
  set's events that reach a kept training row, the events its training
  columns are built from (alternative: the full day's mean, which has seen
  the held-out events' weights).
- The own history of a held-out row reads the cell's observed spikes (a
  one-step-ahead score; alternative: spikes drawn forward from the model).
- Only with the pooled choice under ``"reml"``: the day's choice of a model
  can rest on other cells than its partner's (a cell set aside from the
  choice in one model only); the gain is kept, and each score carries the
  number of cells in its model's choice (``n_cells_in_choice``). The rate
  series refuses a gain whose penalties were chosen on other rows
  (``PENALTY_ROWS_DIFFER``), which here would drop every cell of the day-fold
  for one cell set aside; the reason is in the vocabulary of the tables and
  never given. Under the per-cell choice (the default) each cell's penalties
  rest on that cell alone.
- The day's value is the ratio of its cells' summed gain to their summed
  held-out spikes, which weighs each cell by its spikes (alternative: the
  plain mean over its cells of each cell's gain per spike, which one cell
  with few spikes and a large held-out loss can set; it was the value until
  2026-12-04).
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable, Mapping, Sequence
from types import SimpleNamespace

import numpy as np
import pandas as pd
from scipy.special import gammaln

from continuum_swr_replay.analysis.regression import newton
from continuum_swr_replay.analysis.regression.record import PenaltySet
from continuum_swr_replay.analysis.regression.units import without_value_column
from continuum_swr_replay.tables.session_keys import SESSION_COLUMNS

from .. import series_comparison as sc
from .. import series_form as sf
from ..series_comparison import (
    FOLD_FIT_REFUSALS,
    GAIN_NOT_FINITE,
    NO_HELD_OUT_EVENT,
    NOT_SCORED,
    PENALTY_ROWS_DIFFER,
    SHARED_TERM_DIFFERS,
    TERM_NOT_FITTED,
    TRAINING_FIT_FAILED,
    Comparison,
    HeldoutSettings,
    visit_folds,
)
from ..series_readings import settings_id
from . import design as mpfc_design
from . import fit as mpfc_fit
from . import models as mpfc_models
from . import rows as mr

__all__ = [
    "BASES",
    "COMPARISONS",
    "COMPARISONS_FROM_SCORES",
    "FOLD_STARTS",
    "GAIN_COLUMNS",
    "HELDOUT_DEPENDENCE_ENTRIES",
    "HELDOUT_KIND_ENTRIES",
    "HELDOUT_PLACE_ENTRIES",
    "NO_GAIN_KINDS",
    "NO_GAIN_REASONS",
    "ROLES",
    "VALUES",
    "animal_gains",
    "comparison_table",
    "compared_models",
    "day_folds",
    "REGIONS",
    "day_gains",
    "event_window",
    "fold_boundary_counts",
    "gain_summary",
    "heldout_gains",
    "heldout_scores",
    "models_of",
    "progress_line",
    "refused_cells",
]

# --- The models compared -------------------------------------------------------------

#: The two bases every event model is compared on: the full base and the
#: session base.
BASES: tuple[str, ...] = (mpfc_models.BASE, "B0")


def _named(name: str, base: str) -> str:
    """A model of the full base's table by name, on ``base``."""
    return name if base == mpfc_models.BASE or name == base else f"{name} on {base}"


_SOURCES = {
    "Q-control": "source: events the LFP misses",
    "Q-lfp-only": "source: events only the LFP has",
}


def _comparisons() -> tuple[tuple[Comparison, str, str], ...]:
    out: list[tuple[Comparison, str, str]] = []
    steps = [m for m in mpfc_models.MODELS.values() if m.layer == "base" and m.parent]
    for m in steps:
        out.append(
            (
                Comparison(
                    f"{m.name} against {m.parent}",
                    "step",
                    m.name,
                    m.question,
                    m.name,
                    m.parent,
                ),
                "base step",
                mpfc_models.BASE,
            )
        )
    for base in BASES:

        def add(
            first,
            second,
            reading,
            role,
            question=None,
            question_model=None,
            base=base,
            replaced=(),
        ):
            a, b = _named(first, base), _named(second, base)
            q = question_model or first
            out.append(
                (
                    Comparison(
                        f"{a} against {b}",
                        reading,
                        _named(q, base),
                        question or mpfc_models.MODELS[q].question,
                        a,
                        b,
                        tuple(replaced),
                    ),
                    role,
                    base,
                )
            )

        add("Q-event", base, "alone", "alone")
        add(
            "Q-event",
            "Q-lfp",
            "rival",
            "headline rival",
            "Which predicts the cell better: a kernel on the non-local events or "
            "a kernel on the LFP's SWRs?",
        )
        add("Q-control", "Q-lfp", "alone", _SOURCES["Q-control"])
        add("Q-lfp-only", "Q-kinds", "alone", _SOURCES["Q-lfp-only"])
        add(
            "Q-kinds",
            "Q-lfp-start",
            "rival",
            "source: timing on the shared events",
            "Which predicts the cell better: the SWR events at their own start or "
            "at their ripple's start?",
        )
        add(
            "Q-kinds",
            "Q-event",
            "rival",
            "two kinds against one kernel",
            "Do two kernels, one per kind, predict the cell better than one "
            "kernel on every non-local event?",
        )
        add(
            "Q-kinds",
            "Q-lfp",
            "rival",
            "second rival",
            "Which predicts the cell better: the two kinds' kernels or a kernel on "
            "the LFP's SWRs?",
        )
        for q in ("Q-content", "Q-reward"):
            add(q, "Q-kinds", "alone", "depends on, alone")
        add(mpfc_models.PLACE, "Q-kinds", "alone", "depends on the arm, alone")
        add(
            mpfc_models.PLACE_CONTENT,
            "Q-content",
            "alone",
            "depends on the arm beyond its relation to the animal",
            replaced=tuple(
                mpfc_models.kernel_key(s, mpfc_models.PLACE_CONTENT_OMITS)
                for s in ("E_swr", "E_noswr")
            ),
        )
    return tuple(out)


_TABLE = _comparisons()

#: Every gain the series reports: the steps of the base, then on each base
#: (:data:`BASES`) Q-event alone, the headline rival (Q-event against
#: Q-lfp), its three sources (Q-control against Q-lfp, Q-lfp-only against
#: Q-kinds, Q-kinds against Q-lfp-start), Q-kinds against Q-event, Q-kinds
#: against Q-lfp, and each "depends on" model (Q-content, Q-reward)
#: against Q-kinds, and the place models: Q-place against Q-kinds (nested)
#: and Q-place-content against Q-content, read as nested with Q-content's
#: ``far_trunk`` kernels replaced (``Comparison.replaced``). The joint model is in no comparison: the "joint without
#: one term" models are gone (the project lead, 2026-12-03 16:40 PST,
#: "9. Remove").
#: A comparison of two models that
#: are not nested in their terms is a ``rival`` (the first model's held-out
#: log likelihood less the second's).
COMPARISONS: tuple[Comparison, ...] = tuple(c for c, _, _ in _TABLE)

_FROM_SCORES: tuple[tuple[Comparison, str, str], ...] = (
    (
        Comparison(
            f"{mpfc_models.PLACE_CONTENT} against {mpfc_models.PLACE}",
            "alone",
            mpfc_models.PLACE_CONTENT,
            "Does the response depend on the relation to the animal of the arm "
            "an event represents, beyond the arm itself?",
            mpfc_models.PLACE_CONTENT,
            mpfc_models.PLACE,
        ),
        "depends on the arm's relation to the animal beyond the arm",
        mpfc_models.BASE,
    ),
)

#: The gains no stage stores, on the full base: a reader makes them from the
#: stage's stored scores (``io.heldout_summary_from_scores``), whose models
#: the stage scored for :data:`COMPARISONS`. Q-place-content against Q-place
#: (nested: every term of Q-place is a term of Q-place-content) is the other
#: half of Q-place-content against Q-content: what the content weights add
#: to the arm, as that one is what the arm adds to the content weights.
COMPARISONS_FROM_SCORES: tuple[Comparison, ...] = tuple(c for c, _, _ in _FROM_SCORES)

#: Each comparison's name -> its role in the reading (``"base step"``,
#: ``"alone"``, ``"headline rival"``, ``"source: ..."``, ``"two kinds against
#: one kernel"``, ``"second rival"``, ``"depends on, alone"``, ``"depends on
#: the arm, alone"``, ``"depends on the arm beyond its relation to the
#: animal"``; of :data:`COMPARISONS_FROM_SCORES`, ``"depends on the arm's
#: relation to the animal beyond the arm"``).
ROLES: dict[str, str] = {c.name: role for c, role, _ in (*_TABLE, *_FROM_SCORES)}

_BASE_OF: dict[str, str] = {c.name: base for c, _, base in (*_TABLE, *_FROM_SCORES)}


def comparison_table() -> pd.DataFrame:
    """:data:`COMPARISONS` as a table: one row per comparison with its
    fields (``replaced`` as a JSON list), ``role`` and ``base``."""
    return pd.DataFrame(
        [
            {
                **c._asdict(),
                "replaced": json.dumps(list(c.replaced)),
                "role": ROLES[c.name],
                "base": _BASE_OF[c.name],
            }
            for c in COMPARISONS
        ]
    )


def models_of(comparisons: Sequence[Comparison]) -> list[mpfc_models.MpfcModel]:
    """The models the comparisons read, each once, parents before the models
    that build on them where both are read (the order of a day's fits)."""
    names = list(dict.fromkeys(n for c in comparisons for n in (c.model, c.against)))
    specs = {n: mpfc_models.model_of(n) for n in names}
    order: list[str] = []

    def visit(name: str) -> None:
        if name in order:
            return
        parent = specs[name].parent
        if parent in specs:
            visit(parent)
        order.append(name)

    for n in names:
        visit(n)
    return [specs[n] for n in order]


def compared_models() -> list[mpfc_models.MpfcModel]:
    """Every model a gain of :data:`COMPARISONS` reads."""
    return models_of(COMPARISONS)


#: The held-out comparisons Figure 7 draws and the mpfc summary reads, each
#: panel's rows top to bottom: label, model, against (on the full base).
#: Panel f: first non-local events against the SWRs the LFP detects alone
#: (``Q-lfp``, every SWR, with or without a non-local event), then the two
#: kinds and the SWRs without a non-local event. Panel h: what the response
#: depends on (panel g's).
HELDOUT_KIND_ENTRIES: tuple[tuple[str, str, str], ...] = (
    ("Non-local events vs. no events", "Q-event", "B6"),
    ("Non-local events vs. all SWRs", "Q-event", "Q-lfp"),
    ("All SWRs + No SWR vs. all SWRs", "Q-control", "Q-lfp"),
    ("Separate SWR, No SWR vs. one", "Q-kinds", "Q-event"),
    ("+ SWRs without a non-local event", "Q-lfp-only", "Q-kinds"),
)
HELDOUT_DEPENDENCE_ENTRIES: tuple[tuple[str, str, str], ...] = (
    ("+ content on the current arm", "Q-content", "Q-kinds"),
    ("+ reward on this visit", "Q-reward", "Q-kinds"),
)
#: The held-out comparisons of the place models, which the mpfc summary reads
#: and no figure draws (label, model, against, on the full base): the arm an
#: event represents (Q-place against Q-kinds), the arm beyond its relation
#: to the animal (Q-place-content against Q-content, :data:`COMPARISONS`), and
#: that relation beyond the arm (Q-place-content against Q-place,
#: :data:`COMPARISONS_FROM_SCORES`).
HELDOUT_PLACE_ENTRIES: tuple[tuple[str, str, str], ...] = (
    ("+ the arm the event represents", "Q-place", "Q-kinds"),
    (
        "+ the arm, beyond its relation to the animal",
        "Q-place-content",
        "Q-content",
    ),
    (
        "+ the arm's relation to the animal, beyond the arm",
        "Q-place-content",
        "Q-place",
    ),
)


# --- The folds ------------------------------------------------------------------------


def day_folds(
    rows: pd.DataFrame, heldout: HeldoutSettings | None = None, offset: int = 0
) -> np.ndarray:
    """Each row's fold: ``series_comparison.visit_folds`` on each epoch's rows
    (the visits ``well_visit_id``, the time ``bin_start_s``), the rotation of
    the epoch at place ``i`` among the day's epochs (in the order of their
    rows) starting at ``(offset + i) mod n_folds``.

    Parameters
    ----------
    rows : pd.DataFrame
        A day's rows (``rows.DayRows.rows``).
    heldout : HeldoutSettings, optional
    offset : int
        The day's start of the rotation.

    Returns
    -------
    np.ndarray of int, shape (n_rows,)
    """
    heldout = heldout or HeldoutSettings()
    _, epoch = mr.epoch_codes(rows)
    out = np.empty(len(rows), dtype=np.int64)
    for i in range(int(epoch.max()) + 1 if len(rows) else 0):
        where = np.flatnonzero(epoch == i)
        out[where] = visit_folds(
            rows.iloc[where],
            n_folds=heldout.n_folds,
            block_visits=heldout.block_visits,
            offset=(offset + i) % heldout.n_folds,
            visit=sf.UNIT,
        )
    return out


def _visit_folds_of(rows: pd.DataFrame, folds: np.ndarray) -> dict[tuple, int]:
    """(animal, session_date, epoch, visit) -> the visit's fold."""
    frame = rows[[*SESSION_COLUMNS, sf.UNIT]].astype(str).assign(fold=folds)
    first = frame.drop_duplicates([*SESSION_COLUMNS, sf.UNIT])
    return {tuple(r[:-1]): int(r[-1]) for r in first.itertuples(index=False, name=None)}


def fold_boundary_counts(
    rows: pd.DataFrame, events: Mapping[str, pd.DataFrame], folds: np.ndarray
) -> pd.DataFrame:
    """How often a kernel's (row, event) pair crosses a fold boundary.

    A pair is a row and an event of the row's epoch whose start (the set's
    start column, ``models.KernelTerm.start_column``) lies strictly
    within 250 ms of the row's center (the reach of ``kernel_columns``).

    Parameters
    ----------
    rows : pd.DataFrame
        The day's rows.
    events : mapping of str to pd.DataFrame
        The day's event sets (``rows.DayRows.events``), with the visit
        each event starts in (``well_visit_id``).
    folds : np.ndarray of int, shape (n_rows,)
        :func:`day_folds`.

    Returns
    -------
    pd.DataFrame
        One row per event set and fold: ``event_set``, ``fold``, ``n_pairs``
        (every pair), ``n_training_row_heldout_event`` (a training row reads
        an event that starts in a held-out visit), ``n_heldout_row_training_event``
        (a held-out row reads an event of a training visit),
        ``n_pairs_event_visit_without_rows`` (the event's visit has no row).
    """
    of_visit = _visit_folds_of(rows, folds)
    n_folds = int(folds.max()) + 1 if folds.size else 0
    out = []
    for name, ev in events.items():
        start = ev[mpfc_models.start_column_of(name)].to_numpy(dtype=float)
        ev_keys = (
            ev[[*SESSION_COLUMNS, sf.UNIT]]
            .astype(str)
            .itertuples(index=False, name=None)
        )
        ev_fold = np.array(
            [of_visit.get(tuple(k), -1) for k in ev_keys], dtype=np.int64
        )
        row, event, _ = mpfc_design.kernel_pairs(rows, ev, start)
        row_fold, event_fold = folds[row], ev_fold[event]
        for k in range(n_folds):
            known = event_fold >= 0
            out.append(
                {
                    "event_set": name,
                    "fold": k,
                    "n_pairs": int(row_fold.size),
                    "n_training_row_heldout_event": int(
                        np.sum((row_fold != k) & (event_fold == k))
                    ),
                    "n_heldout_row_training_event": int(
                        np.sum((row_fold == k) & known & (event_fold != k))
                    ),
                    "n_pairs_event_visit_without_rows": int(np.sum(~known)),
                }
            )
    return pd.DataFrame(out)


# --- The event window ----------------------------------------------------------------

#: The two regions a held-out score is split into (:func:`event_window`): the
#: suffix of each region's columns.
REGIONS: tuple[str, ...] = ("_event_window", "_outside_event_window")


def event_window(rows: pd.DataFrame, events: Mapping[str, pd.DataFrame]) -> np.ndarray:
    """Each row: whether it lies within a kernel's reach of at least one event
    of any event set a compared model can use (``rows.EVENT_SETS``, their
    union): its center strictly within ``KERNEL_HALF_WIDTH_S`` (250 ms) of the
    start of an event of its epoch (the set's start column,
    ``models.start_column_of``; ``design.kernel_pairs``, the rule of
    the kernels' columns).

    The window is fixed by the kernels' reach and by the event times, which are
    covariates: it is the same for every model and every comparison of a day,
    it does not read the outcome, and a row is in it once however many events
    are near.

    Parameters
    ----------
    rows : pd.DataFrame
        A day's rows (each epoch's rows together, in time order).
    events : mapping of str to pd.DataFrame
        The day's event sets, each of ``rows.EVENT_SETS`` among them.

    Returns
    -------
    np.ndarray of bool, shape (n_rows,)

    Raises
    ------
    KeyError
        If an event set of ``rows.EVENT_SETS`` is missing.
    """
    near = np.zeros(len(rows), dtype=bool)
    slices = mpfc_design.epoch_slices(rows)
    for name in mr.EVENT_SETS:
        ev = events[name]
        start = ev[mpfc_models.start_column_of(name)].to_numpy(dtype=float)
        row, _, _ = mpfc_design.kernel_pairs(rows, ev, start, slices=slices)
        near[row] = True
    return near


# --- The training fits and the scores ------------------------------------------------


def _training_day(
    prepared: mpfc_design.PreparedDay, train: np.ndarray
) -> mpfc_design.PreparedDay:
    """The training rows of a fold made ready as a day (the support rule of
    the epochs' baselines on them; the day's events; a weighted kernel
    centered over the events that reach a kept training row,
    ``design.centered_weights``). The day's other rows are lead-in bins
    of the training day with their counts (``rows.keep_rows``), so a
    training row's own history is its history on the whole day."""
    day = mr.DayRows(
        cells=prepared.cells,
        rows=prepared.rows,
        counts=prepared.counts,
        events=prepared.events,
        lead_in=prepared.lead_in,
        lead_in_counts=prepared.lead_in_counts,
    )
    return mpfc_design.prepare_day(mr.keep_rows(day, train), prepared.settings)


def _chosen(fit: mpfc_fit.DayFit) -> dict[str, float | np.ndarray]:
    """The log penalties a fit chose by REML, by block name: one per cell of
    the day (``DayFit.rho``'s column) under the per-cell choice, the day's one
    value under the pooled choice."""
    out: dict[str, float | np.ndarray] = {}
    for j, name in enumerate(fit.design.block_names):
        if fit.penalty_set[j] != PenaltySet.REML:
            continue
        column = fit.rho[:, j]
        out[name] = (
            column.copy()
            if fit.search.choice == mpfc_fit.PER_CELL
            else float(column[0])
        )
    return out


#: Where a fold's REML search starts (``heldout_scores(fold_starts=...)``):
#: ``"cold"`` (the default), each cell at its own mgcv starting values, as a
#: fit with no parent; ``"parent"``, each cell at its log penalties in the
#: fit of the model's parent on the SAME fold's training rows, for the curves
#: the two share (``fit.fit_day(parent=...)``), when the parent is
#: among the compared models and its fold fit was made (else cold).
FOLD_STARTS: tuple[str, ...] = ("cold", "parent")


#: The fit's settings of a fold's REML fit when none are given
#: (``fit_day``'s defaults: each cell its own choice, the interleaved search
#: alone).
FIT_SETTINGS: dict = {
    "choice": mpfc_fit.PER_CELL,
    "search": mpfc_fit.INTERLEAVED_SEARCH,
    "finish": False,
}


def _fold_fit(
    spec: mpfc_models.MpfcModel,
    train: mpfc_design.PreparedDay,
    penalties: str,
    fit_settings: Mapping,
    full_fit: mpfc_fit.DayFit | None,
    parent: mpfc_fit.DayFit | None = None,
) -> mpfc_fit.DayFit:
    """One model's fit of a fold's training rows: chosen again by REML on the
    training rows with ``fit_settings`` and nothing of the full-day fit
    (``"reml"``: each cell's search started at its own mgcv starting values,
    as a fit with no parent), or held at the full fit's REML choice with the
    full fit's choice and search (``"held"``: each cell at its own log
    penalties under the per-cell choice). Under ``"held"`` a block the
    training design does not have is not given; a free block the full fit
    did not choose is chosen by REML on the training rows. A cell not fitted
    in the full fit (no spike, or own columns zero on every row) is not
    fitted on the training rows either, so its NaN log penalty is never read;
    any other NaN is filled with the design's start, which the fit refuses
    only if it is read. ``parent``: under ``"reml"``, the parent model's fit
    of the same fold, which each cell's search starts from (None: cold)."""
    if penalties != "held":
        return mpfc_fit.fit_day(spec, train, parent=parent, **fit_settings)
    settings = {
        "choice": full_fit.search.choice,
        "search": full_fit.search.method
        if full_fit.search.method != "none"
        else mpfc_fit.INTERLEAVED_SEARCH,
        "finish": full_fit.search.finish,
    }
    design = mpfc_design.build_day_design(spec, train)
    held = {}
    for name, value in _chosen(full_fit).items():
        if name not in design.block_names:
            continue
        j = design.block_names.index(name)
        held[name] = (
            np.where(np.isfinite(value), value, design.log_penalties[j])
            if isinstance(value, np.ndarray)
            else value
        )
    return mpfc_fit.fit_day(spec, train, log_penalties=held, **settings)


def _cell_reason(fit: mpfc_fit.DayFit, b: int) -> str:
    """Why a cell's training fit is not kept: its status and cause
    (``DayFit.why_not_kept``; a cell whose smoothness search did not converge
    is never scored at the log penalties where its search stopped)."""
    return f"{TRAINING_FIT_FAILED}: {fit.why_not_kept(b)}"


#: The most bytes of own-history columns a fold's scores make on the device
#: at once (``_HeldOut.own_columns``: a chunk of cells at a time).
_OWN_CHUNK_BYTES = 2**28


class _HeldOut:
    """The held-out rows of one fold and what every model's score reads of
    them, made once per fold: the rows, counts and offsets, each epoch's
    rows and visits, the rows scored (those of an epoch in the training
    fit), the shared columns' rows (``design.RowsAt``) and each cell's
    own-history columns there (the day's, ``prepared.own_history()`` at those
    rows, with the training design's own constraint: they depend neither on
    the model nor on the fold); and what does not
    depend on the model: each epoch's rows in and out of the event window,
    each cell's counts of rows, spikes and seconds there (``entries``) and
    the likelihood's ``log y!`` by count (``log_factorial``)."""

    def __init__(
        self,
        prepared: mpfc_design.PreparedDay,
        train: mpfc_design.PreparedDay,
        held: np.ndarray,
        window: np.ndarray,
        rows: pd.DataFrame | None = None,
        clamps: Mapping[tuple, dict] | None = None,
    ) -> None:
        self.train = train
        # the held-out rows in the event window (:func:`event_window`)
        self.window = window[held]
        self.prepared = prepared
        # the held-out rows, their time since arrival clamped to the fold's
        # training range (:func:`clamp_arrival`) when given
        self.rows = (prepared.rows.loc[held] if rows is None else rows).reset_index(
            drop=True
        )
        if len(self.rows) != int(held.sum()):
            raise ValueError("the held-out rows are not the fold's")
        self.clamps = dict(clamps or {})
        self.counts = prepared.counts[held]
        epoch_of = prepared.session_index[held]
        self.length = (self.rows["bin_end_s"] - self.rows["bin_start_s"]).to_numpy(
            dtype=float
        )
        self.offset = np.log(self.length)
        self.cells = prepared.cells[mr.CELL].to_numpy(dtype=np.int64)
        self.sessions = prepared.sessions
        self.in_training = {key: i for i, key in enumerate(train.sessions)}
        self.epochs = [
            e for e in range(len(prepared.sessions)) if np.any(epoch_of == e)
        ]
        in_training = np.array(
            [key in self.in_training for key in prepared.sessions], dtype=bool
        )
        self.scored_rows = in_training[epoch_of]
        self.where = {e: epoch_of == e for e in self.epochs}
        visit = self.rows[sf.UNIT]
        self.n_visits = {e: int(visit[w].nunique()) for e, w in self.where.items()}
        self.local = {
            e: np.flatnonzero(w[self.scored_rows]) for e, w in self.where.items()
        }
        self.scored = self.rows.loc[self.scored_rows].reset_index(drop=True)
        # the scored rows' places among the day's rows
        self.scored_index = np.flatnonzero(held)[self.scored_rows]
        self._at: mpfc_design.RowsAt | None = None
        self._own_columns: dict[bytes | None, dict[int, np.ndarray]] = {}
        self.inside = {e: self.window[w] for e, w in self.where.items()}
        self.outside = {e: ~inside for e, inside in self.inside.items()}
        self.offsets = {e: self.offset[w] for e, w in self.where.items()}
        self.entries = {e: self._entries(e) for e in self.epochs}
        # ``Poisson.log_likelihood``'s ``gammaln(y + 1.0)`` of every count
        # 0 .. the largest, read by the counts: the same values
        self.log_factorial = gammaln(
            np.arange(int(self.counts.max(initial=0)) + 1, dtype=float) + 1.0
        )

    def _entries(self, e: int) -> list[dict]:
        """Each cell's score row of epoch ``e`` before its score: the epoch,
        the cell, and the cell's held-out rows, spikes and seconds, over all
        the epoch's held-out rows and in and out of the event window."""
        where = self.where[e]
        key = self.sessions[e]
        n_rows = int(where.sum())
        window = self.inside[e]
        n_window = int(window.sum())
        seconds = self.length[where]
        out = []
        for b, cell in enumerate(self.cells.tolist()):
            y = self.counts[where, b].astype(float)
            in_window = float(y[window].sum())
            out.append(
                {
                    "animal": key[0],
                    "session_date": key[1],
                    "epoch": key[2],
                    mr.CELL: cell,
                    "n_rows": n_rows,
                    "n_spikes": float(y.sum()),
                    "held_out_s": float(seconds.sum()),
                    "n_visits": self.n_visits[e],
                    "n_rows_event_window": n_window,
                    "n_rows_outside_event_window": n_rows - n_window,
                    "n_spikes_event_window": in_window,
                    "n_spikes_outside_event_window": float(y.sum()) - in_window,
                    "held_out_s_event_window": float(seconds[window].sum()),
                    "held_out_s_outside_event_window": float(seconds[~window].sum()),
                    **self.clamps.get(
                        key,
                        {
                            sc.ARRIVAL_CLAMP_COLUMNS[0]: 0,
                            sc.ARRIVAL_CLAMP_COLUMNS[1]: 0.0,
                        },
                    ),
                }
            )
        return out

    def rows_at(self) -> mpfc_design.RowsAt:
        """The scored rows as the training designs read them, made once."""
        if self._at is None:
            self._at = mpfc_design.RowsAt(self.train, self.scored)
        return self._at

    def own_columns(self, b: int, constraint: np.ndarray | None = None) -> np.ndarray:
        """Cell position ``b``'s own-history columns on the scored rows: the
        day's (``OwnHistory`` of the day at those rows) with the training
        design's own constraint (``DayDesign.own_constraint``; the computed
        one when None), made once per fold and constraint for every cell, on
        the device a chunk of cells at a time (at most
        :data:`_OWN_CHUNK_BYTES` of columns each)."""
        own = self.prepared.own_history(constraint)
        key = (
            None
            if own is self.prepared.own_history()
            else np.asarray(constraint, dtype=float).tobytes()
        )
        if key not in self._own_columns:
            columns = self._own_columns[key] = {}
            n = self.cells.size
            size = max(
                1, _OWN_CHUNK_BYTES // (8 * own.q * max(1, self.scored_index.size))
            )
            for start in range(0, n, size):
                indices = np.arange(start, min(start + size, n))
                block = np.asarray(own(indices, self.scored_index))
                for i, c in enumerate(indices.tolist()):
                    columns[c] = block[i]
        return self._own_columns[key][b]


def _score_fold(
    fit: mpfc_fit.DayFit | None, refused: str, held: _HeldOut
) -> list[dict]:
    """The score rows of one model and fold: one per cell and epoch of the
    held-out rows (module docstring)."""
    out = []
    eta = baseline_of = None
    if fit is not None and held.scored_rows.any():
        X = mpfc_design.design_at(fit.design, held.train, held.rows_at())
        p = fit.design.n_shared
        beta = np.where(np.isfinite(fit.beta), fit.beta, 0.0)
        eta = np.full((len(held.rows), held.cells.size), np.nan)
        eta[held.scored_rows] = X @ beta[:, :p].T
        baseline_of = mpfc_fit.baseline_columns(fit.design, held.train)
    for e in held.epochs:
        where = held.where[e]
        key = held.sessions[e]
        window, outside = held.inside[e], held.outside[e]
        for b, entry in enumerate(held.entries[e]):
            reason, ll = "", np.nan
            ll_window = ll_outside = np.nan
            if fit is None:
                reason = f"{TRAINING_FIT_FAILED}: {refused}"
            elif key not in held.in_training:
                reason = (
                    f"{NOT_SCORED}: the epoch is not in the training fit (its "
                    "baseline fails the support rule on the training rows)"
                )
            elif fit.status[b] != newton.CONVERGED:
                reason = _cell_reason(fit, b)
            elif not np.isfinite(fit.beta[b, baseline_of[held.in_training[key]]]):
                reason = f"{NOT_SCORED}: {mpfc_fit.SILENT_EPOCH} (the training rows)"
            else:
                values = eta[where, b]
                if fit.design.n_own:
                    values = (
                        values
                        + held.own_columns(b, fit.design.own_constraint)[held.local[e]]
                        @ fit.beta[b, fit.design.n_shared :]
                    )
                counts = held.counts[where, b]
                y = counts.astype(float)
                # Poisson.log_likelihood, ``y log mu - mu - log y!`` in its
                # order, its ``log y!`` read from the fold's table
                log_mu = values + held.offsets[e]
                each = y * log_mu - np.exp(log_mu) - held.log_factorial[counts]
                ll = float(each.sum())
                ll_window = float(each[window].sum())
                ll_outside = float(each[outside].sum())
            out.append(
                entry
                | {
                    "scored": not reason,
                    "reason": reason,
                    "log_likelihood": ll,
                    "log_likelihood_event_window": ll_window,
                    "log_likelihood_outside_event_window": ll_outside,
                }
            )
    return out


def clamp_arrival(
    prepared: mpfc_design.PreparedDay, row_folds: np.ndarray, fold: int
) -> tuple[pd.DataFrame, dict[tuple, dict]]:
    """The fold's held-out rows with their time since arrival clamped at the
    largest of the day's training rows in the fold, by the shared rule
    (``series_comparison.clamp_arrival_to_training``, the rate and content
    series' clamp; the unit of the fit a day): past the day's last training
    row the arrival curve is held by its penalty only, so a held-out row there
    would score an extrapolation. Every compared model reads the same clamped
    rows.

    Parameters
    ----------
    prepared : PreparedDay
        The day (its rows, each epoch's together).
    row_folds : np.ndarray of int, shape (n_rows,)
        Each row's fold.
    fold : int

    Returns
    -------
    held : pd.DataFrame
        The fold's held-out rows, in the day's order, their ``t_arr`` clamped.
    clamps : dict
        Session key -> ``series_comparison.ARRIVAL_CLAMP_COLUMNS`` (the rows
        clamped and the largest clamp, s).
    """
    by_epoch = {key: prepared.rows.iloc[sl] for key, sl in prepared.slices.items()}
    folds = {key: row_folds[sl] for key, sl in prepared.slices.items()}
    common = {key: np.ones(len(rows), dtype=bool) for key, rows in by_epoch.items()}
    held = {key: rows.loc[folds[key] == fold] for key, rows in by_epoch.items()}
    # the day's rows are the family's cohort entries as they are
    family = SimpleNamespace(rows_of=lambda key, entry: entry)
    clamped, clamps = sc.clamp_arrival_to_training(
        by_epoch, folds, common, fold, held, family, "day"
    )
    return pd.concat([clamped[key] for key in by_epoch]), clamps


def heldout_scores(
    day: mr.DayRows,
    models: Sequence[str | mpfc_models.MpfcModel],
    *,
    settings: sf.VisitRateSettings | None = None,
    heldout: HeldoutSettings | None = None,
    full_fits: Mapping[str, mpfc_fit.DayFit] | None = None,
    offset: int = 0,
    fit_settings: Mapping | None = None,
    folds: Sequence[int] | None = None,
    progress: Callable[[dict], None] | None = None,
    fold_starts: str = "cold",
) -> pd.DataFrame:
    """The held-out log likelihood of each model, cell, epoch and fold of one
    recording day (module docstring).

    Parameters
    ----------
    day : rows.DayRows
    models : sequence of str or MpfcModel
        The models compared (:func:`models_of` of the comparisons read).
    settings : VisitRateSettings, optional
        The fit's settings (the defaults when None).
    heldout : HeldoutSettings, optional
        ``HeldoutSettings()`` when None (``"reml"`` penalties).
    full_fits : mapping of str to DayFit, optional
        Under ``"held"`` penalties: each model's fit of the whole day
        (``fit.fit_day``, REML), by model name, the penalties a fold
        holds; None fits them here with ``fit_settings`` (each started from
        its parent's fit when that is among them). Not read under
        ``"reml"``: a fold's REML fit takes nothing from the full-day fit.
    offset : int
        The day's start of the folds' rotation (:func:`day_folds`).
    fit_settings : mapping, optional
        ``fit_day``'s ``choice``, ``search`` and ``finish`` (a run's plan's,
        ``family.fit_settings``) of the folds' REML fits and of the
        full-day fits fitted here; :data:`FIT_SETTINGS` when None.
    folds : sequence of int, optional
        Fit and score only these folds (each of ``0 .. n_folds - 1``); every
        fold when None. The folds are cut from the whole day whichever are
        scored (:func:`day_folds` with ``offset``), so the rows of fold ``k``
        are those of fold ``k`` in a call of every fold, in the same order;
        several folds are given in fold order.
    progress : callable, optional
        Called with one record (a dict) as each model's fold fit and score
        finish, before the next model's fit starts: ``animal``,
        ``session_date``, ``fold``, ``model``, ``place`` (1 to ``n_models``,
        the model's place in the fold), ``n_models``, ``fit_s`` (seconds of
        the fold fit), ``score_s`` (seconds of the score, which for the
        fold's first model include building the shared columns at the
        held-out rows), ``n_cells`` (the day's), ``n_cells_fitted`` (given to
        the fitter), ``n_cells_not_converged`` (of those, the cells whose fit
        is not kept: a Newton fit or a smoothness search that did not
        converge) and ``refused`` (the fitter's message when it refused the
        whole fold fit, else ``""``; :func:`progress_line` writes one as a
        line). It changes nothing in the scores.
    fold_starts : {"cold", "parent"}
        Under ``"reml"``, where each fold fit's search starts
        (:data:`FOLD_STARTS`): ``"cold"`` (the default), at each cell's mgcv
        starting values; ``"parent"``, from the fit of the model's parent in
        the same fold, the fold's models fitted parents first (a model whose
        parent is not among ``models``, or whose parent's fold fit the
        fitter refused, starts cold). Neither reads the full-day fits or
        another fold. Recorded in every table (``fold_starts``).

    Returns
    -------
    pd.DataFrame
        One row per (model, cell, epoch, fold): ``fit_by`` (``"day"``),
        ``kind``, ``settings`` (``series_readings.settings_id``), ``animal``,
        ``session_date``, ``epoch``, ``cell_id``, ``fold``, ``model``,
        ``model_terms`` (a JSON list), ``n_folds``, ``block_visits``,
        ``penalties``, ``fold_status`` (the cell's status in the training
        fit, ``""`` without one), ``terms_left_out`` (a JSON object: each
        term of the model the day's training design leaves out, or that is
        out of the cell's training fit (``DayFit.cell_terms_left_out``) ->
        why),
        ``n_blocks_reml_in_fold_fit``, ``n_cells_in_choice``, ``fold_search``,
        ``n_rows``, ``n_spikes``, ``held_out_s``, ``n_visits`` (of the
        cell's held-out rows of the epoch), ``n_rows_not_common`` and
        ``n_train_rows_not_common`` (the epoch's rows in and out of the fold
        when the day's support rule leaves the epoch out of every model),
        ``n_arrival_clamped`` and ``max_arrival_clamp_s`` (the epoch's
        held-out rows whose time since arrival was clamped to the fold's
        training range, and the largest clamp, s; :func:`clamp_arrival`),
        ``scored``, ``reason`` (empty when scored) and ``log_likelihood``
        (nats; NaN when not scored); and the same split in two regions,
        the held-out rows in the event window (:func:`event_window`) and the
        others: ``n_rows_event_window``, ``n_spikes_event_window``,
        ``held_out_s_event_window``, ``log_likelihood_event_window`` and the
        four ``..._outside_event_window`` (each pair adds up to its total: the
        rows and spikes exactly, the seconds and log likelihood to rounding).

    Raises
    ------
    ValueError
        If ``folds`` names a fold outside ``0 .. n_folds - 1``, or
        ``fold_starts`` is not of :data:`FOLD_STARTS` or is ``"parent"``
        under ``"held"`` penalties (no search to start).
    """
    heldout = heldout or HeldoutSettings()
    if fold_starts not in FOLD_STARTS:
        raise ValueError(f"fold_starts must be one of {FOLD_STARTS}: {fold_starts!r}")
    if fold_starts == "parent" and heldout.penalties == "held":
        raise ValueError(
            'fold_starts="parent" starts a fold\'s REML search; under "held" '
            "penalties a fold holds the full fit's"
        )
    scored_folds = range(heldout.n_folds) if folds is None else sorted(set(folds))
    outside = [k for k in scored_folds if not 0 <= k < heldout.n_folds]
    if outside:
        raise ValueError(f"folds outside 0 .. {heldout.n_folds - 1}: {outside}")
    settings = settings or mpfc_models.default_settings()
    specs = [mpfc_models.model_of(m) for m in models]
    if fold_starts == "parent":
        specs = _parents_first(specs)
    fit_settings = dict(FIT_SETTINGS if fit_settings is None else fit_settings)
    prepared = mpfc_design.prepare_day(day, settings)
    if heldout.penalties != "held":
        full_fits = {}
    elif full_fits is None:
        full_fits = {}
        for spec in specs:
            full_fits[spec.name] = mpfc_fit.fit_day(
                spec, prepared, parent=full_fits.get(spec.parent), **fit_settings
            )
    raw_folds = day_folds(day.rows, heldout, offset)
    raw_sessions, raw_codes = mr.epoch_codes(day.rows)
    kept_epochs = set(prepared.sessions)
    kept = np.array([k in kept_epochs for k in raw_sessions], dtype=bool)[raw_codes]
    row_folds = raw_folds[kept]
    # epochs the day's support rule leaves out of every model, and their rows
    not_common = {
        key: raw_codes == i
        for key, i in sorted(
            (k, i) for i, k in enumerate(raw_sessions) if k not in kept_epochs
        )
    }
    common = {
        "fit_by": "day",
        "kind": mpfc_models.KIND,
        "settings": settings_id(settings),
        **heldout.record(),
        "fold_starts": fold_starts,
    }
    cells = prepared.cells[mr.CELL].to_numpy(dtype=np.int64)
    window = event_window(prepared.rows, prepared.events)
    out = []
    for k in scored_folds:
        held = row_folds == k
        train = ~held
        if not held.any():
            continue
        train_day = _training_day(prepared, train)
        held_rows, clamps = clamp_arrival(prepared, row_folds, k)
        held_out = _HeldOut(prepared, train_day, held, window, held_rows, clamps)
        not_common_rows = {
            key: (
                int((rows & (raw_folds == k)).sum()),
                int((rows & (raw_folds != k)).sum()),
            )
            for key, rows in not_common.items()
        }
        fold_fits: dict[str, mpfc_fit.DayFit] = {}
        for place, spec in enumerate(specs, start=1):
            fit, refused = None, ""
            clock = time.perf_counter()
            try:
                fit = _fold_fit(
                    spec,
                    train_day,
                    heldout.penalties,
                    fit_settings,
                    full_fits.get(spec.name),
                    fold_fits.get(spec.parent) if fold_starts == "parent" else None,
                )
            except FOLD_FIT_REFUSALS as error:
                refused = str(error)
            if fit is not None and fold_starts == "parent":
                fold_fits[spec.name] = fit
            fit_s = time.perf_counter() - clock
            clock = time.perf_counter()
            fold_fields = {
                "fold": k,
                "model": spec.name,
                "model_terms": json.dumps(list(spec.terms)),
                "terms_left_out": json.dumps(
                    {} if fit is None else fit.design.terms_left_out
                ),
                "n_blocks_reml_in_fold_fit": 0
                if fit is None
                else int(sum(s == PenaltySet.REML for s in fit.penalty_set)),
                "n_cells_in_choice": 0 if fit is None else int(fit.in_choice.size),
                "fold_search": "" if fit is None else fit.search.start,
                "n_rows_not_common": 0,
                "n_train_rows_not_common": 0,
            }
            status = (
                {}
                if fit is None
                else dict(zip(fit.cell_ids.tolist(), fit.status, strict=True))
            )
            for row in _score_fold(fit, refused, held_out):
                cell_left = {} if fit is None else fit.cell_terms_left_out
                out.append(
                    common
                    | fold_fields
                    | row
                    | {
                        "fold_status": status.get(row[mr.CELL], ""),
                        "terms_left_out": json.dumps(
                            {}
                            if fit is None
                            else fit.design.terms_left_out
                            | cell_left.get(row[mr.CELL], {})
                        ),
                    }
                )
            for key, (n_held, n_train) in not_common_rows.items():
                for cell in cells.tolist():
                    out.append(
                        common
                        | fold_fields
                        | {
                            "animal": key[0],
                            "session_date": key[1],
                            "epoch": key[2],
                            mr.CELL: cell,
                            "n_rows": 0,
                            "n_spikes": 0.0,
                            "held_out_s": 0.0,
                            "n_visits": 0,
                            **{
                                f"{c}{r}": 0 if c == "n_rows" else 0.0
                                for c in ("n_rows", "n_spikes", "held_out_s")
                                for r in REGIONS
                            },
                            "n_rows_not_common": n_held,
                            "n_train_rows_not_common": n_train,
                            sc.ARRIVAL_CLAMP_COLUMNS[0]: 0,
                            sc.ARRIVAL_CLAMP_COLUMNS[1]: 0.0,
                            "scored": False,
                            "reason": f"{NOT_SCORED}: the epoch is left out of the day "
                            "(its baseline fails the support rule)",
                            "log_likelihood": np.nan,
                            **{f"log_likelihood{r}": np.nan for r in REGIONS},
                            "fold_status": "",
                        }
                    )
            if progress is not None:
                progress(
                    _progress_record(
                        prepared,
                        k,
                        spec,
                        place,
                        len(specs),
                        fit,
                        refused,
                        fit_s,
                        time.perf_counter() - clock,
                    )
                )
    return pd.DataFrame(out)


def _parents_first(
    specs: Sequence[mpfc_models.MpfcModel],
) -> list[mpfc_models.MpfcModel]:
    """The models in an order where each model's parent, when among them,
    comes before it (otherwise in the order given)."""
    by_name = {s.name: s for s in specs}
    order: list[mpfc_models.MpfcModel] = []

    def visit(spec: mpfc_models.MpfcModel) -> None:
        if spec in order:
            return
        if spec.parent in by_name:
            visit(by_name[spec.parent])
        order.append(spec)

    for spec in specs:
        visit(spec)
    return order


def _progress_record(
    prepared: mpfc_design.PreparedDay,
    fold: int,
    spec: mpfc_models.MpfcModel,
    place: int,
    n_models: int,
    fit: mpfc_fit.DayFit | None,
    refused: str,
    fit_s: float,
    score_s: float,
) -> dict:
    """One model's progress record in a fold (``heldout_scores``'
    ``progress``)."""
    n_cells = len(prepared.cells)
    fitted = 0 if fit is None else n_cells - len(fit.why_not_fitted)
    not_kept = (
        0
        if fit is None
        else sum(
            s != newton.CONVERGED
            for c, s in zip(fit.cell_ids.tolist(), fit.status, strict=True)
            if c not in fit.why_not_fitted
        )
    )
    return {
        "animal": prepared.day[0],
        "session_date": prepared.day[1],
        "fold": int(fold),
        "model": spec.name,
        "place": place,
        "n_models": n_models,
        "fit_s": float(fit_s),
        "score_s": float(score_s),
        "n_cells": n_cells,
        "n_cells_fitted": int(fitted),
        "n_cells_not_converged": int(not_kept),
        "refused": refused,
    }


def progress_line(record: Mapping) -> str:
    """One progress record of :func:`heldout_scores` as a line of a log."""
    line = (
        f"{record['animal']}/{record['session_date']} fold {record['fold']}: "
        f"model {record['place']}/{record['n_models']} {record['model']}: "
        f"fit {record['fit_s']:.1f} s, score {record['score_s']:.1f} s, "
        f"{record['n_cells_fitted']} of {record['n_cells']} cells fitted, "
        f"{record['n_cells_not_converged']} not converged"
    )
    return line + (f"; fit refused: {record['refused']}" if record["refused"] else "")


def refused_cells(scores: pd.DataFrame) -> pd.DataFrame:
    """The cells whose training fit failed (reason ``"training fit failed"``)
    by model and fold: ``model``, ``fold``, ``n_cells``."""
    failed = scores[scores["reason"].str.startswith(f"{TRAINING_FIT_FAILED}: ")]
    return (
        failed.groupby(["model", "fold"], sort=False)[mr.CELL]
        .nunique()
        .rename("n_cells")
        .reset_index()
    )


# --- The gains --------------------------------------------------------------------------

#: Why a session-fold (one epoch, one fold) of a cell has no gain, by kind,
#: in the order a cell's reasons are listed: the shared kinds with the
#: training fit's failure apart (``series_comparison``).
#: ``PENALTY_ROWS_DIFFER`` is in the vocabulary of the tables and never
#: given (module docstring).
NO_GAIN_KINDS: tuple[str, ...] = (
    NOT_SCORED,
    TRAINING_FIT_FAILED,
    TERM_NOT_FITTED,
    SHARED_TERM_DIFFERS,
    PENALTY_ROWS_DIFFER,
)
#: Why a cell or a day has no value: a kind of :data:`NO_GAIN_KINDS`; no
#: held-out spike (for the gain per spike); the value not finite otherwise.
NO_GAIN_REASONS: tuple[str, ...] = (*NO_GAIN_KINDS, NO_HELD_OUT_EVENT, GAIN_NOT_FINITE)

#: The scales of a gain: column -> the count it is divided by.
VALUES: dict[str, str] = {
    "gain_nats": "",
    "gain_per_spike": "n_events",
    "gain_per_second": "held_out_s",
}

_SETTINGS = [
    "fit_by",
    "kind",
    "settings",
    "n_folds",
    "block_visits",
    "penalties",
    "fold_starts",
]
_SESSION_FOLD = [*_SETTINGS, "animal", "session_date", "epoch", mr.CELL, "fold"]
_CELL = [*_SETTINGS, "animal", "session_date", mr.CELL]


def _why(
    scored: bool,
    reason: str,
    left: str,
    scored_b: bool,
    reason_b: str,
    left_b: str,
    model: str,
    against: str,
    own: Sequence[str],
    own_against: Sequence[str],
    shared: Sequence[str],
    rival: bool,
) -> tuple[str, str]:
    """One session-fold's kind and reason of no gain (both empty with a
    gain): the shared rule (``series_comparison``) with the training fit's
    failure apart."""
    failed = f"{TRAINING_FIT_FAILED}: "
    for side, ok, why in ((model, scored, reason), (against, scored_b, reason_b)):
        if not ok:
            if why.startswith(failed):
                return (
                    TRAINING_FIT_FAILED,
                    f"{failed}{side}: {why.removeprefix(failed)}",
                )
            return (
                NOT_SCORED,
                f"{NOT_SCORED}: {side}: {why.removeprefix(NOT_SCORED + ': ')}",
            )
    lo, lo_b = json.loads(left), json.loads(left_b)
    for side, keys, side_left in ((model, own, lo), (against, own_against, lo_b)):
        for key in keys:
            if key in side_left:
                where = f" not in the fit of {side}" if rival else ""
                return (
                    TERM_NOT_FITTED,
                    f"{TERM_NOT_FITTED}: {key}{where}: {side_left[key]}",
                )
    for key in shared:
        if (key in lo) != (key in lo_b):
            side, why = (model, lo[key]) if key in lo else (against, lo_b[key])
            return SHARED_TERM_DIFFERS, (
                f"{SHARED_TERM_DIFFERS}: {key} not in the fit of {side}: {why}"
            )
    return "", ""


#: The score columns split by region (:data:`REGIONS`).
_REGION_SCORES: tuple[str, ...] = tuple(
    f"{c}{r}"
    for r in REGIONS
    for c in ("log_likelihood", "n_spikes", "held_out_s", "n_rows")
)


def _gains(row: pd.Series, with_gain: int, region: str) -> dict:
    """A cell's gain over its held-out rows (``region`` ``""``) or over one
    region's (:data:`REGIONS`) from its summed score columns: in nats, per
    held-out spike, per held-out second, and the spikes, seconds and rows."""
    gain = (
        float(row[f"_log_likelihood{region}"] - row[f"_log_likelihood{region}_against"])
        if with_gain
        else np.nan
    )
    spikes = float(row[f"_n_spikes{region}"])
    seconds = float(row[f"_held_out_s{region}"])
    return {
        f"gain_nats{region}": gain,
        f"gain_per_spike{region}": gain / spikes if spikes > 0 else np.nan,
        f"gain_per_second{region}": gain / seconds if seconds > 0 else np.nan,
        f"n_events{region}": spikes,
        f"held_out_s{region}": seconds,
        f"n_rows{region}": int(row[f"_n_rows{region}"]),
    }


def heldout_gains(
    scores: pd.DataFrame, comparisons: Sequence[Comparison] = COMPARISONS
) -> pd.DataFrame:
    """Each comparison's held-out gain in each cell.

    Parameters
    ----------
    scores : pd.DataFrame
        :func:`heldout_scores`, with both models of each comparison.
    comparisons : sequence of Comparison

    Returns
    -------
    pd.DataFrame
        One row per (comparison, settings, cell): the comparison's fields,
        ``role``, ``base``, the settings columns, ``animal``,
        ``session_date``, ``epoch`` (``""``), ``cell_id``, ``gain_nats``
        (summed over the cell's session-folds with a gain; NaN without
        one), ``gain_per_spike`` (``gain_nats / n_events``, NaN without a
        held-out spike), ``gain_per_second`` (``gain_nats / held_out_s``),
        ``n_events`` (held-out spikes), ``held_out_s``, ``n_rows``,
        ``n_visits`` (of those session-folds), ``log_likelihood``,
        ``log_likelihood_against``, ``n_session_folds``,
        ``n_session_folds_scored``, ``n_session_folds_with_gain``,
        ``n_session_folds_without_gain``, ``why_no_gain_by_session_fold`` (a
        JSON object: reason -> session-folds), ``why_no_gain`` (empty with a
        gain; else the kinds of the reasons, :data:`NO_GAIN_KINDS` order,
        joined by ``"; "``), the not-common counts; and per region of
        :data:`REGIONS` (the event window, :func:`event_window`, and the rows
        outside it), over the same session-folds: ``gain_nats_event_window``,
        ``gain_per_spike_event_window`` (per held-out spike in the window;
        NaN without one), ``gain_per_second_event_window``,
        ``n_events_event_window``, ``held_out_s_event_window``,
        ``n_rows_event_window`` and the same ``..._outside_event_window``. The
        two regions' gains in nats add up to ``gain_nats``. For two models
        that differ only by event kernels, the gain outside the window is a
        check that a kernel does not disturb the rest of the model (it should
        be near zero), and the gain in the window is the gain where the
        kernels can act, per spike there.

    Raises
    ------
    ValueError
        If the scores have no event-window columns (made before them), a
        comparison's model is not in ``scores``, the terms of
        ``against`` are not all terms of ``model`` (except for a rival), or
        the two models' held-out rows differ in a session-fold.
    """
    missing = [c for c in (*_REGION_SCORES, "fold_starts") if c not in scores]
    if missing:
        raise ValueError(
            f"the scores have no {missing}: scores made before the event window "
            "and the fold starts (2026-12-03); run the heldout stage again"
        )
    starts = sorted(set(scores["fold_starts"]))
    if len(starts) > 1:
        raise ValueError(
            f"scores of more than one fold_starts ({starts}): the folds' fits of "
            "two kinds are never put in one summary"
        )
    out = []
    for comparison in comparisons:
        parts, terms = {}, {}
        for side in (comparison.model, comparison.against):
            part = scores[scores["model"] == side]
            if part.empty:
                raise ValueError(f"no scores of the model {side!r}")
            values = part["model_terms"].unique()
            if len(values) != 1:
                raise ValueError(
                    f"the scores of {side!r} have {len(values)} term lists"
                )
            parts[side], terms[side] = part, tuple(json.loads(values[0]))
        rival = comparison.reading == "rival"
        if rival:
            shared = [
                t for t in terms[comparison.against] if t in terms[comparison.model]
            ]
        else:
            # the replaced terms are the smaller model's own (the shared rule,
            # series_comparison.heldout_gains)
            replaced = set(comparison.replaced)
            if not replaced <= set(terms[comparison.against]) - set(
                terms[comparison.model]
            ):
                raise ValueError(
                    f"{comparison.name}: a replaced term is not a term of "
                    f"{comparison.against} only: {sorted(replaced)}"
                )
            shared = [t for t in terms[comparison.against] if t not in replaced]
            if not set(shared) <= set(terms[comparison.model]):
                raise ValueError(
                    f"{comparison.name}: the terms of {comparison.against} are not "
                    f"all terms of {comparison.model}"
                )
        own = [t for t in terms[comparison.model] if t not in shared]
        own_against = [t for t in terms[comparison.against] if t not in shared]
        joined = parts[comparison.model].merge(
            parts[comparison.against],
            on=_SESSION_FOLD,
            suffixes=("", "_against"),
            validate="one_to_one",
        )
        for column in (
            "n_rows",
            "n_spikes",
            "held_out_s",
            *(f"{c}{r}" for c in ("n_rows", "n_spikes") for r in REGIONS),
        ):
            if not np.allclose(joined[column], joined[f"{column}_against"]):
                raise ValueError(
                    f"{comparison.name}: the models' held-out rows differ ({column})"
                )
        cache: dict[tuple, tuple[str, str]] = {}
        kinds, reasons = [], []
        for args in zip(
            joined["scored"],
            joined["reason"],
            joined["terms_left_out"],
            joined["scored_against"],
            joined["reason_against"],
            joined["terms_left_out_against"],
            strict=True,
        ):
            if args not in cache:
                cache[args] = _why(
                    *args,
                    comparison.model,
                    comparison.against,
                    own,
                    own_against,
                    shared,
                    rival,
                )
            kinds.append(cache[args][0])
            reasons.append(cache[args][1])
        joined["no_gain_kind"] = kinds
        joined["why_no_gain"] = reasons
        has = joined["why_no_gain"] == ""
        for c in ("log_likelihood", "log_likelihood_against", "n_spikes", "held_out_s"):
            joined[f"_{c}"] = np.where(has, joined[c], 0.0)
        for c in _REGION_SCORES:
            joined[f"_{c}"] = np.where(has, joined[c], 0.0)
            if c.startswith("log_likelihood"):
                joined[f"_{c}_against"] = np.where(has, joined[f"{c}_against"], 0.0)
        joined["_n_rows"] = np.where(has, joined["n_rows"], 0)
        joined["_n_visits"] = np.where(has, joined["n_visits"], 0)
        joined["_has"] = has.astype(int)
        joined["_both"] = (joined["scored"] & joined["scored_against"]).astype(int)
        grouped = joined.groupby(_CELL, sort=False)
        sums = grouped[
            [
                "_log_likelihood",
                "_log_likelihood_against",
                "_n_spikes",
                "_held_out_s",
                "_n_rows",
                "_n_visits",
                "_has",
                "_both",
                "n_rows_not_common",
                "n_train_rows_not_common",
                *(f"_{c}" for c in _REGION_SCORES),
                *(f"_log_likelihood{r}_against" for r in REGIONS),
            ]
        ].sum()
        sums["n_session_folds"] = grouped.size()
        why = {
            key: (
                json.dumps(
                    {
                        k: int(n)
                        for k, n in g.loc[g != ""].value_counts(sort=False).items()
                    }
                ),
                [k for k in NO_GAIN_KINDS if k in set(kg)],
            )
            for (key, g), (_, kg) in zip(
                grouped["why_no_gain"], grouped["no_gain_kind"], strict=True
            )
        }
        for key, row in sums.iterrows():
            fields = dict(zip(_CELL, key, strict=True))
            with_gain = int(row["_has"])
            by_reason, kinds_of = why[key]
            out.append(
                {
                    **comparison._asdict(),
                    "replaced": json.dumps(list(comparison.replaced)),
                    "comparison": comparison.name,
                    "role": ROLES.get(comparison.name, ""),
                    "base": _BASE_OF.get(comparison.name, ""),
                    **fields,
                    "epoch": "",
                    **_gains(row, with_gain, ""),
                    "n_visits": int(row["_n_visits"]),
                    "log_likelihood": float(row["_log_likelihood"]),
                    "log_likelihood_against": float(row["_log_likelihood_against"]),
                    "n_session_folds": int(row["n_session_folds"]),
                    "n_session_folds_scored": int(row["_both"]),
                    "n_session_folds_with_gain": with_gain,
                    "n_session_folds_without_gain": int(row["n_session_folds"])
                    - with_gain,
                    "why_no_gain_by_session_fold": by_reason,
                    "why_no_gain": "" if with_gain else "; ".join(kinds_of),
                    "n_rows_not_common": int(row["n_rows_not_common"]),
                    "n_train_rows_not_common": int(row["n_train_rows_not_common"]),
                    **{
                        k: v
                        for r in REGIONS
                        for k, v in _gains(row, with_gain, r).items()
                    },
                }
            )
    frame = pd.DataFrame(out)
    return frame.drop(columns="name") if "name" in frame else frame


# --- From the cells to the days and the animals ------------------------------------------

#: The day and animal tables' columns for the shared summary
#: (``series_comparison.GainColumns``): ``n_events`` are the held-out spikes
#: of the cells with a value.
GAIN_COLUMNS = sc.GainColumns(
    same=("n_rows", "n_spikes", "held_out_s"),
    gain=(
        ("n_events", float),
        ("held_out_s", float),
        ("n_rows", int),
        ("n_cells", int),
    ),
    summary=(("n_events", float), ("held_out_s", float), ("n_cells", int)),
    not_common=("n_rows_not_common", "n_train_rows_not_common"),
    no_gain_kinds=NO_GAIN_KINDS,
    counted=(
        ("n_cells_without_value", int),
        ("n_cells_in_sum_without_value", int),
        *(
            (f"n_cells_{without_value_column(r).removeprefix('n_')}", int)
            for r in NO_GAIN_REASONS
        ),
    ),
)

_GROUP = [
    *_SETTINGS,
    "comparison",
    "reading",
    "question_model",
    "question",
    "model",
    "against",
    "role",
    "base",
]


def _cell_reasons(cells: pd.DataFrame, value: str) -> list[str]:
    """Each cell's reason for no value of ``value`` (``""`` with one)."""
    out = []
    for why, n_events, x in zip(
        cells["why_no_gain"], cells["n_events"], cells[value], strict=True
    ):
        if np.isfinite(x):
            out.append("")
        elif why:
            out.append(why.split("; ")[0])
        elif value == "gain_per_spike" and n_events == 0:
            out.append(NO_HELD_OUT_EVENT)
        else:
            out.append(GAIN_NOT_FINITE)
    return out


def day_gains(gains: pd.DataFrame, value: str = "gain_per_spike") -> pd.DataFrame:
    """Each comparison's gain over the cells of each day.

    Parameters
    ----------
    gains : pd.DataFrame
        :func:`heldout_gains`.
    value : {"gain_per_spike", "gain_per_second", "gain_nats"}

    Returns
    -------
    pd.DataFrame
        One row per (comparison, settings, day), shaped as the shared gains
        table at the day (``unit`` ``"<animal>/<session_date>"``): the
        comparison's fields, ``role``, ``base``, ``value`` (the scale),
        ``value`` itself (over the day's cells with a gain, a finite
        ``gain_nats`` and no ``why_no_gain``, each cell once: for
        ``"gain_nats"`` the sum of their ``gain_nats``, for a ratio the sum of
        their ``gain_nats`` over the sum of their ``n_events``
        (``"gain_per_spike"``) or ``held_out_s`` (``"gain_per_second"``);
        NaN with no cell of a value of its own. The sum holds a cell with a
        gain but no held-out spike, or second, which has no value of its
        own), ``share_positive`` (the share above zero of the cells with a
        value of their own), ``n_cells`` (with a value of their own),
        ``n_cells_without_value`` and per reason of :data:`NO_GAIN_REASONS`
        (the cells without a value of their own),
        ``n_cells_in_sum_without_value`` (of those, the cells in the pooled
        sum: a gain in nats but no held-out spike or second), ``n_events``,
        ``held_out_s``, ``n_rows`` (of the cells in the pooled sum),
        the session-fold counts (summed over the cells), the not-common
        counts (the day's: those of one cell), ``why_no_gain`` (empty
        with a value; else the cells' reason when they share one, else
        ``value not finite``); and beside them, whatever ``value``, the gain
        per held-out spike in each region (:data:`REGIONS`):
        ``gain_per_spike_event_window`` (the sum of
        ``gain_nats_event_window`` over the day's cells with a gain there, a
        finite gain in nats there and no ``why_no_gain``, a cell with no
        held-out spike in the window among them, over the sum of their
        ``n_events_event_window``; NaN when that sum is 0),
        ``gain_nats_event_window`` (that sum of nats; the two regions' add up
        to the day's gain in nats), ``share_positive_event_window`` (over the
        cells with a finite gain per spike there), ``n_cells_event_window``
        (the cells in the sum), ``n_events_event_window`` (their spikes in
        the window), and the same ``..._outside_event_window``.
    """
    return _unit_gains(
        gains,
        value,
        ["animal", "session_date"],
        lambda fields, cells, summed: {
            **fields,
            "unit": f"{fields['animal']}/{fields['session_date']}",
            "epoch": "",
        },
        # the day's not-common rows are those of one cell
        lambda cells: {c: int(cells[c].max()) for c in _NOT_COMMON},
    )


def animal_gains(gains: pd.DataFrame, value: str = "gain_per_spike") -> pd.DataFrame:
    """Each comparison's gain over the cells of each animal, all its days.

    The animal unit of the rate and content series' held-out summaries (an
    animal's value pooled over everything of that animal), which
    :func:`gain_summary` reduces.

    Parameters
    ----------
    gains : pd.DataFrame
        :func:`heldout_gains`.
    value : {"gain_per_spike", "gain_per_second", "gain_nats"}

    Returns
    -------
    pd.DataFrame
        One row per (comparison, settings, animal), shaped as the shared
        gains table at the animal (``fit_by`` ``"animal"``, ``unit`` the
        animal, ``session_date`` and ``epoch`` ``""``): the columns of
        :func:`day_gains`, each over the animal's cells of every day instead
        of a day's (``value`` itself the sum of the nats of the animal's
        cells with a gain over the sum of their held-out spikes or seconds,
        a cell with a gain but no held-out spike or second in the sum;
        ``share_positive`` over the animal's cells with a value of their
        own; the counts summed over its cells; the not-common counts each
        day's, summed over the days; the two regions pooled the same way),
        and ``n_days`` (the days with a cell in the pooled sum).
    """
    return _unit_gains(
        gains,
        value,
        ["animal"],
        lambda fields, cells, summed: {
            **fields,
            "fit_by": "animal",
            "unit": fields["animal"],
            "session_date": "",
            "epoch": "",
            "n_days": int(cells.loc[summed, "session_date"].nunique()),
        },
        # each day's not-common rows (those of one cell), summed
        lambda cells: {
            c: int(cells.groupby("session_date", sort=False)[c].max().sum())
            for c in _NOT_COMMON
        },
    )


_NOT_COMMON = ("n_rows_not_common", "n_train_rows_not_common")


def _unit_gains(
    gains: pd.DataFrame,
    value: str,
    by: Sequence[str],
    head: Callable[[dict, pd.DataFrame, np.ndarray], dict],
    not_common: Callable[[pd.DataFrame], dict[str, int]],
) -> pd.DataFrame:
    """The pooled gain (:func:`_pooled`) of the cells of each comparison,
    settings and group of ``by`` (a day, an animal): each row ``head(fields,
    cells, summed)`` (the group's key columns ``fields``, its cells, the cells
    in the pooled sum) followed by the pooled columns, with the not-common
    counts ``not_common(cells)``."""
    if value not in VALUES:
        raise ValueError(f"value must be one of {list(VALUES)}: {value!r}")
    gains = gains.assign(_reason=_cell_reasons(gains, value))
    out = []
    for key, cells in gains.groupby([*_GROUP, *by], sort=False):
        fields = dict(zip([*_GROUP, *by], key, strict=True))
        summed = (
            np.isfinite(cells["gain_nats"].to_numpy(dtype=float))
            & (cells["why_no_gain"] == "").to_numpy()
        )
        out.append(
            {
                **head(fields, cells, summed),
                **_pooled(cells, value, not_common(cells), summed),
            }
        )
    return pd.DataFrame(out)


def _pooled(
    cells: pd.DataFrame,
    value: str,
    not_common: Mapping[str, int],
    summed: np.ndarray,
) -> dict:
    """The pooled gain of a set of cells, a day's (:func:`day_gains`) or an
    animal's (:func:`animal_gains`), with ``_reason`` from
    :func:`_cell_reasons` and ``summed`` the cells in the pooled sum (a finite
    ``gain_nats`` and no ``why_no_gain``): the columns of :func:`day_gains`
    from ``value`` on, the not-common counts ``not_common``."""
    has = cells["_reason"] == ""
    reasons = cells.loc[~has, "_reason"].tolist()
    x = cells.loc[has, value].to_numpy(dtype=float)
    nats = float(cells.loc[summed, "gain_nats"].sum())
    if value == "gain_nats":
        pooled = nats
    else:
        by = float(cells.loc[summed, VALUES[value]].sum())
        pooled = nats / by if by > 0 else np.nan
    found = sorted(set(reasons))
    return {
        "value": value,
        value: pooled if x.size else np.nan,
        "share_positive": float(np.mean(x > 0)) if x.size else np.nan,
        "n_cells": int(has.sum()),
        "n_cells_without_value": len(reasons),
        **{
            f"n_cells_{without_value_column(r).removeprefix('n_')}": reasons.count(r)
            for r in NO_GAIN_REASONS
        },
        "n_cells_in_sum_without_value": int((summed & ~has.to_numpy()).sum()),
        "n_events": float(cells.loc[summed, "n_events"].sum()),
        "held_out_s": float(cells.loc[summed, "held_out_s"].sum()),
        "n_rows": int(cells.loc[summed, "n_rows"].sum()),
        **{
            c: int(cells[c].sum())
            for c in (
                "n_session_folds",
                "n_session_folds_with_gain",
                "n_session_folds_without_gain",
            )
        },
        **not_common,
        "why_no_gain": ""
        if x.size
        else (found[0] if len(found) == 1 else GAIN_NOT_FINITE),
        **_region_pooled(cells),
    }


def _region_pooled(cells: pd.DataFrame) -> dict:
    """The cells' gain per held-out spike in each region (:data:`REGIONS`): the
    summed gain in nats there of the cells with a gain (a finite gain in
    nats there and no ``why_no_gain``), a cell with no held-out spike there
    among them, over their summed spikes there (NaN when that sum is 0);
    their summed gain in nats there, so that the two regions add up to the
    cells' gain in nats; their number and their spikes there; and the share
    above zero of the cells with a finite gain per spike there."""
    out = {}
    for r in REGIONS:
        x = cells[f"gain_per_spike{r}"].to_numpy(dtype=float)
        finite = np.isfinite(x)
        summed = (
            np.isfinite(cells[f"gain_nats{r}"].to_numpy(dtype=float))
            & (cells["why_no_gain"] == "").to_numpy()
        )
        nats = float(cells.loc[summed, f"gain_nats{r}"].sum())
        spikes = float(cells.loc[summed, f"n_events{r}"].sum())
        out |= {
            f"gain_per_spike{r}": nats / spikes if spikes > 0 else np.nan,
            f"gain_nats{r}": nats if summed.any() else np.nan,
            f"share_positive{r}": float(np.mean(x[finite] > 0))
            if finite.any()
            else np.nan,
            f"n_cells{r}": int(summed.sum()),
            f"n_events{r}": spikes,
        }
    return out


def gain_summary(
    gains: pd.DataFrame,
    *,
    value: str = "gain_per_spike",
    n_draws: int,
    seed: int,
) -> pd.DataFrame:
    """Each comparison's gain over the animals.

    The animals (:func:`animal_gains`, each animal's gain pooled over its
    cells of every day) are reduced by the shared summary
    (``series_comparison.gain_summary`` at the animal, as the rate and
    content series' held-out summaries: the mean over the animals with the
    plain t interval over them, ``shared_statistics.animal_mean_interval``;
    ``n_animals_positive`` the animals whose value is above zero, the
    animals without a value counted by reason), and the share of positive
    cells the same way (``share_positive_estimate``, ``share_positive_low``,
    ``share_positive_high``).

    Parameters
    ----------
    gains : pd.DataFrame
        :func:`heldout_gains`.
    value : {"gain_per_spike", "gain_per_second", "gain_nats"}
    n_draws, seed : int
        Recorded (``regression.units.unit_summary``); nothing is drawn at the
        animal unit.

    Returns
    -------
    pd.DataFrame
        One row per (comparison, settings): the shared summary's columns at
        ``fit_by`` ``"animal"`` (its ``n_units`` count animals; ``n_days``,
        ``n_sessions`` and ``day_p`` NaN), ``role``, ``base``, ``value``,
        the cells' counts summed over the animals, the share's summary, and
        the same summary of the animal's gain per held-out spike in each
        region (:data:`REGIONS`, :func:`animal_gains`), whatever ``value``:
        ``gain_per_spike_event_window_estimate``, ``..._low``, ``..._high``,
        ``..._n_animals_positive``, ``..._n_units`` (the animals with a value
        there), and the same ``gain_per_spike_outside_event_window_...``.
    """
    animals = animal_gains(gains, value)
    found = sc.gain_summary(
        animals, GAIN_COLUMNS, value=value, n_draws=n_draws, seed=seed
    )
    share = sc.gain_summary(
        animals, GAIN_COLUMNS, value="share_positive", n_draws=n_draws, seed=seed
    )
    keys = [c for c in _GROUP if c in found and c in share]
    share = share[[*keys, "estimate", "low", "high"]].rename(
        columns={c: f"share_positive_{c}" for c in ("estimate", "low", "high")}
    )
    found = found.merge(share, on=keys, how="left", validate="one_to_one")
    for r in REGIONS:
        region = sc.gain_summary(
            animals,
            GAIN_COLUMNS,
            value=f"gain_per_spike{r}",
            n_draws=n_draws,
            seed=seed,
        )
        parts = ("estimate", "low", "high", "n_animals_positive", "n_units")
        region = region[[*keys, *parts]].rename(
            columns={c: f"gain_per_spike{r}_{c}" for c in parts}
        )
        found = found.merge(region, on=keys, how="left", validate="one_to_one")
    labels = animals[[*keys, "role", "base", "fold_starts"]].drop_duplicates()
    missing = [c for c in ("role", "base", "fold_starts") if c not in found]
    if missing:
        found = found.merge(labels[[*keys, *missing]], on=keys, how="left")
    return found.assign(value=value)
