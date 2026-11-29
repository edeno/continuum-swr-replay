"""The visit covariates of the rate series: one row per analyzed well visit.

:func:`visit_covariates` gives, for the analyzed visits of one session (the
visits with an in-visit bin of ``visit_design.visit_timebins``), five
covariates, each constant over the bins of its visit. The series' names
(:data:`SERIES_COLUMNS`) and the columns:

- ``value``: :data:`VALUE`, the pre-outcome Beta belief mean of the visited
  well (``qvals_table``).
- ``uncert``: :data:`UNCERTAINTY`, the variance of that same belief.
- ``trial``: :data:`TRIAL`, the visit's place among the session's port
  experiences (``experience_id``, 0 the initial one). It is defined for every
  visit. ``qvals_table``'s ``trial_number_by_epoch`` is the same count plus a
  constant in each session (the trials of the behavioral model can start at
  1 to 4), and it is missing on the visits with no qvals row; it is kept
  beside, as a check.
- ``since_rule_change``: :data:`SINCE_RULE_CHANGE`, the trials since the
  reward rule (the contingency block) began, 0 at the block's first trial.
  The session's first block has no change before it: its count is from the
  session's first trial (the stored column), or missing (``first_block``).
- ``since_patch_switch``: :data:`SINCE_PATCH_SWITCH`, the port experiences
  since the animal entered the patch of the visited well, 0 at the first visit
  in the patch (:func:`visits_since_patch_entry`). It counts the visits after
  a switch only: no visit's value reads a later visit. The session's first
  patch has no switch before it: its count is from the session's first visit,
  or missing (``first_patch``). Every port experience of the session is
  counted, also one with no analyzed bin.

**The qvals row of a visit.** ``qvals_table`` has one row per stop: the
behavioral-model trial that holds the stop's start. A visit's qvals row is
that of its stops' trial at the visited well (``chosen_arm`` equal to the
well's arm, ``WELL_ARMS``): a stop of the visit can lie in the next trial of
the model's clock (its trial boundary falls inside the visit). When no stop of
the visit has a qvals row, or none of their trials is at the visited well, or
two trials are, the qvals covariates of the visit are missing, with the reason
(``qvals_missing_reason``). Nothing is dropped: the visit keeps its row, the
missing values are counted by covariate (``attrs["counts"]``), and the cohort
step of a model decides. ``qvals_table`` is the only source of the model's
values; nothing else is joined to it.

**Timing.** Each covariate is known when the visit starts. ``value``,
``uncert`` and ``since_patch_switch`` are values of the visited well, known
after the choice (``Availability.POST_CHOICE``); ``trial`` and
``since_rule_change`` before it. On a bin inside the visit all five may enter
(:func:`check_in_visit_timing`, ``assert_predictor_timing(...,
after_choice=True)``), and so may ``reward_this_visit:value``, the outcome
from the pump onset times the value. A post-outcome column
(``rpe_postoutcome``) is refused there.

**Scale.** The covariates are given in their raw units: probability,
probability squared, port experiences, trials, port experiences.
:func:`standardize_visit_covariates` adds what the project's rule gives
(``tables.standardization.attach_standardized``: ``(x - mean) / SD`` over
the analyzed visits pooled, population SD); which scale a slope is read on is
not chosen here.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from continuum_swr_replay.data_loaders.constants import WELL_ARMS
from continuum_swr_replay.tables.columns import require_columns
from continuum_swr_replay.tables.session_keys import SESSION_COLUMNS
from continuum_swr_replay.tables.standardization import Reference, attach_standardized

from ...behavior.covariates.history._common import _prepare_port_experiences
from ..covariate_timing import assert_predictor_timing

__all__ = [
    "FIRST_SEGMENT_RULES",
    "MISSING_REASONS",
    "QVALS_COVARIATES",
    "QVALS_TRIAL",
    "SERIES_COLUMNS",
    "SINCE_PATCH_SWITCH",
    "SINCE_RULE_CHANGE",
    "STANDARDIZATION_SUPPORT",
    "TRIAL",
    "UNCERTAINTY",
    "VALUE",
    "VISIT_COVARIATES",
    "attach_visit_covariates",
    "check_in_visit_timing",
    "missing_counts",
    "standardize_visit_covariates",
    "visit_covariates",
    "visits_since_patch_entry",
]

#: The belief mean of the visited well before the outcome.
VALUE = "reward_belief_mean_chosen_arm_preoutcome"
#: The variance of that belief.
UNCERTAINTY = "reward_belief_variance_chosen_arm_preoutcome"
#: The visit's place among the session's port experiences.
TRIAL = "visit_index"
#: The trials since the contingency block began (``qvals_table``).
SINCE_RULE_CHANGE = "trials_since_block_change"
#: The port experiences since the animal entered the present patch.
SINCE_PATCH_SWITCH = "visits_since_patch_entry"
#: The behavioral model's trial (``qvals_table``), kept as a check.
QVALS_TRIAL = "trial_number_by_epoch"

#: The series' name of each covariate -> its column.
SERIES_COLUMNS: dict[str, str] = {
    "value": VALUE,
    "uncert": UNCERTAINTY,
    "trial": TRIAL,
    "since_rule_change": SINCE_RULE_CHANGE,
    "since_patch_switch": SINCE_PATCH_SWITCH,
}
#: The covariate columns, in the order of :data:`SERIES_COLUMNS`.
VISIT_COVARIATES: tuple[str, ...] = tuple(SERIES_COLUMNS.values())
#: The covariates read from ``qvals_table``.
QVALS_COVARIATES: tuple[str, ...] = (VALUE, UNCERTAINTY, SINCE_RULE_CHANGE)

#: How the session's first block (``first_block``) and first patch
#: (``first_patch``) are counted: from the session's start (the default; no
#: visit is missing for it), or missing.
FIRST_SEGMENT_RULES: tuple[str, ...] = ("since_session_start", "missing")

#: Why a visit's qvals covariates are missing.
MISSING_REASONS: tuple[str, ...] = (
    "no_qvals_stop",
    "no_trial_at_the_well",
    "two_trials_at_the_well",
)

#: The support label of :func:`standardize_visit_covariates`' reference.
STANDARDIZATION_SUPPORT = "analyzed_well_visits"

_QVALS_COLUMNS = ("stop_id", QVALS_TRIAL, "chosen_arm", *QVALS_COVARIATES)
_KEYS = [*SESSION_COLUMNS, "well_visit_id"]


def _rule(name: str, value: str) -> str:
    if value not in FIRST_SEGMENT_RULES:
        raise ValueError(f"{name} must be one of {FIRST_SEGMENT_RULES}: {value!r}")
    return value


def visits_since_patch_entry(
    patch: np.ndarray, *, first_patch: str = "since_session_start"
) -> np.ndarray:
    """The visits since the animal entered the present patch, for each visit.

    Parameters
    ----------
    patch : np.ndarray, shape (n_visits,)
        The patch of each visit of a session, in time order.
    first_patch : {"since_session_start", "missing"}
        The visits of the session's first patch (no switch before them):
        counted from the session's first visit, or NaN.

    Returns
    -------
    np.ndarray of float, shape (n_visits,)
        0 at the first visit in a patch, then 1, 2, ... until the patch
        changes.
    """
    _rule("first_patch", first_patch)
    patch = np.asarray(patch)
    n = patch.size
    if n == 0:
        return np.empty(0)
    entry = np.r_[True, patch[1:] != patch[:-1]]
    start = np.maximum.accumulate(np.where(entry, np.arange(n), 0))
    out = (np.arange(n) - start).astype(float)
    if first_patch == "missing":
        out[start == 0] = np.nan
    return out


def _one_session(frame: pd.DataFrame, name: str) -> tuple:
    require_columns(frame, list(SESSION_COLUMNS), name)
    sessions = frame[list(SESSION_COLUMNS)].astype(str).drop_duplicates()
    if len(sessions) != 1:
        raise ValueError(
            f"{name} must hold the rows of one session; it holds {len(sessions)}"
        )
    return tuple(sessions.iloc[0])


def _visit_trials(
    pairs: pd.DataFrame, qvals: pd.DataFrame, port: np.ndarray
) -> pd.DataFrame:
    """Each visit's qvals row (module docstring), or the reason it has none.

    Parameters
    ----------
    pairs : pd.DataFrame
        ``well_visit_id`` and ``stop_id``: each stop of each analyzed visit.
    qvals : pd.DataFrame
        ``qvals_table`` rows (unique ``stop_id``).
    port : np.ndarray of int, shape (n_experiences,)
        The well of each port experience.

    Returns
    -------
    pd.DataFrame
        One row per visit of ``pairs``: ``well_visit_id``, the qvals columns
        (NaN where missing), ``qvals_missing_reason`` (None where present),
        and ``n_trials`` (the distinct trials of the visit's stops).
    """
    joined = pairs.merge(
        qvals[list(_QVALS_COLUMNS)], on="stop_id", how="left", validate="many_to_one"
    )
    joined["at_the_well"] = (
        joined["chosen_arm"].to_numpy(dtype=float)
        == np.asarray(WELL_ARMS, dtype=float)[
            port[joined["well_visit_id"].to_numpy(dtype=np.int64)]
        ]
    )
    at_well = joined[joined["at_the_well"]]
    # A trial's values are broadcast to its stops: they must agree.
    spread = at_well.groupby(["well_visit_id", QVALS_TRIAL])[
        list(QVALS_COVARIATES)
    ].nunique(dropna=False)
    if (spread > 1).any().any():
        raise ValueError(
            "the qvals rows of one trial differ in a covariate; qvals_table "
            "broadcasts one trial's values to its stops"
        )
    visits = pd.DataFrame({"well_visit_id": np.unique(pairs["well_visit_id"])})
    n_rows = joined.groupby("well_visit_id")[QVALS_TRIAL].count()
    n_trials = joined.groupby("well_visit_id")[QVALS_TRIAL].nunique()
    n_at_well = at_well.groupby("well_visit_id")[QVALS_TRIAL].nunique()
    visits["n_trials"] = visits["well_visit_id"].map(n_trials).fillna(0).astype(int)
    rows = visits["well_visit_id"].map(n_rows).fillna(0).to_numpy()
    at = visits["well_visit_id"].map(n_at_well).fillna(0).to_numpy()
    no_row, none_at, two_at = MISSING_REASONS
    visits["qvals_missing_reason"] = [
        no_row if r == 0 else none_at if a == 0 else two_at if a > 1 else None
        for r, a in zip(rows, at, strict=True)
    ]
    first = at_well.drop_duplicates("well_visit_id").set_index("well_visit_id")
    keep = visits["qvals_missing_reason"].isna().to_numpy()
    for column in (QVALS_TRIAL, *QVALS_COVARIATES):
        values = visits["well_visit_id"].map(first[column]).to_numpy(dtype=float)
        values[~keep] = np.nan
        visits[column] = values
    return visits


def visit_covariates(
    bins: pd.DataFrame,
    port_experiences: pd.DataFrame,
    qvals: pd.DataFrame,
    *,
    first_block: str = "since_session_start",
    first_patch: str = "since_session_start",
) -> pd.DataFrame:
    """The covariates of the analyzed visits of one session (module docstring).

    Parameters
    ----------
    bins : pd.DataFrame
        One session's bins (``visit_design.visit_timebins``, after the
        cohort's selection): the session columns, ``stop_id`` and
        ``well_visit_id``. A visit is analyzed when it has a bin; bins
        outside every visit (``well_visit_id`` missing) are not read.
    port_experiences : pd.DataFrame
        The session's port experiences (``visit_timebins`` reads the same).
    qvals : pd.DataFrame
        ``qvals_table`` (rows of any session; unique ``stop_id``) with
        ``stop_id``, ``trial_number_by_epoch``, ``chosen_arm`` and
        :data:`QVALS_COVARIATES`.
    first_block, first_patch : {"since_session_start", "missing"}
        How the session's first contingency block and first patch are
        counted (:data:`FIRST_SEGMENT_RULES`).

    Returns
    -------
    pd.DataFrame
        One row per analyzed visit, in visit order: the session columns,
        ``well_visit_id``, ``port``, ``patch``, :data:`VISIT_COVARIATES`, :data:`QVALS_TRIAL`,
        ``qvals_missing_reason`` and ``n_qvals_trials`` (the distinct trials
        of the visit's stops). ``attrs["counts"]``: ``n_visits``,
        ``missing_by_covariate``, ``qvals_missing_by_reason``,
        ``n_visits_with_stops_of_two_trials``, ``first_block`` and
        ``first_patch``.

    Raises
    ------
    ValueError
        If the bins hold more than one session, a ``stop_id`` is twice in
        ``qvals``, a trial's qvals rows differ, a bin's visit is not a port
        experience, or a rule is unknown.
    """
    _rule("first_block", first_block)
    _rule("first_patch", first_patch)
    require_columns(bins, [*SESSION_COLUMNS, "stop_id", "well_visit_id"], "bins")
    key = _one_session(bins, "bins")
    require_columns(qvals, list(_QVALS_COLUMNS), "qvals")
    if qvals["stop_id"].duplicated().any():
        raise ValueError("qvals must hold one row per stop_id")
    experiences = _prepare_port_experiences(port_experiences)
    port = experiences["port"].to_numpy(dtype=np.int64)

    in_visit = bins[bins["well_visit_id"].notna()]
    pairs = in_visit[["well_visit_id", "stop_id"]].drop_duplicates()
    pairs = pairs.astype({"well_visit_id": np.int64})
    if not pairs["well_visit_id"].between(0, len(experiences) - 1).all():
        raise ValueError("a bin's well_visit_id is not a port experience")
    out = _visit_trials(pairs, qvals, port)
    visit = out["well_visit_id"].to_numpy(dtype=np.int64)

    if first_block == "missing":
        # The first block's count runs from the session's trial 0.
        first = out[SINCE_RULE_CHANGE].to_numpy() == out[QVALS_TRIAL].to_numpy()
        out.loc[first, SINCE_RULE_CHANGE] = np.nan
    out[TRIAL] = visit.astype(float)
    since_entry = visits_since_patch_entry(
        experiences["patch"].to_numpy(), first_patch=first_patch
    )
    out[SINCE_PATCH_SWITCH] = since_entry[visit]
    out["port"] = port[visit]
    out["patch"] = experiences["patch"].to_numpy(dtype=np.int64)[visit]
    for column, value in zip(SESSION_COLUMNS, key, strict=True):
        out[column] = value
    out = out.rename(columns={"n_trials": "n_qvals_trials"})[
        [
            *_KEYS,
            "port",
            "patch",
            *VISIT_COVARIATES,
            QVALS_TRIAL,
            "qvals_missing_reason",
            "n_qvals_trials",
        ]
    ]
    reasons = out["qvals_missing_reason"].dropna().value_counts()
    out.attrs["counts"] = {
        "n_visits": len(out),
        "missing_by_covariate": {
            column: int(out[column].isna().sum()) for column in VISIT_COVARIATES
        },
        "qvals_missing_by_reason": {str(k): int(v) for k, v in reasons.items()},
        "n_visits_with_stops_of_two_trials": int((out["n_qvals_trials"] > 1).sum()),
        "first_block": first_block,
        "first_patch": first_patch,
    }
    return out


def attach_visit_covariates(
    bins: pd.DataFrame, covariates: pd.DataFrame
) -> pd.DataFrame:
    """The in-visit bins with their visit's covariates, one to one.

    Parameters
    ----------
    bins : pd.DataFrame
        In-visit bins (every ``well_visit_id`` present), of any sessions.
    covariates : pd.DataFrame
        :func:`visit_covariates`' rows (of the same sessions).

    Returns
    -------
    pd.DataFrame
        ``bins`` in its order, with :data:`VISIT_COVARIATES` added.

    Raises
    ------
    ValueError
        If a bin has no visit, ``covariates`` holds a visit twice, or a bin's
        visit has no row.
    """
    require_columns(bins, _KEYS, "bins")
    require_columns(covariates, [*_KEYS, *VISIT_COVARIATES], "covariates")
    if bins["well_visit_id"].isna().any():
        raise ValueError("the covariates are of a visit: in-visit bins only")
    if covariates.duplicated(_KEYS).any():
        raise ValueError("covariates must hold one row per visit")
    keys = bins[_KEYS].astype(str)
    right = covariates[[*_KEYS, *VISIT_COVARIATES]].copy()
    right[_KEYS] = right[_KEYS].astype(str)
    right["_matched"] = True
    joined = keys.merge(right, on=_KEYS, how="left", validate="many_to_one")
    if len(joined) != len(bins):
        raise ValueError("the join changed the number of bins")
    unmatched = ~joined["_matched"].eq(True).to_numpy()
    if unmatched.any():
        raise ValueError(
            f"{int(unmatched.sum())} bin(s) have no covariate row for their visit"
        )
    out = bins.copy()
    for column in VISIT_COVARIATES:
        out[column] = joined[column].to_numpy()
    return out


def missing_counts(visits: pd.DataFrame, by: str = "animal") -> pd.DataFrame:
    """The missing values of each covariate, by ``by`` and over all visits.

    Parameters
    ----------
    visits : pd.DataFrame
        :func:`visit_covariates`' rows of any sessions.
    by : str
        The column to count by.

    Returns
    -------
    pd.DataFrame
        Index the values of ``by`` and ``"all"``; columns ``n_visits`` and
        one per covariate (its missing values).
    """
    missing = visits[list(VISIT_COVARIATES)].isna().assign(n_visits=1)
    missing[by] = visits[by].to_numpy()
    table = missing.groupby(by).sum()
    table.loc["all"] = table.sum()
    return table[["n_visits", *VISIT_COVARIATES]].astype(int)


def standardize_visit_covariates(
    visits: pd.DataFrame, columns: Sequence[str] = VISIT_COVARIATES
) -> tuple[pd.DataFrame, Reference]:
    """The covariates with ``<column>_z`` added by the project's rule.

    ``tables.standardization.attach_standardized`` over the visits given
    (pooled; population SD; missing values left out of the moments). The raw
    columns are kept.

    Returns
    -------
    visits : pd.DataFrame
        A copy with the ``_z`` columns.
    reference : dict
        Column -> ``mean``, ``std``, ``support`` (:data:`STANDARDIZATION_SUPPORT`)
        and ``n_reference_rows``.
    """
    return attach_standardized(
        visits.copy(), list(columns), support_label=STANDARDIZATION_SUPPORT
    )


def check_in_visit_timing(predictors: Sequence[str]) -> None:
    """Refuse a predictor that is not known on every bin inside a well visit.

    ``covariate_timing.assert_predictor_timing(predictors, after_choice=True)``:
    the values of the visited well pass; a post-outcome or future-referencing
    column is refused.
    """
    assert_predictor_timing(list(predictors), after_choice=True)
