"""The visit covariates of the rate series: one row per analyzed well visit.

:func:`visit_covariates` gives, for the analyzed visits of one session (the
visits with an in-visit bin of ``visit_design.visit_timebins``), four
covariates and two flags, each constant over the bins of its visit. The
series' names (:data:`SERIES_COLUMNS`) and the columns:

- ``value``: :data:`VALUE`, the pre-outcome Beta belief mean of the visited
  well (``qvals_table``), in probability.
- ``uncert``: :data:`UNCERTAINTY`, the variance of that same belief, in
  probability squared.
- ``trial``: :data:`TRIAL`, the visit's place among the session's port
  experiences (``experience_id``, 0 the initial one). Its one producer is
  ``visit_rate.outcome_columns``; this module only names it.
  ``qvals_table``'s ``trial_number_by_epoch`` is the same count plus a
  constant in each session (in some sessions the behavioral model's trials
  start above 0); it is kept beside, as a check.
- ``since_rule_change``: :data:`SINCE_RULE_CHANGE`, the trials since the
  reward rule (the contingency block) began, 0 at the block's first trial
  (``qvals_table``). In the session's first block no rule change is before
  the visit: the stored count runs from the model's trial 0, so where the
  model's trials start above 0 it starts there. :data:`AFTER_RULE_CHANGE`
  is 1 on the visits after the session's first real change (the count less
  than the trial number), 0 before it, missing where the count is.
- ``since_patch_switch``: :data:`SINCE_PATCH_SWITCH`, the port experiences
  since the animal entered the patch of the visited well, 0 at the first visit
  in the patch (:func:`visits_since_patch_entry`); in the session's first
  patch it counts from the session's first visit. It counts the visits after
  a switch only: no visit's value reads a later visit. Every port experience
  of the session is counted, also one with no analyzed bin.
  :data:`AFTER_PATCH_SWITCH` is 1 on the visits after the session's first
  patch switch, else 0.

How a model treats the visits before the first real change or switch (the
curve applies only after it, or from the session start) is a setting of the
model, not of this table.

**The qvals row of a visit.** ``qvals_table`` has one row per stop: the
behavioral-model trial that holds the stop's start. A visit's qvals row is
that of its stops' trial at the visited well (``chosen_arm`` equal to the
well's arm, ``WELL_ARMS``): a stop of the visit can lie in the next trial of
the model's clock (its trial boundary falls inside the visit). When no stop
of the visit has a qvals row, or none of their trials is at the visited well,
or two trials are, the qvals covariates of the visit are missing, with the
reason (``qvals_missing_reason``, :data:`MISSING_REASONS`). Nothing is
dropped: the visit keeps its row, the missing values are counted by
covariate and reason (``attrs["counts"]``), and the model decides
(``visit_rate``: the neutral value).

**This missingness depends on the outcome.** A visit with no qvals stop is
mostly the session's last analyzed visit (``session_final_visit``: its stops
start after the behavioral model's last trial ends), and those visits are
almost all omissions; the others are ``no_qvals_stop_elsewhere``. Each
visit's place from the session's end (:data:`VISITS_TO_SESSION_END`, the
analyzed visits after it) is kept. A model that left these visits out would
leave out omissions; the counts are given per animal.

``qvals_table`` is the only source of the model's values; nothing else is
joined to it. Its ``trial_reward`` is kept as ``qvals_trial_reward``, and the
visits where it disagrees with the port experience's ``is_reward`` are
counted (``n_reward_disagrees_with_qvals``).

**Timing.** Each covariate is known when the visit starts. ``value``,
``uncert`` and ``since_patch_switch`` are values of the visited well, known
after the choice (``Availability.POST_CHOICE``); ``trial`` and
``since_rule_change`` before it. On a bin inside the visit all of them may
enter (:func:`check_in_visit_timing`, ``assert_predictor_timing(...,
in_visit_bin=True)``), and so may ``reward_this_visit:value``. A post-outcome
column (``rpe_postoutcome``) is refused there.

**Scale.** The covariates are in their raw units. :func:`scale_reference`
gives each one's mean and SD over the analyzed visits by the project's rule
(``tables.standardization.attach_standardized``: pooled, population SD), so
that a slope per raw unit can be read per SD as well; no standardized column
is made for a model to fit.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from continuum_swr_replay.data_loaders.constants import WELL_ARMS
from continuum_swr_replay.tables.columns import require_columns
from continuum_swr_replay.tables.session_keys import SESSION_COLUMNS
from continuum_swr_replay.tables.standardization import Reference, attach_standardized

from ..behavior.covariates.history import prepare_port_experiences
from .covariate_timing import assert_predictor_timing

__all__ = [
    "AFTER_PATCH_SWITCH",
    "AFTER_RULE_CHANGE",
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
    "VISIT_COLUMNS",
    "VISIT_COVARIATES",
    "VISITS_TO_SESSION_END",
    "attach_visit_covariates",
    "check_in_visit_timing",
    "evidence_count",
    "missing_counts",
    "scale_reference",
    "visit_covariates",
    "visits_since_patch_entry",
]

#: The belief mean of the visited well before the outcome.
VALUE = "reward_belief_mean_chosen_arm_preoutcome"
#: The variance of that belief.
UNCERTAINTY = "reward_belief_variance_chosen_arm_preoutcome"
#: The visit's place among the session's port experiences (made by
#: ``visit_rate.outcome_columns``).
TRIAL = "visit_index"
#: The trials since the contingency block began (``qvals_table``).
SINCE_RULE_CHANGE = "trials_since_block_change"
#: The port experiences since the animal entered the present patch.
SINCE_PATCH_SWITCH = "visits_since_patch_entry"
#: 1 after the session's first real rule change, 0 before, missing with it.
AFTER_RULE_CHANGE = "after_first_rule_change"
#: 1 after the session's first patch switch, else 0.
AFTER_PATCH_SWITCH = "after_first_patch_switch"
#: The behavioral model's trial (``qvals_table``), kept as a check.
QVALS_TRIAL = "trial_number_by_epoch"
#: The analyzed visits of the session after this one.
VISITS_TO_SESSION_END = "analyzed_visits_to_session_end"

#: The series' name of each covariate -> its column.
SERIES_COLUMNS: dict[str, str] = {
    "value": VALUE,
    "uncert": UNCERTAINTY,
    "trial": TRIAL,
    "since_rule_change": SINCE_RULE_CHANGE,
    "since_patch_switch": SINCE_PATCH_SWITCH,
}
#: The covariates :func:`visit_covariates` gives.
VISIT_COVARIATES: tuple[str, ...] = (
    VALUE,
    UNCERTAINTY,
    SINCE_RULE_CHANGE,
    SINCE_PATCH_SWITCH,
)
#: The columns :func:`attach_visit_covariates` adds to the bins.
VISIT_COLUMNS: tuple[str, ...] = (
    *VISIT_COVARIATES,
    AFTER_RULE_CHANGE,
    AFTER_PATCH_SWITCH,
    "qvals_missing_reason",
)
#: The covariates read from ``qvals_table``.
QVALS_COVARIATES: tuple[str, ...] = (VALUE, UNCERTAINTY, SINCE_RULE_CHANGE)

#: Why a visit's qvals covariates are missing.
MISSING_REASONS: tuple[str, ...] = (
    "session_final_visit",
    "no_qvals_stop_elsewhere",
    "no_trial_at_the_well",
    "two_trials_at_the_well",
)

#: The support label of :func:`scale_reference`.
STANDARDIZATION_SUPPORT = "analyzed_well_visits"

_QVALS_COLUMNS = (
    "stop_id",
    QVALS_TRIAL,
    "chosen_arm",
    "trial_reward",
    *QVALS_COVARIATES,
)
_KEYS = [*SESSION_COLUMNS, "well_visit_id"]


def evidence_count(value: np.ndarray, variance: np.ndarray) -> np.ndarray:
    """The evidence count ``n`` of a Beta belief from its mean and variance:
    ``n = value (1 - value) / variance - 1`` (a Beta of mean ``m`` and
    ``alpha + beta = n`` has the variance ``m (1 - m) / (n + 1)``), so the
    uncertainty is ``value (1 - value) / (n + 1)`` (the lead's decision of
    2026-12-03). A missing value or variance gives NaN.

    Parameters
    ----------
    value, variance : np.ndarray, shape (n_rows,)
        The belief's mean (a probability) and variance.

    Returns
    -------
    np.ndarray, shape (n_rows,)

    Raises
    ------
    ValueError
        If a value is outside ``(0, 1)`` or a variance is not above 0, with
        the number of such rows.
    """
    value = np.asarray(value, dtype=float)
    variance = np.asarray(variance, dtype=float)
    bad_value = np.isfinite(value) & ((value <= 0) | (value >= 1))
    bad_variance = np.isfinite(variance) & (variance <= 0)
    if bad_value.any() or bad_variance.any():
        raise ValueError(
            f"an evidence count needs a value in (0, 1) and a variance above 0: "
            f"{int(bad_value.sum())} rows with a value outside, "
            f"{int(bad_variance.sum())} with a variance not above 0"
        )
    return value * (1.0 - value) / variance - 1.0


def visits_since_patch_entry(patch: np.ndarray) -> np.ndarray:
    """The visits since the animal entered the present patch, for each visit.

    Parameters
    ----------
    patch : np.ndarray, shape (n_visits,)
        The patch of each visit of a session, in time order.

    Returns
    -------
    np.ndarray of float, shape (n_visits,)
        0 at the first visit in a patch, then 1, 2, ... until the patch
        changes; the session's first patch counts from its first visit.
    """
    patch = np.asarray(patch)
    n = patch.size
    if n == 0:
        return np.empty(0)
    entry = np.r_[True, patch[1:] != patch[:-1]]
    start = np.maximum.accumulate(np.where(entry, np.arange(n), 0))
    return (np.arange(n) - start).astype(float)


def _after_first_switch(patch: np.ndarray) -> np.ndarray:
    """1 on the visits at or after the session's first patch switch."""
    patch = np.asarray(patch)
    switched = np.r_[False, patch[1:] != patch[:-1]]
    return np.maximum.accumulate(switched).astype(float)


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
        One row per visit of ``pairs``, in visit order: ``well_visit_id``, the
        qvals columns (NaN where missing), ``qvals_trial_reward``,
        ``qvals_missing_reason`` (None where present) and ``n_trials`` (the
        distinct trials of the visit's stops).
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
        [*QVALS_COVARIATES, "trial_reward"]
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
    last = np.arange(len(visits)) == len(visits) - 1
    final, elsewhere, none_at, two_at = MISSING_REASONS
    reasons = np.select(
        [(rows == 0) & last, rows == 0, at == 0, at > 1],
        [final, elsewhere, none_at, two_at],
        default="",
    )
    visits["qvals_missing_reason"] = np.where(reasons == "", None, reasons)
    first = at_well.drop_duplicates("well_visit_id").set_index("well_visit_id")
    keep = visits["qvals_missing_reason"].isna().to_numpy()
    for column, name in (
        (QVALS_TRIAL, QVALS_TRIAL),
        ("trial_reward", "qvals_trial_reward"),
        *((c, c) for c in QVALS_COVARIATES),
    ):
        values = visits["well_visit_id"].map(first[column]).to_numpy(dtype=float)
        values[~keep] = np.nan
        visits[name] = values
    return visits


def visit_covariates(
    bins: pd.DataFrame, port_experiences: pd.DataFrame, qvals: pd.DataFrame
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
        ``stop_id``, ``trial_number_by_epoch``, ``chosen_arm``,
        ``trial_reward`` and :data:`QVALS_COVARIATES`.

    Returns
    -------
    pd.DataFrame
        One row per analyzed visit, in visit order: the session columns,
        ``well_visit_id``, ``port``, ``patch``, :data:`VISIT_COVARIATES`,
        :data:`AFTER_RULE_CHANGE`, :data:`AFTER_PATCH_SWITCH`,
        :data:`QVALS_TRIAL`, ``qvals_trial_reward``, ``is_reward``,
        ``qvals_missing_reason``, ``n_qvals_trials`` (the distinct trials of
        the visit's stops) and :data:`VISITS_TO_SESSION_END`.
        ``attrs["counts"]``: ``n_visits``, ``missing_by_covariate``,
        ``qvals_missing_by_reason``, ``n_visits_with_stops_of_two_trials``,
        ``n_reward_disagrees_with_qvals``.

    Raises
    ------
    ValueError
        If the bins hold more than one session, a ``stop_id`` is twice in
        ``qvals``, a trial's qvals rows differ, or a bin's visit is not a
        port experience.
    """
    require_columns(bins, [*SESSION_COLUMNS, "stop_id", "well_visit_id"], "bins")
    key = _one_session(bins, "bins")
    require_columns(qvals, list(_QVALS_COLUMNS), "qvals")
    if qvals["stop_id"].duplicated().any():
        raise ValueError("qvals must hold one row per stop_id")
    experiences = prepare_port_experiences(port_experiences)
    port = experiences["port"].to_numpy(dtype=np.int64)
    patch = experiences["patch"].to_numpy(dtype=np.int64)

    in_visit = bins[bins["well_visit_id"].notna()]
    pairs = in_visit[["well_visit_id", "stop_id"]].drop_duplicates()
    pairs = pairs.astype({"well_visit_id": np.int64})
    if not pairs["well_visit_id"].between(0, len(experiences) - 1).all():
        raise ValueError("a bin's well_visit_id is not a port experience")
    out = _visit_trials(pairs, qvals, port)
    visit = out["well_visit_id"].to_numpy(dtype=np.int64)

    count, trial = out[SINCE_RULE_CHANGE].to_numpy(), out[QVALS_TRIAL].to_numpy()
    out[AFTER_RULE_CHANGE] = np.where(
        np.isnan(count), np.nan, (count < trial).astype(float)
    )
    out[SINCE_PATCH_SWITCH] = visits_since_patch_entry(patch)[visit]
    out[AFTER_PATCH_SWITCH] = _after_first_switch(patch)[visit]
    out["port"] = port[visit]
    out["patch"] = patch[visit]
    out["is_reward"] = experiences["is_reward"].to_numpy(dtype=bool)[visit]
    out[VISITS_TO_SESSION_END] = len(out) - 1 - np.arange(len(out))
    for column, value in zip(SESSION_COLUMNS, key, strict=True):
        out[column] = value
    out = out.rename(columns={"n_trials": "n_qvals_trials"})[
        [
            *_KEYS,
            "port",
            "patch",
            *VISIT_COVARIATES,
            AFTER_RULE_CHANGE,
            AFTER_PATCH_SWITCH,
            QVALS_TRIAL,
            "qvals_trial_reward",
            "is_reward",
            "qvals_missing_reason",
            "n_qvals_trials",
            VISITS_TO_SESSION_END,
        ]
    ]
    reasons = out["qvals_missing_reason"].dropna().value_counts()
    known = out["qvals_trial_reward"].notna()
    out.attrs["counts"] = {
        "n_visits": len(out),
        "missing_by_covariate": {
            column: int(out[column].isna().sum()) for column in VISIT_COVARIATES
        },
        "qvals_missing_by_reason": {str(k): int(v) for k, v in reasons.items()},
        "n_visits_with_stops_of_two_trials": int((out["n_qvals_trials"] > 1).sum()),
        "n_reward_disagrees_with_qvals": int(
            (
                out.loc[known, "qvals_trial_reward"].astype(bool)
                != out.loc[known, "is_reward"]
            ).sum()
        ),
    }
    return out


def attach_visit_covariates(
    bins: pd.DataFrame, covariates: pd.DataFrame
) -> pd.DataFrame:
    """The in-visit bins with their visit's columns (:data:`VISIT_COLUMNS`),
    one to one.

    Parameters
    ----------
    bins : pd.DataFrame
        In-visit bins (every ``well_visit_id`` present), of any sessions.
    covariates : pd.DataFrame
        :func:`visit_covariates`' rows (of the same sessions).

    Returns
    -------
    pd.DataFrame
        ``bins`` in its order, with :data:`VISIT_COLUMNS` added.

    Raises
    ------
    ValueError
        If a bin has no visit, ``covariates`` holds a visit twice, or a bin's
        visit has no row.
    """
    require_columns(bins, _KEYS, "bins")
    require_columns(covariates, [*_KEYS, *VISIT_COLUMNS], "covariates")
    if bins["well_visit_id"].isna().any():
        raise ValueError("the covariates are of a visit: in-visit bins only")
    if covariates.duplicated(_KEYS).any():
        raise ValueError("covariates must hold one row per visit")
    keys = bins[_KEYS].astype(str)
    right = covariates[[*_KEYS, *VISIT_COLUMNS]].copy()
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
    for column in VISIT_COLUMNS:
        out[column] = joined[column].to_numpy()
    return out


def missing_counts(visits: pd.DataFrame, by: str = "animal") -> pd.DataFrame:
    """The missing values of each covariate and the visits of each missing
    reason, by ``by`` and over all visits.

    Parameters
    ----------
    visits : pd.DataFrame
        :func:`visit_covariates`' rows of any sessions.
    by : str
        The column to count by.

    Returns
    -------
    pd.DataFrame
        Index the values of ``by`` and ``"all"``; columns ``n_visits``, one
        per covariate (its missing values) and one per reason of
        :data:`MISSING_REASONS`.
    """
    missing = visits[list(VISIT_COVARIATES)].isna().assign(n_visits=1)
    for reason in MISSING_REASONS:
        missing[reason] = (visits["qvals_missing_reason"] == reason).to_numpy()
    missing[by] = visits[by].to_numpy()
    table = missing.groupby(by).sum()
    table.loc["all"] = table.sum()
    return table[["n_visits", *VISIT_COVARIATES, *MISSING_REASONS]].astype(int)


def scale_reference(
    visits: pd.DataFrame, columns: Sequence[str] = VISIT_COVARIATES
) -> Reference:
    """Each covariate's mean and SD over the visits given, by the project's
    rule (``tables.standardization.attach_standardized``: pooled, population
    SD, missing values left out).

    Returns
    -------
    dict
        Column -> ``mean``, ``std``, ``support`` (:data:`STANDARDIZATION_SUPPORT`)
        and ``n_reference_rows``. A slope per raw unit times ``std`` is the
        slope per SD of these visits.
    """
    _, reference = attach_standardized(
        visits[list(columns)].copy(),
        list(columns),
        support_label=STANDARDIZATION_SUPPORT,
    )
    return reference


def check_in_visit_timing(predictors: Sequence[str]) -> None:
    """Refuse a predictor that is not known on every bin inside a well visit.

    ``covariate_timing.assert_predictor_timing(predictors, in_visit_bin=True)``:
    the values of the visited well and the outcome on the bin clock pass; a
    post-outcome or future-referencing column is refused.
    """
    assert_predictor_timing(list(predictors), in_visit_bin=True)
