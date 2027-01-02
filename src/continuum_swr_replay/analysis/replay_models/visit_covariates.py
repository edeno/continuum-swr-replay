"""The visit covariates of the rate and content series: one row per analyzed
well visit.

:func:`visit_covariates` gives, for the analyzed visits of one session (the
visits with an in-visit bin of ``visit_design.visit_timebins``), seven
covariates and four flags, each constant over the bins of its visit. The
series' names (:data:`SERIES_COLUMNS`) and the columns:

- ``value``: :data:`VALUE`, the pre-outcome Beta belief mean of the visited
  well (``qvals_table``), in probability.
- ``uncert``: :data:`UNCERTAINTY`, the variance of that same belief, in
  probability squared.
- ``trial``: :data:`TRIAL`, the visit's place among the session's port
  experiences (``experience_id``, 0 the initial one). Its one producer is
  ``series_form.outcome_columns``; this module only names it.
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
- ``until_patch_switch``: :data:`UNTIL_PATCH_SWITCH`, the port experiences
  until the animal leaves the patch of the visited well, 0 at the last visit
  in the patch (:func:`visits_until_patch_switch`); in the session's last
  patch, which no switch ends, it counts to the session's last visit.
  :data:`BEFORE_PATCH_SWITCH` is 1 on the visits of a stay that a switch
  ends, 0 in the session's last patch. The one covariate here that reads
  later visits: as the time until leaving, it describes and does not predict
  (the term that reads it is ``descriptive``).
- ``since_visit``: :data:`SINCE_WELL_VISIT`, the trials since the animal was
  last at the visited well, counted from the well's visit before the present
  one (:func:`trials_since_previous_visit`: 2 for the well visited just
  before, 3 when the animal goes back and forth between two wells).
  :data:`VISITED_BEFORE` is 1 where the session has such an earlier visit;
  where it has none, 0, and the count holds a stand-in (the port experiences
  so far plus one) that no model reads.
- ``rel_value``: :data:`RELATIVE_VALUE`, the value of leaving the patch less
  the value of staying, for the animal's NEXT choice
  (:func:`next_choice_relative_value`): the larger of the other two patches'
  mean beliefs less the belief about the other well of the visited patch, in
  probability, every belief from before this visit's outcome. The content
  series makes the same number from its event-arm rows
  (``content.design.relative_value``). ``qvals_table``'s
  ``relative_value_switch_minus_stay_preoutcome`` is that of the choice that
  brought the animal to this well, so it is not read.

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
(``rate.fit``: the neutral value).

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
``uncert``, ``since_patch_switch``, ``since_visit`` and ``rel_value`` read
which well the animal is at, known after the choice
(``Availability.POST_CHOICE``); ``trial`` and ``since_rule_change`` before
it. On a bin inside the visit all of them may
enter (``rate.visit_covariate_gate.check_in_visit_timing``,
``assert_predictor_timing(..., in_visit_bin=True)``), and so may
``reward_this_visit:value``. A post-outcome column (``rpe_postoutcome``) is
refused there.

**Scale.** The covariates are in their raw units.
``rate.visit_covariate_gate.scale_reference`` gives each one's mean and SD over the analyzed visits by the project's rule
(``tables.standardization.attach_standardized``: pooled, population SD), so
that a slope per raw unit can be read per SD as well; no standardized column
is made for a model to fit.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from continuum_swr_replay.columns import require_columns
from continuum_swr_replay.data_loaders.constants import (
    WELL_ARMS,
    WELL_PATCH_MAPPING,
    port_columns,
)
from continuum_swr_replay.tables.session_keys import SESSION_COLUMNS, one_session

from ..behavior.covariates.history import prepare_port_experiences

__all__ = [
    "AFTER_PATCH_SWITCH",
    "AFTER_RULE_CHANGE",
    "BEFORE_PATCH_SWITCH",
    "MISSING_REASONS",
    "PORT_BELIEFS",
    "PORT_VARIANCES",
    "attach_port_beliefs",
    "QVALS_COVARIATES",
    "QVALS_TRIAL",
    "RELATIVE_VALUE",
    "SERIES_COLUMNS",
    "SINCE_PATCH_SWITCH",
    "SINCE_RULE_CHANGE",
    "SINCE_WELL_VISIT",
    "TRIAL",
    "UNCERTAINTY",
    "UNTIL_PATCH_SWITCH",
    "VALUE",
    "VISITED_BEFORE",
    "VISIT_COLUMNS",
    "VISIT_COVARIATES",
    "VISITS_TO_SESSION_END",
    "attach_visit_covariates",
    "evidence_count",
    "next_choice_relative_value",
    "trials_since_previous_visit",
    "visit_covariates",
    "visits_since_patch_entry",
    "visits_until_patch_switch",
]

#: The belief mean of the visited well before the outcome.
VALUE = "reward_belief_mean_chosen_arm_preoutcome"
#: The variance of that belief.
UNCERTAINTY = "reward_belief_variance_chosen_arm_preoutcome"
#: The visit's place among the session's port experiences (made by
#: ``series_form.outcome_columns``).
TRIAL = "visit_index"
#: The trials since the contingency block began (``qvals_table``).
SINCE_RULE_CHANGE = "trials_since_block_change"
#: The port experiences since the animal entered the present patch.
SINCE_PATCH_SWITCH = "visits_since_patch_entry"
#: 1 after the session's first real rule change, 0 before, missing with it.
AFTER_RULE_CHANGE = "after_first_rule_change"
#: 1 after the session's first patch switch, else 0.
AFTER_PATCH_SWITCH = "after_first_patch_switch"
#: The port experiences until the animal leaves the present patch (it reads
#: the later visits).
UNTIL_PATCH_SWITCH = "visits_until_patch_switch"
#: 1 in a stay in a patch that a switch ends, 0 in the session's last patch.
BEFORE_PATCH_SWITCH = "before_a_patch_switch"
#: The trials since the visited well's visit before the present one
#: (:func:`trials_since_previous_visit`).
SINCE_WELL_VISIT = "trials_since_previous_visit_to_well"
#: 1 where the visited well was visited before in the session, else 0.
VISITED_BEFORE = "well_visited_before"
#: The value of leaving the patch less that of staying, for the next choice
#: (:func:`next_choice_relative_value`).
RELATIVE_VALUE = "relative_value_next_choice_preoutcome"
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
    "until_patch_switch": UNTIL_PATCH_SWITCH,
    "since_visit": SINCE_WELL_VISIT,
    "rel_value": RELATIVE_VALUE,
}
#: The covariates :func:`visit_covariates` gives.
VISIT_COVARIATES: tuple[str, ...] = (
    VALUE,
    UNCERTAINTY,
    SINCE_RULE_CHANGE,
    SINCE_PATCH_SWITCH,
    SINCE_WELL_VISIT,
    RELATIVE_VALUE,
)
#: The columns :func:`attach_visit_covariates` adds to the bins.
VISIT_COLUMNS: tuple[str, ...] = (
    *VISIT_COVARIATES,
    AFTER_RULE_CHANGE,
    AFTER_PATCH_SWITCH,
    UNTIL_PATCH_SWITCH,
    BEFORE_PATCH_SWITCH,
    VISITED_BEFORE,
    "qvals_missing_reason",
)
#: The covariates read from ``qvals_table``.
QVALS_COVARIATES: tuple[str, ...] = (VALUE, UNCERTAINTY, SINCE_RULE_CHANGE)
#: Each well's belief mean before the visit's outcome, in well order
#: (``qvals_table``): what :data:`RELATIVE_VALUE` is made of.
PORT_BELIEFS: tuple[str, ...] = tuple(port_columns("reward_belief_mean"))
#: Each well's belief variance, in the same order.
PORT_VARIANCES: tuple[str, ...] = tuple(port_columns("reward_belief_variance"))

#: Why a visit's qvals covariates are missing.
MISSING_REASONS: tuple[str, ...] = (
    "session_final_visit",
    "no_qvals_stop_elsewhere",
    "no_trial_at_the_well",
    "two_trials_at_the_well",
)

_QVALS_COLUMNS = (
    "stop_id",
    QVALS_TRIAL,
    "chosen_arm",
    "trial_reward",
    *QVALS_COVARIATES,
    *PORT_BELIEFS,
    *PORT_VARIANCES,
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


def next_choice_relative_value(beliefs: np.ndarray, well: np.ndarray) -> np.ndarray:
    """The value of leaving the patch less the value of staying, for the
    choice the animal makes next from ``well``.

    The value of leaving is the larger of the other two patches' mean beliefs
    (each the mean of its two wells'); the value of staying is the belief
    about the other well of the present patch. The present well's belief is
    not read: the animal cannot choose the well it is at.

    Parameters
    ----------
    beliefs : np.ndarray, shape (n_visits, n_wells)
        Each well's belief mean, in well order (``WELL_ARMS``).
    well : np.ndarray of int, shape (n_visits,)
        The well of each visit.

    Returns
    -------
    np.ndarray, shape (n_visits,)
        NaN where a belief it reads is missing.
    """
    beliefs = np.asarray(beliefs, dtype=float)
    well = np.asarray(well, dtype=np.int64)
    patch = np.array([WELL_PATCH_MAPPING[w] for w in WELL_ARMS])
    present = patch[well]
    other_well = (patch == present[:, None]) & (np.asarray(WELL_ARMS) != well[:, None])
    stay = beliefs[other_well]  # one well in each row, in row order
    means = np.stack(
        [
            np.where(present == p, -np.inf, beliefs[:, patch == p].mean(axis=1))
            for p in np.unique(patch)
        ],
        axis=1,
    )
    return means.max(axis=1) - stay


def trials_since_previous_visit(
    visit: np.ndarray, port: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """The trials since the visited well's visit before the present one.

    The one count of both series: the rate's visits and the content rows'
    current well read it. Counted as the event-arm table's
    ``visit_recency_trials`` counts the other arms' (the port experiences from
    that visit to the present one, plus one: 2 for the well visited just
    before the present visit).

    Parameters
    ----------
    visit : np.ndarray of int, shape (n_rows,)
        Each row's visit (its ``experience_id``).
    port : np.ndarray of int, shape (n_experiences,)
        Each port experience's well, in ``experience_id`` order.

    Returns
    -------
    trials : np.ndarray of float, shape (n_rows,)
        With no earlier visit to the well, the censored count: the port
        experiences so far plus one.
    never : np.ndarray of bool, shape (n_rows,)
        Whether the well has no earlier visit in the session.
    """
    port = pd.Series(np.asarray(port))
    index = pd.Series(np.arange(port.size, dtype=float))
    previous = index.groupby(port).shift(1).to_numpy()
    never = np.isnan(previous)
    trials = index.to_numpy() - np.where(never, -1.0, previous) + 1.0
    visit = np.asarray(visit, dtype=np.int64)
    return trials[visit], never[visit]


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


def visits_until_patch_switch(patch: np.ndarray) -> np.ndarray:
    """The visits until the animal leaves the present patch, for each visit:
    :func:`visits_since_patch_entry` of the visits in the reverse order.

    Parameters
    ----------
    patch : np.ndarray, shape (n_visits,)
        The patch of each visit of a session, in time order.

    Returns
    -------
    np.ndarray of float, shape (n_visits,)
        0 at the last visit in a patch, 1 at the one before it, ...; the
        session's last patch counts to its last visit.
    """
    return visits_since_patch_entry(np.asarray(patch)[::-1])[::-1]


def _before_last_switch(patch: np.ndarray) -> np.ndarray:
    """1 on the visits before the session's last patch switch."""
    return _after_first_switch(np.asarray(patch)[::-1])[::-1]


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
        qvals columns and :data:`RELATIVE_VALUE` (NaN where missing),
        ``qvals_trial_reward``,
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
        [*QVALS_COVARIATES, *PORT_BELIEFS, *PORT_VARIANCES, "trial_reward"]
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
        *((c, c) for c in (*QVALS_COVARIATES, *PORT_BELIEFS, *PORT_VARIANCES)),
    ):
        values = visits["well_visit_id"].map(first[column]).to_numpy(dtype=float)
        values[~keep] = np.nan
        visits[name] = values
    visit = visits["well_visit_id"].to_numpy(dtype=np.int64)
    beliefs = visits[list(PORT_BELIEFS)].to_numpy(dtype=float)
    visits[RELATIVE_VALUE] = next_choice_relative_value(beliefs, port[visit])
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
        ``trial_reward``, :data:`QVALS_COVARIATES`, :data:`PORT_BELIEFS` and
        :data:`PORT_VARIANCES`.

    Returns
    -------
    pd.DataFrame
        One row per analyzed visit, in visit order: the session columns,
        ``well_visit_id``, ``port``, ``patch``, :data:`VISIT_COVARIATES`,
        :data:`AFTER_RULE_CHANGE`, :data:`AFTER_PATCH_SWITCH`,
        :data:`UNTIL_PATCH_SWITCH`, :data:`BEFORE_PATCH_SWITCH`,
        :data:`VISITED_BEFORE`, :data:`QVALS_TRIAL`, ``qvals_trial_reward``,
        ``is_reward``, ``qvals_missing_reason``, ``n_qvals_trials`` (the distinct trials of
        the visit's stops), :data:`VISITS_TO_SESSION_END`, and each well's
        belief before the visit's outcome (:data:`PORT_BELIEFS`,
        :data:`PORT_VARIANCES`), which the content rows read
        (:func:`attach_port_beliefs`).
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
    key = one_session(
        bins[list(SESSION_COLUMNS)].astype(str), "bins", columns=SESSION_COLUMNS
    )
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
    out[UNTIL_PATCH_SWITCH] = visits_until_patch_switch(patch)[visit]
    out[BEFORE_PATCH_SWITCH] = _before_last_switch(patch)[visit]
    out[SINCE_WELL_VISIT], never = trials_since_previous_visit(visit, port)
    out[VISITED_BEFORE] = (~never).astype(float)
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
            UNTIL_PATCH_SWITCH,
            BEFORE_PATCH_SWITCH,
            VISITED_BEFORE,
            QVALS_TRIAL,
            "qvals_trial_reward",
            "is_reward",
            "qvals_missing_reason",
            "n_qvals_trials",
            VISITS_TO_SESSION_END,
            *PORT_BELIEFS,
            *PORT_VARIANCES,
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


def attach_port_beliefs(
    visits_of_rows: pd.DataFrame, well: np.ndarray, covariates: pd.DataFrame
) -> tuple[np.ndarray, np.ndarray]:
    """The belief about one well for each row, from its visit's row: the one
    source of a well's value and uncertainty, whichever stop of the visit an
    event is in.

    Parameters
    ----------
    visits_of_rows : pd.DataFrame, shape (n_rows, ...)
        The session columns and ``well_visit_id`` of each row.
    well : np.ndarray of int, shape (n_rows,)
        The well read on each row.
    covariates : pd.DataFrame
        :func:`visit_covariates`' rows (of the same sessions).

    Returns
    -------
    mean, variance : np.ndarray, shape (n_rows,)
        The belief before the visit's outcome; NaN where the visit has none.

    Raises
    ------
    ValueError
        If ``covariates`` holds a visit twice, or a row's visit has no row.
    """
    require_columns(covariates, [*_KEYS, *PORT_BELIEFS, *PORT_VARIANCES], "covariates")
    index = pd.MultiIndex.from_frame(covariates[_KEYS].astype(str))
    if not index.is_unique:
        raise ValueError("covariates must hold one row per visit")
    at = index.get_indexer(pd.MultiIndex.from_frame(visits_of_rows[_KEYS].astype(str)))
    if (at < 0).any():
        raise ValueError(
            f"{int((at < 0).sum())} row(s) have no covariate row for their visit"
        )
    well = np.asarray(well, dtype=np.int64)
    mean, variance = (
        covariates[list(columns)].to_numpy(dtype=float)[at, well]
        for columns in (PORT_BELIEFS, PORT_VARIANCES)
    )
    return mean, variance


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
