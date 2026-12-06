# The calibration of a penalty stops when one unit's fit fails at a trial penalty

**Status:** open, recorded 2026-11-26. The rate model that met it no longer calibrates its
penalties: since the convention's thirty-second round (2026-11-29) every curve of the rate
series has its penalty chosen by REML in each unit's fit, and the rate model's calibration
code is removed. It stays open for the other users of the calibration.
**Affects:** the declared-penalty calibration (`analysis/regression/calibration.py`,
`log_penalty_for_edf`), which `scripts/checks/time_regression_fitter.py` and
`analysis/regression/validation/reference_cases.py` call.

## What

`log_penalty_for_edf` searches by bisection for the log penalty at which a smooth's median edf
over the units of the fit is the target. At each trial penalty it fits every unit through
`sessions.fit_sessions`. When a unit's FIRST fit ends neither converged nor with no finite
maximum (for example "step limit reached"), `sessions.py`, `_Session.fit`, raises
`NumericalFitFailure` (a `UnitFitRefused`, a `ValueError`; the message is
"<unit>: at its first fit its fit ended as step limit reached, a numerical failure"). Nothing in `calibration.py` catches it (it passes through `_term_edf` and the
search's `at`), so the whole calibration stops. A unit whose fit is tried and not kept, or in
which the term is left out, has an edf of NaN and drops out of the median; a unit whose first
fit fails does not drop out: it stops the search.

## Where it was seen

The numbers below are simulation numbers on synthetic rows (no real table was read), all
measured with the rate model's form before the thirty-second round (an arrival curve for each
last outcome at a declared penalty).

- On a synthetic cohort whose visits after an omission lasted 0.5 to 8 s (5 animals of 4 days
  of 2 sessions, 100 visits and 200 expected events a session), the rate model's curve after
  an omission, at the day and at the animal unit, with targets above the edf at a log penalty
  of -2.5: the bisection tried -6.25, where the curve has no row beyond the longest visit
  after an omission, and a unit's first fit ended at the step limit (2026-11-26).
- On the cohort shape of that time (visits after an omission of 0.5 to 12 s), the review
  reproduced it for one day unit (2 sessions of 100 visits, 200 expected events each) of one
  seed of three at a log penalty of -6.25 for the curve after an omission: the centering was
  not its cause.
- On the first validation's synthetic cohort the search reached every target (2026-11-26).

The review's script is `steplimit_check.py` (scratch, `scratchpad/rate_fix_review/`, not in the
repository); the rate model's code it called is removed.

## What is not decided

- How a unit whose fit fails at a trial penalty should count in the median: left out (as a
  fit not kept is), counted as out of reach on that side of the bracket, or a stop as today.
- Whether the search's lower bound (`LOG_PENALTY_BOUNDS`, -10) should move for these curves, or
  the search should start from a bracket known to fit.
- Nothing in `calibration.py` is changed until a user of it needs them settled.
