"""The shared regression fitter: arrays in, fits out.

It knows nothing of the task. It imports only the foundation,
``analysis.constants`` and ``analysis.shared_statistics``; any ``analysis``
package may import it.

- ``constants``: the fitter's numerical rules (convergence, step control,
  penalty bounds, the penalty search, the share of sessions without a fit).
- ``likelihoods``: Poisson with an offset, Bernoulli, Gaussian with a scale and
  the grouped softmax, each with its derivatives on the linear-predictor scale.
- ``newton``: the penalized Newton fit at fixed penalty strengths.
- ``reml``: the REML score of a fit at given penalty strengths, with exact
  derivatives, and its sum over the sessions (pooled).
- ``penalty_search``: the penalty strengths by REML, one per smooth term and
  shared by the sessions, from a grid start (``select_penalties``), with the
  sessions set aside and their refits.
- ``responses``: many responses on one shared design, each with its own
  coefficients and its own columns, and REML pooled over the responses.
- ``response_search``: the entry of the many-responses choice of penalties
  (``select_response_penalties``), above ``responses``, ``interleaved`` and
  ``per_response``, whose searches it runs.
- ``pspline``: the cubic B-spline basis on fixed, equally spaced knots, its
  second-order difference penalty and the sum-to-zero constraint.
- ``terms``: the model terms (the specifications a model is written with),
  the names of terms and coefficients and the columns a term reads.
- ``design``: the design the terms build on the pooled rows (bases,
  constraints, penalty blocks, the standardization, the copies of baselines
  and of per-day levels) and the design check.
- ``collinearity``: how well the other terms explain each term, on the
  information-weighted design (VIF, mgcv's concurvity).
- ``support``: the support rule of a simple term and the guard that a
  tested coefficient carries a penalty.
- ``sessions``: the fitting loop, one fit for each unit of the fit (a
  session, a recording day or an animal, ``fit_by``), with the row rule for
  an inactive level of a category and the handling of a fit without a
  finite maximum.
- ``calibration``: the declared log penalty of a per-session smooth, the one
  at which its median edf over the sessions is a target.
- ``record``: the fit-row record, one per unit of the fit with its
  sessions, and the causes of a fit not kept.
- ``contrasts``: linear functionals of a fit (range-mean curve contrasts and
  coefficient differences) with their exact variance.
- ``folds``: the one fold rule, five folds of whole trials balanced by
  destination well, long stays cut into pieces.
- ``bands``: simultaneous 95 % bands for a curve, one fit's and the
  animal-balanced curve's across sessions.
- ``units``: one estimate per unit of a fit, indexed by the unit's key, and
  its reduction by the rule of the unit (session, day or animal).
- ``runtime``: how the fitter's JAX runs: float64 for each call, the device
  guard, the float64 kernel guard and the log of traces. It imports JAX; the
  other modules do not.
- ``padding``: rows and groups padded to bucket sizes, with the weight that
  marks the real rows.
- ``validation``: ``reference_cases`` and ``mgcv_data_sets``, reference code
  for the checks (the fitter's seeded reference cases and the rule that
  compares them, and the synthetic data sets of the mgcv comparisons); nothing
  outside it imports them.

Submodules are imported by name; nothing is re-exported here.
"""
