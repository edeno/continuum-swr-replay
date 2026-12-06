"""The Part 3 replay models: the rate, content and mPFC series and what they share.

The last of three packages in data-flow order: ``behavior`` ->
``event_tables`` -> ``replay_models``. It reads the tables ``event_tables``
builds and the covariates ``behavior`` defines; neither imports it.

Subpackages (``rate``, ``content`` and ``mpfc`` import none of one another):

- ``rate``: the event-rate series over the well visits, its statistics and
  simulation, its point-process and history checks, and the plain rates.
- ``content``: the content series, which arms the events represent, and the
  plain shares.
- ``mpfc``: the mPFC series.
- ``families``: imports the three families' modules, so that a script that
  imports it knows every family; the one place that imports all three, and
  no module of the package imports it.

Modules shared by the subpackages (none of them imports a subpackage):

- ``series_form``, ``series_readings``, ``series_comparison``: the form the
  series share, their readings and their held-out comparison.
- ``series_io``, ``series_run_reader``, ``series_runner``: a stored fit of a
  series, the one reader of a series run, and the runner's plan and stages
  that every family shares.
- ``visit_design``, ``visit_covariates``, ``visit_influence``: the in-visit
  time bins, the visit covariates and the influence of a visit.
- ``visit_tables``, ``visit_cohort``, ``content_cohort``: the series' input
  tables under the data root, one session's in-visit rows of one kind, and
  the content series' rows (one per event and track arm).
- ``covariate_timing``: the pre/post-outcome timing check.
- ``declared_tests``: the kinds of event a reading is tested for (SWR, No SWR)
  and the name of their difference.
- ``fit_by``: the units every model is fitted at.

The older behavior model families (content ladders and contrasts, choice,
stay/leave, coupling, the stop statistics) and their shared machinery were
retired on 2026-12-05 (``docs/history/2026-12-retired-model-families.md``).

The package ``__init__`` imports nothing.
"""
