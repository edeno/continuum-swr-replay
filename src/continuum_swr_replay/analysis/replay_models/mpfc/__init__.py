"""The mPFC series: one Poisson model per medial-prefrontal cell and recording day.

The modules, by role (the same names as the rate and content series'):

- ``rows``: a recording day's rows, cells, spike counts and event sets.
- ``models``: the axes and bases, the terms and the table of models.
- ``design``: a day made ready and its design for one model.
- ``fit``: the fit of a day and model, over the day's cells.
- ``readings``: what is read from one fit (curves, bands, simple values).
- ``summaries``: the readings over cells, days and animals.
- ``comparison``: the held-out comparison on blocks of visits.
- ``checks``: the goodness-of-fit checks of one fit.
- ``simulation``: spikes drawn from a planted truth.
- ``io``: the stored fits and the reading tables.
- ``run_reader``: the one reader of a run and its held-out stage (Figure 7
  and the mpfc summary).
- ``family``, ``stages``: the series' family and stages on the shared runner.
- ``plain_responses``, ``event_rasters``, ``example_cells``: the observed
  responses with nothing fitted, and the rasters and example cells of Figure 7.
- ``validation``: synthetic recording days for the tests and the checks.

``docs/mpfc_series.md`` describes the series.
"""
