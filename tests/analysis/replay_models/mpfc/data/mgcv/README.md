# mgcv reference fits of the mPFC series (simulation)

`mgcv_fits.json`: mgcv's fits of the synthetic recording day of
`scripts/checks/compare_mpfc_series_to_mgcv.py` (the day is `make_day` of
`analysis/replay_models/mpfc/validation/mgcv_comparison.py`, seed `SEED`; no real
data), one entry per job:

- `fixed`: each cell and model at given log penalties (`log_penalty`, by block name;
  mgcv's `sp` from them through `sp = exp(rho) tr(S) / tr(S_mgcv)`): each curve and its
  standard error on the readings' grids (`curves`, from `Vp`), the parametric
  coefficients and their standard errors, the deviance, the linear predictor on every
  50th row (`linear_predictor_rows`), the edf per smooth and the REML score
  (`gcv.ubre`, which keeps `sum(log y!)`);
- `reml`: each cell alone, mgcv's REML search (`sp`, `trace_S`, edf, score, curves);
- `score`: the REML score at fixed `sp` on lines through the pooled log penalties;
- `pooled`: the cells' rows stacked, each cell with its own copy of every term, the
  copies of one term sharing one `sp` through `id`: mgcv's pooled REML choice (`sp`,
  `trace_S`, every copy's `S_scale`, edf and curve, and the summed score).

`kernel_pairs` counts the (row, event) pairs of each kernel as the R script built them
from the events; `n_rows` and `y_sums` let the test check that it rebuilt the same day.
How each term is written in mgcv is in the header of
`scripts/checks/compare_mpfc_series_to_mgcv.R`.

`tests/analysis/replay_models/mpfc/test_mpfc_mgcv.py` rebuilds the day, fits it with
the shared fitter and compares; it does not need R. Made with R 4.5.3 and mgcv 1.9-4
(the `csr-mgcv` conda environment), from the repository root:

```bash
PYTHONPATH=src:. python scripts/checks/compare_mpfc_series_to_mgcv.py
```
