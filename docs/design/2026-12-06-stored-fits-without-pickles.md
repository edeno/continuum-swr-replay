# Stored fits without pickles (design; rate and content implemented)

Status: design (approved by the lead on 2026-12-06). Stage 1 (each unit's
design built again with the stored constraints, and checked) is implemented.
Stage 2 (the store of the rate and content series, on branch
`stored-format-stage2`, 2026-12-07) is implemented: see "Implemented in stage
2" at the end of "What changes in code". The mPFC series' part is not. The
loader of the old pickles (`runs/stored_objects.py`) and its tests were deleted
on 2026-12-14 (see "Migration"): the names of them below are history.

The rate, content and mPFC series store their cohorts and fits as pickles. The
lead wants no pickles at the next refit, and asked whether parquet is a good
option. This document says what is stored today, why pickles are a problem here,
and what to store in their place. It changes no code. It quotes no result of the
paper. Sizes were measured on 2026-12-06 with `ls` (apparent bytes) and `du`
(bytes on disk; the data file system compresses) on the three pinned draft runs
(`pinned_runs.py`: `RATE_SERIES_RUN`, `CONTENT_SERIES_RUN`, `MPFC_SERIES_RUN`).

## What is stored today

Each run folder is `Processed-Data/replay_content/models_<series>_series/<run>/`.
The writers are `runs/series_pieces.py:write_pickle` (a cohort, an mPFC held-out
full fit, the rate simulation's events), `analysis/replay_models/series_io.py:save_fit`
(rate and content fits: a header pickle, then the fit pickle) and
`analysis/replay_models/mpfc/io.py:save_day_fit` (mPFC fits, the same two
pickles). Each fit also gets `<stem>.records.jsonl` and `<stem>.provenance.json`
beside it. No code reads the `.records.jsonl` files; they are for people.

| Object | Stage and file | Fields, by kind | Who reads it |
|---|---|---|---|
| Rate cohort: dict of `cohort` (session key -> `visit_cohort.CohortRows`), `rooms`, `durations` | `cohort`, `cohorts/<animal>__{swr,no_swr,kind}.pkl` | tables: `CohortRows.rows`, `design_rows` (kind cohort only), `rooms`; arrays: `durations` (1-D per session); nested dicts: `counts` | `series_runner.read_cohort` (fit, read, checks, held-out stages); `visualization/covariate_stretch.py` (Supplementary Figures S4 and S5) |
| Content cohort: dict of `cohort` (session key -> DataFrame), `counts`, `reference_log_duration`, the not-at-risk left-out record, `sessions_without_events` | `cohort`, `cohorts/<animal>__{swr,no_swr}.pkl` | tables: the rows; scalars; nested dicts and lists | `series_runner.read_cohort` |
| Rate fit `rate.fit.VisitRateFit` | `fit`, `fits/<animal>__<kind>__<model>__<fit_by>.pkl`; held-out full fits under `heldout/<tag>/full_fits/` | `spec` (`SeriesModel`), `kind`, `settings` (`VisitRateSettings`), `designs` (unit key -> `Design` or None), `records` (`FitRecord`), `animal_fit` (a whole `VisitRateFit`), `family` (`SeriesFamily`, which holds functions) | `series_runner._stored_fit_and_cohort`, `heldout_full_fits` |
| Content fit `content.fit.ContentSeriesFit` | as the rate fit | as the rate fit, without `family` | as the rate fit |
| mPFC cohort: dict of `format`, `day` (`mpfc.rows.DayRows`), `cell_choice`, `read`, `counts` | `cohort`, `cohorts/<animal>__<date>.pkl` | tables: `cells`, `rows`, `events` (dict of tables), `lead_in`, `dropped_windows`; arrays: `counts` and `lead_in_counts` (rows by cells, uint8); nested dicts | `mpfc/family.py` (line 258), `mpfc/day_reader.py:load_day`, `mpfc/stages.py` |
| mPFC fit `mpfc.fit.DayFit` | `fit`, `fits/<animal>__<date>__<model>.pkl`; held-out full fits under `heldout/<tag>/full_fits/` | arrays: `beta` (B, P), `covariance` (B, P, P), `rho`, `edf`, `at_boundary`, `in_null_space`, `n_iter`, `n_spikes`; `design` (`DayDesign` with `X` emptied, but with `base` and `pooled` `Design` objects and `rotations`); `search` (`DaySearch`); nested dicts | `mpfc/stages.py` (`_stored_fit`, `_full_fit`), `mpfc/io.py:load_day_fit` |

Two facts from the code shape the proposal:

- A `FitRecord` (`analysis/regression/record.py`) is already plain data: names,
  lists and nested dicts. It holds `coef_names`, `coef`, `vcov`, `log_penalty`,
  `edf`, `left_out`, `support`, `basis` and `standardization`. The `basis`
  entry (`Design.basis_record`) holds each curve's knots, degree, range and
  its constraint matrix. On one rate fit and one content fit
  (`chimi__no_swr__joint_value-smooth__day`), the first record's `basis` and
  `standardization` equal the stored design's `basis_record()` and
  `standardization_record()`.
- The mPFC series already rebuilds part of the design at reading.
  `mpfc/io.py:stored_fit` stores a `DayFit` with `design.X` emptied, and
  `mpfc/stages.py:with_design` builds it again
  (`mpfc_design.build_day_design(fit.model, prepared)`). It refuses only when
  the column names differ.

Sizes, measured on 2026-12-06:

| Run | Fit pickles (n, apparent, largest) | `.records.jsonl` (apparent) | Cohort pickles (n, apparent; `du`) |
|---|---|---|---|
| rate `real-draft6` | 560, 1.30 GB, 10 MB | 1.99 GB | 15, 9.57 GB; 1.9 GB |
| content `real-draft5` | 680, 3.08 GB, 12 MB | 4.43 GB | 10, 0.30 GB; 55 MB |
| mPFC `draft1` | 308, 13.27 GB, 446 MB | 0.82 GB | 11, 9.94 GB; 1.5 GB |

Where the bytes are (`pickle.dumps` of each field): in a rate or content fit,
the records' `vcov` (about 450 kB of a record with 220 coefficients), stored
again as text in `.records.jsonl`; a day fit also holds a copy of its animal
fit. In an mPFC fit, `covariance` (63.7 MB of the 66 MB
`j16__20210710__joint.pkl`). In an mPFC cohort, `rows` and `counts` (1.1 % of
the counts in `chimi__20200223` are not zero). A rate `kind` cohort repeats the
rate rows as `design_rows`.

## Why pickles are a problem here

1. **A pickle names classes by their module.** Loading imports the module and
   looks the name up. A class that moves breaks every file that names it.
   `MOVED` holds moves made as late as 2026-12-06. Each move needs an entry
   in `runs/stored_objects.py:MOVED` or `MOVED_MODULES`.
   `tests/runs/test_stored_addresses.py` checks the 32 addresses in
   `tests/runs/data/stored_addresses.json` (1584 files of the three runs).
2. **The digest of the rate family depends on addresses.**
   `rate/io.py:_qualified` hashes the family's functions by their stored
   address, through `stored_objects.stored_address`, so that a move does not
   change the digest.
3. **Two forms of one object.** An mPFC held-out full fit is written with
   `write_pickle` and read with `stored_objects.load`, without the header of
   `save_day_fit` (`mpfc/stages.py`, lines 366 and 397).
4. **An outside reader cannot open the files.** A pickle needs this package, at
   a commit whose classes match, and a compatible numpy and pandas. A reviewer
   with Python, R or MATLAB and no checkout cannot read a coefficient.

`tables/io.py` says why the canonical tables left pickles, but that fitted
models "stay pickled". This proposal ends that exception for the series.

## The proposal

Store each kind of content in one open format. No file names a Python class.

| Kind of content | Format | Examples |
|---|---|---|
| Tables | parquet through `tables/io.py` (atomic write, `attrs` as JSON metadata) | cohort rows, `design_rows`, `rooms`, mPFC `cells`, `rows`, `events`, `lead_in`; one row per unit of a fit (the scalar fields of `FitRecord`) |
| Numeric arrays | one netCDF file per fit or cohort (`h5netcdf` engine, compressed) | `coef` and `vcov` per unit; mPFC `beta`, `covariance`, `rho`, `edf`, flags; mPFC `counts`, `lead_in_counts`; the rate `durations`; the constraint and rotation matrices |
| Nested settings and ragged dicts | JSON | the model's entry (name, layer, question, terms, parent), `settings`, `cohort_counts`, `log_penalty`, `support`, `basis`, `standardization`, `model_settings`, `DaySearch` |
| Functions | not stored | a family is stored by its name and digest, and read back as the module's object, as `rate/io.py:_with_module_family` does today |

**Arrays: netCDF, not `.npz` or parquet lists.** The three options, compared:

| | netCDF (`h5netcdf`) | `.npz` | parquet list columns |
|---|---|---|---|
| New dependency | none (`xarray`, `h5netcdf`, `netcdf4` are in `pyproject.toml`; the decodes use it: `decoding/results.py`) | none | none |
| Names | named dimensions (`unit`, `cell`, `column`, `column_2`) and coordinates (the coefficient names) | array names only | column names only; a 3-D array becomes nested lists |
| Partial read | one unit's or one cell's covariance, by chunk | one whole array | one column, whole |
| Compression | per variable (zlib) | whole archive or none | per column |
| Outside reader | xarray, h5py, R `ncdf4`, MATLAB `ncread` | numpy | any parquet reader, shape lost |

netCDF is the recommendation: it keeps names and shapes, it reads part of a
large covariance, and an outside scientist opens it without this package.
The rate and content fits are ragged: units have different numbers of
coefficients. The file pads `coef(unit, column)` and
`vcov(unit, column, column_2)` to the largest unit with NaN and stores
`coef_name` as `(unit, column)` with an empty name in the padding, and
`n_coef` per unit. The reader checks the names against the record. No
variable takes the name of a dimension: netCDF would store such a variable
under an internal name (`_nc4_non_coord_coef`) and xarray would read it as a
coordinate (the first names of this document, `coef(unit, coef)`, did so; corrected in
stage 2). The
mPFC counts are stored dense, uint8, compressed and chunked by unit:
`counts(row, cell)` and `lead_in_counts(lead_in_row, cell)`. They are 1 %
non-zero, so compression keeps them small; a long `(row, cell, count)` table is
not proposed, because every fit and score reads whole columns of a day.

**Records.** `units.parquet` holds the scalar fields of each `FitRecord`
(model, kind, animal, session date, epoch, likelihood, counts, status,
Newton decrement, iterations, `no_fit`, `fit_by`). `records.jsonl` keeps every
other field as JSON, without `coef` and `vcov`, as `mpfc/io.py` writes it
already. Each covariance is then stored once.

**The animal fit** is not copied into a day fit. The day fit's header names the
animal fit's file and its sha256. `series_runner.fit_piece` writes the animal
fit first in the same piece, so the file is always there.

**File layout.** The sidecars stay beside a stem, as `.records.jsonl` and
`.provenance.json` are today, so that `series_pieces._owned_files` and
`remove_outputs` keep one rule. The provenance sidecar of a header
`<stem>.fit.json` is `<stem>.fit.provenance.json`, not `<stem>.provenance.json`:
every output of every series, a header, a table or an mPFC pickle, takes its
sidecar from the one rule `fit_provenance_path(output)` (the output's name
less its last suffix, then `.provenance.json`), which the writers, the
staleness readers, `_owned_files` and `remove_outputs` share; a special name
for headers would be a second rule. The header file is the piece's recorded output
(`record_output`, `require_source`). It holds the sha256 of each other part,
and the reader checks them.

```
models_rate_series/<run>/
├── cohorts/
│   ├── chimi__swr.cohort.json          # format, counts, file digests
│   ├── chimi__swr.rows.parquet         # every session's rows; animal/session_date/epoch columns
│   ├── chimi__swr.rooms.parquet
│   ├── chimi__swr.arrays.nc            # durations(session, event)
│   ├── chimi__kind.design_rows.parquet # the rate rows again (the simple form)
│   └── chimi__swr.cohort.provenance.json
└── fits/
    ├── chimi__swr__B1__animal.fit.json      # format, family and digest, model entry, kind,
    │                                        # settings, file digests
    ├── chimi__swr__B1__animal.units.parquet # one row per unit: scalar record fields
    ├── chimi__swr__B1__animal.records.jsonl # nested record fields, no coef or vcov
    ├── chimi__swr__B1__animal.arrays.nc     # coef(unit, column), vcov(unit, column, column_2), coef_name
    ├── chimi__swr__B1__animal.fit.provenance.json
    └── chimi__swr__B1__day.fit.json         # names chimi__swr__B1__animal.fit.json and its sha256
```

An mPFC fit has the same parts, and more per unit than the arrays
(`mpfc/fit.py:DayFit`, `DaySearch`):

- `arrays.nc`: `beta(cell, column)`, `covariance(cell, column, column_2)`,
  `rho(cell, block)`, `edf` by term (`edf(cell, edf_term)`, the terms in
  order in `search.json`'s `edf_terms`), `at_boundary`, `in_null_space`, `n_iter`,
  `newton_decrement`, `n_spikes`, the search's per-cell arrays (`converged`,
  `n_steps`, `n_evaluations`, `n_iterations`), and the design's transforms
  (next section).
- `units.parquet`: one row per cell with its status and the reason texts
  (`why_not_fitted`, `set_aside`, the search's `reason` and
  `interleaved_stop`), whether it is in the choice (`in_choice`) and on the
  grid (`grid_cells`), and its silent epochs (`silent_epochs`). The readings
  and the held-out reasons read these. `kept` is not stored: it is computed
  from the status (`DayFit.kept`).
- `search.json`: the search's scalars (`choice`, `method`, `finish`, `start`,
  `n_rounds`); the penalty blocks (below), each with the fit's
  `penalty_set`; `cell_terms_left_out`, `rows_dropped`, `sessions`,
  `settings`, `n_visits`, `collinearity`.

An mPFC cohort holds `format`, `day` (`DayRows`), `cell_choice` (a
`CellChoice`), the `read` record and, where the cohort stage wrote it,
`dropped_reach` (`mpfc/family.py:dropped_reach_of`). Its parts: `cells`,
`rows`, `lead_in` and `dropped_windows` as parquet; one parquet file per event
set; `arrays.nc` with the counts; and `cohort.json` with the rest. The event
sets are listed in an index in `cohort.json`, not fixed as file names: the
unmerged branch `origin/mpfc-next-run` adds `recency_center` and further event
sets, and the reader takes whatever the index lists.

## The design question

A reading needs each unit's `Design`: `fit.design_of(record)` and then
`by_name`, `coef_names`, `term_columns`, `column_sd`,
`standardization_record`, `contrast_on`, `for_sessions` and
`linear_predictor` (12 modules of `analysis/replay_models/` define or call
`design_of`). A `Design` (`analysis/regression/design.py`) holds data and
behavior: its `_built` pieces hold the term (`Smooth`, `Slope`, `Category`,
`LinearFunctional`, `SmoothSum`), a `PSplineBasis`, the constraint matrix, the
penalty matrix and the standardization; `_base` and `_source` hold the pooled
design of a design with copies. There are two ways to store it.

**Option A: store the design as data.** Write a codec for `Design`,
`DesignTerm`, `_Built`, `PenaltyBlock`, `PSplineBasis`, `Standardization`,
each term class and `Offset`, and for the mPFC `DayDesign`. Cost: about ten
classes, each with a writer and a reader that must change with every field
added. It is a second definition of the classes' layout, which is the same
coupling that pickles have, made by hand.

**Option B: rebuild the design with the stored transforms, and check it.**
The reader builds each unit's design again from the model's entry, the
settings and the stored cohort rows, by the code that built it for the fit.
It does not recompute the transforms: it passes the stored ones to the
builder. The file stores those transforms and the values the reader checks:

| What | Decided by | Stored today, where | At reading |
|---|---|---|---|
| Terms of the unit (terms left out by `sf.unit_keys`) | rows, model | `model_settings` (`left`) | rebuilt, compared exactly |
| Support decisions, left-out columns | rows, design | `support`, `left_out`, `left_out_round` | rebuilt, compared exactly |
| mPFC epochs' baselines judged by support (`mpfc/design.py:prepare_day`) | rows, model | `DayDesign.left_out`, `support` | rebuilt, compared exactly |
| Basis range, knots, degree | term settings | `basis` | rebuilt, compared exactly |
| Unit step's covariate scale (`unit_rows`), standardization (`_covariate_scales`) | rows | `model_settings` (`covariate_scale`), `standardization` | rebuilt, compared (tolerance below) |
| Sum-to-zero constraint `Z` (`pspline.sum_to_zero_constraint`), the smooth sums' point constraint (`design._build_lag`) | rows (a complete QR) | `basis` (`constraint`) | read, passed to the builder |
| mPFC kernel constraint (`models.kernel_basis`, a complete QR), curve rotations `V` (`penalty_eigenbasis`), own-history constraint (`own_basis`) | constants, penalty | `DayDesign.rotations`, inside the pickled `base` | read, passed to the builder |
| Penalty blocks: name, term, columns, whether a weak-prior block, held, log penalty | design, settings | `DayDesign.blocks`, `block_names`, `held`; `log_penalty` | stored as a list; each block's `S` rebuilt |

**Why the transforms are passed in, not recomputed.** Three steps are defined
only up to the algorithm that computes them: the complete QR of the shared
sum-to-zero constraint (`pspline._orthogonal_complement`), the complete QR of
the mPFC kernel constraint (`mpfc/models.py:kernel_basis`), and the
eigenvectors of `mpfc/models.py:penalty_eigenbasis` (its signs are fixed; a
rotation inside equal eigenvalues is not). A complete QR's last columns are
any orthonormal basis of the complement. Another LAPACK build or thread count
can give another basis of the same space: a free rotation, not a last-bit
difference, so no tolerance would accept it. The coefficients are in the
stored basis, so a design in another basis misreads them with no error: the
names still match. `mpfc/stages.py:with_design` has this gap today: it checks
names only, and pairs the rebuilt `X` with the stored rotations. With the
stored transforms passed in, the basis is fixed by construction, and a fit
made on one machine reads the same on another.

**The check a reader runs** (a function of `regression/`, shared by the three
series), before any reading. Each step refuses on a mismatch:

1. `left_out` and `support` equal the stored ones exactly. They decide which
   columns exist, so they are compared first.
2. The coefficient names equal the record's, in order. Each curve's knots,
   degree and range equal the record's exactly. For the mPFC series this
   covers the own-history columns, which are not in the shared `X` (`n_own`;
   each cell's own columns come from its counts and lead-in counts): their
   names and the own basis's knots.
3. The design's column sums match sums stored at the fit: exactly for every
   integer-valued sum (counts, 0/1 columns, each kernel's event counts,
   `kernel_counts`), for float sums within 1e-9 times the column's sum of
   absolute values (stage 2; see "Implemented in stage 2"). For a rate or
   content unit, the sums are over the unit's fitted rows. For the mPFC
   series the rows are the day's, shared by its cells, and a cell leaves out
   the epochs where it is silent. So the shared columns' sums are checked once
   per day and model on the day's rows, and each cell's own columns only over
   its kept epochs (the mask from `DayFit.silent_epochs`).

**Two levels, where the matrix exists (the lead's decision of 2026-12-07,
B).** Steps 1 and 3 need the matrix of the rows the fit kept, with the
session copies; step 2 does not. So the check runs at two levels, each owned
by one function, and a caller chooses the level by the function it calls (no
flag turns a check off):

- A read (the `read` stage, the figures' readers: `rate.io.load_fit`,
  `content.family.load_content_fit`) rebuilds each unit's design with the
  stored transforms and runs the comparisons that need no matrix:
  the sessions in order, the coefficient names in order, each curve's knots,
  degree, range and constraint, the standardizations, the terms the unit
  step left out and its constants (`stored_designs.rebuilt_designs`,
  `regression/stored_design.py:check_rebuilt_terms`).
- The full check, steps 1 to 3 as well, runs where the matrix is built
  anyway, before any use of the design there: the `checks` stage and the
  held-out stage's full-data fits (`rate.io.load_checked_fit`,
  `content.family.load_checked_content_fit`; `stored_designs.checked_designs`,
  `check_rebuilt_design`), and the verify step of a finished run
  (`scripts/replay_models/verify_series_fits.py`,
  `series_runner.verify_fits`), which records per fit that it passed in
  `<run>/verified_fits.json`. A refusal has the same wording at both levels.
  The summary builders of the rate and content series mark a run's values
  pending unless that record lists every fit of the run with the sha256 its
  header has now and every one passed
  (`series_run_reader.series_run_staleness`).

On a refusal the reader names the fit, the unit and the first value that
differs, and says "read it with the code of its commit (its provenance), or
fit it again", as `series_io.load_fit` says today. A later code change that
changes a design is therefore a refusal, as a stale output is today, not a
silent misreading.

**Recommendation: Option B with the stored transforms passed in, and the
exact and column-sum checks.** The stored transforms fix the basis and make
the file readable without the package: an outside reader can evaluate a curve
from the knots, the constraint and the coefficients. The checks catch what
the rows decide: other rows, a changed term, a changed support rule. A hash of
`X` in float64 is not proposed: last-bit differences across machines would
refuse a correct design.

The session that owns the mPFC series states that a rebuilt `base` and
`pooled` design is enough for every mPFC reading. The readings use `beta`,
`covariance`, the coefficient names, the term columns, the rotations and the
kernel grid; the checks and held-out stages rebuild `X` already.

Option B has three costs:

- The reader needs the cohort rows. Every reader of a fit in
  `series_runner.py` loads the cohort already (`_stored_fit_and_cohort`,
  `heldout_piece`, `heldout_full_fit_piece`).
- The rate and content unit builders must become functions a reader can call.
  Today each is a closure, `unit_design`, inside `rate/fit.py:fit_visit_rate`
  and `content/fit.py:fit_content_series`.
- The builders must take the stored transforms as an optional input:
  `regression/design.py:build_design` (through `_build_smooth` and
  `_build_lag`, which compute `Z` today) and
  `mpfc/design.py:build_day_design` (the kernel constraint, the rotations, the
  own basis). For the rate and content series the record's `basis` already
  holds each constraint. Today a `DesignCache` can hand a smooth a constraint
  made before, but it is keyed by a digest of the rows; an explicit argument
  is clearer.

The time to rebuild every design of a fit is not measured; the first step of
the work measures it on the largest pinned fit.

## What changes in code

**Shared (rate and content sessions):**

- `analysis/replay_models/series_io.py`: `save_fit`, `load_fit`, `fit_header`
  write and read the parts above; `FIT_FORMAT` becomes 3. The header stores
  the family's name and digest, the model's entry and the settings as JSON.
- `runs/series_pieces.py`: `write_pickle` goes; `cohort_path`, `fit_path`,
  `read_cohort`, `_owned_files` and `records_path` name the new parts.
- `analysis/replay_models/series_runner.py`: the `Family` defaults
  (`load_fit=stored_objects.load`, `save_fit=write_pickle`), `write_cohort`,
  `_stored_fit_and_cohort`, `heldout_full_fits`, `heldout_full_fit_path`.
- `analysis/replay_models/visit_cohort.py`: `CohortRows` to and from tables.
- `analysis/regression/design.py` (or `record.py`): `build_design` takes the
  stored constraints as an optional input; the check of a rebuilt design
  against a record; the column sums written at the fit. Done in stage 1 as
  `build_design(..., stored_basis=record.basis)`; the check is
  `regression/stored_design.py:check_rebuilt_design`, which finds the fit's
  rows, `left_out` and `support` again with `sessions.replay_unit`; the sums are
  `stored_design.column_sums_of` (not yet written at the fit); the series'
  part (the terms left out, the unit step's constants) and the rebuild of every
  unit are `analysis/replay_models/stored_designs.py`.
- `tables/io.py` and `runs/fit_provenance.py`: the docstrings that say fitted
  models stay pickled. Whether any caller still passes a `.pkl` input to
  `fit_provenance._resolve_input` is not checked.

**Rate:** `rate/fit.py` (the unit builder out of `fit_visit_rate`, a function
that rebuilds a fit's designs; stage 1: `build_unit_design`, `rebuild_designs`), `rate/io.py` (`save_fit`, `load_fit`;
`_qualified` without `stored_address`, which changes the digest once),
`rate/family.py` (`write_cohorts`; the simulation's `.events.pkl`),
`visualization/covariate_stretch.py` (`_read_cohort_file`) and the docstring
of `scripts/figures/generate_supp_figure04.py`.

**Content:** `content/fit.py` (the unit builder out of
`fit_content_series`; stage 1: `build_unit_design`, `rebuild_designs`), `content/family.py` (`save_content_fit`,
`load_content_fit`, the cohort writer).

**mPFC (owned by the mPFC session; listed here so that the formats agree):**
`mpfc/io.py` (`stored_fit`, `save_day_fit`, `load_day_fit`), `mpfc/stages.py`
(`with_design` builds with the stored transforms and runs the check above in
place of its names-only check; the held-out full fit is written and read by
`save_day_fit` and `load_day_fit`, not `write_pickle` and
`stored_objects.load`), `mpfc/design.py:build_day_design` (takes the stored
kernel constraint, rotations and own basis), `mpfc/family.py` (cohort and fit
paths, the cohort writer at line 908 and `cohort_file` at line 258),
`mpfc/day_reader.py:load_day`. The `DayDesign`'s `base` and `pooled` designs
are rebuilt, not stored; its rotations, its penalty blocks (name, term,
columns, weak-prior or not, held, log penalty) and `n_own` go to
`search.json` and `arrays.nc`. The cohort's event sets and the scalars that the
unmerged `origin/mpfc-next-run` adds (`DayRows.recency_center`) go through the
index in `cohort.json`.

**Checks and tests:** `scripts/checks/list_stored_classes.py`,
`tests/runs/test_stored_objects.py`, `tests/runs/test_stored_addresses.py`
with `tests/runs/data/stored_addresses.json`,
`tests/repository/test_stored_objects_read_by_the_loader.py` (it becomes a
test that no module of the series writes or reads a pickle), and
`tests/analysis/replay_models/rate/test_io.py`.

**Implemented in stage 2 (2026-12-07).** The rate and content series store
no pickle; there is one writer and one reader of each, and no second reader
of the pickles beside them.

- `regression/record.py`: `FitRecord.column_sums`, each column's `sum` and
  `sum_abs` (the sum of its absolute values) over the rows the fit kept,
  written by the fit (`sessions.column_sums_of`, in `sessions._record`; the
  coefficients of a fit are unchanged, shown on the simulated rate and content
  fits). `regression/stored_design.py` reads them from the record. A 0/1
  column's sum is compared exactly; another column's within `1e-9 * sum_abs`
  (not a relative 1e-9 of the sum: a curve's column sums are near zero by
  its constraint, so a tolerance relative to the sum means nothing there); a
  column whose `sum_abs` is 0 must sum to exactly its stored value.
- `analysis/replay_models/series_io.py`: `save_cohort`, `load_cohort`
  (`StoredCohort`: tables by session, ragged float64 arrays by session,
  JSON fields; `COHORT_FORMAT` 1), `save_fit`, `read_fit`, `load_fit`
  (`FIT_FORMAT` 3), every part checked by its sha256 before it is read. Every
  JSON part (the headers, the cohort's fields, `records.jsonl`) is standard
  JSON: a float that is not finite is written as the string `"NaN"`,
  `"Infinity"` or `"-Infinity"` (`runs/stored_pieces.NON_FINITE`, as the regression
  references write it) and read back as that float, so a record reads back
  equal; a field holding one of those three strings as a string is refused
  at writing, so the strings are not ambiguous. An outside reader maps the
  three strings to floats.
  A day fit's header names its animal fit (file and sha256); `save_fit`
  refuses a day fit whose animal fit is not stored first, and the `fit`
  stage of a plan without the animal unit stores the animal fit the day fit
  made. The provenance sidecar is `<stem>.fit.provenance.json`
  (`fit_provenance_path` of the header; "File layout" says why).
- `stored_designs.rebuilt_designs` (a read) and
  `stored_designs.checked_designs` (the full check): every unit of a stored
  fit rebuilt and checked at one of the two levels ("Two levels, where the
  matrix exists"); `rate/io.py:load_fit` and `load_checked_fit`,
  `content/family.py:load_content_fit` and `load_checked_content_fit`
  (each `(path, cohort)`) read a fit only these ways. `Family.load_fit`
  and `Family.load_checked_fit` take the cohort; `Family.read_cohort` is new
  (`rate.io.read_cohort`, `content.family.read_content_cohort`), and the
  cache of the last cohort read moved from `series_pieces` to
  `series_runner.read_cohort`.
- `runs/series_pieces.py`: `cohort_path` and `fit_path` name the headers
  (`.cohort.json`, `.fit.json`), `part_path` and `animal_fit_path`;
  `_owned_files` removes a header's provenance sidecar and every file
  its `parts` names (a family's part names are not listed in advance; a cohort
  header lists its tables and arrays under `parts` too). `write_pickle` and
  `records_path` were removed on branch `rebuild` (2026-12-07), once the mPFC
  store had moved its cohorts and fits off them (`_owned_files` no longer
  names a records file beside an output that is not a header).
- `visit_cohort.py`: `cohort_rows_tables`, `cohort_rows_from_tables`.
- `rate/io.py:_qualified` reads a function's module and name as the code
  defines them now, not its stored address: the `rate` family's digest
  changed once (`event kind`'s did not), pinned in
  `tests/analysis/replay_models/rate/test_io.py`.
- `rate/family.py`: the drawn events of a simulated run are
  `truth/<animal>.events.parquet`. `tables/io.py:read_table` reads a column
  of an arrow type (the history lags' lists) back as that type.
- `visualization/covariate_stretch.py` reads the new cohort.
- Tests: `tests/analysis/replay_models/test_series_store.py` (the round
  trip, the rotated constraint, the refusals) and
  `tests/repository/test_series_store_no_pickle.py` (named
  `test_rate_and_content_series_store_no_pickle.py` until it covered the mPFC
  series too; it allows one pickle read in the series' code,
  `mpfc/family.py:real_day_rows`, of a decode's `data_over_time` frame).
- The settings of the visit rules (branch `rebuild`, 2026-12-07, with the
  events side of the rebuild): a stored fit records what it used, never a
  pointer to a default that can move. A header's `settings` hold every field
  of `VisitRateSettings`: the cap on the time since arrival
  (`visit_time_cap_s`; null means no cap, a value), the arrival basis's range
  (`arrival_range_s`, a number) and the active analysis exclusions
  (`analysis_exclusions`, always the resolved list of reasons in their fixed
  order, `[]` for none; a stored null is refused).
  `series_io.settings_from_entry` refuses an entry that lacks a field, naming
  it, instead of taking the class default. `series_readings.settings_id`
  gives the default set resolved the id of the default (None), so a fit read
  back and the plan's settings share an id. A cohort's and a fit's header
  also hold `visit_rules`: the visit's end (`session_cache.VISIT_END`) and the
  pinned run of analysis exclusions (`pinned_runs.ANALYSIS_ONLY_INTERVALS_RUN`,
  null for none) they were made under; a header without them is refused. A
  fit's rules must equal its cohort's (a stored cohort's, read back as
  `series_io.StoredRows`; a cohort made in the process has the code's rules):
  otherwise the read is refused, as a fit and a cohort of two runs. A
  difference from the code's current setting is not a read error: the fit is
  read with its own stored settings, and the difference is a staleness. A
  fit is read with its stored settings only (a reader passes none): its
  designs are rebuilt with the stored arrival range, and the cap and the
  exclusions are in the stored cohort's rows, so a cohort made with another
  cap fails the full check.

The pinned draft runs are pickles and are not readable by this code; they
are replaced at the refit (Migration). `runs/stored_objects.py`,
`scripts/checks/list_stored_classes.py`, the stored-address test and
`tests/repository/test_stored_objects_read_by_the_loader.py` stay for the
pinned runs: no series' code writes or reads a pickle of its own now.

Not in scope: the decodes' `data_over_time` pickles, which
`mpfc/family.py` and `visualization/covariate_stretch.py` read with
`pd.read_pickle`, and the environment pickles.

## Validation

1. **Unit tests on simulated fits.** For each series: fit a small simulated
   cohort, write it, read it back, and compare every record field, every
   array (exact) and every rebuilt design (the check passes). A second test
   rotates the recomputed constraint and shows that the readings do not
   change, because the stored one is used. A third changes one stored support
   entry, and one stored column sum, and expects a refusal each.
2. **A round trip on the pinned draft runs.** A one-off script reads each
   fit and cohort pickle of the three pinned runs, writes the new format into
   a trial folder outside the run folders, and reads it back with the new
   reader. Nothing is written into the pinned runs. Every array and record
   field must be equal; every rebuilt design must pass the check. The mPFC
   `draft1` run is converted with master's code: the unmerged
   `origin/mpfc-next-run` reads only its own cohort format (`COHORT_FORMAT`
   is `mpfc_cohort_5` there, `mpfc_cohort_2` on master), so it refuses
   `draft1`'s cohorts by design.
3. **Equal readings.** Run the `read`, `checks` and held-out stages on the
   trial folder and compare every parquet table with the pinned run's own
   (`pandas.testing.assert_frame_equal`, exact: the transforms are the stored
   ones, so the designs are the fitted ones). The
   readings tables, not the summaries, are compared, so a difference points
   to one fit.
4. **Size and time.** Report the new files' sizes and the read time of the
   largest fit of each series beside the pickle's.

## Migration

- The pinned draft runs are not converted. They are replaced at the refit,
  whose runs are written in the new format. Step 2 above converts them only
  into a trial folder, for the check, and that folder is then deleted. If the
  lead wants them converted for use, that is a separate step.
- Until every pinned run is in the new format, `runs/stored_objects.py`
  (`load`, `MOVED`, `MOVED_MODULES`) and the stored-address test stay. They
  were kept for the read stages of the pinned runs and Supplementary Figures
  S4 and S5 (`covariate_stretch.py`); those now read only the new format, so
  today only `scripts/checks/list_stored_classes.py` and the tests call the
  module, to list and check the classes the pinned pickles hold.
- The new writer and readers land together with the refit's pins, in one
  merge, with no second reader beside the old one. If one series is refit
  later, only its pickle reader stays until its pin changes.
- Done on branch `rebuild` (2026-12-07): the three series write and read no
  pickle of their own (the mPFC store was the last;
  `tests/repository/test_series_store_no_pickle.py`), and
  `series_pieces.write_pickle` and `records_path` are gone.
- When no pinned run is a pickle (the refit's runs pinned in
  `pinned_runs.py`, all three series): delete `runs/stored_objects.py`,
  `scripts/checks/list_stored_classes.py`, `tests/runs/test_stored_objects.py`,
  `tests/runs/test_stored_addresses.py` and its data file. (The address
  part of `rate/io.py:_qualified` went in stage 2.)
- Done on 2026-12-14, once all three pins named the rebuild's runs (none holds a
  pickle): those files are deleted, with
  `tests/repository/test_stored_objects_read_by_the_loader.py`, whose check
  `tests/repository/test_series_store_no_pickle.py` now makes.

## Costs and risks

- **Work.** The shared store, two builders made callable and given the
  transforms, the check, the cohort tables, and the mPFC part by its session.
  The round trip runs the read stages on a trial folder (CPU, no GPU).
- **Reading needs the cohort, and rebuild time is not measured** (see Option
  B). A reader that wants only coefficients reads `arrays.nc` and the records.
- **Tolerance.** The transforms need none: they are read, not recomputed.
  Names, knots, degree, range, support, left-out decisions and integer sums
  are exact. Only the float column sums need a tolerance (relative 1e-9
  proposed); too tight would refuse a correct design on another machine, too
  loose would accept a wrong one. The round trip tests the value.
- **Ragged padding.** A reader that forgets `n_coef` reads NaN padding. The
  reader returns per-unit arrays trimmed to `n_coef`, so no caller sees
  padding.
- **Size.** Storing each covariance once (not in both the pickle and the
  JSON) and not copying the animal fit into day fits should cut the fit
  folders; the cohorts compress well (their `du` is a fifth of their apparent
  size). The new sizes are not measured.
- **Open point: mPFC covariance in float32.** The covariance is most of the
  mPFC bytes; float32 would halve it. Whether any band or reading changes is
  not measured. This is not part of the proposal.

## The lead's decisions (2026-12-06)

The lead answered the five questions this proposal asked.

1. The design is rebuilt with the stored transforms and checked (Option B),
   not stored as data.
2. Arrays are stored in netCDF.
3. The check is exact for names, knots, degree, range, support, left-out
   decisions and integer sums, and within a relative 1e-9 for float column
   sums.
4. The rate `kind` cohort stores its `design_rows` again (the simple form).
5. The pinned draft runs are converted only in a trial folder, for the check,
   and are replaced at the refit.

Still open, and not decided: whether the mPFC covariance is stored in float32.

## The lead's decision (2026-12-07)

B: "check where the matrix exists, not at every read" (06:34). The full
check at every read cost, on wilbur's largest rate fit
(`swr__joint_value-smooth__day`, 1.47 million rows, 264 coefficients),
37 s and 10.7 GB to read one fit, about 11 s and 5 GB of it to build the
design and 9 s and 4 GB more to build the matrix with the session copies
for the support, left-out and column-sum comparisons; 1,934 s for wilbur's
112 rate fits. The pinned rate run's `read` stage took 0.65 h summed over
560 pieces, at most 2.0 GB a process, with pickles. A read now checks what
needs no matrix ("Two levels, where the matrix exists"); the full check runs
in the checks and held-out stages and in the verify step. Not chosen: a read
that builds no design from the rows at all (option C).
