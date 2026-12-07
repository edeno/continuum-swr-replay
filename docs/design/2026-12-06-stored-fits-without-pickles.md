# Stored fits without pickles (proposed, not implemented)

Status: proposal (not implemented)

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

Where the bytes are (measured with `pickle.dumps` of each field):

- In a rate or content fit, the records hold most of the bytes, and in a
  record the `vcov` holds most (about 450 kB of a record with 220
  coefficients). The rate and content `.records.jsonl` repeat `vcov` as text,
  so every covariance is stored twice. A day fit also holds its whole animal
  fit, which is stored again in the animal's own file.
- In an mPFC fit, `covariance` is almost all of the file (63.7 MB of the 66 MB
  file `j16__20210710__joint.pkl`). The mPFC records are written without
  `vcov`.
- An mPFC cohort is mostly `rows` and `counts`. The counts are sparse: in
  `chimi__20200223` 1.1 % of the entries are not zero.
- A rate `kind` cohort holds, for each session, `design_rows`: the rate rows
  that the `swr` and `no_swr` cohorts hold too.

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
5. **A pickle runs code when it loads.** This is a small risk on the lab's
   disk. It is a reason not to share the files.

`tables/io.py` already says why the canonical tables left pickles: a pickle
is readable only by the library versions that wrote it. Its docstring says
that fitted models "stay pickled". This proposal ends that exception for the
model series.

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
| Names | named dimensions (`unit`, `cell`, `coef`, `coef_2`) and coordinates (the coefficient names) | array names only | column names only; a 3-D array becomes nested lists |
| Partial read | one unit's or one cell's covariance, by chunk | one whole array | one column, whole |
| Compression | per variable (zlib) | whole archive or none | per column |
| Outside reader | xarray, h5py, R `ncdf4`, MATLAB `ncread` | numpy | any parquet reader, shape lost |

netCDF is the recommendation: it keeps names and shapes, it reads part of a
large covariance, and an outside scientist opens it without this package.
The rate and content fits are ragged: units have different numbers of
coefficients. The file pads `coef` and `vcov` to the largest unit with NaN and
stores `coef_name` as `(unit, coef)` with an empty name in the padding, and
`n_coef` per unit. The reader checks the names against the record. The
mPFC counts can stay dense and compressed (uint8, 1 % non-zero), or become a
long parquet table `(row, cell, count)`; the dense form is simpler to read.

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
`remove_outputs` keep one rule. The header file is the piece's recorded output
(`record_output`, `require_source`). It holds the sha256 of each other part,
and the reader checks them.

```
models_rate_series/<run>/
├── cohorts/
│   ├── chimi__swr.cohort.json          # format, counts, file digests
│   ├── chimi__swr.rows.parquet         # every session's rows; animal/session_date/epoch columns
│   ├── chimi__swr.rooms.parquet
│   ├── chimi__swr.arrays.nc            # durations(session, event)
│   ├── chimi__kind.design_rows.parquet # or a reference to the swr/no_swr rows (open question)
│   └── chimi__swr.provenance.json
└── fits/
    ├── chimi__swr__B1__animal.fit.json      # format, family and digest, model entry, kind,
    │                                        # settings, design checks, file digests
    ├── chimi__swr__B1__animal.units.parquet # one row per unit: scalar record fields
    ├── chimi__swr__B1__animal.records.jsonl # nested record fields, no coef or vcov
    ├── chimi__swr__B1__animal.arrays.nc     # coef(unit, coef), vcov(unit, coef, coef_2), coef_name
    ├── chimi__swr__B1__animal.provenance.json
    └── chimi__swr__B1__day.fit.json         # names chimi__swr__B1__animal.fit.json and its sha256
```

An mPFC fit has the same parts. Its `arrays.nc` holds `beta(cell, coef)`,
`covariance(cell, coef, coef_2)`, `rho(cell, block)`, `edf`, `at_boundary`,
`in_null_space`, `n_iter`, `newton_decrement`, `n_spikes`, and the design's
`rotations` and kernel constraint (next section). An mPFC cohort is
`cells`, `rows`, `lead_in` and one parquet file per event set, plus
`arrays.nc` with `counts(row, cell)` and `lead_in_counts(lead_in_row, cell)`.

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

**Option B: rebuild the design, and check it.** The reader builds each unit's
design again from the model's entry, the settings and the stored cohort rows,
by the code that built it for the fit. The file stores only what the reader
needs to check the rebuilt design, or cannot rebuild:

| What | Rebuilt from | Stored today, where |
|---|---|---|
| Terms of the unit (terms left out by `sf.unit_keys`) | rows, model | `model_settings` (`left`) |
| Unit step's covariate scale (`unit_rows`) | rows | `model_settings` (`covariate_scale`) |
| Basis range, knots, degree | term settings | `basis` |
| Sum-to-zero constraint `Z` (`pspline.sum_to_zero_constraint`, a complete QR of the basis's column sums on the pooled rows) | rows | `basis` (`constraint`) |
| Standardization SD and reference (`_covariate_scales`) | rows | `standardization` |
| Held and start log penalties (`with_log_penalties(start | held)` in `sessions.fit_units`) | the animal fit, settings | `log_penalty`, `model_settings` |
| Support decisions, left-out columns | rows, design | `support`, `left_out`, `left_out_round` |
| mPFC epochs' baselines judged by support (`mpfc/design.py:prepare_day`) | rows, model | `DayDesign.left_out`, `support` |
| mPFC curve rotations `V` (`penalty_eigenbasis`) and kernel constraint (`kernel_basis`, a complete QR) | penalty, constants | `DayDesign.rotations`, inside the pickled `base` |

For the rate and content series, every check value is in the record already.
For the mPFC series, the arrays file must add the rotations and the kernel
constraint.

**Bit for bit is not guaranteed.** Three steps are defined only up to the
algorithm that computes them: the complete QR of the shared sum-to-zero
constraint (`pspline._orthogonal_complement`), the complete QR of the mPFC
kernel constraint (`mpfc/models.py:kernel_basis`), and the eigenvectors of
`mpfc/models.py:penalty_eigenbasis` (its signs are fixed; a rotation inside
equal eigenvalues is not). The constraint is also computed from sums over the
pooled rows, whose last bits can depend on the order of summation. Another
LAPACK build or thread count can give another basis of the same space. The
coefficients are in the stored basis, so a design in another basis misreads
them with no error: the names still match. `with_design` has this gap today:
it checks names only, and pairs the rebuilt `X` with the stored rotations.

**The check a reader runs** (a function of `regression/`, shared by the three
series), before any reading:

1. The coefficient names equal the record's, in order.
2. Each curve's knots, degree and range equal the record's exactly.
3. Each constraint matrix, each rotation and each standardization match the
   stored numbers within a stated tolerance (an open question below).
4. The design's column sums on the unit's fitted rows match sums stored at the
   fit, within the same tolerance. This catches what 1 to 3 miss: other rows,
   a sign flip, a changed term.

On a mismatch the reader refuses, with a message that names the fit, the unit
and the first value that differs, and says "read it with the code of its
commit (its provenance), or fit it again", as `series_io.load_fit` says
today. A later code change that changes a design is therefore a refusal, as a
stale output is today, not a silent misreading.

**Recommendation: Option B, with the stored transforms (the coordinator's
"a") and the column-sum check ("b") together.** The stored matrices make the
file readable without the package (an outside reader can evaluate a curve
from the knots, the constraint and the coefficients). The column-sum check
catches every cause of a different design. A hash of `X` in float64 is not
proposed: last-bit differences across machines would refuse a correct design.

Option B has two costs. The reader needs the cohort rows: every reader of a
fit in `series_runner.py` loads the cohort already (`_stored_fit_and_cohort`,
`heldout_piece`, `heldout_full_fit_piece`). And the rate and content unit
builders must become functions a reader can call: today each is a closure,
`unit_design`, inside `rate/fit.py:fit_visit_rate` and
`content/fit.py:fit_content_series`. The time to rebuild every design of a
fit is not measured; the first step of the work measures it on the largest
pinned fit.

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
- `analysis/regression/design.py` (or `record.py`): the check of a rebuilt
  design against a record, and the column sums written at the fit.
- `tables/io.py` and `runs/fit_provenance.py`: the docstrings that say fitted
  models stay pickled. Whether any caller still passes a `.pkl` input to
  `fit_provenance._resolve_input` is not checked.

**Rate:** `rate/fit.py` (the unit builder out of `fit_visit_rate`, a function
that rebuilds a fit's designs), `rate/io.py` (`save_fit`, `load_fit`;
`_qualified` without `stored_address`, which changes the digest once),
`rate/family.py` (`write_cohorts`; the simulation's `.events.pkl`),
`visualization/covariate_stretch.py` (`_read_cohort_file`) and the docstring
of `scripts/figures/generate_supp_figure04.py`.

**Content:** `content/fit.py` (the unit builder out of
`fit_content_series`), `content/family.py` (`save_content_fit`,
`load_content_fit`, the cohort writer).

**mPFC (owned by the mPFC session; listed here so that the formats agree):**
`mpfc/io.py` (`stored_fit`, `save_day_fit`, `load_day_fit`), `mpfc/stages.py`
(`with_design` gets the check above; the held-out full fit is written and read
by `save_day_fit` and `load_day_fit`, not `write_pickle` and
`stored_objects.load`), `mpfc/family.py` (cohort and fit paths, the cohort
writer at line 908 and reader at line 258), `mpfc/day_reader.py:load_day`. The
`DayDesign`'s `base` and `pooled` designs are rebuilt, not stored; its
`rotations`, `blocks` (names, terms, held flags, log penalties) and `n_own`
go to the header and the arrays file. A branch not yet merged
(`origin/mpfc-next-run`) adds `DayRows.recency_center`; it is a scalar of
the day and goes to the cohort's JSON.

**Checks and tests:** `scripts/checks/list_stored_classes.py`,
`tests/runs/test_stored_objects.py`, `tests/runs/test_stored_addresses.py`
with `tests/runs/data/stored_addresses.json`,
`tests/repository/test_stored_objects_read_by_the_loader.py` (it becomes a
test that no module of the series writes or reads a pickle), and
`tests/analysis/replay_models/rate/test_io.py`.

Not in scope: the decodes' `data_over_time` pickles, which
`mpfc/family.py` and `visualization/covariate_stretch.py` read with
`pd.read_pickle`, and the environment pickles.

## Validation

1. **Unit tests on simulated fits.** For each series: fit a small simulated
   cohort, write it, read it back, and compare every record field, every
   array (exact) and every rebuilt design (the check passes). A second test
   changes one stored constraint column's sign and expects a refusal.
2. **A round trip on the pinned draft runs.** A one-off script reads each
   fit and cohort pickle of the three pinned runs, writes the new format into
   a trial folder outside the run folders, and reads it back with the new
   reader. Nothing is written into the pinned runs. Every array and record
   field must be equal; every rebuilt design must pass the check.
3. **Equal readings.** Run the `read`, `checks` and held-out stages on the
   trial folder and compare every parquet table with the pinned run's own
   (`pandas.testing.assert_frame_equal`, exact; where a value goes through a
   rebuilt design, within the check's tolerance, stated in the test). The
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
  (`load`, `MOVED`, `MOVED_MODULES`) and the stored-address test stay: the
  read stages of the pinned runs, and Supplementary Figures S4 and S5 through
  `covariate_stretch.py`, read their pickles.
- The new writer and readers land together with the refit's pins, in one
  merge, with no second reader beside the old one. If one series is refit
  later, only its pickle reader stays until its pin changes.
- When no pinned run is a pickle: delete `runs/stored_objects.py`,
  `scripts/checks/list_stored_classes.py`, `tests/runs/test_stored_objects.py`,
  `tests/runs/test_stored_addresses.py` and its data file, and the address
  part of `rate/io.py:_qualified`.

## Costs and risks

- **Work.** The shared store, two unit builders made callable, the check,
  the cohort tables, and the mPFC part by its session. The round trip needs a
  run of the read stages on the trial folder (CPU, no GPU).
- **Reading needs the cohort.** A reader of a fit must load its cohort. All
  readers in the runner do already. A future reader that wants only the
  coefficients reads `arrays.nc` and the records, and needs no design.
- **Rebuild time.** Not measured (see above). If it is large, a reader can
  rebuild only the units it reads.
- **Tolerance.** Too tight refuses a correct design on another machine; too
  loose accepts a wrong one. The column sums and the matrices need one stated
  value, tested on the round trip.
- **Ragged padding.** A reader that forgets `n_coef` reads NaN padding. The
  reader returns per-unit arrays trimmed to `n_coef`, so no caller sees
  padding.
- **Size.** Storing each covariance once (not in both the pickle and the
  JSON) and not copying the animal fit into day fits should cut the fit
  folders; the cohorts compress well (their `du` is a fifth of their apparent
  size). The new sizes are not measured.

## Open questions for the lead

1. Store the design as data (A), or rebuild it and check it against stored
   numbers (B, recommended)?
2. Arrays in netCDF (recommended), in `.npz`, or in parquet list columns?
3. The check's tolerance: exact equality (refuses across machines), or a
   stated value such as 1e-9 on the matrices and relative column sums?
4. The rate `kind` cohort: store its `design_rows` again (simple), or refer to
   the `swr` and `no_swr` cohort rows (smaller)?
5. Convert the pinned draft runs for use, or only in a trial folder for the
   check and then replace them at the refit (recommended)?
