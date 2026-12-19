"""The stored runs the paper reads.

This file is the list of the stored runs the paper reads: which run of each
analysis is the canonical one. Replacing a draft run by a final one is an edit
here and nowhere else. The functions that turn a pin into a folder
(``rate_series_run_dir()``, ``swr_inventory_root()`` and the others) are in
:mod:`continuum_swr_replay.paths`, which reads each pin when called.

It is a Python module and not a configuration file ON PURPOSE: every summary
records the digest of the modules its build loads, so a changed pin marks the
summaries that depend on it as stale.
"""

from __future__ import annotations

__all__ = [
    "SWR_INVENTORY_RUN",
    "ARTIFACT_INTERVALS_RUN",
    "ANALYSIS_ONLY_INTERVALS_RUN",
    "EVENT_FEATURES_RUN",
    "STATE_SPACE_FEATURES_RUN",
    "STATE_EVIDENCE_RUN",
    "MEMORYLESS_PILOT_RUN",
    "RATE_SERIES_RUN",
    "CONTENT_SERIES_RUN",
    "RATE_SERIES_HELDOUT",
    "CONTENT_SERIES_HELDOUT",
    "MPFC_SERIES_RUN",
    "MPFC_SERIES_HELDOUT",
]

# The pinned runs: which stored run of each analysis is the canonical one. A run
# folder is named by the commit its runner ran at (the first 12 characters, with
# a seed when the runner takes one) or by a dated name. Each pin is a folder name
# under the root its docstring names, and changing a pin is the whole switch to
# another run. Code that a test patches reads a pin when called, as
# ``pinned_runs.<PIN>``, not by importing the name.
SWR_INVENTORY_RUN = "056eee0dcb5a"
"""The SWR runner's run folder every analysis reads its SWRs from, under
:func:`swr_inventory_root`.

The run of ``scripts/detection/run_swr_detection.py`` made on 2026-10-10 at
commit ``056eee0dcb5a`` (the runner names a run by its commit's first 12
characters): all 255 epochs ``ok`` (the register's 242 analyzed and its 13
``SUSTAINED_NOISE``), masked by the artifact run :data:`ARTIFACT_INTERVALS_RUN`,
with each detector's pinned ``swr_detectors.DETECTOR_SETTINGS`` and, for all
four detectors, the CA1 tetrodes kept by rule R-T
(``ripple_tetrodes.select_ripple_tetrodes``). The run's ``manifest.json``
records its settings and each epoch's provenance.
``analysis/event_definition/swr_source.py`` reads it; the decoders, the other
detectors and the detector comparison record it. To replace it, rerun the
runner (``python scripts/detection/run_swr_detection.py --n-workers 8``) and
set this constant to the new run's id. With :data:`ARTIFACT_INTERVALS_RUN`, it
names the SWR source ``kay@056eee0dcb5a+artifacts@fbbff144a123``
(``swr_source.swr_source_name``).
"""

ARTIFACT_INTERVALS_RUN: str | None = "fbbff144a123"
"""The artifact detector's run whose intervals drop overlapping SWRs and leave
the coverage, under :func:`artifact_intervals_root`.

The run of ``scripts/detection/run_artifact_detection.py`` made on 2026-10-10
at commit ``fbbff144a123`` over all 255 epochs (the run id is the commit's first
12 characters), with the detector's constants in
``analysis/detection/artifacts/detect.py`` at that commit; the run's
``manifest.json`` records them. ``analysis/event_definition/swr_source.py``
reads it, and through it the SWR runner, MUA detection, the decoders and every
analysis. To replace it, rerun that script, set this constant to the new run's
id, then rerun the SWR runner (which reads this constant when it starts) and set
:data:`SWR_INVENTORY_RUN` to its run, so the SWRs are masked by the same
artifact run. None would mean no artifact is masked (``artifacts@none``). The
folder, ``artifact_intervals_root() / <run id>``, holds ``manifest.json`` and
one ``{epoch_id}_artifact_intervals.parquet`` per epoch: the epoch's unpadded
cores (``artifact_intervals.CORE_COLUMNS``), no rows when it has none. A missing
file is an error, not an epoch without artifacts.
"""

ANALYSIS_ONLY_INTERVALS_RUN: str | None = "6637f4dcb641"
"""The run of analysis-only intervals whose reasons label the tables' rows and
the in-visit time, under :func:`analysis_only_intervals_root`; None while no
run is pinned, and then nothing changes anywhere (no interval, no label).

Made by ``scripts/detection/run_analysis_only_intervals.py``: per analyzed
epoch, lost tracking, camera gaps, time away from the well (on the present
visits), the time before the first poke-in and after the last poke-out, and
the noise rule N2 (``event_definition.analysis_exclusions``). The labels drop
no row; the selection of analyzed events and time leaves out the active
reasons (``analysis_exclusions.DEFAULT_ACTIVE_REASONS``). The decoders, the
decode masks and the detectors never read it
(``tests/repository/test_analysis_only_intervals_stay_out_of_inputs.py``).
With a run pinned the canonical tables must carry the labels: they are rebuilt
with it, as one atomic set.
"""

EVENT_FEATURES_RUN = "d59cf35964c1"
"""The event features run the events summary reads, under
:func:`event_features_root` (238 epochs, all ``ok``).

Made by ``scripts/detector_comparison/run_event_features.py`` on the inventory
comparison run ``d59cf35964c1`` and the memoryless run
``6637f4dcb641-seed20260922`` (the 5 ms step, its own running-only encoding
model), in the rebuild of 2026-12-12. The events summary's inputs
(``paths.EventsInputs``) and ``scripts/figures/generate_figure02.py`` read it."""

STATE_SPACE_FEATURES_RUN = "d59cf35964c1"
"""The event features run, under :func:`event_features_root`, that the scripts
measuring the events summary's derived inputs read
(``scripts/event_properties/measure_event_start_and_rest_theta.py``,
``scripts/event_properties/measure_ripple_class_structure.py``,
``scripts/event_properties/measure_content_along_arms.py``): each epoch's
decode sha256 and the ``state_space`` rows' ripple power and spike counts. Made
by ``scripts/detector_comparison/run_event_features.py``; since the rebuild of
2026-12-12 it is the same run as :data:`EVENT_FEATURES_RUN`."""

STATE_EVIDENCE_RUN = "_refresh_20261212"
"""The held-out tetrode run, under the processed-data root, that the detection
and events summaries read (238 epochs, all ``ok``), made in the rebuild of
2026-12-12 at commit 6637f4dcb641 (clean). Its folder
:data:`STATE_EVIDENCE_DIR` holds what
``scripts/event_evidence/run_state_evidence.py`` wrote and the split of its
Non-Local bouts by SWR (``split_state_evidence_by_swr.py``);
``scripts/event_evidence/summarize_state_calibration_in_visits.py`` reads it
too."""

MEMORYLESS_PILOT_RUN = "6637f4dcb641-seed20260922"
"""The memoryless run, under :func:`memoryless_root`, whose pilot epoch
(chimi20200225_02_r1, the epoch of the detector's first real-data pilot) the
caption's stray-window note reads: the main cohort run of
``scripts/detection/run_memoryless_detection.py``, at the 5 ms step on its own
running-only encoding model, made in the rebuild of 2026-12-12 (238 epochs,
all ``ok``). The detection summary (``reported/detection.py``) reads it."""

RATE_SERIES_RUN = "rebuild-20261212__response-real"
"""The rate series run, under :func:`rate_series_root`, that Figures 4 and 6,
the supplements S4 and S5 (S5 reads only its stretch of a session) and the
behavior summary's rate values read
(``scripts/figures/generate_figure04.py``, ``generate_figure06.py``,
``generate_supp_figure04.py``, ``generate_supp_figure05.py``,
``reported/behavior/rate.py``): the folder of
the run ``rebuild-20261212`` of ``scripts/replay_models/rate/fit_rate_series.py``
on the real event starts (``<run id>__response-<response>``), made in the
rebuild of 2026-12-12 at commit 8467ec2e (clean): 238 sessions of the five
animals planned, none left out, 23 models (the joint model's variants
``joint:unc``, ``joint:value-smooth``, ``joint:evidence``,
``joint:before-switch`` and ``joint:first-visit`` among them), fits by animal
only, every stage done (its ``manifest.json``), and all 315 fits fully checked
(``verify_series_fits.py``, its ``verified_fits.json``). The figures and the
builder read its ``summaries/`` tables (``read_rate_series.py summarize``; the
``rates`` stage's observed rates among them). Its values are reported as
final, not pending (the lead's decision of 2026-12-13)."""

CONTENT_SERIES_RUN = "rebuild-20261212__response-real"
"""The content series run, under :func:`content_series_root`, that Figures 5
and 6, the supplement S5 and the behavior summary's content series values read
(``scripts/figures/generate_figure05.py``, ``generate_figure06.py``,
``generate_supp_figure05.py``, ``reported/behavior/content_series.py``): the
folder of the run ``rebuild-20261212`` of
``scripts/replay_models/content/fit_content_series.py`` on the real shares,
made in the rebuild of 2026-12-12 at commit 8467ec2e (clean): 238 sessions of
the five animals planned, none left out, 24 models (the table by place of
2026-12-11, ``joint:prev`` and the joint model's variants among them), fits by
animal only, every stage done (its ``manifest.json``), and all 240 fits fully
checked (``verify_series_fits.py``, its ``verified_fits.json``). Its ``rates``
stage made the tables the figures read beside the fits (the observed shares,
the shares by the second, the successive overlap; it also made the previous
arm's ratio, which no figure reads since 2026-12-13). Its values are reported
as final, not pending (the lead's decision of 2026-12-13). On 2026-12-17 its
``rates`` stage (all ten pieces) and its ``summarize`` stage were run again at
commit b6bf0637 (clean; the records of the pieces, ``pieces/rates/``, and of
the tables), so that the successive overlap
(``summaries/successive_overlap.parquet`` and its table over the animals)
holds the four pairings of kinds (its ``past_kind``) that Figure 6e draws;
``summarize --overwrite`` rewrote every summary table, the others from the
same fits. The cohorts, the fits, their readings and checks and the held-out
stage were not remade; the run's ``manifest.json`` (written on 2026-12-13)
does not list that commit."""

RATE_SERIES_HELDOUT: tuple[str, str] = (
    "rebuild-20261212__response-real",
    "folds5_block5_reml_models4c48258a",
)
"""The held-out stage of :data:`RATE_SERIES_RUN` whose variants S4i draws, whose
gains Figures 4 and 6 draw, and which the behavior summary reads: the run folder, under
:func:`rate_series_root`, and its settings folder under ``heldout/`` (5 folds
of blocks of 5 visits, the curves' penalties chosen by REML in each fold,
``series_comparison.PENALTIES``; ``scripts/replay_models/rate/assess_rate_series.py
heldout``), every piece of it done (50, the animal fits' folds; the run has no
day fits) and its summary written. Not validated on simulated data."""

CONTENT_SERIES_HELDOUT: tuple[str, str] = (
    "rebuild-20261212__response-real",
    "folds5_block5_reml_models5ff84635",
)
"""The held-out stage of :data:`CONTENT_SERIES_RUN` whose gains Figure 5's
held-out cells and 6g and the supplement S5p draw and the behavior summary reads: the run
folder, under :func:`content_series_root`, and its settings folder under
``heldout/`` (5 folds of blocks of 5 visits, the curves' penalties chosen by
REML in each fold, every model a gain reads;
``scripts/replay_models/content/assess_content_series.py heldout``), every
piece of it done (50, the animal fits' folds; the run has no day fits) and its
summary written, at commit 32072f30 (the stage reads only stored scores; the
pieces at 8467ec2e)."""

MPFC_SERIES_RUN = "rebuild-20261213__response-real"
"""The mPFC series run, under :func:`mpfc_series_root`, that Figure 7 and the
mpfc summary's series values read (``scripts/figures/generate_figure07.py``,
``reported/mpfc/series.py``): the folder of the run ``rebuild-20261213`` of
``scripts/replay_models/mpfc/fit_mpfc_series.py`` on the real spikes
(``<run id>__response-<response>``), made in the rebuild at commit a152b829
(clean): 11 recording days of the five animals (74 analyzed epochs, 2,648
units), 31 models (the series, its variants on the session base B0 and
Q-kinds on B5), fits by day, every stage done (its ``manifest.json``). The run
was made in a folder outside the data root and copied here unchanged on
2026-12-14 (the lead's decision; the pieces' records keep the folder it was
made in). The figure and the builder read its ``summaries/`` tables
(``read_mpfc_series.py summarize``). It is no longer a draft (the lead,
2026-12-14): its values are pending only for their own reasons
(``reported/mpfc/series.py``)."""

MPFC_SERIES_HELDOUT: tuple[str, str] = (
    "rebuild-20261213__response-real",
    "folds5_block5_reml_models8e04ccca",
)
"""The held-out stage of :data:`MPFC_SERIES_RUN` whose gains Figure 7 f and h
draw and the mpfc summary reads: the run folder, under
:func:`mpfc_series_root`, and its settings folder under ``heldout/`` (5 folds
of blocks of 5 visits, the penalties chosen by REML in each fold, every model
a gain reads; ``scripts/replay_models/mpfc/assess_mpfc_series.py heldout``),
every piece of it done (55, the days' folds) and its summary at the animal
unit written (``summary/gain_summary`` and ``animal_gains``), at commit
a152b829. The figure and the summary both read the settings folder
(``io.heldout_summary``)."""
