#!/usr/bin/env python
"""Per-bin scores of the four non-local restriction models on every analyzed epoch.

For each analyzed HPC epoch (``data_loaders.epoch_register.analyzed_epoch_ids``):
the decoders ``none``, ``swr``, ``full`` and ``swr_allowed``
(``restriction_contrasts.ALL_MODELS``), which differ only in when the two
Non-Local states may be occupied, scored at every bin with a likelihood held
out by folds of whole trials (``analysis.event_evidence.nonlocal_restriction``).
``swr`` is non-local in every bin inside a detected SWR of the epoch's SWR source
(``swr_source.epoch_source(epoch_id).events``, the Kay inventory), whether or
not the SWR was immobile as a whole event, and local everywhere else; ``swr_allowed`` allows every state inside such a bin and
only the local states elsewhere. That is
deliberately not the frame's ``SWR_event`` labels, which keep only the SWRs the
analyzed-time rule keeps.

The likelihood is held out by folds of whole trials: a segment runs from one departure from a well (the trial's
``movement_start_time``, the final poke-out at its origin) to the next, so the
run to a well and the whole stay there are one segment, and the segments are
dealt into ``N_FOLDS`` folds balanced by destination well
(``regression.folds.trial_folds``), with a margin of ``TRIAL_MARGIN_S``. The
time before the first trial and after the last trial's end are segments of
their own two classes, and a segment longer than ``MAX_SEGMENT_S`` is cut into
equal pieces, each a group of its own, so that long stays are spread over the
folds. The folds are whole trials because the animal stays in one patch for
long stretches: a place visited in only one stretch of time would have no data
in that stretch's held-out encoding. The design and its margin are in the
header's settings, so a run of another design does not gather or resume with
this one. The trials are ``load_data``'s (parsed from the DIO events), not the
session cache's, and each epoch's record keeps their digest
(``analysis.event_evidence.per_event_run.trials_input``).

The whole decoder is held out (``nonlocal_restriction.fold_fit_scores``): per
fold, a detector configured as the canonical one is fit by the library's EM on
the fold's training folds with the fold's bins missing, and the fold's bins are
scored under that fit. The bins table also has the ``full`` model's smoothed
probability of each state (``full_prob_*``) and its most likely non-local place
bin (``full_nonlocal_place_bin``, an index into the track-interior bins), and
the record one entry per fold (``folds``: the fitted discrete transitions and
initial distribution and their largest differences from the canonical, the EM
iterations, convergence and marginal trace, each stage's seconds, the model
checks, the device's peak memory). The header's settings record the fit
(``"fit": "folds"``) and the EM settings, so a resume or a gather cannot mix
runs of another fit. A fold fit costs about what the canonical decode
costs, five times an epoch.

Each bin is labeled (``nonlocal_restriction.bin_categories``): ``excluded``
(in excluded time), ``immobile_in_swr`` / ``immobile_outside_swr`` (analyzed,
head speed below the immobility threshold, inside or outside a source SWR), or
``moving`` (analyzed and not immobile; a bin without a speed is not immobile,
and the record counts those).

Writes, per epoch, under ``processed_data_dir() / EVENT_NONLOCAL_RESTRICTION_DIR``:

- ``{epoch_id}_nonlocal_restriction.parquet``: the summed scores per category
  (``restriction_sums``: ``category``, ``n_bins``, every model's summed filter
  and two-sided score) with ``epoch_id`` and ``animal``; the table downstream
  statistics read;
- ``{epoch_id}_nonlocal_restriction_bins.parquet``: one row per bin, ``time``,
  the eight float32 score columns, ``in_swr``, ``block`` (the bin's fold),
  ``place_sampling_s`` (the seconds its fold's encoding was fit on at the
  animal's place bin) and ``category``, so a later per-event or
  per-ripple-power analysis needs no rerun;
- ``{epoch_id}_nonlocal_restriction.json``: the epoch's record (status,
  ``fold_fit_scores``' record, bin counts, the share of the non-local gain
  outside SWRs over the immobile bins (``share_outside_swr``, both families),
  the folds (``n_segments``, ``n_groups``, the smallest and largest fold's share of the
  bins, the margin in bins), the share of the immobile bins whose fold's
  encoding had 0 s and at most 10 s of training data at the animal's place,
  the per-epoch input digests (the decode frame, the detector, the SWR source's
  files and the trials the folds were made from), settings, provenance);

and ``manifest.json`` gathered from the records (``runs.epoch_records``).

An epoch whose models fail a check (``nonlocal_restriction.fold_check_failures``:
a fold whose EM did not converge, or a fold's pass that fails
``check_failures``: a filtered posterior that is not the library's update of
its predictive posterior, a filtered or predictive posterior whose mass is
farther from 1 than its tolerance, or continuous transitions whose rows do not
sum to 1) gets status ``failed_check`` and a message naming the failures; its
tables are still written, for diagnosis. The difference between the library's
marginal and the summed filter scores is recorded per fold
(``marginal_difference_<model>``), not checked.
A labeled bin with a score that is not finite fails the epoch when its sums are
taken (``restriction_sums`` raises), after its per-bin table is written. A
failed or ``failed_check`` epoch can leave tables on disk (and, after an
``--overwrite`` rerun that fails, a sums table older than its bins table), so a
reader takes only the epochs whose record is ``ok`` (``runs.io.ok_table_paths``,
as the other per-epoch outputs are read).

Spike times and waveform features are read through ``load_data`` (read-only).
Each worker is given one GPU, ``--workers-per-gpu`` to a card, as in
``score_tetrode_holdout.py``; ``--shards``/``--n-shards`` split the epochs
across hosts writing into one folder.

**Scored from a stored fit** (``--from-stored-fit <run folder>``): the models
of ``--models`` (by default all four) scored with each fold's decoder rebuilt from the stored run's record
(``nonlocal_restriction.stored_fold_fit``: the encoding fit as the fold fit
fits it, the stored discrete transitions and initial distribution, no EM).
Per epoch the stored record must be ``ok`` and of the same inputs (the
SHA-256 of the decode frame, the detector and the SWR source's files, and the
margin in bins) and folds: by the trials' digest where the stored record has
one, otherwise by the folds made now against the
stored per-bin ``block`` at every bin and the folds' ``n_segments`` and
``n_groups`` (``stored_folds_check`` in the record: ``"digest"`` or
``"block_column"``); the tables are those above, with the new
model's columns, and the record's folds also hold
``stored_score_difference``: the largest absolute per-bin difference of each
score scored again (of ``none``, ``swr``, ``full``) from the stored run's, over
the fold's bins, and ``stored_score_difference_max`` its largest; each fold's
fit facts are those of the stored record, so the new run's records hold them
too. A model of the three not in ``--models`` is copied from the stored per-bin
table (``copied_from_stored`` in the record). The header records the models,
the fit's source (``fit_source``: ``"stored"``) and the stored run as an input
(``stored_fit``: its folder and manifest digest, kept as the record of where
the fit came from). It needs ``--output-dir``, which is neither the restriction
run's folder nor the stored run's. The stored restriction run was made this
way, from a run of the three models.

Usage::

    uv run --frozen python scripts/event_evidence/score_nonlocal_restriction.py \\
        --epochs wilbur20210329_02_r1_HPC --gpus 1
    uv run --frozen python scripts/event_evidence/score_nonlocal_restriction.py \\
        --gpus 1 2 4 5 6 7 8
    uv run --frozen python scripts/event_evidence/score_nonlocal_restriction.py \\
        --gather
    uv run --frozen python scripts/event_evidence/score_nonlocal_restriction.py \\
        --gpus 1 2 4 5 6 7 8 --shards 0 --n-shards 2
    uv run --frozen python scripts/event_evidence/score_nonlocal_restriction.py \\
        --from-stored-fit Processed-Data/event_nonlocal_restriction \\
        --output-dir <new folder> --epochs wilbur20210329_02_r1_HPC --gpus 1
"""

from __future__ import annotations

import argparse
from pathlib import Path

from continuum_swr_replay.analysis.event_definition import swr_source
from continuum_swr_replay.analysis.event_evidence import epoch_folds
from continuum_swr_replay.analysis.event_evidence import nonlocal_restriction as nr
from continuum_swr_replay.analysis.event_evidence import restriction_contrasts as rc
from continuum_swr_replay.analysis.event_evidence.nonlocal_restriction_epoch import (
    SPARSE_SAMPLING_S,
    run_epoch,
)
from continuum_swr_replay.analysis.event_evidence.per_event_run import (
    add_gpu_arguments,
    add_run_arguments,
    configure_logging,
    gather,
    gpu_pool,
    run,
    run_input,
    select_epochs,
)
from continuum_swr_replay.analysis.regression.folds import N_FOLDS
from continuum_swr_replay.parameters import DEFAULT_IMMOBILITY_THRESHOLD_CM_PER_SEC
from continuum_swr_replay.paths import (
    EVENT_NONLOCAL_RESTRICTION_DIR,
    NONLOCAL_RESTRICTION_NAME,
    processed_data_dir,
    repository_root,
)
from continuum_swr_replay.runs.provenance import produced_by, provenance_record

PRODUCED_BY = produced_by(__file__)


def fit_settings() -> dict:
    """The header's settings of the fit: its name and the EM settings of every
    fold's fit (``nonlocal_restriction.em_settings``)."""
    return {
        "fit": rc.FIT,
        "em": nr.em_settings(),
    }


def main(argv: list[str] | None = None) -> None:
    configure_logging()
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    add_run_arguments(parser)
    add_gpu_arguments(parser)
    parser.add_argument(
        "--from-stored-fit",
        type=Path,
        default=None,
        help="a restriction run folder: rebuild each fold's fit from its records "
        "(no EM) and score --models; needs --output-dir",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        choices=rc.ALL_MODELS,
        default=None,
        help="with --from-stored-fit, the models to score (full among them); "
        "default all four",
    )
    args = parser.parse_args(argv)

    data_dir = args.data_dir or processed_data_dir()
    stored_dir = args.from_stored_fit
    if stored_dir is None:
        if args.models is not None:
            parser.error("--models needs --from-stored-fit")
        models = rc.ALL_MODELS
        output = args.output_dir or data_dir / EVENT_NONLOCAL_RESTRICTION_DIR
    else:
        models = tuple(m for m in rc.ALL_MODELS if m in (args.models or rc.ALL_MODELS))
        if "full" not in models:
            parser.error("--models must include full")
        if args.output_dir is None:
            parser.error("--from-stored-fit needs --output-dir")
        output = args.output_dir
        refused = {
            (data_dir / EVENT_NONLOCAL_RESTRICTION_DIR).resolve(),
            stored_dir.resolve(),
        }
        if output.resolve() in refused:
            parser.error(
                f"--output-dir {output} is the restriction run or the stored "
                "one; a run from a stored fit writes elsewhere"
            )
    header = {
        "produced_by": PRODUCED_BY,
        "provenance": provenance_record(repository_root()),
        "settings": {
            "n_folds": N_FOLDS,
            **fit_settings(),
            **epoch_folds.fold_settings(),
            "sparse_sampling_s": SPARSE_SAMPLING_S,
            "immobility_threshold_cm_per_s": DEFAULT_IMMOBILITY_THRESHOLD_CM_PER_SEC,
            "swr_source": swr_source.swr_source_name(),
            "models": list(models),
            **({} if stored_dir is None else {"fit_source": "stored"}),
            "filter_identity_tolerance": nr.FILTER_IDENTITY_TOLERANCE,
            "causal_mass_tolerance": nr.CAUSAL_MASS_TOLERANCE,
            "predicted_mass_tolerance": nr.PREDICTED_MASS_TOLERANCE,
            "continuous_block_tolerance": nr.CONTINUOUS_BLOCK_TOLERANCE,
        },
        # every input is the epoch's own (its decode, detector and SWR files):
        # each record holds their digests under "epoch_inputs"; a run from a
        # stored fit also names the stored run (its folder and manifest digest)
        "inputs": {} if stored_dir is None else {"stored_fit": run_input(stored_dir)},
    }
    if args.gather:
        gather(output, NONLOCAL_RESTRICTION_NAME, header)
        return
    max_workers, pool_options = gpu_pool(parser, args)
    run(
        epochs=select_epochs(args.epochs, args.shards, args.n_shards),
        task=run_epoch,
        task_args=(data_dir, output)
        if stored_dir is None
        else (data_dir, output, stored_dir, models),
        output=output,
        name=NONLOCAL_RESTRICTION_NAME,
        header=header,
        overwrite=args.overwrite,
        max_workers=max_workers,
        pool_options=pool_options,
    )


if __name__ == "__main__":
    main()
