"""The state-evidence run's report: its README text and its pooled tables on disk.

``scripts/event_evidence/run_state_evidence.py`` writes, beside its per-epoch
outputs, the summary CSVs (:func:`write_summary_tables`, of the tables
``summary.summarize_state_evidence`` computes from the windows
:func:`read_epoch_windows` reads) and a ``README.md`` (:func:`readme`): what was
run, the coverage, the settings and the method's caveats (:data:`CAVEATS`,
:func:`caveats`). The figures beside them are
``visualization/state_evidence_panels.py``'s.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from continuum_swr_replay.analysis.event_evidence.state_evidence import (
    ENCODING_HELD_OUT,
    EVENT_MARGIN_BINS,
    UNDERFLOW_OCCUPANCY_FLOOR,
)
from continuum_swr_replay.analysis.event_evidence.state_evidence.epoch import (
    output_paths,
)
from continuum_swr_replay.tables.io import read_table, write_atomically

__all__ = [
    "CAVEATS",
    "caveats",
    "read_epoch_windows",
    "readme",
    "write_csv",
    "write_summary_tables",
]

CAVEATS = [
    "Encodings, by column prefix: "
    + "; ".join(f"{prefix}_ {text}" for prefix, text in ENCODING_HELD_OUT.items())
    + f". Running bins within {EVENT_MARGIN_BINS} bins of a non-local event bin "
    "are left out of every running-only fit, so the library's padding of each "
    "training run (one bin either side, with its float rounding) takes in no "
    "event spike.",
    "Only the remote location is held out by the tetrode split: S alone chooses "
    "MAP_S. The bouts and "
    "probability bins come from the all-tetrode decode, so C's spikes helped make "
    "every state label.",
    "Run-averaged Local and No-Spike values (loc_*, ns_*) equal half the "
    "all-tetrode, in-sample values: no half chooses the animal's position, and "
    "each tetrode scores in exactly half of the 20 runs.",
    "With few spikes, S's silence term pulls MAP_S toward low-rate bins, so "
    "MAP_S's distance from the animal (mapS_dist_cm) is not a Local test.",
    "Real place bins whose stored occupancy is above 0 and below "
    f"{UNDERFLOW_OCCUPANCY_FLOOR:g} (float32 subnormals where the animal never "
    "went; a GPU decode keeps them and a CPU rebuild flushes them to zero, D1) "
    "are left out of the stored-likelihood check and are no choice of MAP_S or "
    "of the best remote bin. A bin with an occupancy of exactly 0 is not: both "
    "devices agree there, and a silent window may still choose it. A window "
    "that would have chosen a left-out bin is scored on the remaining bins, and "
    "marked and counted in the epoch's validation record (underflowed_bins, "
    "windows.left_out_selection). D1's scan of the 242 analyzed epochs found one "
    "with such bins, chimi20200221_08_r4.",
    "Each epoch enters as one value (epoch_summary): its median over windows "
    "for the log-likelihood ratios (loc_*, nl_*, nlr_*, ns_logratio), which are "
    "heavy-tailed (three spike bursts in one pilot chimi epoch score -1641, "
    "-1407 and -1016 nats), and its mean for expected counts, counts, shares "
    "and distances (ns_expected, ns_count, silent shares, MAP_S distances), "
    "which are bounded. The other_ columns repeat the inference over the other "
    "summary. These rules were set on the five pilot epochs, before the full "
    "run.",
    "Inference is at the animal level, each animal's summary being the mean of "
    "its epochs' values: animal_estimate (the mean over animals, each weighted "
    "equally) with its 95 % interval animal_ci_lo / animal_ci_hi from the nested "
    "bootstrap (animals, then epochs within each): the estimate +/- t(0.975, A - 1) "
    "sqrt(A / (A - 1)) times the replicates' SD, because the replicates' "
    "percentiles under-cover with few animals (Saravanan, Berman & Sober 2020); "
    "and the two-sided t-test p_animal_t (A - 1 degrees of freedom, so 4 with "
    "five animals), with k of A animals and k of N epochs. Secondary: "
    "epoch_estimate (each epoch weighted equally) with its interval from the same "
    "replicates by the same rule, and p_epoch_signflip, a sign-flip test over "
    "epochs that ignores the animals.",
    "A calibration verdict (rises, top_positive) reads the animal-level interval. "
    "It needs at least 10 windows in the top and in the bottom probability bins, "
    "pooled over epochs, else it reads 'too few windows' ('too few animals' when "
    "fewer than two animals give the interval); an epoch's slope needs two bins "
    "of 10 or more of its windows.",
    "Columns ending _window_level (only with --window-level-stats) treat "
    "windows as independent: they ignore the nesting, are not for inference, "
    "and are kept only to compare with the prototype.",
]


def caveats(records: dict[str, dict]) -> list[str]:
    """:data:`CAVEATS`, and the No-Spike one at the decoders' own rate.

    The rate and the bin come from the scored epochs' records
    (``decode.no_spike_rate``, ``decode.bin_s``), each distinct pair listed.
    """
    pairs = sorted(
        {
            (
                float(f"{r['decode']['no_spike_rate']:.6g}"),
                round(r["decode"]["bin_s"], 9),
            )
            for r in records.values()
            if r.get("status") == "ok"
        }
    )
    if not pairs:
        return [*CAVEATS, "No epoch was scored, so no No-Spike rate was read."]
    costs = "; ".join(
        f"{-np.log(rate * bin_s):.1f} nats (log({rate:g} Hz x {bin_s * 1e3:g} ms))"
        for rate, bin_s in pairs
    )
    no_spike = (
        f"One spike costs {costs} under No-Spike, at the decoders' own "
        "no_spike_rate, so a confident No-Spike label forces both halves silent; "
        "only the size of E_C (ns_expected) is informative in No-Spike bouts. The "
        "coordinated-silence test over random windows is the only held-out "
        "No-Spike test."
    )
    return [*CAVEATS, no_spike]


def write_csv(table: pd.DataFrame, path: Path) -> None:
    """Write ``table`` as CSV through a temporary file."""

    def write(temporary: Path) -> None:
        table.to_csv(temporary, index=False)

    write_atomically(path, write)


def read_epoch_windows(output_dir: Path, epochs: list[str]) -> list[pd.DataFrame]:
    """Each epoch's stored windows table (``output_paths``), in the order given."""
    return [
        read_table(output_paths(epoch_id, output_dir)["windows"]) for epoch_id in epochs
    ]


def write_summary_tables(summary: dict[str, pd.DataFrame], output_dir: Path) -> None:
    """Write the pooled tables of ``summarize_state_evidence`` as the run's CSVs."""
    for name, file_name in [
        ("bouts", "bout_stats.csv"),
        ("calibration", "calibration_stats.csv"),
        ("trends", "trend_stats.csv"),
        ("rate_calibration", "rate_calibration.csv"),
        ("silence", "silence_stats.csv"),
    ]:
        write_csv(summary[name], output_dir / file_name)


def readme(
    records: dict[str, dict],
    settings: dict,
    provenance: dict,
    discovery: dict,
    recomputed: dict[str, str],
    *,
    produced_by: str,
) -> str:
    """The output folder's README: what was run, coverage and the caveats.

    ``produced_by`` names the runner (``runs.provenance.produced_by``).
    """
    status = pd.Series({k: r["status"] for k, r in records.items()}, dtype=object)
    reused = sorted(set(records) - set(recomputed))
    lines = [
        "# Held-out spike evidence per decoder state",
        "",
        f"Produced by `{produced_by}` at commit {provenance['commit']}"
        f"{' (uncommitted changes)' if provenance['dirty'] else ''}. Method and "
        "column definitions: `continuum_swr_replay.analysis.event_evidence.state_evidence`.",
        "",
        f"Epochs: {discovery['rule']}; {discovery['n_epochs']} listed"
        + (f", {discovery['n_with_all_files']} with all three decode files"
           if "n_with_all_files" in discovery else "")
        + f". {discovery['coverage']}",
        "",
        "Status: " + ", ".join(
            f"{k} {v}" for k, v in status.value_counts().sort_index().items()
        ) + f". Computed in this run: {len(recomputed)}; reused from an earlier "
        f"run with the same commit, settings and decode files: {len(reused)}"
        + (f" ({', '.join(reused)})" if reused else "") + ".",
        "",
    ]  # fmt: skip
    not_ok = {k: r for k, r in records.items() if r["status"] != "ok"}
    if not_ok:
        lines += ["| epoch | status | reason |", "|---|---|---|"]
        lines += [
            f"| {k} | {r['status']} | {r.get('reason') or r.get('error')} |"
            for k, r in sorted(not_ok.items())
        ]
        lines.append("")
    lines += ["## Settings", "", "```json", json.dumps(settings, indent=1), "```", ""]
    lines += ["## Caveats (properties of the method, not defects)", ""]
    lines += [f"- {c}" for c in caveats(records)]
    lines += [
        "",
        "## Files",
        "",
        "- `per_epoch/{epoch}_windows.parquet`, `per_epoch/{epoch}_validation.json`",
        "- `bout_stats.csv`, `calibration_stats.csv`, `trend_stats.csv`, "
        "`rate_calibration.csv`, `silence_stats.csv`",
        "- `fig_bouts_vs_matched.png`, `fig_calibration.png`, "
        "`fig_coordinated_silence.png`",
        "- `manifest.json`: settings, provenance and every epoch's record",
        "- `logs/{epoch}.log`",
        "",
    ]
    return "\n".join(lines)
