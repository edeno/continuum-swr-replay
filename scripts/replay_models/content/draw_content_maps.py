"""Draw the content maps: where the content of the analyzed events lies on the
track, for SWR and No SWR events, in a common frame of the track.

Working views for the lab, not paper figures. Each page is one comparison of
Figure 5 (``analysis/replay_models/content/map_values.py``), with the kinds in
rows (No SWR, SWR, SWR over No SWR) and time in columns, in two frames (by
history, ``means_*``, which leads; a strict mirror image of the track,
``strict_*``) and two weightings (event -> epoch -> animal, the default; an
animal's events pooled, ``*_by_events``). The pages of ``map_values.BY_ANIMAL``
are also drawn animal by animal (``by_animal/``).

Reads the canonical event table (its analyzed events,
``cohort_selection.select_analyzed_events``), the content-mass run
(``measure_content_mass_along_arms.py``), each epoch's track graph and head
position (its decode) and its well visits (the session cache). A stale
content-mass run is refused, as the figures refuse it; ``--draft`` reads the
epoch register's analyzed epochs only and marks the pages, as a figure's draft.

Writes, to ``<data root>/content_maps/`` or ``--output-dir``: each page as PNG
and PDF, the combined PDFs ``content_maps_{means,strict}[_by_events].pdf`` and
their ``_by_animal`` versions, the events in the frame (``events.parquet``,
``content.npy``), the drawn values (``drawn_*.npz``, ``by_animal_*.npz``:
:func:`write_values`), the
readings animal by animal (``readings_per_animal.csv``,
``across_switch_per_animal.csv``) and ``manifest.json``.

Usage::

    uv run python scripts/replay_models/content/draw_content_maps.py \\
        [--output-dir DIR] [--draft]
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

from continuum_swr_replay import session_cache
from continuum_swr_replay.analysis.behavior.covariates.visit_intervals import (
    prepared_port_experiences,
)
from continuum_swr_replay.analysis.event_definition.analysis_rules import (
    analysis_rules,
)
from continuum_swr_replay.analysis.event_definition.analyzed_time import read_swr_table
from continuum_swr_replay.analysis.event_definition.cohort_selection import (
    output_staleness,
    select_analyzed_events,
)
from continuum_swr_replay.analysis.event_definition.swr_source import event_epoch_ids
from continuum_swr_replay.analysis.replay_models.content.map_frame import (
    epoch_frame,
    frame_animal_xy,
)
from continuum_swr_replay.analysis.replay_models.content.map_readings import (
    across_switch_per_animal,
    readings_per_animal,
)
from continuum_swr_replay.analysis.replay_models.content.map_values import (
    FRAMES,
    WEIGHTINGS,
    by_animal_values,
    content_map_pages,
    drawn_values,
    frame_note,
    map_events,
)
from continuum_swr_replay.decoding.files import decode_paths
from continuum_swr_replay.paths import (
    CONTENT_MASS_ALONG_ARMS_DIR,
    processed_data_dir,
    replay_content_dir,
    table_path,
)
from continuum_swr_replay.runs.io import rel, sha256_file, write_json
from continuum_swr_replay.runs.provenance import described_commit, produced_by
from continuum_swr_replay.session_cache import session_cache_record
from continuum_swr_replay.visualization.draft_inputs import DRAFT_HELP, DraftReading

CONTENT_MAPS_DIR = "content_maps"
"""The default folder under the data root."""

#: Each frame's file prefix.
PREFIX = {"history": "means", "strict": "strict"}
#: Each weighting's file suffix.
SUFFIX = {"epochs": "", "events": "_by_events"}

_MASS_COLUMNS = ["event_id", "weight", "arm", "place_bin", "n_place_bins"]


def collect(
    events: pd.DataFrame, mass_files: dict[str, Path]
) -> tuple[pd.DataFrame, np.ndarray]:
    """Every epoch's analyzed events in the common frame
    (``map_frame.epoch_frame``), epoch by epoch in session order.

    Raises
    ------
    ValueError
        If an epoch of ``events`` has no content-mass file.
    """
    tables, contents = [], []
    for _, group in events.groupby(["animal", "session_date", "epoch"]):
        identifier = event_epoch_ids(group.iloc[:1]).iloc[0]
        if identifier not in mass_files:
            raise ValueError(f"{identifier}: no file in the content-mass run")
        files = decode_paths(identifier, processed_data_dir())
        graph = pd.read_pickle(files.environment).track_graph
        frame = pd.read_pickle(files.data_over_time)
        head_xy = frame[["head_position_x", "head_position_y"]].to_numpy(float)
        times = frame.index.to_numpy(float)
        del frame
        table, content = epoch_frame(
            group,
            prepared_port_experiences(identifier, visit_end=session_cache.VISIT_END),
            graph,
            pd.read_parquet(mass_files[identifier], columns=_MASS_COLUMNS),
            times,
            head_xy,
        )
        table.insert(table.columns.get_loc("well_visit_id") + 1, "epoch_id", identifier)
        tables.append(table)
        contents.append(content)
        print(f"{identifier}: {len(table)} events", flush=True)
    return pd.concat(tables, ignore_index=True), np.concatenate(contents)


def write_values(
    path: Path,
    values: dict[str, tuple],
    fields: Sequence[str],
    animals: Sequence[str] | None = None,
) -> None:
    """Write one set of values as a NumPy ``.npz``, opened with
    ``numpy.load(path, allow_pickle=False)``: one array per page and field,
    named ``<page>.<field>`` (``map_values.drawn_values``: ``titles``, ``log``;
    ``map_values.by_animal_values``: ``titles``, ``by_animal``, ``counts``),
    the titles as an array of strings; with ``animals``, their names in
    ``animals``, in the order of the animal axis."""
    arrays = {
        f"{page}.{field}": np.asarray(value)
        for page, entry in values.items()
        for field, value in zip(fields, entry, strict=True)
    }
    if animals is not None:
        arrays["animals"] = np.asarray(animals)
    np.savez(path, **arrays)


def draw_set(data, frame: str, weighting: str, out: Path, reading: DraftReading):
    """Draw every page of one frame and weighting; return the drawn values
    and each animal's."""
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages

    from continuum_swr_replay.visualization.content_map_panels import (
        draw_animal_page,
        draw_page,
    )

    prefix, suffix = PREFIX[frame], SUFFIX[weighting]
    note = frame_note(frame, weighting)
    pages = content_map_pages(data, frame, weighting)
    (out / "by_animal").mkdir(parents=True, exist_ok=True)

    def save(fig, name: str, pdf: PdfPages) -> None:
        reading.finish(fig)
        for ext in ("png", "pdf"):
            fig.savefig(out / f"{name}.{ext}")
        pdf.savefig(fig)
        plt.close(fig)

    with (
        PdfPages(out / f"content_maps_{prefix}{suffix}.pdf") as combined,
        PdfPages(out / f"content_maps_{prefix}{suffix}_by_animal.pdf") as animal_pdf,
    ):
        for page in pages:
            if page.by_animal:
                for c in range(len(page.titles)):
                    fig = draw_animal_page(page, c, data.animals, note)
                    save(fig, f"by_animal/{prefix}_{page.name}_{c}{suffix}", animal_pdf)
            save(
                draw_page(page, note, len(data.animals)),
                f"{prefix}_{page.name}{suffix}",
                combined,
            )
    return drawn_values(pages), by_animal_values(pages)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output-dir", type=Path, help="write here instead")
    parser.add_argument("--draft", action="store_true", help=DRAFT_HELP)
    args = parser.parse_args(argv)
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from continuum_swr_replay.visualization.content_map_panels import MAP_STYLE

    reading = DraftReading(args.draft)
    event_table = table_path("event_table", replay_content_dir())
    mass_folder = processed_data_dir() / CONTENT_MASS_ALONG_ARMS_DIR
    event_table_sha256 = sha256_file(event_table)
    # the content-mass run's manifest, as the events summary and Figure 3 check it
    reading.stale(
        output_staleness(
            mass_folder,
            event_table_sha256=event_table_sha256,
            event_table=event_table,
            subset=False,
        )
    )
    events = select_analyzed_events(
        reading.events(read_swr_table(event_table), str(event_table))
    )
    mass_files = {path.stem: path for path in reading.files(mass_folder)}
    table, content = collect(events, mass_files)
    epochs = sorted(table["epoch_id"].unique())
    xy = frame_animal_xy(table[["animal_u_cm", "animal_v_cm"]].to_numpy())
    data = map_events(table, content, xy)

    out = args.output_dir or processed_data_dir() / CONTENT_MAPS_DIR
    out.mkdir(parents=True, exist_ok=True)
    table.to_parquet(out / "events.parquet")
    np.save(out / "content.npy", content)
    stores = {}
    with plt.rc_context(MAP_STYLE):
        for frame in FRAMES:
            for weighting in WEIGHTINGS:
                drawn, by_animal = draw_set(data, frame, weighting, out, reading)
                name = f"{PREFIX[frame]}{SUFFIX[weighting]}"
                write_values(out / f"drawn_{name}.npz", drawn, ("titles", "log"))
                write_values(
                    out / f"by_animal_{name}.npz",
                    by_animal,
                    ("titles", "by_animal", "counts"),
                    animals=data.animals,
                )
                stores[frame, weighting] = by_animal
                print(frame, weighting, "drawn", flush=True)
    readings_per_animal(stores, data.animals).to_csv(
        out / "readings_per_animal.csv", index=False
    )
    across_switch_per_animal(stores).to_csv(
        out / "across_switch_per_animal.csv", index=False
    )
    write_json(
        out / "manifest.json",
        {
            "produced_by": produced_by(__file__),
            "commit": described_commit(),
            "rules": analysis_rules(visits_of=epochs),
            "session_cache": session_cache_record(epochs),
            "event_table": {"path": rel(event_table), "sha256": event_table_sha256},
            "content_mass_along_arms": {
                "path": rel(mass_folder),
                "manifest_sha256": sha256_file(mass_folder / "manifest.json"),
            },
            "draft": args.draft,
            **({"stale": reading.stale_reasons} if reading.stale_reasons else {}),
            "n_events": len(table),
            "n_epochs": len(epochs),
            "epochs": epochs,
            "animals": data.animals,
            "frames": {frame: PREFIX[frame] for frame in FRAMES},
            "weightings": {w: SUFFIX[w] or "(none)" for w in WEIGHTINGS},
        },
        indent=1,
        final_newline=True,
    )
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
