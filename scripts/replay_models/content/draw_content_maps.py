"""Draw the content maps: where the content of the analyzed events lies on the
track, for SWR and No SWR events, in a common frame of the track.

Working views for the lab; Figure 5's panels draw the maps from the drawn
values (``generate_figure05.py``). The pages
(``analysis/replay_models/content/map_values.py``): the page of all visits,
then Figure 5's comparisons in the order of its panels; each has the kinds in
rows (No SWR, SWR, SWR minus No SWR in log2) and time in columns, in two frames
(by history, ``means_*``, which leads; a strict mirror image of the track,
``strict_*``) and two weightings (event -> epoch -> animal, the default; an
animal's events pooled, ``*_by_events``). The pages of
``map_values.BY_ANIMAL`` are also drawn animal by animal (``by_animal/``).
Every page leaves out the events of the visits before an epoch's first patch
switch (no patch just left); ``events.parquet`` and ``content.npy`` keep them.

Reads the canonical event table (its analyzed events,
``cohort_selection.select_analyzed_events``), the content-mass run
(``measure_content_mass_along_arms.py``), each epoch's track graph and well
visits (its session cache entry) and its head position (its decode frame,
``visit_rule_inputs.read_epoch_position``). A stale content-mass run is
refused, as the figures refuse it; ``--draft`` reads the epoch register's
analyzed epochs only and marks the pages, as a figure's draft. Every page is
computed, and its data checked, before a file is written.

Writes, to ``<data root>/content_maps/`` or ``--output-dir``: the diagram of
the two frames (``frame_diagram``: three events on the first epoch's track and
in each frame, ``content_map_panels.draw_frame_diagram``) and each page as PNG
and PDF, the combined PDFs ``content_maps_{means,strict}[_by_events].pdf`` and
their ``_by_animal`` versions, each led by the diagram, the events in the frame
(``events.parquet``, ``content.npy``), the drawn values (``drawn_*.npz``: each page's titles,
maps and animal marks, ``map_values.drawn_values`` and
``map_values.drawn_marks``, which Figure 5 reads through
``map_outputs.read_content_maps``; ``by_animal_*.npz``: :func:`write_values`),
the readings animal by animal and their summaries
(``readings_per_animal.csv``, ``readings_summary.csv``,
``across_switch_per_animal.csv``, ``across_switch_summary.csv``), and last
``manifest.json`` (``figure_utilities.figure_record``'s keys, the event
table's and the content-mass run's manifest's sha256, the rules, the
session-cache record and every file written with its sha256).

Usage::

    uv run python scripts/replay_models/content/draw_content_maps.py \\
        [--output-dir DIR] [--draft]
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING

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
from continuum_swr_replay.analysis.event_definition.visit_rule_inputs import (
    read_epoch_position,
)
from continuum_swr_replay.analysis.replay_models.content.map_frame import (
    MASS_COLUMNS,
    epoch_frame,
    frame_animal_xy,
)
from continuum_swr_replay.analysis.replay_models.content.map_outputs import (
    FRAME_PREFIX,
    WEIGHTING_SUFFIX,
)
from continuum_swr_replay.analysis.replay_models.content.map_readings import (
    across_switch_per_animal,
    readings_per_animal,
    summarize_readings,
)
from continuum_swr_replay.analysis.replay_models.content.map_values import (
    FRAMES,
    WEIGHTINGS,
    MapEvents,
    MapPage,
    Page,
    by_animal_values,
    content_map_pages,
    drawn_marks,
    drawn_values,
    frame_note,
    map_events,
)
from continuum_swr_replay.decoding.files import decode_paths
from continuum_swr_replay.paths import (
    CONTENT_MAPS_DIR,
    CONTENT_MASS_ALONG_ARMS_DIR,
    processed_data_dir,
    replay_content_dir,
    table_path,
)
from continuum_swr_replay.runs.io import rel, sha256_file, write_json
from continuum_swr_replay.session_cache import cached_entry, session_cache_record
from continuum_swr_replay.tables.io import write_parquet_atomically
from continuum_swr_replay.visualization.draft_inputs import DRAFT_HELP, DraftReading
from continuum_swr_replay.visualization.figure_utilities import figure_record

if TYPE_CHECKING:
    from matplotlib.figure import Figure

#: Each frame's file prefix and each weighting's file suffix.
PREFIX, SUFFIX = FRAME_PREFIX, WEIGHTING_SUFFIX


def collect(
    events: pd.DataFrame, mass_files: dict[str, Path]
) -> tuple[pd.DataFrame, np.ndarray]:
    """Every epoch's analyzed events in the common frame
    (``map_frame.epoch_frame``), epoch by epoch in session order.

    Raises
    ------
    ValueError
        If an epoch of ``events`` has no content-mass file, or its inputs fail
        ``epoch_frame``; naming the epoch.
    """
    tables, contents = [], []
    for _, group in events.groupby(["animal", "session_date", "epoch"]):
        identifier = event_epoch_ids(group.iloc[:1]).iloc[0]
        try:
            if identifier not in mass_files:
                raise ValueError("no file in the content-mass run")
            graph = cached_entry(identifier)["track_graph"]
            position = read_epoch_position(identifier, track_graph=graph)
            table, content = epoch_frame(
                group,
                prepared_port_experiences(
                    identifier, visit_end=session_cache.VISIT_END
                ),
                graph,
                pd.read_parquet(mass_files[identifier], columns=list(MASS_COLUMNS)),
                position.time,
                np.column_stack([position.head_x, position.head_y]),
            )
        except ValueError as error:
            raise ValueError(f"{identifier}: {error}") from error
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


def draw_set(
    pages: Sequence[Page],
    data: MapEvents,
    frame: str,
    weighting: str,
    out: Path,
    reading: DraftReading,
    diagram: Figure,
) -> list[Path]:
    """Draw every page of one frame and weighting, the frames' ``diagram``
    first in each combined PDF; return the files written."""
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages

    from continuum_swr_replay.visualization.content_map_panels import (
        draw_animal_page,
        draw_page,
    )

    prefix, suffix = PREFIX[frame], SUFFIX[weighting]
    note = frame_note(frame, weighting)
    (out / "by_animal").mkdir(parents=True, exist_ok=True)
    written: list[Path] = []

    def save(fig, name: str, pdf: PdfPages) -> None:
        reading.finish(fig)
        for ext in ("png", "pdf"):
            fig.savefig(out / f"{name}.{ext}")
            written.append(out / f"{name}.{ext}")
        pdf.savefig(fig)
        plt.close(fig)

    combined = out / f"content_maps_{prefix}{suffix}.pdf"
    by_animal = out / f"content_maps_{prefix}{suffix}_by_animal.pdf"
    with PdfPages(combined) as combined_pdf, PdfPages(by_animal) as animal_pdf:
        combined_pdf.savefig(diagram)
        animal_pdf.savefig(diagram)
        for page in pages:
            if isinstance(page, MapPage) and page.by_animal:
                for c in range(len(page.titles)):
                    fig = draw_animal_page(page, c, data.animals, note)
                    save(fig, f"by_animal/{prefix}_{page.name}_{c}{suffix}", animal_pdf)
            fig = draw_page(page, note, len(data.animals))
            save(fig, f"{prefix}_{page.name}{suffix}", combined_pdf)
    return [*written, combined, by_animal]


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output-dir", type=Path, help="write here instead")
    parser.add_argument("--draft", action="store_true", help=DRAFT_HELP)
    args = parser.parse_args(argv)
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from continuum_swr_replay.visualization.content_map_panels import (
        MAP_STYLE,
        draw_frame_diagram,
    )

    reading = DraftReading(args.draft)
    event_table = table_path("event_table", replay_content_dir())
    mass_folder = processed_data_dir() / CONTENT_MASS_ALONG_ARMS_DIR
    # the content-mass run's manifest, as the events summary and Figure 3 check it
    reading.stale(
        output_staleness(
            mass_folder,
            event_table_sha256=sha256_file(event_table),
            event_table=event_table,
            subset=False,
        )
    )
    events = select_analyzed_events(
        reading.events(read_swr_table(event_table), str(event_table))
    )
    mass_files = {path.stem: path for path in reading.files(mass_folder)}
    epochs = sorted(event_epoch_ids(events).unique())
    decode_frames = [
        decode_paths(epoch, processed_data_dir()).data_over_time for epoch in epochs
    ]
    # the commit is read now, before anything is drawn or written
    record = figure_record(
        CONTENT_MAPS_DIR,
        __file__,
        [event_table, mass_folder, *decode_frames],
        reading=reading,
    )
    table, content = collect(events, mass_files)
    xy = frame_animal_xy(table[["animal_u_cm", "animal_v_cm"]].to_numpy())
    data = map_events(table, content, xy)
    # every page, and its data checks, before a file is written
    pages = {
        (frame, weighting): content_map_pages(data, frame, weighting)
        for frame in FRAMES
        for weighting in WEIGHTINGS
    }

    out = args.output_dir or processed_data_dir() / CONTENT_MAPS_DIR
    out.mkdir(parents=True, exist_ok=True)
    (out / "manifest.json").unlink(missing_ok=True)
    written: list[Path] = [out / "events.parquet", out / "content.npy"]
    write_parquet_atomically(table, out / "events.parquet")
    np.save(out / "content.npy", content)
    stores = {}
    with plt.rc_context(MAP_STYLE):
        diagram = draw_frame_diagram(cached_entry(epochs[0])["track_graph"], epochs[0])
        reading.finish(diagram)
        for ext in ("png", "pdf"):
            diagram.savefig(out / f"frame_diagram.{ext}")
            written.append(out / f"frame_diagram.{ext}")
        for (frame, weighting), set_pages in pages.items():
            written += draw_set(
                set_pages, data, frame, weighting, out, reading, diagram
            )
            name = f"{PREFIX[frame]}{SUFFIX[weighting]}"
            by_animal = by_animal_values(set_pages)
            marks = drawn_marks(set_pages)
            write_values(
                out / f"drawn_{name}.npz",
                {
                    page: (*v, marks[page])
                    for page, v in drawn_values(set_pages).items()
                },
                ("titles", "log", "mark"),
            )
            write_values(
                out / f"by_animal_{name}.npz",
                by_animal,
                ("titles", "by_animal", "counts"),
                animals=data.animals,
            )
            written += [out / f"drawn_{name}.npz", out / f"by_animal_{name}.npz"]
            stores[frame, weighting] = by_animal
            print(frame, weighting, "drawn", flush=True)
        plt.close(diagram)
    for name, values in (
        ("readings", readings_per_animal(stores, data.animals)),
        ("across_switch", across_switch_per_animal(stores, data.animals)),
    ):
        values.to_csv(out / f"{name}_per_animal.csv", index=False)
        summarize_readings(values).to_csv(out / f"{name}_summary.csv", index=False)
        written += [out / f"{name}_per_animal.csv", out / f"{name}_summary.csv"]
    # the two inputs a reader checks are current (map_outputs.content_maps_staleness)
    record["event_table"] = {
        "path": rel(event_table),
        "sha256": sha256_file(event_table),
    }
    record[CONTENT_MASS_ALONG_ARMS_DIR] = {
        "path": rel(mass_folder),
        "sha256": sha256_file(mass_folder / "manifest.json"),
    }
    record["rules"] = analysis_rules(visits_of=epochs)
    record["session_cache"] = session_cache_record(epochs)
    record["details"].update(
        {
            "n_events": len(table),
            "n_events_on_no_page": int((~data.has_left).sum()),
            "n_events_without_later_switch": int(
                (table["visits_until_patch_switch"] == -1).sum()
            ),
            "n_epochs": len(epochs),
            "epochs": epochs,
            "animals": data.animals,
            "frames": {frame: PREFIX[frame] for frame in FRAMES},
            "weightings": {w: SUFFIX[w] or "(none)" for w in WEIGHTINGS},
        }
    )
    record["outputs"] = {
        path.relative_to(out).as_posix(): sha256_file(path) for path in written
    }
    write_json(out / "manifest.json", record, indent=1, final_newline=True)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
