"""The stored content maps read for a figure: the drawn values of
``scripts/replay_models/content/draw_content_maps.py`` (``drawn_*.npz``,
``map_values.drawn_values`` and ``map_values.drawn_marks``), each page's
columns by their titles, after the folder's manifest is checked.

The maps are refused (:func:`read_content_maps`) when the run did not finish
(no manifest), is a draft, does not hold the analyzed epochs, or is stale
(:func:`content_maps_staleness`): made from another event table or under
other rules than the paper's, from other well visits, from another
content-mass run (or one made from another event table), or its values file
is not the one the run wrote.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from continuum_swr_replay.data_loaders.epoch_register import require_analyzed_epochs
from continuum_swr_replay.paths import CONTENT_MASS_ALONG_ARMS_DIR, processed_data_dir
from continuum_swr_replay.runs.io import rel, sha256_file
from continuum_swr_replay.runs.staleness import input_staleness, read_output_manifest

from ...event_definition.cohort_selection import output_staleness
from .map_values import FRAMES, WEIGHTINGS

__all__ = [
    "FRAME_PREFIX",
    "REMAKE",
    "WEIGHTING_SUFFIX",
    "StoredMaps",
    "content_maps_staleness",
    "drawn_values_file",
    "read_content_maps",
]

#: Each frame's file prefix and each weighting's file suffix.
FRAME_PREFIX = {"history": "means", "strict": "strict"}
WEIGHTING_SUFFIX = {"epochs": "", "events": "_by_events"}
#: How a refused folder is made again.
REMAKE = "remake it with scripts/replay_models/content/draw_content_maps.py"


def drawn_values_file(frame: str, weighting: str) -> str:
    """The name of the drawn values of one frame and weighting
    (``map_values.FRAMES``, ``map_values.WEIGHTINGS``)."""
    if frame not in FRAMES or weighting not in WEIGHTINGS:
        raise ValueError(
            f"frame must be one of {FRAMES} and weighting one of {WEIGHTINGS}: "
            f"{frame!r}, {weighting!r}"
        )
    return f"drawn_{FRAME_PREFIX[frame]}{WEIGHTING_SUFFIX[weighting]}.npz"


@dataclass(frozen=True, eq=False)
class StoredMaps:
    """The stored maps of one frame and weighting, by page.

    Attributes
    ----------
    titles : mapping of str to tuple of str
        Each page's column titles (``map_values.MapPage.titles``).
    logs : mapping of str to np.ndarray, shape (n_columns, 2, 9, n_segments)
        Each page's maps, log2, the kinds No SWR then SWR
        (``map_values.KINDS``).
    marks : mapping of str to np.ndarray, shape (n_columns, 2, 3, 2)
        Each page's animal marks (``map_values.animal_mark``), NaN where the
        page draws none.
    """

    titles: Mapping[str, tuple[str, ...]]
    logs: Mapping[str, np.ndarray]
    marks: Mapping[str, np.ndarray]

    def column(self, page: str, title: str) -> tuple[np.ndarray, np.ndarray]:
        """The maps, shape (2, 9, n_segments), and the animal marks, shape
        (2, 3, 2), of the column titled ``title`` of ``page``.

        Raises
        ------
        KeyError
            If the page has no such column, naming its columns.
        """
        if page not in self.titles:
            raise KeyError(f"no stored page {page!r}: {sorted(self.titles)}")
        if title not in self.titles[page]:
            raise KeyError(
                f"page {page!r} has no column {title!r}: {list(self.titles[page])}"
            )
        c = self.titles[page].index(title)
        return self.logs[page][c], self.marks[page][c]


def content_maps_staleness(
    folder: Path, event_table: Path, values_file: str
) -> str | None:
    """Why the content maps in ``folder`` are stale, or None: in order, as
    ``cohort_selection.output_staleness`` composes it (the event table's
    rules, the analysis-only intervals run, the event table the maps were
    made from, the paper's rules, the well visits of the maps' epochs); then
    the content-mass run they read is not the current one, or that run was
    not made from the current event table; then ``values_file`` is not the
    file the run wrote (its SHA-256 in the manifest's ``outputs``).

    Raises
    ------
    FileNotFoundError
        If ``folder`` has no ``manifest.json``.
    """
    manifest = read_output_manifest(folder)
    what = rel(folder)
    for key in ("event_table", CONTENT_MASS_ALONG_ARMS_DIR):
        if not isinstance(manifest.get(key), Mapping):
            return f"{what} records no {key} SHA-256"
    epochs = manifest["details"]["epochs"]
    event_table_sha256 = sha256_file(event_table)
    mass = processed_data_dir() / CONTENT_MASS_ALONG_ARMS_DIR
    reason = output_staleness(
        folder,
        event_table_sha256=event_table_sha256,
        event_table=event_table,
        visits_of=epochs,
    )
    reason = reason or input_staleness(
        manifest,
        CONTENT_MASS_ALONG_ARMS_DIR,
        sha256_file(mass / "manifest.json"),
        what,
        "content-mass run",
        "content-mass run",
    )
    reason = reason or output_staleness(
        mass,
        event_table_sha256=event_table_sha256,
        event_table=event_table,
        subset=False,
    )
    recorded = manifest.get("outputs", {}).get(values_file)
    if reason is None and recorded != sha256_file(folder / values_file):
        reason = f"{what}/{values_file} is not the file its run wrote"
    return reason


def read_content_maps(
    folder: Path,
    event_table: Path,
    frame: str = "history",
    weighting: str = "epochs",
) -> StoredMaps:
    """The stored maps of ``frame`` and ``weighting`` in ``folder``, refused
    unless they are complete and current.

    Parameters
    ----------
    folder : Path
        The content maps' folder (``paths.CONTENT_MAPS_DIR`` under the data
        root).
    event_table : Path
        The current canonical event table.
    frame, weighting : str
        One of ``map_values.FRAMES`` and of ``map_values.WEIGHTINGS``.

    Raises
    ------
    ValueError
        If the folder has no manifest (its run did not finish), is a draft,
        does not hold the analyzed epochs (``require_analyzed_epochs``), is
        stale (:func:`content_maps_staleness`), or its values hold no animal
        marks; each names the folder and how to remake it.
    """
    name = drawn_values_file(frame, weighting)
    what = rel(folder)
    if not (folder / "manifest.json").is_file():
        raise ValueError(
            f"{what} has no manifest.json: its run did not finish; {REMAKE}"
        )
    manifest = read_output_manifest(folder)
    if manifest.get("draft", True):
        raise ValueError(f"{what} is a draft; {REMAKE}")
    require_analyzed_epochs(manifest["details"]["epochs"], what, one_each=True)
    reason = content_maps_staleness(folder, event_table, name)
    if reason is not None:
        raise ValueError(f"{reason}; {REMAKE}")
    with np.load(folder / name, allow_pickle=False) as drawn:
        pages = [key.removesuffix(".log") for key in drawn if key.endswith(".log")]
        missing = [page for page in pages if f"{page}.mark" not in drawn]
        if missing:
            raise ValueError(
                f"{what}/{name} holds no animal marks of {missing}; {REMAKE}"
            )
        return StoredMaps(
            titles={page: tuple(drawn[f"{page}.titles"].tolist()) for page in pages},
            logs={page: drawn[f"{page}.log"] for page in pages},
            marks={page: drawn[f"{page}.mark"] for page in pages},
        )
