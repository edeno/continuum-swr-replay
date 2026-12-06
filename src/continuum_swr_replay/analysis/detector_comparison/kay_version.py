"""The Kay version check: a direct Kay inventory against the canonical one.

``kay_version_check`` marks each event of a direct Kay inventory (Kay at the
pinned ``ripple_detection`` commit) and of the canonical Spyglass one matched,
added or missed, by strict positive-duration overlap (``overlap_pairs``). The
SWR runner (``scripts/detection/run_swr_detection.py``) writes its rows per
epoch: ``epoch_kay_check`` runs the check's two comparisons on one epoch after
its detection (``detection.swr_epoch.detect_swr_epoch``), with Kay on
Spyglass's own inputs (``kay_on_spyglass_inputs``), and records them.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from ripple_detection import Kay_ripple_detector

from continuum_swr_replay.analysis.detection.swr_detectors import DETECTOR_SETTINGS
from continuum_swr_replay.analysis.detector_comparison.overlap import overlap_pairs
from continuum_swr_replay.analysis.detector_comparison.schema import (
    SessionIdentity,
    inventory_from_intervals,
)
from continuum_swr_replay.decoding.identifiers import parse_nwb_filename

__all__ = [
    "SPYGLASS_INPUTS_KAY",
    "epoch_kay_check",
    "kay_check_counts",
    "kay_on_spyglass_inputs",
    "kay_version_check",
    "within_span",
]

_DIRECT_KAY = "kay"
"""``kay_version_check``'s name for the direct Kay inventory."""

_CANONICAL_KAY = "kay_spyglass"
"""``kay_version_check``'s name for the canonical Spyglass Kay inventory."""


def kay_version_check(
    direct: pd.DataFrame,
    canonical: pd.DataFrame,
    *,
    session: SessionIdentity,
    run_id: str,
    speed_time_s: NDArray,
    speed_cm_per_s: NDArray,
    direct_detector: str = _DIRECT_KAY,
) -> pd.DataFrame:
    """Mark each event of two Kay inventories matched, added or missed.

    ``direct`` is Kay at the pinned ``ripple_detection`` commit (detector
    ``direct_detector``, by default ``"kay"``) and ``canonical`` the
    canonical Spyglass events (``"kay_spyglass"``). Two events match when they share time of positive
    duration, ``overlap_pairs``' strict rule; touching at an instant is no
    match. A direct event that matches nothing is ``added``, a canonical one
    ``missed``. A matched event's partner is the event of the other set it
    overlaps longest, the earlier one on a tie, so a split event can leave
    several matched events sharing one partner. Matching uses every event of
    both sets, eligible or not; ``whole_event_speed_eligible`` lets the report
    split them.

    Parameters
    ----------
    direct, canonical : pd.DataFrame
        Event tables with ``start_time`` and ``end_time`` in seconds, indexed
        by the detector's own event ids (the package's ``event_number``).
    session : SessionIdentity
        The epoch, named in the event keys.
    run_id : str
        The run, recorded on the inventories the keys come from.
    speed_time_s, speed_cm_per_s : NDArray, shape (n_samples,)
        The speed trace eligibility is read from, with strictly increasing
        times.
    direct_detector : str, optional
        The direct inventory's name in the rows and event keys; default
        ``"kay"``. Kay run on another input takes another name, so that its
        keys differ from the direct Kay's when the two share a table.

    Returns
    -------
    check : pd.DataFrame
        One row per event, the direct events first, each set in start order:

        - ``detector``: ``direct_detector`` or ``"kay_spyglass"``;
        - ``event_key``: ``"<detector>:<animal><day>_<epoch>:<event id>"``,
          as ``inventory_from_intervals`` makes it;
        - ``status``: ``"matched"``, ``"added"`` or ``"missed"``;
        - ``partner_event_key``: the partner's key, always of object dtype;
          NaN unless matched;
        - ``start_shift_s``, ``end_shift_s``: the direct event's bound minus
          the canonical one's, over the event and its partner, so both rows
          of a mutual pair agree; NaN unless matched;
        - ``whole_event_speed_eligible``: every speed sample from the event's
          start to its end, of which there must be one, finite and below
          4 cm/s, the canonical rule (``event_speeds_are_immobile``).
    """
    events = pd.concat(
        [
            inventory_from_intervals(
                table["start_time"].to_numpy(),
                table["end_time"].to_numpy(),
                native_keys=table.index.to_numpy(),
                detector=detector,
                session=session,
                run_id=run_id,
                speed_time_s=speed_time_s,
                speed_cm_per_s=speed_cm_per_s,
            )
            for detector, table in (
                (direct_detector, direct),
                (_CANONICAL_KAY, canonical),
            )
        ],
        ignore_index=True,
    )
    pairs = overlap_pairs(events)
    # every overlap, seen from each of its two events
    links = pd.concat(
        [
            pd.DataFrame(
                {
                    "event_key": pairs[f"event_key_{own}"],
                    "partner_event_key": pairs[f"event_key_{other}"],
                    "intersection_s": pairs["intersection_s"],
                }
            )
            for own, other in (("a", "b"), ("b", "a"))
        ],
        ignore_index=True,
    )
    longest = links.loc[links.groupby("event_key")["intersection_s"].idxmax()]
    partners = longest.set_index("event_key")["partner_event_key"]

    check = events[["detector", "event_key", "whole_event_speed_eligible"]].copy()
    # object even when nothing matches, where map alone would give float64 NaN
    check["partner_event_key"] = check["event_key"].map(partners).astype(object)
    is_direct = (check["detector"] == direct_detector).to_numpy()
    check["status"] = np.where(
        check["partner_event_key"].notna(),
        "matched",
        np.where(is_direct, "added", "missed"),
    )
    bounds = events.set_index("event_key")[["event_start_s", "event_end_s"]]
    own_bounds = bounds.loc[check["event_key"]].to_numpy()
    partner_bounds = bounds.reindex(check["partner_event_key"]).to_numpy()
    shift = np.where(is_direct, 1.0, -1.0)[:, np.newaxis] * (
        own_bounds - partner_bounds
    )
    check["start_shift_s"] = shift[:, 0]
    check["end_shift_s"] = shift[:, 1]
    return check[
        [
            "detector",
            "event_key",
            "status",
            "partner_event_key",
            "start_shift_s",
            "end_shift_s",
            "whole_event_speed_eligible",
        ]
    ]


SPYGLASS_INPUTS_KAY = "kay_spyglass_inputs"
"""The Kay check's name for Kay run on Spyglass's own inputs (version only)."""


def kay_on_spyglass_inputs(
    speed: pd.Series,
    ripple_lfps: pd.DataFrame,
    sampling_frequency: float,
    ripple_param_dict: Mapping[str, Any],
) -> pd.DataFrame:
    """Kay at the pinned commit on Spyglass's own inputs, as ``make`` calls it.

    With Spyglass's stored ``ripple_detection_params``, so only the package
    version differs from the canonical run.

    Raises
    ------
    ValueError
        If the stored algorithm is not ``Kay_ripple_detector``: the canonical
        events then cannot check Kay's version.
    """
    algorithm = ripple_param_dict["ripple_detection_algorithm"]
    if algorithm != "Kay_ripple_detector":
        msg = (
            f"Spyglass's canonical events come from {algorithm!r}, not "
            "Kay_ripple_detector, so they cannot check Kay's version."
        )
        raise ValueError(msg)
    return Kay_ripple_detector(
        time=np.asarray(ripple_lfps.index),
        filtered_lfps=np.asarray(ripple_lfps),
        speed=np.asarray(speed),
        sampling_frequency=sampling_frequency,
        **ripple_param_dict["ripple_detection_params"],
    )


def within_span(events: pd.DataFrame, span_s: tuple[float, float]) -> pd.DataFrame:
    """The events wholly inside ``span_s``, by ``filter_ripple_lfp_time``'s rule."""
    keep = (events["start_time"] >= span_s[0]) & (events["end_time"] <= span_s[1])
    return events.loc[keep]


def kay_check_counts(kay_check: pd.DataFrame) -> dict:
    """The Kay check's events by comparison, detector and status.

    Each count is taken over every event (``"all"``) and over the whole-event
    speed-eligible ones (``"speed_eligible"``). An eligible event keeps the
    status it got against every event of the other set, eligible or not.
    """
    counts: dict[str, dict[str, dict[str, dict[str, int]]]] = {}
    for (comparison, detector), rows in kay_check.groupby(
        ["comparison", "detector"], sort=False
    ):
        eligible = rows["whole_event_speed_eligible"].to_numpy(dtype=bool)
        counts.setdefault(comparison, {})[detector] = {
            "all": rows["status"].value_counts().to_dict(),
            "speed_eligible": rows.loc[eligible, "status"].value_counts().to_dict(),
        }
    return counts


def epoch_kay_check(
    record: dict,
    nwb_file_name: str,
    epoch_name: str,
    *,
    run_id: str,
    artifact_dir: Path | None,
    span_s: tuple[float, float],
    position_time: NDArray,
    head_speed: NDArray,
    results: Mapping[str, pd.DataFrame | Exception],
    succeeded: list[str],
    channels: NDArray[np.bool_],
    fetch_canonical_kay: Callable,
    fetch_spyglass_kay_inputs: Callable,
) -> pd.DataFrame | None:
    """One epoch's Kay version check, in two comparisons; ``record`` takes its
    entry.

    Step 9 of the SWR runner's docstring, after ``detect_swr_epoch``, from
    whose ``detected`` the arrays come; ``run_epoch`` of
    ``scripts/detection/run_swr_detection.py`` documents the two fetchers.
    ``record["kay_version_check"]`` is set, and when Spyglass's own inputs
    cannot be read ``record``'s ``status`` becomes ``"partial"`` with that
    ``reason``.

    Returns
    -------
    pd.DataFrame or None
        ``kay_version_check``'s rows of every comparison that ran, with a
        ``comparison`` column; None when neither could run.
    """
    animal, day = parse_nwb_filename(nwb_file_name)
    session = SessionIdentity(
        animal=animal, day=day, epoch=epoch_name, brain_area="HPC"
    )
    canonical = within_span(fetch_canonical_kay(nwb_file_name, epoch_name), span_s)
    compared: dict[str, tuple[str, pd.DataFrame]] = {}
    spyglass_parameters: dict | None = None
    try:
        spyglass_speed, spyglass_lfps, spyglass_rate, spyglass_parameters = (
            fetch_spyglass_kay_inputs(nwb_file_name, epoch_name)
        )
    except Exception as error:  # recorded; the detectors stand
        # Only the version-only comparison reads Spyglass's own inputs, so a
        # failure to read them (a PositionOutput row with two parents, say)
        # loses that comparison, not the epoch's inventories.
        spyglass_error: str | None = repr(error)
    else:
        spyglass_error = None
        # Kay on Spyglass's inputs is named apart from the direct Kay, so that
        # an event key names one event across both comparisons
        compared["version_only"] = (
            SPYGLASS_INPUTS_KAY,
            within_span(
                kay_on_spyglass_inputs(
                    spyglass_speed, spyglass_lfps, spyglass_rate, spyglass_parameters
                ),
                span_s,
            ),
        )
    if "kay" in succeeded:
        compared["version_and_inputs"] = ("kay", results["kay"])
    kay_check = (
        pd.concat(
            [
                kay_version_check(
                    direct,
                    canonical,
                    session=session,
                    run_id=run_id,
                    speed_time_s=position_time,
                    speed_cm_per_s=head_speed,
                    direct_detector=name,
                ).assign(comparison=comparison)
                for comparison, (name, direct) in compared.items()
            ],
            ignore_index=True,
        )
        if compared
        else None
    )
    # "unknown" when Spyglass's stored parameters could not be read
    settings_mismatch: bool | str = (
        "unknown"
        if spyglass_parameters is None
        else dict(spyglass_parameters["ripple_detection_params"])
        != dict(DETECTOR_SETTINGS["kay"])
    )
    differences = {
        "version_only": ["package version"],
        "version_and_inputs": ["package version", "inputs"]
        + (
            ["settings unknown"]
            if settings_mismatch == "unknown"
            else ["settings"]
            if settings_mismatch
            else []
        )
        # the direct Kay is normalized and filtered with the artifact mask;
        # the canonical events are not
        + ([] if artifact_dir is None else ["artifact mask"])
        # and it reads only the tetrodes R-T kept; the canonical Kay read all
        + ([] if channels.all() else ["tetrode selection (R-T)"]),
    }
    record["kay_version_check"] = {
        "spyglass_parameters": spyglass_parameters,
        "settings_mismatch": settings_mismatch,
        # what each comparison's events differ from the canonical ones in
        "differences": {name: differences[name] for name in compared},
        "counts": {} if kay_check is None else kay_check_counts(kay_check),
    }
    if spyglass_error is not None:
        record["kay_version_check"]["version_only"] = {"error": spyglass_error}
        record["status"] = "partial"
        record["reason"] = (
            "The version-only Kay check did not run: Spyglass's own Kay inputs "
            f"could not be read ({spyglass_error})."
        )
    return kay_check
