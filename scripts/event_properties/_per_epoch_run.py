"""The epochs a per-epoch measurement makes, and the end of a complete run.

The runners that write one file per epoch from the canonical event table
(``measure_event_speed.py``, ``measure_content_along_arms.py``,
``measure_content_mass_along_arms.py``, ``measure_event_start_and_rest_theta.py``,
``measure_ripple_class_structure.py``'s criterion) take their epochs from the
epoch register (:func:`epochs_to_measure`), each with the decode the event
features run recorded for it, and at the end of a complete run remove the files
of epochs outside the cohort (``runs.io.remove_unanalyzed_epoch_files``), so
their folders hold the analyzed epochs' files and nothing else
(``epoch_register.analyzed_epoch_files``, the readers' one check).
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence

from continuum_swr_replay.data_loaders.epoch_register import require_analyzed_epochs
from continuum_swr_replay.paths import STATE_SPACE_FEATURES_RUN, event_features_root
from continuum_swr_replay.runs.io import analyzed_run_epochs, read_manifest


def epochs_to_measure(
    held: Iterable[str], source: str, requested: Sequence[str] | None = None
) -> list[tuple[str, str]]:
    """The epochs to measure, each with the SHA-256 of the decode frame the
    event features run (``paths.STATE_SPACE_FEATURES_RUN``) recorded for it:
    the epoch register's analyzed epochs, or the ``requested`` ones of them.

    Parameters
    ----------
    held : iterable of str
        The epochs of the rows the measurement reads (``swr_source.event_epoch_ids``).
    source : str
        Those rows' table, for the message.
    requested : sequence of str, optional
        A partial run's epochs (``--epochs``); all analyzed epochs by default.

    Raises
    ------
    ValueError
        If the rows do not hold the analyzed epochs, no more and no fewer
        (``epoch_register.require_analyzed_epochs``); a requested epoch is not
        analyzed; or the event features run does not mark an epoch ok
        (``runs.io.analyzed_run_epochs``).
    """
    require_analyzed_epochs(held, source)
    run = event_features_root() / STATE_SPACE_FEATURES_RUN
    records = read_manifest(run)["epochs"]
    return [
        (epoch_id, records[epoch_id]["decode"]["sha256"])
        for epoch_id in analyzed_run_epochs({"epochs": records}, str(run), requested)
    ]
