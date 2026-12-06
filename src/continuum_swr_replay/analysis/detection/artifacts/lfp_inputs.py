"""The reference electrodes' LFP the artifact detector reads.

``reference_lfp`` tells the reference electrodes' columns of
``get_ripple_band_inputs``'s LFP apart from the band's, as the artifact runner
(``scripts/detection/run_artifact_detection.py``) reads them for T-ref.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

__all__ = ["reference_lfp"]


def reference_lfp(
    inputs: dict[str, Any], first: int, stop: int
) -> tuple[NDArray[np.int64], NDArray]:
    """The reference electrodes' raw LFP at the band's samples ``first:stop``.

    The LFP's columns that are not band electrodes are the reference
    electrodes, raw (no reference subtracted), when the LFP holds exactly the
    band's electrodes and their references in electrode-id order; that is
    checked.

    Parameters
    ----------
    inputs : dict
        ``get_ripple_band_inputs``'s.
    first, stop : int
        The band samples kept (the span).

    Returns
    -------
    reference_ids : ndarray of int, shape (n_references,)
    reference : ndarray, shape (stop - first, n_references)
        In the LFP's stored dtype.

    Raises
    ------
    ValueError
        If the LFP's columns are not the band's electrodes and references in
        id order, so the reference columns cannot be told apart.
    """
    electrode_ids = np.asarray(inputs["electrode_ids"], dtype=np.int64)
    reference_ids = np.asarray(inputs["reference_ids"], dtype=np.int64)
    native = inputs["raw_referenced_native"]
    all_ids = np.unique(np.r_[electrode_ids, reference_ids[reference_ids >= 0]])
    if native.shape[1] != all_ids.size or not np.array_equal(
        np.searchsorted(all_ids, electrode_ids), inputs["lfp_band_elect_index"]
    ):
        raise ValueError(
            "The LFP's columns are not the band's electrodes and their reference "
            "electrodes in id order, so the reference columns cannot be told apart."
        )
    only_references = np.setdiff1d(all_ids, electrode_ids)
    rows = np.flatnonzero(np.isin(inputs["raw_timestamps"], inputs["time"]))[first:stop]
    columns = np.searchsorted(all_ids, only_references)
    return only_references, native[np.ix_(rows, columns)]
