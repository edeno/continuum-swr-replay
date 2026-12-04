"""Which tracker made each cohort epoch's position (READ-ONLY Spyglass fetches, raw NWB read with h5py).

For each of the 242 epochs: the PositionIntervalMap interval, whether a DLCPosV1
PositionOutput entry exists (data_loaders/position.py:277-299 uses it when it does),
whether IntervalPositionInfo 'default_decoding' exists, the RawPosition object ids
of the interval, and the raw NWB spatial series (processing/behavior/position/*)
that overlap the epoch's decode frame: name, shape, conversion, sampling interval,
whether the series' object id is one RawPosition names.
Writes tables/position_sources.csv. Nothing is written to the database.
"""

from __future__ import annotations

import h5py
import numpy as np
import pandas as pd
from common import TABLES, cohort, dot_path

from continuum_swr_replay.decoding.identifiers import parse_epoch_name


def raw_series(nwb_path: str, t0: float, t1: float) -> list[dict]:
    out = []
    with h5py.File(nwb_path, "r") as f:
        g = f["processing/behavior/position"]
        for name in g:
            s = g[name]
            ts = s["timestamps"]
            first, last = float(np.nanmin(ts[:200])), float(np.nanmax(ts[-200:]))
            if first < t1 and last > t0:
                out.append(dict(name=name, shape=s["data"].shape, conversion=float(s["data"].attrs["conversion"]),
                                dt=float(np.nanmedian(np.diff(ts[:2000]))), object_id=s.attrs["object_id"],
                                description=s.attrs.get("description", ""), first=first, last=last))
    return out


def main():
    from spyglass.common import Nwbfile, PositionIntervalMap, RawPosition
    from spyglass.common.common_position import IntervalPositionInfo
    from spyglass.position import PositionOutput

    rows = []
    for r in cohort().itertuples():
        epoch = parse_epoch_name(r.epoch)[0]
        pin = (PositionIntervalMap & {"nwb_file_name": r.nwb_file_name, "interval_list_name": r.epoch}).fetch1(
            "position_interval_name")
        n_dlc = len(PositionOutput().merge_restrict() & {"nwb_file_name": r.nwb_file_name, "source": "DLCPosV1",
                                                           "epoch": epoch})
        n_ipi = len(IntervalPositionInfo & {"nwb_file_name": r.nwb_file_name, "interval_list_name": pin,
                                             "position_info_param_name": "default_decoding"})
        oids = set((RawPosition.PosObject & {"nwb_file_name": r.nwb_file_name, "interval_list_name": pin}).fetch(
            "raw_position_object_id"))
        t = pd.read_pickle(dot_path(r.epoch_id)).index
        ser = raw_series(Nwbfile.get_abs_path(r.nwb_file_name), float(t[0]), float(t[-1]))
        rows.append(dict(epoch_id=r.epoch_id, nwb_file_name=r.nwb_file_name, animal=r.animal, epoch=r.epoch,
                         position_interval=pin, n_dlc=n_dlc, n_interval_position_info=n_ipi,
                         n_rawposition_objects=len(oids), raw_series=";".join(s["name"] for s in ser),
                         raw_shape=";".join(str(s["shape"]) for s in ser),
                         raw_description=";".join(str(s["description"]) for s in ser),
                         conversion=";".join(f"{s['conversion']:.6g}" for s in ser),
                         raw_dt_s=";".join(f"{s['dt']:.5f}" for s in ser),
                         series_in_rawposition=";".join(str(s["object_id"] in oids) for s in ser),
                         frame_t0=float(t[0]), frame_t1=float(t[-1])))
        print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(TABLES / "position_sources.csv", index=False)


if __name__ == "__main__":
    main()
