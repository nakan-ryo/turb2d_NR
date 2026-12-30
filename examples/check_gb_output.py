"""Audit one or more NRv2 --gb-check series. Exit 1 for physical anomalies."""
import argparse
import csv
from pathlib import Path
import sys

from netCDF4 import Dataset
import numpy as np


def audit(path):
    with Dataset(path) as ds:
        def read(key, index=slice(None)):
            a = ds[key][index]
            if np.ma.is_masked(a) or not np.isfinite(a).all():
                raise ValueError(f"{path}: missing or nonfinite values in {key}")
            return np.asarray(a)
        t = read("time")
        np.testing.assert_allclose(t, np.arange(61))
        h = read("flow__depth")
        speed = read("flow__velocity_magnitude")
        area = np.diff(read("ni"))[0]*np.diff(read("nj"))[0]
        c = np.stack([read(f"flow__sediment_concentration_{i}") for i in range(3)])
        for i in range(3):
            bed = read(f"bed__sediment_volume_per_unit_area_{i}")
            erosion = read(f"max_erosion_{i}", -1)
            if np.any(erosion > np.minimum(0., bed.min(axis=0)) + 1e-12):
                raise ValueError(f"{path}: inconsistent maximum erosion for class {i}")
        total = c.sum(axis=0)
        peak = np.unravel_index(total.argmax(), total.shape)
        return dict(case=path.stem, frames=len(t), rows=h.shape[1], cols=h.shape[2],
                    initial_km3=h[0].sum()*area/1e9, final_km3=h[-1].sum()*area/1e9,
                    min_h=h.min(), max_h=h.max(), max_speed=speed.max(),
                    min_c=c.min(), max_total_c=total.max(), peak_t=t[peak[0]],
                    peak_h=h[peak], above_one=int((total > 1).sum()),
                    max_c_h_gt_1m=total[h > 1].max())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", nargs="+", type=Path)
    rows = [audit(p) for p in parser.parse_args().files]
    writer = csv.DictWriter(sys.stdout, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)
    sys.exit(int(any(r["above_one"] or r["min_h"] < 0 or r["min_c"] < 0 for r in rows)))
