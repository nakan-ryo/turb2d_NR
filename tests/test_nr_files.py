import csv
import numpy as np
from netCDF4 import Dataset
from turb2d.output import Output, NR_VARIABLES, OBS_COLUMNS
from .test_sediment_exchange import make_model


def test_nr_files(tmp_path):
    tc = make_model("GP1991field", False)
    out = Output(tmp_path, NR_VARIABLES)
    initial = out.write(tc, nr=True)
    tc.run_one_step(.25)
    snap = out.write(tc, nr=True, number=1200)
    final = out.write(tc, nr=True, number=1201, final=True)
    assert snap.name.endswith("_1200.nc") and final.name.endswith("_1201.nc")
    direct = tmp_path / "direct.nc"
    tc.save_nc(direct, nr=True, time=tc.elapsed_time)
    with Dataset(initial) as first, Dataset(final) as ds, Dataset(direct) as other:
        assert ds.data_model == "NETCDF3_64BIT_OFFSET"
        assert set(first.variables) | {"t"} == set(ds.variables) == set(other.variables)
        assert "t" not in first.variables and "t" in ds.variables
        assert "bed__active_layer_fraction_0" in ds.variables
        np.testing.assert_array_equal(ds["max_erosion_0"][0].ravel(), tc.max_erosion_i[0])
        for name in ds.variables:
            np.testing.assert_array_equal(ds[name][:], other[name][:])
    tc.save_nc(direct, variables={"max_erosion_i": "all"})
    with Dataset(direct) as ds:
        assert "max_erosion_0" in ds.variables and "flow__depth" not in ds.variables
    point = tmp_path / "obs.csv"
    for i in (1, 2):
        tc.save_point_data(point, [0., 0.], i)
    with point.open() as f:
        rows = list(csv.reader(f))
    assert rows[0] == list(OBS_COLUMNS[:6])
    assert len(rows) == 3 and all(len(row) == 6 for row in rows)


def test_final_only(tmp_path):
    tc = make_model("GP1991field", False)
    out = Output(tmp_path, {"velocity_magnitude": "final"})
    assert out.write(tc, nr=True) is None
    tc.run_one_step(.25)
    path = out.write(tc, nr=True, final=True)
    assert "flow__velocity_magnitude" not in tc.grid.at_node
    with Dataset(path) as ds:
        assert "flow__velocity_magnitude" in ds.variables
