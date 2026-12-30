import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin
from turb2d.terrain import load_terrain


def raster(path, west=10., step=.01, crs=4326, n=6):
    with rasterio.open(path, "w", driver="GTiff", width=n, height=n, count=1,
                       dtype="float64", crs=crs, nodata=-9999,
                       transform=from_origin(west, 40., step, step)) as dst:
        data = np.arange(n*n, dtype=float).reshape(n, n)
        data[0, 0] = -9999
        dst.write(data, 1)
    return path


@pytest.mark.parametrize("mode", ["nr", "projected"])
def test_coordinates(tmp_path, mode):
    path = raster(tmp_path/"dem.tif")
    t = load_terrain(path, mode=mode, target_crs=32632, spacing=1000)
    ids = np.arange(t.grid.number_of_nodes)
    np.testing.assert_array_equal(t.xy_to_node(*t.lonlat_to_xy(*t.node_to_lonlat(ids))), ids)
    with pytest.raises(ValueError):
        t.xy_to_node(-1e8, -1e8)
    if mode == "nr":
        assert t.grid.shape == (6, 6)
        assert t.grid.node_x[0] == 0
        assert t.read(path)[0, 0] == 30
        assert t.read(path, size=3)[-1, 0] == 0
        assert t.read(path, raw=True)[-1, 0] == -9999
        with pytest.warns(UserWarning, match="offset"):
            t.read(raster(tmp_path/"offset.tif", west=9.999))
        with pytest.raises(ValueError, match="shape"):
            t.read(raster(tmp_path/"fine.tif", step=.005, n=12))
    else:
        assert t.read(raster(tmp_path/"fine.tif", step=.005, n=12)).shape == t.grid.shape


def test_pixel_crop_and_projected_bounds(tmp_path):
    path = raster(tmp_path/"dem.tif", west=1000, step=10, crs=32632)
    for kind, bounds in [("pixels", (1, 1, 5, 4)), ("projected", (1010, -10, 1050, 20))]:
        t = load_terrain(path, spacing=10, bounds=bounds, bounds_kind=kind)
        assert t.grid.shape == (3, 4)
        assert t.grid.node_x[0] == 1015
        assert t.read(path)[0, 0] == 25
        np.testing.assert_equal(t.read(path, metres=30), t.read(path, size=3))


def test_legacy_and_filter(tmp_path, capsys):
    path = raster(tmp_path/"dem.tif")
    t = load_terrain(path, spacing=500, mode="nr", legacy_degree=(.01, .01),
                     bounds=(10., 39.94, 10.06, 40.))
    np.testing.assert_allclose(t.lonlat_to_xy(10.02, 39.97), [1000, 1500])
    t.read(path, thickness=True, size=3)
    assert "volume" in capsys.readouterr().out
    with pytest.raises(ValueError):
        load_terrain(path, spacing=500)
    with pytest.raises(ValueError):
        t.read(path, size=3, metres=10)
