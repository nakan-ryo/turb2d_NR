import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin
from landlab import RasterModelGrid
from turb2d import initialize_bed, load_terrain
from .test_sediment_exchange import make_model


DS = [180e-6, 64e-6, 30e-6]


def raster(path, values, nodata=None):
    with rasterio.open(path, "w", driver="GTiff", width=3, height=3, count=1,
                       dtype="float64", crs=32621, nodata=nodata,
                       transform=from_origin(500000, 5000000, 10, 10)) as dst:
        dst.write(np.tile(values, (3, 1)).astype(float), 1)
    return path


def test_uniform():
    g = RasterModelGrid((3, 3))
    np.testing.assert_allclose(initialize_bed(g, DS), 1/3)
    with pytest.warns(UserWarning, match="normalized"):
        f = initialize_bed(g, DS, setting_gs=[2, 2, 1])
    np.testing.assert_allclose(f[:, 0], [.4, .4, .2])
    for bad in ([1], [1, 1, -1], [0, 0, 0], [0, np.nan, 1]):
        with pytest.raises(ValueError):
            initialize_bed(g, DS, setting_gs=bad)
    np.testing.assert_allclose(g.at_node["bed__active_layer_fraction_0"], .4)


def test_mixing_and_nodata(tmp_path):
    p = raster(tmp_path/"sand.tif", [0, .5, 1], nodata=0)
    t = load_terrain(p, spacing=10)
    kw = dict(terrain=t, distribution_filename=p, mode="nr", setting_gs=[.4, .4, .2])
    with pytest.raises(ValueError, match="Missing"):
        initialize_bed(t.grid, DS, **kw)
    f = initialize_bed(t.grid, DS, nodata="raw", **kw)
    np.testing.assert_allclose(f[:, :3], [[0, .2, .4], [0, .2, .4], [1, .6, .2]])
    f = initialize_bed(t.grid, DS, nodata="fallback", fallback=[1, 0, 0], **kw)
    np.testing.assert_equal(f[:, 0], [1, 0, 0])
    f = initialize_bed(t.grid, DS, terrain=t, mode="mixture", nodata="raw",
                       distribution_filename=p, composition_a=[1, 0, 0], composition_b=[0, 1, 0])
    np.testing.assert_equal(f[:, 1], [.5, .5, 0])


def test_individual(tmp_path):
    files = [raster(tmp_path/f"{i}.tif", values)
             for i, values in enumerate(([0, .3, .4], [1, .7, .6]))]
    t = load_terrain(files[0], spacing=10)
    f = initialize_bed(t.grid, DS[:2], mode="individual", terrain=t, sediment_files=files)
    np.testing.assert_allclose(f.sum(axis=0), 1)
    np.testing.assert_allclose(f[:, 2], [.4, .6])
    with pytest.raises(ValueError, match="one raster"):
        initialize_bed(t.grid, DS, mode="individual", terrain=t, sediment_files=files)


@pytest.mark.parametrize("restricted", [True, False])
def test_original_net_erosion(restricted):
    tc = make_model("GP1991exp", False)
    tc.run_one_step(.05)
    tc.no_erosion = restricted
    nodes = tc.wet_nodes
    assert nodes.size
    tc.dt_local = .2
    tc.ustar2_node[nodes] = .1**2
    ch = np.zeros_like(tc.Ch_i)
    bed = tc.bed_thick_i.copy()
    tc.calc_deposition(np.full_like(tc.h, 3.), ch, tc.u_node, tc.v_node,
                       tc.eta.copy(), bed, np.ones_like(tc.h), out_Ch_i=ch, out_bed_thick_i=bed)
    if restricted:
        np.testing.assert_equal(ch[:, nodes], 0)
    else:
        assert np.any(ch[:, nodes] > 0)
