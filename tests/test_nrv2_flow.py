import numpy as np
import pytest
from landlab import RasterModelGrid
from turb2d import TurbidityCurrent2D, initialize_flow, region, Inlet, Profile


def make():
    grid = RasterModelGrid((9, 9), xy_spacing=10.)
    grid.add_field("topographic__elevation", -grid.node_x.copy(), at="node")
    return grid


def test_rotation_and_downslope():
    g = make()
    spec = dict(shape="rectangle", center=(40, 40), width=20, height=60)
    np.testing.assert_equal(region(g, **spec), g.nodes[2:7, 4])
    volume, solids = initialize_flow(g, **spec, azimuth=90, thickness=2.,
                                     speed=3., direction="downslope", concentrations=[.1, .2])
    assert volume == 1000
    np.testing.assert_allclose(solids, [100, 200])
    np.testing.assert_equal(np.flatnonzero(g.at_node["flow__depth"]), g.nodes[4, 2:7])
    assert g.at_node["flow__horizontal_velocity_at_node"][40] == 3.
    assert g.at_node["flow__vertical_velocity_at_node"][40] == 0.


def test_edge_velocity_and_threshold():
    g = make()
    initialize_flow(g, shape="circle", center=(0, 0), radius=5, thickness=1,
                    speed=2, direction=90, concentrations=[.1])
    assert g.at_link["flow__horizontal_velocity"][-1] == 0
    a = np.zeros(81)
    a[:3] = [.9, 1, 2]
    volume, solids = initialize_flow(g, shape="geotiff", thickness=a, factor=.1,
                                     concentrations=[.1])
    np.testing.assert_allclose([volume, *solids], [30, 3])


def test_profiles(tmp_path):
    path = tmp_path/"x.csv"
    path.write_text("x,0,0.5,2\n0,350,10,40\n20,10,30,60\n")
    p = Profile(path)
    np.testing.assert_allclose(p.sample(.25, np.array([0, 5]), angle=True), [0, 5])
    np.testing.assert_allclose(p.sample(1, np.array([5])), [25])
    np.testing.assert_allclose(Profile(path, legacy=True).sample(1, [0, 5, 20]), [20, 30, 40])


@pytest.mark.parametrize("location", [
    *[dict(shape="boundary", side=s, limits=(20, 60)) for s in ("west", "east", "north", "south")],
    dict(shape="rectangle", center=(30, 40), width=15, height=35),
])
def test_inlet_release(location):
    g = make()
    g.set_status_at_node_on_edges(top=2, bottom=2, left=2, right=2)
    initialize_flow(g, shape="circle", center=(40, 40), radius=26, thickness=2,
                    concentrations=[.01])
    model = TurbidityCurrent2D(g, Ds=[.0001], bedload_transport=False, model="3eq")
    ids = region(g, **location)
    saved = g.status_at_node.copy()
    inlet = Inlet(g, ids, start=.01, end=.03, height=3., concentrations=[.02], speed=.1)
    inlet.advance(model, .02)
    np.testing.assert_equal(g.status_at_node[ids], 1)
    np.testing.assert_allclose(model.h[ids], 3.)
    inlet.advance(model, .02)
    np.testing.assert_equal(g.status_at_node, saved)
    assert model.elapsed_time == pytest.approx(.04)
    assert np.isfinite(model.h).all()


def test_raster_bands_and_mask(tmp_path):
    import rasterio
    from rasterio.transform import from_origin
    from turb2d import load_terrain
    path = tmp_path / "flow.tif"
    with rasterio.open(path, "w", driver="GTiff", count=4, height=9, width=9,
                       dtype="float64", crs=32621, transform=from_origin(500000, 5000000, 10, 10)) as dst:
        data = np.zeros((4, 9, 9))
        data[:, 4, 4] = [4, .05, 3, 90]
        dst.write(data)
    terrain = load_terrain(path, spacing=10)
    g = terrain.grid
    volume, solids = initialize_flow(
        g, terrain=terrain, shape="geotiff", thickness=dict(path=path, band=1),
        concentrations=[dict(path=path, band=2)], speed=dict(path=path, band=3),
        direction=dict(path=path, band=4))
    assert volume == 400 and solids == [20]
    assert g.at_node["flow__horizontal_velocity_at_node"][40] == 3
    np.testing.assert_equal(region(g, "geotiff", terrain=terrain, mask_file=path), [40])


def test_dry_start_with_profiles(tmp_path):
    g = make()
    path = tmp_path / "v.csv"
    path.write_text("y,0,1\n0,0,2\n80,2,4\n")
    initialize_flow(g, shape="circle", center=(40, 40), radius=5, concentrations=[.01])
    model = TurbidityCurrent2D(g, Ds=[.0001], bedload_transport=False)
    ids = region(g, "depth", limits=(30, 30))
    ids = ids[2:-2]
    inlet = Inlet(g, ids, start=.01, end=1, depth_scale=.1, speed=Profile(path),
                  direction=90, concentrations=[.01])
    inlet.advance(model, .02)
    np.testing.assert_allclose(model.h[ids], 3)
    np.testing.assert_allclose(model.u_node[ids], g.node_y[ids]/40+.02)
    np.testing.assert_allclose(model.Ch_i[0, ids], .03)
