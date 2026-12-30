"""Finite releases without source terms on a closed sloping bed."""
import pytest
from turb2d.wetdry import wet_mask
from landlab import RasterModelGrid
import numpy as np
from turb2d import TurbidityCurrent2D,create_init_flow_region


def release(w,tr,barrier=False,**kw):
    g=RasterModelGrid((31,41),xy_spacing=10.)
    g.set_closed_boundaries_at_grid_edges(True,True,True,True)
    z=-.01*g.node_x.copy()
    if barrier:z[g.node_x>=200]=20
    g.add_field("topographic__elevation",z,at="node")
    create_init_flow_region(g,[.01,.02],2.,45.,(150.,150.))
    return TurbidityCurrent2D(g,Ds=[.0001,.00005],wetdry_model=w,scalar_transport=tr,water_entrainment=False,water_detrainment=False,suspension=False,**kw)


@pytest.mark.parametrize("wetdry", ["original", "nr"])
@pytest.mark.parametrize("transport", ["cip", "conservative", "muscl"])
@pytest.mark.parametrize("model", ["3eq", "4eq"])
def test_closed_release(wetdry, transport, model):
    tc = release(wetdry, transport, model=model)
    before = np.r_[tc.h.sum(), tc.Ch_i.sum(axis=1)]
    for _ in range(20):
        tc.run_one_step(.1)
    assert np.isfinite(tc.h).all() and np.isfinite(tc.Ch_i).all()
    assert np.max(tc.grid.node_x[tc.h > .01]) > 190
    after = np.r_[tc.h.sum(), tc.Ch_i.sum(axis=1)]
    if transport in ("conservative", "muscl"):
        np.testing.assert_allclose(after, before, rtol=1e-12)
    if wetdry == "nr" or transport in ("conservative", "muscl"):
        assert tc.h.min() >= 0. and tc.Ch_i.min() >= 0.


@pytest.mark.parametrize("transport", ["cip", "conservative", "muscl"])
def test_high_ridge(transport):
    tc = release("nr", transport, barrier=True)
    for _ in range(10):
        tc.run_one_step(.1)
    blocked = tc.grid.node_x >= 200
    np.testing.assert_equal(tc.h[blocked], 0.)
    np.testing.assert_equal(tc.Ch_i[:, blocked], 0.)


def test_nr_threshold_and_dry_inventory():
    tc = release("nr", "conservative")
    tc.h[100] = 1.
    tc.Ch[100] = .95*tc.Ch_w
    assert wet_mask(tc)[100]
    tc.h[100] = .001
    tc.grid.at_node["flow__sediment_concentration_0"][100] = .01
    tc.run_one_step(.01)
    assert tc.h[100] == pytest.approx(.001)
    assert tc.Ch_i[0, 100] == pytest.approx(.00001)


@pytest.mark.parametrize("ref,ratio", [(1., .1), (.05, 1.)])
def test_jameson_scaling(ref, ratio):
    fields = []
    for value in (None, ref):
        tc = release("original", "cip", jameson_reference_dt=value, dt_local_limit=2., alpha=.4)
        assert tc.calc_time_step() == pytest.approx(.2)
        tc.run_one_step(.1)
        fields.append(tc.jameson.eps_link.copy())
    assert fields[0].max() > 0.
    np.testing.assert_allclose(fields[1], ratio * fields[0])


@pytest.mark.parametrize("ref", [0., -1., np.nan, np.inf])
def test_invalid_reference(ref):
    with pytest.raises(ValueError, match="jameson_reference_dt"):
        release("nr", "cip", jameson_reference_dt=ref)



@pytest.mark.parametrize("value", [-.1, True, np.nan, np.inf, "bad"])
def test_bad_scalar_coefficient(value):
    with pytest.raises(ValueError, match="kappa_scalar"):
        release("nr","cip",kappa_scalar=value)


def test_independent_filter(tmp_path):
    cfg = tmp_path / "test.yml"
    cfg.write_text("flow: {kappa: 0.05, kappa_scalar: 0.005}")
    a = release("nr","cip",kappa=.05)
    b = release("nr","cip",config_path=cfg)
    c = release("nr","cip",config_path=cfg,kappa_scalar=None)
    for model in (a,b,c):
        model.run_one_step(.1)
    assert a.jameson.eps_link.max()>0
    np.testing.assert_allclose(b.jameson.eps_link,.1*a.jameson.eps_link)
    for attr in ("eps_node_horiz","eps_node_vert"):
        np.testing.assert_array_equal(getattr(a.jameson,attr),getattr(b.jameson,attr))
    np.testing.assert_array_equal(a.h,c.h)
    np.testing.assert_array_equal(a.Ch_i,c.Ch_i)
