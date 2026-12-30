"""NRv2 entrainment, viscosity and tracer regression cases."""
import numpy as np
import pytest
from landlab import RasterModelGrid

from turb2d import TurbidityCurrent2D, create_init_flow_region
from turb2d.sediment_func import get_es, get_ws

D = np.array([.00018, .000064, .00003])
R, G, NU = 1.65, 9.81, 1.763e-6


def make(**kw):
    grid = RasterModelGrid((13, 13), xy_spacing=10.)
    grid.add_field("topographic__elevation", -.01*grid.node_x, at="node")
    create_init_flow_region(grid, [.003, .006, .008], 2., 35., (60., 60.))
    return TurbidityCurrent2D(grid, Ds=D, **kw)


@pytest.mark.parametrize("name,a,alpha,beta,threshold,cap", [
    ("Traer2012", 1.3e-7, .68, 2.8, 0., .3),
    ("NRv2", 1.3e-7, .6, 2.8, 5., .07),
    ("NRv4", 7.7e-5, .6, 1.5, 5., .07),
])
def test_gp(name, a, alpha, beta, threshold, cap):
    u = np.array([0., .001, .02, .1, .5])
    rp = np.sqrt(R*G*D)*D/NU
    z = (rp**alpha/get_ws(R, G, D, NU))[:, None]*u
    z[z <= threshold] = 0
    ref = .8*a*z**beta/(1+a/cap*z**beta)
    config = dict(camax=cap, p_coef=.8)
    np.testing.assert_allclose(get_es(R, G, D, NU, u, name, parameters=config), ref)
    config.update(a=a, alpha=alpha, beta=beta, z_threshold=threshold)
    np.testing.assert_allclose(get_es(R, G, D, NU, u, "generalized_gp", parameters=config), ref)


def test_fukuda():
    u = np.array([.04, .1])
    speed = np.array([.8, 1.])
    ew = np.array([.03, 0.])
    ws = get_ws(R, G, D, NU)[:, None]
    power = (u*u*speed + ew*speed**3/2)/(G*R*2*(ws+ew*speed/2))
    es = get_es(R, G, D, NU, u, "Fukuda2023", depth=2., speed=speed, ew=ew, r0=2.)
    np.testing.assert_allclose(es, .022*power**.49)


@pytest.mark.parametrize("name", ["NRv2", "NRv4", "Traer2012", "Fukuda2023", "generalized_gp"])
@pytest.mark.parametrize("model", ["3eq", "4eq"])
def test_salt_exchange(name, model):
    tc = make(salt=True, model=model, sed_entrainment_func=name, no_erosion=False,
              limit_bedload=True, eddy_viscosity_model="shear_velocity")
    assert tc.ws[-1, 0] == 0
    assert tc.Ch.max() == pytest.approx(.034)
    for _ in range(3):
        tc.run_one_step(.02)
    assert np.isfinite(tc.h).all()
    np.testing.assert_equal(tc.bed_active_layer[-1], 0)
    np.testing.assert_allclose(tc.bed_active_layer[:-1].sum(axis=0), 1)
    np.testing.assert_equal(tc.bed_thick_i[-1], 0.)
    np.testing.assert_equal(tc.es[-1], 0.)
    assert tc.Ch_i[-1].max() > 0


@pytest.mark.parametrize("model", ["3eq", "4eq"])
def test_shear_velocity_default(model):
    tc = make(model=model)
    assert tc.resolved_config["eddy_viscosity_model"] == "shear_velocity"
    v = np.ones_like(tc.Cf_link)
    tc.Cf_link[:] = .002
    np.testing.assert_allclose(tc.calc_nu_t(3*v, 4*v, 2*v), tc.karman/6*5*2*np.sqrt(.002))
    with pytest.raises(ValueError, match="shear_velocity"):
        make(model=model, eddy_viscosity_model="original")


def test_config_and_diffusion(tmp_path):
    path = tmp_path/"test.yml"
    path.write_text("flow: {sed_entrainment_func: NRv2, ewc: 0.0, karman: 0.3, "
                    "eddy_viscosity_model: shear_velocity}\nsediment_entrainment: {camax: 0.07}")
    tc = make(config_path=path)
    assert tc.resolved_config["sediment_entrainment"]["camax"] == .07
    assert tc.sediment_entrainment["beta"] == 2.8
    v = np.ones_like(tc.Cf_link)
    tc.Cf_link[:] = .002
    np.testing.assert_allclose(tc.calc_nu_t(3*v, 4*v, 2*v), .3/6*5*2*np.sqrt(.002))
    tc.run_one_step(.02)
    np.testing.assert_equal(tc.ew_node, 0.)
    np.testing.assert_equal(tc.ew_link, 0.)


@pytest.mark.parametrize("options", [dict(camax=0), dict(alpha=np.nan), dict(typo=1)])
def test_invalid_options(options):
    with pytest.raises(ValueError):
        make(sediment_entrainment=options)


def test_salt_only_no_bed_exchange():
    g = RasterModelGrid((13, 13), xy_spacing=10.)
    g.add_zeros("topographic__elevation", at="node")
    create_init_flow_region(g, [.01], 2., 35., (60., 60.))
    tc = TurbidityCurrent2D(g, Ds=[0.], salt=True)
    tc.run_one_step(.01)
    np.testing.assert_equal(tc.bed_active_layer, 0.)
    np.testing.assert_equal(tc.bed_thick_i, 0.)
    assert np.isfinite(tc.h).all()
    assert tc.Ch.max() > 0


def test_nr_yaml_keys(tmp_path):
    path = tmp_path / "nr.yml"
    path.write_text("flow: {sed_entrainment_func: NRv2, p_coef: 0.8, camax: 0.07, "
                    "no_erosion_Ds: [], duration: 0}\ngrid: {spacing: 10}")
    tc = make(config_path=path)
    assert tc.sediment_entrainment["p_coef"] == .8
    assert tc.sediment_entrainment["camax"] == .07
    assert make(config_path=path, sed_entrainment_func="GP1991field").sediment_entrainment["p_coef"] == .1
    path.write_text("flow: {no_erosion_Ds: [0]}")
    with pytest.raises(ValueError, match="no_erosion_Ds"):
        make(config_path=path)
