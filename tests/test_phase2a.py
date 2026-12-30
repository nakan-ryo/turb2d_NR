"""Terrain-limited front: retained dry inventory, face symmetry and overtopping."""
import numpy as np
import pytest
from .test_nrv2_transport import release
from turb2d.wetdry import find_wet_grids, blocked_front_links


@pytest.mark.parametrize("transport", ["cip","conservative","muscl"])
@pytest.mark.parametrize("wetdry", ["original","nr"])
@pytest.mark.parametrize("axis", ["x","y"])
def test_wall_and_rewet(transport,wetdry,axis):
    tc=release(wetdry,transport,terrain_barrier=True,retain_dry=True)
    g=tc.grid
    coord=getattr(g,"node_"+axis)
    wall=coord>=200
    tc.eta[wall]=20.
    tc.S[:]=g.calc_grad_at_link(tc.eta)
    for _ in range(12):
        tc.run_one_step(.1)
    assert np.isfinite(tc.h).all()
    assert not np.intersect1d(tc.partial_wet_nodes,np.flatnonzero(wall)).size
    np.testing.assert_array_equal(tc.h[wall],0.)
    np.testing.assert_array_equal(tc.Ch_i[:,wall],0.)
    bh,bv=blocked_front_links(tc)
    assert len(bh)+len(bv)>0
    np.testing.assert_array_equal(tc.u[bh],0.)
    np.testing.assert_array_equal(tc.v[bv],0.)
    tc.eta[wall]=-.01*g.node_x[wall]
    tc.S[:]=g.calc_grad_at_link(tc.eta)
    for _ in range(8):
        tc.run_one_step(.1)
    assert tc.h[wall].max()>0
    assert (tc.Ch_i[:,wall].sum(axis=1)>0).all()


def test_dry_storage_without_nr_mask():
    tc=release("original","cip",retain_dry=True,terrain_barrier=True)
    j=tc.grid.nodes[5,5]
    tc.h[j]=.001
    for i,c in enumerate([.01,.02]):
        tc.grid.at_node[f"flow__sediment_concentration_{i}"][j]=c
    for _ in range(5):
        tc.run_one_step(.1)
    assert j in tc.dry_nodes
    assert tc.h[j]==pytest.approx(.001)
    np.testing.assert_allclose(tc.Ch_i[:,j],[1.e-5,2.e-5])
    assert tc.phi_link is None


def test_two_inflows_and_single_open_face():
    tc=release("original","cip",terrain_barrier=True,retain_dry=True)
    tc.run_one_step(.01)
    j=tc.grid.nodes[15,15]
    tc.h[j]=tc.Ch[j]=0.
    tc.eta[:]=0.
    tc.eta[j]=1.
    tc.h[j-1]=1.
    tc.h[j+1]=2.
    find_wet_grids(tc)
    assert j in tc.partial_wet_nodes
    blocked=blocked_front_links(tc)[0]
    assert tc.west_link_at_node[j] in blocked
    assert tc.east_link_at_node[j] not in blocked
    tc.eta[j]=0.
    find_wet_grids(tc)
    _,_,nodes,_,counts=tc.front_maps[0]
    assert counts[nodes==j].item()==2


@pytest.mark.parametrize("transport", ["cip", "conservative", "muscl"])
def test_low_step_and_diagonal_corner(transport):
    tc = release("original", transport, terrain_barrier=True, retain_dry=True)
    g = tc.grid
    high = (g.node_x >= 200) & (g.node_y >= 150)
    low = (g.node_x >= 200) & ~high
    tc.eta[high] = 20.
    tc.eta[low] = -1.
    tc.S[:] = g.calc_grad_at_link(tc.eta)
    for _ in range(15):
        tc.run_one_step(.1)
    assert tc.h[low].max() > 0.
    np.testing.assert_array_equal(tc.h[high], 0.)
    np.testing.assert_array_equal(tc.Ch_i[:, high], 0.)


def test_partial_wet_does_not_replace_retained_inventory():
    tc = release("original", "conservative", terrain_barrier=True, retain_dry=True)
    tc.run_one_step(.01)
    j = tc.grid.nodes[15, 20]
    tc.h[j] = .005
    tc.Ch_i[:, j] = [.00005, .0001]
    tc.Ch[j] = tc.Ch_i[:, j].sum()
    tc.eta[j] = 10.
    find_wet_grids(tc)
    assert j in tc.dry_nodes
    tc.eta[j] = -2.
    find_wet_grids(tc)
    assert j in tc.partial_wet_nodes
    np.testing.assert_equal(tc.Ch_i[:, j], [.00005, .0001])
    tc.h[j] = .5
    find_wet_grids(tc)
    assert j in tc.wet_nodes
