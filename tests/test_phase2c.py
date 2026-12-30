"""CIP crossing gate and retained inventory."""
import numpy as np
import pytest
from .test_nrv2_transport import release
from turb2d.wetdry import advance_front, find_wet_grids, blocked_front_links


@pytest.mark.parametrize("axis", [0,1,2,3])
def test_front_crossing(axis):
    with pytest.warns(RuntimeWarning,match="hard front gate"):
        tc = release("nr","cip",terrain_barrier=True,partial_wet_model="front_tracking")
    tc.run_one_step(.01)
    g = tc.grid
    tc.h[:] = tc.Ch[:] = tc.eta[:] = 0.
    tc.u[:] = tc.v[:] = 0.
    tc.front_ids = np.empty(0,dtype=int)
    tc.front_fraction = np.empty(0)
    j = g.nodes[15,15]
    p = g.adjacent_nodes_at_node[j,axis]
    f = g.links_at_node[j,axis]
    downstream = g.links_at_node[p,axis]
    tc.h[j], tc.Ch[j] = 10., .2
    tc.dt_local = 1.
    vel = tc.u if axis%2==0 else tc.v
    vel[f] = 5. if axis<2 else -5.
    find_wet_grids(tc)
    advance_front(tc)
    assert tc.front_fraction[tc.front_ids==p].item() == pytest.approx(.5)
    tc.h[p], tc.Ch[p] = 2., .04
    find_wet_grids(tc)
    assert downstream in blocked_front_links(tc)[axis%2]
    assert f not in blocked_front_links(tc)[axis%2]
    advance_front(tc)
    find_wet_grids(tc)
    assert downstream not in blocked_front_links(tc)[axis%2]
    assert p not in tc.front_ids


@pytest.mark.parametrize("mode", ["original","nr"])
def test_wall(mode):
    tc = release(mode,"cip",barrier=True,terrain_barrier=True,partial_wet_model="fractional")
    for _ in range(15):
        tc.run_one_step(.1)
    wall = tc.grid.node_x >= 200
    assert not wall[tc.front_ids].any()
    assert np.all(tc.h[wall]==0.) and np.all(tc.Ch_i[:,wall]==0.)
    assert np.all((tc.front_fraction>=0)&(tc.front_fraction<=1))


def test_requires_cip():
    with pytest.raises(ValueError,match="requires CIP"):
        release("nr","muscl",terrain_barrier=True,partial_wet_model="front_tracking")


def test_fractional_speed_weights_only_tracked_donors():
    from turb2d.wetdry import scale_front_speed
    tc = release("nr","cip",terrain_barrier=True,partial_wet_model="fractional")
    tc.run_one_step(.01)
    donor = tc.horizontally_wettest_nodes[0]
    tc.front_ids = np.array([donor])
    tc.front_fraction = np.array([.25])
    tc.u_temp[:] = 4.
    tc.v_temp[:] = -4.
    scale_front_speed(tc)
    np.testing.assert_array_equal(tc.u_temp[tc.partial_wet_horizontal_links],
        np.where(tc.horizontally_wettest_nodes == donor,1.,4.))
    np.testing.assert_array_equal(tc.v_temp[tc.partial_wet_vertical_links],
        np.where(tc.vertically_wettest_nodes == donor,-1.,-4.))
