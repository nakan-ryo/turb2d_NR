import numpy as np
import pytest
from .test_nrv2_transport import release
from turb2d.muscl import LIMITERS, transport


@pytest.mark.parametrize("limiter", LIMITERS)
def test_multidirectional_donor_budget(limiter):
    tc = release("original", "muscl", muscl_limiter=limiter)
    tc.run_one_step(.01)
    g = tc.grid
    j = g.nodes[15,15]
    f = g.links_at_node[j]
    tc.wet_pwet_links = f
    tc.u_temp[f] = tc.v_temp[f] = [9.,9.,-9.,-9.]
    tc.dt_local = 1.
    tc.h_temp[:] = 0.
    tc.h_temp[j] = 10.
    tc.Ch_i_temp[:] = np.array([.2,.3])[:,None]*tc.h_temp
    transport(tc)
    assert tc.h_temp.min() >= 0 and tc.Ch_i_temp.min() >= 0
    np.testing.assert_allclose(tc.h_temp[g.adjacent_nodes_at_node[j]],2.5)
    np.testing.assert_allclose(tc.Ch_i_temp, np.array([.2,.3])[:,None]*tc.h_temp)
    np.testing.assert_allclose(tc.Ch_i_temp.sum(axis=1),[2.,3.])


def test_invalid_limiter():
    with pytest.raises(ValueError, match="muscl_limiter"):
        release("original", "muscl", muscl_limiter="unknown")
