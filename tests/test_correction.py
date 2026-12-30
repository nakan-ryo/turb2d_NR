from types import SimpleNamespace
import numpy as np
import pytest
from turb2d.correction import correct
from .test_nrv2_transport import release


def example(mode, block=False):
    tc=SimpleNamespace(salt=False,number_gclass=2,wet_pwet_nodes=np.arange(3),
        nsed=2,terrain_barrier=True,negative_correction=mode,correction_residual=np.zeros(3),
        grid=SimpleNamespace(dx=1.,dy=1.,status_at_node=np.zeros(3)),h_temp=np.array([.4,1.,.4]),
        Ch_i_temp=np.array([[-.1,.4,-.2],[.2,.2,.2]]))
    ids=np.arange(3)
    tc._correction_neighbors=lambda: (np.array([0 if block else 1,2,2]),
                                       np.array([0,0,1]),ids,ids)
    return tc


@pytest.mark.parametrize("mode",["redistribute","coupled"])
def test_shared(mode):
    tc=example(mode)
    correct(tc)
    np.testing.assert_allclose(tc.Ch_i_temp[0],[0,.1,0])
    np.testing.assert_allclose(tc.Ch_i_temp[1],.2)
    assert tc.h_temp.sum()==pytest.approx(1.8)
    np.testing.assert_allclose(tc.correction_residual,0.,atol=1.e-14)


def test_shortage():
    tc=example("redistribute",True)
    correct(tc)
    np.testing.assert_allclose(tc.correction_residual,[0,.1,0])
    np.testing.assert_allclose(tc.Ch_i_temp[0],[0,.2,0])


def test_carrier():
    tc=example("coupled")
    tc.h_temp[0]=.01
    correct(tc)
    assert (tc.h_temp>=tc.Ch_i_temp.sum(axis=0)).all()
    assert tc.h_temp.sum()==pytest.approx(1.41)


def test_salt_does_not_displace_carrier():
    tc=example("coupled")
    tc.nsed=1
    tc.salt=True
    tc.Ch_i_temp[1,:]=10.
    correct(tc)
    np.testing.assert_allclose(tc.h_temp,[.4,1.,.4])


def test_unknown_correction():
    with pytest.raises(ValueError,match="negative_correction"):
        release("original","cip",negative_correction="invalid")


@pytest.mark.parametrize("mode",["coupled","redistribute"])
def test_wall(mode):
    tc=release("original","cip",barrier=True,terrain_barrier=True,
               negative_correction=mode,retain_dry=True,h_w=.1)
    for _ in range(10):
        tc.run_one_step(.1)
    wall=tc.grid.node_x>=200
    assert not tc.h[wall].any() and not tc.Ch_i[:,wall].any()
    assert tc.h.min()>=0 and tc.Ch_i.min()>=0
