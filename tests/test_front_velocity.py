import numpy as np
import pytest
from .test_nrv2_transport import release
from turb2d.wetdry import process_partial_wet_grids


def test_front_config(tmp_path):
    path = tmp_path / "front.yml"
    path.write_text("flow: {front_velocity_model: prescribed}")
    tc = release("original", "cip", config_path=path)
    assert tc.wetdry_model == "original"
    assert tc.front_velocity_model == "prescribed"
    assert release("original", "cip").front_velocity_model == "additive"
    assert release("nr", "cip").front_velocity_model == "prescribed"
    with pytest.raises(ValueError, match="front_velocity_model"):
        release("original", "cip", front_velocity_model="bad")


def test_prescribed_front():
    tc = release("original", "cip", front_velocity_model="prescribed")
    tc.run_one_step(.1)
    links = tc.partial_wet_horizontal_links
    assert links.size
    donor = tc.horizontally_wettest_nodes
    dest = tc.horizontally_partial_wet_nodes
    tc.h[donor], tc.h[dest], tc.Ch[donor] = 2., .5, .02
    tc.eta[donor], tc.eta[dest] = 0., 0.
    u = np.full_like(tc.u, 5.)
    for dt in (.1, .01):
        tc.dt_local = dt
        _, u, _, _ = process_partial_wet_grids(tc, tc.h, u, tc.v, tc.Ch)
        expected = tc.horizontal_direction_wettest * tc.gamma * np.sqrt(2*tc.R*tc.g*.01*1.5)
        np.testing.assert_allclose(u[links], expected)
    tc.eta[dest] = 3.
    _, u, _, _ = process_partial_wet_grids(tc, tc.h, u, tc.v, tc.Ch)
    np.testing.assert_array_equal(u[links], 0.)
