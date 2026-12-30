"""Reference volumes for the original circular release on an interior patch."""

import numpy as np
from landlab import RasterModelGrid

from turb2d import create_init_flow_region


def test_circle_flow_and_grain_volumes():
    grid = RasterModelGrid((7, 7), xy_spacing=10.0)
    create_init_flow_region(
        grid,
        initial_region_center=(30.0, 30.0),
        initial_region_radius=20.0,
        initial_flow_thickness=2.0,
        initial_flow_concentration=[0.01, 0.02, 0.03],
    )
    # Only the central 3 x 3 nodes lie strictly inside the circle.
    fields = grid.at_node
    volume = fields["flow__depth"] * grid.dx * grid.dy
    np.testing.assert_array_equal(np.flatnonzero(volume), grid.nodes[2:5, 2:5].ravel())
    np.testing.assert_allclose(volume.sum(), 1800.0)
    for i, expected in enumerate([18.0, 36.0, 54.0]):
        np.testing.assert_allclose(volume @ fields[f"flow__sediment_concentration_{i}"], expected)
    np.testing.assert_allclose(volume @ fields["flow__sediment_concentration_total"], 108.0)
