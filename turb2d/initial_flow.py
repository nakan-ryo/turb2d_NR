"""Initial releases and spatial selections. Bearings clockwise from grid north."""
import numpy as np
from rasterio.enums import Resampling
from .utils import create_init_flow_region


def region(grid, shape, *, center=None, radius=None, width=None, height=None,
           azimuth=0., side=None, limits=None, terrain=None, mask_file=None,
           latitude=False):
    """Return selected node IDs. Boundary limits use grid coordinates or latitude."""
    x, y = grid.node_x, grid.node_y
    if shape in ("rectangle", "circle"):
        dx, dy = x-center[0], y-center[1]
        if shape == "circle":
            if radius <= 0:
                raise ValueError("Positive radius required")
            mask = dx**2 + dy**2 < radius**2
        else:
            if min(width, height) <= 0:
                raise ValueError("Positive width and height required")
            s, c = np.sin(np.deg2rad(azimuth)), np.cos(np.deg2rad(azimuth))
            # Exclude edge points even for rotations with round-off at 90 degrees.
            eps = 8*np.finfo(float).eps*max(width, height)
            mask = ((np.abs(c*dx-s*dy) < width/2-eps) &
                    (np.abs(s*dx+c*dy) < height/2-eps))
    elif shape == "boundary":
        ids = dict(west=grid.nodes_at_left_edge, east=grid.nodes_at_right_edge,
                   north=grid.nodes_at_top_edge, south=grid.nodes_at_bottom_edge)[side]
        coord = (y if side in ("west", "east") else x)[ids]
        if latitude:
            coord = terrain.node_to_lonlat(ids)[1]
        if limits is not None:
            ids = ids[(coord >= limits[0]) & (coord <= limits[1])]
        return ids
    elif shape == "depth":
        depth = -grid.at_node["topographic__elevation"]
        mask = (depth >= limits[0]) & (depth <= limits[1])
    elif shape == "geotiff":
        mask = terrain.read(mask_file, resampling=Resampling.nearest).ravel() > 0
    else:
        raise ValueError(f"Unknown region: {shape}")
    return np.flatnonzero(mask)


def set_velocity(grid, ids, u, v):
    """Average contributing prescribed nodes on each link, ignoring absent links."""
    neighbors = grid.links_at_node[ids]
    valid = neighbors >= 0
    links, index, counts = np.unique(neighbors[valid], return_inverse=True, return_counts=True)
    for axis, values in (("horizontal", u), ("vertical", v)):
        name = f"flow__{axis}_velocity"
        node = grid.at_node[name+"_at_node"]
        node[ids] = values
        samples = np.broadcast_to(node[ids, None], neighbors.shape)[valid]
        grid.at_link[name][links] = np.bincount(index, weights=samples)/counts


def initialize_flow(grid, *, shape, concentrations, terrain=None, thickness=0.,
                    threshold=1., factor=1., speed=0., direction=0., **geometry):
    """Scalars or node arrays; raster specifications are dict(path=..., band=...).

    Use one concentration per grain class. The threshold applies to raw raster
    thickness before scaling. A flat downslope cell has zero velocity.
    """
    def field(value, **options):
        if isinstance(value, dict):
            value = terrain.read(**value, **options)
        a = np.asarray(value, dtype=float).ravel()
        if not np.isfinite(a).all() or (a < 0).any():
            raise ValueError("Expected finite nonnegative flow data")
        return np.broadcast_to(a, (grid.number_of_nodes,))

    if not len(concentrations) or not np.isfinite([threshold, factor]).all() or min(threshold, factor) < 0:
        raise ValueError("Check grain classes, threshold and factor")
    fields = grid.at_node
    if shape == "geotiff":
        if isinstance(thickness, dict):
            thickness = terrain.read(**thickness, thickness=True)
        a = np.asarray(thickness).ravel()
        if a.size != grid.number_of_nodes:
            raise ValueError("Expected one thickness per grid node")
        h = field(np.where(a >= threshold, a * factor, 0.))
    else:
        h = np.zeros(grid.number_of_nodes)
        ids = region(grid, shape, **geometry)
        h[ids] = field(thickness)[ids]
    wet = np.flatnonzero(h > 0)
    rates = field(speed)[wet]
    if isinstance(direction, str) and direction == "downslope":
        dy, dx = np.gradient(fields["topographic__elevation"].reshape(grid.shape),
                             grid.dy, grid.dx)
        dx, dy = dx.ravel()[wet], dy.ravel()[wet]
        slope = np.hypot(dx, dy)
        scale = np.divide(-rates, slope, out=np.zeros_like(rates), where=slope > 0)
        u, v = scale*dx, scale*dy
    else:
        if isinstance(direction, dict):
            direction = terrain.read(**direction, resampling=Resampling.nearest)
        angle = np.deg2rad(np.broadcast_to(np.asarray(direction).ravel(), h.shape)[wet])
        if not np.isfinite(angle).all():
            raise ValueError("Invalid bearing")
        u, v = rates*np.sin(angle), rates*np.cos(angle)
    # Use the upstream field initializer, including reset of previous velocities.
    create_init_flow_region(grid, initial_flow_concentration=np.zeros(len(concentrations)),
                            initial_region_radius=0, initial_flow_thickness=0)
    fields["flow__depth"][:] = h
    total = fields["flow__sediment_concentration_total"]
    volumes = []
    area = grid.dx*grid.dy
    for i, value in enumerate(concentrations):
        c = fields[f"flow__sediment_concentration_{i}"]
        c[wet] = field(value)[wet]
        total[:] += c
        volumes.append(float(np.sum(h*c)*area))
    set_velocity(grid, wet, u, v)
    volume = float(h.sum()*area)
    print(f"Initial volume (m³): {volume}; suspended solids by class (m³): {volumes}")
    return volume, volumes
