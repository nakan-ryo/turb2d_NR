"""Time-dependent fixed-value inlet conditions on Landlab grids."""
import csv
import numpy as np
from .initial_flow import set_velocity


def _blend(a, b, fraction, angle):
    delta = b-a
    if angle:
        return (a + fraction*((delta+180) % 360-180)) % 360
    return a + fraction*delta


class Profile:
    """CSV rows: deg (latitude), x, y or lon. Remaining headers are seconds."""

    def __init__(self, path, *, legacy=False, limits=None):
        with open(path, encoding="utf-8-sig", newline="") as stream:
            rows = csv.reader(stream)
            axis, *times = next(rows)
            table = np.asarray([row for row in rows if row], dtype=float)
        self.axis = axis.strip()
        if self.axis not in ("deg", "lon", "x", "y"):
            raise ValueError("Expected deg, lon, x or y")
        if limits is not None:
            table = table[(table[:, 0] >= limits[0]) & (table[:, 0] <= limits[1])]
        self.times = np.asarray(times, dtype=float)
        if (not table.size or not times or table.shape[1] != len(times)+1 or
                not np.isfinite(table).all() or not np.isfinite(self.times).all() or
                np.any(np.diff(self.times) <= 0)):
            raise ValueError("Invalid profile data or times")
        self.legacy = legacy
        if not legacy:
            table = table[np.argsort(table[:, 0])]
            if np.any(np.diff(table[:, 0]) == 0):
                raise ValueError("Duplicate profile coordinates")
        self.coords, self.values = table[:, 0], table[:, 1:]

    def sample(self, seconds, coords, *, angle=False):
        """Linear interpolation, holding endpoint values outside the data range."""
        times = self.times
        if self.legacy:
            seconds = times[0] + int(seconds)
        t = np.interp(seconds, times, np.arange(len(times)))
        i = int(t)
        a = _blend(self.values[:, i], self.values[:, min(i+1, len(times)-1)], t-i, angle)
        if self.legacy:
            p = np.linspace(0, len(a)-1, len(coords))
        else:
            p = np.interp(coords, self.coords, np.arange(len(a)))
        j = p.astype(int)
        return _blend(a[j], a[np.minimum(j+1, len(a)-1)], p-j, angle)


class Inlet:
    """Time in seconds relative to start. Use advance instead of run_one_step."""

    def __init__(self, grid, ids, *, start=0., end, height=None, depth_scale=None,
                 speed=0., direction=90., concentrations, terrain=None):
        self.grid = grid
        self.ids = np.asarray(ids, dtype=int).ravel()
        if (not len(self.ids) or np.any(self.ids < 0) or np.any(self.ids >= grid.number_of_nodes)
                or not np.isfinite([start, end]).all() or not 0 <= start < end):
            raise ValueError("Invalid inlet region or interval")
        if (height is None) == (depth_scale is None):
            raise ValueError("Specify either height or depth_scale")
        self.start, self.end = start, end
        self.height, self.depth_scale = height, depth_scale
        self.speed, self.direction = speed, direction
        self.concentrations = concentrations
        self.coords = dict(x=grid.node_x[self.ids], y=grid.node_y[self.ids])
        if terrain is not None:
            self.coords["lon"], self.coords["deg"] = terrain.node_to_lonlat(self.ids)
        self.previous = None

    @staticmethod
    def _refresh(model):
        # Landlab 2.8 retains these two cached arrays after status changes.
        for suffix in ("links", "anchor_node"):
            vars(model.grid).pop("_fixed_gradient_boundary_node_" + suffix, None)
        model.neighbor_flag = False

    def apply(self, model, now):
        g, ids = self.grid, self.ids
        if model.grid is not g or len(self.concentrations) != model.number_gclass:
            raise ValueError("Check inlet grid and concentration count")
        if not self.start <= now < self.end:
            if self.previous is not None:
                g.status_at_node[ids] = self.previous
                self.previous = None
                self._refresh(model)
            return

        def value(spec, angle=False):
            if isinstance(spec, Profile):
                if spec.axis not in self.coords:
                    raise ValueError("Geographic profiles require terrain")
                spec = spec.sample(now-self.start, self.coords[spec.axis], angle=angle)
            a = np.broadcast_to(np.asarray(spec, dtype=float), ids.shape)
            if not np.isfinite(a).all():
                raise ValueError("Nonfinite inlet data")
            return a

        h = (value(self.height) if self.depth_scale is None else
             value(self.depth_scale)*np.maximum(-model.eta[ids], 0.))
        c = np.stack([value(v) for v in self.concentrations])
        if np.any(h < 0) or np.any(c < 0):
            raise ValueError("Negative inlet height or concentration")
        speed = value(self.speed)
        angle = np.deg2rad(value(self.direction, True))
        if self.previous is None:
            self.previous = g.status_at_node[ids].copy()
            g.status_at_node[ids] = g.BC_NODE_IS_FIXED_VALUE
            self._refresh(model)
        model.h[ids] = h
        model.C_i[:, ids] = c
        model.Ch_i[:, ids] = c*h
        model.C[ids] = c.sum(axis=0)
        model.Ch[ids] = model.C[ids]*h
        for i, values in enumerate(c):
            g.at_node[f"flow__sediment_concentration_{i}"][ids] = values
        g.at_node["flow__sediment_concentration_total"][ids] = model.C[ids]
        set_velocity(g, ids, speed*np.sin(angle), speed*np.cos(angle))

    def advance(self, model, dt):
        """Stop at switches, sampling the imposed fields at each active CFL step."""
        if not np.isfinite(dt) or dt <= 0:
            raise ValueError("Expected a positive finite interval")
        stop = float(np.asarray(model.elapsed_time).item()) + dt
        while model.elapsed_time < stop:
            now = float(np.asarray(model.elapsed_time).item())
            self.apply(model, now)
            target = min(t for t in (stop, self.start, self.end) if t > now)
            step = target-now
            if self.previous is not None:
                step = min(step, model.calc_time_step())
            model.run_one_step(dt=step)
            if model.elapsed_time <= now:
                raise RuntimeError("Inlet integration did not advance")
        self.apply(model, float(np.asarray(model.elapsed_time).item()))
