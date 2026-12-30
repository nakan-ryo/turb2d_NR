"""Variable-specific NetCDF sampling for NRv2 cases."""
from pathlib import Path
import numpy as np
from netCDF4 import Dataset
from .wetdry import wet_mask


FIELDS = {
    "topography": "topographic__elevation",
    "flow_depth": "flow__depth",
    "velocity_x": "flow__horizontal_velocity_at_node",
    "velocity_y": "flow__vertical_velocity_at_node",
    "velocity_magnitude": "flow__velocity_magnitude",
    "surface_elevation": "flow__surface_elevation",
    "concentration_total": "flow__sediment_concentration_total",
    "bed_thickness": "bed__thickness",
    "TKE": "flow__TKE_at_node",
    "wetdry": "flow__wet",
}
GRAINS = {
    "concentration_i": "flow__sediment_concentration_",
    "bed_thickness_i": "bed__sediment_volume_per_unit_area_",
    "max_erosion_i": "max_erosion_",
    "active_layer_i": "bed__active_layer_fraction_",
}


class Output:
    """Unselected variables are omitted. Sparse time slices remain unwritten."""
    def __init__(self, folder, variables, mode="snapshot", terrain=None):
        if mode not in ("snapshot", "timeseries"):
            raise ValueError("Expected snapshot or timeseries")
        unknown = variables.keys() - (FIELDS.keys() | GRAINS.keys() | {"lonlat"})
        if unknown:
            raise ValueError(f"Unknown output fields: {unknown}")
        if not set(variables.values()) <= {"all", "none", "initial", "final", "initial_final"}:
            raise ValueError("Invalid output timing")
        if terrain is None and variables.get("lonlat", "none") != "none":
            raise ValueError("lonlat requires georeferenced terrain")
        self.folder, self.mode = Path(folder), mode
        self.terrain, self.variables = terrain, dict(variables)
        self.index = 0
        self.last = -np.inf

    def fields(self, tc, initial, final):
        g = tc.grid
        for key, when in self.variables.items():
            if not (when == "all" or initial and when in ("initial", "initial_final")
                    or final and when in ("final", "initial_final")):
                continue
            if key in GRAINS:
                for i in range(tc.number_gclass):
                    name = GRAINS[key]+str(i)
                    yield name, g.at_node[name]
            elif key == "lonlat":
                lon, lat = self.terrain.node_to_lonlat(np.arange(g.number_of_nodes))
                yield "longitude", lon
                yield "latitude", lat
            elif key == "velocity_magnitude":
                yield FIELDS[key], np.hypot(g.at_node[FIELDS["velocity_x"]],
                                            g.at_node[FIELDS["velocity_y"]])
            elif key == "wetdry":
                yield FIELDS[key], (wet_mask(tc) &
                                    (g.status_at_node != g.BC_NODE_IS_CLOSED)).astype("i1")
            elif key == "TKE":
                h = tc.h[g.nodes_at_link].mean(axis=1)
                k = np.divide(tc.Kh, h, out=np.zeros_like(h), where=h > 0)
                yield FIELDS[key], g.map_mean_of_links_to_node(k)
            elif key == "surface_elevation":
                yield FIELDS[key], tc.h + tc.eta
            else:
                yield FIELDS[key], g.at_node[FIELDS[key]]

    def write(self, tc, *, final=False, number=None, nr=False):
        seconds = float(np.asarray(tc.elapsed_time).item())
        if not np.isfinite(seconds) or (seconds < self.last or seconds == self.last and not (nr and final)):
            raise ValueError("Output times must increase")
        series = self.mode == "timeseries"
        stem = self.folder.name
        number = self.index if number is None else number
        path = self.folder / (f"{stem}.nc" if series else f"{stem}_{number:04d}.nc")
        grid = tc.grid
        index = self.index if series else 0
        if index == 0 and path.exists():
            raise FileExistsError(path)
        if nr:
            if series:
                raise ValueError("NR snapshots require snapshot mode")
            fields = list(self.fields(tc, self.index == 0, final))
            if fields:
                write_nr(tc, path, fields, seconds if final else None)
            else:
                path = None
        else:
            self._write_dataset(tc, path, index, grid, final, seconds)
        self.index += 1
        self.last = seconds
        return path

    def _write_dataset(self, tc, path, index, grid, final, seconds):
        with Dataset(path, "a" if index else "w", format="NETCDF4") as ds:
            if index == 0:
                ds.createDimension("time", None)
                t = ds.createVariable("time", "f8", ("time",))
                t.setncatts(dict(units="seconds since 1970-01-01 00:00:00", axis="T",
                                 standard_name="time", calendar="standard"))
                for name, axis, values in (("ni", "X", grid.node_x.reshape(grid.shape)[0]),
                                           ("nj", "Y", grid.node_y.reshape(grid.shape)[:, 0])):
                    ds.createDimension(name, len(values))
                    coord = ds.createVariable(name, "f8", (name,))
                    coord.setncatts(dict(axis=axis, units="m"))
                    coord[:] = values
            for name, data in self.fields(tc, self.index == 0, final):
                if name not in ds.variables:
                    var = ds.createVariable(name, data.dtype, ("time", "nj", "ni"),
                                            zlib=True, complevel=2,
                                            chunksizes=(1, min(256, grid.shape[0]), min(256, grid.shape[1])))
                    if name.startswith("max_erosion_"):
                        var.setncatts(dict(units="m", long_name="Minimum bed change since start (negative erosion)"))
                    if name in ("longitude", "latitude"):
                        var.units = "degrees_east" if name == "longitude" else "degrees_north"
                ds[name][index] = data.reshape(grid.shape)
            ds["time"][index] = seconds


def write_nr(tc, path, fields, time=None, format="NETCDF3_64BIT"):
    """Use the same Landlab writer and field layout as NR."""
    from landlab.io.netcdf import write_netcdf
    grid = tc.grid
    previous = {}
    names = []
    try:
        for name, data in fields:
            names.append(name)
            if name not in grid.at_node or grid.at_node[name] is not data:
                previous[name] = grid.at_node[name] if name in grid.at_node else None
                grid.at_node[name] = data
        if not names:
            raise ValueError("NR snapshot has no selected fields")
        write_netcdf(str(path), grid, names=names, at="node", time=time, format=format)
    finally:
        for name, old in previous.items():
            if old is None:
                grid.delete_field("node", name)
            else:
                grid.at_node[name] = old


NR_VARIABLES = dict.fromkeys(("topography", "flow_depth", "velocity_x", "velocity_y",
                              "concentration_total", "bed_thickness", *GRAINS), "all")
OBS_COLUMNS = ("velocity", "depth", "ew", "sediment_concentration", "sediment_volume",
               "es", "max_erosion", "time_s")


def point_row(tc, j, variables, seconds):
    values = (np.hypot(tc.u_node[j], tc.v_node[j]), tc.h[j], tc.ew_node[j],
              tc.C_i[:, j].tolist(), tc.bed_thick_i[:, j].tolist(), tc.es[:, j].tolist(),
              tc.max_erosion_i[:, j].tolist(), np.asarray(seconds).item())
    return [v for k, v in zip(OBS_COLUMNS, values) if variables.get(k)]
