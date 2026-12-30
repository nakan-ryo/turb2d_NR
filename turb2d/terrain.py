"""GeoTIFF case geometry. Arrays are always returned south to north."""
from dataclasses import dataclass
import warnings

import numpy as np
import rasterio
from landlab import RasterModelGrid
from rasterio.crs import CRS
from rasterio.transform import from_origin
from rasterio.warp import transform, transform_bounds, reproject, Resampling
from scipy.ndimage import median_filter, generic_filter


def _convert(x, y, source, target):
    x, y = np.broadcast_arrays(x, y)
    a, b = transform(source, target, x.ravel(), y.ravel())
    return np.asarray(a).reshape(x.shape), np.asarray(b).reshape(x.shape)


def _smooth(data, size, metres, spacing):
    if size is not None and metres is not None:
        raise ValueError("Choose pixels or metres, not both")
    if metres is not None:
        size = np.maximum(1, np.rint(np.asarray(metres) / spacing))
        if np.any(np.asarray(metres) <= 0):
            raise ValueError("Filter distances must be positive")
    if size is None:
        return data
    shape = np.broadcast_to(size, (2,))
    if not np.all(np.isfinite(shape) & (shape >= 1) & (shape == np.floor(shape))):
        raise ValueError("Expected positive integer filter dimensions (rows, columns)")
    shape = tuple(shape.astype(int))
    missing = ~np.isfinite(data)
    if not missing.any():
        return median_filter(data, size=shape)
    def valid_median(values):
        valid = values[np.isfinite(values)]
        return np.median(valid) if valid.size else np.nan
    result = generic_filter(data, valid_median, size=shape)
    result[missing] = np.nan
    return result


def _geometry(src):
    t = src.transform
    if not src.crs or t.b or t.d or t.a <= 0 or t.e >= 0:
        raise ValueError("Expected a north-up GeoTIFF with a CRS")
    return t.a, -t.e


def _crop(src, bounds, crs):
    dx, dy = _geometry(src)
    left, bottom, right, top = transform_bounds(crs, src.crs, *bounds)
    def index(value):
        return round(value) if abs(value-round(value)) < 1e-9 else int(value)
    x0, x1 = np.clip([index((x-src.bounds.left)/dx) for x in (left, right)], 0, src.width)
    y0, y1 = np.clip([index((y-src.bounds.bottom)/dy) for y in (bottom, top)], 0, src.height)
    if x1 <= x0 or y1 <= y0:
        raise ValueError("Empty crop")
    return rasterio.windows.Window(x0, src.height-y1, x1-x0, y1-y0)


@dataclass
class Terrain:
    grid: RasterModelGrid
    mode: str
    crs: CRS
    affine: object
    bounds: tuple
    bounds_crs: CRS
    legacy_degree: tuple = None

    def lonlat_to_xy(self, lon, lat):
        """Use longitude first. NR local distances reproduce metre rounding."""
        if self.legacy_degree is not None:
            return tuple(np.round((np.asarray(v)-o)*self.grid.dx/d)
                         for v, o, d in zip((lon, lat), self.bounds, self.legacy_degree))
        x, y = _convert(lon, lat, "EPSG:4326", self.crs)
        if self.mode == "nr":
            x = (x-self.affine.c)/self.affine.a - .5
            y = self.grid.shape[0] - .5 - (y-self.affine.f)/self.affine.e
            return x*self.grid.dx, y*self.grid.dy
        return x, y

    def xy_to_node(self, x, y):
        """Nearest node. Reject points outside the raster footprint."""
        g = self.grid
        x, y = np.broadcast_arrays(x, y)
        col = np.floor((x-g.node_x[0])/g.dx + .5)
        row = np.floor((y-g.node_y[0])/g.dy + .5)
        if not np.all((col >= 0) & (col < g.shape[1]) & (row >= 0) & (row < g.shape[0])):
            raise ValueError("Point outside terrain")
        return g.nodes[row.astype(int), col.astype(int)]

    def node_to_lonlat(self, node):
        g = self.grid
        x, y = g.node_x[node], g.node_y[node]
        if self.legacy_degree is not None:
            return tuple(o + v*d/g.dx for v, o, d in zip((x, y), self.bounds, self.legacy_degree))
        if self.mode == "nr":
            x, y = self.affine * (x/g.dx+.5, g.shape[0]-.5-y/g.dy)
        return _convert(x, y, self.crs, "EPSG:4326")

    def read(self, path, *, band=1, size=None, metres=None, raw=False,
             fill=0., resampling=Resampling.bilinear, thickness=False):
        """Read an auxiliary field. raw=True retains numeric NoData codes."""
        with rasterio.open(path) as src:
            _geometry(src)
            if self.mode == "nr":
                win = _crop(src, self.bounds, self.bounds_crs)
                if (win.height, win.width) != self.grid.shape:
                    raise ValueError(f"NR raster shape mismatch: {path}")
                t = src.window_transform(win)
                if src.crs != self.crs or not t.almost_equals(self.affine, precision=1e-10):
                    warnings.warn(f"NR raster grid offset: {path}", stacklevel=2)
                a = src.read(band, window=win, masked=not raw, out_dtype="float64")
                a = np.ma.filled(a, np.nan)
            else:
                a = np.full(self.grid.shape, np.nan)
                source = src.read(band, masked=not raw, out_dtype="float64")
                reproject(np.ma.filled(source, np.nan), a, src_transform=src.transform,
                          src_crs=src.crs, dst_crs=self.crs, dst_transform=self.affine,
                          src_nodata=np.nan, dst_nodata=np.nan, resampling=resampling)
        a = a[::-1].copy()
        result = _smooth(a, size, metres, self.grid.dx)
        if thickness and (size is not None or metres is not None):
            volumes = [np.nansum(v)*self.grid.dx**2 for v in (a, result)]
            print(f"Thickness filter volume (m³): {volumes[0]} -> {volumes[1]}")
        return np.where(np.isfinite(result), result, fill)


def load_terrain(path, *, spacing, mode="projected", target_crs=None,
                 bounds=None, bounds_kind="lonlat", legacy_degree=None,
                 size=None, metres=None, raw=False, fill=0.):
    """Bounds are west, south, east, north. Pixel limits start at southwest."""
    if not np.isfinite(spacing) or spacing <= 0 or mode not in ("nr", "projected"):
        raise ValueError("Invalid spacing or mode")
    with rasterio.open(path) as src:
        dx, dy = _geometry(src)
        target = CRS.from_user_input(target_crs or src.crs)
        if mode == "projected" and (not target.is_projected or
                                    not np.isclose(target.linear_units_factor[1], 1)):
            raise ValueError("Specify a projected target_crs in metres")
        if bounds is None:
            bounds, bc = tuple(src.bounds), src.crs
        elif bounds_kind == "pixels":
            a, b, c, d = bounds
            if not all(float(v).is_integer() for v in bounds) or not (
                    0 <= a < c <= src.width and 0 <= b < d <= src.height):
                raise ValueError("Invalid pixel bounds")
            bounds = (src.bounds.left+a*dx, src.bounds.bottom+b*dy,
                      src.bounds.left+c*dx, src.bounds.bottom+d*dy)
            bc = src.crs
        elif bounds_kind == "lonlat":
            bc = CRS.from_epsg(4326)
        elif bounds_kind == "projected" and target.is_projected:
            bc = target
        else:
            raise ValueError("Invalid bounds_kind or missing projected CRS")
        if not (bounds[0] < bounds[2] and bounds[1] < bounds[3]):
            raise ValueError("Invalid bounds")
        if legacy_degree is not None and (mode != "nr" or bc != CRS.from_epsg(4326)
                or len(legacy_degree) != 2 or not np.all(np.asarray(legacy_degree) > 0)):
            raise ValueError("legacy_degree requires NR and WGS84 bounds with positive increments")
        if mode == "nr":
            win = _crop(src, bounds, bc)
            shape = (win.height, win.width)
            affine, crs = src.window_transform(win), src.crs
            origin = (0., 0.)
        else:
            west, south, east, north = transform_bounds(bc, target, *bounds)
            shape = (round((north-south)/spacing), round((east-west)/spacing))
            affine = from_origin(west, south+shape[0]*spacing, spacing, spacing)
            crs = target
            origin = (west+spacing/2, south+spacing/2)
    if min(shape) < 2:
        raise ValueError("Terrain needs at least two rows and columns")
    grid = RasterModelGrid(shape, xy_spacing=spacing, xy_of_lower_left=origin)
    terrain = Terrain(grid, mode, crs, affine, bounds, bc, legacy_degree)
    if mode == "projected":
        grid._turb2d_raster_crs = crs
    else:
        grid.at_grid["geotiff__origin_x"] = affine.c
        grid.at_grid["geotiff__origin_y"] = affine.f + shape[0]*affine.e
    z = terrain.read(path, size=size, metres=metres, raw=raw, fill=fill)
    grid.add_field("topographic__elevation", z.ravel(), at="node")
    for name in ("flow__depth", "bed__thickness", "flow__horizontal_velocity_at_node",
                 "flow__vertical_velocity_at_node"):
        grid.add_zeros(name, at="node")
    for name in ("flow__horizontal_velocity", "flow__vertical_velocity"):
        grid.add_zeros(name, at="link")
    return terrain
