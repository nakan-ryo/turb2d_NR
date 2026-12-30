"""Initialize node-wise active-layer fractions in the order of Ds."""
import warnings
import numpy as np


def _normalize(values, count, name):
    a = np.asarray(values, dtype=float)
    if a.shape[0:1] != (count,) or a.ndim not in (1, 2):
        raise ValueError(f"{name}: expected {count} grain classes")
    if not np.isfinite(a).all() or np.any(a < 0):
        raise ValueError(f"{name}: fractions must be finite and nonnegative")
    total = a.sum(axis=0)
    if not np.isfinite(total).all() or np.any(total <= 0):
        raise ValueError(f"{name}: expected a positive finite sum at every node")
    bad = np.count_nonzero(np.abs(total-1.) > 1e-6)
    if bad:
        warnings.warn(f"{name}: normalized {bad} composition(s) to sum to one", stacklevel=3)
    return a / total


def initialize_bed(grid, grain_sizes, *, mode="uniform", setting_gs=None,
                   terrain=None, distribution_filename=None, composition_a=None,
                   composition_b=None, sediment_files=None, nodata="error",
                   fallback=None, size=None, metres=None):
    """Set bed__active_layer_fraction_i before constructing the model.

    uniform: setting_gs or equal fractions. nr: mix setting_gs with pure last
    class. mixture: mix composition_a and composition_b using a raster in [0, 1].
    individual: one file per class. nodata='raw' treats numeric NoData codes
    as data (e.g. zero sand content). 'fallback' replaces the entire composition
    at missing nodes with fallback. The default rejects missing data.
    """
    ds = np.atleast_1d(np.asarray(grain_sizes, dtype=float))
    if ds.ndim != 1 or not ds.size or not np.isfinite(ds).all() or (ds <= 0).any():
        raise ValueError("Expected positive finite grain diameters")
    n = ds.size
    if nodata not in ("raw", "error", "fallback"):
        raise ValueError("Invalid nodata policy")

    def vector(values, name):
        if np.shape(values) != (n,):
            raise ValueError(f"{name}: expected {n} fractions")
        return _normalize(values, n, name)

    def read(path):
        if terrain is None or terrain.grid is not grid or path is None:
            raise ValueError("Raster inputs require a file and matching terrain")
        return terrain.read(path, raw=nodata == "raw", fill=np.nan,
                            size=size, metres=metres).ravel()

    if mode == "uniform":
        a = np.full(n, 1/n) if setting_gs is None else vector(setting_gs, "setting_gs")
        fractions = np.broadcast_to(a[:, None], (n, grid.number_of_nodes))
    elif mode in ("nr", "mixture", "individual"):
        if mode == "individual":
            if sediment_files is None or len(sediment_files) != n:
                raise ValueError("Expected one raster per grain class")
            fractions = np.stack([read(path) for path in sediment_files])
            missing = ~np.isfinite(fractions).all(axis=0)
        else:
            if mode == "nr":
                a = vector(setting_gs, "setting_gs")
                b = np.zeros(n)
                b[-1] = 1.
            else:
                a = vector(composition_a, "composition_a")
                b = vector(composition_b, "composition_b")
            d = read(distribution_filename)
            missing = ~np.isfinite(d)
            if np.any((d < -1e-12) | (d > 1+1e-12)):
                raise ValueError("Mixing weights must lie in [0, 1]")
            d = np.clip(d, 0, 1)
            fractions = a[:, None]*d + b[:, None]*(1-d)
        if missing.any():
            if nodata != "fallback" and not (nodata == "raw" and fallback is not None):
                raise ValueError(f"Missing sediment data at {missing.sum()} nodes")
            print(f"Sediment fallback applied at {missing.sum()} nodes")
            fractions[:, missing] = vector(fallback, "fallback")[:, None]
        fractions = _normalize(fractions, n, "bed")
    else:
        raise ValueError(f"Unknown sediment mode: {mode}")
    for i, row in enumerate(fractions):
        grid.at_node[f"bed__active_layer_fraction_{i}"] = row.copy()
    return fractions
