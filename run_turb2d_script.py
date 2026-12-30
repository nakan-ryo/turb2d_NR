"""Run an NRv2 case. Edit the settings above the RUN section."""
import os
import argparse
import csv
import tempfile
from pathlib import Path


#---------------------- BASE SETTING --------------------------------------
dirname = "GB0012"                       # Case directory name
output_root = "./results"                  # Parent directory for results
ini_type = "tiff"                       # tiff / inlet / rectangle / circle
spacing = 1000                           # Grid spacing [m], 500 or 1000
last = 3*24*60*60                       # End time [s], e.g. three days
itsnap = 20*60                          # NetCDF output interval [s], e.g. 20 minutes
dt = 1.0                                # Model call and default observation interval [s]
Ds = [1.8e-4, 6.4e-5, 3.0e-5]           # Grain diameters [m]. Use this order for concentrations, bed fractions and CSV files.
setting_gs = [0.4, 0.4, 0.2]             # Fractions in Ds order. None assigns equal fractions.

#---------------------- MAP SETTING ---------------------------------------
project = Path(__file__).resolve().parent
root_path = project  # Parent of bathymetry, obs_csv and input_csv
config_path = project / "config.yml"      # None uses model defaults
xlim = [-57.5, -50.5]                    # Longitude [west, east]
ylim = [37.0, 45.5]                      # Latitude [south, north]
coordinate_mode = "nr"                   # nr uses the NR grid, projected reprojects the rasters
filter_size = [10, 10]                   # Median filter [rows, columns]. None disables filtering.

# Terrain, bed and release files by resolution, relative to root_path.
def map_files(spacing):
    if spacing == 1000:
        grid_degree = [0.0121603, 0.0086239]
        bathymetry_filename = "bathymetry/GB04_WGS_1000.tif"
        distribution_filename = "bathymetry/GB_sand01.tif"
        initial_filename = "bathymetry/GB_vfill_2.tif"
    elif spacing == 500:
        grid_degree = [0.00608, 0.004312]
        bathymetry_filename = "bathymetry/GB04_WGS_500m.tif"
        distribution_filename = "bathymetry/GB_sand01_500m.tif"
        initial_filename = "bathymetry/GB_vfill_2_500m.tif"
    else:
        raise ValueError("Add terrain files for this spacing to map_files.")
    return grid_degree, bathymetry_filename, distribution_filename, initial_filename

#---------------------- INITIAL FLOW --------------------------------------
# Shared TIFF, rectangle and circle settings. See INLET TYPE for inflows.
initial_flow_concentration = [0.00, 0.02, 0.04]  # Volume fraction per class (1% = 0.01)
velocity = 50                            # [m/s]
flow_azimuth = 190                      # Clockwise from north, independent of rectangle orientation

# Rectangle and circle only
initial_cordiate = [44.5419, -55.9347]   # Legacy spelling. Coordinates are [latitude, longitude].
initial_flow_thickness = 20              # [m]

#---------------------- TIFF TYPE -----------------------------------------
height_factor = 0.1                     # Initial thickness = pixel value times this factor
height_threshold = 1.0                  # Discard smaller values before scaling

#---------------------- RECTANGLE TYPE ------------------------------------
azimuth = 160  # Rectangle rotation using the legacy_azimuth convention
width = 3*1000                           # [m]
height = 20*1000                         # [m]

#---------------------- CIRCLE TYPE ---------------------------------------
initial_region_radius = 1000             # Radius [m]

#---------------------- INLET TYPE ----------------------------------------
inlet_depth = 450                        # Maximum water depth [m]. None selects the western latitude range.
inlet_lat = [38.643, 38.982]
inlet_width = 10                         # Grid cells from the western edge
inlet_height_type = "constant"          # constant / depth / csv
initial_flow_height = 20                # Inflow thickness [m] in constant mode
depth_scale = 0.3                       # Fraction of water depth in depth mode (0 < scale <= 1)
inlet_start = 0                          # [s]
inlet_end = 10800                        # Release the fixed boundary at this time [s]
constant_c = [1e-3, 1e-3, 1e-3]
constant_v = 0.5                         # Velocity [m/s], positive eastward
inlet_azimuth = 90
input_dir = "input_csv"                 # CSV mode reads thickness from height.csv
C_time_series_flag = False               # Read C0.csv, C1.csv, ... when enabled
V_time_series_flag = False               # Read velocity.csv when enabled
A_time_series_flag = False               # azimuth.csv

#---------------------- OBSERVATION ---------------------------------------
obs_csv = "obs_csv/obs_list.csv"        # Headerless name,latitude,longitude. None disables observations.
obs_interval = None                      # None records every step. Otherwise use a multiple of dt [s].
obs_variables = dict(velocity=True, depth=True, ew=True, sediment_concentration=True,
                     sediment_volume=True, es=True, max_erosion=False, time_s=False)

#---------------------- OUTPUT SETTING ------------------------------------
existing_folder = "ask"                  # ask / increment / error
output_mode = "nr"                      # nr (legacy), snapshot (compressed) or timeseries
save_grid_flag = True                   # Save the final tc<number>.grid file
# all, initial, final, initial_final or none
output_variables = dict(
    topography="all", flow_depth="all", velocity_x="all", velocity_y="all",
    velocity_magnitude="none", surface_elevation="none", concentration_total="all",
    concentration_i="all", bed_thickness="all", bed_thickness_i="all",
    max_erosion_i="all", active_layer_i="all", TKE="none", wetdry="none", lonlat="none",
)

#---------------------- ADVANCED SETTING ----------------------------------
target_crs = "EPSG:32621"                # UTM zone 21N for Grand Banks
sediment_filter_size = filter_size       # Override to filter bed data separately
thickness_filter_size = None
legacy_azimuth = True                    # True uses NR angles. False measures the long axis clockwise from north.
interpolation_mode = "legacy"            # coordinate interpolates in physical space and time
output_numbering = "step"               # step follows NR, sequence counts files, time uses integer seconds
threads = 4
cpu_type = None  # Example: Haswell. None enables automatic detection.

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = str(threads)
os.environ.setdefault("OMP_STACKSIZE", "512M")
os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / ("mpl-" + os.getenv("USER", "local"))))
if cpu_type:
    os.environ["OPENBLAS_CORETYPE"] = cpu_type

import numpy as np
import yaml
from tqdm import tqdm
from turb2d import (TurbidityCurrent2D, create_topography, initialize_bed, load_terrain,
                    initialize_flow, region, Inlet, Profile)
import time
from turb2d.output import Output, OBS_COLUMNS
from turb2d.run_settings import RunLog, archive, case_folder

#---------------------- RUN ----------------------------------------------
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--check-case", action="store_true", help="Check initialization and output settings without advancing the model")
parser.add_argument("--terrain-only", action="store_true")
parser.add_argument("case", nargs="?", choices=["idealized", "GB500", "GB1000"])
parser.add_argument("coordinates", nargs="?", choices=["nr", "projected"], default=coordinate_mode)
parser.add_argument("--gb-check", action="store_true", help="60 s small GB500 validation")
parser.add_argument("--transport", choices=["cip", "conservative", "muscl"])
parser.add_argument("--config", type=Path, default=config_path)
parser.add_argument("--output-root", type=Path, default=Path(output_root))
args = parser.parse_args()
case = args.case or f"GB{spacing}"
coordinate_mode = args.coordinates
config_path, output_root = args.config, args.output_root
root_path = Path(root_path)
overrides = {} if args.transport is None else dict(scalar_transport=args.transport)
if case != "idealized":
    if ini_type not in ("tiff", "circle", "rectangle", "inlet"):
        parser.error("ini_type: tiff / circle / rectangle / inlet")
    spacing = int(args.case[2:]) if args.case else spacing
    grid_degree, bathymetry_filename, distribution_filename, initial_filename = map_files(spacing)
if args.gb_check:
    if case != "GB500":
        parser.error("--gb-check requires GB500")
    xlim, ylim = [-55.30, -55.05], [44.55, 44.79]
    dirname = f"GB500_{coordinate_mode}_{args.transport or 'config'}_001"
    existing_folder = "increment"
    itsnap, last, dt, obs_csv = 1., 60, 1., None
    save_grid_flag = False
    output_mode = "timeseries"
    output_variables = dict(flow_depth="all", concentration_i="all", bed_thickness_i="all",
                            max_erosion_i="final", velocity_magnitude="all", lonlat="initial")

def run_case(dirname, output_root, ini_type, Ds, setting_gs, initial_flow_concentration,
             initial_flow_thickness, width, height, initial_region_radius, obs_csv, spacing):
    if case == "idealized":
        terrain, obs_csv = None, None
        Ds = [80e-6, 40e-6]
        settings = yaml.safe_load(config_path.read_text(encoding="utf-8-sig")) if config_path else {}
        grid_file = None
        if "grid" not in settings:
            grid_file = project / "config_idealized.yml"
            settings = yaml.safe_load(grid_file.read_text(encoding="utf-8-sig"))
        grid = create_topography(**settings["grid"])
        bed_options = dict(mode="uniform", setting_gs=None)
        release = dict(shape="circle", center=(1000, 4000), radius=100,
                       thickness=100, concentrations=[.005, .005])
    else:
        legacy = coordinate_mode == "nr"
        bounds = (xlim[0], ylim[0], xlim[1], ylim[1])
        terrain = load_terrain(root_path / bathymetry_filename, spacing=spacing,
                               mode=coordinate_mode, bounds=bounds, target_crs=target_crs,
                               legacy_degree=grid_degree if legacy else None,
                               raw=legacy, size=filter_size)
        grid = terrain.grid
        if distribution_filename is None or setting_gs is None:
            bed_options = dict(mode="uniform", setting_gs=setting_gs)
        else:
            bed_options = dict(mode="nr", setting_gs=setting_gs, nodata="raw",
                               distribution_filename=root_path / distribution_filename,
                               fallback=[0.]*(len(Ds)-1)+[1.], size=sediment_filter_size)
        release = dict(concentrations=initial_flow_concentration, speed=velocity, direction=flow_azimuth)
        if ini_type == "inlet":
            release = dict(shape="circle", center=(0, 0), radius=1, thickness=0, concentrations=[0.]*len(Ds))
        elif ini_type in ("rectangle", "circle"):
            center = terrain.lonlat_to_xy(*initial_cordiate[::-1])
            release.update(shape=ini_type, center=center, thickness=initial_flow_thickness)
            if ini_type == "circle":
                release.update(radius=initial_region_radius)
            else:
                release.update(width=width, height=height, azimuth=(-azimuth) % 360 if legacy_azimuth else azimuth)
        else:
            release.update(shape="geotiff", thickness=dict(path=root_path / initial_filename, size=thickness_filter_size),
                           threshold=height_threshold, factor=height_factor)

    if len(release["concentrations"]) != len(Ds):
        raise ValueError("Ds and initial_flow_concentration must have the same length.")
    initialize_bed(grid, Ds, terrain=terrain, **bed_options)
    grid.set_status_at_node_on_edges(**{side: grid.BC_NODE_IS_FIXED_GRADIENT
                                        for side in ("top", "bottom", "left", "right")})
    initialize_flow(grid, terrain=terrain, **release)
    inlet = None
    if terrain is not None and ini_type == "inlet":
        if inlet_depth is not None:
            ids = region(grid, "depth", limits=(0, inlet_depth))
        else:
            if inlet_width <= 0:
                raise ValueError("inlet_width must be positive")
            if legacy:
                south, north = [int((v-ylim[0])/grid_degree[1]) for v in inlet_lat]
                ids = grid.nodes[max(1, south+1):max(0, north), 1:inlet_width].ravel()
            else:
                ids = grid.nodes[:, 1:inlet_width].ravel()
                lat = terrain.node_to_lonlat(ids)[1]
                ids = ids[(lat >= inlet_lat[0]) & (lat <= inlet_lat[1])]
        if interpolation_mode not in ("legacy", "coordinate"):
            raise ValueError("interpolation_mode must be legacy or coordinate")

        def profile(name):
            old = interpolation_mode == "legacy"
            return Profile(root_path / input_dir / (name + ".csv"), legacy=old,
                           limits=inlet_lat if old else None)

        if inlet_height_type == "csv":
            heights = dict(height=profile("height"))
        elif inlet_height_type == "depth":
            if not 0 < depth_scale <= 1:
                raise ValueError("Set depth_scale in the range (0, 1].")
            heights = dict(depth_scale=depth_scale)
        elif inlet_height_type == "constant":
            heights = dict(height=initial_flow_height)
        else:
            raise ValueError("inlet_height_type: constant / depth / csv")
        inlet = Inlet(grid, ids, start=inlet_start, end=inlet_end, terrain=terrain, **heights,
                      speed=profile("velocity") if V_time_series_flag else constant_v,
                      direction=profile("azimuth") if A_time_series_flag else inlet_azimuth,
                      concentrations=[profile(f"C{i}") for i in range(len(Ds))]
                      if C_time_series_flag else constant_c)

    observations = {}
    if obs_csv is not None:
        with (root_path / obs_csv).open(encoding="utf-8-sig", newline="") as stream:
            for row in csv.reader(stream):
                if not row:
                    continue
                name, lat, lon = row[:3]
                if not name or Path(name).name != name or name in observations:
                    raise ValueError(f"Invalid observation name: {name}")
                x, y = terrain.lonlat_to_xy(float(lon), float(lat))
                try:
                    observations[name] = int(terrain.xy_to_node(x, y))
                except ValueError:
                    print(f"Skipping observation outside the domain: {name}")

    if not all(np.isfinite(v) and v > 0 for v in (dt, itsnap, last)):
        raise ValueError("dt, itsnap and last must be positive durations in seconds.")
    if args.terrain_only:
        print(case, coordinate_mode, grid.shape, grid.dx, "m", len(observations), "observations")
        return

    if output_numbering not in ("step", "sequence", "time"):
        raise ValueError("Invalid output_numbering")
    if obs_interval is not None and (not np.isfinite(obs_interval) or obs_interval < dt
            or not all(np.isclose(x / dt, round(x / dt), rtol=0, atol=1e-8)
                       for x in (obs_interval, itsnap))):
        raise ValueError("obs_interval and itsnap must be multiples of dt")
    if obs_variables.keys() - set(OBS_COLUMNS):
        raise ValueError("Unknown observation columns")
    if output_numbering == "time" and not all(float(x).is_integer() for x in (last, dt, itsnap)):
        raise ValueError("time numbering requires integer seconds")
    start = time.monotonic()
    tc = TurbidityCurrent2D(grid, Ds=Ds, config_path=config_path, **overrides)
    if inlet is not None:
        inlet.apply(tc, 0.)
    if args.check_case:
        Output(output_root, output_variables,
               mode="snapshot" if output_mode == "nr" else output_mode, terrain=terrain)
        return
    folder = case_folder(output_root, dirname, existing_folder)
    print("Output directory", folder)
    with RunLog(folder) as log:
        nr = output_mode == "nr"
        mode = "snapshot" if nr else output_mode
        output = Output(folder, output_variables, mode=mode, terrain=terrain)
        archive(folder, tc, __file__, config_path, dict(
            name=case, directory=folder.name, spacing=grid.dx, shape=grid.shape,
            coordinate_mode=coordinate_mode if terrain else "local",
            bounds=bounds if terrain else None, bed=bed_options,
            target_crs=target_crs if terrain and not legacy else None,
            terrain_filter=filter_size, legacy_degree=terrain.legacy_degree if terrain else None,
            release=release, ini_type=ini_type if terrain else "circle",
            obs_csv=root_path / obs_csv if obs_csv else None,
            dem=root_path / bathymetry_filename if terrain else None, threads=threads, cpu_type=cpu_type,
            output_mode=mode, output_numbering=output_numbering, nr_snapshot=nr,
            obs_interval=obs_interval, obs_variables=obs_variables, save_grid_flag=save_grid_flag,
            output_variables=output_variables, itsnap=itsnap, last=last, dt=dt))
        step = samples = 0
        if case == "idealized" and grid_file is not None:
            import shutil
            shutil.copy2(grid_file, folder / grid_file.name)
        log.info("Initial output %s", output.write(tc, nr=nr))
        initial_mass = np.sum(tc.C * tc.h)
        next_snap = itsnap
        now = 0.
        with tqdm(total=last, unit="s") as progress:
            while now < last:
                end = min(now + dt, next_snap, last)
                if inlet is None:
                    tc.run_one_step(dt=end-now)
                else:
                    inlet.advance(tc, end-now)
                if not np.isclose(tc.elapsed_time, end, rtol=1e-10, atol=1e-8):
                    raise RuntimeError(f"Model stopped early at {tc.elapsed_time}")
                if not all(np.isfinite(a).all() for a in (tc.h, tc.Ch_i, tc.u, tc.v, tc.bed_thick_i)):
                    raise FloatingPointError(f"Nonfinite state at {end} s")
                total_c = tc.C_i[:tc.nsed].sum(axis=0)
                if np.any(total_c > 1.):
                    node = int(total_c.argmax())
                    log.warning("Volume fraction > 1 at t=%g s; max=%g node=%d h=%g m",
                                end, total_c[node], node, tc.h[node])
                    tqdm.write(f"Warning: sediment volume fraction exceeds 1 at t={end} s")
                step += 1
                if any(obs_variables.values()) and (obs_interval is None or
                        np.isclose(end / obs_interval, round(end / obs_interval), rtol=0, atol=1e-8)):
                    samples += 1
                    for name, j in observations.items():
                        tc.save_point_data(folder / f"{folder.name}_{name}.csv", None, samples,
                                           node=j, variables=obs_variables)
                progress.update(end-now)
                now = end
                finished = (now >= last or (initial_mass > 0 and inlet is None
                            and np.sum(tc.C * tc.h) < .01 * initial_mass))
                # On normal completion, NR saves the final state at the last step number plus one.
                extra = nr and output_numbering == "step" and now >= last and not (
                    initial_mass > 0 and inlet is None and np.sum(tc.C * tc.h) < .01 * initial_mass)
                num = step + int(extra)
                if now >= next_snap or finished:
                    number = {"step": step, "sequence": None, "time": round(now)}[output_numbering]
                    if extra and now >= next_snap:
                        output.write(tc, number=step, nr=True)
                    filename = output.write(tc, number=num if extra else number, nr=nr, final=finished)
                    log.info("Time %g s output %s", now, filename)
                    next_snap += itsnap
                if finished:
                    break
        if save_grid_flag:
            tc.save_grid(str(folder / f"tc{num:04d}.grid"))
        print("elapsed time: {} sec.".format(time.monotonic() - start))
    return folder

run_case(dirname, output_root, ini_type if case != "idealized" else "circle", Ds, setting_gs,
            initial_flow_concentration, initial_flow_thickness, width, height, initial_region_radius,
            obs_csv, spacing)
