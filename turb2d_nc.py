"""Compare NR deposition and erosion with observations. Configure the INPUT section below."""
import ast
from pathlib import Path
import re
import os
import yaml
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from netCDF4 import Dataset
from scipy.spatial import cKDTree

#---------------------- INPUT -------------------------------------
root_path = "./results"
output = "./py_out"
criteria_csv = "../Article/Grandbanks/criteria.csv"
event = "GB"
case_s, case_e = 618, 618
gs_num = 3
vmax = 0.1
plot_gs = "64um"
gs_order = 1
ymin, ymax = 0, 2.5


def final_file(folder):
    pattern = re.compile(re.escape(folder.name) + r"_(\d+)\.nc")
    files = [(int(m[1]), p) for p in folder.glob("*.nc") if (m := pattern.fullmatch(p.name))]
    series = folder / (folder.name + ".nc")
    if series.exists() and files:
        raise ValueError(f"Mixed snapshots and series in {folder}")
    if files:
        return max(files)
    if series.exists():
        return None, series
    raise FileNotFoundError(folder)


def coordinates(folder, ds, shape):
    config = folder / "resolved_config.yml"
    if config.exists():
        case = yaml.safe_load(config.read_text(encoding="utf-8-sig"))["case"]
        if case["coordinate_mode"] == "projected":
            if not {"longitude", "latitude"} <= ds.variables.keys():
                raise ValueError("Projected cases require lonlat=all or initial_final")
            def coord(key):
                data = ds[key][-1]
                if np.ma.is_masked(data):
                    data = ds[key][0]
                if np.ma.is_masked(data):
                    raise ValueError("Missing coordinates")
                return data
            return coord("longitude"), coord("latitude")
        west, south, east, north = case["bounds"]
    else:
        script = next(folder.glob("run_turb2d*.py"))
        bounds = {}
        for node in ast.parse(script.read_text(encoding="utf-8-sig")).body:
            if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", "") in ("xlim", "ylim"):
                value = ast.literal_eval(node.value)
                bounds[node.targets[0].id] = value[0] if isinstance(value, tuple) else value
        west, east = bounds["xlim"]
        south, north = bounds["ylim"]
    return np.meshgrid(np.linspace(west, east, shape[1]), np.linspace(south, north, shape[0]))


def grd_sampling(criteria, root_path, out_path, gs_num, vmax, fig_on=False, erosion_flag=False, new_dir=None):
    um = [col for col in criteria if col.endswith("um")]
    pd_list = [pd.DataFrame() for _ in range(gs_num)]
    if new_dir is None:
        new_dir = sorted(p.name for p in Path(root_path).iterdir() if p.is_dir() and any(p.glob("*.nc")))
    for subfolder in new_dir:
        folder = Path(root_path) / subfolder
        max_num, path = final_file(folder)
        with Dataset(path) as ds:
            def last(key):
                data = ds[key][-1]
                if np.ma.is_masked(data):
                    raise ValueError(f"{path}: missing final values for {key}")
                return data
            if max_num is None:
                max_num = float(ds["time"][-1])
            flow = last("flow__depth")
            X, Y = coordinates(folder, ds, flow.shape)
            within_criteria = criteria[criteria.lon.between(X.min(), X.max()) &
                                       criteria.lat.between(Y.min(), Y.max())]
            tree = cKDTree(np.column_stack((Y.ravel(), X.ravel())))
            distances, indices = tree.query(within_criteria[["lat", "lon"]].values)
            if fig_on:
                topo = last("topographic__elevation")
            for i in range(gs_num):
                bed = last(f"bed__sediment_volume_per_unit_area_{i}")
                c = last(f"flow__sediment_concentration_{i}")
                key = f"max_erosion_{i}"
                erosion = last(key if key in ds.variables else f"max__erosion_{i}")
                z = bed + c * flow - erosion
                result = pd.Series(np.where(distances <= .01, z.ravel()[indices], np.nan),
                                   index=within_criteria.index, name=subfolder)
                merged = pd_list[i].reindex(columns=[k for k in pd_list[i] if k not in criteria])
                merged = pd.concat([merged, result], axis=1)
                pd_list[i] = criteria.loc[merged.index].join(merged)
                if fig_on:
                    (Path(out_path) / "map" / ("Erosion" if erosion_flag else "Thickness")).mkdir(
                        parents=True, exist_ok=True)
                    obs = within_criteria[um[i]].copy()
                    mask_999 = obs == 999
                    obs_normal = obs.copy()
                    obs_normal[mask_999] = np.nan  # Use NaN for ordinary data points
                    obs_999 = obs[mask_999]

                    plt.figure(figsize=(10, 8))
                    if erosion_flag==True:
                        z = -erosion
                        vmin = 0.001
                        label = "Erosion"
                        cmap_c = 'jet'
                    else:
                        z = bed + (c * flow) - erosion
                        vmin = 0.001
                        label = "Thickness"
                        cmap_c = 'jet'
                    z_masked = np.ma.masked_less(z, vmin)

                    # Show masked values in white on the jet color map
                    cmap = plt.get_cmap(cmap_c)
                    cmap = cmap.copy()
                    cmap_obs = cmap.copy()
                    cmap.set_bad(color='white')
                    cmap_obs.set_under(color='white')

                    plt.pcolormesh(X, Y, z_masked, shading="auto",
                               cmap=cmap, vmin=vmin, vmax=vmax)
                    cbar = plt.colorbar(aspect=50, pad=0.02, #orientation='horizontal', extend='both',
                                        shrink=0.9, label=label+" [m]")
                    # plt.colorbar()
                    min_val = min(-100, round(topo.min(), -2))
                    levels = np.arange(min_val, 0, 100)
                    cs = plt.contour(X, Y, topo, levels=levels, colors="k",
                                     linestyles='solid', linewidths=0.2, alpha=0.5,#cmap='terrain',
                                    )
                    levels_coarse = np.arange(min_val, 0, 1000)
                    cs_coarse = plt.contour(X, Y, topo, levels=levels_coarse, colors='k',
                                            linestyles='solid', linewidths=0.6, alpha=0.5)
                    plt.clabel(cs_coarse, inline=True, fontsize=6)

                    # Plot observations marked 999 in black
                    sc = plt.scatter(within_criteria.loc[mask_999, 'lon'], within_criteria.loc[mask_999, 'lat'],
                                c='w', marker='^', linewidths=0.5, edgecolors="k", alpha=1,
                                label='Not Recover', zorder=30)
                    # Plot ordinary observations
                    plt.scatter(within_criteria['lon'], within_criteria['lat'], c=obs_normal,
                                cmap=cmap_obs, marker='o', linewidths=0.7, edgecolors="k", alpha=1,
                                vmin=vmin, vmax=vmax, label='Coring Site', zorder=20)

                    plt.title(f'{subfolder}_{max_num}s - {um[i]}')
                    plt.xlabel('Longitude')
                    plt.ylabel('Latitude')
                    # plt.legend()
                    plt.savefig(os.path.join(out_path,"map",label, f"{subfolder}- {um[i]}.png"),
                                format="png", dpi=300, bbox_inches='tight')
                    plt.close()
    return pd_list


def main():
    (Path(output) / "csv").mkdir(parents=True, exist_ok=True)
    case_list = [f"{event}{i:03d}" for i in range(case_s, case_e + 1)]
    case = case_list[-1]
    criteria = pd.read_csv(criteria_csv)
    res_bt = grd_sampling(criteria, root_path, output, gs_num, vmax, fig_on=True, erosion_flag=False, new_dir=case_list)
    res_ero = grd_sampling(criteria, root_path, output, gs_num, vmax, fig_on=True, erosion_flag=True, new_dir=case_list)

    for i in np.arange(gs_num):
        res_bt[i].to_csv(os.path.join(output,"csv",event+case+"_GS"+str(i)+".csv"), index=False)

    calc_list = case_list
    num_plots = len(calc_list)
    print(calc_list)
    cols = 3  # Number of columns
    rows = int(np.ceil(num_plots / cols))

    fig, axes = plt.subplots(nrows=rows, ncols=cols, figsize=(5 * cols, 5 * rows))

    # Create a plot for each calculation
    for i, calc in enumerate(calc_list):
        row = i // cols
        col = i % cols
        ax = axes[row, col] if rows > 1 else axes[col]
        ax.plot([ymin, ymax], [ymin, ymax], 'k--', alpha=0.3, label='1:1')
        tthickness = 0
        for j in np.arange(gs_num):
            tthickness += res_bt[j][calc]
        ax.scatter(res_bt[0]['thickness'], tthickness, marker=".", label='Total')
        ax.scatter(res_bt[0][plot_gs], res_bt[gs_order][calc], marker=".", label=plot_gs)

        dfs = [res_bt[gs_order][calc], res_bt[0][plot_gs]]
        invalid_indices = set()
        for df in dfs:
            invalid_indices.update(df.index[(df == 999) | (df.isna())])
        pre = res_bt[gs_order][calc].drop(index=invalid_indices)
        obs_ = res_bt[0][plot_gs].drop(index=invalid_indices)
        rmse = ((pre -  obs_)**2)/len(pre)
        RMSE = (rmse.sum())**0.5 if len(pre) else np.nan
        print(calc,RMSE)
        ax.set_xlim(ymin, ymax)
        ax.set_ylim(ymin, ymax)
        # ax.set_xscale('log')
        # ax.set_yscale('log')
        ax.set_xlabel('Obs')
        ax.set_ylabel(calc)
        ax.legend()

    for j in range(i + 1, rows * cols):
        fig.delaxes(axes.flatten()[j])

    plt.tight_layout()
    plt.savefig(os.path.join(output, f"{calc_list[0]}-{calc_list[-1]}.png"),
                                        format="png", dpi=600, bbox_inches='tight')
    # plt.show()
    plt.close()


if __name__ == "__main__":
    main()
