# What changed in turb2d_NR 2.0

The solver is based on [upstream turb2d 1.0](https://github.com/narusehajime/turb2d/tree/453b57b).
The tables below distinguish numerical changes from features retained for NR users.
Settings refer to the `flow` section of [config.yml](../config.yml) unless noted.

## Numerical changes

| Area | Implementation | Effect |
| --- | --- | --- |
| Front velocity | [wetdry.py](../turb2d/wetdry.py) ? `_front_head`, `process_partial_wet_grids` | Separate front speed from the wet mask. At a partially wet face, `prescribed` sets the signed normal speed to gamma times sqrt(2 g' H). H is the difference in interface elevations limited to the range from zero to donor thickness. This avoids repeatedly adding a speed on each substep. |
| Terrain and dry cells | [wetdry.py](../turb2d/wetdry.py) ? `blocked_front_links`, [gridutils.py](../turb2d/gridutils.py) ? `map_nodes_to_links` | `terrain_barrier` prevents transport across impassable steps. `retain_dry` preserves residual thickness and suspended load. |
| Transport | [turb2d.py](../turb2d/turb2d.py) ? `_advection_phase`, [muscl.py](../turb2d/muscl.py) ? `transport` | CIP remains the supplied scheme. Conservative and MUSCL transport are experimental options. Fractional front advancement is available for CIP with terrain barriers. |
| Dissipation and correction | [cip.py](../turb2d/cip.py) ? `Jameson`, [correction.py](../turb2d/correction.py) ? `correct` | `kappa_scalar` controls filtering of thickness and class loads independently of velocity. Coupled correction repairs sediment first and then the remaining water thickness. |
| Eddy viscosity | [turb2d.py](../turb2d/turb2d.py) ? `calc_nu_t` | Use the shear velocity formulation, with eddy viscosity equal to the von Karman constant times shear velocity times thickness divided by six. |
| Bed composition | [turb2d.py](../turb2d/turb2d.py) ? `_update_active_layer` | The corrected update accounts for bed porosity and grain fractions at the lower interface. The legacy update remains selectable. |
| Supply-limited erosion | [turb2d.py](../turb2d/turb2d.py) ? `calc_deposition`, `_resolve_substrate_erosion` | With a fixed initial substrate, solve pickup and final fractions together where explicit suspended exchange would deplete a class during net erosion. Apply equal and opposite changes to suspended and bed inventories. |

## Migration table

| Desired behavior | Settings |
| --- | --- |
| Prescribed front speed with upstream wet classification | `wetdry_model: original` and `front_velocity_model: prescribed` |
| Previous additive update with local drag | `front_velocity_model: additive` |
| Prior velocity selection by wet scheme | Omit `front_velocity_model` or use `auto`. The original scheme adds velocity and the NR scheme prescribes it. |
| Legacy NR bed update | `active_layer_model: legacy` and `substrate_model: active` |
| Replenishment from current fractions | `active_layer_model: corrected` and `substrate_model: active` |
| Replenishment from the initial local bed | `active_layer_model: corrected` and `substrate_model: initial` |

For the corrected update, the change in fraction is
`(dB_i - f_i * sum(dB)) / ((1 - lambda_p) * la)`.
Bed changes are positive for deposition. During net erosion, `initial` uses
the original composition at each node for `f_i`. Burial uses current fractions.
This model does not track a history of buried layers.

## NR features and entry points

| Feature | Source | Interface |
| --- | --- | --- |
| Terrain and sediment maps | [terrain.py](../turb2d/terrain.py), [initial_bed.py](../turb2d/initial_bed.py) | `load_terrain` and `initialize_bed` read GeoTIFFs, crop the domain and set local grain fractions. |
| Release geometry | [initial_flow.py](../turb2d/initial_flow.py) | `initialize_flow` supports circular, rectangular and raster-defined releases with separate velocity direction. |
| Inlet forcing | [inlet.py](../turb2d/inlet.py) | `Profile` and `Inlet.advance` apply thickness, velocity and concentrations from time series and restore the boundary when supply ends. |
| Sediment pickup | [sediment_func.py](../turb2d/sediment_func.py) | `get_es` supports NRv2, NRv4, Traer2012 and Fukuda2023. The optional final salt tracer is excluded from bed exchange. |
| NR output | [output.py](../turb2d/output.py) | `write_nr` and `point_row` retain NR variable names, step numbering and station column order. Per-class maximum erosion records the minimum bed change relative to the initial bed, not cumulative pickup. |

## Running multiple cases

[run_batch.py](../run_batch.py) runs independent processes. [batch_settings.py](../batch_settings.py)
generates random inputs and applies CSV overrides to the single-case settings.
See the [run guide](NRv2_guide.rst) for commands, output choices and input conventions.
