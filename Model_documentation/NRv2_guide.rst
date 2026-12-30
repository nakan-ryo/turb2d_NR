Running turb2d_NR
==================

Run commands from the checkout root after installation. Start with a
small domain before launching a full simulation.

.. code-block:: console

   python run_turb2d_script.py GB500 nr --gb-check --check-case
   python run_turb2d_script.py GB500 nr --gb-check
   python run_turb2d_script.py --help

Single cases
------------

Edit ``run_turb2d_script.py`` for inputs and output. Set physical and
numerical parameters under ``flow`` in ``config.yml``. The separate
``config_idealized.yml`` defines the synthetic grid. Use SI units.
Run ``python run_turb2d_script.py --check-case`` to initialize the
configured case or omit ``--check-case`` to advance it.

* Set ``dirname`` to a unique case name and ``output_root`` to the parent
  directory. The command-line option ``--output-root`` overrides it.
* Set ``spacing`` to 500 or 1000 m. The ``map_files`` function selects
  elevation, bed composition and release rasters. ``xlim`` is west to east
  and ``ylim`` is south to north. NR mode crops each raster independently.
  Check alignment warnings. Projected mode resamples onto a common metric
  grid and may change the integrated initial volume.
* Set ``Ds`` in metres and keep the same class order for ``setting_gs``,
  ``initial_flow_concentration`` and inlet files. Use volume fractions,
  e.g. 0.01 for one percent.
* Set ``last``, ``dt`` and ``itsnap`` in seconds. Choose a snapshot interval
  that is a multiple of ``dt``. The internal step is limited separately by
  ``dt_local_limit`` and the Courant condition.

Initial conditions
------------------

Choose ``ini_type`` in the single-case script.

* ``tiff`` reads thickness from ``initial_filename``. Values below
  ``height_threshold`` are excluded before multiplication by ``height_factor``.
* ``circle`` and ``rectangle`` use ``initial_cordiate`` in legacy
  latitude, longitude order. Set the radius or the rectangle dimensions
  in metres. The flow direction is independent of rectangle rotation.
* ``inlet`` selects the inlet by water depth or western boundary range.
  Use ``inlet_height_type`` of ``constant``, ``depth`` or ``csv``. CSV mode
  reads ``height.csv`` from ``input_dir``. Enable ``V_time_series_flag``
  and ``C_time_series_flag`` for ``velocity.csv`` and ``C0.csv``,
  ``C1.csv`` and subsequent classes. ``inlet_end`` ends the imposed flow.

For the physical meaning of front and substrate options, see the
`changes and migration table <README.md>`_. Detailed sediment coefficients
under ``sediment_entrainment`` override the selected preset. Review those
overrides before changing the pickup law.

Output
------

* ``output_mode = "nr"`` with ``output_numbering = "step"`` preserves NR
  naming. A normally completed run writes the final state at the last
  step number plus one. Enable ``save_grid_flag`` for the final grid.
* ``snapshot`` writes compressed files by time and ``timeseries`` writes
  a single time series. Set each ``output_variables`` entry to ``all``,
  ``initial``, ``final``, ``initial_final`` or ``none``.
* ``obs_csv`` takes headerless rows of name, latitude and longitude.
  Use ``None`` to disable station output. ``obs_interval = None`` records
  every call. Otherwise specify a multiple of ``dt`` in seconds.
* The optional ``turb2d_nc.py`` plotting script requires a user-supplied
  observation table. Set ``criteria_csv`` and the case range before use.

Batch cases
-----------

.. code-block:: console

   python run_batch.py --csv cases.csv --check
   python run_batch.py --csv cases.csv --parallel 2 --threads 1
   python run_batch.py --random 10 --seed 42 --generate-only sample.csv

Use one unique ``dirname`` per row. Blank cells inherit the single-case
settings. Use ``--parallel 1`` on memory-constrained machines. Each worker
allocates a separate grid. Random case generation accepts ``rectangle``
or ``circle`` via ``--shape``.
