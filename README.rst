turb2d_NR v2.0.0
================

turb2d_NR simulates sediment-laden turbidity currents on two-dimensional
Landlab grids. It combines the numerical core of
`turb2d 1.0 <https://github.com/narusehajime/turb2d/tree/453b57b>`_
with NR terrain inputs, sediment exchange and output conventions.

`Changes and source map <Model_documentation/README.md>`_ |
`Run and configuration guide <Model_documentation/NRv2_guide.rst>`_ |
`Release notes <RELEASE_NOTES.rst>`_

What changed in v2
------------------

* Set the front speed independently of wet/dry classification. The supplied
  configuration prescribes a terrain-aware speed at partially wet faces.
* Choose the active-layer update and the composition exposed by erosion.
  Local implicit exchange protects depleted grain classes.
* Select output fields and observation intervals or retain NR file naming
  and column order for existing analysis scripts.
* Run independent cases from CSV files or seeded random samples.

Install and run
---------------

Use CPython 3.11 with a C compiler and Python development headers.
Run these commands in an activated virtual environment from the repository
root. Editable installation builds the extension in the source tree.

.. code-block:: console

   python -m pip install -e .
   python run_turb2d_script.py GB500 nr --gb-check --check-case
   python run_turb2d_script.py GB500 nr --gb-check

The first model command checks initialization. The second simulates
60 seconds on a Grand Banks subset and writes a NetCDF time series
under ``results/``. The full-domain default spans three simulated days.

Compatibility
-------------

NR output compatibility covers file layout. Front dynamics and bed
composition can change simulated values. See the
`migration table <Model_documentation/README.md>`_ before comparing cases.
The Python import remains ``turb2d``. Use separate environments for
this fork and upstream turb2d.

Released under the `MIT license <LICENSE>`_.
