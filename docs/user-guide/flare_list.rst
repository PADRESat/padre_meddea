.. _flare-lists:

***********
Flare Lists
***********

Read the PADRE MeDDEA flare-list CSV into an Astropy ``TimeSeries``:

.. code-block:: python

    from pathlib import Path
    from padre_meddea.io import read_flare_list

    flares = read_flare_list(Path("flare-list.csv"))

The time index is each flare's start time in UTC, and the ``end_time`` column
contains its end time in UTC. Other columns retain flare metadata such as
``goes_class``, ``quality``, ``flare position``, and the Grafana and public
dashboard URLs. The ``l0_urls`` column contains a list of the Level 0 photon
data URLs listed for each flare. If the CSV has a ``GOES Flux`` column, it is
read as ``goes_flux``. Blank values in ``goes_flux``, ``solo lat``, ``solo lon``,
and ``solo radius`` are masked. Rows with invalid dates or start/end times are
skipped, and an end time earlier than its start is treated as falling on the
following day. The ``flare position`` field is kept as text; see
:doc:`coords` for converting Stonyhurst coordinate strings.

Check whether the listed photon URLs are reachable, or search for photon files
whose time ranges overlap each flare:

.. code-block:: python

    from padre_meddea.io import check_flare_list_urls, find_flare_photon_files

    url_status = check_flare_list_urls(flares)
    flares_with_files = find_flare_photon_files(flares)

``check_flare_list_urls`` returns a mapping from each unique, non-empty URL to
a Boolean status. It makes HTTP ``HEAD`` requests, so it requires network
access. ``find_flare_photon_files`` searches the configured SunPy data client
for photon files (Level 0 by default). It assumes each file spans one hour and
selects files whose intervals overlap the flare interval. Its returned copy of
the input includes ``found`` (pipe-separated URLs), ``matches_l0`` (whether the
found filenames match those listed), and ``num_found`` columns. This search
also requires network access.
