.. _coordinates:

***********
Coordinates
***********

The coordinate helpers in ``padre_meddea.util.coords`` convert flare-position
strings to Astropy ``SkyCoord`` objects and retrieve Solar Orbiter and Earth
ephemerides. The ``flare position`` field in a flare list is kept as text; see
:doc:`flare_list` for reading the list.

Stonyhurst heliographic coordinates
-----------------------------------
Convert a location string such as ``S14E22`` to a coordinate by supplying its
observation time:

.. code-block:: python

    from astropy.time import Time
    from padre_meddea.util.coords import str_to_stonyhurst

    obstime = Time("2025-11-28T21:52:32", scale="utc")
    location = str_to_stonyhurst("S14E22", obstime)

The returned ``SkyCoord`` uses the ``heliographic_stonyhurst`` frame and keeps
the supplied observation time. South and east are negative latitude and
longitude; north and west are positive. For example, ``S14E22`` represents a
latitude of -14 degrees and a longitude of -22 degrees.

Convert a coordinate in the Heliographic Stonyhurst frame back to a
flare-position string:

.. code-block:: python

    from padre_meddea.util.coords import stonyhurst_to_str

    location_string = stonyhurst_to_str(location)

The output uses ``S``/``N`` for latitude and ``E``/``W`` for longitude. Values
are converted to integer degrees by truncation, not rounding, and are not
zero-padded.

Spacecraft and Earth coordinates
--------------------------------
``get_solo_coord`` and ``get_earth_coord`` query JPL Horizons through SunPy for
coordinates around the requested time and return the middle ephemeris sample
as a ``SkyCoord``. These functions require network access:

.. code-block:: python

    from padre_meddea.util.coords import get_earth_coord, get_solo_coord

    solo_coord = get_solo_coord(obstime)
    earth_coord = get_earth_coord(obstime)

``get_earth_coord`` returns the coordinates of the Earth-Moon barycenter.
