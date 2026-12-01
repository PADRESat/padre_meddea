import astropy.units as u
import numpy as np
from astropy.coordinates import SkyCoord
from astropy.table import MaskedColumn
from astropy.time import Time, TimeDelta
from astropy.timeseries import TimeSeries
from sunpy.coordinates import (
    HeliocentricEarthEcliptic,
    get_body_heliographic_stonyhurst,
    get_horizons_coord,
)


def get_solo_position(time: Time) -> SkyCoord:
    start_time = time[0] - TimeDelta(1 * u.day)
    end_time = time[-1] + TimeDelta(1 * u.day)
    so_coords_jpl = get_horizons_coord(
        "Solar Orbiter", {"start": start_time, "stop": end_time, "step": "1d"}
    )
    return so_coords_jpl[1]


def get_earth_position(time: Time) -> SkyCoord:
    start_time = time[0] - TimeDelta(1 * u.day)
    end_time = time[-1] + TimeDelta(1 * u.day)
    earth_coords_jpl = earth_coords = get_horizons_coord(
        "Earth-Moon Barycenter",
        {"start": start_time, "stop": end_time, "step": "1d"},
    )
    return earth_coords_jpl[1]


def str_to_stonyhurst(coord_str: str) -> SkyCoord:
    """Convert a string of the form S14E22 to a SkyCoord in the Stonyhurst frame."""
    lat_str = coord_str[0:3].replace("S", "-").replace("N", "")
    lon_str = coord_str[3:].replace("E", "").replace("W", "-")
    lon = float(lon_str.strip()) * u.deg
    lat = float(lat_str.strip()) * u.deg
    return SkyCoord(lon, lat, frame="heliographic_stonyhurst")


