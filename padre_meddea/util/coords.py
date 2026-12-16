import astropy.units as u
from astropy.coordinates import SkyCoord
from astropy.time import Time, TimeDelta
from sunpy.coordinates import (
    get_horizons_coord,
)


def get_solo_coord(time: Time) -> SkyCoord:
    start_time: Time = time - TimeDelta(1 * u.day)
    end_time: Time = time + TimeDelta(1 * u.day)
    so_coords_jpl: SkyCoord = get_horizons_coord(
        "Solar Orbiter", {"start": start_time, "stop": end_time, "step": "1d"}
    )
    return so_coords_jpl[1]


def get_earth_coord(time: Time) -> SkyCoord:
    start_time: Time = time - TimeDelta(1 * u.day)
    end_time: Time = time + TimeDelta(1 * u.day)
    earth_coords_jpl: SkyCoord = get_horizons_coord(
        "Earth-Moon Barycenter",
        {"start": start_time, "stop": end_time, "step": "1d"},
    )
    return earth_coords_jpl[1]


def str_to_stonyhurst(coord_str: str, obstime: Time) -> SkyCoord:
    """Convert a string of the form S14E22 to a SkyCoord in the Stonyhurst frame."""
    lon_index = coord_str.index("E") if "E" in coord_str else coord_str.index("W")
    lat_str: str = coord_str[:lon_index].replace("S", "-").replace("N", "")
    lon_str: str = coord_str[lon_index:].replace("E", "-").replace("W", "")
    lon: u.Quantity = float(lon_str.strip()) * u.deg
    lat: u.Quantity = float(lat_str.strip()) * u.deg
    return SkyCoord(lon, lat, frame="heliographic_stonyhurst", obstime=obstime)


def stonyhurst_to_str(coord: SkyCoord) -> str:
    """Convert a SkyCoord in the Stonyhurst frame to a string of the form S14E22."""
    lat: u.Quantity = coord.lat.to(u.deg).value
    lon: u.Quantity = coord.lon.to(u.deg).value
    lat_str: str = f"S{abs(int(lat))}" if lat < 0 else f"N{int(lat)}"
    lon_str: str = f"E{abs(int(lon))}" if lon < 0 else f"W{int(lon)}"
    return f"{lat_str}{lon_str}"
