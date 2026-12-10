import astropy.units as u
import pytest
from astropy.time import Time
from astropy.coordinates import SkyCoord
from astropy.tests.helper import assert_quantity_allclose

from padre_meddea.util.coords import str_to_stonyhurst


@pytest.mark.parametrize(
    ("location_str", "latitude", "longitude"),
    [
        ("S14E22", -14, -22),
        ("N22E89", 22, -89),
        ("S11E89", -11, -89),
        ("N17W15", 17, 15),
        ("S14W51", -14, 51),
        ("S08W22", -8, 22),
        ("N05E88", 5, -88),
        ("N03E05", 3, -5),
        ("N08W53", 8, 53),
        ("S06W52", -6, 52),
        ("S07W53", -7, 53),
        ("N19E65", 19, -65),
        ("N14W89", 14, 89),
        ("N18W31", 18, 31),
        ("N14W72", 14, 72),
    ],
)
def test_str_to_stonyhurst(location_str, latitude, longitude):
    obstime = Time("2024-06-01T00:00:00")
    coord: SkyCoord = str_to_stonyhurst(location_str, obstime)

    assert isinstance(coord, SkyCoord)
    assert coord.frame.name == "heliographic_stonyhurst"
    assert_quantity_allclose(coord.lat, latitude * u.deg)
    assert_quantity_allclose(coord.lon, longitude * u.deg)
