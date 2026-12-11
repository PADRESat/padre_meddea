import astropy.units as u
import numpy as np
import pytest
from astropy.time import Time
from astropy.timeseries import TimeSeries

import padre_meddea.housekeeping.calibration as cal
from padre_meddea import _test_files_directory
from padre_meddea.housekeeping import housekeeping as hk

hk_packet_file = _test_files_directory / "padreMDU8_240916122904.dat"

NUM_PACKETS = 4


def test_read_hk_file():
    hk_list = hk.parse_housekeeping_packets(hk_packet_file)
    assert len(hk_list) == NUM_PACKETS


def test_hk_packet_definition():
    packet_definition = hk.packet_definition_hk()
    assert (
        len(packet_definition) == len(hk.hk_definitions) + 2
    )  # add one for checksum and one for timestamp


def test_parse_error_summary():
    """Test that this parses things correctly."""
    ts1 = TimeSeries(time_start="2016-03-22T12:30:31", time_delta=3 * u.s, n_samples=16)
    # set each bit in sequence
    ts1["error_summary"] = 2 ** np.arange(16)
    error_ts = cal.parse_error_summary(ts1)
    for i, this_col in enumerate(error_ts.colnames[1:]):
        error_ts[this_col][i] = True


def test_parse_error_summary_raise():
    ts1 = TimeSeries(time_start="2016-03-22T12:30:31", time_delta=3 * u.s, n_samples=16)
    ts1["error_flag"] = 2 ** np.arange(16)
    with pytest.raises(ValueError):
        cal.parse_error_summary(ts1)


def _hk_timeseries(times):
    return TimeSeries(
        time=Time(times), data={"pkttimes": np.arange(len(times), dtype=float)}
    )


def test_clean_hk_data_clean_returns_unchanged():
    ts = TimeSeries(
        time_start=Time("2025-01-01"),
        time_delta=1 * u.s,
        n_samples=5,
        data={"pkttimes": np.arange(5.0)},
    )
    before = ts.time.copy()
    result = hk.clean_hk_data(ts)
    assert result is ts
    assert np.all(result.time == before)


def test_clean_hk_data_large_gap_not_modified():
    gap = hk.MIN_BAD_HK_DIFF + 5 * u.s
    ts = _hk_timeseries(
        ["2025-01-01T00:00:00", "2025-01-01T00:00:01", "2025-01-01T00:00:01"]
    )
    ts.time[2] = ts.time[1] + gap
    before = ts.time.copy()
    result = hk.clean_hk_data(ts)
    assert np.all(result.time == before)


def test_clean_hk_data_replaces_bad_time():
    ts = _hk_timeseries(
        [
            "2000-01-01T00:00:00",
            "2025-01-01T00:00:01",
            "2025-01-01T00:00:02",
            "2025-01-01T00:00:03",
        ]
    )
    result = hk.clean_hk_data(ts)
    assert np.all(result.time >= hk.MIN_TIME_BAD)
    assert abs(result.time[0] - result.time[1] + 1 * u.s) < 1 * u.ms
