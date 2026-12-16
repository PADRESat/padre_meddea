********
Releases
********

Notable changes to this project will be documented in this file.
The format is based on `Keep a Changelog <https://keepachangelog.com/en/1.0.0/>`__.

Unreleased
==========

Changed
-------

- Drop support for Python 3.10; Python 3.11 is now the minimum supported version.
- Add support for coordinate calculation for flares to support directivity assessment.
- Add support to parse and check flare list file.

v1.0.0 (2026-11-18)
===================

First release
-------------

- First feature-complete release of the PADRE MeDDEA data-processing package,
  supporting Python 3.10 and later.
- Reads raw binary and Level 0 FITS photon, spectrum, and housekeeping data.
- Provides photon and spectrum processing, including detector decimation,
  energy calibration, and detector-response tools, plus housekeeping
  calibration utilities.
- Includes SWxSOC integration, sample data, user and developer documentation,
  and a test suite.
