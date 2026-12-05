"""ERA5 NetCDF files as delivered by the Copernicus Climate Data Store (CDS).

A monthly file is either one NetCDF or a zip of two, split by GRIB step type
(instantaneous and accumulated variables). Surveyed on 2026-12-03.
"""

from __future__ import annotations

import re

# Zip members, by GRIB step type.
INSTANT = "instant"
ACCUM = "accum"
MEMBERS = {
    INSTANT: "data_stream-oper_stepType-instant.nc",
    ACCUM: "data_stream-oper_stepType-accum.nc",
}
# Role of a variable requested on its own, in a NetCDF beside the month's file.
SUPPLEMENT = "supplement"

# The month a file covers, from its name.
MONTH_NAME = re.compile(r"_(?P<year>\d{4})_(?P<month>\d{2})\.(?:zip|nc)$")

TIME = "valid_time"
LATITUDE = "latitude"
LONGITUDE = "longitude"
PRESSURE_LEVEL = "pressure_level"  # only in pressure-level files, of size 1
ENSEMBLE_MEMBER = "number"  # always 0: the reanalysis, not the ensemble
# Per time step: "0001" final ERA5, "0005" preliminary ERA5T.
EXPVER = "expver"
COORDINATES = (TIME, LATITUDE, LONGITUDE, PRESSURE_LEVEL, ENSEMBLE_MEMBER, EXPVER)

TIME_UNITS = "seconds since 1970-01-01"  # UTC

UNITS = {
    "u100": "m s**-1",
    "v100": "m s**-1",
    "u10": "m s**-1",
    "v10": "m s**-1",
    "i10fg": "m s**-1",
    "u": "m s**-1",
    "v": "m s**-1",
    "t2m": "K",
    "d2m": "K",
    "sp": "Pa",
    "msl": "Pa",
    "blh": "m",
    "sshf": "J m**-2",  # accumulated over the hour ending at valid_time
    "tp": "m",  # accumulated over the hour ending at valid_time
    "cape": "J kg**-1",
    "tcc": "(0 - 1)",
    "fsr": "m",
    PRESSURE_LEVEL: "hPa",
}
