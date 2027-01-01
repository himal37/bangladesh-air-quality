"""Monthly satellite-derived PM2.5 (V6.GL.03, 0.01 degree) for Bangladesh, 1998 to 2024.

Reads only the Bangladesh part of each file from https://www.satpm.org/v6-gl-03.
An older version is in Earth Engine as projects/sat-io/open-datasets/GLOBAL-SATELLITE-PM25/MONTHLY.
"""
from concurrent.futures import ProcessPoolExecutor

import fsspec
import h5py
import numpy as np
import xarray as xr

from config import BOX, RAW, YEARS

URL = "https://satpmdata.s3.amazonaws.com/V6GL03/CNNPM25/Monthly/AS"


def month(ym):
    y, m = ym
    path = f"{URL}/V6GL03.CNNPM25.AS.{y}{m:02d}-{y}{m:02d}.nc"
    for _ in range(4):
        try:
            with fsspec.filesystem("http").open(path, block_size=2**20) as f, h5py.File(f) as h:
                lat, lon = h["lat"][:], h["lon"][:]
                i = np.flatnonzero((lat > BOX[1]) & (lat < BOX[3]))
                j = np.flatnonzero((lon > BOX[0]) & (lon < BOX[2]))
                return lat[i], lon[j], h["PM25"][i[0]:i[-1] + 1, j[0]:j[-1] + 1]
        except OSError as e:
            error = e
    raise error


if __name__ == "__main__":
    months = [(y, m) for y in YEARS for m in range(1, 13)]
    with ProcessPoolExecutor(12) as pool:
        parts = list(pool.map(month, months))
    time = np.array([f"{y}-{m:02d}-01" for y, m in months], "datetime64[ns]")
    pm = xr.DataArray(np.stack([p[2] for p in parts]), dims=("time", "lat", "lon"), name="pm25",
                      coords={"time": time, "lat": parts[0][0], "lon": parts[0][1]})
    print(pm.shape, float(pm.min()), float(pm.mean()), float(pm.max()), int(pm.isnull().sum()))
    pm.to_netcdf(RAW / "pm25_monthly.nc", encoding={"pm25": {"zlib": True, "complevel": 4, "dtype": "float32"}})
