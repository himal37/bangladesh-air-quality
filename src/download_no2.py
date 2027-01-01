"""Sentinel-5P tropospheric NO2 over Bangladesh, as monthly means on a 0.035 degree grid.

Reads only the Bangladesh window from the public cloud files (https://registry.opendata.aws/sentinel5p/).
The reprocessed archive is used until July 2022 and the standard one after that, because the older
standard files used earlier algorithms that read too low.
Usage: python src/download_no2.py 2019 2020 ...
"""
import calendar
import os
import re
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import numpy as np

os.environ.update(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", GDAL_HTTP_MAX_RETRY="4", GDAL_HTTP_RETRY_DELAY="1")
import rasterio
import rasterio.windows
from rasterio.transform import from_origin
from rasterio.warp import Resampling, reproject

from config import BOX, QA, RAW

URL = "https://meeo-s5p.s3.amazonaws.com/"
RES = 0.035
SHAPE = (round((BOX[3] - BOX[1]) / RES), round((BOX[2] - BOX[0]) / RES))
GRID = from_origin(BOX[0], BOX[3], RES, RES)


def files(year, month, day):
    archive = "RPRO" if (year, month) < (2022, 8) else "OFFL"
    query = f"{URL}?list-type=2&prefix=COGT/{archive}/L2__NO2___/{year}/{month:02d}/{day:02d}/"
    for _ in range(4):
        try:
            page = urllib.request.urlopen(query, timeout=30).read().decode()
            break
        except OSError:
            page = ""
    keys = re.findall(r"<Key>([^<]*tropospheric_column_4326\.tif)<", page)
    # orbits that start between 04:30 and 07:00 UTC pass over Bangladesh in the early afternoon
    return [k for k in keys if "0430" <= re.search(r"____\d{8}T(\d{4})", k)[1] < "0700"]


def window(key):
    out = np.full(SHAPE, np.nan, "float32")
    with rasterio.open(f"/vsicurl/{URL}{key}") as src:
        w = src.window(*BOX).round_offsets().round_lengths()
        full = rasterio.windows.Window(0, 0, src.width, src.height)
        if not rasterio.windows.intersect(w, full):
            return out
        w = w.intersection(full)
        a = src.read(1, window=w)
        reproject(a, out, src_transform=src.window_transform(w), src_crs=src.crs, dst_transform=GRID,
                  dst_crs=src.crs, src_nodata=src.nodata, dst_nodata=np.nan, resampling=Resampling.nearest)
    return out


def orbit(key):
    for _ in range(3):
        try:
            no2 = window(key)
            if np.isnan(no2).all():
                return None
            qa = window(key.replace("nitrogendioxide_tropospheric_column", "qa_value"))
            return np.where(qa >= QA, no2, np.nan)
        except rasterio.RasterioIOError:
            pass
    print("failed", key, flush=True)


def month(year, m):
    out = RAW / f"no2_{year}_{m:02d}.npz"
    if out.exists():
        return
    with ThreadPoolExecutor(16) as pool:
        keys = sum(pool.map(lambda d: files(year, m, d), range(1, calendar.monthrange(year, m)[1] + 1)), [])
        maps = [o for o in pool.map(orbit, keys) if o is not None]
    if not maps:
        print(year, m, "no data", flush=True)
        return
    stack = np.stack(maps)
    versions = sorted({k.split("_PRODUCT")[0].split("_")[-2] for k in keys})
    count = np.isfinite(stack).sum(0)
    mean = np.where(count > 0, np.nansum(stack, 0) / np.maximum(count, 1), np.nan)
    np.savez_compressed(out, mean=mean.astype("float32"), count=count.astype("int16"), versions=versions)
    print(year, m, len(keys), len(maps), versions, round(float(np.nanmean(mean)) * 1e6, 1), flush=True)


if __name__ == "__main__":
    for y in map(int, sys.argv[1:] or range(2019, 2027)):
        for m in range(1, 13):
            month(y, m)
