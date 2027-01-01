"""Hourly PM2.5 from the US Embassy monitor in Dhaka, from the public OpenAQ archive (location 8415).

The files checked by the monitoring programme for 2016 to June 2022 come from Kaggle (CC0) and go in data/raw by hand:
https://www.kaggle.com/datasets/shawkatsujon/dhaka-bangladesh-hourly-air-quality-20162022
"""
import gzip
import io
import re
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

from config import RAW

URL = "https://openaq-data-archive.s3.amazonaws.com/"


def get(url):
    for _ in range(4):
        try:
            return urllib.request.urlopen(url, timeout=30).read()
        except OSError as e:
            error = e
    raise error


if __name__ == "__main__":
    keys = []
    for year in range(2016, 2027):
        page = get(f"{URL}?list-type=2&prefix=records/csv.gz/locationid=8415/year={year}/").decode()
        keys += re.findall(r"<Key>([^<]*)<", page)
    with ThreadPoolExecutor(32) as pool:
        days = list(pool.map(lambda k: pd.read_csv(io.BytesIO(gzip.decompress(get(URL + k)))), keys))
    df = pd.concat(days)
    print(len(keys), "days", df.parameter.value_counts().to_dict(), df.units.unique())
    df[df.parameter == "pm25"][["datetime", "value"]].to_csv(RAW / "embassy_openaq.csv", index=False)
