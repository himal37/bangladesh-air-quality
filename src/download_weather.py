"""Daily weather at Dhaka airport from the NOAA Global Summary of the Day (https://registry.opendata.aws/noaa-gsod/)."""
import io
import urllib.request

import pandas as pd

from config import DATA

if __name__ == "__main__":
    parts = []
    for year in range(2016, 2026):
        url = f"https://noaa-gsod-pds.s3.amazonaws.com/{year}/41922099999.csv"
        parts.append(pd.read_csv(io.BytesIO(urllib.request.urlopen(url, timeout=60).read())))
    d = pd.concat(parts)
    out = pd.DataFrame({"temperature": (d.TEMP.where(d.TEMP < 999) - 32) / 1.8, "dew_point": (d.DEWP.where(d.DEWP < 999) - 32) / 1.8,
                        "wind": d.WDSP.where(d.WDSP < 999) * .5144, "visibility": d.VISIB.where(d.VISIB < 999) * 1.609})
    out.index = pd.to_datetime(d.DATE)
    out.round(2).to_csv(DATA / "dhaka_weather_daily.csv", index_label="day")
    print(out.describe().round(1), out.groupby(out.index.year).count())
