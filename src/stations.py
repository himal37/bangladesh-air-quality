"""Clean the hourly readings of the Department of Environment stations (CAMS-BD, https://data.mendeley.com/datasets/hwmzyh5w4w/1).

Put the four Excel files in data/raw/cams. Only PM2.5 is used: the NO2 readings drift and jump between years.
"""
import re

import numpy as np
import pandas as pd
import python_calamine as xl

from config import DATA, RAW

# name in the files: (clean name, latitude, longitude, where the position comes from)
OFFICIAL = "Department of Environment"
STATIONS = {
    "Sangsad": ("Dhaka, Parliament", 23.76, 90.39, OFFICIAL), "BARC": ("Dhaka, Farmgate", 23.76, 90.39, OFFICIAL),
    "Darussalam": ("Dhaka, Darus Salam", 23.78, 90.36, OFFICIAL), "DoE": ("Dhaka, Agargaon", 23.78, 90.38, "approximate"),
    "Gazipur": ("Gazipur", 23.99, 90.42, OFFICIAL), "Narayanganj": ("Narayanganj", 23.63, 90.51, OFFICIAL),
    "TV": ("Chattogram, Khulshi", 22.36, 91.80, OFFICIAL), "Agrabad": ("Chattogram, Agrabad", 22.32, 91.81, OFFICIAL),
    "CDA": ("Chattogram, CDA", 22.32, 91.81, "approximate"), "Khulna": ("Khulna", 22.48, 89.53, OFFICIAL),
    "Rajshahi": ("Rajshahi", 24.38, 88.61, OFFICIAL), "Sylhet": ("Sylhet", 24.89, 91.87, OFFICIAL),
    "Barishal": ("Barishal", 22.71, 90.36, OFFICIAL), "Savar": ("Savar", 23.85, 90.27, "approximate"),
    "Mymensing": ("Mymensingh", 24.75, 90.40, "approximate"), "Rangpur": ("Rangpur", 25.75, 89.25, "approximate"),
    "Cumilla": ("Cumilla", 23.46, 91.18, "approximate"), "Narsingdi": ("Narsingdi", 23.92, 90.72, "approximate")}


# five stations have no dates in the 2012 to 2021 file. Their rows line up hour by hour with these stations, so dates are copied
DATES_FROM = {"Khulna": "Gazipur", "Sangsad": "Gazipur", "Rajshahi": "Barishal", "Rangpur": "Cumilla", "Narsingdi": "Mymensing"}


def clean_name(s):
    s = "Narayanganj" if s.startswith("Naray") else s
    return next(k for k in STATIONS if s.startswith(k))


def number(v):
    return pd.to_numeric(pd.Series(v), errors="coerce").to_numpy(float)


def first_file(d):
    """2012 to 2021. Dates are mixed: some are Excel numbers, some are text, and in some months day and month were swapped."""
    for name, other in DATES_FROM.items():
        a, b = d.index[d.name == name], d.index[d.name == other]
        n = min(len(a), len(b))
        same = (d.Time[a[:n]].astype(str).to_numpy() == d.Time[b[:n]].astype(str).to_numpy()).mean()
        assert same > 0.98, (name, same)
        d.loc[a[:n], "Date"] = d.loc[b[:n], "Date"].to_numpy()
    clock = d["Time"].map(lambda t: bool(re.fullmatch(r"\d{1,2}(:\d\d)?", str(t).split(".0")[0])))
    number_date = d["Date"].map(lambda v: isinstance(v, float))
    d = d[(clock | ((d["Time"] == "") & number_date)) & (d["Date"] != "") & (d["Date"] != "Date")].copy()
    # from 2021 the hour is inside the date, and midnight closes the day before
    d["Date"] = d["Date"].where(d["Time"] != "", d["Date"].map(lambda v: v - 1 / 48 if isinstance(v, float) else v))
    text = d["Date"].map(lambda v: isinstance(v, str))
    day = pd.Series(pd.NaT, index=d.index, dtype="datetime64[ns]")
    day[text] = pd.to_datetime(d.Date[text], format="%d/%m/%Y")
    day[~text] = pd.Timestamp("1899-12-30") + pd.to_timedelta(np.floor(d.Date[~text].astype(float) + 1e-4), unit="D")
    d["day"], fixed = day, 0
    for _, g in d.groupby("name", sort=False):
        block = (g.day != g.day.shift()).cumsum()
        previous = None
        for _, idx in g.groupby(block).groups.items():
            v = d.at[idx[0], "day"]
            if previous is not None and v != previous + pd.Timedelta(days=1) and v.day <= 12:
                swapped = pd.Timestamp(v.year, v.day, v.month)
                if swapped == previous + pd.Timedelta(days=1):
                    d.loc[idx, "day"], v, fixed = swapped, swapped, fixed + 1
            previous = v
    print("days with day and month swapped back:", fixed)
    return d


def load():
    parts = []
    for f in sorted((RAW / "cams").glob("*.xlsx")):
        rows = xl.CalamineWorkbook.from_path(str(f)).get_sheet_by_index(0).to_python()
        d = pd.DataFrame(rows[1:], columns=rows[0])
        d["name"] = d.Location.map(clean_name)
        if "Date & Time" in d:
            t = pd.to_datetime(d["Date & Time"].astype(str), errors="coerce", format="mixed")
            d = d[t.notna()].assign(day=(t - pd.Timedelta(minutes=30)).dt.floor("D"))    # 00:00 closes the day before
        else:
            d = first_file(d)
        parts.append(pd.DataFrame({"name": d.name.values, "day": d.day.values, "pm25": number(d["PM2.5"]), "pm10": number(d["PM10"])}))
    return pd.concat(parts, ignore_index=True)


def daily(h):
    """Daily means from hours that pass simple checks, for days with at least 18 good hours."""
    v = h.pm25
    same = (h.name != h.name.shift()) | (v != v.shift())
    run = v.groupby(same.cumsum()).transform("size")
    checks = {"missing": v.isna(), "zero or below": v <= 0, "instrument limit (985 or more)": v >= 985,
              "same value six hours or more": (run >= 6) & v.notna(), "PM2.5 far above PM10": (v > 1.5 * h.pm10) & (h.pm10 > 0) & (v > 30)}
    bad = pd.concat(checks, axis=1)
    print((100 * bad.mean()).round(1).to_string())
    g = h[~bad.any(axis=1)].groupby(["name", "day"]).pm25.agg(["mean", "count"])
    return g["mean"][g["count"] >= 18].unstack("name")


if __name__ == "__main__":
    d = daily(load())
    d = d[d.index >= "2012-11-01"].sort_index()
    pd.DataFrame.from_dict(STATIONS, orient="index", columns=["station", "lat", "lon", "position"]).to_csv(DATA / "stations.csv", index_label="code")
    d.round(1).to_csv(DATA / "stations_daily.csv", index_label="day")
    print(d.groupby(d.index.year).count().to_string())
    print(d.groupby(d.index.year).mean().round(0).to_string())
