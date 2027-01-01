"""Draw the README figures.

Default theme:  python src/figures.py
Another theme:  python src/figures.py dark   (saved in figures/themes/dark/)
Every theme:    python src/figures.py all
"""
import sys

import geopandas as gpd
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patheffects import withStroke
from shapely import box

from config import BOX, DATA, FIGURES, NATIONAL, RESULTS, WHO
from themes import DEFAULT, THEMES, style

PM = "Satellite PM2.5: Washington University, V6.GL.03."
MON = " Stations: Department of Environment (CAMS-BD) and US Embassy, Dhaka."
S5P = "NO2: Copernicus Sentinel-5P, cloud-free pixels."


def use(name):
    """Switch every chart to one theme."""
    global FIRST, SECOND, THIRD, PALE, PAPER, INK, MUTED, AXIS, FIRST_MAP, SECOND_MAP, HALO, OUT
    t = THEMES[name]
    FIRST, SECOND, THIRD, PALE, PAPER, INK, MUTED, AXIS = (t[k] for k in ("first", "second", "third", "pale", "paper", "ink", "muted", "axis"))
    FIRST_MAP, SECOND_MAP = (LinearSegmentedColormap.from_list(k, t[k]) for k in ("first_map", "second_map"))
    HALO = [withStroke(linewidth=2.5, foreground=PAPER)]
    OUT = FIGURES if name == DEFAULT else FIGURES / "themes" / name
    OUT.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(style(name))


def finish(fig, title, subtitle, name, top=0.86, note=PM):
    fig.text(0.02, 0.985, title, fontsize=13, fontweight="bold", va="top")
    fig.text(0.02, 0.985 - 0.32 / fig.get_figheight(), subtitle, color=MUTED, va="top")
    fig.text(0.02, 0.01, note, color=MUTED, fontsize=7.5, va="bottom")
    fig.tight_layout(rect=(0, 0.04, 1, top), h_pad=2.5)
    fig.savefig(OUT / name, dpi=160, facecolor=PAPER)
    plt.close(fig)


def places(ax, names):
    for name, (x, y) in names.items():
        ax.plot(x, y, "o", color=INK, markersize=4, markeredgecolor=PAPER)
        ax.annotate(name, (x, y), xytext=(5, 3), textcoords="offset points", fontsize=8.5, path_effects=HALO)


CITIES = {"Dhaka": (90.41, 23.81), "Chattogram": (91.80, 22.34), "Rajshahi": (88.60, 24.37), "Sylhet": (91.87, 24.90), "Khulna": (89.56, 22.82)}


def raster(ax, a, extent, d, **kw):
    im = ax.imshow(a, extent=extent, interpolation="nearest", **kw)
    outside = gpd.GeoSeries([box(80, 15, 100, 32)], crs=4326).difference(d.union_all().buffer(0.005))
    outside.plot(ax=ax, color=PAPER, zorder=2)
    d.boundary.plot(ax=ax, color=PAPER, linewidth=0.35, zorder=3)
    ax.set(xlim=(87.95, 92.75), ylim=(20.55, 26.7), aspect=1 / np.cos(np.radians(23.7)))
    ax.set_axis_off()
    return im


def pm_maps(d):
    m = xr.open_dataset(DATA / "pm25_maps_2020_2024.nc")
    extent = (float(m.lon[0]), float(m.lon[-1]), float(m.lat[-1]), float(m.lat[0]))
    fig, axes = plt.subplots(1, 2, figsize=(9, 6.6))
    for ax, v, t in ((axes[0], "dry", "November to February"), (axes[1], "monsoon", "June to September")):
        raster(ax, m[v].values, extent, d, cmap=FIRST_MAP, vmin=0, vmax=150)
        ax.set_title(t, loc="left", fontsize=11, fontweight="bold", color=INK)
        places(ax, CITIES)
    s = pd.read_csv(RESULTS / "districts.csv")
    dry, wet = (np.average(s[c], weights=s.population) for c in ("pm25_dry", "pm25_monsoon"))
    finish(fig, "Winter air is more than three times as polluted as monsoon air",
           f"Average PM2.5, 2020 to 2024. The average resident breathes {dry:.0f} µg/m³ in the dry season and {wet:.0f} in the monsoon",
           "pm25_seasons.png", 0.9)


def add_bar(path, cmap, label, hi):
    """Colour key as its own strip under a finished map figure."""
    img = plt.imread(path)
    fig = plt.figure(figsize=(img.shape[1] / 160, img.shape[0] / 160 + 0.7))
    h = 0.7 / fig.get_figheight()
    ax = fig.add_axes((0, h, 1, 1 - h)); ax.imshow(img); ax.set_axis_off()
    c = fig.add_axes((0.3, h * 0.68, 0.4, h * 0.18))
    cb = fig.colorbar(plt.cm.ScalarMappable(plt.Normalize(0, hi), cmap), cax=c, orientation="horizontal")
    cb.set_label(label, fontsize=8.5); cb.outline.set_visible(False)
    fig.savefig(path, dpi=160, facecolor=PAPER); plt.close(fig)


def check():
    s = pd.read_csv(RESULTS / "satellite_check_station.csv")
    c = s.groupby("city")[["ground", "satellite"]].mean().sort_values("ground")
    y = np.arange(len(c))
    fig, ax = plt.subplots(figsize=(8.6, 5.4))
    ax.hlines(y, c.min(axis=1), c.max(axis=1), color=AXIS, linewidth=2)
    ax.scatter(c.satellite, y, s=70, color=FIRST, edgecolor=PAPER, linewidth=1.5, zorder=3, label="Satellite estimate")
    ax.scatter(c.ground, y, s=70, color=SECOND, edgecolor=PAPER, linewidth=1.5, zorder=4, label="Ground stations")
    ax.axvline(NATIONAL, color=INK, linewidth=1, linestyle=(0, (4, 3)))
    ax.text(NATIONAL - 1, len(c) - 0.6, f"Bangladesh limit, {NATIONAL}", fontsize=8.5, ha="right")
    ax.set_yticks(y, c.index, color=INK)
    ax.set(xlim=(0, 115), ylim=(-0.6, len(c) - 0.1), xlabel="Average PM2.5 over the same months, µg/m³")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower center", ncols=2, bbox_to_anchor=(0.5, 0.98))
    finish(fig, "The satellite is a weak guide to which city is worse",
           "It reads far below the stations in Rangpur and Mymensingh, and above them in Chattogram", "satellite_check.png", 0.88, PM + MON)


def ranks():
    t = pd.read_csv(RESULTS / "districts.csv").sort_values("ground_estimate").reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(8, 11))
    ax.hlines(t.index, t.ground_low, t.ground_high, color=PALE, linewidth=5)
    ax.scatter(t.ground_estimate, t.index, s=26, color=FIRST, zorder=3)
    ax.axvline(NATIONAL, color=INK, linewidth=1, linestyle=(0, (4, 3)))
    ax.text(NATIONAL - 1, 62.6, f"Bangladesh\nlimit, {NATIONAL}", ha="right", va="top", fontsize=8.5)
    ax.set_yticks(t.index, t.district, fontsize=7.5, color=INK)
    ax.set(xlim=(0, 130), ylim=(-0.8, 63.8), xlabel="PM2.5 at ground level, 2020 to 2024, µg/m³")
    ax.grid(axis="y", visible=False)
    finish(fig, "Every district is above the limit, but their order is uncertain",
           "Dot: satellite value moved to ground level. Bar: from the smallest to the largest error seen in 12 cities", "district_ranges.png", 0.94, PM + MON)


def trend():
    y = pd.read_csv(RESULTS / "national_by_year.csv", index_col=0).pm25
    fig, ax = plt.subplots(figsize=(9, 4.4))
    ax.plot(y.index, y, color=FIRST, linewidth=2, marker="o", markersize=5, markeredgecolor=PAPER)
    for v, t in ((NATIONAL, f"Bangladesh limit, {NATIONAL}"), (WHO, f"WHO guideline, {WHO}")):
        ax.axhline(v, color=INK, linewidth=1, linestyle=(0, (4, 3)))
        ax.text(2024.6, v + 1.5, t, ha="right", fontsize=9)
    for k in (1998, y.idxmax(), 2024):
        ax.annotate(f"{y[k]:.0f}", (k, y[k]), xytext=(0, 9), textcoords="offset points", ha="center", fontsize=9.5)
    ax.set(ylim=(0, 90), xlim=(1997.4, 2024.8), ylabel="Yearly PM2.5, µg/m³")
    ax.grid(axis="x", visible=False)
    finish(fig, "PM2.5 rose until about 2011 and has stayed high since",
           "Satellite estimate for the average resident, with 2022 census population in every year", "pm25_trend.png", 0.87)


def no2(d):
    a = np.load(DATA / "no2_dry_season_2023_2026.npz")["mean"]
    extent = (BOX[0], BOX[0] + a.shape[1] * .035, BOX[3] - a.shape[0] * .035, BOX[3])
    n = pd.read_csv(DATA / "no2_district_month.csv", index_col=0, parse_dates=True)[:"2026-10"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 5.6), width_ratios=(1, 1.25))
    im = raster(axes[0], a, extent, d, cmap=SECOND_MAP, vmin=0, vmax=15)
    axes[0].set_title("Where: dry seasons, 2023 to 2026", loc="left", fontsize=10.5, fontweight="bold", color=INK)
    places(axes[0], {k: CITIES[k] for k in ("Dhaka", "Chattogram", "Khulna", "Sylhet")})
    cb = fig.colorbar(im, ax=axes[0], orientation="horizontal", shrink=0.8, pad=0.02, aspect=30)
    cb.set_label("NO2, 10¹⁵ molecules/cm²", fontsize=8.5); cb.outline.set_visible(False)
    ax = axes[1]
    groups = {"Dhaka, Gazipur, Narayanganj": (n[["Dhaka", "Gazipur", "Narayanganj"]].mean(axis=1), SECOND),
              "Chattogram": (n.Chattogram, FIRST), "Bandarban (hills)": (n.Bandarban, THIRD)}
    for name, (s, c) in groups.items():
        r = s.rolling(12).mean()
        ax.plot(r.index, r, color=c, linewidth=2.2)
        ax.annotate(name, (r.index[-1], r.iloc[-1]), xytext=(0, -18 if c == SECOND else 10), textcoords="offset points", ha="right", fontsize=9, path_effects=HALO)
    ax.axvline(pd.Timestamp("2023-11-26"), color=INK, linewidth=1.2, linestyle="--")
    ax.text(pd.Timestamp("2023-12-20"), 13.7, "Satellite processing\nchanged, Nov 2023", fontsize=8.5, va="top", color=INK)
    ax.set(ylim=(0, 14), ylabel="NO2, 10¹⁵ molecules/cm²", xlim=(pd.Timestamp("2019-10-01"), pd.Timestamp("2027-01-15")))
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.set_title("When: average of the last 12 months", loc="left", fontsize=10.5, fontweight="bold", color=INK)
    finish(fig, "NO2 marks the traffic and industry belt around Dhaka",
           "It reads lower since 2023, but part of the drop may come from a change in the satellite processing", "no2.png", 0.88, S5P)


def exposure():
    g = pd.read_csv(RESULTS / "exposure_by_group.csv")
    names = ["1\nfewest", "2", "3", "4", "5\nmost"]
    fig, axes = plt.subplots(1, 3, figsize=(10, 4.2))
    for ax, c, t, color in zip(axes, ("no2_2023_2026", "pm25", "solid_fuel"), ("NO2 outdoors, 10¹⁵ molecules/cm²", "PM2.5 outdoors, µg/m³",
                                                       "Homes cooking with solid fuel, %"), (SECOND, FIRST, THIRD)):
        ax.bar(range(5), g[c], color=color, width=0.62)
        for i, v in enumerate(g[c]):
            ax.text(i, v + g[c].max() * .02, f"{v:.1f}" if c.startswith("no2") else f"{v:.0f}", ha="center", fontsize=9)
        ax.set_title(t, loc="left", fontsize=10, fontweight="bold", color=INK)
        ax.set_xticks(range(5), names, fontsize=8.5)
        ax.set_xlabel("Homes with a mud floor", fontsize=8.5)
        ax.set_yticks([]); ax.spines["left"].set_visible(False); ax.grid(visible=False)
    finish(fig, "Better-off districts have dirtier outdoor air; poorer ones cook with more smoke",
           "64 districts in five groups with about equal numbers of people, by share of homes with a mud floor", "exposure.png", 0.84,
           PM + " " + S5P + " 2022 census, Bangladesh Bureau of Statistics.")


def forecast():
    f = pd.read_csv(RESULTS / "forecasts.csv")
    p = pd.read_csv(RESULTS / "forecast_one_day.csv", index_col=0, parse_dates=True).asfreq("D")["2023-11":"2024-04"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.8), width_ratios=(1.5, 1))
    ax = axes[0]
    ax.fill_between(p.index, p.low, p.high, color=PALE, linewidth=0, label="90% range")
    ax.plot(p.index, p.forecast, color=FIRST, linewidth=1.8, label="Forecast the day before")
    ax.plot(p.index, p.actual, color=INK, linewidth=1.2, label="Measured")
    ax.set(ylim=(0, 500), ylabel="Daily PM2.5, µg/m³")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b\n%Y")); ax.xaxis.set_major_locator(mdates.MonthLocator())
    ax.legend(loc="lower left", bbox_to_anchor=(0, 0.98), ncols=3, fontsize=8.5)
    ax = axes[1]
    show = {"Same as today": SECOND, "Usual for the date": THIRD, "Regression with today's weather": FIRST}
    for m, c in show.items():
        s = f[f.model == m]
        ax.plot(s.days_ahead, s.mean_abs_error, color=c, linewidth=2, marker="o", markersize=8, markeredgecolor=PAPER, label=m)
    ax.set(ylim=(0, None), xticks=[1, 3, 7], xlabel="Days ahead", ylabel="Average error, µg/m³", xlim=(0.6, 7.4))
    ax.legend(loc="lower right", fontsize=8.5)
    finish(fig, "Today's air and weather help for tomorrow, but not for next week",
           f"Dhaka, US Embassy monitor. Test repeated for {f.test_months.max()} months from 2019. Left: one winter", "forecast.png", 0.87,
           "US Embassy monitor through OpenAQ and Kaggle. Weather: NOAA.")


if __name__ == "__main__":
    d = gpd.read_file(DATA / "districts.geojson")
    asked = sys.argv[1] if len(sys.argv) > 1 else DEFAULT
    for theme in THEMES if asked == "all" else [asked]:
        use(theme)
        pm_maps(d)
        add_bar(OUT / "pm25_seasons.png", FIRST_MAP, "PM2.5, µg/m³", 150)
        check(); ranks(); trend(); no2(d); exposure(); forecast()
