"""Turn the raw files into small tables: district by month, satellite values at the stations, and the Dhaka monitor by day."""
import geopandas as gpd
import numpy as np
import pandas as pd
import xarray as xr
from exactextract import exact_extract
from exactextract.raster import NumPyRasterSource

from config import BOX, DATA, MOLEC, RAW

def census():
    """2022 census: people, and the share of homes that cook with wood, straw or dung, and that have a mud floor."""
    x = pd.read_excel(RAW / "census_2022_district.xlsx", sheet_name="Merged_All_Table", engine="calamine").set_index("District")
    x.columns = x.columns.str.strip()
    fuel = [c for c in x.columns if c.startswith("Main Source of Cooking Fuel_") and any(k in c for k in ("Straw", "Wood/", "Dung"))]
    floor = [c for c in x.columns if c.startswith("Household by Floor Material_Soil") and c.endswith("%")]
    assert len(fuel) == 3 and len(floor) == 1, (fuel, floor)
    return pd.DataFrame({"population": x.Population_Total, "urban": 100 * x["Type of Household, Loca_Urban.# Population_Urban"] / x.Population_Total,
                         "solid_fuel": x[fuel].sum(axis=1), "mud_floor": x[floor[0]]})


def districts():
    d = gpd.read_file(RAW / "bgd_admin2.geojson")[["adm2_name", "adm1_name", "area_sqkm", "geometry"]]
    d = d.rename(columns={"adm2_name": "district", "adm1_name": "division"}).sort_values("district", ignore_index=True)
    c = census()
    missing = set(d.district) ^ set(c.index)
    assert not missing, missing
    return d.join(c, on="district")


def people(d):
    """Kontur's population hexagons as points, each with its district."""
    k = gpd.read_file(RAW / "kontur_population_2022.gpkg")
    k["geometry"] = k.geometry.centroid
    k = k.to_crs(4326)
    shapes = d[["district", "geometry"]].to_crs(32646)
    shapes["geometry"] = shapes.simplify(50)
    k_m = k.to_crs(32646)
    j = gpd.sjoin(k_m, shapes, predicate="within")
    edge = k_m.loc[k_m.index.difference(j.index)]       # river banks and coast that fall just outside a district
    shapes["geometry"] = shapes.simplify(500)
    j = pd.concat([j, gpd.sjoin_nearest(edge, shapes, max_distance=3000)])
    j = j[~j.index.duplicated()]
    print("people placed in a district:", round(j.population.sum() / k.population.sum(), 4))
    lonlat = k.loc[j.index].geometry
    return pd.DataFrame({"lon": lonlat.x, "lat": lonlat.y, "people": j.population, "district": j.district})


def by_people(stack, west, north, res, k, d):
    """Average of every layer in every district, weighted by where people live."""
    row, col = ((north - k.lat) / res).astype(int).to_numpy(), ((k.lon - west) / res).astype(int).to_numpy()
    v = stack[:, row, col].astype("float64")
    ok, w = np.isfinite(v), k.people.to_numpy(float)
    out = np.empty((len(stack), len(d)))
    for j, name in enumerate(d.district):
        m = (k.district == name).to_numpy()
        out[:, j] = (np.where(ok[:, m], v[:, m], 0) @ w[m]) / np.maximum(ok[:, m] @ w[m], 1e-9)
    return out


def by_area(stack, box, d):
    """Average of every layer in every district, weighted by the share of each cell inside it."""
    src = NumPyRasterSource(np.ones(stack.shape[1:]), *box, srs_wkt=d.crs.to_wkt())
    out = np.empty((len(stack), len(d)))
    flat = stack.reshape(len(stack), -1)
    for j, f in enumerate(exact_extract(src, d, ["cell_id", "coverage"])):
        v, w = flat[:, f["properties"]["cell_id"]], f["properties"]["coverage"]
        ok = np.isfinite(v)
        out[:, j] = np.where(ok, v, 0) @ w / np.maximum(ok @ w, 1e-9)
    return out


def pm25(d, k):
    pm = xr.open_dataset(RAW / "pm25_monthly.nc").pm25.sortby("lat", ascending=False)
    bad = pm <= 0                                       # empty cells and a few impossible values
    print("PM2.5 cells left out:", int(bad.sum()), "of", pm.size)
    pm = pm.where(~bad)
    west, north = float(pm.lon[0]) - .005, float(pm.lat[0]) + .005
    box = (west, float(pm.lat[-1]) - .005, float(pm.lon[-1]) + .005, north)
    index = pd.to_datetime(pm.time.values)
    t = pd.DataFrame(by_people(pm.values, west, north, .01, k, d), index=index, columns=d.district)
    area = pd.DataFrame(by_area(pm.values, box, d), index=index, columns=d.district)
    recent = pm.sel(time=slice("2020", "2024"))
    maps = xr.Dataset({"dry": recent.where(recent.time.dt.month.isin([11, 12, 1, 2])).mean("time"),
                       "monsoon": recent.where(recent.time.dt.month.isin([6, 7, 8, 9])).mean("time")})
    maps.astype("float32").to_netcdf(DATA / "pm25_maps_2020_2024.nc", encoding={v: {"zlib": True} for v in maps})
    places = pd.read_csv(DATA / "stations.csv", index_col=0)[["lat", "lon"]]
    places.loc["Embassy"] = 23.7964, 90.4246
    cells = pd.DataFrame({n: pm.sel(lat=p.lat, lon=p.lon, method="nearest").to_series() for n, p in places.iterrows()})
    return t, area, cells


def no2(d, k):
    layers, valid, versions, stacks = {}, {}, {}, []
    for f in sorted(RAW.glob("no2_*.npz")):
        z = np.load(f)
        when = pd.Timestamp(int(f.stem[4:8]), int(f.stem[9:]), 1)
        layers[when] = z["mean"] * MOLEC / 1e15
        valid[when] = float(z["count"].mean())
        versions[when] = " ".join(z["versions"])
        if when.year >= 2023 and when.month in (11, 12, 1, 2) and "030000" not in versions[when]:
            stacks.append(layers[when])
    np.savez_compressed(DATA / "no2_dry_season_2023_2026.npz", mean=np.nanmean(stacks, 0).astype("float32"))
    info = pd.DataFrame({"clear_days_per_cell": valid, "versions": versions}).round(1)
    a = np.stack(list(layers.values()))
    return pd.DataFrame(by_people(a, BOX[0], BOX[3], .035, k, d), index=list(layers), columns=d.district), info


def monitor():
    k = pd.concat(pd.read_csv(f) for f in sorted(RAW.glob("Dhaka_PM2.5_*.csv")))
    k["time"] = pd.to_datetime(k["Date (LT)"], format="%d/%m/%Y %H:%M")
    k = k[k["QC Name"] == "Valid"].drop_duplicates("time").set_index("time")["Raw Conc."]
    o = pd.read_csv(RAW / "embassy_openaq.csv")
    o = o.set_index(pd.to_datetime(o.datetime.str[:19])).value
    o = o[(o > -20) & (o < 985)]                        # -999 means missing, 985 means the instrument was at its limit
    both = pd.concat([k, o], axis=1, sort=True).dropna()
    print("hours in both files:", len(both), "same value:", ((both.iloc[:, 0] - both.iloc[:, 1]).abs() < 1).mean().round(3))
    h = pd.concat([k[k < 985], o[o.index > k.index.max()]]).sort_index()
    day = h.groupby(h.index.floor("D")).agg(["mean", "count"])
    day = day[day["count"] >= 18]["mean"].rename("pm25")
    return day.asfreq("D")


if __name__ == "__main__":
    d = districts()
    small = d.copy()
    small["geometry"] = d.to_crs(32646).simplify(400).to_crs(4326)
    small.round({"urban": 1, "solid_fuel": 1, "mud_floor": 1}).to_file(DATA / "districts.geojson", driver="GeoJSON", COORDINATE_PRECISION=4)
    k = people(d)
    t, area, cells = pm25(d, k)
    n, info = no2(d, k)
    day = monitor()
    for table, name in ((t.round(2), "pm25_district_month"), (area.round(2), "pm25_district_month_by_area"),
                        (cells.round(2), "pm25_at_stations"), (n.round(3), "no2_district_month"), (info, "no2_quality")):
        table.to_csv(DATA / f"{name}.csv", index_label="month")
    day.round(1).to_csv(DATA / "dhaka_monitor_daily.csv", index_label="day")
    print(t.shape, n.shape, int(t.isna().sum().sum()), int(n.isna().sum().sum()), day.count())
    print(d[["population", "urban", "solid_fuel", "mud_floor"]].describe().round(1))
