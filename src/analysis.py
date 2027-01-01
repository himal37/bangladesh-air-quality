"""District levels, trends, satellite check and exposure. Writes small tables to results/. Forecasts are in forecast.py."""
import json

import geopandas as gpd
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import kendalltau, spearmanr, theilslopes
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GroupKFold, KFold

from config import DATA, DRY, NATIONAL, RESULTS, WHO

RESULTS.mkdir(exist_ok=True)
rng = np.random.default_rng(1)
RECENT = slice("2020", "2024")
MONSOON = [6, 7, 8, 9]


def load(name):
    return pd.read_csv(DATA / f"{name}.csv", index_col=0, parse_dates=True)


def monthly(day, need=20):
    m = day.resample("MS").agg(["mean", "count"])
    return m["mean"][m["count"] >= need]


def pairs():
    """One row per station and month: ground reading, satellite value and city. Stations in one city stay together."""
    cells, days = load("pm25_at_stations"), load("stations_daily")
    days["Embassy"] = load("dhaka_monitor_daily").pm25
    names = pd.read_csv(DATA / "stations.csv", index_col=0).station.to_dict() | {"Embassy": "Dhaka, US Embassy"}
    rows = []
    for code in days:
        g = monthly(days[code])
        j = pd.DataFrame({"ground": g, "satellite": cells[code]}).dropna()
        rows.append(j.assign(station=names[code], city=names[code].split(",")[0]).rename_axis("month").reset_index())
    p = pd.concat(rows, ignore_index=True)
    p["season"] = np.select([p.month.dt.month.isin([12, 1, 2]), p.month.dt.month.isin(MONSOON)], ["Dec to Feb", "Jun to Sep"], "Other months")
    return p


def satellite_check(p):
    p["gap"] = p.satellite - p.ground
    by = p.groupby("season").agg(station_months=("gap", "size"), ground=("ground", "mean"), satellite=("satellite", "mean"), gap=("gap", "mean"))
    by["gap_percent"] = 100 * by.gap / by.ground
    by.round(1).to_csv(RESULTS / "satellite_check_season.csv")
    # every calendar month counts the same, so gaps in the record do not tilt a station's average
    m = p.assign(m=p.month.dt.month).groupby(["station", "city", "m"])[["ground", "satellite"]].mean()
    s = m.groupby(["station", "city"]).agg(ground=("ground", "mean"), satellite=("satellite", "mean"), calendar_months=("ground", "size"))
    s["months"] = p.groupby(["station", "city"]).size()
    s = s[s.calendar_months == 12].drop(columns="calendar_months")
    s["gap_percent"] = 100 * (s.satellite / s.ground - 1)
    s.round(1).to_csv(RESULTS / "satellite_check_station.csv")
    c = s.groupby("city")[["ground", "satellite"]].mean()
    left = p[["ground", "satellite"]] - p.groupby([p.station, p.month.dt.month])[["ground", "satellite"]].transform("mean")
    return {"stations": p.station.nunique(), "cities": p.city.nunique(), "station_months": len(p), "r": p.ground.corr(p.satellite),
            "r_without_season_and_place": left.ground.corr(left.satellite), "cities_rank_correlation": spearmanr(c.ground, c.satellite).statistic,
            "cities_compared": len(c)}


def features(p):
    w = 2 * np.pi * p.month.dt.month / 12
    return pd.DataFrame({"log_satellite": np.log(p.satellite), "sin": np.sin(w), "cos": np.cos(w)})


def correction(p):
    """Move satellite values to ground level, and test it in cities the model has not seen."""
    X, y = features(p), np.log(p.ground)
    where = p.station.map(pd.read_csv(DATA / "stations.csv").set_index("station")[["lat", "lon"]].apply(tuple, axis=1).to_dict())
    where = where.map(lambda v: v if isinstance(v, tuple) else (23.796, 90.425))
    big = X.assign(lat=[v[0] for v in where], lon=[v[1] for v in where], year=p.month.dt.year)
    cities = p.city.nunique()
    splits = {"random months hidden": list(KFold(cities, shuffle=True, random_state=1).split(X)),
              "whole cities hidden": list(GroupKFold(cities).split(X, groups=p.city))}
    rows, held = [], None
    for how, parts in splits.items():
        lin, rf = np.empty(len(p)), np.empty(len(p))
        for a, b in parts:
            lin[b] = sm.OLS(y.iloc[a], sm.add_constant(X.iloc[a])).fit().predict(sm.add_constant(X.iloc[b], has_constant="add"))
            rf[b] = RandomForestRegressor(200, min_samples_leaf=5, random_state=1, n_jobs=-1).fit(big.iloc[a], y.iloc[a]).predict(big.iloc[b])
        for name, v in (("Satellite as it is", p.satellite), ("Regression", np.exp(lin)), ("Random forest with location", np.exp(rf))):
            e = v - p.ground
            rows.append({"model": name, "test": how, "typical_error": np.sqrt((e ** 2).mean()), "mean_abs_error": e.abs().mean(),
                         "r2": 1 - (e ** 2).sum() / ((p.ground - p.ground.mean()) ** 2).sum()})
        if how == "whole cities hidden":
            held = np.exp(lin)
    pd.DataFrame(rows).round(3).to_csv(RESULTS / "correction_test.csv", index=False)
    # error of the long-run average in each hidden city: ground divided by corrected satellite
    m = p.assign(fixed=held, m=p.month.dt.month).groupby(["city", "m"])[["ground", "fixed"]].mean().groupby("city").agg(["mean", "size"])
    full = m[m["ground", "size"] == 12]
    ratio = (full["ground", "mean"] / full["fixed", "mean"]).rename("ground_over_corrected")
    ratio.round(3).to_csv(RESULTS / "city_errors.csv")
    return sm.OLS(y, sm.add_constant(X)).fit(), ratio


def district_table(pm, area, no2, d, model, ratio):
    five = pm[RECENT]
    t = pd.DataFrame({"division": d.division, "population": d.population, "pm25": five.mean(),
                      "pm25_dry": five[five.index.month.isin(DRY)].mean(), "pm25_monsoon": five[five.index.month.isin(MONSOON)].mean(),
                      "pm25_by_area": area[RECENT].mean(), "pm25_1998_2002": pm["1998":"2002"].mean()})
    clean = no2["2023":"2026-10"]
    t["no2_2023_2026"] = clean.groupby(clean.index.month).mean().mean()
    long = five.stack().rename("satellite").rename_axis(["month", "district"]).reset_index()
    long["fixed"] = np.exp(model.predict(sm.add_constant(features(long))))
    t["ground_estimate"] = long.groupby("district").fixed.mean()
    e = np.sort(ratio.to_numpy())
    n = len(e)
    lo, hi = e[max(int(np.floor((n + 1) * .05)) - 1, 0)], e[min(int(np.ceil((n + 1) * .95)) - 1, n - 1)]
    t["ground_low"], t["ground_high"] = t.ground_estimate * lo, t.ground_estimate * hi
    # ranks: give every district an error drawn from the hidden cities, many times
    draws = t.ground_estimate.to_numpy() * rng.choice(e, (5000, len(t)))
    ranks = (-draws).argsort(1).argsort(1) + 1
    t["rank"] = t.ground_estimate.rank(ascending=False).astype(int)
    t["rank_low"], t["rank_high"] = np.percentile(ranks, 5, axis=0).astype(int), np.percentile(ranks, 95, axis=0).astype(int)
    t.sort_values("pm25", ascending=False).round(2).to_csv(RESULTS / "districts.csv", index_label="district")
    w = t.population
    return t, {"districts_above_national": int((t.pm25 > NATIONAL).sum()), "districts_low_end_above_national": int((t.ground_low > NATIONAL).sum()),
               "lowest_district_times_who": t.pm25.min() / WHO, "weighted_pm25": np.average(t.pm25, weights=w),
               "weighted_dry": np.average(t.pm25_dry, weights=w), "weighted_monsoon": np.average(t.pm25_monsoon, weights=w),
               "weighted_ground_estimate": np.average(t.ground_estimate, weights=w), "error_range": [lo, hi], "cities_in_range": n,
               "median_rank_width": float((t.rank_high - t.rank_low).median())}


def what_varies(pm):
    """Share of the variation in monthly PM2.5 that comes from the month, the district and the year."""
    a = pm.values.reshape(-1, 12, pm.shape[1])
    total = ((a - a.mean()) ** 2).sum()
    out = {}
    for name, axes in {"month of the year": (0, 2), "district": (0, 1), "year": (1, 2)}.items():
        m = a.mean(axes)
        out[name] = ((m - a.mean()) ** 2).sum() * a.size / m.size / total
    out["everything else"] = 1 - sum(out.values())
    pd.Series(out, name="share").round(3).to_csv(RESULTS / "what_varies.csv", index_label="source")
    return out


def trend(pm, d):
    y = (pm.groupby(pm.index.year).mean() * (d.population / d.population.sum())).sum(axis=1)
    y.round(2).rename("pm25").to_csv(RESULTS / "national_by_year.csv", index_label="year")
    rows = []
    for a, b in [(1998, 2024), (1998, 2011), (2011, 2024)]:
        s = y.loc[a:b]
        slope = theilslopes(s, s.index)[0]
        # moving block bootstrap of the residuals, so that good and bad years may come in runs
        fit = s.median() + slope * (s.index - np.median(s.index))
        res, n = (s - fit).values, len(s)
        boot = []
        for _ in range(2000):
            starts = rng.integers(0, n - 2, n // 3 + 1)
            boot.append(theilslopes(fit + np.concatenate([res[i:i + 3] for i in starts])[:n], s.index)[0])
        rows.append({"from": a, "to": b, "per_decade": 10 * slope, "low": 10 * np.percentile(boot, 2.5),
                     "high": 10 * np.percentile(boot, 97.5), "kendall_p": kendalltau(s.index, s).pvalue})
    pd.DataFrame(rows).round(3).to_csv(RESULTS / "pm25_trend.csv", index=False)
    return {"first_five_years": y.loc[1998:2002].mean(), "last_five_years": y.loc[2020:2024].mean()}


def no2_trend(no2):
    """Yearly change in NO2 without the usual season. Stops before processing version 3.0 (8 November 2026)."""
    rows, no2 = [], no2[:"2026-10"]
    centre = no2[["Dhaka", "Gazipur", "Narayanganj"]].mean(axis=1)
    for name, s in {"Dhaka, Gazipur and Narayanganj": centre, "Chattogram": no2.Chattogram,
                    "Bandarban (hill district)": no2.Bandarban, "All districts": no2.mean(axis=1)}.items():
        for a, b in [("2019", "2022"), ("2022", "2026")]:
            p = s[a:b]
            X = pd.get_dummies(p.index.month, dtype=float).set_axis(p.index)
            X["trend"] = (p.index.year + (p.index.month - 1) / 12) - p.index.year.min()
            f = sm.OLS(np.log(p), X).fit(cov_type="HAC", cov_kwds={"maxlags": 6})
            lo, hi = f.conf_int().loc["trend"]
            rows.append({"place": name, "from": a, "to": b, "percent_per_year": 100 * np.expm1(f.params["trend"]),
                         "low": 100 * np.expm1(lo), "high": 100 * np.expm1(hi)})
    pd.DataFrame(rows).round(1).to_csv(RESULTS / "no2_trend.csv", index=False)
    by_year = pd.DataFrame({"Dhaka, Gazipur and Narayanganj": centre, "Chattogram": no2.Chattogram, "Bandarban (hill district)": no2.Bandarban})[:"2025"]
    by_year = by_year.groupby(by_year.index.year).mean()
    by_year.round(2).to_csv(RESULTS / "no2_by_year.csv", index_label="year")
    full = by_year.iloc[:, 0]
    # The NO2 method did not change between January 2022 and 26 November 2023 (version 2.5 only changed snow and ice pixels)
    same = {y: centre[f"{y}-01":f"{y}-10"].mean() for y in (2022, 2023)}
    return {"centre_2025_vs_2022": full[2025] / full[2022] - 1, "jan_to_oct_same_method_2023_vs_2022": same[2023] / same[2022] - 1,
            "november_2023_vs_2022": centre["2023-11-01"] / centre["2022-11-01"] - 1}


def exposure(t, d):
    """Exposure by poverty: districts in five groups with equal numbers of people, from fewest to most homes with a mud floor."""
    x = t.join(d[["urban", "solid_fuel", "mud_floor"]]).sort_values("mud_floor")
    middle = (x.population.cumsum() - x.population / 2) / x.population.sum()
    x["group"] = np.minimum((middle * 5).astype(int), 4) + 1
    cols = ["mud_floor", "urban", "solid_fuel", "pm25", "ground_estimate", "no2_2023_2026"]
    g = x.groupby("group")[cols + ["population"]].apply(lambda q: pd.Series({c: np.average(q[c], weights=q.population) for c in cols}
                                                                         | {"people_million": q.population.sum() / 1e6, "districts": len(q)}))
    g.round(1).to_csv(RESULTS / "exposure_by_group.csv")
    return {f"{a}_vs_{b}": spearmanr(x[a], x[b]).statistic for a in ("mud_floor", "solid_fuel") for b in ("pm25", "no2_2023_2026")}


if __name__ == "__main__":
    d = gpd.read_file(DATA / "districts.geojson").set_index("district")
    pm, no2 = load("pm25_district_month"), load("no2_district_month")
    p = pairs()
    summary = {"satellite_check": satellite_check(p)}
    p.round({"ground": 1, "satellite": 1, "gap": 1}).to_csv(RESULTS / "station_months.csv", index=False)
    model, ratio = correction(p)
    table, summary["districts"] = district_table(pm, load("pm25_district_month_by_area"), no2, d, model, ratio)
    summary["what_varies"] = what_varies(pm)
    summary["trend"] = trend(pm, d)
    summary["no2"] = no2_trend(no2)
    summary["exposure"] = exposure(table, d)
    text = json.dumps(summary, indent=1, default=float)
    (RESULTS / "summary.json").write_text(text)
    print(text)
