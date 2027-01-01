"""Dhaka PM2.5 one, three and seven days ahead. Every month from 2019, learn from all days before it and forecast that month."""
import json
import os
from concurrent.futures import ProcessPoolExecutor

os.environ["OMP_NUM_THREADS"] = os.environ["OPENBLAS_NUM_THREADS"] = "1"      # one core per process

import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.ensemble import RandomForestRegressor

from analysis import load
from config import RESULTS

FIRST, VERY_UNHEALTHY = "2019-01-01", 125.5       # US EPA daily PM2.5 level
HORIZONS = (1, 3, 7)
MODELS = ["Same as today", "Usual for the date", "Regression", "Regression with today's weather", "Random forest", "If the weather were known"]


def season_terms(index, k=3):
    w = 2 * np.pi * np.asarray(index.day_of_year) / 365.25
    return pd.DataFrame({f"{f.__name__}{i}": f(i * w) for i in range(1, k + 1) for f in (np.sin, np.cos)}, index=index)


def ols(X, y, new):
    return sm.OLS(y, sm.add_constant(X)).fit().predict(sm.add_constant(new, has_constant="add"))


def one_horizon(h, day, weather=None, first=FIRST, min_train=365):
    y = np.log(day.clip(lower=1))
    S = sm.add_constant(season_terms(y.index))
    out = []
    for start in pd.date_range(first, y.last_valid_index(), freq="MS"):
        month = y[start:start + pd.offsets.MonthEnd()].index
        cut = start - pd.Timedelta(days=1)              # last day known when the month begins
        old = y[:cut].dropna()
        if len(old) < min_train or y[month].notna().sum() == 0:
            continue
        normal = pd.Series(sm.OLS(old, S.loc[old.index]).fit().predict(S), y.index)
        a = y - normal
        F = pd.DataFrame({"today": a.shift(h), "yesterday": a.shift(h + 1), "week": a.shift(h).rolling(7, min_periods=5).mean()})
        base = F.notna().all(axis=1) & y.notna()
        if weather is not None:
            W = weather.reindex(y.index)
            Wa = W - pd.DataFrame({c: sm.OLS(W[c][:cut].dropna(), S.loc[W[c][:cut].dropna().index]).fit().predict(S) for c in W})
            now, then = Wa.shift(h).add_suffix("_now"), Wa.add_suffix("_then")
            base &= now.notna().all(axis=1) & then.notna().all(axis=1)
        train = base & (y.index <= cut)
        test = base & y.index.isin(month)
        if test.sum() == 0 or train.sum() < min_train // 2:
            continue
        p = pd.DataFrame({"Same as today": y.shift(h)[test], "Usual for the date": normal[test],
                          "Regression": normal[test] + ols(F[train], a[train], F[test])})
        if weather is not None:
            p["Regression with today's weather"] = normal[test] + ols(F[train].join(now), a[train], F[test].join(now))
            p["If the weather were known"] = normal[test] + ols(F[train].join(now).join(then), a[train], F[test].join(now).join(then))
            G = F.join(now).join(season_terms(y.index, 1))
            rf = RandomForestRegressor(150, min_samples_leaf=10, random_state=1, n_jobs=1).fit(G[train], a[train])
            p["Random forest"] = normal[test] + rf.predict(G[test])
        out.append(np.exp(p).assign(actual=np.exp(y[test]), month=start))
    return pd.concat(out)


def score(p, h):
    rng, rows = np.random.default_rng(1), []
    months = [g for _, g in p.groupby("month")]
    for m in [c for c in MODELS if c in p]:
        gain = [((g["Same as today"] - g.actual).abs() - (g[m] - g.actual).abs()).to_numpy() for g in months]
        boot = [np.concatenate([gain[i] for i in rng.integers(0, len(gain), len(gain))]).mean() for _ in range(2000)]
        bad, said = p.actual >= VERY_UNHEALTHY, p[m] >= VERY_UNHEALTHY
        rows.append({"days_ahead": h, "model": m, "test_days": len(p), "test_months": len(months), "mean_abs_error": (p[m] - p.actual).abs().mean(),
                     "gain_over_same_as_today": np.concatenate(gain).mean(), "low": np.percentile(boot, 2.5), "high": np.percentile(boot, 97.5),
                     "months_better": np.mean([g.mean() > 0 for g in gain]), "bad_days": int(bad.sum()),
                     "bad_days_caught": (bad & said).sum() / bad.sum(), "false_alarms": (said & ~bad).sum() / max(said.sum(), 1)})
    return rows


def ranges(p, h, model="Regression with today's weather", level=0.9, window=365):
    """Conformal ranges: how wrong the model was over the last year of forecasts sets the width for the next day."""
    miss = (np.log(p.actual) - np.log(p[model])).abs()
    width = pd.Series(np.nan, p.index)
    for t in p.index:
        past = miss[(miss.index > t - pd.Timedelta(days=window)) & (miss.index <= t - pd.Timedelta(days=h))]
        if len(past) >= 100:
            width[t] = np.quantile(past, min(1, np.ceil((len(past) + 1) * level) / len(past)))
    q = p.assign(forecast=p[model], low=p[model] * np.exp(-width), high=p[model] * np.exp(width)).dropna(subset=["low"])
    q["inside"] = (q.actual >= q.low) & (q.actual <= q.high)
    return q


def job(h):
    d = load("dhaka_monitor_daily").pm25
    return h, one_horizon(h, d, load("dhaka_weather_daily"))


def other_station(code):
    d = load("stations_daily")[code].asfreq("D")
    rows = []
    for h in HORIZONS:
        try:
            p = one_horizon(h, d, first="2023-01-01")
        except ValueError:
            continue
        e = p[["Same as today", "Usual for the date", "Regression"]].sub(p.actual, axis=0).abs().mean()
        rows.append({"station": code, "days_ahead": h, "test_days": len(p), **e.round(1)})
    return rows


if __name__ == "__main__":
    with ProcessPoolExecutor(4) as pool:
        done = dict(pool.map(job, HORIZONS))
        codes = [c for c in load("stations_daily") if load("stations_daily")[c]["2023":].count() > 300]
        others = pd.DataFrame(sum(pool.map(other_station, codes), []))
    pd.DataFrame(sum((score(p, h) for h, p in done.items()), [])).round(3).to_csv(RESULTS / "forecasts.csv", index=False)
    cover = []
    for h, p in done.items():
        q = ranges(p, h)
        season = np.select([q.index.month.isin([12, 1, 2]), q.index.month.isin([6, 7, 8, 9])], ["Dec to Feb", "Jun to Sep"], "Other months")
        for name, g in [("All days", q)] + list(q.groupby(season)):
            cover.append({"days_ahead": h, "season": name, "days": len(g), "inside_range": g.inside.mean(), "median_width": (g.high - g.low).median()})
        if h == 1:
            q[["actual", "forecast", "low", "high"]].round(1).to_csv(RESULTS / "forecast_one_day.csv", index_label="day")
    pd.DataFrame(cover).round(3).to_csv(RESULTS / "forecast_ranges.csv", index=False)
    others.to_csv(RESULTS / "forecast_other_stations.csv", index=False)
    d = load("dhaka_monitor_daily").pm25.dropna()
    print(json.dumps({"very_unhealthy_dec_feb": float((d[d.index.month.isin([12, 1, 2])] >= VERY_UNHEALTHY).mean())}))
