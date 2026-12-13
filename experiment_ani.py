"""Ajuta mai multi ani la antrenare?  Rulare: python experiment_ani.py

Testul ramane acelasi (ultimele 12 luni). Se schimba doar de cand incepe antrenarea.
Ferestrele de validare sunt aceleasi pentru toate variantele, deci sunt comparabile.
Regula (ca in experiments.py): se trece la mai multi ani doar daca MAE de validare,
mediata pe cele 4 orizonturi, scade cu cel putin 0.5% fata de varianta actuala.
Nu modifica data/air_quality_daily.csv.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error

import collect_data as cd
from baselines import HORIZONS, LAG_COLUMNS, climatology, split
from models import MODELS, make_features, tune

MIN_GAIN = 0.005
CURRENT = "2024-01-01"
VARIANTS = [CURRENT, "2023-01-01", "2022-01-01"]
PATH = Path("data/air_quality_2022.csv")


def build_data():
    cd.START = pd.Timestamp("2022-01-01")  # doar pentru acest test
    cd.download("PM2.5")
    measurements = cd.load_measurements("PM2.5")
    frames = []
    for station, (lat, lon) in cd.STATIONS.items():
        hourly = cd.hourly_to_daily(measurements, station)
        days = pd.date_range(cd.START, cd.END, freq="D")
        pm = pd.DataFrame({"pm2_5": hourly.reindex(days)}, index=days)
        frames.append(cd.build_station(pm, cd.daily_weather(lat, lon), station))
    df = cd.add_calendar(pd.concat(frames, ignore_index=True))
    needed = (["pm2_5", "temperature_mean", "humidity_mean", "pressure_mean",
               "wind_mean", "precip_sum", "precip_3d"] + LAG_COLUMNS
              + [f"pm2_5_next{h}" for h in HORIZONS])
    df = df.dropna(subset=needed).reset_index(drop=True)
    PATH.parent.mkdir(exist_ok=True)
    df.to_csv(PATH, index=False)
    return df


def check_stations(df):
    """Se comporta statiile la fel in anii vechi ca in cei noi?"""
    wide = df.pivot(index="date", columns="station", values="pm2_5")
    year = wide.index.year
    print("\nMedia PM2.5 pe an si statie:")
    print(wide.groupby(year).mean().round(1).to_string())
    both = wide.dropna()
    print("\nZile comune: corelatie si raport intre statii (RO0229A / RO0065A):")
    for y, g in both.groupby(both.index.year):
        print(f"  {y}: {len(g)} zile, corelatie {g.RO0229A.corr(g.RO0065A):.2f}, "
              f"raport {g.RO0229A.mean() / g.RO0065A.mean():.2f}")


def evaluate(df):
    _, build, grid = MODELS["Random Forest"]
    cv, test_mae, monthly = [], [], []
    for h in HORIZONS:
        train, test = split(df, h)
        y = f"pm2_5_next{h}"
        X = make_features(train, h, with_pm=True, linear=False)
        error, params = tune(build, grid, X, train[y], train.date, h)
        model = build(**params).fit(X, train[y])
        pred = model.predict(make_features(test, h, with_pm=True, linear=False))
        cv.append(error)
        test_mae.append(mean_absolute_error(test[y], pred))
        monthly.append(mean_absolute_error(test[y], climatology(train, test, h)))
    return np.array(cv), np.array(test_mae), np.array(monthly), len(split(df, 1)[0])


def main():
    df = build_data()
    check_stations(df)
    print("\nRandom Forest B, acelasi test pentru toate variantele:")
    rows, current = [], None
    for start in VARIANTS:
        cv, test, monthly, n = evaluate(df[df.date >= start].reset_index(drop=True))
        current = cv.mean() if current is None else current
        gain = 100 * (1 - cv.mean() / current)
        print(f"\nantrenare din {start[:4]} ({n} randuri)")
        print(f"  validare      {np.round(cv, 3)}  medie {cv.mean():.3f}  ({gain:+.1f}%)")
        print(f"  test          {np.round(test, 3)}")
        print(f"  media lunara  {np.round(monthly, 3)}  (baseline, pe test)")
        row = {"antrenare_din": start, "randuri_train": n, "castig_validare_%": gain}
        for h, a, b in zip(HORIZONS, cv, test):
            row.update({f"CV_{h}z": a, f"test_{h}z": b})
        rows.append(row)

    res = pd.DataFrame(rows).round(3)
    Path("results").mkdir(exist_ok=True)
    res.to_csv("results/experiment_ani.csv", index=False)
    best = res.loc[res["castig_validare_%"].idxmax()]
    if best["castig_validare_%"] >= 100 * MIN_GAIN:
        print(f"\nDECIZIE: antrenare din {best.antrenare_din[:4]}")
    else:
        print("\nDECIZIE: ramanem cu datele din 2024")


if __name__ == "__main__":
    main()
