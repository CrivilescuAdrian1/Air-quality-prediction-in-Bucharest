"""
Impartire cronologica si baseline-uri.  Rulare: python baselines.py
Orice model trebuie sa fie mai bun decat aceste doua reguli simple.
"""
from pathlib import Path

import pandas as pd
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error

TEST_START = pd.Timestamp("2025-11-23")  # ultimele 12 luni sunt test
HORIZONS = [1, 2, 3, 4]


LAG_COLUMNS = ["pm2_5_lag1", "pm2_5_lag2", "pm2_5_lag3"]


def load_data():
    """Aceleasi randuri pentru toate metodele: doar cele cu istoric complet de 3 zile."""
    df = pd.read_csv("data/air_quality_daily.csv", parse_dates=["date"])
    return df.dropna(subset=LAG_COLUMNS).reset_index(drop=True)


def split(df, h):
    """Train: randurile a caror tinta (t+h) cade inainte de test."""
    train = df[df.date + pd.Timedelta(days=h) < TEST_START]
    test = df[df.date >= TEST_START]
    return train, test


def climatology(train, test, h):
    """Media din train pentru luna zilei prezise, pe statie."""
    target_month = (train.date + pd.Timedelta(days=h)).dt.month
    by_station = train.groupby(["station", target_month])[f"pm2_5_next{h}"].mean()
    by_month = train.groupby(target_month)[f"pm2_5_next{h}"].mean()  # rezerva
    month = (test.date + pd.Timedelta(days=h)).dt.month
    pred = by_station.reindex(pd.MultiIndex.from_arrays([test.station, month])).to_numpy()
    return pd.Series(pred, index=test.index).fillna(month.map(by_month))


def scores(y, pred):
    return {"MAE": mean_absolute_error(y, pred),
            "RMSE": root_mean_squared_error(y, pred),
            "R2": r2_score(y, pred)}


def main():
    df = load_data()
    rows = []
    for h in HORIZONS:
        train, test = split(df, h)
        y = test[f"pm2_5_next{h}"]
        for name, pred in [("persistenta", test.pm2_5),
                           ("media lunara", climatology(train, test, h))]:
            rows.append({"orizont": h, "metoda": name, **scores(y, pred)})
    res = pd.DataFrame(rows).round(3)
    Path("results").mkdir(exist_ok=True)
    res.to_csv("results/baselines.csv", index=False)
    train, test = split(df, 1)
    print(f"Train: {train.date.min().date()} -> {train.date.max().date()} ({len(train)} randuri)")
    print(f"Test : {test.date.min().date()} -> {test.date.max().date()} ({len(test)} randuri)\n")
    print(res.to_string(index=False))


if __name__ == "__main__":
    main()
