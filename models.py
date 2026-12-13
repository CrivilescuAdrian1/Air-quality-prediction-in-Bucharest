"""
Ridge, SVM (regresie, SVR) si Random Forest pentru PM2.5 peste 1-4 zile.  Rulare: python models.py

Seturi de features:
  A = vremea din ziua t + calendarul zilei prezise (t+h) + statia
  B = A + PM2.5 din ziua t si din ultimele 3 zile
Hiperparametrii se aleg doar pe train, cu validare walk-forward.
Testul (ultimele 12 luni) nu se foloseste la alegeri, doar la evaluare.
"""
from itertools import product
from pathlib import Path

import holidays
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

from baselines import HORIZONS, LAG_COLUMNS, climatology, load_data, scores, split

SEED = 42
OUT = Path("results")
WEATHER = ["temperature_mean", "humidity_mean", "pressure_mean", "wind_mean",
           "precip_sum", "precip_3d"]


def make_features(df, h, with_pm, linear, lags=True):
    """Construieste tabelul de intrare pentru orizontul h.

    linear=True: codificarea folosita de Ridge si SVM (ambele cu variabile scalate).
    """
    target = df.date + pd.Timedelta(days=h)  # calendarul se stie dinainte
    ro = holidays.Romania(years=sorted(target.dt.year.unique()))
    X = df[WEATHER].copy()
    X["is_holiday"] = target.dt.date.map(lambda d: d in ro).astype(int)
    X["is_weekend"] = (target.dt.day_of_week >= 5).astype(int)
    X["is_heating_season"] = target.dt.month.isin([10, 11, 12, 1, 2, 3]).astype(int)
    X["station_RO0229A"] = (df.station == "RO0229A").astype(int)
    if linear:
        # luna si ziua sunt ciclice (decembrie e langa ianuarie); ploaia e asimetrica
        for name, value, period in [("month", target.dt.month, 12),
                                    ("weekday", target.dt.day_of_week, 7)]:
            X[f"{name}_sin"] = np.sin(2 * np.pi * value / period)
            X[f"{name}_cos"] = np.cos(2 * np.pi * value / period)
        X[["precip_sum", "precip_3d"]] = np.log1p(X[["precip_sum", "precip_3d"]])
    else:
        X["month"] = target.dt.month
        X["day_of_week"] = target.dt.day_of_week
    if with_pm:
        X["pm2_5_azi"] = df.pm2_5
        if lags:  # pastrate de experiments.py
            X[LAG_COLUMNS] = df[LAG_COLUMNS]
    return X


MODELS = {
    "Ridge": (True,
              lambda **p: make_pipeline(StandardScaler(), Ridge(**p)),
              {"alpha": [0.1, 1, 10, 100]}),
    "SVM": (True,
            lambda **p: make_pipeline(StandardScaler(), SVR(kernel="rbf", **p)),
            {"C": [1, 3, 10, 30], "gamma": [0.01, 0.03, 0.1], "epsilon": [0.5, 1]}),
    "Random Forest": (False,
                      lambda **p: RandomForestRegressor(n_estimators=300, n_jobs=-1,
                                                        random_state=SEED, **p),
                      {"min_samples_leaf": [3, 10, 25], "max_features": [0.4, 0.8]}),
}


def walk_forward(dates, h, n_folds=4, block=90):
    """Antrenezi pe trecut, validezi pe urmatoarele 90 de zile, cu pauza de h zile."""
    last = dates.max()
    for k in range(n_folds, 0, -1):
        start = last - pd.Timedelta(days=k * block - 1)
        end = start + pd.Timedelta(days=block)
        yield ((dates + pd.Timedelta(days=h) < start).to_numpy(),
               ((dates >= start) & (dates < end)).to_numpy())


def tune(build, grid, X, y, dates, h):
    best = None
    for values in product(*grid.values()):
        params = dict(zip(grid, values))
        errors = [mean_absolute_error(y[va], build(**params).fit(X[tr], y[tr]).predict(X[va]))
                  for tr, va in walk_forward(dates, h)]
        if best is None or np.mean(errors) < best[0]:
            best = (np.mean(errors), params)
    return best


def main():
    OUT.mkdir(exist_ok=True)
    df = load_data()
    rows, importances = [], []
    for h in HORIZONS:
        train, test = split(df, h)
        y_train, y_test = train[f"pm2_5_next{h}"], test[f"pm2_5_next{h}"]
        base = {"persistenta": test.pm2_5, "media lunara": climatology(train, test, h)}
        best_base = min(mean_absolute_error(y_test, p) for p in base.values())
        predictions = dict(base)
        for (name, (linear, build, grid)), (set_name, with_pm) in product(
                MODELS.items(), [("A", False), ("B", True)]):
            X_train = make_features(train, h, with_pm, linear)
            X_test = make_features(test, h, with_pm, linear)
            cv_mae, params = tune(build, grid, X_train, y_train, train.date, h)
            model = build(**params).fit(X_train, y_train)
            label = f"{name} {set_name}"
            predictions[label] = model.predict(X_test)
            print(f"h={h} {label}: CV MAE={cv_mae:.2f} {params}")
            if name == "Random Forest" and with_pm:
                imp = permutation_importance(model, X_test, y_test, n_repeats=20,
                                             scoring="neg_mean_absolute_error",
                                             random_state=SEED)
                importances.append(pd.Series(imp.importances_mean, index=X_test.columns,
                                             name=f"{h} zile"))
        for label, pred in predictions.items():
            pred = pd.Series(np.asarray(pred), index=test.index)
            row = {"orizont": h, "metoda": label, **scores(y_test, pred)}
            row["castig_%"] = 100 * (1 - row["MAE"] / best_base)
            for station, idx in test.groupby("station").groups.items():
                row[f"MAE_{station}"] = mean_absolute_error(y_test[idx], pred[idx])
            rows.append(row)

    res = pd.DataFrame(rows).round(2)
    res.to_csv(OUT / "model_results.csv", index=False)
    print("\n", res.to_string(index=False))

    fig, ax = plt.subplots(figsize=(8, 4.5))
    res.pivot(index="orizont", columns="metoda", values="MAE").plot(ax=ax, marker="o")
    ax.set(title="Eroarea pe orizont (test)", xlabel="zile inainte", ylabel="MAE (ug/m3)",
           xticks=HORIZONS)
    fig.tight_layout()
    fig.savefig(OUT / "mae_pe_orizont.png", dpi=130)
    plt.close(fig)

    imp = pd.concat(importances, axis=1).round(3)
    imp.to_csv(OUT / "importanta_features.csv")
    print("\nIMPORTANTA (cat creste MAE daca amesteci coloana), Random Forest B\n",
          imp.sort_values("1 zile", ascending=False).to_string())
    fig, ax = plt.subplots(figsize=(9, 6))
    imp.sort_values("1 zile").plot(kind="barh", ax=ax)
    ax.set(title="Importanta features pe orizont", xlabel="crestere MAE (ug/m3)")
    fig.tight_layout()
    fig.savefig(OUT / "importanta_features.png", dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    main()
