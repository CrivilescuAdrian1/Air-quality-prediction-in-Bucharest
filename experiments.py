"""
Adaugam factori pe rand si pastram un factor doar daca ajuta la VALIDARE.
Rulare: python experiments.py   (dupa collect_data.py)

Regula: eroarea MAE de validare, mediata pe cele 4 orizonturi, scade cu cel putin 0.5%
fata de setul pastrat pana atunci. Eroarea de test e doar raportata.
Toate variantele sunt comparate pe aceleasi randuri. Modelul: Random Forest.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error

from baselines import HORIZONS, split
from models import MODELS, make_features, tune

MIN_GAIN = 0.005
MIN_NO2_COVERAGE = 0.75

STEPS = {
    "PM2.5 din ultimele 3 zile": ["pm2_5_lag1", "pm2_5_lag2", "pm2_5_lag3"],
    "directia vantului": ["wind_u", "wind_v"],
    "aer blocat": ["wind_mean_3d", "temp_mean_3d", "calm_hours", "temp_range"],
    "NO2 de azi": ["no2"],
}


def evaluate(df, extra):
    _, build, grid = MODELS["Random Forest"]
    cv, test_mae = [], []
    for h in HORIZONS:
        train, test = split(df, h)

        def features(part):
            X = make_features(part, h, with_pm=True, linear=False, lags=False)
            return pd.concat([X, part[extra]], axis=1)

        y = f"pm2_5_next{h}"
        error, params = tune(build, grid, features(train), train[y], train.date, h)
        model = build(**params).fit(features(train), train[y])
        cv.append(error)
        test_mae.append(mean_absolute_error(test[y], model.predict(features(test))))
    return np.array(cv), np.array(test_mae)


def main():
    df = pd.read_csv("data/air_quality_daily.csv", parse_dates=["date"])
    steps = dict(STEPS)
    coverage = df.groupby("station").no2.apply(lambda s: s.notna().mean())
    print("Acoperire NO2 pe statie:", coverage.round(2).to_dict())
    if coverage.min() < MIN_NO2_COVERAGE:
        print("Prea putine date de NO2, pasul este sarit.")
        del steps["NO2 de azi"]

    columns = [c for cols in steps.values() for c in cols]
    common = df.dropna(subset=columns).reset_index(drop=True)
    print(f"Randuri comune pentru comparatie: {len(common)} din {len(df)}\n")

    kept, rows = [], []
    best_cv, test_mae = evaluate(common, kept)

    def record(name, cv, test, decision):
        row = {"pas": name, "decizie": decision}
        row.update({f"CV_{h}z": v for h, v in zip(HORIZONS, cv)})
        row.update({f"test_{h}z": v for h, v in zip(HORIZONS, test)})
        rows.append(row)
        print(f"{name:28s} CV {np.round(cv, 3)} medie {cv.mean():.3f} | "
              f"test {np.round(test, 3)} -> {decision}")

    record("punct de plecare", best_cv, test_mae, "-")
    for name, cols in steps.items():
        cv, test = evaluate(common, kept + cols)
        gain = 1 - cv.mean() / best_cv.mean()
        keep = gain >= MIN_GAIN
        record(name, cv, test, f"{'PASTRAT' if keep else 'respins'} ({100 * gain:+.1f}%)")
        if keep:
            kept, best_cv = kept + cols, cv

    Path("results").mkdir(exist_ok=True)
    pd.DataFrame(rows).round(3).to_csv("results/experimente.csv", index=False)
    print("\nColoane pastrate:", kept)


if __name__ == "__main__":
    main()
