"""
Prognoza PM2.5 pentru urmatoarele 4 zile, pornind de la o zi aleasa.

    python predict.py              (ultima zi din date)
    python predict.py 2026-01-15   (o zi aleasa din perioada de test)

Modelul (Random Forest B) invata doar din datele de dinainte de test, deci zilele
prezise nu i-au fost aratate la antrenare.
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from baselines import HORIZONS, TEST_START, climatology, load_data, split
from models import MODELS, make_features, tune


def forecast(df, day):
    """Pentru fiecare statie si orizont: prognoza, valoarea reala si baseline."""
    today = df[df.date == day]
    _, build, grid = MODELS["Random Forest"]
    rows = []
    for h in HORIZONS:
        train, _ = split(df, h)
        y = train[f"pm2_5_next{h}"]
        X = make_features(train, h, with_pm=True, linear=False)
        _, params = tune(build, grid, X, y, train.date, h)
        model = build(**params).fit(X, y)
        predicted = model.predict(make_features(today, h, with_pm=True, linear=False))
        monthly = climatology(train, today, h)
        for station, now, pred, real, mean in zip(
                today.station, today.pm2_5, predicted, today[f"pm2_5_next{h}"], monthly):
            rows.append({"statie": station, "zi": (day + pd.Timedelta(days=h)).date(),
                         "zile_inainte": h, "prognoza": pred, "real": real,
                         "eroare": pred - real, "media_lunii": mean, "azi": now})
    return pd.DataFrame(rows).sort_values(["statie", "zile_inainte"]).round(1)


def plot(df, table, day, path):
    stations = table.statie.unique()
    fig, axes = plt.subplots(len(stations), 1, figsize=(8, 3.5 * len(stations)),
                             squeeze=False, sharex=True)
    for ax, station in zip(axes[:, 0], stations):
        past = df[(df.station == station) & (df.date <= day)
                  & (df.date > day - pd.Timedelta(days=10))]
        t = table[table.statie == station]
        dates = [day] + list(pd.to_datetime(t.zi))
        ax.plot(past.date, past.pm2_5, "o-", color="black", label="masurat pana azi")
        ax.plot(dates, [t.azi.iloc[0], *t.real], "o--", color="gray", label="ce a fost")
        ax.plot(dates, [t.azi.iloc[0], *t.prognoza], "o-", color="tab:red", label="prognoza")
        ax.axvline(day, color="gray", lw=1)
        ax.set(title=f"Statia {station}", ylabel="PM2.5 (ug/m3)")
        ax.legend()
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main():
    df = load_data()
    day = pd.Timestamp(sys.argv[1]) if len(sys.argv) > 1 else df.date.max()
    if day < TEST_START or not (df.date == day).any():
        sys.exit(f"Alege o zi cu date intre {TEST_START.date()} si {df.date.max().date()}.")

    table = forecast(df, day)
    out = Path("results")
    out.mkdir(exist_ok=True)
    name = f"prognoza_{day.date()}"
    table.to_csv(out / f"{name}.csv", index=False)
    plot(df, table, day, out / f"{name}.png")

    print(f"Prognoza facuta cu datele din {day.date()}\n")
    for station, t in table.groupby("statie"):
        print(f"Statia {station} (PM2.5 in ziua aleasa: {t.azi.iloc[0]} ug/m3)")
        print(t.drop(columns=["statie", "azi"]).to_string(index=False), "\n")
    print(f"Grafic: {out / (name + '.png')}")


if __name__ == "__main__":
    main()
