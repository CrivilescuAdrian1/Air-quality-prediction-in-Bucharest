"""
Grafice simple, pentru raport si prezentare.  Rulare: python grafice_raport.py

Ruleaza dupa: eda.py, models.py, experiments.py, experiment_ani.py
si predict.py 2026-01-15.  Salveaza in results/raport/.
"""
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from baselines import load_data

OUT = Path("results/raport")
WHO = 15  # pragul OMS pentru media unei zile, ug/m3
BLUE, GREY, DARK, RED = "#2a78d6", "#c3c2b7", "#55544f", "#c4452f"
ORANGE, GREEN = "#e39a3b", "#3a9a6a"
UNIT = "µg/m³"
MONTHS = ["ian", "feb", "mar", "apr", "mai", "iun", "iul", "aug", "sep", "oct", "nov", "dec"]
plt.rcParams.update({"font.size": 12, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titlesize": 14, "axes.titleweight": "bold",
                     "axes.titlelocation": "left", "legend.frameon": False})


def save(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / name, dpi=160)
    plt.close(fig)


def days_above(df):
    share = 100 * (df.pm2_5 > WHO).groupby(df.date.dt.month).mean()
    fig, ax = plt.subplots(figsize=(9, 4.5))
    bars = ax.bar(MONTHS, share, color=[BLUE if v >= 25 else GREY for v in share])
    ax.bar_label(bars, fmt="%.0f%%", padding=2)
    ax.set_title("Iarna, aerul depășește des pragul recomandat de OMS")
    ax.set_ylabel(f"zile peste {WHO} {UNIT} (%)")
    ax.set_ylim(0, 100)
    save(fig, "1_zile_peste_prag.png")


def monthly(df):
    table = df.groupby("month").pm2_5.mean()
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.plot(MONTHS, table, "o-", color=BLUE, lw=2.5, label="media lunară")
    ax.axhline(WHO, color=RED, ls="--", lw=1.5, label=f"prag OMS pentru o zi ({WHO} {UNIT})")
    ax.set_title("PM2.5 este mult mai mare iarna")
    ax.set_ylabel(f"PM2.5 ({UNIT})")
    ax.set_ylim(0, None)
    ax.legend()
    save(fig, "2_pe_luni.png")


def rain(df):
    table = pd.read_csv("results/efect_ploaie.csv")
    share = 100 * table.diferenta_ug_m3 / df.pm2_5.mean()
    fig, ax = plt.subplots(figsize=(9, 4.5))
    labels = ["ziua cu ploaie", "după 1 zi", "după 2 zile", "după 3 zile", "după 4 zile"]
    clear = table.interval_sus < 0  # intervalul nu include zero
    bars = ax.bar(labels, share, color=[BLUE if c else GREY for c in clear])
    ax.bar_label(bars, labels=[f"{v:.0f}%" if c else "fără efect clar"
                               for v, c in zip(share, clear)], padding=3)
    ax.axhline(0, color=DARK, lw=1)
    ax.set_ylim(min(share) - 8, 8)
    ax.set_title("După ploaie, aerul rămâne mai curat cam două zile")
    ax.set_ylabel("schimbare față de nivelul mediu (%)")
    save(fig, "3_efect_ploaie.png")


def errors():
    res = pd.read_csv("results/model_results.csv")
    wide = res.pivot(index="orizont", columns="metoda", values="MAE")
    fig, ax = plt.subplots(figsize=(9, 4.5))
    x = np.arange(len(wide))
    series = [("persistenta", "regulă: ca azi", GREY), ("media lunara", "regulă: media lunii", DARK),
              ("Ridge B", "Ridge", ORANGE), ("SVM B", "SVM", GREEN),
              ("Random Forest B", "Random Forest", BLUE)]
    for i, (column, label, color) in enumerate(series):
        bars = ax.bar(x + (i - 2) * 0.17, wide[column], 0.17, label=label, color=color)
        if column in ("Ridge B", "SVM B", "Random Forest B"):
            ax.bar_label(bars, fmt="%.1f", padding=2, fontsize=9)
    ax.set_xticks(x, ["1 zi", "2 zile", "3 zile", "4 zile"])
    ax.set_title("De la 2 zile în sus, Random Forest greșește cel mai puțin")
    ax.set_ylabel(f"eroare medie ({UNIT}), mai mic = mai bine")
    ax.set_ylim(0, 8)
    ax.legend(ncols=3, fontsize=10)
    save(fig, "4_eroare.png")


def forecast(df, day="2026-01-15", station="RO0229A"):
    day = pd.Timestamp(day)
    table = pd.read_csv(f"results/prognoza_{day.date()}.csv", parse_dates=["zi"])
    table = table[table.statie == station].sort_values("zi")
    past = df[(df.station == station) & (df.date <= day) & (df.date > day - pd.Timedelta(days=10))]
    today = past.pm2_5.iloc[-1]
    dates = [day, *table.zi]
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.plot(past.date, past.pm2_5, "o-", color=DARK, label="măsurat până în ziua prognozei")
    ax.plot(dates, [today, *table.real], "o--", color=GREY, label="ce s-a întâmplat apoi")
    ax.plot(dates, [today, *table.prognoza], "o-", color=BLUE, lw=2.5, label="prognoza")
    ax.axhline(WHO, color=RED, ls=":", lw=1.5, label="prag OMS")
    ax.axvline(day, color=GREY, lw=1)
    ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%d.%m"))
    ax.set_title("Exemplu: prognoză făcută pe 15 ianuarie 2026")
    ax.set_ylabel(f"PM2.5 ({UNIT})")
    ax.set_ylim(0, None)
    ax.legend(fontsize=10)
    save(fig, "5_prognoza.png")


def attempts():
    table = pd.read_csv("results/experimente.csv")
    names = {"PM2.5 din ultimele 3 zile": "PM2.5 din ultimele 3 zile",
             "directia vantului": "direcția vântului", "aer blocat": "aer stagnant",
             "NO2 de azi": "NO2 (legat de trafic)"}
    rows = [(names[step], float(re.search(r"\(([+-][\d.]+)%\)", text).group(1)))
            for step, text in zip(table.pas, table.decizie) if step in names]
    years = pd.read_csv("results/experiment_ani.csv")
    for start, gain in zip(years.antrenare_din, years["castig_validare_%"]):
        if not str(start).startswith("2024"):
            rows.append((f"antrenare din {str(start)[:4]}", gain))
    labels, gains = zip(*rows)
    fig, ax = plt.subplots(figsize=(9, 4.5))
    bars = ax.barh(labels, gains, color=[BLUE if g >= 0.5 else GREY for g in gains])
    ax.bar_label(bars, fmt="%+.1f%%", padding=3)
    ax.axvline(0, color=DARK, lw=1)
    ax.invert_yaxis()
    ax.set_xlim(min(gains) - 2, max(gains) + 2)
    ax.set_title("Ce am încercat: doar istoricul PM2.5 a ajutat")
    ax.set_xlabel("schimbarea erorii de validare (dreapta = mai bine)")
    save(fig, "6_incercari.png")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    df = load_data()
    full = pd.read_csv("data/air_quality_daily.csv", parse_dates=["date"])
    days_above(full)
    monthly(full)
    rain(full)
    errors()
    forecast(df)
    attempts()
    print(f"Zile peste pragul OMS ({WHO}): {100 * (full.pm2_5 > WHO).mean():.0f}%")
    print(f"Grafice salvate in {OUT}")


if __name__ == "__main__":
    main()
