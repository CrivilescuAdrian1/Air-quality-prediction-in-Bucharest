"""
EDA pe datele zilnice de PM2.5.  Rulare: python eda.py
Rezultate (grafice si tabele) in folderul results/.
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

OUT = Path("results")
RAIN_MM = 1.0  # zi ploioasa = cel putin 1 mm de precipitatii
FEATURES = ["temperature_mean", "humidity_mean", "pressure_mean", "wind_mean",
            "precip_sum", "precip_3d", "is_weekend", "is_holiday", "is_heating_season"]


def save(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / name, dpi=130)
    plt.close(fig)


def daily_series(df):
    """
    PM2.5 pe zi si statie, refacut din toate coloanele (azi, urmatoarele 4 zile,
    ultimele 3 zile). Prinde si zile care nu au rand propriu in dataset.
    """
    offsets = {"pm2_5": 0, **{f"pm2_5_next{h}": h for h in range(1, 5)},
               **{f"pm2_5_lag{k}": -k for k in range(1, 4)}}
    parts = [pd.DataFrame({"station": df.station, "date": df.date + pd.Timedelta(days=h),
                           "pm2_5": df[column]}) for column, h in offsets.items()]
    return pd.concat(parts).dropna().drop_duplicates(["station", "date"])


def who_statistics(df):
    """
    Recomandarile OMS 2021 pentru PM2.5: media anuala cel mult 5 ug/m3, iar pentru
    mediile zilnice 15 ug/m3 ca percentila 99 (cam 3-4 depasiri pe an).
    """
    days = daily_series(df)
    groups = days.groupby(["station", days.date.dt.year.rename("an")]).pm2_5
    table = pd.DataFrame({
        "zile": groups.size(),
        "media": groups.mean(),
        "percentila_99": groups.quantile(0.99),
        "zile_peste_15_%": groups.apply(lambda v: 100 * (v > 15).mean()),
    }).round(1)
    table.to_csv(OUT / "oms_pe_an.csv")
    print("\nRECOMANDARI OMS, pe statie si an\n", table.to_string())


def seasonality(df):
    table = df.pivot_table(index="month", columns="station", values="pm2_5")
    fig, ax = plt.subplots(figsize=(8, 4.5))
    table.plot(ax=ax, marker="o")
    ax.set(title="PM2.5 mediu pe luna", xlabel="luna", ylabel="ug/m3")
    save(fig, "eda_luni.png")
    table.round(1).to_csv(OUT / "pm25_pe_luna.csv")


def distribution(df):
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.hist(df.pm2_5, bins=50)
    ax.set(title="Distributia PM2.5 zilnic", xlabel="ug/m3", ylabel="statie-zile")
    save(fig, "eda_distributie.png")


def correlations(df):
    table = pd.DataFrame({
        "azi": df[FEATURES].corrwith(df.pm2_5),
        "peste_1_zi": df[FEATURES].corrwith(df.pm2_5_next1),
        "peste_4_zile": df[FEATURES].corrwith(df.pm2_5_next4),
    }).round(3)
    table.to_csv(OUT / "corelatii.csv")
    fig, ax = plt.subplots(figsize=(8, 5))
    table.plot(kind="barh", ax=ax)
    ax.set(title="Corelatia conditiilor de azi cu PM2.5", xlabel="corelatie")
    save(fig, "eda_corelatii.png")
    print("\nCORELATII\n", table.to_string())


def autocorrelation(df):
    """Cat seamana PM2.5 de azi cu cel de peste k zile."""
    result = {}
    for station, g in df.groupby("station"):
        s = g.set_index("date").pm2_5.asfreq("D")  # pastreaza zilele lipsa
        result[station] = [s.autocorr(k) for k in range(1, 8)]
    table = pd.DataFrame(result, index=pd.Index(range(1, 8), name="zile"))
    fig, ax = plt.subplots(figsize=(8, 4.5))
    table.plot(ax=ax, marker="o")
    ax.set(title="Autocorelatia PM2.5", xlabel="distanta in zile", ylabel="corelatie")
    save(fig, "eda_autocorelatie.png")
    print("\nAUTOCORELATIE\n", table.round(2).to_string())


def effect(df, event, reference, n_boot=2000, seed=42):
    """
    PM2.5 la 0-4 zile dupa o zi cu "eveniment", fata de o zi de referinta.
    Comparam ABATERILE fata de media lunii (aceeasi statie, acelasi an), ca sa nu
    amestecam efectul cu sezonul.
    Intervalul de 95% vine din reesantionare pe saptamani (zilele vecine seamana).
    """
    month_mean = df.groupby(["station", df.date.dt.to_period("M")]).pm2_5.mean()
    rows = []
    for h in range(5):
        value = df.pm2_5 if h == 0 else df[f"pm2_5_next{h}"]
        target_month = (df.date + pd.Timedelta(days=h)).dt.to_period("M")
        keys = pd.MultiIndex.from_arrays([df.station, target_month])
        anomaly = value.to_numpy() - month_mean.reindex(keys).to_numpy()
        d = pd.DataFrame({"a": anomaly, "event": event,
                          "week": df.date.dt.to_period("W")})[event | reference].dropna()
        # suma si numarul pe saptamana, separat pentru eveniment / referinta
        g = d.groupby(["week", "event"]).a.agg(["sum", "count"]).unstack(fill_value=0)
        s_ref, s_ev = g[("sum", False)].to_numpy(), g[("sum", True)].to_numpy()
        n_ref, n_ev = g[("count", False)].to_numpy(), g[("count", True)].to_numpy()
        diff = s_ev.sum() / n_ev.sum() - s_ref.sum() / n_ref.sum()
        idx = np.random.default_rng(seed).integers(0, len(g), (n_boot, len(g)))
        boot = (s_ev[idx].sum(1) / n_ev[idx].sum(1)
                - s_ref[idx].sum(1) / n_ref[idx].sum(1))
        low, high = np.nanpercentile(boot, [2.5, 97.5])
        rows.append({"zile_dupa": h, "diferenta_ug_m3": diff,
                     "interval_jos": low, "interval_sus": high})
    return pd.DataFrame(rows).round(2)


def error_bars(ax, table, shift=0.0, label=None):
    ax.errorbar(table.zile_dupa + shift, table.diferenta_ug_m3,
                yerr=[table.diferenta_ug_m3 - table.interval_jos,
                      table.interval_sus - table.diferenta_ug_m3],
                fmt="o", capsize=4, label=label)


def rain_effect(df):
    rain = df.precip_sum >= RAIN_MM
    table = effect(df, rain, ~rain)
    table.to_csv(OUT / "efect_ploaie.csv", index=False)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    error_bars(ax, table)
    ax.axhline(0, color="gray", lw=1)
    ax.set(title="PM2.5 dupa o zi ploioasa fata de o zi uscata", xlabel="zile dupa",
           ylabel="diferenta (ug/m3)", xticks=range(5))
    save(fig, "eda_ploaie.png")
    print(f"\nEFECT PLOAIE (zile ploioase: {rain.sum()} din {len(df)})\n",
          table.to_string(index=False))


def free_day_effect(df):
    """
    Sarbatori legale (in zile de lucru) si weekend, fata de zilele de lucru obisnuite.
    Atentie la 1-4 zile: zilele care urmeaza au propriul calendar (dupa sambata vine
    duminica), deci doar ziua 0 arata curat efectul zilei libere.
    """
    weekend = df.is_weekend == 1
    holiday = (df.is_holiday == 1) & ~weekend
    working = ~weekend & ~holiday
    fig, ax = plt.subplots(figsize=(8, 4.5))
    tables = []
    for name, event, shift in [("sarbatoare legala", holiday, -0.08),
                               ("weekend", weekend & (df.is_holiday == 0), 0.08)]:
        table = effect(df, event, working)
        error_bars(ax, table, shift, f"{name} ({event.sum()} statie-zile)")
        print(f"\nEFECT {name.upper()} (statie-zile: {event.sum()}, "
              f"date diferite: {df.date[event].nunique()})\n", table.to_string(index=False))
        tables.append(table.assign(tip=name))
    pd.concat(tables).to_csv(OUT / "efect_zile_libere.csv", index=False)
    ax.axhline(0, color="gray", lw=1)
    ax.set(title="PM2.5 dupa o zi libera fata de o zi de lucru", xlabel="zile dupa",
           ylabel="diferenta (ug/m3)", xticks=range(5))
    ax.legend()
    save(fig, "eda_zile_libere.png")


def main():
    OUT.mkdir(exist_ok=True)
    df = pd.read_csv("data/air_quality_daily.csv", parse_dates=["date"])
    who_statistics(df)
    seasonality(df)
    distribution(df)
    correlations(df)
    autocorrelation(df)
    rain_effect(df)
    free_day_effect(df)
    print(f"\nPM2.5: media {df.pm2_5.mean():.1f}, mediana {df.pm2_5.median():.1f} ug/m3")


if __name__ == "__main__":
    main()
