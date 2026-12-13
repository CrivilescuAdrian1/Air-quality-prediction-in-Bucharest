"""
Colectare dataset (Faza 2): PM2.5 masurat in Bucuresti, date ZILNICE, tinte pentru 1-4 zile.

Surse:
  - European Environment Agency (EEA), prin pachetul airbase -> PM2.5 si NO2 masurate la statii
  - Open-Meteo Historical Weather API                        -> meteo (din modele)
  - pachetul holidays                                        -> sarbatori legale RO

Fiecare rand = o statie intr-o zi.
Features = conditiile din ziua t. Tinte = PM2.5 mediu in ziua t+1 ... t+4.

Rulare:
    pip install -r requirements.txt
    python collect_data.py
Rezultat: data/air_quality_daily.csv
"""

import subprocess
import sys
from pathlib import Path

import holidays
import numpy as np
import pandas as pd
import requests

# perioada fixa, ca rezultatele sa poata fi reproduse
START = pd.Timestamp("2024-01-01")
END = pd.Timestamp("2026-11-22")
HORIZONS = [1, 2, 3, 4]
LAGS = [1, 2, 3]
MIN_HOURS = 18  # o zi de PM2.5 din valori orare are nevoie de cel putin 18 ore

# statiile cu date suficiente pe toata perioada: cod -> (latitudine, longitudine)
STATIONS = {
    "RO0065A": (44.45, 26.04),  # vest, fond
    "RO0229A": (44.49, 26.03),  # nord-vest, fond
}

RAW = Path("data_statii")
WEATHER_URL = "https://archive-api.open-meteo.com/v1/archive"
WEATHER_VARS = ["temperature_2m", "relative_humidity_2m", "surface_pressure",
                "wind_speed_10m", "wind_direction_10m", "precipitation"]
CALM_KMH = 5  # o ora "fara vant": viteza sub 5 km/h


# ---------- 1. Masuratori de la statii (EEA) ----------

def raw_path(pollutant: str, dataset: str) -> Path:
    # PM2.5 ramane unde a fost descarcat prima data; NO2 are folder separat
    base = RAW if pollutant == "PM2.5" else RAW / pollutant
    return base / dataset / "Bucuresti"


def download(pollutant: str) -> None:
    """Descarca doar daca fisierele lipsesc."""
    for dataset in ["verified", "unverified"]:
        path = raw_path(pollutant, dataset)
        if list(path.rglob("*.parquet")):
            continue
        path.mkdir(parents=True, exist_ok=True)
        subprocess.run([sys.executable, "-c", "from airbase.cli import main; main()",
                        dataset, "-C", "Bucuresti", "-p", pollutant, "--path", str(path)],
                       check=True)


def load_measurements(pollutant: str) -> pd.DataFrame:
    frames = []
    # verified primul: are prioritate cand aceeasi masuratoare apare de doua ori
    for dataset in ["verified", "unverified"]:
        for f in sorted(raw_path(pollutant, dataset).rglob("*.parquet")):
            df = pd.read_parquet(f)
            if not df.empty:
                frames.append(df[["Samplingpoint", "Start", "Value", "AggType", "Validity"]])
    df = pd.concat(frames, ignore_index=True)
    df["station"] = df["Samplingpoint"].str.extract(r"(RO\d{4}[A-Z])", expand=False)
    df["AggType"] = df["AggType"].astype(str).str.lower()
    df["Start"] = pd.to_datetime(df["Start"])
    df["Value"] = pd.to_numeric(df["Value"], errors="coerce").astype(float)
    df = df.drop_duplicates(["station", "AggType", "Start"], keep="first")
    keep = (df["station"].isin(list(STATIONS)) & (df["Validity"] > 0) & (df["Value"] >= 0)
            & (df["Start"] >= START) & (df["Start"] < END + pd.Timedelta(days=1)))
    df = df[keep].copy()
    df["date"] = df["Start"].dt.floor("D")
    return df


def hourly_to_daily(df: pd.DataFrame, station: str) -> pd.Series:
    """Media zilnica din valorile orare (doar zile cu cel putin MIN_HOURS ore)."""
    s = df[(df["station"] == station) & (df["AggType"] == "hour")]
    g = s.groupby("date")["Value"].agg(["mean", "count"])
    return g.loc[g["count"] >= MIN_HOURS, "mean"]


def compare_sensors(station: str, hourly: pd.Series, daily: pd.Series) -> None:
    """Unde exista ambele tipuri de senzor in aceeasi zi, cat de mult difera?"""
    both = pd.concat([hourly.rename("orar"), daily.rename("zilnic")], axis=1).dropna()
    if both.empty:
        return
    diff = both["orar"] - both["zilnic"]
    print(f"\n{station}: {len(both)} zile cu ambii senzori")
    print(f"  media orar = {both['orar'].mean():.2f}, media zilnic = {both['zilnic'].mean():.2f}")
    print(f"  diferenta medie (orar - zilnic) = {diff.mean():.2f} ug/m3")
    print(f"  diferenta absoluta medie = {diff.abs().mean():.2f} ug/m3")
    print(f"  corelatie = {both['orar'].corr(both['zilnic']):.3f}")


def daily_pm25(df: pd.DataFrame, station: str) -> pd.DataFrame:
    """O valoare pe zi, din masuratorile orare."""
    hourly = hourly_to_daily(df, station)
    daily = df[(df["station"] == station) & (df["AggType"] == "day")]
    compare_sensors(station, hourly, daily.groupby("date")["Value"].mean())

    # Folosim doar senzorul orar: cel zilnic nu se potriveste cu el
    # (in 2025: corelatie 0.64, diferenta absoluta medie 5 ug/m3).
    # Calendar continuu: zilele lipsa raman goale, nu dispar.
    days = pd.date_range(START, END, freq="D")
    return pd.DataFrame({"pm2_5": hourly.reindex(days)}, index=days)


# ---------- 2. Meteo (Open-Meteo) ----------

def daily_weather(lat: float, lon: float) -> pd.DataFrame:
    params = {
        "latitude": lat, "longitude": lon,
        "hourly": ",".join(WEATHER_VARS),
        "start_date": START.date().isoformat(), "end_date": END.date().isoformat(),
        "timezone": "Europe/Bucharest",
    }
    resp = requests.get(WEATHER_URL, params=params, timeout=120)
    resp.raise_for_status()
    df = pd.DataFrame(resp.json()["hourly"])
    df["date"] = pd.to_datetime(df["time"]).dt.floor("D")
    # directia e un unghi (359 e langa 1), deci o descompunem in doua componente
    angle = np.radians(df["wind_direction_10m"])
    df["wind_u"] = -df["wind_speed_10m"] * np.sin(angle)  # pozitiv = vant dinspre vest
    df["wind_v"] = -df["wind_speed_10m"] * np.cos(angle)  # pozitiv = vant dinspre sud
    df["calm"] = (df["wind_speed_10m"] < CALM_KMH).astype(int)
    g = df.groupby("date")
    out = pd.DataFrame({
        "temperature_mean": g["temperature_2m"].mean(),
        "humidity_mean": g["relative_humidity_2m"].mean(),
        "pressure_mean": g["surface_pressure"].mean(),
        "wind_mean": g["wind_speed_10m"].mean(),
        "precip_sum": g["precipitation"].sum(min_count=1),
        "wind_u": g["wind_u"].mean(),
        "wind_v": g["wind_v"].mean(),
        "calm_hours": g["calm"].sum(),
        "temp_range": g["temperature_2m"].max() - g["temperature_2m"].min(),
    })
    complete = g[WEATHER_VARS].count().min(axis=1) >= 23
    out = out[complete].reindex(pd.date_range(START, END, freq="D"))
    out["precip_3d"] = out["precip_sum"].rolling(3, min_periods=3).sum()
    out["wind_mean_3d"] = out["wind_mean"].rolling(3, min_periods=3).mean()
    out["temp_mean_3d"] = out["temperature_mean"].rolling(3, min_periods=3).mean()
    return out


# ---------- 3. Calendar si tinte ----------

def add_calendar(df: pd.DataFrame) -> pd.DataFrame:
    ro = holidays.Romania(years=sorted(df["date"].dt.year.unique()))
    df["day_of_week"] = df["date"].dt.dayofweek  # 0 = luni
    df["month"] = df["date"].dt.month
    df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)
    df["is_holiday"] = df["date"].dt.date.map(lambda d: d in ro).astype(int)
    df["is_heating_season"] = df["month"].isin([10, 11, 12, 1, 2, 3]).astype(int)
    return df


def build_station(pm: pd.DataFrame, weather: pd.DataFrame, station: str) -> pd.DataFrame:
    df = pm.join(weather)  # ambele au cate un rand pentru fiecare zi din calendar
    for h in HORIZONS:
        df[f"pm2_5_next{h}"] = df["pm2_5"].shift(-h)  # corect: indexul nu are goluri
    for k in LAGS:
        df[f"pm2_5_lag{k}"] = df["pm2_5"].shift(k)  # PM2.5 de acum k zile
    df["station"] = station
    df.index.name = "date"
    return df.reset_index()


def main() -> None:
    download("PM2.5")
    download("NO2")
    pm_data = load_measurements("PM2.5")
    no2_data = load_measurements("NO2")

    frames = []
    for station, (lat, lon) in STATIONS.items():
        pm = daily_pm25(pm_data, station)
        pm["no2"] = hourly_to_daily(no2_data, station).reindex(pm.index)
        missing = int(pm["pm2_5"].isna().sum())
        print(f"\n{station}: {len(pm) - missing} zile cu PM2.5, {missing} lipsa, "
              f"media {pm['pm2_5'].mean():.1f}, maxim {pm['pm2_5'].max():.1f} ug/m3")
        print(f"{station}: NO2 in {pm['no2'].notna().sum()} din {len(pm)} zile")
        frames.append(build_station(pm, daily_weather(lat, lon), station))

    df = add_calendar(pd.concat(frames, ignore_index=True))
    base = (["date", "station",
             "temperature_mean", "humidity_mean", "pressure_mean", "wind_mean",
             "precip_sum", "precip_3d",
             "day_of_week", "month", "is_weekend", "is_holiday", "is_heating_season",
             "pm2_5"] + [f"pm2_5_next{h}" for h in HORIZONS])
    extra = ([f"pm2_5_lag{k}" for k in LAGS]
             + ["wind_u", "wind_v", "wind_mean_3d", "temp_mean_3d", "calm_hours",
                "temp_range", "no2"])
    # eliminam randurile incomplete doar dupa coloanele de baza; factorii noi
    # pot avea goluri si sunt tratati in experiments.py
    df = df[base + extra].dropna(subset=base).reset_index(drop=True)

    out = Path("data")
    out.mkdir(exist_ok=True)
    path = out / "air_quality_daily.csv"
    df.to_csv(path, index=False)
    print(f"\nSalvat: {path}  ({len(df)} randuri, {df.shape[1]} coloane)")
    print(df.groupby("station").agg(randuri=("date", "count"), prima_zi=("date", "min"),
                                    ultima_zi=("date", "max")).to_string())
    print("\nValori lipsa in coloanele noi:\n" + df[extra].isna().sum().to_string())


if __name__ == "__main__":
    main()
