#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
get_obs_meteostat.py

Завантажує ПОГОДИННІ виміри однієї метеостанції за вибрані роки з відкритої бази Meteostat
(та сама бібліотека, що у weatherGPT.py). Підходить для будь-якої станції, наприклад Одеси:
  ICAO  UKOO   (аеропорт Одеса)     або     WMO33837

Відмінності від weatherGPT.py:
  * можна одразу вказати кілька РОКІВ (--years 2017 2021 2025);
  * рядки НЕ відкидаються, якщо немає напрямку вітру (штиль) або тиску - важлива лише
    температура. Порожнє значення залишається порожнім (далі воно не враховується);
  * наприкінці друкується повнота даних за роками, щоб одразу побачити діри.

Результат (CSV): station_name,time,temp,wspd,wdir,pres
  time - UTC; temp - °C; wspd - км/год (так віддає Meteostat); wdir - градуси (звідки дме);
  pres - гПа (тиск на рівні моря).

Приклади:
  python get_obs_meteostat.py --station UKOO --years 2017 2021 2025 --out odesa_obs.csv
  python get_obs_meteostat.py --station WMO33837 --years 2021 --out odesa_obs_2021.csv

Потрібні пакети: pip install meteostat pandas   (версія 1.x, як і для weatherGPT.py)
"""

import argparse
import re
import sys
from datetime import datetime

import pandas as pd
from meteostat import Hourly, Stations


def find_station_id(code, stations_df):
    code = code.strip()
    m = stations_df[stations_df["icao"].fillna("").str.upper() == code.upper()]
    if not m.empty:
        return m.index[0]
    digits = re.findall(r"\d+", code)
    if digits:
        wmo = pd.to_numeric(stations_df["wmo"], errors="coerce")
        m = stations_df[wmo == int(digits[0])]
        if not m.empty:
            return m.index[0]
    return None


def main():
    ap = argparse.ArgumentParser(description="Погодинні виміри станції з Meteostat за роки")
    ap.add_argument("--station", required=True, help="ICAO (UKOO) або WMO (WMO33837)")
    ap.add_argument("--years", nargs="+", type=int, required=True)
    ap.add_argument("--out", default="obs_meteostat.csv")
    a = ap.parse_args()

    stations = Stations().fetch()
    sid = find_station_id(a.station, stations)
    if sid is None:
        sys.exit("Станцію {} не знайдено у Meteostat".format(a.station))
    info = stations.loc[sid]
    print("Станція: {} ({}), lat={:.3f}, lon={:.3f}, висота {} м".format(
        info.get("name"), sid, info["latitude"], info["longitude"], info.get("elevation")))

    parts = []
    for y in a.years:
        d = Hourly(sid, datetime(y, 1, 1, 0), datetime(y, 12, 31, 23)).fetch()
        if d is None or d.empty:
            print("  {}: даних немає".format(y))
            continue
        d = d[["temp", "wspd", "wdir", "pres"]].copy()
        d = d[d["temp"].notna()]
        n_hours = 8784 if (y % 4 == 0 and (y % 100 != 0 or y % 400 == 0)) else 8760
        print("  {}: рядків {} із {} ({:.0f} %), швидкість вітру є у {:.0f} %, напрямок у {:.0f} %".format(
            y, len(d), n_hours, 100 * len(d) / n_hours,
            100 * d["wspd"].notna().mean() if len(d) else 0, 100 * d["wdir"].notna().mean() if len(d) else 0))
        parts.append(d)
    if not parts:
        sys.exit("Жодного року з даними")
    res = pd.concat(parts).reset_index().rename(columns={"index": "time"})
    res.insert(0, "station_name", a.station)
    res = res[["station_name", "time", "temp", "wspd", "wdir", "pres"]]
    res.to_csv(a.out, index=False)
    print("Збережено {} рядків у {}".format(len(res), a.out))


if __name__ == "__main__":
    main()
