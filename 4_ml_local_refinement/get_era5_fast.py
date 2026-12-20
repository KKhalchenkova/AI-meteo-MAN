#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
get_era5_fast.py

ШВИДКЕ отримання ERA5 для однієї точки: один запит на рік до відкритого сервісу
Open-Meteo Historical Weather API (дані ERA5, ECMWF), без реєстрації і без черги.
Для двох років - секунди замість годин на Copernicus CDS.

Результат - файл у ТОМУ САМОМУ форматі, що й get_era5.py, тож наступний крок
(add_era5_to_measurements.py) працює без змін:
  datetime_utc, node_lat, node_lon, u10, v10, T2, WS10, WDIR10, MSL
  (T2 - °C, MSL - гПа, вітер - м/с, WDIR10 - метеорологічний, звідки дме).

Береться ПОЛЕ найближчого вузла сітки (cell_selection=nearest) без поправки на висоту
(elevation=nan), тобто та сама інтерполяція 0-го порядку, що й у всьому дослідженні.
Часи - UTC, крок 1 година.

Приклад (Біла Церква: 49°49′40″ пн. ш., 30°07′ сх. д.):
  python get_era5_fast.py
  python get_era5_fast.py --lat 49.8278 --lon 30.1167 --years 2017 2021
Потрібно: pip install requests
"""

import argparse
import csv
import math
import sys
import time

import requests

URL = "https://archive-api.open-meteo.com/v1/archive"
HOURLY = "temperature_2m,wind_speed_10m,wind_direction_10m,pressure_msl"
# 49°49′40″ пн. ш., 30°07′ сх. д.
DEFAULT_LAT = 49 + 49 / 60 + 40 / 3600
DEFAULT_LON = 30 + 7 / 60


def fetch_year(lat, lon, year, downscale_off=True, tries=4):
    params = {
        "latitude": lat, "longitude": lon,
        "start_date": "{}-01-01".format(year), "end_date": "{}-12-31".format(year),
        "hourly": HOURLY, "models": "era5",
        "wind_speed_unit": "ms", "timezone": "GMT",
        "cell_selection": "nearest",
    }
    if downscale_off:
        params["elevation"] = "nan"
    last = None
    for i in range(tries):
        try:
            r = requests.get(URL, params=params, timeout=120)
            if r.status_code == 200:
                return r.json()
            if r.status_code == 400 and downscale_off:
                # сервіс не прийняв elevation=nan - пробуємо без нього
                print("  ! сервіс не прийняв elevation=nan, повтор без нього "
                      "(температура може бути скоригована на висоту)")
                return fetch_year(lat, lon, year, downscale_off=False, tries=tries)
            last = "HTTP {}: {}".format(r.status_code, r.text[:200])
            if r.status_code == 429:
                time.sleep(30 * (i + 1))      # ліміт запитів - почекати
                continue
        except requests.RequestException as e:
            last = str(e)
        time.sleep(3 * (i + 1))
    sys.exit("Не вдалося завантажити {} рік: {}".format(year, last))


def main():
    ap = argparse.ArgumentParser(description="Швидке отримання ERA5 для точки (Open-Meteo)")
    ap.add_argument("--lat", type=float, default=DEFAULT_LAT)
    ap.add_argument("--lon", type=float, default=DEFAULT_LON)
    ap.add_argument("--years", nargs="+", type=int, default=[2017, 2021])
    ap.add_argument("--out", default="era5_bila_tserkva.csv")
    a = ap.parse_args()

    print("Точка: lat={:.4f}, lon={:.4f}".format(a.lat, a.lon))
    rows, node = [], None
    for y in a.years:
        print("Завантажую {} ...".format(y), flush=True)
        j = fetch_year(a.lat, a.lon, y)
        node = (j.get("latitude"), j.get("longitude"))
        h = j["hourly"]
        for k, t in enumerate(h["time"]):
            T, ws, wd, p = (h["temperature_2m"][k], h["wind_speed_10m"][k],
                            h["wind_direction_10m"][k], h["pressure_msl"][k])
            if None in (T, ws, wd, p):
                continue
            rad = math.radians(wd)
            u, v = -ws * math.sin(rad), -ws * math.cos(rad)
            rows.append([t.replace("T", " "), "{:.3f}".format(node[0]), "{:.3f}".format(node[1]),
                         "{:.3f}".format(u), "{:.3f}".format(v), "{:.2f}".format(T),
                         "{:.3f}".format(ws), "{:.1f}".format(wd), "{:.2f}".format(p)])
        print("  {} рядків".format(len(h["time"])))
    with open(a.out, "w", encoding="utf-8", newline="\n") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["datetime_utc", "node_lat", "node_lon", "u10", "v10", "T2", "WS10", "WDIR10", "MSL"])
        w.writerows(rows)
    print("Записано {} рядків у {}".format(len(rows), a.out))
    print("Вузол сітки: lat={}, lon={} (запитана точка {:.4f}, {:.4f})".format(node[0], node[1], a.lat, a.lon))
    print("Далі: python add_era5_to_measurements.py")


if __name__ == "__main__":
    main()
