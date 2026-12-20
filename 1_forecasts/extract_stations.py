#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
extract_stations.py

Перетворює глобальні GRIB-файли прогнозів (ai-models: fengwu, graphcast, pangu,
fourcastnet, aurora ...) у компактні CSV-файли з прогнозом ЛИШЕ для заданих
точок (метеостанцій). Для кожного вхідного .grib створюється один .csv з
такою самою назвою.

Метод: найближчий вузол сітки (інтерполяція 0-го порядку).

Приклад запуску:
    python extract_stations.py --input data_global --output data_stations \
                               --stations stations_ukr.dat

Потрібні пакети:  pip install eccodes numpy
"""

import argparse
import csv
import glob
import os
import sys
from datetime import datetime, timedelta

import eccodes as ec
import numpy as np

# Змінні, які беремо з GRIB (shortName у файлах ai-models)
VARS = ("10u", "10v", "2t", "msl", "prmsl")  # prmsl = назва msl у файлах NOAA (GFS)

# Колонки вихідного CSV
HEADER = [
    "station", "lat", "lon",
    "forecast",   # час старту прогнозу (UTC)
    "datetime",   # час, для якого розраховано прогноз (UTC)
    "u10", "v10",  # компоненти вітру на 10 м, м/с
    "T2",          # температура на 2 м, °C
    "WS10",        # швидкість вітру на 10 м, м/с
    "WDIR10",      # напрямок вітру на 10 м, градуси (звідки дме, метеорологічний)
    "MSL",         # тиск, приведений до рівня моря, гПа
]


# ----------------------------------------------------------------------------
# 1. Читання списку станцій
# ----------------------------------------------------------------------------
def read_stations(path):
    """Файл без заголовка, рядки виду: широта,довгота,назва"""
    stations = []
    with open(path, encoding="utf-8-sig") as f:
        for line_no, line in enumerate(f, 1):
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = [p.strip() for p in line.split(",")]
            if len(parts) < 3:
                print(f"  ! Рядок {line_no} у {path} пропущено: {line!r}")
                continue
            lat, lon, name = float(parts[0]), float(parts[1]), parts[2]
            stations.append((name, lat, lon))
    if not stations:
        sys.exit(f"Файл станцій {path} порожній.")
    return stations


# ----------------------------------------------------------------------------
# 2. Пошук найближчого вузла сітки
# ----------------------------------------------------------------------------
def nearest_indices(h, stations):
    """
    За параметрами сітки з першого повідомлення рахуємо для кожної станції
    індекси (рядок, стовпчик) найближчого вузла.
    Підтримується регулярна сітка lat-lon (як у всіх моделей ai-models).
    """
    if ec.codes_get(h, "gridType") != "regular_ll":
        sys.exit("Сітка не regular_ll: скрипт розрахований на регулярну lat/lon сітку.")

    ni = ec.codes_get(h, "Ni")
    nj = ec.codes_get(h, "Nj")
    lat0 = ec.codes_get(h, "latitudeOfFirstGridPointInDegrees")
    lon0 = ec.codes_get(h, "longitudeOfFirstGridPointInDegrees")
    dlat = ec.codes_get(h, "jDirectionIncrementInDegrees")
    dlon = ec.codes_get(h, "iDirectionIncrementInDegrees")
    lat_last = ec.codes_get(h, "latitudeOfLastGridPointInDegrees")

    # напрямок по широті: у ai-models зазвичай від 90 до -90
    lat_step = -dlat if lat_last < lat0 else dlat

    rows, cols = [], []
    for _, lat, lon in stations:
        r = int(round((lat - lat0) / lat_step))
        c = int(round(((lon - lon0) % 360.0) / dlon)) % ni
        r = min(max(r, 0), nj - 1)
        rows.append(r)
        cols.append(c)
    return np.array(rows), np.array(cols), (nj, ni), (lat0, lon0, lat_step, dlon)


def to_dt(date_int, time_int):
    """GRIB: 20250102 і 600 -> datetime(2025,1,2,6,0)"""
    d = str(date_int).zfill(8)
    t = str(time_int).zfill(4)
    return datetime(int(d[:4]), int(d[4:6]), int(d[6:8]), int(t[:2]), int(t[2:]))


# ----------------------------------------------------------------------------
# 3. Обробка одного GRIB-файлу
# ----------------------------------------------------------------------------
def process_file(grib_path, csv_path, stations, shift_hours):
    # data[(forecast_dt, valid_dt)][var] = масив значень по станціях
    data = {}
    idx = None

    with open(grib_path, "rb") as f:
        while True:
            h = ec.codes_grib_new_from_file(f)
            if h is None:
                break
            try:
                var = ec.codes_get(h, "shortName")
                if var == "prmsl":      # GFS називає тиск на рівні моря prmsl
                    var = "msl"
                if var not in VARS:
                    continue

                if idx is None:
                    rows, cols, shape, grid = nearest_indices(h, stations)
                    idx = (rows, cols)

                forecast = to_dt(ec.codes_get(h, "dataDate"), ec.codes_get(h, "dataTime"))
                valid = to_dt(ec.codes_get(h, "validityDate"), ec.codes_get(h, "validityTime"))

                values = ec.codes_get_values(h).reshape(shape)
                data.setdefault((forecast, valid), {})[var] = values[idx[0], idx[1]]
            finally:
                ec.codes_release(h)

    if not data:
        print(f"  ! У файлі {grib_path} не знайдено потрібних змінних (10u, 10v, 2t, msl)")
        return 0

    shift = timedelta(hours=shift_hours)
    keys = sorted(data.keys(), key=lambda k: k[1])  # за часом, для якого прогноз

    n_rows = 0
    with open(csv_path, "w", newline="", encoding="utf-8") as out:
        w = csv.writer(out, lineterminator="\n")
        w.writerow(HEADER)
        for s_i, (name, lat, lon) in enumerate(stations):
            for (forecast, valid) in keys:
                d = data[(forecast, valid)]
                u = float(d["10u"][s_i]) if "10u" in d else float("nan")
                v = float(d["10v"][s_i]) if "10v" in d else float("nan")
                t2 = float(d["2t"][s_i]) - 273.15 if "2t" in d else float("nan")
                msl = float(d["msl"][s_i]) / 100.0 if "msl" in d else float("nan")

                ws = float(np.hypot(u, v))
                # метеорологічний напрямок: звідки дме вітер (0/360 = північний)
                wdir = float((270.0 - np.degrees(np.arctan2(v, u))) % 360.0)

                w.writerow([
                    name, f"{lat:.3f}", f"{lon:.3f}",
                    (forecast + shift).strftime("%Y-%m-%d %H:%M"),
                    (valid + shift).strftime("%Y-%m-%d %H:%M"),
                    f"{u:.3f}", f"{v:.3f}", f"{t2:.2f}",
                    f"{ws:.3f}", f"{wdir:.1f}", f"{msl:.2f}",
                ])
                n_rows += 1
    return n_rows


# ----------------------------------------------------------------------------
# 4. Головна частина
# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description="GRIB (весь світ) -> CSV (тільки станції)")
    ap.add_argument("--input", required=True, help="папка з глобальними .grib файлами")
    ap.add_argument("--output", required=True, help="папка для результатів (.csv)")
    ap.add_argument("--stations", required=True, help="файл станцій: широта,довгота,назва")
    ap.add_argument("--shift-hours", type=float, default=0.0,
                    help="поправка до обох міток часу, год (за замовчуванням 0 = як у GRIB)")
    ap.add_argument("--overwrite", action="store_true",
                    help="перезаписувати вже створені .csv (інакше пропускаються)")
    args = ap.parse_args()

    stations = read_stations(args.stations)
    print(f"Станцій: {len(stations)}")

    files = sorted(glob.glob(os.path.join(args.input, "*.grib")) +
                   glob.glob(os.path.join(args.input, "*.grib2")))
    if not files:
        sys.exit(f"У папці {args.input} немає .grib файлів.")

    os.makedirs(args.output, exist_ok=True)

    for i, path in enumerate(files, 1):
        base = os.path.splitext(os.path.basename(path))[0]
        out_path = os.path.join(args.output, base + ".csv")
        if os.path.exists(out_path) and not args.overwrite:
            print(f"[{i}/{len(files)}] {base}: вже є, пропускаю")
            continue
        n = process_file(path, out_path, stations, args.shift_hours)
        print(f"[{i}/{len(files)}] {base}: записано {n} рядків -> {out_path}")

    print("Готово.")


if __name__ == "__main__":
    main()
