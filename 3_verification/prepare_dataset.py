#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
prepare_dataset.py

Для кожної папки з CSV-прогнозами (одна модель: fengwu_csv, ifs, gfs, ...):

  1) у КОЖНОМУ файлі папки колонку `forecast` (час старту прогнозу) замінює на
     `lead_h` = datetime - forecast (завчасність у годинах). Файли змінюються
     на місці. Повторний запуск безпечний: файли, де вже є `lead_h`, пропускаються.
  2) склеює всі файли папки в один (за порядком дат у назвах файлів:
     2 січня, 16 січня, 2 лютого ...) і зберігає ПОРУЧ із папкою як
     <назва_папки>_all.csv. Вміст папки не видаляється.
  3) до кожного рядка прогнозу додає виміри тієї ж станції в той самий момент часу
     (колонки T2_obs, WS10_obs, WDIR10_obs, MSL_obs). Якщо виміру немає - пишеться 9999.
     Швидкість вітру вимірів переводиться з км/год у м/с (ділиться на 3.6).

Приклад (з папки, де лежать папки моделей):
  python prepare_dataset.py --folders aurora_csv fengwu_csv fourcastnetv2_csv graph_csv pangu_csv ifs gfs --measures measures.csv

Якщо вимірів для Білої Церкви в окремому файлі, можна передати кілька файлів:
  --measures measures.csv measures_bila_tserkva.csv
(формат такий самий: station_name,time,temp,wspd,wdir,pres; назва станції має
збігатися з назвою в прогнозах, наприклад WMO33464)

Потрібні пакети: pip install pandas
"""

import argparse
import os
import sys
from pathlib import Path

import pandas as pd

FORECAST_COLS = ["station", "lat", "lon", "lead_h", "datetime",
                 "u10", "v10", "T2", "WS10", "WDIR10", "MSL"]
OBS_COLS = ["T2_obs", "WS10_obs", "WDIR10_obs", "MSL_obs"]
KMH_TO_MS = 1.0 / 3.6


# ── 1. forecast -> lead_h у кожному файлі ─────────────────────────────────────
def convert_file(path):
    """Повертає 'converted' / 'skipped'."""
    df = pd.read_csv(path, dtype=str)
    if "lead_h" in df.columns and "forecast" not in df.columns:
        return "skipped"
    if "forecast" not in df.columns or "datetime" not in df.columns:
        sys.exit("ПОМИЛКА: у файлі {} немає колонок forecast/datetime.".format(path))

    start = pd.to_datetime(df["forecast"])
    valid = pd.to_datetime(df["datetime"])
    lead = (valid - start).dt.total_seconds() / 3600.0
    # завчасність 0 допустима (деякі моделі, напр. Aurora, дають початковий стан t=0)
    if (lead % 1 != 0).any() or (lead < 0).any():
        sys.exit("ПОМИЛКА: у файлі {} завчасність не є невід'ємним цілим числом годин.".format(path))

    pos = list(df.columns).index("forecast")
    df = df.drop(columns=["forecast"])
    df.insert(pos, "lead_h", lead.astype(int).astype(str))

    tmp = Path(str(path) + ".tmp")
    df.to_csv(tmp, index=False, lineterminator="\n")
    os.replace(tmp, path)            # заміна лише після успішного запису
    return "converted"


# ── 2-3. склейка + виміри ─────────────────────────────────────────────────────
def load_measures(paths):
    parts = []
    for p in paths:
        m = pd.read_csv(p)
        need = {"station_name", "time", "temp", "wspd", "wdir", "pres"}
        if not need.issubset(m.columns):
            sys.exit("ПОМИЛКА: у {} немає колонок {}".format(p, sorted(need - set(m.columns))))
        parts.append(m)
    m = pd.concat(parts, ignore_index=True)
    m["time"] = pd.to_datetime(m["time"])
    m = m.drop_duplicates(["station_name", "time"], keep="first")
    out = pd.DataFrame({
        "station": m["station_name"],
        "datetime": m["time"],
        "T2_obs": m["temp"],
        "WS10_obs": (m["wspd"] * KMH_TO_MS).round(2),   # км/год -> м/с
        "WDIR10_obs": m["wdir"],
        "MSL_obs": m["pres"],
    })
    return out


def merge_folder(folder, meas):
    files = sorted(p for p in Path(folder).glob("*.csv"))
    if not files:
        sys.exit("ПОМИЛКА: у папці {} немає .csv файлів.".format(folder))

    n_conv = 0
    for f in files:
        if convert_file(f) == "converted":
            n_conv += 1
    print("  файлів: {} (перетворено: {}, вже були: {})".format(
        len(files), n_conv, len(files) - n_conv))

    parts = []
    for f in files:
        d = pd.read_csv(f)
        if list(d.columns) != FORECAST_COLS:
            sys.exit("ПОМИЛКА: у {} колонки {} не збігаються з очікуваними {}".format(
                f.name, list(d.columns), FORECAST_COLS))
        parts.append(d)
    fc = pd.concat(parts, ignore_index=True)       # порядок файлів = порядок дат
    fc["datetime"] = pd.to_datetime(fc["datetime"])

    dup = fc.duplicated(["station", "datetime"]).sum()
    if dup:
        print("  УВАГА: {} рядків мають однакові станцію+час (прогнози різних запусків "
              "перекриваються).".format(dup))

    merged = fc.merge(meas, on=["station", "datetime"], how="left")
    assert len(merged) == len(fc)                  # злиття не змінює кількість рядків

    # діагностика
    matched = merged["T2_obs"].notna().sum()
    print("  рядків прогнозу: {} | із вимірами: {} ({:.1f}%)".format(
        len(merged), matched, 100.0 * matched / len(merged)))
    print("  період прогнозів: {} .. {}".format(fc["datetime"].min(), fc["datetime"].max()))
    no_obs = sorted(set(fc["station"]) - set(meas["station"]))
    if no_obs:
        print("  станції без жодних вимірів: {}".format(", ".join(no_obs)))
    if matched == 0:
        print("  !!! УВАГА: жодного збігу з вимірами. Перевірте роки/дати в прогнозах "
              "(період вимірів: {} .. {}).".format(meas["datetime"].min(), meas["datetime"].max()))
    # відсутні виміри -> 9999 (діагностика вище рахується до заповнення)
    for c in OBS_COLS:
        merged[c] = merged[c].astype(object).where(merged[c].notna(), 9999)
    return merged


def main():
    ap = argparse.ArgumentParser(description="forecast->lead_h, склейка папки, додавання вимірів")
    ap.add_argument("--folders", nargs="+", required=True, help="папки з CSV-прогнозами")
    ap.add_argument("--measures", nargs="+", required=True, help="файл(и) вимірів")
    ap.add_argument("--outdir", default=None,
                    help="куди класти <папка>_all.csv (за замовч. - поруч із папкою)")
    args = ap.parse_args()

    meas = load_measures(args.measures)
    print("Виміри: {} рядків, {} станцій, {} .. {}".format(
        len(meas), meas["station"].nunique(), meas["datetime"].min(), meas["datetime"].max()))

    for folder in args.folders:
        folder = Path(folder.rstrip("/\\"))
        print("\n[{}]".format(folder))
        merged = merge_folder(folder, meas)
        outdir = Path(args.outdir) if args.outdir else folder.resolve().parent
        outdir.mkdir(parents=True, exist_ok=True)
        out = outdir / (folder.name + "_all.csv")
        merged["datetime"] = merged["datetime"].dt.strftime("%Y-%m-%d %H:%M")
        merged.to_csv(out, index=False, lineterminator="\n")
        print("  збережено: {}".format(out))
    print("\nГотово.")


if __name__ == "__main__":
    main()
