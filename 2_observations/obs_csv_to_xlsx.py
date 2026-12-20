#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
obs_csv_to_xlsx.py

Перетворює CSV з get_obs_meteostat.py (або weatherGPT.py) у xlsx того самого вигляду, що й
файл білоцерківського метеопосту, щоб add_era5_to_measurements.py і train_local_refinement.py
працювали без змін:
  Дата | Час (місцевий, Київ) | Хмарність | Вітер, ° | Швидкість вітру, м/с | Темп. повітря, °C

Meteostat віддає час UTC, швидкість у км/год -> тут переводиться у місцевий час і м/с.
Вітер 0 м/с (штиль) або без напрямку -> напрямок порожній.

Приклади:
  python obs_csv_to_xlsx.py --input odesa_obs.csv --years 2017 2021 --output Odesa_Meteopost_17_21.xlsx
  python obs_csv_to_xlsx.py --input odesa_obs.csv --years 2025 --output Odesa_Meteopost_25.xlsx
Потрібно: pip install pandas openpyxl
"""
import argparse

import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--years", nargs="+", type=int, required=True)
    ap.add_argument("--output", required=True)
    a = ap.parse_args()

    d = pd.read_csv(a.input)
    d["time"] = pd.to_datetime(d["time"])                       # UTC
    d = d[d["time"].dt.year.isin(a.years)].copy()
    loc = d["time"].dt.tz_localize("UTC").dt.tz_convert("Europe/Kyiv").dt.tz_localize(None)
    ws = (d["wspd"] / 3.6).round(1)
    wd = d["wdir"].where(ws > 0)
    out = pd.DataFrame({
        "Дата": loc.dt.normalize(),
        "Час": loc.dt.strftime("%H:%M"),
        "Хмарність": "",
        "Вітер, °": wd.round(0),
        "Швидкість вітру, м/с": ws,
        "Темп. повітря, °C": d["temp"].round(1),
    }).sort_values(["Дата", "Час"])
    # локальний рік може відрізнятися на межі року - залишаємо як є
    with pd.ExcelWriter(a.output, engine="openpyxl", datetime_format="DD.MM.YYYY") as w:
        out.to_excel(w, index=False, sheet_name="Дані")
    print("Записано {} рядків у {}".format(len(out), a.output))
    for y, g in out.groupby(out["Дата"].dt.year):
        print("  {}: {} рядків, напрямок є у {:.0f} %".format(y, len(g), 100 * g["Вітер, °"].notna().mean()))


if __name__ == "__main__":
    main()
