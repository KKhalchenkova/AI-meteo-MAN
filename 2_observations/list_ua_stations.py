#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
list_ua_stations.py

Показує, які станції України є в Meteostat і чи мають вони ПОГОДИННІ дані за потрібні роки.
Допомагає погодити список станцій перед розрахунками.

1) Без завантаження (швидко): список усіх станцій країни, у яких період погодинних даних
   охоплює 2017 ... 2025 (за каталогом Meteostat), з координатами, висотою і позначкою,
   чи є станція у твоєму файлі stations_ukr.dat (тобто для неї вже є прогнози на 2025).
2) З --count (повільніше, потрібен інтернет): для кожної станції рахує, скільки годин зі
   значеннями температури і швидкості вітру є у 2017, 2021 і 2025 роках.

Приклади:
  python list_ua_stations.py --stations stations_ukr.dat --out ua_stations.csv
  python list_ua_stations.py --stations stations_ukr.dat --count --out ua_stations_counts.csv
  python list_ua_stations.py --name Cherkasy Kyiv Rakhiv --count      # лише станції із цими назвами

Потрібно: pip install "meteostat<2" pandas
"""
import argparse
from datetime import datetime

import pandas as pd
from meteostat import Hourly, Stations


def load_mine(path):
    icao, wmo = set(), set()
    if not path:
        return icao, wmo
    with open(path, encoding="utf-8-sig") as f:
        for line in f:
            p = [x.strip() for x in line.split(",")]
            if len(p) < 3:
                continue
            code = p[2].upper()
            if code.startswith("WMO"):
                wmo.add(code[3:])
            else:
                icao.add(code.rstrip("1") if code == "UKLU1" else code)
    return icao, wmo


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stations", default=None, help="твій stations_ukr.dat")
    ap.add_argument("--years", nargs="+", type=int, default=[2017, 2021, 2025])
    ap.add_argument("--count", action="store_true", help="порахувати години даних за роками")
    ap.add_argument("--name", nargs="+", default=None, help="показати лише станції, у назві яких є ці слова")
    ap.add_argument("--no-filter", action="store_true", help="не відсіювати за каталогом, перевірити всі станції")
    ap.add_argument("--out", default="ua_stations.csv")
    a = ap.parse_args()

    st = Stations().region("UA").fetch()
    st = st.reset_index().rename(columns={"id": "meteostat_id"})
    print("Усього станцій України в каталозі Meteostat: {}".format(len(st)))
    if not a.no_filter:
        # м'який фільтр: хоч якісь погодинні дані вже у (або до) першому році і ще у (або після) останнього
        t0, t1 = datetime(min(a.years), 12, 31), datetime(max(a.years), 1, 1)
        ok = st["hourly_start"].notna() & st["hourly_end"].notna()
        ok &= (pd.to_datetime(st["hourly_start"]) <= t0) & (pd.to_datetime(st["hourly_end"]) >= t1)
        st = st[ok].copy()
    if a.name:
        pat = "|".join(a.name)
        st = st[st["name"].str.contains(pat, case=False, na=False)]

    icao, wmo = load_mine(a.stations)
    st["у_моєму_списку"] = [
        ("так" if (str(i).upper() in icao or str(w).split(".")[0] in wmo) else "")
        for i, w in zip(st["icao"], st["wmo"])
    ]

    if a.count:
        for y in a.years:
            n_t, n_w = [], []
            for sid in st["meteostat_id"]:
                try:
                    d = Hourly(sid, datetime(y, 1, 1), datetime(y, 12, 31, 23)).fetch()
                    n_t.append(int(d["temp"].notna().sum()))
                    n_w.append(int(d["wspd"].notna().sum()))
                except Exception:
                    n_t.append(0)
                    n_w.append(0)
            st["T_{}".format(y)] = n_t
            st["WS_{}".format(y)] = n_w
            print("{} готово".format(y), flush=True)

    cols = ["meteostat_id", "name", "icao", "wmo", "latitude", "longitude", "elevation", "у_моєму_списку"]
    cols += [c for c in st.columns if c.startswith(("T_", "WS_"))]
    st = st[cols].sort_values("latitude", ascending=False)
    st.to_csv(a.out, index=False)
    with pd.option_context("display.max_rows", 500, "display.width", 200):
        print(st.to_string(index=False))
    print("Станцій: {}; збережено у {}".format(len(st), a.out))


if __name__ == "__main__":
    main()
