#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
compute_errors.py

Для кожного файлу <модель>_all.csv (результат prepare_dataset.py) рахує
статистичні показники точності прогнозу залежно від завчасності lead_h
і зберігає їх у <модель>_errors.csv поруч із вхідним файлом.

Показники (P - прогноз, O - вимір, як у розділі 2.1 роботи):
  ME   = mean(P - O)               систематична похибка
  MAE  = mean(|P - O|)              середня абсолютна похибка
  RMSE = sqrt(mean((P - O)^2))      середньоквадратична похибка
  Corr = коефіцієнт кореляції Пірсона між P і O (для напрямку вітру не рахується)

Змінні: T2 (°C), WS10 (м/с), MSL (гПа), WDIR10 (градуси).

Особливості:
  * рядки, де виміру немає (9999 або порожньо), у розрахунок не беруться;
  * напрямок вітру циклічний: різниця P - O приводиться до діапазону (-180, 180],
    тому 359° і 1° відрізняються на 2°, а не на 358°. ME, MAE, RMSE для напрямку
    рахуються за цією різницею;
  * для напрямку виключаються випадки штилю (виміряна швидкість вітру = 0),
    бо напрямок тоді не визначений;
  * усі станції та всі запуски об'єднуються (для кожного lead_h окремо);
  * завчасність 0 (початковий стан моделі) не враховується (--include-lead0 щоб увімкнути).

Приклади:
  python compute_errors.py                          # усі *_all.csv у поточній папці
  python compute_errors.py --files aurora_csv_all.csv fengwu_csv_all.csv
  python compute_errors.py --by-station             # додатково таблиця по станціях

Потрібні пакети: pip install pandas numpy
"""

import argparse
import glob
import sys
from pathlib import Path

import numpy as np
import pandas as pd

MISSING = 9999
# (назва в таблиці, колонка прогнозу, колонка виміру, чи рахувати кореляцію, циклічна?)
VARIABLES = [
    ("T2", "T2", "T2_obs", True, False),
    ("WS10", "WS10", "WS10_obs", True, False),
    ("MSL", "MSL", "MSL_obs", True, False),
    ("WDIR10", "WDIR10", "WDIR10_obs", False, True),
]


def circ_diff(p, o):
    """Різниця кутів P - O у діапазоні (-180, 180]."""
    d = (p - o + 180.0) % 360.0 - 180.0
    return np.where(d == -180.0, 180.0, d)


def stats_for_group(g):
    """Повертає словник показників для однієї групи рядків (один lead_h)."""
    out = {}
    valid = g[g["T2_obs"].notna()]
    out["N"] = len(valid)
    for name, pc, oc, want_corr, circular in VARIABLES:
        d = g[[pc, oc]].dropna()
        if circular:
            wind_obs = g.loc[d.index, "WS10_obs"]
            d = d[wind_obs > 0]                       # виключаємо штиль
            err = circ_diff(d[pc].to_numpy(), d[oc].to_numpy())
            out["N_WDIR10"] = len(d)
        else:
            err = (d[pc] - d[oc]).to_numpy()
        n = len(err)
        if n == 0:
            out[name + "_ME"] = out[name + "_MAE"] = out[name + "_RMSE"] = np.nan
            if want_corr:
                out[name + "_Corr"] = np.nan
            continue
        out[name + "_ME"] = err.mean()
        out[name + "_MAE"] = np.abs(err).mean()
        out[name + "_RMSE"] = np.sqrt((err ** 2).mean())
        if want_corr:
            if n > 1 and d[pc].std() > 0 and d[oc].std() > 0:
                out[name + "_Corr"] = np.corrcoef(d[pc], d[oc])[0, 1]
            else:
                out[name + "_Corr"] = np.nan
    return out


COLUMN_ORDER = (
    ["lead_h", "N"]
    + ["T2_ME", "T2_MAE", "T2_RMSE", "T2_Corr"]
    + ["WS10_ME", "WS10_MAE", "WS10_RMSE", "WS10_Corr"]
    + ["MSL_ME", "MSL_MAE", "MSL_RMSE", "MSL_Corr"]
    + ["N_WDIR10", "WDIR10_ME", "WDIR10_MAE", "WDIR10_RMSE"]
)


def load(path):
    df = pd.read_csv(path)
    need = {"station", "lead_h", "datetime", "T2", "WS10", "MSL", "WDIR10",
            "T2_obs", "WS10_obs", "MSL_obs", "WDIR10_obs"}
    miss = need - set(df.columns)
    if miss:
        sys.exit("ПОМИЛКА: у {} немає колонок {}".format(path, sorted(miss)))
    for c in ("T2_obs", "WS10_obs", "MSL_obs", "WDIR10_obs"):
        df.loc[df[c] == MISSING, c] = np.nan      # 9999 -> пропуск
    return df


def make_table(df, keys):
    rows = []
    for k, g in df.groupby(keys):
        rec = stats_for_group(g)
        if isinstance(k, tuple):
            rec.update(dict(zip(keys, k)))
        else:
            rec[keys[0]] = k
        rows.append(rec)
    t = pd.DataFrame(rows)
    cols = [c for c in keys if c != "lead_h"] + COLUMN_ORDER
    cols = list(dict.fromkeys(cols))
    t = t[cols].sort_values(keys).reset_index(drop=True)
    return t


def save(t, path):
    t = t.copy()
    for c in t.columns:
        if t[c].dtype.kind == "f":
            t[c] = t[c].round(3)
    t.to_csv(path, index=False, lineterminator="\n")


def main():
    ap = argparse.ArgumentParser(description="Похибки прогнозів залежно від завчасності")
    ap.add_argument("--files", nargs="+", default=None,
                    help="файли *_all.csv (за замовч. усі *_all.csv у поточній папці)")
    ap.add_argument("--include-lead0", action="store_true",
                    help="враховувати завчасність 0 (початковий стан); за замовч. НЕ враховується")
    ap.add_argument("--by-station", action="store_true",
                    help="додатково зберегти <модель>_errors_by_station.csv")
    args = ap.parse_args()

    files = args.files or sorted(glob.glob("*_all.csv"))
    if not files:
        sys.exit("Не знайдено жодного *_all.csv. Вкажіть файли через --files.")

    for f in files:
        f = Path(f)
        print("[{}]".format(f.name))
        df = load(f)
        if not args.include_lead0:
            df = df[df["lead_h"] > 0].copy()          # початковий стан (t=0) не є прогнозом
        total = len(df)
        have = int(df["T2_obs"].notna().sum())
        print("  рядків: {} | із вимірами: {} ({:.1f}%) | кроків завчасності: {}".format(
            total, have, 100.0 * have / total, df["lead_h"].nunique()))
        if have == 0:
            print("  !!! Немає жодного виміру, пропускаю файл.")
            continue

        stem = f.name[:-len("_all.csv")] if f.name.endswith("_all.csv") else f.stem
        out = f.with_name(stem + "_errors.csv")
        save(make_table(df, ["lead_h"]), out)
        print("  збережено: {}".format(out))

        if args.by_station:
            out2 = f.with_name(stem + "_errors_by_station.csv")
            save(make_table(df, ["station", "lead_h"]), out2)
            print("  збережено: {}".format(out2))

    print("Готово.")


if __name__ == "__main__":
    main()
