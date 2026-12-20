#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
make_summary_tables.py

Збирає файли <модель>_errors.csv (результат compute_errors.py) у чотири зведені
файли - по одному на кожну змінну:

  temperature.csv     температура (T2)
  pressure.csv        тиск (MSL)
  wind_speed.csv      швидкість вітру (WS10)
  wind_direction.csv  напрямок вітру (WDIR10, без кореляції)

Структура кожного файлу:
  lead_h, ME_<модель1>, ME_<модель2>, ..., MAE_<модель1>, ..., RMSE_..., Corr_...
Тобто спочатку всі моделі для ME, потім для MAE, RMSE, Corr.
Рядки - завчасність. Якщо для моделі немає якогось кроку завчасності
(наприклад, lead_h = 0 є лише в Aurora), клітинка лишається порожньою.

Назва моделі береться з назви файлу: aurora_csv_errors.csv -> aurora,
ifs_errors.csv -> ifs.

Приклади:
  python make_summary_tables.py
  python make_summary_tables.py --models fengwu aurora pangu graph fourcastnetv2 ifs gfs
  python make_summary_tables.py --outdir tables

Потрібні пакети: pip install pandas
"""

import argparse
import glob
import sys
from pathlib import Path

import pandas as pd

# (назва файлу, префікс колонок у *_errors.csv, чи є кореляція)
VARIABLES = [
    ("temperature.csv", "T2", True),
    ("pressure.csv", "MSL", True),
    ("wind_speed.csv", "WS10", True),
    ("wind_direction.csv", "WDIR10", False),
]
METRICS = ["ME", "MAE", "RMSE", "Corr"]


def model_name(path):
    name = Path(path).name
    name = name[:-len("_errors.csv")]
    if name.endswith("_csv"):
        name = name[:-4]
    return name


def main():
    ap = argparse.ArgumentParser(description="Зведені таблиці похибок по змінних")
    ap.add_argument("--files", nargs="+", default=None,
                    help="файли *_errors.csv (за замовч. усі *_errors.csv у поточній папці)")
    ap.add_argument("--models", nargs="+", default=None,
                    help="порядок (і вибір) моделей за назвами, напр.: fengwu aurora ifs")
    ap.add_argument("--keep-lead0", action="store_true",
                    help="залишити рядок завчасності 0; за замовч. він прибирається")
    ap.add_argument("--outdir", default=".", help="куди зберегти файли (за замовч. поточна папка)")
    args = ap.parse_args()

    files = args.files or sorted(glob.glob("*_errors.csv"))
    if not files:
        sys.exit("Не знайдено жодного *_errors.csv. Спочатку запустіть compute_errors.py.")

    tables = {}
    for f in files:
        t = pd.read_csv(f)
        if not args.keep_lead0:
            t = t[t["lead_h"] > 0]                    # завчасність 0 - не прогноз
        tables[model_name(f)] = t

    if args.models:
        unknown = [m for m in args.models if m not in tables]
        if unknown:
            sys.exit("Немає файлів для моделей: {}. Доступні: {}".format(
                ", ".join(unknown), ", ".join(sorted(tables))))
        order = args.models
    else:
        order = sorted(tables)
    print("Моделі (в порядку колонок): {}".format(", ".join(order)))

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    for out_name, prefix, has_corr in VARIABLES:
        leads = sorted(set().union(*[set(tables[m]["lead_h"]) for m in order]))
        res = pd.DataFrame({"lead_h": leads})
        for metric in METRICS:
            if metric == "Corr" and not has_corr:
                continue
            col = "{}_{}".format(prefix, metric)
            for m in order:
                t = tables[m]
                if col not in t.columns:
                    sys.exit("ПОМИЛКА: у таблиці моделі {} немає колонки {}".format(m, col))
                s = t.set_index("lead_h")[col]
                res["{}_{}".format(metric, m)] = res["lead_h"].map(s)
        out = outdir / out_name
        res.to_csv(out, index=False, lineterminator="\n")
        print("  {}: {} рядків, {} колонок".format(out, len(res), len(res.columns)))
    print("Готово.")


if __name__ == "__main__":
    main()
