#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
station_forecasts_excel.py

Для ОДНОГО запуску прогнозу (наприклад 16.01.2025 00:00 UTC) будує Excel-файл, у якому
на кожного аркуші - одна метеостанція, а на аркуші три редаговані діаграми Excel:
  * температура на 2 м, °C;
  * швидкість вітру на 10 м, м/с;
  * напрямок вітру на 10 м, градуси.
По осі X - завчасність прогнозу, год (6, 12, 18, ...), по осі Y - значення.
На кожній діаграмі: виміри станції (товста чорна лінія) і прогнози всіх моделей
(ШІ - суцільні лінії, чисельні IFS/GFS - пунктир; ті самі кольори й маркери, що в
інших графіках). Під діаграмами - таблиця з даними, на яку вони посилаються.

Напрямок вітру показується лише маркерами (без ліній), бо при переході через
0/360 градусів лінія робила б хибні "стрибки" через усю діаграму.

Вхід: файли <модель>_all.csv (результат prepare_dataset.py), колонки
  station,lat,lon,lead_h,datetime,u10,v10,T2,WS10,WDIR10,MSL,T2_obs,WS10_obs,WDIR10_obs,MSL_obs
Дата запуску береться як datetime - lead_h. Виміри 9999 = немає даних (порожнє місце).
Завчасність 0 (початковий стан) за замовчуванням не показується.

Приклади:
  python station_forecasts_excel.py
  python station_forecasts_excel.py --models fengwu aurora pangu graph fourcastnetv2 ifs gfs
  python station_forecasts_excel.py --dates 2025-01-16 2025-08-16 --outdir stations_excel
  python station_forecasts_excel.py --stations WMO33345 WMO33464
  python station_forecasts_excel.py --zoom                 # крупно, до 96 год, вітер лініями
  python station_forecasts_excel.py --max-lead 96 --wdir-lines --chart-width 1000 --per-row 1

Результат: для кожної дати окремий файл stations_<дата>.xlsx.
Потрібні пакети: pip install pandas numpy xlsxwriter
"""

import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xlsxwriter

MISSING = 9999

DISPLAY = {
    "fengwu": "FengWu", "aurora": "Aurora", "pangu": "Pangu-Weather",
    "panguweather": "Pangu-Weather", "graph": "GraphCast", "graphcast": "GraphCast",
    "fourcastnetv2": "FourCastNetV2", "ifs": "IFS (ECMWF)", "gfs": "GFS (NOAA)",
    "icon": "ICON (DWD)",
}
FIXED = {
    "fengwu": ("#0072B2", "circle"), "aurora": ("#D55E00", "square"),
    "pangu": ("#009E73", "triangle"), "panguweather": ("#009E73", "triangle"),
    "graph": ("#CC79A7", "diamond"), "graphcast": ("#CC79A7", "diamond"),
    "fourcastnetv2": ("#E69F00", "x"), "ifs": ("#56B4E9", "plus"),
    "gfs": ("#000000", "star"), "icon": ("#999999", "circle"),
}
FALLBACK = [("#7F3C8D", "circle"), ("#11A579", "square"), ("#3969AC", "triangle")]
FONT = "Arial"

# змінна: (колонка прогнозу, колонка виміру, назва, одиниця, чи лінія)
VARS = [
    ("T2", "T2_obs", "Температура повітря на 2 м", "°C", True),
    ("WS10", "WS10_obs", "Швидкість вітру на 10 м", "м/с", True),
    ("WDIR10", "WDIR10_obs", "Напрямок вітру на 10 м", "°", False),
]
CHART_W, CHART_H = 640, 380
COLS_PER_CHART, ROWS_PER_CHART = 10, 20
DATA_TOP = 2 * ROWS_PER_CHART + 6          # заголовок таблиці (рядок з нуля)


def model_key(path):
    """fengwu_all.csv / fengwu_csv_all.csv -> fengwu"""
    name = path.name
    if name.endswith("_all.csv"):
        name = name[: -len("_all.csv")]
    if name.endswith("_csv"):
        name = name[: -len("_csv")]
    return name


def safe_sheet(name, used):
    s = re.sub(r"[\[\]:*?/\\]", "_", str(name)).strip()[:31] or "station"
    base, k = s, 2
    while s.lower() in used:
        s = "{}_{}".format(base[:28], k)
        k += 1
    used.add(s.lower())
    return s


def load_model(path, run_ts, max_lead, keep0):
    df = pd.read_csv(path)
    need = {"station", "lead_h", "datetime", "T2", "WS10", "WDIR10"}
    if not need <= set(df.columns):
        sys.exit("У файлі {} немає колонок: {}".format(path, ", ".join(sorted(need - set(df.columns)))))
    df["datetime"] = pd.to_datetime(df["datetime"])
    df["lead_h"] = pd.to_numeric(df["lead_h"], errors="coerce")
    df = df.dropna(subset=["lead_h"])
    df["run"] = df["datetime"] - pd.to_timedelta(df["lead_h"], unit="h")
    df = df[df["run"] == run_ts]
    df = df[df["lead_h"] <= max_lead]
    if not keep0:
        df = df[df["lead_h"] > 0]
    for c in df.columns:
        if c.endswith("_obs") or c in ("T2", "WS10", "WDIR10"):
            df[c] = pd.to_numeric(df[c], errors="coerce")
            if c.endswith("_obs"):
                df.loc[df[c] >= MISSING - 1, c] = np.nan
    return df


def build(date, models, files, args, style):
    run_ts = pd.Timestamp("{} 00:00".format(date))
    data = {}
    for m in models:
        d = load_model(files[m], run_ts, args.max_lead, args.keep_lead0)
        if d.empty:
            print("  ! {}: немає даних запуску {}".format(m, date))
            continue
        data[m] = d
    if not data:
        print("Для дати {} даних немає, файл не створено.".format(date))
        return
    mods = [m for m in models if m in data]

    # виміри - з будь-якої моделі, де вони є (однакові для всіх)
    obs_src = pd.concat([data[m][["station", "lead_h", "T2_obs", "WS10_obs", "WDIR10_obs"]]
                         for m in mods if "T2_obs" in data[m].columns])
    obs = obs_src.groupby(["station", "lead_h"], as_index=False).first()

    stations = list(dict.fromkeys(data[mods[0]]["station"]))
    if args.stations:
        stations = [s for s in stations if s in set(args.stations)]
        if not stations:
            sys.exit("Жодної зі станцій {} немає в даних".format(args.stations))
    leads = sorted(set(l for m in mods for l in data[m]["lead_h"]))
    n = len(leads)
    maxl = max(leads)
    x_unit = 6 if maxl <= 48 else (12 if maxl <= 120 else 24)

    out = Path(args.outdir)
    out.mkdir(parents=True, exist_ok=True)
    suffix = "" if args.max_lead >= 240 else "_{}h".format(args.max_lead)
    path = out / "stations_{}{}.xlsx".format(date, suffix)
    cw, chh = args.chart_width, args.chart_height
    per_row = max(1, args.per_row)
    COLS_PER_CHART = int(cw / 64) + 2
    ROWS_PER_CHART = int(chh / 20) + 2
    n_rows_of_charts = -(-len(VARS) // per_row)
    DATA_TOP = n_rows_of_charts * ROWS_PER_CHART + 6
    wb = xlsxwriter.Workbook(str(path))
    f_head = wb.add_format({"bold": True, "font_name": FONT, "bg_color": "#DDEBF7", "border": 1,
                            "align": "center", "valign": "vcenter", "text_wrap": True})
    f_grp = wb.add_format({"bold": True, "font_name": FONT, "bg_color": "#BDD7EE", "border": 1,
                           "align": "center"})
    f_cell = wb.add_format({"font_name": FONT, "num_format": "0.00", "border": 1})
    f_lead = wb.add_format({"font_name": FONT, "num_format": "0", "border": 1, "bold": True})
    f_title = wb.add_format({"bold": True, "font_name": FONT, "font_size": 14})
    f_note = wb.add_format({"italic": True, "font_name": FONT, "font_color": "#555555"})
    f_link = wb.add_format({"font_name": FONT, "font_color": "#0563C1", "underline": 1})
    f_txt = wb.add_format({"font_name": FONT})

    run_label = "{:%d.%m.%Y} 00:00 UTC".format(run_ts)
    idx = wb.add_worksheet("Станції")
    idx.write(0, 0, "Прогноз від {}: порівняння моделей з вимірами станцій".format(run_label), f_title)
    idx.write(1, 0, "Кожна станція - окремий аркуш із трьома редагованими діаграмами. "
                    "Клацніть на назву станції, щоб перейти на її аркуш.", f_note)
    idx.write(3, 0, "Станція", f_head)
    idx.write(3, 1, "Вимірів T2", f_head)
    idx.write(3, 2, "Вимірів WS10", f_head)
    idx.write(3, 3, "Вимірів WDIR10", f_head)
    idx.set_column(0, 0, 22)
    idx.set_column(1, 3, 14)
    idx.write(len(stations) + 5, 0, "Моделі: " + ", ".join(DISPLAY.get(m, m) for m in mods), f_txt)

    used = {"станції"}
    for si, st in enumerate(stations):
        sheet = safe_sheet(st, used)
        ws = wb.add_worksheet(sheet)
        ws.write(0, 0, "{} - прогноз від {}".format(st, run_label), f_title)
        ws.write(1, 0, "Діаграми редаговані (клацніть на діаграму, щоб змінити кольори, осі, підписи). "
                       "Дані для них - у таблиці нижче; порожня клітинка = немає вимірів/прогнозу.", f_note)
        ws.write_url(0, 12, "internal:'Станції'!A1", f_link, "← до списку станцій")

        o = obs[obs["station"] == st].set_index("lead_h").reindex(leads)
        series = {}                                   # (змінна, ключ) -> масив
        for fc, oc, *_ in VARS:
            series[(fc, "obs")] = o[oc].to_numpy() if oc in o.columns else np.full(n, np.nan)
            for m in mods:
                d = data[m][data[m]["station"] == st].drop_duplicates("lead_h").set_index("lead_h")
                series[(fc, m)] = d[fc].reindex(leads).to_numpy()

        # ── таблиця даних ────────────────────────────────────────────────────
        ws.write(DATA_TOP - 2, 0, "Дані для діаграм", f_note)
        ws.write(DATA_TOP, 0, "Завчасність, год", f_head)
        ws.set_row(DATA_TOP, 32)
        ws.set_column(0, 0, 14)
        col_of, c = {}, 1
        for fc, oc, title, unit, _ in VARS:
            keys = ["obs"] + mods
            ws.merge_range(DATA_TOP - 1, c, DATA_TOP - 1, c + len(keys) - 1,
                           "{}, {}".format(title, unit), f_grp)
            for k in keys:
                col_of[(fc, k)] = c
                ws.write(DATA_TOP, c, "Виміри" if k == "obs" else DISPLAY.get(k, k), f_head)
                c += 1
        ws.set_column(1, c, 11)
        for i, l in enumerate(leads):
            ws.write_number(DATA_TOP + 1 + i, 0, float(l), f_lead)
        for (fc, k), cc in col_of.items():
            for i, v in enumerate(series[(fc, k)]):
                if pd.notna(v):
                    ws.write_number(DATA_TOP + 1 + i, cc, float(v), f_cell)
        first, last = DATA_TOP + 1, DATA_TOP + n

        # ── діаграми ─────────────────────────────────────────────────────────
        for k, (fc, oc, title, unit, as_line) in enumerate(VARS):
            as_line = as_line or args.wdir_lines
            ch = wb.add_chart({"type": "scatter",
                               "subtype": "straight_with_markers" if as_line else "marker_only"})
            cc = col_of[(fc, "obs")]
            ch.add_series({
                "name": "Виміри станції",
                "categories": [sheet, first, 0, last, 0],
                "values": [sheet, first, cc, last, cc],
                "line": {"color": "#000000", "width": 3.0} if as_line else {"none": True},
                "marker": {"type": "circle", "size": 7 if not as_line else 6,
                           "border": {"color": "#000000"}, "fill": {"color": "#FFFFFF" if as_line else "#000000"}},
            })
            for m in mods:
                cc = col_of[(fc, m)]
                color, marker = style[m]
                s = {"name": DISPLAY.get(m, m),
                     "categories": [sheet, first, 0, last, 0],
                     "values": [sheet, first, cc, last, cc],
                     "marker": {"type": marker, "size": 5,
                                "border": {"color": color}, "fill": {"color": color}}}
                s["line"] = ({"color": color, "width": 1.5,
                              "dash_type": "dash" if m in args.nwp else "solid"}
                             if as_line else {"none": True})
                ch.add_series(s)
            ch.show_blanks_as("gap")
            ch.set_title({"name": "{}: {} ({})".format(st, title, unit),
                          "name_font": {"name": FONT, "size": 11, "bold": True}})
            ch.set_x_axis({"name": "Завчасність прогнозу, год (старт {})".format(run_label),
                           "min": 0, "max": maxl, "major_unit": x_unit, "label_position": "low",
                           "name_font": {"name": FONT, "size": 10}, "num_font": {"name": FONT, "size": 9},
                           "major_gridlines": {"visible": True, "line": {"color": "#E0E0E0"}}})
            yax = {"name": "{}, {}".format(title.split(" на")[0], unit),
                   "name_font": {"name": FONT, "size": 10}, "num_font": {"name": FONT, "size": 9},
                   "major_gridlines": {"visible": True, "line": {"color": "#E0E0E0"}}}
            if fc == "WDIR10":
                yax.update({"min": 0, "max": 360, "major_unit": 90})
            elif fc == "WS10":
                yax["min"] = 0
            ch.set_y_axis(yax)
            ch.set_legend({"position": "bottom", "font": {"name": FONT, "size": 9}})
            ch.set_size({"width": cw, "height": chh})
            ws.insert_chart(3 + (k // per_row) * ROWS_PER_CHART, (k % per_row) * COLS_PER_CHART, ch)

        # рядок у списку станцій
        idx.write_url(4 + si, 0, "internal:'{}'!A1".format(sheet), f_link, st)
        for j, (fc, oc, *_) in enumerate(VARS):
            idx.write_number(4 + si, 1 + j, int(np.isfinite(series[(fc, "obs")]).sum()), f_txt)

    wb.close()
    print("Збережено: {} ({} станцій, {} моделей)".format(path, len(stations), len(mods)))


def main():
    ap = argparse.ArgumentParser(description="Excel: прогнози моделей і виміри по станціях для одного запуску")
    ap.add_argument("--indir", default=".", help="папка з файлами <модель>_all.csv")
    ap.add_argument("--models", nargs="+", default=None,
                    help="моделі й порядок (за замовч. усі *_all.csv)")
    ap.add_argument("--dates", nargs="+", default=["2025-01-16", "2025-08-16"],
                    help="дати запуску РРРР-ММ-ДД (за замовч. 2025-01-16 2025-08-16)")
    ap.add_argument("--outdir", default=".", help="куди зберегти xlsx")
    ap.add_argument("--stations", nargs="+", default=None, help="лише ці станції (за замовч. усі)")
    ap.add_argument("--max-lead", type=int, default=240, help="максимальна завчасність, год")
    ap.add_argument("--keep-lead0", action="store_true", help="показати завчасність 0")
    ap.add_argument("--wdir-lines", action="store_true",
                    help="напрямок вітру теж з'єднати лініями (на переході 0/360 будуть вертикальні стрибки)")
    ap.add_argument("--chart-width", type=int, default=640, help="ширина діаграми, пікселі")
    ap.add_argument("--chart-height", type=int, default=380, help="висота діаграми, пікселі")
    ap.add_argument("--per-row", type=int, default=2, help="скільки діаграм у ряд (1 = стовпчиком)")
    ap.add_argument("--zoom", action="store_true",
                    help="крупний масштаб: до 96 год, діаграми 1000x520 одна під одною, "
                         "напрямок вітру з лініями")
    ap.add_argument("--nwp", nargs="+", default=["ifs", "gfs", "icon"],
                    help="чисельні моделі (пунктир)")
    args = ap.parse_args()
    if args.zoom:
        if args.max_lead == 240:
            args.max_lead = 96
        if args.chart_width == 640:
            args.chart_width = 1000
        if args.chart_height == 380:
            args.chart_height = 520
        if args.per_row == 2:
            args.per_row = 1
        args.wdir_lines = True

    files = {model_key(p): p for p in sorted(Path(args.indir).glob("*_all.csv"))}
    if not files:
        sys.exit("У {} немає файлів *_all.csv".format(args.indir))
    order = ["fengwu", "aurora", "pangu", "panguweather", "graph", "graphcast",
             "fourcastnetv2", "ifs", "gfs", "icon"]
    default = sorted(files, key=lambda m: (order.index(m) if m in order else 99, m))
    models = args.models or default
    bad = [m for m in models if m not in files]
    if bad:
        sys.exit("Немає файлів для: {}. Є: {}".format(", ".join(bad), ", ".join(files)))
    print("Моделі: {}".format(", ".join(models)))

    style, extra = {}, 0
    for m in models:
        if m in FIXED:
            style[m] = FIXED[m]
        else:
            style[m] = FALLBACK[extra % len(FALLBACK)]
            extra += 1

    for d in args.dates:
        build(d, models, files, args, style)


if __name__ == "__main__":
    main()
