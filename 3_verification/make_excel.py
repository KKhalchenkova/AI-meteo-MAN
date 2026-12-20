#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
make_excel.py

Створює Excel-файл results.xlsx зі зведених таблиць похибок
(temperature.csv, pressure.csv, wind_speed.csv, wind_direction.csv - результат
make_summary_tables.py).

У файлі 4 аркуші: Температура, Тиск, Швидкість вітру, Напрямок вітру.
На кожному аркуші:
  * зверху - РЕДАГОВАНІ графіки Excel (ME, MAE, RMSE, Corr) - звичайні діаграми
    Excel, їх можна змінювати: кольори, підписи, осі, назви, шрифти, лінії;
  * знизу - таблиця з даними, на яку діаграми посилаються. Якщо змінити число
    в таблиці, графік оновиться.
Для напрямку вітру Corr не будується.

Стиль той самий, що в рисунках Python: моделі ШІ - суцільні лінії, чисельні
(IFS, GFS, ICON) - пунктирні; палітра Окабе-Іто (придатна для дальтоніків).

Приклади:
  python make_excel.py
  python make_excel.py --models fengwu aurora pangu graph fourcastnetv2 ifs gfs
  python make_excel.py --indir . --output results.xlsx
  python make_excel.py --max-lead 72 --output results_72h.xlsx   # короткостроковий масштаб

Потрібні пакети: pip install pandas xlsxwriter
"""

import argparse
import sys
from pathlib import Path

import pandas as pd
import xlsxwriter
from xlsxwriter.utility import xl_col_to_name

# назва аркуша, файл, заголовок, одиниця, чи є Corr
SHEETS = [
    ("Температура", "temperature.csv", "Температура повітря на 2 м", "°C", True),
    ("Тиск", "pressure.csv", "Атмосферний тиск (приведений до рівня моря)", "гПа", True),
    ("Швидкість вітру", "wind_speed.csv", "Швидкість вітру на 10 м", "м/с", True),
    ("Напрямок вітру", "wind_direction.csv", "Напрямок вітру на 10 м", "°", False),
]
METRICS = [
    ("ME", "Середня похибка (ME)"),
    ("MAE", "Середня абсолютна похибка (MAE)"),
    ("RMSE", "Середньоквадратична похибка (RMSE)"),
    ("Corr", "Коефіцієнт кореляції (Corr)"),
]
DISPLAY = {
    "fengwu": "FengWu", "aurora": "Aurora", "pangu": "Pangu-Weather",
    "panguweather": "Pangu-Weather", "graph": "GraphCast", "graphcast": "GraphCast",
    "fourcastnetv2": "FourCastNetV2", "ifs": "IFS (ECMWF)", "gfs": "GFS (NOAA)",
    "icon": "ICON (DWD)",
}
# колір і маркер закріплені за моделлю (палітра Окабе-Іто)
FIXED = {
    "fengwu": ("#0072B2", "circle"), "aurora": ("#D55E00", "square"),
    "pangu": ("#009E73", "triangle"), "panguweather": ("#009E73", "triangle"),
    "graph": ("#CC79A7", "diamond"), "graphcast": ("#CC79A7", "diamond"),
    "fourcastnetv2": ("#E69F00", "x"), "ifs": ("#56B4E9", "plus"),
    "gfs": ("#000000", "star"), "icon": ("#999999", "circle"),
}
FALLBACK = [("#7F3C8D", "circle"), ("#11A579", "square"), ("#3969AC", "triangle")]
FONT = "Arial"

CHART_W, CHART_H = 640, 380        # піксели
COLS_PER_CHART = 10                # приблизно скільки стовпців займає діаграма
ROWS_PER_CHART = 20
DATA_TOP = 2 * ROWS_PER_CHART + 4  # перший рядок таблиці даних (з нуля)


def models_in(df):
    return [c[3:] for c in df.columns if c.startswith("ME_")]


def main():
    ap = argparse.ArgumentParser(description="Excel-файл із редагованими графіками похибок")
    ap.add_argument("--indir", default=".", help="папка зі зведеними файлами")
    ap.add_argument("--output", default="results.xlsx", help="ім'я Excel-файлу")
    ap.add_argument("--models", nargs="+", default=None,
                    help="які моделі і в якому порядку (за замовч. усі з файлів)")
    ap.add_argument("--max-lead", type=int, default=240,
                    help="максимальна завчасність на графіках і в таблиці, год "
                         "(за замовч. 240; для короткострокових: 72 або 96)")
    ap.add_argument("--keep-lead0", action="store_true",
                    help="залишити завчасність 0 (початковий стан); за замовч. вона прибирається")
    ap.add_argument("--nwp", nargs="+", default=["ifs", "gfs", "icon"],
                    help="чисельні моделі (малюються пунктиром)")
    args = ap.parse_args()

    indir = Path(args.indir)
    data = {}
    for sheet, fname, *_ in SHEETS:
        p = indir / fname
        if p.exists():
            d = pd.read_csv(p)
            d = d[d["lead_h"] <= args.max_lead]
            if not args.keep_lead0:
                d = d[d["lead_h"] > 0]              # початковий стан (t=0) не є прогнозом
            data[sheet] = d.reset_index(drop=True)
        else:
            print("  ! файлу {} немає, аркуш '{}' пропущено".format(p, sheet))
    if not data:
        sys.exit("Не знайдено жодного зведеного файлу в {}".format(indir))

    all_models = models_in(next(iter(data.values())))
    models = args.models or all_models
    unknown = [m for m in models if m not in all_models]
    if unknown:
        sys.exit("Немає даних для моделей: {}. Доступні: {}".format(
            ", ".join(unknown), ", ".join(all_models)))
    print("Моделі: {}".format(", ".join(models)))

    ml = args.max_lead
    x_unit = 6 if ml <= 48 else (12 if ml <= 120 else 24)

    wb = xlsxwriter.Workbook(args.output)
    f_head = wb.add_format({"bold": True, "font_name": FONT, "bg_color": "#DDEBF7",
                            "border": 1, "align": "center", "valign": "vcenter",
                            "text_wrap": True})
    f_cell = wb.add_format({"font_name": FONT, "num_format": "0.000", "border": 1})
    f_lead = wb.add_format({"font_name": FONT, "num_format": "0", "border": 1, "bold": True})
    f_title = wb.add_format({"bold": True, "font_name": FONT, "font_size": 14})
    f_note = wb.add_format({"italic": True, "font_name": FONT, "font_color": "#555555"})

    extra = 0
    style = {}
    for m in models:
        if m in FIXED:
            style[m] = FIXED[m]
        else:
            style[m] = FALLBACK[extra % len(FALLBACK)]
            extra += 1

    for sheet, fname, title, unit, has_corr in SHEETS:
        if sheet not in data:
            continue
        df = data[sheet]
        ws = wb.add_worksheet(sheet)
        n = len(df)
        ws.write(0, 0, title if ml >= 240 else "{} (завчасність до {} год)".format(title, ml), f_title)
        ws.write(1, 0, "Діаграми редаговані: клацніть на діаграму, щоб змінити кольори, "
                       "підписи, осі. Дані для них у таблиці нижче.", f_note)

        # ── таблиця даних ────────────────────────────────────────────────────
        hdr = DATA_TOP
        ws.write(hdr - 1, 0, "Дані (завчасність у годинах; ME, MAE, RMSE у {}; Corr безрозмірний)".format(unit), f_note)
        ws.write(hdr, 0, "Завчасність, год", f_head)
        col_of = {}                              # (метрика, модель) -> номер стовпця
        c = 1
        for metric, _ in METRICS:
            if metric == "Corr" and not has_corr:
                continue
            for m in models:
                col_of[(metric, m)] = c
                ws.write(hdr, c, "{} {}".format(metric, DISPLAY.get(m, m)), f_head)
                c += 1
        ws.set_row(hdr, 32)
        ws.set_column(0, 0, 14)
        ws.set_column(1, c, 11)
        for i, lead in enumerate(df["lead_h"]):
            ws.write_number(hdr + 1 + i, 0, float(lead), f_lead)
        for (metric, m), cc in col_of.items():
            colname = "{}_{}".format(metric, m)
            for i, v in enumerate(df[colname]):
                if pd.notna(v):
                    ws.write_number(hdr + 1 + i, cc, float(v), f_cell)   # порожнє = немає даних

        # ── діаграми ─────────────────────────────────────────────────────────
        first, last = hdr + 1, hdr + n
        metrics_here = [m for m in METRICS if has_corr or m[0] != "Corr"]
        for k, (metric, mtitle) in enumerate(metrics_here):
            ch = wb.add_chart({"type": "scatter", "subtype": "straight_with_markers"})
            for m in models:
                cc = col_of[(metric, m)]
                color, marker = style[m]
                ch.add_series({
                    "name": DISPLAY.get(m, m),
                    "categories": [sheet, first, 0, last, 0],
                    "values": [sheet, first, cc, last, cc],
                    "line": {"color": color, "width": 1.75,
                             "dash_type": "dash" if m in args.nwp else "solid"},
                    "marker": {"type": marker, "size": 5,
                               "border": {"color": color}, "fill": {"color": color}},
                })
            ylab = metric if metric == "Corr" else "{}, {}".format(metric, unit)
            ch.set_title({"name": "{}: {}".format(title, mtitle),
                          "name_font": {"name": FONT, "size": 11, "bold": True}})
            ch.set_x_axis({"name": "Завчасність прогнозу, год", "min": 0, "max": ml,
                           "major_unit": x_unit, "label_position": "low",
                           "name_font": {"name": FONT, "size": 10},
                           "num_font": {"name": FONT, "size": 9},
                           "major_gridlines": {"visible": True, "line": {"color": "#E0E0E0"}}})
            yax = {"name": ylab, "name_font": {"name": FONT, "size": 10},
                   "num_font": {"name": FONT, "size": 9},
                   "major_gridlines": {"visible": True, "line": {"color": "#E0E0E0"}}}
            if metric in ("MAE", "RMSE"):
                yax["min"] = 0
            ch.set_y_axis(yax)
            ch.set_legend({"position": "bottom", "font": {"name": FONT, "size": 9}})
            ch.set_size({"width": CHART_W, "height": CHART_H})
            row = 3 + (k // 2) * ROWS_PER_CHART
            col = (k % 2) * COLS_PER_CHART
            ws.insert_chart(row, col, ch)
        print("  аркуш '{}': {} рядків, {} діаграм".format(sheet, n, len(metrics_here)))

    wb.close()
    print("Збережено: {}".format(args.output))


if __name__ == "__main__":
    main()
