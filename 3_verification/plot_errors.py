#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
plot_errors.py

Будує графіки залежності похибок прогнозу від завчасності за зведеними файлами
temperature.csv, pressure.csv, wind_speed.csv, wind_direction.csv
(результат make_summary_tables.py).

Для кожної змінної створюється:
  * загальний рисунок із панелями ME / MAE / RMSE / Corr  (<змінна>_all.png)
  * окремий рисунок для кожного показника                  (<змінна>_<показник>.png)
Для напрямку вітру Corr не будується.

Стиль: моделі ШІ - суцільні лінії, чисельні моделі (IFS, GFS, ICON) - пунктирні;
палітра придатна для людей із порушенням кольоровідчуття та чорно-білого друку
(різні маркери). Підписи українською.

Приклади:
  python plot_errors.py
  python plot_errors.py --indir . --outdir figures --formats png pdf

Потрібні пакети: pip install pandas matplotlib
"""

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

# змінна: (файл, префікс, заголовок, одиниця, чи є Corr)
VARIABLES = {
    "temperature": ("temperature.csv", "Температура повітря на 2 м", "°C", True),
    "pressure": ("pressure.csv", "Атмосферний тиск (приведений до рівня моря)", "гПа", True),
    "wind_speed": ("wind_speed.csv", "Швидкість вітру на 10 м", "м/с", True),
    "wind_direction": ("wind_direction.csv", "Напрямок вітру на 10 м", "°", False),
}
METRICS = [
    ("ME", "Середня похибка (ME)", True),
    ("MAE", "Середня абсолютна похибка (MAE)", False),
    ("RMSE", "Середньоквадратична похибка (RMSE)", False),
    ("Corr", "Коефіцієнт кореляції (Corr)", False),
]

# гарні назви моделей
DISPLAY = {
    "fengwu": "FengWu", "aurora": "Aurora", "pangu": "Pangu-Weather",
    "panguweather": "Pangu-Weather", "graph": "GraphCast", "graphcast": "GraphCast",
    "fourcastnetv2": "FourCastNetV2", "ifs": "IFS (ECMWF)", "gfs": "GFS (NOAA)",
    "icon": "ICON (DWD)",
}
# палітра Окабе-Іто (безпечна для дальтоніків) + маркери
PALETTE = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9", "#000000", "#999999"]
MARKERS = ["o", "s", "^", "D", "v", "P", "X", "*"]


FIXED = {  # колір і маркер закріплені за моделлю, щоб не змінювалися між рисунками
    "fengwu": ("#0072B2", "o"), "aurora": ("#D55E00", "s"), "pangu": ("#009E73", "^"),
    "panguweather": ("#009E73", "^"), "graph": ("#CC79A7", "D"), "graphcast": ("#CC79A7", "D"),
    "fourcastnetv2": ("#E69F00", "v"), "ifs": ("#56B4E9", "P"), "gfs": ("#000000", "X"),
    "icon": ("#999999", "*"),
}


def style_for(models, nwp):
    """Стабільний стиль моделі: колір і маркер за назвою (невідомі - за порядком)."""
    st, extra = {}, 0
    for m in models:
        if m in FIXED:
            color, marker = FIXED[m]
        else:
            color, marker = PALETTE[(extra + 7) % len(PALETTE)], MARKERS[(extra + 7) % len(MARKERS)]
            extra += 1
        st[m] = dict(color=color, marker=marker,
                     linestyle="--" if m in nwp else "-", label=DISPLAY.get(m, m))
    return st


def models_in(df):
    out = []
    for c in df.columns:
        if c.startswith("ME_"):
            out.append(c[3:])
    return out


def draw(ax, df, metric, ylabel, models, st, zero_line):
    for m in models:
        col = "{}_{}".format(metric, m)
        d = df[["lead_h", col]].dropna()
        if d.empty:
            continue
        ax.plot(d["lead_h"], d[col], linewidth=1.8, markersize=4,
                markevery=4, **st[m])
    if zero_line:
        ax.axhline(0, color="#555555", linewidth=0.8)
    if metric in ("MAE", "RMSE"):
        ax.set_ylim(bottom=0)                       # додатні величини: вісь від нуля
    ax.set_xlabel("Завчасність прогнозу, год")
    ax.set_ylabel(ylabel)
    xmax = df["lead_h"].max()
    ax.set_xlim(0, xmax + 3)
    ax.set_xticks(range(0, int(xmax) + 1, 24))
    ax.grid(True, alpha=0.3)


def save(fig, base, formats, dpi=300):
    for ext in formats:
        fig.savefig("{}.{}".format(base, ext), dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description="Графіки похибок прогнозів")
    ap.add_argument("--indir", default=".", help="папка зі зведеними файлами")
    ap.add_argument("--outdir", default="figures", help="папка для рисунків")
    ap.add_argument("--formats", nargs="+", default=["png"], help="png pdf svg")
    ap.add_argument("--nwp", nargs="+", default=["ifs", "gfs", "icon"],
                    help="назви чисельних моделей (малюються пунктиром)")
    ap.add_argument("--models", nargs="+", default=None,
                    help="які моделі малювати і в якому порядку (за замовч. усі з файлів)")
    ap.add_argument("--dpi", type=int, default=300)
    args = ap.parse_args()

    indir, outdir = Path(args.indir), Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.titlesize": 11, "font.family": "DejaVu Sans"})

    tables = {}
    for key, (fname, title, unit, has_corr) in VARIABLES.items():
        p = indir / fname
        if not p.exists():
            print("  ! файлу {} немає, пропускаю {}".format(p, key))
            continue
        t = pd.read_csv(p)
        tables[key] = t[t["lead_h"] > 0].reset_index(drop=True)   # без початкового стану (t=0)
    if not tables:
        sys.exit("Не знайдено жодного зведеного файлу в {}".format(indir))

    all_models = models_in(next(iter(tables.values())))
    models = args.models or all_models
    st = style_for(models, set(args.nwp))
    print("Моделі: {}".format(", ".join(models)))

    n_fig = 0
    for key, df in tables.items():
        fname, title, unit, has_corr = VARIABLES[key]
        metrics = [m for m in METRICS if has_corr or m[0] != "Corr"]

        # 1) загальний рисунок
        fig, axes = plt.subplots(2, 2, figsize=(11, 7.5))
        for ax, (mk, mtitle, zero) in zip(axes.ravel(), metrics):
            unit_lbl = "" if mk == "Corr" else ", " + unit
            draw(ax, df, mk, mk + unit_lbl, models, st, zero)
            ax.set_title(mtitle)
        for ax in axes.ravel()[len(metrics):]:
            ax.axis("off")                          # немає Corr для напрямку вітру
        handles, labels = axes.ravel()[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="lower center", ncol=min(len(labels), 4),
                   frameon=False, bbox_to_anchor=(0.5, -0.03))
        fig.suptitle(title, fontsize=13)
        fig.tight_layout(rect=(0, 0.03, 1, 0.97))
        save(fig, str(outdir / "{}_all".format(key)), args.formats, args.dpi)
        n_fig += 1

        # 2) окремі рисунки
        for mk, mtitle, zero in metrics:
            fig, ax = plt.subplots(figsize=(7, 4.5))
            unit_lbl = "" if mk == "Corr" else ", " + unit
            draw(ax, df, mk, mk + unit_lbl, models, st, zero)
            ax.set_title("{}: {}".format(title, mtitle))
            ax.legend(frameon=False, fontsize=9)
            fig.tight_layout()
            save(fig, str(outdir / "{}_{}".format(key, mk)), args.formats, args.dpi)
            n_fig += 1
        print("  {}: готово".format(key))

    print("Збережено рисунків: {} ({}) у папці {}".format(n_fig, "/".join(args.formats), outdir))


if __name__ == "__main__":
    main()
