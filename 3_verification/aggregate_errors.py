#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
aggregate_errors.py

Сукупні похибки прогнозів за діапазон завчасності (за замовч. 24-72 год і 24-96 год)
для кожної моделі та кожної змінної. Результат - Excel-файл aggregate_errors.xlsx:
по одному аркушу на діапазон; на аркуші 4 блоки (температура, швидкість вітру, тиск,
напрямок вітру): таблиця ME / MAE / RMSE / Corr, довірчий інтервал RMSE, місце моделі
за RMSE та діаграма RMSE з довірчими інтервалами. Найкраще значення в кожному стовпці
виділено зеленим.

Вхід: файли <модель>_all.csv (результат prepare_dataset.py).

Як рахується (повний опис є на аркуші "Про розрахунок" у результаті):
  * береться усі рядки з завчасністю в діапазоні (включно з обома межами),
    всі станції та всі запуски разом ("сукупні" показники, а не середнє по крокам);
  * рядки без виміру (9999) та завчасність 0 відкидаються;
  * за замовчуванням порівнюються моделі на ОДНАКОВИХ рядках (спільна вибірка:
    рядок враховується, лише якщо він валідний для всіх моделей) - тоді різниця
    між моделями не залежить від того, де в якійсь моделі були пропуски;
  * напрямок вітру: різниця кутів у діапазоні (-180, 180], штиль (виміряна швидкість 0)
    виключається; Corr для напрямку не рахується;
  * довірчий інтервал RMSE (95%): bootstrap по запусках (перевибірка 24 запусків
    2000 разів) - бо результати для однієї дати прогнозу залежні між станціями.

Приклади:
  python aggregate_errors.py
  python aggregate_errors.py --ranges 24-72 24-96 6-48
  python aggregate_errors.py --models fengwu aurora pangu graph fourcastnetv2 ifs gfs

Потрібні пакети: pip install pandas numpy xlsxwriter
"""

import argparse
import glob
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xlsxwriter

MISSING = 9999
# ключ, назва, одиниця, колонка прогнозу, колонка виміру, циклічна?, чи рахувати Corr
VARS = [
    ("T2", "Температура повітря на 2 м", "°C", "T2", "T2_obs", False, True),
    ("WS10", "Швидкість вітру на 10 м", "м/с", "WS10", "WS10_obs", False, True),
    ("MSL", "Атмосферний тиск (приведений до рівня моря)", "гПа", "MSL", "MSL_obs", False, True),
    ("WDIR10", "Напрямок вітру на 10 м", "°", "WDIR10", "WDIR10_obs", True, False),
]
DISPLAY = {
    "fengwu": "FengWu", "aurora": "Aurora", "pangu": "Pangu-Weather",
    "panguweather": "Pangu-Weather", "graph": "GraphCast", "graphcast": "GraphCast",
    "fourcastnetv2": "FourCastNetV2", "ifs": "IFS (ECMWF)", "gfs": "GFS (NOAA)",
    "icon": "ICON (DWD)",
}
COLORS = {  # палітра Окабе-Іто, як у графіках
    "fengwu": "#0072B2", "aurora": "#D55E00", "pangu": "#009E73", "panguweather": "#009E73",
    "graph": "#CC79A7", "graphcast": "#CC79A7", "fourcastnetv2": "#E69F00",
    "ifs": "#56B4E9", "gfs": "#000000", "icon": "#999999",
}
FONT = "Arial"
KEYS = ["station", "datetime", "lead_h"]


# ── читання ───────────────────────────────────────────────────────────────────
def model_name(path):
    n = Path(path).name
    n = n[:-len("_all.csv")] if n.endswith("_all.csv") else Path(path).stem
    return n[:-4] if n.endswith("_csv") else n


def load(path):
    df = pd.read_csv(path)
    need = set(KEYS) | {v[3] for v in VARS} | {v[4] for v in VARS}
    miss = need - set(df.columns)
    if miss:
        sys.exit("ПОМИЛКА: у {} немає колонок {}".format(path, sorted(miss)))
    for v in VARS:
        df.loc[df[v[4]] == MISSING, v[4]] = np.nan
    df = df[df["lead_h"] > 0].copy()                   # початковий стан не враховується
    start = pd.to_datetime(df["datetime"]) - pd.to_timedelta(df["lead_h"], unit="h")
    df["run"] = start.dt.strftime("%Y-%m-%d %H:%M")    # час старту прогнозу
    return df


def circ_diff(p, o):
    d = (p - o + 180.0) % 360.0 - 180.0
    return np.where(d == -180.0, 180.0, d)


# ── розрахунок для однієї моделі / змінної ────────────────────────────────────
def compute(sel, fc, ob, circ, want_corr, boot, seed):
    p = sel[fc].to_numpy(float)
    o = sel[ob].to_numpy(float)
    err = circ_diff(p, o) if circ else p - o
    codes, uniq = pd.factorize(sel["run"].to_numpy())
    R = len(uniq)
    n_r = np.bincount(codes, minlength=R).astype(float)
    s_e = np.bincount(codes, weights=err, minlength=R)
    s_a = np.bincount(codes, weights=np.abs(err), minlength=R)
    s_q = np.bincount(codes, weights=err ** 2, minlength=R)
    N = n_r.sum()
    out = {"N": int(N), "ME": s_e.sum() / N, "MAE": s_a.sum() / N,
           "RMSE": float(np.sqrt(s_q.sum() / N)), "Corr": np.nan}
    if want_corr and p.std() > 0 and o.std() > 0:
        out["Corr"] = float(np.corrcoef(p, o)[0, 1])
    rng = np.random.default_rng(seed)                  # однакові перевибірки для всіх моделей
    idx = rng.integers(0, R, size=(boot, R))
    b = np.sqrt(s_q[idx].sum(axis=1) / n_r[idx].sum(axis=1))
    out["RMSE_lo"], out["RMSE_hi"] = [float(x) for x in np.percentile(b, [2.5, 97.5])]
    out["runs"] = R
    return out


def build(models, data, lo, hi, common, boot, seed):
    """results[var_key] = DataFrame (рядок на модель)."""
    win = {m: d[(d["lead_h"] >= lo) & (d["lead_h"] <= hi)].set_index(KEYS) for m, d in data.items()}
    results, notes = {}, []
    for key, title, unit, fc, ob, circ, corr in VARS:
        valid = {}
        for m, d in win.items():
            ok = d[fc].notna() & d[ob].notna()
            if circ:
                ok &= d["WS10_obs"] > 0                # штиль: напрямок не визначений
            valid[m] = d.index[ok]
        if common:
            idx = valid[models[0]]
            for m in models[1:]:
                idx = idx.intersection(valid[m])
            for m in models:
                if len(valid[m]) != len(idx):
                    notes.append("{}: у моделі {} відкинуто {} рядків, яких немає в інших моделей".format(
                        key, DISPLAY.get(m, m), len(valid[m]) - len(idx)))
            use = {m: idx for m in models}
        else:
            use = valid
        rows = []
        for m in models:
            sel = win[m].loc[use[m]].reset_index()
            if len(sel) == 0:
                continue
            r = compute(sel, fc, ob, circ, corr, boot, seed)
            r["model"] = m
            rows.append(r)
        results[key] = pd.DataFrame(rows)
    return results, notes


# ── Excel ─────────────────────────────────────────────────────────────────────
def write_workbook(path, windows, models, nwp, common, boot):
    wb = xlsxwriter.Workbook(path)
    F = lambda **k: wb.add_format(dict(font_name=FONT, **k))
    f_title = F(bold=True, font_size=14)
    f_sub = F(italic=True, font_color="#555555")
    f_head = F(bold=True, bg_color="#DDEBF7", border=1, align="center", valign="vcenter", text_wrap=True)
    f_txt = F(border=1)
    f_n = F(border=1, num_format="0")
    f_2 = F(border=1, num_format="0.00")
    f_3 = F(border=1, num_format="0.000")
    f_2b = F(border=1, num_format="0.00", bold=True, bg_color="#C6EFCE")
    f_3b = F(border=1, num_format="0.000", bold=True, bg_color="#C6EFCE")
    f_help = F(border=1, num_format="0.00", font_color="#999999")
    f_helph = F(italic=True, font_color="#999999", text_wrap=True, align="center", font_size=8)
    f_dash = F(border=1, align="center", font_color="#999999")

    for (lo, hi), (results, notes) in windows.items():
        sh = wb.add_worksheet("{}-{} год".format(lo, hi))
        sh.write(0, 0, "Сукупні похибки прогнозів, завчасність {}-{} год".format(lo, hi), f_title)
        sh.write(1, 0, "Найкраще значення в стовпці виділено зеленим (ME - найближче до нуля; "
                       "MAE, RMSE - найменше; Corr - найбільше). "
                       "ДІ - 95% довірчий інтервал RMSE.", f_sub)
        sh.set_column(0, 0, 18)
        sh.set_column(1, 1, 11)
        sh.set_column(2, 2, 8)
        sh.set_column(3, 9, 10)
        sh.set_column(10, 11, 9)
        row = 3
        for key, title, unit, fc, ob, circ, corr in VARS:
            df = results.get(key)
            if df is None or df.empty:
                continue
            df = df.copy()
            df["rank"] = df["RMSE"].rank(method="min").astype(int)
            n_m = len(df)
            sh.write(row, 0, "{} ({})".format(title, unit), F(bold=True, font_size=12))
            hdr = row + 1
            heads = ["Модель", "Тип", "N", "ME", "MAE", "RMSE", "RMSE ДІ нижн.",
                     "RMSE ДІ верх.", "Corr", "Місце за RMSE"]
            for c, h in enumerate(heads):
                sh.write(hdr, c, h, f_head)
            sh.write(hdr, 10, "допоміжне: ДІ вгору", f_helph)
            sh.write(hdr, 11, "допоміжне: ДІ вниз", f_helph)
            sh.set_row(hdr, 30)
            best = {"ME": df["ME"].abs().idxmin(), "MAE": df["MAE"].idxmin(), "RMSE": df["RMSE"].idxmin()}
            if corr and df["Corr"].notna().any():
                best["Corr"] = df["Corr"].idxmax()
            for i, (ix, r) in enumerate(df.iterrows()):
                rr = hdr + 1 + i
                m = r["model"]
                sh.write(rr, 0, DISPLAY.get(m, m), f_txt)
                sh.write(rr, 1, "чисельна" if m in nwp else "ШІ", f_txt)
                sh.write_number(rr, 2, r["N"], f_n)
                sh.write_number(rr, 3, r["ME"], f_2b if ix == best["ME"] else f_2)
                sh.write_number(rr, 4, r["MAE"], f_2b if ix == best["MAE"] else f_2)
                sh.write_number(rr, 5, r["RMSE"], f_2b if ix == best["RMSE"] else f_2)
                sh.write_number(rr, 6, r["RMSE_lo"], f_2)
                sh.write_number(rr, 7, r["RMSE_hi"], f_2)
                if corr and pd.notna(r["Corr"]):
                    sh.write_number(rr, 8, r["Corr"], f_3b if ix == best.get("Corr") else f_3)
                else:
                    sh.write(rr, 8, "—", f_dash)
                sh.write_number(rr, 9, r["rank"], f_n)
                sh.write_number(rr, 10, r["RMSE_hi"] - r["RMSE"], f_help)
                sh.write_number(rr, 11, r["RMSE"] - r["RMSE_lo"], f_help)
            r0, r1 = hdr + 1, hdr + n_m
            ch = wb.add_chart({"type": "column"})
            ch.add_series({
                "name": "RMSE",
                "categories": ["{}-{} год".format(lo, hi), r0, 0, r1, 0],
                "values": ["{}-{} год".format(lo, hi), r0, 5, r1, 5],
                "points": [{"fill": {"color": COLORS.get(m, "#7F7F7F")}} for m in df["model"]],
                "y_error_bars": {"type": "custom",
                                 "plus_values": ["{}-{} год".format(lo, hi), r0, 10, r1, 10],
                                 "minus_values": ["{}-{} год".format(lo, hi), r0, 11, r1, 11],
                                 "line": {"color": "#333333", "width": 1.25}},
                "data_labels": {"value": True, "num_format": "0.00",
                                "font": {"name": FONT, "size": 8}},
                "gap": 60,
            })
            ch.set_title({"name": "RMSE, {}: {}".format(unit, title),
                          "name_font": {"name": FONT, "size": 10, "bold": True}})
            ch.set_legend({"none": True})
            ch.set_y_axis({"min": 0, "num_font": {"name": FONT, "size": 9},
                           "major_gridlines": {"visible": True, "line": {"color": "#E0E0E0"}}})
            ch.set_x_axis({"num_font": {"name": FONT, "size": 8}})
            ch.set_size({"width": 560, "height": 300})
            sh.insert_chart(row, 12, ch)
            row += 19
        for n in notes:
            sh.write(row, 0, "Примітка: " + n, f_sub)
            row += 1

    # аркуш з описом методики
    ab = wb.add_worksheet("Про розрахунок")
    ab.set_column(0, 0, 120)
    f_w = F(text_wrap=True, valign="top")
    lines = [
        ("Сукупні похибки прогнозів за діапазон завчасності", f_title),
        ("Показники (P - прогноз, O - вимір): ME = середнє(P - O); MAE = середнє(|P - O|); "
         "RMSE = корінь із середнього (P - O)^2; Corr = коефіцієнт кореляції Пірсона між P і O.", f_w),
        ("«Сукупні» означає, що всі рядки з завчасністю в діапазоні (обидві межі включно), всіх станцій "
         "і всіх запусків об'єднуються в одну вибірку і показники рахуються за нею один раз. "
         "Це не те саме, що середнє значення показників по окремих завчасностях.", f_w),
        ("Рядки без виміру (9999) та завчасність 0 (початковий стан) у розрахунок не беруться.", f_w),
        ("Спільна вибірка: " + ("увімкнена. Рядок враховується лише тоді, коли він валідний для всіх моделей, "
         "тому моделі порівнюються на однакових даних (стовпець N однаковий)." if common else
         "вимкнена. Кожна модель рахується за своїми валідними рядками (стовпець N може відрізнятися)."), f_w),
        ("Напрямок вітру: різниця кутів приводиться до діапазону (-180°, 180°], тому 359° і 1° дають 2°. "
         "Випадки штилю (виміряна швидкість 0) виключаються. Corr для напрямку не рахується.", f_w),
        ("Довірчий інтервал RMSE (95%): bootstrap по запусках. Кожен запуск прогнозу (дата старту) "
         "вибирається з поверненням ({} разів), і для кожної перевибірки рахується RMSE; межі інтервалу - "
         "2.5% та 97.5% цих значень. Запуски перевибираються цілими, бо станції в межах одного запуску залежні. "
         "Якщо інтервали двох моделей сильно перекриваються, різницю між ними не можна вважати надійною.".format(boot), f_w),
        ("Місце за RMSE: 1 - найменша RMSE серед моделей у цьому блоці.", f_w),
        ("Кореляція рахується за змішаною вибіркою всіх станцій і термінів доби, тому вона висока для всіх "
         "моделей (близько 0.9-0.99) і слабо розрізняє їх. Для порівняння моделей надійніше дивитися на RMSE.", f_w),
    ]
    for i, (t, f) in enumerate(lines):
        ab.write(i, 0, t, f)
    wb.close()


def parse_range(s):
    try:
        lo, hi = s.split("-")
        lo, hi = int(lo), int(hi)
    except ValueError:
        sys.exit("ПОМИЛКА: діапазон має вигляд 24-72, а не {!r}".format(s))
    if lo > hi:
        sys.exit("ПОМИЛКА: у діапазоні {} початок більший за кінець".format(s))
    return lo, hi


def main():
    ap = argparse.ArgumentParser(description="Сукупні похибки за діапазон завчасності -> Excel")
    ap.add_argument("--files", nargs="+", default=None,
                    help="файли *_all.csv (за замовч. усі *_all.csv у поточній папці)")
    ap.add_argument("--ranges", nargs="+", default=["24-72", "24-96"],
                    help="діапазони завчасності, год (за замовч. 24-72 24-96)")
    ap.add_argument("--models", nargs="+", default=None,
                    help="моделі та їх порядок у таблицях (за замовч. алфавіт, чисельні в кінці)")
    ap.add_argument("--nwp", nargs="+", default=["ifs", "gfs", "icon"], help="чисельні моделі")
    ap.add_argument("--no-common", action="store_true",
                    help="не обмежуватись спільною вибіркою рядків")
    ap.add_argument("--boot", type=int, default=2000, help="кількість bootstrap-перевибірок")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--output", default="aggregate_errors.xlsx")
    args = ap.parse_args()

    files = args.files or sorted(glob.glob("*_all.csv"))
    if not files:
        sys.exit("Не знайдено жодного *_all.csv. Вкажіть файли через --files.")
    data = {model_name(f): load(f) for f in files}
    avail = sorted(data, key=lambda m: (m in args.nwp, m))
    models = args.models or avail
    unknown = [m for m in models if m not in data]
    if unknown:
        sys.exit("Немає файлів для моделей: {}. Доступні: {}".format(", ".join(unknown), ", ".join(avail)))
    print("Моделі: {}".format(", ".join(models)))

    windows = {}
    for r in args.ranges:
        lo, hi = parse_range(r)
        res, notes = build(models, {m: data[m] for m in models}, lo, hi,
                           not args.no_common, args.boot, args.seed)
        windows[(lo, hi)] = (res, notes)
        t = res["T2"]
        print("  {}-{} год: N(T2) = {}, запусків = {}".format(
            lo, hi, int(t["N"].iloc[0]) if len(t) else 0, int(t["runs"].iloc[0]) if len(t) else 0))
        for n in notes:
            print("    ! " + n)
    write_workbook(args.output, windows, models, set(args.nwp), not args.no_common, args.boot)
    print("Збережено: {}".format(args.output))


if __name__ == "__main__":
    main()
