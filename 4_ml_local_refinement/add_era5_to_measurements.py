#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
add_era5_to_measurements.py

Додає до таблиці вимірів метеопосту (xlsx) поруч, праворуч від наміряних даних,
значення ERA5 і/або аналізу IFS для того самого моменту часу.

Вхід:
  * xlsx із вимірами (аркуш із колонками: Дата, Час, Хмарність, Вітер °,
    Швидкість вітру м/с, Темп. повітря °C; час - ЛОКАЛЬНИЙ, Київ);
  * era5_bila_tserkva.csv (результат get_era5.py, час UTC).

Що робить:
  1) переводить локальний час спостережень у UTC (з урахуванням літнього часу);
  2) до кожного спостереження додає ERA5 за тим самим UTC-часом;
  3) пише результат у НОВИЙ файл (оригінал не змінюється) - нові колонки праворуч:
        Час UTC | ERA5 T2, °C | ERA5 швидкість вітру, м/с | ERA5 напрямок вітру, ° |
        ERA5 тиск на рівні моря, гПа | ERA5 u10 | ERA5 v10
  4) виводить у термінал швидку перевірку: ME, MAE, RMSE ERA5 відносно вимірів
     (для температури й швидкості вітру), і перевіряє, чи правильно вгадано
     часовий пояс (RMSE при зсуві часу -3, 0, +3 год).

Приклад:
  python add_era5_to_measurements.py
  python add_era5_to_measurements.py --input Bila_Tserkva_Meteopost_17_21.xlsx \\
      --era5 era5_bila_tserkva.csv --output Bila_Tserkva_17_21_ERA5.xlsx
  python add_era5_to_measurements.py --source ERA5=era5_openmeteo.csv \\
      --source "IFS аналіз"=ifs_analysis_openmeteo.csv --output Bila_Tserkva_17_21_ERA5_IFS.xlsx
  python add_era5_to_measurements.py --time-is-utc     # якщо час у файлі вже UTC

Потрібні пакети: pip install pandas numpy openpyxl
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from openpyxl import load_workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

SRC_COLS = [
    ("темп. повітря, °C", "T2"),
    ("швидкість вітру, м/с", "WS10"),
    ("напрямок вітру, °", "WDIR10"),
    ("тиск на рівні моря, гПа", "MSL"),
    ("u10, м/с", "u10"),
    ("v10, м/с", "v10"),
]


def read_obs(path, sheet):
    raw = pd.read_excel(path, sheet_name=sheet)

    def pick(*starts):
        for c in raw.columns:
            if any(str(c).strip().lower().startswith(s) for s in starts):
                return c
        return None

    c_date, c_time = pick("дата"), pick("час")
    c_dir, c_spd = pick("вітер"), pick("швидкість")
    c_t = pick("темп")
    if None in (c_date, c_time, c_dir, c_spd, c_t):
        # запасний варіант: перші шість колонок - Дата, Час, Хмарність, Вітер, Швидкість, Темп.
        raw = raw.iloc[:, :6].copy()
        raw.columns = ["date", "time", "cloud", "wdir", "wspd", "T"]
        c_date, c_time, c_dir, c_spd, c_t = "date", "time", "wdir", "wspd", "T"
    df = pd.DataFrame({"date": raw[c_date], "time": raw[c_time], "wdir": raw[c_dir],
                       "wspd": raw[c_spd], "T": raw[c_t]})
    df["date"] = pd.to_datetime(df["date"]).dt.normalize()
    t = df["time"].astype(str).str.extract(r"(\d{1,2}):(\d{2})").astype(float)
    df["local"] = df["date"] + pd.to_timedelta(t[0], unit="h") + pd.to_timedelta(t[1], unit="m")
    return df


def to_utc(local, tz):
    if tz == "UTC":
        return local
    loc = local.dt.tz_localize("Europe/Kyiv", ambiguous="NaT", nonexistent="NaT")
    return loc.dt.tz_convert("UTC").dt.tz_localize(None)


def stats(a, b):
    m = a.notna() & b.notna()
    d = (a[m] - b[m]).to_numpy(float)
    if len(d) == 0:
        return None
    return len(d), d.mean(), np.abs(d).mean(), np.sqrt((d ** 2).mean())


def main():
    ap = argparse.ArgumentParser(description="Додати ERA5 до вимірів станції")
    ap.add_argument("--input", default="Bila_Tserkva_Meteopost_17_21.xlsx")
    ap.add_argument("--sheet", default=0, help="аркуш із даними (номер або назва; за замовч. перший)")
    ap.add_argument("--era5", default="era5_bila_tserkva.csv",
                    help="CSV з ERA5 (використовується, якщо не задано --source)")
    ap.add_argument("--source", action="append", default=None, metavar="НАЗВА=ФАЙЛ",
                    help="джерело для додавання, можна кілька разів: "
                         "--source ERA5=era5_openmeteo.csv --source \"IFS аналіз\"=ifs_analysis_openmeteo.csv")
    ap.add_argument("--output", default="Bila_Tserkva_17_21_ERA5.xlsx")
    ap.add_argument("--time-is-utc", action="store_true",
                    help="час у файлі вже UTC (за замовч. - місцевий київський)")
    a = ap.parse_args()

    sheet = a.sheet
    try:
        sheet = int(sheet)
    except (TypeError, ValueError):
        pass

    obs = read_obs(a.input, sheet)
    tz = "UTC" if a.time_is_utc else "local"
    obs["utc"] = to_utc(obs["local"], tz)
    nat = int(obs["utc"].isna().sum())
    if nat:
        print("Увага: {} спостережень припадають на перехід на літній/зимовий час - "
              "для них значення моделей не додано.".format(nat))

    # джерела: [(назва, файл)]
    sources = []
    if a.source:
        for item in a.source:
            if "=" not in item:
                sys.exit("--source має бути у форматі НАЗВА=ФАЙЛ, а не '{}'".format(item))
            label, path = item.split("=", 1)
            sources.append((label.strip(), path.strip()))
    else:
        sources.append(("ERA5", a.era5))

    eras, merged = {}, obs.copy()
    for label, path in sources:
        e = pd.read_csv(path)
        e["datetime_utc"] = pd.to_datetime(e["datetime_utc"])
        e = e.drop_duplicates("datetime_utc").set_index("datetime_utc")
        eras[label] = e
        cols = e[["T2", "WS10", "WDIR10", "MSL", "u10", "v10"]].add_prefix(label + "|")
        merged = merged.join(cols, on="utc")
        n_ok = int(merged[label + "|T2"].notna().sum())
        print("{}: спостережень {}, зі значенням моделі {}".format(label, len(obs), n_ok))
        if n_ok == 0:
            sys.exit("{}: жодного збігу за часом - перевірте роки у файлі та параметр --time-is-utc.".format(label))

        print("  {} мінус вимір (контроль):".format(label))
        for name, p, o in (("температура, °C", "T2", "T"), ("швидкість вітру, м/с", "WS10", "wspd")):
            st = stats(merged[label + "|" + p], merged[o])
            if st:
                print("    {:22s} N={}, ME={:+.2f}, MAE={:.2f}, RMSE={:.2f}".format(name, st[0], st[1], st[2], st[3]))
        line = []
        for sh in (-3, 0, 3):
            t = obs["utc"] + pd.Timedelta(hours=sh)
            j = obs.assign(u2=t).join(e["T2"].rename("e"), on="u2")
            st = stats(j["e"], j["T"])
            if st:
                line.append("зсув {:+d} год: RMSE={:.2f}".format(sh, st[3]))
        print("  перевірка часу (RMSE температури): " + "; ".join(line))
        print("  (найменший RMSE має бути при зсуві 0; інакше невірно вгадано часовий пояс)")

    # ── запис у xlsx: оригінал + нові колонки праворуч ──────────────────────
    wb = load_workbook(a.input)
    ws = wb[wb.sheetnames[0]] if isinstance(sheet, int) else wb[sheet]
    ncol0 = 6
    head_fill = PatternFill("solid", fgColor="DDEBF7")

    def put_header(col, title):
        c = ws.cell(row=1, column=col, value=title)
        c.font = Font(bold=True)
        c.fill = head_fill
        c.alignment = Alignment(wrap_text=True, horizontal="center", vertical="center")
        ws.column_dimensions[get_column_letter(col)].width = 17

    col = ncol0 + 1
    put_header(col, "Час UTC")
    for i in range(len(merged)):
        v = merged["utc"].iloc[i]
        if pd.notna(v):
            ws.cell(row=2 + i, column=col, value=v.to_pydatetime()).number_format = "YYYY-MM-DD HH:MM"
    col += 1
    for label, _ in sources:
        for title, key in SRC_COLS:
            put_header(col, "{} {}".format(label, title))
            vals = merged[label + "|" + key]
            for i in range(len(merged)):
                v = vals.iloc[i]
                if pd.notna(v):
                    ws.cell(row=2 + i, column=col, value=round(float(v), 1 if key == "WDIR10" else 2))
            col += 1
    ws.row_dimensions[1].height = 45

    note_name = "Про ERA5"
    if note_name in wb.sheetnames:
        del wb[note_name]
    nt = wb.create_sheet(note_name)
    lines = [
        ("Параметр", "Інформація"),
        ("Джерело", "; ".join("{} ({})".format(l, p) for l, p in sources)),
        ("Просторова сітка", "береться найближчий вузол сітки до станції (інтерполяція 0-го порядку); ERA5 - 0,25°, IFS через Open-Meteo - 9 км"),
        ("Час", "Спостереження переведено з місцевого (Київ) часу в UTC; значення моделей взято за тим самим UTC-часом"),
        ("Змінні", "темп. на 2 м (°C), швидкість і напрямок вітру на 10 м, тиск на рівні моря (гПа)"),
        ("Напрямок вітру", "метеорологічний, звідки дме вітер; з u10 і v10: (270 - atan2(v,u)) mod 360"),
        ("Різниця в природі даних", "виміри - точкові, ERA5 - осереднення по клітинці ~25 км; швидкість вітру "
                                   "у вимірах округлена до цілих м/с, напрямок - до румбів"),
    ]
    for r, (k, v) in enumerate(lines, 1):
        nt.cell(row=r, column=1, value=k).font = Font(bold=(r == 1))
        nt.cell(row=r, column=2, value=v).font = Font(bold=(r == 1))
    nt.column_dimensions["A"].width = 26
    nt.column_dimensions["B"].width = 110
    wb.save(a.output)
    print("Збережено:", a.output)


if __name__ == "__main__":
    main()
