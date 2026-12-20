#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Вибірка прогнозів GFS / IFS (ICON - див. нижче) у точках метеостанцій.

Для кожної моделі створюється папка (gfs/, ifs/), у ній 24 файли:
  <model>_YYYYMM02.csv  та  <model>_YYYYMM16.csv  (12 місяців 2025 року).

Формат рядка (як у зразку fengwu_20250102.csv):
  station,lat,lon,forecast,datetime,u10,v10,T2,WS10,WDIR10,MSL
  forecast - час старту прогнозу (UTC), datetime - термін, на який пораховано.
  T2 - °C, MSL - гПа, вітер - м/с, WDIR10 - метеорологічний напрямок (звідки дме).

Інтерполяція нульового порядку = найближчий вузол сітки (nearest neighbour).

Джерела (публічні, без реєстрації):
  GFS 0.25  : AWS  noaa-gfs-bdp-pds
  IFS 0.25  : AWS  ecmwf-forecasts (ECMWF Open Data)
Завантажуються лише 4 потрібні поля (HTTP Range по .idx / .index файлах).
"""
import argparse
import json
import math
import os
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta

import requests
from eccodes import (codes_get, codes_grib_find_nearest,
                     codes_grib_new_from_file, codes_release)

# ----------------------------- НАЛАШТУВАННЯ ---------------------------------
YEAR = 2025
DAYS = (2, 16)            # числа місяця
MAX_LEAD = 240            # години
STEP = 6                  # години
# Старт прогнозу: 00 UTC того ж дня (2-го і 16-го), кроки 0..240 год (41 рядок на станцію)
INIT_HOUR = 0
WORKERS = 8
# ----------------------------------------------------------------------------

GFS_URL = ("https://noaa-gfs-bdp-pds.s3.amazonaws.com/gfs.{d}/{h}/atmos/"
           "gfs.t{h}z.pgrb2.0p25.f{f:03d}")
IFS_URL = ("https://ecmwf-forecasts.s3.eu-central-1.amazonaws.com/{d}/{h}z/"
           "ifs/0p25/oper/{d}{h}0000-{f}h-oper-fc")

GFS_WANTED = {("UGRD", "10 m above ground"), ("VGRD", "10 m above ground"),
              ("TMP", "2 m above ground"), ("PRMSL", "mean sea level")}
IFS_WANTED = {"10u", "10v", "2t", "msl"}
NAMES = {"10u": "u10", "10v": "v10", "2t": "t2", "msl": "msl", "prmsl": "msl"}

session = requests.Session()


def http(url, headers=None, tries=5):
    for i in range(tries):
        try:
            r = session.get(url, headers=headers, timeout=120)
            if r.status_code in (200, 206):
                return r.content
            if r.status_code in (403, 404):
                raise FileNotFoundError(f"{r.status_code} {url}")
        except FileNotFoundError:
            raise
        except requests.RequestException:
            pass
        time.sleep(2 * (i + 1))
    raise RuntimeError(f"Не вдалося завантажити: {url}")


def rng(url, start, length):
    end = "" if length is None else start + length - 1
    return http(url, {"Range": f"bytes={start}-{end}"})


def fetch_gfs(init, lead):
    url = GFS_URL.format(d=init.strftime("%Y%m%d"), h=init.strftime("%H"), f=lead)
    idx = http(url + ".idx").decode().strip().splitlines()
    offs = [int(l.split(":")[1]) for l in idx]
    out = b""
    for i, l in enumerate(idx):
        p = l.split(":")
        if (p[3], p[4]) in GFS_WANTED:
            ln = offs[i + 1] - offs[i] if i + 1 < len(idx) else None
            out += rng(url, offs[i], ln)
    return out


def fetch_ifs(init, lead):
    url = IFS_URL.format(d=init.strftime("%Y%m%d"), h=init.strftime("%H"), f=lead)
    idx = http(url + ".index").decode().strip().splitlines()
    out = b""
    for l in idx:
        j = json.loads(l)
        if j.get("param") in IFS_WANTED and j.get("levtype") == "sfc":
            out += rng(url + ".grib2", j["_offset"], j["_length"])
    return out


def fetch_icon(init, lead):
    raise NotImplementedError(
        "ICON: DWD зберігає лише ~24 год. даних і дає максимум 180 год. "
        "Потрібне джерело архіву - див. повідомлення в чаті.")


FETCH = {"gfs": fetch_gfs, "ifs": fetch_ifs, "icon": fetch_icon}


def extract(blob, stations):
    """-> {station: {u10,v10,t2,msl}} (найближчий вузол сітки)."""
    res = {s[0]: {} for s in stations}
    with tempfile.NamedTemporaryFile(suffix=".grib") as tmp:
        tmp.write(blob)
        tmp.flush()
        with open(tmp.name, "rb") as f:
            while True:
                gid = codes_grib_new_from_file(f)
                if gid is None:
                    break
                key = NAMES.get(codes_get(gid, "shortName"))
                if key:
                    for name, lat, lon in stations:
                        near = codes_grib_find_nearest(gid, lat, lon)[0]
                        res[name][key] = near["value"]
                codes_release(gid)
    return res


def wind(u, v):
    ws = math.hypot(u, v)
    wd = (270.0 - math.degrees(math.atan2(v, u))) % 360.0
    return ws, wd


def read_stations(path):
    st = []
    with open(path, encoding="utf-8-sig") as f:
        for line in f:
            line = line.strip()
            if line:
                lat, lon, name = [x.strip() for x in line.split(",")]
                st.append((name, float(lat), float(lon)))
    return sorted(st)          # за назвою, як у зразку


def do_lead(model, init, lead, stations):
    for attempt in range(3):
        try:
            return lead, extract(FETCH[model](init, lead), stations)
        except FileNotFoundError:
            raise
        except Exception as e:  # noqa
            err = e
            time.sleep(3)
    raise err


def run_one(model, day, month, stations, outdir):
    out = os.path.join(outdir, f"{model}_{YEAR}{month:02d}{day:02d}.csv")
    if os.path.exists(out):
        print("пропуск (вже є):", out)
        return
    init = datetime(YEAR, month, day, INIT_HOUR)
    leads = list(range(0, MAX_LEAD + 1, STEP))

    print(f"{model} {init:%Y-%m-%d %H}Z : {len(leads)} кроків ...", flush=True)
    with ThreadPoolExecutor(WORKERS) as ex:
        results = dict(ex.map(lambda L: do_lead(model, init, L, stations), leads))

    tmp = out + ".part"
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        f.write("station,lat,lon,forecast,datetime,u10,v10,T2,WS10,WDIR10,MSL\n")
        for name, lat, lon in stations:
            for L in leads:
                r = results[L][name]
                u, v = r["u10"], r["v10"]
                ws, wd = wind(u, v)
                valid = init + timedelta(hours=L)
                f.write(f"{name},{lat:.3f},{lon:.3f},{init:%Y-%m-%d %H:%M},"
                        f"{valid:%Y-%m-%d %H:%M},{u:.3f},{v:.3f},"
                        f"{r['t2'] - 273.15:.2f},{ws:.3f},{wd:.1f},"
                        f"{r['msl'] / 100.0:.2f}\n")
    os.replace(tmp, out)
    print("записано:", out, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stations", default="stations_ukr.dat")
    ap.add_argument("--models", nargs="+", default=["gfs", "ifs"],
                    choices=["gfs", "ifs", "icon"])
    ap.add_argument("--out", default=".")
    ap.add_argument("--months", nargs="+", type=int, default=list(range(1, 13)))
    a = ap.parse_args()

    stations = read_stations(a.stations)
    print(f"Станцій: {len(stations)}")
    for model in a.models:
        d = os.path.join(a.out, model)
        os.makedirs(d, exist_ok=True)
        for m in a.months:
            for day in DAYS:
                try:
                    run_one(model, day, m, stations, d)
                except FileNotFoundError as e:
                    print(f"!! немає даних: {e}", file=sys.stderr)
                except NotImplementedError as e:
                    print(f"!! {e}", file=sys.stderr)
                    break


if __name__ == "__main__":
    main()
