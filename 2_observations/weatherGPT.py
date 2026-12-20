import argparse
from datetime import datetime
import pandas as pd
from meteostat import Hourly, Stations


def parse_date(date_str):
    """
    Формат: YYYYMMDDHH
    """
    return datetime.strptime(date_str, "%Y%m%d%H")


def load_station_list(file_path):
    """
    Читає файл і бере ОСТАННЮ колонку (назва станції)
    """
    stations = []
    with open(file_path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            parts = line.split()
            stations.append(parts[-1].strip())
    return stations


import re

def find_station_id(station_code, stations_df):
    code = station_code.strip()

    # --- ICAO ---
    match = stations_df[
        stations_df['icao'].fillna('').str.upper() == code.upper()
    ]
    if not match.empty:
        return match.index[0]

    # --- WMO ---
    # Витягуємо цифри (WMO27611 → 27611)
    digits = re.findall(r'\d+', code)

    if digits:
        wmo_code = int(digits[0])

        print(f"Testing WMO: {wmo_code}")  # дебаг

        wmo_numeric = pd.to_numeric(stations_df['wmo'], errors='coerce')
        match = stations_df[wmo_numeric == wmo_code]

        if not match.empty:
            print(f"FOUND WMO: {wmo_code}")
            return match.index[0]

    return None


def fetch_station_data(station_code, start, end, stations_df):
    station_id = find_station_id(station_code, stations_df)

    if station_id is None:
        print(f"[WARN] Station not found: {station_code}")
        return pd.DataFrame()

    try:
        data = Hourly(station_id, start, end).fetch()
        data = data[["temp", "wspd", "wdir","pres"]].dropna()

        data = data.reset_index()
        data["station_name"] = station_code

        return data

    except Exception as e:
        print(f"[ERROR] {station_code}: {e}")
        return pd.DataFrame()


def main():
    parser = argparse.ArgumentParser(description="Weather data extractor")

    parser.add_argument("--start_date", required=True, help="YYYYMMDDHH")
    parser.add_argument("--end_date", required=True, help="YYYYMMDDHH")
    parser.add_argument("--input", required=True, help="Station list file")
    parser.add_argument("--output", default="output.csv", help="Output CSV")

    args = parser.parse_args()

    start = parse_date(args.start_date)
    end = parse_date(args.end_date)

    print(f"Period: {start} → {end}")

    station_codes = load_station_list(args.input)
    print(f"Stations loaded: {len(station_codes)}")

    # Завантажуємо всі станції один раз (важливо для швидкості)
    stations_df = Stations().fetch()

    all_data = []

    for code in station_codes:
        print(f"Processing: {code}")
        df = fetch_station_data(code, start, end, stations_df)

        if not df.empty:
            all_data.append(df)

    if not all_data:
        print("No data collected")
        return

    result = pd.concat(all_data)

    # Формат колонок
    result = result.rename(columns={
        "time": "time",
        "temp": "temp",
        "wspd": "wspd",
        "wdir": "wdir",
        "pres": "pres"
    })

    result = result[["station_name", "time", "temp", "wspd", "wdir", "pres"]]

    result.to_csv(args.output, index=False)

    print(f"Saved to {args.output}")


if __name__ == "__main__":
    main()
