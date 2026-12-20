# Використання технологій штучного інтелекту для метеорологічного прогнозування в умовах України

Програмний код до дослідницької роботи МАН (Кіра Халченкова, Біла Церква, 2026).

У репозиторії зібрано скрипти мовою Python, якими:

1. отримано прогнози ШІ-моделей (FengWu, Aurora, Pangu-Weather, GraphCast, FourCastNetV2) і чисельних моделей (ECMWF IFS, NOAA GFS) у точках метеостанцій;
2. отримано виміри метеостанцій;
3. пораховано статистичні показники точності прогнозів (ME, MAE, RMSE, коефіцієнт кореляції) і побудовано таблиці та графіки;
4. виконано локальне уточнення прогнозу методом машинного навчання (нейронна мережа на PyTorch, дані ERA5);
5. створено прототип сайту з оперативним прогнозом для м. Біла Церква: https://kkhalchenkova.github.io/KH-weather/

Великі файли даних (GRIB, CSV з прогнозами, Excel з результатами) у репозиторій не включено.

## Встановлення

Потрібен Python 3.10 або новіший.

```bash
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

## Структура

| Папка | Що там |
|---|---|
| `data/` | список метеостанцій (`stations_ukr.dat`: широта, довгота, код) і точка для сайту |
| `1_forecasts/` | отримання прогнозів і вибірка значень у точках станцій |
| `2_observations/` | завантаження вимірів метеостанцій |
| `3_verification/` | підготовка даних, розрахунок похибок, таблиці, графіки, Excel |
| `4_ml_local_refinement/` | ERA5, об'єднання з вимірами, навчання нейронної мережі |
| `5_website/` | сайт «Прогноз від Білки» і скрипт автоматичного оновлення |

Кожен скрипт має на початку опис і приклади запуску. Довідка по параметрах: `python <скрипт>.py --help`.

## Порядок обробки даних

### 1. Прогнози

Прогнози ШІ-моделей розраховувались на орендованій відеокарті (GPU) за допомогою інтерфейсу [ai-models](https://github.com/ecmwf-lab/ai-models) (ECMWF), на 240 год з кроком 6 год, старт 00 UTC 2-го і 16-го числа кожного місяця 2025 року (24 запуски).

| Скрипт | Призначення |
|---|---|
| `extract_stations.py` | з глобальних GRIB-файлів ШІ-моделей вибирає значення в найближчому до станції вузлі сітки → CSV |
| `get_forecasts.py` | завантажує прогнози GFS та IFS з відкритих архівів (AWS) для тих самих дат і точок |

```bash
python 1_forecasts/extract_stations.py --input data_global --output data_stations --stations data/stations_ukr.dat
```

### 2. Виміри

| Скрипт | Призначення |
|---|---|
| `weatherGPT.py` | погодинні виміри станцій за списком з бази Meteostat |
| `get_obs_meteostat.py` | виміри однієї станції за кілька років (для машинного навчання) |
| `obs_csv_to_xlsx.py` | перетворює виміри з Meteostat у таблицю Excel (місцевий час, м/с) |
| `list_ua_stations.py` | перелік станцій України в Meteostat і повнота їхніх даних |

### 3. Оцінка точності

Запускаються по черзі з папки, де лежать CSV-прогнози моделей:

| Скрипт | Призначення |
|---|---|
| `prepare_dataset.py` | рахує завчасність, склеює файли моделі й додає до кожного прогнозу вимір станції |
| `compute_errors.py` | ME, MAE, RMSE, Corr залежно від завчасності (напрямок вітру - з урахуванням циклічності) |
| `make_summary_tables.py` | зведені таблиці за змінними (температура, тиск, швидкість і напрямок вітру) |
| `plot_errors.py` | графіки похибок (PNG/PDF) |
| `make_excel.py` | Excel з редагованими діаграмами |
| `aggregate_errors.py` | сукупні похибки за 24–72 і 24–96 год з довірчими інтервалами та місцями моделей |
| `station_forecasts_excel.py` | графіки «прогноз проти вимірів» для окремого запуску по кожній станції |

### 4. Машинне навчання (локальне уточнення)

| Скрипт | Призначення |
|---|---|
| `get_era5_fast.py` | реаналіз ERA5 у найближчому вузлі сітки (через Open-Meteo) |
| `add_era5_to_measurements.py` | додає ERA5 до таблиці вимірів (з переведенням місцевого часу в UTC) |
| `train_local_refinement.py` | навчає нейронну мережу поправок до температури, швидкості й напрямку вітру; порівнює навчання на різних роках |

Приклад для Одеси (навчання 2017 і 2021 рр., перевірка 2025 р.):

```bash
python 2_observations/get_obs_meteostat.py --station UKOO --years 2017 2021 2025 --out odesa_obs.csv
python 4_ml_local_refinement/get_era5_fast.py --lat 46.433 --lon 30.767 --years 2017 2021 2025 --out era5_odesa.csv
python 2_observations/obs_csv_to_xlsx.py --input odesa_obs.csv --years 2017 2021 --output Odesa_17_21.xlsx
python 2_observations/obs_csv_to_xlsx.py --input odesa_obs.csv --years 2025 --output Odesa_25.xlsx
python 4_ml_local_refinement/add_era5_to_measurements.py --input Odesa_17_21.xlsx --era5 era5_odesa.csv --output Odesa_17_21_ERA5.xlsx
python 4_ml_local_refinement/add_era5_to_measurements.py --input Odesa_25.xlsx --era5 era5_odesa.csv --output Odesa_25_ERA5.xlsx
python 4_ml_local_refinement/train_local_refinement.py --input Odesa_17_21_ERA5.xlsx --test-input Odesa_25_ERA5.xlsx --compare --outdir ml_results_odesa
```

### 5. Сайт

| Файл | Призначення |
|---|---|
| `getMeteo_v3.py` | прогнози глобальних моделей (ECMWF IFS, ICON, GFS, GEM, UKMO) з Open-Meteo → `forecast.csv` |
| `index.html`, `logo.svg` | сторінка сайту: графіки, таблиці, опади, анімація погоди над білкою |
| `update-forecast.yml` | розклад GitHub Actions: двічі на добу оновлює прогноз і публікує сайт |

## Джерела даних

- Прогнози ШІ-моделей: [ai-models](https://github.com/ecmwf-lab/ai-models), ECMWF
- ECMWF Open Data: https://www.ecmwf.int/en/forecasts/datasets/open-data
- NOAA GFS: https://registry.opendata.aws/noaa-gfs-bdp-pds/
- Виміри метеостанцій: [Meteostat](https://meteostat.net)
- ERA5 (Hersbach et al., 2020) через [Open-Meteo](https://open-meteo.com/)
- Оперативні прогнози для сайту: [Weather data by Open-Meteo.com](https://open-meteo.com/)
## Авторство

Автор проєкту та програмного коду: Кіра Халченкова (Білоцерківське територіальне відділення МАН України, 2026).

Скрипти створено за допомогою ШІ-асистента Claude (Anthropic) за моїми завданнями та під моїм керівництвом. Постановку задач, вибір методів, перевірку роботи програм і використання їх у дослідженні виконано мною.
## Ліцензія

MIT, див. файл `LICENSE`.
