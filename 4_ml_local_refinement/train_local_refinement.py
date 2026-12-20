#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
train_local_refinement.py

Машинне навчання (PyTorch) для ЛОКАЛЬНОГО УТОЧНЕННЯ метеорологічних величин у Білій Церкві.

ОДНА нейромережа враховує ВСІ фактори одночасно:
  ВХІД  : час (година доби і день року), швидкість вітру, напрямок вітру, температура
          (значення ERA5 або, пізніше, прогнозу ШІ-моделі);
  ВИХІД : уточнені температура, швидкість і напрямок вітру для станції.
Мережа вчить не саму величину, а ПОПРАВКУ (виміри станції мінус вхідне значення): так задача
простіша. Напрямок вітру подається як sin/cos (щоб 359° і 1° були поруч), а виправляється як
вектор вітру (складові u, v), з якого потім отримуємо уточнений напрямок.
Там, де у вимірах немає якоїсь величини (наприклад не записано напрямок), ця величина просто
не входить у втрату для цього рядка, решта навчається як зазвичай.

Перевірка без "підглядання": навчаємо на 2017 і 2021 роках разом (--train-years), а перевіряємо
на ІНШИХ даних, яких мережа не бачила, наприклад на 2025 році (--test-input). Для ранньої зупинки
частина навчальних даних (10-денні блоки, випадково, 20 %) береться як валідація.
Порівнюємо чотири способи:
  1) ERA5 без змін;  2) ERA5 + стала поправка (середнє зміщення на навчальних даних);
  3) лінійна регресія (ті самі вхідні числа);  4) MLP на PyTorch (ансамбль із кількох запусків).
Якщо MLP не краща за лінійну регресію - це теж результат: поправка тут майже лінійна.

Вхід: xlsx з вимірами й ERA5 (результат add_era5_to_measurements.py).
Вихід (папка --outdir, за замовч. ml_results):
  metrics.xlsx / metrics.csv   - ME, MAE, RMSE, Corr на перевірці для кожного способу;
  predictions_test.csv         - виміри, вхідні значення і уточнені значення на перевірці;
  figures/*.png                - графіки;
  model_joint.pt               - навчена мережа (для застосування до прогнозів ШІ-моделей).

Приклади:
  python train_local_refinement.py --test-input Bila_Tserkva_25_ERA5.xlsx   # навчання 2017+2021, перевірка 2025
  python train_local_refinement.py --compare --test-input Bila_Tserkva_25_ERA5.xlsx
                                  # окремо 2017, окремо 2021 і разом -> comparison.xlsx
  python train_local_refinement.py --train-years 2017 --test-year 2021       # лише для контролю
  python train_local_refinement.py --test-input X.xlsx --extra               # + тиск, тенденції, напрямок x час

Потрібні пакети: pip install torch pandas numpy matplotlib openpyxl
(без відеокарти досить легкої версії:
 pip install torch --index-url https://download.pytorch.org/whl/cpu)
"""

import argparse
import copy
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch import nn

# вхід: температура, швидкість, напрямок (sin/cos), час (година доби, день року - sin/cos)
BASE_FEATURES = ["eT", "eWS", "wds", "wdc", "hs", "hc", "ds", "dc"]
EXTRA_FEATURES = ["eP", "dT6", "dP6", "wds_hs", "wds_hc", "wdc_hs", "wdc_hc"]
FEATURES = BASE_FEATURES                     # перевизначається в main() згідно з --extra
OUT_NAMES = ["T", "WS", "u", "v"]            # виходи мережі: поправки T, швидкості, u, v
METHODS = ["ERA5 без змін", "ERA5 + стала поправка", "Лінійна регресія", "MLP (PyTorch)"]
COLORS = ["#999999", "#56B4E9", "#E69F00", "#D55E00"]
TASKS = [("T", "Температура повітря на 2 м", "°C", "RMSE"),
         ("WS", "Швидкість вітру на 10 м", "м/с", "RMSE"),
         ("WD", "Напрямок вітру на 10 м", "°", "MAE")]


# ─────────────────────────────── дані ────────────────────────────────────────
def to_dir(u, v):
    return (270.0 - np.degrees(np.arctan2(v, u))) % 360.0


def circ(a, b):
    """різниця кутів a-b у (-180, 180]"""
    d = (np.asarray(a) - np.asarray(b) + 180.0) % 360.0 - 180.0
    d[d == -180.0] = 180.0
    return d


def load(path):
    d = pd.read_excel(path, sheet_name=0)
    cols = list(d.columns)

    def find(pred):
        for c in cols:
            if pred(str(c)):
                return c
        sys.exit("У файлі немає потрібної колонки (перевірте заголовки): {}".format(cols))

    m = {
        "utc": find(lambda c: c.startswith("Час UTC")),
        "wdir": find(lambda c: c.startswith("Вітер")),
        "wspd": find(lambda c: c.startswith("Швидкість вітру")),
        "T": find(lambda c: c.startswith("Темп")),
        "eT": find(lambda c: c.startswith("ERA5") and "темп" in c),
        "eWS": find(lambda c: c.startswith("ERA5") and "швидкість" in c),
        "eP": find(lambda c: c.startswith("ERA5") and "тиск" in c),
        "eu": find(lambda c: c.startswith("ERA5") and "u10" in c),
        "ev": find(lambda c: c.startswith("ERA5") and "v10" in c),
    }
    df = pd.DataFrame({k: d[v] for k, v in m.items()})
    df["utc"] = pd.to_datetime(df["utc"])
    df = df.dropna(subset=["utc", "eT", "eWS", "eu", "ev", "eP"]).reset_index(drop=True)

    h = df["utc"].dt.hour + df["utc"].dt.minute / 60.0
    doy = df["utc"].dt.dayofyear
    df["hs"], df["hc"] = np.sin(2 * np.pi * h / 24), np.cos(2 * np.pi * h / 24)
    df["ds"], df["dc"] = np.sin(2 * np.pi * doy / 365.25), np.cos(2 * np.pi * doy / 365.25)

    # напрямок вітру (звідки дме) як sin/cos
    wd = np.deg2rad(to_dir(df["eu"].to_numpy(float), df["ev"].to_numpy(float)))
    df["wds"], df["wdc"] = np.sin(wd), np.cos(wd)
    for a_ in ("wds", "wdc"):
        for b_ in ("hs", "hc"):
            df["{}_{}".format(a_, b_)] = df[a_] * df[b_]

    # тенденції за 6 год (беруться з цього ж ряду за точним часом; немає - 0)
    s = df.drop_duplicates("utc").set_index("utc")[["eT", "eP"]]
    prev = s.reindex(df["utc"] - pd.Timedelta(hours=6))
    df["dT6"] = df["eT"].to_numpy() - prev["eT"].to_numpy()
    df["dP6"] = df["eP"].to_numpy() - prev["eP"].to_numpy()
    df[["dT6", "dP6"]] = df[["dT6", "dP6"]].fillna(0.0)

    # виміряний вітровий вектор (де відомий): штиль = (0,0)
    rad = np.deg2rad(df["wdir"].to_numpy(float))
    ws = df["wspd"].to_numpy(float)
    u = -ws * np.sin(rad)
    v = -ws * np.cos(rad)
    calm = (ws == 0)
    u[calm], v[calm] = 0.0, 0.0
    df["u_obs"], df["v_obs"] = u, v
    return df


def targets(d):
    """матриця поправок (n,4): T, швидкість, u, v; NaN там, де виміру немає"""
    return np.c_[(d["T"] - d["eT"]).to_numpy(float),
                 (d["wspd"] - d["eWS"]).to_numpy(float),
                 (d["u_obs"] - d["eu"]).to_numpy(float),
                 (d["v_obs"] - d["ev"]).to_numpy(float)]


def val_blocks(df, frac=0.2, block_days=10, seed=0):
    """маска валідації: випадкові 10-денні блоки (зберігає сезонність; працює для кількох років)"""
    rng = np.random.default_rng(seed)
    t0 = df["utc"].min()
    blk = ((df["utc"] - t0).dt.days // block_days).to_numpy()
    ub = np.unique(blk)
    chosen = rng.choice(ub, size=max(1, int(round(frac * len(ub)))), replace=False)
    return np.isin(blk, chosen)


# ─────────────────────────────── моделі ──────────────────────────────────────
def make_mlp(d_in, d_out, hidden, p):
    return nn.Sequential(
        nn.Linear(d_in, hidden), nn.SiLU(), nn.Dropout(p),
        nn.Linear(hidden, hidden), nn.SiLU(), nn.Dropout(p),
        nn.Linear(hidden, d_out))


def masked_loss(pred, y, m):
    e = nn.functional.smooth_l1_loss(pred, y, reduction="none") * m
    return e.sum() / m.sum().clamp(min=1.0)


def fit_mlp(Xtr, Ytr, Mtr, Xva, Yva, Mva, seed, a, device):
    torch.manual_seed(seed)
    np.random.seed(seed)
    net = make_mlp(Xtr.shape[1], Ytr.shape[1], a.hidden, a.dropout).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=a.wd)
    T = lambda z: torch.tensor(z, dtype=torch.float32, device=device)
    Xt, Yt, Mt, Xv, Yv, Mv = T(Xtr), T(Ytr), T(Mtr), T(Xva), T(Yva), T(Mva)
    best, best_state, bad, hist = np.inf, None, 0, []
    n = len(Xt)
    for ep in range(a.epochs):
        net.train()
        perm = torch.randperm(n, device=device)
        for i in range(0, n, a.batch):
            idx = perm[i:i + a.batch]
            opt.zero_grad()
            masked_loss(net(Xt[idx]), Yt[idx], Mt[idx]).backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            tl, vl = masked_loss(net(Xt), Yt, Mt).item(), masked_loss(net(Xv), Yv, Mv).item()
        hist.append((tl, vl))
        if vl < best - 1e-5:
            best, best_state, bad = vl, copy.deepcopy(net.state_dict()), 0
        else:
            bad += 1
            if bad >= a.patience:
                break
    net.load_state_dict(best_state)
    net.eval()
    return net, hist


def predict_mlp(nets, X, device):
    Xt = torch.tensor(X, dtype=torch.float32, device=device)
    with torch.no_grad():
        return np.mean([n(Xt).cpu().numpy() for n in nets], axis=0)


def ridge_fit(X, Y, lam=1e-3):
    """лінійна регресія для кожного виходу окремо (за рядками, де він відомий)"""
    Xb = np.hstack([X, np.ones((len(X), 1))])
    W = np.zeros((Xb.shape[1], Y.shape[1]))
    for j in range(Y.shape[1]):
        ok = np.isfinite(Y[:, j])
        A = Xb[ok].T @ Xb[ok] + lam * np.eye(Xb.shape[1])
        W[:, j] = np.linalg.solve(A, Xb[ok].T @ Y[ok, j])
    return W


def ridge_pred(W, X):
    return np.hstack([X, np.ones((len(X), 1))]) @ W


# ─────────────────────────────── метрики ─────────────────────────────────────
def metrics(pred, obs, direction=False):
    pred, obs = np.asarray(pred, float), np.asarray(obs, float)
    d = circ(pred, obs) if direction else pred - obs
    out = {"N": len(d), "ME": d.mean(), "MAE": np.abs(d).mean(), "RMSE": np.sqrt((d ** 2).mean())}
    out["Corr"] = np.nan if direction else float(np.corrcoef(pred, obs)[0, 1])
    return out


def corrected(te, corr):
    """поправки (n,4) -> уточнені T, швидкість, напрямок"""
    T = te["eT"].to_numpy(float) + corr[:, 0]
    WS = np.maximum(te["eWS"].to_numpy(float) + corr[:, 1], 0.0)
    WD = to_dir(te["eu"].to_numpy(float) + corr[:, 2], te["ev"].to_numpy(float) + corr[:, 3])
    return T, WS, WD


# ─────────────────────────────── головна ─────────────────────────────────────
def main():
    ap = argparse.ArgumentParser(description="Локальне уточнення ERA5 для Білої Церкви (PyTorch)")
    ap.add_argument("--input", default="Bila_Tserkva_17_21_ERA5.xlsx")
    ap.add_argument("--outdir", default="ml_results")
    ap.add_argument("--train-years", nargs="+", type=int, default=[2017, 2021],
                    help="роки для навчання (за замовч. 2017 2021)")
    ap.add_argument("--test-input", default=None,
                    help="окремий xlsx для перевірки (наприклад дані 2025 року в такому самому форматі); "
                         "без нього перевірка йде на --test-year з основного файлу")
    ap.add_argument("--test-year", type=int, default=None,
                    help="рік перевірки (з --test-input береться лише цей рік; за замовч. усі рядки)")
    ap.add_argument("--compare", action="store_true",
                    help="навчити окремо на кожному році з --train-years і на всіх разом, "
                         "перевірити на --test-input та зібрати порівняння (comparison.xlsx)")
    ap.add_argument("--extra", action="store_true",
                    help="додати до входу тиск ERA5, тенденції за 6 год і добуток напрямку на час доби")
    ap.add_argument("--epochs", type=int, default=400)
    ap.add_argument("--patience", type=int, default=40)
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1e-3)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--ensemble", type=int, default=5, help="скільки мереж усереднювати")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    if not a.compare:
        run(a, a.train_years, a.outdir)
        return
    if not a.test_input:
        sys.exit("Для --compare потрібен --test-input (файл перевірки, якого немає серед років навчання)")
    sets = [[y] for y in a.train_years] + ([list(a.train_years)] if len(a.train_years) > 1 else [])
    allm = []
    for years in sets:
        label = "+".join(str(y) for y in years)
        print("\n" + "=" * 70 + "\nНавчання на: {}\n".format(label) + "=" * 70)
        M = run(a, years, str(Path(a.outdir) / "train_{}".format(label)))
        M.insert(0, "Навчання на", label)
        allm.append(M)
    C = pd.concat(allm, ignore_index=True)
    C = C[C["Спосіб"].isin([METHODS[0], METHODS[3]])]
    out = Path(a.outdir)
    out.mkdir(parents=True, exist_ok=True)
    C.round(3).to_csv(out / "comparison.csv", index=False)
    C.round(3).to_excel(out / "comparison.xlsx", index=False)
    print("\nПОРІВНЯННЯ (перевірка на {}):".format(a.test_input))
    for title in [t[1] for t in TASKS]:
        sub = C[C["Величина"] == title]
        metric = "MAE" if "Напрямок" in title else "RMSE"
        print("\n{} - {}:".format(title, metric))
        base = sub[sub["Спосіб"] == METHODS[0]].iloc[0][metric]
        print("  {:28s} {:.3f}".format("ERA5 без змін", base))
        for _, r in sub[sub["Спосіб"] == METHODS[3]].iterrows():
            print("  навчання на {:15s} {:.3f}".format(r["Навчання на"], r[metric]))
    print("\nТаблицю збережено: {}".format(out / "comparison.xlsx"))


def run(a, train_years, outdir):
    global FEATURES
    FEATURES = BASE_FEATURES + (EXTRA_FEATURES if a.extra else [])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out = Path(outdir)
    (out / "figures").mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "font.family": "DejaVu Sans"})

    df = load(a.input)
    tr_all = df[df["utc"].dt.year.isin(train_years)].reset_index(drop=True)
    if a.test_input:
        te = load(a.test_input)
        if a.test_year:
            te = te[te["utc"].dt.year == a.test_year]
    else:
        if a.test_year is None:
            sys.exit("Вкажіть --test-input (окремий файл перевірки) або --test-year (рік, якого немає в --train-years)")
        te = df[df["utc"].dt.year == a.test_year]
    te = te.reset_index(drop=True)
    if tr_all.empty or te.empty:
        sys.exit("Немає даних для навчання ({}) або перевірки".format(train_years))
    overlap = set(te["utc"].dt.year.unique()) & set(train_years)
    if overlap:
        print("УВАГА: роки {} є і в навчанні, і в перевірці - це не чесна перевірка!".format(
            sorted(int(y) for y in overlap)))
    test_label = ", ".join(str(y) for y in sorted(te["utc"].dt.year.unique()))
    train_label = ", ".join(str(y) for y in train_years)
    vm = val_blocks(tr_all, seed=a.seed)
    print("Пристрій: {}. Вхід: {}.".format(device, ", ".join(FEATURES)))
    print("Навчання: {} ({} рядків; з них валідація {}), перевірка: {} ({} рядків)".format(
        train_label, len(tr_all), int(vm.sum()), test_label, len(te)))

    trn, val = tr_all[~vm], tr_all[vm]
    Xraw = trn[FEATURES].to_numpy(float)
    mu, sd = Xraw.mean(0), Xraw.std(0) + 1e-9
    norm = lambda d: (d[FEATURES].to_numpy(float) - mu) / sd
    Xtr, Xva, Xte = norm(trn), norm(val), norm(te)
    Ytr, Yva = targets(trn), targets(val)
    Mtr, Mva = np.isfinite(Ytr).astype(float), np.isfinite(Yva).astype(float)
    ysd = np.nanstd(Ytr, axis=0) + 1e-9
    Ytr_n, Yva_n = np.nan_to_num(Ytr / ysd), np.nan_to_num(Yva / ysd)

    bias = np.nanmean(Ytr, axis=0)
    W = ridge_fit(Xtr, Ytr)
    nets, hists = [], []
    for s in range(a.ensemble):
        net, h = fit_mlp(Xtr, Ytr_n, Mtr, Xva, Yva_n, Mva, a.seed + s, a, device)
        nets.append(net)
        hists.append(h)
    print("Навчено {} мереж, епох (перша): {}".format(len(nets), len(hists[0])))

    corrs = [np.zeros((len(te), 4)), np.tile(bias, (len(te), 1)),
             ridge_pred(W, Xte), predict_mlp(nets, Xte, device) * ysd]
    res = [corrected(te, c) for c in corrs]          # для кожного способу: (T, WS, WD)

    # ── метрики ──────────────────────────────────────────────────────────────
    obs_T, obs_WS = te["T"].to_numpy(float), te["wspd"].to_numpy(float)
    kT, kWS = np.isfinite(obs_T), np.isfinite(obs_WS)
    kWD = (te["wdir"].notna() & (te["wspd"] > 0)).to_numpy()      # напрямок: де виміряний, не штиль
    obs_WD = te["wdir"].to_numpy(float)
    rows = []
    for name, (T_, WS_, WD_) in zip(METHODS, res):
        for key, title, unit, _ in TASKS:
            if key == "T":
                r = metrics(T_[kT], obs_T[kT])
            elif key == "WS":
                r = metrics(WS_[kWS], obs_WS[kWS])
            else:
                r = metrics(WD_[kWD], obs_WD[kWD], direction=True)
            r.update({"Величина": title, "Одиниця": unit, "Спосіб": name})
            rows.append(r)
    M = pd.DataFrame(rows)[["Величина", "Одиниця", "Спосіб", "N", "ME", "MAE", "RMSE", "Corr"]]
    order = {**{t[1]: i for i, t in enumerate(TASKS)}, **{m: i for i, m in enumerate(METHODS)}}
    M = M.sort_values(["Величина", "Спосіб"], key=lambda s: s.map(order)).reset_index(drop=True)
    M.to_csv(out / "metrics.csv", index=False, float_format="%.3f")
    M.round(3).to_excel(out / "metrics.xlsx", index=False)
    print("\nПеревірка {} (навчання на {}):".format(test_label, train_label))
    print(M.round(3).to_string(index=False))

    # ── прогнози на перевірці ────────────────────────────────────────────────
    pr = pd.DataFrame({"utc": te["utc"], "T_obs": obs_T, "WS_obs": obs_WS, "WD_obs": obs_WD,
                       "T_era5": te["eT"], "WS_era5": te["eWS"],
                       "WD_era5": to_dir(te["eu"].to_numpy(float), te["ev"].to_numpy(float))})
    for name, (T_, WS_, WD_) in list(zip(METHODS, res))[2:]:
        tag = "lin" if "Лінійна" in name else "mlp"
        pr["T_" + tag], pr["WS_" + tag], pr["WD_" + tag] = T_, WS_, WD_
    pr.to_csv(out / "predictions_test.csv", index=False, float_format="%.3f")

    torch.save({"features": FEATURES, "x_mean": mu, "x_std": sd, "y_std": ysd, "hidden": a.hidden,
                "dropout": a.dropout, "outputs": OUT_NAMES, "linear_W": W,
                "states": [n.state_dict() for n in nets]}, out / "model_joint.pt")

    # ── графіки ──────────────────────────────────────────────────────────────
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))
    for ax, (key, title, unit, metric) in zip(axes, TASKS):
        sub = M[M["Величина"] == title]
        ax.bar(range(4), sub[metric], color=COLORS)
        ax.set_xticks(range(4))
        ax.set_xticklabels(["ERA5", "+поправка", "лінійна", "MLP"], rotation=20)
        ax.set_title("{}\n{}, {}".format(title, metric, unit), fontsize=10)
        ax.grid(axis="y", alpha=0.3)
    fig.suptitle("Перевірка {} (навчання {}): чим менше, тим краще".format(test_label, train_label))
    fig.tight_layout()
    fig.savefig(out / "figures" / "metrics.png", dpi=200)
    plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(9, 8))
    for r, (col_o, col_e, col_m, title, unit) in enumerate((
            ("T_obs", "T_era5", "T_mlp", "Температура повітря на 2 м", "°C"),
            ("WS_obs", "WS_era5", "WS_mlp", "Швидкість вітру на 10 м", "м/с"))):
        ok = pr[col_o].notna()
        lim = [pr.loc[ok, col_o].min(), pr.loc[ok, col_o].max()]
        for c, (col, name) in enumerate(((col_e, METHODS[0]), (col_m, METHODS[3]))):
            ax = axes[r, c]
            ax.scatter(pr.loc[ok, col_o], pr.loc[ok, col], s=4, alpha=0.35, color=COLORS[c * 3])
            ax.plot(lim, lim, color="k", lw=0.8)
            ax.set_xlabel("Виміри, {}".format(unit))
            ax.set_ylabel("{}, {}".format(name, unit))
            ax.set_title("{}: {}".format(title, name), fontsize=9)
            ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "figures" / "scatter.png", dpi=200)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for ax, (obs_c, e_c, m_c, title, unit) in zip(axes, (
            ("T_obs", "T_era5", "T_mlp", "Температура", "°C"),
            ("WS_obs", "WS_era5", "WS_mlp", "Швидкість вітру", "м/с"))):
        qq = pr[pr[obs_c].notna()].copy()
        qq["month"] = qq["utc"].dt.month
        for col, name, color in ((e_c, METHODS[0], COLORS[0]), (m_c, METHODS[3], COLORS[3])):
            g = qq.groupby("month").apply(lambda z: np.abs(z[col] - z[obs_c]).mean(), include_groups=False)
            ax.plot(g.index, g.values, marker="o", color=color, label=name)
        ax.set_xlabel("Місяць")
        ax.set_ylabel("MAE, {}".format(unit))
        ax.set_xticks(range(1, 13))
        ax.set_ylim(bottom=0)
        ax.grid(alpha=0.3)
        ax.set_title("{}: похибка за місяцями".format(title))
    axes[0].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out / "figures" / "by_month.png", dpi=200)
    plt.close(fig)

    h = np.array(hists[0])
    fig, ax = plt.subplots(figsize=(5, 3.4))
    ax.plot(h[:, 0], label="навчання")
    ax.plot(h[:, 1], label="валідація")
    ax.set_xlabel("Епоха")
    ax.set_ylabel("Втрата")
    ax.grid(alpha=0.3)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out / "figures" / "training_curves.png", dpi=200)
    plt.close(fig)
    print("\nРезультати збережено у папці {}/".format(out))
    return M


if __name__ == "__main__":
    main()
