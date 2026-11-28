import csv
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CSV = ROOT / "data" / "parameters.csv"


def table():
    return {r["symbol"]: r for r in csv.DictReader(CSV.open())}


def is_sampled(row):
    d = row["distribution"].lower()
    return not (d.startswith("fixed") or d == "lever") and float(row["low"]) != float(row["high"])


def derive(p, keep=()):
    if "E0" not in keep:
        p["E0"] = (p["ell"] + 0.5 * p["tau_turn"]) / (p["ell"] + p["tau_turn"])
    return p


def baseline(n=1, **over):
    p = {k: np.full(n, float(r["baseline"])) for k, r in table().items()}
    for k, v in over.items():
        if k not in p:
            raise KeyError(f"unknown parameter {k}")
        p[k] = np.full(n, float(v)) if np.ndim(v) == 0 else np.asarray(v, dtype=float)
    return derive(p, keep=over)


def sampled_names():
    return [k for k, r in table().items() if is_sampled(r)]


def from_unit(u, names, fixed=None):
    tab = table()
    p = baseline(len(u))
    for i, k in enumerate(names):
        r = tab[k]
        lo, hi, b = float(r["low"]), float(r["high"]), float(r["baseline"])
        dist = r["distribution"].lower()
        if dist.startswith("log-uniform"):
            p[k] = np.exp(np.log(lo) + u[:, i] * (np.log(hi) - np.log(lo)))
        elif dist.startswith("triangular"):
            from scipy.stats import triang
            c = (b - lo) / (hi - lo) if hi > lo else 0.5
            p[k] = triang.ppf(u[:, i], c, loc=lo, scale=hi - lo)
        else:
            p[k] = lo + u[:, i] * (hi - lo)
    for k, v in (fixed or {}).items():
        p[k] = np.full(len(u), float(v))
    return derive(p, keep=fixed or {})


def lhs(n, seed, names=None, fixed=None):
    from scipy.stats import qmc
    names = names or sampled_names()
    u = qmc.LatinHypercube(d=len(names), seed=seed).random(n)
    p = from_unit(u, names, fixed)
    return p, names
