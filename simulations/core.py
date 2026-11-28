import json
from pathlib import Path

import numpy as np

from model.integrate import simulate
from model.params import lhs
from model.scenarios import SCENARIOS

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "output"
SEED = 20261009
N_MC = 5000
SCEN = list(SCENARIOS)
PAPER4 = ["A_weak", "B_strict", "C_risk", "D_adaptive"]
TRACE_KEYS = ["Q", "T", "U", "R", "E", "W", "eps", "s", "B"]


def sample(n=N_MC, seed=SEED, fixed=None):
    return lhs(n, seed=seed, fixed=fixed)


def outcomes(o, p):
    E0 = p["E0"]
    E = o["E"]
    gap = np.clip(1 - E, 1e-9, None)
    target = np.clip(1 - 0.9 * E0, 1e-9, None)
    t_rec = np.maximum(np.log(gap / target), 0) / np.maximum(p["ell"], 1e-9)
    return {"net": o["net"], "value": o["value"], "harm": o["harm"], "Q": o["Q"], "T": o["T"], "U": o["U"],
            "R": o["R"], "E": E, "W": o["W"], "minE": o["minE"], "maxW": o["maxW"], "eps": o["eps"], "s": o["s"],
            "CaR": 1 - E / E0, "T_rec": t_rec}


def run_all(p, horizon=96, opts=None, levers=None, record=False):
    levers = levers or SCENARIOS
    out = {}
    for name, lev in levers.items():
        o = simulate(p, lev, horizon=horizon, opts=opts, record_every=1 if record else None,
                     record_keys=TRACE_KEYS if record else None)
        out[name] = {"out": outcomes(o, p)}
        if record:
            out[name]["trace"] = o["trace"]
    return out


def winners(res, names=PAPER4, key="net"):
    M = np.vstack([res[n]["out"][key] for n in names])
    w = np.argmax(M, axis=0)
    return {n: float(np.mean(w == i)) for i, n in enumerate(names)}, w


def bands(trace, keys=TRACE_KEYS, q=(5, 25, 50, 75, 95)):
    out = {"t": np.asarray(trace["t"]).tolist()}
    for k in keys:
        X = np.asarray(trace[k])
        out[k] = {str(qq): np.percentile(X, qq, axis=1).tolist() for qq in q}
    return out


def save_json(name, obj):
    RES.mkdir(parents=True, exist_ok=True)
    (RES / name).write_text(json.dumps(obj, indent=1, default=float))


def save_runs(name, p, res):
    (RES / "runs").mkdir(parents=True, exist_ok=True)
    arrays = {f"p__{k}": v for k, v in p.items()}
    for s, r in res.items():
        for k, v in r["out"].items():
            arrays[f"{s}__{k}"] = v
    np.savez_compressed(RES / "runs" / f"{name}.npz", **arrays)


def load_runs(name):
    z = np.load(RES / "runs" / f"{name}.npz")
    p = {k[3:]: z[k] for k in z.files if k.startswith("p__")}
    res = {}
    for k in z.files:
        if "__" in k and not k.startswith("p__"):
            s, o = k.split("__", 1)
            res.setdefault(s, {"out": {}})["out"][o] = z[k]
    return p, res
