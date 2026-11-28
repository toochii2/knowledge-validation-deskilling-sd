import json
import sys
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from simulations.core import PAPER4, SCEN, SEED
from model.integrate import simulate
from model.params import derive, from_unit, lhs, sampled_names, table
from model.scenarios import SCENARIOS

OUT = ROOT / "output"
RUNS = OUT / "runs"
N_MAIN, N_STRUCT, B = 5000, 2000, 1000
LIT = ["d_light", "beta_t", "t_deep", "eta_p", "p_under", "p_over", "c_prov", "ell", "delta", "p_fix",
       "tau_turn", "eps_h", "ff", "p_badfix"]
CORR = [("ell", "mu", 0.5), ("w_tol", "w_tol_H", 0.7), ("rho", "eta_p", -0.5), ("d_light", "d_deep", 0.6)]
KEYS = ["net", "value", "harm", "Q", "E", "U", "W", "maxW", "avg_errL_rate", "avg_errH_rate", "avg_W",
        "avg_H_pool", "avg_H_review", "avg_H_triage", "avg_H_fix", "avg_H_upd", "avg_H_pres", "avg_H_shortfall"]


def pert(u, a, m, b):
    al = 1 + 4 * (m - a) / (b - a)
    be = 1 + 4 * (b - m) / (b - a)
    return a + (b - a) * stats.beta.ppf(u, al, be)


def unit_lhs(n, seed, d):
    from scipy.stats import qmc
    return qmc.LatinHypercube(d=d, seed=seed).random(n)


def ensemble(name, n=N_MAIN):
    names = sampled_names()
    tab = table()
    if name == "original":
        return lhs(n, SEED)[0]
    if name == "dependence_aware":
        rng = np.random.default_rng(SEED + 31)
        C = np.eye(len(names))
        for a, b, r in CORR:
            i, j = names.index(a), names.index(b)
            C[i, j] = C[j, i] = r
        z = rng.multivariate_normal(np.zeros(len(names)), C, size=n)
        return from_unit(stats.norm.cdf(z), names)
    u = unit_lhs(n, SEED, len(names))
    p = from_unit(u, names)
    for i, k in enumerate(names):
        r = tab[k]
        lo, hi, b = float(r["low"]), float(r["high"]), float(r["baseline"])
        log = r["distribution"].lower().startswith("log-uniform")
        if name == "evidence_informed":
            if k == "eps0":
                p[k] = pert(u[:, i], 0.03, 0.12, 0.26)
            elif k in LIT:
                p[k] = pert(u[:, i], lo, b, hi)
        elif name == "conservative_broad":
            if k == "eps0":
                lo, hi = 0.02, 0.63
            v = stats.beta.ppf(u[:, i], 0.5, 0.5)
            p[k] = np.exp(np.log(lo) + v * (np.log(hi) - np.log(lo))) if log else lo + v * (hi - lo)
    return derive(p)


STRUCT = {
    "base": ({}, {}),
    "L38_off": ({}, {"w_tol": 1e9, "w_tol_H": 1e9}),
    "L38_weaker_x4_tolerance": ({}, {"w_tol": ("scale", 4.0), "w_tol_H": ("scale", 4.0)}),
    "L38_stronger_x0.25_tolerance": ({}, {"w_tol": ("scale", 0.25), "w_tol_H": ("scale", 0.25)}),
    "L38_exponential": ({"l38_form": "exponential"}, {}),
    "L38_logistic": ({"l38_form": "logistic"}, {}),
    "flags_without_usage_L26_off": ({"L26_off": True}, {}),
    "flags_without_error_stock_L41_off": ({"L41_off": True}, {}),
    "flags_L26_and_L41_off": ({"L26_off": True, "L41_off": True}, {}),
    "alloc_review_first": ({"alloc": "review_first"}, {}),
    "alloc_levers_first": ({"alloc": "levers_first"}, {}),
    "practice_ringfenced": ({"pres_ringfence": True}, {}),
    "practice_activity_costed": ({"practice_activity": True}, {}),
}


def run(p, opts=None):
    out = {}
    for s, lev in SCENARIOS.items():
        o = simulate(p, lev, opts=opts)
        out[s] = {k: np.asarray(o[k]) for k in KEYS}
        out[s]["CaR"] = 1 - o["E"] / p["E0"]
    return out


def shares(M, rng):
    w = np.argmax(M, axis=0)
    n = M.shape[1]
    idx = rng.integers(0, n, (B, n))
    res = {}
    for k, s in enumerate(PAPER4):
        bs = np.mean(w[idx] == k, axis=1)
        res[s] = {"share": float(np.mean(w == k)), "ci95": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]}
    return res


def summarise(res, rng):
    nets = np.vstack([res[s]["net"] for s in PAPER4])
    harm = -np.vstack([res[s]["harm"] for s in PAPER4])
    eD = res["E_adaptive_expertise"]["net"] > res["D_adaptive"]["net"]
    return {"n": int(nets.shape[1]), "comparison_set": "A-D (E compared with D separately)",
            "win_net": shares(nets, rng), "win_low_harm": shares(harm, rng),
            "E_beats_D": {"share": float(eD.mean()), "mc_se": float(np.sqrt(eD.mean() * (1 - eD.mean()) / len(eD)))},
            "median_net": {s: float(np.median(res[s]["net"])) for s in SCEN},
            "median_CaR": {s: float(np.median(res[s]["CaR"])) for s in SCEN},
            "p90_CaR": {s: float(np.percentile(res[s]["CaR"], 90)) for s in SCEN}}


def save(name, p, res):
    RUNS.mkdir(parents=True, exist_ok=True)
    arr = {f"p__{k}": v for k, v in p.items()}
    for s, r in res.items():
        for k, v in r.items():
            arr[f"{s}__{k}"] = v
    np.savez_compressed(RUNS / f"{name}.npz", **arr)


def main():
    rng = np.random.default_rng(SEED)
    out = {"prior": {}, "structural": {}}
    for name in ("original", "evidence_informed", "conservative_broad", "dependence_aware"):
        p = ensemble(name)
        res = run(p)
        save(f"prior_{name}", p, res)
        out["prior"][name] = summarise(res, rng)
        if name == "dependence_aware":
            names = sampled_names()
            out["prior"][name]["realised_spearman"] = {f"{a}-{b}": float(stats.spearmanr(p[a], p[b])[0]) for a, b, _ in CORR}
        w = out["prior"][name]["win_net"]
        print(name, {s: round(v["share"], 3) for s, v in w.items()}, "E>D", round(out["prior"][name]["E_beats_D"]["share"], 3), flush=True)
    p = lhs(N_STRUCT, SEED + 20)[0]
    for name, (opts, fixed) in STRUCT.items():
        q = {k: v.copy() for k, v in p.items()}
        for k, v in fixed.items():
            q[k] = q[k] * v[1] if isinstance(v, tuple) else np.full(N_STRUCT, float(v))
        res = run(q, opts)
        save(f"struct_{name}", q, res)
        out["structural"][name] = summarise(res, rng)
        w = out["structural"][name]["win_net"]
        print(name, {s: round(v["share"], 3) for s, v in w.items()}, "E>D", round(out["structural"][name]["E_beats_D"]["share"], 3), flush=True)
    (OUT / "ensembles.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
