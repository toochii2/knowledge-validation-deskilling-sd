import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from simulations.core import PAPER4, SCEN

RES = ROOT / "output"


def load(name):
    z = np.load(RES / "runs" / f"{name}.npz")
    p = {k[3:]: z[k] for k in z.files if k.startswith("p__")}
    r = {}
    for k in z.files:
        if not k.startswith("p__"):
            s, o = k.split("__", 1)
            r.setdefault(s, {})[o] = z[k]
    return p, r


def shares(M, names):
    w = np.argmax(M, axis=0)
    return {s: float(np.mean(w == i)) for i, s in enumerate(names)}


def pareto(obj, names):
    n = next(iter(obj.values())).shape[0]
    nd = {s: np.ones(n, bool) for s in names}
    for a in names:
        for b in names:
            if a == b:
                continue
            dom = np.all(obj[b] >= obj[a], axis=1) & np.any(obj[b] > obj[a], axis=1)
            nd[a] &= ~dom
    return nd


def main():
    p, r = load("prior_original")
    lam = p["lamH"]
    out = {"n_runs": int(len(lam)), "note": "shares of an assumed prior; A-D unless stated"}
    for s in SCEN:
        r[s]["unmet"] = r[s]["avg_H_shortfall"] / np.maximum(r[s]["avg_H_pool"], 1e-12)
        r[s]["Q_end"] = r[s]["Q"]
    med = {}
    for s in SCEN:
        pool = np.maximum(r[s]["avg_H_pool"], 1e-12)
        med[s] = {"value": float(np.median(r[s]["value"])), "errH": float(np.median(r[s]["avg_errH_rate"])),
                  "errL": float(np.median(r[s]["avg_errL_rate"])), "W_mean_months": float(np.median(r[s]["avg_W"])),
                  "W_p90_months": float(np.percentile(r[s]["avg_W"], 90)),
                  "CaR": float(np.median(r[s]["CaR"])), "Q_end": float(np.median(r[s]["Q_end"])),
                  "unmet_share_of_pool": float(np.median(r[s]["unmet"])),
                  "hours_share": {k: float(np.median(r[s][f"avg_H_{k}"] / pool)) for k in ("review", "triage", "fix", "upd", "pres")}}
    out["medians_by_objective"] = med

    def best_by(key, sign):
        return shares(np.vstack([sign * r[s][key] for s in PAPER4]), PAPER4)
    out["single_objective_winner_shares"] = {
        "value (higher)": best_by("value", 1), "high-risk exposure errH (lower)": best_by("avg_errH_rate", -1),
        "low-risk exposure errL (lower)": best_by("avg_errL_rate", -1), "mean wait (lower)": best_by("avg_W", -1),
        "expertise lost CaR (lower)": best_by("CaR", -1), "correctness at horizon (higher)": best_by("Q_end", 1),
        "unmet hours (lower)": best_by("unmet", -1)}

    util = {}
    util["net (paper: value - errL - lamH errH, lamH sampled 1-50)"] = shares(np.vstack([r[s]["net"] for s in PAPER4]), PAPER4)
    for L in (1, 5, 10, 20, 50):
        util[f"net with lamH fixed at {L}"] = shares(np.vstack([r[s]["value"] - r[s]["avg_errL_rate"] - L * r[s]["avg_errH_rate"] for s in PAPER4]), PAPER4)
    util["errors counted once: value - (lamH - 1) errH"] = shares(np.vstack([r[s]["value"] - (lam - 1) * r[s]["avg_errH_rate"] for s in PAPER4]), PAPER4)
    util["value only"] = shares(np.vstack([r[s]["value"] for s in PAPER4]), PAPER4)
    util["exposure only: -(errL + lamH errH)"] = shares(np.vstack([-r[s]["harm"] for s in PAPER4]), PAPER4)
    out["utility_forms"] = util

    errH = np.vstack([r[s]["avg_errH_rate"] for s in PAPER4])
    val = np.vstack([r[s]["value"] for s in PAPER4])
    cons = {}
    for label, ok in {"errH within 25% of best attainable in the run": errH <= errH.min(axis=0) * 1.25 + 1e-12,
                      "errH within 10% of best attainable": errH <= errH.min(axis=0) * 1.10 + 1e-12,
                      "errH below 0.005 (absolute)": errH <= 0.005,
                      "errH below 0.002 (absolute)": errH <= 0.002}.items():
        v = np.where(ok, val, -np.inf)
        feasible = np.isfinite(v).any(axis=0)
        w = np.argmax(v, axis=0)
        cons[label] = {**{s: float(np.mean((w == i) & feasible)) for i, s in enumerate(PAPER4)},
                       "no_feasible_regime": float(np.mean(~feasible))}
    out["constraint_based"] = cons

    obj = {s: np.column_stack([r[s]["value"], -r[s]["avg_errH_rate"], -r[s]["avg_errL_rate"], -r[s]["avg_W"], -r[s]["CaR"]]) for s in SCEN}
    nd4 = pareto({s: obj[s] for s in PAPER4}, PAPER4)
    nd5 = pareto(obj, SCEN)
    out["pareto"] = {"objectives": ["value", "errH", "errL", "mean wait", "CaR"],
                     "share_non_dominated_A_to_D": {s: float(v.mean()) for s, v in nd4.items()},
                     "share_non_dominated_A_to_E": {s: float(v.mean()) for s, v in nd5.items()},
                     "mean_front_size_A_to_D": float(np.mean(np.sum(np.vstack(list(nd4.values())), axis=0))),
                     "share_D_dominates_B": float(np.mean(np.all(obj["D_adaptive"] >= obj["B_strict"], axis=1) & np.any(obj["D_adaptive"] > obj["B_strict"], axis=1))),
                     "share_B_dominates_D": float(np.mean(np.all(obj["B_strict"] >= obj["D_adaptive"], axis=1) & np.any(obj["B_strict"] > obj["D_adaptive"], axis=1)))}
    out["tradeoff_D_value_B_errH"] = float(np.mean((r["D_adaptive"]["value"] > r["B_strict"]["value"]) & (r["B_strict"]["avg_errH_rate"] < r["D_adaptive"]["avg_errH_rate"])))
    (RES / "multiobjective.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: out[k] for k in ("single_objective_winner_shares", "utility_forms", "constraint_based", "pareto", "tradeoff_D_value_B_errH")}, indent=1))
    for s in SCEN:
        print(s, {k: (round(v, 4) if isinstance(v, float) else {kk: round(vv, 3) for kk, vv in v.items()}) for k, v in med[s].items()})


if __name__ == "__main__":
    main()
