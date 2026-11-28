import numpy as np
import pandas as pd

from simulations.helpers import SCENARIOS, SRC, pct, sample, save
from model.integrate import simulate

GRID = [0.0, 0.05, 0.10, 0.15]
RULES = {"proportional": {}, "ring_fenced": {"pres_ringfence": True},
         "proportional_activity_costed": {"practice_activity": True}}
OUTS = ["E", "minE", "Q", "U", "net", "harm", "avg_W", "avg_errL_rate", "avg_errH_rate", "avg_H_pres", "avg_H_review",
        "avg_H_pool"]


def main():
    p, _ = sample()
    E0 = p["E0"]
    res = {"grid": GRID, "n_vectors": int(len(E0)), "rules": {}}
    tert = {"eps0": pd.qcut(p["eps0"], 3, labels=["low", "mid", "high"]),
            "mu": pd.qcut(p["mu"], 3, labels=["low", "mid", "high"])}
    rows = []
    for rule, opts in RULES.items():
        runs = {}
        for g in GRID:
            lev = SCENARIOS["D_adaptive"].with_(preserve=g)
            o = simulate(p, lev, opts=opts)
            runs[g] = {k: np.asarray(o[k]) for k in OUTS}
            runs[g]["E_ratio"] = runs[g]["E"] / E0
            runs[g]["pres_share"] = runs[g]["avg_H_pres"] / np.maximum(runs[g]["avg_H_pool"], 1e-12)
            runs[g]["review_share"] = runs[g]["avg_H_review"] / np.maximum(runs[g]["avg_H_pool"], 1e-12)
        r0 = runs[0.0]
        R = {}
        for g in GRID:
            r = runs[g]
            d = {"realised_practice_share": pct(r["pres_share"]), "review_hours_share": pct(r["review_share"]),
                 "E_ratio": pct(r["E_ratio"])}
            if g > 0:
                dE = r["E_ratio"] - r0["E_ratio"]
                d["paired_vs_0"] = {
                    "delta_E_ratio": pct(dE), "delta_net": pct(r["net"] - r0["net"]),
                    "delta_errH_exposure": pct(r["avg_errH_rate"] - r0["avg_errH_rate"]),
                    "delta_errL_exposure": pct(r["avg_errL_rate"] - r0["avg_errL_rate"]),
                    "delta_harm": pct(r["harm"] - r0["harm"]), "delta_wait_months": pct(r["avg_W"] - r0["avg_W"]),
                    "delta_Q": pct(r["Q"] - r0["Q"]), "delta_review_share": pct(r["review_share"] - r0["review_share"]),
                    "share_E_ratio_up_0.02": float(np.mean(dE >= 0.02)),
                    "share_net_lower": float(np.mean(r["net"] < r0["net"])),
                    "share_errH_higher": float(np.mean(r["avg_errH_rate"] > r0["avg_errH_rate"])),
                    "by_tertile": {f"{v}={lab}": {"median_delta_E_ratio": float(np.median(dE[tert[v] == lab])),
                                                  "share_net_lower": float(np.mean((r["net"] < r0["net"])[tert[v] == lab]))}
                                   for v in tert for lab in ("low", "mid", "high")}}
            R[str(g)] = d
            rows.append(pd.DataFrame({"rule": rule, "reservation": g, "vector": np.arange(len(E0)),
                                      "E_ratio": r["E_ratio"], "realised_practice_share": r["pres_share"],
                                      "review_share": r["review_share"], "net": r["net"], "harm": r["harm"],
                                      "errH": r["avg_errH_rate"], "errL": r["avg_errL_rate"], "wait": r["avg_W"]}))
        res["rules"][rule] = R
    pd.concat(rows).to_csv(SRC / "E2_practice_dose.csv.gz", index=False)
    save("E2_practice_dose.json", res)
    for rule, R in res["rules"].items():
        for g in GRID[1:]:
            d = R[str(g)]
            print(rule, g, "realised", round(d["realised_practice_share"]["p50"], 3),
                  "dE med", round(d["paired_vs_0"]["delta_E_ratio"]["p50"], 3),
                  "up0.02", round(d["paired_vs_0"]["share_E_ratio_up_0.02"], 3),
                  "net lower", round(d["paired_vs_0"]["share_net_lower"], 3),
                  "errH higher", round(d["paired_vs_0"]["share_errH_higher"], 3),
                  "dRev", round(d["paired_vs_0"]["delta_review_share"]["p50"], 3))


if __name__ == "__main__":
    main()
