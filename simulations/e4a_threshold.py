import json

import numpy as np

from simulations.helpers import ROOT, SCENARIOS, SEED, pct, sample, save
from model.integrate import simulate

PRE = [0.0, 0.25, 0.5, 1.0]
EXPL = [1.5, 2.0, 3.0]
KEYS = ["false_rej", "rejected", "thru", "U", "T"]


def run(p, thr, rework):
    lev = SCENARIOS["D_adaptive"].with_(threshold=thr)
    opts = {"rework_share": rework} if rework else {}
    o = simulate(p, lev, opts=opts, record_every=1, record_keys=KEYS)
    tr = o["trace"]
    return {"net": o["net"], "value": o["value"], "harm": o["harm"], "E_ratio": o["E"] / p["E0"],
            "errH": o["avg_errH_rate"], "wait": o["avg_W"], "U96": o["U"], "T96": o["T"],
            "false_rej": np.asarray(tr["false_rej"]).mean(axis=0),
            "rejected_share": (np.asarray(tr["rejected"]) / np.maximum(np.asarray(tr["thru"]), 1e-9)).mean(axis=0)}


def main():
    p, _ = sample(1000, seed=SEED + 40)
    res = {"n_vectors": 1000, "seed": SEED + 40, "rework": {}}
    for rw in (0.0, 1.0):
        base = run(p, 0.0, rw)
        R = {}
        for thr in PRE + EXPL:
            r = base if thr == 0 else run(p, thr, rw)
            d = {"label": "pre-declared" if thr in PRE else "exploratory (not in the frozen protocol)",
                 "median_net": float(np.median(r["net"])), "share_beats_D0": float(np.mean(r["net"] > base["net"])) if thr else None,
                 "E_ratio": pct(r["E_ratio"]), "false_rejection_prob": pct(r["false_rej"]),
                 "rejected_share_of_reviewed": pct(r["rejected_share"]), "median_errH": float(np.median(r["errH"])),
                 "median_wait": float(np.median(r["wait"])), "median_U96": float(np.median(r["U96"])),
                 "median_value": float(np.median(r["value"])), "median_harm": float(np.median(r["harm"]))}
            if thr:
                d["paired_delta_E_ratio"] = pct(r["E_ratio"] - base["E_ratio"])
            R[str(thr)] = d
        res["rework"][str(rw)] = R
    nets = {thr: res["rework"]["1.0"][str(thr)]["median_net"] for thr in PRE + EXPL}
    best = max(nets, key=nets.get)
    res["exploratory_optimum_full_rework"] = {"argmax_threshold": best, "median_net_by_threshold": nets,
                                              "bounded_inside_grid": best < max(PRE + EXPL)}
    sweep = json.loads((ROOT / "output" / "threshold_rework.json").read_text())
    res["reused_threshold_rework_full_D_p10"] = sweep["rework_1.0"]["D_threshold_+1.0"]["share_beats_D"] if "rework_1.0" in sweep else None
    save("E4a_threshold.json", res)
    for rw, R in res["rework"].items():
        for thr, d in R.items():
            print(rw, thr, round(d["median_net"], 4), d["share_beats_D0"], "E", round(d["E_ratio"]["p50"], 3),
                  "FR", round(d["false_rejection_prob"]["p50"], 3), "rej", round(d["rejected_share_of_reviewed"]["p50"], 3),
                  "U", round(d["median_U96"], 3), "errH", round(d["median_errH"], 4))
    print(res["exploratory_optimum_full_rework"], res["reused_threshold_rework_full_D_p10"])


if __name__ == "__main__":
    main()
