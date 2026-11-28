import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from simulations.core import N_MC, PAPER4, SCEN, bands, run_all, sample, save_json, save_runs, winners
from model.integrate import simulate
from model.params import baseline
from model.scenarios import SCENARIOS


def main():
    p, names = sample()
    summary = {"n_runs": N_MC, "sampled_parameters": len(names)}
    traj = {}
    for mode, opts in (("retrieval", {}), ("finetune", {"finetune": True})):
        res = run_all(p, opts=opts, record=(mode == "retrieval"))
        save_runs(f"mc_{mode}", p, res)
        w4, _ = winners(res, PAPER4)
        w5, _ = winners(res, SCEN)
        med = {s: {k: float(np.median(res[s]["out"][k])) for k in ["net", "Q", "T", "U", "E", "W", "CaR", "T_rec"]}
               for s in SCEN}
        pct = {s: {k: [float(np.percentile(res[s]["out"][k], q)) for q in (5, 25, 50, 75, 95)]
                   for k in ["net", "Q", "E"]} for s in SCEN}
        D = res["D_adaptive"]["out"]["net"]
        pair = {f"D_beats_{s}": float(np.mean(D > res[s]["out"]["net"])) for s in ["A_weak", "B_strict", "C_risk"]}
        pair["E_beats_D"] = float(np.mean(res["E_adaptive_expertise"]["out"]["net"] > D))
        pair["C_beats_B"] = float(np.mean(res["C_risk"]["out"]["net"] > res["B_strict"]["out"]["net"]))
        summary[mode] = {"win_share_A_to_D": w4, "win_share_A_to_E": w5, "medians": med, "percentiles": pct,
                         "pairwise": pair,
                         "share_E_below_half": {s: float(np.mean(res[s]["out"]["E"] < 0.5)) for s in SCEN}}
        if mode == "retrieval":
            traj["mc_bands"] = {s: bands(res[s]["trace"]) for s in SCEN}
    q = baseline(1)
    traj["baseline"] = {}
    for s, lev in SCENARIOS.items():
        o = simulate(q, lev, record_every=1, record_keys=["Q", "T", "U", "R", "E", "W", "eps", "s", "B"])
        traj["baseline"][s] = {k: (np.asarray(v)[:, 0] if np.ndim(v) > 1 else np.asarray(v)).tolist()
                               for k, v in o["trace"].items()}
    save_json("mc_summary.json", summary)
    save_json("trajectories.json", traj)
    print({m: summary[m]["win_share_A_to_D"] for m in ("retrieval", "finetune")})
    print({m: summary[m]["win_share_A_to_E"] for m in ("retrieval", "finetune")})
    print({m: summary[m]["pairwise"] for m in ("retrieval", "finetune")})
    print({s: round(v["net"], 3) for s, v in summary["retrieval"]["medians"].items()})


if __name__ == "__main__":
    main()
