import json

import numpy as np
import pandas as pd

from simulations.knockouts import KNOCKOUTS, N
from simulations.helpers import ROOT, SCENARIOS, SEED, SRC, pct, q0, sample, save
from model.integrate import simulate

PAPER4 = ["A_weak", "B_strict", "C_risk", "D_adaptive"]


def evaluate(over, opts):
    p, _ = sample(N, seed=SEED + 30, fixed=over)
    out = {s: simulate(p, SCENARIOS[s], opts=opts) for s in PAPER4}
    win = np.argmax(np.vstack([out[s]["net"] for s in PAPER4]), axis=0)
    D = out["D_adaptive"]
    return win, D["net"], D["E"] / p["E0"], D["Q"] / q0(p)


def main():
    stored = json.loads((ROOT / "output" / "loop_knockout.json").read_text())["knockouts"]
    w0, n0, e0, qr0 = evaluate({}, {})
    div0 = (qr0 >= 0.95) & (e0 < 0.90)
    rows, res = [], {"n_vectors": N, "base": {"D_median_E_ratio": float(np.median(e0)), "D_divergence_share": float(div0.mean())},
                     "knockouts": {}}
    for name, (over, opts) in KNOCKOUTS.items():
        w, n, e, qr = evaluate(over, opts)
        changed = float(np.mean(w != w0))
        div = (qr >= 0.95) & (e < 0.90)
        d = {"winner_changed_share": changed, "reproduces_stored": changed == stored[name]["winner_changed_share"],
             "D_median_net_change": float(np.median(n) - np.median(n0)),
             "D_median_E_ratio_change": float(np.median(e) - np.median(e0)),
             "D_E_ratio_paired_change": pct(e - e0),
             "share_E_ratio_changed_by_0.02": float(np.mean(np.abs(e - e0) > 0.02)),
             "D_divergence_share_change": float(div.mean() - div0.mean())}
        res["knockouts"][name] = d
        rows.append({"knockout": name, **{k: v for k, v in d.items() if not isinstance(v, dict)}})
    df = pd.DataFrame(rows)
    df.to_csv(SRC / "E4_mechanism_capability_vs_ranking.csv", index=False)
    res["all_winner_changes_reproduce"] = bool(df.reproduces_stored.all())
    save("E4_mechanisms.json", res)
    print(df[["knockout", "winner_changed_share", "reproduces_stored", "D_median_E_ratio_change",
              "share_E_ratio_changed_by_0.02", "D_divergence_share_change"]].to_string())


if __name__ == "__main__":
    main()
