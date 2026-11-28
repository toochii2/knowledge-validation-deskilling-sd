import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from simulations.core import SEED
from model.integrate import simulate
from model.params import lhs
from model.scenarios import SCENARIOS

D = SCENARIOS["D_adaptive"]
DESIGNS = {
    "D_threshold_+0.25": D.with_(threshold=0.25),
    "D_threshold_+0.5": D.with_(threshold=0.5),
    "D_threshold_+1.0": D.with_(threshold=1.0),
    "searched: deep, no provenance, fb+upd, threshold 0.5": D.with_(routing=False, depth="deep", provenance=False, threshold=0.5),
    "searched: routed, no provenance, fb+upd, threshold 0.5": D.with_(provenance=False, threshold=0.5),
    "reduced adaptive (threshold 0)": D.with_(routing=False, depth="deep", provenance=False),
    "B_strict": SCENARIOS["B_strict"],
    "B_strict_threshold_+0.5": SCENARIOS["B_strict"].with_(threshold=0.5),
}


def main():
    p, _ = lhs(1000, SEED + 40)
    out = {}
    for rw in (0.0, 0.5, 1.0):
        opts = {"rework_share": rw} if rw else {}
        base = simulate(p, D, opts=opts)
        row = {"D_median_net": float(np.median(base["net"])), "D_median_wait": float(np.median(base["avg_W"]))}
        for name, lev in DESIGNS.items():
            o = simulate(p, lev, opts=opts)
            row[name] = {"share_beats_D": float(np.mean(o["net"] > base["net"])), "median_net": float(np.median(o["net"])),
                         "median_errH": float(np.median(o["avg_errH_rate"])), "median_wait": float(np.median(o["avg_W"]))}
        out[f"rework_{rw}"] = row
        print(rw, {k: (round(v["share_beats_D"], 3) if isinstance(v, dict) else round(v, 3)) for k, v in row.items()}, flush=True)
    (ROOT / "output" / "threshold_rework.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
