import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from simulations.core import SEED, sample
from model.levers import Levers
from model.scenarios import SCENARIOS
from model.structure import initial_state

OUT = ROOT / "output"
SRC = ROOT / "output"


def q0(p):
    x = initial_state(p, SCENARIOS["D_adaptive"])
    k = np.maximum(x["Kc"] + x["KeH"] + x["KeL"] + x["Ko"], 1.0)
    return x["Kc"] / k


def wilson(k, n, z=1.96):
    if n == 0:
        return [None, None]
    ph = k / n
    d = 1 + z * z / n
    c = (ph + z * z / (2 * n)) / d
    h = z * math.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / d
    return [max(0.0, c - h), min(1.0, c + h)]


def share(mask):
    n, k = int(mask.size), int(mask.sum())
    return {"share": k / n, "k": k, "n": n, "wilson95_mc": wilson(k, n)}


def pct(x, qs=(10, 50, 90)):
    return {f"p{q}": float(np.percentile(x, q)) for q in qs}


def save(name, obj):
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / name).write_text(json.dumps(obj, indent=1, default=float))


def spearman(a, b):
    from scipy.stats import spearmanr
    r = spearmanr(a, b)
    return float(r.statistic if hasattr(r, "statistic") else r.correlation)
