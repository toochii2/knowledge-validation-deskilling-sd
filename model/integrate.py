import numpy as np

from .levers import Levers
from .structure import STOCKS, initial_state, rates

DT = 0.125
HORIZON = 96


def _add(x, d, h):
    return {k: x[k] + h * d[k] for k in STOCKS}


def step(x, p, lev, opts, dt, method):
    if method == "euler":
        d, aux = rates(x, p, lev, opts)
        return _add(x, d, dt), aux
    if method == "rk4":
        k1, aux = rates(x, p, lev, opts)
        k2, _ = rates(_add(x, k1, dt / 2), p, lev, opts)
        k3, _ = rates(_add(x, k2, dt / 2), p, lev, opts)
        k4, _ = rates(_add(x, k3, dt), p, lev, opts)
        return {k: x[k] + dt / 6 * (k1[k] + 2 * k2[k] + 2 * k3[k] + k4[k]) for k in STOCKS}, aux
    raise ValueError(method)


ACC_KEYS = ["errL_rate", "errH_rate", "W", "H_pool", "H_review", "H_triage", "H_fix", "H_upd", "H_pres", "H_shortfall"]


def simulate(p, lev: Levers, horizon=HORIZON, dt=DT, method="rk4", opts=None, record_every=None,
             record_keys=None):
    opts = dict(opts or {})
    x = initial_state(p, lev)
    if opts.get("L41_off"):
        opts["Ke_launch"] = x["KeH"] + x["KeL"]
    n = len(p["K0"])
    steps = int(round(horizon / dt))
    value = np.zeros(n)
    harm = np.zeros(n)
    acc = {k: np.zeros(n) for k in ACC_KEYS}
    floor_hits = 0
    maxW = np.zeros(n)
    minE = x["E"].copy()
    rec, every = None, None
    if record_every:
        every = max(1, int(round(record_every / dt)))
        rec = {"t": []}
    reset_at = opts.get("E_reset_at")
    for i in range(steps + 1):
        if opts.get("eps_shock"):
            opts["_t"] = i * dt
        if reset_at is not None and abs(i * dt - reset_at) < dt / 2:
            x["E"] = np.array(p["E0"], dtype=float, copy=True)
        d, aux = rates(x, p, lev, opts)
        if rec is not None and i % every == 0:
            rec["t"].append(i * dt)
            for k in (record_keys or STOCKS + ["Q", "eps", "W", "P", "util", "d_deep", "c", "s", "thru",
                                               "H_review", "H_pool", "H_shortfall"]):
                rec.setdefault(k, []).append(np.array(x[k] if k in x else aux[k], copy=True))
        if i == steps:
            break
        value += dt * aux["value_rate"]
        harm += dt * aux["harm_rate"]
        for k in ACC_KEYS:
            acc[k] += dt * aux[k]
        maxW = np.maximum(maxW, aux["W"])
        x, _ = step(x, p, lev, opts, dt, method)
        for k in STOCKS:
            neg = x[k] < 0
            if neg.any():
                floor_hits += int(neg.sum())
                x[k] = np.where(neg, 0.0, x[k])
        minE = np.minimum(minE, x["E"])
    out = {k: x[k] for k in STOCKS}
    out.update(Q=aux["Q"], eps=aux["eps"], W=aux["W"], s=aux["s"], value=value / horizon,
               harm=harm / horizon, net=(value - harm) / horizon, maxW=maxW, minE=minE,
               floor_hits=floor_hits, **{f"avg_{k}": v / horizon for k, v in acc.items()})
    if rec is not None:
        out["trace"] = {k: np.array(v) for k, v in rec.items()}
    return out
