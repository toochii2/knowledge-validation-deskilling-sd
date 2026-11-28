import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from simulations.core import PAPER4, SEED, sample, save_json
from model.integrate import simulate
from model.scenarios import SCENARIOS

N = 1000
KNOCKOUTS = {
    "Expertise erosion (L20)": ({"mu": 0.0}, {}),
    "Complacency via validator reliance (L40)": ({"k_rel": 0.0}, {}),
    "Low-prevalence vigilance (L12)": ({"k_prev": 0.0}, {}),
    "Firefighting: corner cutting under pressure (L06, L08)": ({"eta_p": 0.0, "k_p": 0.0}, {}),
    "Rework drag: triage and fixes cost no hours (L29, L30)": ({"t_triage": 0.0, "t_fix": 0.0}, {}),
    "Trust and reuse: trust frozen (L18)": ({"tau_Tg": 1e9}, {}),
    "Validation bottleneck: waits do not reduce usefulness (L38)": ({"w_tol": 1e9, "w_tol_H": 1e9}, {}),
    "Error correction by user flags (L27)": ({"phi": 0.0}, {}),
    "Synthetic contamination via retrieval (L36)": ({"kappa_r": 0.0}, {}),
    "Human displacement (L35)": ({"x_hum": 0.0}, {}),
    "Use-driven reliance (N03)": ({"rho_U": 0.0}, {}),
    "Obsolescence (L31)": ({"delta": 0.0}, {}),
    "Deskilled detection (L21)": ({"beta_E": 0.0}, {}),
    "Deskilled updating (L24)": ({"beta_E_upd": 0.0}, {}),
    "Deskilled routing (L23)": ({"beta_E_risk": 0.0}, {}),
}


def mode(U):
    peak = U.max(axis=0)
    end = U[-1]
    d = np.diff(U, axis=0)
    s = np.sign(np.where(np.abs(d) < 1e-4, 0, d))
    turns = np.array([np.sum(np.diff(c[c != 0]) != 0) for c in s.T])
    m = np.full(U.shape[1], "growth", dtype=object)
    m[(end < peak - 0.1 * np.maximum(peak, 1e-9))] = "overshoot and decline"
    m[end < U[0]] = "decline"
    m[(turns >= 3) & ((U.max(0) - U.min(0)) > 0.05)] = "oscillation"
    return m


def evaluate(over, opts):
    p, _ = sample(N, seed=SEED + 30, fixed=over)
    nets, modes = [], None
    for s in PAPER4:
        o = simulate(p, SCENARIOS[s], opts=opts, record_every=1, record_keys=["U"])
        nets.append(o["net"])
        if s == "D_adaptive":
            modes = mode(o["trace"]["U"])
            d_net = o["net"]
    win = np.argmax(np.vstack(nets), axis=0)
    return win, d_net, modes


def main():
    win0, d0, m0 = evaluate({}, {})
    base_share = {s: float(np.mean(win0 == i)) for i, s in enumerate(PAPER4)}
    out = {"n_runs": N, "base_win_share": base_share,
           "base_modes": {k: float(np.mean(m0 == k)) for k in set(m0)}, "knockouts": {}}
    for name, (over, opts) in KNOCKOUTS.items():
        win, dn, m = evaluate(over, opts)
        share = {s: float(np.mean(win == i)) for i, s in enumerate(PAPER4)}
        out["knockouts"][name] = {
            "win_share": share, "delta_D_win_share": share["D_adaptive"] - base_share["D_adaptive"],
            "winner_changed_share": float(np.mean(win != win0)),
            "D_median_net_change": float(np.median(dn) - np.median(d0)),
            "usage_mode_changed_share": float(np.mean(m != m0)),
            "modes": {k: float(np.mean(m == k)) for k in set(m)}}
        k = out["knockouts"][name]
        print(f"{name:62s} winner changed {k['winner_changed_share']:.2f}  D share {share['D_adaptive']:.2f} "
              f"({k['delta_D_win_share']:+.2f})  D net {k['D_median_net_change']:+.3f}  mode changed {k['usage_mode_changed_share']:.2f}")
    ranked = sorted(out["knockouts"].items(), key=lambda kv: -kv[1]["winner_changed_share"])
    out["dominance_ranking"] = [k for k, _ in ranked]
    save_json("loop_knockout.json", out)
    print("base modes", out["base_modes"])


if __name__ == "__main__":
    main()
