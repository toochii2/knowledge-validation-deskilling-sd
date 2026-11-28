"""E7 (concealment regime map) and E8 (AI assistance credited as practice); protocol: protocols/E7_E8_regime_and_tutor.md.

Every cell or arm compares adaptive governance (D) with and without expertise decay on the same parameter sets.
A material loss is a change in the expertise ratio of -0.10 or less; it is concealed when relative quality
changes by less than the tolerance.
"""
import json

import numpy as np
from scipy.stats import spearmanr

from simulations.e5_concealment import end_state
from simulations.helpers import ROOT, q0, sample
from model.scenarios import SCENARIOS

OUT = ROOT / "output" / "kmrp"
D = SCENARIOS["D_adaptive"]
EPS = [0.02, 0.05, 0.10, 0.15, 0.25, 0.35]
BETA = [0.0, 0.5, 1.0, 2.0, 3.0]
RHO = [0.5, 1.5, 3.0]


def rho_s(a, b):
    if len(a) < 3 or np.allclose(a, a[0]) or np.allclose(b, b[0]):
        return None
    return float(spearmanr(a, b).statistic)


def matched(p, opts=None):
    Q0 = q0(p)
    dec = end_state(p, D, opts)
    p0 = dict(p)
    p0["mu"] = np.zeros_like(p["mu"])
    nod = end_state(p0, D, opts)
    dq = (dec["Q"] - nod["Q"]) / Q0
    de = (dec["E"] - nod["E"]) / p["E0"]
    pred = dec["eps"] * 0.5 * (dec["Pi"] + nod["Pi"]) * (dec["catch"] - nod["catch"]) / Q0
    pred -= (0.5 * (dec["refresh"] + nod["refresh"]) * (dec["badfix"] - nod["badfix"])
             * 0.5 * (dec["tau_eff"] + nod["tau_eff"]) / (0.5 * (dec["K"] + nod["K"])) / Q0)
    er, qr = dec["E"] / p["E0"], dec["Q"] / Q0
    mat = de <= -0.10
    nm = int(mat.sum())
    return {
        "median_dE": float(np.median(de)), "share_material_loss": float(mat.mean()), "n_material": nm,
        "median_dQ_material": float(np.median(dq[mat])) if nm else None,
        "p10_dQ_material": float(np.percentile(dq[mat], 10)) if nm else None,
        "concealed_0.01": float(np.mean(np.abs(dq[mat]) < 0.01)) if nm else None,
        "concealed_0.05": float(np.mean(np.abs(dq[mat]) < 0.05)) if nm else None,
        "median_predicted_dQ_material": float(np.median(pred[mat])) if nm else None,
        "spearman_predicted_simulated": rho_s(pred, dq),
        "divergence_share": float(np.mean((qr >= 0.95) & (er < 0.90))),
        "E_ratio_p50": float(np.median(er)), "E_ratio_p10": float(np.percentile(er, 10)),
        "share_E_ratio_below_0.90": float(np.mean(er < 0.90)),
        "spearman_Q_E": rho_s(qr, er),
    }


def with_fixed(p, **kw):
    q = dict(p)
    for k, v in kw.items():
        q[k] = np.full_like(p[k], v, dtype=float)
    return q


def main():
    p, _ = sample()
    res = {"E7_error_prevalence_x_detection_elasticity": {}, "E7_error_prevalence_x_capacity_stress": {}, "E8_tutor": {}}
    for e in EPS:
        for b in BETA:
            res["E7_error_prevalence_x_detection_elasticity"][f"eps0={e}|beta_E={b}"] = matched(with_fixed(p, eps0=e, beta_E=b))
        for r in RHO:
            res["E7_error_prevalence_x_capacity_stress"][f"eps0={e}|rho={r}"] = matched(with_fixed(p, eps0=e, rho=r))
        print(f"eps0 {e} done", flush=True)
    res["E8_tutor"]["base"] = matched(p)
    for g in (0.25, 0.5, 1.0):
        res["E8_tutor"][f"credit|gamma={g}"] = matched(p, {"tutor_gamma": g})
        res["E8_tutor"][f"credit_and_slower_decay|gamma={g}"] = matched(p, {"tutor_gamma": g, "tutor_slow_decay": True})
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "e7_e8_regime_tutor.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
