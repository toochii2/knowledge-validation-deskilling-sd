"""E5: concealment condition checked against the matched test (adaptive governance, D versus D with mu = 0).

Quality responds to an expertise-driven change in erroneous admissions, dI_e, as
    dQ ~= -(tau_eff / K) * dI_e,   dI_e ~= -T_r * eps * d_catch + U_r * d_badfix,
where tau_eff = (1 - exp(-lambda * t)) / lambda is the persistence window of an erroneous item and
lambda = kappa (correction) + a (archiving).
"""
import json

import numpy as np
from scipy.stats import spearmanr

from simulations.helpers import ROOT, q0, sample
from model.integrate import HORIZON, simulate
from model.scenarios import SCENARIOS
from model.structure import STOCKS, rates

OUT = ROOT / "output" / "kmrp"


def end_state(p, lev, opts=None):
    o = simulate(p, lev, opts=opts)
    x = {k: o[k] for k in STOCKS}
    _, aux = rates(x, p, lev, dict(opts or {}))
    h = p["h"]
    Ke = x["KeH"] + x["KeL"]
    K = aux["Ktot"]
    kappa = aux["fixes"] / np.maximum(Ke, 1e-9)
    a = p["h0"] / p["K0"]
    lam = kappa + a
    tau = (1 - np.exp(-lam * HORIZON)) / lam
    I = aux["adm_c"] + aux["adm_eH"] + aux["adm_eL"]
    return {"Q": o["Q"], "E": o["E"], "eps": aux["eps"], "K": K, "kappa": kappa, "a": a, "tau_eff": tau,
            "catch": h * aux["catch_H"] + (1 - h) * aux["catch_L"], "Pi": aux["thru"] * tau / K,
            "e_new": (aux["adm_eH"] + aux["adm_eL"]) / np.maximum(I, 1e-9), "refresh": aux["refresh"],
            "badfix": np.clip(p["p_badfix"] * (o["E"] / p["E0"]) ** (-p["beta_E_upd"]), 0, 1)}


def q(x):
    return {f"p{k}": float(np.percentile(x, k)) for k in (10, 50, 90)}


def rho(a, b):
    return float(spearmanr(a, b).statistic)


def main():
    p, _ = sample()
    Q0 = q0(p)
    ends = {s: end_state(p, lev) for s, lev in SCENARIOS.items()}
    res = {"scenarios": {s: {"Pi": q(e["Pi"]), "tau_eff_months": q(e["tau_eff"]), "kappa": q(e["kappa"]),
                             "share_Q_ratio_below_0.95": float(np.mean(e["Q"] / Q0 < 0.95))}
                         for s, e in ends.items()}}
    p0 = dict(p)
    p0["mu"] = np.zeros_like(p["mu"])
    D, D0 = ends["D_adaptive"], end_state(p0, SCENARIOS["D_adaptive"])
    d_catch = D["catch"] - D0["catch"]
    dq = (D["Q"] - D0["Q"]) / Q0
    Pi = 0.5 * (D["Pi"] + D0["Pi"])
    tau = 0.5 * (D["tau_eff"] + D0["tau_eff"])
    K = 0.5 * (D["K"] + D0["K"])
    pred_review = D["eps"] * Pi * d_catch / Q0
    pred = pred_review - 0.5 * (D["refresh"] + D0["refresh"]) * (D["badfix"] - D0["badfix"]) * tau / K / Q0
    dE = (D["E"] - D0["E"]) / p["E0"]
    big = dE <= -0.10
    de_new = D["e_new"] - D0["e_new"]
    res["matched_mu0_D"] = {
        "n_material_loss": int(big.sum()),
        "delta_Q_ratio_simulated": q(dq),
        "delta_Q_ratio_predicted_review_channel": q(pred_review),
        "delta_Q_ratio_predicted_two_channels": q(pred),
        "spearman_review_channel": rho(pred_review, dq),
        "spearman_two_channels": rho(pred, dq),
        "median_simulated_over_predicted_material_loss": float(np.median(np.abs(dq[big]) / np.maximum(np.abs(pred[big]), 1e-12))),
        "review_channel_share_material_loss": q(pred_review[big] / np.where(pred[big] == 0, np.nan, pred[big])),
        "ratio_abs_dQ_to_abs_de_new_material_loss": q(np.abs(D["Q"] - D0["Q"])[big] / np.maximum(np.abs(de_new[big]), 1e-12)),
    }
    res["decomposition_material_loss"] = {
        "delta_E_ratio": q(dE[big]), "eps": q(D["eps"][big]), "Pi": q(Pi[big]),
        "abs_delta_catch": q(np.abs(d_catch[big])), "delta_catch_per_unit_E_ratio": q(d_catch[big] / dE[big]),
        "kappa_per_month_all_runs": q(D["kappa"]), "a_per_month_all_runs": q(D["a"])}
    sd_q, sd_e = float(np.std(D0["Q"] / Q0)), float(np.std(D0["e_new"]))
    res["signal_to_noise_material_loss"] = {"quality": q(np.abs(dq[big]) / sd_q),
                                            "new_admission_error_share": q(np.abs(de_new[big]) / sd_e)}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "e5_concealment.json").write_text(json.dumps(res, indent=1))
    m = res["matched_mu0_D"]
    print("simulated", m["delta_Q_ratio_simulated"]["p50"], "predicted", m["delta_Q_ratio_predicted_two_channels"]["p50"],
          "spearman", round(m["spearman_two_channels"], 3))


if __name__ == "__main__":
    main()
