"""Exploratory post-review robustness analyses using archived paired vectors."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from model.integrate import simulate
from model.params import table
from model.scenarios import SCENARIOS
from simulations.helpers import q0, spearman
from simulations.e3_shock import run, outcomes, SHOCKS

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "output" / "additional_sensitivity"
D = SCENARIOS["D_adaptive"]


def median(a):
    return float(np.median(a))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    archived = pd.read_csv(ROOT / "results/runs_mc_retrieval.csv")
    p = {k: archived["p__"+k].to_numpy(float) for k in table()}
    n = len(archived)
    assert n == 5000 and archived.run.is_unique
    Q0, E0 = q0(p), p["E0"]
    base = simulate(p, D, record_every=1, record_keys=["Q", "E"])
    for key in ("Q", "E"):
        np.testing.assert_allclose(base[key], archived["D_adaptive__"+key], rtol=1e-9, atol=1e-10)
    print("Archived baseline Q/E reproduced", flush=True)
    t = base["trace"]["t"]
    tr = base["trace"]
    time_rows = []
    for start in (1, 24):
        m = t >= start
        x = rankdata(tr["Q"][m], axis=0)
        y = rankdata(tr["E"][m], axis=0)
        x -= x.mean(axis=0)
        y -= y.mean(axis=0)
        den = np.sqrt((x*x).sum(axis=0)*(y*y).sum(axis=0))
        rho = np.divide((x*y).sum(axis=0), den, out=np.full(n, np.nan), where=den>0)
        time_rows.append(pd.DataFrame({"vector": archived.run, "start_month": start, "rho": rho}))
    time = pd.concat(time_rows, ignore_index=True)
    time.to_csv(OUT / "within_run_correlation.csv", index=False)
    print("Within-run correlations:", time.groupby("start_month").rho.quantile([.1,.5,.9]).to_dict(), flush=True)
    shock = SHOCKS["primary +0.15 for 6 months"]
    beta_rows = []
    for beta in ("sampled", 0, .5, 1, 2):
        q = dict(p)
        if beta != "sampled":
            q["beta_E"] = np.full(n, float(beta))
        o = base if beta == "sampled" else simulate(q, D)
        qr, er = o["Q"]/Q0, o["E"]/E0
        normal = outcomes(run(q, "D_adaptive", {"eps_shock": shock}), run(q, "D_adaptive", {}), shock, E0)
        reset = outcomes(run(q, "D_adaptive", {"eps_shock": shock, "E_reset_at": 96}),
                         run(q, "D_adaptive", {"E_reset_at": 96}), shock, E0)
        exposure, reset_exposure = normal["excess_exposure"], reset["excess_exposure"]
        red = np.divide(exposure-reset_exposure, exposure, out=np.full(n, np.nan), where=exposure>0)
        df = pd.DataFrame({"vector": archived.run, "beta_E": str(beta), "Q_ratio": qr,
                           "E_ratio": er, "divergence": (qr>=.95)&(er<.9),
                           "excess_exposure": exposure, "reset_excess_exposure": reset_exposure,
                           "paired_relative_reduction": red})
        beta_rows.append(df)
        print("beta", beta, "divergence", df.divergence.mean(), "rho", spearman(qr, er),
              "shock reduction", df.paired_relative_reduction.median(), flush=True)
    beta = pd.concat(beta_rows, ignore_index=True)
    beta.to_csv(OUT / "beta_E_sweep.csv", index=False)
    cap_rows = []
    for mult in (1, 2, 4, 8, 16):
        q = dict(p)
        # Initial expert-hour pool = g_max*U_ref*t_deep/rho. rho is used only here.
        q["rho"] = p["rho"]/mult
        a = simulate(q, D.with_(preserve=0))
        b = simulate(q, D.with_(preserve=.10))
        cap_rows.append(pd.DataFrame({
            "vector": archived.run, "capacity_multiplier": mult,
            "shortfall_fraction_no_reserve": a["avg_H_shortfall"]/a["avg_H_pool"],
            "shortfall_fraction_reserve": b["avg_H_shortfall"]/b["avg_H_pool"],
            "practice_share": b["avg_H_pres"]/b["avg_H_pool"],
            "delta_E_ratio": (b["E"]-a["E"])/E0,
            "delta_net": b["net"]-a["net"],
            "delta_high_risk_exposure": b["avg_errH_rate"]-a["avg_errH_rate"],
        }))
        print("capacity", mult, cap_rows[-1].median(numeric_only=True).to_dict(), flush=True)
    cap = pd.concat(cap_rows, ignore_index=True)
    cap.to_csv(OUT / "capacity_reservation.csv", index=False)
    summary = {"n":n, "status":"exploratory, not pre-declared", "beta_E":{}, "capacity":{}, "within_run":{}}
    for k,g in beta.groupby("beta_E", sort=False):
        summary["beta_E"][k] = {"divergence_share":float(g.divergence.mean()),
            "cross_run_rho":spearman(g.Q_ratio,g.E_ratio), "median_E_ratio":median(g.E_ratio),
            "median_paired_shock_reduction_positive_excess_only":float(g.paired_relative_reduction.median()),
            "n_positive_excess":int(g.paired_relative_reduction.notna().sum())}
    for k,g in cap.groupby("capacity_multiplier"):
        summary["capacity"][str(k)] = {**{c:median(g[c]) for c in g.columns if c not in ("vector","capacity_multiplier")},
            "share_shortfall_below_1pct":float((g.shortfall_fraction_reserve<.01).mean()),
            "share_net_lower":float((g.delta_net<0).mean())}
    for k,g in time.groupby("start_month"):
        summary["within_run"][str(k)] = {"n_defined":int(g.rho.notna().sum()), "p10":float(g.rho.quantile(.1)),
            "median":float(g.rho.median()), "p90":float(g.rho.quantile(.9))}
    (OUT/"summary.json").write_text(json.dumps(summary, indent=2)+"\n")


if __name__ == "__main__":
    main()
