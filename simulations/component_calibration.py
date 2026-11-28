"""Exploratory benchmark-constrained component calibration, not organization validation."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.stats import beta
from model.integrate import simulate
from model.params import table
from model.scenarios import SCENARIOS
from simulations.helpers import q0
from simulations.core import sample

ROOT = Path(__file__).resolve().parents[1]
DAT = ROOT / "data/calibration"
OUT = ROOT / "output/calibration"
SEED = 20261122
N_FIT = 512
TARGET = 1 - np.exp(-0.163)
END_TARGET = .25


def perturb(p, scale):
    return {**p, "x_hum": np.clip(p["x_hum"] * scale, 0, 1)}


def error_draws(cells, n, seed):
    # Balanced model/task mixture; no inference of market shares or pooled independent responses.
    rng = np.random.default_rng(seed)
    ix = np.resize(np.arange(len(cells)), n)
    rng.shuffle(ix)
    a, b = cells.k.to_numpy()[ix], cells.n.to_numpy()[ix]
    return beta.ppf(rng.uniform(size=n), a + .5, b - a + .5)


def behavior(p, scale):
    p = perturb(p, scale)
    r = simulate(p, SCENARIOS["A_weak"], horizon=6, record_every=.125,
                 record_keys=["Hc", "U"])
    tr = r["trace"]
    decline = 1 - tr["Hc"] / p["h0"]
    # Mean six-month flow relative to the no-adoption human contribution h0.
    # Trapezoid includes the launch month transition.
    time_avg = np.trapezoid(decline, tr["t"], axis=0) / 6
    return float(time_avg.mean()), float(decline[-1].mean())


def heldout(cells):
    # Model-specific rate estimated from other tasks; task-generalization check.
    rows = []
    for task in cells.task.unique():
        train, test = cells[cells.task != task], cells[cells.task == task]
        for row in test.itertuples():
            x = train[train.model == row.model]
            pred = float(((x.k + .5) / (x.n + 1)).mean())
            obs = row.k / row.n
            rows.append({"task": task, "model": row.model, "observed": obs,
                         "predicted": pred, "prior_midpoint": .185})
    df = pd.DataFrame(rows)
    return df, {"mae": float(abs(df.observed-df.predicted).mean()),
                "prior_mae": float(abs(df.observed-df.prior_midpoint).mean()),
                "n_cells": len(df)}


def metrics(p, o):
    e, q = o["E"]/p["E0"], o["Q"]/q0(p)
    return {"divergence": float(((q>=.95)&(e<.9)).mean()),
            "below_half": float((e<.5).mean()),
            "median_expertise_loss": float(np.median(1-e)),
            "p90_expertise_loss": float(np.quantile(1-e,.9)),
            "median_quality_ratio": float(np.median(q)),
            "median_net": float(np.median(o["net"])),
            "median_harm": float(np.median(o["harm"])),
            "floor_hits": int(o["floor_hits"])}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    cells = pd.read_csv(DAT/"ragtruth_counts.csv")
    targets = pd.read_csv(DAT/"behavior_targets.csv")
    assert abs(targets.value.iloc[0]-TARGET)<1e-7
    assert targets.value.iloc[1] == END_TARGET
    a = pd.read_csv(ROOT/"results/runs_mc_retrieval.csv")
    assert len(a)==5000 and a.run.is_unique
    orig = {k:a["p__"+k].to_numpy(float) for k in table()}
    fit, _ = sample(N_FIT, seed=SEED)
    # Only the scalar displacement multiplier is fit; usage time and other parameters stay at their priors.
    # Fit to platform aggregate conditional on the model's assumed adoption and weak review regime.
    before = behavior(fit, 1.)
    scale = brentq(lambda s: behavior(fit,s)[0]-TARGET,.0,20.,xtol=1e-6)
    fitted = behavior(fit, scale)
    val, _ = sample(N_FIT, seed=SEED+1)
    val_result = behavior(val, scale)
    summary = {"n_vectors":len(a),"seed":SEED,"status":"exploratory component calibration; no target organization observations",
               "behavior":{"fit_vectors":N_FIT,"fit_target":TARGET,"month6_check":END_TARGET,
               "scale":scale,"before_average":before[0],"before_month6":before[1],
               "fit_average":fitted[0],"fit_month6":fitted[1],
               "new_vector_average":val_result[0],"new_vector_month6":val_result[1],
               "new_vector_month6_error":val_result[1]-END_TARGET},
               "arms":{}}
    base_o = {"E":a["D_adaptive__E"].to_numpy(),"Q":a["D_adaptive__Q"].to_numpy(),
              "net":a["D_adaptive__net"].to_numpy(),"harm":a["D_adaptive__harm"].to_numpy(),"floor_hits":0}
    summary["original_D"] = metrics(orig,base_o)
    # Historical CSV does not record floor events.
    summary["original_D"].pop("floor_hits")
    names = list(SCENARIOS)[:4]
    old_w = np.argmax(a[[n+"__net" for n in names]].to_numpy(),axis=1)
    summary["original_winner_share_A_to_D"]={n:float((old_w==i).mean()) for i,n in enumerate(names)}
    for arm, chosen in [("GPT_models",cells[cells.model.str.startswith("GPT")]),("all_six_models",cells)]:
        df, ho = heldout(chosen)
        df.to_csv(OUT/f"{arm}_task_holdout.csv",index=False)
        p = perturb(orig, scale)
        p["eps0"] = error_draws(chosen,len(a),SEED+2)
        rates = p["eps0"]
        info = {"eps0_p05_p50_p95":np.quantile(rates,[.05,.5,.95]).tolist(),
                "eps0_mean":float(rates.mean()),"eps0_above_original_max":float((rates>.35).mean()),
                "eps0_above_model_clip":float((rates>.95).mean()),
                "x_hum_p05_p50_p95":np.quantile(p["x_hum"],[.05,.5,.95]).tolist(),
                "x_hum_above_original_max":float((p["x_hum"]>.70).mean()),
                "x_hum_clipped_at_one":float((p["x_hum"]==1).mean()),"task_holdout":ho,"scenarios":{}}
        table_out = {"run":a.run,"eps0":p["eps0"],"x_hum":p["x_hum"]}
        results = {}
        for name,lev in SCENARIOS.items():
            o = simulate(p,lev)
            info["scenarios"][name]=metrics(p,o)
            results[name]=o
            for k in ["E","Q","net","harm"]:
                table_out[f"{name}__{k}"]=o[k]
            print(arm,name,info["scenarios"][name],flush=True)
        names = list(SCENARIOS)[:4]
        w = np.argmax(np.vstack([results[n]["net"] for n in names]),axis=0)
        info["winner_share_A_to_D"]={n:float((w==i).mean()) for i,n in enumerate(names)}
        # Paired policy effect and the D vulnerability statistic.
        info["E_minus_D_median_expertise"] = float(np.median(results["E_adaptive_expertise"]["E"]-results["D_adaptive"]["E"]))
        summary["arms"][arm]=info
        pd.DataFrame(table_out).to_csv(OUT/f"{arm}_runs.csv",index=False)
    (OUT/"summary.json").write_text(json.dumps(summary,indent=2)+"\n")
    print(json.dumps(summary,indent=2),flush=True)

if __name__=="__main__":
    main()
