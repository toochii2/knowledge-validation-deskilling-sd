import numpy as np
import pandas as pd

from simulations.helpers import ROOT, SCENARIOS, SRC, pct, q0, sample, save, share, spearman
from model.integrate import simulate

Q_THR, E_THR = 0.95, 0.90
Q_SENS, E_SENS = (0.90, 1.00), (0.80, 0.95)
SCEN = list(SCENARIOS)


def quadrants(qr, er, qt=Q_THR, et=E_THR):
    acc, ret = qr >= qt, er >= et
    return {"acceptable_retained": share(acc & ret), "acceptable_declined (divergence)": share(acc & ~ret),
            "unacceptable_retained": share(~acc & ret), "unacceptable_declined": share(~acc & ~ret)}


def run(p, opts=None, record=False):
    out = {}
    for s in SCEN:
        o = simulate(p, SCENARIOS[s], opts=opts, record_every=1 if record and s == "D_adaptive" else None,
                     record_keys=["Q", "E"] if record and s == "D_adaptive" else None)
        out[s] = o
    return out


def main():
    p, _ = sample()
    Q0, E0 = q0(p), p["E0"]
    base = run(p, record=True)
    z = np.load(ROOT / "output" / "runs" / "mc_retrieval.npz")
    same = all(np.array_equal(z[f"{s}__E"], base[s]["E"]) and np.array_equal(z[f"{s}__Q"], base[s]["Q"]) for s in SCEN)
    res = {"n_vectors": int(len(Q0)), "thresholds": {"Q_ratio_acceptable": Q_THR, "E_ratio_retained": E_THR},
           "matches_saved_paper_runs": bool(same), "launch_quality_Q0": pct(Q0), "scenarios": {}}
    rows = []
    for s in SCEN:
        qr, er = base[s]["Q"] / Q0, base[s]["E"] / E0
        det = er ** p["beta_E"]
        d = {"Q_ratio": pct(qr), "E_ratio": pct(er), "detection_multiplier": pct(det),
             "spearman_Q_E": spearman(qr, er), "primary": quadrants(qr, er),
             "sensitivity": {f"Q>={qt}|E>={et}": quadrants(qr, er, qt, et)["acceptable_declined (divergence)"]["share"]
                             for qt in (Q_THR,) + Q_SENS for et in (E_THR,) + E_SENS},
             "value_ratio_to_A": pct(base[s]["value"] / base["A_weak"]["value"])}
        res["scenarios"][s] = d
        rows.append(pd.DataFrame({"scenario": s, "vector": np.arange(len(qr)), "Q_ratio": qr, "E_ratio": er,
                                  "detection_multiplier": det}))
    pd.concat(rows).to_csv(SRC / "E1_paired_Q_E_ratios_96m.csv.gz", index=False)
    tr = base["D_adaptive"]["trace"]
    t = np.asarray(tr["t"])
    res["D_time_course"] = {}
    for m in (24, 48, 72, 96):
        i = int(np.argmin(np.abs(t - m)))
        res["D_time_course"][str(m)] = quadrants(tr["Q"][i] / Q0, tr["E"][i] / E0)["acceptable_declined (divergence)"]
    p0 = dict(p)
    p0["mu"] = np.zeros_like(p["mu"])
    d0 = simulate(p0, SCENARIOS["D_adaptive"])
    dD = base["D_adaptive"]
    dq = dD["Q"] / Q0 - d0["Q"] / Q0
    de = dD["E"] / E0 - d0["E"] / E0
    res["matched_mu0_D"] = {
        "delta_E_ratio": pct(de), "delta_Q_ratio": pct(dq),
        "share_E_ratio_lower_by_0.05": share(de <= -0.05)["share"],
        "share_Q_ratio_lower_by_0.01": share(dq <= -0.01)["share"],
        "among_E_lower_by_0.10": {"n": int((de <= -0.10).sum()),
                                  "median_delta_Q_ratio": float(np.median(dq[de <= -0.10])) if (de <= -0.10).any() else None,
                                  "share_delta_Q_ratio_above_-0.01": float(np.mean(dq[de <= -0.10] > -0.01)) if (de <= -0.10).any() else None},
        "note": "Paired difference D minus D with mu = 0 on the same vectors: the within-model effect of expertise decay."}
    pd.DataFrame({"vector": np.arange(len(dq)), "delta_E_ratio": de, "delta_Q_ratio": dq}).to_csv(
        SRC / "E1_matched_mu0_D.csv.gz", index=False)
    res["variants"] = {}
    for name, opts in (("reliance_from_launch", {"reliance_from_launch": True}),
                       ("practice_activity", {"practice_activity": True})):
        v = run(p, opts=opts)
        res["variants"][name] = {s: {"primary": quadrants(v[s]["Q"] / Q0, v[s]["E"] / E0),
                                     "E_ratio": pct(v[s]["E"] / E0), "spearman_Q_E": spearman(v[s]["Q"] / Q0, v[s]["E"] / E0)}
                                 for s in ("B_strict", "D_adaptive", "E_adaptive_expertise")}
    save("E1_divergence.json", res)
    for s in SCEN:
        q = res["scenarios"][s]["primary"]
        print(s, {k: round(v["share"], 3) for k, v in q.items()}, "rho", round(res["scenarios"][s]["spearman_Q_E"], 2))
    print("time course D", {k: round(v["share"], 3) for k, v in res["D_time_course"].items()})
    print("mu0", res["matched_mu0_D"])
    for n, v in res["variants"].items():
        print(n, {s: round(x["primary"]["acceptable_declined (divergence)"]["share"], 3) for s, x in v.items()})
    print("matches saved runs", same)


if __name__ == "__main__":
    main()
