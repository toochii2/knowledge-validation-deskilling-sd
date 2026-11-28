import numpy as np
import pandas as pd

from simulations.helpers import SCENARIOS, SRC, pct, sample, save
from model.integrate import simulate

T0, H = 96.0, 120.0
SHOCKS = {"primary +0.15 for 6 months": (T0, 6.0, 0.15), "sensitivity +0.30 for 6 months": (T0, 6.0, 0.30),
          "sensitivity +0.15 for 12 months": (T0, 12.0, 0.15)}
KEYS = ["Q", "E", "harm_rate", "adm_eH", "adm_eL", "catch_H", "H_review", "H_pool", "H_triage", "H_fix", "H_upd", "H_pres"]
REC = 0.25


def trap(y, t, a, b):
    m = (t >= a - 1e-9) & (t <= b + 1e-9)
    return np.trapezoid(y[m], t[m], axis=0)


def run(p, scen, opts, dt=None):
    kw = {"dt": dt} if dt else {}
    o = simulate(p, SCENARIOS[scen], horizon=H, opts=opts, record_every=REC, record_keys=KEYS, **kw)
    tr = {k: np.asarray(v) for k, v in o["trace"].items()}
    tr["floor_hits"] = o["floor_hits"]
    return tr


def outcomes(sh, base, shock, E0):
    t = sh["t"]
    t1 = shock[0] + shock[1]
    i0 = int(np.argmin(np.abs(t - shock[0])))
    w = (t >= shock[0]) & (t < t1)
    adm = sh["adm_eH"] + sh["adm_eL"]
    adm0 = base["adm_eH"] + base["adm_eL"]
    gap = base["Q"] - sh["Q"]
    post = t >= t1
    rec = np.full(gap.shape[1], np.nan)
    tp = t[post]
    gp = gap[post]
    ok = gp <= 0.01
    for j in range(gp.shape[1]):
        bad = np.where(~ok[:, j])[0]
        if len(bad) == 0:
            rec[j] = 0.0
        elif bad[-1] < len(tp) - 1:
            rec[j] = tp[bad[-1] + 1] - t1
    return {"E_ratio_at_onset": sh["E"][i0] / E0,
            "catch_H_during_shock": sh["catch_H"][w].mean(axis=0),
            "erroneous_admitted_during_shock": trap(adm, t, shock[0], t1),
            "excess_erroneous_admitted": trap(adm - adm0, t, shock[0], t1),
            "excess_exposure": trap(sh["harm_rate"] - base["harm_rate"], t, shock[0], H),
            "max_Q_drop_vs_noshock": gap[t >= shock[0]].max(axis=0),
            "recovery_months": rec}


def summ(o):
    out = {}
    for k, v in o.items():
        v = np.asarray(v, float)
        fin = v[np.isfinite(v)]
        out[k] = {**pct(fin), "n_finite": int(fin.size)} if fin.size else {"n_finite": 0}
        if k == "recovery_months":
            out[k]["censored_share"] = float(np.mean(~np.isfinite(v)))
    return out


def paired(a, b, k):
    d = np.asarray(a[k], float) - np.asarray(b[k], float)
    f = np.isfinite(d)
    return {**pct(d[f]), "share_a_lower": float(np.mean(d[f] < 0)), "n": int(f.sum())}


def main():
    p, _ = sample()
    E0 = p["E0"]
    res = {"n_vectors": int(len(E0)), "shocks": {}, "checks": {}}
    rows = []
    for sname, shock in SHOCKS.items():
        primary = sname.startswith("primary")
        arms = {}
        base = {}
        scen_list = list(SCENARIOS) if primary else ["B_strict", "D_adaptive", "E_adaptive_expertise"]
        for s in scen_list:
            base[s] = run(p, s, {})
            sh = run(p, s, {"eps_shock": shock})
            arms[s] = outcomes(sh, base[s], shock, E0)
            if primary:
                res["checks"][f"floor_hits_{s}"] = int(sh["floor_hits"])
                pool = sh["H_review"] + sh["H_triage"] + sh["H_fix"] + sh["H_upd"] + sh["H_pres"]
                res["checks"][f"max_hour_identity_error_{s}"] = float(np.max(np.abs(pool - sh["H_pool"])))
        bR = run(p, "D_adaptive", {"E_reset_at": T0})
        sR = run(p, "D_adaptive", {"E_reset_at": T0, "eps_shock": shock})
        arms["D_expertise_reset_at_onset"] = outcomes(sR, bR, shock, E0)
        if primary:
            q = dict(p)
            q["beta_E"] = np.zeros_like(p["beta_E"])
            arms["D_detection_independent_of_expertise"] = outcomes(run(q, "D_adaptive", {"eps_shock": shock}),
                                                                   run(q, "D_adaptive", {}), shock, E0)
        S = {a: summ(o) for a, o in arms.items()}
        comps = {}
        for a, b in (("D_adaptive", "B_strict"), ("D_adaptive", "E_adaptive_expertise"),
                     ("D_adaptive", "D_expertise_reset_at_onset")):
            comps[f"{a} minus {b}"] = {k: paired(arms[a], arms[b], k) for k in
                                       ("excess_exposure", "excess_erroneous_admitted", "max_Q_drop_vs_noshock",
                                        "recovery_months", "E_ratio_at_onset", "catch_H_during_shock")}
        dD = np.asarray(arms["D_adaptive"]["excess_exposure"])
        dR = np.asarray(arms["D_expertise_reset_at_onset"]["excess_exposure"])
        comps["expertise_share_of_D_excess_exposure"] = {
            "median_ratio_reset_to_D": float(np.median(dR / np.maximum(dD, 1e-12))),
            "median_abs_difference_over_median_D": float(np.median(dD - dR) / max(np.median(dD), 1e-12))}
        res["shocks"][sname] = {"shock": shock, "arms": S, "comparisons": comps}
        if primary:
            for a, o in arms.items():
                rows.append(pd.DataFrame({"arm": a, "vector": np.arange(len(E0)), **{k: np.asarray(v) for k, v in o.items()}}))
    pd.concat(rows).to_csv(SRC / "E3_shock_primary.csv.gz", index=False)
    sub = {k: v[:200] for k, v in p.items()}
    sh = SHOCKS["primary +0.15 for 6 months"]
    a = outcomes(run(sub, "D_adaptive", {"eps_shock": sh}), run(sub, "D_adaptive", {}), sh, sub["E0"])
    b = outcomes(run(sub, "D_adaptive", {"eps_shock": sh}, dt=0.0625), run(sub, "D_adaptive", {}, dt=0.0625), sh, sub["E0"])
    res["checks"]["dt_halving_max_abs_change_excess_exposure"] = float(np.max(np.abs(a["excess_exposure"] - b["excess_exposure"])))
    res["checks"]["dt_halving_median_excess_exposure"] = float(np.median(a["excess_exposure"]))
    s50 = {k: v[:50] for k, v in p.items()}
    r1 = run(s50, "D_adaptive", {"eps_shock": sh})
    r2 = run(s50, "D_adaptive", {"eps_shock": sh})
    res["checks"]["deterministic_replay_identical"] = bool(all(np.array_equal(r1[k], r2[k]) for k in KEYS))
    prim = pd.concat(rows)
    dD = prim[prim.arm == "D_adaptive"].set_index("vector")
    dR = prim[prim.arm == "D_expertise_reset_at_onset"].set_index("vector")
    tail = {"note": "Exploratory, not in the frozen protocol: the same comparison restricted to vectors with low "
                    "expertise at onset."}
    for lab, m in (("E_ratio<0.7", dD.E_ratio_at_onset < 0.7), ("E_ratio<0.5", dD.E_ratio_at_onset < 0.5),
                   ("all", dD.E_ratio_at_onset > -1)):
        r = (dR.excess_exposure[m] / dD.excess_exposure[m]).median()
        tail[lab] = {"n": int(m.sum()), "median_ratio_reset_to_D": float(r), "median_reduction_share": float(1 - r)}
    res["exploratory_not_predeclared_tail"] = tail
    save("E3_shock.json", res)
    P = res["shocks"]["primary +0.15 for 6 months"]
    for arm, s in P["arms"].items():
        print(arm, {k: round(v.get("p50", np.nan), 4) for k, v in s.items()}, "censored", s["recovery_months"].get("censored_share"))
    for k, v in P["comparisons"].items():
        print(k, v if "share" in k else {kk: (round(vv["p50"], 4), round(vv["share_a_lower"], 3)) for kk, vv in v.items()})
    print(res["checks"])


if __name__ == "__main__":
    main()
