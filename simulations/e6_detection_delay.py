"""E6: detection of expertise decline by monitoring indicator (protocol: protocols/E6_detection_delay.md).

Adaptive governance (D) with and without expertise decay on the same parameter sets, measured quarterly.
Each alarm threshold is set so that a fixed share of runs without decay raise a false alarm.
"""
import json

import numpy as np
from scipy.special import ndtr

from simulations.helpers import ROOT, sample
from model.integrate import simulate
from model.scenarios import SCENARIOS

OUT = ROOT / "output" / "kmrp"
KEYS = ["Q", "E", "adm_c", "adm_eH", "adm_eL", "catch_H", "catch_L", "flags", "G"]
NOISE_SEED = 20261128
E_ONSET = 0.90
SEVERE = 0.75
BASE_IDX = 1  # month 3
SIGN = {"Q": -1, "e_new": +1, "catch_op": -1, "flags_per_draft": -1, "hit_std": -1}  # +1: a rise is deterioration


def traces(p, mu_off):
    pp = dict(p)
    if mu_off:
        pp["mu"] = np.zeros_like(p["mu"])
    o = simulate(pp, SCENARIOS["D_adaptive"], record_every=3, record_keys=KEYS)
    tr = {k: np.asarray(v) for k, v in o["trace"].items()}
    h = p["h"]
    I = tr["adm_c"] + tr["adm_eH"] + tr["adm_eL"]
    ind = {
        "Q": tr["Q"],
        "e_new": (tr["adm_eH"] + tr["adm_eL"]) / np.maximum(I, 1e-12),
        "catch_op": h * tr["catch_H"] + (1 - h) * tr["catch_L"],
        "flags_per_draft": tr["flags"] / np.maximum(tr["G"], 1e-12),
        "hit_std": ndtr(p["d_deep"] * (tr["E"] / p["E0"]) ** p["beta_E"] / 2 - p["c0"]),
    }
    return tr["t"], tr["E"] / p["E0"], ind, tr


def measure(ind, tr, n_items, rng):
    """Quarterly measurements with binomial sampling error; n_items None means no sampling error."""
    if n_items is None:
        return {k: v.copy() for k, v in ind.items()}
    m = {k: rng.binomial(n_items, np.clip(ind[k], 0, 1)) / n_items for k in ("Q", "e_new", "catch_op", "hit_std")}
    m["flags_per_draft"] = rng.poisson(np.maximum(tr["flags"] * 3.0, 0)) / np.maximum(tr["G"] * 3.0, 1e-12)
    return m


def pooled(ind, tr, n_items, rng, window=4):
    """Trailing four-quarter mean with a larger month-3 baseline (added after the primary run; see protocol)."""
    m = measure(ind, tr, n_items, rng)
    out = {}
    for k, v in m.items():
        r = np.empty_like(v)
        for i in range(v.shape[0]):
            lo = max(BASE_IDX + 1, i - window + 1) if i > BASE_IDX else i
            r[i] = v[lo:i + 1].mean(axis=0)
        out[k] = r
    base = measure({k: v[BASE_IDX:BASE_IDX + 1] for k, v in ind.items()},
                   {k: v[BASE_IDX:BASE_IDX + 1] * (window if k in ("flags", "G") else 1) for k, v in tr.items()},
                   n_items * window, rng)
    for k in out:
        out[k][BASE_IDX] = base[k][0]
    return out


def first_alarm(dev, theta, t):
    hit = dev[BASE_IDX + 1:] > theta
    idx = np.argmax(hit, axis=0) + BASE_IDX + 1
    return np.where(hit.any(axis=0), t[idx], np.nan)


def deterioration(m, k):
    v = m[k]
    return SIGN[k] * (v - v[BASE_IDX])


def evaluate(t, er, m_dec, m_nod, fa):
    onset_hit = er < E_ONSET
    declined = onset_hit.any(axis=0)
    onset = np.where(declined, t[np.argmax(onset_hit, axis=0)], np.nan)
    severe = er[-1] < SEVERE
    out = {"n_declined": int(declined.sum()), "n_severe": int((declined & severe).sum()),
           "onset_months": {f"p{q}": float(np.nanpercentile(onset, q)) for q in (25, 50, 75)}}
    for k in SIGN:
        d_nod = deterioration(m_nod, k)
        theta = float(np.quantile(np.nanmax(d_nod[BASE_IDX + 1:], axis=0), 1 - fa))
        a_dec = first_alarm(deterioration(m_dec, k), theta, t)
        a_nod = first_alarm(d_nod, theta, t)
        det = declined & ~np.isnan(a_dec)
        sev = declined & severe
        r = {
            "theta": theta,
            "false_alarm_share_no_decay": float(np.mean(~np.isnan(a_nod))),
            "detected_share_declined": float(det.sum() / max(declined.sum(), 1)),
            "within_12m_of_onset_share_declined": float(np.mean((a_dec - onset)[declined] <= 12)),
            "delay_months": {f"p{q}": float(np.percentile((a_dec - onset)[det], q)) for q in (25, 50, 75)} if det.any() else None,
            "alarm_share_non_declined_decay_runs": float(np.mean(~np.isnan(a_dec[~declined]))),
            "detected_share_severe": float(np.mean(~np.isnan(a_dec[sev]))),
            "within_12m_share_severe": float(np.mean((a_dec - onset)[sev] <= 12)),
        }
        r["early_warning"] = r["within_12m_of_onset_share_declined"] >= 0.5
        r["uninformative"] = r["detected_share_declined"] - r["alarm_share_non_declined_decay_runs"] <= 0.10
        out[k] = r
    return out


def main():
    p, _ = sample()
    t, er_dec, ind_dec, tr_dec = traces(p, mu_off=False)
    _, er_nod, ind_nod, tr_nod = traces(p, mu_off=True)
    res = {"n_runs": int(er_dec.shape[1]),
           "no_decay_arm_min_E_ratio_p10": float(np.percentile(er_nod.min(axis=0), 10)), "designs": {}}
    for n_items in (200, 50, 1000, None):
        for fa in (0.10, 0.05, 0.20):
            if n_items != 200 and fa != 0.10:
                continue
            rng = np.random.default_rng(NOISE_SEED)
            m_dec, m_nod = measure(ind_dec, tr_dec, n_items, rng), measure(ind_nod, tr_nod, n_items, rng)
            res["designs"][f"n={n_items if n_items else 'none'}|fa={fa}"] = evaluate(t, er_dec, m_dec, m_nod, fa)
    for n_items in (200, 50):
        rng = np.random.default_rng(NOISE_SEED)
        m_dec, m_nod = pooled(ind_dec, tr_dec, n_items, rng), pooled(ind_nod, tr_nod, n_items, rng)
        res["designs"][f"pooled n={n_items}|fa=0.1"] = evaluate(t, er_dec, m_dec, m_nod, 0.10)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "e6_detection_delay.json").write_text(json.dumps(res, indent=1))
    for key, r in res["designs"].items():
        print(key, {k: round(r[k]["detected_share_declined"], 2) for k in SIGN})


if __name__ == "__main__":
    main()
