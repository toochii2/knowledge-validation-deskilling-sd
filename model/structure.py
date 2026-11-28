import numpy as np
from scipy.special import ndtr

from .levers import Levers, allocate_hours

STOCKS = ["B", "Kc", "KeH", "KeL", "Ko", "A", "Sft", "T", "R", "U", "E", "V"]

UNITS = {
    "B": "items", "Kc": "items", "KeH": "items", "KeL": "items", "Ko": "items",
    "A": "items", "Sft": "1", "T": "1", "R": "1", "U": "1", "E": "1", "V": "FTE",
    "G": "items/month", "Hc": "items/month", "inflow_B": "items/month", "direct": "items/month",
    "thru": "items/month", "adm_c": "items/month", "adm_eH": "items/month", "adm_eL": "items/month",
    "rejected": "items/month", "obsol": "items/month", "refresh": "items/month", "fixes": "items/month",
    "flags": "flags/month",
    "H_pool": "expert-hours/month", "H_review": "expert-hours/month", "H_triage": "expert-hours/month",
    "H_fix": "expert-hours/month", "H_upd": "expert-hours/month", "H_pres": "expert-hours/month",
    "Q": "1", "s": "1", "eps": "1", "P": "1", "W": "months", "util": "1", "t_nom": "expert-hours/item",
    "t_act": "expert-hours/item", "d_deep": "1", "d_light": "1", "c": "1", "catch_H": "1", "catch_L": "1",
    "false_rej": "1",
}


def initial_state(p, lev: Levers):
    n = len(p["K0"])
    h = p["h"]
    a = p["h0"] / p["K0"]
    pbf = np.clip(p["p_badfix"], 0, 1)
    f = p["phi"] * p["fb_base"] * p["U_ref"] * p["p_fix"]
    u = p["upd_base"]
    Kc, Ke, Ko = np.empty(n), np.empty(n), np.empty(n)
    for i in range(n):
        M = np.array([[-(p["delta"][i] + a[i]), f[i], u[i] * (1 - pbf[i])],
                      [0.0, -(a[i] + f[i]), u[i] * pbf[i]],
                      [p["delta"][i], 0.0, -(u[i] + a[i])]])
        rhs = -np.array([p["h0"][i] * (1 - p["eps_h"][i]), p["h0"][i] * p["eps_h"][i], 0.0])
        Kc[i], Ke[i], Ko[i] = np.linalg.solve(M, rhs)
    pool0 = p["g_max"] * p["U_ref"] * p["t_deep"] / p["rho"]
    return {
        "B": np.zeros(n), "Kc": Kc, "KeH": Ke * h, "KeL": Ke * (1 - h), "Ko": Ko,
        "A": np.zeros(n), "Sft": np.zeros(n), "T": p["T0"].copy(), "R": p["R0"].copy(),
        "U": p["U0"].copy(), "E": p["E0"].copy(), "V": pool0 / p["hpf"],
    }


def rates(x, p, lev: Levers, opts):
    ft = 1.0 if opts.get("finetune") else 0.0
    E0 = p["E0"]
    Kc, KeH, KeL, Ko = x["Kc"], x["KeH"], x["KeL"], x["Ko"]
    Ke = KeH + KeL
    Ktot = np.maximum(Kc + Ke + Ko, 1.0)
    Q = Kc / Ktot
    s = x["A"] / Ktot

    s_eff = np.clip((s - 0.5) / 0.5, 0, 1) if opts.get("contam_form") == "threshold" else s
    eps = p["eps0"] + p["kappa_r"] * s_eff + ft * p["kappa_f"] * x["Sft"]
    if opts.get("variant_retrieval"):
        eps = eps + p["kappa_q"] * (1 - Q)
    if opts.get("eps_shock"):
        t0, dur, size = opts["eps_shock"]
        if t0 <= opts.get("_t", 0.0) < t0 + dur:
            eps = eps + size
    eps = np.clip(eps, 0.0, 0.95)

    U, T, R, E = x["U"], x["T"], x["R"], x["E"]
    h = p["h"]
    G = p["g_max"] * U
    Hc = p["h0"] * np.clip(1 - p["x_hum"] * U, 0, 1)
    cov = p["r_weak"] if lev.coverage is None else np.full_like(G, lev.coverage)
    inflow_B = cov * G
    direct = (1 - cov) * G

    if lev.routing:
        p_u = np.clip(p["p_under"] * (E / E0) ** (-p["beta_E_risk"]), 0, 0.9)
        p_o = np.clip(p["p_over"] * (E / E0) ** (-p["beta_E_risk"]), 0, 0.9)
        qd = h * (1 - p_u) + (1 - h) * p_o
    else:
        p_u = np.zeros_like(G)
        p_o = np.zeros_like(G)
        qd = np.ones_like(G) if lev.depth == "deep" else np.zeros_like(G)
    prov = 1.0 if lev.provenance else 0.0
    t_base = (qd + (1 - qd) * p["r_t"]) * p["t_deep"]
    t_nom = t_base * (1 + prov * (p["c_prov"] - p["s_prov"]))

    H_pool = x["V"] * p["hpf"]
    C = p["U_ref"] + U * (1 - p["U_ref"])
    C_flag = p["U_ref"] if opts.get("L26_off") else C
    Ke_flag = opts["Ke_launch"] if opts.get("L41_off") else Ke
    true_flags = np.minimum(p["phi"] * lev.feedback * C_flag * Ke_flag, p["phi"] * Ke)
    flags = true_flags / np.maximum(1 - p["ff"], 1e-6)
    fixes_req = p["p_fix"] * true_flags
    upd_share = p["u_upd"] if lev.update == "monitored" else p["upd_base"]
    refresh_req = upd_share * Ko
    pres = p["x_pres"] if lev.preserve is None else np.full_like(G, lev.preserve)
    draws = {"triage": flags * p["t_triage"], "fix": fixes_req * p["t_fix"],
             "upd": refresh_req * (h * p["t_upd_H"] + (1 - h) * p["t_upd"]),
             "pres": pres * H_pool}
    rev_demand = (inflow_B + x["B"] / p["W_target"]) * t_nom
    if opts.get("alloc") == "review_first":
        H_review = np.minimum(rev_demand, H_pool)
        _, got, _ = allocate_hours(H_pool - H_review, draws, None)
        tot = rev_demand + sum(draws.values())
        shortfall = np.maximum(tot - H_pool, 0.0)
    elif opts.get("alloc") == "levers_first":
        d_sum = sum(draws.values())
        k = np.where(d_sum > H_pool, H_pool / np.maximum(d_sum, 1e-12), 1.0)
        got = {kk: v * k for kk, v in draws.items()}
        H_review = np.maximum(H_pool - sum(got.values()), 0.0)
        shortfall = np.maximum(rev_demand + d_sum - H_pool, 0.0)
    elif opts.get("pres_ringfence"):
        reserved = draws.pop("pres")
        H_review, got, shortfall = allocate_hours(H_pool - reserved, draws, rev_demand)
        got["pres"] = reserved
    else:
        H_review, got, shortfall = allocate_hours(H_pool, draws, rev_demand)
    fix_ok = np.where(draws["fix"] > 0, got["fix"] / np.maximum(draws["fix"], 1e-12), 1.0)
    upd_ok = np.where(draws["upd"] > 0, got["upd"] / np.maximum(draws["upd"], 1e-12), 1.0)
    fixes = fixes_req * fix_ok
    refresh = refresh_req * upd_ok
    pres_share = got["pres"] / np.maximum(H_pool, 1e-12)

    C_nom = H_review / np.maximum(t_nom, 1e-9)
    P = x["B"] / np.maximum(C_nom * p["W_target"], 1e-9)
    f_p = np.maximum(P, 1.0) ** p["eta_p"]
    f_r = 1 - p["k_rt"] * R
    t_act = t_nom * f_p * f_r
    thru = np.minimum(x["B"] / p["tau_min"], H_review / np.maximum(t_act, 1e-9))
    W = x["B"] / np.maximum(thru, 1e-9)
    util = inflow_B * t_nom / np.maximum(H_review, 1e-9)

    m_t = f_p * f_r
    common = (E / E0) ** p["beta_E"] * m_t ** p["beta_t"]
    d_deep = p["d_deep"] * common + prov * p["dd_prov"]
    d_light = p["d_light"] * common + prov * p["dd_prov"]
    lowprev = np.clip((np.log(0.5) - np.log(np.maximum(eps, 1e-4))) / (np.log(0.5) - np.log(0.003)), 0, 1)
    press = np.clip((P - 1) / (p["P_max"] - 1), 0, 1)
    c = (p["c0"] + p["k_p"] * press + p["k_rel"] * R + prov * p["k_prov"]
         + p["k_prev"] * lowprev - lev.threshold - p["thr"])
    hit_d, hit_l = ndtr(d_deep / 2 - c), ndtr(d_light / 2 - c)
    fa_d, fa_l = ndtr(-d_deep / 2 - c), ndtr(-d_light / 2 - c)
    if lev.routing:
        catch_H = (1 - p_u) * hit_d + p_u * hit_l
        catch_L = p_o * hit_d + (1 - p_o) * hit_l
    else:
        catch_H = catch_L = hit_d if lev.depth == "deep" else hit_l
    false_rej = qd * fa_d + (1 - qd) * fa_l

    adm_eH = thru * eps * h * (1 - catch_H) + direct * eps * h + Hc * p["eps_h"] * h
    adm_eL = thru * eps * (1 - h) * (1 - catch_L) + direct * eps * (1 - h) + Hc * p["eps_h"] * (1 - h)
    adm_c = thru * (1 - eps) * (1 - false_rej) + direct * (1 - eps) + Hc * (1 - p["eps_h"])
    rejected = thru * (eps * (h * catch_H + (1 - h) * catch_L) + (1 - eps) * false_rej)
    ai_adm = (thru * (eps * (h * (1 - catch_H) + (1 - h) * (1 - catch_L)) + (1 - eps) * (1 - false_rej))
              + direct)

    obsol = p["delta"] * Kc
    pbf = np.clip(p["p_badfix"] * (E / E0) ** (-p["beta_E_upd"]), 0, 1)
    fixH = fixes * KeH / np.maximum(Ke, 1e-9)
    fixL = fixes - fixH

    d = {}
    arch = p["h0"] / p["K0"]
    d["B"] = inflow_B - thru
    if opts.get("rework_share"):
        d["B"] = d["B"] + opts["rework_share"] * rejected
    d["Kc"] = adm_c - obsol + refresh * (1 - pbf) + fixes - arch * Kc
    d["KeH"] = adm_eH + refresh * pbf * h - fixH - arch * KeH
    d["KeL"] = adm_eL + refresh * pbf * (1 - h) - fixL - arch * KeL
    d["Ko"] = obsol - refresh - arch * Ko
    d["A"] = ai_adm - arch * x["A"]
    d["Sft"] = ft * (s - x["Sft"]) / p["tau_ft"]

    if opts.get("trust_form") == "logistic":
        base_T = 1 / (1 + np.exp(-4 * p["theta"] * (Q - 0.75)))
    else:
        base_T = Q ** p["theta"]
    Tstar = np.clip(base_T + prov * p["k_T_prov"], 0, 1)
    tauT = np.where(Tstar >= T, p["tau_Tg"], p["tau_Tg"] / p["a_T"])
    d["T"] = (Tstar - T) / tauT * (U / p["U_ref"])
    Rstar = np.clip(p["rho_T"] * T + p["rho_U"] * (U - p["U0"]) - p["rho_E"] * (E - E0)
                    - p["rho_eps"] * (eps - p["eps0"]), 0, 1)
    if not opts.get("reliance_from_launch"):
        Rstar = Rstar * np.minimum(1.0, U / p["U_ref"])
    d["R"] = (Rstar - R) / p["tau_R"]
    W_x = np.maximum(W - p["tau_min"], 0.0)
    z = W_x * (h / p["w_tol_H"] + (1 - h) / p["w_tol"])
    if opts.get("l38_form") == "exponential":
        Ustar = T * np.exp(-z)
    elif opts.get("l38_form") == "logistic":
        Ustar = T * (1 + np.exp(-4.0)) / (1 + np.exp(4.0 * (z - 1)))
    else:
        Ustar = T / (1 + z)
    d["U"] = (Ustar - U) / p["tau_U"]
    practice = pres_share + (1 - pres_share) * (1 - R)
    if opts.get("practice_activity"):
        active = (H_review + got["fix"] + got["upd"]) / np.maximum(H_pool, 1e-12)
        practice = pres_share + (1 - pres_share) * (1 - R) * np.clip(active, 0, 1)
    mu_eff = p["mu"]
    if opts.get("tutor_gamma"):
        g = opts["tutor_gamma"]
        practice = practice + g * (1 - pres_share) * R
        if opts.get("tutor_slow_decay"):
            mu_eff = p["mu"] * (1 - g)
    d["E"] = (p["ell"] * practice * (1 - E) - mu_eff * (1 - pres_share) * R * E
              - p["tau_turn"] * (E - 0.5))
    d["V"] = np.zeros_like(G)

    aux = {"Q": Q, "s": s, "eps": eps, "G": G, "Hc": Hc, "inflow_B": inflow_B, "direct": direct,
           "thru": thru, "W": W, "P": P, "util": util, "t_nom": t_nom, "t_act": t_act,
           "d_deep": d_deep, "d_light": d_light, "c": c, "catch_H": catch_H, "catch_L": catch_L,
           "false_rej": false_rej, "adm_c": adm_c, "adm_eH": adm_eH, "adm_eL": adm_eL,
           "rejected": rejected, "obsol": obsol, "refresh": refresh, "fixes": fixes, "flags": flags,
           "H_pool": H_pool, "H_review": H_review, "H_triage": got["triage"], "H_fix": got["fix"],
           "H_upd": got["upd"], "H_pres": got["pres"], "H_shortfall": shortfall, "Ktot": Ktot,
           "archived": arch * Ktot, "C": C,
           "value_rate": C * Q, "harm_rate": C * (KeL + p["lamH"] * KeH) / Ktot,
           "errL_rate": C * KeL / Ktot, "errH_rate": C * KeH / Ktot}
    return d, aux
