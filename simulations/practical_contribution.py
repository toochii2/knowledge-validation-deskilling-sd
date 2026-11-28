"""Exploratory practical diagnostics on the original paired 5,000 vectors."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import ndtr
from scipy.stats import spearmanr, rankdata
from model.integrate import simulate
from model.structure import STOCKS, rates
from model.params import table
from model.scenarios import SCENARIOS
from simulations.helpers import q0

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "output/practical"
D = SCENARIOS["D_adaptive"]

def rho(a, b):
    return float(spearmanr(a, b).statistic)

def summary(a):
    return dict(zip(("p10","median","p90"),map(float,np.quantile(a,[.1,.5,.9]))))

def main():
    OUT.mkdir(parents=True, exist_ok=True)
    archive = pd.read_csv(ROOT/"results/runs_mc_retrieval.csv")
    p = {k:archive["p__"+k].to_numpy(float) for k in table()}
    n = len(archive)
    assert n == 5000 and archive.run.is_unique
    E0, Q0 = p["E0"], q0(p)
    keys = ["Q","E","catch_H","catch_L","false_rej","adm_c","adm_eH","adm_eL","flags","G"]
    b = simulate(p,D,record_every=1,record_keys=keys)
    for k in ("Q","E"):
        np.testing.assert_allclose(b[k],archive["D_adaptive__"+k],rtol=1e-9,atol=1e-10)
    er, qr = b["E"]/E0,b["Q"]/Q0
    x = {k:b[k] for k in STOCKS}
    _, actual = rates(x,p,D,{})
    _, reset = rates({**x,"E":E0},p,D,{})
    # Standardised deep review: neutral criterion, reference time, same provenance.
    # This is a model-implied test, not observed measurement.
    ref = ndtr((p["d_deep"]+p["dd_prov"])/2)
    seeded = ndtr((p["d_deep"]*er**p["beta_E"]+p["dd_prov"])/2)
    actual_hit = p["h"]*actual["catch_H"]+(1-p["h"])*actual["catch_L"]
    reset_hit = p["h"]*reset["catch_H"]+(1-p["h"])*reset["catch_L"]
    cut = np.quantile(er,.1)
    out = {"n":n,"status":"exploratory, not pre-declared","baseline_match":True,
           "expertise_ratio":summary(er),"below_half_count":int((er<.5).sum()),
           "groups":{},"cross_vector_spearman":{},"within_run_spearman":{},"risk_profile":{},"feedback":{}}
    out["consequence_thresholds"] = {}
    for label,loss in [("standardised",ref-seeded),("operational_high_risk",reset["catch_H"]-actual["catch_H"])]:
        out["consequence_thresholds"][label] = {
            "loss_at_least_5pp":float((loss>=.05).mean()),
            "acceptable_quality_and_loss_at_least_5pp":float(((qr>=.95)&(loss>=.05)).mean())}
    for label, mask in [("all",np.ones(n,bool)),("lowest_decile",er<=cut),("below_half",er<.5)]:
        out["groups"][label] = {"n":int(mask.sum()),"E_ratio":summary(er[mask]),
            "detection_multiplier":summary((er**p["beta_E"])[mask]),
            "standardised_baseline_hit":summary(ref[mask]),"standardised_hit":summary(seeded[mask]),
            "standardised_extra_misses_per_1000":summary((1000*(ref-seeded))[mask]),
            "operational_hit":summary(actual_hit[mask]),
            "operational_extra_misses_per_1000":summary((1000*(reset_hit-actual_hit))[mask])}
    tr = b["trace"]
    e = tr["E"]/E0
    flow = (tr["adm_eH"]+tr["adm_eL"])/np.maximum(tr["adm_c"]+tr["adm_eH"]+tr["adm_eL"],1e-12)
    indicators = {"quality_ratio":tr["Q"]/Q0,
        "standardised_hit":ndtr((p["d_deep"]*e**p["beta_E"]+p["dd_prov"])/2),
        "operational_hit":p["h"]*tr["catch_H"]+(1-p["h"])*tr["catch_L"],
        "new_admitted_error_share":flow,"flags_per_draft":tr["flags"]/np.maximum(tr["G"],1e-12)}
    for label,v in indicators.items():
        out["cross_vector_spearman"][label]=rho(v[-1],er)
        a=rankdata(v[24:],axis=0); z=rankdata(e[24:],axis=0)
        a-=a.mean(axis=0); z-=z.mean(axis=0)
        den=np.sqrt((a*a).sum(axis=0)*(z*z).sum(axis=0))
        val=np.divide((a*z).sum(axis=0),den,out=np.full(n,np.nan),where=den>0)
        out["within_run_spearman"][label]={"n_defined":int(np.isfinite(val).sum()),**summary(val[np.isfinite(val)])}
    for k in ("mu","rho","ell","h","theta"):
        out["risk_profile"][k]={"rho":rho(p[k],er),"median_all":float(np.median(p[k])),
           "median_lowest_decile":float(np.median(p[k][er<=cut]))}
    def stats(v):
        e,q=v["E"]/E0,v["Q"]/Q0
        return {"acceptable_quality":float((q>=.95).mean()),"declined_expertise":float((e<.9).mean()),
                "divergence":float(((q>=.95)&(e<.9)).mean()),"median_quality_ratio":float(np.median(q)),
                "median_expertise_ratio":float(np.median(e)),"rho_Q_E":rho(q,e)}
    for label,lev,opts in [("baseline",D,{}),("L26_off",D,{"L26_off":True}),
        ("L41_off",D,{"L41_off":True}),("half_capture",D.with_(feedback=.5),{}),
        ("joint",D.with_(feedback=.5),{"L26_off":True,"L41_off":True})]:
        v=b if label=="baseline" else simulate(p,lev,opts=opts)
        out["feedback"][label]=stats(v)
        print(label,out["feedback"][label],flush=True)
    (OUT/"summary.json").write_text(json.dumps(out,indent=2)+"\n")
    print(json.dumps(out,indent=2),flush=True)

if __name__=="__main__":
    main()
