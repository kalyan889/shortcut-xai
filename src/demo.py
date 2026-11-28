"""
30-second live demo (writes nothing to disk).

  python demo.py              # concentrated shortcut
  python demo.py distributed  # the same leak spread over four workflow counts

Trains a gradient-boosting model at site A with a planted shortcut, shows the
internal vs external AUROC, the top-8 SHAP features next to the TRUE attribution,
and the grouped (per feature type) SHAP shares.
"""
import sys
import warnings
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

from simulator import SimConfig, simulate, true_shapley
from shapley import permutation_shapley, logodds_fn, global_importance

warnings.filterwarnings("ignore")
mode = sys.argv[1] if len(sys.argv) > 1 else "concentrated"
rho = 1.0
GROUPS = {
    "demographics": ["age", "sex", "group"],
    "physiology": ["hr", "rr", "temp", "map", "lactate", "creatinine", "wbc", "spo2", "gcs"],
    "comorbidity": ["chf", "ckd", "diabetes"],
    "process-of-care": ["stat_order_flag", "n_lab_draws", "n_vitals_charted", "note_length", "n_orders"],
}

print(f"Simulating ICU cohort with a {mode} shortcut (strength rho={rho}) ...")
Xtr, ytr, _, Ttr = simulate(SimConfig(n=10000, shortcut_strength=rho, shortcut_mode=mode, seed=7))
Xa, ya, _, Ta = simulate(SimConfig(n=5000, shortcut_strength=rho, shortcut_mode=mode, seed=507))
Xb, yb, _, _ = simulate(SimConfig(n=5000, site="B", shortcut_strength=rho, shortcut_mode=mode, seed=7))
m = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, random_state=0).fit(Xtr.values, ytr)
print(f"  AUROC at development site A : {roc_auc_score(ya, m.predict_proba(Xa.values)[:, 1]):.3f}")
print(f"  AUROC at deployment site B  : {roc_auc_score(yb, m.predict_proba(Xb.values)[:, 1]):.3f}")

print("Explaining 150 patients with our Shapley estimator ...")
feats = list(Xtr.columns)
rng = np.random.default_rng(0)
bg, ex = rng.choice(len(Xtr), 150, replace=False), rng.choice(len(Xa), 150, replace=False)
phi = permutation_shapley(logodds_fn(m), Xa.values[ex], Xtr.values[bg], n_perm=8)
imp, imp_t = global_importance(phi), global_importance(true_shapley(Ta.iloc[ex], Ttr.iloc[bg], feats))
print(f"\n  {'feature':18s} {'model SHAP':>10s} {'TRUE':>8s}")
for k in np.argsort(-imp)[:8]:
    flag = "   <-- shortcut (true effect = 0)" if feats[k] in GROUPS["process-of-care"] else ""
    print(f"  {feats[k]:18s} {imp[k]:10.3f} {imp_t[k]:8.3f}{flag}")
print("\n  Grouped SHAP share:")
for g, cols in GROUPS.items():
    idx = [feats.index(c) for c in cols if c in feats]
    if idx:
        print(f"    {g:16s} {imp[idx].sum() / imp.sum():6.1%}")
