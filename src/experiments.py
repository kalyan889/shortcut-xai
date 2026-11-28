"""
All experiments for "Can SHAP Catch a Cheating Clinical Model?"

E0  Validate our Shapley estimator against brute-force exact Shapley values.
E1  Shortcut sweep: concentrated vs distributed shortcuts, 3 model families,
    5 shortcut strengths, 5 seeds. Does SHAP flag the shortcut? Does the flag
    predict the external-site performance drop? Are SHAP explanations faithful
    to the true risk mechanism? Does SHAP-guided feature pruning fix it?
E2  Bias that SHAP cannot see: pulse-oximetry measurement bias + label
    under-diagnosis in group B. Four mitigations, graded against TRUE labels.
E3  Semi-synthetic check on real data (Wisconsin breast cancer): plant a
    "scanner site" shortcut in a real clinical dataset.

Usage:  python experiments.py [e0|e1|e2|e3|all] [--quick]
"""
from __future__ import annotations

import sys
import time
import warnings
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from simulator import (SimConfig, simulate, true_shapley, CLINICAL_FEATURES,
                       SHORTCUT_CONCENTRATED, SHORTCUT_DISTRIBUTED)
from shapley import permutation_shapley, exact_shapley, logodds_fn, global_importance

warnings.filterwarnings("ignore")
RES = "../results"
QUICK = "--quick" in sys.argv
N_TRAIN, N_TEST = (6000, 4000) if QUICK else (20000, 10000)
SEEDS = [0, 1] if QUICK else [0, 1, 2, 3, 4]
N_EXPLAIN, N_BG, N_PERM = (150, 100, 8) if QUICK else (300, 200, 16)


def make_model(name, seed=0):
    if name == "LR":
        return make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, C=1.0))
    if name == "GBM":
        return HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05,
                                              max_leaf_nodes=31, random_state=seed)
    if name == "MLP":
        return make_pipeline(StandardScaler(),
                             MLPClassifier(hidden_layer_sizes=(64, 32), alpha=1e-3,
                                           early_stopping=True, max_iter=300,
                                           random_state=seed))
    raise ValueError(name)


def auroc(y, p):
    return roc_auc_score(y, p) if len(np.unique(y)) > 1 else np.nan


# ----------------------------------------------------------------------------
# E0: estimator validation
# ----------------------------------------------------------------------------
def run_e0():
    X, y, _, _ = simulate(SimConfig(n=N_TRAIN, shortcut_strength=0.5, seed=0))
    rows = []
    for mname in ["LR", "GBM", "MLP"]:
        m = make_model(mname).fit(X.values, y)
        f = logodds_fn(m)
        bg = X.values[:10]
        for i in range(5):
            x = X.values[1000 + i]
            ex = exact_shapley(f, x, bg)
            for P in [2, 4, 8, 16, 32, 64, 128]:
                ap = permutation_shapley(f, x[None], bg, n_perm=P, seed=i)[0]
                rows.append(dict(model=mname, point=i, n_perm=P,
                                 mae=np.abs(ap - ex).mean(),
                                 corr=np.corrcoef(ap, ex)[0, 1],
                                 rank_top1=int(np.argmax(np.abs(ap)) == np.argmax(np.abs(ex)))))
        print("E0", mname, "done")
    # closed-form check for LR: phi_j = beta_j * (x_j - mean_bg) / scale (log-odds)
    m = make_model("LR").fit(X.values, y)
    sc, lr = m.named_steps["standardscaler"], m.named_steps["logisticregression"]
    beta = lr.coef_[0] / sc.scale_
    bg = X.values[:200]
    xs = X.values[2000:2100]
    closed = beta * (xs - bg.mean(0))
    est = permutation_shapley(logodds_fn(m), xs, bg, n_perm=64)
    lr_err = np.abs(closed - est).mean()
    df = pd.DataFrame(rows)
    df.to_csv(f"{RES}/e0_validation.csv", index=False)
    with open(f"{RES}/e0_lr_closed_form.txt", "w") as fh:
        fh.write(f"mean_abs_err_vs_closed_form={lr_err:.5f}\n"
                 f"mean_abs_closed_form_phi={np.abs(closed).mean():.5f}\n")
    print(df.groupby(["model", "n_perm"])[["mae", "corr"]].mean().round(4))
    print("LR closed-form MAE", lr_err)


# ----------------------------------------------------------------------------
# E1: shortcut sweep
# ----------------------------------------------------------------------------
def explain(model, X_exp, X_bg, seed):
    return permutation_shapley(logodds_fn(model), X_exp, X_bg, n_perm=N_PERM, seed=seed)


def run_e1():
    rows, phis = [], {}
    rhos = [0.0, 0.25, 0.5, 0.75, 1.0]
    for mode in ["concentrated", "distributed"]:
        sc_feats = SHORTCUT_CONCENTRATED if mode == "concentrated" else SHORTCUT_DISTRIBUTED
        for rho in rhos:
            for seed in SEEDS:
                Xtr, ytr, _, Ttr = simulate(SimConfig(n=N_TRAIN, site="A", shortcut_strength=rho,
                                                      shortcut_mode=mode, seed=seed))
                Xa, ya, _, Ta = simulate(SimConfig(n=N_TEST, site="A", shortcut_strength=rho,
                                                   shortcut_mode=mode, seed=seed + 500))
                Xb, yb, _, Tb = simulate(SimConfig(n=N_TEST, site="B", shortcut_strength=rho,
                                                   shortcut_mode=mode, seed=seed))
                feats = list(Xtr.columns)
                sc_idx = [feats.index(c) for c in sc_feats]
                clin_idx = [feats.index(c) for c in CLINICAL_FEATURES]
                rng = np.random.default_rng(seed)
                bg_i = rng.choice(len(Xtr), N_BG, replace=False)
                ex_i = rng.choice(len(Xa), N_EXPLAIN, replace=False)
                phi_true = true_shapley(Ta.iloc[ex_i], Ttr.iloc[bg_i], feats)
                imp_true = global_importance(phi_true)
                for mname in ["LR", "GBM", "MLP"]:
                    t0 = time.time()
                    m = make_model(mname, seed).fit(Xtr.values, ytr)
                    pa = m.predict_proba(Xa.values)[:, 1]
                    pb = m.predict_proba(Xb.values)[:, 1]
                    phi = explain(m, Xa.values[ex_i], Xtr.values[bg_i], seed)
                    imp = global_importance(phi)
                    order = np.argsort(-imp)
                    ranks = np.empty(len(feats), int); ranks[order] = np.arange(1, len(feats) + 1)
                    share = imp[sc_idx].sum() / imp.sum()
                    max_single_share = imp[sc_idx].max() / imp.sum()
                    # faithfulness to the true mechanism
                    glob_rho = spearmanr(imp, imp_true).correlation
                    glob_rho_clin = spearmanr(imp[clin_idx], imp_true[clin_idx]).correlation
                    loc = [np.corrcoef(phi[i, clin_idx], phi_true[i, clin_idx])[0, 1]
                           for i in range(len(phi))]
                    row = dict(mode=mode, rho=rho, seed=seed, model=mname,
                               auroc_A=auroc(ya, pa), auroc_B=auroc(yb, pb),
                               shortcut_share=share, max_single_shortcut_share=max_single_share,
                               best_shortcut_rank=int(ranks[sc_idx].min()),
                               worst_shortcut_rank=int(ranks[sc_idx].max()),
                               faith_global_spearman=glob_rho,
                               faith_global_spearman_clinical=glob_rho_clin,
                               faith_local_pearson_clinical=np.nanmean(loc),
                               prevalence_A=ya.mean())
                    # ---------- SHAP-guided mitigation (GBM only) ----------
                    if mname == "GBM":
                        # policy 1: reviewer inspects top-5 features, drops any
                        # non-physiological (process-of-care) feature they see
                        top5 = [feats[k] for k in order[:5]]
                        drop1 = [c for c in top5 if c in sc_feats]
                        # policy 2: grouped SHAP over a feature taxonomy; drop the whole
                        # process-of-care group if its total share exceeds 10%
                        # threshold is calibrated against a null model: retrain with the
                        # candidate group's columns permuted (label link destroyed) and
                        # measure how much SHAP mass pure-noise columns attract.
                        Xnull = Xtr.copy()
                        for c in sc_feats:
                            Xnull[c] = rng.permutation(Xnull[c].values)
                        mn = make_model("GBM", seed).fit(Xnull.values, ytr)
                        phin = explain(mn, Xa.values[ex_i], Xnull.values[bg_i], seed)
                        impn = global_importance(phin)
                        null_share = impn[sc_idx].sum() / impn.sum()
                        row["null_shortcut_share"] = null_share
                        drop2 = sc_feats if share > null_share + 0.05 else []
                        for pol, drop in [("top5_review", drop1), ("grouped_shap", drop2),
                                          ("oracle_drop", sc_feats)]:
                            keep = [c for c in feats if c not in drop]
                            m2 = make_model("GBM", seed).fit(Xtr[keep].values, ytr)
                            row[f"{pol}_n_dropped"] = len(drop)
                            row[f"{pol}_auroc_A"] = auroc(ya, m2.predict_proba(Xa[keep].values)[:, 1])
                            row[f"{pol}_auroc_B"] = auroc(yb, m2.predict_proba(Xb[keep].values)[:, 1])
                    rows.append(row)
                    if seed == 0:
                        phis[f"{mode}_{rho}_{mname}"] = dict(phi=phi, phi_true=phi_true,
                                                             feats=feats, X=Xa.values[ex_i])
                    print(f"E1 {mode:12s} rho={rho:.2f} seed={seed} {mname}: "
                          f"A={row['auroc_A']:.3f} B={row['auroc_B']:.3f} "
                          f"share={share:.2f} rank={row['best_shortcut_rank']} "
                          f"({time.time()-t0:.1f}s)", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(f"{RES}/e1_shortcuts.csv", index=False)
    np.save(f"{RES}/e1_phis.npy", phis, allow_pickle=True)
    return df


# ----------------------------------------------------------------------------
# E2: measurement bias + label bias (things SHAP should not be able to see)
# ----------------------------------------------------------------------------
def group_metrics(y_true, p, group, thr):
    out = {}
    for g, nm in [(0, "A"), (1, "B")]:
        mk = group == g
        pos = mk & (y_true == 1)
        out[f"tpr_{nm}"] = (p[pos] >= thr).mean()
        out[f"auroc_{nm}"] = auroc(y_true[mk], p[mk])
        out[f"oe_{nm}"] = y_true[mk].mean() / p[mk].mean()   # observed/expected (calibration)
    out["tpr_gap"] = out["tpr_A"] - out["tpr_B"]
    out["auroc_all"] = auroc(y_true, p)
    return out


def fit_weighted(Xv, y, w, seed, cols=None):
    m = make_model("GBM", seed)
    m.fit(Xv, y, sample_weight=w)
    return m


def run_e2():
    rows, attr_rows = [], []
    grid = [(u, d) for u in [0.0, 0.25, 0.5] for d in [0.0, 3.0]]
    ALERT = 0.15
    for u, d in grid:
        for seed in SEEDS:
            cfg = dict(spo2_bias=d, underdiagnosis=u, shortcut_mode="none")
            Xtr, ytr, yttr, Ttr = simulate(SimConfig(n=N_TRAIN, seed=seed, **cfg))
            Xte, yte, ytte, Tte = simulate(SimConfig(n=N_TEST, seed=seed + 500, **cfg))
            g_te = Xte["group"].values
            rng = np.random.default_rng(seed)
            feats = list(Xtr.columns)
            noG = [c for c in feats if c != "group"]

            def thr_for(p):  # global threshold that alerts on the top 15% of patients
                return np.quantile(p, 1 - ALERT)

            results = {}
            # M0 baseline, group feature included
            m0 = make_model("GBM", seed).fit(Xtr.values, ytr)
            p0 = m0.predict_proba(Xte.values)[:, 1]
            results["M0_baseline"] = (p0, thr_for(p0), None)
            # M1 fairness-through-unawareness
            m1 = make_model("GBM", seed).fit(Xtr[noG].values, ytr)
            p1 = m1.predict_proba(Xte[noG].values)[:, 1]
            results["M1_unaware"] = (p1, thr_for(p1), None)
            # M2 group-specific thresholds equalising TPR on OBSERVED labels (val split)
            vi = rng.random(len(Xtr)) < 0.25
            m2 = make_model("GBM", seed).fit(Xtr[~vi].values, ytr[~vi])
            pv = m2.predict_proba(Xtr[vi].values)[:, 1]
            gv, yv = Xtr["group"].values[vi], ytr[vi]
            t_global = np.quantile(pv, 1 - ALERT)
            target_tpr = (pv[(gv == 0) & (yv == 1)] >= t_global).mean()
            thr_g = {}
            for g in [0, 1]:
                s = np.sort(pv[(gv == g) & (yv == 1)])
                thr_g[g] = s[int(np.floor((1 - target_tpr) * len(s)))] if len(s) else t_global
            p2 = m2.predict_proba(Xte.values)[:, 1]
            results["M2_group_thresholds"] = (p2, None, thr_g)
            # M3 gold-standard audit: chart review of 1000 patients (true outcome + ABG SaO2)
            gold = rng.choice(len(Xtr), 1000, replace=False)
            gm = np.zeros(len(Xtr), bool); gm[gold] = True
            gB = Xtr["group"].values == 1
            delta_hat = (Xtr["spo2"].values - Ttr["spo2_true"].values)[gm & gB].mean()
            posB = gm & gB & (yttr == 1)
            u_hat = ((ytr == 0) & posB).sum() / max(posB.sum(), 1)
            Xc = Xtr.copy(); Xc.loc[gB, "spo2"] = np.clip(Xc.loc[gB, "spo2"] - delta_hat, 75, 100)
            Xtec = Xte.copy(); Xtec.loc[g_te == 1, "spo2"] = np.clip(
                Xtec.loc[g_te == 1, "spo2"] - delta_hat, 75, 100)
            ylab = ytr.copy(); ylab[gm] = yttr[gm]
            m3 = make_model("GBM", seed).fit(Xc.values, ylab)
            cand = gB & (ylab == 0) & ~gm   # observed negatives in group B that may be missed events
            for it in range(3):  # EM-style soft relabelling
                p = np.clip(m3.predict_proba(Xc.values)[:, 1], 1e-4, 1 - 1e-4)
                # first pass: p was learned on biased labels, so rescale it for group B;
                # later passes: the model was trained on corrected labels already
                if it == 0:
                    p_true = np.where(gB & ~gm, np.clip(p / max(1 - u_hat, 1e-3), 0, 0.999), p)
                else:
                    p_true = p
                q = np.where(cand, u_hat * p_true / (u_hat * p_true + 1 - p_true), 0.0)
                Xaug = np.vstack([Xc.values, Xc.values[cand]])
                yaug = np.concatenate([ylab, np.ones(cand.sum(), int)])
                waug = np.concatenate([np.where(cand, 1 - q, 1.0), q[cand]])
                m3 = fit_weighted(Xaug, yaug, waug, seed)
            p3 = m3.predict_proba(Xtec.values)[:, 1]
            results["M3_gold_audit"] = (p3, thr_for(p3), None)
            # M4 oracle: true labels + true SpO2
            Xo = Xtr.copy(); Xo["spo2"] = Ttr["spo2_true"].values
            Xteo = Xte.copy(); Xteo["spo2"] = Tte["spo2_true"].values
            m4 = make_model("GBM", seed).fit(Xo.values, yttr)
            p4 = m4.predict_proba(Xteo.values)[:, 1]
            results["M4_oracle"] = (p4, thr_for(p4), None)

            for name, (p, thr, thr_g) in results.items():
                if thr_g is not None:
                    thr_vec = np.where(g_te == 1, thr_g[1], thr_g[0])
                    gm_ = {}
                    for g, nm in [(0, "A"), (1, "B")]:
                        mk = (g_te == g); pos = mk & (ytte == 1)
                        gm_[f"tpr_{nm}"] = (p[pos] >= thr_vec[pos]).mean()
                        gm_[f"auroc_{nm}"] = auroc(ytte[mk], p[mk])
                        gm_[f"oe_{nm}"] = ytte[mk].mean() / p[mk].mean()
                    gm_["tpr_gap"] = gm_["tpr_A"] - gm_["tpr_B"]
                    gm_["auroc_all"] = auroc(ytte, p)
                else:
                    gm_ = group_metrics(ytte, p, g_te, thr)
                rows.append(dict(underdiagnosis=u, spo2_bias=d, seed=seed, method=name,
                                 u_hat=u_hat, delta_hat=delta_hat, **gm_))

            # ---- what does SHAP say about the biased baseline model? ----
            ex_i = rng.choice(len(Xte), N_EXPLAIN, replace=False)
            bg_i = rng.choice(len(Xtr), N_BG, replace=False)
            phi = explain(m0, Xte.values[ex_i], Xtr.values[bg_i], seed)
            phi_t = true_shapley(Tte.iloc[ex_i], Ttr.iloc[bg_i], feats)
            gi, si = feats.index("group"), feats.index("spo2")
            ge = g_te[ex_i] == 1
            imp = global_importance(phi)
            hyp = Tte["spo2_true"].values[ex_i] < 93
            attr_rows.append(dict(
                underdiagnosis=u, spo2_bias=d, seed=seed,
                group_rank=int((imp > imp[gi]).sum() + 1),
                group_share=imp[gi] / imp.sum(),
                mean_phi_group_in_B=phi[ge, gi].mean(),
                spo2_rank=int((imp > imp[si]).sum() + 1),
                spo2_phi_model_B_hypox=phi[ge & hyp, si].mean() if (ge & hyp).any() else np.nan,
                spo2_phi_true_B_hypox=phi_t[ge & hyp, si].mean() if (ge & hyp).any() else np.nan,
                spo2_phi_model_A_hypox=phi[~ge & hyp, si].mean() if (~ge & hyp).any() else np.nan,
                spo2_phi_true_A_hypox=phi_t[~ge & hyp, si].mean() if (~ge & hyp).any() else np.nan,
            ))
            r = [x for x in rows if x["seed"] == seed and x["underdiagnosis"] == u
                 and x["spo2_bias"] == d]
            print(f"E2 u={u} d={d} seed={seed}: " +
                  " | ".join(f"{x['method'][:6]} gap={x['tpr_gap']:+.3f} auc={x['auroc_all']:.3f}"
                             for x in r), flush=True)
    df = pd.DataFrame(rows); df.to_csv(f"{RES}/e2_fairness.csv", index=False)
    da = pd.DataFrame(attr_rows); da.to_csv(f"{RES}/e2_shap_audit.csv", index=False)
    return df, da


# ----------------------------------------------------------------------------
# E3: semi-synthetic shortcut on a real clinical dataset
# ----------------------------------------------------------------------------
def run_e3():
    data = load_breast_cancer()
    X0 = pd.DataFrame(data.data, columns=[c.replace(" ", "_") for c in data.feature_names])
    y0 = 1 - data.target  # 1 = malignant
    rows = []
    for rho in [0.0, 0.25, 0.5, 0.75, 1.0]:
        for seed in range(10 if not QUICK else 3):
            rng = np.random.default_rng(seed)
            tr, te = train_test_split(np.arange(len(X0)), test_size=0.4, random_state=seed,
                                      stratify=y0)
            X = X0.copy()
            # "scanner_site": at the development hospital, malignant cases were referred
            # to the tertiary-centre scanner; at deployment the scanner is unrelated.
            site = np.zeros(len(X), int)
            site[tr] = rng.binomial(1, 0.2 + 0.6 * rho * y0[tr])
            site_iid = site.copy()
            site_iid[te] = rng.binomial(1, 0.2 + 0.6 * rho * y0[te])
            site_shift = site.copy()
            site_shift[te] = rng.binomial(1, 0.2 + 0.6 * rho * y0.mean(), len(te))
            for mname in ["LR", "GBM"]:
                Xtr = X.iloc[tr].assign(scanner_site=site[tr])
                Xi = X.iloc[te].assign(scanner_site=site_iid[te])
                Xs = X.iloc[te].assign(scanner_site=site_shift[te])
                m = make_model(mname, seed).fit(Xtr.values, y0[tr])
                feats = list(Xtr.columns)
                bg = Xtr.values[rng.choice(len(tr), 100, replace=False)]
                phi = permutation_shapley(logodds_fn(m), Xi.values[:120], bg, n_perm=8, seed=seed)
                imp = global_importance(phi)
                k = feats.index("scanner_site")
                rows.append(dict(rho=rho, seed=seed, model=mname,
                                 auroc_iid=auroc(y0[te], m.predict_proba(Xi.values)[:, 1]),
                                 auroc_shift=auroc(y0[te], m.predict_proba(Xs.values)[:, 1]),
                                 scanner_rank=int((imp > imp[k]).sum() + 1),
                                 scanner_share=imp[k] / imp.sum()))
        print("E3 rho", rho, "done", flush=True)
    df = pd.DataFrame(rows); df.to_csv(f"{RES}/e3_breast_cancer.csv", index=False)
    print(df.groupby(["model", "rho"]).mean(numeric_only=True).round(3))
    return df


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    t = time.time()
    if which in ("e0", "all"): run_e0()
    if which in ("e1", "all"): run_e1()
    if which in ("e2", "all"): run_e2()
    if which in ("e3", "all"): run_e3()
    print(f"total {time.time()-t:.0f}s")
