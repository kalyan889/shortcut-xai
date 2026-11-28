"""
Synthetic ICU cohort with a *known* data-generating process.

The point of this simulator is that we know the truth:
  * which features causally drive deterioration risk (and by how much),
  * which features are pure shortcuts (zero causal effect, but label-correlated
    at the training hospital only),
  * where measurement bias (pulse-oximetry over-reading) and label bias
    (under-diagnosis / under-coding) were injected.

Because the true log-odds risk is *additive* in the observed features
(f(x) = b0 + sum_j g_j(x_j)), the exact interventional Shapley value of the
true risk function is simply  phi_j(x) = g_j(x_j) - E_bg[g_j(X_j)].
That gives us ground-truth explanations to grade SHAP against.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import numpy as np
import pandas as pd

CLINICAL_FEATURES = [
    "age", "sex", "group", "hr", "rr", "temp", "map", "lactate",
    "creatinine", "wbc", "spo2", "gcs", "chf", "ckd", "diabetes",
]
SHORTCUT_CONCENTRATED = ["stat_order_flag"]
SHORTCUT_DISTRIBUTED = ["n_lab_draws", "n_vitals_charted", "note_length", "n_orders"]

INTERCEPT = -4.5  # gives ~12.6% deterioration prevalence (oracle AUROC ~0.91)


def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


# ----------------------------------------------------------------------------
# True additive risk components g_j (log-odds). Inputs are TRUE physiology.
# ----------------------------------------------------------------------------
def g_components(df_true: pd.DataFrame) -> pd.DataFrame:
    g = pd.DataFrame(index=df_true.index)
    g["age"] = 0.030 * (df_true["age"] - 65)
    g["sex"] = 0.0 * df_true["sex"]
    g["group"] = 0.0 * df_true["group"]          # no causal effect of group
    g["hr"] = 0.020 * (df_true["hr"] - 85)
    g["rr"] = 0.080 * (df_true["rr"] - 18)
    g["temp"] = 0.80 * (df_true["temp"] - 37.2) ** 2  # U-shaped
    g["map"] = -0.035 * (df_true["map"] - 80)
    g["lactate"] = 1.10 * np.log(df_true["lactate"])
    g["creatinine"] = 0.60 * np.log(df_true["creatinine"])
    g["wbc"] = 0.40 * np.abs(np.log(df_true["wbc"]) - 2.2) / 0.3 * 0.5  # V-shaped
    g["spo2"] = -0.22 * (df_true["spo2_true"] - 97)    # depends on TRUE SpO2
    g["gcs"] = -0.22 * (df_true["gcs"] - 15)
    g["chf"] = 0.40 * df_true["chf"]
    g["ckd"] = 0.25 * df_true["ckd"]
    g["diabetes"] = 0.10 * df_true["diabetes"]
    return g


def true_logit(df_true: pd.DataFrame) -> np.ndarray:
    return INTERCEPT + g_components(df_true).sum(axis=1).to_numpy()


@dataclass
class SimConfig:
    n: int = 20000
    site: str = "A"                    # "A" = development site, "B" = deployment site
    shortcut_strength: float = 0.0     # rho in [0,1]
    shortcut_mode: str = "concentrated"  # "concentrated" | "distributed" | "none"
    spo2_bias: float = 0.0             # mean over-reading (points) of SpO2 in group B
    underdiagnosis: float = 0.0        # P(true positive recorded as negative | group B)
    group_prevalence: float = 0.30
    seed: int = 0
    extra: dict = field(default_factory=dict)


def simulate(cfg: SimConfig):
    """Return (X_observed, y_observed, y_true, truth_df).

    truth_df holds true physiology needed for ground-truth attributions.
    """
    rng = np.random.default_rng(cfg.seed + (0 if cfg.site == "A" else 10_000))
    n = cfg.n
    age = np.clip(rng.normal(65, 15, n), 18, 95)
    sex = rng.binomial(1, 0.5, n)
    group = rng.binomial(1, cfg.group_prevalence, n)
    chf = rng.binomial(1, _sigmoid(-2.6 + 0.045 * (age - 65)))
    ckd = rng.binomial(1, _sigmoid(-2.4 + 0.035 * (age - 65) + 0.4 * group))
    diabetes = rng.binomial(1, 0.22 + 0.10 * group)

    # latent severity
    s = rng.normal(0, 1, n) + 0.015 * (age - 65) + 0.45 * chf + 0.25 * ckd

    hr = 85 + 11 * s + rng.normal(0, 9, n)
    rr = 18 + 3.5 * s + rng.normal(0, 3, n)
    temp = 37.2 + 0.35 * s * rng.choice([-1, 1], n, p=[0.3, 0.7]) + rng.normal(0, 0.55, n)
    mapp = 80 - 7 * s + rng.normal(0, 9, n)
    lactate = np.exp(0.25 + 0.30 * s + rng.normal(0, 0.30, n))
    creat = np.exp(0.0 + 0.22 * s + 0.55 * ckd + rng.normal(0, 0.28, n))
    wbc = np.exp(2.2 + 0.18 * s * rng.choice([-1, 1], n, p=[0.25, 0.75]) + rng.normal(0, 0.28, n))
    spo2_true = np.clip(97 - 2.2 * s + rng.normal(0, 1.6, n), 75, 100)
    gcs = np.clip(15 - np.round(np.clip(1.3 * s + rng.normal(0, 1.0, n), 0, 12)), 3, 15)

    # Measurement bias: pulse oximeters over-read in group B (cf. Sjoding et al. NEJM 2020)
    spo2_meas = spo2_true + group * (cfg.spo2_bias + rng.normal(0, 1.0, n) * (cfg.spo2_bias > 0))
    spo2_meas = np.clip(spo2_meas, 75, 100)

    truth = pd.DataFrame(dict(age=age, sex=sex, group=group, hr=hr, rr=rr, temp=temp,
                              map=mapp, lactate=lactate, creatinine=creat, wbc=wbc,
                              spo2_true=spo2_true, gcs=gcs, chf=chf, ckd=ckd,
                              diabetes=diabetes))
    logit = true_logit(truth)
    y_true = rng.binomial(1, _sigmoid(logit))

    # Label bias: under-diagnosis / under-coding of true events in group B
    flip = (group == 1) & (y_true == 1) & (rng.random(n) < cfg.underdiagnosis)
    y_obs = np.where(flip, 0, y_true)

    X = truth.drop(columns=["spo2_true"]).copy()
    X["spo2"] = spo2_meas
    X = X[CLINICAL_FEATURES]

    rho = cfg.shortcut_strength
    if cfg.shortcut_mode == "concentrated":
        # "STAT order in first 6h": at site A clinicians' gestalt (which anticipates the
        # recorded outcome) drives ordering. At site B an EHR protocol fires STAT orders
        # for every sepsis-screen hit, so the flag is independent of the outcome.
        if cfg.site == "A":
            p = 0.20 + rho * 0.60 * y_obs
        else:
            p = np.full(n, 0.20 + rho * 0.60 * 0.13)
        X["stat_order_flag"] = rng.binomial(1, p)
    elif cfg.shortcut_mode == "distributed":
        # Same leakage, smeared across four innocuous-looking workflow counts. The 0.18
        # multiplier was chosen so internal-AUROC inflation at rho=1 matches the
        # concentrated shortcut (GBM ~0.93), making the two conditions comparable.
        lam = {"n_lab_draws": 6, "n_vitals_charted": 12, "note_length": 8, "n_orders": 10}
        for k, base in lam.items():
            if cfg.site == "A":
                mu = base * (1 + rho * 0.18 * y_obs)
            else:
                mu = np.full(n, base * (1 + rho * 0.18 * 0.13))
            X[k] = rng.poisson(mu)
    return X, y_obs, y_true, truth


def true_shapley(truth_explain: pd.DataFrame, truth_bg: pd.DataFrame, feature_names):
    """Exact interventional Shapley values of the TRUE additive log-odds risk.

    For features with no causal role (shortcuts) the true attribution is 0.
    """
    g_x = g_components(truth_explain)
    g_b = g_components(truth_bg).mean(axis=0)
    out = np.zeros((len(truth_explain), len(feature_names)))
    for j, f in enumerate(feature_names):
        if f in g_x.columns:
            out[:, j] = (g_x[f] - g_b[f]).to_numpy()
    return out
