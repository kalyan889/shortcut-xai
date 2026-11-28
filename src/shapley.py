"""
Model-agnostic interventional Shapley values, implemented from scratch
(the `shap` package is not available in our environment, so we wrote our own
and validated it against brute-force exact Shapley values).

Estimator: antithetic permutation sampling (Strumbelj & Kononenko 2014;
Mitchell et al. 2022). For each explained point and each sampled permutation
we walk from a random background row to x, switching one feature at a time,
and credit each feature with the change in model output (log-odds).
"""
from __future__ import annotations

import itertools
import math
import numpy as np


def logodds_fn(model):
    def f(X):
        p = model.predict_proba(X)[:, 1]
        p = np.clip(p, 1e-6, 1 - 1e-6)
        return np.log(p / (1 - p))
    return f


def permutation_shapley(f, X, background, n_perm=32, antithetic=True, seed=0,
                        chunk=200):
    """Estimate Shapley values phi (n x d) of f at rows X.

    f          : callable mapping (m x d) array -> (m,) outputs
    X          : (n x d) points to explain
    background : (k x d) background sample (interventional baseline)
    """
    rng = np.random.default_rng(seed)
    X = np.asarray(X, dtype=float)
    B = np.asarray(background, dtype=float)
    n, d = X.shape
    phi = np.zeros((n, d))
    for start in range(0, n, chunk):
        Xc = X[start:start + chunk]
        m = len(Xc)
        acc = np.zeros((m, d))
        reps = 0
        for _ in range(n_perm):
            perm = np.argsort(rng.random((m, d)), axis=1)
            perms = [perm, perm[:, ::-1]] if antithetic else [perm]
            bidx = rng.integers(0, len(B), m)
            for P in perms:
                Z = np.repeat(B[bidx][:, None, :], d + 1, axis=1)  # (m, d+1, d)
                # step k: first k features of permutation taken from x
                for k in range(1, d + 1):
                    cols = P[:, k - 1]
                    Z[np.arange(m), k:, cols] = Xc[np.arange(m), cols][:, None]
                out = f(Z.reshape(-1, d)).reshape(m, d + 1)
                delta = np.diff(out, axis=1)  # (m, d)
                np.put_along_axis(acc, P, np.take_along_axis(acc, P, 1) + delta, 1)
                reps += 1
        phi[start:start + m] = acc / reps
    return phi


def exact_shapley(f, x, background):
    """Brute-force exact interventional Shapley for ONE point (2^d coalitions)."""
    x = np.asarray(x, dtype=float)
    B = np.asarray(background, dtype=float)
    d = len(x)
    masks = np.array(list(itertools.product([0, 1], repeat=d)), dtype=bool)  # (2^d, d)
    # value of each coalition: mean over background
    v = np.zeros(len(masks))
    for i0 in range(0, len(masks), 4096):
        mk = masks[i0:i0 + 4096]
        Z = np.where(mk[:, None, :], x[None, None, :], B[None, :, :])  # (c, k, d)
        v[i0:i0 + len(mk)] = f(Z.reshape(-1, d)).reshape(len(mk), len(B)).mean(1)
    idx = masks.astype(int) @ (1 << np.arange(d)[::-1])
    val = np.empty(len(masks)); val[idx] = v
    sizes = masks.sum(1)
    w = np.array([math.factorial(s) * math.factorial(d - s - 1) / math.factorial(d)
                  if s < d else 0 for s in range(d + 1)])
    phi = np.zeros(d)
    for j in range(d):
        bit = 1 << (d - 1 - j)
        without = ~masks[:, j]
        ids = idx[without]
        phi[j] = np.sum(w[sizes[without]] * (val[ids | bit] - val[ids]))
    return phi


def global_importance(phi):
    return np.abs(phi).mean(axis=0)
