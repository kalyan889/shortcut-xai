"""Generate all report/slide figures from ../results into ../figures."""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

RES, FIG = "../results", "../figures"
BLUE, ORANGE, AQUA, VIOLET, RED = "#2a78d6", "#eb6834", "#1baf7a", "#6250d6", "#e34948"
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
MODEL_COL = {"LR": BLUE, "GBM": ORANGE, "MLP": AQUA}
plt.rcParams.update({
    "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "legend.fontsize": 7,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.edgecolor": INK2,
    "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.6, "lines.linewidth": 2,
    "savefig.dpi": 300, "savefig.bbox": "tight", "font.family": "DejaVu Sans",
})


def save(fig, name):
    fig.savefig(f"{FIG}/{name}.pdf"); fig.savefig(f"{FIG}/{name}.png")
    plt.close(fig)


# ---------------------------------------------------------------- workflow
def fig_workflow():
    fig, ax = plt.subplots(figsize=(7.0, 2.9))
    ax.set_xlim(0, 100); ax.set_ylim(0, 40); ax.axis("off"); ax.grid(False)

    def box(x, y, w, h, title, body, col):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.2",
                                    fc=col + "1a", ec=col, lw=1.2))
        ax.text(x + w / 2, y + h - 2.2, title, ha="center", va="top", fontsize=7.6,
                weight="bold", color=INK)
        ax.text(x + w / 2, y + h - 6.0, body, ha="center", va="top", fontsize=6.2,
                color=INK2, linespacing=1.35)

    def arrow(x0, y0, x1, y1):
        ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=9,
                                     lw=1.1, color=INK2))
    box(0.5, 11, 17, 27, "1. Simulator", "Synthetic ICU cohort\n15 clinical features\nKNOWN additive\nlog-odds risk\n(ground truth)", BLUE)
    box(20.5, 25, 20, 13, "2a. Plant shortcuts", "STAT-order flag (1 col)\nor 4 workflow counts\nstrength ρ ∈ [0,1]", ORANGE)
    box(20.5, 9, 20, 13, "2b. Plant biases", "SpO$_2$ over-read (+3)\nunder-diagnosis u\nin group G", RED)
    box(43.5, 11, 16, 27, "3. Train", "Site A (n=20k)\nLR · GBM · MLP\n5 seeds\n\nTest: site A and\nsite B (shortcut\nbroken)", VIOLET)
    box(63, 11, 17, 27, "4. Explain", "Own interventional\nShapley estimator\n(validated vs exact)\n\nmodel φ  vs\nTRUE φ", AQUA)
    box(83.5, 11, 16, 27, "5. Audit & fix", "Detect? (rank,\nshare, grouped φ)\nFaithful?\nFix: pruning,\nthresholds,\ngold-label audit", ORANGE)
    arrow(17.9, 28, 20.1, 31); arrow(17.9, 20, 20.1, 15.5)
    arrow(40.9, 31, 43.1, 28); arrow(40.9, 15.5, 43.1, 20)
    arrow(59.9, 24.5, 62.6, 24.5); arrow(80.4, 24.5, 83.1, 24.5)
    ax.add_patch(FancyBboxPatch((0.5, 0.6), 99, 5.5, boxstyle="round,pad=0.4,rounding_size=1.2",
                                fc="#f4f3f0", ec=INK2, lw=0.8, ls="--"))
    ax.text(50.5, 3.35, "Real-data check (E3): plant a 'scanner site' shortcut in the Wisconsin "
            "breast-cancer dataset (n=569) and repeat steps 3–5", ha="center", va="center",
            fontsize=5.9, color=INK2)
    save(fig, "fig1_workflow")


# ---------------------------------------------------------------- E0
def fig_e0():
    d = pd.read_csv(f"{RES}/e0_validation.csv")
    g = d.groupby(["model", "n_perm"])["corr"].mean().unstack(0)
    fig, ax = plt.subplots(figsize=(3.3, 2.0))
    for m in ["LR", "GBM", "MLP"]:
        ax.plot(g.index, g[m], marker="o", ms=4, color=MODEL_COL[m], label=m)
    ax.axvline(16, color=INK2, lw=0.8, ls=":")
    ax.text(17, 0.76, "setting used\n(16 antithetic pairs)", fontsize=6.2, color=INK2)
    ax.set_xscale("log", base=2); ax.set_xticks(g.index); ax.set_xticklabels(g.index)
    ax.set_xlabel("permutations per point"); ax.set_ylabel("Pearson r vs exact Shapley")
    ax.set_ylim(0.7, 1.005); ax.legend(frameon=False, loc="lower right")
    save(fig, "fig2_estimator_validation")


# ---------------------------------------------------------------- E1
def fig_e1():
    d = pd.read_csv(f"{RES}/e1_shortcuts.csv"); d["drop"] = d.auroc_A - d.auroc_B
    fig, axs = plt.subplots(1, 3, figsize=(7.0, 2.2))
    # (a) internal vs external AUROC for GBM
    ax = axs[0]
    for mode, ls in [("concentrated", "-"), ("distributed", "--")]:
        s = d[(d.model == "GBM") & (d["mode"] == mode)].groupby("rho")
        ax.plot(s.auroc_A.mean().index, s.auroc_A.mean(), ls=ls, color=BLUE, marker="o", ms=3.5)
        ax.plot(s.auroc_B.mean().index, s.auroc_B.mean(), ls=ls, color=RED, marker="o", ms=3.5)
    ax.text(1.02, 0.947, "site A", color=INK2, fontsize=6.5, va="center")
    ax.text(1.02, 0.864, "site B", color=INK2, fontsize=6.5, va="center")
    ax.plot([], [], "-", color=INK2, label="concentrated"); ax.plot([], [], "--", color=INK2, label="distributed")
    ax.set_xlim(-0.05, 1.25)
    ax.set_xlabel("shortcut strength ρ"); ax.set_ylabel("AUROC (GBM)")
    ax.set_title("(a) Shortcut inflates site A,\nhurts site B", loc="left")
    ax.legend(frameon=False, loc="lower left")
    # (b) SHAP share vs drop
    ax = axs[1]
    for m in ["LR", "GBM", "MLP"]:
        for mode, mk in [("concentrated", "o"), ("distributed", "^")]:
            s = d[(d.model == m) & (d["mode"] == mode)]
            ax.scatter(s.shortcut_share, s["drop"], s=11, marker=mk, color=MODEL_COL[m],
                       alpha=0.75, lw=0, label=m if mode == "concentrated" else None)
    r = np.corrcoef(d.shortcut_share, d["drop"])[0, 1]
    ax.text(0.0, 0.085, f"pooled r = {r:.2f}; ● concentrated ▲ distributed", fontsize=5.8, color=INK2)
    ax.set_xlabel("SHAP mass on shortcut feature(s)"); ax.set_ylabel("AUROC drop (A − B)")
    ax.set_title("(b) Total SHAP share tracks\nthe harm", loc="left")
    ax.legend(frameon=False, loc="lower right", handletextpad=0.1)
    # (c) best rank
    ax = axs[2]
    for mode, ls in [("concentrated", "-"), ("distributed", "--")]:
        s = d[(d.model == "GBM") & (d["mode"] == mode)].groupby("rho").best_shortcut_rank.mean()
        ax.plot(s.index, s, ls=ls, color=ORANGE, marker="o", ms=3.5, label=mode)
    ax.axhspan(0.5, 5.5, color=AQUA, alpha=0.12, lw=0)
    ax.text(0.0, 4.7, "visible in a top-5 review", fontsize=6.2, color=INK2)
    ax.invert_yaxis(); ax.set_ylim(17, 0.5)
    ax.set_xlabel("shortcut strength ρ"); ax.set_ylabel("best rank of a shortcut feature")
    ax.set_title("(c) Distributed shortcut hides\nbelow the top 5 (GBM)", loc="left")
    ax.legend(frameon=False, loc="lower right")
    fig.tight_layout(w_pad=1.2)
    save(fig, "fig3_shortcut_detection")


def fig_mitigation():
    d = pd.read_csv(f"{RES}/e1_shortcuts.csv"); g = d[d.model == "GBM"]
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.0), sharey=True)
    cols = [("auroc_B", "no fix", "#b9b7b0"), ("top5_review_auroc_B", "top-5 SHAP review", BLUE),
            ("grouped_shap_auroc_B", "grouped SHAP (null-calibrated)", AQUA),
            ("oracle_drop_auroc_B", "oracle: drop true shortcut", VIOLET)]
    rhos = [0.25, 0.5, 0.75, 1.0]
    for ax, mode in zip(axs, ["concentrated", "distributed"]):
        s = g[g["mode"] == mode].groupby("rho").mean(numeric_only=True).loc[rhos]
        w = 0.19
        for k, (c, lab, col) in enumerate(cols):
            ax.bar(np.arange(len(rhos)) + (k - 1.5) * w, s[c], width=w - 0.02, color=col, label=lab)
        ax.set_xticks(range(len(rhos))); ax.set_xticklabels([f"ρ={r}" for r in rhos])
        ax.set_ylim(0.85, 0.915); ax.set_title(f"{mode} shortcut: site-B AUROC after fix", loc="left")
        ax.grid(axis="x", visible=False)
    axs[0].set_ylabel("external AUROC (GBM)")
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, fontsize=6.5, loc="upper center", ncol=4,
               bbox_to_anchor=(0.5, 1.07))
    fig.tight_layout()
    save(fig, "fig4_mitigation")


def fig_importance_example():
    phis = np.load(f"{RES}/e1_phis.npy", allow_pickle=True).item()
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.6))
    for ax, key, ttl in [(axs[0], "concentrated_1.0_GBM", "concentrated, ρ=1"),
                         (axs[1], "distributed_1.0_GBM", "distributed, ρ=1")]:
        e = phis[key]; feats = e["feats"]
        imp = np.abs(e["phi"]).mean(0); imp_t = np.abs(e["phi_true"]).mean(0)
        order = np.argsort(imp)[-12:]
        y = np.arange(len(order))
        sc = {"stat_order_flag", "n_lab_draws", "n_vitals_charted", "note_length", "n_orders"}
        colors = [RED if feats[i] in sc else BLUE for i in order]
        ax.barh(y + 0.2, imp[order], height=0.38, color=colors, label="model SHAP")
        ax.barh(y - 0.2, imp_t[order], height=0.38, color="#b9b7b0", label="true attribution")
        ax.set_yticks(y); ax.set_yticklabels([feats[i] for i in order])
        ax.set_xlabel("mean |φ| (log-odds)"); ax.set_title(f"GBM, {ttl}", loc="left")
        ax.grid(axis="y", visible=False)
    from matplotlib.patches import Patch
    axs[0].legend(handles=[Patch(color=BLUE, label="model SHAP (clinical)"),
                           Patch(color=RED, label="model SHAP (shortcut, true φ = 0)"),
                           Patch(color="#b9b7b0", label="true attribution")],
                  frameon=False, loc="lower right")
    fig.tight_layout()
    save(fig, "fig5_importance_example")


# ---------------------------------------------------------------- E2
def fig_e2():
    d = pd.read_csv(f"{RES}/e2_fairness.csv"); a = pd.read_csv(f"{RES}/e2_shap_audit.csv")
    fig, axs = plt.subplots(1, 3, figsize=(7.0, 2.3), gridspec_kw=dict(width_ratios=[1.5, 1, 1]))
    ax = axs[0]
    settings = [(0.0, 3.0), (0.25, 0.0), (0.5, 0.0), (0.5, 3.0)]
    labels = ["SpO$_2$ bias\nonly", "u=0.25", "u=0.5", "u=0.5 +\nSpO$_2$ bias"]
    meths = [("M0_baseline", "baseline", "#b9b7b0"), ("M1_unaware", "drop group", BLUE),
             ("M2_group_thresholds", "group thresholds", ORANGE),
             ("M3_gold_audit", "gold-label audit", AQUA)]
    w = 0.2
    for k, (m, lab, col) in enumerate(meths):
        vals = [d[(d.underdiagnosis == u) & (d.spo2_bias == b) & (d.method == m)].tpr_gap.mean()
                for u, b in settings]
        ax.bar(np.arange(4) + (k - 1.5) * w, vals, width=w - 0.02, color=col, label=lab)
    ax.axhline(0, color=INK2, lw=0.8)
    ax.set_xticks(range(4)); ax.set_xticklabels(labels, fontsize=6.3)
    ax.set_ylabel("TPR gap (other − G), true labels"); ax.grid(axis="x", visible=False)
    ax.set_title("(a) Missed deteriorations in group G", loc="left")
    ax.legend(frameon=False, fontsize=6.2, loc="upper left")
    # (b) calibration
    ax = axs[1]
    for k, (m, lab, col) in enumerate(meths):
        vals = [d[(d.underdiagnosis == u) & (d.spo2_bias == b) & (d.method == m)].oe_B.mean()
                for u, b in settings]
        ax.plot(range(4), vals, marker="o", ms=4, color=col, label=lab)
    ax.axhline(1, color=INK2, lw=0.8, ls=":")
    ax.set_xticks(range(4)); ax.set_xticklabels(["SpO$_2$", "u=.25", "u=.5", "both"], fontsize=6.5)
    ax.set_ylabel("observed / predicted (group G)")
    ax.set_title("(b) Group-G risk under-\nestimated (1 = calibrated)", loc="left")
    # (c) SHAP audit of spo2 in hypoxemic group-B patients
    ax = axs[2]
    s = a[a.spo2_bias == 3.0].groupby("underdiagnosis").mean(numeric_only=True)
    x = np.arange(len(s))
    ax.bar(x - 0.2, s.spo2_phi_true_B_hypox, width=0.38, color="#b9b7b0", label="true φ")
    ax.bar(x + 0.2, s.spo2_phi_model_B_hypox, width=0.38, color=RED, label="model SHAP φ")
    ax.set_xticks(x); ax.set_xticklabels([f"u={u}" for u in s.index])
    ax.set_ylabel("φ(SpO$_2$), hypoxemic group G")
    ax.set_title("(c) SHAP under-credits\nhypoxemia by 58–70%", loc="left")
    ax.legend(frameon=False, fontsize=6.3, loc="upper right"); ax.grid(axis="x", visible=False)
    ax.set_ylim(0, 1.45)
    fig.tight_layout(w_pad=1.0)
    save(fig, "fig6_bias")


def fig_e3():
    e = pd.read_csv(f"{RES}/e3_breast_cancer.csv"); e["drop"] = e.auroc_iid - e.auroc_shift
    fig, axs = plt.subplots(1, 2, figsize=(3.4, 1.8))
    for m in ["LR", "GBM"]:
        s = e[e.model == m].groupby("rho")
        axs[0].plot(s.scanner_rank.mean().index, s.scanner_rank.mean(), marker="o", ms=3.5,
                    color=MODEL_COL[m], label=m)
        axs[1].plot(s["drop"].mean().index, s["drop"].mean() * 100, marker="o", ms=3.5,
                    color=MODEL_COL[m], label=m)
    axs[0].invert_yaxis(); axs[0].set_ylabel("SHAP rank of\n'scanner_site' (of 31)")
    axs[1].set_ylabel("AUROC drop (×100)"); axs[1].set_ylim(0, 2)
    for ax in axs: ax.set_xlabel("ρ")
    axs[0].legend(frameon=False, loc="lower right")
    fig.tight_layout(w_pad=1.0)
    save(fig, "fig7_real_data")


if __name__ == "__main__":
    fig_workflow(); fig_e0(); fig_e1(); fig_mitigation(); fig_importance_example(); fig_e2(); fig_e3()
    print("figures written")
