"""Figure 3: main comparisons, from the saved results in experiments/results/.
(A) 11-node test MSE, (B) 11-node Logic Violation, (C) 2,000-node test MSE.
"""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

R = Path(__file__).resolve().parent.parent / "experiments" / "results"
L = lambda f: json.load(open(R / f"{f}.json"))
OUT = Path(__file__).resolve().parent / "fig3_main_comparison.png"

C = {"Standard GCN": "#2a78d6", "BR-GNN": "#eb6834", "Shuffled-rule": "#1baf7a",
     "Random-anchor": "#eda100", "Topology-only": "#e87ba4"}
INK, MUTED, GRID = "#1f1f1e", "#6b6a64", "#e6e5e0"

a = L("item_A_main_multiseed_lambda0.2")
acc = {"Standard GCN": a["std"]["mse_values"], "Shuffled-rule": a["shuffled_rule"]["mse_values"],
       "BR-GNN": a["br"]["mse_values"]}
viol = {"Standard GCN": a["std"]["logic_values"], "Shuffled-rule": a["shuffled_rule"]["logic_values"],
        "BR-GNN": a["br"]["logic_values"]}
b = L("item_BCFK_scaleup_full")["conditions"]
mse = {"Standard GCN": b["std"]["mse_values"], "Random-anchor": b["random_anchor"]["mse_values"],
       "Topology-only": L("item_C2_topology_only_scaleup")["mse_values"],
       "Shuffled-rule": b["shuffled_rule"]["mse_values"], "BR-GNN": b["br"]["mse_values"]}

p = lambda x, y: stats.ttest_rel(x, y).pvalue
fmt = lambda v: "p < 0.0001" if v < 1e-4 else f"p = {v:.2g}" if v < 0.01 else f"p = {v:.3f}"

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": MUTED,
                     "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": MUTED})
fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), gridspec_kw={"width_ratios": [3, 3, 5], "wspace": 0.34})


def strip(ax, data, log=False):
    rng = np.random.default_rng(0)
    for i, (name, vals) in enumerate(data.items()):
        vals = np.asarray(vals)
        m, s = vals.mean(), vals.std(ddof=1)
        ax.errorbar(i, m, yerr=s, fmt="none", ecolor=INK, elinewidth=1.2, capsize=0, zorder=2)
        ax.plot([i - 0.22, i + 0.22], [m, m], color=INK, lw=2, zorder=3, solid_capstyle="round")
        ax.scatter(i + rng.uniform(-0.12, 0.12, len(vals)), vals, s=46, color=C[name],
                   edgecolor="white", linewidth=1.2, zorder=4)
    wrap = {"Standard GCN": "Standard\nGCN", "Shuffled-rule": "Shuffled\nrules", "Random-anchor": "Random\nanchors",
            "Topology-only": "Random\ngraph"}
    ax.set_xticks(range(len(data)), [wrap.get(n, n) for n in data])
    ax.set_xlim(-0.6, len(data) - 0.4)
    if log:
        ax.set_yscale("log")
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for sp in ["top", "right"]:
        ax.spines[sp].set_visible(False)
    ax.tick_params(axis="x", length=0)
    for lbl in ax.get_xticklabels():
        if lbl.get_text() == "BR-GNN":
            lbl.set_fontweight("bold")


def bracket(ax, i, j, y, text, log=False):
    h = y * 0.06 if log else y * 0.004
    ax.plot([i, i, j, j], [y, y + h, y + h, y], color=MUTED, lw=1)
    ax.text((i + j) / 2, y + h * (1.4 if not log else 1.25), text, ha="center", va="bottom", fontsize=9, color=INK)


# (A) 11-node: accuracy
ax = axes[0]
strip(ax, acc)
ax.set_ylabel("Test MSE (LN_IC50)")
ax.set_title("A   Predictive accuracy\n     11-node network, n = 5 seeds", loc="left", fontsize=11, color=INK, pad=12)
ax.set_ylim(2.55, 2.695)
gain = 1 - np.mean(acc["BR-GNN"]) / np.mean(acc["Standard GCN"])
bracket(ax, 0, 2, 2.673, f"{gain:.0%} lower, {fmt(p(acc['BR-GNN'], acc['Standard GCN']))}")

# (B) 11-node: rule specificity
ax = axes[1]
strip(ax, viol, log=True)
ax.set_ylabel("Violation of the true rules (log scale)")
ax.set_title("B   Rule specificity\n     11-node network, n = 5 seeds", loc="left", fontsize=11, color=INK, pad=12)
ax.set_ylim(0.05, 9)
bracket(ax, 1, 2, 0.24, fmt(p(viol["BR-GNN"], viol["Shuffled-rule"])), log=True)
bracket(ax, 0, 2, 3.0, f"20× lower, {fmt(p(viol['BR-GNN'], viol['Standard GCN']))}", log=True)

# (C) 2,000-node: anchor placement
ax = axes[2]
strip(ax, mse)
ax.set_ylabel("Test MSE (LN_IC50)")
ax.set_title("C   Accuracy gain requires correct anchors\n     2,000-node graph, n = 3 seeds", loc="left", fontsize=11, color=INK, pad=12)
ax.set_ylim(1.86, 2.22)
bracket(ax, 1, 4, 2.135, f"vs. random anchors: {fmt(p(mse['BR-GNN'], mse['Random-anchor']))}")
bracket(ax, 0, 4, 2.175, f"7% lower than Standard GCN, {fmt(p(mse['BR-GNN'], mse['Standard GCN']))}")

fig.text(0.01, -0.02, "Points: individual training seeds. Line: mean; whisker: ±1 SD. Paired t-tests across seeds.",
         fontsize=8.5, color=MUTED)
fig.savefig(OUT, dpi=200, bbox_inches="tight", facecolor="white")
print(OUT)
