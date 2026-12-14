"""
Protein abundance (SI8): do BR-GNN's node logic states track the measured abundance of the
protein each node represents, better than Standard GCN or a shuffled-rule
control?

Protein data: CCLE mass-spectrometry proteomics (Nusinow et al. 2020, via
cBioPortal study ccle_broad_2019, profile protein_quantification; log2
abundance relative to a bridge sample), downloaded manually from cBioPortal into
data/proteomics/ccle_proteomics_anchor_genes_log2_by_modelid.csv. This is
TOTAL protein abundance, not phosphorylation, so it measures how much of each
protein a cell line has, not how active the pathway is.

Per seed and condition (same models, training code, and selected lambda as
item_G), on held-out test cell lines that have proteomics: Spearman r between
each node's logic state and its own protein's abundance (RAS: mean of
KRAS/NRAS/HRAS). Paired t-tests across seeds: BR-GNN vs Standard GCN and
BR-GNN vs shuffled-rule. Bonferroni over all node x comparison tests.
Reference: Spearman r between each node's own input mRNA feature and protein.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import load_data_fixed, REPO_ROOT  # noqa: E402
from item_G_drug_mechanism_correlation import (  # noqa: E402
    CONDITIONS, EPOCHS, LAMBDA_BR, SEEDS, get_test_activations, train_one,
)

OUT_DIR = Path(__file__).resolve().parent / "results"
PROTEIN_PATH = REPO_ROOT / "data" / "proteomics" / "ccle_proteomics_anchor_genes_log2_by_modelid.csv"
MIN_LINES = 20  # skip a node if fewer test lines have its protein measured


def node_protein(protein_df, node):
    if node == "RAS":
        cols = [g for g in ["KRAS", "NRAS", "HRAS"] if g in protein_df.columns]
        return protein_df[cols].mean(axis=1, skipna=True)
    return protein_df[node]


def main():
    t0 = time.time()
    pyg_data_list, node_names, num_drugs, _ = load_data_fixed()
    train_data, test_data = train_test_split(pyg_data_list, test_size=0.2, random_state=42)
    protein = pd.read_csv(PROTEIN_PATH, index_col=0)
    test_ids = [d.model_id for d in test_data]
    test_with_protein = [m for m in test_ids if m in protein.index]
    print(f"Test lines: {len(test_ids)}; with proteomics: {len(test_with_protein)}")

    # Reference: each node's own input expression feature vs its protein.
    expr_by_node = pd.DataFrame(
        {name: [float(d.x[i, 1]) for d in test_data] for i, name in enumerate(node_names)}, index=test_ids)
    reference, n_lines = {}, {}
    for node in node_names:
        prot = node_protein(protein, node).reindex(test_with_protein).dropna()
        n_lines[node] = len(prot)
        if len(prot) >= MIN_LINES:
            reference[node] = float(stats.spearmanr(expr_by_node.loc[prot.index, node], prot).statistic)

    nodes = [n for n in node_names if n_lines[n] >= MIN_LINES]
    r = {c: {n: [] for n in nodes} for c in CONDITIONS}
    for seed in SEEDS:
        for condition in CONDITIONS:
            model = train_one(condition, seed, train_data, node_names, num_drugs)
            h = get_test_activations(model, test_data, node_names)
            for node in nodes:
                prot = node_protein(protein, node).reindex(test_with_protein).dropna()
                r[condition][node].append(float(stats.spearmanr(h.loc[prot.index, node], prot).statistic))
        print(f"[{time.time()-t0:5.0f}s] seed={seed} done")

    n_tests = 2 * len(nodes)
    summary = {}
    for node in nodes:
        entry = {"n_lines": n_lines[node], "mrna_reference_r": reference[node]}
        for c in CONDITIONS:
            v = np.array(r[c][node])
            entry[c] = {"mean_r": float(np.nanmean(v)), "sd_r": float(np.nanstd(v, ddof=1)), "values": v.tolist()}
        for other in ["std", "shuffled_rule"]:
            a, b = np.array(r["br"][node]), np.array(r[other][node])
            if np.allclose(a, b) or np.isnan(a).any() or np.isnan(b).any():
                entry[f"br_vs_{other}"] = {"t": None, "p": None}
            else:
                t = stats.ttest_rel(a, b)
                entry[f"br_vs_{other}"] = {"t": float(t.statistic), "p": float(t.pvalue)}
        summary[node] = entry

    out = {
        "config": {"seeds": SEEDS, "epochs": EPOCHS, "lambda_br": LAMBDA_BR, "conditions": CONDITIONS,
                   "protein_source": "CCLE proteomics (Nusinow 2020) via cBioPortal ccle_broad_2019_protein_quantification",
                   "n_test_with_protein": len(test_with_protein), "min_lines": MIN_LINES,
                   "n_tests": n_tests, "bonferroni_threshold": 0.05 / n_tests},
        "nodes": summary,
        "wall_time_sec": time.time() - t0,
    }
    with open(OUT_DIR / "item_M_protein_abundance.json", "w") as f:
        json.dump(out, f, indent=2)

    print(f"\nBonferroni threshold over {n_tests} tests: {0.05 / n_tests:.4f}")
    for node, e in summary.items():
        p_std, p_shuf = e["br_vs_std"]["p"], e["br_vs_shuffled_rule"]["p"]
        print(f"{node:7s} n={e['n_lines']:3d}  mRNA ref r={e['mrna_reference_r']:+.3f}  "
              f"Std {e['std']['mean_r']:+.3f}  BR {e['br']['mean_r']:+.3f}  Shuf {e['shuffled_rule']['mean_r']:+.3f}  "
              f"p(BR vs Std)={p_std if p_std is None else round(p_std, 4)}  "
              f"p(BR vs Shuf)={p_shuf if p_shuf is None else round(p_shuf, 4)}")


if __name__ == "__main__":
    main()
