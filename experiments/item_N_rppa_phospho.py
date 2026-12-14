"""
RPPA (phospho)protein (SI8): do BR-GNN's node logic states track measured pathway ACTIVITY
(phospho-protein) or protein level by RPPA, better than Standard GCN or a
shuffled-rule control?

Protein data: CCLE reverse-phase protein array (Ghandi et al. 2019; DepMap
"CCLE 2019" release, CCLE_RPPA_20181003.csv), antibody targets and validation
status from CCLE_RPPA_Ab_info_20181226.csv. Cell lines are mapped from CCLE
names to ModelIDs via data/Model.csv.

Primary readout per node (fixed before looking at results): the phospho-site
that reports activation where one exists, otherwise total protein. Secondary
readouts (total-protein antibodies, the "_Caution" antibodies and the cleaved
caspase-7 proxy for CASP3) are reported but not counted in the Bonferroni family.

Per seed and condition (same models, training code, and selected lambda as
item_G / item_M), on held-out test cell lines that have RPPA: Spearman r between
each node's logic state and its readout. Paired t-tests across seeds: BR-GNN vs
Standard GCN and BR-GNN vs shuffled-rule. Bonferroni over primary node x
comparison tests. Reference: Spearman r between each node's own input mRNA
feature and the readout.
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
RPPA_PATH = REPO_ROOT / "data" / "rppa" / "CCLE_RPPA_20181003.csv"
AB_INFO_PATH = REPO_ROOT / "data" / "rppa" / "CCLE_RPPA_Ab_info_20181226.csv"
MODEL_PATH = REPO_ROOT / "data" / "Model.csv"

# node -> (primary antibody, kind); CST 9154 (MEK1_pS217_S221) detects phospho-MEK1/2.
PRIMARY = {
    "MAPK1": ("MAPK_pT202_Y204", "phospho"),
    "MAPK3": ("MAPK_pT202_Y204", "phospho"),
    "MAP2K1": ("MEK1_pS217_S221", "phospho"),
    "MAP2K2": ("MEK1_pS217_S221", "phospho"),
    "RAF1": ("C-Raf_pS338", "phospho"),
    "BRAF": ("B-Raf_pS445", "phospho"),
    "BCL2": ("Bcl-2", "total"),
    "BAX": ("Bax", "total"),
    "TP53": ("p53_Caution", "total"),
    "RAS": ("N-Ras", "total"),
}
SECONDARY = {
    "MAPK1": ["ERK2_Caution"],
    "MAP2K1": ["MEK1"],
    "RAF1": ["C-Raf(MP05-739)", "C-Raf(BD610151)_Caution"],
    "BRAF": ["B-Raf_Caution"],
    "CASP3": ["Caspase-7_cleavedD198_Caution"],
}


def load_rppa():
    rppa = pd.read_csv(RPPA_PATH, index_col=0)
    models = pd.read_csv(MODEL_PATH, usecols=["ModelID", "CCLEName"]).dropna()
    rppa.index = rppa.index.map(dict(zip(models.CCLEName, models.ModelID)))
    rppa = rppa[rppa.index.notna()]
    return rppa[~rppa.index.duplicated()]


def main():
    t0 = time.time()
    ab_info = pd.read_csv(AB_INFO_PATH).set_index("Antibody_Name")
    rppa = load_rppa()
    pyg_data_list, node_names, num_drugs, _ = load_data_fixed()
    train_data, test_data = train_test_split(pyg_data_list, test_size=0.2, random_state=42)
    test_ids = [d.model_id for d in test_data]
    test_with_rppa = [m for m in test_ids if m in rppa.index]
    print(f"Test lines: {len(test_ids)}; with RPPA: {len(test_with_rppa)}")

    pairs = [(n, ab, kind, True) for n, (ab, kind) in PRIMARY.items() if n in node_names]
    pairs += [(n, ab, "secondary", False) for n, abs_ in SECONDARY.items() if n in node_names for ab in abs_]
    readout = {ab: rppa[ab].reindex(test_with_rppa).dropna() for _, ab, _, _ in pairs}

    expr_by_node = pd.DataFrame(
        {name: [float(d.x[i, 1]) for d in test_data] for i, name in enumerate(node_names)}, index=test_ids)
    reference = {(n, ab): float(stats.spearmanr(expr_by_node.loc[readout[ab].index, n], readout[ab]).statistic)
                 for n, ab, _, _ in pairs}

    r = {c: {(n, ab): [] for n, ab, _, _ in pairs} for c in CONDITIONS}
    for seed in SEEDS:
        for condition in CONDITIONS:
            model = train_one(condition, seed, train_data, node_names, num_drugs)
            h = get_test_activations(model, test_data, node_names)
            for n, ab, _, _ in pairs:
                y = readout[ab]
                r[condition][(n, ab)].append(float(stats.spearmanr(h.loc[y.index, n], y).statistic))
        print(f"[{time.time()-t0:5.0f}s] seed={seed} done")

    n_tests = 2 * sum(primary for *_, primary in pairs)
    rows = []
    for n, ab, kind, primary in pairs:
        entry = {"node": n, "antibody": ab, "target_genes": ab_info.loc[ab, "Target_Genes"],
                 "validation_status": ab_info.loc[ab, "Validation_Status"], "readout": kind, "primary": primary,
                 "n_lines": len(readout[ab]), "mrna_reference_r": reference[(n, ab)]}
        for c in CONDITIONS:
            v = np.array(r[c][(n, ab)])
            entry[c] = {"mean_r": float(np.nanmean(v)), "sd_r": float(np.nanstd(v, ddof=1)), "values": v.tolist()}
        for other in ["std", "shuffled_rule"]:
            a, b = np.array(r["br"][(n, ab)]), np.array(r[other][(n, ab)])
            if np.allclose(a, b) or np.isnan(a).any() or np.isnan(b).any():
                entry[f"br_vs_{other}"] = {"t": None, "p": None}
            else:
                t = stats.ttest_rel(a, b)
                entry[f"br_vs_{other}"] = {"t": float(t.statistic), "p": float(t.pvalue)}
        rows.append(entry)

    out = {
        "config": {"seeds": SEEDS, "epochs": EPOCHS, "lambda_br": LAMBDA_BR, "conditions": CONDITIONS,
                   "rppa_source": "CCLE RPPA (Ghandi 2019), DepMap CCLE 2019 release, CCLE_RPPA_20181003.csv",
                   "n_test": len(test_ids), "n_test_with_rppa": len(test_with_rppa),
                   "n_primary_tests": n_tests, "bonferroni_threshold": 0.05 / n_tests},
        "rows": rows,
        "wall_time_sec": time.time() - t0,
    }
    with open(OUT_DIR / "item_N_rppa_phospho.json", "w") as f:
        json.dump(out, f, indent=2)

    print(f"\nBonferroni threshold over {n_tests} primary tests: {0.05 / n_tests:.4f}")
    for e in rows:
        p_std, p_shuf = e["br_vs_std"]["p"], e["br_vs_shuffled_rule"]["p"]
        print(f"{'*' if e['primary'] else ' '} {e['node']:7s} {e['antibody']:30s} n={e['n_lines']:3d}  "
              f"mRNA r={e['mrna_reference_r']:+.3f}  Std {e['std']['mean_r']:+.3f}  BR {e['br']['mean_r']:+.3f}  "
              f"Shuf {e['shuffled_rule']['mean_r']:+.3f}  "
              f"p(BR vs Std)={p_std if p_std is None else round(p_std, 4)}  "
              f"p(BR vs Shuf)={p_shuf if p_shuf is None else round(p_shuf, 4)}")


if __name__ == "__main__":
    main()
