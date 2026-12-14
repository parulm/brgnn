"""
Drug-mechanism correlation for the 11-node model (SI8): drug-mechanism-
matched pharmacological correlation, as a complement to CRISPR essentiality.

Rationale: CRISPR essentiality answers "is this gene
needed for the cell to survive at all" -- a different question from "does
this pathway drive the cell's response to a drug that specifically targets
it," which is what BR-GNN is actually trained to predict. Several of the 30
GDSC2 drugs have well-established, single-mechanism targets among our
anchor nodes (standard oncology pharmacology, not a proxy):

  BRAF   <- Dabrafenib, PLX-4720, SB590885            (direct BRAF inhibitors)
  MEK    <- Trametinib, Selumetinib, PD0325901,
            Refametinib                                (direct MEK inhibitors, hit MAP2K1 & MAP2K2)
  ERK    <- SCH772984, Ulixertinib, VX-11e,
            ERK_2440, ERK_6604                          (direct ERK inhibitors, hit MAPK1 & MAPK3)
  BCL2   <- Venetoclax, Navitoclax, Obatoclax,
            Sabutoclax, TW 37                           (BCL2(-family) inhibitors)

Hypothesis (standard "oncogene addiction" pharmacology, e.g. venetoclax /
BCL2-dependency): on held-out test cell lines, a node's predicted
activation h_v should correlate NEGATIVELY with LN_IC50 for drugs that
inhibit it -- higher predicted pathway activation -> more drug sensitivity
-> lower LN_IC50. Evaluated with Spearman correlation, using only cell
lines with REAL (non-imputed) GDSC2 measurements for that drug.

TP53 is run as a separate, exploratory secondary analysis: MDM2 antagonists
(Nutlin-3a, Serdemetan) reactivate WT p53 and should show the same negative
correlation; mutant-p53 reactivators (MIRA-1, PRIMA-1MET) work in the
opposite genetic context and may show the opposite sign.

Compares Standard GCN (lambda=0), BR-GNN (true rules, selected
lambda), and a shuffled-rule control, on the exact
same held-out test cell lines, over 5 seeds.
"""
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy.stats import spearmanr, ttest_rel
from sklearn.model_selection import train_test_split
from torch_geometric.loader import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import selected_lambda, BooleanGNN, calculate_logic_loss, load_data_fixed, REPO_ROOT  # noqa: E402

OUT_DIR = Path(__file__).resolve().parent / "results"
SEEDS = [0, 1, 2, 3, 4]
EPOCHS = 50
LAMBDA_BR = selected_lambda("11node")
HIDDEN = 64
CONDITIONS = ["std", "br", "shuffled_rule"]

PRIMARY_ENTRIES = [
    {"label": "BRAF", "node": "BRAF", "drugs": ["Dabrafenib", "PLX-4720", "SB590885"]},
    {"label": "MEK", "node": "MAP2K1", "drugs": ["Trametinib", "Selumetinib", "PD0325901", "Refametinib"]},
    {"label": "MEK", "node": "MAP2K2", "drugs": ["Trametinib", "Selumetinib", "PD0325901", "Refametinib"]},
    {"label": "ERK", "node": "MAPK1", "drugs": ["SCH772984", "Ulixertinib", "VX-11e", "ERK_2440", "ERK_6604"]},
    {"label": "ERK", "node": "MAPK3", "drugs": ["SCH772984", "Ulixertinib", "VX-11e", "ERK_2440", "ERK_6604"]},
    {"label": "BCL2", "node": "BCL2", "drugs": ["Venetoclax", "Navitoclax", "Obatoclax Mesylate", "Sabutoclax", "TW 37"]},
]
SECONDARY_ENTRIES = [
    {"label": "TP53_mdm2", "node": "TP53", "drugs": ["Nutlin-3a (-)", "Serdemetan"]},
    {"label": "TP53_mutreact", "node": "TP53", "drugs": ["MIRA-1", "PRIMA-1MET"]},
]
ALL_ENTRIES = PRIMARY_ENTRIES + SECONDARY_ENTRIES


def set_all_seeds(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def train_one(condition, seed, train_data, node_names, num_drugs):
    set_all_seeds(seed)
    lambd = 0.0 if condition == "std" else LAMBDA_BR
    logic_node_names = node_names
    if condition == "shuffled_rule":
        rng = random.Random(12345)
        logic_node_names = node_names[:]
        rng.shuffle(logic_node_names)

    loader = DataLoader(train_data, batch_size=32, shuffle=True)
    model = BooleanGNN(in_channels=2, hidden_channels=HIDDEN, out_channels=num_drugs)
    opt = torch.optim.Adam(model.parameters(), lr=0.001)
    for _ in range(EPOCHS):
        model.train()
        for batch in loader:
            batch_y = batch.y.view(-1, num_drugs)
            opt.zero_grad()
            y_p, h = model(batch.x, batch.edge_index, batch.batch)
            mse = F.mse_loss(y_p, batch_y)
            logic = calculate_logic_loss(h, logic_node_names, None)
            (mse + lambd * logic).backward()
            opt.step()
    model.eval()
    return model


def get_test_activations(model, test_data, node_names):
    """Returns DataFrame [model_id x node_names] of bottleneck activations on the test set."""
    loader = DataLoader(test_data, batch_size=len(test_data))
    batch = next(iter(loader))
    with torch.no_grad():
        _, h = model(batch.x, batch.edge_index, batch.batch)
    h = h.view(len(test_data), -1).numpy()
    model_ids = [d.model_id for d in test_data]
    return pd.DataFrame(h, index=model_ids, columns=node_names)


def main():
    t0 = time.time()
    pyg_data_list, node_names, num_drugs, common_models = load_data_fixed()
    train_data, test_data = train_test_split(pyg_data_list, test_size=0.2, random_state=42)
    test_model_ids = [d.model_id for d in test_data]
    print(f"Train={len(train_data)} Test={len(test_data)}")

    # Raw (non-imputed) drug response, for correlation ground truth
    import pickle as _pickle
    with open(REPO_ROOT / "data" / "aligned_data.pkl", "rb") as f:
        aligned = _pickle.load(f)
    raw_pivot = aligned["drug_response"].pivot_table(index="ModelID", columns="DRUG_NAME", values="LN_IC50")
    raw_pivot = raw_pivot.loc[[m for m in test_model_ids if m in raw_pivot.index]]
    print(f"Drug response available for {len(raw_pivot)}/{len(test_model_ids)} test cell lines")

    drug_universe = sorted(set(d for e in ALL_ENTRIES for d in e["drugs"]))
    for d in drug_universe:
        n = raw_pivot[d].notna().sum() if d in raw_pivot.columns else 0
        print(f"  {d:25s} n_real (test set)={n}")

    # results[condition][(label, node, drug)] = list of {r,p,n} across seeds
    result_keys = [(e["label"], e["node"], d) for e in ALL_ENTRIES for d in e["drugs"]]
    results = {c: {k: [] for k in result_keys} for c in CONDITIONS}

    for seed in SEEDS:
        for condition in CONDITIONS:
            model = train_one(condition, seed, train_data, node_names, num_drugs)
            h_df = get_test_activations(model, test_data, node_names)
            for e in ALL_ENTRIES:
                node = e["node"]
                if node not in h_df.columns:
                    continue
                for drug in e["drugs"]:
                    if drug not in raw_pivot.columns:
                        continue
                    sub = raw_pivot[[drug]].join(h_df[[node]], how="inner").dropna()
                    if len(sub) < 10:
                        continue
                    r, p = spearmanr(sub[node], sub[drug])
                    results[condition][(e["label"], node, drug)].append({"r": float(r), "p": float(p), "n": int(len(sub))})
            print(f"[{time.time()-t0:5.0f}s] seed={seed} {condition:14s} done")

    # Aggregate: mean r per (condition, group_label), averaging across seeds and across all (node, drug) pairs in that label
    group_summary = {}
    all_labels = sorted(set(e["label"] for e in ALL_ENTRIES))
    for group_label in all_labels:
        keys_in_group = [k for k in result_keys if k[0] == group_label]
        group_summary[group_label] = {}
        for condition in CONDITIONS:
            per_seed_means = []
            for si in range(len(SEEDS)):
                rs = [results[condition][k][si]["r"] for k in keys_in_group if si < len(results[condition][k])]
                if rs:
                    per_seed_means.append(float(np.mean(rs)))
            group_summary[group_label][condition] = {
                "mean_r": float(np.mean(per_seed_means)) if per_seed_means else None,
                "sd_r": float(np.std(per_seed_means, ddof=1)) if len(per_seed_means) > 1 else None,
                "per_seed_r": per_seed_means,
            }

    # Paired tests: BR-GNN vs std, BR-GNN vs shuffled_rule, per group (paired by seed)
    tests = {}
    for group_label, cond_data in group_summary.items():
        tests[group_label] = {}
        br_vals = cond_data["br"]["per_seed_r"]
        for other in ["std", "shuffled_rule"]:
            other_vals = cond_data[other]["per_seed_r"]
            if len(br_vals) == len(other_vals) and len(br_vals) > 1:
                t_res = ttest_rel(br_vals, other_vals)
                tests[group_label][f"br_vs_{other}"] = {"t": float(t_res.statistic), "p": float(t_res.pvalue)}

    results_serializable = {
        c: {f"{label}|{node}|{drug}": v for (label, node, drug), v in results[c].items()}
        for c in CONDITIONS
    }
    out = {
        "config": {"seeds": SEEDS, "epochs": EPOCHS, "lambda_br": LAMBDA_BR, "conditions": CONDITIONS,
                   "entries": ALL_ENTRIES},
        "raw_results": results_serializable,
        "group_summary": group_summary,
        "paired_tests": tests,
        "wall_time_sec": time.time() - t0,
    }
    out_path = OUT_DIR / "item_G_drug_mechanism_correlation.json"
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)

    print("\n" + "=" * 90)
    print("GROUP-LEVEL MEAN SPEARMAN r (h_v vs LN_IC50; hypothesis: negative for primary groups)")
    for group_label, cond_data in group_summary.items():
        print(f"\n-- {group_label} --")
        for condition in CONDITIONS:
            s = cond_data[condition]
            if s["mean_r"] is None:
                print(f"  {condition:14s} no data")
            else:
                sd_str = f"{s['sd_r']:.3f}" if s["sd_r"] is not None else "n/a"
                print(f"  {condition:14s} mean_r={s['mean_r']:+.3f}  sd={sd_str}")
        if group_label in tests:
            for k, v in tests[group_label].items():
                print(f"    {k}: t={v['t']:+.3f} p={v['p']:.4f}")

    print(f"\nWall time: {time.time()-t0:.0f}s. Saved to {out_path}")


if __name__ == "__main__":
    main()
