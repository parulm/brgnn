"""CRISPR Top-K agreement for the 11-node model (SI8).

At the selected lambda, with 5 seeds and an empirical permutation null. Mirrors
the CRISPR routine of item_BCFK_scaleup_full.py for the 11-node model and graph.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy.stats import pearsonr, spearmanr
from sklearn.model_selection import train_test_split
from torch_geometric.loader import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import BooleanGNN, calculate_logic_loss, load_data_fixed, selected_lambda, REPO_ROOT  # noqa: E402

OUT_DIR = Path(__file__).resolve().parent / "results"
SEEDS = [0, 1, 2, 3, 4]
EPOCHS = 50
LAMBDA_BR = selected_lambda("11node")
HIDDEN = 64
TOPK_LIST = [1, 3]
N_PERM = 5000


def set_all_seeds(seed):
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_crispr_for_nodes(model_ids, node_names):
    crispr_df = pd.read_csv(REPO_ROOT / "data" / "CRISPRGeneEffect.csv", index_col=0)
    crispr_df.columns = [c.split(" ")[0] for c in crispr_df.columns]
    common_eval = [m for m in model_ids if m in crispr_df.index]
    out = pd.DataFrame(index=common_eval, columns=node_names, dtype=float)
    for g in node_names:
        if g == "RAS":
            ras_genes = [rg for rg in ["KRAS", "NRAS", "HRAS"] if rg in crispr_df.columns]
            out[g] = crispr_df.loc[common_eval, ras_genes].min(axis=1) if ras_genes else 0.0
        elif g in crispr_df.columns:
            out[g] = crispr_df.loc[common_eval, g]
        else:
            out[g] = 0.0
    return out


def train_one(condition, seed, train_data, node_names, num_drugs):
    set_all_seeds(seed)
    lambd = 0.0 if condition == "std" else LAMBDA_BR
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
            logic = calculate_logic_loss(h, node_names, None)
            (mse + lambd * logic).backward()
            opt.step()
    model.eval()
    return model


def crispr_eval(model, data_list, node_names, crispr_df, topk_list):
    model_ids_with_crispr = [d.model_id for d in data_list if d.model_id in crispr_df.index]
    data_by_id = {d.model_id: d for d in data_list}
    n_nodes = len(node_names)

    per_k_hits = {k: [] for k in topk_list}
    spearman_vals = []
    for mid in model_ids_with_crispr:
        d = data_by_id[mid]
        with torch.no_grad():
            y_orig, h_orig = model(d.x, d.edge_index, torch.zeros(n_nodes, dtype=torch.long))
        deltas = []
        for i in range(n_nodes):
            h_pert = h_orig.clone()
            h_pert[0, i] = 0.0
            with torch.no_grad():
                y_pert = model.regressor(h_pert)
            deltas.append(torch.abs(y_orig - y_pert).sum().item())
        true_scores = crispr_df.loc[mid, node_names].values.astype(float)
        s, _ = spearmanr(deltas, true_scores)
        if not np.isnan(s):
            spearman_vals.append(s)
        for k in topk_list:
            top_true = set(np.argsort(true_scores)[:k])
            top_pred = set(np.argsort(deltas)[-k:])
            per_k_hits[k].append(len(top_true & top_pred) / k)

    observed = {k: float(np.mean(v)) for k, v in per_k_hits.items()}
    true_topk_sets = {k: [] for k in topk_list}
    for mid in model_ids_with_crispr:
        true_scores = crispr_df.loc[mid, node_names].values.astype(float)
        for k in topk_list:
            true_topk_sets[k].append(set(np.argsort(true_scores)[:k]))

    rng = np.random.default_rng(0)
    null_means = {k: [] for k in topk_list}
    for _ in range(N_PERM):
        for k in topk_list:
            hits = [len(ts & set(rng.permutation(n_nodes)[:k])) / k for ts in true_topk_sets[k]]
            null_means[k].append(float(np.mean(hits)))

    null_summary = {}
    for k in topk_list:
        arr = np.array(null_means[k])
        null_summary[k] = {
            "observed": observed[k], "null_mean": float(arr.mean()),
            "null_ci95": [float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5))],
            "empirical_p_ge_observed": float(np.mean(arr >= observed[k])),
        }
    return {"n_cell_lines": len(model_ids_with_crispr), "mean_spearman": float(np.mean(spearman_vals)), "per_k": null_summary}


def main():
    pyg_data_list, node_names, num_drugs, common_models = load_data_fixed()
    train_data, test_data = train_test_split(pyg_data_list, test_size=0.2, random_state=42)
    crispr_df = load_crispr_for_nodes(common_models, node_names)
    print(f"CRISPR overlap: {len(crispr_df)} / {len(common_models)} cell lines. Node universe: {node_names}")

    results = {"std": [], "br": []}
    for seed in SEEDS:
        for condition in ["std", "br"]:
            model = train_one(condition, seed, train_data, node_names, num_drugs)
            res = crispr_eval(model, test_data, node_names, crispr_df, TOPK_LIST)
            results[condition].append(res)
            print(f"seed={seed} {condition:4s}  n={res['n_cell_lines']}  spearman={res['mean_spearman']:.4f}  "
                  f"Top1={res['per_k'][1]['observed']:.3f} (null={res['per_k'][1]['null_mean']:.3f})  "
                  f"Top3={res['per_k'][3]['observed']:.3f} (null={res['per_k'][3]['null_mean']:.3f})")

    out = {"config": {"seeds": SEEDS, "lambda_br": LAMBDA_BR, "epochs": EPOCHS, "n_perm": N_PERM, "node_names": node_names},
           "results": results}
    out_path = OUT_DIR / "item_F_crispr_11node.json"
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)

    print("\n" + "=" * 70)
    for condition in ["std", "br"]:
        top1 = [r["per_k"][1]["observed"] for r in results[condition]]
        top3 = [r["per_k"][3]["observed"] for r in results[condition]]
        sp = [r["mean_spearman"] for r in results[condition]]
        print(f"{condition:4s}  Spearman={np.mean(sp):.4f}+/-{np.std(sp):.4f}  "
              f"Top1={np.mean(top1):.3f}+/-{np.std(top1):.3f} (chance={1/11:.3f})  "
              f"Top3={np.mean(top3):.3f}+/-{np.std(top3):.3f} (chance={3/11:.3f})")
    print(f"\nSaved to {out_path}")


if __name__ == "__main__":
    main()
