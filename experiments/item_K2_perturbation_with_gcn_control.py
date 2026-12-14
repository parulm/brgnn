"""Perturbation propagation with a Standard GCN control (SI8).

BRAF and RAF1 receive messages from RAS along a graph edge present in both
BR-GNN and Standard GCN, so setting RAS_mut from 0 to 1 could shift
h_BRAF / h_RAF1 through message passing alone. Applying the same perturbation to
Standard GCN separates this architectural effect from the effect of the logic
loss.

Both conditions are trained identically except for lambda (same architecture,
data, split and seeds):
  - BR-GNN: selected lambda, 5 seeds (as in item_K)
  - Standard GCN: lambda = 0, 5 seeds

For each condition, as in item_K: one-sided one-sample t-test that the mean
Delta h_BRAF (and Delta h_RAF1) > 0 across RAS-wild-type test cell lines, with
the per-seed mean change as the unit of replication (n = 5 seeds). Additionally,
a paired t-test (paired by seed) compares BR-GNN's Delta h_BRAF with Standard
GCN's (and the same for RAF1).
"""
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy import stats
from sklearn.model_selection import train_test_split
from torch_geometric.loader import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import selected_lambda, BooleanGNN, calculate_logic_loss, load_data_fixed  # noqa: E402

OUT_DIR = Path(__file__).resolve().parent / "results"
OUT_DIR.mkdir(exist_ok=True)

SEEDS = [0, 1, 2, 3, 4]
EPOCHS = 50
HIDDEN = 64
LAMBDAS = {"br": selected_lambda("11node"), "std": 0.0}


def set_all_seeds(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def train_one(condition, seed, train_data, node_names, num_drugs):
    set_all_seeds(seed)
    train_loader = DataLoader(train_data, batch_size=32, shuffle=True)
    model = BooleanGNN(in_channels=2, hidden_channels=HIDDEN, out_channels=num_drugs)
    opt = torch.optim.Adam(model.parameters(), lr=0.001)
    lam = LAMBDAS[condition]
    for _ in range(EPOCHS):
        model.train()
        for batch in train_loader:
            batch_y = batch.y.view(-1, num_drugs)
            opt.zero_grad()
            y_pred, h_nodes = model(batch.x, batch.edge_index, batch.batch)
            mse_loss = F.mse_loss(y_pred, batch_y)
            logic_loss = calculate_logic_loss(h_nodes, node_names, None)
            (mse_loss + lam * logic_loss).backward()
            opt.step()
    model.eval()
    return model


def perturb_and_measure(model, test_data, ras_idx, braf_idx, raf1_idx):
    deltas = {"RAS": [], "BRAF": [], "RAF1": []}
    n_wildtype = 0
    for d in test_data:
        if d.x[ras_idx, 0].item() != 0:
            continue
        n_wildtype += 1
        with torch.no_grad():
            batch_idx = torch.zeros(d.x.shape[0], dtype=torch.long)
            _, h_orig = model(d.x, d.edge_index, batch_idx)
            x_pert = d.x.clone()
            x_pert[ras_idx, 0] = 1.0
            _, h_pert = model(x_pert, d.edge_index, batch_idx)
        deltas["RAS"].append((h_pert[0, ras_idx] - h_orig[0, ras_idx]).item())
        deltas["BRAF"].append((h_pert[0, braf_idx] - h_orig[0, braf_idx]).item())
        deltas["RAF1"].append((h_pert[0, raf1_idx] - h_orig[0, raf1_idx]).item())
    return deltas, n_wildtype


def main():
    t0 = time.time()
    pyg_data_list, node_names, num_drugs, common_models = load_data_fixed()
    train_data, test_data = train_test_split(pyg_data_list, test_size=0.2, random_state=42)
    print(f"Loaded {len(pyg_data_list)} cell lines ({len(train_data)} train / {len(test_data)} test), nodes={node_names}")

    ras_idx, braf_idx, raf1_idx = node_names.index("RAS"), node_names.index("BRAF"), node_names.index("RAF1")

    per_seed_means = {"br": {"RAS": [], "BRAF": [], "RAF1": []}, "std": {"RAS": [], "BRAF": [], "RAF1": []}}
    n_wildtype_per_seed = {"br": [], "std": []}

    for condition in ["br", "std"]:
        for seed in SEEDS:
            model = train_one(condition, seed, train_data, node_names, num_drugs)
            deltas, n_wt = perturb_and_measure(model, test_data, ras_idx, braf_idx, raf1_idx)
            n_wildtype_per_seed[condition].append(n_wt)
            for node in ["RAS", "BRAF", "RAF1"]:
                m = float(np.mean(deltas[node]))
                per_seed_means[condition][node].append(m)
            print(f"[{condition}] seed={seed} n_wildtype={n_wt}  mean_delta: "
                  f"RAS={per_seed_means[condition]['RAS'][-1]:+.4f} "
                  f"BRAF={per_seed_means[condition]['BRAF'][-1]:+.4f} "
                  f"RAF1={per_seed_means[condition]['RAF1'][-1]:+.4f}")

    results = {
        "config": {"seeds": SEEDS, "epochs": EPOCHS, "lambdas": LAMBDAS,
                   "n_wildtype_per_seed": n_wildtype_per_seed},
        "per_seed_mean_delta": per_seed_means,
        "one_sample_tests": {},
        "paired_br_vs_std": {},
    }

    for condition in ["br", "std"]:
        results["one_sample_tests"][condition] = {}
        for node in ["RAS", "BRAF", "RAF1"]:
            vals = np.array(per_seed_means[condition][node])
            t_res = stats.ttest_1samp(vals, popmean=0.0)
            p_one_sided = t_res.pvalue / 2 if t_res.statistic > 0 else 1 - t_res.pvalue / 2
            results["one_sample_tests"][condition][node] = {
                "mean": float(vals.mean()), "sd": float(vals.std(ddof=1)),
                "t": float(t_res.statistic), "p_two_sided": float(t_res.pvalue),
                "p_one_sided_positive": float(p_one_sided),
            }

    for node in ["RAS", "BRAF", "RAF1"]:
        br_vals = np.array(per_seed_means["br"][node])
        std_vals = np.array(per_seed_means["std"][node])
        t_res = stats.ttest_rel(br_vals, std_vals)
        results["paired_br_vs_std"][node] = {
            "br_mean": float(br_vals.mean()), "std_mean": float(std_vals.mean()),
            "t": float(t_res.statistic), "p_two_sided": float(t_res.pvalue),
        }

    results["config"]["wall_time_sec"] = time.time() - t0
    out_path = OUT_DIR / "item_K2_perturbation_with_gcn_control.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)

    print("\n" + "=" * 70)
    print("Forcing RAS_mut: 0 -> 1 on RAS-wild-type test cell lines, n=5 seeds, both conditions:")
    for condition in ["br", "std"]:
        label = "BR-GNN (lambda=0.1)" if condition == "br" else "Standard GCN (lambda=0.0)"
        print(f"\n{label}:")
        for node in ["RAS", "BRAF", "RAF1"]:
            r = results["one_sample_tests"][condition][node]
            print(f"  h_{node:5s} mean_delta={r['mean']:+.4f} +/- {r['sd']:.4f}  "
                  f"t={r['t']:+.3f}  one-sided p(delta>0)={r['p_one_sided_positive']:.4f}")
    print("\nPaired BR-GNN vs. Standard GCN (by seed):")
    for node in ["RAS", "BRAF", "RAF1"]:
        r = results["paired_br_vs_std"][node]
        print(f"  h_{node:5s} BR-GNN={r['br_mean']:+.4f} vs Std-GCN={r['std_mean']:+.4f}  "
              f"t={r['t']:+.3f}  p={r['p_two_sided']:.4f}")
    print(f"\nWall time: {results['config']['wall_time_sec']:.1f}s. Saved to {out_path}")


if __name__ == "__main__":
    main()
