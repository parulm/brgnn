"""Perturbation propagation in the 11-node model (SI8).

Tests whether a change in an upstream state propagates to downstream states in
the direction the rules predict. For held-out test cell lines that are RAS
wild-type (RAS_mut == 0), RAS_mut is set to 1 and the forward pass is re-run. The
rules BRAF = RAS & !MAPK1 and RAF1 = RAS & !MAPK1 predict that h_BRAF and h_RAF1
increase. Nodes further downstream are not tested: because of the MAPK1 -| BRAF /
RAF1 negative feedback, the expected sign is not unique beyond one step.

BR-GNN at the selected lambda, 5 seeds. Reports (1) the change in h_RAS, as a
sanity check, and (2) the change in h_BRAF and h_RAF1. Unit of replication: the
per-seed mean change across perturbed test cell lines; one-sided one-sample
t-test that the mean change is > 0. The Standard GCN comparison is in item_K2.
"""
import json
import random
import sys
import time
from copy import deepcopy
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
LAMBDA_BR = selected_lambda("11node")
HIDDEN = 64


def set_all_seeds(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def train_br(seed, train_data, node_names, num_drugs):
    set_all_seeds(seed)
    train_loader = DataLoader(train_data, batch_size=32, shuffle=True)
    model = BooleanGNN(in_channels=2, hidden_channels=HIDDEN, out_channels=num_drugs)
    opt = torch.optim.Adam(model.parameters(), lr=0.001)
    for _ in range(EPOCHS):
        model.train()
        for batch in train_loader:
            batch_y = batch.y.view(-1, num_drugs)
            opt.zero_grad()
            y_pred, h_nodes = model(batch.x, batch.edge_index, batch.batch)
            mse_loss = F.mse_loss(y_pred, batch_y)
            logic_loss = calculate_logic_loss(h_nodes, node_names, None)
            (mse_loss + LAMBDA_BR * logic_loss).backward()
            opt.step()
    model.eval()
    return model


def perturb_and_measure(model, test_data, ras_idx, braf_idx, raf1_idx):
    """For each RAS-wild-type test cell line, force RAS_mut=1 and measure
    the change in h_RAS, h_BRAF, h_RAF1. Single-graph forward passes
    (batch size 1) so edge_index indexing stays simple."""
    deltas = {"RAS": [], "BRAF": [], "RAF1": []}
    n_wildtype = 0
    for d in test_data:
        if d.x[ras_idx, 0].item() != 0:
            continue  # already RAS-mutant at baseline -- skip, no perturbation to apply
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

    per_seed_means = {"RAS": [], "BRAF": [], "RAF1": []}
    n_wildtype_per_seed = []
    for seed in SEEDS:
        model = train_br(seed, train_data, node_names, num_drugs)
        deltas, n_wt = perturb_and_measure(model, test_data, ras_idx, braf_idx, raf1_idx)
        n_wildtype_per_seed.append(n_wt)
        for node in ["RAS", "BRAF", "RAF1"]:
            m = float(np.mean(deltas[node]))
            per_seed_means[node].append(m)
        print(f"seed={seed} n_wildtype={n_wt}  mean_delta: RAS={per_seed_means['RAS'][-1]:+.4f} "
              f"BRAF={per_seed_means['BRAF'][-1]:+.4f} RAF1={per_seed_means['RAF1'][-1]:+.4f}")

    results = {"config": {"seeds": SEEDS, "epochs": EPOCHS, "lambda_br": LAMBDA_BR,
                            "n_wildtype_per_seed": n_wildtype_per_seed},
               "per_seed_mean_delta": per_seed_means, "tests": {}}

    for node in ["RAS", "BRAF", "RAF1"]:
        vals = np.array(per_seed_means[node])
        t_res = stats.ttest_1samp(vals, popmean=0.0)
        p_one_sided = t_res.pvalue / 2 if t_res.statistic > 0 else 1 - t_res.pvalue / 2
        results["tests"][node] = {
            "mean": float(vals.mean()), "sd": float(vals.std(ddof=1)),
            "t": float(t_res.statistic), "p_two_sided": float(t_res.pvalue),
            "p_one_sided_positive": float(p_one_sided),
        }

    results["config"]["wall_time_sec"] = time.time() - t0
    out_path = OUT_DIR / "item_K_perturbation_propagation.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)

    print("\n" + "=" * 70)
    print("Forcing RAS_mut: 0 -> 1 on RAS-wild-type test cell lines, n=5 seeds:")
    for node in ["RAS", "BRAF", "RAF1"]:
        r = results["tests"][node]
        print(f"  h_{node:5s} mean_delta={r['mean']:+.4f} +/- {r['sd']:.4f}  "
              f"t={r['t']:+.3f}  one-sided p(delta>0)={r['p_one_sided_positive']:.4f}")
    print(f"\nWall time: {results['config']['wall_time_sec']:.1f}s. Saved to {out_path}")


if __name__ == "__main__":
    main()
