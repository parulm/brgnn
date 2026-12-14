"""Logic-state variance and saturation (SI10; Discussion).

Trains one model per condition (Standard GCN, BR-GNN, shuffled-rule control;
seed 0, as in item_A) at the lambda given on the command line (run_final.sh runs
the selected value and 5.0) and reports, on the held-out test set overall and per
major tissue, the mean, SD and fraction of activations within 0.05 of 0 or 1
("saturated") for each of the 11 nodes.
"""
import json
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.model_selection import train_test_split
from torch_geometric.loader import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import BooleanGNN, calculate_logic_loss, load_data_fixed, REPO_ROOT  # noqa: E402

OUT_DIR = Path(__file__).resolve().parent / "results"
OUT_DIR.mkdir(exist_ok=True)

EPOCHS = 50
LAMBDA = float(sys.argv[1]) if len(sys.argv) > 1 else 5.0
HIDDEN = 64
SEED = 0


def set_all_seeds(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def train_one(condition, train_data, node_names, num_drugs, device):
    set_all_seeds(SEED)
    train_loader = DataLoader(train_data, batch_size=32, shuffle=True)
    model = BooleanGNN(in_channels=2, hidden_channels=HIDDEN, out_channels=num_drugs).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=0.001)

    if condition == "std":
        lambd, logic_node_names = 0.0, node_names
    elif condition == "br":
        lambd, logic_node_names = LAMBDA, node_names
    elif condition == "shuffled_rule":
        lambd = LAMBDA
        rng = random.Random(12345)
        logic_node_names = node_names[:]
        rng.shuffle(logic_node_names)
    else:
        raise ValueError(condition)

    for epoch in range(EPOCHS):
        model.train()
        for batch in train_loader:
            batch = batch.to(device)
            batch_y = batch.y.view(-1, num_drugs)
            opt.zero_grad()
            y_pred, h_nodes = model(batch.x, batch.edge_index, batch.batch)
            mse_loss = F.mse_loss(y_pred, batch_y)
            logic_loss = calculate_logic_loss(h_nodes, logic_node_names, None)
            (mse_loss + lambd * logic_loss).backward()
            opt.step()
    model.eval()
    return model


def activation_stats(model, data_list, node_names, device, tissue_map=None):
    loader = DataLoader(data_list, batch_size=len(data_list))
    batch = next(iter(loader)).to(device)
    with torch.no_grad():
        _, h = model(batch.x, batch.edge_index, batch.batch)
        h = h.view(len(data_list), -1).cpu().numpy()

    out = {"overall": {}}
    for j, name in enumerate(node_names):
        vals = h[:, j]
        sat = np.mean((vals < 0.05) | (vals > 0.95))
        out["overall"][name] = {"mean": float(vals.mean()), "std": float(vals.std()), "frac_saturated": float(sat)}

    if tissue_map is not None:
        model_ids = [d.model_id for d in data_list]
        tissues = [tissue_map.get(mid, "Unknown") for mid in model_ids]
        for t in sorted(set(tissues)):
            idx = [i for i, tt in enumerate(tissues) if tt == t]
            if len(idx) < 5:
                continue
            out[t] = {}
            for j, name in enumerate(node_names):
                vals = h[idx, j]
                sat = np.mean((vals < 0.05) | (vals > 0.95))
                out[t][name] = {"n": len(idx), "mean": float(vals.mean()), "std": float(vals.std()), "frac_saturated": float(sat)}
    return out


def main():
    device = torch.device("cpu")
    pyg_data_list, node_names, num_drugs, common_models = load_data_fixed()
    train_data, test_data = train_test_split(pyg_data_list, test_size=0.2, random_state=42)

    meta = pd.read_csv(REPO_ROOT / "data" / "Model.csv")
    tissue_map = dict(zip(meta["ModelID"], meta["OncotreeLineage"]))

    results = {}
    for condition in ["std", "br", "shuffled_rule"]:
        print(f"Training {condition}...")
        model = train_one(condition, train_data, node_names, num_drugs, device)
        results[condition] = activation_stats(model, test_data, node_names, device, tissue_map)

    out_path = OUT_DIR / f"item_D_activation_variance_lambda{LAMBDA}.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)

    print("\n" + "=" * 70)
    print("OVERALL (test set) — mean / std / frac_saturated per node")
    for condition in results:
        print(f"\n-- {condition} --")
        for name, s in results[condition]["overall"].items():
            print(f"  {name:6s} mean={s['mean']:.4f}  std={s['std']:.4f}  frac_saturated={s['frac_saturated']:.3f}")

    print("\n" + "=" * 70)
    print("Zero/near-zero-variance nodes per condition (std < 0.01):")
    for condition in results:
        collapsed = [n for n, s in results[condition]["overall"].items() if s["std"] < 0.01]
        print(f"  {condition:14s}: {collapsed if collapsed else 'none'}")

    print(f"\nSaved to {out_path}")


if __name__ == "__main__":
    main()
