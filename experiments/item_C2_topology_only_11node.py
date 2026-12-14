"""Topology-only control at the 11-node scale (Table 2).

Replaces the 17 rule edges with a random directed graph of the same size (17
edges among the same 11 nodes, no self-loops or duplicate edges) and trains with
lambda = 0, since the rules have no meaning on a random graph. Logic Violation
is still scored against the true rules, as for every other condition. The
shuffled-rule control (item_A) keeps the true edges and permutes the rules; this
control changes the edges instead.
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
LAMBDA_BR_FOR_COMPARISON = selected_lambda("11node")  # the item_A file we compare against
HIDDEN = 64
RANDOM_TOPOLOGY_SEED = 99999


def set_all_seeds(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def build_random_edge_index(num_nodes, num_edges, seed):
    """Random directed graph, same node/edge count as the true 11-node
    adjacency, no self-loops, no duplicate edges."""
    rng = random.Random(seed)
    all_possible = [(i, j) for i in range(num_nodes) for j in range(num_nodes) if i != j]
    chosen = rng.sample(all_possible, num_edges)
    src = [e[0] for e in chosen]
    dst = [e[1] for e in chosen]
    return torch.tensor([src, dst], dtype=torch.long)


def make_random_topology_dataset(pyg_data_list, random_edge_index):
    out = []
    for d in pyg_data_list:
        d2 = deepcopy(d)
        d2.edge_index = random_edge_index
        out.append(d2)
    return out


def train_and_eval(seed, train_data, test_data, node_names, num_drugs, device):
    set_all_seeds(seed)
    train_loader = DataLoader(train_data, batch_size=32, shuffle=True)
    test_loader = DataLoader(test_data, batch_size=32)

    model = BooleanGNN(in_channels=2, hidden_channels=HIDDEN, out_channels=num_drugs).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=0.001)

    for _ in range(EPOCHS):
        model.train()
        for batch in train_loader:
            batch = batch.to(device)
            batch_y = batch.y.view(-1, num_drugs)
            opt.zero_grad()
            y_pred, h_nodes = model(batch.x, batch.edge_index, batch.batch)
            mse_loss = F.mse_loss(y_pred, batch_y)
            loss = mse_loss  # lambda=0: no logic loss, no valid rule structure over a random graph
            loss.backward()
            opt.step()

    model.eval()
    test_mse, test_logic_true_rule, n_batches = 0.0, 0.0, 0
    with torch.no_grad():
        for batch in test_loader:
            batch = batch.to(device)
            batch_y = batch.y.view(-1, num_drugs)
            y_pred, h_nodes = model(batch.x, batch.edge_index, batch.batch)
            test_mse += F.mse_loss(y_pred, batch_y).item()
            test_logic_true_rule += calculate_logic_loss(h_nodes, node_names, None).item()
            n_batches += 1
    return test_mse / n_batches, test_logic_true_rule / n_batches


def main():
    t0 = time.time()
    device = torch.device("cpu")
    pyg_data_list, node_names, num_drugs, common_models = load_data_fixed()
    print(f"Loaded {len(pyg_data_list)} cell lines, {num_drugs} drugs, nodes={node_names}")

    train_data, test_data = train_test_split(pyg_data_list, test_size=0.2, random_state=42)

    true_edge_index = pyg_data_list[0].edge_index
    num_edges = true_edge_index.shape[1]
    print(f"True 11-node graph has {num_edges} directed edges; building a random graph with the same count.")

    random_edge_index = build_random_edge_index(len(node_names), num_edges, RANDOM_TOPOLOGY_SEED)
    train_data_rt = make_random_topology_dataset(train_data, random_edge_index)
    test_data_rt = make_random_topology_dataset(test_data, random_edge_index)

    mses, logics = [], []
    for seed in SEEDS:
        mse, logic = train_and_eval(seed, train_data_rt, test_data_rt, node_names, num_drugs, device)
        mses.append(mse)
        logics.append(logic)
        print(f"seed={seed} random_topology MSE={mse:.4f} LogicViol(true-rule)={logic:.4e}")

    mse_arr, logic_arr = np.array(mses), np.array(logics)

    existing_path = OUT_DIR / f"item_A_main_multiseed_lambda{LAMBDA_BR_FOR_COMPARISON}.json"
    existing = json.load(open(existing_path)) if existing_path.exists() else None

    summary = {
        "condition": "random_topology",
        "mse_mean": float(mse_arr.mean()), "mse_std": float(mse_arr.std(ddof=1)),
        "mse_values": mse_arr.tolist(),
        "logic_mean": float(logic_arr.mean()), "logic_std": float(logic_arr.std(ddof=1)),
        "logic_values": logic_arr.tolist(),
        "config": {
            "seeds": SEEDS, "epochs": EPOCHS, "lambda": 0.0, "hidden": HIDDEN,
            "n_train": len(train_data), "n_test": len(test_data),
            "true_edge_count": num_edges, "random_topology_seed": RANDOM_TOPOLOGY_SEED,
        },
    }

    if existing:
        t_mse = stats.ttest_rel(existing["br"]["mse_values"], mses)
        t_logic = stats.ttest_rel(existing["br"]["logic_values"], logics)
        t_mse_vs_std = stats.ttest_rel(existing["std"]["mse_values"], mses)
        summary["tests_vs_br"] = {
            "mse": {"t": float(t_mse.statistic), "p": float(t_mse.pvalue)},
            "logic": {"t": float(t_logic.statistic), "p": float(t_logic.pvalue)},
        }
        summary["tests_vs_std"] = {
            "mse": {"t": float(t_mse_vs_std.statistic), "p": float(t_mse_vs_std.pvalue)},
        }

    summary["config"]["wall_time_sec"] = time.time() - t0
    out_path = OUT_DIR / "item_C2_topology_only_11node.json"
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2)

    print("\n" + "=" * 60)
    print(f"random_topology  MSE={summary['mse_mean']:.4f}+/-{summary['mse_std']:.4f}  "
          f"LogicViol(true-rule)={summary['logic_mean']:.4e}+/-{summary['logic_std']:.4e}")
    if existing:
        print("Paired t-tests vs BR-GNN (true topology):")
        for k, v in summary["tests_vs_br"].items():
            print(f"  {k}: t={v['t']:.3f}, p={v['p']:.4f}")
        print("Paired t-test vs Standard GCN (true topology, lambda=0):")
        print(f"  mse: t={summary['tests_vs_std']['mse']['t']:.3f}, p={summary['tests_vs_std']['mse']['p']:.4f}")
    print(f"\nWall time: {summary['config']['wall_time_sec']:.1f}s")
    print(f"Saved to {out_path}")


if __name__ == "__main__":
    main()
