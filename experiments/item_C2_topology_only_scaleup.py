"""Topology-only control at the 2,000-node scale (Table 4).

Replaces the co-expression graph's edges with a random directed graph with the
same number of edges among the same 2,000 genes (no self-loops or duplicate
edges) and trains with lambda = 0. Logic Violation is scored against the true
anchor rules, as for every other condition. CRISPR agreement is not computed for
this control.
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
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common_scaleup import (  # noqa: E402
    ScaledBooleanGNN, masked_logic_loss, load_leakage_safe_graph,
    load_drug_pivot, set_all_seeds, RESULTS_DIR,
)

SEEDS = [0, 1, 2]
EPOCHS = 50
HIDDEN = 64
RANDOM_TOPOLOGY_SEED = 99999


def build_random_edge_index(num_nodes, num_edges, seed):
    """Random directed graph, same node/edge count as the leakage-safe
    2,000-node graph, no self-loops. Duplicates are astronomically
    unlikely at this density (10,015 of ~4M possible directed pairs) but
    we dedupe defensively anyway."""
    rng = np.random.default_rng(seed)
    edges = set()
    while len(edges) < num_edges:
        batch = rng.integers(0, num_nodes, size=(num_edges - len(edges), 2))
        for i, j in batch:
            if i != j:
                edges.add((int(i), int(j)))
    edges = list(edges)[:num_edges]
    src = [e[0] for e in edges]
    dst = [e[1] for e in edges]
    return torch.tensor([src, dst], dtype=torch.long)


def build_pyg_dataset_with_edges(graph_data, model_ids, num_drugs, pivot, edge_index):
    expr_df = graph_data["expr"]
    mut_df = graph_data["mut"]
    pyg_data = []
    for mid in model_ids:
        x_feat = np.stack([expr_df.loc[mid].values, mut_df.loc[mid].values], axis=1)
        x_feat = torch.tensor(x_feat, dtype=torch.float)
        y_target = torch.tensor(pivot.loc[mid].values, dtype=torch.float).unsqueeze(0)
        d = Data(x=x_feat, edge_index=edge_index, y=y_target)
        d.model_id = mid
        pyg_data.append(d)
    return pyg_data


def train_and_eval(seed, train_data, test_data, gene_names, anchor_indices, num_drugs):
    set_all_seeds(seed)
    train_loader = DataLoader(train_data, batch_size=32, shuffle=True)

    model = ScaledBooleanGNN(in_channels=2, hidden_channels=HIDDEN, out_channels=num_drugs, num_nodes=len(gene_names))
    opt = torch.optim.Adam(model.parameters(), lr=0.001)

    for _ in range(EPOCHS):
        model.train()
        for batch in train_loader:
            opt.zero_grad()
            x, edge_index = batch.x, batch.edge_index
            h = model.conv2(F.relu(model.conv1(x, edge_index)), edge_index)
            h = model.node_activation(h).view(-1, model.num_nodes)
            y_p = model.regressor(h)
            mse = F.mse_loss(y_p, batch.y)
            loss = mse  # lambda=0: no logic loss, no valid rule structure over a random graph
            loss.backward()
            opt.step()

    model.eval()
    loader = DataLoader(test_data, batch_size=len(test_data))
    batch = next(iter(loader))
    with torch.no_grad():
        h = model.conv2(F.relu(model.conv1(batch.x, batch.edge_index)), batch.edge_index)
        h = model.node_activation(h).view(-1, model.num_nodes)
        y_p = model.regressor(h)
        mse = F.mse_loss(y_p, batch.y).item()
        logic = masked_logic_loss(h, gene_names, anchor_indices).item()
    return mse, logic


def main():
    t0 = time.time()
    graph_data = load_leakage_safe_graph()
    pivot = load_drug_pivot()
    num_drugs = pivot.shape[1]
    gene_names = graph_data["gene_names"]
    anchor_indices = graph_data["anchor_indices"]

    true_edge_index = graph_data["edge_index"]
    num_edges = true_edge_index.shape[1]
    print(f"True 2,000-node graph has {num_edges} directed edges; building a random graph with the same count.")

    random_edge_index = build_random_edge_index(len(gene_names), num_edges, RANDOM_TOPOLOGY_SEED)

    train_data = build_pyg_dataset_with_edges(graph_data, graph_data["train_models"], num_drugs, pivot, random_edge_index)
    test_data = build_pyg_dataset_with_edges(graph_data, graph_data["test_models"], num_drugs, pivot, random_edge_index)
    print(f"train={len(train_data)} test={len(test_data)} genes={len(gene_names)} anchors={len(anchor_indices)}")

    mses, logics = [], []
    for seed in SEEDS:
        mse, logic = train_and_eval(seed, train_data, test_data, gene_names, anchor_indices, num_drugs)
        mses.append(mse)
        logics.append(logic)
        print(f"[{time.time()-t0:5.0f}s] seed={seed} random_topology MSE={mse:.4f} Logic={logic:.4e}")

    mse_arr, logic_arr = np.array(mses), np.array(logics)

    existing_path = RESULTS_DIR / "item_BCFK_scaleup_full.json"
    existing = json.load(open(existing_path)) if existing_path.exists() else None

    summary = {
        "condition": "random_topology",
        "mse_mean": float(mse_arr.mean()), "mse_std": float(mse_arr.std(ddof=1)) if len(mse_arr) > 1 else 0.0,
        "mse_values": mse_arr.tolist(),
        "logic_mean": float(logic_arr.mean()), "logic_std": float(logic_arr.std(ddof=1)) if len(logic_arr) > 1 else 0.0,
        "logic_values": logic_arr.tolist(),
        "config": {
            "seeds": SEEDS, "epochs": EPOCHS, "lambda": 0.0, "hidden": HIDDEN,
            "true_edge_count": num_edges, "random_topology_seed": RANDOM_TOPOLOGY_SEED,
        },
    }

    if existing:
        br_mse = existing["conditions"]["br"]["mse_values"]
        br_logic = existing["conditions"]["br"]["logic_values"]
        std_mse = existing["conditions"]["std"]["mse_values"]
        t_mse = stats.ttest_rel(br_mse, mses)
        t_logic = stats.ttest_rel(br_logic, logics)
        t_mse_vs_std = stats.ttest_rel(std_mse, mses)
        summary["tests_vs_br"] = {
            "mse": {"t": float(t_mse.statistic), "p": float(t_mse.pvalue)},
            "logic": {"t": float(t_logic.statistic), "p": float(t_logic.pvalue)},
        }
        summary["tests_vs_std"] = {
            "mse": {"t": float(t_mse_vs_std.statistic), "p": float(t_mse_vs_std.pvalue)},
        }

    summary["config"]["wall_time_sec"] = time.time() - t0
    out_path = RESULTS_DIR / "item_C2_topology_only_scaleup.json"
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2)

    print("\n" + "=" * 70)
    print(f"random_topology  MSE={summary['mse_mean']:.4f}+/-{summary['mse_std']:.4f}  "
          f"Logic={summary['logic_mean']:.4e}+/-{summary['logic_std']:.4e}")
    if existing:
        print("Paired t-tests vs BR-GNN (true topology, lambda=1.0):")
        for k, v in summary["tests_vs_br"].items():
            print(f"  {k}: t={v['t']:.3f}, p={v['p']:.4f}")
        print("Paired t-test vs Standard GCN (true topology, lambda=0):")
        print(f"  mse: t={summary['tests_vs_std']['mse']['t']:.3f}, p={summary['tests_vs_std']['mse']['p']:.4f}")
    print(f"\nWall time: {time.time()-t0:.0f}s. Saved to {out_path}")


if __name__ == "__main__":
    main()
