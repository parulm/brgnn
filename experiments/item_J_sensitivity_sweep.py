"""Sensitivity of the 2,000-node results to graph construction (SI12).

One-at-a-time variation around the reported graph (N = 2,000 genes, k = 5
neighbours; its results come from item_BCFK_scaleup_full.json): N in {1000, 3000}
with k = 5, and k in {3, 10} with N = 2,000. At each configuration, Standard GCN
(lambda = 0) and BR-GNN (selected lambda, not re-selected per graph) are trained
with 3 seeds, and CRISPR Top-K agreement is computed with an empirical
permutation null.

Each graph is built exactly as in item_B_leakage_safe_graph.py (outer split
first; gene selection, correlation and k-NN on training cell lines only),
parameterized over N and k. The source expression and mutation files are loaded
once and reused across configurations.
"""
import json
import pickle
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy import stats
from sklearn.model_selection import train_test_split
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common_scaleup import ScaledBooleanGNN, add_ras_node, selected_lambda_scaleup, masked_logic_loss, load_drug_pivot, load_crispr, set_all_seeds  # noqa: E402
from mutation_features import load_mutation_matrix  # noqa: E402  (repo root is on sys.path via common_scaleup)

REPO_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = Path(__file__).resolve().parent / "results"
RESULTS_DIR.mkdir(exist_ok=True)

SPLIT_SEED = 42
SEEDS = [0, 1, 2]
EPOCHS = 50
HIDDEN = 64
LAMBDA_BR = selected_lambda_scaleup()
N_PERMUTATIONS = 2000
TOPK_LIST = [1, 3, 5]

CONFIGS = [
    {"name": "N1000_k5", "num_genes": 1000, "k_neighbors": 5},
    {"name": "N3000_k5", "num_genes": 3000, "k_neighbors": 5},
    {"name": "N2000_k3", "num_genes": 2000, "k_neighbors": 3},
    {"name": "N2000_k10", "num_genes": 2000, "k_neighbors": 10},
]


def load_raw_data():
    with open(REPO_ROOT / "data" / "aligned_data.pkl", "rb") as f:
        anchor_data = pickle.load(f)
    anchor_nodes = anchor_data["node_names"]
    anchor_adj = anchor_data["A"]
    common_models = anchor_data["metadata"]

    train_models, test_models = train_test_split(common_models, test_size=0.2, random_state=SPLIT_SEED)

    print("Loading expression (once, reused across all configurations)...")
    expr_df = pd.read_csv(REPO_ROOT / "data" / "OmicsExpressionProteinCodingGenesTPMLogp1.csv", index_col=0)
    expr_df.columns = [c.split(" ")[0] for c in expr_df.columns]
    expr_df = expr_df.loc[common_models]

    print("Loading mutations (once, reused across all configurations)...")
    mut_df_full = load_mutation_matrix()
    mut_df_full = mut_df_full.loc[common_models]
    expr_df, mut_df_full = add_ras_node(expr_df, mut_df_full)  # RAS is an anchor but not a gene column

    return {
        "anchor_nodes": anchor_nodes, "anchor_adj": anchor_adj,
        "common_models": common_models, "train_models": train_models, "test_models": test_models,
        "expr_df": expr_df, "mut_df_full": mut_df_full,
    }


def build_graph_for_config(raw, num_genes, k_neighbors):
    t0 = time.time()
    anchor_nodes, anchor_adj = raw["anchor_nodes"], raw["anchor_adj"]
    train_models, test_models = raw["train_models"], raw["test_models"]
    expr_df = raw["expr_df"]

    expr_train_only = expr_df.loc[train_models]
    variances = expr_train_only.var().sort_values(ascending=False)
    present_anchors = [g for g in anchor_nodes if g in expr_df.columns]
    if len(present_anchors) != len(anchor_nodes):
        raise ValueError(f"Anchor nodes missing: {sorted(set(anchor_nodes) - set(present_anchors))}")
    # Keep descending-variance order (Index.difference would sort alphabetically).
    other_genes = [g for g in variances.index if g not in set(present_anchors)]
    selected_genes = present_anchors + list(other_genes[: num_genes - len(present_anchors)])

    expr_subset = expr_df[selected_genes]
    scaler = StandardScaler().fit(expr_subset.loc[train_models])
    expr_scaled = scaler.transform(expr_subset)
    expr_subset_scaled = pd.DataFrame(expr_scaled, index=expr_subset.index, columns=selected_genes)

    corr_matrix = expr_subset_scaled.loc[train_models].corr().fillna(0).values
    dist_matrix = np.clip(1 - corr_matrix, 0, 2)
    knn = NearestNeighbors(n_neighbors=k_neighbors + 1, metric="precomputed")
    knn.fit(dist_matrix)
    adj_matrix = knn.kneighbors_graph(dist_matrix, mode="connectivity").toarray()

    anchor_to_idx = {name: i for i, name in enumerate(present_anchors)}
    rows, cols = np.nonzero(anchor_adj)
    for r, c in zip(rows, cols):
        u, v = anchor_nodes[r], anchor_nodes[c]
        if u in anchor_to_idx and v in anchor_to_idx:
            adj_matrix[anchor_to_idx[u], anchor_to_idx[v]] = 1
    np.fill_diagonal(adj_matrix, 0)
    edge_index = torch.tensor(np.array(np.nonzero(adj_matrix)), dtype=torch.long)

    mut_df = raw["mut_df_full"].reindex(columns=selected_genes, fill_value=0)

    graph_data = {
        "expr": expr_subset_scaled, "mut": mut_df, "edge_index": edge_index,
        "gene_names": selected_genes, "anchor_nodes": present_anchors,
        "anchor_indices": [selected_genes.index(g) for g in present_anchors],
        "train_models": train_models, "test_models": test_models,
        "num_genes": num_genes, "k_neighbors": k_neighbors,
        "n_edges": edge_index.shape[1], "build_time_sec": time.time() - t0,
    }
    return graph_data


def build_pyg_dataset(graph_data, model_ids, num_drugs, pivot):
    expr_df, mut_df, edge_index = graph_data["expr"], graph_data["mut"], graph_data["edge_index"]
    pyg_data = []
    for mid in model_ids:
        x_feat = np.stack([expr_df.loc[mid].values, mut_df.loc[mid].values], axis=1)
        x_feat = torch.tensor(x_feat, dtype=torch.float)
        y_target = torch.tensor(pivot.loc[mid].values, dtype=torch.float).unsqueeze(0)
        d = Data(x=x_feat, edge_index=edge_index, y=y_target)
        d.model_id = mid
        pyg_data.append(d)
    return pyg_data


def train_one(condition, seed, train_data, gene_names, anchor_indices, num_drugs):
    set_all_seeds(seed)
    train_loader = DataLoader(train_data, batch_size=32, shuffle=True)
    lambd = 0.0 if condition == "std" else LAMBDA_BR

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
            logic = masked_logic_loss(h, gene_names, anchor_indices)
            (mse + lambd * logic).backward()
            opt.step()
    model.eval()
    return model


def eval_model(model, data_list, gene_names, anchor_indices):
    loader = DataLoader(data_list, batch_size=len(data_list))
    batch = next(iter(loader))
    with torch.no_grad():
        h = model.conv2(F.relu(model.conv1(batch.x, batch.edge_index)), batch.edge_index)
        h = model.node_activation(h).view(-1, model.num_nodes)
        y_p = model.regressor(h)
        mse = F.mse_loss(y_p, batch.y).item()
        logic = masked_logic_loss(h, gene_names, anchor_indices).item()
    return mse, logic


def crispr_topk(model, data_list, gene_names, anchor_indices, crispr_df, topk_list, n_perm):
    anchor_gene_names = [gene_names[i] for i in anchor_indices]
    model_ids = [d.model_id for d in data_list if d.model_id in crispr_df.index]
    data_by_id = {d.model_id: d for d in data_list}

    per_k_hits = {k: [] for k in topk_list}
    for mid in model_ids:
        d = data_by_id[mid]
        x_orig = d.x
        with torch.no_grad():
            h_orig = model.node_activation(model.conv2(F.relu(model.conv1(x_orig, d.edge_index)), d.edge_index)).view(-1, model.num_nodes)
            y_orig = model.regressor(h_orig)
        deltas = []
        for idx in anchor_indices:
            x_p = x_orig.clone()
            x_p[idx, :] = 0
            with torch.no_grad():
                h_p = model.node_activation(model.conv2(F.relu(model.conv1(x_p, d.edge_index)), d.edge_index)).view(-1, model.num_nodes)
                y_p = model.regressor(h_p)
            deltas.append(torch.abs(y_orig - y_p).sum().item())
        true_scores = crispr_df.loc[mid, anchor_gene_names].values
        for k in topk_list:
            top_true = set(np.argsort(true_scores)[:k])
            top_pred = set(np.argsort(deltas)[-k:])
            per_k_hits[k].append(len(top_true & top_pred) / k)

    observed = {k: float(np.mean(v)) for k, v in per_k_hits.items()}

    rng = np.random.default_rng(0)
    n_anchors = len(anchor_indices)
    null_means = {k: [] for k in topk_list}
    true_topk_sets = {k: [] for k in topk_list}
    for mid in model_ids:
        true_scores = crispr_df.loc[mid, anchor_gene_names].values
        for k in topk_list:
            true_topk_sets[k].append(set(np.argsort(true_scores)[:k]))
    for _ in range(n_perm):
        for k in topk_list:
            hits = []
            for true_set in true_topk_sets[k]:
                perm = rng.permutation(n_anchors)
                pred_set = set(perm[:k])
                hits.append(len(true_set & pred_set) / k)
            null_means[k].append(float(np.mean(hits)))

    null_summary = {}
    for k in topk_list:
        arr = np.array(null_means[k])
        p_val = float(np.mean(arr >= observed[k]))
        null_summary[k] = {
            "null_mean": float(arr.mean()), "observed": observed[k], "empirical_p_ge_observed": p_val,
        }
    return {"n_cell_lines": len(model_ids), "per_k": null_summary}


def main():
    t0 = time.time()
    raw = load_raw_data()
    pivot = load_drug_pivot()
    num_drugs = pivot.shape[1]

    all_results = {}
    for cfg in CONFIGS:
        cfg_t0 = time.time()
        print(f"\n{'='*70}\nConfiguration {cfg['name']}: N={cfg['num_genes']}, k={cfg['k_neighbors']}\n{'='*70}")
        graph_data = build_graph_for_config(raw, cfg["num_genes"], cfg["k_neighbors"])
        print(f"  built graph in {graph_data['build_time_sec']:.1f}s: {len(graph_data['gene_names'])} genes, "
              f"{graph_data['n_edges']} edges, {len(graph_data['anchor_indices'])} anchors")

        gene_names, anchor_indices = graph_data["gene_names"], graph_data["anchor_indices"]
        train_data = build_pyg_dataset(graph_data, graph_data["train_models"], num_drugs, pivot)
        test_data = build_pyg_dataset(graph_data, graph_data["test_models"], num_drugs, pivot)

        anchor_gene_names = [gene_names[i] for i in anchor_indices]
        crispr_df = load_crispr(graph_data["test_models"], anchor_gene_names)

        cfg_results = {c: {"mse": [], "logic": [], "crispr": []} for c in ["std", "br"]}
        for seed in SEEDS:
            for condition in ["std", "br"]:
                model = train_one(condition, seed, train_data, gene_names, anchor_indices, num_drugs)
                mse, logic = eval_model(model, test_data, gene_names, anchor_indices)
                crispr_res = crispr_topk(model, test_data, gene_names, anchor_indices, crispr_df, TOPK_LIST,
                                          N_PERMUTATIONS if seed == SEEDS[0] else 200)
                cfg_results[condition]["mse"].append(mse)
                cfg_results[condition]["logic"].append(logic)
                cfg_results[condition]["crispr"].append(crispr_res)
                print(f"  [{time.time()-cfg_t0:5.0f}s] seed={seed} {condition:5s} MSE={mse:.4f} Logic={logic:.4e} "
                      f"Top3={crispr_res['per_k'][3]['observed']:.3f} (null={crispr_res['per_k'][3]['null_mean']:.3f})")

        summary = {"num_genes": cfg["num_genes"], "k_neighbors": cfg["k_neighbors"],
                   "n_edges": graph_data["n_edges"], "build_time_sec": graph_data["build_time_sec"]}
        for c in ["std", "br"]:
            mse_arr = np.array(cfg_results[c]["mse"])
            logic_arr = np.array(cfg_results[c]["logic"])
            summary[c] = {
                "mse_mean": float(mse_arr.mean()), "mse_std": float(mse_arr.std(ddof=1)),
                "mse_values": mse_arr.tolist(),
                "logic_mean": float(logic_arr.mean()), "logic_std": float(logic_arr.std(ddof=1)),
                "logic_values": logic_arr.tolist(),
                "crispr_by_seed": cfg_results[c]["crispr"],
            }
        t_mse = stats.ttest_rel(cfg_results["br"]["mse"], cfg_results["std"]["mse"])
        t_logic = stats.ttest_rel(cfg_results["br"]["logic"], cfg_results["std"]["logic"])
        summary["paired_tests"] = {
            "mse_br_vs_std": {"t": float(t_mse.statistic), "p": float(t_mse.pvalue)},
            "logic_br_vs_std": {"t": float(t_logic.statistic), "p": float(t_logic.pvalue)},
        }
        all_results[cfg["name"]] = summary
        print(f"Configuration {cfg['name']} done in {time.time()-cfg_t0:.0f}s")

    out = {
        "config": {"seeds": SEEDS, "epochs": EPOCHS, "lambda_br": LAMBDA_BR, "n_permutations": N_PERMUTATIONS,
                    "baseline_configuration": "N=2000, k=5 (reported in item_BCFK_scaleup_full.json)"},
        "results": all_results,
        "wall_time_sec": time.time() - t0,
    }
    out_path = RESULTS_DIR / "item_J_sensitivity_sweep.json"
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)

    print("\n" + "=" * 70)
    print("SUMMARY")
    for name, s in all_results.items():
        print(f"{name:12s} N={s['num_genes']:5d} k={s['k_neighbors']:2d} edges={s['n_edges']:6d}  "
              f"Std MSE={s['std']['mse_mean']:.4f}  BR MSE={s['br']['mse_mean']:.4f}  "
              f"BR Logic={s['br']['logic_mean']:.4e}  p(mse)={s['paired_tests']['mse_br_vs_std']['p']:.4f}")
    print(f"\nTotal wall time: {time.time()-t0:.0f}s. Saved to {out_path}")


if __name__ == "__main__":
    main()
