"""Builds the 2,000-node co-expression graph from training cell lines only.

The outer 80/20 cell-line split (random_state=42, as in the 11-node experiments)
is fixed first. Gene selection (the 11 anchor nodes plus the 1,989
highest-variance genes) and the gene-gene Pearson correlations used for the
directed 5-nearest-neighbour graph are computed on the training cell lines only,
and the 17 rule edges are then added. The gene list and edges are reused
unchanged for every cell line, so no test-set expression value contributes to the
graph.

The graph and per-cell-line tensors are cached to results/leakage_safe_graph.pkl
for the downstream 2,000-node scripts.
"""
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from mutation_features import load_mutation_matrix  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common_scaleup import add_ras_node  # noqa: E402
OUT_DIR = Path(__file__).resolve().parent / "results"
OUT_DIR.mkdir(exist_ok=True)

NUM_GENES = 2000
K_NEIGHBORS = 5
SPLIT_SEED = 42  # matches the main 11-node comparison's split seed


def build_leakage_safe_graph():
    t0 = time.time()
    with open(REPO_ROOT / "data" / "aligned_data.pkl", "rb") as f:
        anchor_data = pickle.load(f)
    anchor_nodes = anchor_data["node_names"]
    anchor_adj = anchor_data["A"]
    common_models = anchor_data["metadata"]
    print(f"{len(common_models)} cell lines from aligned_data.pkl")

    # --- Outer split FIRST, before anything data-dependent is computed ---
    train_models, test_models = train_test_split(common_models, test_size=0.2, random_state=SPLIT_SEED)
    train_models_set = set(train_models)
    print(f"Outer split: {len(train_models)} train / {len(test_models)} test (cell-line-disjoint)")

    print("Loading expression (full matrix, all cell lines -- values only, no stats yet)...")
    expr_df = pd.read_csv(REPO_ROOT / "data" / "OmicsExpressionProteinCodingGenesTPMLogp1.csv", index_col=0)
    expr_df.columns = [c.split(" ")[0] for c in expr_df.columns]
    expr_df = expr_df.loc[common_models]
    print(f"  loaded in {time.time()-t0:.1f}s, shape={expr_df.shape}")

    print("Loading mutations...")
    mut_all = load_mutation_matrix().loc[common_models]
    expr_df, mut_all = add_ras_node(expr_df, mut_all)  # RAS is an anchor but not a gene column

    # --- HVG selection: TRAIN CELL LINES ONLY ---
    expr_train_only = expr_df.loc[train_models]
    variances = expr_train_only.var().sort_values(ascending=False)
    present_anchors = [g for g in anchor_nodes if g in expr_df.columns]
    # Keep descending-variance order (Index.difference would sort alphabetically).
    other_genes = [g for g in variances.index if g not in set(present_anchors)]
    selected_genes = present_anchors + list(other_genes[: NUM_GENES - len(present_anchors)])
    print(f"Selected {len(selected_genes)} genes ({len(present_anchors)} anchors + "
          f"{len(selected_genes)-len(present_anchors)} by train-only variance)")

    expr_subset = expr_df[selected_genes]  # values for ALL cell lines, but gene LIST chosen from train only
    scaler = StandardScaler().fit(expr_subset.loc[train_models])  # fit scaler on train only too
    expr_scaled = scaler.transform(expr_subset)
    expr_subset_scaled = pd.DataFrame(expr_scaled, index=expr_subset.index, columns=selected_genes)

    # --- Correlation matrix / k-NN graph: TRAIN CELL LINES ONLY ---
    print(f"Building k-NN graph (k={K_NEIGHBORS}) from TRAIN-ONLY correlations...")
    corr_matrix = expr_subset_scaled.loc[train_models].corr().fillna(0).values
    dist_matrix = np.clip(1 - corr_matrix, 0, 2)

    knn = NearestNeighbors(n_neighbors=K_NEIGHBORS + 1, metric="precomputed")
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
    n_edges = edge_index.shape[1]
    print(f"  graph built: {n_edges} directed edges (train-only topology, reused for all cell lines)")

    missing_anchors = [g for g in anchor_nodes if g not in present_anchors]
    if missing_anchors:
        raise ValueError(f"Anchor nodes missing from the expression data: {missing_anchors}")
    mut_df = mut_all.reindex(columns=selected_genes, fill_value=0)

    graph_data = {
        "expr": expr_subset_scaled,  # scaler fit on train only, applied to all
        "mut": mut_df,
        "edge_index": edge_index,
        "gene_names": selected_genes,
        "anchor_nodes": present_anchors,
        "anchor_indices": [selected_genes.index(g) for g in present_anchors],
        "train_models": train_models,
        "test_models": test_models,
        "common_models": common_models,
        "leakage_safe": True,
        "build_time_sec": time.time() - t0,
    }
    return graph_data


def main():
    graph_data = build_leakage_safe_graph()
    out_path = OUT_DIR / "leakage_safe_graph.pkl"
    with open(out_path, "wb") as f:
        pickle.dump(graph_data, f)
    print(f"\nSaved leakage-safe graph to {out_path} ({graph_data['build_time_sec']:.1f}s total)")
    print(f"anchor_indices: {graph_data['anchor_indices']}")
    print(f"anchor_nodes:   {graph_data['anchor_nodes']}")


if __name__ == "__main__":
    main()
