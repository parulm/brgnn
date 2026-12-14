"""
Alternative CRISPR attribution 1: per-node normalization (SI8).

The raw
perturbation delta for node i is dominated by a node-specific "fixed effect"
(how far that node's typical activation sits from 0, and how strongly it
feeds the regressor) that barely varies across cell lines -- so whichever
node has the largest fixed effect (e.g., BCL2) wins the ranking almost every
time, regardless of the cell line's actual biology.

Here, for each node, z-score its raw delta against that node's
OWN mean/std across the full cohort, before ranking within a cell line. This
cancels the node-specific fixed effect and should expose whatever
cell-line-specific signal exists underneath, if any.

The permutation null does not depend on the predicted ranking at all (only
on the true CRISPR top-K sets), so it is identical whether we rank by raw
or normalized deltas -- computed once and reused for both comparisons.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from item_BCFK_scaleup_full import train_one, SEEDS as _  # noqa: E402
from common_scaleup import (  # noqa: E402
    load_leakage_safe_graph, load_drug_pivot, build_pyg_dataset,
    load_crispr, RESULTS_DIR,
)

TOPK_LIST = [1, 3, 5]
N_PERM = 2000
SEEDS = [0, 1, 2]
CONDITIONS = ["std", "br", "shuffled_rule", "random_anchor"]


def collect_raw_deltas(model, regressor_idx, data_list, gene_names, anchor_indices, crispr_df):
    """Returns (model_ids, delta_matrix [n_cells x n_anchors], true_score_matrix [n_cells x n_anchors])."""
    anchor_gene_names = [gene_names[i] for i in anchor_indices]
    model_ids = [d.model_id for d in data_list if d.model_id in crispr_df.index]
    data_by_id = {d.model_id: d for d in data_list}

    delta_rows, true_rows = [], []
    for mid in model_ids:
        d = data_by_id[mid]
        x_orig = d.x
        with torch.no_grad():
            h_orig = model.node_activation(model.conv2(F.relu(model.conv1(x_orig, d.edge_index)), d.edge_index)).view(-1, model.num_nodes)
            y_orig = model.regressor(h_orig[:, regressor_idx]) if regressor_idx is not None else model.regressor(h_orig)

        deltas = []
        for idx in anchor_indices:
            x_p = x_orig.clone()
            x_p[idx, :] = 0
            with torch.no_grad():
                h_p = model.node_activation(model.conv2(F.relu(model.conv1(x_p, d.edge_index)), d.edge_index)).view(-1, model.num_nodes)
                y_p = model.regressor(h_p[:, regressor_idx]) if regressor_idx is not None else model.regressor(h_p)
            deltas.append(torch.abs(y_orig - y_p).sum().item())
        delta_rows.append(deltas)
        true_rows.append(crispr_df.loc[mid, anchor_gene_names].values.astype(float))

    return model_ids, np.array(delta_rows), np.array(true_rows)


def hit_rates_from_matrix(pred_matrix, true_matrix, topk_list):
    """pred_matrix, true_matrix: [n_cells x n_anchors]. Higher pred = more important;
    lower true = more essential (DepMap convention)."""
    n = pred_matrix.shape[0]
    out = {}
    for k in topk_list:
        hits = []
        for i in range(n):
            top_true = set(np.argsort(true_matrix[i])[:k])
            top_pred = set(np.argsort(pred_matrix[i])[-k:])
            hits.append(len(top_true & top_pred) / k)
        out[k] = float(np.mean(hits))
    return out


def permutation_null(true_matrix, topk_list, n_perm, seed=0):
    n, n_anchors = true_matrix.shape
    rng = np.random.default_rng(seed)
    true_topk_sets = {k: [set(np.argsort(true_matrix[i])[:k]) for i in range(n)] for k in topk_list}
    null_means = {k: [] for k in topk_list}
    for _ in range(n_perm):
        for k in topk_list:
            hits = [len(ts & set(rng.permutation(n_anchors)[:k])) / k for ts in true_topk_sets[k]]
            null_means[k].append(float(np.mean(hits)))
    return {k: {"mean": float(np.mean(v)), "std": float(np.std(v))} for k, v in null_means.items()}


def main():
    t0 = time.time()
    graph_data = load_leakage_safe_graph()
    pivot = load_drug_pivot()
    num_drugs = pivot.shape[1]
    gene_names = graph_data["gene_names"]
    anchor_indices = graph_data["anchor_indices"]
    anchor_gene_names = [gene_names[i] for i in anchor_indices]

    train_data = build_pyg_dataset(graph_data, graph_data["train_models"], num_drugs, pivot)
    test_data = build_pyg_dataset(graph_data, graph_data["test_models"], num_drugs, pivot)
    crispr_df = load_crispr(graph_data["test_models"] + graph_data["train_models"], anchor_gene_names)
    print(f"CRISPR overlap: {len(crispr_df)} cell lines. Anchors: {anchor_gene_names}")

    results = {c: {"raw": {k: [] for k in TOPK_LIST}, "normalized": {k: [] for k in TOPK_LIST}} for c in CONDITIONS}
    null_ref = None

    for seed in SEEDS:
        for condition in CONDITIONS:
            model, regressor_idx = train_one(condition, seed, train_data, gene_names, anchor_indices, num_drugs)
            model_ids, delta_matrix, true_matrix = collect_raw_deltas(
                model, regressor_idx, test_data, gene_names, anchor_indices, crispr_df
            )

            # RAW ranking (unnormalized deltas)
            raw_hits = hit_rates_from_matrix(delta_matrix, true_matrix, TOPK_LIST)

            # NORMALIZED ranking (per-node z-score across the cohort, then rank within cell line)
            col_mean = delta_matrix.mean(axis=0, keepdims=True)
            col_std = delta_matrix.std(axis=0, keepdims=True) + 1e-8
            norm_matrix = (delta_matrix - col_mean) / col_std
            norm_hits = hit_rates_from_matrix(norm_matrix, true_matrix, TOPK_LIST)

            for k in TOPK_LIST:
                results[condition]["raw"][k].append(raw_hits[k])
                results[condition]["normalized"][k].append(norm_hits[k])

            if null_ref is None:
                null_ref = permutation_null(true_matrix, TOPK_LIST, N_PERM)

            print(f"[{time.time()-t0:5.0f}s] seed={seed} {condition:15s} "
                  f"n={len(model_ids)}  "
                  f"Top1 raw={raw_hits[1]:.3f} norm={norm_hits[1]:.3f} (null={null_ref[1]['mean']:.3f})  "
                  f"Top3 raw={raw_hits[3]:.3f} norm={norm_hits[3]:.3f} (null={null_ref[3]['mean']:.3f})")

    summary = {"config": {"seeds": SEEDS, "conditions": CONDITIONS, "n_perm": N_PERM}, "null": null_ref, "conditions": {}}
    for c in CONDITIONS:
        summary["conditions"][c] = {
            "raw": {k: {"mean": float(np.mean(v)), "std": float(np.std(v))} for k, v in results[c]["raw"].items()},
            "normalized": {k: {"mean": float(np.mean(v)), "std": float(np.std(v))} for k, v in results[c]["normalized"].items()},
        }

    out_path = RESULTS_DIR / "item_F2_crispr_normalized.json"
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2)

    print("\n" + "=" * 90)
    print(f"{'Condition':16s} {'Top-1 raw':>10s} {'Top-1 norm':>11s} {'null':>6s} | "
          f"{'Top-3 raw':>10s} {'Top-3 norm':>11s} {'null':>6s} | "
          f"{'Top-5 raw':>10s} {'Top-5 norm':>11s} {'null':>6s}")
    for c in CONDITIONS:
        r, n = summary["conditions"][c]["raw"], summary["conditions"][c]["normalized"]
        print(f"{c:16s} {r[1]['mean']:>10.3f} {n[1]['mean']:>11.3f} {null_ref[1]['mean']:>6.3f} | "
              f"{r[3]['mean']:>10.3f} {n[3]['mean']:>11.3f} {null_ref[3]['mean']:>6.3f} | "
              f"{r[5]['mean']:>10.3f} {n[5]['mean']:>11.3f} {null_ref[5]['mean']:>6.3f}")
    print(f"\nWall time: {time.time()-t0:.0f}s. Saved to {out_path}")


if __name__ == "__main__":
    main()
