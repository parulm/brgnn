"""
Alternative CRISPR attribution 2: per-drug scoring (SI8).

Hypothesis: summing |delta| across all 30 drugs before ranking (as in item_BCFK
and item_F2) could wash out a
real, drug-specific signal -- a node might matter enormously for the one
drug that mechanistically targets it, and be irrelevant for the other 29,
and summing first would dilute that down to noise.

Design: uses the same forward passes (each perturbation
produces a full 30-drug delta vector; we just stop collapsing it to
a scalar early). For each drug independently: normalize that drug's delta
for each node against the node's own cohort mean/std (as in item_F2,
applied per-drug instead of on the summed signal), rank the 10 anchors by
that drug's normalized delta, and score Top-K overlap against the same
(drug-independent) true CRISPR essentiality ranking. Each cell line's final
score is the average of its 30 per-drug hit indicators, so the unit of
analysis stays at n=107 cell lines (not n=107*30), averaging over drugs
within a cell line first.

Also reports the un-normalized per-drug version, to separate the effect of
"per-drug scoring" from "per-node normalization".
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from item_BCFK_scaleup_full import train_one  # noqa: E402
from common_scaleup import (  # noqa: E402
    load_leakage_safe_graph, load_drug_pivot, build_pyg_dataset,
    load_crispr, RESULTS_DIR,
)

TOPK_LIST = [1, 3, 5]
N_PERM = 2000
SEEDS = [0, 1, 2]
CONDITIONS = ["std", "br", "shuffled_rule", "random_anchor"]


def collect_perdrug_deltas(model, regressor_idx, data_list, gene_names, anchor_indices, crispr_df):
    """Returns (model_ids, delta_tensor [n_cells, n_drugs, n_anchors], true_matrix [n_cells, n_anchors])."""
    anchor_gene_names = [gene_names[i] for i in anchor_indices]
    model_ids = [d.model_id for d in data_list if d.model_id in crispr_df.index]
    data_by_id = {d.model_id: d for d in data_list}

    delta_tensor, true_rows = [], []
    for mid in model_ids:
        d = data_by_id[mid]
        x_orig = d.x
        with torch.no_grad():
            h_orig = model.node_activation(model.conv2(F.relu(model.conv1(x_orig, d.edge_index)), d.edge_index)).view(-1, model.num_nodes)
            y_orig = model.regressor(h_orig[:, regressor_idx]) if regressor_idx is not None else model.regressor(h_orig)

        per_node_drug = []  # [n_anchors, n_drugs]
        for idx in anchor_indices:
            x_p = x_orig.clone()
            x_p[idx, :] = 0
            with torch.no_grad():
                h_p = model.node_activation(model.conv2(F.relu(model.conv1(x_p, d.edge_index)), d.edge_index)).view(-1, model.num_nodes)
                y_p = model.regressor(h_p[:, regressor_idx]) if regressor_idx is not None else model.regressor(h_p)
            per_node_drug.append(torch.abs(y_orig - y_p).squeeze(0).numpy())
        per_node_drug = np.array(per_node_drug)  # [n_anchors, n_drugs]
        delta_tensor.append(per_node_drug.T)  # [n_drugs, n_anchors]
        true_rows.append(crispr_df.loc[mid, anchor_gene_names].values.astype(float))

    return model_ids, np.array(delta_tensor), np.array(true_rows)


def hit_rates_perdrug(tensor, true_matrix, topk_list, normalize):
    """tensor: [n_cells, n_drugs, n_anchors]."""
    n_cells, n_drugs, n_anchors = tensor.shape
    if normalize:
        col_mean = tensor.mean(axis=0, keepdims=True)
        col_std = tensor.std(axis=0, keepdims=True) + 1e-8
        tensor = (tensor - col_mean) / col_std

    out = {}
    for k in topk_list:
        per_cell_hits = []
        for i in range(n_cells):
            top_true = set(np.argsort(true_matrix[i])[:k])
            drug_hits = [
                len(top_true & set(np.argsort(tensor[i, dgi, :])[-k:])) / k
                for dgi in range(n_drugs)
            ]
            per_cell_hits.append(float(np.mean(drug_hits)))
        out[k] = float(np.mean(per_cell_hits))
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
    print(f"CRISPR overlap: {len(crispr_df)} cell lines. Anchors: {anchor_gene_names}. Drugs: {num_drugs}")

    results = {c: {"perdrug_raw": {k: [] for k in TOPK_LIST}, "perdrug_norm": {k: [] for k in TOPK_LIST}} for c in CONDITIONS}
    null_ref = None

    for seed in SEEDS:
        for condition in CONDITIONS:
            model, regressor_idx = train_one(condition, seed, train_data, gene_names, anchor_indices, num_drugs)
            model_ids, delta_tensor, true_matrix = collect_perdrug_deltas(
                model, regressor_idx, test_data, gene_names, anchor_indices, crispr_df
            )

            raw_hits = hit_rates_perdrug(delta_tensor, true_matrix, TOPK_LIST, normalize=False)
            norm_hits = hit_rates_perdrug(delta_tensor, true_matrix, TOPK_LIST, normalize=True)

            for k in TOPK_LIST:
                results[condition]["perdrug_raw"][k].append(raw_hits[k])
                results[condition]["perdrug_norm"][k].append(norm_hits[k])

            if null_ref is None:
                null_ref = permutation_null(true_matrix, TOPK_LIST, N_PERM)

            print(f"[{time.time()-t0:5.0f}s] seed={seed} {condition:15s} n={len(model_ids)}  "
                  f"Top1 raw={raw_hits[1]:.3f} norm={norm_hits[1]:.3f} (null={null_ref[1]['mean']:.3f})  "
                  f"Top3 raw={raw_hits[3]:.3f} norm={norm_hits[3]:.3f} (null={null_ref[3]['mean']:.3f})")

    summary = {"config": {"seeds": SEEDS, "conditions": CONDITIONS, "n_perm": N_PERM, "n_drugs": num_drugs}, "null": null_ref, "conditions": {}}
    for c in CONDITIONS:
        summary["conditions"][c] = {
            "perdrug_raw": {k: {"mean": float(np.mean(v)), "std": float(np.std(v))} for k, v in results[c]["perdrug_raw"].items()},
            "perdrug_norm": {k: {"mean": float(np.mean(v)), "std": float(np.std(v))} for k, v in results[c]["perdrug_norm"].items()},
        }

    out_path = RESULTS_DIR / "item_F3_crispr_perdrug.json"
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2)

    print("\n" + "=" * 100)
    print(f"{'Condition':16s} {'Top-1 raw':>10s} {'Top-1 norm':>11s} {'null':>6s} | "
          f"{'Top-3 raw':>10s} {'Top-3 norm':>11s} {'null':>6s} | "
          f"{'Top-5 raw':>10s} {'Top-5 norm':>11s} {'null':>6s}")
    for c in CONDITIONS:
        r, n = summary["conditions"][c]["perdrug_raw"], summary["conditions"][c]["perdrug_norm"]
        print(f"{c:16s} {r[1]['mean']:>10.3f} {n[1]['mean']:>11.3f} {null_ref[1]['mean']:>6.3f} | "
              f"{r[3]['mean']:>10.3f} {n[3]['mean']:>11.3f} {null_ref[3]['mean']:>6.3f} | "
              f"{r[5]['mean']:>10.3f} {n[5]['mean']:>11.3f} {null_ref[5]['mean']:>6.3f}")

    print("\nApprox z-scores (perdrug_norm vs null):")
    for c in CONDITIONS:
        for k in TOPK_LIST:
            obs = summary["conditions"][c]["perdrug_norm"][k]["mean"]
            z = (obs - null_ref[k]["mean"]) / null_ref[k]["std"]
            print(f"  {c:15s} Top-{k}: obs={obs:.3f}  null={null_ref[k]['mean']:.3f}  z={z:+.2f}")

    print(f"\nWall time: {time.time()-t0:.0f}s. Saved to {out_path}")


if __name__ == "__main__":
    main()
