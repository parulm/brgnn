"""
Alternative CRISPR attribution 4: gradient-based attribution (Input x
Gradient) (SI8), as an alternative to zero-ablation.

Rationale: zero-ablation (item_BCFK and items F2-F4) asks "what happens if this
node's signal is completely destroyed" -- a large, potentially
out-of-distribution intervention whose effect size is dominated by how far
the node's typical activation sits from zero (a fixed, node-level property;
see item_F2's diagnosis). Gradient-based attribution instead asks "how
sensitive is the output to a small change in this node's input, right where
this specific cell line actually sits" -- a local, cell-line-specific
quantity by construction, and far cheaper to compute (one backward pass per
cell line instead of 10 forward passes).

Attribution for node i = | sum_d (x_i,d * dL/dx_i,d) |, the Input x Gradient
score summed over that node's 2 input features (mutation, expression),
where L is the summed prediction across all 30 drugs. As with the other
methods, we report both the raw score and the per-node-normalized version,
since a node with large regressor weight could still show large gradients
everywhere regardless of cell line -- normalization is not expected to be
made unnecessary just by switching attribution methods.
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


def collect_gradient_scores(model, regressor_idx, data_list, gene_names, anchor_indices, crispr_df):
    anchor_gene_names = [gene_names[i] for i in anchor_indices]
    model_ids = [d.model_id for d in data_list if d.model_id in crispr_df.index]
    data_by_id = {d.model_id: d for d in data_list}

    score_rows, true_rows = [], []
    model.eval()
    for mid in model_ids:
        d = data_by_id[mid]
        x = d.x.clone().requires_grad_(True)
        h = model.node_activation(model.conv2(F.relu(model.conv1(x, d.edge_index)), d.edge_index)).view(-1, model.num_nodes)
        y = model.regressor(h[:, regressor_idx]) if regressor_idx is not None else model.regressor(h)
        loss = y.sum()
        model.zero_grad(set_to_none=True)
        if x.grad is not None:
            x.grad.zero_()
        loss.backward()
        grad = x.grad.detach()  # [num_nodes, 2]

        input_x_grad = (x.detach() * grad).sum(dim=1)  # [num_nodes], signed
        scores = [abs(input_x_grad[idx].item()) for idx in anchor_indices]
        score_rows.append(scores)
        true_rows.append(crispr_df.loc[mid, anchor_gene_names].values.astype(float))

    return model_ids, np.array(score_rows), np.array(true_rows)


def hit_rates_from_matrix(pred_matrix, true_matrix, topk_list):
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
            model_ids, score_matrix, true_matrix = collect_gradient_scores(
                model, regressor_idx, test_data, gene_names, anchor_indices, crispr_df
            )

            raw_hits = hit_rates_from_matrix(score_matrix, true_matrix, TOPK_LIST)
            col_mean = score_matrix.mean(axis=0, keepdims=True)
            col_std = score_matrix.std(axis=0, keepdims=True) + 1e-8
            norm_matrix = (score_matrix - col_mean) / col_std
            norm_hits = hit_rates_from_matrix(norm_matrix, true_matrix, TOPK_LIST)

            for k in TOPK_LIST:
                results[condition]["raw"][k].append(raw_hits[k])
                results[condition]["normalized"][k].append(norm_hits[k])

            if null_ref is None:
                null_ref = permutation_null(true_matrix, TOPK_LIST, N_PERM)

            print(f"[{time.time()-t0:5.0f}s] seed={seed} {condition:15s} n={len(model_ids)}  "
                  f"Top1 raw={raw_hits[1]:.3f} norm={norm_hits[1]:.3f} (null={null_ref[1]['mean']:.3f})  "
                  f"Top3 raw={raw_hits[3]:.3f} norm={norm_hits[3]:.3f} (null={null_ref[3]['mean']:.3f})")

    summary = {"config": {"seeds": SEEDS, "conditions": CONDITIONS, "n_perm": N_PERM,
                           "attribution": "Input x Gradient, summed over feature dims, abs value"},
               "null": null_ref, "conditions": {}}
    for c in CONDITIONS:
        summary["conditions"][c] = {
            "raw": {k: {"mean": float(np.mean(v)), "std": float(np.std(v))} for k, v in results[c]["raw"].items()},
            "normalized": {k: {"mean": float(np.mean(v)), "std": float(np.std(v))} for k, v in results[c]["normalized"].items()},
        }

    out_path = RESULTS_DIR / "item_F5_crispr_gradient.json"
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2)

    print("\n" + "=" * 100)
    print(f"{'Condition':16s} {'Top-1 raw':>10s} {'Top-1 norm':>11s} {'null':>6s} | "
          f"{'Top-3 raw':>10s} {'Top-3 norm':>11s} {'null':>6s} | "
          f"{'Top-5 raw':>10s} {'Top-5 norm':>11s} {'null':>6s}")
    for c in CONDITIONS:
        r, n = summary["conditions"][c]["raw"], summary["conditions"][c]["normalized"]
        print(f"{c:16s} {r[1]['mean']:>10.3f} {n[1]['mean']:>11.3f} {null_ref[1]['mean']:>6.3f} | "
              f"{r[3]['mean']:>10.3f} {n[3]['mean']:>11.3f} {null_ref[3]['mean']:>6.3f} | "
              f"{r[5]['mean']:>10.3f} {n[5]['mean']:>11.3f} {null_ref[5]['mean']:>6.3f}")

    print("\nApprox z-scores (normalized vs null):")
    for c in CONDITIONS:
        for k in TOPK_LIST:
            obs = summary["conditions"][c]["normalized"][k]["mean"]
            z = (obs - null_ref[k]["mean"]) / null_ref[k]["std"]
            print(f"  {c:15s} Top-{k}: obs={obs:.3f}  null={null_ref[k]['mean']:.3f}  z={z:+.2f}")

    print(f"\nWall time: {time.time()-t0:.0f}s. Saved to {out_path}")


if __name__ == "__main__":
    main()
