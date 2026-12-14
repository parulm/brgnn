"""Main 2,000-node experiments (Table 4; Figure 3C; CRISPR rows of SI8).

At the selected lambda (item_E_lambda_selection_scaleup.py), with 3 training
seeds per condition, trains and evaluates on the graph from
item_B_leakage_safe_graph.py:
  - Standard GCN (lambda = 0) and BR-GNN;
  - controls: shuffled-rule, and random-anchor (the rules imposed on randomly
    chosen non-anchor genes);
  - regressor-input ablations: anchor states only (11) or background states only
    (1,989), compared with all 2,000;
  - CRISPR Top-K agreement for every condition, with an empirical permutation
    null, evaluated once per condition and never used for model or lambda
    selection.
The topology-only control is in item_C2_topology_only_scaleup.py.
"""
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.loader import DataLoader

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common_scaleup import (  # noqa: E402
    ScaledBooleanGNN, masked_logic_loss, load_leakage_safe_graph,
    load_drug_pivot, build_pyg_dataset, load_crispr, set_all_seeds, RESULTS_DIR,
    selected_lambda_scaleup,
)

SEEDS = [0, 1, 2]
EPOCHS = 50
HIDDEN = 64
LAMBDA_BR = selected_lambda_scaleup()
N_PERMUTATIONS = 2000
TOPK_LIST = [1, 3, 5]


def make_model(gene_names, anchor_indices, num_drugs, node_scope="all"):
    """node_scope in {'all','constrained_only','unconstrained_only'} — controls what
    the regressor sees, holding the GCN/bottleneck architecture identical."""
    model = ScaledBooleanGNN(in_channels=2, hidden_channels=HIDDEN, out_channels=num_drugs, num_nodes=len(gene_names))
    if node_scope == "all":
        return model, None
    unconstrained_indices = [i for i in range(len(gene_names)) if i not in anchor_indices]
    if node_scope == "constrained_only":
        in_dim = len(anchor_indices)
        idx = anchor_indices
    elif node_scope == "unconstrained_only":
        in_dim = len(unconstrained_indices)
        idx = unconstrained_indices
    else:
        raise ValueError(node_scope)
    model.regressor = nn.Sequential(nn.Linear(in_dim, 128), nn.ReLU(), nn.Linear(128, num_drugs))
    return model, idx


def train_one(condition, seed, train_data, gene_names, anchor_indices, num_drugs):
    set_all_seeds(seed)
    train_loader = DataLoader(train_data, batch_size=32, shuffle=True)

    logic_gene_names = gene_names
    logic_anchor_indices = anchor_indices
    node_scope = "all"
    lambd = LAMBDA_BR

    if condition == "std":
        lambd = 0.0
    elif condition == "br":
        pass
    elif condition == "shuffled_rule":
        rng = random.Random(12345)
        # Permute WHICH of the anchor slots plays which logical role, by
        # shuffling the anchor gene-name list used for the rule lookup
        # (keeps the same anchor nodes, wrong biological wiring).
        logic_gene_names = gene_names[:]
        anchor_names = [gene_names[i] for i in anchor_indices]
        shuffled_anchor_names = anchor_names[:]
        rng.shuffle(shuffled_anchor_names)
        for i, orig_idx in enumerate(anchor_indices):
            logic_gene_names[orig_idx] = shuffled_anchor_names[i]
    elif condition == "random_anchor":
        # Replace the true anchors with the same number of randomly chosen non-anchor
        # genes from the 2000-gene pool; the logic loss enforces the TRUE
        # rule structure, just wired to the wrong (random) physical nodes.
        # masked_logic_loss looks nodes up by literal gene-name string, so
        # we must relabel a COPY of gene_names at the random positions to
        # the true anchor role names -- otherwise the name lookups all
        # fail and the loss is zero. The underlying expression/mutation DATA at those random
        # positions is untouched; only the logic loss's name resolution
        # is redirected there.
        rng = random.Random(54321)
        non_anchor = [i for i in range(len(gene_names)) if i not in anchor_indices]
        random_idx = rng.sample(non_anchor, len(anchor_indices))
        true_anchor_names = [gene_names[i] for i in anchor_indices]
        logic_gene_names = gene_names[:]
        for i, pos in enumerate(random_idx):
            logic_gene_names[pos] = true_anchor_names[i]
        logic_anchor_indices = random_idx
    elif condition in ("constrained_only", "unconstrained_only"):
        pass
    else:
        raise ValueError(condition)

    model, regressor_idx = make_model(
        gene_names, anchor_indices, num_drugs,
        node_scope=condition if condition in ("constrained_only", "unconstrained_only") else "all",
    )
    opt = torch.optim.Adam(model.parameters(), lr=0.001)

    for _ in range(EPOCHS):
        model.train()
        for batch in train_loader:
            opt.zero_grad()
            x, edge_index = batch.x, batch.edge_index
            h = model.conv2(F.relu(model.conv1(x, edge_index)), edge_index)
            h = model.node_activation(h).view(-1, model.num_nodes)
            if regressor_idx is not None:
                y_p = model.regressor(h[:, regressor_idx])
            else:
                y_p = model.regressor(h)
            mse = F.mse_loss(y_p, batch.y)
            logic = masked_logic_loss(h, logic_gene_names, logic_anchor_indices)
            (mse + lambd * logic).backward()
            opt.step()
    model.eval()
    return model, regressor_idx


def eval_model(model, regressor_idx, data_list, gene_names, anchor_indices, num_drugs):
    loader = DataLoader(data_list, batch_size=len(data_list))
    batch = next(iter(loader))
    with torch.no_grad():
        h = model.conv2(F.relu(model.conv1(batch.x, batch.edge_index)), batch.edge_index)
        h = model.node_activation(h).view(-1, model.num_nodes)
        y_p = model.regressor(h[:, regressor_idx]) if regressor_idx is not None else model.regressor(h)
        mse = F.mse_loss(y_p, batch.y).item()
        logic = masked_logic_loss(h, gene_names, anchor_indices).item()
    return mse, logic


def crispr_topk(model, regressor_idx, data_list, gene_names, anchor_indices, crispr_df, topk_list, n_perm):
    anchor_gene_names = [gene_names[i] for i in anchor_indices]
    model_ids = [d.model_id for d in data_list if d.model_id in crispr_df.index]
    data_by_id = {d.model_id: d for d in data_list}

    per_k_hits = {k: [] for k in topk_list}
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

        true_scores = crispr_df.loc[mid, anchor_gene_names].values
        for k in topk_list:
            top_true = set(np.argsort(true_scores)[:k])
            top_pred = set(np.argsort(deltas)[-k:])
            per_k_hits[k].append(len(top_true & top_pred) / k)

    observed = {k: float(np.mean(v)) for k, v in per_k_hits.items()}

    # Empirical permutation null: shuffle the PREDICTED ranking randomly (independent
    # of ground truth) n_perm times per cell line, using the SAME per-cell-line true
    # top-k sets already computed above.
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
        # one-sided empirical p-value: fraction of null draws >= observed
        p_val = float(np.mean(arr >= observed[k]))
        null_summary[k] = {
            "null_mean": float(arr.mean()), "null_std": float(arr.std()),
            "null_ci95": [float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5))],
            "observed": observed[k], "empirical_p_ge_observed": p_val,
        }
    return {"n_cell_lines": len(model_ids), "per_k": null_summary}


def main():
    t0 = time.time()
    graph_data = load_leakage_safe_graph()
    pivot = load_drug_pivot()
    num_drugs = pivot.shape[1]
    gene_names = graph_data["gene_names"]
    anchor_indices = graph_data["anchor_indices"]

    train_data = build_pyg_dataset(graph_data, graph_data["train_models"], num_drugs, pivot)
    test_data = build_pyg_dataset(graph_data, graph_data["test_models"], num_drugs, pivot)
    print(f"train={len(train_data)} test={len(test_data)} genes={len(gene_names)} anchors={len(anchor_indices)}")

    anchor_gene_names = [gene_names[i] for i in anchor_indices]
    crispr_df = load_crispr(graph_data["test_models"] + graph_data["train_models"], anchor_gene_names)
    print(f"CRISPR overlap: {len(crispr_df)} cell lines total")

    conditions = ["std", "br", "shuffled_rule", "random_anchor", "constrained_only", "unconstrained_only"]
    results = {c: {"mse": [], "logic": [], "crispr": []} for c in conditions}

    for seed in SEEDS:
        for condition in conditions:
            model, regressor_idx = train_one(condition, seed, train_data, gene_names, anchor_indices, num_drugs)
            mse, logic = eval_model(model, regressor_idx, test_data, gene_names, anchor_indices, num_drugs)
            crispr_res = crispr_topk(model, regressor_idx, test_data, gene_names, anchor_indices, crispr_df, TOPK_LIST, N_PERMUTATIONS if seed == SEEDS[0] else 200)
            results[condition]["mse"].append(mse)
            results[condition]["logic"].append(logic)
            results[condition]["crispr"].append(crispr_res)
            print(f"[{time.time()-t0:5.0f}s] seed={seed} {condition:20s} MSE={mse:.4f} Logic={logic:.4e} "
                  f"Top3={crispr_res['per_k'][3]['observed']:.3f} (null={crispr_res['per_k'][3]['null_mean']:.3f})")

    summary = {"config": {"seeds": SEEDS, "epochs": EPOCHS, "lambda_br": LAMBDA_BR, "n_permutations": N_PERMUTATIONS}, "conditions": {}}
    for c in conditions:
        mse_arr = np.array(results[c]["mse"])
        logic_arr = np.array(results[c]["logic"])
        summary["conditions"][c] = {
            "mse_mean": float(mse_arr.mean()), "mse_std": float(mse_arr.std(ddof=1)) if len(mse_arr) > 1 else 0.0,
            "logic_mean": float(logic_arr.mean()), "logic_std": float(logic_arr.std(ddof=1)) if len(logic_arr) > 1 else 0.0,
            "mse_values": mse_arr.tolist(), "logic_values": logic_arr.tolist(),
            "crispr_by_seed": results[c]["crispr"],
        }

    out_path = RESULTS_DIR / "item_BCFK_scaleup_full.json"
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2)

    print("\n" + "=" * 80)
    for c in conditions:
        s = summary["conditions"][c]
        top3_vals = [cr["per_k"][3]["observed"] for cr in s["crispr_by_seed"]]
        print(f"{c:20s} MSE={s['mse_mean']:.4f}+/-{s['mse_std']:.4f}  Logic={s['logic_mean']:.4e}  "
              f"Top3={np.mean(top3_vals):.3f}+/-{np.std(top3_vals):.3f}")
    print(f"\nWall time: {time.time()-t0:.0f}s. Saved to {out_path}")


if __name__ == "__main__":
    main()
