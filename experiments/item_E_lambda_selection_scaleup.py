"""Validation-only selection of lambda for the 2,000-node model (SI9).

Same protocol as item_E_lambda_selection_11node.py (accuracy margin 0.05 MSE;
no-collapse floor applied to the 11 anchor nodes), on the graph from
item_B_leakage_safe_graph.py. Only a validation split of the training partition
is used: no CRISPR data and no test cell lines. The selected lambda is written to
results/ and read by the downstream 2,000-node scripts.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.model_selection import train_test_split
from torch_geometric.loader import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common_scaleup import (  # noqa: E402
    ScaledBooleanGNN, masked_logic_loss, load_leakage_safe_graph,
    load_drug_pivot, build_pyg_dataset, set_all_seeds, RESULTS_DIR,
)

EPOCHS = 50
HIDDEN = 64
LAMBDA_GRID = [0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 2.0, 5.0]  # 11-node grid, extended upward
RELAXED_RELATIVE_MARGIN = 0.15  # used only if no lambda>0 meets the strict margin; reported if used
MIN_STD_FLOOR = 0.02
ACCURACY_MARGIN = 0.05
SELECTION_SEED = 123


def train_and_eval(lambd, train_subset, eval_subset, gene_names, anchor_indices, num_drugs, seed):
    set_all_seeds(seed)
    train_loader = DataLoader(train_subset, batch_size=32, shuffle=True)
    eval_loader = DataLoader(eval_subset, batch_size=len(eval_subset))

    model = ScaledBooleanGNN(in_channels=2, hidden_channels=HIDDEN, out_channels=num_drugs, num_nodes=len(gene_names))
    opt = torch.optim.Adam(model.parameters(), lr=0.001)
    for _ in range(EPOCHS):
        model.train()
        for batch in train_loader:
            opt.zero_grad()
            y_p, h = model(batch.x, batch.edge_index, batch.batch)
            mse = F.mse_loss(y_p, batch.y)
            logic = masked_logic_loss(h, gene_names, anchor_indices)
            (mse + lambd * logic).backward()
            opt.step()

    model.eval()
    batch = next(iter(eval_loader))
    with torch.no_grad():
        y_p, h = model(batch.x, batch.edge_index, batch.batch)
        mse = F.mse_loss(y_p, batch.y).item()
        logic = masked_logic_loss(h, gene_names, anchor_indices).item()
        h_anchor = h[:, anchor_indices].numpy()
    min_std = float(h_anchor.std(axis=0).min())
    return mse, logic, min_std


def main():
    t0 = time.time()
    graph_data = load_leakage_safe_graph()
    pivot = load_drug_pivot()
    num_drugs = pivot.shape[1]
    gene_names = graph_data["gene_names"]
    anchor_indices = graph_data["anchor_indices"]

    train_inner_ids, val_inner_ids = train_test_split(graph_data["train_models"], test_size=0.2, random_state=7)
    train_inner = build_pyg_dataset(graph_data, train_inner_ids, num_drugs, pivot)
    val_inner = build_pyg_dataset(graph_data, val_inner_ids, num_drugs, pivot)
    print(f"train_inner={len(train_inner)}  val_inner={len(val_inner)}  "
          f"(outer test={len(graph_data['test_models'])}, untouched; no CRISPR data used)")

    sweep = []
    for lambd in LAMBDA_GRID:
        mse, logic, min_std = train_and_eval(lambd, train_inner, val_inner, gene_names, anchor_indices, num_drugs, SELECTION_SEED)
        sweep.append({"lambda": lambd, "val_mse": mse, "val_logic": logic, "val_min_anchor_std": min_std})
        print(f"lambda={lambd:6.1f}  val_MSE={mse:.4f}  val_LogicViol={logic:.4e}  val_min_anchor_std={min_std:.4f}  "
              f"[{time.time()-t0:.0f}s elapsed]")

    lambda0_mse = next(s["val_mse"] for s in sweep if s["lambda"] == 0.0)
    threshold = lambda0_mse + ACCURACY_MARGIN
    margin_used = "strict_absolute"
    feasible = [s for s in sweep if s["val_min_anchor_std"] >= MIN_STD_FLOOR and s["val_mse"] <= threshold]
    if not any(s["lambda"] > 0 for s in feasible):
        margin_used = "relaxed_relative"
        threshold = lambda0_mse * (1 + RELAXED_RELATIVE_MARGIN)
        print(f"No lambda>0 meets the strict margin; using the relaxed {RELAXED_RELATIVE_MARGIN:.0%} relative margin.")
        feasible = [s for s in sweep if s["val_min_anchor_std"] >= MIN_STD_FLOOR and s["val_mse"] <= threshold]
    selected = min(feasible, key=lambda s: s["val_logic"])

    print("\n" + "=" * 70)
    print(f"lambda=0 val MSE = {lambda0_mse:.4f} -> accuracy threshold = {threshold:.4f}")
    print(f"Feasible lambdas: {[s['lambda'] for s in feasible]}")
    print(f"SELECTED lambda = {selected['lambda']}")

    out = {
        "protocol": {
            "min_std_floor": MIN_STD_FLOOR, "accuracy_margin": ACCURACY_MARGIN,
            "lambda_grid": LAMBDA_GRID, "selection_seed": SELECTION_SEED, "epochs": EPOCHS,
            "train_inner_n": len(train_inner), "val_inner_n": len(val_inner),
            "outer_test_n": len(graph_data["test_models"]),
            "note": "No CRISPR data used in this selection.",
        },
        "sweep": sweep, "lambda0_val_mse": lambda0_mse, "accuracy_threshold": threshold,
        "margin_used": margin_used, "relaxed_relative_margin": RELAXED_RELATIVE_MARGIN,
        "feasible_lambdas": [s["lambda"] for s in feasible], "selected_lambda": selected["lambda"],
        "selected_lambda_val_stats": selected, "wall_time_sec": time.time() - t0,
    }
    with open(RESULTS_DIR / "item_E_lambda_selection_scaleup.json", "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved. Wall time: {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
