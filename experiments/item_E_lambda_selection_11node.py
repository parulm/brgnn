"""Validation-only selection of lambda for the 11-node model (SI9).

Protocol (no test-set or CRISPR data are used):
  1. Split a validation set off the training partition only
     (train_data -> train_inner / val_inner, random_state=7, distinct from the
     outer test split's seed (42) and from any model-initialization seed).
  2. Grid-search lambda, training on train_inner and evaluating on val_inner.
  3. Selection rule, evaluated on val_inner only:
       - No-collapse constraint: the minimum over the 11 nodes of activation SD
         on val_inner must be >= MIN_STD_FLOOR.
       - Accuracy constraint: validation MSE must not exceed the lambda = 0
         validation MSE by more than ACCURACY_MARGIN (a prespecified
         non-inferiority margin).
       - Among lambdas satisfying both, pick the one with the lowest validation
         Logic Violation.
  4. The selected lambda is written to results/ and read by the downstream
     scripts, which train on the full training set (556 cell lines) and
     evaluate on the outer test set (140 cell lines).
"""
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy import stats
from sklearn.model_selection import train_test_split
from torch_geometric.loader import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import BooleanGNN, calculate_logic_loss, load_data_fixed  # noqa: E402

OUT_DIR = Path(__file__).resolve().parent / "results"
OUT_DIR.mkdir(exist_ok=True)

EPOCHS = 50
HIDDEN = 64
LAMBDA_GRID = [0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5, 2.0]
MIN_STD_FLOOR = 0.02   # prespecified: below this a node is "collapsed" (also used in item_D)
ACCURACY_MARGIN = 0.05  # prespecified: val MSE may not exceed lambda=0 val MSE by more than this
SELECTION_SEED = 123    # single seed for the selection sweep itself (cheap; not the final report)


def set_all_seeds(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def train_and_eval(lambd, train_subset, eval_subset, node_names, num_drugs, seed):
    set_all_seeds(seed)
    train_loader = DataLoader(train_subset, batch_size=32, shuffle=True)
    eval_loader = DataLoader(eval_subset, batch_size=len(eval_subset))

    model = BooleanGNN(in_channels=2, hidden_channels=HIDDEN, out_channels=num_drugs)
    opt = torch.optim.Adam(model.parameters(), lr=0.001)

    for _ in range(EPOCHS):
        model.train()
        for batch in train_loader:
            batch_y = batch.y.view(-1, num_drugs)
            opt.zero_grad()
            y_pred, h_nodes = model(batch.x, batch.edge_index, batch.batch)
            mse_loss = F.mse_loss(y_pred, batch_y)
            logic_loss = calculate_logic_loss(h_nodes, node_names, None)
            (mse_loss + lambd * logic_loss).backward()
            opt.step()

    model.eval()
    batch = next(iter(eval_loader))
    with torch.no_grad():
        y_pred, h_nodes = model(batch.x, batch.edge_index, batch.batch)
        mse = F.mse_loss(y_pred, batch.y.view(-1, num_drugs)).item()
        logic = calculate_logic_loss(h_nodes, node_names, None).item()
        h_np = h_nodes.numpy()
    min_std = float(h_np.std(axis=0).min())
    return mse, logic, min_std


def main():
    pyg_data_list, node_names, num_drugs, common_models = load_data_fixed()
    train_data, test_data = train_test_split(pyg_data_list, test_size=0.2, random_state=42)
    train_inner, val_inner = train_test_split(train_data, test_size=0.2, random_state=7)
    print(f"train_inner={len(train_inner)}  val_inner={len(val_inner)}  (outer test={len(test_data)}, untouched)")

    sweep = []
    for lambd in LAMBDA_GRID:
        mse, logic, min_std = train_and_eval(lambd, train_inner, val_inner, node_names, num_drugs, SELECTION_SEED)
        sweep.append({"lambda": lambd, "val_mse": mse, "val_logic": logic, "val_min_node_std": min_std})
        print(f"lambda={lambd:5.2f}  val_MSE={mse:.4f}  val_LogicViol={logic:.4e}  val_min_node_std={min_std:.4f}")

    lambda0_mse = next(s["val_mse"] for s in sweep if s["lambda"] == 0.0)
    threshold = lambda0_mse + ACCURACY_MARGIN

    feasible = [s for s in sweep if s["val_min_node_std"] >= MIN_STD_FLOOR and s["val_mse"] <= threshold]
    if not feasible:
        raise RuntimeError("No lambda in the grid satisfies both constraints -- widen the grid or relax the margins.")
    selected = min(feasible, key=lambda s: s["val_logic"])

    print("\n" + "=" * 70)
    print(f"lambda=0 val MSE = {lambda0_mse:.4f}  ->  accuracy threshold = {threshold:.4f}")
    print(f"Feasible lambdas (min_node_std>={MIN_STD_FLOOR}, val_MSE<={threshold:.4f}): "
          f"{[s['lambda'] for s in feasible]}")
    print(f"SELECTED lambda = {selected['lambda']}  "
          f"(val_MSE={selected['val_mse']:.4f}, val_LogicViol={selected['val_logic']:.4e}, "
          f"val_min_node_std={selected['val_min_node_std']:.4f})")

    out = {
        "protocol": {
            "min_std_floor": MIN_STD_FLOOR, "accuracy_margin": ACCURACY_MARGIN,
            "lambda_grid": LAMBDA_GRID, "selection_seed": SELECTION_SEED,
            "train_inner_n": len(train_inner), "val_inner_n": len(val_inner), "outer_test_n": len(test_data),
        },
        "sweep": sweep,
        "lambda0_val_mse": lambda0_mse,
        "accuracy_threshold": threshold,
        "feasible_lambdas": [s["lambda"] for s in feasible],
        "selected_lambda": selected["lambda"],
        "selected_lambda_val_stats": selected,
    }
    with open(OUT_DIR / "item_E_lambda_selection_11node.json", "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved to {OUT_DIR / 'item_E_lambda_selection_11node.json'}")


if __name__ == "__main__":
    main()
