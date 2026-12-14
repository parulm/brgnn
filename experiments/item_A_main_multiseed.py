"""Main 11-node comparison (Table 2; Figure 3A-B).

Trains Standard GCN (lambda = 0), BR-GNN (lambda given on the command line;
run_final.sh runs the selected value and 5.0) and a shuffled-rule control on one
fixed 80/20 cell-line split (random_state=42), with 5 training seeds per
condition (model initialization, optimizer and DataLoader shuffling), and reports
mean +/- SD test MSE and Logic Violation with paired t-tests across seeds.

Shuffled-rule control: same architecture and lambda, but the logic loss is
applied to a permuted node ordering, so the same rule terms are enforced on the
wrong nodes. It tests whether any self-consistent constraint helps, or
specifically the correct one.

A single split is used because the 11-node graph is the fixed rule graph, not
estimated from data; repetition is over training randomness.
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
from sklearn.model_selection import train_test_split
from torch_geometric.loader import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import BooleanGNN, calculate_logic_loss, load_data_fixed  # noqa: E402

OUT_DIR = Path(__file__).resolve().parent / "results"
OUT_DIR.mkdir(exist_ok=True)

SEEDS = [0, 1, 2, 3, 4]
EPOCHS = 50
LAMBDA = float(sys.argv[1]) if len(sys.argv) > 1 else 5.0
HIDDEN = 64


def set_all_seeds(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def train_one(condition, seed, train_data, test_data, node_names, num_drugs, device):
    """condition in {'std', 'br', 'shuffled_rule'}"""
    set_all_seeds(seed)
    train_loader = DataLoader(train_data, batch_size=32, shuffle=True)
    test_loader = DataLoader(test_data, batch_size=32)

    model = BooleanGNN(in_channels=2, hidden_channels=HIDDEN, out_channels=num_drugs).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=0.001)

    if condition == "std":
        lambd = 0.0
        logic_node_names = node_names
    elif condition == "br":
        lambd = LAMBDA
        logic_node_names = node_names
    elif condition == "shuffled_rule":
        lambd = LAMBDA
        # Fixed permutation (seeded independently of the training seed, so
        # every seed in this condition uses the SAME wrong wiring -- we are
        # testing "a" wrong-but-consistent rule set, not re-randomizing it
        # every run).
        rng = random.Random(12345)
        logic_node_names = node_names[:]
        rng.shuffle(logic_node_names)
    else:
        raise ValueError(condition)

    for epoch in range(EPOCHS):
        model.train()
        for batch in train_loader:
            batch = batch.to(device)
            batch_y = batch.y.view(-1, num_drugs)
            opt.zero_grad()
            y_pred, h_nodes = model(batch.x, batch.edge_index, batch.batch)
            mse_loss = F.mse_loss(y_pred, batch_y)
            logic_loss = calculate_logic_loss(h_nodes, logic_node_names, None)
            loss = mse_loss + lambd * logic_loss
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
            # Always score against the TRUE rule wiring, regardless of what
            # was trained against, so violation scores are comparable across
            # conditions.
            test_logic_true_rule += calculate_logic_loss(h_nodes, node_names, None).item()
            n_batches += 1
    return test_mse / n_batches, test_logic_true_rule / n_batches


def main():
    t0 = time.time()
    device = torch.device("cpu")  # small model/data; CPU is deterministic and plenty fast
    pyg_data_list, node_names, num_drugs, common_models = load_data_fixed()
    print(f"Loaded {len(pyg_data_list)} cell lines, {num_drugs} drugs, nodes={node_names}")

    train_data, test_data = train_test_split(pyg_data_list, test_size=0.2, random_state=42)
    print(f"Split: {len(train_data)} train / {len(test_data)} test")

    results = {c: {"mse": [], "logic": []} for c in ["std", "br", "shuffled_rule"]}

    for seed in SEEDS:
        for condition in ["std", "br", "shuffled_rule"]:
            mse, logic = train_one(condition, seed, train_data, test_data, node_names, num_drugs, device)
            results[condition]["mse"].append(mse)
            results[condition]["logic"].append(logic)
            print(f"seed={seed} condition={condition:14s} MSE={mse:.4f} LogicViol(true-rule)={logic:.4e}")

    summary = {}
    for c in results:
        mse_arr = np.array(results[c]["mse"])
        logic_arr = np.array(results[c]["logic"])
        summary[c] = {
            "mse_mean": float(mse_arr.mean()),
            "mse_std": float(mse_arr.std(ddof=1)),
            "mse_values": mse_arr.tolist(),
            "logic_mean": float(logic_arr.mean()),
            "logic_std": float(logic_arr.std(ddof=1)),
            "logic_values": logic_arr.tolist(),
        }

    # Paired tests (paired by seed)
    t_mse_br_vs_std = stats.ttest_rel(results["br"]["mse"], results["std"]["mse"])
    t_logic_br_vs_std = stats.ttest_rel(results["br"]["logic"], results["std"]["logic"])
    t_logic_br_vs_shuffled = stats.ttest_rel(results["br"]["logic"], results["shuffled_rule"]["logic"])
    t_mse_br_vs_shuffled = stats.ttest_rel(results["br"]["mse"], results["shuffled_rule"]["mse"])

    summary["tests"] = {
        "mse_br_vs_std": {"t": float(t_mse_br_vs_std.statistic), "p": float(t_mse_br_vs_std.pvalue)},
        "logic_br_vs_std": {"t": float(t_logic_br_vs_std.statistic), "p": float(t_logic_br_vs_std.pvalue)},
        "logic_br_vs_shuffled_rule": {
            "t": float(t_logic_br_vs_shuffled.statistic), "p": float(t_logic_br_vs_shuffled.pvalue)
        },
        "mse_br_vs_shuffled_rule": {
            "t": float(t_mse_br_vs_shuffled.statistic), "p": float(t_mse_br_vs_shuffled.pvalue)
        },
    }
    summary["config"] = {
        "seeds": SEEDS, "epochs": EPOCHS, "lambda_br": LAMBDA, "hidden": HIDDEN,
        "n_train": len(train_data), "n_test": len(test_data), "n_drugs": num_drugs,
        "node_names": node_names,
        "wall_time_sec": time.time() - t0,
    }

    out_path = OUT_DIR / f"item_A_main_multiseed_lambda{LAMBDA}.json"
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2)

    print("\n" + "=" * 60)
    print(f"LAMBDA = {LAMBDA}")
    for c in ["std", "br", "shuffled_rule"]:
        s = summary[c]
        print(f"{c:14s} MSE = {s['mse_mean']:.4f} +/- {s['mse_std']:.4f}   "
              f"LogicViol(true-rule) = {s['logic_mean']:.4e} +/- {s['logic_std']:.4e}")
    print("\nPaired t-tests (n=5 seeds):")
    for k, v in summary["tests"].items():
        print(f"  {k}: t={v['t']:.3f}, p={v['p']:.4f}")
    print(f"\nWall time: {summary['config']['wall_time_sec']:.1f}s")
    print(f"Saved to {out_path}")


if __name__ == "__main__":
    main()
