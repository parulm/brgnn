"""Rule-by-rule Logic Violation of the Standard GCN (Table 3).

Trains the Standard GCN exactly as item_A does (lambda = 0, same 5 seeds, same
80/20 cell-line split, same order of random-number use), so each seed reproduces
the model behind Table 2's Standard GCN row. Per-rule violations are computed on
the held-out test cell lines and aggregated as in calculate_logic_loss (per-batch
mean squared violation, averaged over test batches), so the 9 per-rule values sum
to the Table 2 total; this identity is checked against item_A's saved per-seed
totals.
"""
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.model_selection import train_test_split
from torch_geometric.loader import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import selected_lambda, BooleanGNN, calculate_logic_loss, load_data_fixed, soft_and, soft_not, soft_or  # noqa: E402

OUT_DIR = Path(__file__).resolve().parent / "results"
OUT_DIR.mkdir(exist_ok=True)

SEEDS = [0, 1, 2, 3, 4]  # identical to item A
EPOCHS = 50
HIDDEN = 64

# The 9 rule terms enforced by calculate_logic_loss, in its order.
# (target, gate label, rule text, expected-state function of node->h lookup)
RULES = [
    ("BRAF", "AND-NOT", r"RAS \land \neg MAPK1", lambda g: soft_and(g("RAS"), soft_not(g("MAPK1")))),
    ("RAF1", "AND-NOT", r"RAS \land \neg MAPK1", lambda g: soft_and(g("RAS"), soft_not(g("MAPK1")))),
    ("MAP2K1", "OR", r"BRAF \lor RAF1", lambda g: soft_or(g("BRAF"), g("RAF1"))),
    ("MAP2K2", "OR", r"BRAF \lor RAF1", lambda g: soft_or(g("BRAF"), g("RAF1"))),
    ("MAPK1", "OR", r"MAP2K1 \lor MAP2K2", lambda g: soft_or(g("MAP2K1"), g("MAP2K2"))),
    ("MAPK3", "OR", r"MAP2K1 \lor MAP2K2", lambda g: soft_or(g("MAP2K1"), g("MAP2K2"))),
    ("BAX", "Identity", r"TP53", lambda g: g("TP53")),
    ("BCL2", "AND-NOT", r"\neg TP53 \land MAPK1", lambda g: soft_and(soft_not(g("TP53")), g("MAPK1"))),
    ("CASP3", "AND-NOT", r"BAX \land \neg BCL2", lambda g: soft_and(g("BAX"), soft_not(g("BCL2")))),
]


def set_all_seeds(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def train_std(seed, train_data, num_drugs):
    """Mirrors item_A_main_multiseed.train_one(condition='std') step for step."""
    set_all_seeds(seed)
    train_loader = DataLoader(train_data, batch_size=32, shuffle=True)
    model = BooleanGNN(in_channels=2, hidden_channels=HIDDEN, out_channels=num_drugs)
    opt = torch.optim.Adam(model.parameters(), lr=0.001)
    for _ in range(EPOCHS):
        model.train()
        for batch in train_loader:
            batch_y = batch.y.view(-1, num_drugs)
            opt.zero_grad()
            y_pred, _ = model(batch.x, batch.edge_index, batch.batch)
            F.mse_loss(y_pred, batch_y).backward()  # lambda = 0
            opt.step()
    model.eval()
    return model


def per_rule_violation(model, test_data, node_names):
    idx = {n: i for i, n in enumerate(node_names)}
    sums = {r[0]: 0.0 for r in RULES}
    total, n_batches = 0.0, 0
    with torch.no_grad():
        for batch in DataLoader(test_data, batch_size=32):
            _, h = model(batch.x, batch.edge_index, batch.batch)
            g = lambda name: h[:, idx[name]]  # noqa: E731
            for target, _, _, expected in RULES:
                sums[target] += F.mse_loss(g(target), expected(g)).item()
            total += calculate_logic_loss(h, node_names, None).item()
            n_batches += 1
    return {k: v / n_batches for k, v in sums.items()}, total / n_batches


def main():
    t0 = time.time()
    pyg_data_list, node_names, num_drugs, _ = load_data_fixed()
    train_data, test_data = train_test_split(pyg_data_list, test_size=0.2, random_state=42)
    print(f"Split: {len(train_data)} train / {len(test_data)} test, {num_drugs} drugs")

    per_seed, totals = [], []
    for seed in SEEDS:
        model = train_std(seed, train_data, num_drugs)
        viol, total = per_rule_violation(model, test_data, node_names)
        per_seed.append(viol)
        totals.append(total)
        print(f"seed={seed} total={total:.4f} sum(per-rule)={sum(viol.values()):.4f}")

    # Consistency check 1: per-rule terms sum to calculate_logic_loss.
    for viol, total in zip(per_seed, totals):
        assert abs(sum(viol.values()) - total) < 1e-4, (sum(viol.values()), total)

    # Consistency check 2: same models as item A's Standard GCN row (Table 2).
    item_a = OUT_DIR / f"item_A_main_multiseed_lambda{selected_lambda('11node')}.json"
    matches_item_a = None
    if item_a.exists():
        ref = json.load(open(item_a))["std"]["logic_values"]
        matches_item_a = bool(np.allclose(totals, ref, rtol=1e-4, atol=1e-5))
        print(f"Totals match item A Standard GCN per-seed logic values: {matches_item_a}")
        if not matches_item_a:
            print(f"  item A: {np.round(ref, 4).tolist()}\n  here:   {np.round(totals, 4).tolist()}")
            raise SystemExit("Mismatch with item A: models are not the Table 2 models; not writing results.")

    rows = []
    for target, gate, rule_tex, _ in RULES:
        vals = np.array([v[target] for v in per_seed])
        rows.append({"target": target, "gate": gate, "rule_tex": rule_tex,
                     "mean": float(vals.mean()), "sd": float(vals.std(ddof=1)), "values": vals.tolist()})
    rows.sort(key=lambda r: r["mean"], reverse=True)
    total_arr = np.array(totals)

    out = {
        "config": {"seeds": SEEDS, "epochs": EPOCHS, "hidden": HIDDEN, "lambda": 0.0,
                   "n_train": len(train_data), "n_test": len(test_data), "evaluated_on": "held-out test cell lines",
                   "matches_item_A_std_totals": matches_item_a, "wall_time_sec": time.time() - t0},
        "per_rule_sorted": rows,
        "total": {"mean": float(total_arr.mean()), "sd": float(total_arr.std(ddof=1)), "values": totals},
    }
    out_path = OUT_DIR / "item_L_per_rule_violations.json"
    json.dump(out, open(out_path, "w"), indent=2)

    print("\nAll 9 enforced rules, Standard GCN, test set (mean ± SD over 5 seeds):")
    for r in rows:
        print(f"  {r['target']:7s} {r['gate']:8s} {r['mean']:.4f} ± {r['sd']:.4f}")
    print(f"  {'TOTAL':7s} {'':8s} {out['total']['mean']:.4f} ± {out['total']['sd']:.4f}")

    print("\nLaTeX rows for a top-5 table:")
    for r in rows[:5]:
        print(f"\\textbf{{{r['target']}}} $={r['rule_tex']}$ & {r['gate']} & ${r['mean']:.4f} \\pm {r['sd']:.4f}$ \\\\")
    print(f"\nWall time: {out['config']['wall_time_sec']:.1f}s. Saved to {out_path}")


if __name__ == "__main__":
    main()
