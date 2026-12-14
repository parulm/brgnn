"""Leave-One-Tissue-Out evaluation (Table 5; SI11).

Each of the five largest tissues (Lung, Lymphoid, Esophagus/Stomach, Breast,
Bowel) is held out in turn. Standard GCN and BR-GNN (selected lambda) are trained
on the remaining cell lines with the same node-specific [mutation, expression]
features as the main comparison, 5 seeds per tissue and condition. Expression
standardization and response imputation are refit without the held-out tissue.
Reports mean +/- SD test MSE, Logic Violation and Pearson correlation, with
paired t-tests across seeds.
"""
import json
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy import stats
from scipy.stats import pearsonr
from torch_geometric.loader import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import selected_lambda, BooleanGNN, calculate_logic_loss, load_data_fixed, REPO_ROOT  # noqa: E402

OUT_DIR = Path(__file__).resolve().parent / "results"
OUT_DIR.mkdir(exist_ok=True)

SEEDS = [0, 1, 2, 3, 4]
EPOCHS = 50
LAMBDA_BR = selected_lambda("11node")
HIDDEN = 64
HELD_OUT_TISSUES = ["Lung", "Lymphoid", "Esophagus/Stomach", "Breast", "Bowel"]


def set_all_seeds(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def train_and_eval(condition, seed, train_data, test_data, node_names, num_drugs):
    set_all_seeds(seed)
    lambd = 0.0 if condition == "std" else LAMBDA_BR
    train_loader = DataLoader(train_data, batch_size=32, shuffle=True)
    test_loader = DataLoader(test_data, batch_size=len(test_data))

    model = BooleanGNN(in_channels=2, hidden_channels=HIDDEN, out_channels=num_drugs)
    opt = torch.optim.Adam(model.parameters(), lr=0.001)
    for _ in range(EPOCHS):
        model.train()
        for batch in train_loader:
            batch_y = batch.y.view(-1, num_drugs)
            opt.zero_grad()
            y_pred, h = model(batch.x, batch.edge_index, batch.batch)
            mse = F.mse_loss(y_pred, batch_y)
            logic = calculate_logic_loss(h, node_names, None)
            (mse + lambd * logic).backward()
            opt.step()

    model.eval()
    batch = next(iter(test_loader))
    with torch.no_grad():
        y_pred, h = model(batch.x, batch.edge_index, batch.batch)
        mse = F.mse_loss(y_pred, batch.y.view(-1, num_drugs)).item()
        logic = calculate_logic_loss(h, node_names, None).item()
        corr, _ = pearsonr(y_pred.numpy().flatten(), batch.y.view(-1, num_drugs).numpy().flatten())
    return float(mse), float(logic), float(corr)


def main():
    pyg_data_list, node_names, num_drugs, common_models = load_data_fixed()
    meta = pd.read_csv(REPO_ROOT / "data" / "Model.csv")
    tissue_map = dict(zip(meta["ModelID"], meta["OncotreeLineage"]))
    for d in pyg_data_list:
        d.tissue = tissue_map.get(d.model_id, "Unknown")

    all_tissue_counts = pd.Series([d.tissue for d in pyg_data_list]).value_counts()
    print("Tissue counts (top 10):")
    print(all_tissue_counts.head(10))

    results = {t: {"std": {"mse": [], "logic": [], "corr": []}, "br": {"mse": [], "logic": [], "corr": []}}
               for t in HELD_OUT_TISSUES}

    for tissue in HELD_OUT_TISSUES:
        # Refit expression scaling and response imputation without the held-out tissue.
        fit_ids = [d.model_id for d in pyg_data_list if d.tissue != tissue]
        fold_data, _, _, _ = load_data_fixed(fit_ids=fit_ids)
        for d in fold_data:
            d.tissue = tissue_map.get(d.model_id, "Unknown")
        train_data = [d for d in fold_data if d.tissue != tissue]
        test_data = [d for d in fold_data if d.tissue == tissue]
        print(f"\n>>> Held out {tissue}: n_train={len(train_data)}, n_test={len(test_data)}")
        for seed in SEEDS:
            for condition in ["std", "br"]:
                mse, logic, corr = train_and_eval(condition, seed, train_data, test_data, node_names, num_drugs)
                results[tissue][condition]["mse"].append(mse)
                results[tissue][condition]["logic"].append(logic)
                results[tissue][condition]["corr"].append(corr)
        for condition in ["std", "br"]:
            m = np.array(results[tissue][condition]["mse"])
            l = np.array(results[tissue][condition]["logic"])
            c = np.array(results[tissue][condition]["corr"])
            print(f"  {condition:4s}: MSE={m.mean():.4f}+/-{m.std(ddof=1):.4f}  "
                  f"Logic={l.mean():.4e}+/-{l.std(ddof=1):.4e}  Corr={c.mean():.4f}+/-{c.std(ddof=1):.4f}")

    # Per-tissue paired test (paired by seed) + pooled paired test across all tissue x seed pairs
    summary = {"tissues": {}, "config": {
        "seeds": SEEDS, "epochs": EPOCHS, "lambda_br": LAMBDA_BR, "hidden": HIDDEN,
        "held_out_tissues": HELD_OUT_TISSUES, "n_total_cell_lines": len(pyg_data_list),
    }}
    all_std_mse, all_br_mse = [], []
    for tissue in HELD_OUT_TISSUES:
        n_test = sum(1 for d in pyg_data_list if d.tissue == tissue)
        std_mse = results[tissue]["std"]["mse"]
        br_mse = results[tissue]["br"]["mse"]
        t_res = stats.ttest_rel(br_mse, std_mse)
        summary["tissues"][tissue] = {
            "n_test": n_test,
            "std": {k: {"mean": float(np.mean(v)), "sd": float(np.std(v, ddof=1)), "values": [float(x) for x in v]}
                    for k, v in results[tissue]["std"].items()},
            "br": {k: {"mean": float(np.mean(v)), "sd": float(np.std(v, ddof=1)), "values": [float(x) for x in v]}
                   for k, v in results[tissue]["br"].items()},
            "paired_ttest_mse_br_vs_std": {"t": float(t_res.statistic), "p": float(t_res.pvalue)},
        }
        all_std_mse.extend(std_mse)
        all_br_mse.extend(br_mse)

    pooled_t = stats.ttest_rel(all_br_mse, all_std_mse)
    wilcoxon = stats.wilcoxon(all_br_mse, all_std_mse)
    summary["pooled_across_tissues_and_seeds"] = {
        "n_pairs": len(all_std_mse),
        "mean_mse_std": float(np.mean(all_std_mse)), "mean_mse_br": float(np.mean(all_br_mse)),
        "paired_ttest": {"t": float(pooled_t.statistic), "p": float(pooled_t.pvalue)},
        "wilcoxon_signed_rank": {"statistic": float(wilcoxon.statistic), "p": float(wilcoxon.pvalue)},
    }

    out_path = OUT_DIR / "item_H_loto_fixed.json"
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2)

    print("\n" + "=" * 70)
    print("PER-TISSUE SUMMARY (mean +/- SD over 5 seeds)")
    for tissue in HELD_OUT_TISSUES:
        s = summary["tissues"][tissue]
        print(f"{tissue:20s} n={s['n_test']:3d}  "
              f"Std MSE={s['std']['mse']['mean']:.3f}+/-{s['std']['mse']['sd']:.3f}  "
              f"BR MSE={s['br']['mse']['mean']:.3f}+/-{s['br']['mse']['sd']:.3f}  "
              f"p={s['paired_ttest_mse_br_vs_std']['p']:.3f}")
    print(f"\nPooled paired t-test across {summary['pooled_across_tissues_and_seeds']['n_pairs']} "
          f"(tissue,seed) pairs: p={summary['pooled_across_tissues_and_seeds']['paired_ttest']['p']:.4f}")
    print(f"Wilcoxon signed-rank: p={summary['pooled_across_tissues_and_seeds']['wilcoxon_signed_rank']['p']:.4f}")
    print(f"\nSaved to {out_path}")


if __name__ == "__main__":
    main()
