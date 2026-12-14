"""
Residualized version of item_G_drug_mechanism_correlation.py.

Controls for the "generally resistant vs. generally sensitive cell line"
confound in raw LN_IC50 (a well-known pharmacogenomics effect largely
unrelated to any specific drug's target biology). For each (cell line,
drug) pair, computes a leave-one-out baseline -- that cell line's mean
LN_IC50 across the OTHER 29 drugs (real values only) -- and correlates node
activation against the RESIDUAL (drug-specific value minus that baseline)
instead of the raw value. This isolates drug-specific sensitivity from
cell-line-wide resistance/sensitivity before testing the mechanistic
hypothesis.

Everything else (model training, node/drug groups, hypothesis direction,
conditions, seeds) is identical to item_G.
"""
import json
import pickle
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy.stats import spearmanr, ttest_rel
from sklearn.model_selection import train_test_split
from torch_geometric.loader import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import BooleanGNN, calculate_logic_loss, load_data_fixed, REPO_ROOT  # noqa: E402
from item_G_drug_mechanism_correlation import (  # noqa: E402
    ALL_ENTRIES, CONDITIONS, EPOCHS, LAMBDA_BR, HIDDEN, SEEDS,
    set_all_seeds, train_one, get_test_activations,
)

OUT_DIR = Path(__file__).resolve().parent / "results"


def build_residualized_pivot(raw_pivot):
    """Leave-one-out residual: for each (cell, drug), subtract that cell's
    mean LN_IC50 across the OTHER 29 drugs (using only real values)."""
    row_sum = raw_pivot.sum(axis=1, skipna=True)
    row_count = raw_pivot.notna().sum(axis=1)
    residual = raw_pivot.copy()
    for drug in raw_pivot.columns:
        loo_mean = (row_sum - raw_pivot[drug].fillna(0)) / (row_count - raw_pivot[drug].notna().astype(int)).replace(0, np.nan)
        residual[drug] = raw_pivot[drug] - loo_mean
    return residual


def main():
    t0 = time.time()
    pyg_data_list, node_names, num_drugs, common_models = load_data_fixed()
    train_data, test_data = train_test_split(pyg_data_list, test_size=0.2, random_state=42)
    test_model_ids = [d.model_id for d in test_data]
    print(f"Train={len(train_data)} Test={len(test_data)}")

    with open(REPO_ROOT / "data" / "aligned_data.pkl", "rb") as f:
        aligned = pickle.load(f)
    raw_pivot = aligned["drug_response"].pivot_table(index="ModelID", columns="DRUG_NAME", values="LN_IC50")
    raw_pivot = raw_pivot.loc[[m for m in test_model_ids if m in raw_pivot.index]]

    resid_pivot = build_residualized_pivot(raw_pivot)
    print("Sanity check -- residual should have ~0 mean per cell line's own drug (not exactly, LOO):")
    print(f"  raw_pivot overall mean: {raw_pivot.values[~np.isnan(raw_pivot.values)].mean():.4f}")
    print(f"  resid_pivot overall mean: {resid_pivot.values[~np.isnan(resid_pivot.values)].mean():.4f}")
    print(f"  raw_pivot overall std: {raw_pivot.values[~np.isnan(raw_pivot.values)].std():.4f}")
    print(f"  resid_pivot overall std: {resid_pivot.values[~np.isnan(resid_pivot.values)].std():.4f}")

    result_keys = [(e["label"], e["node"], d) for e in ALL_ENTRIES for d in e["drugs"]]
    results = {c: {k: [] for k in result_keys} for c in CONDITIONS}

    for seed in SEEDS:
        for condition in CONDITIONS:
            model = train_one(condition, seed, train_data, node_names, num_drugs)
            h_df = get_test_activations(model, test_data, node_names)
            for e in ALL_ENTRIES:
                node = e["node"]
                if node not in h_df.columns:
                    continue
                for drug in e["drugs"]:
                    if drug not in resid_pivot.columns:
                        continue
                    sub = resid_pivot[[drug]].join(h_df[[node]], how="inner").dropna()
                    if len(sub) < 10:
                        continue
                    r, p = spearmanr(sub[node], sub[drug])
                    results[condition][(e["label"], node, drug)].append({"r": float(r), "p": float(p), "n": int(len(sub))})
            print(f"[{time.time()-t0:5.0f}s] seed={seed} {condition:14s} done")

    group_summary = {}
    all_labels = sorted(set(e["label"] for e in ALL_ENTRIES))
    for group_label in all_labels:
        keys_in_group = [k for k in result_keys if k[0] == group_label]
        group_summary[group_label] = {}
        for condition in CONDITIONS:
            per_seed_means = []
            for si in range(len(SEEDS)):
                rs = [results[condition][k][si]["r"] for k in keys_in_group if si < len(results[condition][k])]
                if rs:
                    per_seed_means.append(float(np.mean(rs)))
            group_summary[group_label][condition] = {
                "mean_r": float(np.mean(per_seed_means)) if per_seed_means else None,
                "sd_r": float(np.std(per_seed_means, ddof=1)) if len(per_seed_means) > 1 else None,
                "per_seed_r": per_seed_means,
            }

    tests = {}
    for group_label, cond_data in group_summary.items():
        tests[group_label] = {}
        br_vals = cond_data["br"]["per_seed_r"]
        for other in ["std", "shuffled_rule"]:
            other_vals = cond_data[other]["per_seed_r"]
            if len(br_vals) == len(other_vals) and len(br_vals) > 1:
                t_res = ttest_rel(br_vals, other_vals)
                tests[group_label][f"br_vs_{other}"] = {"t": float(t_res.statistic), "p": float(t_res.pvalue)}

    results_serializable = {
        c: {f"{label}|{node}|{drug}": v for (label, node, drug), v in results[c].items()}
        for c in CONDITIONS
    }
    out = {
        "config": {"seeds": SEEDS, "epochs": EPOCHS, "lambda_br": LAMBDA_BR, "conditions": CONDITIONS,
                   "entries": ALL_ENTRIES, "method": "leave-one-out residualized LN_IC50"},
        "raw_results": results_serializable,
        "group_summary": group_summary,
        "paired_tests": tests,
        "wall_time_sec": time.time() - t0,
    }
    out_path = OUT_DIR / "item_G2_drug_mechanism_residualized.json"
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)

    print("\n" + "=" * 90)
    print("GROUP-LEVEL MEAN SPEARMAN r (h_v vs RESIDUALIZED LN_IC50; hypothesis: negative for primary groups)")
    for group_label, cond_data in group_summary.items():
        print(f"\n-- {group_label} --")
        for condition in CONDITIONS:
            s = cond_data[condition]
            if s["mean_r"] is None:
                print(f"  {condition:14s} no data")
            else:
                sd_str = f"{s['sd_r']:.3f}" if s["sd_r"] is not None else "n/a"
                print(f"  {condition:14s} mean_r={s['mean_r']:+.3f}  sd={sd_str}")
        if group_label in tests:
            for k, v in tests[group_label].items():
                print(f"    {k}: t={v['t']:+.3f} p={v['p']:.4f}")

    print(f"\nWall time: {time.time()-t0:.0f}s. Saved to {out_path}")


if __name__ == "__main__":
    main()
