"""Non-inferiority tests for Leave-One-Tissue-Out (Table 5; SI11).

A two-sided test that fails to reject a difference is not evidence of
equivalence, so this script adds one-sided non-inferiority tests on the LOTO
results of item_H (no retraining).

Primary margin: 0.05 absolute MSE -- the accuracy margin of the lambda-selection
protocol (item_E_lambda_selection_*.py, ACCURACY_MARGIN), fixed before any LOTO
analysis. Secondary margin: 15% of Standard GCN's mean MSE.

Test, per tissue and pooled: one-sided paired t-test of
  H0: mean(MSE_br - MSE_std) >= margin      (BR-GNN meaningfully worse)
  H1: mean(MSE_br - MSE_std) <  margin      (BR-GNN non-inferior)
Reject H0 (conclude non-inferior) if the one-sided p-value < 0.05.
"""
import json
from pathlib import Path

import numpy as np
from scipy import stats

RESULTS_DIR = Path(__file__).resolve().parent / "results"
MARGIN_ABSOLUTE = 0.05  # primary: the lambda-selection accuracy margin
MARGIN_RELATIVE = 0.15  # secondary


def one_sided_noninferiority(std_vals, br_vals, margin):
    std_vals = np.array(std_vals)
    br_vals = np.array(br_vals)
    diff = br_vals - std_vals
    n = len(diff)
    mean_diff = diff.mean()
    sd_diff = diff.std(ddof=1)
    se = sd_diff / np.sqrt(n)
    t_stat = (mean_diff - margin) / se
    p_one_sided = stats.t.cdf(t_stat, df=n - 1)  # P(T <= t_stat): testing mean_diff < margin
    return {
        "n": n, "mean_diff": float(mean_diff), "sd_diff": float(sd_diff),
        "margin": float(margin), "t": float(t_stat), "p_one_sided": float(p_one_sided),
        "non_inferior_at_alpha_0.05": bool(p_one_sided < 0.05),
    }


def main():
    d = json.load(open(RESULTS_DIR / "item_H_loto_fixed.json"))

    results = {
        "margin_definition": "primary: 0.05 absolute MSE (lambda-selection margin); "
                             "secondary: 15% relative to Standard GCN's own mean MSE",
        "per_tissue": {}, "per_tissue_relative_margin": {},
    }

    all_std, all_br = [], []
    for tissue, tdata in d["tissues"].items():
        std_vals = tdata["std"]["mse"]["values"]
        br_vals = tdata["br"]["mse"]["values"]
        all_std.extend(std_vals)
        all_br.extend(br_vals)
        res = one_sided_noninferiority(std_vals, br_vals, MARGIN_ABSOLUTE)
        results["per_tissue"][tissue] = res
        results["per_tissue_relative_margin"][tissue] = one_sided_noninferiority(
            std_vals, br_vals, MARGIN_RELATIVE * float(np.mean(std_vals)))
        print(f"{tissue:20s} n={res['n']} mean_diff={res['mean_diff']:+.4f} margin={res['margin']:.4f} "
              f"t={res['t']:+.3f} p_one_sided={res['p_one_sided']:.4f} "
              f"non_inferior={res['non_inferior_at_alpha_0.05']}")

    pooled_res = one_sided_noninferiority(all_std, all_br, MARGIN_ABSOLUTE)
    results["pooled"] = pooled_res
    results["pooled_relative_margin"] = one_sided_noninferiority(
        all_std, all_br, MARGIN_RELATIVE * float(np.mean(all_std)))
    print(f"\n{'POOLED (25 pairs)':20s} n={pooled_res['n']} mean_diff={pooled_res['mean_diff']:+.4f} "
          f"margin={pooled_res['margin']:.4f} t={pooled_res['t']:+.3f} "
          f"p_one_sided={pooled_res['p_one_sided']:.4f} non_inferior={pooled_res['non_inferior_at_alpha_0.05']}")

    out_path = RESULTS_DIR / "item_I_loto_equivalence_test.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved to {out_path}")


if __name__ == "__main__":
    main()
