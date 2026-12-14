"""
Builds Supplementary Information SI9-SI12 from the saved result files. No models
are trained here.

SI9   lambda selection on the validation split, both scales (items E)
SI10  logic-state variance and saturation on the test set, lambda = 0.2 and 5 (items D)
SI11  Leave-One-Tissue-Out per-tissue results and non-inferiority tests (items H, I)
SI12  2,000-node graph-construction sensitivity sweep over N and k (items J, BCFK)
"""
import json
import statistics as st
from pathlib import Path

import pandas as pd
from scipy import stats

R = Path(__file__).resolve().parent / "results"
SI = Path(__file__).resolve().parent.parent / "Suppl_Info"
L = lambda f: json.load(open(R / f"{f}.json"))


def write(df, name):
    out = SI / name
    df.to_csv(out, index=False, float_format="%.4g")
    print(f"wrote {out} ({len(df)} rows)")


def lambda_selection():
    rows = []
    for scale, item, sd_key, sd_scope in [("11-node", "item_E_lambda_selection_11node", "val_min_node_std", "all 11 nodes"),
                                          ("2000-node", "item_E_lambda_selection_scaleup", "val_min_anchor_std", "11 anchor nodes")]:
        e = L(item)
        p = e["protocol"]
        for s in e["sweep"]:
            within = s["val_mse"] <= e["accuracy_threshold"]
            floor = s[sd_key] >= p["min_std_floor"]
            assert (within and floor) == (s["lambda"] in e["feasible_lambdas"]), (scale, s["lambda"])
            rows.append(dict(scale=scale, **{"lambda": s["lambda"]}, val_mse=s["val_mse"], val_logic_violation=s["val_logic"],
                             val_min_node_sd=s[sd_key], min_sd_scope=sd_scope, lambda0_val_mse=e["lambda0_val_mse"],
                             accuracy_threshold=e["accuracy_threshold"], sd_floor=p["min_std_floor"],
                             within_accuracy_margin=within, above_sd_floor=floor, feasible=within and floor,
                             selected=s["lambda"] == e["selected_lambda"],
                             note=f"validation split n={p['val_inner_n']} (train n={p['train_inner_n']}); "
                                  "selected = lowest validation Logic Violation among feasible values"))
    write(pd.DataFrame(rows), "SI9_lambda_selection.csv")


def activation_variance():
    rows = []
    names = {"std": "Standard GCN", "br": "BR-GNN", "shuffled_rule": "Shuffled-rule control"}
    for lam in ["0.2", "5.0"]:
        d = L(f"item_D_activation_variance_lambda{lam}")
        for cond, scopes in d.items():
            for scope, nodes in scopes.items():
                for node, v in nodes.items():
                    rows.append(dict(**{"lambda": float(lam)}, model=names[cond], scope="all test lines" if scope == "overall" else scope,
                                     node=node, n_lines=v.get("n", 140), mean_state=v["mean"], sd_state=v["std"],
                                     frac_saturated=v["frac_saturated"],
                                     note="11-node model, held-out test set, training seed 0; "
                                          "saturated = state within 0.05 of 0 or 1"))
    write(pd.DataFrame(rows), "SI10_logic_state_variance.csv")


def loto():
    h, i = L("item_H_loto_fixed"), L("item_I_loto_equivalence_test")
    rows = []
    for tissue, t in h["tissues"].items():
        ni, nr = i["per_tissue"][tissue], i["per_tissue_relative_margin"][tissue]
        rows.append(dict(held_out_tissue=tissue, n_test_lines=t["n_test"], n_seeds=len(h["config"]["seeds"]),
                         std_mse_mean=t["std"]["mse"]["mean"], std_mse_sd=t["std"]["mse"]["sd"],
                         br_mse_mean=t["br"]["mse"]["mean"], br_mse_sd=t["br"]["mse"]["sd"],
                         std_logic_mean=t["std"]["logic"]["mean"], br_logic_mean=t["br"]["logic"]["mean"],
                         mean_diff_br_minus_std=ni["mean_diff"], sd_diff=ni["sd_diff"],
                         p_two_sided_paired_t=t["paired_ttest_mse_br_vs_std"]["p"],
                         margin_abs=ni["margin"], p_noninferiority_abs=ni["p_one_sided"],
                         non_inferior_abs=ni["non_inferior_at_alpha_0.05"],
                         margin_rel15=nr["margin"], p_noninferiority_rel15=nr["p_one_sided"],
                         non_inferior_rel15=nr["non_inferior_at_alpha_0.05"]))
    pa, pi, pr = h["pooled_across_tissues_and_seeds"], i["pooled"], i["pooled_relative_margin"]
    rows.append(dict(held_out_tissue="Pooled (tissue x seed pairs)", n_seeds=pa["n_pairs"],
                     std_mse_mean=pa["mean_mse_std"], br_mse_mean=pa["mean_mse_br"],
                     mean_diff_br_minus_std=pi["mean_diff"], sd_diff=pi["sd_diff"],
                     p_two_sided_paired_t=pa["paired_ttest"]["p"], margin_abs=pi["margin"],
                     p_noninferiority_abs=pi["p_one_sided"], non_inferior_abs=pi["non_inferior_at_alpha_0.05"],
                     margin_rel15=pr["margin"], p_noninferiority_rel15=pr["p_one_sided"],
                     non_inferior_rel15=pr["non_inferior_at_alpha_0.05"],
                     note=f"Wilcoxon signed-rank p = {pa['wilcoxon_signed_rank']['p']:.3g}"))
    df = pd.DataFrame(rows)
    df["note"] = df.get("note", pd.Series(dtype=str)).fillna(
        "lambda = 0.2; primary margin 0.05 MSE (lambda-selection margin, fixed before LOTO); "
        "secondary margin 15% of Standard GCN's MSE")
    write(df, "SI11_loto_noninferiority.csv")


def sensitivity():
    def crispr_top(seeds, K):
        return (st.mean(s["per_k"][K]["observed"] for s in seeds), seeds[0]["per_k"][K]["null_mean"],
                min(s["per_k"][K]["empirical_p_ge_observed"] for s in seeds))

    b = L("item_BCFK_scaleup_full")["conditions"]
    base = dict(num_genes=2000, k_neighbors=5, n_edges=None, std=b["std"], br=b["br"],
                paired_tests={"mse_br_vs_std": stats.ttest_rel(b["br"]["mse_values"], b["std"]["mse_values"])._asdict(),
                              "logic_br_vs_std": stats.ttest_rel(b["br"]["logic_values"], b["std"]["logic_values"])._asdict()},
                note="reported configuration; paired tests computed from the per-seed values in the main 2,000-node run")
    configs = {"N2000_k5": base, **L("item_J_sensitivity_sweep")["results"]}
    rows = []
    for name, c in configs.items():
        pt = c["paired_tests"]
        row = dict(configuration=name, N=c["num_genes"], k=c["k_neighbors"], n_edges=c["n_edges"], n_seeds=3,
                   std_mse_mean=c["std"]["mse_mean"], std_mse_sd=c["std"]["mse_std"],
                   br_mse_mean=c["br"]["mse_mean"], br_mse_sd=c["br"]["mse_std"],
                   t_mse=pt["mse_br_vs_std"]["statistic" if "statistic" in pt["mse_br_vs_std"] else "t"],
                   p_mse=pt["mse_br_vs_std"]["pvalue" if "pvalue" in pt["mse_br_vs_std"] else "p"],
                   std_logic_mean=c["std"]["logic_mean"], br_logic_mean=c["br"]["logic_mean"],
                   p_logic=pt["logic_br_vs_std"]["pvalue" if "pvalue" in pt["logic_br_vs_std"] else "p"])
        for K in ["1", "3", "5"]:
            obs, chance, p_min = crispr_top(c["br"]["crispr_by_seed"], K)
            row.update({f"br_crispr_top{K}": obs, f"crispr_top{K}_chance": chance, f"br_crispr_top{K}_min_empirical_p": p_min})
        row["note"] = c.get("note", "lambda = 2.0 reused unchanged; one-at-a-time variation around N=2000, k=5")
        rows.append(row)
    write(pd.DataFrame(rows), "SI12_graph_sensitivity.csv")


if __name__ == "__main__":
    lambda_selection()
    activation_variance()
    loto()
    sensitivity()
