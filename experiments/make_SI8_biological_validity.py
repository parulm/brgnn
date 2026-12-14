"""
Builds Supplementary Information SI8: the full results of the biological-validity
tests summarized in Section 4.2 of the paper, one row per comparison, from the saved
result files (items G2, K2, M, N, F, BCFK, F2-F5). No models are trained here.
"""
import json
import statistics as st
from pathlib import Path

import pandas as pd

R = Path(__file__).resolve().parent / "results"
OUT = Path(__file__).resolve().parent.parent / "Suppl_Info" / "SI8_biological_validity_tests.csv"
L = lambda f: json.load(open(R / f"{f}.json"))
COLS = ["test", "item", "readout", "metric", "n_lines", "n_seeds", "standard_gcn", "br_gnn", "shuffled_rule",
        "random_anchor", "p_br_vs_std", "p_br_vs_shuffled", "bonferroni_threshold", "note"]


def drug_mechanism():
    g = L("item_G2_drug_mechanism_residualized")
    n_tests = 2 * len(g["group_summary"])
    for grp, s in g["group_summary"].items():
        pt = g["paired_tests"][grp]
        yield dict(test="drug_mechanism", item=grp, readout="confound-corrected LN_IC50 of drugs targeting the node",
                   metric="mean Spearman r", n_lines=140, n_seeds=len(g["config"]["seeds"]),
                   standard_gcn=s["std"]["mean_r"], br_gnn=s["br"]["mean_r"], shuffled_rule=s["shuffled_rule"]["mean_r"],
                   p_br_vs_std=pt["br_vs_std"]["p"], p_br_vs_shuffled=pt["br_vs_shuffled_rule"]["p"],
                   bonferroni_threshold=0.05 / n_tests, note="negative r = higher state, greater sensitivity")


def perturbation():
    k = L("item_K2_perturbation_with_gcn_control")
    for node, v in k["paired_br_vs_std"].items():
        yield dict(test="in_silico_perturbation", item=node, readout="change in logic state after RAS_mut 0->1",
                   metric="mean delta", n_lines=k["config"]["n_wildtype_per_seed"]["br"][0],
                   n_seeds=len(k["config"]["seeds"]), standard_gcn=v["std_mean"], br_gnn=v["br_mean"],
                   p_br_vs_std=v["p_two_sided"], note="RAS-wild-type test lines")


def protein(item, test, readout_of):
    m = L(item)
    entries = m["nodes"].items() if "nodes" in m else ((e["node"], e) for e in m["rows"])
    for node, e in entries:
        yield dict(test=test, item=node, readout=readout_of(e), metric="mean Spearman r", n_lines=e["n_lines"],
                   n_seeds=len(m["config"]["seeds"]), standard_gcn=e["std"]["mean_r"], br_gnn=e["br"]["mean_r"],
                   shuffled_rule=e["shuffled_rule"]["mean_r"], p_br_vs_std=e["br_vs_std"]["p"],
                   p_br_vs_shuffled=e["br_vs_shuffled_rule"]["p"],
                   bonferroni_threshold=m["config"]["bonferroni_threshold"] if e.get("primary", True) else None,
                   note=f"input mRNA r = {e['mrna_reference_r']:+.3f}" + ("" if e.get("primary", True) else "; secondary readout"))


def crispr():
    f = L("item_F_crispr_11node")["results"]
    c = L("item_BCFK_scaleup_full")["conditions"]
    scales = [("11-node", {k: f[k] for k in ["std", "br"]}),
              ("2000-node", {k: c[k]["crispr_by_seed"] for k in ["std", "br", "shuffled_rule", "random_anchor"]})]
    for scale, conds in scales:
        for K in ["1", "3", "5"]:
            if K not in conds["br"][0]["per_k"]:
                continue
            obs = {k: st.mean(s["per_k"][K]["observed"] for s in seeds) for k, seeds in conds.items()}
            p_min = min(s["per_k"][K]["empirical_p_ge_observed"] for s in conds["br"])
            yield dict(test="crispr_essentiality", item=f"{scale} Top-{K}", readout="DepMap CRISPR gene effect ranking",
                       metric="mean Top-K hit rate", n_lines=conds["br"][0].get("n_cell_lines"), n_seeds=len(conds["br"]),
                       standard_gcn=obs["std"], br_gnn=obs["br"], shuffled_rule=obs.get("shuffled_rule"),
                       random_anchor=obs.get("random_anchor"),
                       note=f"chance = {conds['br'][0]['per_k'][K]['null_mean']:.3f}; "
                            f"smallest BR-GNN empirical p (>= observed) across seeds = {p_min:.3f}")


def crispr_alternative():
    schemes = {"item_F2_crispr_normalized": "input-level knockout, per-node cohort normalization",
               "item_F3_crispr_perdrug": "input-level knockout, per-drug scoring",
               "item_F4_crispr_bottleneck_perturb": "bottleneck-level knockout",
               "item_F5_crispr_gradient": "Input x Gradient"}
    for item, scheme in schemes.items():
        f = L(item)
        conds = f["conditions"]
        for variant in conds["br"]:
            for K in ["1", "3", "5"]:
                obs = {k: conds[k][variant][K]["mean"] for k in conds}
                null = f["null"][K]
                yield dict(test="crispr_essentiality_alternative", item=f"2000-node Top-{K}",
                           readout=f"DepMap CRISPR gene effect ranking; {scheme} ({variant})",
                           metric="mean Top-K hit rate", n_lines=107, n_seeds=len(f["config"]["seeds"]),
                           standard_gcn=obs["std"], br_gnn=obs["br"], shuffled_rule=obs["shuffled_rule"],
                           random_anchor=obs["random_anchor"],
                           note=f"chance = {null['mean']:.3f} (null SD {null['std']:.3f}, {f['config']['n_perm']} permutations)")


def main():
    rows = [*drug_mechanism(), *perturbation(),
            *protein("item_M_protein_abundance", "protein_abundance",
                     lambda e: "CCLE mass-spectrometry total protein (Nusinow 2020)"),
            *protein("item_N_rppa_phospho", "protein_phosphorylation_rppa",
                     lambda e: f"CCLE RPPA {e['antibody']} ({e['readout']})"),
            *crispr(), *crispr_alternative()]
    df = pd.DataFrame(rows, columns=COLS)
    df.to_csv(OUT, index=False, float_format="%.4g")
    print(f"wrote {OUT} ({len(df)} rows)")
    print(df.groupby("test").size())


if __name__ == "__main__":
    main()
