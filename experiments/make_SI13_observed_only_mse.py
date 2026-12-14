"""Builds SI13 (test MSE on observed LN_IC50 entries only) from the outputs of item_O_observed_only_mse.py.

Usage: python3 -I make_SI13_observed_only_mse.py <dir containing obs/> <output csv>
  e.g. (from experiments/): python3 -I make_SI13_observed_only_mse.py results ../Suppl_Info/SI13_observed_only_mse.csv
The "published" columns are recomputed from the per-seed published MSEs; for Table 5 they include the
pooled and tissue-level comparisons reported in SI11.
"""
import json, glob, sys, numpy as np, pandas as pd
from scipy import stats
S, OUT = sys.argv[1], sys.argv[2]
rows = []
for f in glob.glob(f"{S}/obs/obs_*.json"):
    rows += json.load(open(f))
df = pd.DataFrame(rows)
df["tissue"] = df.get("tissue").fillna("")
assert (df.published_mse - df.reproduced_mse).abs().max() == 0
NAME = {"std": "Standard GCN", "br": "BR-GNN", "shuffled_rule": "Shuffled-rule", "topology_only": "Topology-only (random graph, lambda = 0)",
        "random_anchor": "Random-anchor", "constrained_only": "Anchor states only (11)", "unconstrained_only": "Background states only (1,989)"}
TAB = {"3": "Table 2 (11-node, n = 5 seeds)", "4": "Table 4 (2,000-node, n = 3 seeds)", "5": "Table 5 (LOTO, n = 5 seeds per tissue)"}
out = []
def ni(diff, margin=0.05):
    se = diff.std(ddof=1) / np.sqrt(len(diff)); return stats.t.cdf((diff.mean() - margin) / se, len(diff) - 1)
def vals(t, c, tis=""):
    d = df[(df.table == t) & (df.condition == c) & (df.tissue == tis)].sort_values("seed")
    return d.published_mse.to_numpy(), d.mse_observed_only.to_numpy(), d
def model_row(t, c, tis=""):
    p, o, d = vals(t, c, tis)
    out.append(dict(table=TAB[t], held_out_tissue=tis, row_type="model", item=NAME[c], n=len(p),
        published_mse_mean=p.mean(), published_mse_sd=p.std(ddof=1), observed_only_mse_mean=o.mean(), observed_only_mse_sd=o.std(ddof=1),
        n_observed_test_entries=int(d.n_observed.iloc[0]), n_total_test_entries=int(d.n_total.iloc[0])))
def cmp_row(t, a, b, tis=""):
    pa, oa, _ = vals(t, a, tis); pb, ob, _ = vals(t, b, tis)
    out.append(dict(table=TAB[t], held_out_tissue=tis, row_type="paired comparison", item=f"{NAME[a]} - {NAME[b]}", n=len(pa),
        published_mean_diff=(pa - pb).mean(), published_p_paired_t=stats.ttest_rel(pa, pb).pvalue,
        observed_only_mean_diff=(oa - ob).mean(), observed_only_p_paired_t=stats.ttest_rel(oa, ob).pvalue,
        **({"published_p_noninferiority_margin0.05": ni(pa - pb), "observed_only_p_noninferiority_margin0.05": ni(oa - ob)} if t == "5" else {})))
for c in ["std", "br", "shuffled_rule", "topology_only"]: model_row("3", c)
for a, b in [("br", "std"), ("br", "shuffled_rule"), ("topology_only", "br"), ("topology_only", "std")]: cmp_row("3", a, b)
for c in ["std", "br", "shuffled_rule", "random_anchor", "topology_only", "constrained_only", "unconstrained_only"]: model_row("4", c)
for a, b in [("br", "std"), ("random_anchor", "std"), ("br", "random_anchor"), ("shuffled_rule", "br"), ("topology_only", "br"),
             ("topology_only", "std"), ("constrained_only", "br"), ("unconstrained_only", "br"), ("unconstrained_only", "std")]: cmp_row("4", a, b)
tissues = ["Lung", "Lymphoid", "Esophagus/Stomach", "Breast", "Bowel"]
for tis in tissues:
    model_row("5", "std", tis); model_row("5", "br", tis); cmp_row("5", "br", "std", tis)
for level in ["pooled", "tissue"]:
    r = dict(table=TAB["5"], row_type="paired comparison", item="BR-GNN - Standard GCN")
    for col, key in [("published", "published_mse"), ("observed_only", "mse_observed_only")]:
        d = df[df.table == "5"].pivot_table(index=["tissue", "seed"], columns="condition", values=key)
        diff = (d.br - d["std"]) if level == "pooled" else (d.br - d["std"]).groupby(level=0).mean()
        r.update({f"{col}_mean_diff": diff.mean(), f"{col}_p_paired_t": stats.ttest_1samp(diff, 0).pvalue,
                  f"{col}_p_wilcoxon": stats.wilcoxon(diff).pvalue, f"{col}_p_noninferiority_margin0.05": ni(diff.to_numpy())})
    r.update(held_out_tissue="Pooled (25 tissue-seed pairs)" if level == "pooled" else "Tissue level (5 held-out tissues)", n=len(diff))
    out.append(r)
o = pd.DataFrame(out)
o["note"] = ("Same trained models as the main text (each reproduces its published MSE exactly); published = MSE over the imputed-complete test matrix, "
             "as reported in the main text (Table 2: mean of per-batch MSEs, batch size 32; Tables 4-5: full test set); observed-only = squared error pooled over experimentally observed LN_IC50 test entries, imputed entries excluded")
o.to_csv(OUT, index=False, float_format="%.4g")
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
print(o.drop(columns="note").to_string())
