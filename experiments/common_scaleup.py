"""Shared utilities for the 2,000-node experiments.

Imports the model (ScaledBooleanGNN) and T-norm operators from model_scaleup.py,
and defines the masked logic loss (the 9 rule terms of the 11-node model,
evaluated on the 11 anchor nodes), loaders for the graph built by
item_B_leakage_safe_graph.py and for the drug-response and CRISPR data, and the
selected lambda.
"""
import pickle
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.model_selection import train_test_split
from torch_geometric.data import Data

REPO_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = Path(__file__).resolve().parent / "results"

sys.path.insert(0, str(REPO_ROOT))  # repository root (model_scaleup.py)

from model_scaleup import ScaledBooleanGNN, soft_and, soft_or, soft_not  # noqa: E402

SPLIT_SEED = 42  # same outer 80/20 cell-line split as the 11-node experiments

# The 9 rule terms of the 11-node model's calculate_logic_loss (Table 1):
# (target, sources, target value as a function of the sources' states).
RULES = [
    ("BRAF", ("RAS", "MAPK1"), lambda ras, mapk1: soft_and(ras, soft_not(mapk1))),
    ("RAF1", ("RAS", "MAPK1"), lambda ras, mapk1: soft_and(ras, soft_not(mapk1))),
    ("MAP2K1", ("BRAF", "RAF1"), soft_or),
    ("MAP2K2", ("BRAF", "RAF1"), soft_or),
    ("MAPK1", ("MAP2K1", "MAP2K2"), soft_or),
    ("MAPK3", ("MAP2K1", "MAP2K2"), soft_or),
    ("BAX", ("TP53",), lambda tp53: tp53),
    ("BCL2", ("TP53", "MAPK1"), lambda tp53, mapk1: soft_and(soft_not(tp53), mapk1)),
    ("CASP3", ("BAX", "BCL2"), lambda bax, bcl2: soft_and(bax, soft_not(bcl2))),
]


def masked_logic_loss(h, gene_names, anchor_indices):
    """Sum of the 9 rule violations over the anchor nodes, matching the
    11-node calculate_logic_loss. Nodes are resolved by name among
    anchor_indices, so the shuffled-rule and random-anchor controls work by
    relabelling gene_names."""
    col = {gene_names[i]: i for i in anchor_indices}
    missing = {n for target, sources, _ in RULES for n in (target, *sources)} - col.keys()
    if missing:
        raise ValueError(f"masked_logic_loss: anchor nodes missing from the graph: {sorted(missing)}")
    loss = 0
    for target, sources, rule in RULES:
        expected = rule(*(h[:, col[s]] for s in sources))
        loss += F.mse_loss(h[:, col[target]], expected)
    return loss


def add_ras_node(expr_df, mut_df):
    """RAS is an aggregate node, not a gene: give it the mean of KRAS/NRAS/HRAS
    expression and the OR of their mutation flags, as in the 11-node model."""
    ras_genes = ["KRAS", "NRAS", "HRAS"]
    expr_df = expr_df.copy()
    mut_df = mut_df.copy()
    expr_df["RAS"] = expr_df[ras_genes].mean(axis=1)
    mut_df["RAS"] = (mut_df.reindex(columns=ras_genes, fill_value=0) > 0).any(axis=1).astype(float)
    return expr_df, mut_df


def selected_lambda_scaleup():
    import json
    path = RESULTS_DIR / "item_E_lambda_selection_scaleup.json"
    if not path.exists():
        raise FileNotFoundError(f"Run item_E_lambda_selection_scaleup.py first ({path} missing)")
    return float(json.load(open(path))["selected_lambda"])


def set_all_seeds(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_leakage_safe_graph():
    with open(RESULTS_DIR / "leakage_safe_graph.pkl", "rb") as f:
        return pickle.load(f)


def build_pyg_dataset(graph_data, model_ids, num_drugs, pivot):
    expr_df = graph_data["expr"]
    mut_df = graph_data["mut"]
    edge_index = graph_data["edge_index"]

    pyg_data = []
    for mid in model_ids:
        x_feat = np.stack([expr_df.loc[mid].values, mut_df.loc[mid].values], axis=1)
        x_feat = torch.tensor(x_feat, dtype=torch.float)
        y_target = torch.tensor(pivot.loc[mid].values, dtype=torch.float).unsqueeze(0)
        d = Data(x=x_feat, edge_index=edge_index, y=y_target)
        d.model_id = mid
        pyg_data.append(d)
    return pyg_data


def load_drug_pivot():
    with open(REPO_ROOT / "data" / "aligned_data.pkl", "rb") as f:
        aligned = pickle.load(f)
    drug_resp = aligned["drug_response"]
    pivot = drug_resp.pivot_table(index="ModelID", columns="DRUG_NAME", values="LN_IC50")
    # Impute missing responses from training cell lines only.
    train_ids, _ = train_test_split(list(aligned["metadata"]), test_size=0.2, random_state=SPLIT_SEED)
    train_pivot = pivot.loc[train_ids]
    pivot = pivot.fillna(train_pivot.mean()).fillna(train_pivot.stack().mean())
    return pivot


def load_crispr(model_ids, anchor_gene_names):
    """Returns a DataFrame [model_ids x anchor_gene_names] of CRISPR essentiality
    scores, min-aggregating KRAS/NRAS/HRAS for a synthetic 'RAS' column if present.
    """
    crispr_df = pd.read_csv(REPO_ROOT / "data" / "CRISPRGeneEffect.csv", index_col=0)
    crispr_df.columns = [c.split(" ")[0] for c in crispr_df.columns]
    common_eval = [m for m in model_ids if m in crispr_df.index]

    out = pd.DataFrame(index=common_eval, columns=anchor_gene_names, dtype=float)
    for g in anchor_gene_names:
        if g == "RAS":
            ras_genes = [rg for rg in ["KRAS", "NRAS", "HRAS"] if rg in crispr_df.columns]
            out[g] = crispr_df.loc[common_eval, ras_genes].min(axis=1) if ras_genes else 0.0
        elif g in crispr_df.columns:
            out[g] = crispr_df.loc[common_eval, g]
        else:
            out[g] = 0.0
    return out
