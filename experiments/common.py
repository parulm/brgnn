"""Shared data loading and helpers for the 11-node experiments.

The model, T-norm operators and logic loss are imported from model_11node.py.

load_data_fixed() builds one graph per cell line from data/aligned_data.pkl
(written by preprocessing/04_build_subnetwork_data.py). Each of the 11 nodes has
two features, [mutation, expression]:
  - RAS is an aggregate node: its mutation feature is the OR of the KRAS, NRAS
    and HRAS mutation flags and its expression feature is the mean of their
    expression (consistent with the rule RAS = KRAS | NRAS | HRAS);
  - TP53 uses its own mutation and expression.
Expression standardization and drug-response imputation (training-set drug
means) are fit on training cell lines only.
"""
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch_geometric.data import Data

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from model_11node import (  # noqa: E402
    BooleanGNN,
    calculate_logic_loss,
    soft_and,
    soft_not,
    soft_or,
)


SPLIT_SEED = 42  # the outer 80/20 cell-line split used by every experiment


def default_train_ids(common_models):
    """Training cell lines of the standard outer split. Identical membership to
    train_test_split(pyg_data_list, test_size=0.2, random_state=SPLIT_SEED) in
    the experiment scripts, since pyg_data_list is built in common_models order."""
    train_ids, _ = train_test_split(common_models, test_size=0.2, random_state=SPLIT_SEED)
    return train_ids


def selected_lambda(scale="11node"):
    """Lambda chosen by the validation-only selection script (item_E) at the given
    scale ("11node" or "scaleup"). Experiment scripts read it from here rather
    than hardcoding it, so they always run at the selected value."""
    import json
    path = Path(__file__).resolve().parent / "results" / f"item_E_lambda_selection_{scale}.json"
    if not path.exists():
        raise FileNotFoundError(f"Run item_E_lambda_selection_{scale}.py first ({path} missing)")
    return float(json.load(open(path))["selected_lambda"])


def load_data_fixed(pkl_path=None, fit_ids=None):
    """Builds the 11-node dataset.

    Returns (pyg_data_list, node_names, num_drugs, common_models);
    common_models lets downstream scripts (LOTO, CRISPR) join on cell line / tissue metadata without recomputing anything.

    Expression standardization and drug-response imputation are fit on
    `fit_ids` only (default: the training partition of the standard outer
    split), so no held-out cell line contributes to either. LOTO passes the
    non-held-out cell lines of each fold.
    """
    pkl_path = pkl_path or (REPO_ROOT / "data" / "aligned_data.pkl")
    with open(pkl_path, "rb") as f:
        data = pickle.load(f)

    X_df = data["X"].fillna(0)
    A = data["A"]
    node_names = data["node_names"]
    drug_resp = data["drug_response"]

    edge_index = torch.tensor(np.array(np.nonzero(A)), dtype=torch.long)

    pivot = drug_resp.pivot_table(index="ModelID", columns="DRUG_NAME", values="LN_IC50")
    common_models = sorted(list(set(X_df.index) & set(pivot.index)))
    if fit_ids is None:
        fit_ids = default_train_ids(common_models)
    fit_ids = list(fit_ids)

    train_pivot = pivot.loc[fit_ids]
    pivot = pivot.fillna(train_pivot.mean())
    pivot = pivot.fillna(train_pivot.stack().mean())
    num_drugs = pivot.shape[1]

    expr_cols = [c for c in X_df.columns if "_expr" in c]
    scaler = StandardScaler().fit(X_df.loc[fit_ids, expr_cols])
    X_expr_scaled = pd.DataFrame(
        scaler.transform(X_df[expr_cols]), index=X_df.index, columns=expr_cols
    )

    pyg_data_list = []
    for model_id in common_models:
        x = torch.zeros((11, 2))
        for i, name in enumerate(node_names):
            if f"{name}_mut" in X_df.columns:
                x[i, 0] = X_df.loc[model_id, f"{name}_mut"]
            if f"{name}_expr" in X_expr_scaled.columns:
                x[i, 1] = X_expr_scaled.loc[model_id, f"{name}_expr"]

            if name == "RAS":
                ras_mut = any(
                    X_df.loc[model_id, f"{g}_mut"] > 0 for g in ["KRAS", "NRAS", "HRAS"]
                )
                x[i, 0] = 1.0 if ras_mut else 0.0
                # RAS expression: mean of KRAS/NRAS/HRAS expression.
                ras_expr_vals = [
                    X_expr_scaled.loc[model_id, f"{g}_expr"]
                    for g in ["KRAS", "NRAS", "HRAS"]
                    if f"{g}_expr" in X_expr_scaled.columns
                ]
                x[i, 1] = float(np.mean(ras_expr_vals)) if ras_expr_vals else 0.0
            if name == "TP53":
                # TP53 uses its own [mut, expr], set above like every other node.
                pass

        target = torch.tensor(pivot.loc[model_id].values, dtype=torch.float)
        d = Data(x=x, edge_index=edge_index, y=target)
        d.model_id = model_id
        pyg_data_list.append(d)

    return pyg_data_list, node_names, num_drugs, common_models


__all__ = [
    "BooleanGNN",
    "calculate_logic_loss",
    "soft_and",
    "soft_or",
    "soft_not",
    "load_data_fixed",
    "default_train_ids",
    "selected_lambda",
    "REPO_ROOT",
]
