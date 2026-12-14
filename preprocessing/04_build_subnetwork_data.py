"""Builds data/aligned_data.pkl, the input to every 11-node experiment.

For the 11 network nodes (Table 1), collects per-cell-line mutation flags
(hotspot OR damaging; see mutation_features.py) and expression, the 11 x 11
adjacency matrix of rule edges, the Boolean rules, and the long-format GDSC2
LN_IC50 responses for the matched cell lines and the 30 retained drugs.
"""
import os
import pickle
import pandas as pd
import numpy as np
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # repository root (mutation_features.py)
from mutation_features import load_mutation_matrix  # noqa: E402

# --- Configuration ---
DATA_DIR = Path(__file__).resolve().parent.parent / "data"
OUTPUT_FILE = DATA_DIR / "aligned_data.pkl"

# File Paths
EXPR_PATH = DATA_DIR / "OmicsExpressionProteinCodingGenesTPMLogp1.csv"
DRUG_PATH = DATA_DIR / "gdsc2_matched_long.csv"
METADATA_PATH = DATA_DIR / "Model.csv"

def get_boolean_rules():
    """
    Returns a dictionary of Boolean rules for the MAPK and Apoptosis pathways.
    Symbols are aligned with standard gene names.
    """
    # Rules based on CellCollective (MAPK Cancer Cell Fate model)
    # format: {target: rule_string}
    rules = {
        "BRAF": "RAS & !MAPK1",
        "RAF1": "RAS & !MAPK1",
        "MAP2K1": "BRAF | RAF1",
        "MAP2K2": "BRAF | RAF1",
        "MAPK1": "MAP2K1 | MAP2K2",
        "MAPK3": "MAP2K1 | MAP2K2",
        "TP53": "DNA_Damage",  # not enforced: TP53 has no upstream node; its state comes from its own features
        "BCL2": "!TP53 & MAPK1",
        "BAX": "TP53",
        "CASP3": "BAX & !BCL2",
        "RAS": "KRAS | NRAS | HRAS"
    }
    return rules

def clean_gene_name(col):
    """Strips the Entrez ID from gene names like 'BRAF (673)'."""
    if '(' in col:
        return col.split('(')[0].strip()
    return col

def load_and_filter_data():
    print("Loading data...")
    
    # 1. Load Drug Response
    if not DRUG_PATH.exists():
        raise FileNotFoundError(f"Missing {DRUG_PATH}")
    drug_df = pd.read_csv(DRUG_PATH)
    
    # Filter for MAPK and Apoptosis pathways
    target_pathways = ["ERK MAPK signaling", "Apoptosis regulation", "p53 pathway"]
    drug_df = drug_df[drug_df["PATHWAY_NAME"].isin(target_pathways)]
    print(f"Filtered to {len(drug_df)} drug response entries across {drug_df['DRUG_NAME'].nunique()} drugs.")

    # 2. Load Mutations
    print("Loading mutations...")
    # Hotspot OR damaging (see mutation_features.py): the damaging matrix alone
    # misses activating oncogene mutations such as KRAS G12 and BRAF V600E.
    mut_df = load_mutation_matrix()
    
    # 3. Load Expression
    print("Loading expression...")
    if not EXPR_PATH.exists():
        raise FileNotFoundError(f"{EXPR_PATH} not found; run preprocessing/01_download_data.py first.")
    expr_df = pd.read_csv(EXPR_PATH, index_col=0)
    
    expr_df.columns = [clean_gene_name(c) for c in expr_df.columns]

    # 4. Define nodes needed for rules
    rules = get_boolean_rules()
    nodes = set(rules.keys())
    # Add dependencies
    dependencies = set(["KRAS", "NRAS", "HRAS", "DNA_Damage"]) 
    all_genes = list(nodes | dependencies)
    
    # 5. Align everything by ModelID
    common_models = set(drug_df["ModelID"]) & set(mut_df.index) & set(expr_df.index)
    print(f"Found {len(common_models)} common cell lines with all data types.")
    
    common_models = sorted(list(common_models))
    drug_df = drug_df[drug_df["ModelID"].isin(common_models)]
    mut_df = mut_df.loc[common_models]
    expr_df = expr_df.loc[common_models]
    
    # 6. Create Feature Matrix X
    # We combine mutations (binary) and expression (TPM)
    # (expression is standardized later, on training cell lines only; see experiments/common.py)
    X_mut = mut_df.reindex(columns=all_genes, fill_value=0)
    X_expr = expr_df.reindex(columns=all_genes, fill_value=0)
    
    # Constant DNA_Damage column; not used by the experiments (TP53 uses its own features).
    if "DNA_Damage" not in X_mut.columns:
        X_mut["DNA_Damage"] = 0 
    
    # Combine: suffix gene names to distinguish mut/expr
    X = pd.concat([X_mut.add_suffix("_mut"), X_expr.add_suffix("_expr")], axis=1)
    
    # 7. Create Adjacency Matrix A
    # Based on the rules, directed edges target -> source dependencies
    A_nodes = sorted(list(nodes))
    node_to_idx = {node: i for i, node in enumerate(A_nodes)}
    A = np.zeros((len(A_nodes), len(A_nodes)))
    
    for target, rule in rules.items():
        if target not in node_to_idx: continue
        t_idx = node_to_idx[target]
        for source in A_nodes:
            if source in rule and source != target:
                s_idx = node_to_idx[source]
                A[s_idx, t_idx] = 1 # Edge from source to target
                
    # 8. Output Aligned Data
    data_to_save = {
        "X": X,
        "A": A,
        "node_names": A_nodes,
        "rules": rules,
        "drug_response": drug_df,
        "metadata": common_models
    }
    
    with open(OUTPUT_FILE, "wb") as f:
        pickle.dump(data_to_save, f)
    
    print(f"\nSuccessfully saved logic-ready dataset to {OUTPUT_FILE}")
    print(f"Summary:")
    print(f" - Cell lines: {len(common_models)}")
    print(f" - Drugs: {drug_df['DRUG_NAME'].nunique()}")
    print(f" - Pathway Nodes: {len(A_nodes)}")
    print(f" - Features: {X.shape[1]}")

if __name__ == "__main__":
    try:
        load_and_filter_data()
    except Exception as e:
        print(f"Error during extraction: {e}")
        import traceback
        traceback.print_exc()
