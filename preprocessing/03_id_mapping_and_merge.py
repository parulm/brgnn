"""
Step 3 & 4: Build COSMIC_ID → ModelID mapping and merge datasets.

DepMap 24Q4 uses Model.csv (formerly sample_info.csv).
- Model.csv has columns: ModelID (ACH-XXXXXX) + OncotreeCode + ... + COSMICID
- GDSC2 uses COSMIC_ID (integer) as cell line ID
"""

import sys
import json
import time
import numpy as np
import pandas as pd
from pathlib import Path

np.random.seed(42)

SESSION_DIR = Path(__file__).resolve().parent.parent  # repository root; data are written to <repo>/data
DATA_DIR    = SESSION_DIR / "data"
RES_DIR     = SESSION_DIR / "results"
RES_DIR.mkdir(exist_ok=True)


# ─────────────────────────────────────────────────────────────────────────────
# Step 3: Load metadata and inspect columns
# ─────────────────────────────────────────────────────────────────────────────
print("=" * 60)
print("STEP 3a: Inspecting DepMap Model.csv (metadata)")
print("=" * 60)

model_path = DATA_DIR / "Model.csv"
model_df = pd.read_csv(model_path)
print(f"  Shape: {model_df.shape}")
print(f"  Columns ({len(model_df.columns)}): {list(model_df.columns)}")

# Find the COSMIC ID column (various naming conventions)
cosmic_col = None
for col in model_df.columns:
    if "cosmic" in col.lower():
        cosmic_col = col
        print(f"  Found COSMIC column: '{cosmic_col}'")
        break

if cosmic_col is None:
    print("  WARNING: No COSMIC column found. Trying 'Sanger' or related columns...")
    for col in model_df.columns:
        if "sanger" in col.lower() or "id" in col.lower():
            print(f"    Candidate: {col} — sample values: {model_df[col].dropna().head(3).tolist()}")

# Preview key columns
print(f"\n  Sample ModelID values: {model_df['ModelID'].head(3).tolist()}")
if cosmic_col:
    print(f"  Sample {cosmic_col} values: {model_df[cosmic_col].dropna().head(5).tolist()}")
    n_with_cosmic = model_df[cosmic_col].notna().sum()
    print(f"  Cell lines with {cosmic_col}: {n_with_cosmic} / {len(model_df)}")

# Save full metadata
model_df.to_csv(DATA_DIR / "depmap_metadata.csv", index=False)
print(f"\n  Saved: data/depmap_metadata.csv")


# ─────────────────────────────────────────────────────────────────────────────
# Step 3b: Build COSMIC_ID → ModelID mapping dictionary
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("STEP 3b: Building COSMIC_ID → ModelID mapping")
print("=" * 60)

if cosmic_col is None:
    print("ERROR: Cannot build mapping - no COSMIC ID column found in Model.csv")
    sys.exit(1)

# Extract mapping (drop NAs, convert COSMIC_ID to int if possible)
mapping_df = model_df[["ModelID", cosmic_col, "CellLineName", "OncotreeLineage"]].dropna(subset=[cosmic_col])

# Ensure COSMIC_ID is stored as integer
try:
    mapping_df = mapping_df.copy()
    mapping_df[cosmic_col] = mapping_df[cosmic_col].astype(float).astype(int)
    print(f"  Converted {cosmic_col} to integer")
except Exception as e:
    print(f"  Note: Could not convert to int: {e}")

print(f"  Mapping entries: {len(mapping_df)}")

# Build dict: COSMIC_ID (int) → ModelID (str)
cosmic_to_modelid = dict(zip(mapping_df[cosmic_col].astype(int), mapping_df["ModelID"]))
# Also build reverse: ModelID → COSMIC_ID
modelid_to_cosmic = {v: k for k, v in cosmic_to_modelid.items()}

# Save mapping as JSON
mapping_json = {str(k): v for k, v in cosmic_to_modelid.items()}
with open(DATA_DIR / "cosmic_to_modelid_map.json", "w") as f:
    json.dump(mapping_json, f, indent=2)
print(f"  Saved: data/cosmic_to_modelid_map.json ({len(cosmic_to_modelid)} entries)")

# Save mapping as CSV for inspection
mapping_df.rename(columns={cosmic_col: "COSMIC_ID"}).to_csv(
    DATA_DIR / "cosmic_modelid_mapping.csv", index=False
)
print(f"  Saved: data/cosmic_modelid_mapping.csv")

# Check coverage against GDSC2
print("\n" + "=" * 60)
print("STEP 3c: Checking mapping coverage against GDSC2")
print("=" * 60)

gdsc2_df = pd.read_csv(DATA_DIR / "gdsc2_drug_response.csv")
gdsc2_cosmic_ids = set(gdsc2_df["COSMIC_ID"].dropna().astype(int).unique())
mapped_ids = set(cosmic_to_modelid.keys())
overlap = gdsc2_cosmic_ids & mapped_ids

print(f"  GDSC2 unique COSMIC_IDs: {len(gdsc2_cosmic_ids)}")
print(f"  DepMap mapping entries: {len(mapped_ids)}")
print(f"  Overlapping IDs: {len(overlap)}")
print(f"  Coverage: {100 * len(overlap) / len(gdsc2_cosmic_ids):.1f}% of GDSC2 cell lines mapped")

# GDSC2 has a SANGER_MODEL_ID column - check if it matches ModelID
if "SANGER_MODEL_ID" in gdsc2_df.columns:
    gdsc2_sanger = set(gdsc2_df["SANGER_MODEL_ID"].dropna().unique())
    depmap_model_ids = set(model_df["ModelID"].dropna().unique())
    direct_overlap = gdsc2_sanger & depmap_model_ids
    print(f"\n  GDSC2 SANGER_MODEL_ID vs DepMap ModelID direct overlap: {len(direct_overlap)}")
    print(f"  (This is a direct join key - checking if available)")


# ─────────────────────────────────────────────────────────────────────────────
# Step 4a: Add ModelID to GDSC2 and save
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("STEP 4a: Adding ModelID to GDSC2 drug response data")
print("=" * 60)

gdsc2_df["COSMIC_ID_int"] = gdsc2_df["COSMIC_ID"].astype(float).astype("Int64")
gdsc2_df["ModelID"] = gdsc2_df["COSMIC_ID_int"].map(cosmic_to_modelid)

# Also try direct join via SANGER_MODEL_ID if available
if "SANGER_MODEL_ID" in gdsc2_df.columns:
    # Use SANGER_MODEL_ID where ModelID from COSMIC mapping is missing
    null_mask = gdsc2_df["ModelID"].isna()
    sanger_fill = gdsc2_df.loc[null_mask, "SANGER_MODEL_ID"].map(
        lambda x: x if x in depmap_model_ids else np.nan
    )
    gdsc2_df.loc[null_mask, "ModelID"] = sanger_fill
    print(f"  Additional fills via SANGER_MODEL_ID: {sanger_fill.notna().sum()}")

mapped_rows = gdsc2_df["ModelID"].notna().sum()
total_rows  = len(gdsc2_df)
print(f"  Rows with ModelID: {mapped_rows} / {total_rows} ({100*mapped_rows/total_rows:.1f}%)")
print(f"  Unique cell lines with ModelID: {gdsc2_df.dropna(subset=['ModelID'])['ModelID'].nunique()}")

gdsc2_df.to_csv(DATA_DIR / "gdsc2_with_modelid.csv", index=False)
print(f"  Saved: data/gdsc2_with_modelid.csv")


# ─────────────────────────────────────────────────────────────────────────────
# Step 4b: Merge with Gene Expression
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("STEP 4b: Merging GDSC2 with Gene Expression")
print("=" * 60)

expr_path = DATA_DIR / "OmicsExpressionProteinCodingGenesTPMLogp1.csv"
print("  Loading gene expression data (this may take a moment)...")
t0 = time.time()
# This is a large matrix: rows=cell lines, cols=genes
# Read index column first to check structure
expr_header = pd.read_csv(expr_path, nrows=2, index_col=0)
print(f"  Expression preview shape: {expr_header.shape}")
print(f"  Expression index name: {expr_header.index.name}")
print(f"  First index values: {expr_header.index.tolist()}")
print(f"  First 3 gene columns: {list(expr_header.columns[:3])}")
print(f"  Elapsed: {time.time()-t0:.1f}s")

# Load the full matrix
print("  Loading full expression matrix...")
t1 = time.time()
expr_df = pd.read_csv(expr_path, index_col=0)
print(f"  Loaded: {expr_df.shape} (rows=cell lines, cols=genes)")
print(f"  Time: {time.time()-t1:.1f}s")

# The index should be ModelID (ACH-XXXXXX)
if expr_df.index[0].startswith("ACH-"):
    print("  Index is ModelID (ACH-format) — good.")
    expr_df.index.name = "ModelID"
else:
    print(f"  WARNING: Index format unexpected: {expr_df.index[0]}")

# Get GDSC2 rows that have ModelID
gdsc2_mapped = gdsc2_df.dropna(subset=["ModelID"]).copy()

# Which cell lines are in both GDSC2 and expression?
common_cell_lines = set(gdsc2_mapped["ModelID"].unique()) & set(expr_df.index)
print(f"\n  Cell lines with drug response data and expression: {len(common_cell_lines)}")

# Aggregate drug response: pivot to (cell_line, drug) matrix with LN_IC50 values
print("  Creating LN_IC50 pivot matrix...")
pivot_ic50 = (
    gdsc2_mapped
    .dropna(subset=["LN_IC50"])
    .pivot_table(index="ModelID", columns="DRUG_NAME", values="LN_IC50", aggfunc="mean")
)
print(f"  Pivot shape (cell lines x drugs): {pivot_ic50.shape}")

# Filter expression to common cell lines
expr_common = expr_df.loc[expr_df.index.isin(common_cell_lines)]
ic50_common = pivot_ic50.loc[pivot_ic50.index.isin(common_cell_lines)]

# Align indices
common_idx = sorted(set(expr_common.index) & set(ic50_common.index))
expr_aligned = expr_common.loc[common_idx]
ic50_aligned = ic50_common.loc[common_idx]

print(f"  Aligned expression: {expr_aligned.shape}")
print(f"  Aligned LN_IC50 pivot: {ic50_aligned.shape}")

# Save the drug response pivot (long form + pivot)
ic50_aligned.to_csv(DATA_DIR / "gdsc2_ln_ic50_pivot_matched.csv")
print(f"  Saved: data/gdsc2_ln_ic50_pivot_matched.csv")

# For mergeability, also save the long-form GDSC2 filtered to matched cell lines
gdsc2_matched_long = gdsc2_mapped[gdsc2_mapped["ModelID"].isin(common_idx)].copy()
gdsc2_matched_long.to_csv(DATA_DIR / "gdsc2_matched_long.csv", index=False)
print(f"  Saved: data/gdsc2_matched_long.csv ({len(gdsc2_matched_long)} rows)")

# Save a sample merged frame (first 200 gene columns for size)
print("  Saving sample merged drug-expression frame (200 genes)...")
sample_genes = list(expr_aligned.columns[:200])
merged_expr_sample = ic50_aligned.join(expr_aligned[sample_genes], how="inner")
merged_expr_sample.to_csv(DATA_DIR / "merged_drug_expression_sample.csv")
print(f"  Saved: data/merged_drug_expression_sample.csv ({merged_expr_sample.shape})")

# For full merge reference, save metadata about what matched
expr_meta = pd.DataFrame({
    "ModelID": common_idx,
    "in_gdsc2": True,
    "in_expression": True,
})
expr_meta.to_csv(DATA_DIR / "matched_cell_lines_gdsc2_expression.csv", index=False)
print(f"  Saved: data/matched_cell_lines_gdsc2_expression.csv ({len(expr_meta)} cell lines)")


# ─────────────────────────────────────────────────────────────────────────────
# Step 4c: Merge with Mutations
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("STEP 4c: Merging GDSC2 with Mutation Data")
print("=" * 60)

mut_path = DATA_DIR / "OmicsSomaticMutationsMatrixDamaging.csv"
print("  Loading mutation matrix (binary)...")
t2 = time.time()
mut_df = pd.read_csv(mut_path, index_col=0)
print(f"  Loaded: {mut_df.shape} (rows=cell lines, cols=genes)")
print(f"  Time: {time.time()-t2:.1f}s")

if mut_df.index[0].startswith("ACH-"):
    mut_df.index.name = "ModelID"

# Common cell lines for mutation merge
common_mut = sorted(set(ic50_aligned.index) & set(mut_df.index))
print(f"  Cell lines with drug response + mutations: {len(common_mut)}")

mut_aligned = mut_df.loc[common_mut]
ic50_mut    = ic50_aligned.loc[ic50_aligned.index.isin(common_mut)]

# Save mutation-matched metadata
mut_meta = pd.DataFrame({"ModelID": common_mut, "in_gdsc2": True, "in_mutations": True})
mut_meta.to_csv(DATA_DIR / "matched_cell_lines_gdsc2_mutations.csv", index=False)
print(f"  Saved: data/matched_cell_lines_gdsc2_mutations.csv ({len(mut_meta)} cell lines)")

# Save a sample merged mutation frame
sample_mut_genes = list(mut_aligned.columns[:100])
merged_mut_sample = ic50_mut.join(mut_aligned[sample_mut_genes], how="inner")
merged_mut_sample.to_csv(DATA_DIR / "merged_drug_mutations_sample.csv")
print(f"  Saved: data/merged_drug_mutations_sample.csv ({merged_mut_sample.shape})")


print("\nID mapping and merge complete.")
