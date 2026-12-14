# BR-GNN: Boolean-Regularized Graph Neural Networks for drug response prediction

Code for the paper *"Embedding Boolean signaling logic in graph neural networks for cancer drug response prediction"* (P. Maheshwari).

BR-GNN is a graph convolutional network in which every node passes through a scalar sigmoid "logic bottleneck", and the drug-response regressor sees only these node states. Training adds a differentiable logic loss (product T-norm relaxation) that penalizes violations of expert-curated Boolean rules for the MAPK and apoptosis pathways. This repository contains the code to reproduce every result in the paper, from the public source data to the reported tables, figures and Supplementary Information.

No data are included. All inputs are public releases, listed below.

## Repository layout

```
model_11node.py        BR-GNN for the 11-node network: T-norms, logic loss, model
model_scaleup.py       BR-GNN for the 2,000-node co-expression graph
mutation_features.py   per-gene mutation flag (hotspot OR damaging)
preprocessing/         download and assemble the input data
experiments/           one script per analysis; results/ holds the outputs reported in the paper
vis/                   Figures 2 and 3
Suppl_Info/            supplementary tables are written here
```

## Requirements

Python 3.14 and the packages in `requirements.txt` (the versions used for the paper):

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

All results were produced on CPU. With `OMP_NUM_THREADS=2` and `MKL_NUM_THREADS=2` (set by `experiments/run_final.sh`), the reported MSE values are reproduced exactly.

## 1. Data

All data go in `data/` at the repository root.

| File(s) | Source | How to obtain |
|---|---|---|
| `GDSC2_fitted_dose_response_27Oct23.xlsx` (converted to `gdsc2_drug_response.csv`) | GDSC2, release 8.5 ([cancerrxgene.org](https://www.cancerrxgene.org)) | `preprocessing/01_download_data.py` |
| `Model.csv`, `OmicsExpressionProteinCodingGenesTPMLogp1.csv`, `OmicsSomaticMutationsMatrixDamaging.csv` | DepMap 24Q4 Public ([doi:10.25452/figshare.plus.27993248.v1](https://doi.org/10.25452/figshare.plus.27993248.v1)) | `preprocessing/01_download_data.py` |
| `OmicsSomaticMutationsMatrixHotspot.csv` | DepMap 24Q4 Public (same record) | Downloaded manually from the DepMap 24Q4 record |
| `CRISPRGeneEffect.csv` | DepMap 24Q4 Public (same record) | `preprocessing/02_download_crispr.py` |
| `rppa/CCLE_RPPA_20181003.csv`, `rppa/CCLE_RPPA_Ab_info_20181226.csv` | CCLE 2019 reverse-phase protein array ([DepMap portal](https://depmap.org/portal/data_page)) | Downloaded manually |
| `proteomics/ccle_proteomics_anchor_genes_log2_by_modelid.csv` | CCLE mass-spectrometry proteomics (Nusinow et al. 2020), [cBioPortal](https://www.cbioportal.org) study `ccle_broad_2019`, profile `protein_quantification` | Downloaded manually (see below) |

**Proteomics file.** Downloaded manually from cBioPortal. Rows are DepMap `ModelID`s; columns are the genes BAX, BCL2, BRAF, CASP3, HRAS, KRAS, MAP2K1, MAP2K2, MAPK1, MAPK3, NRAS, RAF1 and TP53; values are log2 relative protein abundance as distributed by cBioPortal. It is used only by `experiments/item_M_protein_abundance.py`.

## 2. Preprocessing

Run from the repository root:

```bash
python3 preprocessing/01_download_data.py         # GDSC2 + DepMap metadata, expression, damaging mutations
python3 preprocessing/02_download_crispr.py       # DepMap CRISPR gene effect
python3 preprocessing/03_id_mapping_and_merge.py  # COSMIC_ID -> ModelID mapping; matched drug-response table
python3 preprocessing/04_build_subnetwork_data.py # data/aligned_data.pkl: 11-node features, rule edges, responses
```

## 3. Experiments

```bash
cd experiments
./run_final.sh
```

This runs every analysis in dependency order and writes JSON results to `experiments/results/`. The results reported in the paper are included there for reference; rerunning overwrites them. The regularization strength λ is first selected on a validation split at each scale (`item_E_*`); every downstream script reads the selected value from that output (λ = 0.2 for the 11-node model and 2.0 for the 2,000-node model).

| Script | Paper |
|---|---|
| `item_E_lambda_selection_11node.py`, `item_E_lambda_selection_scaleup.py` | λ selection (Methods; SI9) |
| `item_A_main_multiseed.py`, `item_C2_topology_only_11node.py` | 11-node test MSE and Logic Violation, with shuffled-rule and topology-only controls (Table 2; Figure 3A–B) |
| `item_L_per_rule_violations.py` | Rule-by-rule violations of the Standard GCN (Table 3) |
| `item_B_leakage_safe_graph.py` | 2,000-node graph, built from training cell lines only (gene list and edges in SI5, SI6b) |
| `item_BCFK_scaleup_full.py`, `item_C2_topology_only_scaleup.py` | 2,000-node results and controls (Table 4; Figure 3C) |
| `item_H_loto_fixed.py`, `item_I_loto_equivalence_test.py` | Leave-One-Tissue-Out and non-inferiority tests (Table 5; SI11) |
| `item_D_activation_variance.py` | Logic-state variance and saturation (SI10) |
| `item_J_sensitivity_sweep.py` | Sensitivity to graph construction (SI12) |
| `item_G*`, `item_K*`, `item_M*`, `item_N*`, `item_F*` | Comparisons with drug mechanism, in-silico perturbation, proteomics, RPPA and CRISPR data (Section 4.2; SI8) |

Supplementary tables (from `experiments/`):

```bash
python3 -I make_SI8_biological_validity.py
python3 -I make_SI9_to_SI12_supplementary_tables.py
```

Figures (from the repository root, after the experiments): `python3 vis/figure2_pathway.py` and `python3 vis/figure3_main_comparison.py`. Figure 1 is drawn in LaTeX.

### Test MSE on observed entries only (SI13)

Missing cell-line–drug responses (about 8% of entries) are imputed with training-set drug means, and the paper's test MSE is computed over the imputed-complete matrix. `item_O_observed_only_mse.py` regenerates each reported model with its experiment's own training function, checks that the reported MSE is reproduced exactly, and scores the same predictions on observed LN_IC50 entries only:

```bash
cd experiments
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
python3 -I item_O_observed_only_mse.py "$PWD" "$PWD/results/obs" 11node
python3 -I item_O_observed_only_mse.py "$PWD" "$PWD/results/obs" loto
python3 -I item_O_observed_only_mse.py "$PWD" "$PWD/results/obs" scale std br
python3 -I item_O_observed_only_mse.py "$PWD" "$PWD/results/obs" scale shuffled_rule random_anchor
python3 -I item_O_observed_only_mse.py "$PWD" "$PWD/results/obs" scale constrained_only unconstrained_only
python3 -I item_O_observed_only_mse.py "$PWD" "$PWD/results/obs" scale_topo
python3 -I make_SI13_observed_only_mse.py results ../Suppl_Info/SI13_observed_only_mse.csv
```

The 2,000-node jobs need `results/leakage_safe_graph.pkl`, which `item_B_leakage_safe_graph.py` writes.

## Citation

If you use this code, please cite the paper (citation to be added on publication).

## License

MIT (see `LICENSE`).
