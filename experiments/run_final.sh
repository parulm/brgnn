#!/bin/bash
# Runs every experiment in dependency order, writing to experiments/results/.
# Lambda is selected first at each scale (item_E_*), and every downstream script reads
# the selected value from that output. Four lanes run in parallel, 2 threads each.
# Each run's exit code and duration are appended to results/logs/status.txt.
cd "$(dirname "$0")"
LOGS=results/logs
mkdir -p "$LOGS"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONWARNINGS=ignore

run() {  # run <name> <script> [args...]
  local name=$1; shift
  local t0=$SECONDS
  python3 -I -u "$@" > "$LOGS/$name.log" 2>&1
  local rc=$?
  echo "$name rc=$rc $((SECONDS - t0))s" >> "$LOGS/status.txt"
  return $rc
}

wait_for_scaleup_lambda() {  # returns non-zero if the 2,000-node selection failed
  until [ -f results/item_E_lambda_selection_scaleup.json ]; do
    [ -f "$LOGS/scaleup.failed" ] && return 1
    sleep 20
  done
}

lam11() { python3 -I -c "import json; print(json.load(open('results/item_E_lambda_selection_11node.json'))['selected_lambda'])"; }

lane_11node() {
  run E11 item_E_lambda_selection_11node.py || return
  local lam; lam=$(lam11)
  run A_sel item_A_main_multiseed.py "$lam"
  run A_5.0 item_A_main_multiseed.py 5.0
  run C2_11 item_C2_topology_only_11node.py
  run D_sel item_D_activation_variance.py "$lam"
  run D_5.0 item_D_activation_variance.py 5.0
  run F11 item_F_crispr_11node.py
  run G item_G_drug_mechanism_correlation.py
  run G2 item_G2_drug_mechanism_residualized.py
  run H item_H_loto_fixed.py
  run I item_I_loto_equivalence_test.py
  run K item_K_perturbation_propagation.py
  run K2 item_K2_perturbation_with_gcn_control.py
  run M item_M_protein_abundance.py
  run N item_N_rppa_phospho.py
  run L item_L_per_rule_violations.py
  touch "$LOGS/lane_11node.done"
}

lane_scaleup_main() {
  run B item_B_leakage_safe_graph.py || { touch "$LOGS/scaleup.failed"; return; }
  touch "$LOGS/graph.done"
  run E_scaleup item_E_lambda_selection_scaleup.py || { touch "$LOGS/scaleup.failed"; return; }
  run BCFK item_BCFK_scaleup_full.py
  run C2_scaleup item_C2_topology_only_scaleup.py
  touch "$LOGS/lane_scaleup_main.done"
}

lane_crispr_a() {
  wait_for_scaleup_lambda || return
  run F2 item_F2_crispr_normalized.py
  run F4 item_F4_crispr_bottleneck_perturb.py
  touch "$LOGS/lane_crispr_a.done"
}

lane_crispr_b() {
  wait_for_scaleup_lambda || return
  run F3 item_F3_crispr_perdrug.py
  run F5 item_F5_crispr_gradient.py
  touch "$LOGS/lane_crispr_b.done"
}

lane_sweep() {
  wait_for_scaleup_lambda || return
  run J item_J_sensitivity_sweep.py
  touch "$LOGS/lane_sweep.done"
}

# ./run_final.sh            -> everything
# ./run_final.sh scaleup    -> only the 2,000-node suite
if [ "$1" != "scaleup" ]; then lane_11node & fi
lane_scaleup_main & lane_crispr_a & lane_crispr_b & lane_sweep &
wait
echo "ALL DONE" >> "$LOGS/status.txt"
