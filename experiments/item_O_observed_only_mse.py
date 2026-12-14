"""Test MSE on observed drug-response entries only (SI13).

Regenerates each reported model with the experiment's own training function
(same code, seeds, split and thread count), checks that the reported test MSE is
reproduced exactly, then scores the same model's predictions against
experimentally observed LN_IC50 entries only (imputed entries excluded).

Usage: python3 -I item_O_observed_only_mse.py <experiments_dir> <out_dir> <job> [args]
  job = 11node                      -> Table 2 (std, br, shuffled_rule, topology-only; 5 seeds)
  job = loto                        -> Table 5 (5 tissues x std/br x 5 seeds)
  job = scale <cond> [<cond> ...]   -> Table 4 conditions from item_BCFK (3 seeds each)
  job = scale_topo                  -> Table 4 topology-only control (3 seeds)
"""
import json, pickle, sys, time
from pathlib import Path

EXP_DIR, OUT, JOB = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
ARGS = sys.argv[4:]
sys.path.insert(0, str(EXP_DIR))
OUT.mkdir(parents=True, exist_ok=True)

import numpy as np
import torch
import torch.nn.functional as F
from torch_geometric.loader import DataLoader

REPO = EXP_DIR.parent
with open(REPO / "data" / "aligned_data.pkl", "rb") as f:
    _al = pickle.load(f)
RAW = _al["drug_response"].pivot_table(index="ModelID", columns="DRUG_NAME", values="LN_IC50")  # NaN = not measured


def score(y_pred, data_list):
    """y_pred: [n, D] tensor for data_list (same order). Returns metrics dict."""
    ids = [d.model_id for d in data_list]
    y = torch.cat([d.y.view(1, -1) for d in data_list]).numpy().astype(np.float64)
    p = y_pred.numpy().astype(np.float64)
    raw = RAW.loc[ids].to_numpy(dtype=np.float64)
    obs = ~np.isnan(raw)
    # sanity: model targets equal the raw measurements wherever observed
    assert np.allclose(y[obs], raw[obs], atol=1e-4), "target/raw mismatch"
    se = (p - y) ** 2
    return {
        "mse_observed_only": float(se[obs].mean()),
        "mse_all_entries_pooled": float(se.mean()),
        "n_observed": int(obs.sum()), "n_total": int(obs.size),
    }


class Recorder:
    """Wraps a model class so the instance built inside an experiment's training function is kept."""
    def __init__(self, cls):
        self.cls, self.last = cls, None
        rec = self
        class Wrapped(cls):
            def __init__(self, *a, **k):
                super().__init__(*a, **k)
                rec.last = self
        self.Wrapped = Wrapped


def predict_11(model, data_list):
    model.eval()
    b = next(iter(DataLoader(data_list, batch_size=len(data_list))))
    with torch.no_grad():
        y_pred, _ = model(b.x, b.edge_index, b.batch)
    return y_pred


def predict_scale(model, regressor_idx, data_list):
    model.eval()
    b = next(iter(DataLoader(data_list, batch_size=len(data_list))))
    with torch.no_grad():
        h = model.node_activation(model.conv2(F.relu(model.conv1(b.x, b.edge_index)), b.edge_index)).view(-1, model.num_nodes)
        return model.regressor(h[:, regressor_idx]) if regressor_idx is not None else model.regressor(h)


def save(name, rows):
    with open(OUT / f"{name}.json", "w") as f:
        json.dump(rows, f, indent=1)


t0 = time.time()
rows = []

if JOB == "11node":
    sys.argv = [sys.argv[0], "0.2"]  # item_A reads lambda from argv at import
    from sklearn.model_selection import train_test_split
    import item_A_main_multiseed as A
    import item_C2_topology_only_11node as C2
    from common import load_data_fixed
    pubA = json.load(open(EXP_DIR / "results" / "item_A_main_multiseed_lambda0.2.json"))
    pubC = json.load(open(EXP_DIR / "results" / "item_C2_topology_only_11node.json"))
    data, nodes, nd, _ = load_data_fixed()
    tr, te = train_test_split(data, test_size=0.2, random_state=42)
    recA = Recorder(A.BooleanGNN); A.BooleanGNN = recA.Wrapped
    for seed in A.SEEDS:
        for cond in ["std", "br", "shuffled_rule"]:
            mse, _ = A.train_one(cond, seed, tr, te, nodes, nd, torch.device("cpu"))
            r = {"table": "3", "condition": cond, "seed": seed, "published_mse": pubA[cond]["mse_values"][seed],
                 "reproduced_mse": mse, **score(predict_11(recA.last, te), te)}
            rows.append(r); print(r, flush=True)
    # topology-only (random 17-edge graph, lambda = 0)
    rand_ei = C2.build_random_edge_index(len(nodes), data[0].edge_index.shape[1], C2.RANDOM_TOPOLOGY_SEED)
    tr_rt, te_rt = C2.make_random_topology_dataset(tr, rand_ei), C2.make_random_topology_dataset(te, rand_ei)
    recC = Recorder(C2.BooleanGNN); C2.BooleanGNN = recC.Wrapped
    for i, seed in enumerate(C2.SEEDS):
        mse, _ = C2.train_and_eval(seed, tr_rt, te_rt, nodes, nd, torch.device("cpu"))
        r = {"table": "3", "condition": "topology_only", "seed": seed, "published_mse": pubC["mse_values"][i],
             "reproduced_mse": mse, **score(predict_11(recC.last, te_rt), te_rt)}
        rows.append(r); print(r, flush=True)
    save("obs_11node", rows)

elif JOB == "loto":
    import pandas as pd
    import item_H_loto_fixed as H
    from common import load_data_fixed
    pub = json.load(open(EXP_DIR / "results" / "item_H_loto_fixed.json"))["tissues"]
    rec = Recorder(H.BooleanGNN); H.BooleanGNN = rec.Wrapped
    data, nodes, nd, _ = load_data_fixed()
    meta = pd.read_csv(REPO / "data" / "Model.csv")
    tmap = dict(zip(meta["ModelID"], meta["OncotreeLineage"]))
    for d in data:
        d.tissue = tmap.get(d.model_id, "Unknown")
    for tissue in H.HELD_OUT_TISSUES:
        fit_ids = [d.model_id for d in data if d.tissue != tissue]
        fold, _, _, _ = load_data_fixed(fit_ids=fit_ids)
        for d in fold:
            d.tissue = tmap.get(d.model_id, "Unknown")
        tr = [d for d in fold if d.tissue != tissue]
        te = [d for d in fold if d.tissue == tissue]
        for i, seed in enumerate(H.SEEDS):
            for cond in ["std", "br"]:
                mse, _, _ = H.train_and_eval(cond, seed, tr, te, nodes, nd)
                r = {"table": "5", "tissue": tissue, "condition": cond, "seed": seed,
                     "published_mse": pub[tissue][cond]["mse"]["values"][i], "reproduced_mse": mse,
                     **score(predict_11(rec.last, te), te)}
                rows.append(r); print(r, flush=True)
    save("obs_loto", rows)

elif JOB == "scale":
    import item_BCFK_scaleup_full as B
    from common_scaleup import load_leakage_safe_graph, load_drug_pivot, build_pyg_dataset
    pub = json.load(open(EXP_DIR / "results" / "item_BCFK_scaleup_full.json"))["conditions"]
    g = load_leakage_safe_graph(); pivot = load_drug_pivot(); nd = pivot.shape[1]
    genes, anchors = g["gene_names"], g["anchor_indices"]
    tr = build_pyg_dataset(g, g["train_models"], nd, pivot)
    te = build_pyg_dataset(g, g["test_models"], nd, pivot)
    for cond in ARGS:
        for i, seed in enumerate(B.SEEDS):
            model, ridx = B.train_one(cond, seed, tr, genes, anchors, nd)
            mse, _ = B.eval_model(model, ridx, te, genes, anchors, nd)
            r = {"table": "4", "condition": cond, "seed": seed, "published_mse": pub[cond]["mse_values"][i],
                 "reproduced_mse": mse, **score(predict_scale(model, ridx, te), te)}
            rows.append(r); print(f"[{time.time()-t0:.0f}s]", r, flush=True)
            save("obs_scale_" + "_".join(ARGS), rows)

elif JOB == "scale_topo":
    import item_C2_topology_only_scaleup as CS
    from common_scaleup import load_leakage_safe_graph, load_drug_pivot
    pub = json.load(open(EXP_DIR / "results" / "item_C2_topology_only_scaleup.json"))
    g = load_leakage_safe_graph(); pivot = load_drug_pivot(); nd = pivot.shape[1]
    genes, anchors = g["gene_names"], g["anchor_indices"]
    rand_ei = CS.build_random_edge_index(len(genes), g["edge_index"].shape[1], CS.RANDOM_TOPOLOGY_SEED)
    tr = CS.build_pyg_dataset_with_edges(g, g["train_models"], nd, pivot, rand_ei)
    te = CS.build_pyg_dataset_with_edges(g, g["test_models"], nd, pivot, rand_ei)
    rec = Recorder(CS.ScaledBooleanGNN); CS.ScaledBooleanGNN = rec.Wrapped
    for i, seed in enumerate(CS.SEEDS):
        mse, _ = CS.train_and_eval(seed, tr, te, genes, anchors, nd)
        r = {"table": "4", "condition": "topology_only", "seed": seed, "published_mse": pub["mse_values"][i],
             "reproduced_mse": mse, **score(predict_scale(rec.last, None, te), te)}
        rows.append(r); print(f"[{time.time()-t0:.0f}s]", r, flush=True)
        save("obs_scale_topo", rows)
else:
    raise SystemExit(f"unknown job {JOB}")

print(f"done in {time.time()-t0:.0f}s")
