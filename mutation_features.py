"""
Binary per-gene mutation features from DepMap 24Q4.

DepMap's OmicsSomaticMutationsMatrixDamaging.csv only flags loss-of-function
("damaging") mutations, so activating oncogene hotspots (KRAS G12/G13/Q61,
NRAS Q61, BRAF V600E, ...) are absent from it: KRAS is mutated in 0.0% of our
696 cell lines under that matrix vs. 15.7% under the hotspot matrix. A gene is
therefore marked mutated here if it carries either a hotspot or a damaging
mutation. Both matrices hold per-gene mutation counts (0/1/2); we binarize.
"""
from pathlib import Path

import pandas as pd

DATA_DIR = Path(__file__).resolve().parent / "data"
HOTSPOT_PATH = DATA_DIR / "OmicsSomaticMutationsMatrixHotspot.csv"
DAMAGING_PATH = DATA_DIR / "OmicsSomaticMutationsMatrixDamaging.csv"


def _load(path):
    df = pd.read_csv(path, index_col=0)
    df.columns = [c.split(" (")[0].strip() for c in df.columns]
    return df


def load_mutation_matrix():
    """Returns a binary (0/1) ModelID x gene DataFrame: hotspot OR damaging."""
    hotspot = _load(HOTSPOT_PATH)
    damaging = _load(DAMAGING_PATH)
    index = hotspot.index.union(damaging.index)
    columns = hotspot.columns.union(damaging.columns)
    hotspot = hotspot.reindex(index=index, columns=columns, fill_value=0).fillna(0)
    damaging = damaging.reindex(index=index, columns=columns, fill_value=0).fillna(0)
    return ((hotspot > 0) | (damaging > 0)).astype(float)
