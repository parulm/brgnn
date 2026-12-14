"""
Step 1: Download GDSC2 drug response data and DepMap/CCLE data.

GDSC2 source: https://www.cancerrxgene.org/downloads/bulk_download (release 8.5)
DepMap source: https://figshare.com/articles/dataset/DepMap_24Q4_Public/27993248
"""

import os
import sys
import time
import json
import requests
import pandas as pd
from pathlib import Path

SESSION_DIR = Path(__file__).resolve().parent.parent  # repository root; data are written to <repo>/data
DATA_DIR = SESSION_DIR / "data"
DATA_DIR.mkdir(exist_ok=True)


def download_file(url, out_path, desc="", min_size_bytes=100):
    """Download a file with progress reporting, skip if already exists."""
    out_path = Path(out_path)
    if out_path.exists() and out_path.stat().st_size > min_size_bytes:
        print(f"  [SKIP] Already exists: {out_path.name} ({out_path.stat().st_size / 1e6:.1f} MB)")
        return True

    print(f"  Downloading {desc or out_path.name} ...")
    try:
        headers = {"User-Agent": "Mozilla/5.0 (compatible; scientific-research-bot/1.0)"}
        r = requests.get(url, stream=True, timeout=300, headers=headers, allow_redirects=True)
        r.raise_for_status()

        total = int(r.headers.get("content-length", 0))
        downloaded = 0
        start = time.time()
        last_print = start

        with open(out_path, "wb") as f:
            for chunk in r.iter_content(chunk_size=131072):  # 128KB chunks
                f.write(chunk)
                downloaded += len(chunk)
                now = time.time()
                if now - last_print >= 10 and downloaded > 0:
                    elapsed = now - start
                    speed = downloaded / elapsed / 1e6
                    if total > 0:
                        pct = 100 * downloaded / total
                        print(f"    {pct:.1f}% ({downloaded/1e6:.1f}/{total/1e6:.1f} MB) @ {speed:.1f} MB/s")
                    else:
                        print(f"    Downloaded {downloaded/1e6:.1f} MB @ {speed:.1f} MB/s")
                    last_print = now

        size = out_path.stat().st_size
        if size < min_size_bytes:
            print(f"  WARNING: {out_path.name} is suspiciously small ({size} bytes) - may be an error page")
            # Print first 500 bytes to check
            with open(out_path, 'rb') as f:
                preview = f.read(500)
            print(f"  Preview: {preview[:200]}")
            return False

        print(f"  Done: {out_path.name} ({size / 1e6:.1f} MB)")
        return True

    except Exception as e:
        print(f"  ERROR downloading {url}: {e}")
        if out_path.exists():
            out_path.unlink()
        return False


# ============================================================
# GDSC2 Drug Response Data (Release 8.5)
# ============================================================
print("=" * 60)
print("STEP 1a: Downloading GDSC2 Drug Response Data (Release 8.5)")
print("=" * 60)

gdsc2_xlsx = DATA_DIR / "GDSC2_fitted_dose_response_27Oct23.xlsx"
gdsc2_csv  = DATA_DIR / "gdsc2_drug_response.csv"

# Try GDSC2 from Sanger release 8.5
gdsc2_url = "https://cog.sanger.ac.uk/cancerrxgene/GDSC_release8.5/GDSC2_fitted_dose_response_27Oct23.xlsx"
gdsc2_ok = download_file(gdsc2_url, gdsc2_xlsx, "GDSC2 fitted dose-response (XLSX, release 8.5)", min_size_bytes=100_000)

if not gdsc2_ok:
    # Try GDSC1 as fallback to test connectivity
    fallback_url = "https://cog.sanger.ac.uk/cancerrxgene/GDSC_release8.5/GDSC1_fitted_dose_response_27Oct23.xlsx"
    print("  Trying GDSC1 as connectivity test...")
    download_file(fallback_url, DATA_DIR / "GDSC1_fitted_dose_response_27Oct23.xlsx", "GDSC1 (test)", min_size_bytes=100_000)

# Convert XLSX to CSV if needed
if gdsc2_xlsx.exists() and gdsc2_xlsx.stat().st_size > 100_000 and not (gdsc2_csv.exists() and gdsc2_csv.stat().st_size > 1000):
    print("  Converting GDSC2 XLSX -> CSV...")
    try:
        df = pd.read_excel(gdsc2_xlsx, engine="openpyxl")
        print(f"  Shape: {df.shape}, columns: {list(df.columns)}")
        df.to_csv(gdsc2_csv, index=False)
        print(f"  Saved: {gdsc2_csv} ({gdsc2_csv.stat().st_size / 1e6:.1f} MB)")
    except Exception as e:
        print(f"  ERROR converting: {e}")
elif gdsc2_csv.exists() and gdsc2_csv.stat().st_size > 1000:
    print(f"  [SKIP] CSV already exists ({gdsc2_csv.stat().st_size/1e6:.1f} MB)")


# ============================================================
# DepMap 24Q4 Data
# Figshare: https://figshare.com/articles/dataset/DepMap_24Q4_Public/27993248
# Note: In 24Q4, sample_info.csv is renamed to Model.csv
# ============================================================
print("\n" + "=" * 60)
print("STEP 1b: Downloading DepMap 24Q4 Data")
print("=" * 60)

DEPMAP_FILES = {
    "Model.csv": {
        "url": "https://ndownloader.figshare.com/files/51065297",
        "desc": "DepMap 24Q4 cell line metadata (Model.csv = former sample_info.csv)",
        "min_size": 50_000,
    },
    "OmicsExpressionProteinCodingGenesTPMLogp1.csv": {
        "url": "https://ndownloader.figshare.com/files/51065489",
        "desc": "CCLE gene expression (TPM log1p, protein-coding genes)",
        "min_size": 50_000_000,  # ~200MB+
    },
    "OmicsSomaticMutationsMatrixDamaging.csv": {
        "url": "https://ndownloader.figshare.com/files/51065747",
        "desc": "CCLE damaging somatic mutations (binary matrix)",
        "min_size": 5_000_000,
    },
}

download_status = {}
for filename, info in DEPMAP_FILES.items():
    out_path = DATA_DIR / filename
    ok = download_file(
        info["url"],
        out_path,
        info["desc"],
        min_size_bytes=info["min_size"]
    )
    download_status[filename] = ok


# ============================================================
# Summary
# ============================================================
print("\n" + "=" * 60)
print("Download Summary")
print("=" * 60)

all_files = {
    "gdsc2_drug_response.csv": gdsc2_csv,
}
for f in DEPMAP_FILES:
    all_files[f] = DATA_DIR / f

for fname, fpath in all_files.items():
    fpath = Path(fpath)
    if fpath.exists() and fpath.stat().st_size > 100:
        icon = "✓"
        size = f"{fpath.stat().st_size/1e6:.1f} MB"
    else:
        icon = "✗"
        size = "missing or empty"
    print(f"  {icon} {fname}: {size}")

print("\nDone.")
