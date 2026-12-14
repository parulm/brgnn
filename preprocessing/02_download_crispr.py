"""Downloads DepMap 24Q4 CRISPR gene effect scores (CRISPRGeneEffect.csv) into data/.
Run from the repository root.
"""
import requests
import time
from pathlib import Path

def download_file(url, out_path, desc="", min_size_bytes=100):
    out_path = Path(out_path)
    if out_path.exists() and out_path.stat().st_size > min_size_bytes:
        print(f"  [SKIP] Already exists: {out_path.name}")
        return True

    print(f"  Downloading {desc or out_path.name} ...")
    try:
        headers = {"User-Agent": "Mozilla/5.0"}
        r = requests.get(url, stream=True, timeout=300, headers=headers, allow_redirects=True)
        r.raise_for_status()

        total = int(r.headers.get("content-length", 0))
        downloaded = 0
        with open(out_path, "wb") as f:
            for chunk in r.iter_content(chunk_size=1024*1024):
                f.write(chunk)
                downloaded += len(chunk)
                if total > 0:
                    pct = 100 * downloaded / total
                    print(f"    Progress: {pct:.1f}%", end="\r")
        print(f"\n  Done: {out_path.name}")
        return True
    except Exception as e:
        print(f"  ERROR: {e}")
        if out_path.exists(): out_path.unlink()
        return False

if __name__ == "__main__":
    # DepMap 24Q4 Public (Figshare): CRISPRGeneEffect.csv
    url = "https://figshare.com/ndownloader/files/51546443"
    out = "data/CRISPRGeneEffect.csv"
    download_file(url, out, "DepMap 24Q4 CRISPR Gene Effect", min_size_bytes=100_000_000)
