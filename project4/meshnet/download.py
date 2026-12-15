"""Download of ModelNet10_small (50 .off files, 10 classes x 5 models) from HuggingFace."""

from __future__ import annotations

import time
from pathlib import Path

import requests

REPO = "MichielBontenbal/ModelNet10_small"
API_URL = f"https://huggingface.co/api/datasets/{REPO}"
FILE_URL = f"https://huggingface.co/datasets/{REPO}/resolve/main/{{path}}"


def list_off_files() -> list[str]:
    resp = requests.get(API_URL, timeout=30)
    resp.raise_for_status()
    files = [s["rfilename"] for s in resp.json()["siblings"]]
    return sorted(f for f in files if f.endswith(".off"))


def download_dataset(out_dir: str | Path, retries: int = 3) -> list[Path]:
    out_dir = Path(out_dir)
    paths = []
    for rel in list_off_files():
        dst = out_dir / rel
        paths.append(dst)
        if dst.exists() and dst.stat().st_size > 0:
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        for attempt in range(retries):
            try:
                resp = requests.get(FILE_URL.format(path=rel), timeout=120)
                resp.raise_for_status()
                tmp = dst.with_suffix(".part")
                tmp.write_bytes(resp.content)
                tmp.rename(dst)
                print(f"  {rel} ({len(resp.content) / 1024:.0f} KiB)")
                break
            except requests.RequestException as e:
                if attempt == retries - 1:
                    raise
                print(f"  {rel}: {e}, retrying")
                time.sleep(2 ** attempt)
    return paths
