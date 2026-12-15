"""Decimates every mesh with the script from the instructions and normalizes the
original with the same transform.

data/processed/<name>/
    orig.off          cleaned original, normalized like the 10% decimation
    dec_0.100.off     == output of decimate_mesh(ratio=0.10) (the baseline)
    dec_<r>.off       other ratios (rate-distortion curve, training augmentation),
                      expressed in the same frame as orig.off
    samples.npz       dense area-uniform samples of the original (+ face normals)
data/processed/split.json   train: first 4 models of each class, test: the last one
data/processed/stats.csv    face/vertex counts
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import trimesh
from tqdm import tqdm

from meshnet.data import MAIN_RATIO, RATIOS, make_split, ratio_tag
from meshnet.mesh_ops import apply_transform, decimate_mesh, load_clean, save_off


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", default="data/raw")
    ap.add_argument("--out", default="data/processed")
    ap.add_argument("--samples", type=int, default=100_000)
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    split = make_split(args.raw)
    (out / "split.json").write_text(json.dumps(split, indent=2))
    print(f"train: {len(split['train'])}, test: {len(split['test'])} -> {split['test']}")

    rows = []
    for path in tqdm(sorted(Path(args.raw).glob("*/*.off"))):
        name = path.stem
        d = out / name
        d.mkdir(exist_ok=True)
        # the baseline, exactly as in the instructions (+ the normalization used)
        dec_main, centroid, scale = decimate_mesh(
            path, None, ratio=MAIN_RATIO, normalize=True, return_transform=True)
        orig = apply_transform(load_clean(path), centroid, scale)
        save_off(orig, d / "orig.off")
        row = {"name": name, "split": "test" if name in split["test"] else "train",
               "orig_V": len(orig.vertices), "orig_F": len(orig.faces),
               "raw_bytes": path.stat().st_size}
        for r in RATIOS:
            if r == MAIN_RATIO:
                dec = dec_main
            else:
                try:
                    dec = decimate_mesh(path, None, ratio=r, normalize=False)
                except ValueError:   # target < 4 faces
                    continue
                dec = apply_transform(dec, centroid, scale)
            save_off(dec, d / f"dec_{ratio_tag(r)}.off")
            row[f"F_{ratio_tag(r)}"] = len(dec.faces)
        pts, fid = trimesh.sample.sample_surface(orig, args.samples, seed=0)
        np.savez_compressed(d / "samples.npz", pts=pts.astype(np.float32),
                            nrm=orig.face_normals[fid].astype(np.float32))
        rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(out / "stats.csv", index=False)
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
