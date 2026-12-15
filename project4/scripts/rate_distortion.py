"""Additional experiments on the test meshes:

1. rate-distortion: QEM vs QEM + network for every decimation ratio
   (results/rate_distortion.csv),
2. precision of the stored coordinates: the .off file written with fewer decimal
   digits (results/quantization.csv). The mesh is read back from the written bytes,
   so the metrics include the quantization error.
"""

import argparse
from pathlib import Path

import pandas as pd
import torch
from tqdm import tqdm

from meshnet.compress import load_model, refine
from meshnet.data import MAIN_RATIO, load_pair, load_split, ratio_tag
from meshnet.mesh_ops import all_metrics, load_off_bytes, off_bytes


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data/processed")
    ap.add_argument("--out", default="results")
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--digits", default="10,6,5,4,3")
    args = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model, cfg = load_model(args.checkpoint, dev)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)

    rd, qz = [], []
    for name in tqdm(load_split(args.data)["test"]):
        pair = load_pair(args.data, name)
        for tag, qem in pair.decs.items():
            net = refine(model, qem, pair.pts, pair.nrm, cfg["n_ctx"], dev)
            net_v = refine(model, qem, pair.pts, pair.nrm, cfg["n_ctx"], dev,
                           verify_with=pair.orig)
            for method, mesh in (("QEM", qem), ("QEM + sieć", net),
                                 ("QEM + sieć + weryfikacja", net_v)):
                rd.append({"name": name, "ratio": float(tag), "method": method,
                           **all_metrics(pair.orig, mesh, num_samples=10000)})
            if tag != ratio_tag(MAIN_RATIO):
                continue
            for digits in map(int, args.digits.split(",")):
                for method, mesh in (("QEM", qem), ("QEM + sieć + weryfikacja", net_v)):
                    q = load_off_bytes(off_bytes(mesh, digits))
                    qz.append({"name": name, "digits": digits, "method": method,
                               **all_metrics(pair.orig, q, digits=digits)})
    rd = pd.DataFrame(rd); qz = pd.DataFrame(qz)
    rd.to_csv(out / "rate_distortion.csv", index=False)
    qz.to_csv(out / "quantization.csv", index=False)
    cols = ["F", "compression", "chamfer", "angle_rmse"]
    print(rd.groupby(["ratio", "method"])[cols].mean().to_string())
    print(qz.groupby(["digits", "method"])[cols].mean().to_string())


if __name__ == "__main__":
    main()
