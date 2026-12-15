"""Training data for the compressing network (CollapseNet).

For every training mesh and several QEM starting ratios, the QEM mesh is
simplified greedily with the ORACLE cost (true change of the Chamfer distance /
normal term against the original, meshnet/costs.py) down to `--keep` of its
faces. Every intermediate state is stored with the oracle costs and validity of
all (edge, option) pairs - the network learns to predict these costs.

Output: data/collapse/<name>__<ratio>.pt  (list of states)
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch

from meshnet.collapse import CollapseMesh, apply_round
from meshnet.costs import OracleCost
from meshnet.data import load_pair, ratio_tag, split_names

LAMBDA_N = 0.02           # weight of the normal term in the greedy order


def run(pair, ratio: float, keep: float, n_oracle: int, max_frac: float, seed: int):
    dec = pair.decs[ratio_tag(ratio)]
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(pair.pts), n_oracle, replace=False)
    oc = OracleCost(pair.pts[idx], pair.nrm[idx], pair.pts)
    cm = CollapseMesh.from_trimesh(dec)
    target = max(8, int(keep * cm.n_faces))
    states = []
    for _ in range(80):
        if cm.n_faces <= target:
            break
        edges = cm.edges()
        cd, nc, valid = oc(cm, edges)
        mesh, remap = cm.compact()
        states.append(dict(v=np.asarray(mesh.vertices, np.float32),
                           f=np.asarray(mesh.faces, np.int64),
                           edges=remap[edges], cd=cd.astype(np.float32),
                           nc=nc.astype(np.float32), valid=valid,
                           faces0=len(dec.faces)))
        if apply_round(cm, edges, cd + LAMBDA_N * nc, valid, cm.n_faces - target, max_frac) == 0:
            break
    return states


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--processed", default="data/processed")
    ap.add_argument("--out", default="data/collapse")
    ap.add_argument("--split", default="final", choices=["final", "dev"])
    ap.add_argument("--ratios", default="0.05,0.075,0.10,0.15,0.20")
    ap.add_argument("--keep", type=float, default=0.25)
    ap.add_argument("--n-oracle", type=int, default=8192)
    ap.add_argument("--max-frac", type=float, default=0.15)
    ap.add_argument("--names", default=None, help="comma separated subset (default: train split)")
    args = ap.parse_args()

    names = args.names.split(",") if args.names else split_names(args.processed, args.split)[0]
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    ratios = [float(r) for r in args.ratios.split(",")]
    t0 = time.perf_counter()
    total = 0
    for i, name in enumerate(names):
        pair = load_pair(args.processed, name)
        for j, r in enumerate(ratios):
            path = out / f"{name}__{ratio_tag(r)}.pt"
            if path.exists():
                continue
            s = time.perf_counter()
            states = run(pair, r, args.keep, args.n_oracle, args.max_frac, seed=1000 * i + j)
            torch.save(dict(name=name, ratio=r, states=states), path)
            total += len(states)
            print(f"[{i + 1}/{len(names)}] {name} r={r:.3f} F0={pair.decs[ratio_tag(r)].faces.shape[0]:5d} "
                  f"states={len(states):2d} {time.perf_counter() - s:5.1f}s "
                  f"(total {time.perf_counter() - t0:6.0f}s)", flush=True)
    print(f"done: {total} new states")


if __name__ == "__main__":
    main()
