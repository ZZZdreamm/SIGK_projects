"""Evaluation on the 10 test meshes (the last model of each class).

Methods (all start from decimate_mesh 10%, the script from the instructions):
  QEM          - decimate_mesh(ratio=0.10)                    (row 1 of the table)
  net          - QEM -> CollapseNet: further edge collapses while the Chamfer
                 distance and the normal term stay within (1 + budget) x QEM
  net+refine   - net -> MeshRefineNet (vertex positions; kept only if the Chamfer
                 distance drops and the normal term does not grow)   = OUR METHOD
  net+loop     - the budget is checked AFTER the refinement network, so the
                 compressing network may collapse more edges
  QEM2         - control: a second QEM pass on the QEM mesh, asked for the same
                 face count as `net` (QEM often cannot get there - its floor)
  length/quadric - (--heuristics) the same compressor and budget with costs that
                 need no learning: shortest edge / quadric error of the current mesh
  oracle       - (--oracle) the same compressor with the true costs instead of the
                 network (reference: what a perfect cost predictor would give)

--budgets b1,b2,... additionally runs `net` (and QEM at all ratios) for every
budget -> rate_distortion.csv.

Writes <out>/meshes/<method>/<name>.off, per_mesh.csv, summary.csv, table.md.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

from meshnet.collapse_net import (HeuristicCost, NetCost, OracleCostFn, Scorer, compress, load_collapse_net,
                                  refine_checked)
from meshnet.compress import load_model
from meshnet.data import MAIN_RATIO, RATIOS, load_pair, ratio_tag, split_names
from meshnet.mesh_ops import all_metrics, save_off

DESC = {"QEM": "decimate_mesh 10%", "net": "sieć kompresująca",
        "net+refine": "nasza sieć",
        "net+loop": "sieć kompresująca + korekta w pętli", "QEM2": "QEM 2. przebieg",
        "oracle": "wyrocznia", "length": "najkrótsza krawędź", "quadric": "kwadryki (QEM)"}


def fmt(x, nd):
    return f"{x:.{nd}f}".replace(".", ",")


def qem_to(mesh, faces):
    try:
        return mesh.simplify_quadric_decimation(face_count=int(faces))
    except Exception:
        return mesh


def write_table(df: pd.DataFrame, names, out: Path):
    """The table from the instructions: one row per (test mesh, method)."""
    shown = [m for m in ["QEM", "net+refine"] if m in set(df.method)]
    lines = ["| Siatka | St. kompresji | Chamfer | Kątowe RMSE [°] |", "|---|---|---|---|"]
    for name in names:
        for m in shown:
            r = df[(df.name == name) & (df.method == m)].iloc[0]
            lines.append(f"| {name} ({DESC[m]}) | {fmt(r.compression, 2)} | "
                         f"{fmt(r.chamfer, 4)} | {fmt(r.angle_rmse, 2)} |")
    lines.append("| | | | |")
    for m in shown:
        r = df[df.method == m][["compression", "chamfer", "angle_rmse"]].mean()
        lines.append(f"| **średnia ({DESC[m]})** | {fmt(r.compression, 2)} | "
                     f"{fmt(r.chamfer, 4)} | {fmt(r.angle_rmse, 2)} |")
    (out / "table.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data/processed")
    ap.add_argument("--out", default="results/compress")
    ap.add_argument("--checkpoint", default="runs/collapse/last.pt")
    ap.add_argument("--refine", default="runs/refine/last.pt",
                    help="MeshRefineNet checkpoint for net+refine ('' = skip)")
    ap.add_argument("--budget", type=float, default=0.1)
    ap.add_argument("--lam", type=float, default=None, help="default: from the checkpoint")
    ap.add_argument("--oracle", action="store_true")
    ap.add_argument("--heuristics", action="store_true")
    ap.add_argument("--budgets", default="", help="e.g. 0.05,0.1,0.2,0.4 (rate-distortion)")
    ap.add_argument("--split", choices=["final", "dev"], default="final")
    ap.add_argument("--table-only", action="store_true",
                    help="only rewrite table.md from an existing per_mesh.csv")
    args = ap.parse_args()
    dev = "cuda"
    out = Path(args.out)
    if args.table_only:
        df = pd.read_csv(out / "per_mesh.csv")
        write_table(df, list(dict.fromkeys(df.name)), out)
        return
    net, cfg = load_collapse_net(args.checkpoint, dev)
    lam = args.lam if args.lam is not None else cfg["lam"]
    ref = load_model(args.refine, dev) if args.refine else None

    names = split_names(args.data, args.split)[1]
    tag = ratio_tag(MAIN_RATIO)
    rows, rd = [], []
    for name in tqdm(names):
        pair = load_pair(args.data, name)
        qem = pair.decs[tag]
        scorer = Scorer(pair.orig, pair.pts, pair.nrm, device=dev)
        cost = NetCost(net, pair.pts, pair.nrm, lam, cfg["n_ctx"], dev)
        res = {"QEM": (qem, 0.0)}
        s = time.perf_counter()
        res["net"] = (compress(qem, cost, scorer, budget=args.budget), time.perf_counter() - s)
        post = None
        if ref is not None:
            post = lambda m: refine_checked(ref[0], ref[1]["n_ctx"], m, pair.pts, pair.nrm, scorer, dev)
            s = time.perf_counter()
            res["net+refine"] = (post(res["net"][0]), res["net"][1] + time.perf_counter() - s)
            s = time.perf_counter()
            res["net+loop"] = (compress(qem, cost, scorer, budget=args.budget, post=post),
                               time.perf_counter() - s)
        s = time.perf_counter()
        res["QEM2"] = (qem_to(qem, len(res["net"][0].faces)), time.perf_counter() - s)
        if args.heuristics:
            for kind in ["length", "quadric"]:
                s = time.perf_counter()
                res[kind] = (compress(qem, HeuristicCost(kind), scorer, budget=args.budget),
                             time.perf_counter() - s)
        if args.oracle:
            s = time.perf_counter()
            res["oracle"] = (compress(qem, OracleCostFn(pair.pts, pair.nrm, lam), scorer,
                                      budget=args.budget), time.perf_counter() - s)
        for method, (mesh, t) in res.items():
            save_off(mesh, out / "meshes" / method / f"{name}.off")
            rows.append({"name": name, "method": method, "time_s": t,
                         **all_metrics(pair.orig, mesh)})

        # rate-distortion: QEM at all ratios, the network at several budgets
        if args.budgets:
            for r in RATIOS:
                rd.append({"name": name, "method": "QEM", "param": r,
                           **all_metrics(pair.orig, pair.decs[ratio_tag(r)], num_samples=10000)})
            for b in [float(x) for x in args.budgets.split(",")]:
                m = compress(qem, cost, scorer, budget=b)
                rd.append({"name": name, "method": "net", "param": b,
                           **all_metrics(pair.orig, m, num_samples=10000)})
                if post is not None:
                    m = compress(qem, cost, scorer, budget=b, post=post)
                    rd.append({"name": name, "method": "net+loop", "param": b,
                               **all_metrics(pair.orig, m, num_samples=10000)})

    out.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(out / "per_mesh.csv", index=False)
    if rd:
        pd.DataFrame(rd).to_csv(out / "rate_distortion.csv", index=False)
    cols = ["F", "compression", "chamfer", "chamfer_sq", "hausdorff", "angle_rmse", "time_s"]
    summary = df.groupby("method", sort=False)[cols].agg(["mean", "median"])
    summary.columns = [f"{a}_{b}" for a, b in summary.columns]
    gm = df.groupby("method", sort=False)["compression"].apply(lambda x: float(np.exp(np.log(x).mean())))
    summary["compression_gmean"] = gm
    summary.to_csv(out / "summary.csv")
    print(summary[[c for c in summary.columns if c.endswith("_mean")]].to_string())

    write_table(df, names, out)


if __name__ == "__main__":
    main()
