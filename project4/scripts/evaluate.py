"""Evaluation on the 10 test meshes (the last model of each class) at the 10% ratio.

Methods:
  QEM                - decimate_mesh(ratio=0.10) from the instructions (baseline)
  <label>=<ckpt>     - QEM + MeshRefineNet (one per --model)
  --verify           - additionally <label>_v: the network + encoder-side check
                       (best of QEM / iteration 1..T by the training objective)
  --direct           - QEM + per-mesh optimization of the vertices (reference,
                       same loss, no network, ~300 Adam steps per mesh)

Writes results/meshes/<method>/<name>.off, results/per_mesh.csv,
results/summary.csv and results/table.md (the table from the instructions).
"""

import argparse
import time
from pathlib import Path

import pandas as pd
import torch
from tqdm import tqdm

from meshnet.compress import load_model, optimize_direct, refine
from meshnet.data import MAIN_RATIO, load_pair, ratio_tag, split_names
from meshnet.mesh_ops import all_metrics, save_off


def fmt(x, nd):
    return f"{x:.{nd}f}".replace(".", ",")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data/processed")
    ap.add_argument("--out", default="results")
    ap.add_argument("--model", action="append", default=[],
                    help="label=path/to/checkpoint.pt[@iters] (repeatable); the optional "
                         "@iters overrides the number of refinement iterations")
    ap.add_argument("--main", default=None, help="label of the main network (table.md)")
    ap.add_argument("--direct", action="store_true")
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--split", choices=["final", "dev"], default="final",
                    help="final: the 10 test meshes, dev: the validation meshes")
    args = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    out = Path(args.out)

    models = {}
    for spec in args.model:
        label, ckpt = spec.split("=", 1)
        ckpt, _, it = ckpt.partition("@")
        model, cfg = load_model(ckpt, dev)
        models[label] = (model, cfg, int(it) if it else None)
    main_label = args.main or (next(iter(models)) if models else None)

    names = split_names(args.data, args.split)[1]
    tag = ratio_tag(MAIN_RATIO)
    rows = []
    for name in tqdm(names):
        pair = load_pair(args.data, name)
        qem = pair.decs[tag]
        results = {"QEM": (qem, 0.0)}
        choices = {}
        for label, (model, cfg, iters) in models.items():
            s = time.perf_counter()
            results[label] = (refine(model, qem, pair.pts, pair.nrm, cfg["n_ctx"], dev,
                                     iters=iters),
                              time.perf_counter() - s)
            if args.verify:
                s = time.perf_counter()
                mesh, choices[label + "_v"] = refine(
                    model, qem, pair.pts, pair.nrm, cfg["n_ctx"], dev, iters=iters,
                    verify_with=pair.orig, return_choice=True)
                results[label + "_v"] = (mesh, time.perf_counter() - s)
        if args.direct:
            s = time.perf_counter()
            results["direct"] = (optimize_direct(qem, pair.orig, pair.pts, pair.nrm, device=dev),
                                 time.perf_counter() - s)
        for method, (mesh, t) in results.items():
            save_off(mesh, out / "meshes" / method / f"{name}.off")
            rows.append({"name": name, "method": method, "time_s": t,
                         "chosen_iter": choices.get(method, -1),
                         **all_metrics(pair.orig, mesh)})
        save_off(pair.orig, out / "meshes" / "original" / f"{name}.off")

    df = pd.DataFrame(rows)
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "per_mesh.csv", index=False)
    cols = ["compression", "chamfer", "chamfer_sq", "hausdorff", "angle_rmse",
            "angle_mean", "time_s"]
    summary = df.groupby("method", sort=False)[cols].agg(["mean", "median"])
    summary.columns = [f"{a}_{b}" for a, b in summary.columns]
    summary.to_csv(out / "summary.csv")
    print(summary[[c for c in summary.columns if c.endswith("_mean")]].to_string())

    # the table from the instructions: one row per (test mesh, method)
    shown = ["QEM"] + ([main_label] if main_label else []) \
        + ([main_label + "_v"] if main_label and args.verify else []) \
        + (["direct"] if args.direct else [])
    desc = {"QEM": "decimate_mesh 10%", main_label: "sieć", f"{main_label}_v": "sieć + weryfikacja",
            "direct": "optymalizacja"}
    lines = ["| Siatka | St. kompresji | Chamfer | Kątowe RMSE [°] |", "|---|---|---|---|"]
    for name in names:
        for m in shown:
            r = df[(df.name == name) & (df.method == m)].iloc[0]
            lines.append(f"| {name} ({desc[m]}) | {fmt(r.compression, 2)} | "
                         f"{fmt(r.chamfer, 4)} | {fmt(r.angle_rmse, 2)} |")
    lines.append("| | | | |")
    for m in shown:
        r = df[df.method == m][["compression", "chamfer", "angle_rmse"]].mean()
        lines.append(f"| **średnia ({desc[m]})** | {fmt(r.compression, 2)} | "
                     f"{fmt(r.chamfer, 4)} | {fmt(r.angle_rmse, 2)} |")
    (out / "table.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
