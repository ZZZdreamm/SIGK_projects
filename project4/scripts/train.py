"""Trains MeshRefineNet.

--split final : train on all 40 training meshes (first 4 of each class), keep the
                last checkpoint; the test meshes are only *logged* (never used to
                select anything).
--split dev   : hyper-parameter search - train on the first 3 models of each class
                and validate on the 4th (the test meshes are not touched).
"""

import argparse
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.tensorboard import SummaryWriter

from meshnet.data import (MAIN_RATIO, augment, load_pair, random_augmentation, ratio_tag,
                          split_names, to_graph, triangles)
from meshnet.losses import LossWeights, refine_loss
from meshnet.models import MeshRefineNet


def parse():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", required=True)
    ap.add_argument("--data", default="data/processed")
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--split", choices=["final", "dev"], default="final")
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--accum", type=int, default=2, help="meshes per optimizer step")
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--dim", type=int, default=128)
    ap.add_argument("--layers", type=int, default=6)
    ap.add_argument("--k", type=int, default=32)
    ap.add_argument("--iters", type=int, default=3)
    ap.add_argument("--no-context", action="store_true",
                    help="decoder-only network: no access to the original surface")
    ap.add_argument("--grad-basis", action="store_true",
                    help="add the gradient of the normal term as input + basis vector")
    ap.add_argument("--ratios", default="all",
                    help="'all' or a comma separated list of decimation ratios to train on")
    ap.add_argument("--n-ctx", type=int, default=8192)
    ap.add_argument("--n-gt", type=int, default=2048,
                    help="samples per direction in the loss")
    ap.add_argument("--w-normal", type=float, default=0.3)
    ap.add_argument("--w-lap", type=float, default=1.0)
    ap.add_argument("--w-flip", type=float, default=1.0)
    ap.add_argument("--no-aug", action="store_true")
    ap.add_argument("--eval-every", type=int, default=250)
    ap.add_argument("--seed", type=int, default=0)
    return ap.parse_args()


@torch.no_grad()
def evaluate(model, pairs, dev, n_ctx, w):
    """Fast GPU metrics at the main ratio (fixed samples) - for monitoring only."""
    model.eval()
    gen = np.random.default_rng(123)
    out = {"chamfer": [], "normal": [], "chamfer_qem": [], "normal_qem": []}
    tag = ratio_tag(MAIN_RATIO)
    for p in pairs:
        g = to_graph(p.decs[tag], p.pts, p.nrm, n_ctx, gen).to(dev)
        idx = gen.choice(len(p.pts), 8192, replace=False)
        gp = torch.as_tensor(p.pts[idx], device=dev)
        gn = torch.as_tensor(p.nrm[idx], device=dev)
        gt = triangles(p.orig).to(dev)
        torch.manual_seed(0)
        x = model(g)[-1]
        _, logs = refine_loss(x, g, gp, gn, gt, w)
        torch.manual_seed(0)
        _, logs0 = refine_loss(g.v, g, gp, gn, gt, w)
        out["chamfer"].append(logs["chamfer"]); out["normal"].append(logs["normal"])
        out["chamfer_qem"].append(logs0["chamfer"]); out["normal_qem"].append(logs0["normal"])
    model.train()
    res = {k: float(np.mean(v)) for k, v in out.items()}
    # geometric mean of the per-mesh ratios network / QEM (< 1 = better than QEM)
    for k in ("chamfer", "normal"):
        res[f"{k}_ratio"] = float(np.exp(np.mean(np.log(np.array(out[k]) / np.array(out[f"{k}_qem"])))))
    return res


def main():
    args = parse()
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    run = Path(args.runs) / args.name
    run.mkdir(parents=True, exist_ok=True)
    (run / "config.json").write_text(json.dumps(vars(args), indent=2))

    train_names, eval_names = split_names(args.data, args.split)
    eval_label = "test" if args.split == "final" else "val"
    train_pairs = [load_pair(args.data, n) for n in train_names]
    eval_pairs = [load_pair(args.data, n) for n in eval_names]
    if args.ratios == "all":
        allowed = None
    else:
        allowed = {ratio_tag(float(r)) for r in args.ratios.split(",")}
    items = [(p, t) for p in train_pairs for t in p.decs if allowed is None or t in allowed]
    print(f"train meshes: {len(train_pairs)}, (mesh, ratio) items: {len(items)}, "
          f"{eval_label}: {eval_names}")

    model = MeshRefineNet(args.dim, args.layers, args.k, args.iters,
                          use_context=not args.no_context, grad_basis=args.grad_basis).to(dev)
    print(f"parameters: {sum(p.numel() for p in model.parameters()) / 1e6:.2f} M")
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    warm = 200
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(s, args.steps) / args.steps)))
    w = LossWeights(args.w_normal, args.w_lap, args.w_flip)
    writer = SummaryWriter(run / "tb")
    rng = np.random.default_rng(args.seed)
    history = []
    tri_cache = {}
    iter_w = [0.5 ** (args.iters - 1 - i) for i in range(args.iters)]  # deep supervision
    t0 = time.perf_counter()

    for step in range(1, args.steps + 1):
        logs_acc = {}
        for _ in range(args.accum):
            pair, tag = items[rng.integers(len(items))]
            g = to_graph(pair.decs[tag], pair.pts, pair.nrm, args.n_ctx, rng)
            idx = rng.choice(len(pair.pts), args.n_gt, replace=False)
            gp = torch.as_tensor(pair.pts[idx]); gn = torch.as_tensor(pair.nrm[idx])
            gt = tri_cache.setdefault(pair.name, triangles(pair.orig))
            if not args.no_aug:
                g, gp, gn, gt = augment(g, gp, gn, gt, random_augmentation(rng))
            g = g.to(dev); gp = gp.to(dev); gn = gn.to(dev); gt = gt.to(dev)
            outs = model(g)
            loss = 0
            for wi, x in zip(iter_w, outs):
                li, logs = refine_loss(x, g, gp, gn, gt, w, args.n_gt)
                loss = loss + wi * li
            (loss / (args.accum * sum(iter_w))).backward()
            for k, v in logs.items():
                logs_acc[k] = logs_acc.get(k, 0) + v / args.accum
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); opt.zero_grad(set_to_none=True); sched.step()
        for k, v in logs_acc.items():
            writer.add_scalar(f"train/{k}", v, step)

        if step % args.eval_every == 0 or step == args.steps:
            ev = evaluate(model, eval_pairs, dev, args.n_ctx, w)
            for k, v in ev.items():
                writer.add_scalar(f"{eval_label}/{k}", v, step)
            rec = {"step": step, "time_s": time.perf_counter() - t0, **{f"train_{k}": v for k, v in logs_acc.items()},
                   **{f"{eval_label}_{k}": v for k, v in ev.items()}}
            history.append(rec)
            print(f"[{step:5d}] {time.perf_counter() - t0:6.0f}s train cd {logs_acc['chamfer']:.4f} "
                  f"n {logs_acc['normal']:.3f} | {eval_label} cd {ev['chamfer']:.4f} "
                  f"(qem {ev['chamfer_qem']:.4f}, ratio {ev['chamfer_ratio']:.3f}) n {ev['normal']:.3f} "
                  f"(qem {ev['normal_qem']:.3f}, ratio {ev['normal_ratio']:.3f})",
                  flush=True)
            torch.save({"model": model.state_dict(), "config": vars(args), "step": step},
                       run / "last.pt")
            (run / "history.json").write_text(json.dumps(history, indent=1))
    writer.close()


if __name__ == "__main__":
    main()
