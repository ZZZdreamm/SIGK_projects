"""Trains CollapseNet (the compressing network) to predict the oracle collapse
costs stored by scripts/make_collapse_data.py.

--split final : states of all 40 training meshes; the last checkpoint is kept.
--split dev   : train on the first 3 models of each class, validate on the 4th.
The test meshes are never used here.

Loss: L1 in symlog space on all valid (edge, option) pairs, separately for the
Chamfer and the normal cost; cheap collapses (those the greedy compressor will
actually choose) get a higher weight.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
import trimesh
from scipy.stats import spearmanr

from meshnet.collapse_net import SCALES, CollapseNet, symlog
from meshnet.data import load_pair, random_augmentation, split_names, to_graph


def parse():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", required=True)
    ap.add_argument("--data", default="data/processed")
    ap.add_argument("--states", default="data/collapse")
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--split", choices=["final", "dev"], default="final")
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--accum", type=int, default=2)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--dim", type=int, default=128)
    ap.add_argument("--layers", type=int, default=6)
    ap.add_argument("--k", type=int, default=32)
    ap.add_argument("--n-ctx", type=int, default=8192)
    ap.add_argument("--w-normal", type=float, default=0.5, help="weight of the normal-cost loss")
    ap.add_argument("--lam", type=float, default=0.02, help="normal weight in the combined cost")
    ap.add_argument("--no-aug", action="store_true")
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--seed", type=int, default=0)
    return ap.parse_args()


def rigid_augmentation(rng):
    """Rotation about z and mirror only: collapse costs are invariant to them."""
    A = random_augmentation(rng)
    # drop the anisotropic scale of random_augmentation (it changes distances)
    u, _, vt = np.linalg.svd(A)
    return u @ vt


def load_states(folder: Path, names: set[str]):
    out = []
    for p in sorted(folder.glob("*.pt")):
        d = torch.load(p, weights_only=False)
        if d["name"] in names:
            for s in d["states"]:
                s["name"] = d["name"]
                out.append(s)
    return out


def make_input(s, pair, n_ctx, rng, A=None, device="cuda"):
    mesh = trimesh.Trimesh(s["v"], s["f"], process=False)
    g = to_graph(mesh, pair.pts, pair.nrm, n_ctx, rng)
    if A is not None:
        At = torch.as_tensor(A, dtype=torch.float32)
        f = g.f if np.linalg.det(A) > 0 else g.f[:, [0, 2, 1]]
        g = type(g)(g.v @ At.T, f, g.edges, g.ctx_pts @ At.T, g.ctx_nrm @ At.T)
    g = g.to(device)
    e = torch.as_tensor(s["edges"], device=device)
    cd = torch.as_tensor(s["cd"], device=device)
    nc = torch.as_tensor(s["nc"], device=device)
    valid = torch.as_tensor(s["valid"], device=device)
    return g, e, cd, nc, valid


def loss_fn(pred, cd, nc, valid, w_normal):
    t_cd, t_nc = symlog(cd, SCALES[0]), symlog(nc, SCALES[1])
    # cheap collapses matter most: weight 1 + 2 * (rank among the cheapest 30%)
    with torch.no_grad():
        c = torch.where(valid, cd, torch.full_like(cd, float("inf")))
        thr = torch.quantile(c[valid], 0.3) if valid.any() else torch.tensor(0.0)
        w = torch.where(c <= thr, 3.0, 1.0) * valid
    l_cd = ((pred[..., 0] - t_cd).abs() * w).sum() / w.sum().clamp_min(1)
    l_nc = ((pred[..., 1] - t_nc).abs() * w).sum() / w.sum().clamp_min(1)
    return l_cd + w_normal * l_nc, l_cd.item(), l_nc.item()


@torch.no_grad()
def evaluate(net, states, pairs, n_ctx, lam, device):
    """Spearman correlation of predicted vs true combined cost and the 'regret':
    true cost of the 10% predicted-cheapest collapses / of the 10% truly cheapest."""
    net.eval()
    rng = np.random.default_rng(123)
    rho, regret, loss = [], [], []
    for s in states:
        g, e, cd, nc, valid = make_input(s, pairs[s["name"]], n_ctx, rng, None, device)
        pred = net(g, e)
        loss.append(loss_fn(pred, cd, nc, valid, 0.5)[0].item())
        p = CollapseNet.to_costs(pred, lam)[valid].cpu().numpy()
        t = (cd + lam * nc)[valid].cpu().numpy()
        if len(t) < 10:
            continue
        rho.append(spearmanr(p, t)[0])
        k = max(1, len(t) // 10)
        regret.append(np.sort(t[np.argsort(p)[:k]]).mean() - np.sort(t)[:k].mean())
    net.train()
    return dict(loss=float(np.mean(loss)), spearman=float(np.nanmean(rho)),
                regret=float(np.mean(regret)))


def main():
    args = parse()
    torch.manual_seed(args.seed); random.seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = "cuda"
    train_names, eval_names = split_names(args.data, args.split)
    folder = Path(args.states)
    train = load_states(folder, set(train_names))
    val = load_states(folder, set(eval_names)) if args.split == "dev" else []
    names = {s["name"] for s in train + val}
    pairs = {n: load_pair(args.data, n) for n in names}
    print(f"train states: {len(train)} ({len({s['name'] for s in train})} meshes), val states: {len(val)}")
    # validation: every 3rd state to keep it quick
    val = val[::3]

    net = CollapseNet(args.dim, args.layers, args.k).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=1e-4)
    warm = 200
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1, s / args.steps))))
    run = Path(args.runs) / args.name
    run.mkdir(parents=True, exist_ok=True)
    (run / "config.json").write_text(json.dumps(vars(args), indent=2))
    history, t0 = [], time.perf_counter()
    for step in range(1, args.steps + 1):
        opt.zero_grad()
        logs = []
        for _ in range(args.accum):
            s = train[rng.integers(len(train))]
            A = None if args.no_aug else rigid_augmentation(rng)
            g, e, cd, nc, valid = make_input(s, pairs[s["name"]], args.n_ctx, rng, A, device)
            loss, lc, ln = loss_fn(net(g, e), cd, nc, valid, args.w_normal)
            (loss / args.accum).backward()
            logs.append((loss.item(), lc, ln))
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step(); sched.step()
        if step % 50 == 0:
            m = np.mean(logs, 0)
            print(f"step {step:5d} loss {m[0]:.3f} (cd {m[1]:.3f}, n {m[2]:.3f}) "
                  f"lr {sched.get_last_lr()[0]:.1e} {time.perf_counter() - t0:6.0f}s", flush=True)
        if step % args.eval_every == 0 or step == args.steps:
            rec = dict(step=step, time=time.perf_counter() - t0, train_loss=float(np.mean(logs, 0)[0]))
            if val:
                rec.update({f"val_{k}": v for k, v in evaluate(net, val, pairs, args.n_ctx, args.lam, device).items()})
                print("   ", {k: round(v, 4) for k, v in rec.items()}, flush=True)
            history.append(rec)
            torch.save(dict(model=net.state_dict(), config=vars(args), step=step), run / "last.pt")
            (run / "history.json").write_text(json.dumps(history, indent=1))
    print(f"done in {time.perf_counter() - t0:.0f}s -> {run / 'last.pt'}")


if __name__ == "__main__":
    main()
