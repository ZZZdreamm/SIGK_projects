"""Compression pipeline: QEM decimation (script from the instructions) followed by
MeshRefineNet, plus the per-mesh optimization reference."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch
import trimesh

from .data import to_graph, triangles
from .geometry import edge_index_from_faces, surface_losses
from .losses import LossWeights, refine_loss
from .mesh_ops import apply_transform, decimate_mesh, load_clean
from .models import MeshRefineNet


def load_model(ckpt: str | Path, device="cuda"):
    state = torch.load(ckpt, map_location=device, weights_only=False)
    c = state["config"]
    model = MeshRefineNet(c["dim"], c["layers"], c["k"], c["iters"],
                          use_context=not c["no_context"],
                          grad_basis=c.get("grad_basis", False)).to(device)
    model.load_state_dict(state["model"])
    model.eval()
    return model, c


@torch.no_grad()
def objective(x, f, gt_pts, gt_nrm, gt_tri, w_normal: float = 0.3, seed: int = 0):
    """The training objective log(CD) + w_n log(normal term) with fixed samples."""
    gen = torch.Generator(device=x.device).manual_seed(seed)
    cd, nl = surface_losses(x, f, gt_pts, gt_nrm, gt_tri, len(gt_pts), gen)
    return float(torch.log(cd + 1e-5) + w_normal * torch.log(nl + 1e-3))


@torch.no_grad()
def refine(model: MeshRefineNet, dec: trimesh.Trimesh, pts: np.ndarray, nrm: np.ndarray,
           n_ctx: int = 8192, device="cuda", seed: int = 0,
           iters: int | None = None, verify_with: trimesh.Trimesh | None = None,
           n_verify: int = 8192, return_choice: bool = False):
    """Moves the vertices of `dec`; faces (and their order) are kept.

    `iters` overrides the number of refinement iterations (shared weights).
    `verify_with` = the original mesh enables the encoder-side check: the
    objective is evaluated for the QEM mesh and after every iteration (exact
    distances, fixed samples) and the best of them is returned. The compressor
    has the original, so it can always fall back to QEM if the network would
    make the mesh worse.
    """
    g = to_graph(dec, pts, nrm, n_ctx, np.random.default_rng(seed)).to(device)
    outs = model(g, iters)
    x, choice = outs[-1], len(outs)
    if verify_with is not None:
        idx = np.random.default_rng(seed + 1).choice(len(pts), min(n_verify, len(pts)), replace=False)
        P = torch.as_tensor(pts[idx], device=device)
        N = torch.as_tensor(nrm[idx], device=device)
        T = triangles(verify_with).to(device)
        cands = [g.v] + list(outs)
        scores = [objective(c, g.f, P, N, T, seed=seed) for c in cands]
        choice = int(np.argmin(scores))
        x = cands[choice]
    out = trimesh.Trimesh(x.cpu().numpy().astype(np.float64), np.asarray(dec.faces),
                          process=False)
    return (out, choice) if return_choice else out


def optimize_direct(dec: trimesh.Trimesh, orig: trimesh.Trimesh, pts: np.ndarray, nrm: np.ndarray,
                    steps: int = 300, lr: float = 2e-3, w: LossWeights | None = None,
                    n_gt: int = 4096, device="cuda", seed: int = 0) -> trimesh.Trimesh:
    """Reference without a network: Adam directly on the vertex positions of one
    mesh, same objective as the network (slow: hundreds of iterations per mesh)."""
    w = w or LossWeights()
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    v0 = torch.as_tensor(np.asarray(dec.vertices), dtype=torch.float32, device=device)
    f = torch.as_tensor(np.asarray(dec.faces), dtype=torch.long, device=device)

    class G:  # minimal stand-in for GraphInput
        pass
    g = G(); g.v, g.f, g.edges = v0, f, edge_index_from_faces(f)
    P = torch.as_tensor(pts, device=device); N = torch.as_tensor(nrm, device=device)
    T = triangles(orig).to(device)
    v = v0.clone().requires_grad_(True)
    opt = torch.optim.Adam([v], lr=lr)
    for _ in range(steps):
        idx = torch.as_tensor(rng.choice(len(pts), n_gt, replace=False), device=device)
        loss, _ = refine_loss(v, g, P[idx], N[idx], T, w)
        opt.zero_grad(); loss.backward(); opt.step()
    return trimesh.Trimesh(v.detach().cpu().numpy().astype(np.float64), np.asarray(dec.faces),
                           process=False)


def compress_file(path, model: MeshRefineNet | None, ratio: float = 0.10,
                  n_samples: int = 100_000, n_ctx: int = 8192, device="cuda",
                  verify: bool = False):
    """Full pipeline for an arbitrary mesh file. Returns (original normalized,
    QEM mesh, refined mesh or None, timings)."""
    t = {}
    s = time.perf_counter()
    dec, centroid, scale = decimate_mesh(path, None, ratio=ratio, normalize=True,
                                         return_transform=True)
    t["qem_s"] = time.perf_counter() - s
    orig = apply_transform(load_clean(path), centroid, scale)
    if model is None:
        return orig, dec, None, t
    s = time.perf_counter()
    pts, fid = trimesh.sample.sample_surface(orig, n_samples, seed=0)
    out = refine(model, dec, pts.astype(np.float32),
                 orig.face_normals[fid].astype(np.float32), n_ctx, device,
                 verify_with=orig if verify else None)
    t["net_s"] = time.perf_counter() - s
    return orig, dec, out, t
