"""The whole compression pipeline for one mesh file:

1. decimate_mesh(ratio=0.10)   - the script from the instructions (QEM),
2. CollapseNet + compressor    - further edge collapses while the Chamfer distance
                                 and the normal error stay within (1 + budget) x QEM,
3. MeshRefineNet (correction)  - moves the vertices (kept only if the Chamfer
                                 distance drops and the normal error does not grow).
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch
import trimesh

from .collapse_net import NetCost, Scorer, compress, load_collapse_net, refine_checked
from .mesh_ops import apply_transform, decimate_mesh, load_clean
from .models import MeshRefineNet


def load_model(ckpt: str | Path, device="cuda"):
    """Loads the correction network (MeshRefineNet)."""
    state = torch.load(ckpt, map_location=device, weights_only=False)
    c = state["config"]
    model = MeshRefineNet(c["dim"], c["layers"], c["k"], c["iters"],
                          use_context=not c["no_context"],
                          grad_basis=c.get("grad_basis", False)).to(device)
    model.load_state_dict(state["model"])
    model.eval()
    return model, c


class Compressor:
    def __init__(self, collapse_ckpt="runs/collapse/last.pt", refine_ckpt="runs/refine/last.pt",
                 budget: float = 0.1, device="cuda"):
        self.net, self.cfg = load_collapse_net(collapse_ckpt, device)
        self.ref, self.ref_cfg = load_model(refine_ckpt, device)
        self.budget, self.device = budget, device

    def __call__(self, qem: trimesh.Trimesh, orig: trimesh.Trimesh, pts: np.ndarray,
                 nrm: np.ndarray, refine: bool = True):
        """QEM mesh -> compressed mesh (steps 2 and 3)."""
        scorer = Scorer(orig, pts, nrm, device=self.device)
        cost = NetCost(self.net, pts, nrm, self.cfg["lam"], self.cfg["n_ctx"], self.device)
        out = compress(qem, cost, scorer, budget=self.budget)
        if refine:
            out = refine_checked(self.ref, self.ref_cfg["n_ctx"], out, pts, nrm, scorer, self.device)
        return out


def compress_file(path, compressor: Compressor, ratio: float = 0.10, n_samples: int = 100_000):
    """Full pipeline for an arbitrary mesh file. Returns (original normalized,
    QEM mesh, compressed mesh, timings)."""
    t = {}
    s = time.perf_counter()
    qem, centroid, scale = decimate_mesh(path, None, ratio=ratio, normalize=True,
                                         return_transform=True)
    t["qem_s"] = time.perf_counter() - s
    orig = apply_transform(load_clean(path), centroid, scale)
    s = time.perf_counter()
    pts, fid = trimesh.sample.sample_surface(orig, n_samples, seed=0)
    out = compressor(qem, orig, pts.astype(np.float32), orig.face_normals[fid].astype(np.float32))
    t["net_s"] = time.perf_counter() - s
    return orig, qem, out, t
