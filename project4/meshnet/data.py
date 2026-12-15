"""Dataset: original (normalized) meshes, their QEM decimations and dense surface
samples, plus the train/test split from the instructions."""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import trimesh

from .geometry import edge_index_from_faces

RATIOS = (0.025, 0.05, 0.075, 0.10, 0.15, 0.20)
MAIN_RATIO = 0.10


def ratio_tag(r: float) -> str:
    return f"{r:.3f}"


def model_id(path: Path) -> int:
    return int(re.search(r"_(\d+)$", Path(path).stem).group(1))


def make_split(raw_dir: str | Path) -> dict:
    """First 4 models (by number) of each class -> train, the last one -> test."""
    split = {"train": [], "test": []}
    for cls_dir in sorted(p for p in Path(raw_dir).iterdir() if p.is_dir()):
        files = sorted(cls_dir.glob("*.off"), key=model_id)
        split["train"] += [f.stem for f in files[:-1]]
        split["test"] += [f.stem for f in files[-1:]]
    return split


def split_names(processed: str | Path, mode: str = "final"):
    """(train, eval) mesh names.
    final: train = first 4 models of each class, eval = test (the last one);
    dev:   train = first 3 models of each class, eval = the 4th (validation)."""
    split = load_split(processed)
    if mode == "final":
        return split["train"], split["test"]
    by_cls: dict[str, list[str]] = {}
    for n in split["train"]:
        by_cls.setdefault(class_of(n), []).append(n)
    return ([n for v in by_cls.values() for n in v[:-1]], [v[-1] for v in by_cls.values()])


def class_of(name: str) -> str:
    return name.rsplit("_", 1)[0]


@dataclass
class MeshPair:
    name: str
    orig: trimesh.Trimesh           # normalized, cleaned original
    decs: dict[str, trimesh.Trimesh]  # ratio tag -> decimated mesh (same frame)
    pts: np.ndarray                 # dense samples on the original (N, 3)
    nrm: np.ndarray                 # their face normals (N, 3)


def load_pair(processed: str | Path, name: str) -> MeshPair:
    d = Path(processed) / name
    orig = trimesh.load(d / "orig.off", force="mesh", process=False)
    decs = {}
    for p in sorted(d.glob("dec_*.off")):
        decs[p.stem[4:]] = trimesh.load(p, force="mesh", process=False)
    s = np.load(d / "samples.npz")
    return MeshPair(name, orig, decs, s["pts"], s["nrm"])


def load_split(processed: str | Path) -> dict:
    return json.loads((Path(processed) / "split.json").read_text())


# ----------------------------------------------------------------------------- #
# tensors for the network                                                         #
# ----------------------------------------------------------------------------- #
@dataclass
class GraphInput:
    v: torch.Tensor        # (n, 3) decimated vertices
    f: torch.Tensor        # (m, 3) faces
    edges: torch.Tensor    # (2, E) undirected edges
    ctx_pts: torch.Tensor  # (K, 3) original surface samples (encoder-side context)
    ctx_nrm: torch.Tensor  # (K, 3)

    def to(self, dev):
        return GraphInput(*(t.to(dev) for t in
                            (self.v, self.f, self.edges, self.ctx_pts, self.ctx_nrm)))


def to_graph(dec: trimesh.Trimesh, pts: np.ndarray, nrm: np.ndarray,
             n_ctx: int, rng: np.random.Generator | None = None) -> GraphInput:
    idx = (rng or np.random.default_rng(0)).choice(len(pts), size=min(n_ctx, len(pts)),
                                                   replace=False)
    f = torch.as_tensor(np.asarray(dec.faces), dtype=torch.long)
    return GraphInput(
        v=torch.as_tensor(np.asarray(dec.vertices), dtype=torch.float32),
        f=f,
        edges=edge_index_from_faces(f),
        ctx_pts=torch.as_tensor(pts[idx], dtype=torch.float32),
        ctx_nrm=torch.as_tensor(nrm[idx], dtype=torch.float32),
    )


def random_augmentation(rng: np.random.Generator) -> np.ndarray:
    """Random rotation about the vertical (z) axis, mirror and mild anisotropic
    scaling. Returned as a 3x3 matrix; normals transform with inv(A)^T."""
    t = rng.uniform(0, 2 * math.pi)
    c, s = math.cos(t), math.sin(t)
    rot = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    mirror = np.diag([rng.choice([-1, 1]), 1, 1])
    scale = np.diag(rng.uniform(0.85, 1.15, size=3))
    return rot @ mirror @ scale


def augment(g: GraphInput, gt_pts: torch.Tensor, gt_nrm: torch.Tensor,
            gt_tri: torch.Tensor, A: np.ndarray):
    """Applies the linear map A to the graph, the gt samples and the gt triangles.
    Mirroring flips the winding, so faces are reversed when det(A) < 0 to keep
    normals outward."""
    At = torch.as_tensor(A, dtype=torch.float32)
    Nt = torch.as_tensor(np.linalg.inv(A).T, dtype=torch.float32)
    tn = lambda n: torch.nn.functional.normalize(n @ Nt.T, dim=-1)
    f = g.f if np.linalg.det(A) > 0 else g.f[:, [0, 2, 1]]
    g2 = GraphInput(g.v @ At.T, f, g.edges, g.ctx_pts @ At.T, tn(g.ctx_nrm))
    return g2, gt_pts @ At.T, tn(gt_nrm), gt_tri @ At.T


def triangles(mesh: trimesh.Trimesh) -> torch.Tensor:
    """(m, 3, 3) float32 triangles of a mesh (the gt surface for the loss)."""
    return torch.tensor(np.array(mesh.triangles, dtype=np.float32))
