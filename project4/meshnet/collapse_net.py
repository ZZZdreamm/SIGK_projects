"""CollapseNet - the COMPRESSING network.

Input: a (QEM-decimated) mesh and samples of the original surface (the
compressor has the original). Output: for every edge (a, b) and every placement
of the merged vertex (keep a, keep b, midpoint) the predicted increase of
  * the Chamfer distance to the original, and
  * the normal term mean(1 - cos)  (the quantity behind the angular RMSE),
if that edge were collapsed. The network is trained to imitate the oracle costs
of meshnet/costs.py (true changes measured against the original), which are too
slow to compute at compression time for many rounds.

The compressor (`compress`) collapses the cheapest edges in rounds and checks
after every round the real error against the original: as long as the Chamfer
distance and the normal term stay within a budget relative to the QEM mesh it
keeps compressing ("as small as possible at a similar quality"). Alternatively
a fixed target face count can be given.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import trimesh
from scipy.spatial import cKDTree

from .collapse import CollapseMesh, apply_round
from .data import GraphInput, to_graph, triangles
from .geometry import (distance_to_triangles, face_normals, point_triangle_dist2_paired,
                       residual_features, sample_surface, vertex_normals)
from .models import EdgeConvBlock, MeshRefineNet, PointContext, knn, mlp

SCALES = (1e-5, 1e-4)        # symlog scales of the (cd, normal) costs
N_EDGE_FEAT = 8
N_OPT_FEAT = 2


def symlog(x: torch.Tensor, s) -> torch.Tensor:
    return torch.sign(x) * torch.log1p(x.abs() / s)


def symexp(y: torch.Tensor, s) -> torch.Tensor:
    return torch.sign(y) * torch.expm1(y.abs()) * s


def edge_attributes(x: torch.Tensor, f: torch.Tensor, edges: torch.Tensor, scale: torch.Tensor,
                    ctx_pts: torch.Tensor):
    """Geometric attributes of the edges (E, 2) and of the 3 collapse targets.

    Returns edge features (E, N_EDGE_FEAT) and option features (E, 3, N_OPT_FEAT):
    distance of the target point to the original samples and the displacement of
    the moved vertex/vertices, both relative to the local edge length."""
    n = x.shape[0]
    a, b = edges[:, 0], edges[:, 1]
    sc = 0.5 * (scale[a] + scale[b])
    tri = x[f]
    fn = torch.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0], dim=-1)
    area = 0.5 * fn.norm(dim=-1)
    fn = torch.nn.functional.normalize(fn, dim=-1)
    # faces adjacent to each edge
    key = a * n + b
    order = torch.argsort(key)
    fe = torch.stack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]], 1).sort(-1).values   # (m, 3, 2)
    fkey = (fe[..., 0] * n + fe[..., 1]).reshape(-1)
    pos = torch.searchsorted(key[order], fkey).clamp_max(len(key) - 1)
    eid = order[pos]
    ok = key[eid] == fkey
    fid = torch.arange(len(f), device=x.device).repeat_interleave(3)
    eid, fid = eid[ok], fid[ok]
    E = len(edges)
    cnt = torch.zeros(E, device=x.device).index_add_(0, eid, torch.ones_like(eid, dtype=x.dtype))
    nsum = torch.zeros(E, 3, device=x.device).index_add_(0, eid, fn[fid])
    asum = torch.zeros(E, device=x.device).index_add_(0, eid, area[fid])
    flat = nsum.norm(dim=-1) / cnt.clamp_min(1)
    length = (x[a] - x[b]).norm(dim=-1)
    ef = torch.stack([length / sc, (cnt == 1).float(), (cnt == 2).float(), (cnt > 2).float(),
                      flat, asum / sc ** 2, torch.log1p(length / 0.01), torch.log(sc)], -1)
    # options: keep a, keep b, midpoint
    tgt = torch.stack([x[a], x[b], 0.5 * (x[a] + x[b])], 1)                    # (E, 3, 3)
    d = []
    for o in range(3):
        idx = knn(tgt[:, o], ctx_pts, 1)[:, 0]
        d.append((tgt[:, o] - ctx_pts[idx]).norm(dim=-1))
    tdist = torch.stack(d, 1) / sc[:, None]
    move = torch.stack([length, length, 0.5 * length], 1) / sc[:, None]
    return ef, torch.stack([tdist, move], -1)


class CollapseNet(nn.Module):
    def __init__(self, dim: int = 128, layers: int = 6, k: int = 32):
        super().__init__()
        self.inp = mlp(3 + 3 + 1 + 11, dim)
        self.ctx = PointContext(dim, k)
        self.fuse = mlp(2 * dim, dim)
        self.blocks = nn.ModuleList(EdgeConvBlock(dim) for _ in range(layers))
        self.edge = mlp(N_EDGE_FEAT, dim // 2)
        self.opt = mlp(N_OPT_FEAT, dim // 4)
        self.keep_head = nn.Sequential(mlp(2 * dim + dim // 2 + dim // 4, dim, dim), nn.Linear(dim, 2))
        self.mid_head = nn.Sequential(mlp(2 * dim + dim // 2 + dim // 4, dim, dim), nn.Linear(dim, 2))

    def encode(self, g: GraphInput):
        x = g.v
        vn = vertex_normals(x, g.f)
        scale = MeshRefineNet.local_scale(x, g.edges)
        r = residual_features(x, g.f, g.ctx_pts, g.ctx_nrm)
        sc = scale[:, None]
        feats = [x, vn, sc, r[:, :3] / sc, r[:, 3:5] / sc, r[:, 5:7], r[:, :3], r[:, 3:4]]
        h = self.inp(torch.cat(feats, -1))
        h = self.fuse(torch.cat([h, self.ctx(x, vn, scale, g.ctx_pts, g.ctx_nrm)], -1))
        for blk in self.blocks:
            h = blk(h, x, g.edges)
        return h, scale

    def forward(self, g: GraphInput, edges: torch.Tensor) -> torch.Tensor:
        """edges (E, 2) -> symlog predictions (E, 3, 2): option x (cd, normal)."""
        h, scale = self.encode(g)
        ef, of = edge_attributes(g.v, g.f, edges, scale, g.ctx_pts)
        e = self.edge(ef)
        o = self.opt(of)                                                    # (E, 3, d/4)
        ha, hb = h[edges[:, 0]], h[edges[:, 1]]
        keep_a = self.keep_head(torch.cat([ha, hb, e, o[:, 0]], -1))
        keep_b = self.keep_head(torch.cat([hb, ha, e, o[:, 1]], -1))
        mid = self.mid_head(torch.cat([ha + hb, (ha - hb).abs(), e, o[:, 2]], -1))
        return torch.stack([keep_a, keep_b, mid], 1)

    @staticmethod
    def to_costs(pred: torch.Tensor, lam: float) -> torch.Tensor:
        """symlog predictions -> combined cost cd + lam * normal  (E, 3)."""
        return symexp(pred[..., 0], SCALES[0]) + lam * symexp(pred[..., 1], SCALES[1])


def load_collapse_net(ckpt, device="cuda"):
    state = torch.load(ckpt, map_location=device, weights_only=False)
    c = state["config"]
    net = CollapseNet(c["dim"], c["layers"], c["k"]).to(device)
    net.load_state_dict(state["model"])
    net.eval()
    return net, c


class NetCost:
    """cost_fn(cm, edges) -> (costs (E, 3), None) using the network."""

    def __init__(self, net: CollapseNet, pts: np.ndarray, nrm: np.ndarray, lam: float = 0.02,
                 n_ctx: int = 8192, device="cuda", seed: int = 0):
        self.net, self.pts, self.nrm, self.lam = net, pts, nrm, lam
        self.n_ctx, self.device, self.seed = n_ctx, device, seed

    @torch.no_grad()
    def __call__(self, cm: CollapseMesh, edges: np.ndarray):
        mesh, remap = cm.compact()
        g = to_graph(mesh, self.pts, self.nrm, self.n_ctx, np.random.default_rng(self.seed)).to(self.device)
        e = torch.as_tensor(remap[edges], device=self.device)
        pred = self.net(g, e)
        return CollapseNet.to_costs(pred, self.lam).double().cpu().numpy(), None


class OracleCostFn:
    """The same interface with the true costs (reference / upper bound, slow)."""

    def __init__(self, pts, nrm, lam: float = 0.02, n_oracle: int = 8192, device="cuda", seed: int = 0):
        from .costs import OracleCost
        idx = np.random.default_rng(seed).choice(len(pts), min(n_oracle, len(pts)), replace=False)
        self.oc = OracleCost(pts[idx], nrm[idx], pts, device)
        self.lam = lam

    def __call__(self, cm, edges):
        cd, nc, valid = self.oc(cm, edges)
        return cd + self.lam * nc, valid


class HeuristicCost:
    """Costs without learning and without the original (ablation baselines):
    'length'  - shortest edges first,
    'quadric' - Garland-Heckbert quadric error of the CURRENT mesh (what a second
                QEM pass uses, but with the same budget control as the network)."""

    def __init__(self, kind: str = "quadric"):
        self.kind = kind

    def __call__(self, cm: CollapseMesh, edges: np.ndarray):
        V = cm.V
        a, b = edges[:, 0], edges[:, 1]
        if self.kind == "length":
            c = np.linalg.norm(V[a] - V[b], axis=1)
            return np.repeat(c[:, None], 3, 1), None
        F = cm.F[cm.alive]
        tri = V[F]
        n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        area = 0.5 * np.linalg.norm(n, axis=1)
        n = n / np.maximum(2 * area, 1e-15)[:, None]
        plane = np.concatenate([n, -(n * tri[:, 0]).sum(1, keepdims=True)], 1)     # (m, 4)
        K = area[:, None, None] * plane[:, :, None] * plane[:, None, :]           # area-weighted
        Q = np.zeros((len(V), 4, 4))
        for k in range(3):
            np.add.at(Q, F[:, k], K)
        Qe = Q[a] + Q[b]
        tg = np.stack([V[a], V[b], 0.5 * (V[a] + V[b])], 1)                         # (E, 3, 3)
        h = np.concatenate([tg, np.ones(tg.shape[:2] + (1,))], -1)                  # (E, 3, 4)
        return np.einsum("eoi,eij,eoj->eo", h, Qe, h), None


class Scorer:
    """Real error of a mesh against the original (fixed samples): (CD, normal).

    Same quantities as `surface_losses` (exact point-triangle distances, signed
    normal of the closest face), but the mesh -> original direction only tests
    the original triangles of the 8 nearest dense surface samples (KD-tree)
    instead of all of them - the compressor calls this after every round."""

    def __init__(self, orig: trimesh.Trimesh, pts, nrm, n: int = 8192, device="cuda",
                 seed: int = 7, n_dense: int = 200_000, k: int = 8):
        idx = np.random.default_rng(seed).choice(len(pts), min(n, len(pts)), replace=False)
        self.P = torch.as_tensor(pts[idx], dtype=torch.float32, device=device)
        self.N = torch.as_tensor(nrm[idx], dtype=torch.float32, device=device)
        self.T = triangles(orig).to(device)
        dense, self.dense_fid = trimesh.sample.sample_surface(orig, n_dense, seed=seed)
        self.tree = cKDTree(dense)
        self.n, self.k, self.device, self.seed = n, k, device, seed

    @torch.no_grad()
    def __call__(self, mesh: trimesh.Trimesh):
        v = torch.as_tensor(np.asarray(mesh.vertices), dtype=torch.float32, device=self.device)
        f = torch.as_tensor(np.asarray(mesh.faces), dtype=torch.long, device=self.device)
        fn, _ = face_normals(v, f)
        d_gp, fid = distance_to_triangles(self.P, v[f])
        nl = (1 - (self.N * fn[fid]).sum(-1)).mean()
        gen = torch.Generator(device=self.device).manual_seed(self.seed)
        pp, _, _ = sample_surface(v, f, self.n, gen)
        _, nn_idx = self.tree.query(pp.cpu().numpy(), k=self.k, workers=-1)
        cand = torch.as_tensor(self.dense_fid[nn_idx], device=self.device)          # (n, k)
        d2 = point_triangle_dist2_paired(pp.repeat_interleave(self.k, 0), self.T[cand.reshape(-1)])
        d_pg = d2.view(-1, self.k).min(1).values.clamp_min(0).sqrt()
        return float(d_gp.mean() + d_pg.mean()), float(nl)


@torch.no_grad()
def refine_checked(model, n_ctx: int, mesh: trimesh.Trimesh, pts, nrm, scorer: Scorer,
                   device="cuda") -> trimesh.Trimesh:
    """MeshRefineNet with an encoder-side check: among the input and the T
    iterates, the one with the lowest Chamfer distance whose normal term is not
    worse than the input's (the positions only; faces are kept)."""
    g = to_graph(mesh, pts, nrm, n_ctx, np.random.default_rng(0)).to(device)
    cd0, nl0 = scorer(mesh)
    best, best_cd = mesh, cd0
    for x in model(g):
        m = trimesh.Trimesh(x.cpu().numpy().astype(np.float64), np.asarray(mesh.faces), process=False)
        cd, nl = scorer(m)
        if cd < best_cd and nl <= nl0:
            best, best_cd = m, cd
    return best


def compress(dec: trimesh.Trimesh, cost_fn, scorer: Scorer | None = None,
             budget: float | None = 0.2, target_faces: int | None = None,
             max_frac: float = 0.2, max_fails: int = 8, max_rounds: int = 300,
             post=None, return_log: bool = False):
    """Further compresses the QEM mesh `dec` by edge collapses.

    budget       - quality control (needs `scorer`): stop before the Chamfer
                   distance or the normal term exceeds (1 + budget) x the value of
                   the QEM mesh. A round that would exceed it is undone and retried
                   with half as many collapses (after a successful round the size
                   doubles again); a single collapse that exceeds it is
                   banned. Compression stops after `max_fails` banned collapses in a
                   row (the cheapest remaining collapses all break the budget).
    target_faces - optional rate control: stop at this number of faces.
    post         - optional mesh -> mesh map applied before scoring and to the
                   result (e.g. the refinement network): the budget then holds for
                   the refined mesh, so the collapses may go further.
    """
    post = post or (lambda m: m)
    cm = CollapseMesh.from_trimesh(dec)
    log, lim = [], None
    if budget is not None:
        cd0, nl0 = scorer(dec)
        lim = ((1 + budget) * cd0, (1 + budget) * nl0)
        log.append((cm.n_faces, cd0, nl0))
    banned: set = set()
    frac, cache, fails = max_frac, None, 0
    for _ in range(max_rounds):
        if target_faces is not None and cm.n_faces <= target_faces:
            break
        if cache is None:
            edges = cm.edges()
            costs, valid = cost_fn(cm, edges)
            costs = np.array(costs, dtype=np.float64)
            for i, (a, b) in enumerate(edges):
                if (a, b) in banned:
                    costs[i] = np.inf
            cache = (edges, costs, valid)
        edges, costs, valid = cache
        to_remove = cm.n_faces - (target_faces or 0)
        snap = cm.copy() if lim is not None else None
        removed, used = apply_round(cm, edges, costs, valid, to_remove, frac, return_used=True)
        if removed == 0:
            break
        if lim is not None:
            cd, nl = scorer(post(cm.to_trimesh()))
            if cd > lim[0] or nl > lim[1]:
                cm = snap                                   # undo
                if len(used) == 1:                          # a single bad collapse: ban it
                    costs[used[0]] = np.inf
                    banned.add(tuple(edges[used[0]]))
                    fails += 1
                    if fails >= max_fails:
                        break
                else:
                    frac = max(0.5 * frac, 0.5 / len(edges))
                continue
            log.append((cm.n_faces, cd, nl))
        cache, fails = None, 0
        frac = min(max_frac, 2 * frac)          # adaptive round size
    out = post(cm.to_trimesh())
    return (out, log) if return_log else out
