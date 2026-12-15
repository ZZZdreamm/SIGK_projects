"""MeshRefineNet: a graph neural network that moves the vertices of a QEM-decimated
mesh so it approximates the original surface better. Connectivity (and therefore
the file size) is unchanged.

Per vertex i of the decimated mesh:
  * geometric features: position, area-weighted normal, mean edge length,
  * (encoder-side, optional) information about the ORIGINAL surface. The
    compressor has the original mesh, so this is allowed; the decoder only needs
    the resulting .off file:
      - residual features: every original sample is assigned to its closest face
        of the current mesh; the residual vectors (sample - closest point), their
        lengths and the normal agreement are averaged on the face's vertices.
        This tells a vertex which part of the original is NOT covered and where
        it is - the signal behind the gradient of the Chamfer distance,
      - a PointNet descriptor of the k nearest original samples (local shape),
  * L residual EdgeConv blocks over the mesh edges propagate information,
  * the head predicts the displacement  d = c1 * r + c2 * (r.n) n + c3 * r_N,
    where r is the mean residual of the vertex, n its normal, r_N the mean
    residual of its 1-ring and c1..c3 are per-vertex outputs of the network (a
    learned, preconditioned step - a "learned optimizer"). The head starts at
    zero, so the untrained network is the identity (= the QEM mesh), and the
    displacement vanishes where the original surface is already covered,
  * optionally (grad_basis) the gradient of the normal term w.r.t. the vertex
    positions is a 4th input/basis vector ("learned gradient descent"); it lets
    the network rotate faces towards the original normals,
  * the refinement is iterated T times with shared weights (the residuals and
    the context are recomputed at the new positions).
"""

from __future__ import annotations

import torch
import torch.nn as nn

from .data import GraphInput
from .geometry import normal_gradient, residual_features, vertex_normals


def mlp(*dims, last_act=True):
    layers = []
    for i in range(len(dims) - 1):
        layers.append(nn.Linear(dims[i], dims[i + 1]))
        if i < len(dims) - 2 or last_act:
            layers.append(nn.LayerNorm(dims[i + 1]))
            layers.append(nn.GELU())
    return nn.Sequential(*layers)


def scatter_mean_max(src: torch.Tensor, index: torch.Tensor, n: int):
    d = src.shape[-1]
    s = torch.zeros(n, d, device=src.device, dtype=src.dtype).index_add_(0, index, src)
    cnt = torch.zeros(n, device=src.device, dtype=src.dtype).index_add_(
        0, index, torch.ones_like(index, dtype=src.dtype)).clamp_min(1)
    mx = torch.full((n, d), -1e4, device=src.device, dtype=src.dtype)
    mx = mx.scatter_reduce(0, index[:, None].expand(-1, d), src, reduce="amax",
                           include_self=True)
    mx = torch.where(mx <= -1e4, torch.zeros_like(mx), mx)
    return s / cnt[:, None], mx


def neighbor_sum_deg(values: torch.Tensor, edges: torch.Tensor):
    a, b = edges
    s = torch.zeros_like(values).index_add_(0, a, values[b]).index_add_(0, b, values[a])
    deg = torch.zeros(len(values), 1, device=values.device, dtype=values.dtype).index_add_(
        0, torch.cat([a, b]), torch.ones(2 * len(a), 1, device=values.device, dtype=values.dtype))
    return s, deg.clamp_min(1)


def neighbor_mean(values: torch.Tensor, edges: torch.Tensor) -> torch.Tensor:
    """Mean of `values` (n, d) over the 1-ring of every vertex."""
    s, deg = neighbor_sum_deg(values, edges)
    return s / deg


def knn(query: torch.Tensor, ref: torch.Tensor, k: int, chunk: int = 2048):
    out = []
    for s in range(0, query.shape[0], chunk):
        d = torch.cdist(query[s:s + chunk], ref)
        out.append(d.topk(k, dim=1, largest=False).indices)
    return torch.cat(out)


class EdgeConvBlock(nn.Module):
    """h_i <- h_i + MLP([h_i, mean_j m_ij, max_j m_ij]),
    m_ij = MLP([h_i, h_j - h_i, x_j - x_i])."""

    def __init__(self, dim: int):
        super().__init__()
        self.msg = mlp(2 * dim + 3, dim, dim)
        self.upd = mlp(3 * dim, dim, dim, last_act=False)
        self.norm = nn.LayerNorm(dim)

    def forward(self, h, x, edges):
        a, b = edges
        src = torch.cat([a, b])  # both directions
        dst = torch.cat([b, a])
        m = self.msg(torch.cat([h[dst], h[src] - h[dst], x[src] - x[dst]], -1))
        mean, mx = scatter_mean_max(m, dst, h.shape[0])
        return self.norm(h + self.upd(torch.cat([h, mean, mx], -1)))


class PointContext(nn.Module):
    """PointNet over the k nearest original-surface samples of each vertex."""

    def __init__(self, dim: int, k: int):
        super().__init__()
        self.k = k
        self.local = mlp(3 + 3 + 1, dim // 2, dim)
        self.out = mlp(2 * dim, dim)

    def forward(self, x, vn, scale, ctx_pts, ctx_nrm):
        idx = knn(x, ctx_pts, self.k)                       # (n, k)
        rel = (ctx_pts[idx] - x[:, None]) / scale[:, None, None]
        nrm = ctx_nrm[idx]
        # how much the original normal agrees with the current vertex normal
        agree = (nrm * vn[:, None]).sum(-1, keepdim=True)
        f = self.local(torch.cat([rel, nrm, agree], -1))    # (n, k, dim)
        return self.out(torch.cat([f.max(1).values, f.mean(1)], -1))


class MeshRefineNet(nn.Module):
    def __init__(self, dim: int = 128, layers: int = 6, k: int = 32, iters: int = 3,
                 use_context: bool = True, grad_basis: bool = False):
        super().__init__()
        self.iters = iters
        self.use_context = use_context
        self.grad_basis = grad_basis and use_context
        n_in = 3 + 3 + 1 + (11 if use_context else 0) + (4 if self.grad_basis else 0)
        self.inp = mlp(n_in, dim)
        self.ctx = PointContext(dim, k) if use_context else None
        self.fuse = mlp(2 * dim if use_context else dim, dim)
        self.blocks = nn.ModuleList(EdgeConvBlock(dim) for _ in range(layers))
        # coefficients of the displacement basis (see `step`)
        n_basis = (4 if self.grad_basis else 3) if use_context else 2
        self.head = nn.Sequential(mlp(dim, dim), nn.Linear(dim, n_basis))
        nn.init.zeros_(self.head[-1].weight)   # start from the identity mapping
        nn.init.zeros_(self.head[-1].bias)

    @staticmethod
    def local_scale(x, edges):
        """Mean length of the edges incident to every vertex, (n,)."""
        a, b = edges
        length = (x[a] - x[b]).norm(dim=-1, keepdim=True)
        n = len(x)
        s = torch.zeros(n, 1, device=x.device).index_add_(0, a, length).index_add_(0, b, length)
        _, deg = neighbor_sum_deg(torch.zeros(n, 1, device=x.device), edges)
        return (s / deg)[:, 0].clamp_min(1e-3)

    def step(self, x, g: GraphInput):
        vn = vertex_normals(x, g.f)
        scale = self.local_scale(x, g.edges)
        feats = [x, vn, scale[:, None]]
        r = None
        if self.use_context:
            r = residual_features(x.detach(), g.f, g.ctx_pts, g.ctx_nrm)
            sc = scale[:, None]
            feats += [r[:, :3] / sc, r[:, 3:5] / sc, r[:, 5:7], r[:, :3], r[:, 3:4]]
            if self.grad_basis:
                gn = normal_gradient(x, g.f, g.ctx_pts, g.ctx_nrm)
                feats += [gn, gn.norm(dim=-1, keepdim=True)]
        h = self.inp(torch.cat(feats, -1))
        if self.use_context:
            h = torch.cat([h, self.ctx(x, vn, scale, g.ctx_pts, g.ctx_nrm)], -1)
        h = self.fuse(h)
        for blk in self.blocks:
            h = blk(h, x, g.edges)
        c = self.head(h)
        if self.use_context:
            # learned optimizer: per-vertex step sizes along vectors built from the
            # residuals - the own mean residual r, its normal component (r.n)n and
            # the mean residual of the 1-ring. All vanish where the original is
            # already covered, so a perfect QEM mesh is left untouched.
            rm = r[:, :3]
            basis = [rm, (rm * vn).sum(-1, keepdim=True) * vn, neighbor_mean(rm, g.edges)]
            if self.grad_basis:
                # learned gradient descent on the normal term (rotates faces)
                basis.append(gn * scale[:, None])
        else:
            # decoder-only variant: no information about the original - it can only
            # move along the normal and the umbrella Laplacian of the coarse mesh
            basis = [vn * scale[:, None], neighbor_mean(x, g.edges) - x]
        d = sum(c[:, k:k + 1] * v for k, v in enumerate(basis))
        return x + d

    def forward(self, g: GraphInput, iters: int | None = None):
        x = g.v
        outs = []
        for _ in range(iters or self.iters):
            x = self.step(x, g)
            outs.append(x)
        return outs
