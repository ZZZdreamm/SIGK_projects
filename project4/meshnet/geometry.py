"""Differentiable mesh geometry in pure PyTorch (no pytorch3d): surface sampling,
face normals, Chamfer / normal losses and regularizers."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def face_vertices(v: torch.Tensor, f: torch.Tensor) -> torch.Tensor:
    return v[f]  # (m, 3, 3)


def face_normals(v: torch.Tensor, f: torch.Tensor, eps: float = 1e-12):
    """Unit face normals and face areas."""
    tri = v[f]
    cross = torch.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0], dim=-1)
    norm = cross.norm(dim=-1)
    return cross / (norm[:, None] + eps), 0.5 * norm


def vertex_normals(v: torch.Tensor, f: torch.Tensor) -> torch.Tensor:
    """Area-weighted vertex normals."""
    tri = v[f]
    cross = torch.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0], dim=-1)
    vn = torch.zeros_like(v)
    for k in range(3):
        vn.index_add_(0, f[:, k], cross)
    return F.normalize(vn, dim=-1, eps=1e-12)


def sample_surface(v: torch.Tensor, f: torch.Tensor, n: int,
                   generator: torch.Generator | None = None):
    """Area-weighted uniform sampling, differentiable w.r.t. vertex positions.

    Face choice is discrete (by the current areas), barycentric coordinates are
    random, so gradients flow through the vertex positions.
    Returns points (n, 3), unit normals of their faces (n, 3), face ids (n,).
    """
    normals, areas = face_normals(v, f)
    probs = areas.detach().clamp_min(0) + 1e-12
    fid = torch.multinomial(probs, n, replacement=True, generator=generator)
    u = torch.rand(n, 2, device=v.device, generator=generator)
    flip = u.sum(-1) > 1
    u[flip] = 1 - u[flip]
    tri = v[f[fid]]
    pts = tri[:, 0] + u[:, :1] * (tri[:, 1] - tri[:, 0]) + u[:, 1:] * (tri[:, 2] - tri[:, 0])
    return pts, normals[fid], fid


def nearest(a: torch.Tensor, b: torch.Tensor, chunk: int = 4096):
    """For each point of `a` the squared distance and index of the nearest in `b`."""
    d_all, i_all = [], []
    for s in range(0, a.shape[0], chunk):
        d = torch.cdist(a[s:s + chunk], b)  # (c, nb)
        dmin, imin = d.min(dim=1)
        d_all.append(dmin)
        i_all.append(imin)
    return torch.cat(d_all), torch.cat(i_all)


def chamfer_normal_loss(p_pred, n_pred, p_gt, n_gt):
    """Bidirectional Chamfer (mean L2 distance) + signed normal consistency.

    The normal term mirrors the angular metric of the instructions: original
    normal vs the normal of the closest face of the compressed mesh (signed).
    """
    d_pg, i_pg = nearest(p_pred, p_gt)   # pred -> gt
    d_gp, i_gp = nearest(p_gt, p_pred)   # gt -> pred
    cd = d_pg.mean() + d_gp.mean()
    cos_gp = (n_gt * n_pred[i_gp]).sum(-1)       # gt sample vs closest pred face
    cos_pg = (n_pred * n_gt[i_pg]).sum(-1)
    normal = (1 - cos_gp).mean() + (1 - cos_pg).mean()
    return cd, normal


def _seg_dist2(p, a, b):
    ab = b - a
    t = ((p - a) * ab).sum(-1) / (ab * ab).sum(-1).clamp_min(1e-12)
    t = t.clamp(0, 1)
    return ((p - (a + t[..., None] * ab)) ** 2).sum(-1)


def point_triangle_dist2(p: torch.Tensor, tri: torch.Tensor) -> torch.Tensor:
    """Squared distance from every point (n, 3) to every triangle (m, 3, 3): (n, m)."""
    return _pt_tri_core(p[:, None, :], tri[None, :, 0], tri[None, :, 1], tri[None, :, 2])


def closest_face(p: torch.Tensor, v: torch.Tensor, f: torch.Tensor):
    """Point-to-surface distance (n,) and closest face id (n,) - like
    `trimesh.proximity.closest_point`, but differentiable w.r.t. `v`."""
    return distance_to_triangles(p, v[f])


def point_triangle_dist2_paired(p: torch.Tensor, tri: torch.Tensor) -> torch.Tensor:
    """Squared distance of point i to triangle i: p (n, 3), tri (n, 3, 3) -> (n,)."""
    return _pt_tri_core(p, tri[:, 0], tri[:, 1], tri[:, 2])


def _pt_tri_core(p, a, b, c):
    """Point-triangle squared distance (broadcasting). Inside the prism of the
    triangle it is the plane distance, otherwise the distance to the closest edge.
    Differentiable w.r.t. both the point and the vertices."""
    n = torch.cross(b - a, c - a, dim=-1)
    n = n / n.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    plane = ((p - a) * n).sum(-1)

    def side(u, w):
        return (torch.cross(w - u, p - u, dim=-1) * n).sum(-1)
    inside = (side(a, b) >= 0) & (side(b, c) >= 0) & (side(c, a) >= 0)
    edge = torch.minimum(torch.minimum(_seg_dist2(p, a, b), _seg_dist2(p, b, c)),
                         _seg_dist2(p, c, a))
    return torch.where(inside, plane ** 2, edge)


def closest_point_paired(p, a, b, c):
    """Closest point to p on triangle (a, b, c), all (n, 3) - Ericson,
    'Real-Time Collision Detection', 5.1.5, vectorized."""
    ab, ac, ap = b - a, c - a, p - a
    d1, d2 = (ab * ap).sum(-1), (ac * ap).sum(-1)
    bp = p - b
    d3, d4 = (ab * bp).sum(-1), (ac * bp).sum(-1)
    cp = p - c
    d5, d6 = (ab * cp).sum(-1), (ac * cp).sum(-1)
    va = d3 * d6 - d5 * d4
    vb = d5 * d2 - d1 * d6
    vc = d1 * d4 - d3 * d2
    eps = 1e-12
    denom = (va + vb + vc)
    denom = torch.where(denom.abs() < eps, torch.full_like(denom, eps), denom)
    v = vb / denom
    w = vc / denom
    q = a + ab * v[:, None] + ac * w[:, None]                       # inside
    # edge regions
    def safe(z):
        return torch.where(z.abs() < eps, torch.full_like(z, eps), z)
    t_ab = d1 / safe(d1 - d3)
    t_ac = d2 / safe(d2 - d6)
    t_bc = (d4 - d3) / safe((d4 - d3) + (d5 - d6))
    q = torch.where(((va <= 0) & (d4 - d3 >= 0) & (d5 - d6 >= 0))[:, None],
                    b + (c - b) * t_bc[:, None], q)
    q = torch.where(((vb <= 0) & (d2 >= 0) & (d6 <= 0))[:, None], a + ac * t_ac[:, None], q)
    q = torch.where(((vc <= 0) & (d1 >= 0) & (d3 <= 0))[:, None], a + ab * t_ab[:, None], q)
    # vertex regions
    q = torch.where(((d6 >= 0) & (d5 <= d6))[:, None], c, q)
    q = torch.where(((d3 >= 0) & (d4 <= d3))[:, None], b, q)
    q = torch.where(((d1 <= 0) & (d2 <= 0))[:, None], a, q)
    return q


@torch.no_grad()
def residual_features(x, f, pts, nrm):
    """Where is the original surface NOT covered by the current mesh?

    For every original sample: its closest face on the mesh `x, f`, the residual
    vector r = p - closest point and the normal agreement cos(n_p, n_face). Each
    sample is splatted to the 3 vertices of its closest face. Per vertex returns
    [mean r (3), mean |r| (1), max |r| (1), log(1 + count) (1), mean cos (1)].
    These are (up to weighting) the signals that drive the gradient of the
    gt->mesh Chamfer term, so the network acts as a learned optimizer.
    """
    tri = x[f]
    _, fid = distance_to_triangles(pts, tri)
    t = tri[fid]
    q = closest_point_paired(pts, t[:, 0], t[:, 1], t[:, 2])
    r = pts - q
    rn = r.norm(dim=-1, keepdim=True)
    fn, _ = face_normals(x, f)
    cos = (nrm * fn[fid]).sum(-1, keepdim=True)
    vid = f[fid].reshape(-1)                                    # (3n,)
    rep = lambda z: z.repeat_interleave(3, 0)
    n = x.shape[0]
    cnt = torch.zeros(n, 1, device=x.device).index_add_(0, vid, torch.ones(len(vid), 1, device=x.device))
    s = torch.zeros(n, 5, device=x.device).index_add_(0, vid, rep(torch.cat([r, rn, cos], -1)))
    mx = torch.zeros(n, device=x.device).scatter_reduce(0, vid, rep(rn)[:, 0], "amax", include_self=True)
    mean = s / cnt.clamp_min(1)
    return torch.cat([mean[:, :3], mean[:, 3:4], mx[:, None], torch.log1p(cnt), mean[:, 4:5]], -1)


def distance_to_triangles(p: torch.Tensor, tri: torch.Tensor):
    """Exact distance of points (n, 3) to the surface given as triangles (m, 3, 3)
    and the closest triangle id. Argmin without autograd, distance differentiable
    w.r.t. p and the chosen triangle."""
    chunk = max(32, int(4_000_000 // max(1, tri.shape[0])))
    with torch.no_grad():
        ids = [point_triangle_dist2(p[s:s + chunk], tri).argmin(1)
               for s in range(0, p.shape[0], chunk)]
        tid = torch.cat(ids)
    d2 = point_triangle_dist2_paired(p, tri[tid])
    return (d2 + 1e-12).sqrt(), tid


def surface_losses(v, f, p_gt, n_gt, gt_tri, n_pred_samples: int = 4096,
                   generator: torch.Generator | None = None):
    """Chamfer and normal terms that mirror the evaluation metrics exactly.

    * gt -> pred: exact distance of original samples to the predicted SURFACE and
      the signed normal of the closest face (= the angular metric),
    * pred -> gt: points sampled on the predicted mesh to the original SURFACE
      (exact, so a perfect mesh has zero loss - no point-cloud sampling floor).
    Returns (chamfer, normal) where normal = mean(1 - cos).
    """
    fn, _ = face_normals(v, f)
    d_gp, face_id = distance_to_triangles(p_gt, v[f])
    cos = (n_gt * fn[face_id]).sum(-1)
    pp, _, _ = sample_surface(v, f, n_pred_samples, generator)
    d_pg, _ = distance_to_triangles(pp, gt_tri)
    return d_gp.mean() + d_pg.mean(), (1 - cos).mean()


def edge_index_from_faces(f: torch.Tensor) -> torch.Tensor:
    """Undirected unique edges (2, E) of a triangle mesh."""
    e = torch.cat([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]], 0)
    e = torch.sort(e, dim=1).values
    return torch.unique(e, dim=0).t().contiguous()


def laplacian_loss(v: torch.Tensor, v0: torch.Tensor, edges: torch.Tensor):
    """Keeps the *change* of the uniform Laplacian small (preserves local shape,
    allows rigid-ish motion of whole parts)."""
    def lap(x):
        n = x.shape[0]
        s = torch.zeros_like(x)
        deg = torch.zeros(n, device=x.device, dtype=x.dtype)
        a, b = edges
        s.index_add_(0, a, x[b]); s.index_add_(0, b, x[a])
        one = torch.ones_like(a, dtype=x.dtype)
        deg.index_add_(0, a, one); deg.index_add_(0, b, one)
        return x - s / deg.clamp_min(1)[:, None]
    return (lap(v) - lap(v0)).norm(dim=-1).mean()


def flip_loss(v, v0, f):
    """Penalizes faces whose normal turns by more than 90 degrees (fold-overs)."""
    n, _ = face_normals(v, f)
    n0, a0 = face_normals(v0, f)
    cos = (n * n0).sum(-1)
    w = (a0 > 1e-10).float()
    return (F.relu(-cos) * w).sum() / w.sum().clamp_min(1)


def normal_gradient(x, f, pts, nrm, n: int = 4096, seed: int = 0):
    """Gradient of the normal term mean(1 - cos(n_p, n_closest_face)) w.r.t. the
    vertex positions (detached), scaled to be invariant to the number of samples.
    It vanishes where the closest faces already agree with the original normals.
    """
    if len(pts) > n:
        gen = torch.Generator(device=pts.device).manual_seed(seed)
        idx = torch.randperm(len(pts), device=pts.device, generator=gen)[:n]
        pts, nrm = pts[idx], nrm[idx]
    with torch.enable_grad():
        xg = x.detach().requires_grad_(True)
        fn, _ = face_normals(xg, f)
        _, fid = distance_to_triangles(pts, xg[f].detach())
        loss = (1 - (nrm * fn[fid]).sum(-1)).sum()
        (grad,) = torch.autograd.grad(loss, xg)
    # per-vertex: mean over the samples that touch it -> divide by their count
    cnt = torch.zeros(len(x), device=x.device).index_add_(
        0, f[fid].reshape(-1), torch.ones(3 * len(fid), device=x.device))
    return -grad / cnt.clamp_min(1)[:, None]
