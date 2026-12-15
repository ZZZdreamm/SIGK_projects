"""True ("oracle") cost of every candidate collapse, measured against the ORIGINAL.

For an edge (a, b) and a target position p, let R be the faces around a and b and
R' the faces after the collapse. The cost estimates the change of the symmetric
Chamfer distance and of the normal term:

  d_cd = sum_{s in S} [d(s, R') - d(s, mesh)] / N             original -> mesh
       + [sum_{f in R'} A_f e_f - sum_{f in R} A_f e_f] / A    mesh -> original
  d_n  = sum_{s in S} [(1 - cos(n_s, n_f'(s))) - (1 - cos(n_s, n_f(s)))] / N

S = original samples whose closest face lies in R, e_f = mean distance of points
sampled on face f to the original point cloud, A = total area. Samples are only
re-assigned among R' (a small over-estimate). Everything is vectorized over all
edges and the 3 options (to_a, to_b, midpoint).
"""

from __future__ import annotations

import numpy as np
import torch
from scipy.spatial import cKDTree

from .collapse import CollapseMesh
from .geometry import distance_to_triangles, point_triangle_dist2, point_triangle_dist2_paired

K_FACE = 4   # points per face for the mesh -> original term
_BARY = np.array([[1 / 3, 1 / 3], [0.6, 0.2], [0.2, 0.6], [0.2, 0.2]])[:K_FACE]


def _face_points(tri: np.ndarray) -> np.ndarray:
    """(..., 3, 3) triangles -> (..., K, 3) fixed barycentric points."""
    a, b, c = tri[..., 0, :], tri[..., 1, :], tri[..., 2, :]
    u, v = _BARY[:, 0], _BARY[:, 1]
    return (a[..., None, :] + u[:, None] * (b - a)[..., None, :]
            + v[:, None] * (c - a)[..., None, :])


def _normals_areas(tri: np.ndarray):
    n = np.cross(tri[..., 1, :] - tri[..., 0, :], tri[..., 2, :] - tri[..., 0, :])
    ln = np.linalg.norm(n, axis=-1)
    return n / np.maximum(ln, 1e-15)[..., None], 0.5 * ln


class OracleCost:
    def __init__(self, gt_pts: np.ndarray, gt_nrm: np.ndarray, cloud: np.ndarray,
                 device="cuda"):
        self.P = torch.as_tensor(gt_pts, dtype=torch.float32, device=device)
        self.Pn = gt_nrm.astype(np.float64)
        self.tree = cKDTree(cloud)
        self.device = device

    def face_error(self, tri: np.ndarray) -> np.ndarray:
        """Mean distance of K points of each face to the original cloud."""
        pts = _face_points(tri).reshape(-1, 3)
        d, _ = self.tree.query(pts, workers=-1)
        return d.reshape(tri.shape[:-2] + (K_FACE,)).mean(-1)

    @torch.no_grad()
    def __call__(self, cm: CollapseMesh, edges: np.ndarray, check_valid: bool = True):
        """Returns cd cost (E, 3), normal cost (E, 3), valid mask (E, 3)."""
        dev = self.device
        alive = np.flatnonzero(cm.alive)
        tri_all = cm.V[cm.F[alive]]                                   # (m, 3, 3)
        nrm_all, area_all = _normals_areas(tri_all)
        A = area_all.sum()
        err_all = self.face_error(tri_all)
        # current closest face of every original sample
        d_old, fid = distance_to_triangles(self.P, torch.as_tensor(tri_all, dtype=torch.float32, device=dev))
        d_old = d_old.cpu().numpy().astype(np.float64)
        fid = fid.cpu().numpy()
        # k nearest faces of every sample: after a collapse a sample may move to a
        # face outside the edge's region (otherwise the cost is over-estimated)
        k_out = min(8, len(alive))
        tt = torch.as_tensor(tri_all, dtype=torch.float32, device=dev)
        kd, kf = [], []
        for s0 in range(0, len(self.P), 512):
            d2 = point_triangle_dist2(self.P[s0:s0 + 512], tt)
            v, i = d2.topk(k_out, dim=1, largest=False)
            kd.append(v); kf.append(i)
        knn_d = torch.cat(kd).sqrt().cpu().numpy().astype(np.float64)       # (N, k)
        knn_v = cm.F[alive][torch.cat(kf).cpu().numpy()]                     # (N, k, 3)
        cos_old = (self.Pn * nrm_all[fid]).sum(-1)
        N = len(self.Pn)
        local = -np.ones(len(cm.F), np.int64)
        local[alive] = np.arange(len(alive))
        # samples per (global) face
        order = np.argsort(fid, kind="stable")
        starts = np.searchsorted(fid[order], np.arange(len(alive) + 1))

        E = len(edges)
        new_faces, new_edge, pair_s, pair_e, old_term = [], [], [], [], np.zeros(E)
        for e, (a, b) in enumerate(edges):
            region = cm.inc[a] | cm.inc[b]
            shared = cm.inc[a] & cm.inc[b]
            loc = local[list(region)]
            old_term[e] = (area_all[loc] * err_all[loc]).sum()
            for f in region - shared:
                fv = cm.F[f].copy()
                fv[(fv == a) | (fv == b)] = -1          # merged vertex placeholder
                new_faces.append(fv)
                new_edge.append(e)
            for lf in loc:
                s = order[starts[lf]:starts[lf + 1]]
                if len(s):
                    pair_s.append(s)
                    pair_e.append(np.full(len(s), e))
        new_faces = np.array(new_faces, np.int64).reshape(-1, 3)
        new_edge = np.array(new_edge, np.int64)
        pair_s = np.concatenate(pair_s) if pair_s else np.zeros(0, np.int64)
        pair_e = np.concatenate(pair_e) if pair_e else np.zeros(0, np.int64)

        cd = np.zeros((E, 3)); nc = np.zeros((E, 3))
        targets = np.stack([cm.V[edges[:, 0]], cm.V[edges[:, 1]],
                            0.5 * (cm.V[edges[:, 0]] + cm.V[edges[:, 1]])], 1)   # (E, 3, 3)
        # faces of each edge: contiguous ranges in new_faces
        f_start = np.searchsorted(new_edge, np.arange(E + 1))
        for o in range(3):
            tri = np.where(new_faces[..., None] < 0, targets[new_edge, o][:, None, :],
                           cm.V[np.maximum(new_faces, 0)])                     # (L, 3, 3)
            n_new, a_new = _normals_areas(tri)
            e_new = self.face_error(tri)
            mesh_term = np.bincount(new_edge, weights=a_new * e_new, minlength=E)
            # original -> mesh: every (sample, edge) pair against all new faces of the edge
            cnt = f_start[pair_e + 1] - f_start[pair_e]
            if len(pair_s) and cnt.sum():
                rep_pair = np.repeat(np.arange(len(pair_s)), cnt)
                face_idx = _ranges(f_start[pair_e], cnt)
                Pt = self.P[torch.as_tensor(pair_s[rep_pair], device=dev)]
                Tt = torch.as_tensor(tri[face_idx], dtype=torch.float32, device=dev)
                d2 = point_triangle_dist2_paired(Pt, Tt).cpu().numpy()
                # min over the faces of each pair
                best = np.full(len(pair_s), np.inf)
                np.minimum.at(best, rep_pair, d2)
                arg = np.full(len(pair_s), -1)
                is_best = d2 <= best[rep_pair] + 1e-18
                arg[rep_pair[is_best]] = face_idx[is_best]
                d_new = np.sqrt(best)
                cos_new = np.where(arg >= 0, (self.Pn[pair_s] * n_new[np.maximum(arg, 0)]).sum(-1), -1.0)
            else:
                d_new = np.zeros(len(pair_s)); cos_new = np.zeros(len(pair_s))
            # an edge whose region keeps no face (an isolated part disappears):
            # its samples lose their surface - penalize heavily
            d_new = np.where(np.isfinite(d_new), d_new, d_old[pair_s] + 1.0)
            # ... unless a nearby face outside the region is closer
            ea, eb = edges[pair_e, 0], edges[pair_e, 1]
            kv = knn_v[pair_s]                                              # (Q, k, 3)
            inside = ((kv == ea[:, None, None]) | (kv == eb[:, None, None])).any(-1)
            d_out = np.where(inside, np.inf, knn_d[pair_s]).min(1)
            d_new = np.minimum(d_new, d_out)
            dd = np.bincount(pair_e, weights=d_new - d_old[pair_s], minlength=E) / N
            dn = np.bincount(pair_e, weights=cos_old[pair_s] - cos_new, minlength=E) / N
            cd[:, o] = dd + (mesh_term - old_term) / A
            nc[:, o] = dn
        valid = np.ones((E, 3), bool)
        if check_valid:
            for e, (a, b) in enumerate(edges):
                for o in range(3):
                    valid[e, o] = cm.can_collapse(a, b, targets[e, o])
        return cd, nc, valid


def _ranges(starts: np.ndarray, counts: np.ndarray) -> np.ndarray:
    """Concatenation of arange(s, s + c) for every (s, c), vectorized."""
    nz = counts > 0
    st, ct = starts[nz].astype(np.int64), counts[nz].astype(np.int64)
    if not len(ct):
        return np.zeros(0, np.int64)
    out = np.ones(ct.sum(), np.int64)
    first = np.concatenate([[0], np.cumsum(ct)[:-1]])
    out[first] = st - np.concatenate([[1], st[:-1] + ct[:-1]]) + 1
    out[0] = st[0]
    return np.cumsum(out)
