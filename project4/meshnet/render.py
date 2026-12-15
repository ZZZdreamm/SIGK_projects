"""Headless mesh rendering with matplotlib (flat shading or per-face scalar maps)."""

from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import trimesh  # noqa: E402
from mpl_toolkits.mplot3d.art3d import Poly3DCollection  # noqa: E402

LIGHT = np.array([0.4, -0.6, 0.7])
LIGHT = LIGHT / np.linalg.norm(LIGHT)


def draw_mesh(ax, mesh: trimesh.Trimesh, values: np.ndarray | None = None, cmap="magma_r",
              vmin=None, vmax=None, color=(0.62, 0.72, 0.86), edges=False,
              elev=22, azim=-55, lim=1.0):
    """Draws `mesh` on a 3D axis. With `values` (one per face) the faces are colored
    by a colormap, otherwise flat Lambert shading (double sided: ModelNet windings
    are not consistent)."""
    tri = mesh.vertices[mesh.faces]
    if values is None:
        lam = np.abs(mesh.face_normals @ LIGHT)
        shade = 0.35 + 0.65 * lam
        fc = np.clip(np.array(color)[None] * shade[:, None], 0, 1)
    else:
        norm = plt.Normalize(vmin if vmin is not None else values.min(),
                             vmax if vmax is not None else values.max())
        fc = plt.get_cmap(cmap)(norm(values))[:, :3]
        fc = fc * (0.55 + 0.45 * np.abs(mesh.face_normals @ LIGHT))[:, None]
    coll = Poly3DCollection(tri, facecolors=fc,
                            edgecolors=(0, 0, 0, 0.35) if edges else fc,
                            linewidths=0.15 if edges else 0.05)
    ax.add_collection3d(coll)
    ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim); ax.set_zlim(-lim, lim)
    ax.set_box_aspect((1, 1, 1), zoom=1.25)
    ax.view_init(elev=elev, azim=azim)
    ax.set_axis_off()
    return coll


def face_distance(mesh: trimesh.Trimesh, ref: trimesh.Trimesh, per_face: int = 6, seed=0):
    """Mean distance of points sampled on each face of `mesh` to the surface `ref`."""
    rng = np.random.default_rng(seed)
    u = rng.random((len(mesh.faces), per_face, 2))
    flip = u.sum(-1) > 1
    u[flip] = 1 - u[flip]
    tri = mesh.vertices[mesh.faces]
    pts = tri[:, None, 0] + u[..., :1] * (tri[:, None, 1] - tri[:, None, 0]) \
        + u[..., 1:] * (tri[:, None, 2] - tri[:, None, 0])
    _, d, _ = trimesh.proximity.closest_point(ref, pts.reshape(-1, 3))
    return d.reshape(len(mesh.faces), per_face).mean(1)


def original_error(orig: trimesh.Trimesh, comp: trimesh.Trimesh):
    """Per-face (of the ORIGINAL) distance to `comp` - shows what is missing."""
    _, d, _ = trimesh.proximity.closest_point(comp, orig.triangles_center)
    return d
