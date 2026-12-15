"""Mesh operations: the decimation script and the normal metric from the
instructions, normalization of the original mesh and the Chamfer distance.

All metrics are computed against the ORIGINAL mesh, normalized with exactly the
same transform (centroid + scale) that `decimate_mesh` applied to the decimated
mesh, so both live in the same [-1, 1]^3 frame.
"""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import trimesh


def clean_mesh(mesh: trimesh.Trimesh) -> trimesh.Trimesh:
    """Step 1 of `decimate_mesh` (in place)."""
    mesh.merge_vertices()
    mesh.update_faces(mesh.unique_faces())
    mesh.update_faces(mesh.nondegenerate_faces())
    mesh.remove_unreferenced_vertices()
    return mesh


# --------------------------------------------------------------------------- #
# Script from the instructions. The only addition is `return_transform`, which #
# also returns the normalization (centroid, scale) so the original mesh can be #
# normalized identically (see the "Uwaga!" in the instructions).               #
# --------------------------------------------------------------------------- #
def decimate_mesh(input_path, output_path, ratio=0.10, normalize=True,
                  return_transform=False):
    mesh = trimesh.load(input_path, force='mesh')

    # 1. Clean mesh
    mesh.merge_vertices()
    mesh.update_faces(mesh.unique_faces())
    mesh.update_faces(mesh.nondegenerate_faces())
    mesh.remove_unreferenced_vertices()

    # 2. Compute target face count
    current_faces = len(mesh.faces)
    target_faces = int(current_faces * ratio)

    if target_faces < 4:
        raise ValueError(f"Mesh is too small to decimate further "
                         f"(currently {current_faces} faces).")

    # 3. Quadric Error Metrics (QEM) decimation
    mesh_simplified = (
        mesh.simplify_quadric_decimation(face_count=target_faces))

    # 4. Optional normalization to [-1, 1]^3 bounding box
    centroid, scale = np.zeros(3), 1.0
    if normalize:
        centroid = mesh_simplified.bounding_box.centroid.copy()
        mesh_simplified.vertices -= centroid
        max_extent = mesh_simplified.extents.max()
        if max_extent > 0:
            scale = max_extent / 2.0
            mesh_simplified.vertices /= scale

    if output_path is not None:
        mesh_simplified.export(output_path)
    if return_transform:
        return mesh_simplified, centroid, scale
    return mesh_simplified


def load_clean(path) -> trimesh.Trimesh:
    return clean_mesh(trimesh.load(path, force="mesh"))


def apply_transform(mesh: trimesh.Trimesh, centroid, scale) -> trimesh.Trimesh:
    out = mesh.copy()
    out.vertices = (out.vertices - centroid) / scale
    return out


# --------------------------------------------------------------------------- #
# Metric from the instructions. Added `seed` so the numbers are reproducible.  #
# --------------------------------------------------------------------------- #
def compute_normal_error(mesh_orig, mesh_comp, num_samples=10000, seed=0):
    # Sample strictly inside faces
    # (avoiding edges/vertices where face assignment is ambiguous)
    points, face_indices = trimesh.sample.sample_surface(mesh_orig, num_samples,
                                                         seed=seed)
    normals_orig = mesh_orig.face_normals[face_indices]

    # Find closest points on the compressed mesh
    _, _, closest_faces = trimesh.proximity.closest_point(mesh_comp, points)
    normals_comp = mesh_comp.face_normals[closest_faces]

    # Filter out zero-length normals
    valid = ((np.linalg.norm(normals_orig, axis=1) > 1e-6) &
             (np.linalg.norm(normals_comp, axis=1) > 1e-6))
    normals_orig = normals_orig[valid]
    normals_comp = normals_comp[valid]

    dot_products = np.sum(normals_orig * normals_comp, axis=1)
    dot_products = np.clip(dot_products, -1.0, 1.0)
    angles_deg = np.degrees(np.arccos(dot_products))

    return {
        "mean_angle_deg": float(np.mean(angles_deg)),
        "max_angle_deg": float(np.max(angles_deg)),
        "rmse_angle_deg": float(np.sqrt(np.mean(angles_deg ** 2)))
    }


def chamfer_distance(mesh_a, mesh_b, num_samples=20000, seed=0):
    """Symmetric point-to-surface Chamfer distance.

    Points are sampled on each surface and their distance to the *surface* of the
    other mesh is computed exactly (no sampling floor as in point-cloud Chamfer):
        CD   = mean_a d(a, B) + mean_b d(b, A)
        CD^2 = mean_a d(a, B)^2 + mean_b d(b, A)^2
        HD   = max(max_a d(a, B), max_b d(b, A))   (Hausdorff)
    Units: the normalized [-1, 1]^3 frame (box edge = 2).
    """
    pa, _ = trimesh.sample.sample_surface(mesh_a, num_samples, seed=seed)
    pb, _ = trimesh.sample.sample_surface(mesh_b, num_samples, seed=seed + 1)
    _, d_ab, _ = trimesh.proximity.closest_point(mesh_b, pa)
    _, d_ba, _ = trimesh.proximity.closest_point(mesh_a, pb)
    return {
        "chamfer": float(d_ab.mean() + d_ba.mean()),
        "chamfer_sq": float((d_ab ** 2).mean() + (d_ba ** 2).mean()),
        "hausdorff": float(max(d_ab.max(), d_ba.max())),
    }


def off_bytes(mesh: trimesh.Trimesh, digits: int = 10) -> bytes:
    return trimesh.exchange.off.export_off(mesh, digits=digits).encode()


def file_size(mesh: trimesh.Trimesh, digits: int = 10) -> int:
    """Size of the mesh saved as .off (the format of the dataset)."""
    return len(off_bytes(mesh, digits))


def save_off(mesh: trimesh.Trimesh, path, digits: int = 10) -> int:
    data = off_bytes(mesh, digits)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_bytes(data)
    return len(data)


def load_off_bytes(data: bytes) -> trimesh.Trimesh:
    return trimesh.load(io.BytesIO(data), file_type="off", force="mesh", process=False)


def all_metrics(orig: trimesh.Trimesh, comp: trimesh.Trimesh, digits: int = 10,
                num_samples: int = 20000, seed: int = 0) -> dict:
    """Metrics of the instructions (+ a few extra) of `comp` against `orig`.

    compression = size(original .off) / size(compressed .off); both files are
    written by the same exporter with the same precision, so the ratio reflects
    the geometry reduction only (the raw dataset files use various precisions).
    """
    size_o, size_c = file_size(orig, 10), file_size(comp, digits)
    cd = chamfer_distance(orig, comp, num_samples, seed)
    ne = compute_normal_error(orig, comp, 10000, seed)
    return {
        "V": len(comp.vertices), "F": len(comp.faces),
        "bytes": size_c, "compression": size_o / size_c,
        **cd,
        "angle_rmse": ne["rmse_angle_deg"], "angle_mean": ne["mean_angle_deg"],
        "angle_max": ne["max_angle_deg"],
    }
