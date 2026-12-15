"""Training objective of MeshRefineNet."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from .geometry import flip_loss, laplacian_loss, surface_losses


@dataclass
class LossWeights:
    normal: float = 0.3
    laplacian: float = 1.0
    flip: float = 1.0


def refine_loss(x, g, gt_pts, gt_nrm, gt_tri, w: LossWeights, n_pred_samples: int = 4096):
    """log(Chamfer) + w_n * log(normal term) + regularizers relative to the QEM input.

    The logarithm makes the objective scale free: every mesh contributes its
    *relative* improvement (the gradient is divided by the current error), so a
    mesh that QEM already approximates perfectly is as important as a bad one -
    the network must not damage it. This matches the geometric mean of the
    network/QEM ratios used for model selection.
    """
    cd, nl = surface_losses(x, g.f, gt_pts, gt_nrm, gt_tri, n_pred_samples)
    lap = laplacian_loss(x, g.v, g.edges)
    flp = flip_loss(x, g.v, g.f)
    total = torch.log(cd + 1e-5) + w.normal * torch.log(nl + 1e-3) \
        + w.laplacian * lap + w.flip * flp
    return total, {"chamfer": cd.item(), "normal": nl.item(), "lap": lap.item(),
                   "flip": flp.item()}
