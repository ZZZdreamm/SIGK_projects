"""Demo: compress one mesh (.off/.obj/.ply/.stl) - decimate_mesh from the
instructions, then the compressing network and the correction network - and
compare with the original.

Writes to results/demo/:
  <name>_qem.off, <name>_net.off   compressed meshes (normalized frame)
  <name>_comparison.png            original | QEM | our method (+ error maps)
  <name>_viewer.html               interactive 3D viewer (open in a browser)
"""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from meshnet.compress import Compressor, compress_file  # noqa: E402
from meshnet.mesh_ops import all_metrics, save_off  # noqa: E402
from meshnet.render import draw_mesh, original_error  # noqa: E402


def html_viewer(meshes: dict, path: Path):
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    fig = make_subplots(rows=1, cols=len(meshes), specs=[[{"type": "scene"}] * len(meshes)],
                        subplot_titles=list(meshes))
    for i, m in enumerate(meshes.values(), 1):
        v, f = m.vertices, m.faces
        fig.add_trace(go.Mesh3d(x=v[:, 0], y=v[:, 1], z=v[:, 2], i=f[:, 0], j=f[:, 1], k=f[:, 2],
                                color="lightsteelblue", flatshading=True,
                                lighting=dict(ambient=0.4, diffuse=0.8, specular=0.2)),
                      row=1, col=i)
        # wireframe of the compressed meshes
        if i > 1:
            e = m.edges_unique
            xs = np.stack([v[e[:, 0]], v[e[:, 1]], np.full((len(e), 3), np.nan)], 1).reshape(-1, 3)
            fig.add_trace(go.Scatter3d(x=xs[:, 0], y=xs[:, 1], z=xs[:, 2], mode="lines",
                                       line=dict(color="black", width=1), hoverinfo="skip"),
                          row=1, col=i)
    for i in range(1, len(meshes) + 1):
        key = "scene" if i == 1 else f"scene{i}"
        fig.layout[key].update(aspectmode="cube",
                               **{a: dict(range=[-1.05, 1.05], visible=False)
                                  for a in ("xaxis", "yaxis", "zaxis")})
    fig.update_layout(showlegend=False, height=600, margin=dict(l=0, r=0, t=40, b=0))
    fig.write_html(path, include_plotlyjs="cdn")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mesh")
    ap.add_argument("--collapse", default="runs/collapse/last.pt", help="compressing network")
    ap.add_argument("--refine", default="runs/refine/last.pt", help="correction network")
    ap.add_argument("--budget", type=float, default=0.1,
                    help="allowed growth of the Chamfer distance / normal error vs QEM")
    ap.add_argument("--ratio", type=float, default=0.10)
    ap.add_argument("--out", default="results/demo")
    ap.add_argument("--no-html", action="store_true")
    args = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    name = Path(args.mesh).stem

    comp = Compressor(args.collapse, args.refine, args.budget, dev)
    orig, qem, net, t = compress_file(args.mesh, comp, args.ratio)
    save_off(qem, out / f"{name}_qem.off")
    save_off(net, out / f"{name}_net.off")

    print(f"{name}: original V={len(orig.vertices)} F={len(orig.faces)}")
    print(f"{'':20s} {'F':>6s} {'kompresja':>10s} {'Chamfer':>9s} {'Hausdorff':>10s} "
          f"{'RMSE kąt.':>10s} {'czas':>7s}")
    rows = {}
    net_label = "nasza sieć"
    for label, mesh, tt in (("decimate_mesh", qem, t["qem_s"]), (net_label, net, t["qem_s"] + t["net_s"])):
        r = rows[label] = all_metrics(orig, mesh)
        print(f"{label:20s} {r['F']:6d} {r['compression']:10.2f} {r['chamfer']:9.4f} "
              f"{r['hausdorff']:10.4f} {r['angle_rmse']:9.2f}° {tt:6.2f}s")

    fig = plt.figure(figsize=(15, 6.2))
    panels = [("oryginał", orig, None), ("decimate_mesh 10%", qem, rows["decimate_mesh"]),
              (net_label, net, rows[net_label])]
    for j, (lab, m, r) in enumerate(panels):
        ax = fig.add_subplot(2, 3, j + 1, projection="3d")
        draw_mesh(ax, m, edges=j > 0 and len(m.faces) < 4000)
        ax.set_title(lab + (f"\nF={len(m.faces)}  kompr.={r['compression']:.1f}  CD={r['chamfer']:.4f}  RMSE∠={r['angle_rmse']:.1f}°"
                            if r else f"\nF={len(m.faces)}"), fontsize=9)
    errs = [original_error(orig, qem), original_error(orig, net)]
    vmax = max(np.percentile(e, 98) for e in errs)
    for j, (lab, e) in enumerate(zip(["błąd decimate_mesh (na oryginale)", f"błąd: {net_label}"], errs)):
        ax = fig.add_subplot(2, 3, 5 + j, projection="3d")
        draw_mesh(ax, orig, values=e, vmin=0, vmax=vmax)
        ax.set_title(f"{lab}\nśr. odl. {e.mean():.4f}", fontsize=9)
    fig.tight_layout()
    cax = fig.add_axes([0.08, 0.12, 0.015, 0.3])
    sm = plt.cm.ScalarMappable(norm=plt.Normalize(0, vmax), cmap="magma_r")
    fig.colorbar(sm, cax=cax, label="odległość punktu oryginału\nod siatki skompresowanej")
    fig.savefig(out / f"{name}_comparison.png", dpi=110)
    print("->", out / f"{name}_comparison.png")
    if not args.no_html:
        html_viewer({"oryginał": orig, "decimate_mesh 10%": qem, net_label: net},
                    out / f"{name}_viewer.html")
        print("->", out / f"{name}_viewer.html")


if __name__ == "__main__":
    main()
