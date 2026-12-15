"""Figures for the documentation (docs/figures/*.png)."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import trimesh  # noqa: E402

from meshnet.data import RATIOS, ratio_tag  # noqa: E402
from meshnet.render import draw_mesh, original_error  # noqa: E402

LABELS = {"original": "oryginał", "QEM": "QEM 10%", "direct": "optymalizacja per-siatka"}


def load(path):
    return trimesh.load(path, force="mesh", process=False)


def comparison(res: Path, figs: Path, methods, names, out_name, df):
    cols = ["original"] + methods
    fig = plt.figure(figsize=(3.0 * len(cols), 2.9 * len(names)))
    for i, name in enumerate(names):
        for j, m in enumerate(cols):
            ax = fig.add_subplot(len(names), len(cols), i * len(cols) + j + 1, projection="3d")
            mesh = load(res / "meshes" / m / f"{name}.off")
            draw_mesh(ax, mesh, edges=m != "original" and len(mesh.faces) < 3000)
            title = f"{LABELS.get(m, m)}\nF={len(mesh.faces)}"
            if m != "original":
                r = df[(df.name == name) & (df.method == m)].iloc[0]
                title += f"  CD={r.chamfer:.4f}  RMSE∠={r.angle_rmse:.1f}°"
            else:
                title = f"{name}\n" + title
            ax.set_title(title, fontsize=8)
    fig.tight_layout()
    fig.savefig(figs / out_name, dpi=110)
    plt.close(fig)


def error_maps(res: Path, figs: Path, methods, names):
    """The ORIGINAL surface colored by its distance to the compressed mesh."""
    fig = plt.figure(figsize=(3.2 * len(methods), 3.0 * len(names)))
    for i, name in enumerate(names):
        orig = load(res / "meshes" / "original" / f"{name}.off")
        errs = [original_error(orig, load(res / "meshes" / m / f"{name}.off")) for m in methods]
        vmax = max(np.percentile(e, 98) for e in errs)
        for j, (m, e) in enumerate(zip(methods, errs)):
            ax = fig.add_subplot(len(names), len(methods), i * len(methods) + j + 1,
                                 projection="3d")
            draw_mesh(ax, orig, values=e, vmin=0, vmax=vmax)
            ax.set_title(f"{name}: {LABELS.get(m, m)}\nśr. odl. {e.mean():.4f} (skala 0–{vmax:.3f})",
                         fontsize=8)
    fig.tight_layout()
    fig.savefig(figs / "error_maps.png", dpi=110)
    plt.close(fig)


def per_mesh_bars(df, figs, methods):
    names = list(dict.fromkeys(df.name))
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.2))
    width = 0.8 / len(methods)
    for ax, (col, lab) in zip(axes, [("chamfer", "odległość Chamfera ↓"),
                                     ("angle_rmse", "kątowe RMSE [°] ↓")]):
        for k, m in enumerate(methods):
            vals = [df[(df.name == n) & (df.method == m)][col].iloc[0] for n in names]
            ax.bar(np.arange(len(names)) + (k - (len(methods) - 1) / 2) * width, vals, width,
                   label=LABELS.get(m, m))
        ax.set_xticks(np.arange(len(names)))
        ax.set_xticklabels(names, rotation=40, ha="right", fontsize=8)
        ax.set_ylabel(lab)
        if col == "chamfer":
            ax.set_yscale("log")
        ax.grid(axis="y", alpha=0.3)
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(figs / "metrics_per_mesh.png", dpi=130)
    plt.close(fig)


RD_METHODS = (("QEM", "o-"), ("QEM + sieć", "s-"), ("QEM + sieć + weryfikacja", "^--"))


def rate_distortion(res, figs):
    p = res / "rate_distortion.csv"
    if not p.exists():
        return
    rd = pd.read_csv(p)
    names = list(dict.fromkeys(rd.name))
    fig, axes = plt.subplots(2, 5, figsize=(17, 6.5))
    for ax, name in zip(axes.flat, names):
        for m, mk in RD_METHODS:
            d = rd[(rd.name == name) & (rd.method == m)].sort_values("compression")
            ax.plot(d.compression, d.chamfer, mk, label=m, ms=4)
        ax.set_title(name, fontsize=9)
        ax.set_yscale("log")
        ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.tick_params(labelsize=7)
        ax.grid(alpha=0.3, which="both")
    for ax in axes[:, 0]:
        ax.set_ylabel("Chamfer ↓")
    for ax in axes[-1]:
        ax.set_xlabel("stopień kompresji →")
    axes[0, 0].legend(fontsize=8)
    fig.suptitle("Rate–distortion: wszystkie stopnie decymacji (2,5–20%) dla każdej siatki testowej")
    fig.tight_layout()
    fig.savefig(figs / "rate_distortion.png", dpi=120)
    plt.close(fig)

    # aggregated: geometric mean over meshes for every ratio
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for m, mk in RD_METHODS:
        g = rd[rd.method == m].groupby("ratio")
        comp = g.compression.apply(lambda x: np.exp(np.log(x).mean()))
        cd = g.chamfer.apply(lambda x: np.exp(np.log(x).mean()))
        ang = g.angle_rmse.mean()
        axes[0].plot(comp, cd, mk, label=m)
        axes[1].plot(comp, ang, mk, label=m)
        for r, x, y in zip(comp.index, comp, cd):
            axes[0].annotate(f"{r * 100:g}%", (x, y), fontsize=7, xytext=(3, 3),
                             textcoords="offset points")
    axes[0].set_ylabel("Chamfer (śr. geometryczna) ↓"); axes[0].set_yscale("log")
    axes[1].set_ylabel("kątowe RMSE [°] (średnia) ↓")
    for ax in axes:
        ax.set_xlabel("stopień kompresji (śr. geometryczna) →"); ax.grid(alpha=0.3); ax.legend()
    fig.tight_layout()
    fig.savefig(figs / "rate_distortion_mean.png", dpi=130)
    plt.close(fig)


def quantization(res, figs):
    p = res / "quantization.csv"
    if not p.exists():
        return
    q = pd.read_csv(p)
    g = q.groupby(["digits", "method"])[["compression", "chamfer"]].mean().reset_index()
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    digits = sorted(g.digits.unique(), reverse=True)
    for k, m in enumerate(["QEM", "QEM + sieć + weryfikacja"]):
        d = g[g.method == m].set_index("digits").loc[digits]
        x = np.arange(len(digits)) + (k - 0.5) * 0.38
        axes[0].bar(x, d.compression, 0.38, label=m)
        axes[1].bar(x, d.chamfer, 0.38, label=m)
    for ax, lab in zip(axes, ["średni stopień kompresji →", "średni Chamfer ↓"]):
        ax.set_xticks(np.arange(len(digits)))
        ax.set_xticklabels([f"{d} cyfr" for d in digits])
        ax.set_ylabel(lab); ax.grid(axis="y", alpha=0.3); ax.legend(fontsize=8)
    fig.suptitle("Precyzja zapisu współrzędnych w pliku .off (10% ścian)")
    fig.tight_layout()
    fig.savefig(figs / "quantization.png", dpi=130)
    plt.close(fig)


def decimation_floor(data, figs):
    st = pd.read_csv(Path(data) / "stats.csv")
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for _, r in st.iterrows():
        target = [r.orig_F * x for x in RATIOS]
        got = [r.get(f"F_{ratio_tag(x)}", np.nan) for x in RATIOS]
        ax.plot(np.array(RATIOS) * 100, np.array(got) / r.orig_F * 100, "-",
                color="C3" if r.split == "test" else "0.6", alpha=0.8 if r.split == "test" else 0.4,
                lw=1.3 if r.split == "test" else 0.8)
    ax.plot([0, 20], [0, 20], "k--", label="cel (idealna decymacja)")
    ax.plot([], [], color="C3", label="siatki testowe"); ax.plot([], [], color="0.6", label="siatki treningowe")
    ax.set_xlabel("docelowy % ścian (ratio)"); ax.set_ylabel("uzyskany % ścian")
    ax.set_yscale("log"); ax.grid(alpha=0.3, which="both"); ax.legend()
    ax.set_title("QEM (fast_simplification) często nie osiąga zadanej liczby ścian")
    fig.tight_layout()
    fig.savefig(figs / "decimation_floor.png", dpi=130)
    plt.close(fig)


def training_curves(runs, figs):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for run in runs:
        p = Path(run) / "history.json"
        if not p.exists():
            continue
        h = pd.DataFrame(json.loads(p.read_text()))
        key = "val" if "val_chamfer" in h else "test"
        lab = Path(run).name + (" (test – tylko podgląd)" if key == "test" else " (walidacja)")
        ls = "--" if key == "test" else "-"
        for ax, k in zip(axes, ("chamfer", "normal")):
            col = f"{key}_{k}_ratio"
            if col in h:
                ax.plot(h.step, h[col], ls, label=lab)
    axes[0].set_ylabel("Chamfer sieci / Chamfer QEM (śr. geom.) ↓")
    axes[1].set_ylabel("składnik normalnych sieci / QEM ↓")
    for ax in axes:
        ax.axhline(1, color="k", ls=":", lw=0.8)
        ax.set_xlabel("krok"); ax.grid(alpha=0.3); ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(figs / "training_curves.png", dpi=130)
    plt.close(fig)


ABL_LABELS = {"QEM": "QEM 10%", "base": "sieć (bazowa)", "no_context": "bez dostępu\ndo oryginału",
              "iters1": "1 iteracja", "wn0": "w_n = 0", "wn1": "w_n = 1",
              "grad": "+ gradient\nnormalnych", "direct": "optymalizacja\nper-siatka"}


def ablations(res, figs):
    p = res / "ablations" / "per_mesh.csv"
    if not p.exists():
        return
    df = pd.read_csv(p)
    q = df[df.method == "QEM"].set_index("name")
    methods = [m for m in ABL_LABELS if m in set(df.method)]
    ratio, ang = [], []
    for m in methods:
        d = df[df.method == m].set_index("name")
        ratio.append(float(np.exp(np.log(d.chamfer / q.chamfer).mean())))
        ang.append(d.angle_rmse.mean())
    fig, axes = plt.subplots(1, 2, figsize=(13, 4))
    x = np.arange(len(methods))
    cols = ["0.6" if m == "QEM" else "C2" if m == "direct" else "C0" for m in methods]
    axes[0].bar(x, ratio, color=cols)
    axes[0].axhline(1, color="k", lw=0.8, ls="--")
    axes[0].set_ylabel("Chamfer / Chamfer QEM (śr. geom.) ↓")
    axes[1].bar(x, ang, color=cols)
    axes[1].set_ylabel("kątowe RMSE [°] (średnia) ↓")
    axes[1].set_ylim(min(ang) - 5, max(ang) + 3)
    for ax, vals, fmt in ((axes[0], ratio, "{:.3f}"), (axes[1], ang, "{:.1f}")):
        ax.set_xticks(x); ax.set_xticklabels([ABL_LABELS[m] for m in methods], fontsize=8)
        ax.grid(axis="y", alpha=0.3)
        for xi, v in zip(x, vals):
            ax.text(xi, v, fmt.format(v), ha="center", va="bottom", fontsize=8)
    fig.suptitle("Ablacje na zbiorze walidacyjnym (4. model każdej klasy, 10%)")
    fig.tight_layout()
    fig.savefig(figs / "ablations.png", dpi=130)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results", default="results")
    ap.add_argument("--data", default="data/processed")
    ap.add_argument("--figs", default="docs/figures")
    ap.add_argument("--main", default="sieć")
    ap.add_argument("--runs", nargs="*", default=[])
    args = ap.parse_args()
    res, figs = Path(args.results), Path(args.figs)
    figs.mkdir(parents=True, exist_ok=True)
    LABELS[args.main] = "QEM + sieć"
    LABELS[args.main + "_v"] = "QEM + sieć + weryfikacja"

    df = pd.read_csv(res / "per_mesh.csv")
    methods = [m for m in ["QEM", args.main, args.main + "_v", "direct"] if m in set(df.method)]
    names = list(dict.fromkeys(df.name))
    comparison(res, figs, methods, names[:5], "comparison_a.png", df)
    comparison(res, figs, methods, names[5:], "comparison_b.png", df)
    error_maps(res, figs, [m for m in methods if m != "direct"], names)
    per_mesh_bars(df, figs, methods)
    rate_distortion(res, figs)
    quantization(res, figs)
    decimation_floor(args.data, figs)
    training_curves(args.runs, figs)
    ablations(res, figs)
    print("figures in", figs)


if __name__ == "__main__":
    main()
