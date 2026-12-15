"""Figures for the documentation (docs/figures/*.png)."""

import argparse
import json
from pathlib import Path

import matplotlib
import matplotlib.ticker
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import trimesh  # noqa: E402

from meshnet.data import RATIOS, ratio_tag  # noqa: E402
from meshnet.render import draw_mesh  # noqa: E402

OURS = "net+refine"
EXAMPLES = ["dresser_0278", "desk_0255", "night_stand_0276", "toilet_0393"]
C_QEM, C_OURS = "#8a8f98", "#2f6fb0"


def load(path):
    return trimesh.load(path, process=False, force="mesh")


def examples(res: Path, data: Path, figs: Path, df: pd.DataFrame):
    fig = plt.figure(figsize=(12, 3.3 * len(EXAMPLES)))
    for i, name in enumerate(EXAMPLES):
        panels = [("oryginał", load(data / name / "orig.off"), None),
                  ("decimate_mesh 10%", load(res / "meshes" / "QEM" / f"{name}.off"), "QEM"),
                  ("nasza sieć", load(res / "meshes" / OURS / f"{name}.off"), OURS)]
        for j, (lab, m, method) in enumerate(panels):
            ax = fig.add_subplot(len(EXAMPLES), 3, 3 * i + j + 1, projection="3d")
            draw_mesh(ax, m, edges=j > 0)
            if method is None:
                title = f"{name} – oryginał\n{len(m.faces)} ścian"
            else:
                r = df[(df.name == name) & (df.method == method)].iloc[0]
                title = (f"{lab}: {len(m.faces)} ścian\nkompresja {r.compression:.1f}×, "
                         f"Chamfer {r.chamfer:.4f}, RMSE∠ {r.angle_rmse:.1f}°")
            ax.set_title(title, fontsize=9)
    fig.tight_layout()
    fig.savefig(figs / "examples.png", dpi=110)
    plt.close(fig)


def per_mesh(df: pd.DataFrame, figs: Path):
    names = list(dict.fromkeys(df.name))
    x = np.arange(len(names))
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    specs = [("compression", "stopień kompresji ↑", True),
             ("chamfer", "odległość Chamfera ↓", True),
             ("angle_rmse", "kątowe RMSE [°] ↓", False)]
    for ax, (col, lab, log) in zip(axes, specs):
        q = df[df.method == "QEM"].set_index("name").loc[names, col]
        o = df[df.method == OURS].set_index("name").loc[names, col]
        ax.bar(x - 0.2, q, 0.4, color=C_QEM, label="decimate_mesh 10%")
        ax.bar(x + 0.2, o, 0.4, color=C_OURS, label="nasza sieć")
        ax.set_xticks(x, [n.rsplit("_", 1)[0] for n in names], rotation=45, ha="right")
        ax.set_title(lab)
        if log:
            ax.set_yscale("log")
            if col == "compression":
                ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
                ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
                ax.set_yticks([1, 2, 5, 10, 20, 50])
        ax.grid(axis="y", alpha=0.3, which="both")
    axes[0].legend()
    fig.tight_layout()
    fig.savefig(figs / "per_mesh.png", dpi=130)
    plt.close(fig)


def rate_distortion(res: Path, df: pd.DataFrame, figs: Path):
    p = res / "rate_distortion.csv"
    if not p.exists():
        return
    rd = pd.read_csv(p)
    gmean = lambda x: float(np.exp(np.log(x).mean()))
    fig, ax = plt.subplots(figsize=(7, 4.6))
    q = rd[rd.method == "QEM"].groupby("param").agg(c=("compression", gmean), d=("chamfer", "mean"))
    ax.plot(q.c, q.d, "o-", color=C_QEM, label="decimate_mesh (ratio 2,5–20%)")
    # identical points (QEM stuck at its floor) get one joint label
    groups = {}
    for r, row in q.iterrows():
        groups.setdefault((round(row.c, 1), round(row.d, 3)), []).append(r)
    for (c, d), rs in groups.items():
        lab = f"{rs[0] * 100:g}%" if len(rs) == 1 else f"{rs[0] * 100:g}–{rs[-1] * 100:g}%"
        ax.annotate(lab.replace(".", ","), (c, d), textcoords="offset points", xytext=(5, 4),
                    fontsize=7, color=C_QEM)
    n = rd[rd.method == "net"].groupby("param").agg(c=("compression", gmean), d=("chamfer", "mean"))
    ax.plot(n.c, n.d, "s-", color="#7fb0dd", label="sieć kompresująca (budżet 5–40%, bez korekty)")
    for b, row in n.iterrows():
        ax.annotate(f"{b * 100:g}%", (row.c, row.d), textcoords="offset points", xytext=(5, -10),
                    fontsize=7, color="#4a86c0")
    o = df[df.method == OURS]
    ax.plot(gmean(o.compression), o.chamfer.mean(), "*", ms=15, color=C_OURS,
            label="nasza sieć (budżet 10% + korekta)")
    ax.set_xlabel("stopień kompresji (średnia geometryczna) ↑")
    ax.set_ylabel("odległość Chamfera (średnia) ↓")
    ax.set_title("Mniejszy plik przy tej samej jakości (10 siatek testowych)")
    ax.grid(alpha=0.3); ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(figs / "rate_distortion.png", dpi=130)
    plt.close(fig)


def decimation_floor(data: Path, figs: Path):
    st = pd.read_csv(data / "stats.csv")
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for _, r in st.iterrows():
        got = [r.get(f"F_{ratio_tag(x)}", np.nan) for x in RATIOS]
        test = r.split == "test"
        ax.plot(np.array(RATIOS) * 100, np.array(got) / r.orig_F * 100, "-",
                color="C3" if test else "0.6", alpha=0.8 if test else 0.4, lw=1.3 if test else 0.8)
    ax.plot([0, 20], [0, 20], "k--", label="cel (idealna decymacja)")
    ax.plot([], [], color="C3", label="siatki testowe"); ax.plot([], [], color="0.6", label="siatki treningowe")
    ax.set_xlabel("docelowy % ścian (ratio)"); ax.set_ylabel("uzyskany % ścian")
    ax.set_yscale("log"); ax.grid(alpha=0.3, which="both"); ax.legend()
    ax.set_title("decimate_mesh często nie osiąga zadanej liczby ścian")
    fig.tight_layout()
    fig.savefig(figs / "decimation_floor.png", dpi=130)
    plt.close(fig)


def training(runs: Path, figs: Path):
    final = runs / "collapse" / "history.json"
    dev = runs / "dev_collapse" / "history.json"
    if not (final.exists() and dev.exists()):
        return
    hd = pd.DataFrame(json.loads(dev.read_text()))
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    log = Path("logs/collapse.log")
    if log.exists():   # training loss printed every 50 steps, smoothed
        rows = [l.split() for l in log.read_text().splitlines() if l.startswith("step ")]
        tl = pd.Series([float(r[3]) for r in rows], index=[int(r[1]) for r in rows])
        axes[0].plot(tl.index, tl.rolling(10, min_periods=1).mean(), label="trening (40 siatek)")
    axes[0].plot(hd.step, hd.val_loss, "s-", label="walidacja (4. model każdej klasy)")
    axes[0].set_ylabel("strata (L1 w skali log)"); axes[0].legend()
    axes[1].plot(hd.step, hd.val_spearman, "s-", color="C1")
    axes[1].set_ylabel("korelacja rang: przewidziany vs prawdziwy koszt")
    axes[1].set_ylim(0, 1)
    for ax in axes:
        ax.set_xlabel("krok"); ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(figs / "training.png", dpi=130)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results/compress")
    ap.add_argument("--data", default="data/processed")
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--out", default="docs/figures")
    args = ap.parse_args()
    res, figs = Path(args.results), Path(args.out)
    figs.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(res / "per_mesh.csv")
    examples(res, Path(args.data), figs, df)
    per_mesh(df, figs)
    rate_distortion(res, df, figs)
    decimation_floor(Path(args.data), figs)
    training(Path(args.runs), figs)
    print("figures ->", figs)


if __name__ == "__main__":
    main()
