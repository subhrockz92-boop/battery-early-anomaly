"""Phase 1.4: regenerate every results figure from the registry CSVs, as vector PDFs in paper/figures/.

Rules (R11, R24): paper names only (revision/names.py), axis labels in words with units, every font
>= 8 pt at the printed size (figures are drawn at their final size: 3.5 in = one IEEE column),
colour-blind-safe categorical palette in a fixed order (method -> colour never changes between figures),
and a second channel on every series (line style + marker; hatching on bars) so the figure reads in
greyscale. Each figure also writes <name>.sources.json with the SHA-256 of the CSVs it was drawn from,
so check_numbers.py can detect a figure that is older than its data.

Run from the project root:   python revision/make_figures.py [--png DIR]   (PNG previews optional)
"""
import argparse
import hashlib
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import names  # noqa: E402
from fmt import R, dump, value  # noqa: E402
from registry import OUTDIR, load  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "paper" / "figures"
COL_W = 3.5                     # in, one IEEE column
C = "R00_v2"

# reference categorical palette (dataviz skill, light mode), fixed order
SLOT = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK, INK2, GRID = "#191919", "#666666", "#d9d9d9"
STYLE = {   # method -> (colour, line style, marker); colour follows the entity in every figure
    "pca_drift": (SLOT[0], "-", "o"),
    "dq_logvar": (SLOT[1], (0, (4, 1.5)), "s"),
    "shape_only": (SLOT[1], (0, (4, 1.5)), "s"),
    "capacity_slope": (SLOT[2], (0, (1, 1.2)), "v"),
    "isolation_forest": (SLOT[3], (0, (5, 1.5, 1, 1.5)), "D"),
    "lof": (SLOT[4], (0, (3, 1, 1, 1, 1, 1)), "P"),
    "logreg_SUPERVISED": (SLOT[5], (0, (2, 1)), "^"),
    "holt[cap]": (SLOT[6], (0, (6, 2)), "X"),
    "mahalanobis": (SLOT[7], (0, (1, 2)), "h"),
    "shift_only": (SLOT[6], "-", None),
}
HATCH = {"shape_only": "////", "shift_only": "....", "pca_drift": None}


def setup():
    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["STIXGeneral", "DejaVu Serif"], "mathtext.fontset": "stix",
        "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8.5, "xtick.labelsize": 8, "ytick.labelsize": 8,
        "legend.fontsize": 8, "legend.frameon": False, "axes.linewidth": 0.6, "axes.edgecolor": INK2,
        "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
        "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "axes.grid.axis": "y",
        "grid.color": GRID, "grid.linewidth": 0.5, "grid.linestyle": "-", "lines.linewidth": 1.3,
        "lines.markersize": 4, "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.bbox": "tight",
        "savefig.pad_inches": 0.02, "hatch.linewidth": 0.6,
    })


def sources(csvs):
    return {c: hashlib.sha256((OUTDIR / f"{c}.csv").read_bytes()).hexdigest() for c in csvs}


def pdf_width_in(path):
    """Width of a single-page PDF in inches, from its /MediaBox."""
    m = re.search(rb"/MediaBox\s*\[\s*([\d.-]+)\s+([\d.-]+)\s+([\d.-]+)\s+([\d.-]+)", Path(path).read_bytes())
    return (float(m.group(3)) - float(m.group(1))) / 72


def save(fig, name, csvs, png_dir=None):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.pdf", metadata={"CreationDate": None})     # no timestamp: identical bytes on rebuild
    w = pdf_width_in(OUT / f"{name}.pdf")
    assert w <= COL_W + 0.02, f"{name}: {w:.2f} in wide > {COL_W} in column: fonts would print below 8 pt"
    if png_dir:
        fig.savefig(Path(png_dir) / f"{name}.png", dpi=220)
    plt.close(fig)
    dump({"figure": f"{name}.pdf", "sources": sources(csvs)}, OUT / f"{name}.sources.json")
    print(f"Saved {OUT / name}.pdf")


def chance(ax):
    ax.axhline(0.5, color=INK2, lw=0.6, zorder=0)


def line(ax, x, y, m, lw=None, label=True):
    c, ls, mk = STYLE[m]
    ax.plot(x, y, color=c, ls=ls, marker=mk, lw=lw or (2.2 if m == "pca_drift" else 1.2),
            ms=4.5 if m == "pca_drift" else 3.8, label=names.method(m) if label else None,
            zorder=3 if m == "pca_drift" else 2)


# ------------------------------------------------------------------ Fig. 2: learned drift shapes
def fig2(png=None):
    comp = pd.read_csv(OUTDIR / f"{C}_pca_components.csv")
    fig, ax = plt.subplots(figsize=(COL_W, 2.2))
    styles = ["-", (0, (4, 1.5)), (0, (1, 1.2)), (0, (5, 1.5, 1, 1.5)), (0, (2, 1))]
    for k in range(5):
        r = value(R(C, method="pca_drift", metric="explained_variance_ratio", split="train", key=f"PC{k + 1}"))
        ax.plot(comp["voltage"], comp[f"PC{k + 1}"], color=SLOT[k], ls=styles[k], lw=1.4 if k < 2 else 1.0,
                label=f"PC{k + 1} ({100 * r:.1f}%)")
    ax.axhline(0, color=INK2, lw=0.5, zorder=0)
    ax.invert_xaxis()
    ax.set(xlabel="Voltage (V)", ylabel="Loading (unit-norm shape)")
    ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.28), handlelength=2.4, columnspacing=1.0)
    save(fig, "fig2_drift_shapes", [C, f"{C}_pca_components"], png)


# ------------------------------------------------------------------ Fig. 3: AUC vs N, Severson
FIG3 = ["pca_drift", "dq_logvar", "holt[cap]", "logreg_SUPERVISED", "capacity_slope", "isolation_forest"]


def fig3(png=None):
    Ns = [20, 40, 60, 100]
    fig, axes = plt.subplots(1, 2, figsize=(COL_W, 2.5), sharey=True)
    for ax, split in zip(axes, ["test", "validation"]):
        for m in FIG3:
            line(ax, Ns, [value(R(C, method=m, metric="auc_batchsafe", split=split, N=N)) for N in Ns], m)
        chance(ax)
        ax.set(title=names.SPLIT_LONG[split].replace("--", "–"), xlabel="Cycles used, $N$", xticks=Ns,
               ylim=(0.2, 1.02))
    axes[0].set_ylabel("Batch-safe AUC")
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.2), handlelength=2.6)
    fig.tight_layout(w_pad=0.6)
    save(fig, "fig3_auc_vs_n", [C], png)


# ------------------------------------------------------------------ Fig. 4: HUST, pre-registered
def fig4(png=None):
    df = load(C)
    fig, ax = plt.subplots(figsize=(COL_W, 2.5))
    for m in ["pca_drift", "dq_logvar", "isolation_forest", "capacity_slope"]:
        t = df[(df.dataset == "hust") & (df.metric == "auc") & (df.key == "charge1c") & (df.method == m)].sort_values("N")
        c = STYLE[m][0]
        ax.fill_between(t.N.astype(int), t.ci_low, t.ci_high, color=c, alpha=0.12, lw=0, zorder=1)
        line(ax, t.N.astype(int), t.value, m)
    chance(ax)
    ax.axvline(100, color=INK2, lw=0.6, zorder=0)
    ax.text(97, 0.03, "pre-registered\ncheckpoint", fontsize=8, color=INK2, va="bottom", ha="right")
    ax.set(xlabel="Cycles used, $N$", ylabel="AUC, 1C charge segment", ylim=(0, 1.02),
           xticks=[20, 50, 100, 150, 200])
    ax.legend(loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.5), handlelength=2.6)
    save(fig, "fig4_hust_auc_vs_n", [C], png)


# ------------------------------------------------------------------ Fig. 5: which part of the drift
def fig5(png=None):
    groups = [("Severson\ntest\n$N = 60$", dict(split="test", N=60, metric="auc_batchsafe")),
              ("Validation\nset\n$N = 60$", dict(split="validation", N=60, metric="auc_batchsafe")),
              ("HUST\ncharge\n$N = 100$", dict(dataset="hust", split="hust", N=100, metric="auc", key="charge1c")),
              ("HUST\ndischarge\n$N = 100$", dict(dataset="hust", split="hust", N=100, metric="auc", key="dis_stage3"))]
    bars = ["shape_only", "shift_only", "pca_drift"]
    fig, ax = plt.subplots(figsize=(COL_W, 2.3))
    w = 0.26
    for j, m in enumerate(bars):
        vals = [value(R(C, method=m, **q)) for _, q in groups]
        ax.bar(np.arange(len(groups)) + (j - 1) * w, vals, w * 0.92, color=STYLE[m][0], hatch=HATCH[m],
               edgecolor="white", linewidth=0.4, label=names.method(m), zorder=2)
    chance(ax)
    ax.set_xticks(np.arange(len(groups)), [g for g, _ in groups])
    ax.tick_params(axis="x", length=0)
    ax.set(ylabel="AUC", ylim=(0, 1.0))
    ax.legend(loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.72), handlelength=1.6, columnspacing=0.9)
    save(fig, "fig5_drift_parts", [C], png)


# ------------------------------------------------------------------ Fig. 6: conformal alarms
def fig6(png=None):
    df = load(C)
    series = [("HUST, $N = 150$", dict(dataset="hust", split="hust", N=150), SLOT[0], "-", "o"),
              ("Severson test, $N = 40$", dict(dataset="severson", split="test", N=40), SLOT[1], (0, (4, 1.5)), "s"),
              ("Validation, $N = 60$", dict(dataset="severson", split="validation", N=60), SLOT[2], (0, (1, 1.2)), "^")]
    fig, axes = plt.subplots(1, 2, figsize=(COL_W, 2.3))
    for lab, q, c, ls, mk in series:
        m = np.ones(len(df), bool)
        for k, v in q.items():
            m &= (df[k].astype(str) == str(v)).to_numpy()
        t = df[m & (df.method == "pca_drift")]
        a = t[t.metric == "alarm_false_pct"].assign(alpha=lambda d: d.key.str.slice(6).astype(float)).sort_values("alpha")
        cg = t[t.metric == "alarm_caught_pct"].assign(alpha=lambda d: d.key.str.slice(6).astype(float)).sort_values("alpha")
        a, cg = a[a.alpha.round(2).isin(np.round(np.arange(0.02, 0.41, 0.02), 2))], cg[cg.alpha.round(2).isin(np.round(np.arange(0.02, 0.41, 0.02), 2))]
        axes[0].plot(100 * a.alpha, a.value, color=c, ls=ls, marker=mk, ms=2.8, lw=1.2, label=lab)
        axes[1].plot(100 * cg.alpha, cg.value, color=c, ls=ls, marker=mk, ms=2.8, lw=1.2, label=lab)
    axes[0].plot([0, 40], [0, 40], color=INK2, lw=0.6, zorder=0, label="Target")
    axes[0].set(title="False alarms", xlabel="Target rate (%)", ylabel="Observed rate (%)", xlim=(0, 41), ylim=(0, 41))
    axes[1].set(title="Short-lived cells caught", xlabel="Target rate (%)", ylabel="Caught (%)", xlim=(0, 41), ylim=(0, 102))
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.2), handlelength=2.6)
    fig.tight_layout(w_pad=1.0)
    save(fig, "fig6_alarms", [C], png)


# ------------------------------------------------------------------ E1 figure: original metric vs batch membership
def fig_e1(png=None):
    csv = "E1_confound"
    df = load(csv)
    ms = ["pca_drift", "dq_logvar", "holt[cap]", "logreg_SUPERVISED", "capacity_slope", "isolation_forest",
          "lof", "mahalanobis"]
    fig, ax = plt.subplots(figsize=(COL_W, 3.3))
    ax.plot([0, 1], [0, 1], color=INK2, lw=0.6, zorder=0)
    ax.text(0.97, 0.90, "$y = x$", color=INK2, ha="right", fontsize=8)
    for m in ms:
        t = df[(df.method == m) & (df.split == "test")]
        x = t[t.metric == "auc_pooled_550"].set_index("N").value.dropna()
        y = t[t.metric == "auc_batch2_membership"].set_index("N").value.dropna()
        Ns = sorted(set(x.index) & set(y.index))
        c, ls, mk = STYLE[m]
        ax.plot(x.loc[Ns], y.loc[Ns], color=c, ls=ls, lw=0.8, zorder=2)
        ax.scatter(x.loc[Ns[1:]], y.loc[Ns[1:]], color=c, marker=mk, s=16, zorder=3, label=names.method(m),
                   edgecolors="white", linewidths=0.4)
        ax.scatter(x.loc[Ns[:1]], y.loc[Ns[:1]], facecolors="white", edgecolors=c, marker=mk, s=16, lw=0.9, zorder=3)
    b = df[(df.method == "batch2_indicator") & (df.split == "test")]
    bx, by = b[b.metric == "auc_pooled_550"].value.iloc[0], b[b.metric == "auc_batch2_membership"].value.iloc[0]
    ax.scatter([bx], [by], marker="*", s=60, color=INK, zorder=4, label="Batch-2 indicator")
    ax.set(xlabel="Original AUC (lifetime < 550 cycles, test set)", ylabel="AUC for 'cell is in batch 2'",
           xlim=(0.2, 1.0), ylim=(0.2, 1.03), aspect="equal")
    ax.grid(axis="x", color=GRID, lw=0.5)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, handlelength=1.2, columnspacing=1.0,
              labelspacing=0.4)
    save(fig, "fig_e1_confound", [csv], png)


# ------------------------------------------------------------------ E9 figure: distance from the centre (R18)
def fig_e9(png=None):
    csv = "E9_distance"
    df = load(csv)
    d = df[df.metric == "distance"].copy()
    d["short"] = d.notes.str.contains("short_rel=1")
    fig, axes = plt.subplots(1, 2, figsize=(COL_W, 2.4), sharey=True)
    rng = np.random.default_rng(2027)
    for ax, sp in zip(axes, ["test", "validation"]):
        for i, N in enumerate([40, 60, 100]):
            for j, (short, c, mk) in enumerate([(True, SLOT[1], "s"), (False, SLOT[0], "o")]):
                v = d[(d.split == sp) & (d.N == N) & (d.short == short)].value.to_numpy()
                x = i + (j - 0.5) * 0.36
                ax.boxplot(v, positions=[x], widths=0.28, showfliers=False, patch_artist=True,
                           boxprops=dict(facecolor="none", edgecolor=INK2, lw=0.6), medianprops=dict(color=INK, lw=1.0),
                           whiskerprops=dict(color=INK2, lw=0.6), capprops=dict(color=INK2, lw=0.6))
                ax.scatter(x + rng.uniform(-0.08, 0.08, len(v)), v, s=7, color=c, marker=mk, alpha=0.75, lw=0,
                           zorder=3, label=("Short-lived" if short else "Other cells") if i == 0 else None)
        ax.set_yscale("log")
        ax.set_xticks(range(3), ["40", "60", "100"])
        ax.set(title=names.SPLIT_LONG[sp].replace("--", "\u2013"), xlabel="Cycles used, $N$")
    axes[0].set_ylabel("Distance from training centre\n(training SDs, log scale)")
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.1), markerscale=1.6)
    fig.tight_layout(w_pad=0.5)
    save(fig, "fig_e9_distance", [csv], png)


# ------------------------------------------------------------------ E11 figure: PC amounts vs physical quantities
def fig_e11(png=None):
    P = pd.read_csv(OUTDIR / "E11_points.csv")
    reg = load("E11_components_physical")
    fig, axes = plt.subplots(1, 2, figsize=(COL_W, 2.2))
    for ax, z, q, xl, (tx, ty, ha, va) in [
            (axes[0], "z1", "cap_loss", "Capacity loss\nsince cycle 10 (mAh)", (0.04, 0.04, "left", "bottom")),
            (axes[1], "z2", "peak_shift_mV", "dQ/dV peak shift\nsince cycle 10 (mV)", (0.97, 0.04, "right", "bottom"))]:
        x = P[q] * (1000 if q == "cap_loss" else 1)
        ax.scatter(x, P[f"main W|{z}"], s=1.2, color=SLOT[0], alpha=0.35, lw=0, rasterized=True)
        r = reg[(reg.method == f"pca_{z}") & (reg.input == q) & (reg.key == "main W")]
        rp = r[r.metric == "spearman_pooled"].value.iloc[0]
        rw = r[r.metric == "spearman_within_cell_median"].value.iloc[0]
        fm = lambda v: f"{v:.2f}".replace("-", "\u2212")  # noqa: E731
        ax.text(tx, ty, f"$\\rho$ = {fm(rp)} pooled\n{fm(rw)} within cell", transform=ax.transAxes,
                va=va, ha=ha, fontsize=8, color=INK)
        ax.set(xlabel=xl, ylabel=f"PC{z[1]} amount, $z_{z[1]}$")
        ax.grid(axis="x", color=GRID, lw=0.5)
    fig.tight_layout(w_pad=0.8)
    save(fig, "fig_e11_components", ["E11_components_physical"], png)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--png", help="also write PNG previews to this directory")
    a = ap.parse_args()
    if a.png:
        Path(a.png).mkdir(parents=True, exist_ok=True)
    setup()
    for f in [fig2, fig3, fig4, fig5, fig6, fig_e1, fig_e9, fig_e11]:
        f(a.png)


if __name__ == "__main__":
    main()
