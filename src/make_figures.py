"""Figures 1-9 for the VertebraDiff paper, built ONLY from the files in the results bundle.
Usage: python src/make_figures.py <bundle_root>   (folder that contains outputs/ and data/processed/meta.csv)"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from sklearn.metrics import confusion_matrix, roc_curve, auc

ROOT = Path(sys.argv[1] if len(sys.argv) > 1 else ".")
RES = ROOT / "outputs" / "results"
FIG = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "figures"
FIG.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.size": 9, "font.family": "DejaVu Sans", "axes.spines.top": False,
                     "axes.spines.right": False, "savefig.dpi": 300, "savefig.bbox": "tight"})
OURS = "VertebraDiff (ours)"
C_OURS, C_BASE, C_ABL = "#C0392B", "#7F8C8D", "#2E86C1"
GR = ["G0 healthy", "G1 mild", "G2 moderate", "G3 severe"]
EXISTING = ["ERM", "ERM+Aug", "ROS", "Focal", "CB-Focal", "LDAM-DRW", "Mixup", "cGAN-Aug", "cDDPM-Aug"]


def slug(n):
    return "".join(c if c.isalnum() else "_" for c in n).strip("_")


def img(ax, x, title=None, mask=None):
    ax.imshow(np.asarray(x, np.float32), cmap="gray", vmin=-1, vmax=1)
    if mask is not None:
        ax.contour(mask[0], levels=[0.5], colors="#E74C3C", linewidths=0.7)
        ax.contour(mask[1], levels=[0.5], colors="#F1C40F", linewidths=0.5)
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    if title:
        ax.set_title(title, fontsize=7)


def fig1_architecture():
    fig, ax = plt.subplots(figsize=(12, 6.2))
    ax.set_xlim(0, 120); ax.set_ylim(0, 62); ax.axis("off")

    def box(x, y, w, h, text, fc, fs=7.6, bold=False):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.2", fc=fc, ec="#2C3E50", lw=0.9))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, wrap=True,
                fontweight="bold" if bold else "normal")

    def arr(x0, y0, x1, y1, c="#2C3E50"):
        ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=10, lw=1.0, color=c))

    def stage(x, y, w, h, t):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3", fc="none", ec="#95A5A6", ls="--", lw=0.8))
        ax.text(x + 1, y + h - 1.6, t, fontsize=8.5, fontweight="bold", color="#34495E")

    stage(1, 33, 30, 28, "A  Data & anatomy (VerSe'19/'20)")
    box(3, 50, 26, 6, "CT volumes + vertebra masks\n(1 mm iso, bone window)", "#EBF5FB")
    box(3, 41.5, 26, 6, "2.5D sagittal patch x0 (3x64x64)\n+ anatomy mask M (target, neighbours)", "#EBF5FB", fs=7)
    box(3, 34.5, 26, 5, "Genant grade y, sex, vendor, region\nbias cells c=(y,sex,vendor)", "#EBF5FB")
    arr(16, 50, 16, 47.8); arr(16, 41.5, 16, 39.8)

    stage(33, 33, 50, 28, "B  VertebraDiff generator (trained per fold)")
    box(35, 50, 14, 6, "Forward noising\n$x_t$ (Eq. 1)", "#FDEDEC")
    box(51, 50, 14, 6, "Concat $[x_t, M]$\n(anatomy channels)", "#FDEDEC")
    box(67, 50, 14, 6, "U-Net $\epsilon_\\theta$\n+ self-attention", "#FDEDEC", bold=True)
    box(51, 41.5, 30, 6, "Ordinal grade embedding $e(y)=v_0+\sum_k v_k$\n+ sex/vendor/region tokens (Eq. 2)", "#FDEDEC")
    box(35, 34.5, 22, 5, "Endplate-weighted $\mathcal{L}_\epsilon$ (Eq. 3)\n+ morphology $\mathcal{L}_{mc}$ (Eq. 4)", "#FADBD8", fs=7.2)
    box(59, 34.5, 22, 5, "Bias-aware cell sampler $\pi_c$\n(Eq. 5) + CFG dropout", "#FADBD8", fs=7.2)
    box(35, 41.5, 14, 6, "Unlabelled VerSe'20\nanatomy prior", "#FDEDEC")
    arr(30, 44.5, 35, 52); arr(49, 53, 51, 53); arr(65, 53, 67, 53); arr(74, 47.5, 74, 50)
    arr(46, 39.5, 46, 41.5); arr(70, 39.5, 70, 41.5)

    stage(85, 33, 34, 28, "C  Morphometric counterfactuals")
    box(87, 50, 30, 6, "Healthy donor (G0) mask of the\nsame sex/vendor cell", "#EAFAF1")
    box(87, 41.5, 30, 6, "Genant operator $T_{\lambda^*,s}$\nwedge / biconcave / crush (Eqs. 6-7)", "#EAFAF1")
    box(87, 34.5, 30, 5, "Budget $n_{syn}(c)$ per rare cell (Eq. 9)", "#EAFAF1")
    arr(102, 50, 102, 47.5); arr(102, 41.5, 102, 39.5)

    stage(1, 1, 118, 30, "D  Synthesis, filtering and rare-fracture detection")
    box(3, 15.5, 25, 10, "Guided DDIM sampling\n$\\tilde{x}\sim p_\\theta(x\,|\,\\tilde{M},y,a)$\nclassifier-free guidance (Eq. 8)", "#FEF9E7")
    box(32, 15.5, 31, 10, "Anatomy-aware filter (Eqs. 10-11)\nfidelity $p_\phi(y|\\tilde{x})\geq\\tau$, ordinal consistency\nnovelty $d_{NN}\geq\delta\,\\tilde{d}$, anatomy Dice $\geq\kappa$", "#FEF9E7", fs=7.2)
    box(67, 15.5, 23, 10, "Augmented training set\nreal fold (Stage A) + accepted $\\tilde{x}$\ncell-balanced sampler (Eq. 12)", "#FEF9E7", fs=7.2)
    box(94, 15.5, 23, 10, "ResNet-18 Genant classifier\n$\\rightarrow$ grade probabilities\n(G0 / G1 / G2 / G3)", "#FEF9E7", bold=True)
    box(30, 3, 62, 8, "Evaluation: patient-level 5-fold CV x seeds | macro-AUROC, macro-F1, balanced accuracy\n"
                      "rare-grade sensitivity, AUPRC | subgroup fairness (EOD, worst group) | FID/KID, anatomy Dice", "#F4F6F7", fs=7)
    arr(58, 33, 20, 25.8); arr(102, 33, 24, 25.8)
    arr(28, 20.5, 32, 20.5); arr(63, 20.5, 67, 20.5); arr(90, 20.5, 94, 20.5); arr(105.5, 15.5, 92, 8)
    fig.savefig(FIG / "fig1_architecture.png")
    plt.close(fig)


def fig2_dataset(meta):
    lab = meta[meta.labelled == 1]
    fig, axs = plt.subplots(1, 3, figsize=(12, 3.4))
    ct = lab.groupby(["grade", "sex"]).size().unstack(fill_value=0)
    ct.index = [GR[i] for i in ct.index]
    ct.columns = ["female" if c == 0 else "male" if c == 1 else "unknown" for c in ct.columns]
    ct.plot.bar(ax=axs[0], color=["#AF7AC5", "#5DADE2", "#BDC3C7"][:ct.shape[1]], rot=20)
    axs[0].set_yscale("log"); axs[0].set_ylabel("vertebrae (log)"); axs[0].set_title("(a) Grade x sex")
    cv = lab[lab.vendor >= 0].groupby(["grade", "vendor"]).size().unstack(fill_value=0)
    cv.index = [GR[i] for i in cv.index]
    cv.columns = ["Philips" if c == 0 else "Siemens" for c in cv.columns]
    cv.plot.bar(ax=axs[1], color=["#48C9B0", "#F5B041"], rot=20)
    axs[1].set_yscale("log"); axs[1].set_title("(b) Grade x scanner vendor")
    mm = RES / "meta_morph.csv"
    if mm.exists():
        m = pd.read_csv(mm)
        m = m[m.labelled == 1]
        data = [m.loc[m.grade == g, "lam_mask"].dropna().values for g in range(4)]
        bp = axs[2].boxplot(data, tick_labels=["G0", "G1", "G2", "G3"], showfliers=False, patch_artist=True)
        for p, c in zip(bp["boxes"], ["#ABEBC6", "#F9E79F", "#F5CBA7", "#F1948A"]):
            p.set_facecolor(c)
        for th in (0.20, 0.25, 0.40):
            axs[2].axhline(th, ls=":", c="k", lw=0.7)
        axs[2].set_ylabel("height-loss index lambda(M) (Eq. 6)")
        axs[2].set_title("(c) Mask morphometry vs. radiologist grade")
    fig.tight_layout()
    fig.savefig(FIG / "fig2_dataset.png")
    plt.close(fig)


def fig3_counterfactuals():
    p = RES / "grid_small_f0.npz"
    if not p.exists():
        return
    d = np.load(p)
    X, M, g, donor = d["X"], d["M"], d["g"], d["donor"]
    n_per = int((g == 0).sum())
    cols = 6
    fig, axs = plt.subplots(4, cols, figsize=(cols * 1.6, 4 * 1.7))
    for c in range(cols):
        for r in range(4):
            idx = np.where(g == r)[0]
            i = idx[c % len(idx)]
            img(axs[r, c], X[i, 1], mask=M[i])
        axs[0, c].set_title(f"sample {c + 1}", fontsize=7)
    for r in range(4):
        axs[r, 0].set_ylabel(GR[r], fontsize=8)
        axs[r, 0].yaxis.set_visible(True); axs[r, 0].set_yticks([])
    fig.suptitle("VertebraDiff samples conditioned on healthy-donor anatomy deformed to each Genant grade "
                 "(red: target vertebra mask, yellow: neighbours)", fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "fig3_counterfactuals.png")
    plt.close(fig)


def fig4_samples():
    p = RES / "examples.npz"
    if not p.exists():
        return
    ex = np.load(p)
    rows = [("Real", None), ("cGAN-Aug", "cgan"), ("cDDPM-Aug", "cddpm"), ("VertebraDiff (ours)", "vdiff")]
    fig, axs = plt.subplots(len(rows), 9, figsize=(11, 5.2))
    for r, (name, key) in enumerate(rows):
        if key is None:
            imgs = [ex[f"real_g{g}"][k, 1] for g in (1, 2, 3) for k in range(3)]
            masks = [None] * 9
        else:
            if f"syn_{key}" not in ex:
                continue
            Xs, idx = ex[f"syn_{key}"], ex[f"syn_{key}_idx"]
            req = pd.read_csv(ROOT / "outputs" / "synthetic" / f"{key}_f0.csv")
            gg = req.grade.values[idx]
            imgs, masks = [], []
            for g in (1, 2, 3):
                sel = np.where(gg == g)[0][:3]
                for s in sel:
                    imgs.append(Xs[s, 1])
                    masks.append(ex[f"syn_{key}_masks"][s] if f"syn_{key}_masks" in ex else None)
                for _ in range(3 - len(sel)):
                    imgs.append(np.full((64, 64), -1.0)); masks.append(None)
        for c in range(9):
            img(axs[r, c], imgs[c], mask=masks[c], title=(GR[1 + c // 3] if r == 0 else None))
        axs[r, 0].set_ylabel(name, fontsize=8); axs[r, 0].yaxis.set_visible(True); axs[r, 0].set_yticks([])
    fig.tight_layout()
    fig.savefig(FIG / "fig4_samples.png")
    plt.close(fig)


def fig5_training_guidance():
    fig, axs = plt.subplots(1, 3, figsize=(12, 3.3))
    for name, c in (("vdiff", C_OURS), ("vdiff_noanat", C_ABL), ("vdiff_nomask", "#8E44AD"), ("cddpm", C_BASE)):
        p = ROOT / "outputs" / "diffusion" / f"{name}_f0_log.json"
        if p.exists():
            L = pd.DataFrame(json.loads(p.read_text()))
            axs[0].plot(L.step, L.loss.rolling(10, min_periods=1).mean(), c=c, lw=1, label=name)
            if name == "vdiff":
                axs[0].plot(L.step, L.loss_mc.rolling(10, min_periods=1).mean(), c=c, ls="--", lw=0.8, label="vdiff L_mc")
    axs[0].set_xlabel("iteration"); axs[0].set_ylabel("training loss (fold 0)"); axs[0].legend(fontsize=6)
    axs[0].set_title("(a) Generator training")
    p = RES / "guidance_sweep_f0.json"
    if p.exists():
        G = pd.DataFrame(json.loads(p.read_text()))
        axs[1].plot(G.w, G.fid, "o-", c=C_OURS)
        axs[1].set_xlabel("guidance scale w"); axs[1].set_ylabel("FID (lower = better)"); axs[1].set_title("(b) Fidelity vs. guidance")
        axs[2].plot(G.w, G.cond_acc, "o-", c=C_ABL, label="classifier grade agreement")
        axs[2].plot(G.w, G.morph_acc, "s-", c=C_OURS, label="morphometric grade agreement")
        axs[2].plot(G.w, G.anat_dice, "^-", c="#27AE60", label="anatomy Dice")
        axs[2].set_xlabel("guidance scale w"); axs[2].set_ylim(0, 1); axs[2].legend(fontsize=6)
        axs[2].set_title("(c) Conditioning faithfulness vs. guidance")
    fig.tight_layout()
    fig.savefig(FIG / "fig5_training_guidance.png")
    plt.close(fig)


def load_avg():
    d = np.load(RES / "avg_probs.npz")
    return {k: d[k] for k in d.files}


def fig6_roc(meta, summ):
    A = load_avg()
    y = meta.loc[A["idx"], "grade"].values
    best = summ.loc[summ.index.isin(EXISTING), "macro_auroc_mean"].sort_values(ascending=False).index[:3].tolist()
    methods = ["ERM"] + [b for b in best if b != "ERM"] + [OURS]
    fig, axs = plt.subplots(1, 3, figsize=(12, 3.6))
    tasks = [("(a) Any fracture (G1-G3) vs. G0", y >= 1, lambda P: 1 - P[:, 0]),
             ("(b) Moderate/severe (G2-G3)", y >= 2, lambda P: P[:, 2] + P[:, 3]),
             ("(c) Severe (G3)", y == 3, lambda P: P[:, 3])]
    for ax, (t, yt, sc) in zip(axs, tasks):
        for m in methods:
            k = slug(m)
            if k not in A:
                continue
            f, tpr, _ = roc_curve(yt, sc(A[k]))
            ax.plot(f, tpr, lw=1.8 if m == OURS else 1, c=C_OURS if m == OURS else None,
                    label=f"{m} (AUC {auc(f, tpr):.3f})")
        ax.plot([0, 1], [0, 1], "k:", lw=0.6)
        ax.set_title(t); ax.set_xlabel("1 - specificity"); ax.set_ylabel("sensitivity"); ax.legend(fontsize=6, loc="lower right")
    fig.tight_layout()
    fig.savefig(FIG / "fig6_roc.png")
    plt.close(fig)


def fig7_confusion(meta, summ):
    A = load_avg()
    y = meta.loc[A["idx"], "grade"].values
    best = summ.loc[summ.index.isin(EXISTING), "macro_f1_mean"].idxmax()
    methods = ["ERM", best, OURS] if best != "ERM" else ["ERM", "cDDPM-Aug", OURS]
    fig, axs = plt.subplots(1, 3, figsize=(11, 3.4))
    for ax, m in zip(axs, methods):
        cm = confusion_matrix(y, A[slug(m)].argmax(1), labels=[0, 1, 2, 3], normalize="true")
        ax.imshow(cm, cmap="Reds" if m == OURS else "Greys", vmin=0, vmax=1)
        for i in range(4):
            for j in range(4):
                ax.text(j, i, f"{cm[i, j]:.2f}", ha="center", va="center", fontsize=7,
                        color="white" if cm[i, j] > 0.5 else "black")
        ax.set_xticks(range(4)); ax.set_yticks(range(4))
        ax.set_xticklabels(["G0", "G1", "G2", "G3"]); ax.set_yticklabels(["G0", "G1", "G2", "G3"])
        ax.set_xlabel("predicted"); ax.set_ylabel("true"); ax.set_title(m, fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "fig7_confusion.png")
    plt.close(fig)


def fig8_rare_fairness(summ):
    methods = [m for m in EXISTING + [OURS] if m in summ.index]
    fig, axs = plt.subplots(1, 2, figsize=(12, 3.8))
    x = np.arange(len(methods))
    w = 0.27
    for k, (g, c) in enumerate(((1, "#F7DC6F"), (2, "#EB984E"), (3, "#C0392B"))):
        axs[0].bar(x + (k - 1) * w, summ.loc[methods, f"recall_g{g}_mean"], w, yerr=summ.loc[methods, f"recall_g{g}_std"],
                   color=c, label=f"recall {GR[g]}", capsize=1.5, error_kw=dict(lw=0.6))
    axs[0].set_xticks(x); axs[0].set_xticklabels(methods, rotation=35, ha="right", fontsize=7)
    axs[0].set_ylabel("sensitivity"); axs[0].legend(fontsize=6); axs[0].set_title("(a) Per-grade sensitivity")
    cols = [c for c in ("balacc_s0v0", "balacc_s0v1", "balacc_s1v0", "balacc_s1v1") if f"{c}_mean" in summ.columns]
    lbl = {"balacc_s0v0": "female/Philips", "balacc_s0v1": "female/Siemens", "balacc_s1v0": "male/Philips",
           "balacc_s1v1": "male/Siemens"}
    for k, c in enumerate(cols):
        axs[1].bar(x + (k - 1.5) * 0.2, summ.loc[methods, f"{c}_mean"], 0.2, label=lbl[c])
    axs[1].plot(x, summ.loc[methods, "worst_group_balacc_mean"], "kD", ms=4, label="worst group")
    axs[1].set_xticks(x); axs[1].set_xticklabels(methods, rotation=35, ha="right", fontsize=7)
    axs[1].set_ylabel("balanced accuracy"); axs[1].legend(fontsize=6, ncol=2); axs[1].set_title("(b) Subgroup performance")
    fig.tight_layout()
    fig.savefig(FIG / "fig8_rare_fairness.png")
    plt.close(fig)


def fig9_ablation(summ):
    abl = [OURS] + [m for m in summ.index if m.startswith("w/o")]
    fig, ax = plt.subplots(figsize=(11, 3.6))
    x = np.arange(len(abl))
    for k, (met, c) in enumerate((("macro_auroc", "#5DADE2"), ("macro_f1", "#C0392B"), ("bal_acc", "#58D68D"))):
        ax.bar(x + (k - 1) * 0.27, summ.loc[abl, f"{met}_mean"], 0.27, yerr=summ.loc[abl, f"{met}_std"], color=c,
               label={"macro_auroc": "macro-AUROC", "macro_f1": "macro-F1", "bal_acc": "balanced accuracy"}[met],
               capsize=1.5, error_kw=dict(lw=0.6))
    ax.set_xticks(x); ax.set_xticklabels(abl, rotation=20, ha="right", fontsize=7)
    lo = summ.loc[abl, ["macro_f1_mean", "bal_acc_mean"]].values.min()
    ax.set_ylim(max(0, lo - 0.1), 1.0); ax.legend(fontsize=7, ncol=3); ax.set_ylabel("score")
    ax.set_title("Component ablation of VertebraDiff (mean +- s.d. over seeds)")
    fig.tight_layout()
    fig.savefig(FIG / "fig9_ablation.png")
    plt.close(fig)


def main():
    meta = pd.read_csv(ROOT / "data" / "processed" / "meta.csv")
    summ = pd.read_csv(RES / "summary_metrics.csv", index_col=0)
    fig1_architecture()
    fig2_dataset(meta)
    fig3_counterfactuals()
    fig4_samples()
    fig5_training_guidance()
    fig6_roc(meta, summ)
    fig7_confusion(meta, summ)
    fig8_rare_fairness(summ)
    fig9_ablation(summ)
    print("figures ->", FIG, sorted(p.name for p in FIG.glob("*.png")))


if __name__ == "__main__":
    main()
