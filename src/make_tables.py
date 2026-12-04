"""Tables 1-6 (markdown) for the VertebraDiff paper, computed ONLY from the results bundle.
Usage: python src/make_tables.py <bundle_root> <out.md>"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(sys.argv[1] if len(sys.argv) > 1 else ".")
OUTF = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "tables.md"
RES = ROOT / "outputs" / "results"
OURS = "VertebraDiff (ours)"
EXISTING = ["ERM", "ERM+Aug", "ROS", "Focal", "CB-Focal", "LDAM-DRW", "Mixup", "cGAN-Aug", "cDDPM-Aug"]
GR = ["G0", "G1", "G2", "G3"]


def ms(s, m, k, d=3, best=None, lower=False):
    mu, sd = s.loc[m, f"{k}_mean"], s.loc[m, f"{k}_std"]
    if not np.isfinite(mu):
        return "–"
    t = f"{mu:.{d}f} ± {0 if not np.isfinite(sd) else sd:.{d}f}"
    return f"**{t}**" if best is not None and np.isclose(mu, best) else t


def table(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "|".join(["---"] * len(header)) + "|"]
    out += ["| " + " | ".join(map(str, r)) + " |" for r in rows]
    return "\n".join(out)


def main():
    meta = pd.read_csv(ROOT / "data" / "processed" / "meta.csv")
    s = pd.read_csv(RES / "summary_metrics.csv", index_col=0)
    summ = json.loads((RES / "summary.json").read_text())
    tests = summ.get("tests", {})
    L = []
    lab = meta[meta.labelled == 1]
    unl = meta[meta.labelled == 0]
    # ---- Table 1: dataset
    rows = []
    for g in range(4):
        d = lab[lab.grade == g]
        rows.append([GR[g], len(d), f"{100 * len(d) / len(lab):.1f}", (d.sex == 0).sum(), (d.sex == 1).sum(),
                     (d.vendor == 0).sum(), (d.vendor == 1).sum(), (d.region == 0).sum(), (d.region == 1).sum(),
                     (d.region == 2).sum()])
    rows.append(["Total graded", len(lab), "100", (lab.sex == 0).sum(), (lab.sex == 1).sum(), (lab.vendor == 0).sum(),
                 (lab.vendor == 1).sum(), (lab.region == 0).sum(), (lab.region == 1).sum(), (lab.region == 2).sum()])
    rows.append(["Unlabelled (VerSe'20)", len(unl), "–", (unl.sex == 0).sum(), (unl.sex == 1).sum(), "–", "–",
                 (unl.region == 0).sum(), (unl.region == 1).sum(), (unl.region == 2).sum()])
    L.append(f"**Table 1.** Study data: {lab.subject.nunique()} patients, {lab.series.nunique()} CT series, "
             f"{len(lab)} graded vertebrae (VerSe'19) and {len(unl)} unlabelled vertebrae (VerSe'20) used only as an anatomy prior.\n")
    L.append(table(["Grade", "n", "%", "Female", "Male", "Philips", "Siemens", "T1–T6", "T7–T12", "L1–L6"], rows))

    # ---- Table 2: main comparison
    methods = [m for m in EXISTING + [OURS] if m in s.index]
    best = {k: s.loc[methods, f"{k}_mean"].max() for k in ("macro_auroc", "macro_f1", "bal_acc", "qwk")}
    rows = []
    for m in methods:
        p = tests.get(m, {})
        sig = " ".join(("*" if p.get(k, [0, 0, 1])[2] < 0.05 else "") for k in ("macro_auroc", "macro_f1", "bal_acc"))
        rows.append([m] + [ms(s, m, k, best=best[k]) for k in ("macro_auroc", "macro_f1", "bal_acc", "qwk")])
    L.append(f"\n\n**Table 2.** Genant-grade classification: proposed VertebraDiff vs. existing imbalance-handling and "
             f"generative-augmentation methods (patient-level 5-fold CV, mean ± s.d. over {summ['n_seeds']} seeds). Best in bold.\n")
    L.append(table(["Method", "Macro-AUROC", "Macro-F1", "Balanced accuracy", "QWK"], rows))

    # ---- Table 3: rare grades
    ks = ["recall_g1", "recall_g2", "recall_g3", "f1_g3", "auprc_g23", "auprc_g3", "sens_fx", "spec_fx"]
    best = {k: s.loc[methods, f"{k}_mean"].max() for k in ks}
    rows = [[m] + [ms(s, m, k, best=best[k]) for k in ks] for m in methods]
    L.append("\n\n**Table 3.** Rare-fracture performance: per-grade sensitivity, F1 for severe fractures, area under the "
             "precision–recall curve (AUPRC) and fracture-level sensitivity/specificity.\n")
    L.append(table(["Method", "Sens. G1", "Sens. G2", "Sens. G3", "F1 G3", "AUPRC G2–3", "AUPRC G3", "Sens. any fx",
                    "Spec. any fx"], rows))

    # ---- Table 4: fairness
    ks = ["eod_sex", "eod_vendor", "eod_age_group", "mean_eod", "worst_group_balacc"]
    rows = []
    for m in methods:
        r = [m]
        for k in ks:
            vals = s.loc[methods, f"{k}_mean"]
            b = vals.max() if k == "worst_group_balacc" else vals.min()
            r.append(ms(s, m, k, best=b))
        rows.append(r)
    L.append("\n\n**Table 4.** Subgroup fairness: equal-opportunity difference (EOD, |ΔTPR| for any fracture; lower is "
             "better) across sex, scanner vendor and age (<65 / ≥65 y), and worst (sex × vendor) subgroup balanced accuracy "
             "(higher is better).\n")
    L.append(table(["Method", "EOD sex", "EOD vendor", "EOD age", "Mean EOD", "Worst-group bal. acc."], rows))

    # ---- Table 5: generator quality
    gq = json.loads((RES / "gen_quality_f0.json").read_text())
    name = {"cgan": "cGAN (existing)", "cddpm": "cDDPM (existing)", "vdiff_nomask": "VertebraDiff w/o anatomy conditioning",
            "vdiff_noanat": "VertebraDiff w/o anatomy losses", "vdiff_realmask": "VertebraDiff w/ real-fracture masks",
            "vdiff_nobias": "VertebraDiff w/o bias-aware budget", "vdiff_nofilter": "VertebraDiff, unfiltered",
            "vdiff_candidates": "VertebraDiff, all candidates", "vdiff": "**VertebraDiff (ours, filtered)**"}
    rows = []
    if "real_fractures" in gq:
        r = gq["real_fractures"]
        rows.append(["Real training fractures (reference)", r["n"], "–", "–", "–", "–", f"{r['anat_dice']:.3f}", f"{r['morph_acc']:.3f}"])
    for k in ("cgan", "cddpm", "vdiff_nomask", "vdiff_noanat", "vdiff_realmask", "vdiff_nobias", "vdiff_nofilter",
              "vdiff_candidates", "vdiff"):
        if k in gq and "fid" not in gq[k]:
            rows.append([name[k], gq[k]["n"]] + ["–"] * 6)
        elif k in gq:
            r = gq[k]
            rows.append([name[k], r["n"], f"{r['fid']:.1f}", f"{r['kid']:.1f} ± {r['kid_sd']:.1f}", f"{r['cond_acc']:.3f}",
                         f"{r['grade_mae']:.3f}", f"{r['anat_dice']:.3f}" if "anat_dice" in r else "–",
                         f"{r['morph_acc']:.3f}" if "morph_acc" in r else "–"])
    L.append("\n\n**Table 5.** Quality of the synthetic fracture sets (fold 0, reference = real G1–G3 training vertebrae): "
             "Fréchet/kernel Inception distance (KID ×10³), grade agreement of an independent real-data classifier, mean "
             "absolute grade error, anatomy Dice (Eq. 11) and morphometric grade agreement of the rendered vertebra.\n")
    L.append(table(["Synthetic set", "n", "FID ↓", "KID ↓", "Grade agreement ↑", "Grade MAE ↓", "Anatomy Dice ↑",
                    "Morph. grade agr. ↑"], rows))

    # ---- Table 6: ablation + significance
    abl = [OURS] + [m for m in s.index if m.startswith("w/o")]
    rows = []
    for m in abl:
        r = [m] + [ms(s, m, k) for k in ("macro_auroc", "macro_f1", "bal_acc", "recall_g3", "worst_group_balacc")]
        if m != OURS and m in tests:
            r.append(", ".join(f"{tests[m][k][0]:+.3f} (p={tests[m][k][2]:.3f})" for k in ("macro_f1",)))
        else:
            r.append("–")
        rows.append(r)
    L.append("\n\n**Table 6.** Ablation study. Last column: paired subject-level bootstrap of the macro-F1 gain of the full "
             "model over the ablated variant (mean difference, one-sided p).\n")
    L.append(table(["Variant", "Macro-AUROC", "Macro-F1", "Bal. acc.", "Sens. G3", "Worst-group bal. acc.",
                    "ΔMacro-F1 (full − variant)"], rows))

    # ---- significance vs existing
    rows = []
    for m in EXISTING:
        if m in tests:
            rows.append([m] + [f"{tests[m][k][0]:+.3f} [{tests[m][k][1][0]:+.3f}, {tests[m][k][1][1]:+.3f}], p={tests[m][k][2]:.3f}"
                               for k in ("macro_auroc", "macro_f1", "bal_acc")])
    L.append("\n\n**Table S1.** Paired subject-level bootstrap (n = "
             f"{summ.get('boot', 1000)} resamples) of VertebraDiff minus each existing method: mean difference [95 % CI], one-sided p.\n")
    L.append(table(["vs. method", "ΔMacro-AUROC", "ΔMacro-F1", "ΔBal. acc."], rows))
    OUTF.write_text("\n".join(L), encoding="utf-8")
    print("tables ->", OUTF)


if __name__ == "__main__":
    main()
