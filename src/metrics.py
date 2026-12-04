"""Discrimination, rare-class, ordinal and fairness metrics + subject-level paired bootstrap."""
import numpy as np
from sklearn.metrics import (average_precision_score, balanced_accuracy_score, cohen_kappa_score, f1_score,
                             recall_score, roc_auc_score)


def safe_auc(y, s):
    return float(roc_auc_score(y, s)) if len(np.unique(y)) == 2 else float("nan")


def all_metrics(y, P, meta):
    """y: true grade (N,), P: probs (N,4), meta: DataFrame aligned with y (sex, vendor, age_group)."""
    pred = P.argmax(1)
    out = dict(
        macro_auroc=float(roc_auc_score(y, P, multi_class="ovr", average="macro", labels=[0, 1, 2, 3])),
        macro_f1=float(f1_score(y, pred, average="macro", labels=[0, 1, 2, 3], zero_division=0)),
        bal_acc=float(balanced_accuracy_score(y, pred)),
        qwk=float(cohen_kappa_score(y, pred, weights="quadratic")),
    )
    rec = recall_score(y, pred, average=None, labels=[0, 1, 2, 3], zero_division=0)
    f1c = f1_score(y, pred, average=None, labels=[0, 1, 2, 3], zero_division=0)
    for g in range(4):
        out[f"recall_g{g}"] = float(rec[g])
        out[f"f1_g{g}"] = float(f1c[g])
    s23 = P[:, 2] + P[:, 3]
    out["auroc_g23"] = safe_auc((y >= 2).astype(int), s23)
    out["auprc_g23"] = float(average_precision_score((y >= 2).astype(int), s23))
    out["auprc_g3"] = float(average_precision_score((y == 3).astype(int), P[:, 3]))
    out["auroc_g3"] = safe_auc((y == 3).astype(int), P[:, 3])
    fx_true, fx_pred = y >= 1, pred >= 1
    out["sens_fx"] = float((fx_pred & fx_true).sum() / max(fx_true.sum(), 1))
    out["spec_fx"] = float((~fx_pred & ~fx_true).sum() / max((~fx_true).sum(), 1))

    # fairness: TPR for any fracture per subgroup, equal-opportunity difference (EOD), worst-group bal. acc.
    for attr in ("sex", "vendor", "age_group"):
        tprs = []
        for v in (0, 1):
            m = (meta[attr].values == v) & fx_true
            if m.sum() >= 3:
                tpr = float(fx_pred[m].mean())
                out[f"tpr_{attr}{v}"] = tpr
                tprs.append(tpr)
        out[f"eod_{attr}"] = float(max(tprs) - min(tprs)) if len(tprs) == 2 else float("nan")
    wg = []
    for s in (0, 1):
        for v in (0, 1):
            m = (meta.sex.values == s) & (meta.vendor.values == v)
            if m.sum() >= 10 and len(np.unique(y[m])) > 1:
                ba = float(balanced_accuracy_score(y[m], pred[m]))
                out[f"balacc_s{s}v{v}"] = ba
                wg.append(ba)
    out["worst_group_balacc"] = float(min(wg)) if wg else float("nan")
    out["mean_eod"] = float(np.nanmean([out["eod_sex"], out["eod_vendor"], out["eod_age_group"]]))
    return out


def paired_bootstrap(y, P_a, P_b, groups, metric="macro_f1", n=2000, seed=0):
    """Subject-level paired bootstrap of metric(A) - metric(B). Returns (mean diff, 95% CI, one-sided p)."""
    rng = np.random.default_rng(seed)
    ug = np.unique(groups)
    gidx = {g: np.where(groups == g)[0] for g in ug}

    def m(yy, PP):
        pred = PP.argmax(1)
        if metric == "macro_f1":
            return f1_score(yy, pred, average="macro", labels=[0, 1, 2, 3], zero_division=0)
        if metric == "bal_acc":
            return balanced_accuracy_score(yy, pred)
        return roc_auc_score(yy, PP, multi_class="ovr", average="macro", labels=[0, 1, 2, 3])

    diffs = []
    for _ in range(n):
        idx = np.concatenate([gidx[g] for g in rng.choice(ug, len(ug), replace=True)])
        if len(np.unique(y[idx])) < 4:
            continue
        diffs.append(m(y[idx], P_a[idx]) - m(y[idx], P_b[idx]))
    diffs = np.array(diffs)
    return float(diffs.mean()), [float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))], \
        float((diffs <= 0).mean())
