"""Synthetic-image quality: FID / KID (Inception) per generator, conditional accuracy and a guidance sweep."""
import numpy as np
import torch

from common import OUT, device, save_json


def to_uint8(x):
    x = torch.as_tensor(np.asarray(x, dtype=np.float32))
    return ((x.clamp(-1, 1) + 1) * 127.5).round().to(torch.uint8)


def fid_kid(real, fake):
    from torchmetrics.image.fid import FrechetInceptionDistance
    from torchmetrics.image.kid import KernelInceptionDistance
    dev = device()
    sub = int(max(2, min(50, len(real) // 2, len(fake) // 2)))
    fid = FrechetInceptionDistance(feature=2048).to(dev)
    kid = KernelInceptionDistance(subset_size=sub, subsets=20).to(dev)
    for x, real_flag in ((real, True), (fake, False)):
        for i in range(0, len(x), 128):
            b = to_uint8(x[i:i + 128]).to(dev)
            fid.update(b, real=real_flag)
            kid.update(b, real=real_flag)
    km, ks = kid.compute()
    return float(fid.compute()), float(km) * 1e3, float(ks) * 1e3   # KID reported x1e3


@torch.no_grad()
def cond_accuracy(filter_model, Xs, grades):
    from classifier import predict
    p, _ = predict(filter_model, Xs)
    return float((p.argmax(1) == np.asarray(grades)).mean()), float(np.abs(p @ np.arange(4) - grades).mean())


def anatomy_scores(Xs, Mk, grades):
    """Mean anatomy Dice (Eq. 11) and morphometric grade agreement of the rendered vertebra (mask sets only)."""
    import morph
    d = np.array([morph.anatomy_dice(np.asarray(Xs[i, 1], np.float32), Mk[i]) for i in range(len(Xs))])
    rg = np.array([morph.rendered_grade(np.asarray(Xs[i, 1], np.float32), Mk[i])[0] for i in range(len(Xs))])
    g = np.asarray(grades)
    return float(np.nanmean(d)), float((rg == g).mean()), float((np.abs(rg - g) <= 1)[rg >= 0].mean())


def evaluate_generators(fold, X, meta, folds, filter_model, gens, Ms=None):
    from synth import SYN_DIR, load_syn
    tr = np.array(folds[fold]["train"])
    y_tr = meta.loc[tr, "grade"].values
    res = {}
    fr = X[tr[y_tr >= 1]]
    if Ms is not None:   # reference: the same anatomy scores on the real training fractures
        d, a, a1 = anatomy_scores(fr, Ms[tr[y_tr >= 1]], y_tr[y_tr >= 1])
        res["real_fractures"] = dict(anat_dice=d, morph_acc=a, morph_acc1=a1, n=int(len(fr)))
    for g in gens:
        try:
            Xs, req = load_syn(g, fold)
        except FileNotFoundError:
            continue
        if len(Xs) < 2:                       # e.g. a filter that accepted nothing: report, do not crash
            res[g] = dict(n=int(len(Xs)))
            print(g, res[g], flush=True)
            continue
        fid, kid, kid_sd = fid_kid(fr, Xs)
        acc, mae = cond_accuracy(filter_model, Xs, req.grade.values)
        res[g] = dict(fid=fid, kid=kid, kid_sd=kid_sd, cond_acc=acc, grade_mae=mae, n=int(len(Xs)))
        mp = SYN_DIR / f"{g}_masks_f{fold}.npy"
        if mp.exists():
            d, a, a1 = anatomy_scores(Xs, np.load(mp).astype(np.float32), req.grade.values)
            res[g].update(anat_dice=d, morph_acc=a, morph_acc1=a1)
        print(g, res[g], flush=True)
    save_json(res, OUT / "results" / f"gen_quality_f{fold}.json")
    return res


def guidance_sweep(fold, X, Ms, meta, folds, filter_model, ws=(1.0, 1.5, 2.0, 3.0, 4.0), n_per_grade=96):
    """Same healthy donor anatomies rendered as G0..G3 counterfactuals at several guidance scales."""
    import morph
    from diffusion import load_model, sample
    model, _ = load_model("vdiff", fold)
    tr = np.array(folds[fold]["train"])
    m = meta.loc[tr]
    rng = np.random.default_rng(0)
    donors = m[(m.grade == 0) & (m.sex >= 0) & (m.vendor >= 0)].sample(4 * n_per_grade, replace=True, random_state=0)
    g, masks, keep, pos = [], [], [], []
    for i, d in enumerate(donors.index):
        gg = i // n_per_grade
        r = (Ms[d], 0.0, "none") if gg == 0 else morph.counterfactual_mask(Ms[d], gg, rng)
        if r is not None:
            g.append(gg); masks.append(r[0]); keep.append(d); pos.append(i)
    g, masks, pick = np.array(g), np.stack(masks).astype(np.float32), donors.iloc[pos]
    sex, ven, reg = pick.sex.values, pick.vendor.values, pick.region.values
    out = []
    for w in ws:
        Xs = sample(model, g, sex, ven, reg, masks=masks, guidance=w, seed=1)
        fid, kid, _ = fid_kid(X[tr], Xs)
        acc, mae = cond_accuracy(filter_model, Xs, g)
        dice, macc, _ = anatomy_scores(Xs, masks, g)
        out.append(dict(w=w, fid=fid, kid=kid, cond_acc=acc, grade_mae=mae, anat_dice=dice, morph_acc=macc))
        print("guidance", out[-1], flush=True)
        if w == 2.0:   # counterfactual grid: same donor anatomy across grades (for Fig. 4)
            np.savez_compressed(OUT / "results" / f"grid_samples_f{fold}.npz", X=Xs, M=masks.astype(np.uint8), g=g,
                                donor=np.array(keep), Xreal=X[np.array(keep)])
    save_json(out, OUT / "results" / f"guidance_sweep_f{fold}.json")
    return out
