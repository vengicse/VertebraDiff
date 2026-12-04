"""Bias-aware synthesis budget (Eq. 9), morphometric counterfactual anatomy (Eqs. 6-7) and the
anatomy-aware fidelity-novelty filter (Eqs. 10-11); generation of every synthetic set used in the study."""
import numpy as np
import pandas as pd
import torch

import morph
from common import OUT, device, save_json
from data import add_cells

SYN_DIR = OUT / "synthetic"


def bias_aware_budget(m_tr, rho=0.5):
    """Eq. (9): n_syn(c) = max(0, ceil(rho * n0_bar) - n_c) for every fracture cell c = (g>=1, sex, vendor)."""
    lab = m_tr[(m_tr.grade >= 0) & (m_tr.sex >= 0) & (m_tr.vendor >= 0)]
    target = int(np.ceil(rho * (lab.grade == 0).sum() / 4.0))
    rows = []
    for g in (1, 2, 3):
        for s in (0, 1):
            for v in (0, 1):
                n_c = int(((lab.grade == g) & (lab.sex == s) & (lab.vendor == v)).sum())
                rows.append(dict(grade=g, sex=s, vendor=v, n_real=n_c, n_syn=max(0, target - n_c)))
    return pd.DataFrame(rows)


def _cells(m_tr, budget, bias_aware, over, rng, seed):
    """(grade, sex, vendor) triples to synthesise. Bias-aware: per-cell budget. Otherwise: same number per
    grade with attributes drawn from the empirical fracture distribution (marginal, label-only balancing)."""
    if bias_aware:
        out = []
        for r in budget.itertuples():
            out += [(r.grade, r.sex, r.vendor)] * (r.n_syn * over)
        return out
    lab = m_tr[(m_tr.grade >= 1) & (m_tr.sex >= 0) & (m_tr.vendor >= 0)]
    out = []
    for g, n in budget.groupby("grade").n_syn.sum().items():
        pick = lab[lab.grade == g].sample(n * over, replace=True, random_state=seed)
        out += list(zip([g] * len(pick), pick.sex.astype(int), pick.vendor.astype(int)))
    return out


def build_requests(m_tr, Ms, budget, bias_aware=True, over=2, seed=0, anatomy="counterfactual"):
    """anatomy = 'counterfactual': healthy (G0) donor vertebra of the same sex/vendor, mask deformed to the
                 target grade by the Genant operator T (Eq. 7) -> new fracture anatomy;
               'real': mask of a real training fracture of the same grade (no new anatomy);
               None: no mask (label-only generators) - region drawn from the empirical fracture distribution."""
    rng = np.random.default_rng(seed)
    cells = _cells(m_tr, budget, bias_aware, over, rng, seed)
    known = m_tr[(m_tr.sex >= 0) & (m_tr.vendor >= 0)]
    rows, masks = [], []
    for g, s, v in cells:
        if anatomy is None:
            pool = m_tr[m_tr.grade == g]
            d = pool.index[rng.integers(len(pool))]
            rows.append(dict(grade=g, sex=s, vendor=v, region=int(m_tr.loc[d, "region"]), donor=-1,
                             lam=np.nan, shape="none"))
            continue
        src_grade = 0 if anatomy == "counterfactual" else g
        pool = known[(known.grade == src_grade) & (known.sex == s) & (known.vendor == v)]
        if len(pool) == 0:
            pool = m_tr[m_tr.grade == src_grade]
        for _ in range(20):
            d = int(pool.index[rng.integers(len(pool))])
            if anatomy == "real":
                res = (Ms[d], morph.height_loss(Ms[d][0]), "real")
            else:
                res = morph.counterfactual_mask(Ms[d], g, rng)
            if res is not None:
                break
        if res is None:
            continue
        rows.append(dict(grade=g, sex=s, vendor=v, region=int(m_tr.loc[d, "region"]), donor=d, lam=res[1],
                         shape=res[2]))
        masks.append(res[0])
    req = pd.DataFrame(rows)
    return req, (np.stack(masks).astype(np.float32) if masks else None)


@torch.no_grad()
def anatomy_aware_filter(filter_model, X_real_tr, M_real_tr, syn_X, syn_M, req, keep_frac=0.5, delta=0.5,
                         tau_min=0.10, use_anatomy=True):
    """Eqs. (10)-(11): keep x~ if (i) p_phi(y|x~) >= tau_min, (ii) |E_phi[y|x~] - y| <= 1,
    (iii) its feature-space NN distance to the real training set >= delta x median real NN distance (novelty),
    (iv) anatomy Dice(x~, M~) >= the 5th percentile of the same score on real training slices; then keep the
    top keep_frac of each (grade, sex, vendor) cell ranked by p_phi(y|x~) x Dice."""
    from classifier import predict
    p_syn, f_syn = predict(filter_model, syn_X)
    _, f_real = predict(filter_model, X_real_tr)
    fr, fs = torch.as_tensor(f_real, device=device()), torch.as_tensor(f_syn, device=device())
    d_rr = torch.cdist(fr, fr)
    d_rr.fill_diagonal_(float("inf"))
    med = d_rr.min(1).values.median().item()
    d_sr = torch.cat([torch.cdist(fs[i:i + 1024], fr).min(1).values for i in range(0, len(fs), 1024)]).cpu().numpy()
    y = req.grade.values
    p_y = p_syn[np.arange(len(y)), y]
    e_y = p_syn @ np.arange(p_syn.shape[1])
    ok = (p_y >= tau_min) & (np.abs(e_y - y) <= 1.0) & (d_sr >= delta * med)
    dice = np.ones(len(y))
    kappa = float("nan")
    if use_anatomy and syn_M is not None:
        real_d = np.array([morph.anatomy_dice(X_real_tr[i, 1], M_real_tr[i]) for i in range(len(X_real_tr))])
        kappa = float(np.nanpercentile(real_d, 5))
        dice = np.array([morph.anatomy_dice(np.asarray(syn_X[i, 1], np.float32), syn_M[i]) for i in range(len(y))])
        ok_anat = dice >= kappa
    else:
        ok_anat = np.ones(len(y), bool)
    ok &= ok_anat
    score = p_y * np.nan_to_num(dice, nan=0.0)
    keep = np.zeros(len(y), bool)
    key = req.grade.astype(str) + "_" + req.sex.astype(str) + "_" + req.vendor.astype(str)
    for k in key.unique():
        idx = np.where((key == k).values & ok)[0]
        n_keep = int(np.ceil((key == k).sum() * keep_frac))
        keep[idx[np.argsort(-score[idx])][:n_keep]] = True
    stats = dict(n_candidates=int(len(y)), n_kept=int(keep.sum()), nn_median_real=med, kappa_anatomy=kappa,
                 reject_fidelity=int((p_y < tau_min).sum()), reject_ordinal=int((np.abs(e_y - y) > 1).sum()),
                 reject_memorisation=int((d_sr < delta * med).sum()), reject_anatomy=int((~ok_anat).sum()))
    return keep, stats, d_sr / med, dice


# synthetic set -> (generator checkpoint, bias-aware budget, anatomy source, filter, anatomy term in filter)
SETS = {
    "vdiff":          ("vdiff",        True,  "counterfactual", True,  True),    # proposed
    "vdiff_nofilter": ("vdiff",        True,  "counterfactual", False, False),
    "vdiff_realmask": ("vdiff",        True,  "real",           True,  True),
    "vdiff_nobias":   ("vdiff",        False, "counterfactual", True,  True),
    "vdiff_noanat":   ("vdiff_noanat", True,  "counterfactual", True,  True),
    "vdiff_nomask":   ("vdiff_nomask", True,  None,             True,  False),
    "cddpm":          ("cddpm",        False, None,             False, False),    # existing method
    "cgan":           ("cgan",         False, None,             False, False),    # existing method
}


def generate_all(fold, X, Ms, meta, folds, filter_model, guidance=2.0, rho=0.5, seed=0, methods=None):
    from diffusion import load_model, sample
    import cgan
    SYN_DIR.mkdir(parents=True, exist_ok=True)
    meta = add_cells(meta)
    tr = np.array(folds[fold]["train"])
    m_tr = meta.loc[tr]
    budget = bias_aware_budget(m_tr, rho)
    budget.to_csv(SYN_DIR / f"budget_f{fold}.csv", index=False)
    stats_path = SYN_DIR / f"filter_stats_f{fold}.json"
    all_stats = {}
    if stats_path.exists():
        import json
        all_stats = json.loads(stats_path.read_text())

    def save(name, Xs, req, Mk=None):
        np.save(SYN_DIR / f"{name}_f{fold}.npy", Xs.astype(np.float16))
        req.to_csv(SYN_DIR / f"{name}_f{fold}.csv", index=False)
        if Mk is not None:
            np.save(SYN_DIR / f"{name}_masks_f{fold}.npy", Mk.astype(np.uint8))

    cache = {}
    for name in methods or list(SETS):
        if (SYN_DIR / f"{name}_f{fold}.npy").exists():
            continue
        gen, bias, anatomy, use_filter, anat_filter = SETS[name]
        if gen == "cgan":
            req, _ = build_requests(m_tr, Ms, budget, False, 1, seed, None)
            save(name, cgan.sample(fold, req.grade.values, seed=seed), req)
            continue
        ck = (gen, bias, anatomy)
        if ck not in cache:
            model, cfg = load_model(gen, fold)
            req, Mk = build_requests(m_tr, Ms, budget, bias, 2, seed, anatomy if cfg["mask"] else None)
            null = -np.ones(len(req), int)
            if cfg["attrs"]:
                Xs = sample(model, req.grade.values, req.sex.values, req.vendor.values, req.region.values,
                            masks=Mk, guidance=guidance, seed=seed)
            else:
                Xs = sample(model, req.grade.values, null, null, null, masks=Mk, guidance=guidance, seed=seed)
            cache[ck] = (Xs, req, Mk)
            del model
        Xs, req, Mk = cache[ck]
        if use_filter:
            keep, st, dnn, dice = anatomy_aware_filter(filter_model, X[tr], Ms[tr], Xs, Mk, req,
                                                       use_anatomy=anat_filter)
            all_stats[name] = st
            req2 = req.assign(nn_ratio=dnn, anat_dice=dice)
            if name == "vdiff":
                save("vdiff_candidates", Xs, req2.assign(kept=keep), Mk)
            save(name, Xs[keep], req2[keep].reset_index(drop=True), None if Mk is None else Mk[keep])
        else:   # unfiltered: same budget -> first half of the 2x candidate pool of each cell
            key = req.grade.astype(str) + "_" + req.sex.astype(str) + "_" + req.vendor.astype(str)
            first = (req.groupby(key).cumcount() < req.groupby(key).grade.transform("size") // 2).values
            save(name, Xs[first], req[first].reset_index(drop=True), None if Mk is None else Mk[first])
    save_json(all_stats, stats_path)


def load_syn(name, fold):
    Xs = np.load(SYN_DIR / f"{name}_f{fold}.npy")
    req = pd.read_csv(SYN_DIR / f"{name}_f{fold}.csv")
    return Xs, req
