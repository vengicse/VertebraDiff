"""Folds, bias cells and torch datasets."""
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import StratifiedGroupKFold
from torch.utils.data import Dataset

from common import OUT, load_json, save_json

N_FOLDS = int(__import__("os").environ.get("VD_FOLDS", 5))


def make_folds(meta: pd.DataFrame, seed=2025):
    """Patient-level (subject-grouped) 5-fold split, stratified on the max grade per vertebra."""
    path = OUT / "folds.json"
    if path.exists():
        return load_json(path)
    lab = meta[meta.labelled == 1]
    sgkf = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=seed)
    folds = []
    for tr, te in sgkf.split(lab.index, lab.grade, groups=lab.subject):
        folds.append(dict(train=lab.index[tr].tolist(), test=lab.index[te].tolist()))
    save_json(folds, path)
    return folds


def cell_id(grade, sex, vendor):
    """Bias cell c = (grade, sex, vendor) -> integer 0..15 (unknown attributes -> -1)."""
    if grade < 0 or sex < 0 or vendor < 0:
        return -1
    return int(grade) * 4 + int(sex) * 2 + int(vendor)


def add_cells(meta):
    meta = meta.copy()
    meta["cell"] = [cell_id(g, s, v) for g, s, v in zip(meta.grade, meta.sex, meta.vendor)]
    return meta


def bias_aware_weights(meta_tr: pd.DataFrame, beta=0.5, w_max=20.0, unlab_weight=0.5):
    """Eq. (3): w_i = clip((n_bar / n_{c(i)})^beta, 1/w_max, w_max); unlabelled samples get a constant weight."""
    w = np.full(len(meta_tr), unlab_weight, dtype=np.float64)
    lab = meta_tr.cell.values >= 0
    counts = meta_tr.loc[lab, "cell"].value_counts()
    n_bar = counts.mean()
    w[lab] = np.clip((n_bar / meta_tr.loc[lab, "cell"].map(counts).values) ** beta, 1 / w_max, w_max)
    # rows that are labelled but have an unknown attribute: grade-only frequency
    part = (meta_tr.grade.values >= 0) & ~lab
    if part.any():
        gc = meta_tr.loc[meta_tr.grade >= 0, "grade"].value_counts()
        w[part] = np.clip((gc.mean() / meta_tr.loc[part, "grade"].map(gc).values) ** beta, 1 / w_max, w_max)
    return w


class PatchDS(Dataset):
    def __init__(self, X, meta, idx, aug=False, syn_X=None, syn_meta=None):
        self.X = X[idx]
        m = meta.loc[idx]
        self.y = m.grade.values.astype(np.int64)
        self.sex = m.sex.values.astype(np.int64)
        self.vendor = m.vendor.values.astype(np.int64)
        self.region = m.region.values.astype(np.int64)
        self.is_syn = np.zeros(len(idx), dtype=np.int64)
        if syn_X is not None and len(syn_X):
            self.X = np.concatenate([self.X, syn_X])
            self.y = np.concatenate([self.y, syn_meta.grade.values])
            self.sex = np.concatenate([self.sex, syn_meta.sex.values])
            self.vendor = np.concatenate([self.vendor, syn_meta.vendor.values])
            self.region = np.concatenate([self.region, syn_meta.region.values])
            self.is_syn = np.concatenate([self.is_syn, np.ones(len(syn_X), dtype=np.int64)])
        self.aug = aug

    def __len__(self):
        return len(self.X)

    def __getitem__(self, i):
        x = torch.from_numpy(np.asarray(self.X[i], dtype=np.float32))
        if self.aug:
            x = augment(x)
        return x, self.y[i], self.sex[i], self.vendor[i], self.region[i], self.is_syn[i]


def augment(x):
    """Anatomy-preserving augmentation (no flips: anterior wedging must keep its orientation)."""
    import torchvision.transforms.v2.functional as F
    ang = float(np.random.uniform(-7, 7))
    tx, ty = np.random.randint(-4, 5, size=2).tolist()
    sc = float(np.random.uniform(0.94, 1.06))
    x = F.affine(x, angle=ang, translate=[tx, ty], scale=sc, shear=[0.0], fill=-1.0)
    x = x * float(np.random.uniform(0.92, 1.08)) + float(np.random.uniform(-0.05, 0.05))
    return x.clamp(-1, 1)
