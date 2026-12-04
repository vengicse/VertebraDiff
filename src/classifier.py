"""Downstream Genant-grade classifier (ResNet-18, 2.5D input) with all imbalance-handling baselines."""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from torch.utils.data import DataLoader, WeightedRandomSampler

from common import NUM_WORKERS, N_GRADES, device, seed_all
from data import PatchDS, cell_id


class NormedLinear(nn.Module):
    def __init__(self, i, o):
        super().__init__()
        self.w = nn.Parameter(torch.empty(i, o).uniform_(-1, 1).renorm_(2, 1, 1e-5).mul_(1e5))

    def forward(self, x):
        return F.normalize(x, dim=1) @ F.normalize(self.w, dim=0)


class Net(nn.Module):
    def __init__(self, normed=False, pretrained=True):
        super().__init__()
        try:
            w = torchvision.models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
            r = torchvision.models.resnet18(weights=w)
        except Exception:
            r = torchvision.models.resnet18(weights=None)
        r.fc = nn.Identity()
        self.body = r
        self.head = NormedLinear(512, N_GRADES) if normed else nn.Linear(512, N_GRADES)

    def forward(self, x, return_feat=False):
        x = F.interpolate(x, size=128, mode="bilinear", align_corners=False)
        f = self.body(x)
        out = self.head(f)
        return (out, f) if return_feat else out


def focal(logits, y, gamma=2.0, weight=None, reduction="none"):
    ce = F.cross_entropy(logits, y, weight=weight, reduction="none")
    p = torch.exp(-F.cross_entropy(logits, y, reduction="none"))
    return (1 - p) ** gamma * ce


def train_eval(X, meta, tr_idx, te_idx, cfg, seed=0, epochs=40, bs=64, lr=3e-4, syn=None, return_model=False):
    """cfg keys: aug(bool) sampler(none|class|cell) loss(ce|focal|cbfocal|ldam) mixup(bool)."""
    seed_all(seed)
    dev = device()
    syn_X, syn_meta = syn if syn is not None else (None, None)
    ds = PatchDS(X, meta, tr_idx, aug=cfg.get("aug", True), syn_X=syn_X, syn_meta=syn_meta)
    cnt = np.bincount(ds.y, minlength=N_GRADES).astype(np.float64)

    if cfg.get("sampler") == "class":
        w = 1.0 / cnt[ds.y]
    elif cfg.get("sampler") == "cell":                     # bias-aware sampler over (grade, sex, vendor) cells
        cells = np.array([cell_id(g, s, v) for g, s, v in zip(ds.y, ds.sex, ds.vendor)])
        cells = np.where(cells < 0, 100 + ds.y, cells)
        cc = {c: n for c, n in zip(*np.unique(cells, return_counts=True))}
        w = np.array([1.0 / np.sqrt(cc[c]) for c in cells])
        w = w / np.bincount(ds.y, weights=w)[ds.y] * (cnt[ds.y] ** 0.5)  # grade mass ~ sqrt(n_grade)
    else:
        w = None
    if w is None:
        dl = DataLoader(ds, bs, shuffle=True, num_workers=NUM_WORKERS, drop_last=True, pin_memory=True)
    else:
        dl = DataLoader(ds, bs, sampler=WeightedRandomSampler(torch.as_tensor(w), len(ds)), num_workers=NUM_WORKERS,
                        drop_last=True, pin_memory=True)

    loss_kind = cfg.get("loss", "ce")
    model = Net(normed=loss_kind == "ldam").to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    steps = epochs * len(dl)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.1)
    cnt_t = torch.as_tensor(cnt, device=dev, dtype=torch.float32).clamp_min(1)
    eff = (1 - 0.999 ** cnt_t) / (1 - 0.999)                 # effective number (Cui et al., 2019)
    cb_w = (1 / eff) / (1 / eff).sum() * N_GRADES
    margins = 1.0 / cnt_t ** 0.25
    margins = margins * (0.5 / margins.max())
    amp = dict(device_type="cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda")

    for ep in range(epochs):
        model.train()
        for x, y, *_ in dl:
            x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
            if cfg.get("mixup"):
                lam = float(np.random.beta(0.4, 0.4))
                perm = torch.randperm(x.shape[0], device=dev)
                x = lam * x + (1 - lam) * x[perm]
            with torch.autocast(**amp):
                logits = model(x).float()
            if loss_kind == "ldam":
                drw = cb_w if ep >= int(0.75 * epochs) else None
                lf = lambda t: F.cross_entropy(30 * (logits - F.one_hot(t, N_GRADES) * margins[None]), t, weight=drw)
            elif loss_kind == "focal":
                lf = lambda t: focal(logits, t).mean()
            elif loss_kind == "cbfocal":
                lf = lambda t: (focal(logits, t) * cb_w[t]).mean()
            else:
                lf = lambda t: F.cross_entropy(logits, t)
            loss = lam * lf(y) + (1 - lam) * lf(y[perm]) if cfg.get("mixup") else lf(y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sch.step()

    probs, feats = predict(model, X[te_idx])
    if return_model:
        return probs, feats, model
    return probs, feats


@torch.no_grad()
def predict(model, Xs, bs=512):
    dev = device()
    model.eval()
    P, Fs = [], []
    for i in range(0, len(Xs), bs):
        x = torch.as_tensor(np.asarray(Xs[i:i + bs], dtype=np.float32), device=dev)
        lo, f = model(x, return_feat=True)
        if isinstance(model.head, NormedLinear):
            lo = lo * 30
        P.append(F.softmax(lo.float(), 1).cpu().numpy())
        Fs.append(f.float().cpu().numpy())
    return np.concatenate(P), np.concatenate(Fs)
