"""VertebraDiff: anatomy-preserving, bias-aware conditional diffusion (+ its ablations and the cDDPM baseline).

Components (paper Sec. 3):
  * forward process  x_t = sqrt(abar_t) x_0 + sqrt(1 - abar_t) eps                                    (Eq. 1)
  * anatomy conditioning: the 2-channel vertebra mask M (target, neighbours) is concatenated to x_t
  * ordinal grade embedding  e(y) = v_0 + sum_{k<=y} v_k  + sex / vendor / region embeddings        (Eq. 2)
  * endplate-weighted denoising loss  L_eps = E[(1 + lambda_b B(M)) * ||eps - eps_theta||^2]        (Eq. 3)
  * morphology-consistency loss  L_mc = abar_t [1 - Dice_soft(S(x0_hat), S(x0) | R(M))]              (Eq. 4)
  * bias-aware sampling of training cells  pi_i ~ (n_bar / n_c(i))^beta                              (Eq. 5)
  * classifier-free guidance on the label/attribute tokens (anatomy is never dropped)                 (Eq. 8)
"""
import argparse
import copy
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from diffusers import DDIMScheduler, DDPMScheduler, UNet2DModel
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from common import IMG, NUM_WORKERS, OUT, device, is_smoke, load_dataset, load_masks, save_json, seed_all
from data import add_cells, bias_aware_weights, make_folds

DIFF_CFGS = {
    "vdiff":        dict(ordinal=True,  attrs=True,  unlab=True,  bias=True,  mask=True,  anat=True),   # proposed
    "vdiff_noanat": dict(ordinal=True,  attrs=True,  unlab=True,  bias=True,  mask=True,  anat=False),  # ablation
    "vdiff_nomask": dict(ordinal=True,  attrs=True,  unlab=True,  bias=True,  mask=False, anat=False),  # ablation
    "cddpm":        dict(ordinal=False, attrs=False, unlab=False, bias=False, mask=False, anat=False),  # baseline
}
LAMBDA_B, MU_MC, BONE_THR, BONE_K = 2.0, 0.1, -0.40, 20.0   # B-band weight, L_mc weight, 200 HU in [-1,1], slope


class CondEncoder(nn.Module):
    """(grade, sex, vendor, region) -> vector added to the UNet time embedding. -1 = null/unknown/dropped."""

    def __init__(self, dim, ordinal=True, attrs=True):
        super().__init__()
        self.ordinal, self.attrs = ordinal, attrs
        if ordinal:
            self.v0 = nn.Parameter(torch.randn(dim) * 0.02)
            self.steps = nn.Parameter(torch.randn(3, dim) * 0.02)
            self.g_null = nn.Parameter(torch.zeros(dim))
        else:
            self.g_emb = nn.Embedding(5, dim)
        self.sex = nn.Embedding(3, dim)
        self.vendor = nn.Embedding(3, dim)
        self.region = nn.Embedding(4, dim)
        self.mlp = nn.Sequential(nn.Linear(dim, dim), nn.SiLU(), nn.Linear(dim, dim))

    def grade_vec(self, g):
        if self.ordinal:
            k = torch.arange(3, device=g.device)[None]
            cum = (k < g[:, None]).float()                         # cumulative (ordinal) code
            e = self.v0[None] + cum @ self.steps
            return torch.where((g < 0)[:, None], self.g_null[None].expand_as(e), e)
        return self.g_emb(torch.where(g < 0, torch.full_like(g, 4), g))

    def forward(self, g, sex, vendor, region):
        e = self.grade_vec(g)
        if self.attrs:
            e = e + self.sex(torch.where(sex < 0, 2, sex)) + self.vendor(torch.where(vendor < 0, 2, vendor)) \
                + self.region(torch.where(region < 0, 3, region))
        return self.mlp(e)


class CondDiffusion(nn.Module):
    def __init__(self, ordinal=True, attrs=True, mask=True, small=False):
        super().__init__()
        ch = (32, 64, 64, 64) if small else (64, 128, 192, 256)
        self.use_mask = mask
        self.unet = UNet2DModel(
            sample_size=IMG, in_channels=3 + (2 if mask else 0), out_channels=3, layers_per_block=2,
            block_out_channels=ch,
            down_block_types=("DownBlock2D", "DownBlock2D", "AttnDownBlock2D", "DownBlock2D"),
            up_block_types=("UpBlock2D", "AttnUpBlock2D", "UpBlock2D", "UpBlock2D"),
            class_embed_type="identity")
        self.cond = CondEncoder(ch[0] * 4, ordinal, attrs)

    def forward(self, x, t, m, g, sex, vendor, region):
        if self.use_mask:
            x = torch.cat([x, m * 2 - 1], 1)
        return self.unet(x, t, class_labels=self.cond(g, sex, vendor, region)).sample


class DiffDS(Dataset):
    def __init__(self, X, Ms, meta, idx):
        self.X, self.M = X[idx], Ms[idx]
        m = meta.loc[idx]
        self.a = [m[c].values.astype(np.int64) for c in ("grade", "sex", "vendor", "region")]

    def __len__(self):
        return len(self.X)

    def __getitem__(self, i):
        return (torch.from_numpy(np.asarray(self.X[i], np.float32)), torch.from_numpy(np.asarray(self.M[i], np.float32)),
                *[a[i] for a in self.a])


def drop_conditions(g, sex, vendor, region, p_attr=0.15, p_all=0.10):
    """Condition dropout for classifier-free guidance (Ho & Salimans, 2022); the anatomy mask is kept."""
    B = g.shape[0]
    drop_all = torch.rand(B, device=g.device) < p_all
    return [torch.where(drop_all | (torch.rand(B, device=g.device) < p_attr), torch.full_like(a, -1), a)
            for a in (g, sex, vendor, region)]


def boundary_band(m, r=2):
    """B(M): morphological gradient (dilation - erosion) of the vertebra union -> endplates and cortices."""
    u = m.amax(1, keepdim=True)
    dil = F.max_pool2d(u, 2 * r + 1, 1, r)
    ero = 1 - F.max_pool2d(1 - u, 2 * r + 1, 1, r)
    return (dil - ero).clamp(0, 1), F.max_pool2d(u, 9, 1, 4)


def soft_bone(x):
    return torch.sigmoid(BONE_K * (x - BONE_THR))


def shift(x, m, max_px=3):
    dx, dy = np.random.randint(-max_px, max_px + 1, size=2)
    return (torch.roll(x, shifts=(int(dy), int(dx)), dims=(2, 3)), torch.roll(m, shifts=(int(dy), int(dx)), dims=(2, 3)))


def train(fold, name, steps, bs=int(os.environ.get("VD_DIFF_BS", 64)), lr=2e-4, seed=0):
    cfg = DIFF_CFGS[name]
    seed_all(seed)
    dev = device()
    X, meta = load_dataset()
    Ms = load_masks()
    meta = add_cells(meta)
    folds = make_folds(meta)
    tr = list(folds[fold]["train"])
    if cfg["unlab"]:
        tr += meta.index[meta.labelled == 0].tolist()
    ds = DiffDS(X, Ms, meta, tr)
    w = bias_aware_weights(meta.loc[tr]) if cfg["bias"] else np.ones(len(tr))
    sampler = WeightedRandomSampler(torch.as_tensor(w, dtype=torch.double), num_samples=steps * bs, replacement=True)
    dl = DataLoader(ds, batch_size=bs, sampler=sampler, num_workers=NUM_WORKERS, drop_last=True, pin_memory=True)

    model = CondDiffusion(cfg["ordinal"], cfg["attrs"], cfg["mask"], small=is_smoke()).to(dev)
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = DDPMScheduler(num_train_timesteps=1000, beta_schedule="squaredcos_cap_v2")
    abar = sched.alphas_cumprod.to(dev)
    log, t0, it = [], time.time(), 0
    amp = dict(device_type="cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda")
    for x, m, y, sex, ven, reg in dl:
        x, m, y, sex, ven, reg = (v.to(dev, non_blocking=True) for v in (x, m, y, sex, ven, reg))
        x, m = shift(x, m)
        if not cfg["attrs"]:
            sex, ven, reg = (torch.full_like(v, -1) for v in (sex, ven, reg))
        g, sex, ven, reg = drop_conditions(y, sex, ven, reg)
        noise = torch.randn_like(x)
        t = torch.randint(0, 1000, (x.shape[0],), device=dev)
        xt = sched.add_noise(x, noise, t)                                   # Eq. (1)
        with torch.autocast(**amp):
            pred = model(xt, t, m, g, sex, ven, reg).float()
        if cfg["anat"]:
            band, roi = boundary_band(m)
            loss_eps = ((1 + LAMBDA_B * band) * (pred - noise) ** 2).mean()  # Eq. (3)
            a = abar[t].view(-1, 1, 1, 1)
            x0_hat = ((xt - (1 - a).sqrt() * pred) / a.sqrt()).clamp(-1, 1)
            sb_hat, sb = soft_bone(x0_hat[:, 1:2]) * roi, soft_bone(x[:, 1:2]) * roi
            dice = (2 * (sb_hat * sb).sum((1, 2, 3)) + 1) / (sb_hat.sum((1, 2, 3)) + sb.sum((1, 2, 3)) + 1)
            loss_mc = (a.view(-1) * (1 - dice)).mean()                       # Eq. (4)
            loss = loss_eps + MU_MC * loss_mc                                # Eq. (5) under bias-aware sampling
        else:
            loss_mc = torch.zeros((), device=dev)
            loss = F.mse_loss(pred, noise)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        with torch.no_grad():
            d = min(0.999, (1 + it) / (10 + it))
            for pe, pm in zip(ema.parameters(), model.parameters()):
                pe.lerp_(pm, 1 - d)
        if it % 100 == 0:
            log.append(dict(step=it, loss=float(loss), loss_mc=float(loss_mc), sec=time.time() - t0))
            if it % 1000 == 0:
                print(f"[{name} f{fold}] step {it} loss {loss.item():.4f} mc {float(loss_mc):.4f} "
                      f"{time.time() - t0:.0f}s", flush=True)
        it += 1
        if it >= steps:
            break
    path = OUT / "diffusion" / f"{name}_f{fold}.pt"
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(state=ema.state_dict(), cfg=cfg, small=is_smoke()), path)
    save_json(log, OUT / "diffusion" / f"{name}_f{fold}_log.json")
    return path


def load_model(name, fold):
    ck = torch.load(OUT / "diffusion" / f"{name}_f{fold}.pt", map_location="cpu")
    c = ck["cfg"]
    m = CondDiffusion(c["ordinal"], c["attrs"], c["mask"], small=ck["small"])
    m.load_state_dict(ck["state"])
    return m.to(device()).eval(), c


@torch.no_grad()
def sample(model, g, sex, vendor, region, masks=None, guidance=2.0, n_steps=None, bs=256, seed=0):
    """DDIM sampling with classifier-free guidance (Eq. 8). Label inputs are int arrays (-1 = null);
    masks (N,2,H,W) are the anatomy conditions (ignored by models without anatomy conditioning)."""
    dev = device()
    gen = torch.Generator(device=dev).manual_seed(seed)
    sched = DDIMScheduler(num_train_timesteps=1000, beta_schedule="squaredcos_cap_v2", clip_sample=True)
    sched.set_timesteps(n_steps or int(os.environ.get("VD_DDIM_STEPS", 50)))
    if masks is None:
        masks = np.zeros((len(g), 2, IMG, IMG), np.float32)
    outs = []
    amp = dict(device_type="cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda")
    for i in range(0, len(g), bs):
        c = [torch.as_tensor(np.asarray(a[i:i + bs]), device=dev, dtype=torch.long) for a in (g, sex, vendor, region)]
        m = torch.as_tensor(np.asarray(masks[i:i + bs], np.float32), device=dev)
        n = c[0].shape[0]
        null = [torch.full_like(c[0], -1)] * 4
        x = torch.randn((n, 3, IMG, IMG), device=dev, generator=gen)
        for t in sched.timesteps:
            tt = torch.full((n,), int(t), device=dev, dtype=torch.long)
            with torch.autocast(**amp):
                e = model(torch.cat([x, x]), torch.cat([tt, tt]), torch.cat([m, m]),
                          *[torch.cat([a, b]) for a, b in zip(c, null)]).float()
            ec, eu = e.chunk(2)
            x = sched.step(eu + guidance * (ec - eu), t, x).prev_sample
        outs.append(x.clamp(-1, 1).cpu().numpy().astype(np.float16))
    return np.concatenate(outs)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, required=True)
    ap.add_argument("--name", default="vdiff", choices=list(DIFF_CFGS))
    ap.add_argument("--steps", type=int, default=6000)
    a = ap.parse_args()
    train(a.fold, a.name, a.steps)
