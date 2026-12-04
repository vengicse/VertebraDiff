"""Grade-conditional DCGAN baseline (projection discriminator, hinge loss, spectral norm).
Represents GAN-based augmentation as used by Frid-Adar et al. (2018), El Kojok et al. (2025), D.N. et al. (2025)."""
import argparse

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils import spectral_norm as SN
from torch.utils.data import DataLoader, WeightedRandomSampler

from common import NUM_WORKERS, OUT, device, load_dataset, save_json, seed_all
from data import PatchDS, make_folds

Z = 128


class G(nn.Module):
    def __init__(self, ch=64):
        super().__init__()
        self.emb = nn.Embedding(4, Z)
        self.fc = nn.Linear(2 * Z, ch * 8 * 4 * 4)
        def up(i, o):
            return nn.Sequential(nn.Upsample(scale_factor=2), nn.Conv2d(i, o, 3, 1, 1), nn.BatchNorm2d(o), nn.ReLU(True))
        self.net = nn.Sequential(up(ch * 8, ch * 8), up(ch * 8, ch * 4), up(ch * 4, ch * 2), up(ch * 2, ch),
                                 nn.Conv2d(ch, 3, 3, 1, 1), nn.Tanh())
        self.ch = ch

    def forward(self, z, y):
        h = self.fc(torch.cat([z, self.emb(y)], 1)).view(-1, self.ch * 8, 4, 4)
        return self.net(h)


class D(nn.Module):
    def __init__(self, ch=64):
        super().__init__()
        def dn(i, o):
            return nn.Sequential(SN(nn.Conv2d(i, o, 4, 2, 1)), nn.LeakyReLU(0.2, True))
        self.net = nn.Sequential(dn(3, ch), dn(ch, ch * 2), dn(ch * 2, ch * 4), dn(ch * 4, ch * 8))
        self.lin = SN(nn.Linear(ch * 8, 1))
        self.proj = SN(nn.Embedding(4, ch * 8))

    def forward(self, x, y):
        h = self.net(x).sum(dim=(2, 3))
        return self.lin(h).squeeze(1) + (self.proj(y) * h).sum(1)


def train(fold, steps=20000, bs=int(__import__("os").environ.get("VD_DIFF_BS", 64)), seed=0):
    seed_all(seed)
    dev = device()
    X, meta = load_dataset()
    tr = make_folds(meta)[fold]["train"]
    ds = PatchDS(X, meta, tr, aug=False)
    cnt = np.bincount(ds.y, minlength=4)
    w = 1.0 / np.sqrt(cnt[ds.y])            # mild class balancing so rare grades are seen
    dl = DataLoader(ds, bs, sampler=WeightedRandomSampler(torch.as_tensor(w), steps * bs), num_workers=NUM_WORKERS, drop_last=True)
    g, d = G().to(dev), D().to(dev)
    og = torch.optim.Adam(g.parameters(), 2e-4, betas=(0.0, 0.9))
    od = torch.optim.Adam(d.parameters(), 2e-4, betas=(0.0, 0.9))
    log, it = [], 0
    for x, y, *_ in dl:
        x, y = x.to(dev), y.to(dev)
        z = torch.randn(x.shape[0], Z, device=dev)
        fake = g(z, y)
        ld = F.relu(1 - d(x, y)).mean() + F.relu(1 + d(fake.detach(), y)).mean()
        od.zero_grad(); ld.backward(); od.step()
        lg = -d(fake, y).mean()
        og.zero_grad(); lg.backward(); og.step()
        if it % 100 == 0:
            log.append(dict(step=it, d=float(ld), g=float(lg)))
        it += 1
        if it >= steps:
            break
    torch.save(g.state_dict(), OUT / "diffusion" / f"cgan_f{fold}.pt")
    save_json(log, OUT / "diffusion" / f"cgan_f{fold}_log.json")


@torch.no_grad()
def sample(fold, grades, seed=0):
    dev = device()
    g = G().to(dev)
    g.load_state_dict(torch.load(OUT / "diffusion" / f"cgan_f{fold}.pt", map_location=dev))
    g.eval()
    torch.manual_seed(seed)
    out = []
    for i in range(0, len(grades), 256):
        y = torch.as_tensor(np.asarray(grades[i:i + 256]), device=dev, dtype=torch.long)
        out.append(g(torch.randn(len(y), Z, device=dev), y).cpu().numpy().astype(np.float16))
    return np.concatenate(out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, required=True)
    ap.add_argument("--steps", type=int, default=20000)
    a = ap.parse_args()
    (OUT / "diffusion").mkdir(parents=True, exist_ok=True)
    train(a.fold, a.steps)
