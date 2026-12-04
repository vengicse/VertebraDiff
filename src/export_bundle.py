"""Pack the small artefacts needed for the tables and figures (keeps the download from the pod small)."""
import json
import tarfile

import numpy as np

from common import OUT, PROC, ROOT, load_dataset, load_masks
from synth import SETS, SYN_DIR


def main():
    X, meta = load_dataset()
    Ms = load_masks()
    rng = np.random.default_rng(0)
    ex = {}
    lab = meta[meta.labelled == 1]
    for g in range(4):                                   # real examples per grade (Fig. 2/4)
        idx = rng.choice(lab.index[lab.grade == g], size=min(12, (lab.grade == g).sum()), replace=False)
        ex[f"real_g{g}"], ex[f"real_m{g}"], ex[f"real_i{g}"] = X[idx].astype(np.float16), Ms[idx], idx
    for name in list(SETS) + ["vdiff_candidates"]:      # 48 synthetic examples per set, fold 0
        p = SYN_DIR / f"{name}_f0.npy"
        if p.exists():
            Xs = np.load(p)
            k = rng.choice(len(Xs), size=min(24, len(Xs)), replace=False)
            ex[f"syn_{name}"] = Xs[k]
            ex[f"syn_{name}_idx"] = k
            mp = SYN_DIR / f"{name}_masks_f0.npy"
            if mp.exists():
                ex[f"syn_{name}_masks"] = np.load(mp)[k]
    np.savez_compressed(OUT / "results" / "examples.npz", **ex)
    gp = OUT / "results" / "grid_samples_f0.npz"          # keep 12 counterfactuals per grade for Fig. 3
    if gp.exists():
        d = dict(np.load(gp))
        sel = np.concatenate([np.where(d["g"] == g)[0][:12] for g in range(4)])
        np.savez_compressed(OUT / "results" / "grid_small_f0.npz", **{k: v[sel] for k, v in d.items()})
    # per-vertebra morphometry of the real data (dataset section / Fig. 3)
    import morph
    lam = [morph.height_loss(Ms[i][0]) for i in range(len(Ms))]
    meta.assign(lam_mask=lam).to_csv(OUT / "results" / "meta_morph.csv", index=False)
    lite = OUT / "preds_lite"                      # per-vertebra probabilities only (no feature dumps)
    lite.mkdir(exist_ok=True)
    for p in (OUT / "preds").glob("*.npz"):
        d = np.load(p)
        np.savez_compressed(lite / p.name, idx=d["idx"], P=d["P"].astype(np.float32))
    with tarfile.open(ROOT / "results_bundle.tar.gz", "w:gz") as t:
        for p in [q for q in (OUT / "results").iterdir() if q.name != "grid_samples_f0.npz"]:
            t.add(p, arcname=f"outputs/results/{p.name}")
        for p in ["outputs/preds_lite", "outputs/folds.json", "logs"]:
            if (ROOT / p).exists():
                t.add(ROOT / p, arcname=p)
        for p in SYN_DIR.glob("*.csv"):
            t.add(p, arcname=f"outputs/synthetic/{p.name}")
        for p in SYN_DIR.glob("*.json"):
            t.add(p, arcname=f"outputs/synthetic/{p.name}")
        for p in (OUT / "diffusion").glob("*_log.json"):
            t.add(p, arcname=f"outputs/diffusion/{p.name}")
        t.add(PROC / "meta.csv", arcname="data/processed/meta.csv")
    print("bundle written", (ROOT / "results_bundle.tar.gz").stat().st_size / 1e6, "MB")


if __name__ == "__main__":
    main()
