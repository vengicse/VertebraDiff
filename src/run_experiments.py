"""End-to-end experiment driver (resumable). Usage:
    python src/run_experiments.py --stage all            # full study
    python src/run_experiments.py --stage classify       # only one stage
Stages: diffusion -> gan -> filter -> synth -> quality -> classify -> evaluate
"""
import argparse
import time

import numpy as np
import pandas as pd
import torch

from common import OUT, is_smoke, load_dataset, save_json
from data import N_FOLDS, make_folds

# ---- downstream methods: name -> (classifier cfg, synthetic set) ----------------------------------------------
EXISTING = {
    "ERM":            (dict(aug=False, sampler="none", loss="ce"), None),
    "ERM+Aug":        (dict(aug=True, sampler="none", loss="ce"), None),
    "ROS":            (dict(aug=True, sampler="class", loss="ce"), None),
    "Focal":          (dict(aug=True, sampler="none", loss="focal"), None),
    "CB-Focal":       (dict(aug=True, sampler="none", loss="cbfocal"), None),
    "LDAM-DRW":       (dict(aug=True, sampler="none", loss="ldam"), None),
    "Mixup":          (dict(aug=True, sampler="none", loss="ce", mixup=True), None),
    "cGAN-Aug":       (dict(aug=True, sampler="class", loss="ce"), "cgan"),
    "cDDPM-Aug":      (dict(aug=True, sampler="class", loss="ce"), "cddpm"),
}
PROPOSED = {"VertebraDiff (ours)": (dict(aug=True, sampler="cell", loss="ce"), "vdiff")}
ABLATIONS = {
    "w/o anatomy-aware filter": (dict(aug=True, sampler="cell", loss="ce"), "vdiff_nofilter"),
    "w/o morphometric counterfactuals": (dict(aug=True, sampler="cell", loss="ce"), "vdiff_realmask"),
    "w/o bias-aware budget & sampler": (dict(aug=True, sampler="class", loss="ce"), "vdiff_nobias"),
    "w/o anatomy losses (Eqs. 3-4)": (dict(aug=True, sampler="cell", loss="ce"), "vdiff_noanat"),
    "w/o anatomy conditioning": (dict(aug=True, sampler="cell", loss="ce"), "vdiff_nomask"),
    "w/o synthetic data": (dict(aug=True, sampler="cell", loss="ce"), None),
}
ALL_METHODS = {**EXISTING, **PROPOSED, **ABLATIONS}


def slug(name):
    return "".join(c if c.isalnum() else "_" for c in name).strip("_")


def stage_diffusion(args):
    from diffusion import DIFF_CFGS, train
    for f in args.folds:
        for name in DIFF_CFGS:
            if args.no_ablation and name.startswith("vdiff_"):
                continue
            if not (OUT / "diffusion" / f"{name}_f{f}.pt").exists():
                train(f, name, args.diff_steps)


def stage_gan(args):
    import cgan
    (OUT / "diffusion").mkdir(parents=True, exist_ok=True)
    for f in args.folds:
        if not (OUT / "diffusion" / f"cgan_f{f}.pt").exists():
            cgan.train(f, args.gan_steps)


def filter_model(fold, X, meta, folds, epochs):
    """phi: ROS classifier trained on the real training fold only (used by Eq. 6 and quality metrics)."""
    from classifier import Net, train_eval
    from common import device
    path = OUT / "filter" / f"phi_f{fold}.pt"
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        m = Net(pretrained=False)
        m.load_state_dict(torch.load(path, map_location="cpu"))
        return m.to(device()).eval()
    _, _, m = train_eval(X, meta, folds[fold]["train"], folds[fold]["test"][:2],
                         EXISTING["ROS"][0], seed=123, epochs=epochs, return_model=True)
    torch.save(m.state_dict(), path)
    return m.eval()


def stage_synth(args):
    from common import load_masks
    from synth import SETS, generate_all
    X, meta = load_dataset()
    Ms = load_masks()
    folds = make_folds(meta)
    methods = [k for k in SETS if not (args.no_ablation and k.startswith("vdiff_"))]
    for f in args.folds:
        phi = filter_model(f, X, meta, folds, args.epochs)
        generate_all(f, X, Ms, meta, folds, phi, guidance=args.guidance, rho=args.rho, methods=methods)


def stage_quality(args):
    from common import load_masks
    from quality import evaluate_generators, guidance_sweep
    from synth import SETS
    (OUT / "results").mkdir(parents=True, exist_ok=True)
    X, meta = load_dataset()
    Ms = load_masks()
    folds = make_folds(meta)
    f = args.folds[0]
    phi = filter_model(f, X, meta, folds, args.epochs)
    evaluate_generators(f, X, meta, folds, phi, ["vdiff", "vdiff_candidates"] + [k for k in SETS if k != "vdiff"], Ms)
    guidance_sweep(f, X, Ms, meta, folds, phi)


def stage_classify(args):
    from classifier import train_eval
    from synth import load_syn
    X, meta = load_dataset()
    folds = make_folds(meta)
    methods = {**EXISTING, **PROPOSED, **({} if args.no_ablation else ABLATIONS)}
    pdir = OUT / "preds"
    pdir.mkdir(parents=True, exist_ok=True)
    for name, (cfg, syn_name) in methods.items():
        for seed in range(args.seeds):
            fpath = pdir / f"{slug(name)}_s{seed}.npz"
            if fpath.exists():
                continue
            t0 = time.time()
            idx_all, P_all, feat0 = [], [], None
            for f in range(N_FOLDS):
                syn = load_syn(syn_name, f) if syn_name else None
                te = folds[f]["test"]
                P, feats = train_eval(X, meta, folds[f]["train"], te, cfg, seed=seed, epochs=args.epochs, syn=syn)
                idx_all += te
                P_all.append(P)
                if f == 0:
                    feat0 = feats
            np.savez_compressed(fpath, idx=np.array(idx_all), P=np.concatenate(P_all), feat0=feat0)
            print(f"{name} seed{seed}: {time.time() - t0:.0f}s", flush=True)


def stage_evaluate(args):
    from metrics import all_metrics, paired_bootstrap
    X, meta = load_dataset()
    rows, avgP = [], {}
    for name in ALL_METHODS:
        Ps = []
        for seed in range(args.seeds):
            f = OUT / "preds" / f"{slug(name)}_s{seed}.npz"
            if not f.exists():
                continue
            d = np.load(f)
            m = meta.loc[d["idx"]]
            r = all_metrics(m.grade.values, d["P"], m)
            r.update(method=name, seed=seed)
            rows.append(r)
            Ps.append((d["idx"], d["P"]))
        if Ps:
            order = np.argsort(Ps[0][0])
            avgP[name] = (Ps[0][0][order], np.mean([p[np.argsort(i)] for i, p in Ps], 0))
    df = pd.DataFrame(rows)
    (OUT / "results").mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / "results" / "per_seed_metrics.csv", index=False)
    agg = df.drop(columns="seed").groupby("method").agg(["mean", "std"])
    agg.columns = [f"{a}_{b}" for a, b in agg.columns]
    agg.to_csv(OUT / "results" / "summary_metrics.csv")

    # paired bootstrap: proposed vs every other method on seed-averaged probabilities
    prop = "VertebraDiff (ours)"
    tests = {}
    if prop in avgP:
        idx, Pp = avgP[prop]
        m = meta.loc[idx]
        for name, (idx_b, Pb) in avgP.items():
            if name == prop:
                continue
            tests[name] = {k: paired_bootstrap(m.grade.values, Pp, Pb, m.subject.values, k, n=args.boot)
                           for k in ("macro_f1", "bal_acc", "macro_auroc")}
        np.savez_compressed(OUT / "results" / "avg_probs.npz",
                            **{slug(k): v[1] for k, v in avgP.items()}, idx=idx)
    save_json(dict(smoke=is_smoke(), n_seeds=args.seeds, epochs=args.epochs, diff_steps=args.diff_steps,
                   guidance=args.guidance, rho=args.rho, tests=tests,
                   summary=agg.reset_index().to_dict(orient="records")),
              OUT / "results" / "summary.json")
    print(agg[[c for c in agg.columns if c.split("_")[0] in ("macro", "bal") and c.endswith("mean")]].round(4))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="all")
    ap.add_argument("--folds", type=int, nargs="*", default=list(range(N_FOLDS)))
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--diff-steps", type=int, default=6000)
    ap.add_argument("--gan-steps", type=int, default=20000)
    ap.add_argument("--guidance", type=float, default=2.0)
    ap.add_argument("--rho", type=float, default=0.5)
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--no-ablation", action="store_true")
    a = ap.parse_args()
    stages = ["diffusion", "gan", "synth", "quality", "classify", "evaluate"] if a.stage == "all" else a.stage.split(",")
    for s in stages:
        print(f"===== stage {s} =====", flush=True)
        globals()[f"stage_{s}"](a)
