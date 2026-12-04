"""Turn VerSe CT volumes into vertebra-centred 2.5D sagittal patches with grade + bias metadata.

Output: data/processed/patches.npy  (N,3,64,64) float16 in [-1,1]
        data/processed/masks.npy     (N,2,64,64) uint8 anatomy masks (target vertebra, neighbouring vertebrae)
        data/processed/meta.csv      one row per vertebra
Each patch = 3 parasagittal slices (-3, 0, +3 mm) through the vertebral centroid, 80x80 mm FOV,
1 mm isotropic resampling, bone window [-250, 1250] HU -> [-1, 1], resized to 64x64.

`--smoke` writes a tiny procedurally generated dataset ONLY for testing the code path; every result
produced from it is flagged and the paper builder refuses to use it.
"""
import argparse
import re
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage

from common import HU_WIN, IMG, LEVELS, PROC, RAW, level_region

FOV, HALF = 80, 44


def series_key(fname: str):
    m = re.search(r"split-(verse|gl)(\d+)", fname) or re.search(r"sub-(verse|gl)(\d+)", fname)
    return f"{m.group(1)}{int(m.group(2)):03d}"


def find_pairs(root: Path):
    pairs = {}
    def real(p: Path):  # skip macOS resource-fork junk shipped inside the VerSe zips
        return "__MACOSX" not in p.parts and not p.name.startswith("._")

    for ct in filter(real, root.rglob("*_ct.nii.gz")):
        msk_name = ct.name.replace("_ct.nii.gz", "_seg-vert_msk.nii.gz")
        hits = [h for h in root.rglob(msk_name) if real(h)]
        if not hits:
            continue
        key = series_key(ct.name)
        low = str(ct).lower()   # VerSe'20 zips extract to dataset-01training / -02validation / -03test
        src = "verse19" if "verse19" in low else ("verse20" if ("verse20" in low or "dataset-0" in low) else "unknown")
        if key in pairs and pairs[key][2] == "verse19":
            continue
        pairs[key] = (ct, hits[0], src)
    return pairs


def window(x):
    lo, hi = HU_WIN
    return np.clip((x - lo) / (hi - lo) * 2 - 1, -1, 1)


def extract_patches(job):
    import nibabel as nib
    key, ct_path, msk_path, labels_wanted = job
    try:
        img = nib.as_closest_canonical(nib.load(str(ct_path)))
        msk = nib.as_closest_canonical(nib.load(str(msk_path)))
        vol = np.asarray(img.dataobj, dtype=np.float32)
        seg = np.asarray(msk.dataobj).astype(np.int16)
        zooms = np.array(img.header.get_zooms()[:3], dtype=np.float32)
    except Exception as e:  # corrupt file
        print("skip", key, e)
        return []
    out = []
    for lab in np.unique(seg):
        lab = int(lab)
        if lab not in LEVELS or (labels_wanted is not None and lab not in labels_wanted):
            continue
        idx = np.argwhere(seg == lab)
        if len(idx) < 500:
            continue
        c = np.round(idx.mean(0)).astype(int)
        half = np.ceil(HALF / zooms).astype(int)
        lo, hi = c - half, c + half + 1
        pad = [(max(0, -l), max(0, h - s)) for l, h, s in zip(lo, hi, vol.shape)]
        sl = tuple(slice(max(0, l), min(s, h)) for l, h, s in zip(lo, hi, vol.shape))
        crop = np.pad(vol[sl], pad, constant_values=-1024)
        crop = ndimage.zoom(crop, zooms, order=1)  # -> ~1 mm isotropic
        scrop = ndimage.zoom(np.pad(seg[sl], pad, constant_values=0), zooms, order=0)  # same 1 mm grid
        cx, cy, cz = (np.array(crop.shape) // 2)

        def plane(a, order):
            s = a.T[::-1]                                              # rows: superior -> inferior
            r0, c0 = s.shape[0] // 2 - FOV // 2, s.shape[1] // 2 - FOV // 2
            s = s[max(0, r0):r0 + FOV, max(0, c0):c0 + FOV]
            return ndimage.zoom(s, (IMG / s.shape[0], IMG / s.shape[1]), order=order)

        chans = [window(plane(crop[np.clip(cx + dx, 0, crop.shape[0] - 1)], 1)) for dx in (-3, 0, 3)]
        sm = plane(scrop[np.clip(cx, 0, scrop.shape[0] - 1)], 0)       # (A, S) label plane, nearest
        m = np.stack([sm == lab, (sm > 0) & (sm != lab)]).astype(np.uint8)
        out.append((key, lab, np.stack(chans).astype(np.float16), m))
    return out


def load_tables():
    g = pd.read_excel(RAW / "ryai190138_appendixe1.xlsx", sheet_name="VerSe_dataset")
    a = pd.read_excel(RAW / "verse_datasets_age_sex.xlsx")
    a = a.rename(columns={c: "sex" for c in a.columns if c.startswith("sex")})
    sex = dict(zip(a.subject.astype(str), a.sex))
    age = dict(zip(a.subject.astype(str), a.age))
    v19_subjects = set(a.loc[a.verse_2019 == 1, "subject"].astype(str))
    rows = {}
    name2lab = {v: k for k, v in LEVELS.items()}
    for _, r in g.iterrows():
        key = f"verse{int(r.verse_ID):03d}"
        subj = f"verse{int(r.subject_ID):03d}"
        for lvl, lab in name2lab.items():
            v = r.get(f"{lvl}_fx-g")
            if pd.isna(v) or str(v).strip().lower() == "x":
                continue
            rows[(key, lab)] = dict(
                grade=int(float(v)), shape=r.get(f"{lvl}_fx-s"), subject=subj, split19=r.dataset,
                device=int(r.CT_device), age=float(r.age_ct),
                sex=sex.get(subj, sex.get(key, np.nan)))
    return rows, sex, age, v19_subjects


def build(n_workers, with_unlabelled):
    pairs = find_pairs(RAW / "verse")
    graded, sex, age, v19_subjects = load_tables()
    jobs = []
    for key, (ct, msk, src) in pairs.items():
        labelled = any(k == key for k, _ in graded)
        if labelled:
            jobs.append((key, ct, msk, {lab for k, lab in graded if k == key}))
        elif with_unlabelled and src == "verse20" and key not in v19_subjects:
            jobs.append((key, ct, msk, None))
    print(f"{len(jobs)} series to process ({sum(1 for j in jobs if j[3] is not None)} graded)")
    # Robust parallel extraction: one fresh worker per series, per-series disk cache (resumable) and a timeout,
    # so a scan that crashes or hangs a worker is skipped and logged instead of dead-locking the pool.
    import pickle
    from multiprocessing import TimeoutError as MPTimeout
    cache = PROC / "cache"
    cache.mkdir(parents=True, exist_ok=True)
    results, skipped = {}, []
    todo = []
    for j in jobs:
        f = cache / f"{j[0]}.pkl"
        if f.exists():
            results[j[0]] = pickle.loads(f.read_bytes())
        else:
            todo.append(j)
    print(f"{len(results)} series cached, {len(todo)} to extract", flush=True)
    with Pool(n_workers, maxtasksperchild=1) as pool:
        handles = [(j[0], pool.apply_async(extract_patches, (j,))) for j in todo]
        for n, (key, h) in enumerate(handles):
            try:
                res = h.get(timeout=900)
            except MPTimeout:
                skipped.append(key)
                print("TIMEOUT/CRASH - skipped series", key, flush=True)
                continue
            (cache / f"{key}.pkl").write_bytes(pickle.dumps(res))
            results[key] = res
            if n % 20 == 0:
                print(f"  extracted {n + 1}/{len(todo)}", flush=True)
    if skipped:
        print("skipped series:", skipped)
    X, M, MS = [], [], []
    for key in sorted(results):                       # deterministic row order
        for _, lab, patch, msk in sorted(results[key], key=lambda r: r[1]):
                info = graded.get((key, lab))
                if info is None:
                    info = dict(grade=-1, shape=np.nan, subject=key, split19="none", device=-1,
                                age=age.get(key, np.nan), sex=sex.get(key, np.nan))
                X.append(patch)
                MS.append(msk)
                M.append(dict(series=key, level=lab, level_name=LEVELS[lab], region=level_region(lab), **info))
    X = np.stack(X)
    meta = pd.DataFrame(M)
    meta["vendor"] = meta.device.map(lambda d: -1 if d < 0 else (0 if d in (1, 2, 3) else 1))  # 0 Philips, 1 Siemens
    meta["sex"] = meta.sex.fillna(-1).astype(int)
    meta["age_group"] = np.where(meta.age.isna(), -1, (meta.age >= 65).astype(int))
    meta["labelled"] = (meta.grade >= 0).astype(int)
    np.save(PROC / "patches.npy", X)
    np.save(PROC / "masks.npy", np.stack(MS))
    meta.to_csv(PROC / "meta.csv", index=False)
    print(meta.groupby("labelled").size(), "\n", meta[meta.labelled == 1].grade.value_counts().sort_index())


def build_smoke(n_lab=400, n_unlab=300, seed=0):
    """Procedural box 'vertebrae' (anterior wedging grows with grade) - for CODE TESTING ONLY."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[:IMG, :IMG]
    X, M, MS = [], [], []
    grades = rng.choice(4, size=n_lab, p=[0.78, 0.1, 0.08, 0.04]).tolist() + [-1] * n_unlab
    for i, g in enumerate(grades):
        loss = [0.0, 0.22, 0.32, 0.5][max(g, 0)]
        hp = 11 + rng.normal(0, 0.7)                      # posterior half-height
        x0, x1 = 22, 46                                   # body columns (anterior = right)
        ha = hp * (1 - loss * np.clip((xx - x0) / (x1 - x0), 0, 1))
        tgt = (xx >= x0) & (xx <= x1) & (np.abs(yy - 32) <= ha)
        tgt |= (xx >= 12) & (xx < x0 - 3) & (np.abs(yy - 32) <= 2)          # posterior elements
        nb = (xx >= x0) & (xx <= x1) & ((np.abs(yy - 32 + 2 * hp + 4) <= hp - 1) | (np.abs(yy - 32 - 2 * hp - 4) <= hp - 1))
        img = (tgt | nb) * 1.4 - 0.8 + rng.normal(0, 0.12, tgt.shape)
        X.append(np.stack([img] * 3).astype(np.float16))
        MS.append(np.stack([tgt, nb & ~tgt]).astype(np.uint8))
        subj = f"verse{i // 6:03d}"
        lab = 8 + i % 18
        M.append(dict(series=subj, level=lab, level_name=LEVELS[lab], region=level_region(lab), grade=g,
                      shape=np.nan, subject=subj, split19="smoke", device=int(rng.integers(1, 6)) if g >= 0 else -1,
                      age=float(rng.integers(40, 90)), sex=int(rng.integers(0, 2))))
    meta = pd.DataFrame(M)
    meta["vendor"] = meta.device.map(lambda d: -1 if d < 0 else (0 if d in (1, 2, 3) else 1))
    meta["age_group"] = (meta.age >= 65).astype(int)
    meta["labelled"] = (meta.grade >= 0).astype(int)
    np.save(PROC / "patches.npy", np.stack(X))
    np.save(PROC / "masks.npy", np.stack(MS))
    meta.to_csv(PROC / "meta.csv", index=False)
    (PROC / "SMOKE_DATA").write_text("procedural test data - never report results from this")
    print("smoke dataset written", meta.shape)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--no-unlabelled", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    if a.smoke:
        build_smoke()
    else:
        f = PROC / "SMOKE_DATA"
        if f.exists():
            f.unlink()
        build(a.workers, not a.no_unlabelled)
