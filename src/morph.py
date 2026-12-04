"""Vertebral morphometry on 2-D mid-sagittal masks and the Genant morphometric deformation operator.

Paper Sec. 3.3 (Eqs. 6-7):
  * height profile h(u) of the vertebral body along the antero-posterior axis u in [0, 1] (0 = posterior wall)
  * Genant height-loss index  lambda(M) = 1 - min(h_a, h_m, h_p) / max(h_a, h_m, h_p)
  * deformation T_{lambda*, s}: each body column is compressed about its vertical midpoint by
        s(u) = 1 - lambda* . w_s(u),   w_wedge = u, w_biconcave = sin(pi u), w_crush = max(u, sin(pi u))
    so that healthy (G0) vertebrae can be turned into anatomically consistent fracture masks of a target grade.
"""
import numpy as np
from scipy import ndimage

GRADE_LOSS = {1: (0.21, 0.245), 2: (0.27, 0.38), 3: (0.42, 0.58)}   # inside Genant bands 20-25 / 25-40 / >40 %
SHAPES = ("wedge", "biconcave", "crush")


def _runs(b):
    """Contiguous True runs of a 1-D boolean array -> list of (start, stop_exclusive)."""
    d = np.diff(np.concatenate([[0], b.astype(int), [0]]))
    return list(zip(np.where(d == 1)[0], np.where(d == -1)[0]))


def body_geometry(m):
    """Locate the vertebral body in a target-vertebra mask m (H, W). Returns dict or None.
    Body = largest connected component; within it, the contiguous run of columns containing the tallest
    column whose vertical extent is >= 0.3 x that maximum (posterior elements are thinner and lie behind
    the spinal canal)."""
    m = m > 0.5
    if m.sum() < 20:
        return None
    lab, n = ndimage.label(m)
    if n == 0:
        return None
    comp = lab == (1 + int(np.argmax(ndimage.sum(m, lab, range(1, n + 1)))))
    ext = np.zeros(m.shape[1])
    top = np.zeros(m.shape[1], int)
    bot = np.zeros(m.shape[1], int)
    for c in np.where(comp.any(0))[0]:
        r = np.where(comp[:, c])[0]
        top[c], bot[c] = r.min(), r.max()
        ext[c] = r.max() - r.min() + 1
    cmax = int(np.argmax(ext))
    runs = [r for r in _runs(ext >= 0.3 * ext.max()) if r[0] <= cmax < r[1]]
    if not runs:
        return None
    c0, c1 = runs[0]
    if c1 - c0 < 4:
        return None
    cols = np.arange(m.shape[1])
    other = np.where(m.any(0) & ((cols < c0) | (cols >= c1)))[0]
    # anterior side = away from the posterior elements (arch / processes)
    anterior_right = True if len(other) == 0 else bool(other.mean() < (c0 + c1) / 2)
    return dict(c0=int(c0), c1=int(c1), ext=ext, top=top, bot=bot, anterior_right=anterior_right)


def heights(m, geo=None):
    """Anterior, middle and posterior body heights (pixels): medians over 20 % column bands."""
    geo = geo or body_geometry(m)
    if geo is None:
        return None
    cols = np.arange(geo["c0"], geo["c1"])
    if not geo["anterior_right"]:
        cols = cols[::-1]                         # order posterior -> anterior
    n = len(cols)
    k = max(1, int(round(0.2 * n)))
    e = geo["ext"][cols]
    hp, ha = np.median(e[:k]), np.median(e[-k:])
    mid = n // 2
    hm = np.median(e[max(0, mid - k // 2): mid + k // 2 + 1])
    return float(ha), float(hm), float(hp)


def height_loss(m):
    """Eq. (6): Genant semi-quantitative height-loss index lambda(M) in [0, 1)."""
    h = heights(m)
    if h is None:
        return float("nan")
    return float(1 - min(h) / max(max(h), 1e-6))


def grade_from_loss(lam):
    if not np.isfinite(lam):
        return -1
    return 0 if lam < 0.20 else 1 if lam < 0.25 else 2 if lam < 0.40 else 3


def shape_weight(u, shape):
    if shape == "wedge":
        return u
    if shape == "biconcave":
        return np.sin(np.pi * u)
    return np.maximum(u, np.sin(np.pi * u))     # crush: anterior + middle collapse


def deform(mask2, lam_target, shape="wedge"):
    """Eq. (7): apply the morphometric operator T to a 2-channel mask (target, neighbours).
    Only the vertebral-body columns of the target vertebra are compressed; posterior elements and the
    neighbouring vertebrae are left untouched (anatomy preservation)."""
    t = mask2[0] > 0.5
    geo = body_geometry(t)
    if geo is None:
        return None
    out = t.copy()
    n = geo["c1"] - geo["c0"]
    rows = np.arange(t.shape[0])
    for j, c in enumerate(range(geo["c0"], geo["c1"])):
        u = j / max(n - 1, 1)
        if not geo["anterior_right"]:
            u = 1 - u
        s = 1 - lam_target * shape_weight(u, shape)
        mid = 0.5 * (geo["top"][c] + geo["bot"][c])
        src = mid + (rows - mid) / max(s, 0.05)              # inverse map, nearest-neighbour sampling
        ok = (src >= 0) & (src <= t.shape[0] - 1)
        col = np.zeros(t.shape[0], bool)
        col[ok] = t[np.round(src[ok]).astype(int), c]
        out[:, c] = col
    out = ndimage.binary_closing(out, iterations=1) & ndimage.binary_dilation(t, iterations=1)
    return np.stack([out, mask2[1] > 0.5]).astype(np.float32)


def counterfactual_mask(mask2, grade, rng, tries=12):
    """Sample a fracture shape and a height loss in the grade's Genant band until the deformed mask's
    measured index (Eq. 6) falls in the same grade. Returns (mask, lambda_measured, shape) or None."""
    lo, hi = GRADE_LOSS[grade]
    corr = 0.0                                   # compensates the healthy vertebra's own height asymmetry
    for _ in range(tries):
        shape = SHAPES[rng.integers(len(SHAPES))]
        lam = float(np.clip(rng.uniform(lo, hi) + corr, 0.05, 0.7))
        m = deform(mask2, lam, shape)
        if m is None:
            return None
        lm = height_loss(m[0])
        if grade_from_loss(lm) == grade:
            return m, lm, shape
        corr += 0.5 * ((lo + hi) / 2 - lm)
    return None


def otsu(v):
    v = v[np.isfinite(v)]
    if v.size < 4:
        return 0.0
    hist, edges = np.histogram(v, bins=64)
    c = (edges[:-1] + edges[1:]) / 2
    w0 = np.cumsum(hist)
    w1 = w0[-1] - w0
    m0 = np.cumsum(hist * c) / np.maximum(w0, 1)
    m1 = (np.sum(hist * c) - np.cumsum(hist * c)) / np.maximum(w1, 1)
    return float(c[np.argmax(w0 * w1 * (m0 - m1) ** 2)])


def anatomy_dice(img_center, mask2):
    """Agreement between the bone actually rendered in a (synthetic) slice and its conditioning anatomy:
    Otsu bone map inside the dilated anatomy region vs. the union of the vertebra masks (Eq. 11)."""
    union = (mask2[0] > 0.5) | (mask2[1] > 0.5)
    roi = ndimage.binary_dilation(union, iterations=4)
    if roi.sum() < 10:
        return float("nan")
    th = otsu(img_center[roi])
    bone = (img_center > th) & roi
    inter = (bone & union).sum()
    return float(2 * inter / max(bone.sum() + union.sum(), 1))


def rendered_grade(img_center, mask2):
    """Morphometric grade of the vertebra actually rendered in a synthetic slice: Otsu bone inside the
    (3-px dilated) conditioning target region, neighbours removed, largest component -> Eq. (6) -> grade."""
    tgt = mask2[0] > 0.5
    union = tgt | (mask2[1] > 0.5)
    roi = ndimage.binary_dilation(union, iterations=4)
    if roi.sum() < 10:
        return -1, float("nan")
    bone = (img_center > otsu(img_center[roi])) & ndimage.binary_dilation(tgt, iterations=3) & ~(mask2[1] > 0.5)
    bone = ndimage.binary_opening(bone, iterations=1)
    lam = height_loss(bone)
    return grade_from_loss(lam), lam
