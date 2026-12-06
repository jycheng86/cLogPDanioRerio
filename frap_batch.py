# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "czifile>=2026.10",
#     "numpy",
#     "pandas",
#     "scipy",
#     "matplotlib",
#     "scikit-image",
# ]
# ///
"""Batch FRAP analysis of Zeiss CZI files.

ROI order in each file: 1 = bleach, 2 = reference (unbleached), 3 = background.
Usage: uv run frap_batch.py /path/to/frap_czis
"""
import glob, os, sys, xml.etree.ElementTree as ET
import numpy as np, pandas as pd, matplotlib.pyplot as plt
import czifile
from scipy.optimize import curve_fit
from skimage.draw import polygon as poly_fill

FOLDER  = sys.argv[1] if len(sys.argv) > 1 else "/path/to/frap_czis"
CHANNEL = 0          # channel index to analyse
FRAME_INTERVAL = None  # seconds per frame; set a number to override the file's timestamps
FALLBACK_DT = 1.0      # seconds per frame if no usable timestamps are found

def roi_masks(meta_xml, shape):
    """Return masks for the ROIs in the order they're stored (1=bleach, 2=ref, 3=bg)."""
    root, (h, w) = ET.fromstring(meta_xml), shape
    yy, xx = np.mgrid[0:h, 0:w]
    masks = []
    for el in root.iter():
        tag, g = el.tag, el.find("Geometry")
        if g is None: continue
        f = lambda k: float(g.findtext(k))
        if tag == "Rectangle":
            m = (xx >= f("Left")) & (xx < f("Left")+f("Width")) & \
                (yy >= f("Top"))  & (yy < f("Top")+f("Height"))
        elif tag == "Circle":
            m = (xx-f("CenterX"))**2 + (yy-f("CenterY"))**2 <= f("Radius")**2
        elif tag == "Ellipse":
            m = ((xx-f("CenterX"))/f("RadiusX"))**2 + ((yy-f("CenterY"))/f("RadiusY"))**2 <= 1
        elif tag in ("Polygon", "ClosedPolyline", "ClosedBezier"):
            pts = np.array([p.split(",") for p in g.findtext("Points").split()], float)
            m = np.zeros(shape, bool)
            rr, cc = poly_fill(pts[:, 1], pts[:, 0], shape); m[rr, cc] = True
        else:
            continue
        masks.append(m)
    return masks

def _valid(t):
    return t is not None and len(t) > 1 and np.all(np.isfinite(t)) and np.all(np.diff(t) > 0)

def timestamps(czi, image, n, t_start=0):
    """Elapsed seconds per frame and where they came from.

    Order: FRAME_INTERVAL override > TimeStamps attachment (real per-frame
    acquisition times) > interval metadata > FALLBACK_DT.
    """
    if FRAME_INTERVAL is not None:
        return np.arange(n) * FRAME_INTERVAL, "FRAME_INTERVAL override"
    ts = czi.timestamps
    if ts is not None and len(ts) >= t_start + n:
        t = np.asarray(ts[t_start:t_start + n], float)
        t = t - t[0]
        if ts[0] > 1e4:          # OLE Automation Date (days since 1899) -> seconds
            t = t * 86400.0
        if _valid(t):
            return t, "TimeStamps attachment"
    t = image.coords.get("T")
    if t is not None and len(t) >= n:
        t = np.asarray(t[:n], float); t = t - t[0]
        if _valid(t):
            return t, "interval metadata"
    return np.arange(n) * FALLBACK_DT, "FALLBACK_DT (no usable timestamps)"

def recovery(t, A, tau):
    return A * (1 - np.exp(-t / tau))

summary = []
for path in sorted(glob.glob(os.path.join(FOLDER, "*.czi"))):
    name = os.path.splitext(os.path.basename(path))[0]
    with czifile.CziFile(path) as czi:
        image = next(iter(czi.scenes.values()))   # first (only) scene
        dims = list(image.dims)
        data = image.asarray()
        meta = czi.metadata()
        if "T" not in dims:
            print(f"{name}: no time axis (dims {dims}), skipping"); continue
        # reduce to T, Y, X for the chosen channel (2D time series; Z/S etc. -> index 0)
        idx = [slice(None) if d in ("T", "Y", "X") else (CHANNEL if d == "C" else 0) for d in dims]
        stack = data[tuple(idx)]
        kept = [d for d in dims if d in ("T", "Y", "X")]
        stack = np.moveaxis(stack, [kept.index(d) for d in "TYX"], [0, 1, 2]).astype(float)
        t_start = int(image.start[dims.index("T")])
        t, t_src = timestamps(czi, image, stack.shape[0], t_start)
    dt = np.diff(t)
    print(f"{name}: {len(t)} frames, median frame interval {np.median(dt):.3f} s "
          f"(min {dt.min():.3f}, max {dt.max():.3f}), total {t[-1]:.1f} s  [{t_src}]")

    masks = roi_masks(meta, stack.shape[1:])
    if len(masks) < 3:
        print(f"{name}: found {len(masks)} ROIs, skipping"); continue
    bl, ref, bg = [np.array([fr[m].mean() for fr in stack]) for m in masks[:3]]

    blc, refc = bl - bg, ref - bg
    k = int(np.argmin(np.diff(blc))) + 1          # first post-bleach frame
    pre_bl, pre_ref = blc[:k].mean(), refc[:k].mean()
    dn = (blc / refc) * (pre_ref / pre_bl)        # double normalisation
    I0 = dn[k]
    fs = (dn - I0) / (1 - I0)                     # full-scale: 0 after bleach, 1 = pre-bleach

    tp, yp = t[k:] - t[k], fs[k:]
    try:
        (A, tau), _ = curve_fit(recovery, tp, yp, p0=[0.8, max(tp[-1]/5, 1e-3)], maxfev=10000)
    except RuntimeError:
        A = tau = np.nan

    summary.append(dict(file=name, mobile_fraction=A, tau_s=tau,
                        t_half_s=np.log(2)*tau, bleach_depth=1-I0, prebleach_frames=k,
                        frame_interval_s=float(np.median(dt)), time_source=t_src))
    pd.DataFrame(dict(time_s=t, bleach=bl, ref=ref, bg=bg,
                      double_norm=dn, full_scale=fs)).to_csv(os.path.join(FOLDER, f"{name}_curve.csv"), index=False)

    plt.figure(figsize=(5, 3.5))
    plt.plot(t - t[k], fs, "o", ms=3, label="data")
    if np.isfinite(A):
        plt.plot(tp, recovery(tp, A, tau), "-", label=f"fit: Mf={A:.2f}, t½={np.log(2)*tau:.1f}s")
    plt.xlabel("time after bleach (s)"); plt.ylabel("normalised intensity")
    plt.legend(); plt.tight_layout()
    plt.savefig(os.path.join(FOLDER, f"{name}_frap.png"), dpi=150); plt.close()

pd.DataFrame(summary).to_csv(os.path.join(FOLDER, "frap_summary.csv"), index=False)
print(pd.DataFrame(summary))
