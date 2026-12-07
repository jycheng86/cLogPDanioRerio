# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "numpy",
#     "pandas",
#     "matplotlib",
#     "opencv-python-headless",
#     "roifile",
# ]
# ///
"""
Delta-pixel (dpix) movement analysis for zebrafish in multi-well plates.

dpix for an ROI at frame t = number of pixels inside the ROI whose grayscale
intensity changed by more than `--threshold` between frame t-1 and frame t.
This is the frame-to-frame delta-pixel measure used in Thyme-lab tracking
(Thyme et al. 2019 Cell; Cummings et al. 2026 Biol Open). With several fish
per well it is a well-level movement proxy, not a per-fish measure.

Inputs
------
video        one long IR video (.mp4/H.264, .avi, ... anything OpenCV decodes)
roi          FIJI ROI Manager export (RoiSet.zip, or a single .roi). Oval,
             ellipse, rectangle, polygon and freehand ROIs are supported.
             ROI names from the ROI Manager become well names. If the ROIs still have
             FIJI auto-names (e.g. 00001-00106-00142) and form a standard plate grid,
             wells are named by position instead: A1 = top-left as seen in the video.
--schedule   optional CSV with columns start_s,end_s,phase (e.g. light/dark),
             times in seconds from the start of the video.

Outputs (in --out)
------------------
roi_check.png              first frame with ROIs drawn and labelled  <- check this first
threshold_calibration.png  frame-difference intensity histogram + chosen threshold
dpix_per_frame.csv.gz      frame, time_s, phase, global flag, dpix for every well
dpix_per_second.csv        per-second sum / mean dpix and "active" flag per well
dpix_binned_<N>s.csv       long-format bins (default 60 s and 600 s):
                           sum_dpix (valid frames only), mean_dpix_per_frame (use this
                           when frames were masked), active_s (seconds with any
                           frame dpix > --active-threshold), frac_frames_valid
dpix_trace.png             per-well dpix per bin over time, dark phases shaded
dpix_heatmap.png           wells x time heatmap
run_info.json              all parameters + video metadata, for reproducibility

Usage
-----
uv run dpix_analysis.py movie.mp4 RoiSet.zip --out results/
uv run dpix_analysis.py movie.mp4 RoiSet.zip --schedule ld.csv --mask-transition-s 5
uv run dpix_analysis.py movie.mp4 RoiSet.zip --end-s 300          # quick test on 5 min
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import roifile

OKABE_ITO = ["#E69F00", "#56B4E9", "#009E73", "#F0E442",
             "#0072B2", "#D55E00", "#CC79A7", "#000000"]


# --------------------------------------------------------------------------- ROIs
def load_rois(path: Path) -> list[roifile.ImagejRoi]:
    rois = roifile.roiread(str(path))
    if isinstance(rois, roifile.ImagejRoi):
        rois = [rois]
    if not rois:
        sys.exit(f"No ROIs found in {path}")
    return rois


def roi_mask(roi: roifile.ImagejRoi, shape: tuple[int, int]) -> np.ndarray:
    """Rasterise one FIJI ROI to a boolean mask of the video frame size."""
    h, w = shape
    m = np.zeros((h, w), np.uint8)
    rt = roifile.ROI_TYPE
    if roi.roitype == rt.OVAL:
        cx, cy = (roi.left + roi.right) / 2, (roi.top + roi.bottom) / 2
        ax, ay = (roi.right - roi.left) / 2, (roi.bottom - roi.top) / 2
        cv2.ellipse(m, (round(cx), round(cy)), (round(ax), round(ay)), 0, 0, 360, 1, -1)
    elif roi.roitype == rt.RECT and roi.subtype == 0:
        cv2.rectangle(m, (roi.left, roi.top), (roi.right - 1, roi.bottom - 1), 1, -1)
    else:  # polygon, freehand, traced, ellipse subtype, etc.
        pts = roi.coordinates()
        if pts is None or len(pts) < 3:
            sys.exit(f"ROI '{roi.name}' has an unsupported type ({roi.roitype}); "
                     "redraw it as an oval or polygon.")
        cv2.fillPoly(m, [np.round(pts).astype(np.int32)], 1)
    return m.astype(bool)


PLATE_LAYOUTS = {6: (2, 3), 12: (3, 4), 24: (4, 6), 48: (6, 8), 96: (8, 12)}
FIJI_AUTONAME = re.compile(r"^\d{4,5}-\d{4,5}-\d{4,5}(-\d+)?$")


def grid_names(rois) -> list[str] | None:
    """
    Name ROIs by plate position (A1 = top-left as seen in the video, rows A, B, C...
    top to bottom, columns 1, 2, 3... left to right). Returns None if the ROI count
    is not a standard plate or the ROIs do not fall into clean rows.
    """
    n = len(rois)
    if n not in PLATE_LAYOUTS:
        return None
    nrow, ncol = PLATE_LAYOUTS[n]
    cx = np.array([(r.left + r.right) / 2 for r in rois])
    cy = np.array([(r.top + r.bottom) / 2 for r in rois])
    by_y = np.argsort(cy)
    rows = [by_y[i * ncol:(i + 1) * ncol] for i in range(nrow)]
    for a, b in zip(rows, rows[1:]):  # rows must not interleave
        if cy[a].max() >= cy[b].min():
            return None
    names = [""] * n
    for ri, idx in enumerate(rows):
        for ci, j in enumerate(idx[np.argsort(cx[idx])]):
            names[j] = f"{chr(65 + ri)}{ci + 1}"
    return names


def build_label_image(rois, shape) -> tuple[np.ndarray, list[str], np.ndarray]:
    """Label image: 0 = background, i = ROI i. Overlapping pixels are dropped."""
    labels = np.zeros(shape, np.int32)
    overlap = np.zeros(shape, bool)
    names = []
    for i, roi in enumerate(rois, start=1):
        m = roi_mask(roi, shape)
        overlap |= m & (labels > 0)
        labels[m] = i
        names.append(roi.name or f"ROI{i:02d}")
    if overlap.any():
        print(f"WARNING: {overlap.sum()} pixels belong to >1 ROI; excluded.")
        labels[overlap] = 0
    if all(FIJI_AUTONAME.match(n) for n in names):
        g = grid_names(rois)
        if g is not None:
            names = g
            print("ROIs have FIJI auto-names; named by plate position (A1 = top-left in the video).")
        else:
            print("WARNING: FIJI auto-named ROIs but not a clean plate grid; keeping FIJI names. "
                  "Rename them in the ROI Manager for readable well names.")
    if len(set(names)) != len(names):  # make names unique
        names = [f"{i:02d}_{n}" for i, n in enumerate(names, start=1)]
    areas = np.bincount(labels.ravel(), minlength=len(names) + 1)[1:]
    return labels, names, areas


# ----------------------------------------------------------------- video helpers
def to_gray(frame: np.ndarray) -> np.ndarray:
    return frame if frame.ndim == 2 else cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)


def open_video(path: Path) -> cv2.VideoCapture:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        sys.exit(f"Could not open video {path}")
    return cap


def calibrate_threshold(path, labels, n_pairs, blur, k, floor, bg_q, out_png):
    """
    Estimate the per-pixel intensity-change threshold from the data.

    Two noise estimates, the larger wins (never below `floor`):
      1. ROI pixels: median + k * robust sigma (MAD). Works for sensor noise
         in uncompressed/MJPG video.
      2. Background pixels (outside every ROI, so no fish): the `bg_q`
         percentile of |diff| + 1. Needed for H.264, where unchanged pixels
         are encoded as exactly identical (MAD = 0) and noise is sparse.
    Frame pairs with a global brightness change (light switch) are skipped.
    """
    cap = open_video(path)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 10_000
    starts = np.linspace(0, max(n - 2, 0), n_pairs).astype(int)
    inroi = labels > 0
    bg = ~inroi
    vals, bvals, skipped = [], [], 0
    for s in starts:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(s))
        ok1, f1 = cap.read()
        ok2, f2 = cap.read()
        if not (ok1 and ok2):
            continue
        d = cv2.absdiff(prep(f1, blur), prep(f2, blur))
        if np.median(d) >= 3:  # whole-frame brightness change
            skipped += 1
            continue
        vals.append(d[inroi])
        if bg.sum() > 1000:
            bvals.append(d[bg])
    cap.release()
    if not vals:
        sys.exit("Calibration failed: could not read frames.")
    v = np.concatenate(vals).astype(np.float32)
    med = float(np.median(v))
    mad = float(np.median(np.abs(v - med))) * 1.4826
    thr_roi = int(np.ceil(med + k * max(mad, 1.0)))
    if bvals:
        bv = np.concatenate(bvals)
        thr_bg = int(np.percentile(bv, bg_q)) + 1
    else:
        bv, thr_bg = None, 0
        print("WARNING: <1000 px outside ROIs; background noise estimate skipped.")
    thr = max(floor, thr_roi, thr_bg)

    fig, ax = plt.subplots(figsize=(5, 3.2))
    for arr, lab, col in [(v, "inside ROIs", "0.2"), (bv, "outside ROIs", OKABE_ITO[4])]:
        if arr is None:
            continue
        counts = np.bincount(arr.astype(np.int64), minlength=256)[:80]
        ax.semilogy(np.arange(len(counts)), np.maximum(counts / arr.size, 1e-9), color=col, lw=1.2, label=lab)
    ax.axvline(thr, color=OKABE_ITO[5], ls="--", label=f"threshold = {thr}")
    ax.set_xlabel("|intensity change| between consecutive frames")
    ax.set_ylabel("fraction of pixels (log)")
    ax.legend(frameon=False)
    style_axes(ax)
    fig.tight_layout()
    fig.savefig(out_png, dpi=200)
    plt.close(fig)
    return thr, {"roi_median": med, "roi_robust_sigma": mad, "thr_roi": thr_roi,
                 "thr_background": thr_bg, "background_quantile": bg_q,
                 "pairs_skipped_brightness_change": skipped, "n_pixels": int(v.size)}


def prep(frame, blur):
    g = to_gray(frame)
    if blur > 0:
        k = 2 * blur + 1
        g = cv2.GaussianBlur(g, (k, k), 0)
    return g


# ---------------------------------------------------------------- core dpix loop
def compute_dpix(path, labels, n_rois, threshold, blur, denoise, start_f, end_f, report_every=30_000):
    cap = open_video(path)
    if start_f > 0:
        cap.set(cv2.CAP_PROP_POS_FRAMES, start_f)
    ok, prev = cap.read()
    if not ok:
        sys.exit("Could not read first frame.")
    prev = prep(prev, blur)
    flat_labels = labels.ravel()
    kernel = np.ones((denoise, denoise), np.uint8) if denoise > 1 else None
    chunks, means, chunk = [], [], []
    means.append(float(prev.mean()))
    chunk.append(np.zeros(n_rois, np.int32))  # frame 0 has no predecessor -> 0, marked invalid later
    f = start_f + 1
    t0 = time.time()
    while end_f is None or f <= end_f:
        ok, cur = cap.read()
        if not ok:
            break
        cur = prep(cur, blur)
        changed = (cv2.absdiff(prev, cur) > threshold).astype(np.uint8)
        if kernel is not None:  # drop isolated noise pixels; keep fish-sized blobs
            changed = cv2.morphologyEx(changed, cv2.MORPH_OPEN, kernel)
        counts = np.bincount(flat_labels[changed.ravel().astype(bool)], minlength=n_rois + 1)[1:]
        chunk.append(counts.astype(np.int32))
        means.append(float(cur.mean()))
        prev = cur
        f += 1
        if len(chunk) >= 100_000:
            chunks.append(np.vstack(chunk))
            chunk = []
        if (f - start_f) % report_every == 0:
            rate = (f - start_f) / (time.time() - t0)
            print(f"  {f - start_f:,} frames  ({rate:,.0f} frames/s)", flush=True)
    cap.release()
    if chunk:
        chunks.append(np.vstack(chunk))
    return np.vstack(chunks), np.asarray(means)


# --------------------------------------------------------------------- schedule
def load_schedule(path: Path | None) -> pd.DataFrame | None:
    if path is None:
        return None
    s = pd.read_csv(path)
    need = {"start_s", "end_s", "phase"}
    if not need.issubset(s.columns):
        sys.exit(f"Schedule needs columns {need}; got {list(s.columns)}")
    s = s.sort_values("start_s").reset_index(drop=True)
    s["phase"] = s["phase"].astype(str).str.strip().str.lower()
    return s


def assign_phase(t: np.ndarray, sched: pd.DataFrame | None) -> np.ndarray:
    phase = np.full(t.shape, "none" if sched is None else "unscheduled", dtype=object)
    if sched is not None:
        for _, r in sched.iterrows():
            phase[(t >= r.start_s) & (t < r.end_s)] = r.phase
    return phase


def transition_times(sched):
    """Times where the phase changes (recording start/end are not transitions)."""
    if sched is None or len(sched) < 2:
        return np.array([])
    prev = sched.phase.shift()
    return sched.start_s[(sched.phase != prev) & prev.notna()].to_numpy()


# ---------------------------------------------------------------------- binning
def bin_dpix(df, wells, bin_s, active_thr, valid_col="valid"):
    d = df[["time_s", "phase", valid_col] + wells].copy()
    d["bin"] = (d.time_s // bin_s).astype(int)
    d["sec"] = d.time_s.astype(int)
    rows = []
    for b, g in d.groupby("bin", sort=True):
        gv = g[g[valid_col]]
        n_all, n_valid = len(g), len(gv)
        # dominant phase in the bin (bins that straddle a transition are flagged)
        phases = g.phase.value_counts()
        phase = phases.index[0]
        mixed = len(phases) > 1
        if n_valid:
            sec_max = gv.groupby("sec")[wells].max()
            active = (sec_max > active_thr).sum().values
            ssum = gv[wells].sum().values
            smean = gv[wells].mean().values
        else:
            active = ssum = smean = np.full(len(wells), np.nan)
        for i, w in enumerate(wells):
            rows.append({
                "bin_start_s": b * bin_s, "bin_start_min": b * bin_s / 60,
                "phase": phase, "mixed_phase_bin": mixed, "well": w,
                "sum_dpix": ssum[i], "mean_dpix_per_frame": smean[i],
                "active_s": active[i], "frac_frames_valid": n_valid / n_all,
            })
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------ plots
def style_axes(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(direction="out")


def shade_dark(ax, sched, x_scale):
    if sched is None:
        return
    for _, r in sched.iterrows():
        if r.phase.startswith("dark") or r.phase == "off":
            ax.axvspan(r.start_s / x_scale, r.end_s / x_scale, color="0.88", lw=0, zorder=0)


def plot_roi_check(frame, labels, names, out_png):
    g = to_gray(frame)
    rgb = cv2.cvtColor(g, cv2.COLOR_GRAY2RGB)
    fig, ax = plt.subplots(figsize=(8, 8 * g.shape[0] / g.shape[1]))
    ax.imshow(rgb)
    for i, n in enumerate(names, start=1):
        m = (labels == i).astype(np.uint8)
        cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        for c in cs:
            ax.plot(c[:, 0, 0], c[:, 0, 1], color=OKABE_ITO[1], lw=1.2)
        yx = np.argwhere(m)
        if len(yx):
            cy, cx = yx.mean(0)
            ax.text(cx, cy, f"{i}\n{n}", color=OKABE_ITO[0], ha="center", va="center",
                    fontsize=9, fontweight="bold")
    ax.set_axis_off()
    fig.tight_layout()
    fig.savefig(out_png, dpi=150)
    plt.close(fig)


def plot_trace(binned, wells, sched, bin_s, out_png):
    span_s = binned.bin_start_s.max() + bin_s
    x_scale, x_lab = (3600, "time (h)") if span_s > 3 * 3600 else (60, "time (min)")
    ncol = 4 if len(wells) > 4 else len(wells)
    nrow = int(np.ceil(len(wells) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(3.2 * ncol, 2.1 * nrow),
                             sharex=True, sharey=True, squeeze=False)
    for ax, w in zip(axes.ravel(), wells):
        b = binned[binned.well == w]
        shade_dark(ax, sched, x_scale)
        ax.plot((b.bin_start_s + bin_s / 2) / x_scale, b.mean_dpix_per_frame, color=OKABE_ITO[4], lw=1)
        ax.set_title(w, fontsize=9)
        style_axes(ax)
    for ax in axes.ravel()[len(wells):]:
        ax.set_visible(False)
    fig.supxlabel(x_lab)
    fig.supylabel(f"mean dpix / frame ({bin_s:g} s bins)")
    fig.tight_layout()
    fig.savefig(out_png, dpi=200)
    plt.close(fig)


def plot_heatmap(binned, wells, bin_s, out_png):
    piv = binned.pivot(index="well", columns="bin_start_s", values="mean_dpix_per_frame").loc[wells]
    span_s = binned.bin_start_s.max() + bin_s
    x_scale, x_lab = (3600, "time (h)") if span_s > 3 * 3600 else (60, "time (min)")
    fig, ax = plt.subplots(figsize=(9, 0.3 * len(wells) + 1.4))
    im = ax.imshow(piv.values, aspect="auto", cmap="viridis", interpolation="nearest",
                   extent=[0, span_s / x_scale, len(wells) - 0.5, -0.5])
    ax.set_yticks(range(len(wells)), wells)
    ax.set_xlabel(x_lab)
    fig.colorbar(im, ax=ax, label=f"mean dpix / frame ({bin_s:g} s bins)")
    fig.tight_layout()
    fig.savefig(out_png, dpi=200)
    plt.close(fig)


# ------------------------------------------------------------------------- main
def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("video", type=Path)
    p.add_argument("roi", type=Path, help="FIJI RoiSet.zip or .roi")
    p.add_argument("--out", type=Path, default=None, help="output folder (default: <video>_dpix)")
    p.add_argument("--schedule", type=Path, default=None, help="CSV: start_s,end_s,phase")
    p.add_argument("--fps", type=float, default=None,
                   help="override frame rate (container FPS is often wrong for long recordings)")
    p.add_argument("--threshold", default="auto",
                   help="per-pixel intensity change counted as 'changed' (int, or 'auto')")
    p.add_argument("--auto-k", type=float, default=6.0, help="auto threshold = median + k*robust_sigma")
    p.add_argument("--auto-floor", type=int, default=5, help="minimum auto threshold")
    p.add_argument("--bg-quantile", type=float, default=99.99,
                   help="percentile of |diff| outside ROIs used as the noise ceiling (auto threshold)")
    p.add_argument("--calib-pairs", type=int, default=300, help="frame pairs sampled for auto threshold")
    p.add_argument("--blur", type=int, default=0,
                   help="Gaussian blur radius (px) before differencing; try 1 if compression noise is high")
    p.add_argument("--denoise", type=int, default=2,
                   help="morphological opening kernel (px) on the changed-pixel mask; removes isolated "
                        "noise pixels. 0/1 = off (raw lab-style dpix). Keep below larval width in px")
    p.add_argument("--active-threshold", type=float, default=10.0,
                   help="a second is 'active' if any frame has dpix > this (lab default 10)")
    p.add_argument("--bins", type=float, nargs="+", default=[60, 600], help="bin widths in seconds")
    p.add_argument("--mask-transition-s", type=float, default=5.0,
                   help="seconds after each light/dark transition to exclude")
    p.add_argument("--global-frac", type=float, default=0.25,
                   help="flag frames where > this fraction of wells each change > --global-well-frac "
                        "of their area at once (vibration, lighting artefacts); flagged frames are excluded")
    p.add_argument("--global-well-frac", type=float, default=0.05)
    p.add_argument("--start-s", type=float, default=0.0)
    p.add_argument("--end-s", type=float, default=None)
    a = p.parse_args()

    out = a.out or a.video.with_name(a.video.stem + "_dpix")
    out.mkdir(parents=True, exist_ok=True)

    # --- video metadata + first frame
    cap = open_video(a.video)
    meta = {
        "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        "container_fps": cap.get(cv2.CAP_PROP_FPS),
        "container_frame_count": int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
        "fourcc": int(cap.get(cv2.CAP_PROP_FOURCC)).to_bytes(4, "little").decode(errors="replace"),
    }
    ok, first = cap.read()
    cap.release()
    if not ok:
        sys.exit("Could not read the video.")
    fps = a.fps or meta["container_fps"]
    if not fps or fps <= 0:
        sys.exit("Frame rate unknown; pass --fps.")
    print(f"Video: {meta['width']}x{meta['height']}, codec {meta['fourcc']}, "
          f"{meta['container_frame_count']:,} frames @ {fps:g} fps "
          f"(~{meta['container_frame_count'] / fps / 3600:.2f} h)")

    # --- ROIs
    rois = load_rois(a.roi)
    labels, wells, areas = build_label_image(rois, first.shape[:2])
    plot_roi_check(first, labels, wells, out / "roi_check.png")
    print(f"ROIs: {len(wells)} -> {', '.join(wells)}")
    print(f"ROI areas (px): min {areas.min():,}, max {areas.max():,}")
    if areas.min() < 0.8 * areas.max():
        print("WARNING: ROI areas differ by >20%; compare sum_dpix across wells with care.")

    # --- threshold
    if str(a.threshold).lower() == "auto":
        thr, calib = calibrate_threshold(a.video, labels, a.calib_pairs, a.blur, a.auto_k,
                                         a.auto_floor, a.bg_quantile, out / "threshold_calibration.png")
        print(f"Auto intensity threshold: {thr} (ROI noise estimate {calib['thr_roi']}, "
              f"background {calib['background_quantile']:g}th pct estimate {calib['thr_background']})")
    else:
        thr, calib = int(a.threshold), None
        print(f"Intensity threshold: {thr}")

    # --- dpix
    start_f = int(round(a.start_s * fps))
    end_f = None if a.end_s is None else int(round(a.end_s * fps))
    print("Computing dpix ...")
    t_run = time.time()
    dpix, gmean = compute_dpix(a.video, labels, len(wells), thr, a.blur, a.denoise, start_f, end_f)
    n = len(dpix)
    print(f"Done: {n:,} frames in {(time.time() - t_run) / 60:.1f} min")
    if a.end_s is None and meta["container_frame_count"] and abs(n + start_f - meta["container_frame_count"]) > fps:
        print(f"NOTE: decoded {n + start_f:,} frames vs {meta['container_frame_count']:,} in header.")

    frames = np.arange(start_f, start_f + n)
    t = frames / fps
    sched = load_schedule(a.schedule)
    phase = assign_phase(t, sched)

    # --- exclusion masks
    valid = np.ones(n, bool)
    valid[0] = False  # no previous frame
    trans_mask = np.zeros(n, bool)
    for tt in transition_times(sched):
        trans_mask |= (t >= tt) & (t < tt + a.mask_transition_s)
    frac_changed = dpix / areas[None, :]
    global_flag = (frac_changed > a.global_well_frac).mean(1) > a.global_frac
    valid &= ~trans_mask & ~global_flag
    print(f"Excluded frames: {trans_mask.sum():,} near transitions, "
          f"{global_flag.sum():,} global-artefact frames ({100 * (~valid).mean():.3f}% total)")

    df = pd.DataFrame(dpix, columns=wells)
    df.insert(0, "frame", frames)
    df.insert(1, "time_s", t)
    df.insert(2, "phase", phase)
    df.insert(3, "global_mean_intensity", gmean)
    df.insert(4, "transition_mask", trans_mask)
    df.insert(5, "global_artifact", global_flag)
    df.insert(6, "valid", valid)
    df.to_csv(out / "dpix_per_frame.csv.gz", index=False, float_format="%.4f")

    # --- per-second table
    dv = df[df.valid].copy()
    dv["second"] = dv.time_s.astype(int)
    per_s = dv.groupby("second").agg(phase=("phase", "first"), n_frames=("frame", "size"))
    per_s = per_s.join(dv.groupby("second")[wells].sum().add_prefix("sum_"))
    per_s = per_s.join((dv.groupby("second")[wells].max() > a.active_threshold).add_prefix("active_"))
    per_s.to_csv(out / "dpix_per_second.csv")

    # --- binned tables + figures
    for b in a.bins:
        binned = bin_dpix(df, wells, b, a.active_threshold)
        binned.to_csv(out / f"dpix_binned_{b:g}s.csv", index=False)
    plot_bin = a.bins[0]
    binned = bin_dpix(df, wells, plot_bin, a.active_threshold)
    plot_trace(binned, wells, sched, plot_bin, out / "dpix_trace.png")
    plot_heatmap(binned, wells, plot_bin, out / "dpix_heatmap.png")

    run = {
        "video": str(a.video), "roi": str(a.roi), "schedule": str(a.schedule) if a.schedule else None,
        "video_meta": meta, "fps_used": fps, "intensity_threshold": thr, "calibration": calib,
        "blur": a.blur, "denoise": a.denoise, "active_threshold": a.active_threshold, "bins_s": a.bins,
        "mask_transition_s": a.mask_transition_s, "global_frac": a.global_frac,
        "global_well_frac": a.global_well_frac, "start_s": a.start_s, "end_s": a.end_s,
        "wells": wells, "roi_area_px": dict(zip(wells, areas.tolist())),
        "n_frames": int(n), "n_valid_frames": int(valid.sum()),
    }
    (out / "run_info.json").write_text(json.dumps(run, indent=2))
    print(f"Outputs written to {out}")


if __name__ == "__main__":
    main()
