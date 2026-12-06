# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "czifile>=2026.10",
#     "numpy",
#     "pandas",
#     "matplotlib",
#     "scikit-image",
#     "tifffile",
# ]
# ///
"""Representative FRAP montages, one image per group.

For each group in frap_summary_qc.csv, picks the image whose PICK_BY value (t½ by
default) is closest to the group median (skipping QC-flagged images), crops the bleach ROI
(ROI 1) and the control ROI (ROI 2), and tiles every frame of each crop one after
the other, wrapped into three rows. All tiles from all groups share one display
range (same min/max, linear LUT, no gamma), so brightness is directly comparable.

Usage: uv run frap_representative.py /path/to/frap_czis
Outputs (in <folder>/representative/):
  rep_<group>.png              bleach montage above control montage, per group
  rep_all_groups.png           all groups stacked in one figure
  rep_<group>_<roi>_raw.tif    unscaled montages for Fiji (original intensities)
  representative_images.csv    which file was chosen per group and the display range
"""
import os, sys, xml.etree.ElementTree as ET
import numpy as np, pandas as pd, matplotlib.pyplot as plt
import matplotlib.patheffects as pe
import textwrap
import czifile, tifffile
from skimage.draw import polygon as poly_fill
from skimage.measure import find_contours

FOLDER = sys.argv[1] if len(sys.argv) > 1 else "/path/to/frap_czis"
CHANNEL = 0
GROUP_PATTERN = r"_([^-]+)-"   # Lyn_DMSO-01 -> DMSO (same rule as frap_plots.py)
GROUP_ORDER = None             # e.g. ["DMSO", "Fas", "SB", "SE"]; None = order in the CSV
EXCLUDE_GROUPS = ['Fas']            # groups to leave out entirely, e.g. ["Fas", "SE"]
N_ROWS = 3                     # frames wrap into this many rows
FRAME_STEP = 1                 # 1 = every frame; 2 = every other frame, etc.
PAD = 4                        # pixels of context around each ROI
SKIP_FLAGGED = True            # don't pick images with a QC flag
PICK_BY = "t_half_s"           # pick the image closest to the group median of this column
                               # ("t_half_s" or "mobile_fraction")

# Shared display range, applied identically to every tile of every group.
#   DISPLAY_RANGE = (lo, hi)   -> fixed numbers, overrides everything below
#   DISPLAY_MODE = "recovery"  -> lo = low percentile of bleach-ROI pixels in the first
#                                 post-bleach frame, hi = high percentile of bleach-ROI
#                                 pixels before the bleach (pooled over the picked images),
#                                 so the colour scale spans exactly the recovery
#   DISPLAY_MODE = "percentile"-> DISPLAY_PCT percentiles of every pixel shown (old behaviour)
DISPLAY_RANGE = None
DISPLAY_MODE = "recovery"
RECOVERY_PCT = (1, 99)
DISPLAY_PCT = (0.5, 99.5)

SHOW_ROI_OUTLINE = True
SCALEBAR_UM = 2.0              # scale bar on the first tile; None to omit

IMAGE_LUT = "gray"             # colour map for the microscope images (tiles, montages, key frames)
LUT = "inferno"                # colour map for the heatmap strips; perceptually uniform. Avoid jet/rainbow.
ROI_COLOR = "#00E5FF"          # cyan: stands out on grayscale and on inferno/magma
# Key-frame figure: times (s after bleach) shown for every group, the SAME times for all groups.
# None = automatic: last pre-bleach frame, first post-bleach frame, the pooled median t½
# of the picked images, and the last frame.
KEY_TIMES = None
FILM_FRAMES = 12

FONT = 20                      # all titles, labels, tick labels, colour bars
TILE_FONT = 6                  # time stamps inside the small tiles of the full-frame montages
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial"],
                     "font.size": FONT})               # frames shown along the time axis in rep_film_strip.png

ROI_NAMES = {0: "bleach", 1: "control"}
OKABE_ITO = ["#E69F00", "#56B4E9", "#009E73", "#F0E442",
             "#0072B2", "#D55E00", "#CC79A7", "#000000"]


# ---------- loading (same ROI and axis handling as frap_batch.py) ----------
def roi_masks(meta_xml, shape):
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

def load(path):
    """Return (T,Y,X) stack, ROI masks, pixel size in µm (or None)."""
    with czifile.CziFile(path) as czi:
        image = next(iter(czi.scenes.values()))
        dims = list(image.dims)
        data = image.asarray()
        meta = czi.metadata()
        idx = [slice(None) if d in ("T", "Y", "X") else (CHANNEL if d == "C" else 0) for d in dims]
        stack = data[tuple(idx)]
        kept = [d for d in dims if d in ("T", "Y", "X")]
        stack = np.moveaxis(stack, [kept.index(d) for d in "TYX"], [0, 1, 2])
        px = None
        try:
            px = float(image.coord_scales["X"]) * 1e6   # metres -> µm
        except Exception:
            x = image.coords.get("X")
            if x is not None and len(x) > 1:
                px = float(x[1] - x[0]) * 1e6
    return stack, roi_masks(meta, stack.shape[1:]), px


# ---------- cropping and tiling ----------
def suptitle(fig, text, fontsize=None, **kw):
    """Figure title at FONT size, wrapped to the figure width."""
    chars = max(20, int(fig.get_figwidth() * 72 / (FONT * 0.55)))
    fig.suptitle(textwrap.fill(text, chars), fontsize=FONT, **kw)


def bbox(mask):
    ys, xs = np.nonzero(mask)
    return ys.min(), ys.max() + 1, xs.min(), xs.max() + 1

def crop_box(mask, size, shape):
    """Fixed-size (h, w) box centred on the ROI, clipped to the image."""
    y0, y1, x0, x1 = bbox(mask)
    cy, cx = (y0 + y1) // 2, (x0 + x1) // 2
    h, w = size
    top = int(np.clip(cy - h // 2, 0, max(shape[0] - h, 0)))
    left = int(np.clip(cx - w // 2, 0, max(shape[1] - w, 0)))
    return top, top + h, left, left + w

def montage(tiles, n_rows, gap_value):
    """Tile (N,h,w) frames left-to-right, wrapping into n_rows rows, 1-px gaps."""
    n, h, w = tiles.shape
    per_row = int(np.ceil(n / n_rows))
    out = np.full((n_rows * (h + 1) - 1, per_row * (w + 1) - 1), gap_value, tiles.dtype)
    pos = []
    for i, t in enumerate(tiles):
        r, c = divmod(i, per_row)
        y, x = r * (h + 1), c * (w + 1)
        out[y:y + h, x:x + w] = t
        pos.append((y, x))
    return out, pos, per_row


def film_figure(picks, tiles_by_file, crops, vmin, vmax, colors, outdir, fname,
                img_label, title, strip=None, cmap=None, strip_cmap=None,
                strip_label="normalised recovery"):
    """Per group: bleach-ROI frames placed along the time axis (top) above a heatmap
    strip (bottom), sharing one x axis. The frame nearest t½ is boxed and linked to a
    dashed t½ line on the strip. Images use cmap (IMAGE_LUT), strips use strip_cmap (LUT).
      strip=None    -> strip = analysed full-scale curve, 0-1 scale
      strip="same"  -> strip = ROI mean of the displayed tiles, same range as the tiles"""
    import matplotlib.patches as mpatches
    cmap = cmap or IMAGE_LUT
    strip_cmap = strip_cmap or LUT
    curves = {}
    for p in picks:
        f = p["file"]
        tiles, mcrop, tframes = tiles_by_file[f], crops[(f, 0)][1], crops[(f, 0)][2]
        if strip == "same":
            curves[f] = (tframes, np.array([np.nanmean(fr[mcrop]) for fr in tiles]))
        else:
            d = pd.read_csv(os.path.join(FOLDER, f"{f}_curve.csv"))
            curves[f] = (d.time_s.to_numpy() - d.time_s.iloc[p["prebleach_frames"]],
                         d.full_scale.to_numpy())
    tmin = max(c[0][0] for c in curves.values())
    tmax = min(c[0][-1] for c in curves.values())
    w = (tmax - tmin) / FILM_FRAMES                             # slot width in seconds
    slots = tmin + w / 2 + w * np.arange(FILM_FRAMES)           # slot centres fill [tmin, tmax]
    xlim = (tmin, tmax)
    s_lo, s_hi = (vmin, vmax) if strip == "same" else (0, 1)

    # manual layout (inches) so each tile is square: tile height = slot width on paper
    W, left, right = 17.0, 1.9, 2.9
    ax_w = W - left - right
    tile_h = ax_w / FILM_FRAMES
    strip_h, gap_in, gap_grp, top, bottom = 0.55, 0.45, 1.25, 1.6, 1.1
    H = top + bottom + len(picks) * (tile_h + gap_in + strip_h) + (len(picks) - 1) * gap_grp
    fig = plt.figure(figsize=(W, H))
    y = H - top
    for p in picks:
        f, g = p["file"], p["group"]
        tiles, mcrop, tframes = tiles_by_file[f], crops[(f, 0)][1], crops[(f, 0)][2]
        th = p["t_half_s"]
        y -= tile_h
        ax_f = fig.add_axes([left / W, y / H, ax_w / W, tile_h / H])
        y -= gap_in + strip_h
        ax_s = fig.add_axes([left / W, y / H, ax_w / W, strip_h / H], sharex=ax_f)
        y -= gap_grp

        k_half = int(np.argmin(np.abs(slots - th))) if np.isfinite(th) else None
        for s, c in enumerate(slots):
            # nearest acquired frame; in the highlighted slot, the frame nearest t½ itself
            k = int(np.argmin(np.abs(tframes - (th if s == k_half else c))))
            im = ax_f.imshow(tiles[k], cmap=cmap, vmin=vmin, vmax=vmax, interpolation="nearest",
                             extent=[c - 0.47 * w, c + 0.47 * w, 0, 1], aspect="auto")
            if SHOW_ROI_OUTLINE:
                hh, ww = mcrop.shape
                for cc in find_contours(mcrop.astype(float), 0.5):
                    ax_f.plot(c - 0.47 * w + (cc[:, 1] + 0.5) / ww * 0.94 * w,
                              1 - (cc[:, 0] + 0.5) / hh, color=ROI_COLOR, lw=0.4)
            if s == k_half:
                ax_f.add_patch(mpatches.Rectangle((c - 0.47 * w, 0), 0.94 * w, 1, fill=False,
                                                  ec="white", lw=2.0, zorder=5, clip_on=False,
                                                  path_effects=[pe.withStroke(linewidth=4,
                                                                              foreground="black")]))
                ax_f.text(c, 1.03, f"{tframes[k]:.1f} s", ha="center", va="bottom", fontsize=FONT,
                          clip_on=False)
                ax_f.plot([c, th], [0, -gap_in / tile_h], color="black", lw=0.8,
                          clip_on=False, zorder=6)
        ax_f.set_ylim(0, 1); ax_f.set_yticks([])
        ax_f.tick_params(axis="x", labelbottom=False, length=0)
        for sp in ax_f.spines.values(): sp.set_visible(False)
        ax_f.set_ylabel(g, rotation=0, ha="right", va="center", fontsize=FONT, color=colors[g])

        t, yv = curves[f]
        edges = np.r_[t[0] - (t[1] - t[0]) / 2, (t[1:] + t[:-1]) / 2, t[-1] + (t[-1] - t[-2]) / 2]
        mesh = ax_s.pcolormesh(edges, [0, 1], yv[None, :], cmap=strip_cmap, vmin=s_lo, vmax=s_hi,
                               shading="flat")
        ax_s.set_yticks([]); ax_s.tick_params(labelsize=FONT)
        ax_s.set_xlim(*xlim)
        if np.isfinite(th):                                      # t½ marked on the strip only
            ax_s.axvline(th, color="white", lw=1.4, ls="--", zorder=6,
                         path_effects=[pe.withStroke(linewidth=2.6, foreground="black")])
            ax_s.text(th + 0.01 * (xlim[1] - xlim[0]), 0.5, f"t½ = {th:.1f} s", transform=ax_s.get_xaxis_transform(),
                      ha="left", va="center", fontsize=FONT, color="white",
                      path_effects=[pe.withStroke(linewidth=2, foreground="black")])
    ax_s.set_xlabel("time after bleach (s)", fontsize=FONT)

    # two colour bars: grayscale for the images, LUT for the strips
    cb_x = (W - right + 0.25) / W
    cax1 = fig.add_axes([cb_x, 0.55, 0.14 / W, 0.35])
    cax2 = fig.add_axes([cb_x, 0.10, 0.14 / W, 0.35])
    c1 = fig.colorbar(im, cax=cax1); c1.set_label(img_label, fontsize=FONT)
    c2 = fig.colorbar(mesh, cax=cax2); c2.set_label(strip_label, fontsize=FONT)
    for c in (c1, c2): c.ax.tick_params(labelsize=FONT)
    suptitle(fig, title, fontsize=FONT)
    fig.savefig(os.path.join(outdir, fname), dpi=300); plt.close(fig)


def main():
    summ = pd.read_csv(os.path.join(FOLDER, "frap_summary_qc.csv"))
    summ["group"] = summ["file"].str.extract(GROUP_PATTERN, expand=False).fillna("other")
    if SKIP_FLAGGED and "flag" in summ:
        summ = summ[summ["flag"].astype("string").fillna("").str.strip() == ""]
    unknown = set(EXCLUDE_GROUPS) - set(summ["group"])
    if unknown:
        print(f"note: EXCLUDE_GROUPS names not found in the data: {sorted(unknown)}")
    summ = summ[~summ["group"].isin(EXCLUDE_GROUPS)]   # dropped before picking and display range
    groups = [g for g in (GROUP_ORDER or dict.fromkeys(summ["group"])) if g not in EXCLUDE_GROUPS]
    colors = {g: OKABE_ITO[i % len(OKABE_ITO)] for i, g in enumerate(groups)}
    outdir = os.path.join(FOLDER, "representative"); os.makedirs(outdir, exist_ok=True)

    # 1) choose the image closest to each group's median of PICK_BY
    picks = []
    for g in groups:
        sub = summ[summ.group == g].dropna(subset=[PICK_BY])
        if sub.empty:
            print(f"{g}: no usable images, skipping"); continue
        med = sub[PICK_BY].median()
        r = sub.loc[(sub[PICK_BY] - med).abs().idxmin()]
        picks.append(dict(group=g, file=r.file, picked_by=PICK_BY, group_median=med,
                          t_half_s=r.t_half_s, mobile_fraction=r.mobile_fraction,
                          bleach_depth=r.bleach_depth,
                          prebleach_frames=int(r.prebleach_frames)))
        print(f"{g}: median {PICK_BY} {med:.3f} -> {r.file} ({PICK_BY} {r[PICK_BY]:.3f})")

    # 2) load stacks
    loaded = {}
    for p in picks:
        stack, masks, px = load(os.path.join(FOLDER, p["file"] + ".czi"))
        if len(masks) < 2:
            raise SystemExit(f"{p['file']}: found {len(masks)} ROIs, need bleach + control")
        curve = os.path.join(FOLDER, f"{p['file']}_curve.csv")
        t = pd.read_csv(curve).time_s.to_numpy() if os.path.exists(curve) else np.arange(len(stack), dtype=float)
        loaded[p["file"]] = (stack, masks, px, t - t[p["prebleach_frames"]])

    # 3) one crop size per ROI type, shared across groups, so tiles line up
    sizes = {}
    for ri in ROI_NAMES:
        hs, ws = [], []
        for stack, masks, _, _ in loaded.values():
            y0, y1, x0, x1 = bbox(masks[ri]); hs.append(y1 - y0); ws.append(x1 - x0)
        sizes[ri] = (max(hs) + 2 * PAD, max(ws) + 2 * PAD)

    crops = {}   # (file, roi) -> (tiles, outline mask crop, frame times)
    for f, (stack, masks, px, trel) in loaded.items():
        frames = np.arange(0, len(stack), FRAME_STEP)
        for ri in ROI_NAMES:
            y0, y1, x0, x1 = crop_box(masks[ri], sizes[ri], stack.shape[1:])
            crops[(f, ri)] = (stack[frames, y0:y1, x0:x1], masks[ri][y0:y1, x0:x1], trel[frames])

    # 4) one display range for everything
    mode = "fixed" if DISPLAY_RANGE is not None else DISPLAY_MODE
    if mode == "fixed":
        lo, hi = DISPLAY_RANGE
    elif mode == "recovery":
        post, pre = [], []
        for p in picks:
            tiles, mcrop, tframes = crops[(p["file"], 0)]          # bleach ROI
            k0 = int(np.argmin(np.abs(tframes)))                   # first post-bleach frame
            post.append(tiles[k0][mcrop].astype(float))
            if (tframes < 0).any():
                pre.append(tiles[tframes < 0][:, mcrop].astype(float).ravel())
        if pre:
            lo = np.percentile(np.concatenate(post), RECOVERY_PCT[0])
            hi = np.percentile(np.concatenate(pre), RECOVERY_PCT[1])
        else:
            print("no pre-bleach frames; falling back to DISPLAY_MODE = 'percentile'")
            mode = "percentile"
    if mode == "percentile":
        pooled = np.concatenate([c[0].ravel() for c in crops.values()]).astype(float)
        lo, hi = np.percentile(pooled, DISPLAY_PCT)
    print(f"display range ({mode}, applied to every tile): {lo:.1f} - {hi:.1f}")

    def draw(ax, f, ri, label):
        tiles, mcrop, tframes = crops[(f, ri)]
        mont, pos, per_row = montage(tiles, N_ROWS, gap_value=hi)
        im = ax.imshow(mont, cmap=IMAGE_LUT, vmin=lo, vmax=hi, interpolation="nearest")
        h, w = tiles.shape[1:]
        for (y, x), tt in zip(pos, tframes):
            if SHOW_ROI_OUTLINE:
                for c in find_contours(mcrop.astype(float), 0.5):
                    ax.plot(c[:, 1] + x, c[:, 0] + y, color=ROI_COLOR, lw=0.4)
            ax.text(x + 0.5, y + 0.5, f"{tt:.0f}", color="white", fontsize=TILE_FONT, va="top", ha="left",
                    path_effects=[pe.withStroke(linewidth=0.8, foreground="black")])
        px = loaded[f][2]
        if SCALEBAR_UM and px:            # scale bar on the last frame of the montage
            L = SCALEBAR_UM / px
            ly, lx = pos[-1]
            ax.plot([lx + w - 1.5 - L, lx + w - 1.5], [ly + h - 1.5, ly + h - 1.5],
                    color="white", lw=1.5, solid_capstyle="butt",
                    path_effects=[pe.withStroke(linewidth=2.5, foreground="black")])
        ax.set_title(label, fontsize=FONT, loc="left")
        ax.axis("off")
        return mont, im

    def panel_height(ri):
        h, w = sizes[ri]
        n = len(next(c for (ff, r), c in crops.items() if r == ri)[0])
        per_row = int(np.ceil(n / N_ROWS))
        return N_ROWS * (h + 1), per_row * (w + 1)

    # per-group figures + raw TIFFs
    for p in picks:
        f, g = p["file"], p["group"]
        hb, wb = panel_height(0); hc, wc = panel_height(1)
        width_in = 18
        fig, axs = plt.subplots(2, 1, figsize=(width_in, width_in * (hb / wb + hc / wc) + 2.4),
                                gridspec_kw=dict(height_ratios=[hb / wb, hc / wc]),
                                layout="constrained")
        for ax, ri in zip(axs, ROI_NAMES):
            mont, im = draw(ax, f, ri, f"{g}  ({f}, t½={p['t_half_s']:.1f} s, "
                                       f"Mf={p['mobile_fraction']:.2f})  {ROI_NAMES[ri]} ROI")
            tifffile.imwrite(os.path.join(outdir, f"rep_{g}_{ROI_NAMES[ri]}_raw.tif"), mont)
        cb = fig.colorbar(im, ax=list(axs), fraction=0.025, pad=0.01)
        cb.set_label("intensity (a.u.)", fontsize=FONT); cb.ax.tick_params(labelsize=FONT)
        suptitle(fig, f"{g}: frames left to right; numbers = s after bleach; "
                     f"display {lo:.0f}-{hi:.0f}" + (f"; bar {SCALEBAR_UM} µm" if SCALEBAR_UM else ""),
                     fontsize=FONT, color=colors[g])
        fig.savefig(os.path.join(outdir, f"rep_{g}.png"), dpi=300); plt.close(fig)

    # all groups in one figure
    hb, wb = panel_height(0); hc, wc = panel_height(1)
    ratios = [hb / wb, hc / wc] * len(picks)
    fig, axs = plt.subplots(len(ratios), 1, figsize=(18, 18 * sum(ratios) + 1.4 * len(picks)),
                            gridspec_kw=dict(height_ratios=ratios), squeeze=False,
                            layout="constrained")
    for i, p in enumerate(picks):
        for j, ri in enumerate(ROI_NAMES):
            ax = axs[2 * i + j, 0]
            _, im = draw(ax, p["file"], ri, f"{p['group']} - {ROI_NAMES[ri]}  ({p['file']})")
            ax.title.set_color(colors[p["group"]])
    cb = fig.colorbar(im, ax=list(axs[:, 0]), fraction=0.025, pad=0.01)
    cb.set_label("intensity (a.u.)", fontsize=FONT); cb.ax.tick_params(labelsize=FONT)
    fig.savefig(os.path.join(outdir, "rep_all_groups.png"), dpi=300); plt.close(fig)

    # key frames: the same time points for every group, bleach ROI only
    if KEY_TIMES is None:
        trels = [loaded[p["file"]][3] for p in picks]
        pre = max(t[t < 0].max() for t in trels if (t < 0).any()) if any((t < 0).any() for t in trels) else None
        t_mid = float(np.median([p["t_half_s"] for p in picks]))
        t_end = min(t.max() for t in trels)
        key_times = ([pre] if pre is not None else []) + [0.0, t_mid, t_end]
    else:
        key_times = list(KEY_TIMES)
    key_labels = []
    for kt in key_times:
        lab = f"{kt:.1f} s"
        if kt < 0: lab += " (pre)"
        elif KEY_TIMES is None and kt == key_times[-2]: lab += "\n(median t½)"
        elif kt == key_times[-1]: lab += " (end)"
        key_labels.append(lab)

    fig, axs = plt.subplots(len(picks), len(key_times),
                            figsize=(3.2 * len(key_times) + 3.0, 3.2 * len(picks) + 2.6),
                            squeeze=False, layout="constrained")
    for i, p in enumerate(picks):
        tiles, mcrop, tframes = crops[(p["file"], 0)]
        for j, kt in enumerate(key_times):
            k = int(np.argmin(np.abs(tframes - kt)))      # nearest acquired frame
            ax = axs[i, j]
            im = ax.imshow(tiles[k], cmap=IMAGE_LUT, vmin=lo, vmax=hi, interpolation="nearest")
            if SHOW_ROI_OUTLINE:
                for c in find_contours(mcrop.astype(float), 0.5):
                    ax.plot(c[:, 1], c[:, 0], color=ROI_COLOR, lw=0.6)
            ax.set_xticks([]); ax.set_yticks([])
            if i == 0: ax.set_title(key_labels[j], fontsize=FONT)
            if j == 0: ax.set_ylabel(p["group"], fontsize=FONT, color=colors[p["group"]])
            ax.text(0.03, 0.03, f"{tframes[k]:.1f} s", transform=ax.transAxes, color="white",
                    fontsize=FONT, va="bottom", path_effects=[pe.withStroke(linewidth=2.5, foreground="black")])
    cb = fig.colorbar(im, ax=list(axs.ravel()), fraction=0.03, pad=0.02)
    cb.set_label("intensity (a.u.)", fontsize=FONT); cb.ax.tick_params(labelsize=FONT)
    suptitle(fig, "bleach ROI at matched times after bleach (corner = actual frame time)", fontsize=FONT)
    fig.savefig(os.path.join(outdir, "rep_keyframes.png"), dpi=300); plt.close(fig)

    # intensity-over-time strip: normalised bleach-ROI recovery of each picked image
    fig, axs = plt.subplots(len(picks), 1, figsize=(15, 1.0 * len(picks) + 3.0),
                            sharex=True, squeeze=False, layout="constrained")
    for i, p in enumerate(picks):
        ax = axs[i, 0]
        curve = os.path.join(FOLDER, f"{p['file']}_curve.csv")
        d = pd.read_csv(curve)
        t = d.time_s.to_numpy() - d.time_s.iloc[p["prebleach_frames"]]
        y = d.full_scale.to_numpy()
        edges = np.r_[t[0] - (t[1] - t[0]) / 2, (t[1:] + t[:-1]) / 2, t[-1] + (t[-1] - t[-2]) / 2]
        mesh = ax.pcolormesh(edges, [0, 1], y[None, :], cmap=LUT, vmin=0, vmax=1, shading="flat")
        if np.isfinite(p["t_half_s"]):
            ax.axvline(p["t_half_s"], color="white", lw=1.2,
                       path_effects=[pe.withStroke(linewidth=2, foreground="black")])
        ax.set_yticks([]); ax.set_ylabel(p["group"], rotation=0, ha="right", va="center",
                                         fontsize=FONT, color=colors[p["group"]])
    axs[-1, 0].set_xlabel("time after bleach (s)", fontsize=FONT)
    axs[-1, 0].tick_params(labelsize=FONT)
    cb = fig.colorbar(mesh, ax=list(axs[:, 0]), fraction=0.03, pad=0.02)
    cb.set_label("normalised intensity", fontsize=FONT); cb.ax.tick_params(labelsize=FONT)
    suptitle(fig, "bleach-ROI recovery (0 = post-bleach, 1 = pre-bleach); white line = t½", fontsize=FONT)
    fig.savefig(os.path.join(outdir, "rep_intensity_strip.png"), dpi=300); plt.close(fig)

    # film strip on the same time axis as the heatmap strip, t½ marked through both
    film_figure(picks, {p["file"]: crops[(p["file"], 0)][0] for p in picks}, crops, lo, hi,
                colors, outdir, "rep_film_strip.png", "image intensity (a.u.)",
                f"bleach ROI, raw pixel intensity (top; no smoothing, masking or normalisation) "
                f"and normalised recovery curve (bottom); dashed line and boxed frame = t½; "
                f"linear display {lo:.0f}-{hi:.0f}")


    out = pd.DataFrame(picks).assign(display_min=lo, display_max=hi)
    out.to_csv(os.path.join(outdir, "representative_images.csv"), index=False)
    print(out[["group", "file", "picked_by", "group_median", "t_half_s", "mobile_fraction"]]
          .to_string(index=False))


if __name__ == "__main__":
    main()
