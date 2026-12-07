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
Draw FIJI ROIs to a labelled PNG and write a plate-map CSV template to fill in.

Well names come from the same code dpix_analysis.py uses (ROI Manager order and
ROI names), so the names in the PNG, the CSV and the dpix outputs always match.
Keep this script in the same folder as dpix_analysis.py.

Usage
-----
uv run roi_platemap.py Box7RoiSet.zip --video Box7_Plate1.mp4 --plate Box7
uv run roi_platemap.py Box7RoiSet.zip --image first_frame.tif --plate Box7
uv run roi_platemap.py Box7RoiSet.zip --plate Box7      # no background image

Outputs (next to the ROI file unless --out is given)
-------
<plate>_roi_map.png     frame with each ROI outlined, numbered and named
<plate>_platemap.csv    one row per ROI; fill in `group` (e.g. DMSO, drugA),
                        optionally `n_fish` and `exclude` (yes / blank), `notes`.
                        Do not edit `roi_index` or `well`.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dpix_analysis import OKABE_ITO, build_label_image, load_rois, to_gray  # noqa: E402


def background(video: Path | None, image: Path | None, rois) -> np.ndarray:
    if video is not None:
        cap = cv2.VideoCapture(str(video))
        ok, frame = cap.read()
        cap.release()
        if not ok:
            sys.exit(f"Could not read a frame from {video}")
        return to_gray(frame)
    if image is not None:
        img = cv2.imread(str(image), cv2.IMREAD_ANYDEPTH | cv2.IMREAD_GRAYSCALE)
        if img is None:
            sys.exit(f"Could not read image {image}")
        if img.dtype != np.uint8:  # 16-bit TIFF from FIJI
            img = cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        return img
    # No image: blank canvas just large enough for the ROIs
    right = max(r.right for r in rois) + 20
    bottom = max(r.bottom for r in rois) + 20
    return np.full((bottom, right), 255, np.uint8)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("roi", type=Path, help="FIJI RoiSet.zip or .roi")
    src = p.add_mutually_exclusive_group()
    src.add_argument("--video", type=Path, help="video to take the first frame from")
    src.add_argument("--image", type=Path, help="image (e.g. first frame saved from FIJI)")
    p.add_argument("--plate", default=None, help="plate/box ID written into the CSV (default: ROI file stem)")
    p.add_argument("--out", type=Path, default=None, help="output folder (default: ROI file folder)")
    a = p.parse_args()

    plate = a.plate or a.roi.stem
    out = a.out or a.roi.parent
    out.mkdir(parents=True, exist_ok=True)

    rois = load_rois(a.roi)
    img = background(a.video, a.image, rois)
    labels, wells, areas = build_label_image(rois, img.shape[:2])

    # --- PNG
    fig, ax = plt.subplots(figsize=(9, 9 * img.shape[0] / img.shape[1]))
    ax.imshow(img, cmap="gray", vmin=0, vmax=255)
    for i, w in enumerate(wells, start=1):
        m = (labels == i).astype(np.uint8)
        cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        for c in cs:
            ax.plot(c[:, 0, 0], c[:, 0, 1], color=OKABE_ITO[1], lw=1.5)
        yx = np.argwhere(m)
        if len(yx):
            cy, cx = yx.mean(0)
            ax.text(cx, cy, f"#{i}\n{w}", color=OKABE_ITO[0], ha="center", va="center",
                    fontsize=12, fontweight="bold",
                    bbox=dict(boxstyle="round,pad=0.2", fc="black", alpha=0.45, lw=0))
    ax.set_title(f"{plate}  —  {len(wells)} ROIs  (#ROI Manager index / well name)", fontsize=11)
    ax.set_axis_off()
    fig.tight_layout()
    png = out / f"{plate}_roi_map.png"
    fig.savefig(png, dpi=150)
    plt.close(fig)

    # --- CSV template
    csv = out / f"{plate}_platemap.csv"
    if csv.exists():
        sys.exit(f"{csv} already exists; not overwriting your entries. Delete it or use --out.")
    pd.DataFrame({
        "plate": plate,
        "roi_index": range(1, len(wells) + 1),
        "well": wells,
        "roi_area_px": areas,
        "group": "",
        "n_fish": "",
        "exclude": "",
        "notes": "",
    }).to_csv(csv, index=False)

    print(f"{len(wells)} ROIs: {', '.join(wells)}")
    if areas.min() < 0.8 * areas.max():
        print("WARNING: ROI areas differ by >20%.")
    print(f"Wrote {png}\nWrote {csv}  <- fill in `group` (and `n_fish`, `exclude` if needed)")


if __name__ == "__main__":
    main()
