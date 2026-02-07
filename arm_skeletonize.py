#!/usr/bin/env python3
"""Create contour-based skeletons from Arm*.fits and save a triptych preview."""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Iterable

import numpy as np
from astropy.io import fits
import cv2
import matplotlib
from skimage.morphology import skeletonize

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def load_fits(path: Path) -> np.ndarray:
    data = fits.getdata(path)
    if data is None:
        raise ValueError(f"No data in FITS: {path}")
    if data.ndim > 2:
        data = data[0]
    return np.asarray(data, dtype=np.float32)


def scale_to_uint8(img: np.ndarray) -> np.ndarray:
    lo, hi = float(np.min(img)), float(np.max(img))
    if hi <= lo:
        return np.zeros_like(img, dtype=np.uint8)
    scaled = (img - lo) / (hi - lo)
    return (scaled * 255).astype(np.uint8)


def thicken_whiten(img: np.ndarray, blur: int = 25, thresh: int = 50) -> np.ndarray:
    if blur % 2 == 0:
        blur += 1
    thick = cv2.GaussianBlur(img, (blur, blur), 0)
    _, thick_white = cv2.threshold(thick, thresh, 255, cv2.THRESH_BINARY)
    return thick_white


def save_triptych(raw: np.ndarray, contour: np.ndarray, skeleton: np.ndarray, out_path: Path, title: str) -> None:
    contour_u8 = contour.astype(np.uint8)
    raw_u8 = raw.astype(np.uint8)
    skeleton_u8 = skeleton.astype(np.uint8)

    magenta = np.array([255, 0, 255], dtype=np.uint8)

    raw_on_contour = np.stack([contour_u8, contour_u8, contour_u8], axis=-1).astype(np.uint8)
    raw_mask = raw_u8 > 0
    inv_raw = (255 - raw_u8).astype(np.uint8)
    raw_on_contour[raw_mask] = np.stack([inv_raw, inv_raw, inv_raw], axis=-1)[raw_mask]

    skeleton_on_raw = np.stack([raw_u8, raw_u8, raw_u8], axis=-1).astype(np.uint8)
    skeleton_mask = skeleton_u8 > 0
    skeleton_on_raw[skeleton_mask] = magenta

    skeleton_on_contour = np.stack([contour_u8, contour_u8, contour_u8], axis=-1).astype(np.uint8)
    skeleton_on_contour[skeleton_mask] = magenta

    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    axes[0].imshow(skeleton_on_raw)
    axes[0].set_title("Skeleton on Raw")
    axes[0].axis("off")
    axes[1].imshow(skeleton_on_contour)
    axes[1].set_title("Skeleton on Contour")
    axes[1].axis("off")
    axes[2].imshow(raw_on_contour)
    axes[2].set_title("Inverted Raw on Contour")
    axes[2].axis("off")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(str(out_path), dpi=150)
    plt.close(fig)


def iter_fits(input_dir: Path) -> Iterable[Path]:
    return sorted(input_dir.glob("Arm*.fits"))


def skeletonize_mask(mask_u8: np.ndarray) -> np.ndarray:
    binary = mask_u8 > 0
    skeleton = skeletonize(binary)
    return (skeleton.astype(np.uint8) * 255)


def skeleton_stats(skeleton_u8: np.ndarray) -> tuple[int, int, int]:
    mask = skeleton_u8 > 0
    if not np.any(mask):
        return 0, 0, 0
    num_labels, _ = cv2.connectedComponents(mask.astype(np.uint8), connectivity=8)
    components = int(max(num_labels - 1, 0))
    kernel = np.ones((3, 3), dtype=np.uint8)
    neighbor_count = cv2.filter2D(mask.astype(np.uint8), -1, kernel)
    neighbor_count = neighbor_count - mask.astype(np.uint8)
    endpoints = int(np.sum((mask) & (neighbor_count == 1)))
    branches = int(np.sum((mask) & (neighbor_count >= 3)))
    return components, endpoints, branches


def process_file(path: Path, output_dir: Path, blur: int, thresh: int) -> None:
    raw = load_fits(path)
    raw_u8 = scale_to_uint8(raw)
    contour = thicken_whiten(raw_u8, blur=blur, thresh=thresh)
    skeleton = skeletonize_mask(contour)
    components, endpoints, branches = skeleton_stats(skeleton)

    output_dir.mkdir(parents=True, exist_ok=True)
    triptych_png = output_dir / f"{path.stem}_triptych.png"
    skeleton_fits = output_dir / f"{path.stem}_skeleton.fits"

    fits.writeto(skeleton_fits, skeleton.astype(np.uint8), overwrite=True)
    title = f"{path.stem} | comps={components} endpoints={endpoints} branches={branches}"
    save_triptych(raw_u8, contour, skeleton, triptych_png, title=title)


def main() -> None:
    parser = argparse.ArgumentParser(description="Blur + threshold Arm*.fits to skeletons.")
    parser.add_argument(
        "input_dir",
        type=Path,
        help="Directory containing Arm*.fits files.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Directory to write outputs (default: <repo_root>/skeletons)",
    )
    parser.add_argument("--blur", type=int, default=51, help="Gaussian blur kernel size (odd).")
    parser.add_argument("--thresh", type=int, default=3, help="Threshold value.")

    args = parser.parse_args()
    input_dir: Path = args.input_dir
    repo_root = Path(__file__).resolve().parent
    output_dir: Path = args.output_dir or (repo_root / "skeletons")

    files = list(iter_fits(input_dir))
    if not files:
        raise SystemExit(f"No Arm*.fits found in {input_dir}")

    for file_path in files:
        process_file(file_path, output_dir, blur=args.blur, thresh=args.thresh)


if __name__ == "__main__":
    main()