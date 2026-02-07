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
from loguru import logger

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def load_fits(path: Path) -> np.ndarray:
    logger.debug("Loading FITS: {}", path)
    data = fits.getdata(path)
    if data is None:
        raise ValueError(f"No data in FITS: {path}")
    data_array = np.asarray(data)
    if data_array.ndim > 2:
        data_array = data_array[0]
    return np.asarray(data_array, dtype=np.float32)


def scale_to_uint8(img: np.ndarray) -> np.ndarray:
    lo, hi = float(np.min(img)), float(np.max(img))
    if hi <= lo:
        return np.zeros_like(img, dtype=np.uint8)
    scaled = (img - lo) / (hi - lo)
    return (scaled * 255).astype(np.uint8)


def thicken_whiten(img: np.ndarray, blur: int = 11, thresh: int = 8) -> np.ndarray:
    if blur % 2 == 0:
        blur += 1
    thick = cv2.GaussianBlur(img, (blur, blur), 0)
    # cv2.imshow("thick", thick)
    # cv2.waitKey(0)
    # cv2.destroyAllWindows()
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


def is_single_line(components: int, endpoints: int, branches: int) -> bool:
    return components == 1 and branches == 0 and endpoints >= 2


def find_blur(raw_u8: np.ndarray, thresh: int, start: int, step: int, max_blur: int) -> tuple[int, np.ndarray, tuple[int, int, int], bool]:
    last = None
    for blur in range(start, max_blur + 1, step):
        contour = thicken_whiten(raw_u8, blur=blur, thresh=thresh)
        skeleton = skeletonize_mask(contour)
        stats = skeleton_stats(skeleton)
        last = (blur, contour, skeleton, stats)
        status = "single" if is_single_line(*stats) else "not-single"
        logger.info(
            "Iter blur={} comps={} endpoints={} branches={} status={}",
            blur,
            stats[0],
            stats[1],
            stats[2],
            status,
        )
        if status == "single":
            logger.info("Found single-line skeleton at blur={}", blur)
            return blur, contour, stats, True
    if last is None:
        raise ValueError("No blur iterations were performed.")
    blur, contour, skeleton, stats = last
    return blur, contour, stats, False


def process_file(
    path: Path,
    output_dir: Path,
    blur: int,
    thresh: int,
    iterative: bool,
    iter_start: int,
    iter_step: int,
    iter_max: int,
) -> None:
    raw = load_fits(path)
    logger.info("Processing {}", path.name)
    raw_u8 = scale_to_uint8(raw)
    if iterative:
        logger.info("Iterative blur search: start={} step={} max={} thresh={}", iter_start, iter_step, iter_max, thresh)
        blur_used, contour, (components, endpoints, branches), matched = find_blur(
            raw_u8,
            thresh,
            start=iter_start,
            step=iter_step,
            max_blur=iter_max,
        )
        skeleton = skeletonize_mask(contour)
    else:
        logger.info("Single blur mode: blur={} thresh={}", blur, thresh)
        blur_used = blur
        contour = thicken_whiten(raw_u8, blur=blur_used, thresh=thresh)
        skeleton = skeletonize_mask(contour)
        components, endpoints, branches = skeleton_stats(skeleton)
        matched = is_single_line(components, endpoints, branches)

    output_dir.mkdir(parents=True, exist_ok=True)
    triptych_png = output_dir / f"{path.stem}_triptych.png"
    skeleton_fits = output_dir / f"{path.stem}_skeleton.fits"

    fits.writeto(skeleton_fits, skeleton.astype(np.uint8), overwrite=True)
    logger.info(
        "Output {} blur={} comps={} endpoints={} branches={} status={}",
        path.stem,
        blur_used,
        components,
        endpoints,
        branches,
        "single" if matched else "not-single",
    )
    status = "single" if matched else "not-single"
    title = (
        f"{path.stem} | blur={blur_used} | comps={components} endpoints={endpoints} "
        f"branches={branches} | {status}"
    )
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
    parser.add_argument("--thresh", type=int, default=8, help="Threshold value.")
    parser.add_argument(
        "--no-iterative",
        action="store_true",
        help="Disable iterative blur search (use --blur directly).",
    )
    parser.add_argument("--iter-start", type=int, default=11, help="Iterative blur start value.")
    parser.add_argument("--iter-step", type=int, default=10, help="Iterative blur step size.")
    parser.add_argument("--iter-max", type=int, default=151, help="Iterative blur max value.")
    parser.add_argument("--log-level", type=str, default="INFO", help="Log level (DEBUG, INFO, WARNING, ERROR).")

    args = parser.parse_args()
    logger.remove()
    logger.add(lambda msg: print(msg, end=""), level=args.log_level.upper())

    input_dir: Path = args.input_dir
    repo_root = Path(__file__).resolve().parent
    output_dir: Path = args.output_dir or (repo_root / "skeletons")

    files = list(iter_fits(input_dir))
    if not files:
        raise SystemExit(f"No Arm*.fits found in {input_dir}")

    logger.info("Found {} FITS files", len(files))

    for file_path in files:
        process_file(
            file_path,
            output_dir,
            blur=args.blur,
            thresh=args.thresh,
            iterative=not args.no_iterative,
            iter_start=args.iter_start,
            iter_step=args.iter_step,
            iter_max=args.iter_max,
        )


if __name__ == "__main__":
    main()