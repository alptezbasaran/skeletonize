# Skeletonize Arm Contours

This helper script applies a Gaussian blur followed by thresholding to `Arm*.fits` images, then skeletonizes the contour mask and saves previews.

## Sample data

This repo includes a small sample dataset in `test_data/` so you can run the script without additional downloads.
Generated outputs go to `skeletons/` and are ignored by git.

## Install

### Using uv (recommended)

```bash
uv venv
uv pip install -r requirements.txt
```

### Traditional venv + pip

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Usage

- Input directory: `test_data/outputs_arms/1/arms`
- Outputs are written to `<repo_root>/skeletons` by default.

### Run

```bash
python arm_skeletonize.py /Users/atezbas/Desktop/projects/skeletonize/test_data/outputs_arms/1/arms
```

### Run with custom parameters

```bash
python arm_skeletonize.py /path/to/arms --blur 31 --thresh 20
```

### Run with custom output directory

```bash
python arm_skeletonize.py /path/to/arms --output-dir /path/to/output
```

### Optional parameters

```bash
python arm_skeletonize.py /path/to/arms --blur 51 --thresh 3 --output-dir /path/to/output
```

## Outputs

For each `Arm*.fits` input:

- `*_skeleton.fits` (skeleton mask)
- `*_triptych.png` (3 panels: skeleton on raw, skeleton on contour, inverted raw on contour)
