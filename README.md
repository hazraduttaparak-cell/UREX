# UREX expansion factor and expansion distortion

Python scripts that measure the **expansion factor** and the **expansion-related distortion** of expansion
microscopy (UREX) samples from pairs of images of the same sample taken before (unexpanded) and after (expanded)
expansion. They follow Supplementary Protocol 1 of

> Chozinski TJ, Halpern AR, Okawa H, Kim H-J, Tremel GJ, Wong ROL, Vaughan JC.
> Expansion microscopy with conventional antibodies and fluorescent proteins. *Nature Methods* 13, 485–488 (2016).
> doi:10.1038/nmeth.3833

and use [elastix / transformix](https://github.com/SuperElastix/elastix) for the registrations, as in that protocol.

| Script | Registration and measurement channel | Channel used to find the cells (masks) |
|---|---|---|
| `urex_distortion_vasa.py` | channel 2, Vasa | channel 2, Vasa |
| `urex_distortion_oskar.py` | channel 1, Oskar | channel 2, Vasa (Oskar is spotty and does not outline the cells) |

The two scripts are identical apart from these two settings, so both analyse the same cells.

## What the scripts do

The scripts start from image pairs that are already prepared and cropped (see *Input*). Each script is split into
blocks (`# %%`), which can be run one at a time in VS Code or Jupyter, or all at once with `python <script>.py`.

| Block | Step (paper section) | What happens |
|---|---|---|
| 0 | – | settings and helper functions |
| 1 | – | load the image pairs (pixel sizes are read from the TIFF calibration) |
| 2 | Image Data Formatting Preparation | the unexpanded image is resampled (bicubic) so that one pixel equals one expanded pixel at an initial expansion factor of 4; files for elastix (.raw + .mhd) |
| 3 | Gaussian Blurring of Post-ExM Images | the expanded image is blurred to the sharpness of the unexpanded image; the blur is chosen by comparing the images' power spectra (or set to a fixed value, the paper used 4) |
| 4 | Similarity Transform; Expansion Factor Determination | elastix similarity registration (shift, rotation, one uniform scale), started from the rough alignment given with the input; **expansion factor = 4 × scale** |
| 5 | Nonrigid B-spline Registration | elastix B-spline registration of the similarity result (6 µm control-point grid, bending-energy penalty) – the local correction is the distortion |
| 6 | Vector Fields using Transformix | grid of points (every 10 px) moved with transformix → distortion vectors, plotted 8× |
| 7 | RMS error | points on a skeleton of the unexpanded structure; for every pair of points the distance before and after the B-spline is compared; RMS error vs measurement length |
| 8 | (last part of the blurring section) | both transforms applied to the unblurred expanded image, every channel |
| 9 | control (not in the paper) | **noise floor**: the same steps on two images of the same expanded sample (no expansion in between) |
| 10 | – | summary table (`summary.csv`) |
| 11 | – | Fiji-ready TIFFs calibrated in pre-expansion µm (scale bars work directly in Fiji) |

**Masks.** elastix compares the images only inside a mask drawn on the unexpanded image: the area where the
expanded image has data (minus a 3 µm edge band), restricted to cells (Otsu threshold of the cell channel) that are
present in both images. A cell that is less than half covered by cells of the other image is left out (it was cut
at a different depth in one of the projections). All measurements are made inside the same mask.

**Image names.** In elastix terms the *fixed* image is always the unexpanded image and the *moving* image the
expanded image (in the noise floor both are expanded: fixed = first file, moving = second file).

## Input

Put the input files into `data/input/` (or set `UREX_INPUT_DIR`):

| File | Content |
|---|---|
| `<pair>_unexpanded.tif` | unexpanded image, channels × Y × X (here C1 Oskar, C2 Vasa, C3 DAPI), ImageJ-calibrated in µm |
| `<pair>_expanded.tif` | expanded image of the same tissue, same channel order, calibrated with its true pixel size, same orientation (flipped/rotated as needed) |
| `<pair>_initial_alignment.json` | optional: `{"expanded_px_to_unexpanded_px": 3×3 matrix}` mapping expanded pixels (x, y, 1) to unexpanded pixels; elastix starts from it (the paper's advice when the registration fails). Without it elastix starts from the centres of gravity. |
| `noisefloor_fixed.tif`, `noisefloor_moving.tif` | optional: two images of the same expanded sample |

The pair names are listed in `PAIRS` in block 0. The images used here were maximum projections over the depth
contained in both stacks, cropped to the pole cells present in both images.

## Output

`results/<vasa|oskar>/` (or `UREX_OUTPUT_DIR`):
- `summary.csv` – expansion factor, rotation, displacement statistics and RMS error at 10 / 20 / 40 µm per pair
- `block*.png` – one figure per block
- per pair: `1_similarity/`, `2_bspline/` (elastix files, `TransformParameters.0.txt`; the first number of the
  similarity parameters is the scale), `4_vectors/deformation_vectors_um.csv`, `5_rms/rms_error_vs_length.csv`,
  `vector_field_paper_style.png`, and `fiji/` with calibrated TIFFs (registered images, overlays, distortion map,
  arrow map)

All lengths and errors are given in pre-expansion µm.

## Requirements

- Python ≥ 3.9 with the packages in `requirements.txt` (`pip install -r requirements.txt`)
- elastix and transformix ≥ 5.0: download from the [elastix releases](https://github.com/SuperElastix/elastix/releases).
  Put them on the `PATH`, set `ELASTIX` / `TRANSFORMIX` in block 0, or set the environment variables
  `ELASTIX` and `TRANSFORMIX` to the full paths. On macOS, remove the quarantine flag after unpacking:
  `xattr -dr com.apple.quarantine <elastix folder>`.

## Run

```bash
pip install -r requirements.txt
python urex_distortion_vasa.py
python urex_distortion_oskar.py
```

or open a script in VS Code (Python + Jupyter extensions) and click **Run Cell** above each block, in order.
The `.ipynb` files contain the same blocks as notebooks.

## Settings (block 0)

`EF0` initial expansion factor (4), `BLUR` (`"auto"` or a sigma in px), `PENALTY` bending-energy weight (0 = plain
B-spline as in the paper), `GRID_UM` B-spline spacing, `EDGE_UM`, `CONTENT_MARGIN_UM`, `GRID_STEP`, `ARROW`,
`MAX_PTS` (skeleton points; a fixed random subset is used if there are more), `BIN_UM` (length bins), `SEED`.
