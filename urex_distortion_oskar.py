# %% [markdown]
# # UREX expansion factor and expansion distortion — registration channel: Oskar (channel 1)
#
# Measures the **expansion factor** and the **expansion-related distortion** from pairs of images of the same
# sample before (unexpanded) and after (expanded) expansion, following Supplementary Protocol 1 of
# Chozinski et al., *Nature Methods* 13, 485 (2016), doi:10.1038/nmeth.3833, using elastix and transformix.
#
# Registration and measurements use channel 1 (Oskar). The cells for the masks are still found with channel 2 (Vasa), because Oskar is spotty and does not outline the cells; so the same cells are analysed as in the Vasa script.
#
# **Input:** already prepared and cropped image pairs (see README). This script starts at the registration:
#
# | Block | Step |
# |---|---|
# | 0 | settings and helper functions |
# | 1 | load the image pairs |
# | 2 | step 1: one channel, same pixel scale, files for elastix |
# | 3 | step 2: blur the expanded image to the sharpness of the unexpanded image |
# | 4 | steps 3-4: elastix similarity registration -> expansion factor |
# | 5 | step 5: elastix B-spline registration -> distortion |
# | 6 | step 6: transformix vector field |
# | 7 | step 7: RMS measurement error vs measurement length |
# | 8 | step 8: apply the transforms to all channels |
# | 9 | noise floor (same expanded sample imaged twice) |
# | 10 | summary table |
# | 11 | Fiji-ready calibrated TIFFs |
#
# **Run:** in VS Code / Jupyter run the blocks in order (Run Cell / Shift+Enter), or run the whole file with
# `python urex_distortion_oskar.py`.

# %% [0] Settings and helper functions ======================================================================
import os, re, sys, json, shutil, subprocess
import numpy as np
import tifffile
import matplotlib
if "ipykernel" not in sys.modules:          # plain `python script.py`: save figures without opening windows
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import ndimage as ndi
from skimage.transform import rescale
from skimage.filters import threshold_otsu
from skimage.morphology import skeletonize
from skimage.draw import line_aa

# ---------------- paths (relative paths are relative to the folder of this script) -----------------------------
try:
    HERE = os.path.dirname(os.path.abspath(__file__))
except NameError:                            # interactive window / notebook
    HERE = os.getcwd()
# (each can also be set with an environment variable of the same name, e.g. UREX_INPUT_DIR=/path/to/data)
INPUT_DIR = os.environ.get("UREX_INPUT_DIR", os.path.join(HERE, "data", "input"))   # <pair>_unexpanded.tif, <pair>_expanded.tif, <pair>_initial_alignment.json
OUTPUT_DIR = os.environ.get("UREX_OUTPUT_DIR", os.path.join(HERE, "results", "oskar"))
ELASTIX = os.environ.get("ELASTIX", "elastix")              # name on the PATH or full path to the elastix program
TRANSFORMIX = os.environ.get("TRANSFORMIX", "transformix")

# ---------------- data -------------------------------------------------------------------------------------------
PAIRS = ["pair1", "pair2", "pair4"]          # file name prefixes in INPUT_DIR
NOISE_FLOOR = ("noisefloor_fixed.tif", "noisefloor_moving.tif")   # same expanded sample imaged twice; None to skip
CHANNELS = ["C1_Oskar", "C2_Vasa", "C3_DAPI"]
REG = 0                                  # channel used for registration and measurement (0-based): Oskar
CELL_CH = 1                             # channel used to find the cells for the masks (0-based): Vasa
PX_UNEXPANDED_DEFAULT, PX_EXPANDED_DEFAULT = 0.0747, 0.2974   # um/px, used only if a TIFF has no calibration

# ---------------- method -----------------------------------------------------------------------------------------
EF0 = 4.0                    # initial expansion factor used to match pixel scales (paper: 4)
BLUR = "auto"                # "auto" = resolution matched (power spectra), or a sigma in px (paper: 4)
PENALTY = 50.0               # bending-energy penalty of the B-spline (0 = plain B-spline as in the paper)
GRID_UM = 6.0                # final B-spline control-point spacing (pre-expansion um)
EDGE_UM = 3.0                # band along the edge of the expanded field of view that is not used
CONTENT_MARGIN_UM = 1.0      # tolerance when deciding whether a cell is present in both images
GRID_STEP, ARROW, PLOT_EVERY = 10, 8, 4      # vector grid (px), arrow exaggeration, draw every n-th arrow
MAX_PTS, BIN_UM, SEED = 4000, 2.0, 0         # skeleton points, length bins (um), random seed
SCALEBAR_UM = 5.0

os.makedirs(OUTPUT_DIR, exist_ok=True)
S = {}                       # state of every pair, filled block by block

def find_exe(name):
    p = shutil.which(name) or (name if os.path.exists(name) else None)
    if p is None:
        raise SystemExit("cannot find %s: install elastix and set ELASTIX / TRANSFORMIX in block 0" % name)
    return p
ELASTIX_EXE, TRANSFORMIX_EXE = find_exe(ELASTIX), find_exe(TRANSFORMIX)

PARAM_SIMILARITY = """(FixedInternalImagePixelType "float")
(MovingInternalImagePixelType "float")
(FixedImageDimension 2)
(MovingImageDimension 2)
(UseDirectionCosines "true")
(Registration "MultiResolutionRegistration")
(Interpolator "BSplineInterpolator")
(ResampleInterpolator "FinalBSplineInterpolator")
(Resampler "DefaultResampler")
(FixedImagePyramid "FixedSmoothingImagePyramid")
(MovingImagePyramid "MovingSmoothingImagePyramid")
(Optimizer "AdaptiveStochasticGradientDescent")
(Transform "SimilarityTransform")
(Metric "AdvancedMattesMutualInformation")
(AutomaticScalesEstimation "true")
(AutomaticTransformInitialization "true")
(AutomaticTransformInitializationMethod "CenterOfGravity")
(HowToCombineTransforms "Compose")
(NumberOfHistogramBins 32)
(NumberOfResolutions 4)
(MaximumNumberOfIterations 1000)
(ImageSampler "RandomCoordinate")
(NumberOfSpatialSamples 4000)
(NewSamplesEveryIteration "true")
(BSplineInterpolationOrder 1)
(FinalBSplineInterpolationOrder 3)
(DefaultPixelValue 0)
(WriteResultImage "true")
(ResultImagePixelType "short")
(ResultImageFormat "mhd")
"""

def bspline_params(grid_px, penalty):
    p = PARAM_SIMILARITY.replace('(Transform "SimilarityTransform")', '(Transform "BSplineTransform")') \
        .replace('(AutomaticScalesEstimation "true")\n', '') \
        .replace('(AutomaticTransformInitialization "true")\n(AutomaticTransformInitializationMethod "CenterOfGravity")',
                 '(AutomaticTransformInitialization "false")') \
        .replace("(NumberOfResolutions 4)", "(NumberOfResolutions 3)\n(GridSpacingSchedule 4.0 2.0 1.0)\n"
                 "(FinalGridSpacingInPhysicalUnits %.1f)" % grid_px)
    if penalty > 0:
        p = p.replace('(Registration "MultiResolutionRegistration")', '(Registration "MultiMetricMultiResolutionRegistration")') \
             .replace('(Metric "AdvancedMattesMutualInformation")',
                      '(Metric "AdvancedMattesMutualInformation" "TransformBendingEnergyPenalty")\n(Metric0Weight 1.0)\n'
                      '(Metric1Weight %.3f)' % penalty)
    return p

def write_mhd(img, prefix, element_type="MET_USHORT"):
    """raw data (big-endian) + MetaImage header, as in the paper"""
    h, w = img.shape
    dt = {"MET_USHORT": ">u2", "MET_UCHAR": ">u1"}[element_type]
    np.clip(img, 0, np.iinfo(dt[1:]).max).astype(dt).tofile(prefix + ".raw")
    open(prefix + ".mhd", "w").write("ObjectType = Image\nNDims = 2\nBinaryData = True\nBinaryDataByteOrderMSB = True\n"
                                     "ElementSpacing = 1 1\nDimSize = %d %d\nElementType = %s\nElementDataFile = %s.raw\n"
                                     % (w, h, element_type, os.path.basename(prefix)))

def read_mhd(prefix):
    kv = dict(l.split(" = ", 1) for l in open(prefix + ".mhd").read().splitlines() if " = " in l)
    w, h = map(int, kv["DimSize"].split())
    dt = {"MET_USHORT": "u2", "MET_SHORT": "i2", "MET_UCHAR": "u1", "MET_FLOAT": "f4", "MET_DOUBLE": "f8"}[kv["ElementType"].strip()]
    bo = ">" if kv.get("BinaryDataByteOrderMSB", "False").strip() == "True" else "<"
    n = 2 if kv.get("ElementNumberOfChannels", "1").strip() == "2" else 1
    a = np.fromfile(os.path.join(os.path.dirname(prefix), kv["ElementDataFile"].strip()), bo + dt)
    return (a.reshape(h, w, n) if n > 1 else a.reshape(h, w)).astype(np.float32)

def run(cmd, log):
    with open(log, "w") as f:
        if subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT).returncode != 0:
            raise RuntimeError("command failed, see %s" % log)

def transform_points(points, tp, outdir):
    """transformix -def: fixed-image pixel indices -> positions after the transform"""
    os.makedirs(outdir, exist_ok=True)
    pf = os.path.join(outdir, "inputPoints.txt")
    open(pf, "w").write("index\n%d\n" % len(points) + "".join("%d %d\n" % (x, y) for x, y in points))
    run([TRANSFORMIX_EXE, "-def", pf, "-out", outdir, "-tp", tp], os.path.join(outdir, "transformix_stdout.txt"))
    return np.array([[float(v) for v in re.search(r"OutputPoint = \[ ([-\d.e]+) ([-\d.e]+) \]", l).groups()]
                     for l in open(os.path.join(outdir, "outputpoints.txt"))])

def transform_image(img, tp, outdir):
    """transformix -in: apply a transform to an image"""
    os.makedirs(outdir, exist_ok=True)
    write_mhd(img, os.path.join(outdir, "input"))
    run([TRANSFORMIX_EXE, "-in", os.path.join(outdir, "input.mhd"), "-out", outdir, "-tp", tp], os.path.join(outdir, "transformix_stdout.txt"))
    return np.clip(read_mhd(os.path.join(outdir, "result")), 0, None)

def norm(a):
    v = a[a > 0]; lo, hi = np.percentile(v, [1, 99.7]) if v.size else (0, 1)
    return np.clip((a - lo) / (hi - lo + 1e-9), 0, 1)

def overlay(unexp, exp):
    m, g = norm(unexp), norm(exp); return np.dstack([m, g, m])     # magenta = unexpanded, green = expanded

def pixel_size(path, default):
    with tifffile.TiffFile(path) as t:
        try:
            num, den = t.pages[0].tags["XResolution"].value; px = den / num
            return px if 1e-4 < px < 100 else default
        except KeyError:
            return default

def radial_spectrum(img, nbins=60):
    a = img - img.mean(); a = a / (a.std() + 1e-9)
    P = np.abs(np.fft.fftshift(np.fft.fft2(a * np.outer(np.hanning(a.shape[0]), np.hanning(a.shape[1]))))) ** 2
    fy, fx = np.fft.fftshift(np.fft.fftfreq(a.shape[0])), np.fft.fftshift(np.fft.fftfreq(a.shape[1]))
    r = np.hypot(*np.meshgrid(fx, fy)); edges = np.linspace(0, 0.5, nbins + 1); k = np.digitize(r, edges) - 1
    ok = (k >= 0) & (k < nbins)
    return (edges[:-1] + edges[1:]) / 2, np.bincount(k[ok], P[ok], nbins) / np.maximum(np.bincount(k[ok], minlength=nbins), 1)

def choose_blur(fixed, moving, folder):
    """resolution matching: blur whose power spectrum is closest to the unexpanded image (0.02-0.35 cycles/px)"""
    f, sf = radial_spectrum(fixed); band = (f > 0.02) & (f < 0.35); rows = []
    for sg in np.arange(0.0, 8.01, 0.5):
        _, sm = radial_spectrum(ndi.gaussian_filter(moving, sg) if sg > 0 else moving)
        d = np.log(sm[band]) - np.log(sf[band]); d -= d[0]; rows.append((sg, float(np.mean(d ** 2))))
    np.savetxt(os.path.join(folder, "blur_choice_spectrum_cost.csv"), rows, delimiter=",", header="sigma_px,cost", comments="")
    return min(rows, key=lambda r: r[1])[0]

def write_initial_transform(B, fixed_shape, path):
    """elastix SimilarityTransform file from a 3x3 matrix B (unexpanded/fixed px -> expanded/moving px)"""
    sc = np.sqrt(abs(np.linalg.det(B[:2, :2]))); ang = np.arctan2(B[1, 0], B[0, 0])
    c = np.array([(fixed_shape[1] - 1) / 2, (fixed_shape[0] - 1) / 2]); t = B[:2, :2] @ c + B[:2, 2] - c
    open(path, "w").write(
        '(Transform "SimilarityTransform")\n(NumberOfParameters 4)\n(TransformParameters %.8f %.8f %.6f %.6f)\n'
        '(InitialTransformParametersFileName "NoInitialTransform")\n(HowToCombineTransforms "Compose")\n'
        '(FixedImageDimension 2)\n(MovingImageDimension 2)\n(FixedInternalImagePixelType "float")\n'
        '(MovingInternalImagePixelType "float")\n(Size %d %d)\n(Index 0 0)\n(Spacing 1 1)\n(Origin 0 0)\n'
        '(Direction 1 0 0 1)\n(UseDirectionCosines "true")\n(CenterOfRotationPoint %.4f %.4f)\n'
        '(ResampleInterpolator "FinalBSplineInterpolator")\n(FinalBSplineInterpolationOrder 1)\n'
        '(Resampler "DefaultResampler")\n(DefaultPixelValue 0)\n(ResultImageFormat "mhd")\n(ResultImagePixelType "short")\n'
        % (sc, ang, t[0], t[1], fixed_shape[1], fixed_shape[0], c[0], c[1]))
    return sc, ang

def masks(st, tp, folder):
    """Mask drawn on the UNEXPANDED (fixed) image: where the transformed EXPANDED image has data (minus EDGE_UM),
    AND cells (channel CELL_CH, Otsu) present in both images; a cell less than half covered by the other image's
    cells is removed (cut at a different depth)."""
    cov = transform_image(np.ones_like(st["post"][REG]) * 1000, tp, os.path.join(folder, "_overlap")) > 500
    cov = ndi.binary_erosion(cov, iterations=int(round(EDGE_UM / st["px"])), border_value=0)
    cell_moving = ndi.gaussian_filter(st["post"][CELL_CH], st["blur"]) if st["blur"] > 0 else st["post"][CELL_CH]
    mv = transform_image(cell_moving, tp, os.path.join(folder, "_content"))
    def cells(img):
        b = ndi.gaussian_filter(img, 6); return ndi.binary_fill_holes(b > threshold_otsu(b[cov]))
    fc, mc = cells(st["pre_r"][CELL_CH]), cells(mv)
    r = max(1, int(round(CONTENT_MARGIN_UM / st["px"])))
    mcd = ndi.binary_dilation(mc, iterations=r)
    lab, nl = ndi.label(fc)
    frac = np.asarray(ndi.mean(mcd, lab, index=np.arange(1, nl + 1))) if nl else np.array([])
    bad = np.isin(lab, np.arange(1, nl + 1)[frac < 0.5]) if nl else np.zeros_like(fc)
    m = cov & ndi.binary_dilation(fc & mcd & ~bad, iterations=r)
    write_mhd(m.astype(np.uint8) * 255, os.path.join(folder, "fixed_mask"), "MET_UCHAR")
    return m, ["-fMask", os.path.join(folder, "fixed_mask.mhd")]

def show_row(images, titles, title, path=None, cmap=None, size=4.0):
    fig, axs = plt.subplots(1, len(images), figsize=(size * len(images), size * 1.15))
    for ax, im, t in zip(np.atleast_1d(axs), images, titles):
        ax.imshow(im, cmap=cmap); ax.set_title(t, fontsize=9); ax.set_axis_off()
    fig.suptitle(title, fontsize=11); fig.tight_layout()
    if path:
        fig.savefig(path, dpi=130)
    plt.show(); plt.close(fig)

print("settings ok | registration channel %s, cell channel %s | input %s | output %s"
      % (CHANNELS[REG], CHANNELS[CELL_CH], INPUT_DIR, OUTPUT_DIR))

# %% [1] Load the image pairs ================================================================================
for name in PAIRS:
    fu, fe = os.path.join(INPUT_DIR, name + "_unexpanded.tif"), os.path.join(INPUT_DIR, name + "_expanded.tif")
    st = S[name] = dict(pre_all=tifffile.imread(fu).astype(np.float32), post_all=tifffile.imread(fe).astype(np.float32),
                        px_pre=pixel_size(fu, PX_UNEXPANDED_DEFAULT), px_post=pixel_size(fe, PX_EXPANDED_DEFAULT))
    ja = os.path.join(INPUT_DIR, name + "_initial_alignment.json")
    st["A"] = np.array(json.load(open(ja))["expanded_px_to_unexpanded_px"]) if os.path.exists(ja) else None
    print("%s: unexpanded %s (%.4f um/px), expanded %s (%.4f um/px), starting alignment: %s"
          % (name, st["pre_all"].shape, st["px_pre"], st["post_all"].shape, st["px_post"], "yes" if st["A"] is not None else "no"))
show_row([norm(S[n][k][REG]) for n in S for k in ("pre_all", "post_all")],
         ["%s %s" % (n, "unexpanded" if k == "pre_all" else "expanded") for n in S for k in ("pre_all", "post_all")],
         "Block 1: input pairs, %s" % CHANNELS[REG], os.path.join(OUTPUT_DIR, "block1_inputs.png"), cmap="gray", size=2.4)

# %% [2] Step 1: one channel, same pixel scale, files for elastix ===========================================
def step1(name, st, ef0, unit_div=1.0):
    """The UNEXPANDED image is resampled (bicubic) so that one pixel = one expanded pixel at the expansion factor
    ef0 (the paper's 'interpolate one image to match the other'); it becomes the FIXED image, the EXPANDED image
    the MOVING image."""
    st["dir"] = os.path.join(OUTPUT_DIR, name); os.makedirs(os.path.join(st["dir"], "1_similarity"), exist_ok=True)
    st["f"] = st["px_pre"] / (st["px_post"] / ef0)
    st["pre_r"] = np.stack([rescale(c, st["f"], order=3, preserve_range=True, anti_aliasing=False) for c in st["pre_all"]])
    st["px"] = st["px_pre"] / st["f"] / unit_div          # pre-expansion um per pixel of the analysis grid
    st["fixed"], st["post"], st["ef0"], st["unit_div"] = st["pre_r"][REG], st["post_all"], ef0, unit_div
    write_mhd(st["fixed"], os.path.join(st["dir"], "1_similarity", "fixed"))
    print("%s: unexpanded image resampled x%.4f -> %s px of %.4f um" % (name, st["f"], st["fixed"].shape, st["px"]))

for name, st in S.items():
    step1(name, st, EF0)

# %% [3] Step 2: blur the expanded image to the sharpness of the unexpanded image ===========================
def step2(name, st):
    d = os.path.join(st["dir"], "1_similarity")
    st["blur"] = choose_blur(st["fixed"], st["post"][REG], d) if BLUR == "auto" else float(BLUR)
    st["moving"] = ndi.gaussian_filter(st["post"][REG], st["blur"]) if st["blur"] > 0 else st["post"][REG].copy()
    write_mhd(st["moving"], os.path.join(d, "moving"))
    print("%s: blur sigma %.1f px" % (name, st["blur"]))

for name, st in S.items():
    step2(name, st)
show_row([norm(S[n]["fixed"]) for n in S] + [norm(S[n]["moving"]) for n in S],
         ["%s fixed = unexpanded" % n for n in S] + ["%s moving = expanded (blurred)" % n for n in S],
         "Blocks 2-3: images given to elastix", os.path.join(OUTPUT_DIR, "block3_registration_images.png"), cmap="gray", size=2.4)

# %% [4] Steps 3-4: elastix similarity registration -> expansion factor =====================================
def step3(name, st, B=None):
    """B: starting alignment, 3x3 fixed px -> moving px (None = elastix centre-of-gravity start)."""
    d = os.path.join(st["dir"], "1_similarity")
    params, init, s0, a0, mask = PARAM_SIMILARITY, [], 1.0, 0.0, []
    if B is not None:
        f = os.path.join(d, "InitialTransform_prealignment.txt")
        s0, a0 = write_initial_transform(B, st["fixed"].shape, f)
        init = ["-t0", f]
        params = params.replace('(AutomaticTransformInitialization "true")\n(AutomaticTransformInitializationMethod "CenterOfGravity")',
                                '(AutomaticTransformInitialization "false")')
        _, mask = masks(st, f, os.path.join(d, "_mask"))
    open(os.path.join(d, "Parameters_Similarity.txt"), "w").write(params)
    run([ELASTIX_EXE, "-f", os.path.join(d, "fixed.mhd"), "-m", os.path.join(d, "moving.mhd"), "-p",
         os.path.join(d, "Parameters_Similarity.txt"), "-out", d] + init + mask, os.path.join(d, "elastix_stdout.txt"))
    st["tp_sim"] = os.path.join(d, "TransformParameters.0.txt")
    s1, a1, _, _ = map(float, re.search(r"\(TransformParameters ([^)]*)\)", open(st["tp_sim"]).read()).group(1).split())
    st["scale"], st["rot"] = s0 * s1, float(np.degrees(a0 + a1))
    st["EF"] = st["ef0"] * st["scale"]
    st["sim_img"] = transform_image(st["post"][REG], st["tp_sim"], os.path.join(st["dir"], "_similarity_registration_channel"))
    print("%s: scale %.4f, rotation %.2f deg -> EXPANSION FACTOR %.3f" % (name, st["scale"], st["rot"], st["EF"]))

for name, st in S.items():
    B = np.linalg.inv(np.diag([st["f"], st["f"], 1]) @ st["A"]) if st["A"] is not None else None
    step3(name, st, B)
efs = np.array([S[n]["EF"] for n in S])
print("\nExpansion factor: mean %.3f +- %.3f (SD, n = %d)" % (efs.mean(), efs.std(ddof=1) if len(efs) > 1 else 0, len(efs)))
show_row([overlay(S[n]["fixed"], S[n]["sim_img"]) for n in S], ["%s: EF %.3f" % (n, S[n]["EF"]) for n in S],
         "Block 4: after similarity registration (magenta = unexpanded, green = expanded, white = overlap)",
         os.path.join(OUTPUT_DIR, "block4_similarity_overlays.png"))

# %% [5] Step 5: elastix B-spline registration -> distortion ================================================
def step5(name, st):
    d0, d = os.path.join(st["dir"], "1_similarity"), os.path.join(st["dir"], "2_bspline"); os.makedirs(d, exist_ok=True)
    shutil.copy(os.path.join(d0, "result.0.raw"), os.path.join(d, "moving.raw"))
    open(os.path.join(d, "moving.mhd"), "w").write(open(os.path.join(d0, "result.0.mhd")).read().replace("result.0.raw", "moving.raw"))
    for ext in (".raw", ".mhd"):
        shutil.copy(os.path.join(d0, "fixed" + ext), os.path.join(d, "fixed" + ext))
    st["mask"], margs = masks(st, st["tp_sim"], os.path.join(d, "_mask"))
    open(os.path.join(d, "Parameters_BSpline.txt"), "w").write(bspline_params(GRID_UM / st["px"], PENALTY))
    run([ELASTIX_EXE, "-f", os.path.join(d, "fixed.mhd"), "-m", os.path.join(d, "moving.mhd"), "-p",
         os.path.join(d, "Parameters_BSpline.txt"), "-out", d] + margs, os.path.join(d, "elastix_stdout.txt"))
    st["tp_bs"] = os.path.join(d, "TransformParameters.0.txt")
    st["bs_img"] = transform_image(st["sim_img"], st["tp_bs"], os.path.join(st["dir"], "_bspline_registration_channel"))
    print("%s: B-spline done; analysed area %.0f um^2" % (name, st["mask"].sum() * st["px"] ** 2))

for name, st in S.items():
    step5(name, st)
show_row([overlay(S[n]["sim_img"], S[n]["bs_img"]) for n in S], list(S),
         "Block 5: expanded image before (magenta) and after (green) the B-spline", os.path.join(OUTPUT_DIR, "block5_bspline_overlays.png"))

# %% [6] Step 6: transformix vector field ====================================================================
def step6(name, st):
    H, W = st["fixed"].shape
    gy, gx = np.mgrid[GRID_STEP // 2:H:GRID_STEP, GRID_STEP // 2:W:GRID_STEP]
    keep = st["mask"][gy, gx]; grid = np.c_[gx[keep], gy[keep]]
    d = (transform_points(grid, st["tp_bs"], os.path.join(st["dir"], "4_vectors")) - grid) * st["px"]
    st["grid"], st["vec"] = grid, d; mag = np.hypot(d[:, 0], d[:, 1])
    np.savetxt(os.path.join(st["dir"], "4_vectors", "deformation_vectors_um.csv"), np.c_[grid, d, mag], delimiter=",",
               header="x_px,y_px,dx_um,dy_um,abs_um", comments="", fmt="%.4f")
    st["vec_rms"], st["vec_median"] = float(np.sqrt(np.mean(mag ** 2))), float(np.median(mag))
    print("%s: %d vectors, displacement RMS %.3f um, median %.3f um" % (name, len(mag), st["vec_rms"], st["vec_median"]))

def draw_vectors(ax, st):
    """paper style: overlay + yellow arrows (ARROW x), white scale bar"""
    g, d = st["grid"], st["vec"]
    sel = ((g[:, 0] // GRID_STEP) % PLOT_EVERY == 0) & ((g[:, 1] // GRID_STEP) % PLOT_EVERY == 0)
    ax.imshow(overlay(st["fixed"], st["sim_img"]))
    ax.quiver(g[sel, 0], g[sel, 1], d[sel, 0] / st["px"] * ARROW, d[sel, 1] / st["px"] * ARROW, angles="xy",
              scale_units="xy", scale=1, color="yellow", width=0.004, headwidth=3.5, headlength=4)
    H, W = st["fixed"].shape; L = SCALEBAR_UM / st["px"]
    ax.plot([W - L - 0.04 * W, W - 0.04 * W], [H - 0.04 * H] * 2, color="white", lw=3, solid_capstyle="butt")
    ax.set_xlim(0, W); ax.set_ylim(H, 0); ax.set_axis_off()

ratios = []
for name, st in S.items():
    step6(name, st); ratios.append(st["fixed"].shape[1] / st["fixed"].shape[0])
fig, axs = plt.subplots(1, len(S), figsize=(7 * sum(ratios), 6.5), gridspec_kw=dict(width_ratios=ratios, wspace=0.04))
for ax, (name, st) in zip(np.atleast_1d(axs), S.items()):
    draw_vectors(ax, st); ax.set_title(name, fontsize=10)
    f1, a1 = plt.subplots(figsize=(4 * st["fixed"].shape[1] / st["fixed"].shape[0], 4)); draw_vectors(a1, st)
    f1.subplots_adjust(0, 0, 1, 1); f1.savefig(os.path.join(st["dir"], "vector_field_paper_style.png"), dpi=300); plt.close(f1)
fig.text(0.5, 0.01, "Magenta: unexpanded; green: expanded after similarity registration. Arrows (%dx): B-spline "
         "deformation. Scale bar %g um (pre-expansion)." % (ARROW, SCALEBAR_UM), ha="center", fontsize=9)
fig.savefig(os.path.join(OUTPUT_DIR, "block6_vector_fields.png"), dpi=200, bbox_inches="tight"); plt.show(); plt.close(fig)

# %% [7] Step 7: RMS measurement error vs measurement length ================================================
def step7(name, st):
    fb = ndi.gaussian_filter(st["fixed"], 1)
    sk = skeletonize(fb > threshold_otsu(fb)) & st["mask"]
    pts = np.c_[np.nonzero(sk)[1], np.nonzero(sk)[0]]
    if len(pts) > MAX_PTS:
        pts = pts[np.random.default_rng(SEED).choice(len(pts), MAX_PTS, replace=False)]
    Q = transform_points(pts, st["tp_bs"], os.path.join(st["dir"], "5_rms")) * st["px"]; P = pts * st["px"]
    H, W = st["fixed"].shape
    edges = np.arange(0, np.hypot(H, W) * st["px"] + BIN_UM, BIN_UM)
    a2, a1, cnt = np.zeros(len(edges)), np.zeros(len(edges)), np.zeros(len(edges))
    for i in range(len(P) - 1):                        # all pairs of points, as in the paper
        m = np.hypot(*(P[i + 1:] - P[i]).T); e = np.abs(np.hypot(*(Q[i + 1:] - Q[i]).T) - m)
        k = (m / BIN_UM).astype(int); np.add.at(a2, k, e * e); np.add.at(a1, k, e); np.add.at(cnt, k, 1)
    ok = cnt >= 50
    cen = edges[ok] + BIN_UM / 2; rms = np.sqrt(a2[ok] / cnt[ok]); sd = np.sqrt(np.maximum(a2[ok] / cnt[ok] - (a1[ok] / cnt[ok]) ** 2, 0))
    np.savetxt(os.path.join(st["dir"], "5_rms", "rms_error_vs_length.csv"), np.c_[cen, cnt[ok], rms, sd, 100 * rms / cen],
               delimiter=",", header="length_um,n_pairs,rms_error_um,sd_um,rms_error_pct", comments="", fmt="%.4f")
    st["curve"], st["n_pts"] = (cen, rms, sd), len(pts)
    def at(L):
        i = np.argmin(abs(cen - L)); return (rms[i], 100 * rms[i] / cen[i]) if abs(cen[i] - L) <= BIN_UM else (np.nan, np.nan)
    st["rms_at"] = {L: at(L) for L in (10, 20, 40)}
    print("%s: %d points; RMS error at 10/20/40 um: %s" % (name, len(pts), " / ".join("%.2f um (%.1f%%)" % st["rms_at"][L] for L in (10, 20, 40))))

fig, ax = plt.subplots(1, 2, figsize=(11, 4))
for name, st in S.items():
    step7(name, st)
    cen, rms, sd = st["curve"]
    ax[0].plot(cen, rms, label=name); ax[0].fill_between(cen, rms - sd, rms + sd, alpha=0.12); ax[1].plot(cen, 100 * rms / cen, label=name)
ax[0].set_ylabel("RMS error (um)"); ax[1].set_ylabel("RMS error (% of length)")
for a in ax:
    a.set_xlabel("measurement length (um, pre-expansion)"); a.set_xlim(0, None); a.set_ylim(0, None); a.legend(frameon=False)
fig.tight_layout(); fig.savefig(os.path.join(OUTPUT_DIR, "block7_rms_error.png"), dpi=130); plt.show(); plt.close(fig)

# %% [8] Step 8: apply the transforms to the unblurred expanded image, all channels =========================
def step8(name, st):
    sim, bs = [], []
    for c in range(st["post"].shape[0]):
        a = transform_image(st["post"][c], st["tp_sim"], os.path.join(st["dir"], "3_apply", CHANNELS[c], "similarity"))
        sim.append(a); bs.append(transform_image(a, st["tp_bs"], os.path.join(st["dir"], "3_apply", CHANNELS[c], "bspline")))
    st["sim_all"], st["bs_all"] = np.stack(sim), np.stack(bs)
    print("%s: transforms applied to %d channels" % (name, len(sim)))

for name, st in S.items():
    step8(name, st)
show_row([overlay(S[n]["pre_r"][c], S[n]["bs_all"][c]) for n in S for c in range(len(CHANNELS)) if c != REG],
         ["%s %s" % (n, CHANNELS[c]) for n in S for c in range(len(CHANNELS)) if c != REG],
         "Block 8: other channels after registration (magenta = unexpanded, green = expanded)",
         os.path.join(OUTPUT_DIR, "block8_channel_overlays.png"), size=2.4)

# %% [9] Noise floor: the same expanded sample imaged twice (no expansion in between) =======================
NF = None
if NOISE_FLOOR and all(os.path.exists(os.path.join(INPUT_DIR, f)) for f in NOISE_FLOOR):
    ff, fm = (os.path.join(INPUT_DIR, f) for f in NOISE_FLOOR)
    NF = dict(pre_all=tifffile.imread(ff).astype(np.float32), post_all=tifffile.imread(fm).astype(np.float32),
              px_pre=pixel_size(ff, PX_EXPANDED_DEFAULT), px_post=pixel_size(fm, PX_EXPANDED_DEFAULT), A=None)
    # both images are expanded: fixed = first file, moving = second file; EF0 = 1; lengths and errors are divided by
    # the mean expansion factor of the pairs to give pre-expansion um
    step1("noise_floor", NF, 1.0, unit_div=efs.mean()); step2("noise_floor", NF); step3("noise_floor", NF, None)
    step5("noise_floor", NF); step6("noise_floor", NF); step7("noise_floor", NF)
    fig, ax = plt.subplots(figsize=(5.5, 4))
    for name, st in S.items():
        ax.plot(st["curve"][0], st["curve"][1], label=name)
    ax.plot(NF["curve"][0], NF["curve"][1], "k--", label="noise floor"); ax.set_xlim(0, None); ax.set_ylim(0, None)
    ax.set_xlabel("measurement length (um, pre-expansion)"); ax.set_ylabel("RMS error (um)"); ax.legend(frameon=False)
    fig.tight_layout(); fig.savefig(os.path.join(OUTPUT_DIR, "block9_noise_floor.png"), dpi=130); plt.show(); plt.close(fig)
else:
    print("no noise-floor images found - block skipped")

# %% [10] Summary ===========================================================================================
import csv
rows = []
for name, st in list(S.items()) + ([("noise_floor", NF)] if NF else []):
    rows.append(dict(pair=name, expansion_factor=round(st["EF"], 3), rotation_deg=round(st["rot"], 2), blur_px=st["blur"],
                     displacement_rms_um=round(st["vec_rms"], 3), displacement_median_um=round(st["vec_median"], 3),
                     analysed_area_um2=round(float(st["mask"].sum() * st["px"] ** 2), 1), skeleton_points=st["n_pts"],
                     **{"rms_%dum" % L: round(st["rms_at"][L][0], 3) for L in (10, 20, 40)},
                     **{"pct_%dum" % L: round(st["rms_at"][L][1], 2) for L in (10, 20, 40)}))
with open(os.path.join(OUTPUT_DIR, "summary.csv"), "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
print("%-12s %7s %9s %9s %9s %9s" % ("pair", "EF", "disp RMS", "RMS 10um", "RMS 20um", "RMS 40um"))
for r in rows:
    print("%-12s %7.3f %9.3f %9.3f %9.3f %9.3f" % (r["pair"], r["expansion_factor"], r["displacement_rms_um"], r["rms_10um"], r["rms_20um"], r["rms_40um"]))
print("\nExpansion factor %.3f +- %.3f (mean +- SD, n = %d); results in %s"
      % (efs.mean(), efs.std(ddof=1) if len(efs) > 1 else 0, len(efs), OUTPUT_DIR))

# %% [11] Fiji-ready TIFFs (calibrated in pre-expansion um, so scale bars are correct in Fiji) ==============
def lut(r, g, b):
    ramp, z = np.arange(256, dtype=np.uint8), np.zeros(256, np.uint8)
    return np.stack([ramp if r else z, ramp if g else z, ramp if b else z])

def save_tif(path, arr, px, labels=None, luts=None, rgb=False):
    md = {"unit": "micron"}
    if not rgb:
        md.update(axes="CYX" if arr.ndim == 3 else "YX", mode="composite" if arr.ndim == 3 else "grayscale")
        if labels: md["Labels"] = labels
        if luts: md["LUTs"] = luts
    tifffile.imwrite(path, arr, imagej=True, resolution=(1 / px, 1 / px), metadata=md, photometric="rgb" if rgb else None)

def to8(a):
    return (norm(a) * 255).astype(np.uint8)

for name, st in S.items():
    fd = os.path.join(st["dir"], "fiji"); os.makedirs(fd, exist_ok=True); px = st["px"]
    pre = np.clip(st["pre_r"], 0, 65535).astype(np.uint16)
    sim, bs = (np.clip(st[k], 0, 65535).astype(np.uint16) for k in ("sim_all", "bs_all"))
    save_tif(os.path.join(fd, "01_unexpanded.tif"), pre, px, CHANNELS)
    save_tif(os.path.join(fd, "02_expanded_after_similarity.tif"), sim, px, CHANNELS)
    save_tif(os.path.join(fd, "03_expanded_after_bspline.tif"), bs, px, CHANNELS)
    for c, cn in enumerate(CHANNELS):
        save_tif(os.path.join(fd, "04_overlay_%s_unexp-magenta_exp-green.tif" % cn), np.stack([pre[c], bs[c]]), px,
                 ["unexpanded " + cn, "expanded " + cn], [lut(1, 0, 1), lut(0, 1, 0)])
    ov = np.dstack([to8(pre[REG]), to8(bs[REG]), to8(pre[REG])])
    save_tif(os.path.join(fd, "05_overlay_%s_RGB.tif" % CHANNELS[REG]), ov, px, rgb=True)
    dd = os.path.join(st["dir"], "6_deformation_field"); os.makedirs(dd, exist_ok=True)
    run([TRANSFORMIX_EXE, "-def", "all", "-out", dd, "-tp", st["tp_bs"]], os.path.join(dd, "transformix_stdout.txt"))
    field = read_mhd(os.path.join(dd, "deformationField"))
    mag = np.where(st["mask"], np.hypot(field[..., 0], field[..., 1]) * px, np.nan).astype(np.float32)
    save_tif(os.path.join(fd, "06_distortion_magnitude_um_32bit.tif"), mag, px)
    arr = ov.copy(); g, d = st["grid"], st["vec"]
    sel = ((g[:, 0] // GRID_STEP) % PLOT_EVERY == 0) & ((g[:, 1] // GRID_STEP) % PLOT_EVERY == 0)
    for (x, y), (dx, dy) in zip(g[sel], d[sel] / px * ARROW):
        x2, y2 = int(round(x + dx)), int(round(y + dy))
        for (a0, b0, a1, b1) in [(y, x, y2, x2)] + [(y2, x2, int(round(y2 - 0.3 * dy + s * 0.2 * dx)), int(round(x2 - 0.3 * dx - s * 0.2 * dy))) for s in (1, -1)]:
            rr, cc, v = line_aa(int(a0), int(b0), int(a1), int(b1))
            k = (rr >= 0) & (rr < arr.shape[0]) & (cc >= 0) & (cc < arr.shape[1])
            arr[rr[k], cc[k]] = (np.array([255, 255, 0]) * v[k, None] + arr[rr[k], cc[k]] * (1 - v[k, None])).astype(np.uint8)
    save_tif(os.path.join(fd, "07_vector_arrows_x%d_RGB.tif" % ARROW), arr, px, rgb=True)
    print("%s: Fiji TIFFs in %s (pixel %.4f um)" % (name, fd, px))
