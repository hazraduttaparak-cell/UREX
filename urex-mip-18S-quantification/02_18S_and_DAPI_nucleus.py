import os
import time
from pathlib import Path
import numpy as np
import pandas as pd
import tifffile as tf
import matplotlib.pyplot as plt

from scipy import ndimage as ndi
from skimage import filters, morphology, segmentation, measure


def process_batch_mips(input_folder, output_folder, min_nucleus_area=500):
    """
    Batch processes all MIP TIFF files in a folder:
    - Ch 2 (18S): Multi-Otsu segmentation & Integrated Intensity
    - Ch 3 (DAPI): Single Nucleus Segmentation & Perimeter Measurement
    - Saves visualization plots and exports consolidated CSV.
    """
    in_dir = Path(input_folder)
    out_dir = Path(output_folder)
    out_dir.mkdir(parents=True, exist_ok=True)

    tif_files = sorted(list(in_dir.glob("*.tif")) + list(in_dir.glob("*.tiff")))
    if not tif_files:
        print(f"No TIFF files found in directory: {in_dir}")
        return

    print(f"Found {len(tif_files)} TIFF file(s) to process.\n")

    r18s_results = []
    nucleus_results = []

    for idx, tif_path in enumerate(tif_files, 1):
        print(f"[{idx}/{len(tif_files)}] Processing: {tif_path.name}")
        img = tf.imread(str(tif_path))

        # Ensure correct channel alignment (C, Y, X)
        if img.ndim == 3:
            if img.shape[0] > img.shape[2]:  # If shape is (Y, X, C)
                img = np.moveaxis(img, -1, 0)
        elif img.ndim == 4:  # If shape is (T, C, Y, X)
            img = img[0]
        else:
            print(f"  Skipping {tif_path.name}: Unsupported image dimensions {img.shape}")
            continue

        if img.shape[0] < 3:
            print(f"  Skipping {tif_path.name}: Image has fewer than 3 channels ({img.shape[0]} found)")
            continue

        # Extract Channels
        ch_18s = img[1]    # Channel 2: 18S
        ch_dapi = img[2]   # Channel 3: DAPI (Nucleus)

        # ---------------------------------------------------------
        # 1. Multi-Otsu Segmentation for Ch 2 (18S)
        # ---------------------------------------------------------
        thresholds_18s = filters.threshold_multiotsu(ch_18s, classes=3)
        mask_18s = ch_18s >= thresholds_18s[1]        # Highest intensity class
        integrated_intensity_18s = float(np.sum(ch_18s[mask_18s]))

        r18s_results.append({
            'Image_Name': tif_path.name,
            '18S_Integrated_Intensity': integrated_intensity_18s,
            '18S_Threshold_Low': round(thresholds_18s[0], 2),
            '18S_Threshold_High': round(thresholds_18s[1], 2)
        })

        # ---------------------------------------------------------
        # 2. Direct Thresholding Segmentation for Ch 3 (DAPI Nucleus)
        # ---------------------------------------------------------
        dapi_norm = (ch_dapi - ch_dapi.min()) / (ch_dapi.max() - ch_dapi.min() + 1e-8)
        smoothed_dapi = filters.gaussian(dapi_norm, sigma=2.0)
        thresh_dapi = filters.threshold_otsu(smoothed_dapi)
        binary_dapi = smoothed_dapi > thresh_dapi

        # Fill holes & filter background noise
        binary_filled = morphology.remove_small_holes(binary_dapi, area_threshold=500)
        binary_clean = morphology.remove_small_objects(binary_filled, min_size=min_nucleus_area)

        # Connected component labeling (keeps intact single nucleus)
        labels_dapi, num_nuclei = ndi.label(binary_clean)
        props = measure.regionprops(labels_dapi, intensity_image=ch_dapi)

        # Record nuclear perimeter and properties
        for prop in props:
            nucleus_results.append({
                'Image_Name': tif_path.name,
                'Nucleus_ID': prop.label,
                'Centroid_Y': round(prop.centroid[0], 2),
                'Centroid_X': round(prop.centroid[1], 2),
                'Nuclear_Area_px2': prop.area,
                'Nuclear_Perimeter_px': round(prop.perimeter, 2),  # Crofton Perimeter
                'Mean_DAPI_Intensity': round(prop.mean_intensity, 2)
            })

        # ---------------------------------------------------------
        # 3. Visualization & Quality Control Plot
        # ---------------------------------------------------------
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))

        # Row 1: Original Images
        axes[0, 0].imshow(ch_18s, cmap='viridis')
        axes[0, 0].set_title("Ch 2: 18S (Original)", fontsize=11)
        axes[0, 0].axis('off')

        axes[0, 1].imshow(ch_dapi, cmap='gray')
        axes[0, 1].set_title("Ch 3: DAPI (Original)", fontsize=11)
        axes[0, 1].axis('off')

        # Row 2: Segmented Masks / Overlays
        axes[1, 0].imshow(mask_18s, cmap='gray')
        axes[1, 0].set_title(f"18S Multi-Otsu\nInt. Int: {integrated_intensity_18s:.2e}", fontsize=10)
        axes[1, 0].axis('off')

        # DAPI Boundary Overlay
        boundaries = segmentation.find_boundaries(labels_dapi, mode='inner')
        overlay_dapi = np.dstack([dapi_norm, dapi_norm, dapi_norm])
        overlay_dapi[boundaries] = [1, 0, 0]  # Red border

        axes[1, 1].imshow(overlay_dapi)
        axes[1, 1].set_title(f"Nucleus Segmentation (N={num_nuclei})", fontsize=10)
        axes[1, 1].axis('off')

        plt.suptitle(f"MIP Segmentation Summary: {tif_path.name}", fontsize=14, weight='bold')
        plt.tight_layout()

        # Save individual comparison image
        fig_out_path = out_dir / f"{tif_path.stem}_segmentation.png"
        plt.savefig(fig_out_path, dpi=200, bbox_inches='tight')
        plt.close(fig)

    # ---------------------------------------------------------
    # 4. Construct Structured CSV File
    # ---------------------------------------------------------
    df_18s = pd.DataFrame(r18s_results)
    df_nucleus = pd.DataFrame(nucleus_results)

    csv_path = out_dir / "Consolidated_MIP_Analysis_Results.csv"

    # Save to CSV safely (handling permission locks)
    try:
        with open(csv_path, 'w', encoding='utf-8') as f:
            f.write("# === CHANNEL 2: 18S INTEGRATED INTENSITY ===\n")
            df_18s.to_csv(f, index=False)
            f.write("\n# === CHANNEL 3: NUCLEAR PERIMETER & MORPHOMETRICS ===\n")
            df_nucleus.to_csv(f, index=False)
        print(f"\nSuccessfully saved consolidated results to:\n  {csv_path}")

    except PermissionError:
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        alt_csv_path = out_dir / f"Consolidated_MIP_Analysis_Results_{timestamp}.csv"
        with open(alt_csv_path, 'w', encoding='utf-8') as f:
            f.write("# === CHANNEL 2: 18S INTEGRATED INTENSITY ===\n")
            df_18s.to_csv(f, index=False)
            f.write("\n# === CHANNEL 3: NUCLEAR PERIMETER & MORPHOMETRICS ===\n")
            df_nucleus.to_csv(f, index=False)
        print(f"\nWARNING: Default CSV was open in Excel. Saved to alternate path:\n  {alt_csv_path}")


if __name__ == "__main__":
    # --- CONFIGURE YOUR PATHS HERE ---
    INPUT_MIP_FOLDER = r"path/to/input_mips"
    OUTPUT_FOLDER = r"path/to/output_results"

    # Adjust min_nucleus_area if needed to filter small background spots
    process_batch_mips(INPUT_MIP_FOLDER, OUTPUT_FOLDER, min_nucleus_area=1000)