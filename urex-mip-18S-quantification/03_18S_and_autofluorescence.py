import os
import time
from pathlib import Path
import numpy as np
import pandas as pd
import tifffile as tf
import matplotlib.pyplot as plt

from skimage import filters


def process_batch_mips(input_folder, output_folder):
    """
    Batch processes MIP TIFF files, focusing only on:
    - Ch 1 (18S): Multi-Otsu segmentation & Integrated Intensity
    - Ch 3 (Autofluorescence): Multi-Otsu segmentation & Integrated Intensity
    - Ch 2 is ignored.
    """
    in_dir = Path(input_folder)
    out_dir = Path(output_folder)
    out_dir.mkdir(parents=True, exist_ok=True)

    tif_files = sorted(list(in_dir.glob("*.tif")) + list(in_dir.glob("*.tiff")))
    if not tif_files:
        print(f"No TIFF files found in directory: {in_dir}")
        return

    print(f"Found {len(tif_files)} TIFF file(s) to process.\n")

    ch1_results = []
    ch3_results = []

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

        # Extract Target Channels (Ignore Channel 2 / index 1)
        ch_18s = img[0]   # Channel 1: 18S
        ch_auto = img[2]  # Channel 3: Autofluorescence

        # ---------------------------------------------------------
        # 1. Ch 1 (18S): Multi-Otsu & Integrated Intensity
        # ---------------------------------------------------------
        thresh_18s = filters.threshold_multiotsu(ch_18s, classes=3)
        mask_18s = ch_18s >= thresh_18s[1]
        int_int_18s = float(np.sum(ch_18s[mask_18s]))

        ch1_results.append({
            'Image_Name': tif_path.name,
            '18S_Integrated_Intensity': int_int_18s,
            '18S_Threshold_Low': round(thresh_18s[0], 2),
            '18S_Threshold_High': round(thresh_18s[1], 2)
        })

        # ---------------------------------------------------------
        # 2. Ch 3 (Autofluorescence): Multi-Otsu & Integrated Intensity
        # ---------------------------------------------------------
        thresh_auto = filters.threshold_multiotsu(ch_auto, classes=3)
        mask_auto = ch_auto >= thresh_auto[1]
        int_int_auto = float(np.sum(ch_auto[mask_auto]))

        ch3_results.append({
            'Image_Name': tif_path.name,
            'Autofluorescence_Integrated_Intensity': int_int_auto,
            'Autofluorescence_Threshold_Low': round(thresh_auto[0], 2),
            'Autofluorescence_Threshold_High': round(thresh_auto[1], 2)
        })

        # ---------------------------------------------------------
        # 3. Visualization & Quality Control Plot (2x2 Grid)
        # ---------------------------------------------------------
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))

        # Row 1: Original Images
        axes[0, 0].imshow(ch_18s, cmap='viridis')
        axes[0, 0].set_title("Ch 1: 18S (Original)", fontsize=11)
        axes[0, 0].axis('off')

        axes[0, 1].imshow(ch_auto, cmap='gray')
        axes[0, 1].set_title("Ch 3: Autofluorescence (Original)", fontsize=11)
        axes[0, 1].axis('off')

        # Row 2: Multi-Otsu Masks
        axes[1, 0].imshow(mask_18s, cmap='gray')
        axes[1, 0].set_title(f"18S Multi-Otsu\nInt. Int: {int_int_18s:.2e}", fontsize=10)
        axes[1, 0].axis('off')

        axes[1, 1].imshow(mask_auto, cmap='gray')
        axes[1, 1].set_title(f"Autofluorescence Multi-Otsu\nInt. Int: {int_int_auto:.2e}", fontsize=10)
        axes[1, 1].axis('off')

        plt.suptitle(f"MIP Analysis Summary: {tif_path.name}", fontsize=14, weight='bold')
        plt.tight_layout()

        # Save individual comparison image
        fig_out_path = out_dir / f"{tif_path.stem}_segmentation.png"
        plt.savefig(fig_out_path, dpi=200, bbox_inches='tight')
        plt.close(fig)

    # ---------------------------------------------------------
    # 4. Construct Structured CSV File
    # ---------------------------------------------------------
    df_ch1 = pd.DataFrame(ch1_results)
    df_ch3 = pd.DataFrame(ch3_results)

    csv_path = out_dir / "Consolidated_MIP_Results.csv"

    try:
        with open(csv_path, 'w', encoding='utf-8') as f:
            f.write("# === CHANNEL 1: 18S INTEGRATED INTENSITY ===\n")
            df_ch1.to_csv(f, index=False)
            f.write("\n# === CHANNEL 3: AUTOFLUORESCENCE INTEGRATED INTENSITY ===\n")
            df_ch3.to_csv(f, index=False)
        print(f"\nSuccessfully saved consolidated results to:\n  {csv_path}")

    except PermissionError:
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        alt_csv_path = out_dir / f"Consolidated_MIP_Results_{timestamp}.csv"
        with open(alt_csv_path, 'w', encoding='utf-8') as f:
            f.write("# === CHANNEL 1: 18S INTEGRATED INTENSITY ===\n")
            df_ch1.to_csv(f, index=False)
            f.write("\n# === CHANNEL 3: AUTOFLUORESCENCE INTEGRATED INTENSITY ===\n")
            df_ch3.to_csv(f, index=False)
        print(f"\nWARNING: Default CSV was open in Excel. Saved to alternate path:\n  {alt_csv_path}")


if __name__ == "__main__":
    # --- CONFIGURE YOUR PATHS HERE ---
    INPUT_MIP_FOLDER = r"path/to/input_mips"
    OUTPUT_FOLDER = r"path/to/output_results"

    process_batch_mips(INPUT_MIP_FOLDER, OUTPUT_FOLDER)