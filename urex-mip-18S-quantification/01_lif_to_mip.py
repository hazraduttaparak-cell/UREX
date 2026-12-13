import os
from pathlib import Path
import numpy as np
import tifffile as tf
from readlif.reader import LifFile

def process_lif_mip(lif_file_path, output_dir):
    """
    Reads a Leica .lif file, computes Maximum Intensity Projections (MIP)
    along the Z-axis for all series and channels, and saves them as TIF files.
    """
    lif_path = Path(lif_file_path)
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    
    # Load the LIF file
    new_lif = LifFile(str(lif_path))
    
    print(f"Found {new_lif.num_images} series in '{lif_path.name}'.")
    
    # Iterate through all series/images in the LIF file
    for img in new_lif.get_iter_image():
        series_name = img.name.replace('/', '_').replace('\\', '_')
        print(f"\nProcessing Series: {img.name}")
        print(f"  Dimensions: X={img.dims.x}, Y={img.dims.y}, Z={img.nz}, Channels={img.channels}, T={img.nt}")
        
        # Read frame data into a NumPy array
        # Shape: (T, Z, C, Y, X)
        n_t, n_z, n_c = img.nt, img.nz, img.channels
        img_data = np.zeros((n_t, n_z, n_c, img.dims.y, img.dims.x), dtype=np.uint8)
        
        for t in range(n_t):
            for z in range(n_z):
                for c in range(n_c):
                    # readlif returns PIL Image objects; convert to numpy array
                    plane = np.array(img.get_frame(z=z, t=t, c=c))
                    img_data[t, z, c] = plane

        # Determine dtype based on pixel bit-depth if needed
        # (readlif default uint8/16 handles PIL frames smoothly)
        if img.info.get('bit_depth', [8])[0] > 8:
            img_data = img_data.astype(np.uint16)

        # Calculate Maximum Intensity Projection (MIP) along the Z-axis (axis=1)
        mip_data = np.max(img_data, axis=1)  # New shape: (T, C, Y, X)
        
        # Squeeze dimensions if single timepoint or single channel
        mip_data = mip_data.squeeze()
        
        # Construct output file path
        out_filename = out_path / f"{lif_path.stem}_{series_name}_MIP.tif"
        
        # Save as multi-channel / time-series OME-TIFF or standard TIFF
        tf.imwrite(
            out_filename,
            mip_data,
            imagej=True,  # Compatible with ImageJ / Fiji
            metadata={'axes': get_imagej_axes(mip_data.shape, n_t, n_c)}
        )
        print(f"  Saved MIP to: {out_filename}")

def get_imagej_axes(shape, n_t, n_c):
    """Helper function to format ImageJ metadata axes string correctly."""
    if len(shape) == 2:
        return 'YX'
    elif len(shape) == 3:
        return 'CYX' if n_c > 1 else 'TYX'
    elif len(shape) == 4:
        return 'TCYX'
    return 'YX'


if __name__ == "__main__":
    # --- CONFIGURE YOUR PATHS HERE ---
    LIF_FILE_PATH = r"path/to/input_file.lif"
    OUTPUT_DIRECTORY = r"path/to/output_mips"
    process_lif_mip(LIF_FILE_PATH, OUTPUT_DIRECTORY)