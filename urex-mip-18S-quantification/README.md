# Maximum intensity projections and 18S quantification

Three Python scripts for confocal data from Leica `.lif` files.

| Script | What it does |
|---|---|
| `01_lif_to_mip.py` | Reads every series of a `.lif` file and saves the maximum intensity projection (MIP) along z for every channel as an ImageJ/Fiji TIFF. |
| `02_18S_and_DAPI_nucleus.py` | For every MIP in a folder: segments the 18S signal with a multi-Otsu threshold and measures its integrated intensity, and segments the nucleus from the DAPI channel and measures its area, perimeter, position and mean DAPI intensity. Saves a quality-control figure per image and one CSV file with all results. |
| `03_18S_and_autofluorescence.py` | For every MIP in a folder: segments the 18S signal and the autofluorescence with a multi-Otsu threshold and measures the integrated intensity of each. Saves a quality-control figure per image and one CSV file with all results. |

## Requirements

```bash
pip install -r requirements.txt
```

## Run

Set the input and output paths at the bottom of each script, then:

```bash
python 01_lif_to_mip.py
python 02_18S_and_DAPI_nucleus.py
python 03_18S_and_autofluorescence.py
```

Script 01 makes the MIPs that scripts 02 and 03 use.
