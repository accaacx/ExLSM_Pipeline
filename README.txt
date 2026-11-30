ExLLSM_Pipeline - DL1_adPN boutons and Brp, from light-sheet images to statistics
================================================================================

Setup (once)
------------
In "Anaconda Prompt", in this folder:
    conda env create -f environment.yml
    conda activate exllsm
In VS Code: Ctrl+Shift+P > "Python: Select Interpreter" > exllsm.
Run every script with the environment active:  python <script>.py

Settings
--------
Every script reads its settings from the JSON file with the same name next to
it (1_Stitch_MIP_Crop uses stitch.json / mip.json / crop.json, see below).
If a JSON file is missing, running the script creates it with default values.
Paths use forward slashes: "F:/Cropped". JSON files are not tracked by Git, so
your folders never show up as changes.


1_Stitch_MIP_Crop        ExLLSM_tiles.py
-----------------------------------------
One script, three jobs; keep one settings file per job and run
    python ExLLSM_tiles.py mip.json       projection to find the regions
    python ExLLSM_tiles.py crop.json      cut the regions (3-D TIFF per ROI and channel)
    python ExLLSM_tiles.py stitch.json    full stitched stack (only if wanted)
SOURCE in the JSON says how the images are stored:
    "individual_tiles"  one folder per sample, one CZI per tile   (current ZEN export)
    "multitile_czi"     one CZI per sample with all tiles inside (older export)
    "stitched_czi"      one CZI per sample stitched by ZEN
    "python_stitched"   folders of stitched slices
Cropping from tiles reads only the tiles that overlap each ROI and blends them
exactly as stitching does (identical to stitch-then-crop), so stitched copies
need not be stored. The ROI Excel (Folder_Identifier, ROI_Name, X, Y, Width,
Height, Z) may also hold the tile grid (Tile_Columns, Tile_Rows, optional
Stitch_Z); otherwise the stitching Excel (TILE_EXCEL) is used.
mip.json: MIP_CHANNEL ("ch0" = GFP). crop.json: CHANNELS {"ch0": "6XGFP", "ch1": "nc82"}.
Keep the names 6XGFP / nc82 - the later steps look for them.

2_Soma_Segmentation      expansion rate from somas before / after expansion
-------------------------------------------------------------------------
predict_soma_rf.py     segments somas, expansion rate per soma
review_soma_masks.py   check / correct masks in napari
train_soma_rf.py, clean_masks.py, generate_soma_counts.py: training and helpers
Per-sample expansion rate = mean over the sample's somas (see
expansion_rates.csv in the Expansion_Rate folders for the current datasets).

3_Bouton_Neuron_Segmentation    whole DL1 neuron + individual boutons
---------------------------------------------------------------------
predict_bouton_neuron.py   -> <name>_6XGFP_neuron.tif, <name>_6XGFP_boutons.tif
                              (set file_pattern "*_6XGFP.tif" when the nc82 crops
                              are in the same folder)
review_bouton_masks.py     review / correct neuron and bouton masks in napari, like the
                           soma review (Good / Needs fix / Save, review_log.csv);
                           saved edits also update the full-resolution masks
train_bouton_neuron.py     retrain after correcting / adding manual masks
The model (bouton_neuron_model.joblib) is stored with the data, not here.

4_Brp_Segmentation       Brp_Seg_SNR_Watershed_Batch.py
-------------------------------------------------------
Brp puncta -> <name>_nc82_SNR.tif. FILE_PATTERN "*_nc82.tif" picks the Brp crops.
N_CORES = CPU cores to use (results identical for any value).

5_Quantification
----------------
quantify_brp.py   every punctum: bouton / neurite / neuropil, volume, intensity
                  (raw and relative to the neuropil puncta of the same image),
                  shape, sub-peaks, signal concentration, depth in the neuron
                  -> all_puncta.csv, all_boutons.csv
brp_stats.py      fly = unit: superplots, fly-level tests, mixed models
                  (fly and bouton as random effects), percentile comparison
                  -> stats_results.xlsx + figures
trunk_boutons.py  calyx only: finds the DL1 axon trunk passing through each crop and flags the
                  boutons on it (swellings of the passing axon, not calyx boutons)
                  -> trunk_boutons.csv + Trunk_review/<name>_trunk.png (check these pictures)
                  Hand-drawn masks ("<name>_6XGFP - Labels.tif") have no neuron mask: the neuron is
                  then taken from the 4x-reduced GFP stack (CACHE_DIR, made from RAW_DIR if missing).
thesis_tables.py  the tables the thesis figures are drawn from:
                  thesis_boutons.csv / thesis_puncta.csv = all_boutons / bouton puncta + columns
                  on_trunk, trunk_checked, mask_scrap, brp_measures_excluded, group and
                  pre-expansion volumes (volume / expansion_rate^3). Exclusions are columns, not
                  deleted rows (see the script header for the rules used in the figures).
Order: quantify_brp.py -> trunk_boutons.py -> thesis_tables.py -> brp_stats.py / figures

Notes
-----
- quantify_brp keeps sizes in expanded units (give it an EXPANSION_TABLE to add
  original-scale columns); thesis_tables adds pre-expansion volumes and density.
- Brp punctum size is close to the optical resolution: prefer counts,
  intensities and within-image ratios for group comparisons.
- Many measures are tested: choose the main ones in advance.
