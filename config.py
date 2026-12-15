"""
Shared settings: folder layout, the LZ selection regions, the event LZ230616, and the analysis-cut plateau.

Only numbers live here (no nestpy), so the analysis and plotting scripts run without NEST installed.
"""
import os

import numpy as np

# ------------------------------------------------------------------ folder layout
HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")              # simulation outputs, caches and analysis logs
FIGS = os.path.join(HERE, "figures")           # figures of the note
INPUTS = os.path.join(HERE, "inputs")          # external inputs (LZ's efficiency curve, digitised)
FLAT_DIR = os.path.join(DATA, "flat_events")   # 10^7 flat-spectrum NEST events in 20 files (sim_flat.py)

LZ_EFF_CSV = os.path.join(INPUTS, "lz_figS2_ws_efficiency.csv")


def mono_file(widths="EFT2024"):
    """Output of sim_mono.py: EFT2024 yields with the EFT2024 (default) or the WS2024 width parameters."""
    return os.path.join(DATA, "nest_mono_EFT2024.npz" if widths == "EFT2024" else "nest_mono_EFT2024y_WS2024w.npz")


SCAN_FILE = os.path.join(DATA, "nest_scan_EFT2024y_WS2024w.csv")   # output of sim_scan.py

# ------------------------------------------------------------------ the event (LZ, arXiv:2609.02823)
EVT_S1C = 540.1          # S1c [phd]
EVT_S2C = 9268.0         # S2c [phd]
EVT_E = 248.0            # LZ's reconstructed energy [keV]
EVT_RES = 0.093          # LZ's quoted energy resolution, 23 keV / 248 keV

# ------------------------------------------------------------------ selection
# NEST gives pass fractions of the S1-S2 cuts only. LZ's other analysis cuts are flat at 96% at these energies
# (the plateau of LZ's Fig. S2), so every NEST efficiency is multiplied by this.
PLATEAU = 0.96

S2RAW_MIN = 645.0                         # raw (uncorrected) S2 threshold [phd]
#        S1c lo, S1c hi [phd], log10 S2c lo, log10 S2c hi
ROI = (3.0, 600.0, 2.75, 4.15)            # the WIMP-search region of interest
SIDEBAND = (800.0, 1700.0, 2.75, 4.30)    # LZ's high-energy sideband (only used in fits_rodd.py)


def detected(S1c, S2c, S2raw):
    """Events with a valid S1 and S2 above the raw S2 threshold. NEST flags failed pulses with negative areas."""
    return (S1c > 0) & (S2c > 0) & (np.abs(S2raw) >= S2RAW_MIN)


def log10_s2(S2c):
    """log10 S2c, safe for the negative (failed) entries, which are removed by detected() anyway."""
    return np.log10(np.clip(np.abs(S2c), 1e-3, None))


def in_region(S1c, S2c, S2raw, region=ROI):
    """Mask of detected events inside a box in (S1c, log10 S2c), e.g. ROI or SIDEBAND."""
    s1lo, s1hi, l2lo, l2hi = region
    l2 = log10_s2(S2c)
    return detected(S1c, S2c, S2raw) & (S1c > s1lo) & (S1c < s1hi) & (l2 > l2lo) & (l2 < l2hi)
