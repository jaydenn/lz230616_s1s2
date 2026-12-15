"""
How inputs/lz_figS2_ws_efficiency.csv was made: LZ's ROI NR efficiency (black "+ ROI" curve of Fig. S2 of
arXiv:2609.02823, page 14 of the PDF), read from the figure's vector paths rather than by eye.

The paths were dumped with Mathematica, Import["<paper>.pdf", {"PageGraphics", 14}], to a JSON list of primitives
{"i": index, "pts": [[x, y], ...], ...} in PDF points. Primitive 128 is the main-panel curve, 249 the curve in the
high-energy inset. The axis calibration comes from the figure's own grid lines (PDF points):
    main panel : x = 206.13 + E / 50 keV * 36.584,          y = 588.48 + eff / 0.2 * 28.17
    inset      : x = 243.44 + (E - 250 keV) / 10 keV * 22.83, y = 604.68 + eff / 0.25 * 14.573
Check: the inset's dashed 50% marker at x = 288.80 maps to 269.87 keV (LZ quotes 269.9 keV).

The CSV is included in the repository, so this script is only needed to redo the digitisation.
Usage: python digitize_lz_figS2.py <page14_paths.json>   -> inputs/lz_figS2_ws_efficiency.csv
"""
import json
import sys

import numpy as np

import config as C

P = {p["i"]: p for p in json.load(open(sys.argv[1]))}


def calib(i, x0, dx_per_unit, e0, y0, dy_per_unit):
    """Convert primitive i from PDF points to (energy [keV], efficiency), sorted in energy."""
    pts = np.array(P[i]["pts"], float)
    E = e0 + (pts[:, 0] - x0) / dx_per_unit
    eff = (pts[:, 1] - y0) / dy_per_unit
    o = np.argsort(E)
    return E[o], eff[o]


# main panel: grid lines at x = 206.13 (0 keV) ... 425.63 (300 keV); y = 588.48 (0) ... 729.34 (1)
Em, fm = calib(128, 206.126, (425.630 - 206.126) / 300.0, 0.0, 588.484, (729.344 - 588.484) / 1.0)
# inset: x = 243.44 (250 keV) ... 357.59 (300 keV); y = 604.68 (0) ... 662.97 (1)
Ei, fi = calib(249, 243.44, (357.59 - 243.44) / 50.0, 250.0, 604.683, (662.971 - 604.683) / 1.0)

print(f"inset 50% crossing: {np.interp(0.5, fi[::-1], Ei[::-1]):.1f} keV (LZ: 269.9)")
print(f"main-panel plateau at 150 keV: {np.interp(150, Em, fm):.3f}")

# the inset (finer) above 240 keV, the main panel below; efficiencies clipped at 0; duplicate energies removed
E = np.concatenate([Em[Em < 240.0], Ei[(Ei >= 240.0) & (Ei <= 334.0)]])
f = np.clip(np.concatenate([fm[Em < 240.0], fi[(Ei >= 240.0) & (Ei <= 334.0)]]), 0, None)
o = np.argsort(E)
E, f = E[o], f[o]
_, u = np.unique(np.round(E, 3), return_index=True)
E, f = E[u], f[u]

with open(C.LZ_EFF_CSV, "w") as fh:
    fh.write("# LZ arXiv:2609.02823 Fig. S2, black curve (+ ROI), digitised from the PDF vector paths\n")
    fh.write("E_keV,efficiency\n")
    for a, b in zip(E, f):
        fh.write(f"{a:.3f},{b:.5f}\n")
print("wrote", C.LZ_EFF_CSV, len(E), "points")
