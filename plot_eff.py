"""
Fig. 1: LZ ROI nuclear-recoil efficiency versus (a) true and (b) reconstructed recoil energy.

(a)  LZ Fig. S2 (digitised)                       inputs/lz_figS2_ws_efficiency.csv
     NEST EFT2024                                 response.roi_eff_nest()  (mono runs + flat sample)
     NEST EFT2024 yields + WS2024 widths          data/nest_mono_EFT2024y_WS2024w.npz (sim_mono.py --widths WS2024),
                                                  below 100 keV the coarse scan of sim_scan.py
(b)  NEST EFT2024 versus E_rec                    response.erec_passfrac()
All NEST curves are multiplied by the 96% analysis-cut plateau.

Usage: python plot_eff.py   -> figures/fig_eff.pdf, .png; prints the 50% points and 80->20% edges.
"""
import os

import numpy as np
import matplotlib.pyplot as plt

import config as C
import rate
import response
from style import BLUE, ORANGE

# ------------------------------------------------------------------ curves
eps_nest, _ = response.roi_eff_nest()
lz = response.load_lz_curve()

# EFT2024 yields + WS2024 widths: mono runs from 100 keV, the coarse scan below
mix = np.load(C.mono_file("WS2024"))
low = np.genfromtxt(C.SCAN_FILE, delimiter=",", names=True, skip_header=1, dtype=None, encoding=None)
below = low["E_keV"] < mix["E"][0]
mix_E = np.r_[low["E_keV"][below].astype(float), mix["E"]]
mix_eff = C.PLATEAU * np.r_[low["ws"][below].astype(float), mix["n_ws"] / mix["N"]]

rec = response.erec_passfrac()
m = rec["n_seen"] > 0
rec_E, rec_eff = rec["E_rec"][m], C.PLATEAU * rec["n_roi"][m] / rec["n_seen"][m]

# ------------------------------------------------------------------ figure
fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.4), sharey=True)
fig.subplots_adjust(left=0.075, right=0.985, bottom=0.16, top=0.96, wspace=0.06)
ax[0].plot(lz[:, 0], lz[:, 1], "k--", lw=1.6, label="LZ Fig. S2", zorder=4)
for a in ax:
    a.axvline(C.EVT_E, color="0.5", ls=":", lw=1.2)              # the event's reconstructed energy
    a.set_xlim(0, 450)
    a.set_ylim(0, 1.08)
ax[0].plot(rate.ETRUE, eps_nest, color=BLUE, lw=2.2, label="NEST EFT2024")
ax[0].plot(mix_E, mix_eff, color=ORANGE, lw=1.8, ls="-.", label="EFT2024 yields + WS2024 widths")
ax[0].set_xlabel(r"True recoil energy $E_R$ [keV]")
ax[0].set_ylabel("LZ ROI NR efficiency")
ax[0].legend(loc="lower left", frameon=False)
ax[0].text(0.97, 0.94, "(a)", transform=ax[0].transAxes, ha="right", va="top")

ax[1].plot(rec_E, rec_eff, color=BLUE, lw=2.2, label="NEST EFT2024")
ax[1].set_xlabel(r"Reconstructed energy $E_{\rm rec}$ [keV]")
ax[1].legend(loc="lower left", frameon=False)
ax[1].text(0.97, 0.94, "(b)", transform=ax[1].transAxes, ha="right", va="top")
os.makedirs(C.FIGS, exist_ok=True)
fig.savefig(os.path.join(C.FIGS, "fig_eff.pdf"))
fig.savefig(os.path.join(C.FIGS, "fig_eff.png"), dpi=150)


# ------------------------------------------------------------------ numbers for the text
def edge(x, y, lo=150):
    """50%, 80% and 20% points (of the curve's maximum above lo keV) on the falling edge."""
    s = x > lo
    return [np.interp(-f * y[s].max(), -y[s], x[s]) for f in (0.5, 0.8, 0.2)]


print(f"LZ230616: E_rec = {rec['erec_event']:.1f} keV (LZ: 248)")
for name, x, y in (("NEST true", rate.ETRUE, eps_nest), ("LZ Fig. S2", lz[:, 0], lz[:, 1]),
                   ("mixed true", mix_E, mix_eff), ("NEST rec", rec_E, rec_eff)):
    e50, e80, e20 = edge(x, y)
    print(f"{name:11s}: 50% at {e50:6.1f} keV, 80->20% {e80:6.1f}-{e20:6.1f} keV (width {e20 - e80:5.1f})")
print("wrote figures/fig_eff.pdf")
