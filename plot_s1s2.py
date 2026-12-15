"""
Fig. 2: the NEST EFT2024 NR band in (S1c, log10 S2c), with the LZ ROI, LZ230616, the 68% / 95% regions of 248 keV
recoils, and the region beyond NEST's NR calibration (true energies above the AmBe endpoint, 330 keV).

Band: 4 of the 20 flat-spectrum files (2x10^6 events, E_true < 1000 keV). sorted() is lexicographic, so these are
ev_1, ev_10, ev_11 and ev_12; any four give the same picture.
248 keV contours and median markers: the mono-energetic runs (data/nest_mono_EFT2024.npz).

Usage: python plot_s1s2.py   -> figures/fig_s1s2.pdf, .png
"""
import os

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm, LinearSegmentedColormap
from matplotlib.patches import Rectangle

import config as C
import response
from style import BLUE, RED

E_CAL = 330.0                                     # NEST's NR calibration ends at the AmBe endpoint [keV]

# ------------------------------------------------------------------ flat-spectrum events for the band
et, s1, s2, s2r, *_ = response.load_flat_events(response.flat_files()[:4])
ok = C.detected(s1, s2, s2r) & (et < 1000)
et, s1, ls2 = et[ok], s1[ok], np.log10(s2[ok])

# ------------------------------------------------------------------ 248 keV recoils and per-energy medians
mono = np.load(C.mono_file("EFT2024"))
ev = mono["ev248"]                                # columns S1c, S2c, S2raw
okm = C.detected(ev[:, 0], ev[:, 1], ev[:, 2])
m1, m2 = ev[okm, 0], np.log10(ev[okm, 1])
E_m, pct = mono["E"], mono["pct"]                 # pct columns: S1c 16/50/84%, log10 S2c 16/50/84%
s1_cal = np.interp(E_CAL, E_m, pct[:, 1])         # median S1c at 330 keV

# band median and 10/90% in S1c slices
edges = np.linspace(0, 1100, 111)
mid = 0.5 * (edges[1:] + edges[:-1])
idx = np.digitize(s1, edges) - 1
q = np.array([np.percentile(ls2[idx == i], [10, 50, 90]) if np.sum(idx == i) > 50 else [np.nan] * 3
              for i in range(len(mid))])

# highest-density 68% / 95% regions of the 248 keV events
H, xe, ye = np.histogram2d(m1, m2, bins=[np.arange(300, 800, 5.0), np.arange(3.7, 4.25, 0.005)])
h = np.sort(H.ravel())[::-1]
c = np.cumsum(h) / h.sum()
lev = [h[np.searchsorted(c, p)] for p in (0.954, 0.683)]
X, Y = 0.5 * (xe[1:] + xe[:-1]), 0.5 * (ye[1:] + ye[:-1])

# ------------------------------------------------------------------ figure: full view (left), zoom (right)
fig, axs = plt.subplots(1, 2, figsize=(12.0, 4.9), gridspec_kw=dict(width_ratios=[1.15, 1]))
fig.subplots_adjust(left=0.07, right=0.985, bottom=0.14, top=0.97, wspace=0.2)
for j, ax in enumerate(axs):
    zoom = j == 1
    x0, x1, y0, y1 = (350, 850, 3.85, 4.15) if zoom else (0, 1100, 2.7, 4.5)
    ax.hist2d(s1, ls2, bins=[np.linspace(x0, x1, 151 if zoom else 221), np.linspace(y0, y1, 121)],
              cmap=LinearSegmentedColormap.from_list("lg", ["#ececec", "#8c8c8c"]), cmin=1, norm=LogNorm(),
              rasterized=True, zorder=1)
    ax.plot(mid, q[:, 1], "k-", lw=1.6, zorder=3, label="NEST NR band: median")
    ax.plot(mid, q[:, 0], "k--", lw=1.0, zorder=3, label="10%, 90%")
    ax.plot(mid, q[:, 2], "k--", lw=1.0, zorder=3)
    ax.axvspan(s1_cal, x1, color=RED, alpha=0.07, lw=0, zorder=0)
    ax.axvline(s1_cal, color=RED, lw=1.2, zorder=2)
    for E in ((100, 200, 300, 400, 500) if not zoom else (200, 220, 248, 270, 300, 330, 350)):
        i = np.argmin(np.abs(E_m - E))
        ax.plot(pct[i, 1], pct[i, 4], "o", ms=4.5, mfc="white", mec="k", mew=1.0, zorder=5)
        ax.annotate(f"{E}", (pct[i, 1], pct[i, 4]), xytext=(0, 7), textcoords="offset points", ha="center",
                    fontsize=10.5, color="0.15", zorder=8)
    ax.contour(X, Y, H.T, levels=lev, colors=[BLUE, BLUE], linewidths=[1.2, 2.0], linestyles=["--", "-"], zorder=6)
    s1lo, s1hi, l2lo, l2hi = C.ROI
    ax.add_patch(Rectangle((s1lo, l2lo), s1hi - s1lo, l2hi - l2lo, fill=False, ec="k", lw=2.0, zorder=4))
    ax.plot(C.EVT_S1C, np.log10(C.EVT_S2C), marker="*", ms=15, mfc="gold", mec="k", mew=1.0, ls="none", zorder=7,
            label="LZ230616")
    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)
    ax.set_xlabel("S1c [phd]")
axs[0].set_ylabel(r"$\log_{10}$(S2c / phd)")
axs[0].set_yticks([3.0, 3.5, 4.0, 4.5])
axs[0].text(20, 2.80, "LZ ROI", fontsize=12, zorder=4)
axs[0].text(s1_cal + 15, 4.45, "beyond NR\ncalibration\n" r"($E_R > 330$ keV)", color=RED, fontsize=11,
            va="top")
axs[1].text(590, 3.86, "ROI edge", fontsize=11, ha="right", zorder=4)
axs[0].plot([], [], "o", ms=4.5, mfc="white", mec="k", mew=1.0, ls="none", label=r"median at true $E_R$ [keV]")
axs[0].plot([], [], color=BLUE, lw=2.0, label=r"248 keV NRs: 68%")
axs[0].plot([], [], color=BLUE, lw=1.2, ls="--", label=r"248 keV NRs: 95%")
axs[0].legend(loc="lower right", frameon=True, framealpha=0.9, edgecolor="none", fontsize=11, labelspacing=0.3)
os.makedirs(C.FIGS, exist_ok=True)
fig.savefig(os.path.join(C.FIGS, "fig_s1s2.pdf"))
fig.savefig(os.path.join(C.FIGS, "fig_s1s2.png"), dpi=150)
print(f"median S1c at {E_CAL:.0f} keV: {s1_cal:.0f} phd; 248 keV median (S1c, log10 S2c) = "
      f"({np.median(m1):.0f}, {np.median(m2):.3f})")
print("wrote figures/fig_s1s2.pdf")
