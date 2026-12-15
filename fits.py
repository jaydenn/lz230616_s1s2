"""
Figs. 3 and 4 and Table II: endothermic inelastic-DM fits to LZ230616 (ROI only) under three detector treatments.

    (i)   NEST S1-S2     expected counts with NEST's ROI efficiency eps_NEST(E_true); the event enters through NEST's
                         density at its measured (S1c, S2c), p(x_ev | E_true), from the raw mono-energetic MC.
    (ii)  LZ NR curve    LZ's published efficiency eps_LZ(E_true); event term eps_LZ(E) G(248 keV | E, 9.3% E).
    (iii) NEST NR curve  as (ii) with eps_NEST(E_true).

Likelihood: one event, zero background, cross section profiled analytically. For an extended likelihood with
expected count s A and event density s B (s the cross section scale), maximising over s gives
    ln L(m, delta) = ln B - ln A + const,   A = sum_E eps(E) dR/dE dE,   B = sum_E p_ev(E) dR/dE dE.
TS = 2 (ln L_max - ln L); 68% / 95% CL in (m, delta) at TS = 2.30 / 6.18; the 1D mass range uses TS = 1 / 3.84.

Usage: python fits.py   -> figures/fig_kernel.pdf (Fig. 3), figures/fig_fits.pdf (Fig. 4), data/fits_endo.npz,
                           data/lz_roi_nest_EFT2024.csv (efficiency and event density released with the note);
                           prints Table II.
"""
import os

import numpy as np
import matplotlib.pyplot as plt

import config as C
import rate
import response
from style import BLUE, ORANGE

# ------------------------------------------------------------------ the three treatments on the true-energy grid
eps_nest, p_evt = response.roi_eff_nest()
eps_lz = response.lz_eff()
G = response.gauss_at(C.EVT_E)

AN = {"full": "NEST S1–S2", "lz": "LZ NR curve", "nest": "NEST NR curve"}
CNT = {"full": eps_nest, "lz": eps_lz, "nest": eps_nest}                       # A = sum(CNT * R)
EVT = {"full": C.PLATEAU * p_evt, "lz": G * eps_lz, "nest": G * eps_nest}       # B = sum(EVT * R)
COL = {"full": BLUE, "lz": "k", "nest": ORANGE}

# ------------------------------------------------------------------ scan over (m_chi, delta)
mGrid = 10 ** np.linspace(1, 5, 161)                  # 10 GeV - 100 TeV
dGrid = np.arange(0.0, 450.0 + 1e-9, 2.5)             # endothermic splitting [keV]
logL = {k: np.full((len(mGrid), len(dGrid)), -np.inf) for k in AN}
for a, m in enumerate(mGrid):
    for b, d in enumerate(dGrid):
        R = rate.dRdE(m, d)
        if not np.any(R > 0):                         # kinematically forbidden
            continue
        for k in AN:
            A, B = np.sum(CNT[k] * R), np.sum(EVT[k] * R)
            if A > 0 and B > 0:
                logL[k][a, b] = np.log(B) - np.log(A)
TS = {k: 2 * (np.max(v) - v) for k, v in logL.items()}
ja = np.argmin(np.abs(mGrid - 1000.0))                # the 1 TeV row


def summary(k):
    """Best fit, the 1 TeV profile (best delta, 68% range), TS of the benchmark (1 TeV, 350 keV), mass ranges."""
    ts = TS[k]
    a, b = np.unravel_index(np.argmin(ts), ts.shape)
    row = ts[ja]
    prof_m = ts.min(axis=1)
    return dict(m=mGrid[a], d=dGrid[b], ts_bench=ts[ja, np.argmin(np.abs(dGrid - 350.0))],
                d_best_1TeV=dGrid[np.argmin(row)],
                d68_1TeV=(dGrid[row <= 2.30].min(), dGrid[row <= 2.30].max()),
                d95_1TeV=(dGrid[row <= 6.18].min(), dGrid[row <= 6.18].max()),
                m68=(mGrid[prof_m <= 1.0].min(), mGrid[prof_m <= 1.0].max()),
                m95=(mGrid[prof_m <= 3.84].min(), mGrid[prof_m <= 3.84].max()))


print("analysis         best m [GeV]  best delta  TS(1 TeV, 350) | 1 TeV: best delta  68% range  95% range"
      " | 68% / 95% mass range (1 dof) [GeV]")
for k in AN:
    s = summary(k)
    print(f"{AN[k]:16s} {s['m']:10.0f} {s['d']:10.1f} {s['ts_bench']:12.2f}     |"
          f" {s['d_best_1TeV']:8.1f}  {s['d68_1TeV'][0]:.1f}-{s['d68_1TeV'][1]:.1f}"
          f"  {s['d95_1TeV'][0]:.1f}-{s['d95_1TeV'][1]:.1f}"
          f" | {s['m68'][0]:.0f}-{s['m68'][1]:.0f} / {s['m95'][0]:.0f}-{s['m95'][1]:.0f}")

# where each treatment puts its weight in true energy (Fig. 3)
for k in AN:
    w = EVT[k] / EVT[k].max()
    print(f"{AN[k]:16s} event weight relative to its peak: 280 keV {np.interp(280, rate.ETRUE, w):.3f}, "
          f"300 keV {np.interp(300, rate.ETRUE, w):.3f}, 330 keV {np.interp(330, rate.ETRUE, w):.4f}; "
          f"peak at {rate.ETRUE[np.argmax(w)]:.1f} keV")

np.savez(os.path.join(C.DATA, "fits_endo.npz"), mGrid=mGrid, dGrid=dGrid, **{f"TS_{k}": v for k, v in TS.items()})
# the two functions a reinterpretation needs
np.savetxt(os.path.join(C.DATA, "lz_roi_nest_EFT2024.csv"),
           np.c_[rate.ETRUE, eps_nest, C.PLATEAU * p_evt], delimiter=",", fmt="%.6g",
           header="E_true_keV, ROI efficiency (NEST EFT2024 x 0.96), 0.96 x p(S1c=540.1 phd, log10 S2c=3.967 | E_true)"
                  " [1/(phd decade)]  -- expected events = exposure * sum eff * dR/dE * dE; event term = sum p * dR/dE * dE")

# ------------------------------------------------------------------ Fig. 3: what each analysis weighs
os.makedirs(C.FIGS, exist_ok=True)
fig, ax = plt.subplots(figsize=(6.6, 4.6))
fig.subplots_adjust(left=0.13, right=0.97, bottom=0.14, top=0.97)
for k in AN:
    ax.plot(rate.ETRUE, EVT[k] / EVT[k].max(), color=COL[k], lw=2.0, label=AN[k])
ax.axvline(C.EVT_E, color="0.5", ls=":", lw=1.2)
ax.axvline(330, color="0.6", ls="-", lw=0.8)
ax.text(333, 0.95, "AmBe\nendpoint", fontsize=10, color="0.4", va="top")
ax.set_xlim(150, 400)
ax.set_ylim(0, 1.05)
ax.set_xlabel(r"True recoil energy $E_R$ [keV]")
ax.set_ylabel("Event weight (peak = 1)")
ax.legend(loc="upper right", frameon=False, fontsize=11.5, bbox_to_anchor=(0.97, 0.75))
fig.savefig(os.path.join(C.FIGS, "fig_kernel.pdf"))
fig.savefig(os.path.join(C.FIGS, "fig_kernel.png"), dpi=150)

# ------------------------------------------------------------------ Fig. 4: (m, delta) contours and the 1 TeV profile
fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.6))
fig.subplots_adjust(left=0.075, right=0.985, bottom=0.15, top=0.96, wspace=0.22)
X, Y = np.meshgrid(np.log10(mGrid), dGrid, indexing="ij")
for k in AN:
    ts = np.where(np.isfinite(TS[k]), TS[k], 1e3)
    ax[0].contour(X, Y, ts, levels=[2.30], colors=[COL[k]], linewidths=2.0)
    ax[0].contour(X, Y, ts, levels=[6.18], colors=[COL[k]], linewidths=1.2, linestyles="--")
    ax[0].plot([], [], color=COL[k], lw=2.0, label=AN[k])
    ax[1].plot(dGrid, np.minimum(TS[k][ja], 50), color=COL[k], lw=2.0, label=AN[k])
ax[0].plot(3.0, 350, marker="*", ms=13, mfc="gold", mec="k", ls="none", label=r"1 TeV, $\delta = 350$ keV")
ax[0].plot([], [], color="0.3", lw=2.0, label="68% CL")
ax[0].plot([], [], color="0.3", lw=1.2, ls="--", label="95% CL")
ax[0].set_xlabel(r"$\log_{10}(m_\chi / {\rm GeV})$")
ax[0].set_ylabel(r"$\delta$ [keV]")
ax[0].set_xlim(1, 5)
ax[0].set_ylim(150, 450)
ax[0].legend(loc="upper left", frameon=False, fontsize=10.5)
ax[1].axhline(2.30, color="0.6", lw=0.8)
ax[1].axhline(1.0, color="0.6", lw=0.8, ls=":")
ax[1].set_xlabel(r"$\delta$ [keV]  ($m_\chi = 1$ TeV)")
ax[1].set_ylabel(r"TS $= 2\Delta\ln\mathcal{L}$")
ax[1].set_xlim(150, 450)
ax[1].set_ylim(0, 12)
ax[1].legend(loc="upper left", frameon=False, fontsize=11)
fig.savefig(os.path.join(C.FIGS, "fig_fits.pdf"))
fig.savefig(os.path.join(C.FIGS, "fig_fits.png"), dpi=150)
print("wrote data/fits_endo.npz, data/lz_roi_nest_EFT2024.csv, figures/fig_kernel.pdf, figures/fig_fits.pdf")
