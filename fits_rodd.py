"""
Fig. 5 and Sec. V: the thermal Higgsino with its cross section FIXED, following Rodd, Safdi, Slatyer & Xu
(arXiv:2609.04175), with LZ's published ROI efficiency and with NEST's EFT2024 efficiencies (ROI and sideband).

Model: pure Higgsino, m_chi = 1.1 TeV, Z exchange (vector coupling) to each xenon isotope,
    sigma_A = sigma_n (mu_A / mu_n)^2 [N - (1 - 4 s_W^2) Z]^2,
with sigma_n = G_F^2 mu_n^2 / (2 pi) (Rodd et al. Eq. 2); the G_F^2 mu_n^2 / (8 pi) convention is also printed.
The halo and exposure are those of rate.py, except that the rate is averaged over the year with
    v_E(t) = 250.6 + 14.6 cos(2 pi (t - 2 June) / yr) km/s.
Close to the kinematic edge the rate depends very non-linearly on v_E, so this average differs noticeably from the
rate at the mean v_E; with it the script reproduces Rodd et al.'s numbers to ~1 keV.

As functions of delta it computes
    N_ROI = exposure * sum eps_ROI(E) dR/dE dE         (LZ Fig. S2, or NEST)
    N_SB  = exposure * sum eps_SB(E) dR/dE dE          (Rodd: unit acceptance for 350 < E_true < 590 keV; or NEST)
the delta where N_ROI = 1, the delta range that maps onto the Feldman-Cousins 68.27% interval for n = 1, b = 0, and
a fixed-cross-section likelihood with the event terms of fits.py: -2 ln L = 2 [N_ROI - ln(exposure * B)].

Usage: python fits_rodd.py   -> figures/fig_rodd.pdf, .png; prints the numbers quoted in Sec. V.
"""
import os

import numpy as np
import matplotlib.pyplot as plt

import config as C
import rate
import response
from style import BLUE, ORANGE, GREEN

M_CHI = 1100.0                        # GeV, thermal Higgsino
GF = 1.1663787e-5                     # Fermi constant [GeV^-2]
HBARC2 = 0.389379372e-27              # (hbar c)^2 [cm^2 GeV^2]
MN_NEUTRON = 0.93956542               # [GeV]
SW2 = 0.23122                         # sin^2 theta_W
XE_Z = 54
FC68 = (0.37, 2.75)                   # Feldman-Cousins 68.27% interval for n = 1, b = 0 (Table IV of FC)
SB_BOX = (350.0, 590.0)               # Rodd et al.'s sideband: unit acceptance over this true-energy range [keV]
V_SUN, V_ORB_PROJ = 250.6, 14.6       # [km/s] |v_sun| and Earth's orbital speed projected onto it
NT = 32                               # time samples over the year (live time taken as uniform)

Q2 = ((rate.XE_A - XE_Z) - (1 - 4 * SW2) * XE_Z) ** 2   # vector charge squared, per isotope


def sigma_n(m_chi, conv=2):
    """Higgsino-neutron cross section [cm^2]: conv=2 -> G_F^2 mu^2/(2 pi), conv=8 -> G_F^2 mu^2/(8 pi)."""
    mu = m_chi * MN_NEUTRON / (m_chi + MN_NEUTRON)
    return GF ** 2 * mu ** 2 / (conv * np.pi) * HBARC2


def dRdE_higgsino(m_chi, delta_kev, conv=2):
    """[events / kg / day / keV] on ETRUE at the current rate.VE: rate.dRdE with A^2 -> Q^2 and sigma_p -> sigma_n."""
    mu_n = m_chi * MN_NEUTRON / (m_chi + MN_NEUTRON)
    d, er = delta_kev / 1e6, rate.ETRUE / 1e6
    tot = 0.0
    for i, mn in enumerate(rate.M_N):
        mu = m_chi * mn / (m_chi + mn)
        vmin = rate.C * np.abs(mn * er / mu + d) / rate.SQRT2ME[i]
        tot = tot + rate.XE_FR[i] * mn * Q2[i] * rate.FF2[i] * rate.eta(vmin)
    return sigma_n(m_chi, conv) * rate.RHO * rate.C ** 2 / (2 * m_chi * mu_n ** 2 * rate.M_NMEAN) * tot \
        * rate.GEV_PER_KG / 1e6 * 86400.0


def dRdE_higgsino_annual(m_chi, delta_kev, conv=2):
    """Annual average of the rate, sampling v_E(t) at NT evenly spaced times (rate.VE is restored afterwards)."""
    ve0, out = rate.VE, 0.0
    try:
        for t in (np.arange(NT) + 0.5) / NT:
            rate.VE = (V_SUN + V_ORB_PROJ * np.cos(2 * np.pi * t)) * 1e5
            out = out + dRdE_higgsino(m_chi, delta_kev, conv) / NT
    finally:
        rate.VE = ve0
    return out


def crossing(x, y, level):
    """x where the decreasing curve y(x) first falls through level (log-linear interpolation)."""
    i = np.where((y[:-1] >= level) & (y[1:] < level))[0][0]
    ly = np.log(y[i:i + 2])
    return x[i] + (np.log(level) - ly[0]) * (x[i + 1] - x[i]) / (ly[1] - ly[0])


# ------------------------------------------------------------------ efficiencies and expected counts
eps_nest, p_evt = response.roi_eff_nest()
eps_lz = response.lz_eff()
eps_sb_nest = response.sideband_eff_nest()
eps_sb_box = ((rate.ETRUE > SB_BOX[0]) & (rate.ETRUE < SB_BOX[1])).astype(float)
G = response.gauss_at(C.EVT_E)
EXPO = rate.EXPOSURE_KGDAY * rate.DE                       # converts sum(eps * dR/dE) into events

dgrid = np.arange(300.0, 460.0 + 1e-9, 0.25)
R0 = np.array([dRdE_higgsino(M_CHI, d) for d in dgrid])           # rate at the mean v_E (as in fits.py)
R = np.array([dRdE_higgsino_annual(M_CHI, d) for d in dgrid])     # annual average (used from here on)
N = {"lz": EXPO * R @ eps_lz, "nest": EXPO * R @ eps_nest,
     "sb_box": EXPO * R @ eps_sb_box, "sb_nest": EXPO * R @ eps_sb_nest}

print(f"m_chi = {M_CHI:.0f} GeV; sigma_n = G_F^2 mu^2/(2 pi) = {sigma_n(M_CHI, 2):.3e} cm^2 "
      f"(G_F^2 mu^2/(8 pi) = {sigma_n(M_CHI, 8):.3e})")
print(f"rate at the mean v_E instead of the annual average: N_ROI = 1 at delta = "
      f"{crossing(dgrid, EXPO * R0 @ eps_lz, 1.0):.1f} keV (LZ eff), {crossing(dgrid, EXPO * R0 @ eps_nest, 1.0):.1f}"
      f" keV (NEST eff)")
j350 = np.argmin(np.abs(dgrid - 350))
print(f"check against Rodd et al.: N_ROI(LZ eff, delta = 350 keV) = {N['lz'][j350]:.1f} (Rodd: ~79)")
for k, lab in (("lz", "LZ Fig. S2 efficiency"), ("nest", "NEST EFT2024 efficiency")):
    d1 = crossing(dgrid, N[k], 1.0)
    dlo, dhi = crossing(dgrid, N[k], FC68[1]), crossing(dgrid, N[k], FC68[0])    # more events -> smaller delta
    sb = {s: np.interp([d1, dlo, dhi], dgrid, N[s]) for s in ("sb_box", "sb_nest")}
    print(f"{lab:24s}: N_ROI = 1 at delta = {d1:.1f} keV; FC 68% -> {dlo:.1f}-{dhi:.1f} keV; "
          f"N_SB (Rodd box) {sb['sb_box'][0]:.2f} [{sb['sb_box'][2]:.2f}-{sb['sb_box'][1]:.2f}], "
          f"N_SB (NEST) {sb['sb_nest'][0]:.2f} [{sb['sb_nest'][2]:.2f}-{sb['sb_nest'][1]:.2f}]")
R8 = R * sigma_n(M_CHI, 8) / sigma_n(M_CHI, 2)
for k, e in (("lz", eps_lz), ("nest", eps_nest)):
    print(f"  with sigma_n = G_F^2 mu^2/(8 pi): N_ROI = 1 at delta = {crossing(dgrid, EXPO * R8 @ e, 1.0):.1f} keV ({k})")

# ------------------------------------------------------------------ fixed-sigma likelihood with the event terms
EVT = {"NEST S1-S2": (eps_nest, C.PLATEAU * p_evt), "LZ NR curve": (eps_lz, G * eps_lz),
       "NEST NR curve": (eps_nest, G * eps_nest)}
print("fixed-sigma likelihood (count + event), m_chi = 1.1 TeV:")
for k, (e, w) in EVT.items():
    with np.errstate(divide="ignore"):                     # B = 0 beyond the kinematic edge -> -2 ln L = inf
        nll = 2 * (EXPO * R @ e - np.log(EXPO * R @ w))
    ts = nll - nll.min()
    ok = ts <= 1.0
    print(f"  {k:14s} best delta {dgrid[np.argmin(ts)]:.2f} keV, 68% (TS<1) {dgrid[ok].min():.2f}-{dgrid[ok].max():.2f}"
          f", N_ROI at best {np.interp(dgrid[np.argmin(ts)], dgrid, EXPO * R @ e):.2f}")

# ------------------------------------------------------------------ figure
fig, ax = plt.subplots(figsize=(6.6, 4.6))
fig.subplots_adjust(left=0.14, right=0.97, bottom=0.14, top=0.97)
ax.axhspan(*FC68, color="0.9", lw=0, zorder=0)
ax.axhline(1.0, color="0.6", lw=0.8, zorder=1)
ax.semilogy(dgrid, N["lz"], "k--", lw=1.8, label="ROI, LZ Fig. S2")
ax.semilogy(dgrid, N["nest"], color=BLUE, lw=2.2, label="ROI, NEST EFT2024")
ax.semilogy(dgrid, N["sb_box"], color=ORANGE, lw=1.6, ls="-.", label="sideband, unit acceptance 350–590 keV")
ax.semilogy(dgrid, N["sb_nest"], color=GREEN, lw=1.8, ls=":", label="sideband, NEST EFT2024")
ax.set_xlim(340, 420)
ax.set_ylim(0.05, 200)
ax.set_xlabel(r"$\delta$ [keV]  ($m_\chi = 1.1$ TeV, Higgsino cross section)")
ax.set_ylabel("Expected events (2.84 t yr)")
ax.legend(loc="upper right", frameon=False, fontsize=10.5)
os.makedirs(C.FIGS, exist_ok=True)
fig.savefig(os.path.join(C.FIGS, "fig_rodd.pdf"))
fig.savefig(os.path.join(C.FIGS, "fig_rodd.png"), dpi=150)
print("wrote figures/fig_rodd.pdf")
