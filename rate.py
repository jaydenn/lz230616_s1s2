"""
Inelastic dark-matter nuclear-recoil spectrum in xenon.

Spin-independent scattering summed over the natural xenon isotopes, Helm form factor, Standard Halo Model
(rho = 0.3 GeV/cm^3, v0 = 238 km/s, v_E = 250 km/s, v_esc = 544 km/s). Exposure 2.84 t yr (LZ WS2024 + EFT2024).
delta > 0 is endothermic (the DM up-scatters to a heavier state), delta < 0 exothermic.

    dR/dE = rho sigma_p / (2 m_chi mu_p^2) * sum_isotopes f_i m_N A^2 F^2(E) eta(v_min),
    v_min = |m_N E / mu + delta| / sqrt(2 m_N E).

All spectra are evaluated on the true-energy grid ETRUE (2 keV steps), which every efficiency in response.py shares.
"""
import numpy as np
from scipy.special import erf

# ------------------------------------------------------------------ constants
C = 2.99792458e10                 # speed of light [cm/s]
HBARC = 197.3269804               # [MeV fm]
AMU = 0.93149410242               # [GeV]
MP = 0.9382720813                 # proton mass [GeV]
GEV_PER_KG = 1 / 1.78266192e-27
SIGMA_REF = 1e-45                 # reference DM-proton cross section [cm^2]
EXPOSURE_KGDAY = 2.84 * 1000 * 365.25
RHO = 0.3                         # local DM density [GeV/cm^3]
V0, VE, VESC = 2.38e7, 2.50e7, 5.44e7   # SHM speeds [cm/s]: most probable, Earth (mean), escape

# natural xenon: mass number, abundance
XE = np.array([[124, 0.00095], [126, 0.00089], [128, 0.01910], [129, 0.26401], [130, 0.04071],
               [131, 0.21232], [132, 0.26909], [134, 0.10436], [136, 0.08857]])
XE_A, XE_FR = XE[:, 0], XE[:, 1]
M_N = XE_A * AMU                  # nuclear masses [GeV]
M_NMEAN = np.sum(XE_FR * M_N)

DE = 2.0                          # grid step [keV]
ETRUE = np.arange(0.5, 1050.0, DE)   # true recoil energy grid [keV]: 0.5, 2.5, ..., 1048.5


def helm_f2(e_kev, a):
    """Helm form factor squared (Lewin-Smith parameters) for mass number a at recoil energy e_kev."""
    q = np.sqrt(2 * (a * AMU * 1000.0) * (e_kev / 1000.0)) / HBARC       # momentum transfer [1/fm]
    s, aa = 0.9, 0.52
    cc = 1.23 * a ** (1 / 3) - 0.60
    r1 = np.sqrt(cc ** 2 + (7 / 3) * np.pi ** 2 * aa ** 2 - 5 * s ** 2)
    x = q * r1
    j1 = (np.sin(x) - x * np.cos(x)) / x ** 2
    return (3 * j1 / x) ** 2 * np.exp(-(q * s) ** 2)


def eta(vmin):
    """Mean inverse speed above vmin [s/cm] for the truncated Maxwellian, in the Earth frame (reads the module-level
    V0, VE and VESC at call time, so fits_rodd.py can vary VE over the year)."""
    nesc = erf(VESC / V0) - 2 / np.sqrt(np.pi) * (VESC / V0) * np.exp(-(VESC / V0) ** 2)
    x, y, z = vmin / V0, VE / V0, VESC / V0
    r1 = (erf(x + y) - erf(x - y) - 4 / np.sqrt(np.pi) * y * np.exp(-z ** 2)) / (2 * nesc * V0 * y)
    r2 = (erf(z) - erf(x - y) - 2 / np.sqrt(np.pi) * (y + z - x) * np.exp(-z ** 2)) / (2 * nesc * V0 * y)
    return np.where(x < z - y, r1, np.where(x < z + y, r2, 0.0))


# form factors and sqrt(2 m_N E) on the grid, computed once
FF2 = np.array([helm_f2(ETRUE, a) for a in XE_A])
SQRT2ME = np.array([np.sqrt(2 * m * ETRUE / 1e6) for m in M_N])


def dRdE(m_chi, delta_kev):
    """Differential rate [events / kg / day / keV] on ETRUE for sigma_p = SIGMA_REF.
    m_chi in GeV; delta_kev the mass splitting in keV."""
    mu_p = m_chi * MP / (m_chi + MP)
    d = delta_kev / 1e6                                  # [GeV]
    er = ETRUE / 1e6                                     # [GeV]
    tot = 0.0
    for i, mn in enumerate(M_N):
        mu = m_chi * mn / (m_chi + mn)
        vmin = C * np.abs(mn * er / mu + d) / SQRT2ME[i]
        tot = tot + XE_FR[i] * mn * XE_A[i] ** 2 * FF2[i] * eta(vmin)
    return SIGMA_REF * RHO * C ** 2 / (2 * m_chi * mu_p ** 2 * M_NMEAN) * tot * GEV_PER_KG / 1e6 * 86400.0
