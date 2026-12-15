"""
Detector response on the true-energy grid rate.ETRUE, built from the NEST simulations (sim_*.py) and LZ's curve.

    roi_eff_nest()       NEST EFT2024 ROI efficiency eps(E_true) (x 0.96), and p(LZ230616 | E_true)
    sideband_eff_nest()  NEST EFT2024 sideband efficiency (x 0.96)
    lz_eff()             LZ's published ROI efficiency (Fig. S2 of arXiv:2609.02823, digitised; includes the 96%)
    gauss_at(e)          Gaussian resolution kernel G(e | E_true) with sigma = 9.3% E_true
    erec_passfrac()      NEST EFT2024 ROI pass fraction versus reconstructed energy E_rec (Fig. 1b)

Efficiencies versus true energy use the mono-energetic runs (10^6 events every 2 keV) in 100-520 keV, and the
flat-spectrum sample (~19k events per 2 keV bin) elsewhere. Slow results are cached in data/cache_*.npz and rebuilt
whenever an input file is newer than the cache.
"""
import glob
import os

import numpy as np

import config as C
import rate

ETRUE, DE = rate.ETRUE, rate.DE
EDGES = np.append(ETRUE - DE / 2, ETRUE[-1] + DE / 2)     # bin edges of the true-energy grid


# ------------------------------------------------------------------ inputs
def flat_files():
    files = sorted(glob.glob(os.path.join(C.FLAT_DIR, "ev_*.npz")))
    if not files:
        raise FileNotFoundError(f"no flat-spectrum events in {C.FLAT_DIR}: run sim_flat.py first")
    return files


def load_flat_events(files=None):
    """Concatenate the flat-spectrum NEST events. Returns E (true energy), S1c, S2c, S2raw, and g1, g2, W."""
    parts = [np.load(f) for f in (files or flat_files())]
    E, S1, S2, S2r = (np.concatenate([p[k] for p in parts]) for k in ("E_true", "S1c", "S2c", "S2raw"))
    return E, S1, S2, S2r, float(parts[0]["g1"]), float(parts[0]["g2"]), float(parts[0]["W"])


def _cached(name, inputs, build):
    """Load data/cache_<name>.npz if it is newer than every input file, otherwise build() it and save it."""
    path = os.path.join(C.DATA, f"cache_{name}.npz")
    if os.path.exists(path) and os.path.getmtime(path) > max(os.path.getmtime(f) for f in inputs):
        return dict(np.load(path))
    out = build()
    np.savez(path, **out)
    return out


def _flat_passfrac():
    """ROI and sideband pass fractions of the flat-spectrum events in each 2 keV true-energy bin (no 96%)."""
    E, S1, S2, S2r, *_ = load_flat_events()
    n = np.histogram(E, EDGES)[0]
    roi = np.histogram(E[C.in_region(S1, S2, S2r, C.ROI)], EDGES)[0] / n
    sb = np.histogram(E[C.in_region(S1, S2, S2r, C.SIDEBAND)], EDGES)[0] / np.maximum(n, 1)
    return dict(roi=roi, sb=sb, n=n)


def flat_passfrac():
    return _cached("flat_passfrac", flat_files(), _flat_passfrac)


def _with_mono(f, mono, key):
    """Replace f in the mono-run energy range by the mono pass fraction mono[key] / N (linear interpolation)."""
    f = f.copy()
    inm = (ETRUE >= mono["E"][0]) & (ETRUE <= mono["E"][-1])
    f[inm] = np.interp(ETRUE[inm], mono["E"], mono[key] / mono["N"])
    return f


# ------------------------------------------------------------------ efficiencies versus true energy
def roi_eff_nest():
    """NEST EFT2024 ROI efficiency on ETRUE (x 0.96), and the density of LZ230616 under recoils of each true energy,
    p(S1c = 540.1 phd, log10 S2c = log10 9268 | E) [1 / (phd decade)] (zero outside the mono-run range, where it is
    negligible)."""
    mono = np.load(C.mono_file("EFT2024"))
    eps = _with_mono(flat_passfrac()["roi"], mono, "n_ws")
    p_evt = np.interp(ETRUE, mono["E"], mono["p_evt"][:, 0], left=0.0, right=0.0)   # first (wider) kernel
    return C.PLATEAU * eps, p_evt


def sideband_eff_nest():
    """NEST EFT2024 high-energy-sideband efficiency on ETRUE (x 0.96)."""
    mono = np.load(C.mono_file("EFT2024"))
    return C.PLATEAU * _with_mono(flat_passfrac()["sb"], mono, "n_sb")


def load_lz_curve():
    """LZ's digitised Fig. S2 curve: columns E [keV], efficiency (already includes the ~96% plateau)."""
    return np.genfromtxt(C.LZ_EFF_CSV, delimiter=",", skip_header=2)


def lz_eff():
    """LZ's published ROI efficiency on ETRUE."""
    d = load_lz_curve()
    return np.interp(ETRUE, d[:, 0], d[:, 1], left=0.0, right=0.0)


def gauss_at(e_obs, frac=C.EVT_RES):
    """Gaussian resolution kernel G(e_obs | E) per keV, as a row over ETRUE, with sigma = frac * E."""
    s = frac * ETRUE
    return np.exp(-0.5 * ((e_obs - ETRUE) / s) ** 2) / (np.sqrt(2 * np.pi) * s)


# ------------------------------------------------------------------ efficiency versus reconstructed energy
def _erec_passfrac():
    """E_rec(S1c, S2c): NEST's median map of the combined energy W (S1c/g1 + S2c/g2) onto true energy, so that the
    median E_rec equals E_true. Returns, in 2 keV E_rec bins, the number of events with S1 > 0 and S2 > 0 (needed for
    E_rec to exist) and the number of those passing the ROI (no 96% factor)."""
    E, S1, S2, S2r, g1, g2, W = load_flat_events()
    seen = (S1 > 0) & (S2 > 0)
    Eee = np.where(seen, W * (S1 / g1 + S2 / g2), np.nan)          # combined energy, electron-equivalent scale
    eb = np.arange(0.0, 1052.0, 2.0)
    ec = 0.5 * (eb[1:] + eb[:-1])
    ei = np.digitize(E, eb) - 1
    med = np.array([np.median(Eee[seen & (ei == k)]) if np.sum(seen & (ei == k)) > 50 else np.nan
                    for k in range(len(ec))])
    ok = np.isfinite(med)
    mc_e, mc_med = ec[ok], np.maximum.accumulate(med[ok])         # force the map to be monotonic
    Er = np.where(seen, np.interp(W * (S1 / g1 + S2 / g2), mc_med, mc_e), np.nan)
    ob = np.arange(0.0, 752.0, 2.0)
    return dict(E_rec=0.5 * (ob[1:] + ob[:-1]), n_seen=np.histogram(Er[seen], ob)[0],
                n_roi=np.histogram(Er[C.in_region(S1, S2, S2r, C.ROI)], ob)[0],
                erec_event=np.interp(W * (C.EVT_S1C / g1 + C.EVT_S2C / g2), mc_med, mc_e))


def erec_passfrac():
    return _cached("erec_passfrac", flat_files(), _erec_passfrac)
