"""
Table I, efficiency rows: 50% point and 84-16% (and 90-10%) widths of the ROI efficiency roll-off versus true energy,
for LZ's published curve and for the two mono-energetic NEST runs (EFT2024, and EFT2024 yields + WS2024 widths).

Edges are relative to the plateau (mean over 100-200 keV; the 96% factor cancels) and found by linear interpolation on
the falling edge. NEST uncertainties are the standard deviation over 2000 binomial resamplings of the pass counts;
LZ's digitised curve has none.

For a Gaussian energy resolution sigma_E, the 84-16% width is ~2 sigma_E.

Usage: python table_eff_edges.py
"""
import os

import numpy as np

import config as C
import response

FRACS = (0.9, 0.84, 0.5, 0.16, 0.1)


def edges(x, y, lo=200.0, hi=450.0):
    """Energies at which y first falls through each fraction of its 100-200 keV plateau (searching lo-hi keV)."""
    pl = y[(x >= 100) & (x <= 200)].mean()
    s = (x > lo) & (x < hi)
    xs, ys = x[s], y[s]
    out = {}
    for f in FRACS:
        t = f * pl
        i = np.where((ys[:-1] >= t) & (ys[1:] < t))[0][0]
        out[f] = xs[i] + (t - ys[i]) * (xs[i + 1] - xs[i]) / (ys[i + 1] - ys[i])
    return out


def rows(e):
    return {"50%": e[0.5], "84-16%": e[0.16] - e[0.84], "90-10%": e[0.1] - e[0.9]}


def mono_rows(path, nboot=2000, seed=1):
    d = np.load(path)
    E, N, n = d["E"], int(d["N"]), np.asarray(d["n_ws"])
    best = rows(edges(E, n / N))
    rng = np.random.default_rng(seed)
    boot = [rows(edges(E, rng.binomial(N, n / N) / N)) for _ in range(nboot)]
    return best, {k: np.std([b[k] for b in boot]) for k in best}, N, E


lz = response.load_lz_curve()
print(f"{'LZ Fig. S2 (digitised)':30s} " + "  ".join(f"{k} {v:7.2f}" for k, v in rows(edges(lz[:, 0], lz[:, 1])).items()))
for widths, name in (("EFT2024", "NEST EFT2024"), ("WS2024", "EFT2024 yields + WS2024 widths")):
    f = C.mono_file(widths)
    if not os.path.exists(f):
        print(f"{name:30s} missing {f}")
        continue
    best, err, N, E = mono_rows(f)
    print(f"{name:30s} " + "  ".join(f"{k} {best[k]:7.2f} +- {err[k]:.2f}" for k in best)
          + f"   [N = {N:.0e} per energy, {E[0]:.0f}-{E[-1]:.0f} keV]")
