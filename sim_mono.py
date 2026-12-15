"""
Step 1b. Mono-energetic NEST nuclear recoils: 10^6 events at every 2 keV from 100 to 520 keV.

Run twice:
    python sim_mono.py --widths EFT2024     -> data/nest_mono_EFT2024.npz          (NEST's EFT2024 configuration)
    python sim_mono.py --widths WS2024      -> data/nest_mono_EFT2024y_WS2024w.npz (EFT2024 yields, WS2024 widths)
Each takes ~1 h on 64 cores (211 energies x 10^6 events). Every energy has its own fixed seeds, so the result
does not depend on the number of processes.

For every energy it stores
    n_ws, n_sb, n_det   events passing the ROI, the sideband, and detection (S1 > 0, S2 > 0, raw S2 >= 645 phd),
    p_evt               the density of LZ230616 under recoils of this energy, p(S1c = 540.1, log10 S2c = log10 9268 | E),
                        per phd per decade of S2c, as a Gaussian-kernel count of the raw events (two kernel widths,
                        BW, to check the kernel bias; the note uses the first),
    box                 a plain count in a box around the event (cross-check),
    pct                 16/50/84% points of S1c and log10 S2c of detected events,
and the full event list at 248 keV (ev248: S1c, S2c, S2raw), for the contours of Fig. 2.
p_evt is below 10^-6 of its peak outside 100-520 keV, which is why the grid stops there.
"""
import argparse
import os
from multiprocessing import Pool

import numpy as np

import config as C
import nest_setup as NS

ENERGIES = np.arange(100.0, 520.0 + 1e-9, 2.0)            # true recoil energies [keV]
KEEP_E = 248.0                                            # keep every event at this energy
X1, X2 = C.EVT_S1C, np.log10(C.EVT_S2C)                   # LZ230616 in (S1c, log10 S2c)
BW = ((8.0, 0.006), (4.0, 0.003))                         # Gaussian kernel widths (S1c [phd], log10 S2c [decades])
BOX = (10.0, 0.01)                                        # half-widths of the box count

_S = {}                                                   # per-process NEST set-up, made once


def run(task):
    """Simulate N recoils at energy ENERGIES[k] and reduce them to the numbers listed in the docstring."""
    k, E, N, widths = task
    if not _S:
        _S.update(NS.make_nest(widths))
    NS.seed_nest(7919 * (k + 1))
    rng = np.random.default_rng(104729 + k)
    dt, x, y, z = NS.throw_positions(_S, rng, N)
    with NS.quiet_stderr():
        S1, S2, S2r = NS.simulate(_S, E, dt, x, y, z)

    ok = C.detected(S1, S2, S2r)
    ws = C.in_region(S1, S2, S2r, C.ROI)
    sb = C.in_region(S1, S2, S2r, C.SIDEBAND)
    s1o, l2o = S1[ok], C.log10_s2(S2[ok])
    # 2D Gaussian kernel estimate of the density at the event, normalised to all N thrown events
    kde = [np.exp(-0.5 * (((s1o - X1) / h1) ** 2 + ((l2o - X2) / h2) ** 2)).sum() / (2 * np.pi * h1 * h2 * N)
           for h1, h2 in BW]
    box = np.sum((np.abs(s1o - X1) < BOX[0]) & (np.abs(l2o - X2) < BOX[1]))
    pct = np.r_[np.percentile(s1o, [15.87, 50, 84.13]), np.percentile(l2o, [15.87, 50, 84.13])]
    keep = np.c_[S1, S2, S2r] if abs(E - KEEP_E) < 1e-6 else None
    return k, ws.sum(), sb.sum(), ok.sum(), kde, box, pct, keep


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=1_000_000, help="events per energy")
    ap.add_argument("--widths", choices=("EFT2024", "WS2024"), default="EFT2024")
    ap.add_argument("--out", default=None, help="output file (default: config.mono_file(widths))")
    a = ap.parse_args()
    out_file = a.out or C.mono_file(a.widths)

    tasks = [(k, E, a.n, a.widths) for k, E in enumerate(ENERGIES)]
    tasks.sort(key=lambda t: -t[1])                       # high energies are slowest: start them first
    out = {}
    with Pool(NS.n_procs()) as pool:
        for res in pool.imap_unordered(run, tasks, chunksize=1):
            out[res[0]] = res
            print(f"E = {ENERGIES[res[0]]:6.1f} keV  ROI {res[1] / a.n:.4f}  sideband {res[2] / a.n:.4f}  "
                  f"p_evt {res[4][0]:.3e} / {res[4][1]:.3e}  box {res[5]}", flush=True)
    ks = range(len(ENERGIES))
    ev248 = next(out[k][7] for k in ks if out[k][7] is not None)
    s = NS.make_nest(a.widths)
    np.savez_compressed(out_file, E=ENERGIES, N=a.n, n_ws=[out[k][1] for k in ks], n_sb=[out[k][2] for k in ks],
                        n_det=[out[k][3] for k in ks], p_evt=[out[k][4] for k in ks], bw=np.array(BW),
                        box=[out[k][5] for k in ks], box_hw=np.array(BOX), pct=[out[k][6] for k in ks],
                        ev248=ev248, widths=np.array(s["w"]),
                        nest_commit=f"{NS.NEST_VERSION}; EFT2024 yields, {a.widths} widths")
    print("wrote", out_file)


if __name__ == "__main__":
    main()
