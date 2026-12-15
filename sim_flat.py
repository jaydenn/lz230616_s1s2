"""
Step 1a. 10^7 NEST nuclear recoils with a flat true-energy spectrum, 0-1050 keV (NEST EFT2024 configuration).

Used for: the ROI efficiency versus true energy outside 100-520 keV, the sideband efficiency, the reconstructed-
energy efficiency of Fig. 1(b), and the NR band of Fig. 2.

The sample is made as 20 independent jobs of 5x10^5 events (seeds 1001-1020), one file each:
    data/flat_events/ev_<job>.npz   with E_true [keV], S1c, S2c, S2raw [phd] per event, and g1, g2, W.

Note: the sample used in the note was made with the numpy generator seeded as here but NEST's own generator seeded
from the clock, so a rerun reproduces it statistically, not event by event.

Usage:  python sim_flat.py [--n-per-job 500000] [--jobs 20]       (~1 h on 20 cores)
"""
import argparse
import os
from multiprocessing import Pool

import numpy as np

import config as C
import nest_setup as NS

E_LO, E_HI = 0.0, 1050.0          # true-energy range [keV]
SEED0 = 1000                      # job j uses seed SEED0 + j


def job(args):
    j, n, out_dir = args
    seed = SEED0 + j
    s = NS.make_nest("EFT2024", s2_thr_zero=True)
    NS.seed_nest(seed)
    rng = np.random.default_rng(seed)
    E = rng.uniform(E_LO, E_HI, n)                         # energies first, then positions (fixed draw order)
    dt, x, y, z = NS.throw_positions(s, rng, n)
    with NS.quiet_stderr():
        S1, S2, S2r = NS.simulate(s, E, dt, x, y, z)
    # Constants for the combined-energy estimate W (S1c/g1 + S2c/g2): W in keV per quantum.
    W = s["calc"].WorkFunction(s["rho"], s["det"].get_molarMass(), 1)
    W = W.Wq_eV * 1e-3 if hasattr(W, "Wq_eV") else W
    out = os.path.join(out_dir, f"ev_{j}.npz")
    np.savez_compressed(out, E_true=E, S1c=S1, S2c=S2, S2raw=S2r, g1=s["det"].get_g1(), g2=s["g2"][3], W=W,
                        nest_version=NS.NEST_VERSION, seed=seed)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n-per-job", type=int, default=500_000)
    ap.add_argument("--jobs", type=int, default=20)
    ap.add_argument("--out-dir", default=C.FLAT_DIR)
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    with Pool(min(a.jobs, NS.n_procs())) as pool:
        for out in pool.imap_unordered(job, [(j, a.n_per_job, a.out_dir) for j in range(1, a.jobs + 1)]):
            print("wrote", out, flush=True)


if __name__ == "__main__":
    main()
