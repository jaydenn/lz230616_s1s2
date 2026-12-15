"""
Step 1c. NEST efficiency scan with the EFT2024 yields and the WS2024 width parameters: 2x10^4 events per energy at
1-20 keV (0.5 keV steps) and 20-1000 keV (2 keV steps).

Only its points below 100 keV are used: they extend the dash-dotted curve of Fig. 1(a) below the start of the
mono-energetic runs of sim_mono.py.

Note: the scan used in the note had NEST's own generator seeded from the clock (numpy's was seeded as here), so a
rerun reproduces it statistically, not event by event.

Usage:  python sim_scan.py [--n 20000] [--widths WS2024]      (single process, ~30 min)
Writes data/nest_scan_EFT2024y_WS2024w.csv: E_keV, then the pass fractions for detection ("trig"), the ROI ("ws"),
the gap between ROI and sideband ("gap") and the sideband ("hesb").
"""
import argparse

import numpy as np

import config as C
import nest_setup as NS

ENERGIES = np.unique(np.concatenate([np.arange(1.0, 20.0, 0.5), np.arange(20.0, 1000.0 + 1e-9, 2.0)]))
GAP = (600.0, 800.0, 2.75, 4.30)                         # between the ROI and the sideband (diagnostic only)
SEED = 12345


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=20_000, help="events per energy")
    ap.add_argument("--widths", choices=("EFT2024", "WS2024"), default="WS2024")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    out_file = a.out or (C.SCAN_FILE if a.widths == "WS2024" else C.SCAN_FILE.replace("EFT2024y_WS2024w", "EFT2024"))
    config = "EFT2024y_WS2024w" if a.widths == "WS2024" else "EFT2024"

    s = NS.make_nest(a.widths, s2_thr_zero=True)
    NS.seed_nest(SEED)
    rng = np.random.default_rng(SEED)                    # one stream through all energies, in order
    rows = []
    with NS.quiet_stderr():
        for E in ENERGIES:
            dt, x, y, z = NS.throw_positions(s, rng, a.n)
            S1, S2, S2r = NS.simulate(s, E, dt, x, y, z)
            rows.append((E, np.mean(C.detected(S1, S2, S2r)), np.mean(C.in_region(S1, S2, S2r, C.ROI)),
                         np.mean(C.in_region(S1, S2, S2r, GAP)), np.mean(C.in_region(S1, S2, S2r, C.SIDEBAND))))
            if E >= 100 and int(E) % 100 == 0:
                print(f"E = {E:6.1f} keV  ROI {rows[-1][2]:.3f}  sideband {rows[-1][4]:.3f}", flush=True)

    with open(out_file, "w") as f:
        f.write(f"# NEST NR pass fractions, N={a.n} per energy, {NS.NEST_VERSION}, LZ_WS2024 EFT2024 yields, "
                f"{a.widths} widths\n")
        f.write("config,E_keV,trig,ws,gap,hesb\n")
        for r in rows:
            f.write(config + "," + ",".join(f"{v:.6g}" for v in r) + "\n")
    print("wrote", out_file)


if __name__ == "__main__":
    main()
