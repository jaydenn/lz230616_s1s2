"""
The NEST detector set-up shared by the three simulation scripts (sim_flat.py, sim_mono.py, sim_scan.py).

Detector: nestpy's LZ_WS2024 with set_henr_config(), which is NEST's SetEFT2024Configuration(): LZ's tuned EFT2024
mean yields AND fluctuation ("width") parameters, g1 = 0.1104 phd/photon, g2 = 34.5 phd/electron, 96.5 V/cm.
Tested with nestpy 2.1.3, which bundles NEST v2.4.5beta-23-g541b643.

The only alternative used is widths="WS2024": the EFT2024 mean yields with the older WS2024 width parameters. NEST
does not offer this combination as a configuration; it is the one that reproduces LZ's published efficiency curve.

NR positions are uniform in drift time and in r^2 for r < 660 mm (the fiducial radius), with a uniform drift field.
"""
import os
from contextlib import contextmanager

import numpy as np
import nestpy

NEST_VERSION = "nestpy 2.1.3 / NEST v2.4.5beta-23-g541b643"
R_FV_MM = 660.0
NR = nestpy.interactions.NR


def make_nest(widths="EFT2024", s2_thr_zero=False):
    """Return a dict with the detector, the NEST calculator and the fixed quantities every event needs.

    widths       "EFT2024" (NEST's EFT2024 configuration) or "WS2024" (EFT2024 yields + WS2024 widths).
    s2_thr_zero  set NEST's internal S2 threshold to 0 (the flat and scan runs did this; the mono runs keep NEST's
                 120 phe). NEST then flags pulses below the threshold with a negative area. Since every analysis
                 also requires raw S2 >= 645 phd, the choice only matters for the E_rec map, which uses all events
                 with S1 > 0 and S2 > 0.
    """
    if widths not in ("EFT2024", "WS2024"):
        raise ValueError(widths)
    det = nestpy.detectors.LZ_WS2024()
    det.set_henr_config()
    if s2_thr_zero:
        det.set_s2_thr(0.0)
    calc = nestpy.NESTcalc(det)
    field = det.FitEF(0.0, 0.0, 700.0)                     # uniform field: the value is the same everywhere
    rho = nestpy.NESTcalc.GetDensity(det.get_T_Kelvin(), det.get_p_bar(), False, 0, det.get_molarMass())
    vD = calc.SetDriftVelocity(det.get_T_Kelvin(), rho, field, det.get_p_bar())
    w = (list(det.nr_er_width_parameters) if widths == "EFT2024"
         else list(nestpy.detectors.LZ_WS2024.ws_nr_er_width_parameters))
    return dict(det=det, calc=calc, field=field, rho=rho, vD=vD, g2=calc.CalculateG2(0),
                nr=list(det.nr_parameters), w=w)


def seed_nest(seed):
    """Seed NEST's own random generator. nestpy seeds it from the clock at import, so without this, forked
    worker processes would share one stream and runs would not be repeatable."""
    nestpy.RandomGen.rndm().set_seed(int(seed))


def throw_positions(s, rng, n):
    """n uniform positions in the fiducial volume: drift time dt [us] and x, y, z [mm].
    (The order of the random draws is kept fixed so that a given seed always gives the same events.)"""
    det = s["det"]
    dt = rng.uniform(det.get_dt_min(), det.get_dt_max(), n)
    z = det.get_TopDrift() - s["vD"] * dt
    r = R_FV_MM * np.sqrt(rng.uniform(0, 1, n))
    phi = rng.uniform(0, 2 * np.pi, n)
    return dt, r * np.cos(phi), r * np.sin(phi), z


def simulate(s, E, dt, x, y, z):
    """Run NEST event by event. E is one energy [keV] or an array with one energy per event.
    Returns S1c (phd, position-corrected), S2c (phd, position- and electron-lifetime-corrected) and S2raw (phd).
    Negative values mean the pulse failed NEST's threshold (S1: 3-fold coincidence; S2: s2_thr)."""
    det, calc, field, rho, vD, g2, nr, w = (s[k] for k in ("det", "calc", "field", "rho", "vD", "g2", "nr", "w"))
    n = len(dt)
    E = np.broadcast_to(np.asarray(E, float), (n,))
    S1, S2, S2r = np.empty(n), np.empty(n), np.empty(n)
    for i in range(n):
        q = calc.GetQuanta(calc.GetYields(NR, E[i], rho, field, 131.293, 54.0, nr), rho, w)
        a = calc.GetS1(q, x[i], y[i], z[i], x[i], y[i], z[i], vD, vD, NR, i, field, E[i],
                       nestpy.S1CalculationMode.Full, 0, [], [])
        b = calc.GetS2(q.electrons, x[i], y[i], z[i], x[i], y[i], z[i], dt[i], vD, i, field,
                       nestpy.S2CalculationMode.Full, 0, [], [], g2)
        S1[i], S2r[i], S2[i] = a[5], b[6], b[7]
    return S1, S2, S2r


@contextmanager
def quiet_stderr():
    """NEST prints a warning for every NR above 330 keV (beyond its AmBe calibration); silence it."""
    devnull, saved = os.open(os.devnull, os.O_WRONLY), os.dup(2)
    os.dup2(devnull, 2)
    try:
        yield
    finally:
        os.dup2(saved, 2)
        os.close(devnull)
        os.close(saved)


def n_procs():
    """CPUs this process may use (respects Slurm allocations on Linux)."""
    try:
        return len(os.sched_getaffinity(0))
    except AttributeError:
        return os.cpu_count()
