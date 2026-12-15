# LZ230616: NR efficiency curves versus an S1–S2 analysis

Code to reproduce the figures and tables of *[title, arXiv number]*.

LZ230616 is the single nuclear-recoil candidate of LZ's high-energy search, at a reconstructed energy of 248 keV
(S1c = 540.1 phd, S2c = 9268 phd). This repository simulates LZ's detector response with NEST, using LZ's own
EFT2024 configuration, and compares two ways of fitting a dark-matter model to the event:

- **NR-energy treatment** (what most reinterpretations do): an efficiency versus true recoil energy and a 9.3%
  Gaussian resolution at 248 keV.
- **S1–S2 treatment**: NEST's probability density at the event's measured S1 and S2.

## Main results

- With the EFT2024 configuration, NEST's efficiency falls about 2.6 times more slowly with true energy than LZ's
  published curve (Fig. S2 of arXiv:2609.02823).
- LZ's curve is reproduced by combining the EFT2024 mean yields with the older WS2024 fluctuation parameters.
- The released table `data/lz_roi_nest_EFT2024.csv` gives NEST's ROI efficiency and the event density versus true
  energy, for use in other fits.

## Requirements

```
pip install -r requirements.txt
```

`nestpy` is needed only for the simulations. Pin it to 2.1.3, which bundles NEST v2.4.5beta-23-g541b643; the
results depend on the NEST version.

## Reproducing the figures

```
./run_all.sh          # analysis and figures, ~1 min (needs the simulation outputs in data/)
./run_all.sh --sim    # run the NEST simulations first
```

The simulations total ~4×10⁸ NEST events. That is a few hours on a 64-core node, so they are better run on a
cluster; `slurm_example.sh` is an example batch script. Their outputs (~350 MB) are not in the repository.

| Step | Script | Output | Events |
|---|---|---|---|
| 1a | `sim_flat.py` | `data/flat_events/ev_1..20.npz` | 10⁷, flat in 0–1050 keV |
| 1b | `sim_mono.py --widths EFT2024` | `data/nest_mono_EFT2024.npz` | 10⁶ every 2 keV, 100–520 keV |
| 1b | `sim_mono.py --widths WS2024` | `data/nest_mono_EFT2024y_WS2024w.npz` | as above, WS2024 widths |
| 1c | `sim_scan.py` | `data/nest_scan_EFT2024y_WS2024w.csv` | 2×10⁴ per energy: 0.5 keV steps to 20 keV, 2 keV steps to 1000 keV |

| Figure / table | Script |
|---|---|
| Fig. 1: efficiency versus true and reconstructed energy | `plot_eff.py` |
| Fig. 2: NR band, event and 248 keV contours in S1–S2 | `plot_s1s2.py` |
| Table I: 50% point and 84–16% roll-off width | `table_eff_edges.py` |
| Fig. 3: event weight versus true energy | `fits.py` |
| Fig. 4 and Table II: endothermic inelastic DM fits | `fits.py` |
| Fig. 5 and Sec. V: Higgsino at fixed cross section | `fits_rodd.py` |

Each analysis script prints the numbers quoted in the note; `run_all.sh` saves them to `data/<script>.log`.

## Layout

| File | Contents |
|---|---|
| `config.py` | Folder layout, the event, the ROI and sideband cuts, the 96% analysis-cut plateau |
| `nest_setup.py` | NEST detector setup shared by the simulations (LZ_WS2024, EFT2024 configuration) |
| `rate.py` | Inelastic DM recoil spectrum in xenon (Helm form factor, Standard Halo Model) |
| `response.py` | Efficiencies and event density on the true-energy grid, built from the simulations |
| `style.py` | Matplotlib style |
| `digitize_lz_figS2.py` | How `inputs/lz_figS2_ws_efficiency.csv` (LZ's Fig. S2 curve) was digitised |

## Simulation settings

- **Detector:** nestpy `LZ_WS2024` with `set_henr_config()`, which is NEST's EFT2024 configuration. This gives
  g1 = 0.1104, g2 = 34.5 phd per electron and a uniform 96.5 V/cm field.
- **Positions:** recoils are spread uniformly in drift time and r² for r < 660 mm.
- **Cuts:**
  - ROI: 3 < S1c < 600 phd and 10^2.75 < S2c < 10^4.15 phd.
  - Sideband: 800 < S1c < 1700 phd and 10^2.75 < S2c < 10^4.3 phd.
  - Both regions also require raw S2 ≥ 645 phd.
- **Plateau:** NEST efficiencies are multiplied by LZ's 96% analysis-cut plateau.
- **Seeds:** every simulation seeds both numpy and NEST's own generator, so a rerun with the same settings gives
  the same events. The flat sample and the coarse scan used in the note were made before NEST's generator was
  seeded, so rerunning them reproduces those samples statistically rather than event by event. The mono-energetic
  runs reproduce event by event.

## Citation

If you use this code or the released table, please cite *[reference]*.

## Licence

MIT; see `LICENSE`.
