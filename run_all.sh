#!/bin/bash
# Reproduce the figures and tables of the note.
#
#   ./run_all.sh            analysis only (needs the simulation outputs in data/)
#   ./run_all.sh --sim      run the NEST simulations first (several CPU-hours; better on a cluster,
#                           see slurm_example.sh)
#
# Each analysis step writes its printed numbers to data/<script>.log.
set -euo pipefail
cd "$(dirname "$0")"
PY=${PYTHON:-python}

if [[ "${1:-}" == "--sim" ]]; then
    $PY sim_flat.py                          # data/flat_events/ev_1..20.npz       (10^7 events)
    $PY sim_mono.py --widths EFT2024         # data/nest_mono_EFT2024.npz           (211 x 10^6 events)
    $PY sim_mono.py --widths WS2024          # data/nest_mono_EFT2024y_WS2024w.npz  (211 x 10^6 events)
    $PY sim_scan.py                          # data/nest_scan_EFT2024y_WS2024w.csv  (1.1 x 10^7 events)
fi

for s in plot_eff plot_s1s2 table_eff_edges fits fits_rodd; do
    echo "== $s"
    $PY $s.py | tee data/$s.log
done
