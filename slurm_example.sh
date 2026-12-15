#!/bin/bash
# Example Slurm batch script for one mono-energetic run (~1 h on 64 cores). Fill in your account and partition.
# Submit from this folder:  sbatch slurm_example.sh EFT2024     (or WS2024)
#SBATCH --job-name=lz230616_mono
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --partition=YOUR_PARTITION
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=sim_mono_%j.log

# sim_mono.py uses every CPU Slurm allocates (os.sched_getaffinity)
python sim_mono.py --widths "${1:-EFT2024}"
