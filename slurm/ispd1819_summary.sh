#!/bin/bash
#SBATCH -N 1
#SBATCH -p <cpu-partition>
#SBATCH --ntasks-per-node=1
#SBATCH -t 00:30:00
#SBATCH -A <account>
#SBATCH -o logs/ispd1819_summary_%j.out
#SBATCH -J i1819sum
# ISPD'18/19 new flow: final tables (ispd1819_summary.py) -> experiments/ispd1819/SUMMARY.md, summary.csv and
# RESULTS/ISPD1819_NEWFLOW_tables.md. Submitted with --dependency=afterany on every job of the chain; it can be
# re-run by hand at any time (it only reads json files).
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
PY=${PYTHON:-python3}
$PY ispd1819_summary.py summary --root experiments/ispd1819 --results_dir RESULTS
echo "=== jobs of the chain ==="
sacct -X -n -o JobID,JobName%12,State,Elapsed,ExitCode --name=i1819prep,i1819igr,i1819gr,i1819dr,i1819sum 2>/dev/null | tail -60
echo "=== done $(date) ==="
