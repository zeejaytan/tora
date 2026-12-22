#!/bin/bash
#SBATCH --job-name=tora-agentasm-rescore
#SBATCH --partition=sapphire,cascade
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=/data/gpfs/projects/punim2657/TORA/agent_assembly/logs/%x_%j.log
set -euo pipefail
# agent-assembly ticket 06: score the committed Opus 5.6 poses, and October's runs again beside
# them so both models are read by one scorer. The answer key (tasks_v1/secret) stays on Spartan.
module purge
module load Anaconda3/2024.02-1
eval "$(conda shell.bash hook)"
conda activate /data/gpfs/projects/punim2657/TORA/envs/tora
: "${RUN_DIR:?submit with pr-workspace scripts/new_run.sh}"
source /data/gpfs/projects/punim2657/agent/pr-workspace/scripts/run_from_commit.sh \
    "$CANONICAL" "$SOURCE_COMMIT" "$RUN_DIR"
cd "$SRC"
W=/data/gpfs/projects/punim2657/TORA/agent_assembly
score() { echo "### $2"; python scripts/agent_assembly/score_tasks.py --secret $W/tasks_v1/secret --runs "$1" --out "$RUN_DIR/out/$2"; }
score .scratch/agent-assembly/runs_opus56 opus56
for r in runs_full runs_garf; do
    if [ -d "$W/$r" ]; then score "$W/$r" "october_$r"; else echo "### $r not found in $W"; fi
done
