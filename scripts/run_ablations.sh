#!/bin/zsh
# Resumable CNN ablations (100% data, seeds 0-2). Each seed is its own run, and a
# (run, seed) already in results/cnn/results.csv is skipped, so after an interruption
# just run this again: the most you lose is the seed that was training at the time.
#
#   zsh scripts/run_ablations.sh
cd "${0:A:h}/.." || exit 1
source .venv/bin/activate
mkdir -p logs

# tag (as written in results.csv)  -> extra args
typeset -A ABL=(
  specaug0_clip3s           "--no-specaug"
  specaug1_clip1s           "--clip_sec 1"
  specaug1_clip2s           "--clip_sec 2"
  specaug1_clip3s_randsplit "--split random"
)
ORDER=(specaug0_clip3s specaug1_clip1s specaug1_clip2s specaug1_clip3s_randsplit)

done_already() {  # tag seed
  python - "$1" "$2" <<'EOF'
import sys, pandas as pd
from pathlib import Path
p = Path("results/cnn/results.csv")
if not p.exists(): sys.exit(1)
d = pd.read_csv(p)
hit = d[(d.run == sys.argv[1]) & (d.subset_pct == 100) & (d.seed == int(sys.argv[2]))]
sys.exit(0 if len(hit) else 1)
EOF
}

# Keep the Mac awake for as long as this script runs.
caffeinate -ims -w $$ &

for tag in $ORDER; do
  for seed in 0 1 2; do
    if done_already $tag $seed; then
      echo "skip $tag seed $seed (already in results.csv)"
      continue
    fi
    echo "=== $tag seed $seed ($(date +%H:%M)) ===" | tee -a logs/ablations.log
    python -u -m src.cnn.train_cnn --subsets 100 --seeds $seed ${=ABL[$tag]} 2>&1 | tee -a logs/ablations.log
    (( ${pipestatus[1]} == 0 )) || { echo "FAILED: $tag seed $seed"; exit 1; }
  done
done
echo "ALL ABLATIONS DONE $(date +%H:%M)"
