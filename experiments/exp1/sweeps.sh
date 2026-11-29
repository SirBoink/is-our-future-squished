#!/usr/bin/env bash
# experiment 1 sensitivity runs: other bank sharpness k, the other control width rule, and other firing rates.
# each one is an experiments/exp1/recover.py run with 3 splits x 2 spike draws (about 2.5 min each, ~30 min in all), and it
# writes experiments/exp1/runs/<setting>/. the script stops at the first error.
set -e
for setting in "k=1" "k=2" "k=8" "rule=mean" "k=1 rule=mean" "k=2 rule=mean" "k=8 rule=mean" \
               "peak_hz=2" "peak_hz=5" "peak_hz=20" "baseline_hz=5" "baseline_hz=0.5 peak_hz=2"; do
    echo "=== $setting ==="
    pixi run python experiments/exp1/recover.py $setting splits=3 draws=2
done
