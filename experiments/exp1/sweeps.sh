#!/usr/bin/env bash
# script for experiment 1, running the sensitivity runs, which use other bank sharpnesses k, the other control
# width rule, and other firing rates.
# Each one is an experiments/exp1/recover.py run with 3 splits x 2 spike draws, which takes about 2.5 min each and
# about 30 min in all, and each one writes experiments/exp1/runs/<setting>/, while the script stops at the first
# error.
set -e
for setting in "k=1" "k=2" "k=8" "rule=mean" "k=1 rule=mean" "k=2 rule=mean" "k=8 rule=mean" \
               "peak_hz=2" "peak_hz=5" "peak_hz=20" "baseline_hz=5" "baseline_hz=0.5 peak_hz=2"; do
    echo "=== $setting ==="
    pixi run python experiments/exp1/recover.py $setting splits=3 draws=2
done
