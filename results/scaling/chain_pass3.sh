#!/bin/zsh
# Wait for pass-3 training and hybrid selection, then open final seeds 75001-75030 once.
cd "$(dirname "$0")/../.."
while pgrep -f run_pass3.sh > /dev/null || [[ ! -f results/scaling/pass3_hybrid_selection.json ]]; do sleep 60; done
OMP_NUM_THREADS=1 venv/bin/python deployment/evaluate_scaling_pass3.py > results/scaling/logs/eval_pass3.log 2>&1
echo "eval rc=$? $(date)"
