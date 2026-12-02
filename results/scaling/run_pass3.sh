#!/bin/zsh
# Pass 3 training: one job per line of jobs_pass3.txt x seeds 101-103, 10 at a time.
cd "$(dirname "$0")/../.."
export OMP_NUM_THREADS=1
while read alg n cap variant tmax; do
  for seed in 101 102 103; do
    extra=()
    [[ $cap != - ]] && extra+=(--channel-capacity $cap)
    [[ $variant != - ]] && extra+=(--variant $variant)
    print -r -- "venv/bin/python training/train_all.py --profile improved --alg $alg --seed $seed --regime coordinated --scenario volatile --n-agents $n --t_max $tmax ${extra[*]} > results/scaling/logs/p3_${alg}_${variant}_n${n}_c${cap}_s${seed}.log 2>&1"
  done
done < results/scaling/jobs_pass3.txt | xargs -P 10 -I{} zsh -c '{}'
echo "pass3 training done $(date)"
