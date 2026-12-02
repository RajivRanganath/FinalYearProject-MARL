#!/bin/zsh
# Pass 3 training, memory-aware: start a queued run only while the running
# runs fit in BUDGET units (one N=32 run ~2 GB = 1 unit, an N=64 run = 2).
# Replaces the xargs -P 10 launcher, which overflowed 16 GB of RAM.
# When training is done, opens final seeds 75001-75030 once.
cd "$(dirname "$0")/../.."
export OMP_NUM_THREADS=1
BUDGET=${BUDGET:-5}
QUEUE=(
  "iql 32 - - 180000 102" "iql 32 - - 180000 103"
  "qtran 32 - - 180000 101" "qtran 32 - - 180000 102" "qtran 32 - - 180000 103"
  "qmix 32 - mf 180000 101" "qmix 32 - mf 180000 102" "qmix 32 - mf 180000 103"
  "mappo 32 - tuned 360000 101" "mappo 32 - tuned 360000 102" "mappo 32 - tuned 360000 103"
  "mappo 16 - tuned 360000 101" "mappo 16 - tuned 360000 102" "mappo 16 - tuned 360000 103"
  "qmix 64 - - 180000 101" "qmix 64 - - 180000 102" "qmix 64 - - 180000 103"
)

load() {
  ps -axo stat=,command= | awk '/main\.py --config/ && $1 !~ /^T/ {n += /num_agents=64/ ? 2 : 1} END {print n+0}'
}

# Runs paused with SIGSTOP to relieve memory resume first, before any new run starts.
for pid in ${=PAUSED}; do
  until (( $(load) + 1 <= BUDGET )); do sleep 60; done
  echo "$(date '+%H:%M') resume $pid"
  kill -CONT $pid
  sleep 180
done

for job in $QUEUE; do
  read alg n cap variant tmax seed <<< "$job"
  w=$(( n == 64 ? 2 : 1 ))
  until (( $(load) + w <= BUDGET )); do sleep 60; done
  extra=()
  [[ $cap != - ]] && extra+=(--channel-capacity $cap)
  [[ $variant != - ]] && extra+=(--variant $variant)
  echo "$(date '+%H:%M') start $job"
  venv/bin/python training/train_all.py --profile improved --alg $alg --seed $seed --regime coordinated \
    --scenario volatile --n-agents $n --t_max $tmax $extra \
    > results/scaling/logs/p3_${alg}_${variant}_n${n}_c${cap}_s${seed}.log 2>&1 &
  sleep 180  # let it allocate its replay buffer before measuring load again
done
until (( $(load) == 0 )) && ! pgrep -f "train_all.py --profile" > /dev/null; do sleep 60; done
echo "$(date '+%H:%M') training done"
venv/bin/python deployment/evaluate_scaling_pass3.py > results/scaling/logs/eval_pass3.log 2>&1
echo "$(date '+%H:%M') eval rc=$?"
