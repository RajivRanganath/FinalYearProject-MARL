"""Pass 4 launcher: tuned-threshold selection, QMIX seeds 104-105, curriculum MAPPO chains,
then the one-time final evaluation. Keeps Windows awake while running.

    venv\\Scripts\\python.exe results\\scaling\\run_pass4.py
"""

from concurrent.futures import ThreadPoolExecutor
import ctypes
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
LOGS = ROOT / "results" / "scaling" / "logs"
PY = sys.executable
ENV = {**os.environ, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
WORKERS = 8  # 6-core/12-thread Ryzen, 31 GB: N=64 QMIX ~4 GB, others ~2 GB
COMMON = ["--profile", "improved", "--regime", "coordinated", "--scenario", "volatile"]


def log(msg: str) -> None:
    print(f"{time.strftime('%H:%M')} {msg}", flush=True)


def run(args: list, name: str) -> int:
    log(f"start {name}")
    with open(LOGS / f"p4_{name}.log", "w") as out:
        rc = subprocess.call([PY, *args], cwd=ROOT, env=ENV, stdout=out, stderr=subprocess.STDOUT)
    log(f"end {name} rc={rc}")
    return rc


def train(alg: str, n: int, seed: int, t_max: int, *extra: str) -> int:
    name = f"{alg}{'_curriculum' if extra else ''}_n{n}_s{seed}"
    return run(["training/train_all.py", *COMMON, "--alg", alg, "--seed", str(seed), "--n-agents", str(n),
                "--t_max", str(t_max), *extra], name)


def selected(n: int, stem: str, seed: int) -> str:
    runs = sorted((ROOT / "results" / "scaling" / "runs" / f"n{n}" / stem / f"seed{seed}").glob("*/summary.json"))
    s = json.loads(runs[-1].read_text())
    if s["status"] != "SUCCESS":
        raise RuntimeError(f"{runs[-1]} status {s['status']}")
    return str(ROOT / s["selected_checkpoint"]["checkpoint"].replace(":", "-"))  # Mac-era dirs had ':'


def chain(seed: int) -> int:
    init = selected(4, "mappo", seed)
    for n, t_max in ((8, 120000), (16, 120000), (32, 240000)):
        if train("mappo", n, seed, t_max, "--variant", "curriculum", "--init-agent", init):
            return 1
        init = selected(n, "mappo_curriculum", seed)
    return 0


def main() -> None:
    ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)  # ES_CONTINUOUS | ES_SYSTEM_REQUIRED
    with ThreadPoolExecutor(WORKERS) as pool:
        jobs = [pool.submit(run, ["deployment/evaluate_scaling_pass4.py", "--select-threshold"], "threshold_selection")]
        jobs += [pool.submit(chain, s) for s in (101, 102, 103)]  # long chains first
        jobs += [pool.submit(train, "qmix", n, s, 180000) for n in (64, 32, 16) for s in (104, 105)]
        rcs = [j.result() for j in jobs]
    log(f"training done rcs={rcs}")
    if any(rcs):
        log("not opening final seeds: a job failed")
        sys.exit(1)
    rc = run(["deployment/evaluate_scaling_pass4.py"], "eval")
    log(f"eval rc={rc}")


if __name__ == "__main__":
    main()
