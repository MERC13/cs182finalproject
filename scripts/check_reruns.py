"""Rerun the seed-10 GPT-2 run of every optimizer for 100 steps with its command from jobs.txt, and check that it
reproduces the committed log exactly (about 15 minutes on 4 cores).

  python scripts/check_reruns.py
"""
import json
import os
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
STEPS = 100


def rerun(args, tmp):
    """Train for STEPS steps into tmp and compare every logged value with the committed log at the shared steps."""
    log = args[args.index("--out") + 1]
    args = list(args)
    args[args.index("--steps") + 1] = str(STEPS)
    args[args.index("--out") + 1] = os.path.join(tmp, os.path.basename(log))
    subprocess.run([sys.executable, "-m", "icl.train", *args], check=True, capture_output=True)
    new = {r["step"]: r for r in json.load(open(args[args.index("--out") + 1]))["evals"]}
    old = {r["step"]: r for r in json.load(open(log))["evals"]}
    steps = sorted(set(new) & set(old))
    differ = [(s, k) for s in steps for k in sorted(set(new[s]) & set(old[s])) if new[s][k] != old[s][k]]
    return log, steps, differ


if __name__ == "__main__":
    jobs = [line.split() for line in open("jobs.txt")
            if not line.startswith("#") and "runs/garg_scale/" in line and "--seed 10 " in line]
    with tempfile.TemporaryDirectory() as tmp, ThreadPoolExecutor(4) as pool:
        results = list(pool.map(lambda args: rerun(args, tmp), jobs))
    for log, steps, differ in results:
        print(f"{log}: {'identical' if not differ else 'DIFFERS at ' + str(differ[:4])} (steps {steps})")
    sys.exit(any(differ for _, _, differ in results))
