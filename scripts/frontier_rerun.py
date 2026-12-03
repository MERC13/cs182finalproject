"""Rerun one committed GPT-2 run with its exact command (icl.train, same seed, 1 thread) up to the last logged step
we need, evaluating only at the logged query-shift steps that bracket the matched errors 0.15-0.03.

At each of those steps:
  1. the repo's own evaluate() runs, and every value is checked against the committed log (must match exactly);
  2. a per-direction query test on the SAME 256 tasks and contexts as Figure 4: the t = +1 (rare-ward) query, keeping
     only coordinate j (j = 1..20), with both signs. slope = (pred(+x) - pred(-x)) / 2 is the part of the prediction
     that follows the query along j; offset = (pred(+x) + pred(-x)) / 2 is the part that does not.
Training itself is untouched: the training loop, sampler, seed and thread count are the repo's. The steps to
evaluate (runs/frontier/need_steps.json) are the committed log's query-shift steps that bracket each matched error.
Output: runs/frontier/dir_<key>_s<seed>.json. One run takes 1-4 hours on one CPU thread.

  python scripts/frontier_rerun.py adamw 10
"""
import json, math, os, sys
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)
import icl.train as T
from icl.data import spectrum, scale, shifted, tasks

key, seed = sys.argv[1], int(sys.argv[2])
OUTDIR = "runs/frontier"
committed = json.load(open(f"runs/garg_scale/{key}_s{seed}.json"))
old = {e["step"]: e for e in committed["evals"]}
NEED = sorted(json.load(open(os.path.join(OUTDIR, "need_steps.json")))[f"{key}_{seed}"])
cmd = [l.split() for l in open("jobs.txt") if f"runs/garg_scale/{key}_s{seed}.json" in l][0]
cmd[cmd.index("--steps") + 1] = str(NEED[-1])
cmd[cmd.index("--out") + 1] = os.path.join(OUTDIR, f"tmp_{key}_s{seed}.json")
assert "--threads" not in cmd  # committed runs used the default, 1 thread

# Rebuild the Figure 4 tasks, contexts and t = +1 queries exactly as icl.data.eval_prompts draws them.
lam = spectrum(T.D)
g = torch.Generator().manual_seed(T.EVAL_SEED)
A = scale(lam); d, n = T.D, T.N
torch.randn(1000, n, d, generator=g); torch.randn(1000, d, generator=g)          # test prompts
torch.randn(d * 64, n, d, generator=g)                                             # probe prompts
context = torch.randn(256, n - 1, d, generator=g) @ A
zq = torch.randn(256, 1, d, generator=g)
w = torch.randn(256, d, generator=g)
xq1 = zq @ scale(shifted(lam, 1.0))                                                # (256, 1, d): t = +1 queries
ev_check = T.eval_prompts(lam, n, T.EVAL_SEED, T.SHIFTS)["shift"]
assert torch.equal(ev_check["x"][T.SHIFTS.index(1.0)], torch.cat([context, xq1], 1))
assert torch.equal(ev_check["y"][T.SHIFTS.index(1.0)], tasks(torch.cat([context, xq1], 1), w))

@torch.no_grad()
def direction_test(model):
    model.eval()
    out = dict(slope_err=[], full_err=[], offset_sq=[], y_sq=[])
    for j in range(d):
        q = torch.zeros_like(xq1); q[..., j] = xq1[..., j]
        preds, ys = [], []
        for s in (1.0, -1.0):
            x = torch.cat([context, s * q], 1); y = tasks(x, w)
            preds.append(T.predict(model, x, y)[:, -1].double()); ys.append(y[:, -1].double())
        slope, offset = (preds[0] - preds[1]) / 2, (preds[0] + preds[1]) / 2
        out["slope_err"].append(float(((slope - ys[0]) ** 2).mean()))
        out["full_err"].append(float(0.5 * (((preds[0] - ys[0]) ** 2).mean() + ((preds[1] - ys[1]) ** 2).mean())))
        out["offset_sq"].append(float((offset ** 2).mean()))
        out["y_sq"].append(float((ys[0] ** 2).mean()))
    model.train()
    return out

record, steps_iter, mism = [], iter(NEED), []
orig_evaluate = T.evaluate
def evaluate(model, ev, ref_names, ref_preds, shift):
    step = next(steps_iter)
    res = orig_evaluate(model, ev, ref_names, ref_preds, shift)
    for k, v in res.items():
        if old[step].get(k) != v:
            mism.append((step, k))
    rec = dict(step=step, matches_committed=not any(s == step for s, _ in mism), qshift_err=res.get("qshift_err"))
    rec.update(direction_test(model))
    record.append(rec)
    json.dump(dict(run=f"{key}_s{seed}", command=cmd, records=record, mismatches=mism),
              open(os.path.join(OUTDIR, f"dir_{key}_s{seed}.json"), "w"))
    print(f"{key} s{seed} step {step}: matches committed log = {rec['matches_committed']}", flush=True)
    return res

T.evaluate = evaluate
T.eval_steps = lambda steps: set(NEED)
T.torch.save = lambda *a, **k: None   # do not write a second copy of the weights
sys.argv = ["icl.train"] + cmd
T.main()
os.remove(os.path.join(OUTDIR, f"tmp_{key}_s{seed}.json"))
print(f"{key} s{seed} done; mismatches: {mism}", flush=True)
