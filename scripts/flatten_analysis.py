"""GPT-2 flattening test: Muon with its update's singular values raised to p, all at learning rate 5e-4 (the same
learning rate and update size as p = 1), against the existing arms. Read-only on the repo; works on partial logs."""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
sys.path[:0] = [ROOT, ROOT + "/scripts"]
import numpy as np  # noqa: E402
import icl.analysis as A  # noqa: E402

NEW = {"p = 0, lr 5e-4": "../flatten/muon_p0_lr0.0005_s{}", "p = 0.1, lr 5e-4": "../flatten/muon_p0.1_lr0.0005_s{}",
       "p = 0.25, lr 5e-4": "../flatten/muon_p0.25_lr0.0005_s{}", "p = 0.5, lr 5e-4": "../flatten/muon_p0.5_lr0.0005_s{}"}
A.ARMS.update(NEW)
import results as R  # noqa: E402  (uses A.run, so the new arms resolve)

ORDER = ["AdamW", "Muon, p = 1", "p = 0.5, lr 5e-4", "p = 0.25, lr 5e-4", "p = 0.1, lr 5e-4", "p = 0, lr 5e-4",
         "Muon, p = 0", "Muon"]
LV = (0.05, 0.04, 0.03)


def seeds(arm):
    out = []
    for s in A.SEEDS:
        p = f"runs/garg_scale/{A.ARMS[arm].format(s)}.json"
        if os.path.exists(p):
            out.append(s)
    return out


def status(arm, s):
    import json
    d = json.load(open(f"runs/garg_scale/{A.ARMS[arm].format(s)}.json"))
    return d["status"], d["evals"][-1]["step"], d["evals"][-1]["test_err_k"][-1]


print("== progress")
for arm in NEW:
    print(f"  {arm:18s}", "  ".join(f"s{s} {st[:7]} step {k} err {e:.3f}" for s in seeds(arm) for st, k, e in [status(arm, s)]))

print("\n== steps to each error (mean, per seed)")
for arm in ORDER:
    ss = seeds(arm)
    row = []
    for lv in LV:
        st = [A.run(arm, s).first_step(lv) for s in ss]
        row.append(f"{lv}: " + (f"{np.mean(st):.0f} {st}" if st and all(x is not None for x in st) else f"{st}"))
    print(f"  {arm:18s} " + "   ".join(row))

print("\n== at error 0.04: probe score (dirs 3-20), distance to nearest PCR and ridge; ridge-vs-PCR over 0.05-0.03")
for arm in ORDER:
    ss = seeds(arm)
    S = [R.scores(arm, s, 0.04) for s in ss]
    S = [x for x in S if x]
    reads = [R.scores(arm, s, lv) for s in ss for lv in LV]
    reads = [x for x in reads if x]
    if not S:
        print(f"  {arm:18s} (not at 0.04 yet)")
        continue
    v = lambda k: np.array([x[k] for x in S])
    closer = sum(x["ridge"] < x["pcr"] for x in reads)
    ratio = [x["pcr"] / x["ridge"] for x in reads]
    print(f"  {arm:18s} n={len(S)}  probe {v('probe').mean():.3f} +- {v('probe').std(ddof=1) if len(S) > 1 else 0:.3f}"
          f"  PCR {v('pcr').mean():.4f}  ridge {v('ridge').mean():.4f}  closer to ridge in {closer}/{len(reads)}"
          f" (PCR/ridge {min(ratio):.2f}-{max(ratio):.2f})  nearest m {sorted(set(x['nearest_m'] for x in S))}")

print("\n== paired by seed against Muon, p = 1 (same learning rate), at 0.04")
for arm in ["p = 0, lr 5e-4", "p = 0.1, lr 5e-4", "p = 0.25, lr 5e-4", "p = 0.5, lr 5e-4"]:
    ss = [s for s in seeds(arm) if R.scores(arm, s, 0.04)]
    if len(ss) < 2:
        continue
    for k in ("probe", "pcr", "ridge"):
        d = [R.scores(arm, s, 0.04)[k] - R.scores("Muon, p = 1", s, 0.04)[k] for s in ss]
        t, p = R.paired_t(d)
        print(f"  {arm} - p = 1, {k:6s}: {R.per_seed(d)}  t = {t:+.1f}, P = {p:.3f}")
    wins = [(R.scores(arm, s, lv)["probe"] > R.scores("Muon, p = 1", s, lv)["probe"],
             R.scores(arm, s, lv)["pcr"] > R.scores("Muon, p = 1", s, lv)["pcr"])
            for s in ss for lv in LV if R.scores(arm, s, lv)]
    print(f"    over 0.05-0.03: probe higher in {sum(a for a, _ in wins)}/{len(wins)}, farther from PCR in {sum(b for _, b in wins)}/{len(wins)}")

print("\n== query shift at 0.04, % vs AdamW (t = -1 common, t = +1 rare, whole query)")
i_m, i_p = A.SHIFTS.index(-1.0), A.SHIFTS.index(1.0)
for arm in ORDER[1:]:
    ss = [s for s in seeds(arm) if A.run(arm, s).shift_at(0.04) is not None]
    if not ss:
        continue
    for i, name in ((i_m, "t=-1"), (i_p, "t=+1")):
        base = np.mean([A.run("AdamW", s).shift_at(0.04)[i] for s in ss])
        d = [100 * (A.run(arm, s).shift_at(0.04)[i] - A.run("AdamW", s).shift_at(0.04)[i]) / base for s in ss]
        tp = R.paired_t(d) if len(d) > 1 else (np.nan, np.nan)
        print(f"  {arm:18s} {name}: {np.mean(d):+.1f}%  per seed {' '.join(f'{x:+.0f}' for x in d)}  P = {tp[1]:.3f}")
