"""Every number quoted in the paper, computed from the logs in runs/ in about a minute.

  python scripts/results.py

Each header names the sections, figures and tables of the paper that the numbers below it support.
"""
import functools
import glob
import json
import math
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)
from icl.analysis import (LR_CHECK, SEEDS, SHIFTS, at_excess, direction_at, frontier_rule, linattn,  # noqa: E402
                          nearest, pcr_ridge_ratio, run)
from icl.data import spectrum  # noqa: E402
from icl.model import GPT2  # noqa: E402

ARMS = ["SGD", "AdamW", "Muon", "Muon, p = 1", "Muon, p = 0"]
LEVELS = (0.05, 0.04, 0.03)  # the matched errors
ONSET = (0.5, 0.3, 0.2, 0.15, 0.1, 0.07)  # higher errors, earlier in training: when do the differences appear?


def header(title):
    print(f"\n== {title}")


def per_seed(values):
    return " ".join(f"{v:+.3f}" for v in values) + f"  (> 0 in {sum(v > 0 for v in values)}/{len(values)})"


def paired_t(d):
    """Paired t-test across seeds: the t statistic and its two-sided p-value (Student t, n - 1 degrees of freedom)."""
    d = np.asarray(d, dtype=float)
    k = len(d) - 1
    t = d.mean() / (d.std(ddof=1) / math.sqrt(len(d)))
    x = np.linspace(abs(t), abs(t) + 1000, 1_000_001)
    density = math.gamma((k + 1) / 2) / (math.sqrt(k * math.pi) * math.gamma(k / 2)) * (1 + x * x / k) ** (-(k + 1) / 2)
    return t, 2 * float(np.trapezoid(density, x))


def ridge_refined(dist):
    """Distance to the nearest ridge with alpha refined between grid points: a parabola in log alpha through the
    grid value nearest the model and its two neighbours."""
    keys = sorted((k for k in dist if k.startswith("ridge_")), key=lambda k: float(k[6:]))
    la, d = np.log([float(k[6:]) for k in keys]), np.array([dist[k] for k in keys])
    i = int(d.argmin())
    if 0 < i < len(d) - 1:
        c = np.polyfit(la[i - 1:i + 2], d[i - 1:i + 2], 2)
        if c[0] > 0:
            return min(d[i], np.polyval(c, -c[1] / (2 * c[0])))
    return d[i]


@functools.lru_cache(maxsize=None)
def scores(arm, seed, level):
    """At the matched error: probe score averaged over directions 3-20, and distances to the nearest reference of
    each family."""
    r = run(arm, seed)
    f = r.at(r.probe, level)
    if f is None:
        return None
    dist = {k: r.at(v, level) for k, v in r.dist.items()}
    return dict(probe=f[2:].mean(), f=f, pcr=nearest(dist, "pcr_"), ridge=nearest(dist, "ridge_"), gd=min(nearest(dist, "gdpre_"), dist["gd1"]),
                ridge_fine=ridge_refined(dist),
                nearest_m=min((k for k in dist if k.startswith("pcr_")), key=dist.get)[4:],
                nearest_a=min((k for k in dist if k.startswith("ridge_")), key=dist.get)[6:])


def setup():
    header("Section 3.1: the task and the model")
    lam = spectrum(20)
    print(f"  strongest / weakest direction variance: {lam[0] / lam[-1]:.0f}; top two directions: "
          f"{lam[:2].sum() / lam.sum():.0%} of the variance")
    model = GPT2()
    total = sum(p.numel() for p in model.parameters())
    hidden = sum(p.numel() for n, p in model.named_parameters() if n.startswith("blocks.") and p.ndim == 2)
    print(f"  GPT-2 parameters: {total / 1e6:.1f}M, of which {1 - hidden / total:.1%} are trained by AdamW under Muon")
    walls = [json.load(open(f)).get("wall") for f in sorted(glob.glob("runs/garg_*/*.json"))]
    logged = [w for w in walls if w]
    print(f"  compute: {sum(logged) / 3600:.0f} CPU core-hours logged over {len(logged)} of the {len(walls)} GPT-2 runs "
          f"(the others did not log wall time)")


def references():
    header("Figure 3a and Sections 3.3, 4.2: the reference curves on probe tasks, and how the query shifts weight the "
           "directions")
    import torch
    from icl.data import eval_prompts
    from icl.estimators import at_every_k, pcr, ridge
    from icl.train import D, EVAL_SEED, N
    lam = spectrum(D)
    probe = eval_prompts(lam, N, EVAL_SEED, SHIFTS)["probe"]
    x, y, j = probe["x"].double(), probe["y"].double(), probe["j"]
    for name, est in (("PCR, m = 11", pcr(torch.tensor(lam), 11)), ("ridge, alpha = 1", ridge(1.0))):
        pred = at_every_k(x, y, est)
        rel = torch.stack([((pred[j == i] - y[j == i]) ** 2).sum(0) / (y[j == i] ** 2).sum(0) for i in range(D)])
        f = 1 - rel[:, 16:].mean(1).numpy()
        print(f"  {name:16s} probe score on directions 12-20: " + " ".join(f"{v:+.2f}" for v in f[11:]))
    for t in (-1.0, 0.5, 1.0):
        q = lam ** (1 - 2 * t); q = q / q.sum()
        print(f"  t = {t:+g}: share of the query variance on direction 1: {q[0]:.1%}; on directions 16-20: {q[15:].sum():.0%}; "
              f"on 12-15: {q[11:15].sum():.0%}; isotropic: {bool(np.allclose(q, q[0]))}")


def matched_errors():
    header("Section 3.3: why the matched errors are 0.05, 0.04 and 0.03 (each run's last error, the matched errors "
           "every seed reaches, and how many directions the nearest PCR uses there)")
    for arm in ARMS:
        last = [run(arm, s).err[-1] for s in SEEDS]
        reached = ", ".join(f"{lv} in {sum(run(arm, s).first_step(lv) is not None for s in SEEDS)}/{len(SEEDS)}"
                            for lv in LEVELS)
        print(f"  {arm:12s} last error {min(last):.3f}-{max(last):.3f}; reaches {reached}")
    m = [int(x["nearest_m"]) for arm in ARMS for s in SEEDS for lv in LEVELS if (x := scores(arm, s, lv))]
    print(f"  nearest PCR_m over every arm, seed and matched error: m = {min(m)}-{max(m)} of 20")


def probe_window():
    header("Table 1 and Appendix B: Muon - AdamW probe score (directions 3-20) when it averages the predictions after "
           "k0 to 40 examples, for every k0 from 1 to 40 (the paper uses k0 = 16)")
    from icl.analysis import ARMS as LOGS
    probe_k = {}
    for arm in ("Muon", "AdamW"):
        for s in SEEDS:
            with open(f"runs/garg_scale/{LOGS[arm].format(s)}.json") as f:
                probe_k[arm, s] = np.array([e["probe_err_k"] for e in json.load(f)["evals"]])
    for lv in LEVELS:
        leads = {}
        for k0 in range(1, 41):
            f = {a: [run(a, s).at(1 - probe_k[a, s][:, :, k0:].mean(2), lv)[2:].mean() for s in SEEDS]
                 for a in ("Muon", "AdamW")}
            leads[k0] = [m - a for m, a in zip(f["Muon"], f["AdamW"])]
        means = [np.mean(d) for d in leads.values()]
        print(f"  error {lv}: mean {min(means):+.3f} to {max(means):+.3f} (k0 = 16: {np.mean(leads[16]):+.3f}); > 0 in at "
              f"least {min(sum(v > 0 for v in d) for d in leads.values())}/{len(SEEDS)} seeds for every k0")


def speed():
    header("Section 4, Figure 2b and Table 2: first step at each matched error (mean, then seeds 10-14)")
    for level in LEVELS:
        cells = []
        for arm in ARMS:
            steps = [run(arm, s).first_step(level) for s in SEEDS]
            if None not in steps:
                cells.append(f"{arm} {np.mean(steps):.0f} ({','.join(map(str, steps))})")
        print(f"  error {level}: " + "   ".join(cells))
    ratio = [np.mean([run("AdamW", s).first_step(lv) for s in SEEDS]) / np.mean([run("Muon", s).first_step(lv) for s in SEEDS])
             for lv in LEVELS]
    print("  AdamW's steps / Muon's (mean over seeds): " + ", ".join(f"{r:.1f} at {lv}" for r, lv in zip(ratio, LEVELS)))


def algorithm():
    S = {(arm, s, lv): scores(arm, s, lv) for arm in ARMS for s in SEEDS for lv in LEVELS}
    keys = (("probe", "probe score"), ("pcr", "distance to PCR"), ("ridge", "distance to ridge"))
    header("Sections 4.1-4.3, Figure 3, Table 2 and Appendix E, at error 0.04: mean +- s.d. over seeds (probe score: directions "
           "3-20), the nearest PCR_m and ridge alpha (Figure 3a), and paired differences")
    for arm in ARMS:
        v = lambda k: np.array([S[arm, s, 0.04][k] for s in SEEDS])
        print(f"  {arm:12s} " + "  ".join(f"{name} {v(k).mean():.3f} +- {v(k).std(ddof=1):.3f}" for k, name in keys)
              + f"  | nearest PCR_m m = {sorted(set(v('nearest_m').tolist()), key=int)}, ridge alpha = "
              f"{sorted(set(v('nearest_a').tolist()))}")
    for a, b in (("Muon", "AdamW"), ("Muon, p = 0", "Muon, p = 1"), ("Muon", "SGD"), ("SGD", "AdamW")):
        for k, name in keys:
            d = [S[a, s, 0.04][k] - S[b, s, 0.04][k] for s in SEEDS]
            t, pv = paired_t(d)
            print(f"  {a} - {b}, {name}: mean {np.mean(d):+.3f}; per seed {per_seed(d)}; paired t = {t:+.1f}, "
                  f"two-sided p = {pv:.3f}")
    header("Sections 4.1-4.3, Table 2 and Appendix E: errors 0.05, 0.04 and 0.03 together (15 seed-error pairs)")
    for a, b in (("Muon", "AdamW"), ("Muon, p = 0", "Muon, p = 1"), ("Muon", "SGD"), ("SGD", "AdamW")):
        pairs = [(S[a, s, lv], S[b, s, lv]) for s in SEEDS for lv in LEVELS if S[a, s, lv] and S[b, s, lv]]
        print(f"  {a} vs {b}: probe score higher in {sum(x['probe'] > y['probe'] for x, y in pairs)}/{len(pairs)}, "
              f"farther from PCR in {sum(x['pcr'] > y['pcr'] for x, y in pairs)}/{len(pairs)}")
    for arm in ARMS:
        reads = [S[arm, s, lv] for s in SEEDS for lv in LEVELS if S[arm, s, lv]]
        print(f"  {arm:12s} closer to ridge than to PCR in {sum(x['pcr'] > x['ridge'] for x in reads)}/{len(reads)} "
              f"(distance to PCR / to ridge {min(x['pcr'] / x['ridge'] for x in reads):.2f}-"
              f"{max(x['pcr'] / x['ridge'] for x in reads):.2f})")
    header("Figure 1 and Section 4.1, at error 0.04: where the probe-score lead comes from (directions 12-15), and the lead "
           "with negative scores clipped to zero")
    for a, b in (("Muon", "AdamW"), ("Muon, p = 0", "Muon, p = 1")):
        lead = np.mean([S[a, s, 0.04]["f"] - S[b, s, 0.04]["f"] for s in SEEDS], 0)
        print(f"  at error 0.04, {a} - {b} probe score on directions 12-15: "
              + " ".join(f"{v:+.2f}" for v in lead[11:15]) + f" (sum {lead[11:15].sum():+.2f}); summed over the other "
              f"directions 3-20: {lead[2:11].sum() + lead[15:].sum():+.2f}")
    for arm in ("Muon", "AdamW"):
        f = np.mean([S[arm, s, 0.04]["f"] for s in SEEDS], 0)
        print(f"  at error 0.04, {arm} probe score on directions 12-15: " + " ".join(f"{v:+.2f}" for v in f[11:15]))
    d = [np.clip(S["Muon", s, 0.04]["f"][2:], 0, None).mean() - np.clip(S["AdamW", s, 0.04]["f"][2:], 0, None).mean()
         for s in SEEDS]
    t, pv = paired_t(d)
    print(f"  at error 0.04, Muon - AdamW probe score over directions 3-20 with negative scores clipped to 0: mean "
          f"{np.mean(d):+.3f}; per seed {per_seed(d)}; paired t = {t:+.1f}, two-sided p = {pv:.3f}")
    header("Section 4.1, Figure 3b and Appendix E: the direction where the probe-score lead peaks, at each matched error (mean over "
           "seeds; how many seeds lead there; average lead over directions 3-20)")
    for a, b in (("Muon", "AdamW"), ("Muon, p = 0", "Muon, p = 1")):
        cells = []
        for lv in (0.5, 0.3, 0.2, 0.15, 0.1, 0.07, 0.05, 0.04, 0.03):
            d = np.array([scores(a, s, lv)["f"] - scores(b, s, lv)["f"] for s in SEEDS])
            k = int(d.mean(0).argmax())
            cells.append(f"{lv}: dir {k + 1} {d.mean(0)[k]:+.2f} ({(d[:, k] > 0).sum()}/{len(d)}, avg {d[:, 2:].mean():+.3f})")
        print(f"  {a} - {b}: " + "; ".join(cells))
    far = [x["gd"] / min(x["pcr"], x["ridge"]) for x in (S[arm, s, 0.04] for arm in ARMS for s in SEEDS)]
    print(f"  at error 0.04, the nearest one-step gradient descent is {min(far):.0f}-{max(far):.0f} times farther than the nearer "
          "of PCR and ridge")


def onset():
    header("Section 4.1 and Appendix E: when the differences appear (seeds closer to ridge than to PCR, nearest ridge alpha, "
           "Muon - AdamW probe score)")
    for lv in ONSET + LEVELS:
        cells = []
        for arm in ("AdamW", "Muon"):
            x = [scores(arm, s, lv) for s in SEEDS]
            alphas = sorted({float(y["nearest_a"]) for y in x})
            cells.append(f"{arm} {sum(y['pcr'] > y['ridge'] for y in x)}/{len(x)}, alpha {alphas[0]:g}-{alphas[-1]:g}")
        d = [scores("Muon", s, lv)["probe"] - scores("AdamW", s, lv)["probe"] for s in SEEDS]
        cells.append(f"Muon - AdamW probe score {np.mean(d):+.3f} (> 0 in {sum(v > 0 for v in d)}/{len(d)})")
        far = [(scores("Muon", s, lv)[k] > scores("AdamW", s, lv)[k]) for s in SEEDS for k in ("pcr", "ridge")]
        cells.append(f"Muon farther than AdamW from PCR {sum(far[0::2])}/5, from ridge {sum(far[1::2])}/5")
        print(f"  error {lv:<5}: " + "   ".join(cells))
    # not in the paper (poster questions): below the lowest error AdamW reaches (0.027-0.029), Muon alone
    for lv in (0.02, 0.015, 0.01):
        x = [y for y in (scores("Muon", s, lv) for s in SEEDS) if y]
        print(f"  error {lv:<5}: Muon alone (AdamW never gets here): closer to ridge than to PCR in "
              f"{sum(y['pcr'] > y['ridge'] for y in x)}/{len(x)} seeds that reach it")


def shifts(level=0.04):
    header(f"Figure 1, Section 4.2, Figure 4 and Appendix E: shifted queries at error {level}")
    q = {(arm, s): run(arm, s).shift_at(level) for arm in ARMS for s in SEEDS}
    print("  error / AdamW's, range over seeds, for each shift t (t < 0: common-ward, t > 0: rare-ward)")
    for arm in ("Muon", "Muon, p = 0", "Muon, p = 1"):
        ratio = np.array([q[arm, s] / q["AdamW", s] for s in SEEDS])
        print(f"  {arm:12s} " + "  ".join(f"t={t:+g}: {ratio[:, i].min():.2f}-{ratio[:, i].max():.2f}"
                                           f" (lower in {(ratio[:, i] < 1).sum()}/{len(SEEDS)})"
                                           for i, t in sorted(enumerate(SHIFTS), key=lambda x: x[1]) if t != 0))
    print("  error - AdamW's at the strongest shifts, paired across seeds")
    for arm in ("Muon", "Muon, p = 0", "Muon, p = 1"):
        for tt in (-1.0, 1.0):
            i = SHIFTS.index(tt)
            base = np.mean([q["AdamW", s][i] for s in SEEDS])
            d = [q[arm, s][i] - q["AdamW", s][i] for s in SEEDS]
            t, p = paired_t(d)
            print(f"  {arm:12s} t = {tt:+g}: AdamW's error {base:.4f}; difference {np.mean(d):+.4f} "
                  f"({np.mean(d) / base:+.0%}), higher in {sum(x > 0 for x in d)}/{len(d)}, paired t = {t:+.1f}, "
                  f"two-sided p = {p:.3f}")
    print("  Figure 4: each seed's error - AdamW's, in % of AdamW's mean error (seeds 10-14)")
    for tt in (-1.0, 1.0):
        i = SHIFTS.index(tt)
        base = np.mean([q["AdamW", s][i] for s in SEEDS])
        for arm in ("Muon, p = 1", "Muon", "Muon, p = 0"):
            d = [100 * (q[arm, s][i] - q["AdamW", s][i]) / base for s in SEEDS]
            print(f"  t = {tt:+g}, {arm:12s} mean {np.mean(d):+.1f}%: " + " ".join(f"{x:+.1f}" for x in d)
                  + f"  (below 0 in {sum(x < 0 for x in d)}/{len(d)})")


def shift_levels():
    header("Section 4.2 and Appendix E: shifted queries at the other matched errors (error - AdamW's at t = -1 and t = +1, paired across seeds)")
    for lv in (0.07,) + LEVELS:
        q = {(arm, s): run(arm, s).shift_at(lv) for arm in ARMS for s in SEEDS}
        cells = []
        for arm in ("Muon", "Muon, p = 0", "Muon, p = 1"):
            for tt in (-1.0, 1.0):
                i = SHIFTS.index(tt)
                base = np.mean([q["AdamW", s][i] for s in SEEDS])
                d = [q[arm, s][i] - q["AdamW", s][i] for s in SEEDS]
                cells.append(f"{arm} t={tt:+g}: {np.mean(d) / base:+.0%} (higher in {sum(x > 0 for x in d)}/5, "
                             f"p = {paired_t(d)[1]:.3f})")
        print(f"  error {lv}: " + "; ".join(cells))


def linear_attention():
    header("Section 4.3, Figure 5 and Appendices B and E: linear attention, PCR fit / ridge fit (averaged over excess losses 0.5 to 0.1) and "
           "rare-ward loss / Adam's (same seed) at excess loss 0.1; median [min-max] over seeds")
    for path in ("runs/linattn.json", "runs/linattn_rotated.json"):
        lam, runs = linattn(path)
        print(f"  {path}")
        by = {(r["arm"], r["seed"]): r for r in runs}
        for a in dict.fromkeys(r["arm"] for r in runs):
            seeds = sorted(s for arm, s in by if arm == a)
            ratio = [pcr_ridge_ratio(by[a, s], lam) for s in seeds]
            rare = [at_excess(by[a, s], by[a, s]["qloss"], 0.1) / at_excess(by["adam", s], by["adam", s]["qloss"], 0.1)
                    for s in seeds]
            print(f"    {a:10s} lr {by[a, seeds[0]]['lr']:<6g} PCR fit / ridge fit {np.median(ratio):.2f} "
                  f"[{min(ratio):.2f}-{max(ratio):.2f}]   rare-ward loss / Adam's {np.median(rare):.2f} "
                  f"[{min(rare):.2f}-{max(rare):.2f}]")
    lam, runs = linattn("runs/linattn.json")
    by = {(r["arm"], r["seed"]): r for r in runs}
    seeds = sorted({s for _, s in by})
    with open("runs/linattn.json") as f:
        data = json.load(f)
    raw = {(r["arm"], r["seed"]): r for r in data["runs"]}
    d, n_ex = len(lam), data["n"]
    rho_star = lam * n_ex / ((n_ex + 1) * lam + lam.sum())
    lam_rare = (1 / lam) * d / (1 / lam).sum()  # queries shifted fully toward rare directions (t = 1)
    dev = []
    for (a, s), r in by.items():  # err = (1/d) sum_j lam_q,j e_j with e_j = 1 - 2 rho_j + rho_j^2 / rho*_j (diagonal Gamma)
        i = int(np.argmax(r["excess"] <= 0.1))
        rho = np.array(raw[a, s]["gain"][i])
        e = 1 - 2 * rho + rho ** 2 / rho_star
        dev.append((abs(np.sum(lam * e) / d / raw[a, s]["loss"][i] - 1), abs(np.sum(lam_rare * e) / d / raw[a, s]["qloss"][i] - 1)))
    dev = np.array(dev)
    print(f"  runs/linattn.json at excess loss 0.1 (Section 4.3): per-direction errors computed from the gains alone give "
          f"the exact loss to within {dev[:, 0].max():.1%} in distribution and {dev[:, 1].max():.1%} on rare-ward queries "
          f"(largest deviation over {len(dev)} runs)")
    print("  runs/linattn.json at single excess losses (Section 4.3, Appendix E): first step at excess loss 0.1, and "
          "PCR fit / ridge fit at 0.1 and at 0.03; min-max over seeds")
    for a in ("sgd", "adam", "muon") + tuple(f"muon_p{p:g}" for p in (1, 0.75, 0.5, 0.25, 0.1, 0)):
        steps = [int(np.argmax(by[a, s]["excess"] <= 0.1)) for s in seeds]  # logged every step
        cells = []
        for lv in (0.1, 0.03):
            if all((by[a, s]["excess"] <= lv).any() for s in seeds):
                v = [pcr_ridge_ratio(by[a, s], lam, levels=[lv]) for s in seeds]
                cells.append(f"at {lv}: {min(v):.2f}-{max(v):.2f}")
            else:
                cells.append(f"at {lv}: not reached")
        print(f"    {a:10s} steps to 0.1: {min(steps)}-{max(steps)}   PCR fit / ridge fit " + "   ".join(cells))


def training_curve():
    header("Appendix B and Figure 6: training loss against the held-out error averaged over all 41 predictions, at each "
           "run's last step")
    dev = [abs(run(arm, s).train_loss[-1] / run(arm, s).err_k[-1].mean() - 1) for arm in ARMS for s in SEEDS]
    print(f"  largest relative difference over {len(dev)} runs: {max(dev):.1%}")


def lr_check():
    header("Appendix B, Table 1 and Figure 7: learning-rate check (seed 10): training loss over steps 1,400-1,500, and "
           "held-out error after 40 examples")
    grids = LR_CHECK  # the rate used in the main runs, and the logs of every rate tried
    probe = {}
    for arm, (used, logs) in grids.items():
        loss = {}
        for lr, path in logs.items():
            r = run(path)
            loss[lr] = r.train_loss[np.isin(r.steps, (1450, 1500))].mean()
            if r.first_step(0.05) is not None and r.first_step(0.05) <= 1500:
                probe[arm, lr] = r.at(r.probe, 0.05)[2:].mean()
        best = min(loss, key=loss.get)
        print(f"  {arm:12s} " + "  ".join(f"{lr:g}: {v:.4f}" for lr, v in loss.items())
              + f"   used {used:g} is {loss[used] / loss[best] - 1:.1%} above the best ({best:g})")
    pairs = [(m, a) for (arm_m, m) in probe if arm_m == "Muon" for (arm_a, a) in probe if arm_a == "AdamW"]
    wins = sum(probe["Muon", m] > probe["AdamW", a] for m, a in pairs)
    slow = [f"{arm} {lr:g}" for arm in ("AdamW", "Muon") for lr in grids[arm][1] if (arm, lr) not in probe]
    print(f"  Muon's probe score at error 0.05 exceeds AdamW's in {wins}/{len(pairs)} pairs of rates (rates that reach "
          f"error 0.05 within 1,500 steps; not reached: {', '.join(slow) or 'none'})")
    print("  Figure 7: held-out error after 40 examples at step 1,500, and (in brackets) the first step at error 0.05 "
          "within 1,500 steps")
    for arm, (used, logs) in grids.items():
        end = {lr: run(path).err[run(path).steps == 1500][0] for lr, path in logs.items()}
        first = {lr: run(path).first_step(0.05) for lr, path in logs.items()}
        best = min(end, key=end.get)
        print(f"  {arm:12s} " + "  ".join(f"{lr:g}: {v:.4f} [{first[lr] if first[lr] and first[lr] <= 1500 else '-'}]"
                                           for lr, v in end.items())
              + f"   used {used:g} is {end[used] / end[best] - 1:.1%} above the best ({best:g})")
    used, logs = grids["Muon"]
    a, b = run(logs[used]), run(logs[0.0025])
    steps = b.steps[(b.steps > 0) & (b.steps <= 1500)]
    ahead = np.array([a.err[a.steps == s][0] < b.err[b.steps == s][0] for s in steps])
    k = int(np.argmin(ahead)) if not ahead.all() else len(ahead)
    print(f"  Muon: the rate used has lower held-out error than 0.0025 at every evaluation from step {steps[0]} to "
          f"{steps[k - 1]}, and at {ahead[k:].sum()} of the {len(ahead) - k} evaluations after that")


def robustness():
    header("Robustness check (Appendix E, '4 with a finer grid'): the ridge grid (eleven values of alpha) is coarser than the PCR "
           "family, so refine alpha between grid points; seeds closer to ridge than to PCR, on the grid -> refined")
    for lv in ONSET + LEVELS:
        cells = []
        for arm in (ARMS if lv in LEVELS else ("AdamW", "Muon")):
            x = [y for y in (scores(arm, s, lv) for s in SEEDS) if y]
            if x:
                cells.append(f"{arm} {sum(y['pcr'] > y['ridge'] for y in x)}/{len(x)} -> "
                             f"{sum(y['pcr'] > y['ridge_fine'] for y in x)}/{len(x)}")
        print(f"  error {lv:<5}: " + "   ".join(cells))


def frontier():
    header("Section 4.2, Figure 4b and Appendix E: queries shifted toward rare directions (t = +1), restricted to the "
           "directions still being learned (reruns in runs/frontier, which reproduce the committed logs exactly)")
    rule = frontier_rule()
    for lv, F in rule.items():
        m = int(np.median([int(scores("AdamW", s, lv)["nearest_m"]) for s in SEEDS]))
        assert F == list(range(m + 1, m + 5)), (lv, m, F)
    print("  frontier = the four directions just past the median number used by AdamW's nearest PCR (checked against "
          "the committed logs)")
    for lv, F in rule.items():
        idx = [j - 1 for j in F]
        out = []
        for field in ("slope_err", "full_err"):
            a = np.array([direction_at("adamw", s, lv, field)[idx].sum() for s in SEEDS])
            m = np.array([direction_at("muon", s, lv, field)[idx].sum() for s in SEEDS])
            d = m - a
            t, pv = paired_t(d)
            out.append(f"{100 * d.mean() / a.mean():+.0f}% (lower in {(d < 0).sum()}/{len(d)}, p = {pv:.3f})")
        a = np.array([direction_at("adamw", s, lv, "qshift") for s in SEEDS])
        m = np.array([direction_at("muon", s, lv, "qshift") for s in SEEDS])
        slope_sum = np.mean([direction_at("adamw", s, lv, "slope_err").sum() for s in SEEDS])
        print(f"  error {lv}: directions {F[0]}-{F[-1]}: Muon - AdamW, slope part {out[0]}; with the offset {out[1]}; "
              f"whole t = +1 query {100 * (m - a).mean() / a.mean():+.1f}%; AdamW's per-direction slope parts sum to "
              f"{slope_sum:.3f} against its whole t = +1 error {a.mean():.3f}")
    lv, idx = 0.04, [j - 1 for j in rule[0.04]]
    a = np.array([direction_at("adamw", s, lv, "slope_err")[idx].sum() for s in SEEDS])
    m = np.array([direction_at("muon", s, lv, "slope_err")[idx].sum() for s in SEEDS])
    print(f"  Figure 4b, error 0.04: per seed {per_seed(100 * (m - a) / a.mean())} (% of AdamW's mean)")
    diff = np.mean([direction_at("muon", s, lv, "slope_err") - direction_at("adamw", s, lv, "slope_err") for s in SEEDS], 0)
    print("  error 0.04, Muon - AdamW slope part by direction 1-20: " + " ".join(f"{v:+.4f}" for v in diff))


def reference_gap():
    header("Section 4.1: how far apart the PCR and ridge references are, on the same held-out prompts and with the same "
           "distance as the models' (mean squared difference of predictions / d, examples 8-40)")
    import torch
    from icl.data import eval_prompts
    from icl.estimators import references as reference_predictions
    from icl.train import D, EVAL_SEED, N
    lam = spectrum(D)
    ev = eval_prompts(lam, N, EVAL_SEED, SHIFTS)
    refs = reference_predictions(ev["test"]["x"], ev["test"]["y"], lam)

    def gap(a, b):
        return float((((refs[a] - refs[b]) ** 2).mean(0) / D)[8:].mean())
    for a, b in (("pcr_11", "ridge_1"), ("pcr_12", "ridge_1"), ("pcr_10", "pcr_11"), ("ridge_1", "ridge_3")):
        print(f"  {a} vs {b}: {gap(a, b):.4f}")
    by_k = (((refs["pcr_11"] - refs["ridge_1"]) ** 2).mean(0) / D).numpy()
    print("  pcr_11 vs ridge_1 at single numbers of examples k (Section 3.3, Table 1 and Appendix B: why the distances start at 8): "
          + "  ".join(f"{k}: {by_k[k]:.4f}" for k in (1, 2, 4, 6, 8)) + f"; any k from 8 to 40: {by_k[8:].min():.4f}-"
          f"{by_k[8:].max():.4f}")
    for lv in LEVELS:
        reads = [x for arm in ARMS for s in SEEDS if (x := scores(arm, s, lv))]
        near = min(min(x["pcr"], x["ridge"]) for x in reads)
        print(f"  error {lv}: smallest distance from any model (every arm and seed) to its nearer reference: {near:.4f}")


def holm(level=0.04, alpha=0.05):
    header(f"Section 3.3, Table 3 and Appendix E: Holm's correction at level {alpha} over the seven paired tests at error "
           f"{level} behind the abstract")
    diffs = {}
    for k, name in (("probe", "probe score"), ("pcr", "distance to PCR")):
        diffs[f"Muon - AdamW, {name}"] = [scores("Muon", s, level)[k] - scores("AdamW", s, level)[k] for s in SEEDS]
    for tt, name in ((-1.0, "t = -1 query"), (1.0, "whole t = +1 query")):
        i = SHIFTS.index(tt)
        diffs[f"Muon - AdamW, {name}"] = [run("Muon", s).shift_at(level)[i] - run("AdamW", s).shift_at(level)[i]
                                          for s in SEEDS]
    idx = [j - 1 for j in frontier_rule()[level]]
    for field, name in (("slope_err", "frontier, odd part"), ("full_err", "frontier, whole prediction")):
        diffs[f"Muon - AdamW, {name}"] = [direction_at("muon", s, level, field)[idx].sum()
                                          - direction_at("adamw", s, level, field)[idx].sum() for s in SEEDS]
    diffs["SGD - AdamW, distance to PCR"] = [scores("SGD", s, level)["pcr"] - scores("AdamW", s, level)["pcr"]
                                             for s in SEEDS]
    ps = sorted((paired_t(d)[1], name) for name, d in diffs.items())
    passed, stopped = 0, False
    for i, (pv, name) in enumerate(ps):
        bound = alpha / (len(ps) - i)
        if stopped:
            verdict = "not significant (the procedure has stopped)"
        elif pv <= bound:
            verdict, passed = "passes", passed + 1
        else:
            verdict, stopped = "fails", True
        print(f"  {i + 1}. {name}: p = {pv:.3f} against {alpha} / {len(ps) - i} = {bound:.4f}, {verdict}")
    print(f"  {passed} of {len(ps)} pass")


if __name__ == "__main__":
    setup()
    matched_errors()
    probe_window()
    speed()
    algorithm()
    references()
    reference_gap()
    onset()
    shifts()
    shift_levels()
    frontier()
    linear_attention()
    training_curve()
    lr_check()
    robustness()
    holm()
