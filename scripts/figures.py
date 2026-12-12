"""The paper's figures, from the logs in runs/. Writes figures/*.pdf.

  python scripts/figures.py
"""
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)
from icl.analysis import (LR_CHECK, SEEDS, SHIFTS, at_excess, direction_at, frontier_rule, linattn,  # noqa: E402
                          pcr_ridge_ratio, run)
from icl.data import eval_prompts, spectrum  # noqa: E402
from icl.estimators import at_every_k, pcr, ridge  # noqa: E402
from icl.train import D, EVAL_SEED, N  # noqa: E402

OUT = "figures"
NO_DATE = {"CreationDate": None}  # PDFs without a timestamp, so reruns on one machine are byte-identical
W = 5.5  # text width, inches
LEVELS = (0.05, 0.04, 0.03)  # the matched errors
ORDER = ["SGD", "AdamW", "Muon, p = 1", "Muon"]
COL = {"SGD": "#1baf7a", "AdamW": "#eb6834", "Muon": "#2a78d6", "Muon, p = 1": "#6f6e69", "Muon, p = 0": "#163d6e"}
LS = {"SGD": "-", "AdamW": "-", "Muon": "-", "Muon, p = 1": "--", "Muon, p = 0": "-"}
NAME = {"SGD": "SGD", "AdamW": "AdamW", "Muon": "Muon", "Muon, p = 1": "Muon, $p{=}1$", "Muon, p = 0": "Muon, $p{=}0$"}
SHORT = {**NAME, "Muon, p = 1": "Muon\n$p{=}1$", "Muon, p = 0": "Muon\n$p{=}0$"}  # two-line tick labels
INK, INK2, GRID, BAND = "#0b0b0b", "#52514e", "#e4e3df", "#efeeea"

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times", "Nimbus Roman", "STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 8.5, "axes.titlesize": 9, "axes.labelsize": 8.5, "legend.fontsize": 8, "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5, "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 1.6,
    "axes.edgecolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "axes.labelcolor": INK, "text.color": INK,
    "axes.titlelocation": "left", "axes.titleweight": "bold", "axes.titlepad": 6, "savefig.bbox": "tight",
    "savefig.pad_inches": 0.03,
})


def grid(ax, axis="y"):
    ax.grid(axis=axis, color=GRID, lw=0.6)
    ax.set_axisbelow(True)


def legend_row(fig, arms, y=1.0):
    """One legend for the whole figure, in a row above the panel titles."""
    handles = [plt.Line2D([], [], color=COL[a], ls=LS[a], lw=1.8) for a in arms]
    fig.legend(handles, [NAME[a] for a in arms], loc="lower center", ncol=len(arms), frameon=False,
               bbox_to_anchor=(0.5, y), handlelength=2.2, columnspacing=1.8)


def band(ax, x, m, sd, arm):
    ax.plot(x, m, LS[arm], color=COL[arm], lw=1.6)
    ax.fill_between(x, np.maximum(m - sd, 1e-3), m + sd, color=COL[arm], alpha=0.16, lw=0)


def curves(arm):
    """Steps reached by every seed, and the error after 40 examples of each seed at those steps."""
    runs = [run(arm, s) for s in SEEDS]
    last = min(r.steps[-1] for r in runs)
    return runs[0].steps[runs[0].steps <= last], np.array([r.err[r.steps <= last] for r in runs])


def steps_axis(ax):
    ax.set_xlim(0, 4000)
    ax.set_xticks([0, 1000, 2000, 3000, 4000], ["0", "1k", "2k", "3k", "4k"])


def fig_loss():
    """Figure 2: held-out error during training, and the steps each optimizer needs to reach error 0.04."""
    fig, axs = plt.subplots(1, 2, figsize=(W, 2.05), gridspec_kw=dict(width_ratios=[1.1, 1]))
    ax = axs[0]
    ax.axhspan(min(LEVELS), max(LEVELS), color=BAND, lw=0, zorder=0)
    for arm in ORDER:
        steps, err = curves(arm)
        band(ax, steps, err.mean(0), err.std(0, ddof=1), arm)
    ax.set_yscale("log"); ax.set_ylim(0.008, 1.1)
    ax.set_yticks([0.01, 0.03, 0.1, 0.3, 1.0], ["0.01", "0.03", "0.1", "0.3", "1"]); ax.minorticks_off()
    ax.axhline(0.04, color=INK, lw=0.7, ls=(0, (1, 1.5)), zorder=1)
    ax.text(80, 0.043, "0.04", fontsize=7, ha="left", va="bottom", color=INK)
    ax.set_ylabel("held-out (validation) error"); ax.set_xlabel("training step")
    ax.set_title("(a) Error after 40 examples"); steps_axis(ax); grid(ax)
    ax = axs[1]
    order = ["Muon", "Muon, p = 0", "Muon, p = 1", "AdamW", "SGD"]  # fastest on top
    first = {a: np.array([run(a, s).first_step(0.04) for s in SEEDS], float) for a in order}
    for i, a in enumerate(order):
        F = first[a]
        ax.barh(i, F.mean(), height=0.58, color=COL[a], zorder=2)
        ax.plot([F.min(), F.max()], [i, i], color=INK, lw=1.0, solid_capstyle="butt", zorder=3)
        label = f"{F.mean():,.0f}" + (f" ({F.mean() / first['Muon'].mean():.1f}$\\times$ Muon)" if a == "AdamW" else "")
        ax.text(F.max() + 70, i, label, va="center", fontsize=7.5)
    ax.set_yticks(range(len(order)), [NAME[a] for a in order]); ax.invert_yaxis(); ax.tick_params(axis="y", length=0)
    ax.set_xlim(0, 4700); ax.set_xticks([0, 1000, 2000, 3000, 4000], ["0", "1k", "2k", "3k", "4k"])
    ax.set_xlabel("training step"); ax.set_title("(b) Steps to reach error 0.04"); grid(ax, "x")
    legend_row(fig, ORDER)
    fig.tight_layout(w_pad=2.0)
    fig.savefig(f"{OUT}/fig_loss.pdf", metadata=NO_DATE)


def reference_probe(estimator):
    """Probe score f_j of a reference estimator, on the probe prompts the models are scored on."""
    lam = spectrum(D)
    probe = eval_prompts(lam, N, EVAL_SEED, SHIFTS)["probe"]
    x, y, j = probe["x"].double(), probe["y"].double(), probe["j"]
    pred = at_every_k(x, y, estimator)
    rel = torch.stack([((pred[j == i] - y[j == i]) ** 2).sum(0) / (y[j == i] ** 2).sum(0) for i in range(D)])
    return 1 - rel[:, 16:].mean(1).numpy()


PEAK_LEVELS = (0.15, 0.1, 0.07, 0.05, 0.04, 0.03)  # matched errors at which Figure 3b reads Muon's lead


def fig_h1(level=0.04):
    """Figure 3: probe scores at error 0.04, and Muon's per-direction lead at six errors (+-1 s.d. at each
    peak)."""
    j = np.arange(1, D + 1)
    fig, axs = plt.subplots(1, 2, figsize=(W, 2.25))
    ax = axs[0]
    ax.axvspan(11.5, 15.5, color=BAND, lw=0, zorder=0)
    ax.text(13.5, 0.93, "12–15", fontsize=7, color=INK2, ha="center", va="bottom")
    f_pcr = reference_probe(pcr(torch.tensor(spectrum(D)), 11)); f_ridge = reference_probe(ridge(1.0))
    ax.plot(j, f_pcr, color=INK, lw=0.7, drawstyle="steps-mid", zorder=3)
    ax.plot(j, f_ridge, color=INK, lw=0.9, ls=(0, (1, 1.5)), zorder=3)
    ax.annotate("PCR", (18, f_pcr[17]), xytext=(0, 4), textcoords="offset points", fontsize=7.5, ha="center")
    ax.annotate("ridge", (18, f_ridge[17]), xytext=(0, 4), textcoords="offset points", fontsize=7.5, ha="center")
    for arm in ("SGD", "Muon, p = 1", "AdamW", "Muon"):
        F = np.array([run(arm, s).at(run(arm, s).probe, level) for s in SEEDS]); m, sd = F.mean(0), F.std(0, ddof=1)
        main = arm in ("AdamW", "Muon")
        ax.plot(j, m, LS[arm], color=COL[arm], lw=1.9 if main else 1.0, zorder=5 if main else 4, label=NAME[arm])
        if main:
            ax.fill_between(j, m - sd, m + sd, color=COL[arm], alpha=0.2, lw=0, zorder=2)
    h, l = ax.get_legend_handles_labels(); order = [0, 2, 1, 3]  # SGD, AdamW, p = 1, Muon
    ax.legend([h[i] for i in order], [l[i] for i in order], frameon=False, loc="lower left", fontsize=7, handlelength=1.8)
    ax.axhline(0, color="#b9b8b3", lw=0.6, zorder=1)
    ax.set_xticks([1, 5, 10, 15, 20]); ax.set_xlim(0.5, 20.5); ax.set_ylim(-1.05, 1.1)
    ax.set_xlabel("input direction $j$ (most common $\\rightarrow$ rarest)"); ax.set_ylabel("probe score $f_j$")
    ax.set_title(f"(a) Probe scores at error {level:g}"); grid(ax)
    ax = axs[1]
    shades = plt.cm.Blues(np.linspace(0.5, 1.0, len(PEAK_LEVELS)))
    for lv, c in zip(PEAK_LEVELS, shades):
        diff = np.array([run("Muon", s).at(run("Muon", s).probe, lv) - run("AdamW", s).at(run("AdamW", s).probe, lv) for s in SEEDS])
        lead = diff.mean(0); k = int(lead.argmax()); sd = diff[:, k].std(ddof=1)
        ax.plot(j, lead, color=c, lw=1.9 if lv == level else 1.2, zorder=3)
        ax.errorbar(j[k], lead[k], yerr=sd, fmt="none", ecolor=c, elinewidth=0.9, capsize=1.5, zorder=4)
        dx = -0.45 if lv == 0.07 else 0.0
        ax.text(j[k] + dx, lead[k] + sd + 0.03, f"{lv:g}", ha="center", va="bottom", fontsize=7, color=c,
                fontweight="bold" if lv == level else "normal")
    ax.axhline(0, color=INK2, lw=0.6, zorder=1)
    ax.set_xticks([1, 5, 10, 15, 20]); ax.set_xlim(0.5, 20.5); ax.set_ylim(-0.3, 1.18); ax.set_yticks([0, 0.5, 1])
    ax.set_xlabel("input direction $j$ (most common $\\rightarrow$ rarest)"); ax.set_ylabel("Muon $-$ AdamW in $f_j$")
    ax.set_title("(b) Muon's lead, at six errors"); grid(ax)
    fig.tight_layout(w_pad=1.6)
    fig.savefig(f"{OUT}/fig_h1.pdf", metadata=NO_DATE)


def fig_h2(level=0.04):
    """Figure 4: (a) error on queries shifted toward common directions, relative to AdamW in the same seed (paired, as
    the t-tests are), in % of AdamW's mean error and, in parentheses, the mean difference; (b) error on queries shifted
    toward rare directions, restricted to the directions still being learned, at each matched error (Muon vs AdamW)."""
    arms = ("Muon, p = 1", "Muon", "Muon, p = 0")
    ticks = {"Muon, p = 1": "Muon\n$p{=}1$", "Muon": "Muon\n$\\,$", "Muon, p = 0": "Muon\n$p{=}0$"}
    fig, axs = plt.subplots(1, 2, figsize=(W, 2.15), gridspec_kw=dict(width_ratios=[1, 1.35]))
    ax, lim = axs[0], (-42, 140)
    i = SHIFTS.index(-1.0)
    E = {a: np.array([run(a, s).shift_at(level)[i] for s in SEEDS]) for a in arms + ("AdamW",)}
    base = E["AdamW"].mean()
    for k, a in enumerate(arms):
        raw = E[a] - E["AdamW"]; d = 100 * raw / base
        ax.bar(k, d.mean(), width=0.6, color=COL[a], zorder=2)
        ax.errorbar(k, d.mean(), yerr=d.std(ddof=1), fmt="none", ecolor=INK, elinewidth=0.9, capsize=2, zorder=3)
        ax.scatter(k + np.linspace(-0.13, 0.13, len(SEEDS)), d, s=6, color=INK, lw=0, alpha=0.7, zorder=4)
        label = f"{d.mean():+.0f}%\n({raw.mean():+.4f})".replace("-", "−")
        ax.text(k, lim[1] - 0.03 * (lim[1] - lim[0]), label, ha="center", va="top", fontsize=7, linespacing=1.15)
    ax.axhline(0, color=INK, lw=0.8, zorder=1)
    ax.text(2.42, 0.02 * (lim[1] - lim[0]), f"AdamW\n= {base:.4f}", fontsize=7, va="bottom", ha="left", color=INK2, linespacing=1.0)
    ax.set_xticks(range(len(arms)), [ticks[a] for a in arms]); ax.tick_params(axis="x", length=0)
    ax.set_xlim(-0.5, 3.0); ax.set_ylim(*lim); ax.set_yticks([-25, 0, 25, 50, 75, 100])
    ax.set_ylabel("$\\Delta$ error vs AdamW (%)"); ax.set_title("(a) Toward common directions ($t = -1$)"); grid(ax)
    ax, rule = axs[1], frontier_rule()
    lvs = sorted(rule, reverse=True)
    lim = (-55, 30)
    for k, lv in enumerate(lvs):
        idx = [j - 1 for j in rule[lv]]
        a = np.array([direction_at("adamw", s, lv, "slope_err")[idx].sum() for s in SEEDS])
        m = np.array([direction_at("muon", s, lv, "slope_err")[idx].sum() for s in SEEDS])
        d = 100 * (m - a) / a.mean()
        ax.bar(k, d.mean(), width=0.6, color=COL["Muon"], zorder=2)
        ax.errorbar(k, d.mean(), yerr=d.std(ddof=1), fmt="none", ecolor=INK, elinewidth=0.9, capsize=2, zorder=3)
        ax.scatter(k + np.linspace(-0.13, 0.13, len(SEEDS)), d, s=6, color=INK, lw=0, alpha=0.7, zorder=4)
        ax.text(k, lim[1] - 0.03 * (lim[1] - lim[0]), f"{d.mean():+.0f}%".replace("-", "−"), ha="center", va="top", fontsize=7)
    ax.axhline(0, color=INK, lw=0.8, zorder=1)
    ax.set_xticks(range(len(lvs)), [f"{lv:g}\n{rule[lv][0]}–{rule[lv][-1]}" for lv in lvs]); ax.tick_params(axis="x", length=0)
    ax.set_xlim(-0.6, len(lvs) - 0.4); ax.set_ylim(*lim); ax.set_yticks([-50, -25, 0, 25])
    ax.set_xlabel("matched error, and the directions being learned")
    ax.set_ylabel("$\\Delta$ error vs AdamW (%)"); ax.set_title("(b) Toward rare directions being learned ($t = +1$)"); grid(ax)
    fig.tight_layout(w_pad=2.0)
    fig.savefig(f"{OUT}/fig_h2.pdf", metadata=NO_DATE)


def fig_linattn():
    lam, runs = linattn()
    by = {(r["arm"], r["seed"]): r for r in runs}
    seeds = sorted({s for _, s in by})
    powers = (1, 0.75, 0.5, 0.25, 0.1, 0)
    x = np.arange(len(powers))
    fig = plt.figure(figsize=(W, 2.75))
    gs = fig.add_gridspec(2, 2, width_ratios=[1, 1.1], hspace=0.35, wspace=0.42)
    ax = fig.add_subplot(gs[:, 0])
    j = np.arange(1, len(lam) + 1)
    for key, arm in (("sgd", "SGD"), ("adam", "AdamW"), ("muon_p1", "Muon, p = 1"), ("muon", "Muon")):
        P = np.array([at_excess(by[key, s], by[key, s]["gain"], 0.1) for s in seeds])
        ax.plot(j, np.median(P, 0), LS[arm], color=COL[arm], marker="o", ms=3, lw=1.8 if arm == "Muon" else 1.3,
                label=NAME[arm], zorder=3)
        ax.fill_between(j, P.min(0), P.max(0), color=COL[arm], alpha=0.15, lw=0)
    ax.set_xlabel("input direction $j$ (most common $\\rightarrow$ rarest)")
    ax.set_ylabel("fraction of optimal gain")
    ax.set_title("(a) Gain by direction")
    ax.set_ylim(-0.05, 1.25)
    ax.set_xticks(j)
    ax.legend(frameon=False, loc="upper right", handlelength=1.8)
    grid(ax)

    def knob(ax, values, baselines, log=False):
        """Median and min-max over seeds across the knob, with the baseline optimizers as dashed lines labelled at
        the right, nudged apart where they would touch."""
        med = np.array([np.median(v) for v in values])
        ax.errorbar(x, med, yerr=[med - [min(v) for v in values], [max(v) for v in values] - med], fmt="o-", color=INK,
                    ms=3.5, lw=1.3, zorder=3)
        ys = np.array([m for _, m in baselines], float)
        pos = np.log10(ys) if log else ys.copy()
        gap = 0.16 if log else 0.012
        idx = np.argsort(pos)
        for a, b in zip(idx[:-1], idx[1:]):
            pos[b] = max(pos[b], pos[a] + gap)
        for (arm, m), p in zip(baselines, 10 ** pos if log else pos):
            ax.axhline(m, color=COL[arm], lw=1.1, ls=(0, (4, 2)), zorder=2)
            ax.text(5.55, p, NAME[arm], fontsize=7, va="center")
        ax.set_xlim(-0.4, 5.4)
        grid(ax)

    ax = fig.add_subplot(gs[0, 1])
    ratio = lambda arm: [pcr_ridge_ratio(by[arm, s], lam) for s in seeds]
    ax.axhspan(0.25, 1, color=BAND, lw=0, zorder=0)
    ax.text(-0.3, 0.27, "PCR-like", fontsize=7, color=INK2, va="bottom")
    ax.text(-0.3, 6.3, "ridge-like", fontsize=7, color=INK2, va="top")
    knob(ax, [ratio(f"muon_p{p:g}") for p in powers],
         [(a, np.median(ratio(k))) for k, a in (("sgd", "SGD"), ("adam", "AdamW"), ("muon", "Muon"))], log=True)
    ax.set_yscale("log")
    ax.set_ylim(0.25, 7)
    ax.set_yticks([0.5, 1, 2, 5], ["0.5", "1", "2", "5"])
    ax.minorticks_off()
    ax.set_xticks(x, [])
    ax.set_ylabel("fit ratio (PCR / ridge residual)")
    ax.set_title("(b) PCR- or ridge-like")
    ax = fig.add_subplot(gs[1, 1])
    rare = lambda arm: [at_excess(by[arm, s], by[arm, s]["qloss"], 0.1) / at_excess(by["adam", s], by["adam", s]["qloss"], 0.1)
                        for s in seeds]
    knob(ax, [rare(f"muon_p{p:g}") for p in powers], [("AdamW", 1.0), ("Muon", np.median(rare("muon")))])
    ax.set_xticks(x, [f"{p:g}" for p in powers])
    ax.set_xlabel("flattening power $p$ (1: none, 0: full)")
    ax.set_ylabel("loss / AdamW's")
    ax.set_title("(c) Queries shifted to rare directions")
    fig.savefig(f"{OUT}/fig_linattn.pdf", metadata=NO_DATE)


def bayes_floor(samples=4000):
    """The lowest possible training loss: the best estimator's error (divided by d), averaged over the N predictions
    in a prompt. With fewer than d examples the task is underdetermined, so even the best estimator errs."""
    lam = np.asarray(spectrum(D), dtype=float)
    g = np.random.default_rng(0)
    err = [1.0]  # no examples: the best prediction is zero
    for k in range(1, N):
        if k >= D:
            err.append(0.0)
            continue
        X = g.standard_normal((samples, k, D)) * np.sqrt(lam)
        err.append(float(np.mean(np.einsum("j,sjj->s", lam, np.eye(D) - np.linalg.pinv(X) @ X)) / D))
    return float(np.mean(err))


def fig_train_loss():
    """Figure 6: the training loss, i.e. the squared error of every prediction in the prompt divided by d."""
    fig, ax = plt.subplots(figsize=(W / 2, 2.1))
    for arm in ORDER:
        runs = [run(arm, s) for s in SEEDS]
        last = min(r.steps[-1] for r in runs)
        keep = lambda r: (r.steps > 0) & (r.steps <= last)
        loss = np.array([r.train_loss[keep(r)] for r in runs])
        band(ax, runs[0].steps[keep(runs[0])], loss.mean(0), loss.std(0, ddof=1), arm)
    floor = bayes_floor()
    ax.axhline(floor, color=INK, lw=0.8, ls=(0, (1, 1.5)))
    ax.text(3980, floor * 0.95, f"best possible: {floor:.3f}", ha="right", va="top", fontsize=7, color=INK2)
    ax.set_yscale("log")
    ax.set_ylim(0.075, 1.0)
    ax.set_yticks([0.1, 0.2, 0.5, 1], ["0.1", "0.2", "0.5", "1"])
    ax.minorticks_off()
    steps_axis(ax)
    ax.set_xlabel("training step")
    ax.set_ylabel("training loss")
    ax.set_title("Training loss (all 41 predictions per prompt)")
    grid(ax)
    handles = [plt.Line2D([], [], color=COL[a], ls=LS[a], lw=1.8) for a in ORDER]
    ax.legend(handles, [NAME[a] for a in ORDER], frameon=False, loc="upper right", handlelength=2.0)
    fig.savefig(f"{OUT}/fig_train_loss.pdf", metadata=NO_DATE)


def rate_label(lr, sci):
    """A learning rate as the paper writes it: 0.1 and 0.0025, or 3·10^-4 for the arms whose rates are small."""
    if not sci:
        return f"{lr:g}"
    mantissa, exponent = f"{lr:.1e}".split("e")
    mantissa = mantissa.rstrip("0").rstrip(".")
    lead = "" if mantissa == "1" else mantissa + "{\\cdot}"
    return f"${lead}10^{{{int(exponent)}}}$"


def fig_lr(end=1500):
    """Figure 7: the full-size learning-rate check (seed 10). Held-out error after 40 examples during the first 1,500
    steps at every rate tried, with the rate used in the main runs drawn thick in the arm's colour."""
    fig, axs = plt.subplots(1, len(LR_CHECK), figsize=(W, 2.0), sharey=True)
    for k, (ax, (arm, (used, logs))) in enumerate(zip(axs, LR_CHECK.items())):
        sci, higher = arm in ("AdamW", "Muon, p = 1"), 0
        for lr in sorted(logs):
            r = run(logs[lr])
            keep = r.steps <= end
            if lr == used:
                ax.plot(r.steps[keep], r.err[keep], color=COL[arm], lw=1.9, zorder=3, label=rate_label(lr, sci) + " (used)")
                continue
            ls = (0, (1, 1.2)) if lr < used else [(0, (3.5, 1.5)), (0, (6, 1.5, 1, 1.5))][higher]
            higher += lr > used
            ax.plot(r.steps[keep], r.err[keep], color=INK2, lw=0.9, ls=ls, zorder=2, label=rate_label(lr, sci))
        ax.set_yscale("log"); ax.set_ylim(0.004, 1.1)  # room below the curves for the legend
        ax.set_yticks([0.01, 0.03, 0.1, 0.3, 1.0], ["0.01", "0.03", "0.1", "0.3", "1"]); ax.minorticks_off()
        ax.set_xlim(0, end); ax.set_xticks([0, 500, 1000, 1500], ["0", "500", "1k", "1.5k"])
        ax.set_xlabel("training step"); ax.set_title(f"({'abcd'[k]}) {NAME[arm]}")
        ax.legend(frameon=False, loc="lower left", fontsize=6.5, handlelength=1.8, labelspacing=0.25, borderaxespad=0.2)
        grid(ax)
    axs[0].set_ylabel("held-out (validation) error")
    fig.tight_layout(w_pad=0.6)
    fig.savefig(f"{OUT}/fig_lr.pdf", metadata=NO_DATE)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    for make in (fig_loss, fig_h1, fig_h2, fig_linattn, fig_train_loss, fig_lr):
        make()
        plt.close("all")
    print("wrote", ", ".join(sorted(os.listdir(OUT))))
