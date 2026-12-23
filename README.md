# Does the Optimizer Change Which Input Directions a Transformer Learns in Anisotropic In-Context Regression?

Jonah Cha, Kevin Chu, Ethan Dao and Isabella Hsu · UC Berkeley CS 182, Fall 2026

**Yes, it does.** We trained the same transformers with SGD, AdamW and Muon and compared them whenever they reached the
same error. Muon got there in 3-4 times fewer steps than AdamW, and at the same error it had learned different input
directions.

![Left: validation error falls fastest with Muon. Right: Muon needs 610 steps to reach error 0.04, AdamW 2,030 and SGD 3,540.](figures/fig_loss.png)

*Muon reaches error 0.04 in 610 steps, AdamW in 2,030 and SGD in 3,540.*

![Left: at error 0.04, Muon scores higher than AdamW on input directions 12 to 15. Right: Muon's lead moves to rarer directions as the error falls.](figures/fig_h1.png)

*At the same error, Muon is ahead on the directions still being learned, and its lead moves to rarer ones as training goes on.*

The models are a GPT-2 (Garg et al.'s 12-layer model) and one-layer linear attention, trained on in-context linear
regression whose inputs vary much more along some directions than others.

## Get the code

```bash
git clone --depth 1 --filter=blob:none --no-checkout https://github.com/MERC13/cs182finalproject
cd cs182finalproject
git sparse-checkout set --no-cone '/*' '!*.pt'   # everything but the weights, about 50 MB
git checkout
pip install -r requirements.txt
```

For the final weights too, about 1 GB, use a plain `git clone --depth 1`.

## What the paper finds

| Finding | Paper |
| --- | --- |
| Muon reaches each matched error in 3-4 times fewer steps than AdamW. | Section 4, Figure 2 |
| At the same error, Muon leads on the input directions still being learned, and the lead moves to rarer directions as training goes on. Much of the lead is AdamW predicting worse than zero there, so with negative scores clipped to zero it shrinks from 0.062 to 0.013 at error 0.04. | Section 4.1, Figure 3 |
| AdamW's predictor becomes closer to principal component regression (PCR), which drops weak directions. Muon's stays closer to ridge than to PCR, though farther than AdamW's from both, so it cuts off weak directions more softly. Neither reference fits any model closely. | Section 4.1, Table 2 |
| On shifted queries, Muon's error is 26-71% higher toward common directions, from a small base, and 16-27% lower on the rare directions still being learned, but at most 6% lower over whole rare-shifted queries. | Section 4.2, Figure 4, Appendix E |
| In linear attention, flattening the update switches the early predictor from PCR-like to ridge-like at matched speed (standard Muon drifts back toward PCR later). In the GPT-2, Muon without flattening behaves like AdamW, but it also needs a lower learning rate and loses Muon's speed-up, so there flattening and speed cannot be separated. | Section 4.3, Figure 5 |
| SGD's GPT-2 predictor is also less PCR-like than AdamW's, against the strongest-first prediction for gradient descent. | Section 4.1, Appendix E |

GPT-2 comparisons are paired across five seeds, and linear-attention results use three seeds. Five of the seven tests
behind the paper's abstract pass Holm's correction (Appendix E).

## Reproduce the paper (about a minute)

```bash
python scripts/results.py        # every number in the paper, section by section
python scripts/figures.py        # figures/*.pdf
```

Both read only the committed logs in `runs/`. Each section of the `results.py` output names the part of the paper it
supports.

## Check that training reproduces the logs (about 15 minutes on 4 cores)

```bash
python scripts/check_reruns.py   # reruns every optimizer for 100 steps and compares with its log
```

```bash
python scripts/frontier_rerun.py adamw 10   # one rerun of the per-direction query test (Figure 4b), 1-4 hours
```

Training is deterministic for a given number of CPU threads (one, except the two runs whose lines in `jobs.txt` set
`--threads`): with the pinned versions, reruns reproduce the logged values exactly on our machine (other CPUs can
differ in the last digits).

## Retrain everything

```bash
grep -v '^#' jobs.txt | xargs -P 4 -L 1 python -m icl.train   # 35 GPT-2 runs, 1-5 CPU hours each (81 core-hours logged over 30 runs)
python -m icl.linattn runs/linattn.json                       # linear attention, about 5 minutes on 4 cores
python -m icl.linattn runs/linattn_rotated.json --rotated     # the same with the inputs in a random basis
```

The final weights of the 25 main GPT-2 runs (`runs/garg_scale/`) are next to their logs; the 10 short learning-rate-check runs keep only their logs:

```python
from icl.model import GPT2
model = GPT2.load("runs/garg_scale/muon_s10.pt")   # model(x, y) -> predictions
```

## Terms

| Term | Meaning |
| --- | --- |
| error | mean squared error after 40 examples, divided by the input dimension (1 = predicting zero) |
| matched error | an error both optimizers reach; we compare at every error from 0.5 to 0.03, summarize at 0.05-0.03 and show single snapshots at 0.04 |
| probe score | how well the model predicts a task that depends on one input direction only (1: perfect, 0: as good as predicting zero, below 0: worse than predicting zero) |
| gain | in linear attention: how much of a direction the model uses, as a fraction of the best one-layer model (1: optimal, 0: ignored); PCR is a 0/1 step, ridge falls off gradually |
| frontier | at a matched error, the four directions just past those used by the PCR nearest to AdamW: the directions still being learned |
| PCR / ridge | the two reference algorithms: PCR uses the strongest directions and ignores the rest; ridge shrinks every direction, the weak ones more |
| fit ratio | in linear attention: how much worse a 0/1 step (PCR) fits the gains than a smooth ridge curve; above 1 means ridge-like |
| $p$ | the flattening power: Muon's update with its singular values raised to $p$ (1: no flattening, 0: full, as in Muon) |

## Layout

| Path | Contents |
| --- | --- |
| `icl/data.py` | the task and the evaluation prompts (in-distribution, probe, shifted queries) |
| `icl/model.py` | the GPT-2 |
| `icl/optim.py` | Muon and the flattening knob |
| `icl/estimators.py` | reference estimators: ridge, PCR, one-step gradient descent |
| `icl/train.py` | GPT-2 training and evaluation |
| `icl/linattn.py` | linear attention: model, exact losses, learning-rate sweep |
| `icl/analysis.py` | reading the logs at a matched error |
| `scripts/` | `results.py`, `figures.py`, `check_reruns.py`, and `frontier_rerun.py` (the per-direction query test of Figure 4b) |
| `figures/` | the paper's figures |
| `runs/garg_scale/` | logs (`.json`) and final weights (`.pt`) of the 12-layer GPT-2 runs |
| `runs/garg_lr/` | the learning-rate check (Appendix B, Figure 7) |
| `runs/frontier/` | per-direction query test: reruns of the AdamW and Muon runs that reproduce their logs exactly, with queries restricted to one direction (Figure 4b) |
| `runs/linattn.json`, `runs/linattn_rotated.json` | the linear-attention runs (inputs aligned with the axes, and rotated) |
| `jobs.txt` | the command for every GPT-2 run |

The learning rates of the GPT-2 runs come from sweeps on a smaller GPT-2 in an earlier pilot; that pilot's code, logs
and report are in the git history (commit `2ee09b1`).
