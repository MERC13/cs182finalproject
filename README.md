# Optimizers Learn Different In-Context Predictors

Code and data for our CS 182 paper, *Optimizers Learn Different In-Context Predictors*. We train a GPT-2 (Garg et al.'s
12-layer model) and one-layer linear attention on in-context linear regression whose inputs vary much more along some
directions than others, with SGD, AdamW and Muon, and compare the in-context algorithm each one learns whenever they
reach the same error, along training.

```bash
git clone --depth 1 https://github.com/MERC13/cs182finalproject   # about 1 GB, mostly final weights
pip install -r requirements.txt
```

## What the paper finds

| Finding | Paper |
| --- | --- |
| Muon reaches each matched error in about three to four times fewer steps than AdamW. | Section 3.1, Figure 2 |
| Muon leads on the input directions still being learned, and the lead moves to rarer directions as training lowers the error. Early in training both optimizers' predictors resemble heavily regularized ridge. Once several directions are learned, AdamW's becomes mostly closer to principal component regression (PCR), while Muon's stays closer to ridge than to PCR in every seed, though farther than AdamW's from both. | Sections 3.2-3.3, Figure 3 |
| Under query shift this is a trade-off: on queries shifted toward common directions Muon's error is 50-71% higher, from a small base (0.004 on 0.007 at error 0.04); on queries shifted toward rare directions, restricted to the directions still being learned, it is 16-27% lower in every seed at every matched error from 0.1 down. | Section 3.4, Figure 4, Appendix E |
| Without the spectral flattening in its update ($p = 1$), Muon is close to AdamW on each measure we report; in linear attention, flattening the update moves the early predictor from PCR-like to ridge-like, and exact flattening keeps it ridge-like later in training. | Section 3.5, Figure 5 |
| SGD's predictor is farther from PCR than AdamW's in every seed, against the strongest-first prediction for gradient descent, but its probe scores are not clearly separated from AdamW's or Muon's. | Sections 3.2-3.3, Appendix E |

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
| probe score | how well the model predicts a task that depends on one input direction only (1: perfect, 0: as good as predicting zero) |
| gain | in linear attention: how much of a direction the model uses, as a fraction of the best one-layer model (1: optimal, 0: ignored); PCR is a 0/1 step, ridge falls off gradually |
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
| `runs/garg_lr/` | the learning-rate check (Appendix B) |
| `runs/frontier/` | per-direction query test: reruns of the AdamW and Muon runs that reproduce their logs exactly, with queries restricted to one direction (Figure 4b) |
| `runs/linattn.json`, `runs/linattn_rotated.json` | the linear-attention runs (inputs aligned with the axes, and rotated) |
| `jobs.txt` | the command for every GPT-2 run |

The learning rates of the GPT-2 runs come from sweeps on a smaller GPT-2 in an earlier pilot; that pilot's code, logs
and report are in the git history (commit `2ee09b1`).
