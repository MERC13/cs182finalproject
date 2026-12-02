# How Optimizers Shape In-Context Learning

Code and data for our CS 182 paper, *How Optimizers Shape In-Context Learning*. We train a GPT-2 (Garg et al.'s
12-layer model) and one-layer linear attention on in-context linear regression whose inputs vary much more along some
directions than others, with SGD, AdamW and Muon, and compare the in-context algorithm each one learns at the same
error.

```bash
git clone --depth 1 https://github.com/MERC13/cs182finalproject   # about 1 GB, mostly final weights
pip install -r requirements.txt
```

## What the paper finds

| Finding | Paper |
| --- | --- |
| Muon reaches each matched error in about three to four times fewer steps than AdamW. | Section 3.1, Figure 2 |
| At the same error, Muon's predictor is less like principal component regression (PCR) than AdamW's: it scores higher on tasks along input directions 12-15, and it is closer to ridge than to PCR in every seed at each of the three matched errors, against 3 of these 15 cases for AdamW. | Sections 3.2-3.3, Figure 3, Table 1 |
| Out of distribution this is a trade-off: on queries shifted strongly toward rare directions Muon's error is about 3% lower; on those shifted toward common ones it is higher, by 0.004 on an error of 0.007. | Section 3.4, Figure 4 |
| Without the spectral flattening in its update ($p = 1$), Muon is close to AdamW on every measure; in linear attention the predictor switches from PCR-like to ridge-like as the update is flattened. | Section 3.5, Figure 5 |

## Reproduce the paper (about a minute)

```bash
python scripts/results.py        # every number in the paper, section by section
python scripts/figures.py        # figures/*.pdf (the paper's, plus the poster's training-loss plot)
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
grep -v '^#' jobs.txt | xargs -P 4 -L 1 python -m icl.train   # 35 GPT-2 runs, 1-5 CPU hours each
python -m icl.linattn runs/linattn.json                       # linear attention, about 5 minutes on 4 cores
python -m icl.linattn runs/linattn_rotated.json --rotated     # the same with the inputs in a random basis
```

The final weights of every GPT-2 run are next to its log:

```python
from icl.model import GPT2
model = GPT2.load("runs/garg_scale/muon_s10.pt")   # model(x, y) -> predictions
```

## Terms

| Term | Meaning |
| --- | --- |
| error | mean squared error after 40 examples, divided by the input dimension (1 = predicting zero) |
| matched error | the error at which optimizers are compared: 0.04, checked at 0.05 and 0.03 |
| probe score | how well the model predicts a task that depends on one input direction only (1: perfect, 0: as good as predicting zero) |
| gain | in linear attention: the weight the model puts on a direction, as a fraction of the optimal one (1: optimal, 0: ignored) |
| PCR / ridge | the two reference algorithms: PCR uses the strongest directions and ignores the rest; ridge shrinks every direction, the weak ones more |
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
| `scripts/` | `results.py`, `figures.py` and `check_reruns.py` |
| `figures/` | the paper's figures, and `fig_train_loss.pdf` for the poster |
| `runs/garg_scale/` | logs (`.json`) and final weights (`.pt`) of the 12-layer GPT-2 runs |
| `runs/garg_lr/` | the learning-rate check (Appendix B) |
| `runs/linattn.json`, `runs/linattn_rotated.json` | the linear-attention runs (inputs aligned with the axes, and rotated) |
| `jobs.txt` | the command for every GPT-2 run |

The learning rates of the GPT-2 runs come from sweeps on a smaller GPT-2 in an earlier pilot; that pilot's code, logs
and report are in the git history (commit `2ee09b1`).
