# The physics of LLM training, tested on a language with known probabilities

Transformer training can be written as classical mechanics: the forward pass, backpropagation and the
weight update all follow from one action, with depth as one time and training as a second, slow time.
This repository takes the claims that picture makes about **what speeds up training** and tests them,
one by one, on a small GPT trained on a synthetic language whose next-token probabilities are known
exactly. With exact probabilities the excess loss, $\ell = H(p_{\text{true}}, q) - H(p_{\text{true}})$,
is measured per token type with no estimation error from an unknown entropy.

Everything runs on a CPU in a few hours. Every number below is produced by `python -m ltp.report`
from the logs in `runs/`.

![the two times: computing in depth, learning in training time](figs/two_times.png)

*The picture being tested. Left: in depth, the forward pass and backpropagation are the two halves of one
stationary action, with the activations $x$ and the costate $\lambda$ (the backpropagated error). Right: in
training time the weights move like a damped particle; heavy-ball SGD is its exact discretisation, and plain
gradient flow is the massless limit. The toy valley on the right is only an illustration; section 6 makes the
same comparison on the real network.*

## In one minute

* **The loss on a token type is a function of how often that type has been seen.** Not of training time, not of
  the learning rate: of its own exposure count, falling by 0.108 nats per e-fold.
* **So reweighting the data cannot win.** If exposures are all that matter, Gibbs' inequality makes the natural
  distribution optimal. Measured: every weighting costs natural-text loss.
* **But a loss weight is mostly not "more exposures".** A network puts 90–95 % of a weighting into a cheap shift
  of its output prior. The rest helps rare tokens about ten times less than the naive law predicts, while
  starving frequent tokens costs in full. AdamW and plain SGD agree on this to 0.0001 nats.
* **Hyperparameters set the speed, not the route.** Learning rate, $\beta_2$, width, depth and even the optimizer
  (Muon) leave the per-type learning path unchanged within seed noise. Muon is simply faster along it, by about
  1.5× in data late in training.
* **Momentum is inertia, and there is a sweet spot.** At a fixed effective step, 5–10 steps of inertia track gradient
  flow best.

| Claim | Verdict | Measured here |
|---|---|---|
| Backprop is the costate equation of the depth action | ✅ exact | gradients agree to $8\times10^{-16}$ (2 layers) and $1.2\times10^{-15}$ (8 layers), float64 |
| Loss per token type falls with *its own* exposures: $\ell \simeq \ell_0 - \beta\ln c$ | ✅ | $\beta = 0.108 \pm 0.003$ nats per e-fold (3 seeds); a power law $c^{-0.31}$ fits equally well |
| Reweighting the data cannot beat the natural distribution (Gibbs) | ✅, and it is worse than zero-sum | after removing the output-prior shift, weightings $w\propto p^{-\alpha}$ cost +0.003, +0.016, +0.195 nats (α = 0.25, 0.5, 1) |
| A loss weighting changes what the network learns as the exposure law says | ❌ mostly not | 90–95 % of $\ln w$ ends up as an output-prior shift; rare types gain ~10× less than predicted; starving frequent types costs in full |
| Learning rate, β₂, width and depth move a run *along* one per-type path | ✅ | all within the seed noise floor (0.045 nats rms) |
| Only the optimizer metric changes the path itself | ❌ not at this scale | Muon stays on the same path (0.024–0.037 rms); it is faster along it |
| Muon is worth more data than AdamW | ✅ | 0.1467 ± 0.0013 vs 0.1557 ± 0.0009 nats after 16 M tokens (3 seeds each); worth 1.05× the data early, ≈ 1.5× late |
| Momentum is inertia; small inertia is gradient flow | ✅ with a window | at fixed η/(1−β), inertia of 5–10 steps tracks gradient flow best; shorter is unstable (large raw steps), longer lags. Per token, momentum is 3–5× faster than plain SGD on the same path |
| There is an optimal time to switch a weighting off | ❌ not here | the earlier the better; the prior relaxes in tens of steps, the representation cost over thousands |

**Contents.** [Setup](#the-setup) · [1. One action](#1-one-action-for-computing-and-learning) ·
[2. Exposure law](#2-the-exposure-law) · [3. Reweighting](#3-reweighting-the-data-gibbs-and-where-the-weight-goes) ·
[4. One path](#4-one-path-per-type-travelled-at-different-speeds) · [5. Muon](#5-muon-against-adamw) ·
[6. Momentum](#6-momentum-is-inertia) · [7. Switching a weighting off](#7-when-to-switch-a-token-weighting-off) ·
[Limitations](#limitations) · [Reproduce](#reproduce)

**Words used below.**
*Excess loss*: cross-entropy minus the true conditional entropy, $H(p_{\text{true}},q)-H(p_{\text{true}})\ge 0$;
zero means the model is perfect. *Type*: one of the 1024 vocabulary entries; its excess loss is averaged over the
positions where it is the target. *Exposures* $c$: how many times a type has been a training target so far.
*Bucket*: one of 8 groups of types with similar frequency (colours in every figure). *e-fold*: a factor $e$ in
exposures. *Recalibration*: one fitted logit offset per bucket, applied to a frozen model to remove a shifted
output prior. *Path*: per-bucket loss as a function of the global loss, which removes the speed of training.

## The setup

![the synthetic language](figs/language.png)

**A language with known probabilities** (`ltp/data.py`). $V = 1024$ token types with Zipf unigram
frequencies $p_v \propto v^{-1}$. Each next token comes from a mixture whose probability is recorded:

* with probability $\rho = 0.2$, if the current token occurred before in the sequence, **copy** the token
  that followed its previous occurrence (an induction-head rule, which needs attention);
* otherwise, with probability $\alpha = 0.6$, one of $K = 4$ fixed **successors** of the current token
  (weights 0.5, 0.25, 0.15, 0.10), else a fresh **Zipf** draw.

The entropy rate is 3.247 nats per token. The generator returns $-\log p_{\text{true}}(x_{t+1}\mid x_{\le t})$
for every position, so the excess loss of a model is exact, per position and per type.

**Model** (`ltp/model.py`). A pre-LayerNorm GPT: $d = 128$, 2 layers, 4 heads, context 64, 0.66 M
parameters (width 64 and 192, and 4 layers, as variants). **Training** (`ltp/train.py`): batches of
$32 \times 64$ tokens, 8000 steps (16.4 M tokens), 100 warm-up steps, then a constant learning rate, no
weight decay. AdamW: $\eta = 2\times10^{-3}$, $\beta = (0.9, 0.95)$. Muon (`ltp/optim.py`): Nesterov momentum
0.95, five Newton–Schulz steps, on the 2D matrices inside the blocks; AdamW on embeddings and head.
Every run logs the exact per-type excess loss on a fixed evaluation set of 131 k tokens and the exact
number of times each type has been seen.

## 1. One action for computing and learning

Write the residual stream as $x_{l+1} = x_l + f_l(x_l, \theta_l)$ and add a Lagrange multiplier $\lambda$:

$$\mathcal S[x,\lambda,\theta] = \Big\langle \ell(x_L) + \sum_l \lambda_{l+1}\cdot\big(x_{l+1} - x_l - f_l(x_l,\theta_l)\big)\Big\rangle_{\text{data}}$$

$\delta\mathcal S/\delta\lambda = 0$ is the forward pass. $\delta\mathcal S/\delta x = 0$ is the costate
recursion $\lambda_l = \lambda_{l+1} + (\partial f_l/\partial x_l)^{\top}\lambda_{l+1}$ with $\lambda_L = -\partial\ell/\partial x_L$:
backpropagation. On shell, $\partial\mathcal S/\partial\theta_l = -(\partial f_l/\partial\theta_l)^{\top}\lambda_{l+1} = \partial\ell/\partial\theta_l$.
`python -m ltp.adjoint 2` integrates the costate recursion by hand, one vector–Jacobian product per
block, and compares with autograd: the largest relative difference over all weight gradients is
$7.6\times10^{-16}$ (2 layers) and $1.2\times10^{-15}$ (8 layers), and the action on shell equals the loss.
This part is a check, not a discovery: it is the adjoint method (LeCun 1988; Chen et al. 2018), and it fixes notation.

Training adds a second, slow time $t$ with a kinetic term for the weights only,

$$\mathcal A = \int dt\; e^{\gamma t}\Big(\tfrac m2\lVert\dot\theta\rVert^2 - \mathcal S\Big) \;\Rightarrow\; m\ddot\theta + m\gamma\,\dot\theta = -\nabla_\theta\mathcal S ,$$

which, discretised with step $\Delta t$ (damping taken at the new step), is exactly heavy-ball SGD,
$\theta_{n+1} = \theta_n + \beta(\theta_n - \theta_{n-1}) - \eta\nabla\mathcal S$, with
$\beta = 1/(1+\gamma\Delta t)$ and $\eta = \Delta t^2/[m(1+\gamma\Delta t)]$: an effective learning rate
$\eta/(1-\beta) = \Delta t/(m\gamma)$ and an inertia time $1/(1-\beta) \approx 1/(\gamma\Delta t)$ steps.
Gradient flow, $\dot\theta = -\nabla\mathcal S/(m\gamma)$, is the limit $m \to 0$ at fixed $m\gamma$ together
with $\Delta t \to 0$. $x$ and $\lambda$ have no kinetic term: they are slaved to $\theta$, which
is the infinite separation of time scales between computing and learning.

## 2. The exposure law

**Question.** Does a token type's loss depend on training time, or only on how often that type has been seen?

![per-type loss against training time and against exposures](figs/exposure.png)

Bucket the 1024 types by frequency. Against training tokens (left) the buckets fall at very different
times: rare types lag. Against **the number of times the type itself has been seen** (right) they collapse
onto one curve once the common onset transient is over ($\gtrsim 4\times10^5$ tokens),

$$\ell(c) \simeq \ell_0 - \beta\ln c, \qquad \beta = 0.108 \pm 0.003 \text{ nats per e-fold (3 seeds)} .$$

A power law $\ell = A c^{-\gamma}$ with $\gamma = 0.31 \pm 0.01$ fits as well (rms 0.07–0.08 against 0.08–0.09
nats); over two decades of exposures the two cannot be told apart. The two most frequent buckets sit on a
capacity floor of 0.05–0.1 nats and are left out of the fit.

## 3. Reweighting the data: Gibbs, and where the weight goes

**Question.** Rare types are learned late. Can up-weighting them in the loss buy a better model of natural text?

If each type's loss depends only on its own exposures, then sampling (or weighting) the data with $q$
instead of the natural $p$ gives exposures $c_i \propto q_i$ and a natural-distribution loss

$$L(q) = \text{const} - \beta\sum_i p_i\ln q_i = L(p) + \beta\,\mathrm{KL}(p\,\Vert\,q) \;\ge\; L(p).$$

Gibbs' inequality puts the minimum at $q = p$: no reweighting can win, and rare types gain exactly what the
others lose, $\Delta\ell_i = -\beta\ln(q_i/p_i)$. The test uses a loss weight $w_v \propto p_v^{-\alpha}$,
normalised so $\sum_v p_v w_v = 1$, so $q = wp$.

**The objective's bias.** A weighted cross-entropy $\sum_y p(y\mid x)\,w_y\,(-\log q(y\mid x))$ is minimised by
$q(y\mid x)\propto w_y\,p(y\mid x)$, not by $p$. Evaluated as is, the weighted models look terrible
(α = 0.5: +0.44 nats), but that is a miscalibrated output prior, not a worse model. Subtracting $\log w$
from the logits undoes it exactly at the optimum, but a finite network has not fully learned the shift for
rare types, so that over-corrects them. The fair comparison (`ltp/calibrate.py`) fits one logit offset per
frequency bucket (8 numbers, held-out data) for **every** model, weighted or not, and compares after that.

![reweighting after recalibration](figs/zero_sum_calibrated.png)

| weighting $w \propto p^{-\alpha}$ | $w$ range | raw excess | after recalibration | cost vs natural | naive $\beta\,\mathrm{KL}(p\Vert wp)$ |
|---|---|---|---|---|---|
| none (6 AdamW runs) | 1 | 0.155–0.158 | 0.1558 ± 0.0010 | – | – |
| α = 0.25 | 0.42 – 3.2 | 0.254 | 0.1587 | **+0.003** | +0.015 |
| α = 0.5 | 0.14 – 7.8 | 0.601 | 0.1717 | **+0.016** | +0.059 |
| α = 1 | 0.008 – 24 | 2.108 | 0.3506 | **+0.195** | +0.214 |

What holds, what does not:

* **Gibbs holds.** After recalibration every weighting is worse on natural text than no weighting. There is no
  free lunch in sampling, and the measured cost grows with the weighting's strength.
* **Most of the weight goes into the output prior.** The fitted offsets fall linearly in $\ln p$ with slope
  0.23, 0.47 and 0.95 for α = 0.25, 0.5 and 1: the network has put $\approx 0.9$–$0.95\,\ln w$ into its output
  prior, the part of the response that costs it nothing to learn and that a single vector of offsets undoes.
* **The representation responds much less than the naive exposure law says, and asymmetrically.** For mild
  weighting the rarest types gain only about 0.01–0.015 nats (naive: 0.1–0.2) while frequent types pay 0.005–
  0.025 (naive: up to 0.2); the total is 4–5 times smaller than $\beta\,\mathrm{KL}$. With $w \propto 1/p$ the
  rare types gain **nothing** and the cost approaches the naive prediction, driven by the two most frequent
  types: weighted by $w \approx 0.008$, they lose 0.6 nats. Up-weighting buys little; starving costs in full.
* A tidy linear model, a uniform cost proportional to the extra gradient variance $\mathrm{Var}_p(w)$ plus a
  slope in $\ln w$, fits α ≤ 0.5 to 0.003–0.004 nats. Fitted on those two runs it predicted a uniform cost of
  0.058 nats for α = 1 (written down before that run finished, `prediction_alpha1.txt`). That cannot be scored:
  at α = 1 the response is not linear in $\ln w$ at all (rms 0.11 for the same model). It stays a description
  of mild weighting, not a law.

**Not an Adam artefact.** A natural suspect for the weak response is Adam's per-parameter normalisation: the
output row of a rare token is driven mostly by that token's own occurrences, so a loss weight on it is largely
divided out again. Heavy-ball SGD has no such normalisation. The same weighting (α = 0.5) under heavy-ball SGD
($\beta = 0.9$, $\eta = 0.05$, 8000 steps), against an unweighted SGD run, gives the same result to 0.0001 nats: a
cost of +0.0158 (AdamW: +0.0159), the same per-bucket profile (rarest buckets −0.005 to −0.009, frequent +0.014 to
+0.024) and the same absorbed prior (offset slope 0.49 against 0.47). The weak, lopsided response belongs to the
network and the objective, not to the optimizer's normalisation. Why up-weighting does so little beyond shifting
the prior is the open question this section leaves.

## 4. One path per type, travelled at different speeds

**Question.** Which knobs change *what* the network learns first, and which only change *how fast*?

![per-bucket loss against global loss](figs/universal.png)

Plot each bucket's loss against the global loss instead of against time: the speed of training drops out
and only the *path* through loss space remains. Within $L \in [0.2, 0.6]$ nats the rms distance of each run
from the mean path of the three lr $2\times10^{-3}$ seeds is:

| run | rms distance (nats) |
|---|---|
| seed-to-seed noise floor (leave one out) | 0.045 |
| AdamW lr $10^{-3}$ / $4\times10^{-3}$ | 0.036 / 0.048 |
| AdamW $\beta_2 = 0.99$ | 0.036 |
| AdamW width 64 / 192 | 0.045 / 0.044 |
| AdamW 4 layers | 0.038 |
| Muon lr 0.01 (3 seeds) / 0.02 (2 seeds) / 0.04 | 0.027–0.037 / 0.028–0.029 / 0.024 |

Learning rate, $\beta_2$, width and depth leave the path unchanged within noise; they change how fast a run
moves along it. **Muon does too.** The hypothesis that the optimizer's metric bends the path, rather than
only speeding up travel along it, is not supported at this size.

## 5. Muon against AdamW

**Question.** If Muon does not change the route, what does it buy?

![learning-rate sweeps and the data-equivalent gain](figs/muon.png)

Each optimizer at its best setting from the sweeps (AdamW: $\beta_2 = 0.99$; Muon: lr 0.01; learning rates within
a factor 2 either way end within 0.002 nats for AdamW), three seeds each:

| | final excess after 16.4 M tokens |
|---|---|
| AdamW, $\beta_2 = 0.99$ | 0.1557 ± 0.0009 |
| Muon, lr 0.01 | **0.1467 ± 0.0013** |

The gap is 8 seed standard deviations. Expressed as data, the number of tokens AdamW needs to reach a loss level
divided by the number Muon needs (matched seeds), the gain is small early and grows: 1.04–1.10× at 0.30 nats,
≈ 1.24× at 0.23 nats, 1.4–1.6× at 0.17–0.19 nats, and at least 1.55× at AdamW's final level (one AdamW seed does not
reach it within the run). Read with section 4: Muon does not take a different route through loss space, it travels
the same route faster, and its advantage grows the further down that route training gets.

## 6. Momentum is inertia

**Question.** The action says momentum is mass and gradient flow is the massless limit. How much inertia keeps a
discrete optimizer closest to the continuous flow?

![heavy-ball SGD against gradient flow](figs/momentum.png)

Six heavy-ball runs share the effective learning rate $\eta/(1-\beta) = 0.5$ and differ in inertia, from
$\beta = 0$ (raw step 0.5) to $\beta = 0.98$ (raw step 0.01, inertia 50 steps); 2000 steps each. The reference is
plain SGD with small steps, $\eta = 0.05$ and $0.1$, run 20 000 and 10 000 steps to the same training time
$t = \sum_i \eta_i/(1-\beta) = 1000$. Every run is compared with the reference at equal $t$:

| inertia $1/(1-\beta)$ (steps) | raw step $\eta$ | final excess | rms $\lvert\ln L - \ln L_{\text{flow}}\rvert$, $t \in [10, 1000]$ |
|---|---|---|---|
| 1 | 0.5 | 0.271 | 1.32 |
| 2 | 0.25 | 0.721 | 1.67 |
| **5** | 0.1 | **0.195** | **0.23** |
| **10** | 0.05 | **0.196** | **0.25** |
| 20 | 0.025 | 0.200 | 0.63 |
| 50 | 0.01 | 0.240 | 1.17 |
| plain SGD, η = 0.1 (vs η = 0.05) | 0.1 | 0.167 | 0.33 |
| plain SGD, η = 0.05 (reference) | 0.05 | 0.153 | – |

The distance from gradient flow is U-shaped in the inertia, the two ways a discrete heavy ball can fail to be a
flow. Short inertia means a large raw step: at $\eta \ge 0.25$ the loss spikes and sits on plateaus, a
discretisation instability. Long inertia means the ball overshoots and lags the flow by its relaxation time. In
between, at 5–10 steps, the trajectory is closest to the flow, closer even than plain SGD at $\eta = 0.1$, whose
own early spike puts it 0.33 away from the $\eta = 0.05$ reference (the two plain runs converge to within 10 % after
$t \approx 100$).

Matching $t$ means the small-step runs see 5–20 times more data, so this is a statement about trajectories, not
cost. Per token, momentum is what makes the flow affordable: heavy ball at inertia 10 reaches 0.25 nats in 773 steps,
plain SGD needs 2424 ($\eta = 0.1$) or 4206 ($\eta = 0.05$), AdamW 515. Inertia buys a large effective step
$\eta/(1-\beta)$ while the raw step stays inside the stability limit. Run for the full 8000 steps, heavy ball with
$\beta = 0.9$, $\eta = 0.05$ ends at 0.157 nats, level with AdamW at its default setting (0.157).

## 7. When to switch a token weighting off

**Question.** If a weighting is used early to speed up rare types, when should it be switched off?

![relaxation after the switch and the final loss against the switch point](figs/switch.png)

![the first 300 steps after the switch, evaluated every 5 steps](figs/switch_fast.png)

A weighting with a real gain would make "when to switch it off" a trade-off, which a two-timescale model,
$L(x) = L_\infty - A e^{-x/\tau_{\text{gain}}} + B e^{-x/\tau_{\text{bias}}}$ with $x$ the steps left, turns into an
optimal switch point. Here the weighting (α = 0.5) is switched off at six points of an 8000-step run:

| switched off at step | steps left | final excess | after recalibration |
|---|---|---|---|
| never weighted | 8000 | 0.1570 | 0.1560 |
| 1000 | 7000 | 0.1574 | 0.1564 |
| 2000 | 6000 | 0.1581 | 0.1571 |
| 4000 | 4000 | 0.1584 | 0.1575 |
| 6000 | 2000 | 0.1587 | 0.1581 |
| 7000 | 1000 | 0.1594 | 0.1589 |
| 7600 | 400 | 0.1611 | 0.1608 |
| never switched off | 0 | 0.6012 | 0.1717 |

The final loss is monotone in the switch point: **the earlier the better, no interior optimum.** Fitted to these
points the two-timescale model returns $A \approx 0$, so its optimum is "never weight", the Gibbs result again.
The relaxation itself has two clearly separated stages. The output prior snaps back almost at once:
within tens of steps (a run evaluated every 5 steps after the switch: half of the excess is gone after 5 steps, 90 % after 20; a jump faster than the 5-step resolution plus a component with τ ≈ 12 steps). The representation's cost then decays slowly, from 0.016 nats to 0.005 after 400 steps and to the
seed-noise level (0.001) after about 6000 steps.

## Limitations

* **Small.** 0.66 M parameters, 16 M tokens, one synthetic language. The exposure law and the
  recalibration result are about token *types*; real text has structure beyond types (phrases, facts,
  skills) for which "exposures" are not defined this simply.
* **Constant learning rate** after warm-up, no decay and no weight decay, to keep "time" simple. Schedules
  interact with every result here.
* **One seed** for most variants; three seeds for the reference AdamW run and for the best AdamW and Muon settings.
* The evaluation set has 131 k tokens; the rarest bucket (≈ 8×10⁻⁵) has about 10 occurrences per type,
  so its per-bucket numbers carry the largest noise (error bars in the figures).

## Reproduce

```bash
pip install torch numpy scipy matplotlib
python -m ltp.adjoint 2                  # costate check
bash run_queue.sh queue_main.txt         # sweeps: seeds, lr, beta2, width, depth, Muon, heavy ball
bash run_queue.sh queue_weight.txt       # reweighting and switch runs
bash run_queue.sh queue_extra.txt        # extra seeds, gradient-flow reference
python -m ltp.calibrate rw_a0.5 sgdm09_base ...   # per-bucket logit recalibration of the named runs -> calib.json
python -m ltp.report                     # every result figure and results.json
python -m ltp.explain                    # the two schematic figures (no runs needed)
```

Each run writes `log.json` (committed here) and `model.pt` (not committed; `calibrate` needs it, so rerun a run to recalibrate it).
Runs are restartable: finished runs are skipped and interrupted ones resume bit-exactly from a checkpoint.
A full 8000-step run takes 10–15 minutes on two CPU threads.

## Repository layout

| path | what it is |
|---|---|
| `ltp/data.py` | the synthetic language: sampler with exact next-token log-probabilities |
| `ltp/model.py` | the pre-LayerNorm GPT |
| `ltp/optim.py` | Muon (Newton–Schulz orthogonalised momentum) |
| `ltp/train.py` | training with per-type logging, loss weights, a weighting switch, checkpoints |
| `ltp/adjoint.py` | the costate check of section 1 |
| `ltp/calibrate.py` | per-bucket logit recalibration of a trained model |
| `ltp/analysis.py`, `ltp/report.py` | buckets, exposures, fits; every result figure and `results.json` |
| `ltp/explain.py` | the two schematic figures |
| `queue_*.txt`, `run_queue.sh` | every run, one line each |
| `runs/*/log.json` | the logs of every run (per-type excess loss and exposure counts at every evaluation) |
| `calib.json`, `results.json` | recalibration results and every number quoted here |
| `prediction_alpha1.txt` | the prediction written down before the α = 1 run finished |

## References

* Y. LeCun, *A theoretical framework for back-propagation*, Proceedings of the 1988 Connectionist Models Summer School.
* R. T. Q. Chen, Y. Rubanova, J. Bettencourt, D. Duvenaud, *Neural ordinary differential equations*, NeurIPS 2018.
* B. T. Polyak, *Some methods of speeding up the convergence of iteration methods*, USSR Comput. Math. Math. Phys. 4(5), 1–17 (1964).
* A. K. Menon, S. Jayasumana, A. S. Rawat, H. Jain, A. Veit, S. Kumar, *Long-tail learning via logit adjustment*, ICLR 2021.
* N. Kandpal, H. Deng, A. Roberts, E. Wallace, C. Raffel, *Large language models struggle to learn long-tail knowledge*, ICML 2023.
* S. M. Xie et al., *DoReMi: Optimizing data mixtures speeds up language model pretraining*, NeurIPS 2023.
* K. Jordan et al., *Muon: An optimizer for hidden layers in neural networks* (2024), https://kellerjordan.github.io/posts/muon/

## Citation

```bibtex
@misc{koester2026llmtrainingphysics,
  author = {K{\"o}ster, Felix},
  title  = {The physics of {LLM} training, tested on a language with known probabilities},
  year   = {2026},
  url    = {https://github.com/fekoester/llm-training-physics}
}
```

MIT licence. Write-up: [fekoester.github.io/projects/llm-training-dynamics](https://fekoester.github.io/projects/llm-training-dynamics/).
