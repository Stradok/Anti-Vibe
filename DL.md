# Deep Learning Foundations — Revision Outline

> Builds directly on `ML.md` — gradient descent and loss functions are assumed
> knowledge here. This file stops at core neural-network mechanics (not
> Transformers/attention — those get their own file, since they're the bridge
> into finetuning and RAG).

## Table of Contents
1. [From Perceptron to MLP](#1-from-perceptron-to-mlp)
2. [Forward Pass — a tiny worked example](#2-forward-pass--a-tiny-worked-example)
3. [Activation Functions](#3-activation-functions)
4. [Backpropagation — worked end to end](#4-backpropagation--worked-end-to-end)
5. [Weight Initialization](#5-weight-initialization)
6. [Vanishing & Exploding Gradients](#6-vanishing--exploding-gradients)
7. [Normalization (BatchNorm vs LayerNorm)](#7-normalization-batchnorm-vs-layernorm)
8. [Optimizers — SGD to AdamW](#8-optimizers--sgd-to-adamw)
9. [Regularization in Deep Nets](#9-regularization-in-deep-nets)
10. [Learning Rate Schedules](#10-learning-rate-schedules)
11. [Interview Traps](#11-interview-traps)

---

## 1. From Perceptron to MLP

A single perceptron is just logistic regression: `ŷ = σ(w·x + b)`. It can
only draw a **straight line** (or hyperplane) boundary — it cannot solve
XOR, the classic example of a non-linearly-separable problem.

Stack layers, and put a **non-linear activation** between them, and you get
a Multi-Layer Perceptron (MLP):

```
input x → [Linear → Activation] → [Linear → Activation] → ... → output ŷ
           hidden layer 1          hidden layer 2
```

**Why the non-linearity matters — this is the whole point of "deep"
learning:** if you stack linear layers *without* an activation in between,
the composition of linear functions is still just one linear function
(`W2(W1x) = (W2W1)x`). No amount of depth adds expressive power without
non-linear activations breaking that collapse. The **Universal
Approximation Theorem** says an MLP with even one hidden layer (with enough
width and a non-linear activation) can approximate any continuous function
— but "can" doesn't mean "learns it efficiently from finite data," which is
why depth (more layers, each narrower) tends to generalize better in
practice than one enormous shallow layer: depth lets the network build
hierarchical features (edges → shapes → objects, or tokens → phrases →
meaning) instead of memorizing one giant lookup table.

---

## 2. Forward Pass — a tiny worked example

One neuron, two inputs, so you can see every number:

```
x1 = 1.0, x2 = 2.0        (inputs)
w1 = 0.5, w2 = -0.3, b = 0.1   (weights + bias)

z = w1*x1 + w2*x2 + b = 0.5*1.0 + (-0.3)*2.0 + 0.1 = 0.5 - 0.6 + 0.1 = 0.0
a = σ(z) = 1 / (1 + e^0) = 0.5     (sigmoid activation)
```

That `a = 0.5` is the neuron's output — it becomes an input to the next
layer, or the final prediction if this is the output layer. Every neuron in
every layer of every network, no matter how large, is doing this same
two-step **linear combination → non-linear squashing** operation. A
"forward pass" is just doing this for every neuron, layer by layer, until
you reach the output.

---

## 3. Activation Functions

| Function | Formula | Range | Problem it has / solves |
|---|---|---|---|
| **Sigmoid** | `1/(1+e^-z)` | (0, 1) | Saturates for \|z\| large → gradient ≈ 0 there (vanishing gradient). Output not zero-centered, which slows convergence. Still used for output layer of binary classifiers (needs a probability). |
| **Tanh** | `(e^z - e^-z)/(e^z + e^-z)` | (-1, 1) | Zero-centered (better than sigmoid), but *still* saturates at the extremes → still vanishes. |
| **ReLU** | `max(0, z)` | [0, ∞) | No saturation for z>0 → gradient is a clean constant (1), which is *why deep nets became trainable at all*. But "dies": if a neuron's weights land such that z<0 for all inputs, its gradient is permanently 0 and it never updates again ("dying ReLU"). |
| **Leaky ReLU** | `z if z>0 else αz` (small α, e.g. 0.01) | (-∞, ∞) | Fixes dying ReLU by letting a small gradient flow when z<0. |
| **GELU** | smooth approximation of `z·Φ(z)` | (-∞, ∞) | Smooth everywhere (no hard kink at 0 like ReLU), empirically works better in Transformers — used in BERT/GPT. |

**Why ReLU displaced sigmoid/tanh as the default hidden-layer activation:**
it's purely about the gradient. Sigmoid/tanh gradients are at most 0.25 and
1.0 respectively *at their peak*, and shrink to ~0 away from the origin.
Backprop **multiplies gradients across layers** (chain rule, next section)
— multiply many numbers < 1 together across a 50-layer network and the
gradient reaching early layers is numerically zero. ReLU's gradient is
either exactly 0 or exactly 1 — no shrinkage on the "alive" path — so
gradients propagate through many layers largely undamped. This single fact
is why deep networks (not just wide ones) became practical.

---

## 4. Backpropagation — worked end to end

Backprop is just **the chain rule**, applied systematically layer by layer,
to compute how much each weight contributed to the final loss.

### The setup (continuing the neuron above)

```
x1=1.0, x2=2.0 → z = w1*x1 + w2*x2 + b → a = σ(z) → L = (y - a)²
target y = 1.0
```
Forward pass (from §2): `z = 0.0`, `a = σ(0) = 0.5`.
Loss: `L = (1.0 - 0.5)² = 0.25`.

### The question backprop answers
"If I nudge `w1` by a tiny amount, how much does `L` change?" — that's
`∂L/∂w1`. We don't have a direct formula from `L` to `w1`, but we have a
*chain* of small, known derivatives connecting them:

```
L  →  a  →  z  →  w1
∂L/∂w1 = ∂L/∂a · ∂a/∂z · ∂z/∂w1        (chain rule)
```

Compute each factor:
```
∂L/∂a = -2(y - a) = -2(1.0 - 0.5) = -1.0
∂a/∂z = σ(z)·(1 - σ(z)) = 0.5·0.5 = 0.25       (sigmoid's own derivative)
∂z/∂w1 = x1 = 1.0                               (z is linear in w1)

∂L/∂w1 = (-1.0) · (0.25) · (1.0) = -0.25
```

Then the weight update (plain gradient descent, learning rate η = 0.1):
```
w1_new = w1 - η · ∂L/∂w1 = 0.5 - 0.1·(-0.25) = 0.5 + 0.025 = 0.525
```
The sign makes sense: the model under-predicted (`a=0.5 < y=1.0`), `x1` was
positive, so increasing `w1` should push `a` up toward `y` — and that's
exactly what the update did.

### Why this generalizes to arbitrarily deep networks

For a weight in an *early* layer, the chain just gets longer —
`∂L/∂w = ∂L/∂a_n · ∂a_n/∂a_{n-1} · ... · ∂a_2/∂a_1 · ∂a_1/∂w`. Each link is
a local, easy derivative (known from the layer's own math). The "back" in
backpropagation is literally that: you compute `∂L/∂(output)` once, then
walk backward layer by layer, reusing each layer's local gradient — you
never need the full symbolic chain, just the previous layer's gradient
times your local one. This reuse is also *why* it's efficient (`O(1)`
backward passes vs. computing each weight's gradient from scratch).

```mermaid
graph LR
    x1["x1, x2"] -->|forward| z["z = w·x + b"]
    z -->|forward| a["a = σ(z)"]
    a -->|forward| L["L = (y-a)²"]
    L -.->|"∂L/∂a  (backward)"| a
    a -.->|"∂a/∂z  (backward)"| z
    z -.->|"∂z/∂w  (backward)"| x1
```

---

## 5. Weight Initialization

**Why not initialize all weights to zero?** Every neuron in a layer would
compute the exact same output and receive the exact same gradient —
they'd update identically forever, staying identical. This is called the
**symmetry problem**, and it means a zero-initialized network can never
use more than 1 neuron's worth of capacity per layer, no matter how wide
you make it. Weights must start **randomly** so different neurons diverge.

But random isn't enough on its own — the *scale* of the randomness matters:
- Too large → activations/gradients grow layer over layer → explode.
- Too small → activations/gradients shrink layer over layer → vanish.

| Scheme | Designed for | Idea |
|---|---|---|
| **Xavier/Glorot** | Sigmoid/Tanh | Scale variance by `1/fan_in` (or the avg of fan_in/fan_out) so activations keep roughly the same variance layer to layer, matched to symmetric activations |
| **He (Kaiming)** | ReLU | Scale variance by `2/fan_in` — the factor of 2 accounts for ReLU zeroing out ~half the activations, which would otherwise halve the variance each layer if using Xavier's constant |

The general goal in both: keep the **variance of activations (forward) and
gradients (backward) roughly constant across layers**, so nothing
systematically shrinks or grows as signal passes through many layers.

---

## 6. Vanishing & Exploding Gradients

Direct consequence of the chain rule multiplying many numbers together
across depth:

```
∂L/∂w_early = (product of many layer-local gradient terms) × ∂z/∂w_early
```

- If most of those terms are **< 1** (e.g. saturated sigmoid, or small
  weight-init scale) → the product shrinks toward 0 → **vanishing
  gradient** → early layers barely update → network effectively stops
  learning in its earliest layers.
- If most terms are **> 1** (e.g. large weight-init scale, no
  normalization) → the product grows unboundedly → **exploding gradient**
  → huge weight updates → loss goes to NaN/diverges.

### The fixes, and which problem each targets

| Fix | Targets | How |
|---|---|---|
| ReLU-family activations | Vanishing | Gradient is 0 or 1, not shrinking fractions (§3) |
| He/Xavier init | Both | Keeps per-layer variance stable from the start (§5) |
| BatchNorm / LayerNorm | Both | Actively re-centers/re-scales activations every layer, so they can't drift regardless of what earlier layers did (§7) |
| Residual/skip connections | Vanishing (mainly) | `output = F(x) + x` gives the gradient a direct `+1` path around `F`, so even if `F`'s gradient is tiny, the identity path still carries signal back — this is *the* reason 100+ layer ResNets and deep Transformers are trainable at all |
| Gradient clipping | Exploding | Cap the gradient's norm at a threshold before the weight update, so one bad batch can't blow up the weights |

---

## 7. Normalization (BatchNorm vs LayerNorm)

Both do the same core math — normalize to zero mean, unit variance, then
apply a learned scale `γ` and shift `β` so the network can undo the
normalization if that's actually better for a given feature:

```
x̂ = (x - mean) / sqrt(var + ε)
out = γ·x̂ + β          (γ, β are learned parameters, not fixed)
```

**The only difference is *which axis* you compute mean/var over:**

```
BatchNorm: normalize each feature across the BATCH
           (statistics computed over all examples, per feature/channel)

LayerNorm: normalize each example across its own FEATURES
           (statistics computed over all features, per single example)
```

**Why BatchNorm struggles for sequence models / small batches, and
LayerNorm is the Transformer default:**
- BatchNorm's statistics depend on *other examples in the batch* — with
  variable-length sequences (padding), tiny batches, or at inference time
  when batch size might be 1, those statistics get unstable or require
  awkward running-average bookkeeping.
- LayerNorm's statistics depend only on **that one example's own
  features** — completely independent of batch size or other examples in
  the batch, and identical at train and inference time. That
  batch-independence is exactly what you want for Transformers processing
  variable-length token sequences, which is why every major LLM uses
  LayerNorm (or its cheaper cousin RMSNorm) instead of BatchNorm.

**Why normalization helps training generally:** it keeps the input
distribution to every layer stable and well-scaled regardless of what
earlier layers are doing, which (a) fights vanishing/exploding gradients
directly (§6) and (b) lets you use a much higher learning rate safely,
since activations can't run away to extreme scales.

---

## 8. Optimizers — SGD to AdamW

Every optimizer below is solving a specific, concrete failure mode of the
one before it. Learn them in this order, not as a flat list — the order
*is* the reasoning.

### Plain SGD
```
θ = θ - η·∇L(θ)
```
Problem: on a loss surface shaped like a narrow ravine (steep in one
direction, shallow in another — extremely common in real nets), plain SGD
**oscillates** across the steep direction while crawling slowly along the
shallow one toward the actual minimum.

```
   steep direction (oscillates)
        ↑↓↑↓↑↓
    ────────────────→  shallow direction (crawls)
        toward minimum
```

### SGD + Momentum
```
v = β·v_prev + ∇L(θ)         (velocity accumulates past gradients)
θ = θ - η·v
```
Fix: accumulate a running "velocity" — gradients that keep pointing the
same way (the shallow, consistent direction toward the minimum) build up
speed; gradients that flip sign every step (the oscillating steep
direction) cancel out in the average. Literally a ball rolling downhill
with inertia, which is the standard metaphor for a reason.

### RMSProp
```
s = β·s_prev + (1-β)·(∇L)²          (running average of squared gradients, per-parameter)
θ = θ - η · ∇L / (sqrt(s) + ε)
```
Different problem: some parameters consistently get large gradients,
others consistently get tiny ones (common with sparse features / uneven
scale). A single global `η` is a bad fit for both at once. RMSProp keeps a
**per-parameter** running average of squared gradient magnitude and divides
by it — parameters with historically large gradients get their effective
step size shrunk, parameters with historically small gradients get it
grown. This is "adaptive" learning rate — adaptive **per parameter**, not
over time.

### Adam = Momentum + RMSProp combined
```
m = β1·m_prev + (1-β1)·∇L              (1st moment: momentum, direction)
v = β2·v_prev + (1-β2)·(∇L)²           (2nd moment: RMSProp, per-param scale)
m̂ = m / (1-β1^t), v̂ = v / (1-β2^t)     (bias correction — m,v start at 0, so early
                                          steps are biased toward 0 without this)
θ = θ - η · m̂ / (sqrt(v̂) + ε)
```
Adam is the default because it gets both benefits at once: momentum's
smoothing across oscillating directions, and RMSProp's per-parameter
adaptive scaling. The bias-correction terms exist purely because `m` and
`v` are initialized to zero, which would otherwise make the very first
several steps artificially small.

### AdamW — the one actually used for Transformers/LLMs
Plain Adam applies weight decay (L2-style regularization) *inside* the
adaptive gradient computation — it gets scaled by the same `sqrt(v̂)`
adaptive term as the gradient itself, which **couples weight decay's
strength to the optimizer's per-parameter adaptive scaling** in a way
that's not actually what you want (a parameter with a small gradient
history gets *less* weight decay too, which is backwards from the
regularization intent). AdamW decouples them: weight decay is applied
**directly to the weights**, separately from the gradient-based update:
```
θ = θ - η·(m̂ / (sqrt(v̂) + ε)  +  λ·θ)
                                  ^^^^ decoupled decay, not run through Adam's adaptive scaling
```
This decoupling measurably improves generalization, and is why AdamW (not
Adam) is the standard optimizer for training Transformers.

| Optimizer | Solves | Doesn't solve |
|---|---|---|
| SGD | Nothing extra — baseline | Oscillation, uneven per-param scale |
| SGD+Momentum | Oscillation in ravines | Uneven per-param scale |
| RMSProp | Uneven per-param gradient scale | Oscillation smoothing (less directly) |
| Adam | Both at once | Weight decay was coupled wrongly |
| AdamW | Weight decay decoupled properly | — (current default for Transformers) |

---

## 9. Regularization in Deep Nets

Same *goal* as `ML.md` §4 (fight variance/overfitting), different
*mechanisms* specific to neural nets:

| Technique | Mechanism | Why it works |
|---|---|---|
| **Dropout** | Randomly zero out a fraction (e.g. 0.5) of neurons each forward pass during training only | Forces the network to not rely on any single neuron/co-adapted group of neurons — approximates training an ensemble of many thinned sub-networks and averaging them at inference |
| **Weight decay (L2)** | Same as `ML.md` §4, `λ·Σθ²` added to loss | Keeps individual weights small, prevents any single connection from over-dominating |
| **Data augmentation** | Synthetically expand training data (crops/flips for images, paraphrasing for text) | Model sees more variation of "the same underlying pattern," so it can't just memorize exact pixels/tokens |
| **Early stopping** | Stop when validation loss stops improving, even if training loss keeps falling | Training loss keeps improving by fitting noise past a point; val loss is your proxy for real generalization |
| **Label smoothing** | Replace hard 1.0/0.0 targets with e.g. 0.9/0.1 | Stops the model from becoming infinitely overconfident (cross-entropy pushes probability to 1.0 forever otherwise), improves calibration |

**Dropout at inference:** you turn it off entirely and instead scale
activations (or scale during training — "inverted dropout," what
frameworks actually implement) so the expected magnitude of activations
matches what the network saw on average during training. Forgetting this
mismatch is a classic bug source when people implement dropout by hand.

---

## 10. Learning Rate Schedules

A fixed `η` for the entire training run is rarely optimal:

- **Warmup** — start `η` near 0 and ramp up over the first N steps. Early
  in training, weights are randomly initialized and gradients/Adam's
  moment estimates (`m`, `v`) are noisy and unreliable (especially before
  bias correction has enough steps to stabilize) — a large step here can
  send the model somewhere it never recovers from. This is *especially*
  important for Adam/AdamW on Transformers, which is why virtually every
  LLM training run starts with a warmup phase.
- **Decay (cosine / linear / step)** — shrink `η` as training progresses.
  Early on you want big steps to make fast progress across the loss
  landscape; late in training you want small steps to settle precisely
  into a minimum instead of bouncing around it. Cosine decay is the common
  default for LLM pretraining because it decays smoothly with no abrupt
  jumps.

```
η
 |        warmup            cosine decay
 |          /‾‾\___
 |         /        \___
 |        /              \____
 |_______/____________________\_______→ training step
```

---

## 11. Interview Traps

- **"Why does ReLU work better than sigmoid in deep nets?"** — Gradient
  doesn't saturate/shrink for z>0, so it survives being multiplied across
  many layers during backprop (§3, §6), unlike sigmoid whose gradient is
  ≤0.25 everywhere and vanishes fast with depth.
- **"What's the actual difference between Adam and AdamW, precisely?"** —
  Where weight decay is applied: inside the adaptive-gradient computation
  (Adam, coupling decay strength to per-parameter gradient history) vs.
  applied directly to weights, decoupled from the adaptive term (AdamW).
  Not "AdamW is just Adam with L2" — that's Adam already; AdamW is a
  specific fix to how L2/decay interacts with adaptivity.
- **"Why do residual connections help train very deep networks?"** — They
  give gradients a direct additive path (`+x`) back to earlier layers that
  bypasses however small `F(x)`'s gradient might be, directly countering
  vanishing gradients (§6).
- **"BatchNorm vs LayerNorm — when would you use which?"** — BatchNorm
  when batch statistics are stable and meaningful (CNNs on images, fixed
  batch size); LayerNorm when examples shouldn't depend on each other or
  batch size (Transformers, variable-length sequences, small/variable
  batches, RNNs).
- **"Why warmup the learning rate?"** — Early training has unreliable
  gradients and (for Adam) uninitialized/noisy moment estimates; a big
  step on noisy signal can knock the model into a bad region it can't
  recover from. Ramping up gives the estimates time to stabilize first.
- **"Why does dropout help generalization?"** — It prevents co-adaptation:
  neurons can't rely on specific other neurons always being present, which
  forces more redundant, generalizable representations — functionally
  approximates training and averaging many thinned sub-networks.
