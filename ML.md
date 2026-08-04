# ML Foundations — Revision Outline

> Read this top to bottom once to rebuild the map. Then use the headers as
> flashcards: cover the body, say the answer out loud, check yourself.
> Quizzing on this comes later — this pass is just for reloading the model in your head.

## Table of Contents
1. [The Learning Problem](#1-the-learning-problem)
2. [Loss Functions — and why you'd pick one over another](#2-loss-functions)
3. [Gradient Descent](#3-gradient-descent)
4. [Bias–Variance Tradeoff & Regularization](#4-biasvariance-tradeoff--regularization)
5. [Evaluation Metrics](#5-evaluation-metrics)
6. [Classical Algorithms Cheat Sheet](#6-classical-algorithms-cheat-sheet)
7. [Feature Engineering, Splits & Leakage](#7-feature-engineering-splits--leakage)
8. [Interview Traps](#8-interview-traps)

---

## 1. The Learning Problem

Every supervised ML model is doing one thing: approximating an unknown
function `f` that maps inputs `X` to outputs `y`, using a finite sample of
`(X, y)` pairs, such that it generalizes to pairs it hasn't seen.

```
true world:      y = f(X) + noise        (f is unknown, noise is irreducible)
your model:       ŷ = f̂(X; θ)             (θ = learned parameters)
training:         find θ that makes ŷ ≈ y on the sample
goal:             ŷ ≈ y on data NOT in the sample (generalization)
```

Three flavors:
- **Supervised** — you have labels `y`. Regression (continuous `y`) or
  classification (categorical `y`).
- **Unsupervised** — no labels, you're finding structure (clustering,
  dimensionality reduction, density estimation).
- **Reinforcement learning** — no fixed dataset at all; an agent generates
  its own data by acting in an environment and getting a reward signal.

Everything downstream — loss functions, optimizers, regularization — exists
to answer one question: **how do we find good θ without just memorizing the
training sample?** That tension (fit the data vs. don't just memorize it) is
the bias–variance tradeoff, and it is the single idea that ties this whole
document together.

---

## 2. Loss Functions

A loss function is how you turn "how wrong is my prediction" into a single
number you can minimize. **The loss you pick encodes assumptions about your
data and your error tolerance** — this is the part interviewers actually
probe, because picking MSE by reflex without knowing why is the tell of
someone who never had to debug a model that wouldn't converge.

### Regression losses

| Loss | Formula (per example) | Penalizes | Use when |
|---|---|---|---|
| **MSE** (L2) | `(y − ŷ)²` | Large errors *quadratically* | Errors are Gaussian-ish, you want to punish big misses hard, outliers are genuine signal not noise |
| **MAE** (L1) | `\|y − ŷ\|` | All errors linearly | You have outliers/noisy labels you don't want to dominate the loss; median-like behavior |
| **Huber** | MSE for small errors, MAE for large ones | Best of both | You want MSE's smooth gradient near zero but MAE's robustness to outliers |

**Why this matters and isn't just trivia:** MSE's gradient is proportional
to the error itself (`d/dŷ (y-ŷ)² = -2(y-ŷ)`), so one huge outlier produces a
huge gradient and yanks your weights toward fitting that one point. MAE's
gradient is constant magnitude (`±1`) regardless of error size — it doesn't
care how wrong you were, just the direction — so outliers can't dominate
training, but the constant gradient near zero also means it doesn't smoothly
settle into a minimum (a real practical annoyance for optimizers). Huber is
the compromise: quadratic (smooth, informative gradient) close to the
target, linear (bounded gradient) far from it.

### Classification losses

| Loss | Formula | Intuition | Use when |
|---|---|---|---|
| **Binary cross-entropy (log loss)** | `-[y·log(ŷ) + (1-y)·log(1-ŷ)]` | Penalizes confident wrong predictions extremely harshly (log→∞ as ŷ→0) | Binary classification with probabilistic output (sigmoid) |
| **Categorical cross-entropy** | `-Σ y_i · log(ŷ_i)` | Same idea, multi-class | Multi-class classification with softmax output |
| **Hinge loss** | `max(0, 1 - y·ŷ)` | Doesn't care about being "confidently right" past a margin — only cares about the decision boundary | SVMs; when you want a max-margin classifier, not a calibrated probability |

**Why cross-entropy and not MSE for classification?** You *can* use MSE on
a sigmoid output, but the combination has a bad property: when the
prediction is very wrong (e.g. true label 1, predicted 0.01), the sigmoid is
saturated (flat), so its gradient is near zero — **the model is maximally
wrong and barely learns anything from it.** Cross-entropy's gradient
combined with sigmoid/softmax cancels that saturation out algebraically
(the gradient of softmax+cross-entropy simplifies to just `ŷ - y`, clean and
proportional to the error, no vanishing). This is the real reason, not just
"cross-entropy is what people use."

**Why hinge loss for SVMs and not cross-entropy?** Cross-entropy keeps
pushing weights to make correct predictions *more* confident forever
(log never hits zero). Hinge loss is zero once you're past the margin —
it stops caring. That's the point of an SVM: find *a* max-margin boundary,
don't keep over-optimizing points that are already safely classified.

```mermaid
graph LR
    A["Choose loss function"] --> B{Regression or classification?}
    B -->|Regression| C{Outliers a problem?}
    C -->|No, Gaussian-ish noise| D[MSE]
    C -->|Yes| E{Need smooth gradient near 0?}
    E -->|Yes| F[Huber]
    E -->|No, just want robustness| G[MAE]
    B -->|Classification| H{Need calibrated probabilities?}
    H -->|Yes| I[Cross-Entropy]
    H -->|No, just a boundary| J[Hinge / SVM]
```

---

## 3. Gradient Descent

The optimization workhorse behind almost every ML/DL model: you can't solve
`θ* = argmin L(θ)` in closed form for most models, so you walk downhill on
the loss surface instead.

```
θ_new = θ_old − η · ∇L(θ_old)
```
- `∇L(θ)` — the gradient: the direction of *steepest increase* of the loss.
  We move the *opposite* way (hence the minus sign) because we want to
  decrease loss.
- `η` (eta) — the **learning rate**. Too big → you overshoot the minimum
  and can diverge/oscillate. Too small → training crawls, and you can get
  stuck in shallow local structure for a very long time.

### Visualizing it

Picture the loss as a bowl (convex case, like linear regression with MSE).
Gradient descent is a ball rolling downhill, but it only ever looks at the
*local slope under its feet* — it has no idea where the true bottom is.

```
Loss
 |    η too small                η just right              η too large
 |   *                          *                          *
 |    *                          *                        *   *
 |     *                          *                      *     *
 |      *                          *                    *       *
 |       *  *  *  *  *              *                  *  (diverges) *
 |________________________  |___________________|  ______________________
              θ                        θ                       θ
   (crawls, many tiny steps)   (converges cleanly)    (overshoots, oscillates)
```

### Three flavors, by how much data you use per step

| Variant | Gradient computed on | Pros | Cons |
|---|---|---|---|
| **Batch GD** | Entire dataset | Stable, accurate gradient | Slow per step, doesn't fit in memory at scale |
| **Stochastic GD (SGD)** | One example | Fast steps, noise can help escape shallow local minima | Very noisy path, never fully "settles" |
| **Mini-batch GD** | A batch (e.g. 32–512) | Practical middle ground; vectorizes well on GPU | Batch size becomes a tunable hyperparameter |

In practice "SGD" in every DL framework means mini-batch GD — pure
one-example SGD is rare outside theory.

### Convex vs. non-convex

- **Convex** (linear/logistic regression): one global minimum, bowl-shaped,
  gradient descent is *guaranteed* to find it (with a sane learning rate).
- **Non-convex** (neural nets): the loss surface has many local minima,
  saddle points, and plateaus. Gradient descent has no global guarantee —
  but empirically, in very high-dimensional spaces (millions of params),
  bad local minima are rare; **saddle points** (flat in some directions,
  curved in others) are the actual practical obstacle, which is part of why
  momentum-based optimizers (§ in DL.md) matter so much for deep nets.

---

## 4. Bias–Variance Tradeoff & Regularization

This is the master idea. Total expected error decomposes as:

```
Error = Bias² + Variance + Irreducible noise
```

- **Bias** — error from a model that's *too simple* to capture the true
  pattern (underfitting). It's consistently wrong in the same way no
  matter what training data you give it.
- **Variance** — error from a model that's *too sensitive to the specific
  training sample* (overfitting). Give it a different training set and its
  predictions swing wildly.

```
Underfit (high bias)         Good fit                Overfit (high variance)
   o   o                        o   o                     o   o
 o   ___   o                  o  /‾‾\  o                o  /\/\/\  o
o  _/    \_ o                o /    \ o               o  |      | o
   ─────────                   ────                    ──┘      └──
 (straight line               (smooth curve            (wiggles through
  through curved data)         through the shape)        every single point)
```

**Diagnosing which one you have — learning curves:**

```
High bias (underfitting):          High variance (overfitting):
error                              error
 |  train ─────────                 |  train ────────────────────
 |  val   ─────────  (both flat,    |          \_____________ (gap that
 |                    both high,    |  val   ────────           doesn't close)
 |                    close gap)    |
 |_____________________ samples     |_____________________ samples
Fix: bigger model, more features,   Fix: more data, regularization,
     fewer constraints                   simpler model, dropout
```

### Regularization — how you fight variance

| Technique | Mechanism | Effect |
|---|---|---|
| **L2 (Ridge)** | Adds `λ·Σθ²` to the loss | Shrinks all weights smoothly toward zero, never exactly zero |
| **L1 (Lasso)** | Adds `λ·Σ\|θ\|` to the loss | Can push weights to *exactly* zero → automatic feature selection, sparse models |
| **Elastic Net** | Both combined | Sparsity + stability when features are correlated (L1 alone picks one arbitrarily among correlated features) |
| **Early stopping** | Stop training when val loss stops improving | Prevents the model from using extra epochs to memorize noise |
| **Cross-validation** | Rotate which slice of data is held out | Better estimate of generalization than a single train/val split |

**Why does L1 give exact zeros and L2 doesn't?** Geometrically: L1's
constraint region is a diamond (has corners) — the loss contour is more
likely to first touch it exactly at a corner, where some coordinate is 0.
L2's constraint region is a circle (no corners) — the tangent point almost
never lands exactly on an axis. Same reasoning generalizes to n dimensions.

`λ` is the knob: `λ = 0` → no regularization (fit training data as well as
possible, risk high variance). `λ → ∞` → weights forced to ~0, model
predicts the mean/majority class (all bias, no variance). You tune `λ` via
validation performance, not training performance.

---

## 5. Evaluation Metrics

**Accuracy lies to you on imbalanced data.** A model that always predicts
"not fraud" on a dataset that's 99% not-fraud is 99% accurate and useless.
This is the single most common evaluation mistake, and interviewers ask
about it constantly.

### Confusion matrix (binary)

```
                  Predicted +        Predicted -
Actual +          True Positive      False Negative   ("Type II error")
Actual -          False Positive     True Negative     ("Type I error")
                  ("Type I error")
```

| Metric | Formula | Answers |
|---|---|---|
| **Precision** | `TP / (TP + FP)` | "Of everything I flagged positive, how much was actually positive?" |
| **Recall** (Sensitivity) | `TP / (TP + FN)` | "Of everything actually positive, how much did I catch?" |
| **F1** | `2 · P·R / (P+R)` | Harmonic mean — punishes a big gap between precision and recall |
| **ROC-AUC** | Area under TPR vs FPR curve across thresholds | Threshold-independent ranking quality |

**Precision vs. recall — pick based on which error is expensive:**
- Spam filter: false positive (real email marked spam) is costly →
  **prioritize precision**.
- Cancer screening: false negative (missed cancer) is costly →
  **prioritize recall**.
- There's no free lunch — pushing the classification threshold to raise
  one *always* lowers the other. That tradeoff curve is exactly what
  ROC-AUC and Precision-Recall curves visualize.

**ROC-AUC vs PR-AUC:** ROC-AUC can look deceptively good on heavily
imbalanced data because the false-positive rate denominator (all negatives)
is huge, so FPR stays low even with many false positives in absolute terms.
**Precision-Recall AUC is the more honest metric under class imbalance**
because precision's denominator is *predicted positives*, which is small
and sensitive when negatives vastly outnumber positives.

---

## 6. Classical Algorithms Cheat Sheet

| Algorithm | Core idea | Loss/objective | Watch out for |
|---|---|---|---|
| **Linear Regression** | Fit a hyperplane minimizing squared error | MSE | Sensitive to outliers, assumes linearity |
| **Logistic Regression** | Linear boundary, squashed through sigmoid into a probability | Cross-entropy | Linear decision boundary only (in raw feature space) |
| **Decision Tree** | Recursively split feature space to maximize purity of each leaf | Gini impurity / entropy (information gain) | Overfits badly if grown deep/unpruned; high variance |
| **Random Forest** | Bag many decision trees on bootstrapped samples + random feature subsets, average/vote | Same as tree, averaged | Reduces variance of a single tree via averaging (bagging); less interpretable |
| **Gradient Boosting (XGBoost etc.)** | Sequentially fit trees to the *residual errors* of the ensemble so far | Whatever loss you configure, minimized via gradient steps in function space | Powerful but easy to overfit if not regularized/early-stopped; sequential = slower to train than RF |
| **SVM** | Find the max-margin hyperplane separating classes (optionally via kernel trick into higher dims) | Hinge loss + margin regularization | Doesn't scale well to huge datasets; kernel choice matters a lot |
| **KNN** | Predict using the majority/average of the k nearest training points | None learned — "lazy learning" | No training cost but expensive at inference; very sensitive to feature scaling |
| **Naive Bayes** | Apply Bayes' rule assuming features are conditionally independent given the class | Maximum likelihood | The independence assumption is almost always false, yet it works surprisingly well, especially for text |
| **K-Means** | Partition data into k clusters minimizing within-cluster variance | Sum of squared distances to centroid | Must pick k upfront; sensitive to initialization and outliers; assumes spherical clusters |
| **PCA** | Project data onto the directions (principal components) that capture the most variance | Maximize variance explained / minimize reconstruction error | It's linear — won't capture nonlinear structure (that's what t-SNE/UMAP are for); always scale features first |

**Bagging vs. Boosting, the one-liner that always comes up:**
Bagging (Random Forest) trains models **independently in parallel** on
random subsets and averages them → primarily reduces **variance**.
Boosting (XGBoost/AdaBoost) trains models **sequentially**, each one
correcting the previous ensemble's mistakes → primarily reduces **bias**
(but can increase variance/overfit if you boost too long, hence early
stopping / learning rate shrinkage in boosting libraries).

---

## 7. Feature Engineering, Splits & Leakage

- **Scaling** — Standardize (zero mean, unit variance) or normalize
  features before distance-based methods (KNN, SVM, k-means) or gradient
  descent-trained models. Tree-based models don't need it (splits are
  scale-invariant).
- **Encoding categoricals** — One-hot for low-cardinality nominal
  categories; target/ordinal encoding for high-cardinality (careful: target
  encoding using the label is a classic leakage source if not done with
  proper cross-fold encoding).
- **Train/Val/Test split** — Train fits parameters, Val tunes
  hyperparameters and decides when to stop, Test is touched *once* at the
  very end to report a generalization estimate. If you tune on the test
  set, it's no longer a valid estimate of generalization — you've
  implicitly fit to it.
- **Cross-validation (k-fold)** — Rotate the val fold across k splits,
  average the metric. More robust estimate than one split, standard when
  data is limited; costs k× the training time.

**Data leakage — the bug that makes your model look great and then fail in
production:**
- Fitting a scaler/encoder on the *full* dataset before splitting (test
  statistics leak into training).
- A feature that's a proxy for the label available only because of
  hindsight (e.g., "number of days until cancellation" as a feature for
  predicting cancellation).
- Doing feature selection using the *entire* dataset (including test) before
  splitting.
- Temporal leakage — using future information to predict the past in
  time-series data (must split by time, not randomly).

Rule of thumb: **any transformation that "learns" something from data
(mean, scale, target encoding, feature selection) must be fit on train only,
then applied to val/test** — never fit on the combined set.

---

## 8. Interview Traps

Quick-fire answers to the "why" questions that catch people who only know
the *what*:

- **"Why not always use the most complex model?"** — Bias-variance: more
  capacity lowers bias but raises variance; past a point, added complexity
  memorizes noise instead of learning signal, and generalization gets worse
  even though training error keeps falling.
- **"Why does accuracy fail on imbalanced data, and what do you use
  instead?"** — See §5. Use precision/recall/F1, PR-AUC, or a
  cost-weighted metric aligned to which error type is actually expensive.
- **"L1 vs L2 — when would you pick one?"** — L1 when you suspect many
  features are irrelevant and want automatic selection/sparsity
  (interpretability). L2 when you believe most features contribute a little
  and you just want to prevent any single weight from exploding
  (multicollinearity-robust).
- **"Why k-fold CV instead of one train/val split?"** — A single split's
  performance estimate has high variance itself, especially on small
  datasets — you might get a lucky or unlucky split. Averaging over k folds
  gives a more reliable estimate at the cost of k× compute.
- **"Why do tree ensembles not need feature scaling but linear
  models/KNN/SVM do?"** — Trees split on a threshold per feature
  independently (`is age > 30?`), so scale doesn't change the split
  decision. Distance-based and gradient-based methods combine features
  via magnitude, so a feature on a scale of 1000s will dominate one on a
  scale of 0–1 unless scaled.
