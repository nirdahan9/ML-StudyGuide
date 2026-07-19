# Machine Learning from Data — Mock Exam 5 (Practice) — with Solutions

**Style-matched to the Spring 2025 exams (A/B/C)** · **Time limit:** 3 hours
**Instructions:** Answer 4 out of 5 questions (25 points each). Only the formula sheet, a calculator, and a dictionary may be used. Prove or explain all your answers.

> *This practice exam covers course topics that the three real 2025 exams and mock exams 1–3 did not: the derivation of the least-squares normal equations together with the Pearson correlation coefficient and its limitations, and polynomial regression; decision-tree pruning (pre/post) evaluated on a validation set; the soft-margin SVM (slack variables, the hinge objective, the dual box constraint $0\le\lambda\le C$); Gaussian Naïve Bayes with continuous features; and one full EM iteration for a Gaussian mixture with the hard-EM / K-means connection. All topics are drawn from the course lectures/recitations (ML02, ML03, ML06–07, ML09/ML10, ML12). Solutions are written with extra intermediate detail.*

---

## Question 1: Linear Regression and Correlation (25 points)

Consider ordinary least-squares linear regression: given a design matrix $X\in\mathbb{R}^{n\times(p+1)}$ (first column all ones for the bias) and targets $y\in\mathbb{R}^n$, we minimize $J(w) = \|Xw - y\|^2$. Items 2–4 use the training data:

| $i$ | $x_i$ | $y_i$ |
|-----|-------|-------|
| 1   | 1     | 1     |
| 2   | 2     | 3     |
| 3   | 3     | 4     |

### Item 1 (5 pts)

Derive the **normal equations** for the minimizer $w^\star$ by setting the gradient of $J$ to zero, and give the closed-form (pseudoinverse) solution. State the condition under which the solution is unique.

**Solution:** Expand $J(w) = \|Xw-y\|^2 = (Xw-y)^\top(Xw-y) = w^\top X^\top X w - 2 w^\top X^\top y + y^\top y$. Its gradient is

$$\nabla J(w) = 2X^\top X\,w - 2X^\top y.$$

Setting $\nabla J(w^\star)=0$ gives the **normal equations**:

$$X^\top X\, w^\star = X^\top y.$$

If $X^\top X$ is invertible, the unique solution is the **pseudoinverse** formula

$$\boxed{w^\star = (X^\top X)^{-1}X^\top y.}$$

$X^\top X$ (a $(p+1)\times(p+1)$ matrix) is invertible **iff $X$ has full column rank**, i.e. its columns (features, including the bias) are linearly independent — which requires $n \ge p+1$ and no redundant/collinear features. (When $X^\top X$ is singular the minimizer is not unique; $J$ is still convex since $X^\top X\succeq 0$, so any solution of the normal equations is a global minimum.)

### Item 2 (6 pts)

Compute $w^\star = (w_0, w_1)$ for the data above using the normal equations. Show $X$, $X^\top X$, $X^\top y$, and the inversion.

**Solution:** With the bias column,

$$X = \begin{bmatrix} 1 & 1 \\ 1 & 2 \\ 1 & 3 \end{bmatrix},\qquad y = \begin{bmatrix}1\\3\\4\end{bmatrix}.$$

$$X^\top X = \begin{bmatrix} 3 & 6 \\ 6 & 14 \end{bmatrix},\qquad X^\top y = \begin{bmatrix} 1+3+4 \\ 1\cdot1 + 2\cdot3 + 3\cdot4 \end{bmatrix} = \begin{bmatrix} 8 \\ 19 \end{bmatrix}.$$

$\det(X^\top X) = 3\cdot14 - 6\cdot6 = 42-36 = 6$, so $(X^\top X)^{-1} = \frac{1}{6}\begin{bmatrix} 14 & -6 \\ -6 & 3\end{bmatrix}$. Then

$$w^\star = \frac{1}{6}\begin{bmatrix} 14 & -6 \\ -6 & 3\end{bmatrix}\begin{bmatrix} 8 \\ 19\end{bmatrix} = \frac{1}{6}\begin{bmatrix} 112-114 \\ -48+57 \end{bmatrix} = \frac{1}{6}\begin{bmatrix} -2 \\ 9 \end{bmatrix} = \left(-\tfrac{1}{3},\ \tfrac{3}{2}\right).$$

So $w_0 = -\tfrac13 \approx -0.333$, $w_1 = 1.5$. (Sanity check: predictions $\hat y = (1.167,\ 2.667,\ 4.167)$, residuals $(-0.167, 0.333, -0.167)$, SSE $\approx 0.167$.)

### Item 3 (5 pts)

Compute the **Pearson correlation coefficient** $r$ between $x$ and $y$ for this data, using

$$r = \frac{\sum_i (x_i-\bar x)(y_i-\bar y)}{\sqrt{\sum_i (x_i-\bar x)^2}\,\sqrt{\sum_i (y_i-\bar y)^2}}.$$

Interpret $r$ and $r^2$.

**Solution:** Means: $\bar x = \frac{1+2+3}{3} = 2$, $\bar y = \frac{1+3+4}{3} = \frac{8}{3} \approx 2.667$. Centered values:

| $i$ | $x_i-\bar x$ | $y_i-\bar y$ | product |
|-----|--------------|--------------|---------|
| 1 | $-1$ | $-5/3$ | $5/3$ |
| 2 | $0$ | $1/3$ | $0$ |
| 3 | $1$ | $4/3$ | $4/3$ |

$$S_{xy} = \tfrac53 + 0 + \tfrac43 = 3,\qquad S_{xx} = 1+0+1 = 2,\qquad S_{yy} = \tfrac{25}{9}+\tfrac{1}{9}+\tfrac{16}{9} = \tfrac{42}{9} = \tfrac{14}{3}\approx 4.667.$$

$$r = \frac{3}{\sqrt{2}\cdot\sqrt{14/3}} = \frac{3}{\sqrt{28/3}} = \frac{3}{3.055} \approx \mathbf{0.982}.$$

$r\approx 0.982$ is close to $+1$: a strong **positive linear** association ($x$ and $y$ increase together, nearly on a line). $r^2 \approx \mathbf{0.964}$ is the fraction of the variance in $y$ explained by the linear fit — about $96\%$ here, consistent with the tiny residuals in Item 2.

### Item 4 (5 pts)

State two important **limitations** of the Pearson correlation coefficient. Illustrate the first with the dataset $x = (-1, 0, 1)$, $y = (1, 0, 1)$: compute $r$ and explain what it reveals.

**Solution:** Two limitations:

1. **$r$ only measures *linear* association.** A strong nonlinear (e.g. quadratic) dependence can give $r=0$.
2. **$r$ is sensitive to outliers** (a single extreme point can inflate or deflate it), and — separately — **correlation does not imply causation**.

Illustration: $x=(-1,0,1)$, $y=x^2=(1,0,1)$, an exact deterministic relationship. Here $\bar x = 0$, $\bar y = \frac{2}{3}$, and

$$S_{xy} = (-1)(1-\tfrac23) + 0\cdot(0-\tfrac23) + (1)(1-\tfrac23) = -\tfrac13 + 0 + \tfrac13 = 0 \;\Longrightarrow\; r = 0.$$

So $r=0$ even though $y$ is *perfectly* determined by $x$ ($y=x^2$). The zero correlation reflects only the absence of a **linear** trend — the parabola is symmetric about $x=0$ — and completely misses the (nonlinear) dependence.

### Item 5 (4 pts)

Explain how **polynomial regression** of degree $m$ fits a nonlinear curve while still being a *linear* regression problem. What design matrix does it use, and what practical risk grows with $m$?

**Solution:** Polynomial regression fits $\hat y = \theta_0 + \theta_1 x + \theta_2 x^2 + \dots + \theta_m x^m$. Although this is nonlinear in $x$, it is **linear in the parameters** $\theta$, so it is solved by the *same* least-squares machinery after expanding each input into a basis of powers. The design matrix uses the mapping $\varphi(x) = (1, x, x^2, \dots, x^m)$ as columns:

$$X = \begin{bmatrix} 1 & x_1 & x_1^2 & \cdots & x_1^m \\ \vdots & & & & \vdots \\ 1 & x_n & x_n^2 & \cdots & x_n^m \end{bmatrix},$$

and $w^\star = (X^\top X)^{-1}X^\top y$ as before. The risk that grows with $m$ is **overfitting**: a high-degree polynomial has enough flexibility to pass through (or near) every training point, fitting noise and oscillating wildly between points — low training error but high generalization error. The degree $m$ is a complexity hyperparameter, chosen by validation / cross-validation.

---

## Question 2: Decision Trees and Pruning (25 points)

A resort predicts whether guests play tennis ($y\in\{+,-\}$) from two attributes: **Outlook** $\in\{$sun, rain$\}$ and **Wind** $\in\{$weak, strong$\}$. The training set:

| id | Outlook | Wind | $y$ |
|----|---------|------|-----|
| 1 | sun  | weak   | + |
| 2 | sun  | strong | + |
| 3 | rain | weak   | + |
| 4 | rain | strong | − |
| 5 | rain | strong | − |

### Item 1 (4 pts)

Compute the entropy $H(S)$ of the training set and the **information gain** $\text{IG}(S, \text{Outlook})$. (Use $\log_2$; recall $H(S) = -\sum_c p_c\log_2 p_c$.)

**Solution:** The set has $3$ positives and $2$ negatives ($n=5$):

$$H(S) = -\tfrac35\log_2\tfrac35 - \tfrac25\log_2\tfrac25 = -0.6\cdot(-0.737) - 0.4\cdot(-1.322) \approx 0.442 + 0.529 = \mathbf{0.971}.$$

Splitting on Outlook gives two children: **sun** $= \{1,2\} = \{+,+\}$ (pure, $H=0$) and **rain** $= \{3,4,5\} = \{+,-,-\}$ with $1$ positive, $2$ negatives:

$$H(\text{rain}) = -\tfrac13\log_2\tfrac13 - \tfrac23\log_2\tfrac23 \approx 0.528 + 0.390 = 0.918.$$

$$\text{IG}(S,\text{Outlook}) = H(S) - \tfrac25 H(\text{sun}) - \tfrac35 H(\text{rain}) = 0.971 - \tfrac25\cdot 0 - \tfrac35\cdot 0.918 \approx 0.971 - 0.551 = \mathbf{0.420}.$$

### Item 2 (5 pts)

Build the greedy decision tree that achieves **zero training error**. Draw it and specify the split at each node.

**Solution:** The root splits on **Outlook** (the sun child is already pure). The rain child $\{3,4,5\} = \{+,-,-\}$ is impure; splitting it on **Wind** perfectly separates it: rain & weak $= \{3\} = \{+\}$ (pure) and rain & strong $= \{4,5\} = \{-,-\}$ (pure). The resulting depth-2 tree:

```
Root: Outlook?
├─ sun  → predict +            (leaf: {1,2})
└─ rain → Wind?
         ├─ weak   → predict + (leaf: {3})
         └─ strong → predict − (leaf: {4,5})
```

All five samples reach a pure leaf, so the training error is **0**. (No single split gives zero error, since neither Outlook nor Wind alone yields two pure children.)

### Item 3 (7 pts)

We are given a **validation set**:

| id | Outlook | Wind | $y$ |
|----|---------|------|-----|
| 6 | rain | weak   | − |
| 7 | rain | weak   | − |
| 8 | rain | strong | − |
| 9 | sun  | strong | + |

Define **pre-pruning** and **post-pruning**. Then consider post-pruning the tree of Item 2 by replacing the entire "rain" subtree with a single leaf whose label is the majority of its training samples. Evaluate **both** trees (full and pruned) on the validation set, and decide which to keep.

**Solution:** **Pre-pruning** stops growing the tree early — a node is *not* split (kept as a leaf) if a stopping criterion is met (e.g. the split's validation gain is not significant, the node is small/pure enough, or a depth limit is hit). **Post-pruning** first grows the full tree and then removes subtrees bottom-up, replacing a subtree by a leaf whenever doing so does not hurt (or improves) performance on a held-out validation set.

The **pruned** tree replaces the rain subtree with one leaf labeled by the majority of the rain training samples $\{3,4,5\} = \{+,-,-\}$, i.e. "**−**":

```
Root: Outlook?          ├─ sun  → predict +
                        └─ rain → predict −
```

Now evaluate on the validation set:

| id | Outlook, Wind | true $y$ | full tree | pruned tree |
|----|---------------|----------|-----------|-------------|
| 6 | rain, weak   | − | rain&weak → **+** ✗ | rain → **−** ✓ |
| 7 | rain, weak   | − | rain&weak → **+** ✗ | rain → **−** ✓ |
| 8 | rain, strong | − | rain&strong → **−** ✓ | rain → **−** ✓ |
| 9 | sun, strong  | + | sun → **+** ✓ | sun → **+** ✓ |

**Full tree** validation error $= 2/4 = 0.5$; **pruned tree** validation error $= 0/4 = 0$. Since pruning *reduces* the validation error, we **keep the pruned tree**. (On training data the full tree scored $0/5$ and the pruned tree $1/5$ — the pruned tree gives up one training sample but generalizes far better.)

### Item 4 (4 pts)

Explain, in terms of overfitting, *why* the full tree performs worse on the validation set. What role does the validation set play in pruning?

**Solution:** The rain-and-weak leaf of the full tree was created from a **single** training sample (id 3, which happened to be $+$). Splitting all the way down let the tree memorize that lone, unrepresentative point, so it predicts "$+$" for *all* rain-and-weak guests — even though rain guests are predominantly "$-$". This is **overfitting**: the deep split reduced training error but captured noise rather than a real pattern, hurting generalization (validation errors 6 and 7). The **validation set** is data not used to grow the tree; it provides an unbiased estimate of generalization error, letting pruning decide whether each split reflects signal (keep) or noise (prune). Simpler trees that generalize better are preferred (Occam's razor).

### Item 5 (5 pts)

Recompute the goodness of the Outlook split using the **Gini impurity** instead of entropy (recall $\varphi_{Gini}(S) = 1 - \sum_c p_c^2$), and confirm it agrees with Item 1 that Outlook is a useful split.

**Solution:** Gini impurity of the root ($3$+, $2$−):

$$\varphi_{Gini}(S) = 1 - \left(\tfrac35\right)^2 - \left(\tfrac25\right)^2 = 1 - \tfrac{9}{25} - \tfrac{4}{25} = \tfrac{12}{25} = 0.48.$$

Children: sun $\{+,+\}$ has $\varphi_{Gini}=0$; rain $\{+,-,-\}$ has $\varphi_{Gini} = 1 - \left(\tfrac13\right)^2 - \left(\tfrac23\right)^2 = 1 - \tfrac19 - \tfrac49 = \tfrac49 \approx 0.444$. The impurity reduction:

$$\Delta\varphi_{Gini}(\text{Outlook}) = 0.48 - \tfrac25\cdot 0 - \tfrac35\cdot\tfrac49 = 0.48 - \tfrac{12}{45} = 0.48 - 0.267 = \mathbf{0.213} > 0.$$

The Gini reduction is positive, agreeing with the information gain ($\approx 0.420$) that Outlook is a useful split (both impurity measures rank it as beneficial; they generally agree on which splits are good, differing only in exact numeric values).

---

## Question 3: Soft-Margin SVM (25 points)

### Item 1 (5 pts)

Write the **soft-margin (hinge-loss) SVM** objective, define the **slack variable** $\xi_i$ of a training point, and explain the role of the hyperparameter $C$.

**Solution:** The soft-margin SVM minimizes

$$L(w, w_0) = \frac{1}{2}\|w\|^2 + \frac{C}{n}\sum_{i=1}^{n}\xi_i,\qquad \xi_i = \max\{0,\ 1 - y^{(i)}(w^\top x^{(i)} + w_0)\}.$$

The **slack** $\xi_i$ measures how much point $i$ **violates the margin**: $\xi_i=0$ if the point is on or beyond its correct margin ($y^{(i)}(w^\top x^{(i)}+w_0)\ge 1$); $0<\xi_i\le 1$ if it lies inside the margin but on the correct side; and $\xi_i>1$ if it is misclassified. The term $\frac12\|w\|^2$ pushes for a **wide margin** (small $\|w\|$), while $\frac{C}{n}\sum\xi_i$ penalizes violations. The hyperparameter **$C$** sets the trade-off: large $C$ heavily penalizes violations (narrow margin, few/no violations — low bias, high variance), small $C$ tolerates violations for a wider margin (high bias, low variance).

### Item 2 (8 pts)

A linear classifier with $w = (1, 0)$, $w_0 = 0$ (decision boundary $x_1 = 0$, margins at $x_1 = \pm 1$) is applied to the training points below. For **each** point, compute the functional margin $y^{(i)}(w^\top x^{(i)} + w_0)$ and the slack $\xi_i$, and categorize it (beyond margin / on margin / inside margin, correct side / misclassified).

| $i$ | $x^{(i)}$ | $y_i$ |
|-----|-----------|-------|
| 1 | $(2,\ 1)$ | $+1$ |
| 2 | $(1,\ 0.5)$ | $+1$ |
| 3 | $(0.5,\ -1)$ | $+1$ |
| 4 | $(-2,\ 0)$ | $-1$ |
| 5 | $(-1,\ 1)$ | $-1$ |
| 6 | $(0.5,\ 2)$ | $-1$ |

**Solution:** Since $w=(1,0)$, $w_0=0$, we have $w^\top x^{(i)} + w_0 = x_1^{(i)}$, so the functional margin is $y_i\, x_1^{(i)}$ and $\xi_i = \max\{0, 1 - y_i x_1^{(i)}\}$:

| $i$ | $y_i\,x_1^{(i)}$ | $\xi_i$ | category |
|-----|------------------|---------|----------|
| 1 | $(+1)(2) = 2$ | $0$ | beyond margin (correct, not a support vector) |
| 2 | $(+1)(1) = 1$ | $0$ | exactly on the margin (support vector) |
| 3 | $(+1)(0.5) = 0.5$ | $0.5$ | inside margin, correct side |
| 4 | $(-1)(-2) = 2$ | $0$ | beyond margin (correct, not a support vector) |
| 5 | $(-1)(-1) = 1$ | $0$ | exactly on the margin (support vector) |
| 6 | $(-1)(0.5) = -0.5$ | $1.5$ | **misclassified** ($\xi>1$) |

So there is **one margin violation on the correct side** (point 3, $0<\xi<1$) and **one misclassification** (point 6, $\xi>1$); points 2 and 5 sit exactly on the margin, and points 1 and 4 are comfortably beyond it.

### Item 3 (5 pts)

In the SVM dual, each point has a Lagrange multiplier $\lambda_i$ satisfying the **box constraint** $0\le\lambda_i\le C$. Based on the categories in Item 2, state which points have $\lambda_i = 0$, which have $0 < \lambda_i < C$, and which have $\lambda_i = C$.

**Solution:** The KKT conditions of the soft-margin dual tie the multiplier to the point's position relative to the margin:

- **$\lambda_i = 0$** — points strictly beyond the margin ($\xi_i=0$, functional margin $>1$): **points 1 and 4**. They are not support vectors and do not affect $w = \sum_i \lambda_i y_i x^{(i)}$.
- **$0 < \lambda_i < C$** — points exactly on the margin ($\xi_i = 0$, functional margin $=1$): **points 2 and 5**. These "free" support vectors also determine the bias $w_0$.
- **$\lambda_i = C$** — points that violate the margin ($\xi_i > 0$), whether inside it or misclassified: **points 3 and 6** (the "bound" support vectors).

### Item 4 (4 pts)

Describe how the solution changes as $C \to \infty$ and as $C \to 0$. Which regime corresponds to the **hard-margin** SVM, and when is it feasible?

**Solution:** As **$C\to\infty$** the penalty on slack dominates, so the optimizer drives all $\xi_i\to 0$ if possible — it refuses to tolerate any margin violation and produces the narrowest margin that classifies the training data as cleanly as possible. This limit is the **hard-margin** SVM, which is only feasible when the data are **linearly separable** (otherwise no $\xi_i=0$ solution exists). As **$C\to 0$** the slack penalty vanishes and $\frac12\|w\|^2$ dominates, so the margin becomes very wide and many points are allowed to violate it — an underfit, high-bias classifier. Intermediate $C$ (chosen by cross-validation) balances margin width against training violations.

### Item 5 (3 pts)

Compute the value of the soft-margin objective at $w=(1,0)$, $w_0=0$ for the six points, assuming $C = 1$ (and $n=6$).

**Solution:** $\|w\|^2 = 1^2 + 0^2 = 1$, and from Item 2 the only nonzero slacks are $\xi_3 = 0.5$ and $\xi_6 = 1.5$, so $\sum_i\xi_i = 0.5 + 1.5 = 2$. Therefore

$$L = \frac12\|w\|^2 + \frac{C}{n}\sum_i\xi_i = \frac12\cdot 1 + \frac{1}{6}\cdot 2 = 0.5 + 0.333 = \mathbf{0.833}.$$

---

## Question 4: Gaussian Naïve Bayes (25 points)

A botanist classifies flowers into two species, $A$ and $B$, from two **continuous** features $x_1, x_2$. She uses a **Gaussian Naïve Bayes** model: conditional on the species, the two features are independent, and each is normally distributed. The training data:

- **Class $A$:** $(2,1),\ (2,3),\ (4,1),\ (4,3)$
- **Class $B$:** $(6,5),\ (6,7),\ (8,5),\ (8,7)$

### Item 1 (5 pts)

Write the maximum-likelihood estimators of the Gaussian Naïve Bayes parameters (per class $c$, per feature $t$: mean $\mu_{c,t}$ and variance $\sigma_{c,t}^2$), and the priors $\pi_c$. Compute them for this data.

**Solution:** Naïve Bayes with Gaussian class-conditionals fits, for each class $c$ and feature $t$, a 1-D normal $\mathcal{N}(\mu_{c,t}, \sigma_{c,t}^2)$; the MLEs are the per-class empirical mean and variance of that feature, and the prior is the class frequency:

$$\hat\mu_{c,t} = \frac{1}{n_c}\sum_{i:\,y_i=c} x_t^{(i)},\qquad \hat\sigma_{c,t}^2 = \frac{1}{n_c}\sum_{i:\,y_i=c}\big(x_t^{(i)}-\hat\mu_{c,t}\big)^2,\qquad \hat\pi_c = \frac{n_c}{n}.$$

For **class $A$**: feature $x_1$ takes values $\{2,2,4,4\}$ → $\hat\mu_{A,1}=3$, $\hat\sigma_{A,1}^2 = \frac{1+1+1+1}{4}=1$; feature $x_2$ takes $\{1,3,1,3\}$ → $\hat\mu_{A,2}=2$, $\hat\sigma_{A,2}^2 = 1$. For **class $B$**: $x_1\in\{6,6,8,8\}$ → $\hat\mu_{B,1}=7$, $\hat\sigma_{B,1}^2=1$; $x_2\in\{5,7,5,7\}$ → $\hat\mu_{B,2}=6$, $\hat\sigma_{B,2}^2=1$. Priors: $\hat\pi_A = \hat\pi_B = \frac{4}{8} = 0.5$. So $\mu_A=(3,2)$, $\mu_B=(7,6)$, all variances $=1$.

### Item 2 (6 pts)

Classify the test point $x = (5, 3)$: compute the class-conditional density of each class, multiply by the prior, and give the MAP prediction. (Use $\mathcal{N}(z;\mu,1) = \frac{1}{\sqrt{2\pi}}e^{-(z-\mu)^2/2}$; the factor $\frac{1}{\sqrt{2\pi}}$ cancels.)

**Solution:** Under the naïve assumption $p(x\mid c) = \mathcal{N}(x_1;\mu_{c,1},1)\cdot\mathcal{N}(x_2;\mu_{c,2},1)$. Working with the exponents (the $\frac{1}{2\pi}$ constants are common to both classes and cancel in the posterior):

**Class $A$** ($\mu_A=(3,2)$):

$$p(x\mid A) \propto \exp\!\Big(-\tfrac{(5-3)^2 + (3-2)^2}{2}\Big) = \exp\!\Big(-\tfrac{4+1}{2}\Big) = e^{-2.5} \approx 0.0821.$$

**Class $B$** ($\mu_B=(7,6)$):

$$p(x\mid B) \propto \exp\!\Big(-\tfrac{(5-7)^2 + (3-6)^2}{2}\Big) = \exp\!\Big(-\tfrac{4+9}{2}\Big) = e^{-6.5} \approx 0.00150.$$

Multiply by the equal priors ($0.5$) and normalize:

$$P(A\mid x) = \frac{0.5\cdot 0.0821}{0.5\cdot 0.0821 + 0.5\cdot 0.00150} = \frac{0.0821}{0.0836} \approx \mathbf{0.982},\qquad P(B\mid x)\approx 0.018.$$

The MAP prediction is **class $A$**.

### Item 3 (5 pts)

Show that when the two classes share the **same variance** in each feature (as here) and have equal priors, the Gaussian Naïve Bayes decision boundary is a **straight line**. Derive that line for this data.

**Solution:** With equal priors, MAP compares $p(x\mid A)$ and $p(x\mid B)$. Taking the log of the ratio and using shared unit variances:

$$\ln\frac{p(x\mid A)}{p(x\mid B)} = -\tfrac12\big(\|x-\mu_A\|^2 - \|x-\mu_B\|^2\big).$$

The boundary is where this is zero, i.e. $\|x-\mu_A\|^2 = \|x-\mu_B\|^2$ (a **nearest-centroid** rule). Expanding, the quadratic $\|x\|^2$ terms cancel — leaving a **linear** equation:

$$-2\mu_A^\top x + \|\mu_A\|^2 = -2\mu_B^\top x + \|\mu_B\|^2 \;\Longrightarrow\; 2(\mu_B-\mu_A)^\top x = \|\mu_B\|^2 - \|\mu_A\|^2.$$

Here $\mu_B-\mu_A = (4,4)$, $\|\mu_B\|^2 = 49+36 = 85$, $\|\mu_A\|^2 = 9+4 = 13$, so $2(4,4)^\top x = 72$, i.e.

$$8x_1 + 8x_2 = 72 \;\Longrightarrow\; \boxed{x_1 + x_2 = 9.}$$

The boundary is the perpendicular bisector of the segment $\mu_A\mu_B$. For the test point $(5,3)$: $5+3 = 8 < 9$, on the same side as $\mu_A$ (since $3+2=5<9$), so it is classified $A$ — consistent with Item 2. (If the per-feature variances differed between classes, the $\|x\|^2$ terms would *not* cancel and the boundary would be a **quadratic** curve.)

### Item 4 (5 pts)

Contrast Gaussian Naïve Bayes with the full **Gaussian Discriminant Analysis (GDA)** model. What covariance structure does each assume, and when might Naïve Bayes be preferable despite its stronger assumption?

**Solution:** Both model each class with a multivariate Gaussian, but they differ in the **covariance matrix**:

- **Full GDA** fits a *full* covariance matrix $\Sigma_c$ per class, capturing correlations between features within a class (tilted, elliptical class clouds). It has many more parameters: each $\Sigma_c$ has $\frac{p(p+1)}{2}$ free entries.
- **Gaussian Naïve Bayes** assumes features are conditionally independent given the class, i.e. a **diagonal** covariance $\Sigma_c = \operatorname{diag}(\sigma_{c,1}^2,\dots,\sigma_{c,p}^2)$ (axis-aligned ellipses). It has only $p$ variance parameters per class.

Naïve Bayes is preferable when **data is scarce relative to $p$**: the diagonal model has far fewer parameters, so it is estimated more reliably (lower variance) and is less prone to overfitting, even though the independence assumption is usually not exactly true. In practice Naïve Bayes often classifies well even when the assumption is violated, because accurate *class ranking* does not require accurate joint densities. (The full model wins only when there is enough data to estimate the within-class correlations.)

### Item 5 (4 pts)

The botanist observes a new sample whose $x_2$ value is *far* from both class means (say $x = (5, 20)$). Explain qualitatively how Gaussian Naïve Bayes behaves here and why the *posterior* can still be decisive even though *both* likelihoods are tiny.

**Solution:** For $x=(5,20)$ both class-conditional densities are minuscule, because $x_2=20$ is many standard deviations from both $\mu_{A,2}=2$ and $\mu_{B,2}=6$ (the model considers this point very unlikely under either species). However, the **posterior** is a *ratio* of the two joints, so the common smallness cancels. The $x_2$ exponent contributes $-\frac{(20-2)^2}{2} = -162$ for $A$ vs. $-\frac{(20-6)^2}{2} = -98$ for $B$ — a difference of $64$ in favor of $B$ — and the $x_1$ term still favors $A$ modestly. The larger $x_2$ gap dominates, so the posterior strongly favors $B$ despite both likelihoods being tiny. (Caveat: because the point is far outside the training distribution, the model is *extrapolating*, and its confident prediction should be treated with caution.)

---

## Question 5: Gaussian Mixtures and the EM Algorithm (25 points)

A one-dimensional Gaussian mixture with $k=2$ components, $p(x) = \pi_1\,\phi(x;\mu_1,\sigma_1) + \pi_2\,\phi(x;\mu_2,\sigma_2)$, is fit to the dataset

$$x^{(1)} = 1,\quad x^{(2)} = 2,\quad x^{(3)} = 9,\quad x^{(4)} = 10,$$

with initial parameters $\pi = (0.5, 0.5)$, $\mu = (0, 10)$, $\sigma = (2, 2)$. Use $\phi(x;\mu,\sigma) = \frac{1}{\sigma\sqrt{2\pi}}e^{-(x-\mu)^2/(2\sigma^2)}$ (with $\sigma=2$, the normalizer is $\sigma\sqrt{2\pi}\approx 5.013$).

### Item 1 (4 pts)

Write the log-likelihood of the data under this GMM, and explain why maximizing it directly (by setting derivatives to zero) has no closed-form solution — motivating the EM algorithm.

**Solution:**

$$\ell(\pi,\mu,\sigma) = \sum_{i=1}^{4}\ln\Big[\pi_1\,\phi(x^{(i)};\mu_1,\sigma_1) + \pi_2\,\phi(x^{(i)};\mu_2,\sigma_2)\Big].$$

The difficulty is that the logarithm wraps a **sum** of two component densities (because the component that generated each point is a hidden/latent variable). The $\ln(\cdot+\cdot)$ does not split into separate per-component terms, so setting $\partial\ell/\partial\mu_j = 0$ yields equations in which every parameter is entangled with all the others through the mixture weights — no closed-form solution exists (unlike a *single* Gaussian, whose log-likelihood is a clean quadratic). **EM** sidesteps this by alternating between (E) softly assigning points to components and (M) re-fitting each component as if the assignments were known.

### Item 2 (7 pts)

**E-step:** compute the responsibilities $r_{ij}$ = the posterior probability that point $i$ was generated by component $j$, for all four points. Show the computation for $x^{(2)}=2$ in full.

**Solution:** $r_{ij} = \dfrac{\pi_j\,\phi(x^{(i)};\mu_j,\sigma_j)}{\sum_{l}\pi_l\,\phi(x^{(i)};\mu_l,\sigma_l)}$. Since $\pi_1=\pi_2$ and both $\sigma$'s equal $2$, the weights and normalizers cancel, and $r_{i1}$ depends only on the two squared distances.

**Full computation for $x^{(2)} = 2$:**

- Component 1 ($\mu_1=0$): $\phi = \frac{1}{5.013}e^{-(2-0)^2/8} = \frac{1}{5.013}e^{-0.5} = \frac{0.6065}{5.013} = 0.12099$.
- Component 2 ($\mu_2=10$): $\phi = \frac{1}{5.013}e^{-(2-10)^2/8} = \frac{1}{5.013}e^{-8} = \frac{0.000335}{5.013} = 0.0000669$.
- $r_{2,1} = \dfrac{0.5\cdot 0.12099}{0.5\cdot 0.12099 + 0.5\cdot 0.0000669} = \dfrac{0.12099}{0.12106} \approx 0.9994,\qquad r_{2,2} \approx 0.0006.$

By the same computation (the points $9,10$ are the mirror images of $2,1$ about the midpoint $5.5$):

| $x^{(i)}$ | $r_{i,1}$ (comp 1) | $r_{i,2}$ (comp 2) |
|-----------|--------------------|--------------------|
| $1$  | $\approx 1.0000$ | $\approx 0.0000$ |
| $2$  | $\approx 0.9994$ | $\approx 0.0006$ |
| $9$  | $\approx 0.0001$ | $\approx 0.9999$ |
| $10$ | $\approx 0.0000$ | $\approx 1.0000$ |

The two well-separated pairs $\{1,2\}$ and $\{9,10\}$ are assigned almost entirely to components 1 and 2 respectively.

### Item 3 (6 pts)

**M-step:** using the responsibilities from Item 2, update $\pi_1$, $\mu_1$, $\mu_2$, and $\sigma_1^2$. Write each update formula and the numeric result.

**Solution:** Let $n_j = \sum_i r_{ij}$ (the "effective count" of component $j$). The updates are:

$$\pi_j \leftarrow \frac{n_j}{n},\qquad \mu_j \leftarrow \frac{\sum_i r_{ij}\,x^{(i)}}{n_j},\qquad \sigma_j^2 \leftarrow \frac{\sum_i r_{ij}\,(x^{(i)}-\mu_j)^2}{n_j}.$$

Effective counts: $n_1 = 1.0000 + 0.9994 + 0.0001 + 0.0000 \approx 2.0$, and $n_2 = 4 - n_1 \approx 2.0$.

$$\pi_1 \leftarrow \frac{n_1}{4} = \frac{2.0}{4} = \mathbf{0.5}\quad(\pi_2\leftarrow 0.5).$$

$$\mu_1 \leftarrow \frac{1.0000\cdot 1 + 0.9994\cdot 2 + 0.0001\cdot 9 + 0\cdot 10}{2.0} = \frac{1 + 1.999 + 0.001}{2.0} = \frac{3.0}{2.0} \approx \mathbf{1.50}.$$

$$\mu_2 \leftarrow \frac{0\cdot 1 + 0.0006\cdot 2 + 0.9999\cdot 9 + 1.0000\cdot 10}{2.0} = \frac{0.001 + 8.999 + 10}{2.0} \approx \mathbf{9.50}.$$

$$\sigma_1^2 \leftarrow \frac{1.0000\,(1-1.5)^2 + 0.9994\,(2-1.5)^2 + 0.0001\,(9-1.5)^2 + 0}{2.0} = \frac{0.25 + 0.2499 + 0.0028}{2.0} \approx \mathbf{0.251},$$

so $\sigma_1 \approx 0.50$. After one iteration the components have snapped to the two visible pairs — means $\approx 1.5$ and $9.5$, tight standard deviations.

### Item 4 (4 pts)

Suppose we replace the **soft** responsibilities with **hard** assignments (each point assigned entirely to its most-likely component, $r_{ij}\in\{0,1\}$). Show that the M-step then reduces to the K-means centroid update, and give the resulting $\mu_1, \mu_2$. What is this variant called?

**Solution:** With hard assignments, $r_{ij}=1$ for the argmax component and $0$ otherwise, so $n_j = |C_j|$ (the number of points assigned to $j$) and

$$\mu_j \leftarrow \frac{\sum_i r_{ij} x^{(i)}}{n_j} = \frac{1}{|C_j|}\sum_{i\in C_j} x^{(i)} = \text{(mean of the points assigned to }j),$$

which is exactly the **K-means** centroid update; the E-step's argmax is the K-means assignment step (assign to nearest mean, for equal $\sigma$'s and priors). Here the hard assignment gives $C_1=\{1,2\}$, $C_2=\{9,10\}$, so $\mu_1 = \frac{1+2}{2} = 1.5$, $\mu_2 = \frac{9+10}{2} = 9.5$ — essentially the same as the soft update here, because the responsibilities were already almost $0/1$. This hard variant is called **"hard EM"** (a.k.a. classification EM); it shows K-means is EM for a GMM with hard assignments (and shared, spherical covariances).

### Item 5 (4 pts)

Complete the missing parts (blanks 1–4) of a single soft-EM iteration for a 1-D GMM.

```python
def em_step_1d(x, pi, mu, sigma):
    # x: length-n data; pi, mu, sigma: length-k parameter vectors
    n, k = len(x), len(pi)
    r = np.zeros((n, k))
    for j in range(k):
        r[:, j] = pi[j] * norm_pdf(x, mu[j], sigma[j])   # weighted component densities
    r = r / __(1)__            # normalize responsibilities per sample (row)
    nj = __(2)__               # effective count per component
    pi_new = __(3)__
    mu_new = (r.T @ x) / __(4)__
    return pi_new, mu_new, r
```

**Solution:**

1. `r.sum(axis=1, keepdims=True)`
2. `r.sum(axis=0)`
3. `nj / n`
4. `nj`
