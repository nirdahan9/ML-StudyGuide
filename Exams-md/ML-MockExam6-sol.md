# Machine Learning from Data — Mock Exam 6 (Practice) — with Solutions

**Style-matched to the Spring 2025 exams (A/B/C)** · **Time limit:** 3 hours
**Instructions:** Answer 4 out of 5 questions (25 points each). Only the formula sheet, a calculator, and a dictionary may be used. Prove or explain all your answers.

> *This practice exam covers course topics that the three real 2025 exams and mock exams 1–5 did not: empirical-risk minimization and the cross-validation model-selection protocol (why the test set may not be used for selection); the geometry of the separating hyperplane ($w\perp$ boundary, the distance formula) together with a Perceptron run and its convergence guarantee; constrained optimization by Lagrange multipliers, the maximum-entropy result $H(p)\le\log k$, and a KKT problem with an inequality constraint; Bayes' law on a medical-test example with the base-rate fallacy and a cost-sensitive decision; and agglomerative clustering with average linkage (contrasted with single/complete). All topics are drawn from the course lectures/recitations (ML02, ML04–05/Rec05, ML07/Rec07, ML10/Rec10, ML11/Rec12). Solutions are written with extra intermediate detail.*

---

## Question 1: Model Evaluation and Cross-Validation (25 points)

### Item 1 (4 pts)

Define the following, and state the **empirical-risk-minimization (ERM)** principle: the loss $L(y,\hat y)$, the **empirical risk** $\hat R(\hat y; D)$ on a dataset $D$, and the **true (generalization) risk** $R(\hat y)$.

**Solution:** The **loss** $L(y,\hat y)$ measures the penalty for predicting $\hat y$ when the truth is $y$ (e.g. squared error $(y-\hat y)^2$ for regression, or 0–1 loss $\mathbb{1}[y\ne\hat y]$ for classification). Given a model $\hat y(\cdot)$ and a dataset $D=\{(x^{(i)},y^{(i)})\}_{i=1}^n$, the **empirical risk** is the average loss on $D$:

$$\hat R(\hat y; D) = \frac{1}{n}\sum_{i=1}^{n} L\big(y^{(i)},\ \hat y(x^{(i)})\big).$$

The **true (generalization) risk** is the *expected* loss over the underlying data distribution $P_{X,Y}$:

$$R(\hat y) = \mathbb{E}_{(x,y)\sim P_{X,Y}}\big[L(y,\ \hat y(x))\big].$$

**ERM** is the principle of choosing the model (within a hypothesis class) that minimizes the empirical risk $\hat R$, as a proxy for the unavailable true risk $R$. The gap between them is the crux of generalization: a model can drive $\hat R$ to zero yet have large $R$ (overfitting).

### Item 2 (6 pts)

Three candidate polynomial-regression models (degrees 1, 2, 3) are compared with **4-fold cross-validation**. The validation MSE on each fold:

| Model | Fold 1 | Fold 2 | Fold 3 | Fold 4 |
|-------|--------|--------|--------|--------|
| degree 1 | 0.20 | 0.24 | 0.22 | 0.26 |
| degree 2 | 0.12 | 0.15 | 0.10 | 0.13 |
| degree 3 | 0.11 | 0.30 | 0.09 | 0.34 |

Compute the cross-validation risk of each model, select the best, and state **precisely** what model is delivered at the end of the procedure.

**Solution:** The CV risk is the mean validation error over the folds:

$$R_{CV}(\text{deg }1) = \frac{0.20+0.24+0.22+0.26}{4} = \frac{0.92}{4} = 0.230,$$
$$R_{CV}(\text{deg }2) = \frac{0.12+0.15+0.10+0.13}{4} = \frac{0.50}{4} = \mathbf{0.125},$$
$$R_{CV}(\text{deg }3) = \frac{0.11+0.30+0.09+0.34}{4} = \frac{0.84}{4} = 0.210.$$

The smallest CV risk is degree 2 ($0.125$), so we **select degree 2**. The delivered model is then obtained by **retraining a degree-2 model on the entire training set** (all folds combined); the per-fold models were only used to *estimate* the risk and are discarded. (Note degree 3's high *variance* across folds — 0.09 to 0.34 — is a warning sign of overfitting.)

### Item 3 (5 pts)

A student proposes skipping cross-validation: "train each degree on the training set, evaluate all three on the **test set**, pick the degree with the lowest test error, and report that as the final performance." Explain what is wrong with this, and what the correct role of the test set is.

**Solution:** Selecting the model by test-set performance makes the test set part of the *model-selection* (training) process. The reported number is then the **minimum over several noisy estimates**, which is an **optimistically biased** estimate of generalization error — the chosen model looks better than it truly is, because we picked whichever degree got lucky on that particular test set. The test set would no longer provide an honest estimate of performance on unseen data. The **correct role** of the test set is to be used **exactly once**, at the very end, *after* all training and model-selection decisions are finalized (via a validation set or cross-validation carved out of the training data), to report a single unbiased performance estimate.

### Item 4 (5 pts)

For the same three models, the **training** errors are $0.22, 0.09, 0.02$ (degrees 1, 2, 3). Combine these with the CV risks from Item 2 to say which model **underfits**, which **overfits**, and which is best. Explain using the training-vs-generalization-error gap.

**Solution:** Line up training error against the CV risk (a proxy for generalization error):

| degree | train err | CV risk | diagnosis |
|--------|-----------|---------|-----------|
| 1 | 0.22 | 0.23 | **underfit** — both errors high; the model class is too simple to capture the signal (high bias). |
| 2 | 0.09 | 0.125 | **best** — low training error *and* low CV risk, with a small gap. |
| 3 | 0.02 | 0.21 | **overfit** — training error is lowest, but CV risk jumps up; the small gap has become large, so the model is fitting noise. |

The characteristic pattern: training error **decreases monotonically** with complexity, while generalization error is **U-shaped** — it falls, bottoms out (here at degree 2), then rises as overfitting sets in. We choose the bottom of the U, degree 2.

### Item 5 (5 pts)

Complete the missing parts (blanks 1–3) of the $k$-fold cross-validation routine below.

```python
def kfold_cv(X, y, fit, predict, k=5):
    n = X.shape[0]
    fold_errors = []
    for i in range(k):
        val_idx = np.arange(n)[i::k]                             # every k-th index -> fold i
        train_idx = [j for j in range(n) if j not in val_idx]
        w = fit(X[train_idx], y[train_idx])                      # train on the other folds
        y_pred = predict(__(1)__, w)                             # predict on the validation fold
        err = np.mean((__(2)__ - y_pred) ** 2)                  # validation MSE
        fold_errors.append(err)
    return __(3)__                                               # cross-validation risk
```

**Solution:**

1. `X[val_idx]`
2. `y[val_idx]`
3. `np.mean(fold_errors)`

---

## Question 2: The Separating Hyperplane and the Perceptron (25 points)

A linear classifier uses the discriminant $f(x) = w^\top x + w_0$ with decision rule $\hat y(x) = \operatorname{sign}(f(x))$; its decision boundary is the hyperplane $\{x : w^\top x + w_0 = 0\}$.

### Item 1 (5 pts)

Prove that the weight vector $w$ is **orthogonal** to the decision boundary.

**Solution:** Let $x^a$ and $x^b$ be any two distinct points *on* the boundary, so $w^\top x^a + w_0 = 0$ and $w^\top x^b + w_0 = 0$. Subtracting the two equations:

$$(w^\top x^a + w_0) - (w^\top x^b + w_0) = 0 \;\Longrightarrow\; w^\top(x^a - x^b) = 0.$$

The vector $x^a - x^b$ is an arbitrary direction *along* the hyperplane (any in-boundary direction can be written this way). Since $w^\top(x^a-x^b) = 0$ for every such direction, $w$ is orthogonal to all of them — i.e. $w$ is the **normal vector** of the hyperplane. $\blacksquare$

### Item 2 (5 pts)

The (signed) distance from a point $x$ to the hyperplane is $\dfrac{w^\top x + w_0}{\|w\|}$, and the geometric distance is $\dfrac{|w^\top x + w_0|}{\|w\|}$. For $w = (3, 4)$, $w_0 = -12$, compute the distance from each of the points $(0,0)$, $(4,4)$, $(2,2)$ to the boundary, and state on which side of the boundary each lies.

**Solution:** Here $\|w\| = \sqrt{3^2+4^2} = 5$, and the boundary is $3x_1 + 4x_2 - 12 = 0$. Evaluate $f(x) = 3x_1 + 4x_2 - 12$:

| $x$ | $f(x) = 3x_1+4x_2-12$ | distance $=|f(x)|/5$ | side |
|-----|-----------------------|----------------------|------|
| $(0,0)$ | $0+0-12 = -12$ | $12/5 = 2.4$ | negative ($\hat y=-1$) |
| $(4,4)$ | $12+16-12 = 16$ | $16/5 = 3.2$ | positive ($\hat y=+1$) |
| $(2,2)$ | $6+8-12 = 2$ | $2/5 = 0.4$ | positive ($\hat y=+1$) |

So $(0,0)$ is on the negative side (distance $2.4$), while $(4,4)$ and $(2,2)$ are on the positive side (distances $3.2$ and $0.4$); $(2,2)$ is closest to the boundary.

### Item 3 (7 pts)

Run the **Perceptron** algorithm on the dataset below (bias included, $x^{(i)} = (1, x_1, x_2)$), starting from $w = (0,0,0)$ with learning rate $\eta = 1$. Traverse the samples in order $1,2,3,4$; on each sample predict $\operatorname{sign}(w^\top x)$ (treat $\operatorname{sign}(0)$ as a mistake) and on a mistake update $w \leftarrow w + y\,x$. Report each update and the final $w$; run passes until one pass has no mistakes.

| $i$ | $x_1$ | $x_2$ | $y$ |
|-----|-------|-------|-----|
| 1 | 2 | 1 | $+1$ |
| 2 | −1 | −1 | $-1$ |
| 3 | 1 | −1 | $-1$ |
| 4 | 2 | 2 | $+1$ |

**Solution:** Augment each sample as $x^{(i)} = (1, x_1, x_2)$. Start $w=(0,0,0)$.

**Pass 1:**
- $i=1$: $w^\top x^{(1)} = (0,0,0)\cdot(1,2,1) = 0$ → mistake (sign 0). Update: $w \leftarrow (0,0,0) + (+1)(1,2,1) = (1,2,1)$.
- $i=2$: $w^\top x^{(2)} = (1,2,1)\cdot(1,-1,-1) = 1-2-1 = -2 < 0$ → predict $-1 = y$ ✓.
- $i=3$: $w^\top x^{(3)} = (1,2,1)\cdot(1,1,-1) = 1+2-1 = 2 > 0$ → predict $+1 \ne -1$ → mistake. Update: $w \leftarrow (1,2,1) + (-1)(1,1,-1) = (0,1,2)$.
- $i=4$: $w^\top x^{(4)} = (0,1,2)\cdot(1,2,2) = 0+2+4 = 6 > 0$ → predict $+1 = y$ ✓.

**Pass 2:** (check all four with $w=(0,1,2)$)
- $i=1$: $(0,1,2)\cdot(1,2,1) = 4 > 0$ ✓; $\quad i=2$: $-1-2 = -3 < 0$ ✓; $\quad i=3$: $1-2 = -1 < 0$ ✓; $\quad i=4$: $6 > 0$ ✓.

No mistakes in pass 2 → **converged** with $\boxed{w = (0,\ 1,\ 2)}$ (i.e. $w_0=0$, and boundary $x_1 + 2x_2 = 0$).

### Item 4 (4 pts)

State the **Perceptron convergence** guarantee. On what property of the data does convergence depend, and (qualitatively) how does the number of updates scale?

**Solution:** The Perceptron is guaranteed to converge (make finitely many updates and then classify all training points correctly) **if and only if the training data are linearly separable**. If they are separable with geometric margin $\gamma$ (the largest distance by which some hyperplane through the origin separates the classes) and all points lie within radius $R$ ($\|x^{(i)}\|\le R$), then the number of updates is bounded by $\left(\frac{R}{\gamma}\right)^2$ — independent of the number of samples and the dimension. Larger margins and smaller data radius mean faster convergence. On **non-separable** data the Perceptron never stops (it cycles), which is one motivation for the max-margin SVM and for kernels.

### Item 5 (4 pts)

Using the final $w = (0,1,2)$ from Item 3, classify the test point $x = (1, 2)$ and compute its geometric distance to the decision boundary.

**Solution:** With bias, $x = (1, 1, 2)$, and $w^\top x = 0\cdot1 + 1\cdot1 + 2\cdot2 = 5 > 0$, so $\hat y(1,2) = \mathbf{+1}$. The geometric distance uses the non-bias part of the weight vector $\tilde w = (w_1, w_2) = (1, 2)$, $\|\tilde w\| = \sqrt{1^2+2^2} = \sqrt5$:

$$\text{distance} = \frac{|w_0 + w_1 x_1 + w_2 x_2|}{\|\tilde w\|} = \frac{|0 + 1 + 4|}{\sqrt5} = \frac{5}{\sqrt5} = \sqrt5 \approx 2.236.$$

The point is on the positive side, at distance $\sqrt5$ from the boundary.

---

## Question 3: Constrained Optimization — Lagrange, Max Entropy, and KKT (25 points)

### Item 1 (6 pts)

Use Lagrange multipliers to solve

$$\max_{p_1,\dots,p_k}\; H(p) = -\sum_{i=1}^{k} p_i \ln p_i \qquad \text{s.t.}\qquad \sum_{i=1}^{k} p_i = 1.$$

Write the Lagrangian, derive the stationarity conditions, and find the maximizing distribution.

**Solution:** The Lagrangian with a multiplier $\lambda$ for the equality constraint:

$$\mathcal{L}(p,\lambda) = -\sum_{i=1}^{k} p_i\ln p_i + \lambda\Big(\sum_{i=1}^{k} p_i - 1\Big).$$

Stationarity in each $p_i$ (using $\frac{d}{dp_i}(p_i\ln p_i) = \ln p_i + 1$):

$$\frac{\partial\mathcal{L}}{\partial p_i} = -(\ln p_i + 1) + \lambda = 0 \;\Longrightarrow\; \ln p_i = \lambda - 1 \;\Longrightarrow\; p_i = e^{\lambda - 1}.$$

Crucially, the right-hand side is the **same** for every $i$ — so all $p_i$ are equal. Imposing $\sum_i p_i = 1$ forces

$$p_i = \frac{1}{k}\quad\text{for all }i.$$

So the entropy is maximized by the **uniform distribution**.

### Item 2 (4 pts)

Conclude the bound $H(p) \le \log k$ for any distribution over $k$ outcomes, and state when equality holds. Why does this justify calling the uniform distribution "least informative"?

**Solution:** Since the uniform distribution maximizes $H$ (Item 1), every distribution satisfies $H(p) \le H(\text{uniform})$. Evaluating the uniform entropy:

$$H(\text{uniform}) = -\sum_{i=1}^{k}\frac1k\ln\frac1k = -k\cdot\frac1k\ln\frac1k = \ln k.$$

Hence $H(p)\le \ln k$ (or $\log_2 k$ in bits), with **equality iff $p$ is uniform**. The uniform distribution is "least informative" because entropy measures uncertainty: it spreads probability as evenly as possible, achieving maximal uncertainty about the outcome, whereas any peakedness (non-uniformity) reduces entropy by encoding a preference. (This is why the uniform prior is the natural "no prior knowledge" choice.)

### Item 3 (8 pts)

Solve the inequality-constrained problem

$$\min_{x,y}\; (x-1)^2 + (y-2)^2 \qquad \text{s.t.}\qquad x + y \le 2$$

by writing the **KKT conditions** and using complementary slackness. Report the optimal point and the multiplier.

**Solution:** Write the constraint as $g(x,y) = x + y - 2 \le 0$ with multiplier $\lambda \ge 0$. The Lagrangian is $\mathcal{L} = (x-1)^2 + (y-2)^2 + \lambda(x+y-2)$. The **KKT conditions**:

1. **Stationarity:** $\dfrac{\partial\mathcal{L}}{\partial x} = 2(x-1) + \lambda = 0,\qquad \dfrac{\partial\mathcal{L}}{\partial y} = 2(y-2) + \lambda = 0.$
2. **Primal feasibility:** $x + y \le 2$.
3. **Dual feasibility:** $\lambda \ge 0$.
4. **Complementary slackness:** $\lambda\,(x+y-2) = 0$.

**Case $\lambda = 0$:** stationarity gives $x=1$, $y=2$, but then $x+y = 3 > 2$ — violates feasibility. Rejected.

**Case $\lambda > 0$:** complementary slackness forces the constraint to be **active**, $x + y = 2$. From stationarity, $x - 1 = -\lambda/2$ and $y - 2 = -\lambda/2$, so $x - 1 = y - 2 \Rightarrow y = x + 1$. Substituting into $x + y = 2$: $x + (x+1) = 2 \Rightarrow x = 0.5$, $y = 1.5$. Then $\lambda = -2(x-1) = -2(-0.5) = 1 > 0$ ✓.

So the optimum is $\boxed{(x,y) = (0.5,\ 1.5)}$ with $\lambda = 1$, and objective value $(0.5-1)^2 + (1.5-2)^2 = 0.25 + 0.25 = 0.5$. Geometrically, the unconstrained minimum $(1,2)$ is infeasible, so the solution is the closest feasible point — the projection of $(1,2)$ onto the line $x+y=2$.

### Item 4 (4 pts)

Verify all four KKT conditions hold at your solution, and explain why this stationary point is the **global** minimum.

**Solution:** At $(x,y,\lambda) = (0.5, 1.5, 1)$:

1. **Stationarity:** $2(0.5-1) + 1 = -1 + 1 = 0$ ✓; $\;2(1.5-2) + 1 = -1 + 1 = 0$ ✓.
2. **Primal feasibility:** $0.5 + 1.5 = 2 \le 2$ ✓.
3. **Dual feasibility:** $\lambda = 1 \ge 0$ ✓.
4. **Complementary slackness:** $1\cdot(2 - 2) = 0$ ✓.

All KKT conditions hold. Because the objective $(x-1)^2+(y-2)^2$ is **convex** and the constraint $x+y\le2$ is **linear** (so the feasible set is convex), the problem is a convex program; for convex problems the KKT conditions are **sufficient** for global optimality. Hence $(0.5,1.5)$ is the global constrained minimum.

### Item 5 (3 pts)

How does the solution change if the constraint is relaxed to $x + y \le 5$? Justify using complementary slackness.

**Solution:** Now the unconstrained minimum $(1,2)$ satisfies $x + y = 3 \le 5$, so it is **feasible**. With the constraint slack (inactive), complementary slackness $\lambda(x+y-5)=0$ is satisfied by $\lambda = 0$, and stationarity then gives $x=1$, $y=2$. So the solution is the unconstrained minimum $(x,y) = (1,2)$ with objective $0$ — the constraint has no effect because the optimum already lies strictly inside the feasible region.

---

## Question 4: Bayes' Law and Cost-Sensitive Decisions (25 points)

A screening test for a disease $D$ has **sensitivity** (true-positive rate) $P(+\mid D) = 0.99$ and **specificity** (true-negative rate) $P(-\mid \neg D) = 0.95$. The disease **prevalence** in the population is $P(D) = 0.01$.

### Item 1 (5 pts)

A randomly chosen person tests **positive**. Compute the posterior probability $P(D\mid +)$ that they have the disease, using Bayes' law. Show all steps.

**Solution:** From specificity, the false-positive rate is $P(+\mid\neg D) = 1 - 0.95 = 0.05$. Bayes' law:

$$P(D\mid +) = \frac{P(+\mid D)\,P(D)}{P(+)},\qquad P(+) = P(+\mid D)P(D) + P(+\mid\neg D)P(\neg D).$$

Compute the marginal probability of a positive test:

$$P(+) = 0.99\cdot 0.01 + 0.05\cdot 0.99 = 0.0099 + 0.0495 = 0.0594.$$

Therefore

$$P(D\mid +) = \frac{0.0099}{0.0594} = \mathbf{0.1667}\ \ (\approx 16.7\%).$$

### Item 2 (4 pts)

The test is $99\%$ sensitive, yet a positive result implies only a $\approx 16.7\%$ chance of disease. Explain this apparent paradox (the **base-rate fallacy**).

**Solution:** The result is dominated by the low **base rate** (prevalence $1\%$). In a population of $10{,}000$: about $100$ have the disease and $9{,}900$ do not. The test flags $99\%$ of the $100$ sick people = $99$ **true positives**, but also $5\%$ of the $9{,}900$ healthy people = $495$ **false positives**. So among the $99 + 495 = 594$ positives, only $99$ are truly sick — a fraction $99/594 \approx 16.7\%$. Because healthy people vastly outnumber sick ones, even a small false-positive rate produces *more* false positives than true positives. Ignoring the base rate (and focusing only on the high sensitivity) is the **base-rate fallacy**.

### Item 3 (6 pts)

The same person is tested a **second, independent** time and again tests positive. Compute $P(D\mid ++)$, assuming the two tests are conditionally independent given the true disease status.

**Solution:** By conditional independence, $P(++\mid D) = 0.99^2 = 0.9801$ and $P(++\mid\neg D) = 0.05^2 = 0.0025$. Then

$$P(++) = P(++\mid D)P(D) + P(++\mid\neg D)P(\neg D) = 0.9801\cdot 0.01 + 0.0025\cdot 0.99 = 0.009801 + 0.002475 = 0.012276,$$

$$P(D\mid ++) = \frac{0.009801}{0.012276} = \mathbf{0.7984}\ \ (\approx 79.8\%).$$

Two independent positives raise the posterior from $16.7\%$ to $\approx 80\%$ — accumulating evidence sharply updates the belief. (Equivalently, one could take the $16.7\%$ posterior after the first test as the prior for the second.)

### Item 4 (6 pts)

Suppose after a **single** positive test (posterior $P(D\mid+) = 0.1667$) a doctor must decide to **treat** or **not treat**. The costs are: failing to treat a diseased patient (false negative) costs $\lambda_{FN} = 100$; treating a healthy patient (false positive) costs $\lambda_{FP} = 5$; correct decisions cost $0$. Which action minimizes the expected cost? Also give the posterior threshold at which the doctor is indifferent.

**Solution:** Compute the expected cost (risk) of each action using the posterior $P(D\mid+) = 0.1667$ (and $P(\neg D\mid+) = 0.8333$):

- **Treat:** costs $\lambda_{FP}$ only if the patient is actually healthy: $\mathbb{E}[\text{cost}] = P(\neg D\mid+)\,\lambda_{FP} = 0.8333\cdot 5 = 4.17.$
- **Do not treat:** costs $\lambda_{FN}$ only if the patient is actually diseased: $\mathbb{E}[\text{cost}] = P(D\mid+)\,\lambda_{FN} = 0.1667\cdot 100 = 16.67.$

Since $4.17 < 16.67$, the risk-minimizing action is to **treat** — even though the disease is more likely absent than present, because missing a real case is $20\times$ costlier than an unnecessary treatment.

**Indifference threshold:** the doctor is indifferent when the two expected costs are equal. Writing $p = P(D\mid+)$:

$$p\,\lambda_{FN} = (1-p)\,\lambda_{FP} \;\Longrightarrow\; p^\star = \frac{\lambda_{FP}}{\lambda_{FN} + \lambda_{FP}} = \frac{5}{105} \approx \mathbf{0.0476}.$$

So the doctor should treat whenever the posterior exceeds $\approx 4.76\%$; at $16.7\%$ we are well above it.

### Item 5 (4 pts)

At what disease **prevalence** would a single positive test make the disease *more likely than not* ($P(D\mid+) > 0.5$)? Keep the sensitivity and specificity fixed.

**Solution:** Let the prevalence be $\pi = P(D)$. From Bayes' law, $P(D\mid+) > 0.5$ iff the true-positive mass exceeds the false-positive mass:

$$P(+\mid D)\,\pi > P(+\mid\neg D)\,(1-\pi) \;\Longrightarrow\; 0.99\,\pi > 0.05\,(1-\pi).$$

Solve: $0.99\pi + 0.05\pi > 0.05 \Rightarrow 1.04\,\pi > 0.05 \Rightarrow \pi > \dfrac{0.05}{1.04} \approx \mathbf{0.0481}.$

So once prevalence exceeds $\approx 4.8\%$, a single positive test tips the balance to "more likely diseased than not." (This is why screening tests are most informative in higher-risk sub-populations — the same test is far more conclusive when the base rate is higher.)

---

## Question 5: Agglomerative Clustering — Average Linkage (25 points)

Consider the one-dimensional dataset $\{1,\ 3,\ 4,\ 8,\ 10\}$ with the Euclidean (absolute-value) distance.

### Item 1 (6 pts)

Run **agglomerative hierarchical clustering with average linkage** until a single cluster remains. Recall average linkage uses $d(C_a,C_b) = \frac{1}{|C_a||C_b|}\sum_{x\in C_a}\sum_{x'\in C_b} d(x,x')$. For each merge, state the pair merged and the updated average-linkage distances from the new cluster to the others.

**Solution:** Start with singletons $\{1\},\{3\},\{4\},\{8\},\{10\}$.

**Merge 1:** the smallest pairwise distance is $d(3,4)=1$ → merge $\{3,4\}$. Average distances from $\{3,4\}$:
$$d(\{3,4\},\{1\}) = \tfrac{|3-1|+|4-1|}{2} = \tfrac{2+3}{2} = 2.5,\quad d(\{3,4\},\{8\}) = \tfrac{5+4}{2} = 4.5,\quad d(\{3,4\},\{10\}) = \tfrac{7+6}{2} = 6.5.$$

**Merge 2:** current smallest distance is $d(8,10) = 2$ → merge $\{8,10\}$. Average distances from $\{8,10\}$:
$$d(\{8,10\},\{1\}) = \tfrac{7+9}{2} = 8,\qquad d(\{8,10\},\{3,4\}) = \tfrac{|8-3|+|8-4|+|10-3|+|10-4|}{4} = \tfrac{5+4+7+6}{4} = \tfrac{22}{4} = 5.5.$$

**Merge 3:** remaining distances are $d(\{1\},\{3,4\}) = 2.5$, $d(\{3,4\},\{8,10\}) = 5.5$, $d(\{1\},\{8,10\}) = 8$. Smallest is $2.5$ → merge $\{1\}\cup\{3,4\} = \{1,3,4\}$. Average distance to $\{8,10\}$:
$$d(\{1,3,4\},\{8,10\}) = \tfrac{|1-8|+|1-10|+|3-8|+|3-10|+|4-8|+|4-10|}{6} = \tfrac{7+9+5+7+4+6}{6} = \tfrac{38}{6} \approx 6.33.$$

**Merge 4:** merge the last two clusters $\{1,3,4\}$ and $\{8,10\}$ at height $\approx 6.33$.

### Item 2 (4 pts)

Draw the dendrogram, labeling the merge heights.

**Solution:** The merges occur at heights $1$, $2$, $2.5$, and $6.33$:

```
height
6.33  ┌──────────────┴──────────────┐
      │                             │
2.5   │        ┌────────┴───┐       │
      │        │            │       │
2.0   │        │            │    ┌──┴──┐
1.0   │     ┌──┴──┐         │    │     │
      │     │     │         │    │     │
      1     3     4         1?   8     10
            (leaves:  1     3    4     8    10)
```

More precisely (left-to-right leaf order $1,3,4,8,10$): $\{3,4\}$ join at height $1$; $\{8,10\}$ join at height $2$; $\{1\}$ joins $\{3,4\}$ at height $2.5$ forming $\{1,3,4\}$; finally $\{1,3,4\}$ and $\{8,10\}$ join at height $\approx 6.33$.

### Item 3 (5 pts)

Give the clustering solutions with $k=2$ and $k=3$ clusters obtained by cutting the dendrogram.

**Solution:** Cutting the dendrogram at a height that leaves the desired number of clusters:

- **$k=2$** (cut just below $6.33$): $\{1,3,4\}$ and $\{8,10\}$.
- **$k=3$** (cut just below $2.5$, above $2$): $\{1\}$, $\{3,4\}$, and $\{8,10\}$.

These correspond to undoing the last one (for $k=2$) or last two (for $k=3$) merges.

### Item 4 (6 pts)

Repeat the clustering with **single linkage** and with **complete linkage**, giving the merge order and heights for each. Compare: does the final 2-cluster partition change? How do the merge heights differ, and what does that reveal about the two linkages?

**Solution:**

**Single linkage** ($d = \min$ pairwise): Merge $\{3,4\}$ at height $1$. Then the smallest distances are $d(\{1\},\{3,4\}) = \min(2,3) = 2$ and $d(8,10) = 2$ (a tie) → merge both at height $2$, giving $\{1,3,4\}$ and $\{8,10\}$. Final merge: $d(\{1,3,4\},\{8,10\}) = \min|4-8| = 4$, at height $4$. Heights: $1, 2, 2, 4$.

**Complete linkage** ($d = \max$ pairwise): Merge $\{3,4\}$ at height $1$. Then $d(8,10) = 2$ is smallest → merge $\{8,10\}$ at height $2$. Then $d(\{1\},\{3,4\}) = \max(2,3) = 3$ → merge $\{1,3,4\}$ at height $3$. Final: $d(\{1,3,4\},\{8,10\}) = \max|1-10| = 9$, at height $9$. Heights: $1, 2, 3, 9$.

**Comparison:** All three linkages produce the **same final 2-cluster partition** $\{1,3,4\}$ vs. $\{8,10\}$ here, because the data are cleanly separated into two groups. But the merge **heights** differ systematically: single linkage merges at the *smallest* heights ($4$ for the last merge, using the closest pair), complete linkage at the *largest* ($9$, using the farthest pair), and average linkage in between ($\approx 6.33$). This reflects that single linkage measures inter-cluster distance by the nearest pair (prone to "chaining" long, straggly clusters), complete linkage by the farthest pair (favoring compact, small-diameter clusters), and average linkage by the mean pair (a compromise).

### Item 5 (4 pts)

Define all three linkage criteria in one line each, and state which is most robust to a single distant outlier and which is most prone to the "chaining" effect.

**Solution:**

- **Single linkage:** $d(C_a,C_b) = \min_{x\in C_a,\,x'\in C_b} d(x,x')$ — distance between the two closest members.
- **Complete linkage:** $d(C_a,C_b) = \max_{x\in C_a,\,x'\in C_b} d(x,x')$ — distance between the two farthest members.
- **Average linkage:** $d(C_a,C_b) = \frac{1}{|C_a||C_b|}\sum_{x\in C_a}\sum_{x'\in C_b} d(x,x')$ — mean of all inter-cluster pairwise distances.

**Chaining** (merging clusters via a bridge of intermediate points into long, elongated shapes) is most pronounced with **single linkage**, since a single close pair suffices to merge. **Complete linkage** is the most sensitive to a single distant outlier (its $\max$ is dominated by the farthest point), so it produces tight clusters but can be distorted by outliers; **average linkage** is the compromise and is generally more robust than either extreme.
