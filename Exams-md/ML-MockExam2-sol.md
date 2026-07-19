# Machine Learning from Data — Mock Exam 2 (Practice) — with Solutions

**Style-matched to the Spring 2025 exams (A/B/C)** · **Time limit:** 3 hours
**Instructions:** Answer 4 out of 5 questions (25 points each). Only the formula sheet, a calculator, and a dictionary may be used. Prove or explain all your answers.

> *This practice exam covers course topics that the three real 2025 exams did not: mini-batch gradient descent, Lagrange multipliers and KKT conditions with the SVM dual, kernelized dual Perceptron execution, Laplace smoothing in naïve Bayes, and cluster validation (silhouette, complete linkage).*

---

## Question 1: Mini-Batch Gradient Descent (25 points)

This question considers linear regression $\hat{y} = \theta_0 + \theta_1 x$ trained with **mini-batch gradient descent**. The batch loss over a batch $B$ and its gradient are:

$$J_B(\theta) = \sum_{i \in B}\left(\theta^\top x^{(i)} - y^{(i)}\right)^2 \qquad \nabla J_B(\theta) = 2\sum_{i \in B} x^{(i)}\left(\theta^\top x^{(i)} - y^{(i)}\right)$$

The training data ($n = 4$):

| $i$ | $x$ | $y$ |
|-----|-----|-----|
| 1   | 1   | 2   |
| 2   | 2   | 3   |
| 3   | 3   | 5   |
| 4   | 4   | 6   |

### Item 1 (3 pts)

Define the terms **epoch** and **batch** in the context of mini-batch GD. With $n = 4$ samples and batch size $b = 2$, how many parameter updates are performed in one epoch? What is the special name of the algorithm when $b = 1$?

**Solution:** A **batch** is a subset of $b$ training samples used to compute one gradient estimate and perform one parameter update; an **epoch** is one full pass over the training data — all $n/b$ batches. With $n=4$, $b=2$ there are $4/2 = 2$ updates per epoch. With $b=1$ the algorithm is **stochastic gradient descent (SGD)**.

### Item 2 (8 pts)

Execute **one epoch** of mini-batch GD with batch size $b = 2$, batches $B_1 = \{1, 2\}$, $B_2 = \{3, 4\}$ (in this order), learning rate $\eta = 0.05$, and initial parameters $\theta = (\theta_0, \theta_1) = (0, 0)$. Show all intermediate computations and report the parameters after each update.

**Solution:** With the bias trick, $x^{(i)} = (1, x_i)$.

**Update 1 (batch $B_1$):** residuals: $\theta^\top x^{(1)} - y^{(1)} = 0 - 2 = -2$; $\;\theta^\top x^{(2)} - y^{(2)} = 0 - 3 = -3$.

$$\nabla J_{B_1} = 2\left[(-2)\begin{pmatrix}1\\1\end{pmatrix} + (-3)\begin{pmatrix}1\\2\end{pmatrix}\right] = 2\begin{pmatrix}-5\\-8\end{pmatrix} = \begin{pmatrix}-10\\-16\end{pmatrix}$$

$$\theta \leftarrow (0,0) - 0.05\cdot(-10,-16) = (0.5,\ 0.8)$$

**Update 2 (batch $B_2$):** predictions: $x=3$: $0.5 + 0.8\cdot 3 = 2.9$, residual $2.9 - 5 = -2.1$; $x=4$: $0.5 + 3.2 = 3.7$, residual $3.7 - 6 = -2.3$.

$$\nabla J_{B_2} = 2\left[(-2.1)\begin{pmatrix}1\\3\end{pmatrix} + (-2.3)\begin{pmatrix}1\\4\end{pmatrix}\right] = 2\begin{pmatrix}-4.4\\-15.5\end{pmatrix} = \begin{pmatrix}-8.8\\-31\end{pmatrix}$$

$$\theta \leftarrow (0.5, 0.8) - 0.05\cdot(-8.8, -31) = (\mathbf{0.94},\ \mathbf{2.35})$$

### Item 3 (4 pts)

Compare full-batch GD, mini-batch GD ($b = 2$), and SGD ($b = 1$) on this dataset in terms of: (a) the number of per-sample gradient computations in one epoch, and (b) the number of parameter updates in one epoch. What is the practical benefit of mini-batches?

**Solution:** (a) All three process each sample once per epoch, so all compute $n = 4$ per-sample gradient terms per epoch — the total per-epoch computation is the same, $O(np)$. (b) Full-batch performs 1 update per epoch, mini-batch $n/b = 2$, SGD $n = 4$. The benefit of smaller batches: more updates per epoch for the same computational cost, so progress toward the minimum is typically faster in wall-clock terms (and gradient noise can help escape shallow regions); larger batches give lower-variance gradient estimates. Mini-batch is the compromise (and vectorizes well in hardware).

### Item 4 (4 pts)

Does mini-batch GD (with a small, fixed learning rate) guarantee that the **full** training loss $J(\theta) = \sum_{i=1}^n (\theta^\top x^{(i)} - y^{(i)})^2$ decreases at every update? Contrast with full-batch GD and explain.

**Solution:** **No.** Each mini-batch update moves in the direction that decreases the **batch loss** $J_B$, which is only a noisy estimate of $J$; a step that helps the current batch can increase the loss over the other samples, so $J$ may fluctuate (it decreases only "on average"). Full-batch GD, in contrast, steps along $-\nabla J$ itself, and for a sufficiently small learning rate this direction is guaranteed to decrease $J$ at every iteration.

### Item 5 (6 pts)

Complete the missing parts of the mini-batch GD implementation below (blanks 1–5).

```python
import numpy as np

def minibatch_gd(X, y, eta, batch_size, num_epochs):
    # X: n x d data matrix (bias column already included)
    n, d = X.shape
    theta = np.zeros(__(1)__)
    for epoch in range(num_epochs):
        perm = np.random.permutation(n)
        for start in range(0, n, __(2)__):
            idx = perm[start : __(3)__]
            Xb, yb = X[idx], y[idx]
            grad = __(4)__
            theta = __(5)__
    return theta
```

**Solution:**

1. `d`
2. `batch_size`
3. `start + batch_size`
4. `2 * Xb.T @ (Xb @ theta - yb)`
5. `theta - eta * grad`

---

## Question 2: Constrained Optimization and SVM (25 points)

### Item 1 (6 pts)

Use Lagrange multipliers to solve:

$$\min_{x, y}\; x^2 + y^2 \qquad \text{s.t.} \qquad x + y = 4$$

Write the Lagrangian, derive the stationarity conditions, and find the solution and the multiplier value. Why is the point you found a global minimum?

**Solution:** The Lagrangian: $\mathcal{L}(x, y, \lambda) = x^2 + y^2 + \lambda(4 - x - y)$. Stationarity:

$$\frac{\partial\mathcal{L}}{\partial x} = 2x - \lambda = 0 \qquad \frac{\partial\mathcal{L}}{\partial y} = 2y - \lambda = 0 \;\Rightarrow\; x = y = \frac{\lambda}{2}$$

Substituting into the constraint: $x + y = 4 \Rightarrow x = y = 2$, $\lambda = 4$. The objective is convex and the constraint is linear, so the unique stationary point of the Lagrangian is the global constrained minimum: $(x, y) = (2, 2)$ with value $8$.

### Item 2 (5 pts)

Now replace the equality by an inequality:

$$\min_{x, y}\; x^2 + y^2 \qquad \text{s.t.} \qquad x + y \ge 4$$

Write the KKT conditions for this problem and use **complementary slackness** to find the solution.

**Solution:** Writing the constraint as $g(x,y) = 4 - x - y \le 0$ with multiplier $\lambda \ge 0$: $\mathcal{L} = x^2 + y^2 + \lambda(4 - x - y)$. The KKT conditions:

1. Stationarity: $2x - \lambda = 0$, $2y - \lambda = 0$
2. Primal feasibility: $x + y \ge 4$
3. Dual feasibility: $\lambda \ge 0$
4. Complementary slackness: $\lambda\,(4 - x - y) = 0$

**Case $\lambda = 0$:** stationarity gives $x = y = 0$, which violates $x + y \ge 4$ — infeasible. **Case $\lambda > 0$:** the constraint must be tight: $x + y = 4$, and as in Item 1, $x = y = 2$ with $\lambda = 4 > 0$ ✓. So the solution is $(2, 2)$ — the unconstrained minimum $(0,0)$ is outside the feasible set, so the constraint is active.

### Item 3 (8 pts)

Consider the following training set in $\mathbb{R}^2$: positive samples $(2, 0), (0, 2)$; negative samples $(-2, 0), (0, -2)$.

**a.** Find the max-margin separating line, the canonical weight vector $(w, w_0)$ (satisfying $y_i(w^\top x^{(i)} + w_0) \ge 1$ with equality on the margin), and the margin size.
**b.** Which samples are support vectors?
**c.** Find valid values for the dual variables $\lambda_i$ (use $w = \sum_i \lambda_i y_i x^{(i)}$ and $\sum_i \lambda_i y_i = 0$).

**Solution:**

**a.** By symmetry, the max-margin boundary is the line $x_1 + x_2 = 0$ (all four points are at distance $\frac{|x_1+x_2|}{\sqrt{2}} = \sqrt{2}$ from it, positives on one side and negatives on the other). For the canonical form we need $y_i(w^\top x^{(i)} + w_0) = 1$ on the margin: with $w = (a, a)$, $w_0 = 0$: $w^\top(2,0) = 2a = 1 \Rightarrow a = \frac12$. So $w = \left(\frac12, \frac12\right)$, $w_0 = 0$, and the margin is

$$\frac{1}{\|w\|} = \frac{1}{\sqrt{\frac14 + \frac14}} = \sqrt{2}$$

**b.** All four samples satisfy the margin constraint with equality ($y_i(w^\top x^{(i)}) = 1$), so **all four are support vectors**.

**c.** From $w = \sum\lambda_i y_i x^{(i)}$:

$$\left(\tfrac12, \tfrac12\right) = \lambda_1(2,0) + \lambda_2(0,2) - \lambda_3(-2,0) - \lambda_4(0,-2) = (2\lambda_1 + 2\lambda_3,\; 2\lambda_2 + 2\lambda_4)$$

so $\lambda_1 + \lambda_3 = \frac14$ and $\lambda_2 + \lambda_4 = \frac14$; the constraint $\sum\lambda_i y_i = \lambda_1 + \lambda_2 - \lambda_3 - \lambda_4 = 0$ is satisfied by the symmetric solution:

$$\lambda_1 = \lambda_2 = \lambda_3 = \lambda_4 = \frac{1}{8}$$

(all non-negative, consistent with all four points being support vectors).

### Item 4 (6 pts)

We add a fifth training sample: $x^{(5)} = (3, 3)$ with label $+1$.

**a.** Does the max-margin classifier change? Explain.
**b.** What is the value of $\lambda_5$ in the dual solution of the extended problem? Justify using a KKT condition.

**Solution:**

**a.** No. The new sample is correctly classified and lies strictly outside the margin: $y_5(w^\top x^{(5)} + w_0) = \frac12\cdot 3 + \frac12\cdot 3 = 3 > 1$. Since the current solution satisfies all constraints (old and new) and the margin cannot increase when adding constraints, it remains optimal.

**b.** $\lambda_5 = 0$. By **complementary slackness**, $\lambda_i\left[y_i(w^\top x^{(i)} + w_0) - 1\right] = 0$; for sample 5 the bracket equals $3 - 1 = 2 \neq 0$, forcing $\lambda_5 = 0$ — it is not a support vector and does not participate in $w = \sum\lambda_i y_i x^{(i)}$.

---

## Question 3: Kernels and the Dual Perceptron (25 points)

This question considers the XOR-style dataset in $\mathbb{R}^2$:

| $i$ | $x_1$ | $x_2$ | $y$ |
|-----|-------|-------|-----|
| 1   | 1     | 1     | +1  |
| 2   | −1    | −1    | +1  |
| 3   | 1     | −1    | −1  |
| 4   | −1    | 1     | −1  |

### Item 1 (4 pts)

Explain why the (primal) Perceptron algorithm, run on the original features, is guaranteed **not** to converge on this dataset.

**Solution:** The Perceptron converges iff the data is linearly separable. This dataset is the XOR pattern, which is not linearly separable: the positive class satisfies $x_1 x_2 > 0$ and the negative class $x_1 x_2 < 0$. Formally, a separating $w$ (with bias) would need $w^\top(1,1) > 0$ and $w^\top(-1,-1) > 0$, whose sum forces $2w_0 > 0$, while $w^\top(1,-1) < 0$ and $w^\top(-1,1) < 0$ force $2w_0 < 0$ — a contradiction. Hence the Perceptron cycles forever.

### Item 2 (5 pts)

Show that $K(u, v) = (u^\top v)^2$ is a valid kernel over $\mathbb{R}^2$ by exhibiting a mapping $\varphi$ such that $K(u,v) = \varphi(u)^\top\varphi(v)$.

**Solution:** Take $\varphi(x) = \left(x_1^2,\ \sqrt{2}\,x_1 x_2,\ x_2^2\right)$. Then:

$$\varphi(u)^\top\varphi(v) = u_1^2 v_1^2 + 2u_1 u_2 v_1 v_2 + u_2^2 v_2^2 = (u_1 v_1 + u_2 v_2)^2 = (u^\top v)^2 = K(u,v)$$

### Item 3 (5 pts)

Compute the $4\times 4$ kernel matrix $K_{ij} = K(x^{(i)}, x^{(j)})$ for the dataset above.

**Solution:** The inner products $x^{(i)\top}x^{(j)}$ are $\pm 2$ or $0$: $x^{(1)\top}x^{(2)} = -2$, $x^{(3)\top}x^{(4)} = -2$, every "mixed" pair (one of {1,2} with one of {3,4}) gives $0$, and each point with itself gives $2$. Squaring:

$$K = \begin{bmatrix} 4 & 4 & 0 & 0 \\ 4 & 4 & 0 & 0 \\ 0 & 0 & 4 & 4 \\ 0 & 0 & 4 & 4 \end{bmatrix}$$

### Item 4 (7 pts)

Run the **dual (kernelized) Perceptron** on this dataset with the kernel of Item 2 and no bias term. Use the update rule: traverse samples in order $1, 2, 3, 4$; predict $\hat{y}^{(i)} = \text{sign}\left(\sum_j \alpha_j y_j K(x^{(j)}, x^{(i)})\right)$; if $\hat{y}^{(i)} \ne y^{(i)}$ (treat $\text{sign}(0)$ as a mistake), set $\alpha_i \leftarrow \alpha_i + 1$. Start from $\alpha = (0,0,0,0)$ and run until a full pass with no updates. Report the sequence of updates and the final $\alpha$.

**Solution:**

**Pass 1:**
- $i=1$: score $= 0$ → mistake → $\alpha_1 = 1$.
- $i=2$: score $= \alpha_1 y_1 K_{12} = 1\cdot 1\cdot 4 = 4 > 0 = \hat{y} = +1 = y_2$ ✓.
- $i=3$: score $= \alpha_1 y_1 K_{13} = 0$ → mistake → $\alpha_3 = 1$.
- $i=4$: score $= \alpha_1 y_1 K_{14} + \alpha_3 y_3 K_{34} = 0 + 1\cdot(-1)\cdot 4 = -4 < 0$ → $\hat{y} = -1 = y_4$ ✓.

**Pass 2:**
- $i=1$: $\alpha_1 y_1 K_{11} + \alpha_3 y_3 K_{31} = 4 + 0 = 4 > 0$ ✓
- $i=2$: $4 + 0 = 4 > 0$ ✓
- $i=3$: $0 - 4 = -4 < 0$ ✓
- $i=4$: $0 - 4 = -4 < 0$ ✓

No updates in pass 2 → converged with $\alpha = (1, 0, 1, 0)$.

### Item 5 (4 pts)

Using the final $\alpha$ from Item 4: **a.** classify the test point $x = (2, 1)$; **b.** express the weight vector $w$ that the algorithm implicitly found in the feature space of Item 2, and interpret the resulting decision rule in the original feature space.

**Solution:**

**a.** $\hat{y}(x) = \text{sign}\left(K(x^{(1)}, x) - K(x^{(3)}, x)\right) = \text{sign}\left((2+1)^2 - (2-1)^2\right) = \text{sign}(9 - 1) = \mathbf{+1}$.

**b.** $w = \sum_j \alpha_j y_j \varphi(x^{(j)}) = \varphi(1,1) - \varphi(1,-1) = (1, \sqrt{2}, 1) - (1, -\sqrt{2}, 1) = (0,\ 2\sqrt{2},\ 0)$. The decision function is $w^\top\varphi(x) = 2\sqrt{2}\cdot\sqrt{2}x_1x_2 = 4x_1x_2$, i.e., the rule $\text{sign}(x_1 x_2)$ — exactly the XOR rule, a hyperbola-shaped (non-linear) decision boundary in the original space.

---

## Question 4: Naïve Bayes with Laplace Smoothing (25 points)

A mail service classifies emails as spam / ham using two binary features: $X_1$ — whether the email contains the word "free" (yes/no), and $X_2$ — the email's length (short/long). The training counts:

| Class | $X_1$ = free? | $X_2$ = length | Count |
|-------|----------|----------|-------|
| spam (6 total) | yes | — | 5 |
| spam | no | — | 1 |
| spam | — | short | 4 |
| spam | — | long | 2 |
| ham (4 total) | yes | — | 0 |
| ham | no | — | 4 |
| ham | — | short | 1 |
| ham | — | long | 3 |

### Item 1 (4 pts)

Estimate the prior probabilities and all class-conditional probabilities of a naïve Bayes model **without** smoothing.

**Solution:** Priors: $\pi_{spam} = \frac{6}{10} = 0.6$, $\pi_{ham} = \frac{4}{10} = 0.4$. Conditionals:

| Conditional | spam | ham |
|---|---|---|
| $p(\text{free=yes}\mid y)$ | $5/6$ | $0/4 = 0$ |
| $p(\text{free=no}\mid y)$  | $1/6$ | $4/4 = 1$ |
| $p(\text{short}\mid y)$    | $4/6 = 2/3$ | $1/4$ |
| $p(\text{long}\mid y)$     | $2/6 = 1/3$ | $3/4$ |

### Item 2 (3 pts)

Using the unsmoothed model, compute the posterior probabilities for a test email with (free = yes, length = short), and give the MAP prediction.

**Solution:**

- Joint with spam: $0.6\cdot\frac56\cdot\frac23 = \frac13 \approx 0.333$
- Joint with ham: $0.4\cdot 0\cdot\frac14 = 0$

Marginal $= \frac13$; posteriors: $p(\text{spam}\mid x) = 1$, $p(\text{ham}\mid x) = 0$. MAP prediction: **spam**.

### Item 3 (3 pts)

Explain the general problem revealed in Item 2. What does the model predict for **any** email containing "free", regardless of its other features? Why is this behavior unjustified?

**Solution:** Because $p(\text{free=yes}\mid\text{ham}) = 0$, the ham joint probability is annihilated for **every** email with free=yes — the posterior of ham is exactly 0 no matter how strongly all other features point to ham. A single zero count acts as a veto. This is unjustified: a count of zero in a sample of 4 ham emails does not mean the event is impossible — it is simply too rare to have appeared in a small sample (estimation artifact, a form of overfitting to the training counts).

### Item 4 (5 pts)

Write the Laplace-smoothing estimate for the class-conditional probabilities, and recompute all conditionals from Item 1 with smoothing.

**Solution:** Laplace smoothing adds one "virtual sample" per feature value:

$$\hat{p}(X_j = a \mid y) = \frac{n_{j,a,y} + 1}{n_y + |A_j|}$$

where $n_{j,a,y}$ is the count of class-$y$ samples with $X_j = a$, $n_y$ the class size, and $|A_j|$ the number of possible values of $X_j$ (here 2). The smoothed conditionals:

| Conditional | spam ($n_y = 6$) | ham ($n_y = 4$) |
|---|---|---|
| $p(\text{free=yes}\mid y)$ | $\frac{5+1}{6+2} = \frac{6}{8} = \frac34$ | $\frac{0+1}{4+2} = \frac16$ |
| $p(\text{free=no}\mid y)$  | $\frac{1+1}{8} = \frac14$ | $\frac{4+1}{6} = \frac56$ |
| $p(\text{short}\mid y)$    | $\frac{4+1}{8} = \frac58$ | $\frac{1+1}{6} = \frac13$ |
| $p(\text{long}\mid y)$     | $\frac{2+1}{8} = \frac38$ | $\frac{3+1}{6} = \frac23$ |

(Each class-and-feature pair still sums to 1, e.g. $\frac34 + \frac14 = 1$.)

### Item 5 (3 pts)

Re-classify the test email (free = yes, short) using the smoothed model: compute both posteriors and the MAP prediction. What changed compared to Item 2?

**Solution:**

- Joint with spam: $0.6\cdot\frac34\cdot\frac58 = \frac{9}{32} \approx 0.281$
- Joint with ham: $0.4\cdot\frac16\cdot\frac13 = \frac{1}{45} \approx 0.022$
- Marginal: $0.281 + 0.022 = 0.303$

$$p(\text{spam}\mid x) = \frac{0.281}{0.303} \approx 0.927 \qquad p(\text{ham}\mid x) = \frac{0.022}{0.303} \approx 0.073$$

MAP prediction is still **spam**, but the posterior is no longer degenerate (0.927 rather than exactly 1) — ham remains possible, and additional ham-leaning evidence in other features could now flip a prediction, unlike the hard veto of Item 2.

### Item 6 (7 pts)

The code below trains and applies a naïve Bayes classifier with Laplace smoothing. It contains several errors. Find at least three errors, specify the erroneous statements, and propose fixes.

```python
def train_nb(X, y, n_values):
    # X: n x p integer matrix; feature j takes values 0..n_values[j]-1
    classes = np.unique(y)
    priors, cond = {}, {}
    n = X.shape[0]
    for c in classes:                                     # 1
        Xc = X[y == c]                                    # 2
        nc = Xc.shape[0]                                  # 3
        priors[c] = nc / n                                # 4
        for j in range(X.shape[1]):                       # 5
            for a in range(n_values[j]):                  # 6
                count = np.sum(Xc[:, j] == a)             # 7
                cond[(j, a, c)] = (count + 1) / (nc + 1)  # 8
    return priors, cond

def predict_nb(x, priors, cond):
    best_c, best_score = None, -np.inf
    for c in priors:                                      # 9
        score = np.log(priors[c])                         # 10
        for j in range(len(x)):                           # 11
            score += cond[(j, x[j], c)]                   # 12
        if score > best_score:                            # 13
            best_score = score                            # 14
            best_c = c                                    # 15
    return best_score                                     # 16
```

**Solution:**

- **Line 8:** the smoothing denominator is wrong: `(count + 1) / (nc + 1)` should be `(count + 1) / (nc + n_values[j])` — one virtual sample is added per possible feature value, so the probabilities over $a$ sum to 1.
- **Line 12:** mixing log-space and probability-space: `score += cond[(j, x[j], c)]` should be `score += np.log(cond[(j, x[j], c)])` (the prior was taken in log; the conditionals must be too).
- **Line 16:** the function returns the score instead of the class: `return best_score` should be `return best_c`.

---

## Question 5: Cluster Validation — Silhouette and Linkage (25 points)

This question considers the one-dimensional dataset $\{1, 2, 3, 8, 9\}$ with the Euclidean (absolute value) distance.

### Item 1 (6 pts)

Run **agglomerative hierarchical clustering with complete linkage** on this dataset until two clusters remain. Recall that in complete linkage, $d(C_1, C_2) = \max_{x_1\in C_1, x_2\in C_2} d(x_1, x_2)$. In each iteration, specify the merged pair and the updated distances between the merged cluster and all others. (When several pairs attain the minimal distance, merge the pair with the smallest values.)

**Solution:**

**Iteration 1:** the minimal pairwise distance is 1, attained by (1,2), (2,3), (8,9). By the tie-break rule we merge $\{1, 2\}$. Complete-linkage distances from $\{1,2\}$: to 3 → $\max(2,1) = 2$; to 8 → 7; to 9 → 8.

**Iteration 2:** the minimal distance is now $d(8,9) = 1$ → merge $\{8, 9\}$. Distances from $\{8,9\}$: to $\{1,2\}$ → $\max(7,8) = 8$; to 3 → $\max(5,6) = 6$.

**Iteration 3:** remaining distances: $d(\{1,2\}, 3) = 2$; $d(3, \{8,9\}) = 6$; $d(\{1,2\},\{8,9\}) = 8$ → merge $\{1,2\}\cup\{3\} = \{1,2,3\}$.

Two clusters remain: $\{1, 2, 3\}$ and $\{8, 9\}$. (Any tie-break order in iteration 1 leads to the same two clusters.)

### Item 2 (6 pts)

For the clustering $C_1 = \{1, 2, 3\}$, $C_2 = \{8, 9\}$, compute the silhouette values of the point $x = 3$ and of the point $x = 8$. Recall:

$$s(i) = \frac{b_i - a_i}{\max\{a_i, b_i\}}$$

where $a_i$ is the average distance of $i$ from the other members of its own cluster, and $b_i$ is the average distance of $i$ from the members of the nearest other cluster.

**Solution:**

**$x = 3$:** $a = \frac{|3-1| + |3-2|}{2} = \frac{2+1}{2} = 1.5$; $b = \frac{|3-8| + |3-9|}{2} = \frac{5+6}{2} = 5.5$.

$$s(3) = \frac{5.5 - 1.5}{5.5} = \frac{4}{5.5} \approx 0.727$$

**$x = 8$:** $a = |8-9| = 1$; $b = \frac{7+6+5}{3} = 6$.

$$s(8) = \frac{6-1}{6} = \frac{5}{6} \approx 0.833$$

Both are close to 1 — the points sit comfortably in their clusters.

### Item 3 (5 pts)

Now consider the alternative clustering $C_1 = \{1, 2\}$, $C_2 = \{3, 8, 9\}$. Compute the silhouette of $x = 3$ under this clustering and interpret the sign of the result.

**Solution:** Now $3$'s own cluster is $\{3, 8, 9\}$: $a = \frac{|3-8| + |3-9|}{2} = 5.5$; the other cluster: $b = \frac{|3-1|+|3-2|}{2} = 1.5$.

$$s(3) = \frac{1.5 - 5.5}{\max\{5.5, 1.5\}} = \frac{-4}{5.5} \approx -0.727$$

A **negative** silhouette means the point is, on average, closer to a foreign cluster than to its own — evidence that it is assigned to the wrong cluster (as is clearly the case here: 3 belongs with 1, 2).

### Item 4 (4 pts)

Explain how the **mean silhouette** over all points can be used to select the number of clusters $K$, and why comparing raw WCSS values across different $K$'s is not a valid selection rule. What is the standard WCSS-based alternative?

**Solution:** For each candidate $K$, cluster the data and compute the mean silhouette $\bar{s}(K)$; choose the $K$ maximizing it — silhouette rewards both cohesion (small $a$) and separation (large $b$) and is comparable across different $K$. Raw WCSS, in contrast, **decreases monotonically** in $K$ (more centroids can only reduce within-cluster distances; at $K = n$ it is 0), so "minimize WCSS over $K$" degenerately picks the largest $K$. The standard WCSS-based alternative is the **elbow method**: plot WCSS($K$) and pick the $K$ where the marginal improvement drops sharply.

### Item 5 (4 pts)

Contrast **single linkage** with **complete linkage**: define both, explain which tends to produce elongated "chained" clusters and why, and which tends to produce compact clusters.

**Solution:** Single linkage measures cluster distance by the **closest** pair, $d(C_1,C_2) = \min_{x_1\in C_1, x_2\in C_2} d(x_1,x_2)$; complete linkage by the **farthest** pair ($\max$). Single linkage merges clusters as soon as any two boundary points are close, so a sequence of stepping-stone points can glue distant groups into long chains (the "chaining" effect) — it tolerates large intra-cluster diameter. Complete linkage requires **all** pairs to be reasonably close before merging (it merges the pair whose maximal distance is smallest), so it produces compact, small-diameter, roughly spherical clusters and breaks chains.
