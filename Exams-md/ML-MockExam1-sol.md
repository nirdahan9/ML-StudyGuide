# Machine Learning from Data — Mock Exam 1 (Practice) — with Solutions

**Style-matched to the Spring 2025 exams (A/B/C)** · **Time limit:** 3 hours
**Instructions:** Answer 4 out of 5 questions (25 points each). Only the formula sheet, a calculator, and a dictionary may be used. Prove or explain all your answers.

> *This is a practice exam written for exam preparation. It deliberately covers course topics that the three real 2025 exams did not: weighted linear regression, continuous-feature decision trees and gain ratio, K-nearest neighbors, MLE with confidence intervals, and model evaluation / overfitting. (PCA/LDA — lecture 13 — are excluded, as they are not part of the exam material.)*

---

## Question 1: Weighted Linear Regression (25 points)

This question considers **weighted linear regression**, a variant of linear regression in which each training sample has an importance weight. Given data $D = \{x^{(i)}, y^{(i)}\}_{i=1}^{n}$ with $x^{(i)} \in \mathbb{R}^p$ and positive sample weights $c_1, \dots, c_n > 0$, we minimize:

$$J_c(\theta) := \sum_{i=1}^{n} c_i \left(\theta^\top x^{(i)} - y^{(i)}\right)^2$$

where $\theta = (\theta_0, \dots, \theta_p)$ is the parameter vector (with the bias trick $x_0 = 1$). Samples with larger $c_i$ influence the fit more. Items 1, 3 consider the following training data:

| Index | $x_1$ | $y$ | $c$ |
|-------|-------|-----|-----|
| 1     | 1     | 3   | 1   |
| 2     | 2     | 5   | 2   |
| 3     | 3     | 6   | 1   |

### Item 1 (4 pts)

Write down the data matrix $X$, the target vector $y$, and a diagonal matrix $C$ such that $J_c(\theta) = (X\theta - y)^\top C\, (X\theta - y)$.

**Solution:**

$$X = \begin{bmatrix} 1 & 1 \\ 1 & 2 \\ 1 & 3 \end{bmatrix} \qquad y = \begin{bmatrix} 3 \\ 5 \\ 6 \end{bmatrix} \qquad C = \begin{bmatrix} 1 & 0 & 0 \\ 0 & 2 & 0 \\ 0 & 0 & 1 \end{bmatrix}$$

Indeed, $(X\theta - y)^\top C (X\theta - y) = \sum_i c_i (\theta^\top x^{(i)} - y^{(i)})^2 = J_c(\theta)$.

### Item 2 (5 pts)

Express the gradient of $J_c(\theta)$ as a function of $X, y, C, \theta$. Show all intermediate steps.

**Solution:** The $j$'th partial derivative is:

$$\frac{\partial}{\partial\theta_j} J_c(\theta) = \sum_{i=1}^{n} 2 c_i\, x_j^{(i)} \left(\theta^\top x^{(i)} - y^{(i)}\right)$$

Collecting the partial derivatives into a vector: the term $c_i(\theta^\top x^{(i)} - y^{(i)})$ is the $i$'th entry of $C(X\theta - y)$, and multiplying by $x_j^{(i)}$ and summing over $i$ is exactly applying $X^\top$. So:

$$\nabla J_c(\theta) = 2X^\top C\,(X\theta - y)$$

(Sanity check: with $C = I$ this reduces to the standard least-squares gradient $2X^\top(X\theta - y)$.)

### Item 3 (5 pts)

Execute one iteration of gradient descent on the dataset above with initial parameter vector $\theta = (0, 0)$ and learning rate $\eta = 0.1$. Specify the updated parameter values and show all intermediate calculations.

**Solution:**

$$X\theta - y = \begin{bmatrix} 0 \\ 0 \\ 0 \end{bmatrix} - \begin{bmatrix} 3 \\ 5 \\ 6 \end{bmatrix} = \begin{bmatrix} -3 \\ -5 \\ -6 \end{bmatrix}
\qquad
C(X\theta - y) = \begin{bmatrix} -3 \\ -10 \\ -6 \end{bmatrix}$$

$$\nabla J_c(\theta) = 2X^\top C(X\theta - y) = 2\begin{bmatrix} 1 & 1 & 1 \\ 1 & 2 & 3 \end{bmatrix}\begin{bmatrix} -3 \\ -10 \\ -6 \end{bmatrix} = 2\begin{bmatrix} -19 \\ -41 \end{bmatrix} = \begin{bmatrix} -38 \\ -82 \end{bmatrix}$$

$$\theta \leftarrow (0,0) - 0.1\cdot(-38, -82) = (\mathbf{3.8},\ \mathbf{8.2})$$

### Item 4 (4 pts)

Can the minimizer $\theta^*$ of $J_c(\theta)$ be found analytically? If so, give a closed-form expression and justify it; if not, explain why.

**Solution:** Yes. Define $\tilde{X} = \sqrt{C}\,X$ and $\tilde{y} = \sqrt{C}\,y$, where $\sqrt{C} = \text{diag}(\sqrt{c_1}, \dots, \sqrt{c_n})$. Then:

$$J_c(\theta) = (X\theta - y)^\top C (X\theta - y) = \|\sqrt{C}(X\theta - y)\|^2 = \|\tilde{X}\theta - \tilde{y}\|^2$$

which is a standard least-squares loss, so the pseudoinverse method applies:

$$\theta^* = (\tilde{X}^\top \tilde{X})^{-1}\tilde{X}^\top \tilde{y} = (X^\top C X)^{-1} X^\top C\, y$$

(Setting $\nabla J_c = 2X^\top C(X\theta - y) = 0$ gives the same "weighted normal equations".)

### Item 5 (7 pts)

The code below is intended to implement gradient descent for minimizing $J_c(\theta)$, where the reported training risk is the weighted loss $J_c$. It contains several errors. Find at least three errors, specify their line numbers and erroneous statements, and propose a fix.

```python
def weighted_lin_reg_gd(X, y, c, eta, num_steps, eps=1e-6):
    n, p = X.shape                                    # 1
    X = np.concatenate([np.ones((n, 1)), X], axis=1)  # 2  (add bias column)
    theta = np.zeros(p)                               # 3
    C = np.diag(c)                                    # 4
    for step in range(num_steps):                     # 5
        grad = 2 * X.T @ (X @ theta - y)              # 6
        theta = theta + eta * grad                    # 7
        if np.linalg.norm(grad) < eps:                # 8
            break                                     # 9
    preds = X @ theta                                 # 10
    train_risk = np.sum((preds - y) ** 2)             # 11
    return theta, train_risk                          # 12
```

**Solution:**

- **Line 3:** `theta = np.zeros(p)` should be `np.zeros(p + 1)` — after adding the bias column, $X$ has $p+1$ columns.
- **Line 6:** the gradient ignores the weights: `grad = 2 * X.T @ (X @ theta - y)` should be `grad = 2 * X.T @ C @ (X @ theta - y)`.
- **Line 7:** the update moves **up** the gradient: `theta = theta + eta * grad` should be `theta = theta - eta * grad`.
- **Line 11:** the reported risk ignores the weights: `train_risk = np.sum((preds - y) ** 2)` should be `train_risk = np.sum(c * (preds - y) ** 2)`.

---

## Question 2: Decision Trees with Continuous Features (25 points)

A bank wants to predict whether a customer will accept a loan offer ($y \in \{+,-\}$) based on three attributes: **Age** (continuous), **Student** (yes/no), and **Branch** — the branch where the account was opened (six different branches a–f appear in the data).

| id | Age | Student | Branch | $y$ |
|----|-----|---------|--------|-----|
| 1  | 20  | yes     | a      | +   |
| 2  | 24  | no      | b      | +   |
| 3  | 30  | yes     | c      | +   |
| 4  | 36  | yes     | d      | −   |
| 5  | 42  | no      | e      | −   |
| 6  | 48  | no      | f      | −   |

### Item 1 (3 pts)

For splitting on the continuous attribute Age (using conditions of the form $\text{Age} < t$), list all candidate thresholds that need to be examined. Explain how they are chosen.

**Solution:** Candidate thresholds are the midpoints between consecutive values of Age in the sorted training data: $t \in \{22, 27, 33, 39, 45\}$. (Any two thresholds between the same pair of consecutive values induce the same partition of the training data, so it suffices to check one representative per gap.)

### Item 2 (5 pts)

Compute the Gini impurity reduction of the splits $\text{Age} < 33$ and $\text{Age} < 39$. Show all intermediate steps.

**Solution:** The full dataset has 3 positive and 3 negative samples: $\varphi_{Gini}(S) = 1 - \left(\frac12\right)^2 - \left(\frac12\right)^2 = \frac12$.

**$\text{Age} < 33$:** left child = {1, 2, 3} = $\{+,+,+\}$ (pure), right child = {4, 5, 6} = $\{-,-,-\}$ (pure):

$$\Delta\varphi(\text{Age}<33) = \frac12 - \frac36\cdot 0 - \frac36\cdot 0 = \frac{1}{2}$$

**$\text{Age} < 39$:** left child = {1,2,3,4}: 3+, 1− → $\varphi = 1 - \left(\frac34\right)^2 - \left(\frac14\right)^2 = \frac{6}{16} = \frac38$; right child = {5,6} pure:

$$\Delta\varphi(\text{Age}<39) = \frac12 - \frac46\cdot\frac38 - \frac26\cdot 0 = \frac12 - \frac14 = \frac{1}{4}$$

### Item 3 (4 pts)

Compute the Gini impurity reduction of splitting by Student. Which single split (among Items 2–3) is the best?

**Solution:** Student = yes: {1, 3, 4} = $\{+,+,-\}$ → $\varphi = 1 - \left(\frac23\right)^2 - \left(\frac13\right)^2 = \frac49$. Student = no: {2, 5, 6} = $\{+,-,-\}$ → $\varphi = \frac49$ as well.

$$\Delta\varphi(\text{Student}) = \frac12 - \frac36\cdot\frac49 - \frac36\cdot\frac49 = \frac12 - \frac49 = \frac{1}{18}$$

The best split is $\text{Age} < 33$ with $\Delta\varphi = \frac12$ (a perfect split).

### Item 4 (6 pts)

Now consider splitting by the Branch attribute (six values).

**a.** Compute the information gain (entropy-based) of this split, and compare it to the information gain of $\text{Age} < 33$.
**b.** Compute the **gain ratio** of both splits. Recall: $\text{GR}(S,A) = \frac{\text{IG}(S,A)}{\text{SplitInfo}(S,A)}$ where $\text{SplitInfo}(S,A) = -\sum_v \frac{|S_v|}{|S|}\log_2\frac{|S_v|}{|S|}$. What problem of information gain does the gain ratio fix here?

**Solution:**

**a.** $H(S) = 1$ (3+, 3−). Splitting by Branch creates six children with a single sample each — all pure, entropy 0 — so $\text{IG}(\text{Branch}) = 1 - 0 = 1$. The split $\text{Age}<33$ also has two pure children, so $\text{IG}(\text{Age}<33) = 1$ as well: **information gain cannot distinguish between them**, even though the Branch split is useless for generalization (it memorizes sample identities; a new customer from an unseen branch cannot even be routed down the tree).

**b.** For Branch: $\text{SplitInfo} = -6\cdot\frac16\log_2\frac16 = \log_2 6 \approx 2.585$, so $\text{GR}(\text{Branch}) = \frac{1}{2.585} \approx 0.387$. For $\text{Age}<33$: $\text{SplitInfo} = -\frac36\log_2\frac36 - \frac36\log_2\frac36 = 1$, so $\text{GR}(\text{Age}<33) = 1$. The gain ratio penalizes splits that shatter the data into many small children (large SplitInfo), fixing information gain's bias toward many-valued attributes; here it correctly prefers Age.

### Item 5 (4 pts)

Construct a decision tree with the smallest number of splits that classifies the training data with zero error. Then classify the test instance (Age = 32, Student = no, Branch = g).

**Solution:** A single split suffices:

```
Root: Age < 33?
├─ yes → predict + (like)
└─ no  → predict − (dislike)
```

Both children are pure, so training error is zero, and no tree with zero splits works (the root would predict one label for all 6 samples, erring on 3). For the test instance, Age = 32 < 33 → predict **+**. (Note that the unseen Branch value "g" causes no problem for this tree — but would be unhandled by a tree that splits on Branch.)

### Item 6 (3 pts)

Prove the claim you used in Item 1: when splitting on a continuous feature, it suffices to check only midpoints between consecutive sorted feature values.

**Solution:** Fix two consecutive sorted values $v_1 < v_2$ in the training data. Every threshold $t \in (v_1, v_2]$ induces exactly the same partition of the training samples (all samples with feature value $\le v_1$ go left, all with value $\ge v_2$ go right). Since impurity reduction depends only on the induced partition, all thresholds in this interval have identical impurity reduction, so checking one representative — the midpoint — is enough. Thresholds outside the observed range put all samples on one side (zero reduction), so they need not be checked.

---

## Question 3: K-Nearest Neighbors (25 points)

Items 1–3 consider the following one-dimensional training dataset with the Euclidean (absolute value) distance:

| $i$ | $x$   | $y$ |
|-----|-------|-----|
| 1   | 1     | +   |
| 2   | 2     | +   |
| 3   | 3.4   | −   |
| 4   | 6     | +   |
| 5   | 7     | −   |
| 6   | 8.5   | −   |

### Item 1 (4 pts)

Using the entire dataset as the training set, classify the test points $x = 4$ and $x = 7.5$ with K-NN, for $k = 1$ and for $k = 3$.

**Solution:**

**$x = 4$:** distances: to 3.4 → 0.6; to 2 → 2; to 6 → 2; to 1 → 3; to 7 → 3; to 8.5 → 4.5.
- $k=1$: nearest neighbor is $x=3.4$ (−) → predict **−**.
- $k=3$: neighbors {3.4, 2, 6} with labels {−, +, +} → predict **+**.

**$x = 7.5$:** distances: to 7 → 0.5; to 8.5 → 1; to 6 → 1.5; others farther.
- $k=1$: nearest is $x=7$ (−) → predict **−**.
- $k=3$: neighbors {7, 8.5, 6} = {−, −, +} → predict **−**.

### Item 2 (8 pts)

Evaluate the leave-one-out cross-validation (LOOCV) error of K-NN on this dataset for $k=1$ and $k=3$. Clearly describe the steps of your calculation.

**Solution:** For each sample, we remove it, classify it using the remaining five samples, and compare to its true label.

| Left-out sample | $k=1$: NN → prediction | $k=3$: neighbors → prediction |
|---|---|---|
| $x=1$ (+)   | 2 (d=1) → + ✓ | 2, 3.4, 6 → {+,−,+} → + ✓ |
| $x=2$ (+)   | 1 (d=1) → + ✓ | 1, 3.4, 6 → {+,−,+} → + ✓ |
| $x=3.4$ (−) | 2 (d=1.4) → + ✗ | 2 (1.4), 1 (2.4), 6 (2.6) → {+,+,+} → + ✗ |
| $x=6$ (+)   | 7 (d=1) → − ✗ | 7 (1), 8.5 (2.5), 3.4 (2.6) → {−,−,−} → − ✗ |
| $x=7$ (−)   | 6 (d=1) → + ✗ | 6 (1), 8.5 (1.5), 3.4 (3.6) → {+,−,−} → − ✓ |
| $x=8.5$ (−) | 7 (d=1.5) → − ✓ | 7 (1.5), 6 (2.5), 3.4 (5.1) → {−,+,−} → − ✓ |

LOOCV errors: $k=1$: $3/6 = \frac12$; $\;k=3$: $2/6 = \frac13$.

### Item 3 (4 pts)

Without building a full table, determine the LOOCV error for $k = 5$. Based on Items 2–3, which $k$ should be chosen?

**Solution:** With $k=5$, each left-out sample is classified by **all** five remaining samples. The dataset has 3 positives and 3 negatives, so when a positive sample is left out, the remaining set has 2 positives and 3 negatives → majority −; when a negative is left out, the remainder has 3 positives and 2 negatives → majority +. Every sample is misclassified: LOOCV error $= 6/6 = 1$. The best choice is $\mathbf{k=3}$ (error $\frac13$ vs. $\frac12$ and $1$). This illustrates the trade-off: $k$ too small → sensitive to noisy individual neighbors (overfitting); $k$ too large → predictions collapse toward the global majority (underfitting).

### Item 4 (4 pts)

A K-NN classifier is trained on two features: height in meters ($\approx 1.5$–$2.0$) and monthly salary in shekels ($\approx 5{,}000$–$20{,}000$). Explain, with a small numeric demonstration, why using the Euclidean distance on the raw features is problematic, and propose a fix.

**Solution:** The salary feature's numeric range is ~4 orders of magnitude larger, so it dominates the distance. For example, for a query $q = (1.70,\ 5090)$ and training points $A = (1.70,\ 5000)$, $B = (1.90,\ 5100)$:

$$d(q, A) = \sqrt{0^2 + 90^2} = 90 \qquad d(q, B) = \sqrt{0.2^2 + 10^2} \approx 10.002$$

$B$ is "nearer" although its height differs substantially and $A$'s height is identical — height has effectively no influence. **Fix:** normalize each feature before computing distances, e.g., z-score standardization $x_j \leftarrow (x_j - \bar{x}_j)/\sigma_j$ (or min-max scaling), so all features contribute on comparable scales.

### Item 5 (5 pts)

K-NN can also be used for **regression**. The same six points now have continuous targets:

| $x$ | 1 | 2 | 3.4 | 6 | 7 | 8.5 |
|-----|---|---|-----|---|---|-----|
| $y$ | 2.0 | 2.4 | 3.0 | 5.0 | 5.6 | 6.0 |

**a.** Describe the K-NN regression prediction rule and predict the value at $x = 4.2$ with $k = 2$.
**b.** What would the prediction at any $x$ look like when $k = n = 6$? What does this say about choosing $k$?

**Solution:**

**a.** K-NN regression predicts the **average of the targets of the $k$ nearest neighbors**: $\hat{y}(x) = \frac{1}{k}\sum_{i \in N_k(x)} y^{(i)}$. For $x = 4.2$: distances: 3.4 → 0.8; 6 → 1.8; 2 → 2.2; so the 2 nearest neighbors are $\{3.4, 6\}$ and

$$\hat{y}(4.2) = \frac{3.0 + 5.0}{2} = 4.0$$

**b.** With $k = 6$ the prediction is the global mean $\bar{y} = (2.0+2.4+3.0+5.0+5.6+6.0)/6 = 4.0$ for **every** $x$ — a constant function (maximal underfitting). At the other extreme $k=1$ gives a piecewise-constant function that interpolates every training point, including noise (overfitting). $k$ is a complexity hyperparameter and should be chosen by validation/CV, as in Items 2–3.

---

## Question 4: Maximum Likelihood and Confidence Intervals (25 points)

### Item 1 (6 pts)

We observe four i.i.d. samples from a normal distribution $\mathcal{N}(\mu, \sigma^2)$: $\;2, 4, 4, 6$. Write the log-likelihood $\ell(\mu, \sigma^2)$, derive the maximum-likelihood estimators of $\mu$ and $\sigma^2$ (show the derivative steps), and compute their numeric values for this sample.

**Solution:** The log-likelihood of $n$ i.i.d. normal samples:

$$\ell(\mu, \sigma^2) = \sum_{i=1}^{n}\ln\left[\frac{1}{\sqrt{2\pi\sigma^2}}e^{-\frac{(x^{(i)}-\mu)^2}{2\sigma^2}}\right] = -\frac{n}{2}\ln(2\pi\sigma^2) - \frac{1}{2\sigma^2}\sum_{i=1}^{n}(x^{(i)}-\mu)^2$$

Setting $\frac{\partial\ell}{\partial\mu} = \frac{1}{\sigma^2}\sum_i (x^{(i)}-\mu) = 0$ gives $\hat{\mu} = \frac{1}{n}\sum_i x^{(i)}$. Setting the derivative with respect to $v = \sigma^2$ to zero: $\frac{\partial\ell}{\partial v} = -\frac{n}{2v} + \frac{1}{2v^2}\sum_i (x^{(i)}-\mu)^2 = 0$ gives $\hat{\sigma}^2 = \frac{1}{n}\sum_i (x^{(i)}-\hat{\mu})^2$.

Numerically: $\hat{\mu} = \frac{2+4+4+6}{4} = 4$; $\;\hat{\sigma}^2 = \frac{(-2)^2 + 0 + 0 + 2^2}{4} = 2$.

### Item 2 (5 pts)

Now assume the standard deviation is **known**: $\sigma = 2$. Construct a 95% confidence interval for $\mu$ based on the sample from Item 1. (Use $z_{0.975} = 1.96$.)

**Solution:** The CI for a normal mean with known $\sigma$ is $\hat{\mu} \pm z_{1-\alpha/2}\cdot\frac{\sigma}{\sqrt{n}}$. Here:

$$4 \pm 1.96\cdot\frac{2}{\sqrt{4}} = 4 \pm 1.96 \;\Rightarrow\; \mu \in [2.04,\ 5.96]$$

### Item 3 (4 pts)

How many samples $n$ are needed so that the **width** of the 95% confidence interval from Item 2 is at most 1?

**Solution:** The width is $2\cdot 1.96\cdot\frac{\sigma}{\sqrt{n}} = \frac{7.84}{\sqrt{n}}$. Requiring $\frac{7.84}{\sqrt{n}} \le 1$ gives $\sqrt{n} \ge 7.84$, i.e., $n \ge 61.47$, so $\mathbf{n = 62}$ samples suffice. (The width shrinks like $1/\sqrt{n}$ — to halve the interval one needs 4× the data.)

### Item 4 (6 pts)

A trained classifier is evaluated on an independent test set with $n = 200$ samples and errs on 30 of them. Construct a 95% confidence interval for the classifier's true risk $R$ (its generalization error). Explain which distributional facts justify the construction.

**Solution:** Each test error is a Bernoulli($R$) variable; the empirical risk $\hat{R} = \frac{30}{200} = 0.15$ is a mean of $n$ i.i.d. Bernoullis, so by the CLT it is approximately normal with standard deviation $\sqrt{R(1-R)/n}$, estimated by $\sqrt{\hat{R}(1-\hat{R})/n}$:

$$\hat{R} \pm z_{0.975}\sqrt{\frac{\hat{R}(1-\hat{R})}{n}} = 0.15 \pm 1.96\sqrt{\frac{0.15\cdot 0.85}{200}} = 0.15 \pm 1.96\cdot 0.02525 = 0.15 \pm 0.0495$$

$$\Rightarrow\; R \in [0.10,\ 0.20]$$

### Item 5 (4 pts)

For each statement, determine whether it is correct, and briefly explain:

**a.** "Having computed the interval $[0.10, 0.20]$ in Item 4, the true risk $R$ is a random quantity that falls in this interval with probability 0.95."
**b.** "Classifier 1 has a 95% CI of $[0.10, 0.20]$ for its risk and classifier 2 has $[0.17, 0.27]$ (evaluated on independent test sets). Since the intervals overlap, the two classifiers must have equal true risk."

**Solution:**

**a.** **Incorrect.** The true risk $R$ is a fixed (unknown) constant, not a random variable; the **interval** is random (it depends on the sampled test set). The correct interpretation: the procedure that constructs the interval covers the true $R$ in 95% of repeated experiments.

**b.** **Incorrect.** Overlapping confidence intervals mean the data does not let us confidently determine which classifier is better — not that the risks are equal. (Equality is not demonstrated by overlap; furthermore non-overlap would have been evidence of a difference, but overlap is simply inconclusive.)

---

## Question 5: Model Evaluation and Overfitting (25 points)

Items 1–2 consider fitting polynomial regression models of increasing degree to the following training data:

| $i$ | $x$ | $y$ |
|-----|-----|-----|
| 1   | 0   | 1   |
| 2   | 1   | 2   |
| 3   | 2   | 2   |
| 4   | 3   | 3   |

### Item 1 (5 pts)

Fit the **degree-0** model $\hat{y} = \theta_0$ and the **degree-1** model $\hat{y} = \theta_0 + \theta_1 x$ to the training data by minimizing the mean squared error, and compute the training MSE of each. You may use the 1-D least-squares formulas: $\theta_1 = \frac{\sum_i (x_i-\bar{x})(y_i-\bar{y})}{\sum_i (x_i-\bar{x})^2}$, $\theta_0 = \bar{y} - \theta_1\bar{x}$.

**Solution:**

**Degree 0:** the minimizer of $\sum_i(\theta_0 - y_i)^2$ is the mean: $\theta_0 = \bar{y} = \frac{1+2+2+3}{4} = 2$. Training MSE: $\frac{(1-2)^2 + 0 + 0 + (3-2)^2}{4} = \frac{2}{4} = 0.5$.

**Degree 1:** $\bar{x} = 1.5$, $\bar{y} = 2$.

$$\theta_1 = \frac{(-1.5)(-1) + (-0.5)(0) + (0.5)(0) + (1.5)(1)}{(-1.5)^2 + (-0.5)^2 + (0.5)^2 + (1.5)^2} = \frac{3}{5} = 0.6 \qquad \theta_0 = 2 - 0.6\cdot 1.5 = 1.1$$

Predictions: $1.1,\ 1.7,\ 2.3,\ 2.9$; residuals: $-0.1,\ 0.3,\ -0.3,\ 0.1$; training MSE $= \frac{0.01+0.09+0.09+0.01}{4} = 0.05$.

As expected, the richer model class attains a training error at least as low (the constant model is a special case of the linear one).

### Item 2 (5 pts)

Polynomial models of degrees 0–4 were trained on a (larger) training set and evaluated on a held-out validation set:

| Degree | 0 | 1 | 2 | 3 | 4 |
|---|---|---|---|---|---|
| Train MSE | 0.50 | 0.05 | 0.04 | 0.01 | 0.00 |
| Validation MSE | 0.55 | 0.08 | 0.07 | 0.30 | 0.85 |

Which degree should be selected? Which degrees underfit, and which overfit? Explain using the notions of training vs. generalization error.

**Solution:** Select **degree 2** — it minimizes the validation MSE (0.07), our estimate of the generalization error. Degree 0 **underfits**: the model class is too poor, so both training and validation errors are high. Degrees 3–4 **overfit**: training error keeps decreasing (0.01, 0.00 — the model fits the training data, including its noise), but validation error rises sharply (0.30, 0.85), i.e., training error is no longer a faithful estimate of generalization. The characteristic pattern: training error decreases monotonically with complexity, while validation error is U-shaped.

### Item 3 (5 pts)

To choose between two ridge-regression hyperparameter values, $\lambda = 0.1$ and $\lambda = 1$, we run 3-fold cross-validation. The validation errors obtained on the three folds are:

| | Fold 1 | Fold 2 | Fold 3 |
|---|---|---|---|
| $\lambda = 0.1$ | 0.06 | 0.10 | 0.08 |
| $\lambda = 1$   | 0.05 | 0.07 | 0.09 |

Compute the CV risk of each value, choose the better one, and state precisely what model is delivered at the end of the process.

**Solution:** The CV risk is the average validation error over folds:

$$R_{CV}(\lambda{=}0.1) = \frac{0.06 + 0.10 + 0.08}{3} = 0.08 \qquad R_{CV}(\lambda{=}1) = \frac{0.05+0.07+0.09}{3} = 0.07$$

Choose $\lambda = 1$ (smaller CV risk). The delivered model is then obtained by **retraining on the entire training set** with $\lambda = 1$ (the per-fold models were only used to estimate the risk).

### Item 4 (4 pts)

A student proposes: "We do not need a validation set — let's train each candidate degree on the training set, evaluate all of them on the **test set**, pick the best, and report that best test error as our final performance estimate." Explain what is wrong with this procedure.

**Solution:** Selecting the degree by test-set performance makes the test set part of the model-selection (training) process: the reported number is the minimum of several random quantities, and is therefore an **optimistically biased** estimate of the generalization error — the chosen model looks better than it truly is. The test set must be used exactly once, after all training and hyperparameter decisions are final. Model selection should use a validation set or cross-validation carved out of the training data.

### Item 5 (6 pts)

For each statement, determine true or false and give a one-sentence justification:

**a.** If model A has a lower training error than model B, then A also has a lower generalization error.
**b.** For a fixed model class, adding more training data typically reduces the gap between training and generalization error.
**c.** In m-fold cross-validation, each sample is used for validation in exactly one fold.

**Solution:**

**a. False.** Lower training error may reflect overfitting (e.g., degrees 3–4 in Item 2 beat degree 2 on training but are far worse on validation).

**b. True.** With more data, a model of fixed complexity cannot memorize idiosyncrasies as easily; the empirical risk converges to the true risk, shrinking the overfitting gap.

**c. True.** The data is partitioned into $m$ disjoint folds; each fold serves as the validation set exactly once (and is part of the training set in the other $m-1$ rounds).
