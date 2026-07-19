# Machine Learning from Data — Mock Exam 3 (Practice) — with Solutions

**Style-matched to the Spring 2025 exams (A/B/C)** · **Time limit:** 3 hours
**Instructions:** Answer 4 out of 5 questions (25 points each). Only the formula sheet, a calculator, and a dictionary may be used. Prove or explain all your answers.

> *This practice exam covers course topics that the three real 2025 exams did not: learning-rate/convergence analysis of gradient descent, One-vs-All multi-class classification with precision/recall/F1 and a PR curve, multivariate Gaussian MLE and Gaussian (full-Bayes) classification, EM for a real Gaussian mixture, and weighted K-means.*

---

## Question 1: Gradient Descent and the Learning Rate (25 points)

This question considers minimizing the one-dimensional function

$$f(\theta) = 2\theta^2 - 8\theta + 3$$

using gradient descent: $\theta_{t+1} = \theta_t - \eta f'(\theta_t)$.

### Item 1 (4 pts)

Find the minimizer of $f$ analytically. Explain why the point you found is a global minimum.

**Solution:** $f'(\theta) = 4\theta - 8 = 0 \Rightarrow \theta^* = 2$ (with $f(2) = 8 - 16 + 3 = -5$). Since $f''(\theta) = 4 > 0$ everywhere, $f$ is convex, so the unique stationary point is the global minimum.

### Item 2 (5 pts)

Execute two iterations of gradient descent starting from $\theta_0 = 0$ with learning rate $\eta = 0.1$. Show all computations.

**Solution:**

- $\theta_1 = \theta_0 - 0.1\cdot f'(0) = 0 - 0.1\cdot(-8) = 0.8$
- $\theta_2 = 0.8 - 0.1\cdot f'(0.8) = 0.8 - 0.1\cdot(4\cdot 0.8 - 8) = 0.8 - 0.1\cdot(-4.8) = 1.28$

The iterates approach $\theta^* = 2$ from below.

### Item 3 (4 pts)

Now run gradient descent from $\theta_0 = 10$ with $\eta = 0.25$. Compute $\theta_1$ and $\theta_2$, and explain the phenomenon you observe.

**Solution:** $\theta_1 = 10 - 0.25\cdot(4\cdot 10 - 8) = 10 - 0.25\cdot 32 = 2$. Then $f'(2) = 0$, so $\theta_2 = 2$ and the algorithm stays at the minimum. Explanation: the update can be written $\theta_{t+1} = (1-4\eta)\theta_t + 8\eta$; with $\eta = 0.25$ the contraction factor is $1 - 4\eta = 0$, so the entire error is eliminated in a single step — GD jumps exactly to the minimum from **any** starting point.

### Item 4 (7 pts)

**a.** Show that the gradient-descent iterates satisfy $\theta_{t+1} - 2 = (1 - 4\eta)(\theta_t - 2)$.
**b.** Derive the exact range of learning rates $\eta$ for which gradient descent converges to $\theta^*$ from any initialization.
**c.** Describe the behavior of the algorithm for $\eta = 0.5$ and for $\eta > 0.5$.

**Solution:**

**a.** $\theta_{t+1} = \theta_t - \eta(4\theta_t - 8) = (1-4\eta)\theta_t + 8\eta$. Subtracting 2:

$$\theta_{t+1} - 2 = (1-4\eta)\theta_t + 8\eta - 2 = (1-4\eta)\theta_t - 2(1 - 4\eta) = (1-4\eta)(\theta_t - 2)$$

**b.** By induction, $\theta_t - 2 = (1-4\eta)^t(\theta_0 - 2)$. This converges to 0 for every $\theta_0$ iff $|1 - 4\eta| < 1$, i.e.

$$0 < \eta < \frac{1}{2}$$

**c.** For $\eta = 0.5$: $\theta_{t+1} - 2 = -(\theta_t - 2)$, so the iterates oscillate forever between $\theta_0$ and $4 - \theta_0$ (no convergence, no divergence). For $\eta > 0.5$: $|1-4\eta| > 1$, the error grows geometrically — the algorithm **diverges**.

### Item 5 (5 pts)

The following gradient-descent implementation contains several errors. Find at least three errors, specify the erroneous statements, and propose fixes.

```python
def gradient_descent(grad_f, theta0, eta, num_steps, eps=1e-6):
    theta = theta0                       # 1
    for step in range(num_steps):        # 2
        g = grad_f(theta)                # 3
        theta = theta - eta + g          # 4
        if np.abs(theta) < eps:          # 5
            break                        # 6
    return step                          # 7
```

**Solution:**

- **Line 4:** the update mixes operators: `theta = theta - eta + g` should be `theta = theta - eta * g`.
- **Line 5:** the stopping criterion tests the **parameter** instead of the gradient: `if np.abs(theta) < eps` should be `if np.abs(g) < eps` (we stop when the gradient is near zero, i.e., near a stationary point — not when $\theta$ is near 0).
- **Line 7:** the function returns the loop counter: `return step` should be `return theta`.

---

## Question 2: Multi-Class Classification and Evaluation Metrics (25 points)

A zoo trains a classifier to distinguish three classes: cat, dog, rabbit.

### Item 1 (3 pts)

Describe the **One-vs-All (OvA)** scheme for multi-class classification with linear classifiers: what is trained, and how is a test sample classified?

**Solution:** For each class $j$ we train one binary linear classifier (e.g., logistic regression) with score function $s_j(x) = w_j^\top x$, using the class-$j$ samples as positives and **all other samples** as negatives. A test sample is assigned to the class whose classifier is most confident: $\hat{y}(x) = \arg\max_j s_j(x)$.

### Item 2 (6 pts)

The three trained score functions produce the following scores on a test set of 6 samples:

| $i$ | True label | $s_{cat}$ | $s_{dog}$ | $s_{rabbit}$ |
|-----|-----------|-----------|-----------|--------------|
| 1 | cat    | 2.1  | 0.5  | −1.0 |
| 2 | cat    | 1.5  | 1.8  | 0.0  |
| 3 | dog    | 0.2  | 1.1  | 0.4  |
| 4 | dog    | −0.5 | 0.3  | 0.1  |
| 5 | rabbit | 0.7  | 0.6  | 0.9  |
| 6 | rabbit | 1.2  | −0.2 | 0.8  |

Determine the predicted label of each sample and build the confusion matrix (rows = true class, columns = predicted class).

**Solution:** Predictions (argmax of each row): 1 → cat ✓, 2 → dog ✗, 3 → dog ✓, 4 → dog ✓, 5 → rabbit ✓, 6 → cat ✗.

| True \ Predicted | cat | dog | rabbit |
|---|---|---|---|
| **cat**    | 1 | 1 | 0 |
| **dog**    | 0 | 2 | 0 |
| **rabbit** | 1 | 0 | 1 |

### Item 3 (4 pts)

Compute the overall accuracy, and the precision and recall of the classes cat and dog. Recall: $\text{Precision}_j = \frac{TP_j}{TP_j + FP_j}$, $\text{Recall}_j = \frac{TP_j}{TP_j + FN_j}$.

**Solution:** Accuracy $= \frac{1+2+1}{6} = \frac{4}{6} = \frac{2}{3}$.

- **cat:** $TP = 1$; predicted-cat total $= 2$ (samples 1, 6) → Precision $= \frac12$; true-cat total $= 2$ → Recall $= \frac12$.
- **dog:** $TP = 2$; predicted-dog total $= 3$ (samples 2, 3, 4) → Precision $= \frac23$; true-dog total $= 2$ → Recall $= 1$.

### Item 4 (4 pts)

Compute the F1 score of the cat class and of the dog class. In what situations is F1 (or precision/recall) preferable to accuracy?

**Solution:** $F1 = \frac{2\cdot P\cdot R}{P + R}$.

- cat: $F1 = \frac{2\cdot\frac12\cdot\frac12}{\frac12+\frac12} = \frac12$.
- dog: $F1 = \frac{2\cdot\frac23\cdot 1}{\frac23 + 1} = \frac{4/3}{5/3} = \frac45 = 0.8$.

F1 is preferable when classes are **imbalanced** or when the positive class is what matters: with 99% negatives, a classifier that always says "negative" achieves 99% accuracy but recall 0 — accuracy hides the failure, while precision/recall/F1 expose it.

### Item 5 (8 pts)

For the binary sub-problem "cat vs. rest", the model outputs the following probabilities $P(\text{cat}\mid x)$: samples 1–6 receive $0.9,\ 0.6,\ 0.3,\ 0.1,\ 0.5,\ 0.7$ respectively (true cats: samples 1, 2). Compute the **precision–recall curve**: for each threshold $t \in \{0.1, 0.2, \dots, 1.0\}$ (predict "cat" iff $P \ge t$), compute precision and recall, and describe the curve. Is precision monotone in the threshold?

**Solution:**

| $t$ | Predicted positive | TP | FP | Precision | Recall |
|-----|---------------------|----|----|-----------|--------|
| 0.1 | 1, 2, 3, 4, 5, 6 | 2 | 4 | $1/3$ | 1 |
| 0.2 | 1, 2, 3, 5, 6 | 2 | 3 | $2/5$ | 1 |
| 0.3 | 1, 2, 3, 5, 6 | 2 | 3 | $2/5$ | 1 |
| 0.4 | 1, 2, 5, 6 | 2 | 2 | $1/2$ | 1 |
| 0.5 | 1, 2, 5, 6 | 2 | 2 | $1/2$ | 1 |
| 0.6 | 1, 2, 6 | 2 | 1 | $2/3$ | 1 |
| 0.7 | 1, 6 | 1 | 1 | $1/2$ | $1/2$ |
| 0.8 | 1 | 1 | 0 | $1$ | $1/2$ |
| 0.9 | 1 | 1 | 0 | $1$ | $1/2$ |
| 1.0 | — | 0 | 0 | (undefined; convention 1) | 0 |

*The PR curve plots recall on the x-axis vs. precision on the y-axis: it starts at (1, 1/3) for the lowest threshold, climbs to (1, 2/3) at $t = 0.6$, drops to (1/2, 1/2) at $t = 0.7$, and reaches (1/2, 1) at $t = 0.8$.*

Precision is **not monotone** in the threshold: raising the threshold from 0.6 to 0.7 drops precision from $2/3$ to $1/2$ (a true positive left the predicted set while a false positive — sample 6 at 0.7 — remained). Recall, in contrast, is always non-increasing as the threshold rises.

---

## Question 3: Multivariate Gaussians and Bayesian Classification (25 points)

A researcher classifies flowers into two species using two continuous features. The training samples:

- **Class A:** $(1,1),\ (3,1),\ (1,3),\ (3,3)$
- **Class B:** $(5,5),\ (7,5),\ (5,7),\ (7,7)$

The model: full-Bayes (GDA-style) classification with a multivariate Gaussian class-conditional $p(x\mid y{=}c) = \mathcal{N}(x; \mu_c, \Sigma_c)$ per class, and class priors $\pi_c$.

### Item 1 (5 pts)

Write the maximum-likelihood estimators of $\mu_c$ and $\Sigma_c$, and compute $\hat{\mu}_A$, $\hat{\mu}_B$ and the priors from the data.

**Solution:** The MLEs are the per-class empirical mean and covariance:

$$\hat{\mu}_c = \frac{1}{n_c}\sum_{i: y_i = c} x^{(i)} \qquad \hat{\Sigma}_c = \frac{1}{n_c}\sum_{i: y_i = c}(x^{(i)} - \hat{\mu}_c)(x^{(i)} - \hat{\mu}_c)^\top$$

Numerically: $\hat{\mu}_A = \left(\frac{1+3+1+3}{4}, \frac{1+1+3+3}{4}\right) = (2, 2)$; $\hat{\mu}_B = (6, 6)$. Priors: $\pi_A = \pi_B = \frac{4}{8} = 0.5$.

### Item 2 (6 pts)

Compute $\hat{\Sigma}_A$ explicitly (show the contribution of each sample). What is $\hat{\Sigma}_B$?

**Solution:** The centered class-A samples are $(-1,-1), (1,-1), (-1,1), (1,1)$. Their outer products:

$$\begin{bmatrix}1&1\\1&1\end{bmatrix},\quad \begin{bmatrix}1&-1\\-1&1\end{bmatrix},\quad \begin{bmatrix}1&-1\\-1&1\end{bmatrix},\quad \begin{bmatrix}1&1\\1&1\end{bmatrix}$$

Sum $= \begin{bmatrix}4&0\\0&4\end{bmatrix}$, so $\hat{\Sigma}_A = \frac14\begin{bmatrix}4&0\\0&4\end{bmatrix} = \begin{bmatrix}1&0\\0&1\end{bmatrix} = I$. The centered class-B samples are identical, so $\hat{\Sigma}_B = I$ as well.

### Item 3 (5 pts)

Show that when $\Sigma_A = \Sigma_B = I$ and $\pi_A = \pi_B$, MAP classification reduces to a **nearest-centroid** rule. Use it to classify the test point $x = (4, 4.5)$; also verify by comparing the two log-joints numerically.

**Solution:** The log-joint of class $c$ is:

$$\ln\left[\pi_c\, \mathcal{N}(x;\mu_c, I)\right] = \ln\pi_c - \ln(2\pi) - \frac{1}{2}\|x - \mu_c\|^2$$

With equal priors, the terms $\ln\pi_c$ and $\ln(2\pi)$ are identical across classes, so the MAP class is the one **minimizing $\|x - \mu_c\|^2$** — the nearest centroid. For $x = (4, 4.5)$:

$$\|x - \mu_A\|^2 = 2^2 + 2.5^2 = 10.25 \qquad \|x - \mu_B\|^2 = 2^2 + 1.5^2 = 6.25$$

$x$ is nearer to $\mu_B$ → predict **class B**. Numerically, the log-joints differ by $-\frac{10.25}{2}$ vs. $-\frac{6.25}{2}$ — class B is larger, as expected.

### Item 4 (5 pts)

Count the number of parameters of this model in the general case of $p$ features and $k$ classes: priors, means, and covariance matrices. Compare with Gaussian naïve Bayes, and evaluate both counts for $p = 10$, $k = 3$. What does the comparison imply about training-data requirements?

**Solution:**

- **Full Gaussian (GDA):** $k - 1$ free priors, $k\cdot p$ mean entries, and $k$ symmetric covariance matrices with $\frac{p(p+1)}{2}$ free entries each: total $(k-1) + kp + k\frac{p(p+1)}{2}$. For $p{=}10, k{=}3$: $2 + 30 + 3\cdot 55 = \mathbf{197}$.
- **Gaussian naïve Bayes** (diagonal covariance — feature independence given the class): $(k-1) + kp$ means $+\ kp$ variances $= 2 + 30 + 30 = \mathbf{62}$.

The full model requires estimating $O(kp^2)$ parameters — it needs far more data to estimate reliably; naïve Bayes trades expressiveness (no within-class correlations) for far fewer parameters, which is often the better bias–variance trade-off when data is scarce.

### Item 5 (4 pts)

The priors are changed to $\pi_A = 0.9$, $\pi_B = 0.1$ (the covariances remain $I$). Does the MAP classification of $x = (4, 4.5)$ change? Justify with a computation. (Use $\ln 9 \approx 2.197$.)

**Solution:** MAP prefers A iff:

$$\ln\pi_A - \frac{\|x-\mu_A\|^2}{2} > \ln\pi_B - \frac{\|x-\mu_B\|^2}{2}
\;\Longleftrightarrow\;
\ln\frac{\pi_A}{\pi_B} > \frac{\|x-\mu_A\|^2 - \|x-\mu_B\|^2}{2} = \frac{10.25 - 6.25}{2} = 2$$

Here $\ln\frac{0.9}{0.1} = \ln 9 \approx 2.197 > 2$, so the prediction **flips to class A**: the point is (slightly) closer to $\mu_B$, but the strong prior in favor of A outweighs the likelihood gap.

---

## Question 4: GMM and the EM Algorithm (25 points)

This question considers a one-dimensional Gaussian mixture model with $k = 2$ components: $p(x) = \pi_1\,\phi(x;\mu_1,\sigma_1) + \pi_2\,\phi(x;\mu_2,\sigma_2)$, fitted to the dataset:

$$x^{(1)} = 0 \quad x^{(2)} = 1 \quad x^{(3)} = 4 \quad x^{(4)} = 5$$

The parameters are initialized as: $\pi = (0.5, 0.5)$, $\mu = (0, 5)$, $\sigma = (1, 1)$.

For the computations below, use these standard normal density values ($\phi(z)$ at distance $|z|$ from the mean, $\sigma = 1$): $\phi(0) = 0.399$, $\phi(1) = 0.242$, $\phi(4) = 0.000134$, $\phi(5) = 0.0000015$.

### Item 1 (3 pts)

Write the log-likelihood of the data under the GMM, and explain why maximizing it directly (by setting derivatives to zero) is hard, unlike the single-Gaussian case.

**Solution:**

$$\ell(\pi, \mu, \sigma) = \sum_{i=1}^{4}\ln\left[\pi_1\phi(x^{(i)};\mu_1,\sigma_1) + \pi_2\phi(x^{(i)};\mu_2,\sigma_2)\right]$$

The difficulty: the logarithm is applied to a **sum** of component densities (because the component assignment of each sample is hidden), so the log does not decompose into per-parameter terms and the stationarity equations have no closed-form solution — each parameter's equation involves all others through the responsibilities. In the single-Gaussian case the log acts directly on an exponential and MLE has a closed form.

### Item 2 (6 pts)

**E-step:** compute the responsibilities $r_{ij}$ (the posterior probability that sample $i$ came from component $j$) for all four samples.

**Solution:** $r_{ij} = \frac{\pi_j\phi(x^{(i)};\mu_j,\sigma_j)}{\sum_l \pi_l\phi(x^{(i)};\mu_l,\sigma_l)}$; the factor 0.5 cancels.

- $x = 0$: $\phi$ values: comp 1 ($z=0$): 0.399; comp 2 ($z=5$): 0.0000015 → $r_{11} = \frac{0.399}{0.399 + 0.0000015} \approx 1.000$, $r_{12} \approx 0.000$.
- $x = 1$: comp 1 ($z=1$): 0.242; comp 2 ($z=4$): 0.000134 → $r_{21} = \frac{0.242}{0.242134} \approx 0.999$, $r_{22} \approx 0.001$.
- $x = 4$: symmetric to $x=1$: $r_{31} \approx 0.001$, $r_{32} \approx 0.999$.
- $x = 5$: symmetric to $x=0$: $r_{41} \approx 0.000$, $r_{42} \approx 1.000$.

### Item 3 (5 pts)

**M-step:** using the responsibilities from Item 2, update $\pi_1$, $\mu_1$, and $\mu_2$. Write the update formulas and the numeric results.

**Solution:** With $n_j = \sum_i r_{ij}$: $\;\pi_j \leftarrow \frac{n_j}{n}$, $\;\mu_j \leftarrow \frac{\sum_i r_{ij}x^{(i)}}{n_j}$.

$$n_1 = 1.000 + 0.999 + 0.001 + 0.000 = 2.0 \qquad \Rightarrow \qquad \pi_1 \leftarrow \frac{2}{4} = 0.5$$

$$\mu_1 \leftarrow \frac{1.000\cdot 0 + 0.999\cdot 1 + 0.001\cdot 4 + 0\cdot 5}{2} = \frac{1.003}{2} \approx 0.50$$

$$\mu_2 \leftarrow \frac{0\cdot 0 + 0.001\cdot 1 + 0.999\cdot 4 + 1.000\cdot 5}{2} = \frac{8.997}{2} \approx 4.50$$

The means move to the centers of the two visible pairs $\{0,1\}$ and $\{4,5\}$ after a single iteration.

### Item 4 (3 pts)

Write the M-step update for $\sigma_1^2$ and compute its numeric value (using the updated $\mu_1 \approx 0.5$).

**Solution:**

$$\sigma_1^2 \leftarrow \frac{\sum_i r_{i1}(x^{(i)} - \mu_1)^2}{n_1} = \frac{1.000\cdot(0.5)^2 + 0.999\cdot(0.5)^2 + 0.001\cdot(3.5)^2 + 0}{2} = \frac{0.25 + 0.25 + 0.012}{2} \approx 0.256$$

so $\sigma_1 \approx 0.51$ — the component tightens around its two points.

### Item 5 (4 pts)

Suppose instead we initialize with $\mu_1 = \mu_2 = 2.5$, $\sigma_1 = \sigma_2 = 1$, $\pi = (0.5, 0.5)$. What do one — and all subsequent — EM iterations produce? What practical lesson about EM initialization follows?

**Solution:** With identical components, every sample has identical numerator for both components, so all responsibilities are $r_{ij} = 0.5$. The M-step then gives: $\pi_j = 0.5$; $\mu_j = \frac{\sum 0.5\,x^{(i)}}{\sum 0.5} = \bar{x} = \frac{0+1+4+5}{4} = 2.5$ for **both** components (and equal $\sigma$'s) — the parameters do not move, and by induction every subsequent iteration stays at this symmetric fixed point. EM converges only to a stationary point, and a symmetric initialization is a (bad) stationary point: components must be initialized **differently** (e.g., random or K-means-based initialization), and it is worth running EM from several initializations and keeping the best likelihood.

### Item 6 (4 pts)

Complete the missing parts of a single EM iteration for a 1-D GMM (blanks 1–4).

```python
def em_step_1d(x, pi, mu, sigma):
    # x: length-n data vector; pi, mu, sigma: length-k parameter vectors
    n, k = len(x), len(pi)
    r = np.zeros((n, k))
    for j in range(k):
        r[:, j] = pi[j] * norm_pdf(x, mu[j], sigma[j])
    r = r / __(1)__                       # normalize responsibilities per sample
    nj = __(2)__                          # expected counts per component
    pi_new = __(3)__
    mu_new = (r.T @ x) / __(4)__
    return pi_new, mu_new, r
```

**Solution:**

1. `r.sum(axis=1, keepdims=True)`
2. `r.sum(axis=0)`
3. `nj / n`
4. `nj`

---

## Question 5: Weighted K-means (25 points)

This question considers **weighted K-means**: each sample $x^{(i)}$ carries a positive weight $w_i > 0$, and we wish to minimize the weighted within-cluster sum of squares:

$$\text{WCSS}_w = \sum_{j=1}^{k}\sum_{i \in C_j} w_i\, \|x^{(i)} - \mu_j\|^2$$

The algorithm alternates, like standard K-means, between (1) assigning every sample to its nearest centroid, and (2) updating each centroid.

### Item 1 (5 pts)

For a fixed cluster $C_j$, derive the centroid $\mu_j$ that minimizes $\sum_{i \in C_j} w_i\|x^{(i)} - \mu_j\|^2$. Show your derivation.

**Solution:** Write $g(\mu) = \sum_{i\in C_j} w_i\|x^{(i)} - \mu\|^2$ and set the gradient to zero:

$$\nabla_\mu g = -2\sum_{i\in C_j} w_i (x^{(i)} - \mu) = 0
\;\Rightarrow\;
\mu_j^* = \frac{\sum_{i\in C_j} w_i\, x^{(i)}}{\sum_{i\in C_j} w_i}$$

the **weighted mean** of the cluster. Since $g$ is a positive-definite quadratic in $\mu$ (Hessian $2\sum w_i I \succ 0$), this stationary point is the unique minimum. (With all $w_i = 1$ this recovers the standard centroid.)

### Item 2 (8 pts)

Run one iteration of weighted K-means with $k = 2$ on the one-dimensional dataset:

| $i$ | $x$ | $w$ |
|-----|-----|-----|
| 1   | 0   | 1   |
| 2   | 1   | 3   |
| 3   | 4   | 3   |
| 4   | 5   | 1   |

with initial centroids $\mu_1 = 0$, $\mu_2 = 5$. Assign the samples, compute $\text{WCSS}_w$ **before** the centroid update, update the centroids, and compute $\text{WCSS}_w$ **after** the update.

**Solution:** **Assignment** (weights do not affect which centroid is nearest): $x=0$ → $\mu_1$ (0 vs 5); $x=1$ → $\mu_1$ (1 vs 4); $x=4$ → $\mu_2$ (4 vs 1); $x=5$ → $\mu_2$. So $C_1 = \{0, 1\}$, $C_2 = \{4, 5\}$.

**WCSS$_w$ before the update:**

$$1\cdot(0-0)^2 + 3\cdot(1-0)^2 + 3\cdot(4-5)^2 + 1\cdot(5-5)^2 = 0 + 3 + 3 + 0 = 6$$

**Centroid update** (weighted means):

$$\mu_1 \leftarrow \frac{1\cdot 0 + 3\cdot 1}{1 + 3} = \frac{3}{4} = 0.75 \qquad \mu_2 \leftarrow \frac{3\cdot 4 + 1\cdot 5}{3+1} = \frac{17}{4} = 4.25$$

(The heavier samples — 1 and 4 — pull the centroids toward themselves.)

**WCSS$_w$ after the update:**

$$1\cdot(0.75)^2 + 3\cdot(0.25)^2 + 3\cdot(0.25)^2 + 1\cdot(0.75)^2 = 0.5625 + 0.1875 + 0.1875 + 0.5625 = 1.5$$

### Item 3 (4 pts)

What happens in the next iteration of the algorithm? Determine the assignments, the centroids, and the resulting $\text{WCSS}_w$.

**Solution:** With $\mu = (0.75, 4.25)$: $x = 0$ and $x = 1$ are still nearest $\mu_1$ (e.g., for $x{=}1$: $0.25$ vs $3.25$), and $x = 4, 5$ are nearest $\mu_2$. The assignments are unchanged, so the weighted means — and hence the centroids — are unchanged, and $\text{WCSS}_w$ remains $1.5$. The algorithm has **converged**.

### Item 4 (4 pts)

Prove that weighted K-means cannot increase $\text{WCSS}_w$ in any iteration (assignment step or update step).

**Solution:** **Assignment step:** each sample moves to (one of) its nearest centroid(s), so each term $w_i\|x^{(i)} - \mu_{c(i)}\|^2$ either stays the same or decreases (as $w_i > 0$ and the squared distance is minimized over the choice of centroid); the sum cannot increase. **Update step:** by Item 1, the weighted mean minimizes each cluster's weighted cost for the fixed assignment, so replacing the old centroid by the weighted mean cannot increase any cluster's contribution. Hence $\text{WCSS}_w$ is non-increasing in every step; since it is bounded below by 0 and there are finitely many assignments, the algorithm converges.

### Item 5 (4 pts)

Show that for **integer** weights, weighted K-means is equivalent to standard K-means on a modified dataset. Specify the modification and explain the equivalence for both the assignment step and the update step.

**Solution:** Replace each sample $x^{(i)}$ by $w_i$ identical copies. Then the standard K-means objective on the duplicated dataset is $\sum_j\sum_{\text{copies in } C_j}\|x - \mu_j\|^2 = \sum_j\sum_{i\in C_j} w_i\|x^{(i)} - \mu_j\|^2 = \text{WCSS}_w$. In the assignment step, all copies of a point have the same nearest centroid, so they move together — exactly like the single weighted point. In the update step, the mean over the duplicated cluster counts each $x^{(i)}$ exactly $w_i$ times:

$$\frac{\sum_{i\in C_j} w_i x^{(i)}}{\sum_{i\in C_j} w_i}$$

which is precisely the weighted-mean update of Item 1. Hence the two algorithms perform identical steps.
