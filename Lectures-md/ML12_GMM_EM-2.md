# The Gaussian Mixture Model and Expectation Maximization

> Source: `ML12_GMM_EM-2.pdf` — CS3141: Machine Learning from Data (2026), Prof. Ilan Gronau & Dr. Alon Kipnis.

*Title slide figure: a bimodal 2D density shown as a single contour plot alongside the three colored Gaussian components (red, green, blue ellipses) that mix to produce it — illustrating that a complex density can be built from simple Gaussians.*

**Overview:**
- The Gaussian mixture model
- GMMs and generalized K-means
- Expectation Maximization (EM)

---

## Motivation: Modeling Old Faithful

- Old Faithful is one of the most famous geysers in the world, located in Yellowstone National Park, Wyoming.
- The Washburn–Langford–Doane Expedition that studied this region in 1870 called it "Old Faithful" because it had predictable eruptions every 50–100 minutes that lasted 2–5 minutes.
- We wish to model its behavior by learning the **joint distribution** of eruption duration and wait time.
- This is challenging because this distribution appears to be **bimodal**.
- Most naturally occurring datasets are **multi-modal** and multi-dimensional.

*Figure: scatter plot of "Time since last eruption (min)" vs. "Eruption duration (min)" for Old Faithful — the points form two distinct clouds (short-duration/short-wait and long-duration/long-wait), showing the bimodal structure.*

## Multi-modal Data

- In multi-modal data, the data distribution has **multiple peaks**.
- Cannot be adequately modeled using simple distributions (such as the normal distribution).
- **Can** be modeled as **mixtures** of simpler distributions (e.g. normal).

*Figure: a 3D surface plot of a multi-peaked 2D density and its corresponding contour plot with the marginal densities on the sides — each marginal is itself multi-peaked, so no single Gaussian fits.*

---

## The Gaussian Mixture Model (GMM)

- A **Gaussian mixture model (GMM)** is a common probabilistic model used for modeling multi-modal multi-dimensional data ($x \in \mathbb{R}^d$).
- It consists of a mixture of $k$ different multi-dimensional normal distributions (Gaussians).

**Generative process** — a sample from the model is generated via a 2-step process:
1. Sample a mixture component $j \in \{1 \dots k\}$ according to a categorical distribution with probability vector $\pi \in \mathbb{R}^k$.
2. Sample from the $j$-th Gaussian according to $\mathcal{N}(\mu_j, \Sigma_j)$.

**Model parameters:** $\left\{\pi_j, \mu_j, \Sigma_j\right\}_{j=1}^{k}$
- $\pi_j \ge 0$ — probability of selecting the $j$-th Gaussian $\left(\sum_j^k \pi_j = 1\right)$
- $\mu_j \in \mathbb{R}^d$, $\Sigma_j \in \mathbb{R}^{d \times d}$ — mean and covariance matrix of the $j$-th Gaussian

**Probability density function** for data sample $x \in \mathbb{R}^d$:

$$
f_X\left(x \,\middle|\, \{\pi_j, \mu_j, \Sigma_j\}_{j=1}^k\right)
= \sum_{j=1}^{k} \pi_j \,\mathcal{N}\!\left(x;\, \mu_j, \Sigma_j\right)
= \sum_{j=1}^{k} \pi_j \frac{1}{\sqrt{(2\pi)^d |\Sigma_j|}}\, e^{-\frac{1}{2}(x-\mu_j)^\top \Sigma_j^{-1} (x-\mu_j)}
$$

### GMM Example

Example of a 2D GMM with $k = 3$ components (e.g. component 1 has $\pi_1 = 0.28$ with mean $\mu_1$).

*Figure: left — the three component Gaussians as red/green/blue contour ellipses (with $\mu_1$ and $\pi_1 = 0.28$ marked on the red one); middle — the contour plot of the resulting mixture density $f_X$; right — the same $f_X$ as a 3D surface with multiple peaks. Illustrates how weighted Gaussians combine into one multi-modal density.*

## GMM Likelihood

For data $D = \{x_i\}_{i=1}^n,\; x_i \in \mathbb{R}^d$:

$$
L\left(\{\pi_j, \mu_j, \Sigma_j\}_{j=1}^k;\, D\right)
= f_{X_1,\dots,X_n}\!\left(D \,\middle|\, \{\pi_j, \mu_j, \Sigma_j\}_{j=1}^k\right)
= \prod_{i=1}^{n} f_X\!\left(x_i \,\middle|\, \{\pi_j, \mu_j, \Sigma_j\}_{j=1}^k\right)
$$

$$
= \prod_{i=1}^{n} \sum_{j=1}^{k} \pi_j \frac{1}{\sqrt{(2\pi)^d |\Sigma_j|}}\, e^{-\frac{1}{2}(x_i-\mu_j)^\top \Sigma_j^{-1} (x_i-\mu_j)}
$$

## Maximum Likelihood for GMMs

- Maximizing this likelihood function (or its log) **cannot be done analytically**.
- The likelihood function typically has **multiple local maxima**.
- There are gradient-based approaches for solving this problem.
- We will see an alternative iterative optimization technique, called **Expectation-Maximization (EM)**, for maximizing likelihood.
- EM is the most popular and effective algorithm for finding the MLE in GMMs (and other probabilistic models with "hidden variables").
- Before introducing the EM algorithm, we'll see a simpler approach based on **clustering**.

---

## GMMs and Generalized K-Means

### Clustering and Mixture Models

- Data: $D = \{x_i\}_{i=1}^n \subset \mathbb{R}^d$ (no labels).
- Output: a complete partition of $\{1, \dots, n\}$ into disjoint subsets $C_1, \dots, C_k$.
- The output can also be seen as labels $\{y_i\}_{i=1}^n$ where $y_i \in \{1, \dots, k\}$.
- We can view the label $y_i$ as the **mixture component** from which sample $x_i$ was generated under some mixture model.
- Thus, clustering algorithms can be used to learn a mixture model.
- We'll see that **K-means learns a uniform isotropic GMM** (although it does not quite maximize the likelihood).

*Figure: an unlabeled black point cloud (left) is turned by clustering into colored clusters (right) — clustering assigns each point a mixture-component label.*

### The Uniform Isotropic GMM

A very simple kind of GMM with $k$ components:
- **Uniform** frequencies for all components: $\pi_j = \frac{1}{k}$
- Features are independent and have identical variance in all components (**isotropic**): $\Sigma_j = \sigma^2 I_d$

This is called a **uniform isotropic GMM**.

*Figure: three spherical (circular-contour) Gaussian clusters of equal shape and weight, and the corresponding raw sample cloud — the clusters differ only in their means.*

**Probability density function** for data sample $x \in \mathbb{R}^d$:

$$
f_X\!\left(x \,\middle|\, \{\mu_j\}_{j=1}^k, \sigma^2\right)
= \sum_{j=1}^{k} \frac{1}{k}\, \mathcal{N}\!\left(x;\, \mu_j, \Sigma_j = \sigma^2 I_d\right)
= \sum_{j=1}^{k} \frac{1}{k\sqrt{(2\pi)^d |\sigma^2 I_d|}}\, e^{-\frac{1}{2}(x-\mu_j)^\top \left(\sigma^2 I_d\right)^{-1} (x-\mu_j)}
$$

$$
= \frac{1}{k\sqrt{(2\pi\sigma^2)^d}} \sum_{j=1}^{k} e^{-\frac{\left\|x-\mu_j\right\|^2}{2\sigma^2}}
$$

**Likelihood** in the uniform isotropic GMM:

$$
L\left(\{\mu_j\}_{j=1}^k, \sigma^2;\, D\right)
= k^{-n} \left(2\pi\sigma^2\right)^{-\frac{nd}{2}} \prod_{i=1}^{n} \sum_{j=1}^{k} e^{-\frac{\left\|x_i-\mu_j\right\|^2}{2\sigma^2}}
$$

### Labels as Parameters

- The likelihood above is **difficult to maximize** (product of sums).
- A simpler expression is obtained by considering the mixture components (cluster labels) $\{y_i\}_{i=1}^n$ as additional **"parameters"**:

$$
\tilde{L}\left(\{\mu_j\}_{j=1}^k, \sigma^2, \{y_i\}_{i=1}^n;\, D\right)
= f_X\!\left(D, \{y_i\}_{i=1}^n \,\middle|\, \{\mu_j\}_{j=1}^k, \sigma^2\right)
= k^{-n} \left(2\pi\sigma^2\right)^{-\frac{nd}{2}} \prod_{i=1}^{n} e^{-\frac{\left\|x_i-\mu_{y_i}\right\|^2}{2\sigma^2}}
$$

- Sample $x_i$ is compared to the mean of component $j = y_i$.
- By considering the cluster assignments ($y_i$) as additional "parameters", $\tilde{L}$ becomes a **product of terms** and we can consider its log.

**Log-likelihood** with labels as parameters:

$$
\begin{aligned}
\tilde{\ell}\left(\{\mu_j\}_{j=1}^k, \sigma^2, \{y_i\}_{i=1}^n;\, D\right)
&= \log\left[f_X\!\left(D, \{y_i\}_{i=1}^n \,\middle|\, \{\mu_j\}_{j=1}^k, \sigma^2\right)\right] \\
&= \log\left[k^{-n}\left(2\pi\sigma^2\right)^{-\frac{nd}{2}} \prod_{i=1}^{n} e^{-\frac{\left\|x_i-\mu_{y_i}\right\|^2}{2\sigma^2}}\right] \\
&= \log\left[k^{-n}\left(2\pi\sigma^2\right)^{-\frac{nd}{2}}\right] - \frac{1}{2\sigma^2}\sum_{i=1}^{n}\left\|x_i - \mu_{y_i}\right\|^2 \\
&= \log\left[k^{-n}\left(2\pi\sigma^2\right)^{-\frac{nd}{2}}\right] - \frac{1}{2\sigma^2}\sum_{j=1}^{k}\sum_{i \mid y_i = j}\left\|x_i - \mu_j\right\|^2
\end{aligned}
$$

### Labels as Parameters and WCSS

Recall the **within-cluster sum of squares**:

$$
\mathrm{WCSS}\left(D;\, \{\mu_j\}_{j=1}^k, \{y_i\}_{i=1}^n\right) := \sum_{j=1}^{k}\;\sum_{i \mid y_i = j} \left\|x_i - \mu_j\right\|^2
$$

so the log-likelihood becomes:

$$
\tilde{\ell}\left(\{\mu_j\}_{j=1}^k, \sigma^2, \{y_i\}_{i=1}^n;\, D\right)
= \log\left[k^{-n}\left(2\pi\sigma^2\right)^{-\frac{nd}{2}}\right] - \frac{1}{2\sigma^2}\,\mathrm{WCSS}\left(D;\, \{\mu_j\}_{j=1}^k, \{y_i\}_{i=1}^n\right)
$$

- So $\tilde{\ell}$ can be **maximized by minimizing the WCSS** and then setting the variance parameter $\sigma^2$ accordingly. *(Exercise: what's the MLE for $\sigma^2$?)*
- WCSS is minimized using the iterative updates of **K-means**:
  - For each $i = 1 \dots n$, set $\;y_i \leftarrow j^* = \underset{j}{\operatorname{argmin}}\left\{\left\|x_i - \mu_j\right\|^2\right\}$
  - For each $j = 1 \dots k$, set $\;\mu_j \leftarrow \frac{1}{\left|\{i \mid y_i = j\}\right|}\sum_{i \mid y_i = j} x_i$
- Recall that we need to consider **several initializations** of the centroids $\{\mu_j\}_{j=1}^k$ to find a global minimum of the WCSS.

### K-Means and GMMs

- Given data $D = \{x_i\}_{i=1}^n \subset \mathbb{R}^d$, we execute the K-means algorithm (from multiple initial centroids) and then set $\sigma^2$ appropriately.
- This gives us $\{\mu_j\}_{j=1}^k, \sigma^2, \{y_i\}_{i=1}^n$ that maximize $\tilde{L}$:

$$
\tilde{L}\left(\{\mu_j\}_{j=1}^k, \sigma^2, \{y_i\}_{i=1}^n;\, D\right) = k^{-n}\left(2\pi\sigma^2\right)^{-\frac{nd}{2}} \prod_{i=1}^{n} e^{-\frac{\left\|x_i-\mu_{y_i}\right\|^2}{2\sigma^2}}
$$

- This produces **good estimates** of the GMM model parameters $\{\mu_j\}_{j=1}^k, \sigma^2$, but **not necessarily ones that maximize the likelihood**:

$$
L\left(\{\mu_j\}_{j=1}^k, \sigma^2;\, D\right) = k^{-n}\left(2\pi\sigma^2\right)^{-\frac{nd}{2}} \prod_{i=1}^{n} \sum_{j=1}^{k} e^{-\frac{\left\|x_i-\mu_j\right\|^2}{2\sigma^2}}
$$

- Maximizing this requires the **Expectation-Maximization (EM)** approach (seen below).

### Back to Old Faithful

- Executing the K-means algorithm on the Old Faithful data (with $k = 2$) produces good estimates of the means of the two clusters/modes.
- A **generalized version of K-means** can be used to also find covariance matrices $\{\Sigma_j\}_{j=1}^k$ and mixture coefficients $\{\pi_j\}_{j=1}^k$.

*Figure: the Old Faithful scatter plot with the two K-means centroids marked — $\mu_1$ (red cross) in the long-duration/long-wait cloud and $\mu_2$ (blue cross) in the short-duration/short-wait cloud.*

### Generalized K-Means

A generalized version of K-means for estimating parameters and cluster labels in a **general GMM**:

1. Initialize parameters $\{\pi_j, \mu_j, \Sigma_j\}_{j=1}^k$ (randomly).
2. **Repeat** (until cluster labels $\{y_i\}_{i=1}^n$ are not updated):
   - For each $i = 1 \dots n$, execute **Bayesian classification** for $x_i$:

$$
y_i \leftarrow j^* = \underset{j}{\operatorname{argmax}}\left\{\pi_j\, \mathcal{N}\!\left(x_i \middle| \mu_j, \Sigma_j\right)\right\}
= \underset{j}{\operatorname{argmax}}\left\{\frac{\pi_j}{\sqrt{(2\pi)^p |\Sigma_j|}}\, e^{-\frac{1}{2}(x_i-\mu_j)^\top \Sigma_j^{-1}(x_i-\mu_j)}\right\}
$$

   - For each $j = 1 \dots k$, compute **MLEs** for parameters $\pi_j, \mu_j, \Sigma_j$:

$$
C_j := \{i \mid y_i = j\}\;;\quad
\pi_j \leftarrow \frac{|C_j|}{n}\;;\quad
\mu_j \leftarrow \frac{1}{|C_j|}\sum_{i \in C_j} x_i\;;\quad
\Sigma_j \leftarrow \frac{1}{|C_j|}\sum_{i \in C_j} (x_i - \mu_j)(x_i - \mu_j)^\top \;\text{(see Lecture 9)}
$$

- This algorithm finds **"elliptical clusters" of different weights**, while the standard K-means algorithm finds spherical clusters with uniform weights.
- It maximizes per-iteration $\tilde{L}\left(\{\pi_j, \mu_j, \Sigma_j\}_{j=1}^k, \{y_i\}_{i=1}^n;\, D\right)$, but **not** $L\left(\{\pi_j, \mu_j, \Sigma_j\}_{j=1}^k;\, D\right)$.

---

## Expectation Maximization (EM)

### K-Means — revisited

The K-means update:
- For each $i = 1 \dots n$, set

$$
y_i \leftarrow j^* = \underset{j}{\operatorname{argmax}}\left\{\mathcal{N}\!\left(x_i \middle| \mu_j, \Sigma = I_d\right)\right\}
= \underset{j}{\operatorname{argmin}}\left\{\left\|x_i - \mu_j\right\|^2\right\}
$$

- For each $j = 1 \dots k$, set $\;\mu_j \leftarrow \frac{1}{\left|\{i \mid y_i = j\}\right|}\sum_{i \mid y_i = j} x_i$

Observations:
- Each iteration updates the parameters $\{\mu_j\}_{j=1}^k$ based on the **most probable** cluster assignment $\{y_i\}_{i=1}^n$ (given current parameter values).
- An alternative approach is to consider **all possible cluster assignments**, weighted based on their **posterior probabilities**.
- This produces a "smoother" update and is also **guaranteed to increase the data likelihood** $L\left(\{\mu_j\}_{j=1}^k;\, D\right)$ in every iteration (proof not shown here).

### The Posterior-based Update

- For each $i = 1 \dots n$ and $j = 1 \dots k$, compute the **responsibility** of cluster $j$ to sample $x_i$:

$$
r(i,j) \leftarrow \frac{1}{R(i)}\, \mathcal{N}\!\left(x_i \middle| \mu_j, \Sigma = I_d\right)
\;;\qquad
R(i) = \sum_{l=1}^{k} \mathcal{N}\!\left(x_i \middle| \mu_l, \Sigma = I_d\right)
$$

  Note that $r(i,j) = p\left(y_i = j \,\middle|\, x_i, \{\mu_j\}_{j=1}^k\right)$.

- For each $j = 1 \dots k$, compute the **total responsibility** of cluster $j$ ($n_j$) and update $\mu_j$:

$$
n_j = \sum_{i=1}^{n} r(i,j)
\;;\qquad
\mu_j \leftarrow \frac{1}{n_j}\sum_{i=1}^{n} r(i,j)\, x_i
$$

  Note that $\sum_{j=1}^{k} n_j = n$.

**Why "Expectation-Maximization":**
- Parameters are updated by applying the likelihood **maximization** formula on the **expected** values of $n_j = \left|\{i \mid y_i = j\}\right|$ and $\sum_{i \mid y_i = j} x_i$.
- This type of algorithm is generally called an **expectation maximization (EM)** algorithm.
- **Fuzzy K-means** is a related/similar algorithm.

### EM Algorithm for GMMs

1. Initialize parameters $\{\pi_j, \mu_j, \Sigma_j\}_{j=1}^k$ (randomly).
2. **Update** (until convergence of parameters / log-likelihood):
   - Compute **responsibilities** for each $i = 1 \dots n$, $j = 1 \dots k$:

$$
r(i,j) \leftarrow \frac{1}{R(i)}\, \pi_j\, \mathcal{N}\!\left(x_i \middle| \mu_j, \Sigma_j\right)
\;;\qquad
R(i) = \sum_{l=1}^{k} \pi_l\, \mathcal{N}\!\left(x_i \middle| \mu_l, \Sigma_l\right)
$$

   - **Update parameters** for each $j = 1 \dots k$:

$$
n_j = \sum_{i=1}^{n} r(i,j)
\;;\quad
\pi_j \leftarrow \frac{n_j}{n}
\;;\quad
\mu_j \leftarrow \frac{1}{n_j}\sum_{i=1}^{n} r(i,j)\, x_i
\;;\quad
\Sigma_j \leftarrow \frac{1}{n_j}\sum_{i=1}^{n} r(i,j)\, (x_i - \mu_j)(x_i - \mu_j)^\top
$$

3. After the algorithm has converged, we can also assign each sample $x_i$ to a cluster using **Bayesian classification**.

### EM on Old Faithful Data

*Figure: the Old Faithful data (Delay vs. Duration) during an EM run — points are colored by their current responsibilities (yellow vs. red/orange) and the two fitted Gaussian components are drawn as shaded ellipses, showing EM converging to the two modes. (Source: https://en.wikipedia.org/wiki/Expectation-maximization_algorithm)*

### General Framework for EM

**Model and notations:**
- Observed data: $X$
- Parameters: $\theta$
- Unobserved (hidden) variables: $Y$ (captures class/cluster labels or other unobserved semantic info)

**Complete-data likelihood.** The likelihood when $Y$ is observed often has "simple form", which leads to efficient optimization:

$$
\tilde{L}(\theta, Y;\, X) = P_{XY}(X, Y \mid \theta)
$$

$$
\theta^* \leftarrow \mathrm{MLE}(X, Y) := \underset{\theta}{\operatorname{argmax}}\left\{\tilde{L}(\theta, Y;\, X)\right\}
$$

**True likelihood.** It can be expressed as:

$$
L(\theta;\, X) = P_X(X \mid \theta) = \sum_{y} P_{XY}(X, Y = y \mid \theta) = \sum_{y} \tilde{L}(\theta, Y = y;\, X)
$$

It doesn't have a simple form and is typically **hard to maximize**.

**Sufficient statistics.** In many cases, the procedure $\mathrm{MLE}(X, Y)$ involves extracting **sufficient statistics** from the complete data, $S(X, Y)$:

$$
\mathrm{MLE}(X, Y) = \mathrm{MLE}\big(S(X, Y)\big)
$$

For example, sufficient statistics in GMMs:

$$
n_j = \left|\{i \mid y_i = j\}\right|\;,\quad \sum_{i \mid y_i = j} x_i\;,\quad \sum_{i \mid y_i = j} (x_i - \mu_j)(x_i - \mu_j)^\top\;,\;\dots
$$

**The EM algorithm (general form):**
1. Set initial (random) values for model parameters: $\theta$.
2. Iterate until convergence:
   - Use current parameter values ($\theta$) to compute **posterior probabilities** for all assignments of the hidden variables: $\left\{p(Y = y \mid X, \theta)\right\}_y$
   - Use these posterior probabilities to compute **expected sufficient statistics** (**E step**):

$$
\mathbb{E}_{Y \mid X, \theta}\left[S(X, Y)\right] = \sum_{y} p(Y = y \mid X, \theta)\; S(X, Y = y)
$$

   - Use expected sufficient statistics to **update parameters** based on the MLE procedure for $\tilde{L}(\theta, Y;\, X)$ (**M step**):

$$
\theta \leftarrow \mathrm{MLE}\left(\mathbb{E}_{Y \mid X, \theta}\left[S(X, Y)\right]\right)
$$

- This update procedure is **guaranteed to increase the data likelihood** $L(\theta;\, X)$ (proof not shown).

### Properties of EM

- EM is a very popular approach for parameter inference in complex probabilistic models (that involve hidden variables).
- Guarantees convergence to a **local maximum** of the **true data likelihood** function. (+)
- **No need to set a learning rate** parameter (like in gradient descent). (+)
- Convergence could sometimes be **slow** and there could be **multiple local maxima**. (−)
- An alternative version that sets hidden variables to their **most probable posterior assignment** (like what we do in generalized K-means) tends to make larger update steps, but it does **not** guarantee an increase in the true data likelihood.

---

## GMMs — Summary

- Gaussian mixture models (GMMs) are very useful in modeling multi-modal high dimensional data.
- Their likelihood is complex, so it cannot be easily maximized with a simple MLE formula/procedure.
- There is a simple iterative EM algorithm for GMMs.
- Interesting connections to Bayesian classification and Clustering (in particular, K-means).
