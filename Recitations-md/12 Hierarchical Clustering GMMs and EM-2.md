# Hierarchical Clustering, GMMs and EM

> Source: `Recitations/12 Hierarchical Clustering GMMs and EM-2.pdf` (86 slides).

**Agenda**

- Hierarchical Clustering
- Gaussian Mixture Models
- Expectation Maximization (EM)

---

## Hierarchical Clustering — recap

- **Objective:** define a hierarchy of clusters included in one another using a **dendrogram**, with clusters corresponding to leaves of subtrees.
- Two main approaches to construction of the dendrogram:
  - **Bottom-up (agglomerative):** progressively merge pairs of clusters.
  - **Top-down (divisive):** progressively split clusters into two.
- The recitation presents the **agglomerative** approach (bottom-up).

*Figure: 5 points (1–5) enclosed in nested clusters — C = {1,2}, D = {4,5}, B = {3,4,5} (D inside B), A = all points; next to it the corresponding dendrogram: leaves 1,2 join at C; 4,5 join at D; D joins 3 at B; C and B join at the root A.*

### Agglomerative Clustering — recap

Agglomerative hierarchical clustering is an iterative procedure summarized by the following steps:

1. Compute the distance matrix of all samples.
2. Represent each data point as a singleton cluster.
3. Merge the two closest clusters based on the chosen linkage criterion.
4. Update the similarity matrix.
5. Repeat steps 2–4 until one single cluster remains.

### Linkage Measures — recap

- The **linkage criterion** determines which distance to use between **sets** of samples.
- Common linkage measures:
  - **Single linkage** — uses the **minimum** of the distances between all observations of the two sets.
  - **Complete linkage** — uses the **maximum** distances between all observations of the two sets.
  - **Ward** — minimizes the variance of the clusters being merged.
  - **Average** — uses the average of the distances of each observation of the two sets.

*Figure: two blob-shaped clusters of points; a short dashed arrow between the closest members of the two blobs is labeled "Most similar members (single linkage)", and a long dashed arrow between the farthest members is labeled "Most dissimilar members (complete linkage)".*

---

## Exercise 1 — Agglomerative clustering

**Problem.** Consider a dataset comprised of 10 samples in $\mathbb{R}^2$ depicted in the figure. Conduct agglomerative clustering on this dataset using Euclidean distances. Consider the two linkage methods:

- Single linkage
- Complete linkage

In both cases, draw the resulting dendrogram.

*Figure: scatter plot of 10 points (approximate coordinates): P1 (0.03, 0.34), P2 (0.96, 0.93), P3 (0.63, 0.62), P4 (0.61, 0.74), P5 (0.90, 0.88), P6 (0.39, 0.53), P7 (0.79, 0.79), P8 (0.74, 0.17), P9 (0.11, 0.66), P10 (0.39, 0.78).*

### Solution — Single linkage

The slides build the clustering step by step, circling the merged clusters on the scatter plot and growing the dendrogram (merge heights read off the dendrogram, approximately):

1. Merge **{P2, P5}** — the closest pair (height $\approx 0.085$).
2. Merge **{P3, P4}** (height $\approx 0.12$).
3. Merge **P7** with **{P2, P5}** (height $\approx 0.14$).
4. Merge **{P3, P4}** with **{P7, P2, P5}** (height $\approx 0.19$).
5. Merge **P10** with **{P3, P4, P7, P2, P5}** (height $\approx 0.23$).
6. Merge **P6** with the growing cluster (height $\approx 0.25$).
7. Merge **P9** with the growing cluster (height $\approx 0.30$).
8. Merge **P1** with the growing cluster (height $\approx 0.33$).
9. Finally merge **P8** with all the rest (height $\approx 0.46$) — one single cluster remains.

**Final dendrogram (single linkage)** — leaf order: P8, P1, P9, P6, P10, P3, P4, P7, P2, P5.

*Figure: the single-linkage dendrogram shows a "chaining" structure — {P2,P5} join lowest, then P7, then {P3,P4} attach, then P10, P6, P9, P1 attach one at a time at increasing heights, and P8 joins last at the very top ($\approx 0.46$).*

### Solution — Complete linkage

Step-by-step merges (heights approximate, read off the dendrogram):

1. Merge **{P2, P5}** (height $\approx 0.09$).
2. Merge **{P3, P4}** (height $\approx 0.12$).
3. Merge **P7** with **{P2, P5}** (height $\approx 0.23$).
4. Merge **{P10, P6}** (height $\approx 0.25$).
5. Merge **{P10, P6}** with **{P3, P4}** (height $\approx 0.31$).
6. Merge **{P1, P9}** (height $\approx 0.33$).
7. Merge **{P1, P9}** with **{P10, P6, P3, P4}** (height $\approx 0.71$).
8. Merge **P8** with **{P7, P2, P5}** (height $\approx 0.80$).
9. Final merge of the two remaining clusters (height $\approx 1.1$).

**Final dendrogram (complete linkage)** — leaf order: P3, P4, P6, P10, P1, P9, P8, P7, P2, P5.

*Figure: the complete-linkage dendrogram is much more balanced — a left subtree {{P3,P4},{P6,P10}} joined with {P1,P9} at $\approx 0.71$, and a right subtree where P8 joins {P7,{P2,P5}} at $\approx 0.80$; the two subtrees join at the root at height $\approx 1.1$.*

### Comparing the two dendrograms

*Figure: the two dendrograms side by side, with the position of **P8** circled in each.*

- Under **single linkage**, P8 remains a singleton until the very last merge (chaining effect; it is the farthest from any single nearest neighbor).
- Under **complete linkage**, P8 is absorbed into the right cluster {P7, P2, P5} before the final merge, and the tree is more balanced with larger merge heights.

---

## Exercise 2 — Agglomerative clustering 2

**Problem.** Consider the following dataset of 10 samples in 2D:

$$\{(1,2),\ (4,8),\ (3,9),\ (7,3),\ (4,3),\ (2,4),\ (5,2),\ (3,5),\ (2,5),\ (6,6)\}$$

Execute agglomerative clustering on this dataset using **Manhattan distance ($L_1$)** and the **single linkage** criterion. Do this by computing the $10\times 10$ distance matrix over this dataset and updating it throughout the iterations of the algorithm.

The points are indexed $0$–$9$:

| Point | $X_1$ | $X_2$ |
|---|---|---|
| 0 | 1 | 2 |
| 1 | 4 | 8 |
| 2 | 3 | 9 |
| 3 | 7 | 3 |
| 4 | 4 | 3 |
| 5 | 2 | 4 |
| 6 | 5 | 2 |
| 7 | 3 | 5 |
| 8 | 2 | 5 |
| 9 | 6 | 6 |

### Step 0 — Compute the distance matrix ($L_1$, lower triangle)

| Point | Dist 0 | Dist 1 | Dist 2 | Dist 3 | Dist 4 | Dist 5 | Dist 6 | Dist 7 | Dist 8 | Dist 9 |
|---|---|---|---|---|---|---|---|---|---|---|
| **0** | | | | | | | | | | |
| **1** | 9 | | | | | | | | | |
| **2** | 9 | 2 | | | | | | | | |
| **3** | 7 | 8 | 10 | | | | | | | |
| **4** | 4 | 5 | 7 | 3 | | | | | | |
| **5** | 3 | 6 | 6 | 6 | 3 | | | | | |
| **6** | 4 | 7 | 9 | 3 | 2 | 5 | | | | |
| **7** | 5 | 4 | 4 | 6 | 3 | 2 | 5 | | | |
| **8** | 4 | 5 | 5 | 7 | 4 | 1 | 6 | 1 | | |
| **9** | 9 | 4 | 6 | 4 | 5 | 6 | 5 | 4 | 5 | |

### Step 1 — Identify the closest pair and merge

The minimum distance is $1$, attained by $d(8,5)=1$ and $d(8,7)=1$ (both circled in the slide). Merge **{5, 8}** into one cluster. Because of **single linkage**, the distance from {5,8} to every other point is the **minimum** of the two rows/columns of 5 and 8:

$$d(\{5,8\}, j) = \min\big(d(5,j),\, d(8,j)\big)$$

New row for cluster **{5,8}**: Dist 0 = 3, Dist 1 = 5, Dist 2 = 5, Dist 3 = 6, Dist 4 = 3, Dist 6 = 5, Dist 7 = **1**, Dist 9 = 5.

*Partial dendrogram: 5 and 8 joined.*

### Step 2 — Merge 7 into {5,8}

Closest pair now: $d(\{5,8\}, 7) = 1$ (circled). Merge into **{7,5,8}**, taking column-wise minima of rows {5,8} and 7:

New row for **{7,5,8}**: Dist 0 = 3, Dist 1 = 4, Dist 2 = 4, Dist 3 = 6, Dist 4 = 3, Dist 6 = 5, Dist 9 = 4.

*Partial dendrogram: 7, 5, 8 joined under one node.*

### Step 3 — Merge {1,2}

Next minimum: $d(2,1) = 2$ (circled). Merge **{1,2}**.

New row for **{1,2}**: Dist 0 = 9, Dist 3 = 8, Dist 4 = 5, Dist {7,5,8} = 4, Dist 6 = 7, Dist 9 = 4.

### Step 4 — Merge {4,6}

Next minimum: $d(6,4) = 2$ (circled). Merge **{4,6}**.

New row for **{4,6}**: Dist 0 = 4, Dist {1,2} = 5, Dist 3 = 3, Dist {7,5,8} = 3, Dist 9 = 5.

### Step 5 — Merge 0 with {7,5,8}

Next minimum: $d(\{7,5,8\}, 0) = 3$ (circled). Merge into **{0,7,5,8}**.

New row for **{0,7,5,8}**: Dist {1,2} = 4, Dist 3 = 6, Dist {4,6} = 3, Dist 9 = 4.

### Step 6 — Merge {4,6} with {0,7,5,8}

Next minimum: $d(\{0,7,5,8\}, \{4,6\}) = 3$ (circled). Merge into **{4,6,0,7,5,8}**.

New row for **{4,6,0,7,5,8}**: Dist {1,2} = 4, Dist 3 = 3, Dist 9 = 4.

### Step 7 — Merge 3 into the big cluster

Next minimum: $d(\{4,6,0,7,5,8\}, 3) = 3$ (circled). Merge into **{3,4,6,0,7,5,8}**.

New row for **{3,4,6,0,7,5,8}**: Dist {1,2} = 4, Dist 9 = 4.

### Step 8 — Merge {1,2} with the big cluster

Next minimum: $d(\{3,4,6,0,7,5,8\}, \{1,2\}) = 4$ (circled). Merge into **{1,2,3,4,6,0,7,5,8}**.

Remaining distance: Dist 9 = 4.

### Step 9 — Merge 9; final dendrogram

Last merge at distance $4$ (circled): **{9}** joins everything — one single cluster remains.

**The final dendrogram** (leaf order: 9, 1, 2, 3, 4, 6, 0, 7, 5, 8):

```
merge heights (L1 distance):
1:  {5,8},  then {7}+{5,8}
2:  {1,2},  {4,6}
3:  {0}+{7,5,8},  {4,6}+{0,7,5,8},  {3}+{4,6,0,7,5,8}
4:  {1,2}+{3,4,6,0,7,5,8},  then {9}+ all
```

*Figure: the final dendrogram — {5,8} joined with 7 at the bottom; 0 joins them, then {4,6} and 3 attach at height 3; {1,2} (joined at height 2) attaches at height 4; 9 joins last at the root (height 4).*

---

# Gaussian Mixture Models (GMMs)

## Gaussian Mixture Model (GMM) — recap

- A **Gaussian mixture model (GMM)** is a common probabilistic model used for modeling **multi-modal multi-dimensional data** ($x \in \mathbb{R}^d$).
- It consists of a mixture of $k$ different multi-dimensional normal distributions (Gaussians).
- **Model parameters:** $\{\pi_j, \mu_j, \Sigma_j\}_{j=1}^{k}$
  - $\pi_j \ge 0$ — probability of selecting the $j$-th Gaussian $\left(\sum_j^k \pi_j = 1\right)$
  - $\mu_j \in \mathbb{R}^d$, $\Sigma_j \in \mathbb{R}^{d\times d}$ — mean and covariance matrix of the $j$-th Gaussian
- **Probability density function** for data sample $x \in \mathbb{R}^d$:

$$
f_X\left(x \,\middle|\, \{\pi_j,\mu_j,\Sigma_j\}_{j=1}^{k}\right)
= \sum_{j=1}^{k} \pi_j\, \mathcal{N}(x;\, \mu_j, \Sigma_j)
= \sum_{j=1}^{k} \pi_j\, \frac{1}{\sqrt{(2\pi)^d |\Sigma_j|}}\, e^{-\frac{1}{2}(x-\mu_j)^\top \Sigma_j^{-1}(x-\mu_j)}
$$

*Figures: (left) a mixture of $k=4$ 1D Gaussians — scatter of the GMM probability values with components (Mu=0, Sigma=1), (Mu=10, Sigma=3), (Mu=25, Sigma=2), (Mu=30, Sigma=1); (right) a mixture of $k=3$ 2D Gaussians — contour plot of the mixture density, the three component covariance ellipses (red/green/blue), and a 3D surface plot with three peaks.*

## Exercise 2 — GMMs (from exam)

**Problem.** Consider the two GMMs parameterized as follows:

- **GMM1:** $\pi = \begin{bmatrix}0.4\\0.3\\0.3\end{bmatrix}\quad \mu = \begin{bmatrix}10\\20\\25\end{bmatrix}\quad \sigma = \begin{bmatrix}4\\2\\2\end{bmatrix}$
- **GMM2:** $\pi = \begin{bmatrix}0.3\\0.3\\0.4\end{bmatrix}\quad \mu = \begin{bmatrix}10\\20\\25\end{bmatrix}\quad \sigma = \begin{bmatrix}3\\2\\1\end{bmatrix}$

Two of the three plots (A, B, C) describe the probability density functions (PDFs) of these two GMMs. The third plot does not correspond to any of them. Specify which plot matches each of the two GMMs.

*Figure: three 1D density plots, each with three modes near $x=10, 20, 25$: **A** — broad bump at 10 (peak $\approx 0.04$), medium peak at 20 ($\approx 0.06$), tall narrow peak at 25 ($\approx 0.16$); **B** — large peak at 10 ($\approx 0.09$), two equally tall narrow peaks at 20 and 25 ($\approx 0.07$); **C** — broad bump at 10 ($\approx 0.04$), two similar overlapping peaks at 20 and 25 ($\approx 0.06$).*

### Solution

- The 3 Gaussians in the GMMs in A–C have the **same means** ($\mu = 10, 20, 25$; dashed vertical lines in the plots).
- They differ in the **mixture weights** ($\pi$) and **standard deviation** ($\sigma$):
  - The standard deviation determines the **"width"** of the Gaussian.
  - The mixture weight determines the **"volume"** of the Gaussian.

**GMM2:**

- We have $\sigma_1 > \sigma_2 > \sigma_3$.
- This is consistent with **Figure A** (widths decrease from left to right).
- In Figures B & C we have $\sigma_2 = \sigma_3$.
- So, GMM2 matches Figure A; the weights $\pi$ appear consistent with Figure A. *(The slide's text here reads "GMM1 matches Figure A", but the bullet discusses GMM2 and the deck's final answer assigns Figure A to GMM2.)*

**GMM1:**

- We have $\sigma_2 = \sigma_3 = 2$.
- In Figure B, the density of the two right Gaussians appears to drop to near 0 at $22.5$, which is inconsistent with the Gaussian density at $\mu \pm 1.25\sigma$.
- **Figure C** matches better with $\sigma_2 = \sigma_3 = 2$.
- Also, in Figure B, $\pi_1$ is much larger than $1.33\pi_2 = 1.33\pi_3$.

**Answer:**

- **GMM1: Figure C**
- **GMM2: Figure A**
- (Figure B corresponds to neither.)

---

# Expectation Maximization (EM)

## General Framework for EM — recap

**Model and notations:**

- Observed data: $X$
- Parameters: $\theta$
- Unobserved (hidden) variables: $Y$ (like cluster/class labels)

The likelihood when $Y$ is observed has a **"simple form"** and can be maximized using an MLE formula (or simple procedure):

$$
\tilde{L}(\theta, Y; X) = P_{XY}(X, Y \mid \theta)
\qquad ; \qquad
\theta^* \leftarrow MLE(X, Y) := \arg\max_\theta \tilde{L}(\theta, Y; X)
$$

However, the **true data likelihood** involves summing over all possible assignments to the hidden variables $Y$, and so it does **not** have a simple form:

$$
L(\theta; X) = P_X(X \mid \theta) = \sum_y P_{XY}(X, Y = y \mid \theta) = \sum_y \tilde{L}(\theta, Y = y; X)
$$

The **EM algorithm** allows us to maximize $L(\theta; X)$ using the MLE formula for $\tilde{L}(\theta, Y; X)$.

## The two-coin model

The model considers two coins: **A** and **B**.

**Model parameters:** $\theta = (w_A, w_B, p_A, p_B)$

- Probability coin A falls on "Heads": $p_A$
- Probability coin B falls on "Heads": $p_B$
- The coin selection probabilities: $w_A, w_B$ (where $w_A + w_B = 1$)

**Sampling process** (repeated $n$ times):

1. Select a coin with prob $(w_A, w_B)$.
2. Toss the coin 10 times and record results.

**Data:**

- Observed data: $X = \{x_i\}_{i=1}^{n}$, where $x_i$ consists of the results of 10 coin tosses.
- Hidden variables: $Y = \{y_i\}_{i=1}^{n}$, where $y_i$ is the coin identity (A/B).

*Figure: the example data was generated with params $w_A = 0.6,\ w_B = 0.4,\ p_A = 0.8,\ p_B = 0.5$. Eight rows of 10 tosses are shown, each with a hidden coin label (A = orange, B = green):*

| $i$ | hidden $y_i$ | observed $x_i$ | $\mathrm{H}(x_i)$ |
|---|---|---|---|
| 1 | A | HHHHTHHHHH | 9 |
| 2 | A | THHHHHHHTH | 8 |
| 3 | A | HHHHHHHTHH | 9 |
| 4 | B | HHTHTTHHTT | 5 |
| 5 | A | HHTHHHHHTH | 8 |
| 6 | B | HTTHTHHHTT | 5 |
| 7 | B | HTTHTHHHHT | 6 |
| 8 | A | HTHHTHHHHT | 7 |

### Complete data likelihood

The **complete data likelihood** (with $\mathrm{H}(x_i)$ = number of Heads in $x_i$):

$$
\tilde{L}(\theta, Y; X) = P_{XY}(X, Y \mid \theta)
= \prod_{i=1}^{n} P_{XY}(x_i, y_i \mid \theta)
= \prod_{i=1}^{n} w_{y_i}\, p_{y_i}^{\mathrm{H}(x_i)} \left(1 - p_{y_i}\right)^{10 - \mathrm{H}(x_i)}
$$

### MLEs (assuming that $X, Y$ are observed)

$$
w_A^* \leftarrow \frac{|\{i \mid y_i = A\}|}{n}
\quad ; \quad
w_B^* \leftarrow \frac{|\{i \mid y_i = B\}|}{n}
$$

$$
p_A^* \leftarrow \frac{\sum_{i \mid y_i = A} \mathrm{H}(x_i)}{10\,|\{i \mid y_i = A\}|}
\quad ; \quad
p_B^* \leftarrow \frac{\sum_{i \mid y_i = B} \mathrm{H}(x_i)}{10\,|\{i \mid y_i = B\}|}
$$

### Sufficient statistics

The MLEs are computed based on these **four sufficient statistics** extracted from the complete data $(X, Y)$:

$$
S_1(X,Y) = |\{i \mid y_i = A\}| \quad ; \quad S_2(X,Y) = |\{i \mid y_i = B\}|
$$

$$
S_3(X,Y) = \sum_{i \mid y_i = A} \mathrm{H}(x_i) \quad ; \quad S_4(X,Y) = \sum_{i \mid y_i = B} \mathrm{H}(x_i)
$$

MLEs in terms of the sufficient statistics:

$$
w_A^* \leftarrow \frac{S_1(X,Y)}{n} \ ;\ w_B^* \leftarrow \frac{S_2(X,Y)}{n} \ ;\
p_A^* \leftarrow \frac{S_3(X,Y)}{10\, S_1(X,Y)} \ ;\ p_B^* \leftarrow \frac{S_4(X,Y)}{10\, S_2(X,Y)}
$$

## General setting for EM — reminder

(Stated for the two-coin model, where the observed $x_i$ can equivalently be taken as the num of "Heads" out of 10, so $S_3(X,Y) = \sum_{i\mid y_i=A} x_i$, $S_4(X,Y) = \sum_{i\mid y_i=B} x_i$.)

- **Complete data likelihood** has a "simple form" and can be maximized using an MLE formula (or simple procedure) applied to sufficient statistics:

$$
\tilde{L}(\theta, Y; X) = P_{XY}(X, Y \mid \theta)
\quad ; \quad
\theta^* \leftarrow MLE\big(S(X,Y)\big) := \arg\max_\theta \tilde{L}(\theta, Y; X)
$$

- However, the **true data likelihood** involves summing over all possible assignments to the hidden variables $Y$, and so it does not have a simple form:

$$
L(\theta; X) = P_X(X \mid \theta) = \sum_y P_{XY}(X, Y = y \mid \theta) = \sum_y \tilde{L}(\theta, Y = y; X)
$$

- The **EM algorithm** allows maximization of $L(\theta; X)$ via iterative updates to $\theta$ based on the $MLE()$ procedure applied to **expected values of the sufficient statistics** $S(X, Y)$.

## EM algorithm for the two-coin model

**Initialize:** set initial (random) values for model parameters $\theta = (w_A, w_B, p_A, p_B)$.

**Iterate until convergence** of likelihood $L(\theta; X)$ or parameter values $\theta$:

**1. Compute responsibilities.** Use current parameter values to compute posterior probabilities for all possible assignments of the hidden variables. In the two-coin model this requires computing:

$$
r(i, A) = p(y_i = A \mid x_i, \theta) \quad ; \quad r(i, B) = p(y_i = B \mid x_i, \theta)
$$

This is done by computing joint probabilities and normalizing:

$$
P_{XY}(x_i, y_i = A \mid \theta) = w_A\, p_A^{\mathrm{H}(x_i)} (1 - p_A)^{10 - \mathrm{H}(x_i)}
$$

$$
P_{XY}(x_i, y_i = B \mid \theta) = w_B\, p_B^{\mathrm{H}(x_i)} (1 - p_B)^{10 - \mathrm{H}(x_i)}
$$

$$
P_X(x_i \mid \theta) = P_{XY}(x_i, y_i = A \mid \theta) + P_{XY}(x_i, y_i = B \mid \theta)
$$

$$
r(i, A) = \frac{P_{XY}(x_i, y_i = A \mid \theta)}{P_X(x_i \mid \theta)}
\quad ; \quad
r(i, B) = \frac{P_{XY}(x_i, y_i = B \mid \theta)}{P_X(x_i \mid \theta)}
$$

**2. [E-Step]** Use responsibilities to compute **expected sufficient statistics** $\mathbb{E}_{Y|X,\theta}[S_1(X,Y)],\ \mathbb{E}_{Y|X,\theta}[S_2(X,Y)],\ \mathbb{E}_{Y|X,\theta}[S_3(X,Y)],\ \mathbb{E}_{Y|X,\theta}[S_4(X,Y)]$:

$$
\mathbb{E}_{Y|X,\theta}\big[S_1(X,Y)\big] = \mathbb{E}_{Y|X,\theta}\big[|\{i \mid y_i = A\}|\big] = \sum_{i=1}^{n} r(i, A)
$$

$$
\mathbb{E}_{Y|X,\theta}\big[S_2(X,Y)\big] = \mathbb{E}_{Y|X,\theta}\big[|\{i \mid y_i = B\}|\big] = \sum_{i=1}^{n} r(i, B)
$$

$$
\mathbb{E}_{Y|X,\theta}\big[S_3(X,Y)\big] = \mathbb{E}_{Y|X,\theta}\Big[\textstyle\sum_{i \mid y_i = A} \mathrm{H}(x_i)\Big] = \sum_{i=1}^{n} r(i, A)\, \mathrm{H}(x_i)
$$

$$
\mathbb{E}_{Y|X,\theta}\big[S_4(X,Y)\big] = \mathbb{E}_{Y|X,\theta}\Big[\textstyle\sum_{i \mid y_i = B} \mathrm{H}(x_i)\Big] = \sum_{i=1}^{n} r(i, B)\, \mathrm{H}(x_i)
$$

**3. [M-Step]** Use the expected sufficient statistics to update the parameters based on the MLE procedure for $\tilde{L}(\theta, Y; X)$:

$$
w_A^* \leftarrow \frac{\mathbb{E}[S_1(X,Y)]}{n} = \frac{\sum_{i=1}^{n} r(i,A)}{n}
$$

$$
w_B^* \leftarrow \frac{\mathbb{E}[S_2(X,Y)]}{n} = \frac{\sum_{i=1}^{n} r(i,B)}{n} = 1 - w_A^*
$$

$$
p_A^* \leftarrow \frac{\mathbb{E}[S_3(X,Y)]}{10\, \mathbb{E}[S_1(X,Y)]} = \frac{\sum_{i=1}^{n} r(i,A)\, \mathrm{H}(x_i)}{10 \sum_{i=1}^{n} r(i,A)}
$$

$$
p_B^* \leftarrow \frac{\mathbb{E}[S_4(X,Y)]}{10\, \mathbb{E}[S_2(X,Y)]} = \frac{\sum_{i=1}^{n} r(i,B)\, \mathrm{H}(x_i)}{10 \sum_{i=1}^{n} r(i,B)}
$$

## Example of EM execution

Data: the $n = 8$ toss sequences above, with head counts

$$
\mathrm{H}(x_1)=9,\ \mathrm{H}(x_2)=8,\ \mathrm{H}(x_3)=9,\ \mathrm{H}(x_4)=5,\ \mathrm{H}(x_5)=8,\ \mathrm{H}(x_6)=5,\ \mathrm{H}(x_7)=6,\ \mathrm{H}(x_8)=7
$$

**Set initial parameter values:**

- $w_A = w_B = 0.5$
- $p_A = 0.6$
- $p_B = 0.5$

### Responsibilities for $i = 1$

$$
P_{XY}(x_1, y_1 = A \mid \theta) = w_A\, p_A^{9}(1 - p_A)^{1} = 0.5 \cdot 0.004 = 0.002
$$

$$
P_{XY}(x_1, y_1 = B \mid \theta) = w_B\, p_B^{9}(1 - p_B)^{1} = 0.5 \cdot 0.001 = 0.0005
$$

$$
P_X(x_1 \mid \theta) = 0.002 + 0.0005 = 0.0025
$$

$$
r(1, A) = \frac{0.002}{0.0025} = 0.8 \quad ; \quad r(1, B) = \frac{0.0005}{0.0025} = 0.2
$$

### Responsibilities for $i = 2$

$$
P_{XY}(x_2, y_2 = A \mid \theta) = w_A\, p_A^{8}(1 - p_A)^{2} = 0.00134
$$

$$
P_{XY}(x_2, y_2 = B \mid \theta) = w_B\, p_B^{8}(1 - p_B)^{2} = 0.0005
$$

$$
P_X(x_2 \mid \theta) = 0.00134 + 0.0005 = 0.00184
$$

$$
r(2, A) = \frac{0.00134}{0.00184} = 0.73 \quad ; \quad r(2, B) = \frac{0.00049}{0.00184} = 0.27
$$

### Responsibilities for $i = 3, 5$

Note that $x_3 = x_1$ and $x_5 = x_2$ (same head counts), so
$r(3,A) = 0.8,\ r(3,B) = 0.2$ and $r(5,A) = 0.73,\ r(5,B) = 0.27$.

### Responsibilities for $i = 4, 6$

$$
P_{XY}(x_i, y_i = A \mid \theta) = w_A\, p_A^{5}(1 - p_A)^{5} = 0.0004
$$

$$
P_{XY}(x_i, y_i = B \mid \theta) = w_B\, p_B^{5}(1 - p_B)^{5} = 0.0005
$$

$$
P_X(x_i \mid \theta) = 0.0004 + 0.0005 = 0.0009
$$

$$
r(4, A) = \frac{0.0004}{0.0009} = 0.45 \quad ; \quad r(4, B) = \frac{0.0005}{0.0009} = 0.55
$$

(and identically for $i = 6$.)

### Responsibilities for $i = 7, 8$

Same idea . . . giving $r(7,A) = 0.55,\ r(7,B) = 0.45$ and $r(8,A) = 0.64,\ r(8,B) = 0.36$.

### Full responsibilities table

| $i$ | $\mathrm{H}(x_i)$ | $r(i,A)$ | $r(i,B)$ |
|---|---|---|---|
| 1 | 9 | 0.8 | 0.2 |
| 2 | 8 | 0.73 | 0.27 |
| 3 | 9 | 0.8 | 0.2 |
| 4 | 5 | 0.45 | 0.55 |
| 5 | 8 | 0.73 | 0.27 |
| 6 | 5 | 0.45 | 0.55 |
| 7 | 6 | 0.55 | 0.45 |
| 8 | 7 | 0.64 | 0.36 |

### Parameter updates (M-step)

$$
w_A^* \leftarrow \frac{\mathbb{E}[S_1(X,Y)]}{n} = \frac{\sum_{i=1}^{n} r(i,A)}{n} = \frac{5.15}{8} = 0.64
$$

$$
w_B^* \leftarrow \frac{\mathbb{E}[S_2(X,Y)]}{n} = \frac{\sum_{i=1}^{n} r(i,B)}{n} = \frac{2.85}{8} = 0.36
$$

$$
p_A^* \leftarrow \frac{\mathbb{E}[S_3(X,Y)]}{10\,\mathbb{E}[S_1(X,Y)]} = \frac{\sum_{i=1}^{n} r(i,A)\,\mathrm{H}(x_i)}{10 \sum_{i=1}^{n} r(i,A)} = \frac{38.4}{51.5} = 0.745
$$

$$
p_B^* \leftarrow \frac{\mathbb{E}[S_4(X,Y)]}{10\,\mathbb{E}[S_2(X,Y)]} = \frac{\sum_{i=1}^{n} r(i,B)\,\mathrm{H}(x_i)}{10 \sum_{i=1}^{n} r(i,B)} = \frac{18.5}{28.5} = 0.65
$$

**New parameter values:** $w_A = 0.64,\ w_B = 0.36,\ p_A = 0.745,\ p_B = 0.65$ — **and so on…** (repeat the E/M steps until convergence).

## An alternative MAP-based approach

- An alternative approach to parameter updates can be to assign each hidden variable ($y_i$) with its **MAP value**, and then update parameters based on this assignment.
- **This is not an EM algorithm**, and is a similar approach to that taken by **K-means** when applied for learning parameters of a GMM.

### Assign $y_i$ with its MAP value for $i = 1 \dots 8$

Using the responsibilities computed above (with $w_A = w_B = 0.5$, $p_A = 0.6$, $p_B = 0.5$), each $y_i$ takes the label with the larger responsibility (highlighted in the slide):

$$
y_1 = A,\ y_2 = A,\ y_3 = A,\ y_4 = B,\ y_5 = A,\ y_6 = B,\ y_7 = A,\ y_8 = A
$$

Parameter updates can now be done based on **actual sufficient statistics** computed using the MAP assignments to hidden variables $Y$: $S_1(X,Y);\ S_2(X,Y);\ S_3(X,Y);\ S_4(X,Y)$.

### Parameter updates (MAP-based)

$$
w_A^* \leftarrow \frac{S_1(X,Y)}{n} = \frac{|\{i \mid y_i = A\}|}{n} = \frac{6}{8} = 0.75
$$

$$
w_B^* \leftarrow \frac{S_2(X,Y)}{n} = \frac{|\{i \mid y_i = B\}|}{n} = \frac{2}{8} = 0.25
$$

$$
p_A^* \leftarrow \frac{S_3(X,Y)}{10\, S_1(X,Y)} = \frac{\sum_{i \mid y_i = A} \mathrm{H}(x_i)}{10\,|\{i \mid y_i = A\}|} = \frac{47}{60} = 0.78
$$

$$
p_B^* \leftarrow \frac{S_4(X,Y)}{10\, S_2(X,Y)} = \frac{\sum_{i \mid y_i = B} \mathrm{H}(x_i)}{10\,|\{i \mid y_i = B\}|} = \frac{10}{20} = 0.50
$$

**Compare with EM** (same initial parameters): EM gave $w_A^* = 0.64,\ w_B^* = 0.36,\ p_A^* = 0.745,\ p_B^* = 0.65$, while the MAP-based update gives $w_A^* = 0.75,\ w_B^* = 0.25,\ p_A^* = 0.78,\ p_B^* = 0.50$.

## EM vs. MAP-based updates

| EM update | MAP-based update |
|---|---|
| Compute **posterior probabilities** for possible assignments of the hidden variables $Y$ (responsibilities) | Compute **MAP assignment** of the hidden variables $Y$ |
| Compute **expected sufficient statistics** $\mathbb{E}[S(X,Y)]$ using posterior probabilities | Compute **sufficient statistics** $S(X,Y)$ based on the MAP assignment |
| Update params by plugging exp. suff. statistics in the MLE equation for $\tilde{L}(\theta,Y;X)$: $\theta \leftarrow MLE(\mathbb{E}[S(X,Y)])$ | Update params by plugging suff. stats in the MLE equation for $\tilde{L}(\theta,Y;X)$: $\theta \leftarrow MLE(S(X,Y))$ |
| Guarantees increase of **true data likelihood** $L(\theta; X)$ | Guarantees increase of **complete data likelihood** $\tilde{L}(\theta, Y; X)$ (and **not** true data likelihood $L(\theta; X)$) |

## EM for GMMs — recap

- **Step 1: Expectation (E-step)**
  - Compute responsibilities $r(i,j)$ representing the contribution of sample $x_i$ to the $j$-th Gaussian.
  - Use responsibilities to compute expected sufficient statistics.
- **Step 2: Maximization (M-step)**
  - Update parameters $\{\pi_j, \mu_j, \Sigma_j\}_{j=1}^{k}$ using these expected sufficient statistics.

## EM for GMMs — responsibilities and parameter updates

**Responsibilities:**

$$
r(i, j) = \frac{\pi_j\, \mathcal{N}(x_i \mid \mu_j, \Sigma_j)}{\sum_{l=1}^{k} \pi_l\, \mathcal{N}(x_i \mid \mu_l, \Sigma_l)}
$$

**Mixture frequencies:**

$$
\pi_j \leftarrow \frac{1}{n}\, \mathbb{E}\big[|\{i \mid y_i = j\}|\big] = \frac{1}{n} \sum_{i=1}^{n} r(i, j)
$$

**Mean:**

$$
\mu_j \leftarrow \frac{\mathbb{E}\big[\sum_{i \mid y_i = j} x_i\big]}{\mathbb{E}\big[|\{i \mid y_i = j\}|\big]} = \frac{\sum_{i=1}^{n} r(i,j)\, x_i}{\sum_{i=1}^{n} r(i,j)}
$$

**Covariance matrix:**

$$
\Sigma_j \leftarrow \frac{\sum_{i=1}^{n} r(i,j)\, (x_i - \mu_j)(x_i - \mu_j)^\top}{\sum_{i=1}^{n} r(i,j)}
$$

## Running example

*Figure (slide 84): EM applied to the 1D GMM with $k=4$ from the recap. Left plot — the true "GMM probability" with components (Mu=0.00, Sigma=1.00), (Mu=10.00, Sigma=3.00), (Mu=25.00, Sigma=2.00), (Mu=30.00, Sigma=1.00). Right plot — the model learned by "Expectation Maximization - GMM": (Mu=-0.16, Sigma=1.04), (Mu=9.85, Sigma=3.02), (Mu=25.90, Sigma=2.82), (Mu=30.04, Sigma=0.90) — very close to the true parameters.*

*Figure (slide 85): additionally shows the "Log likelihood over iteration" curve — the log likelihood rises steeply from about $-1780$ to about $-1300$ within the first ~10 iterations, plateaus, climbs slightly again around iterations ~40–60, and converges (monotonically non-decreasing) by ~60–80 iterations.*

---

*Final slide: Questions?*
