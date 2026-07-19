# ML11 — Confidence Intervals, Clustering

> Merged file — contains the following decks in order: `ML11a_Confidence-2` `ML11b_Clustering-3`

---

# Confidence in Parametric Estimation

> Source: `ML11a_Confidence-2.pdf` — CS3141: Machine Learning from Data (2026), Prof. Ilan Gronau & Dr. Alon Kipnis (18 slides).

## Parametric Estimation – Recap

- Parametric estimation assumes the data is sampled from some probability distribution $P_{X|\theta}$ where $\theta$ is unknown.
- Data: $D = \{x^{(i)}\}_{i=1}^{n} \subset \mathbb{R}^p$.
- The MLE $\hat{\theta}$ is expected to be close to the true value $\theta$.
- **But how close is it?** This is what we assess using a **confidence interval (CI)**.

*Figure: pipeline diagram — the distribution $P_{X|\theta}$ is sampled to produce the dataset $D$, from which the MLE $\hat{\theta}$ is computed; below it, a number line shows the MLE $\hat{\theta}$ as a point with a "CI for $\theta$" bracket around it.*

## Confidence Interval (CI)

- The MLE $\hat{\theta}$ can be viewed as a **random variable** that depends on the generating distribution $P_{X|\theta}$ and the size of the dataset ($n$).
- By characterizing the probability distribution of $\hat{\theta}$ (given $\theta, n$), we compute an interval around $\hat{\theta}$ that contains $\theta$ with some high probability $1-\alpha$ (e.g., $\alpha = 5\% \Rightarrow 1-\alpha = 95\%$).

*Figure: same sampling pipeline, now with a "95% CI for $\theta$" bracket centered on the MLE $\hat{\theta}$ on the number line.*

## CI for Normal Mean Estimation

**Setting:** assume each data instance in $D = \{x_1, \dots, x_n\} \subset \mathbb{R}$ is sampled **independently** from the same **normal distribution** $\mathcal{N}(\mu, \sigma^2)$.

- The MLE of the normal mean is $\hat{\mu} = \bar{x} = \frac{1}{n}\sum_{i=1}^{n} x_i$.
- The MLE $\hat{\mu}$ is a random variable whose distribution depends on $\mu, \sigma^2, n$.
- We will show that $\hat{\mu} \sim \mathcal{N}\left(\mu, \frac{1}{n}\sigma^2\right)$.

*Figure: five scatter plots ("Experiment 1"–"Experiment 5"), each showing a sample of points $x_i$ on $[-2,2]$ with a dashed red line at that experiment's $\hat{\mu}$; below, a number line marks the five $\hat{\mu}$ values from experiments 1–5 — illustrating that $\hat{\mu}$ varies from sample to sample, i.e., it is a random variable.*

### Distribution of the MLE $\hat{\mu}$

**Claim:** $\hat{\mu} = \frac{1}{n}\sum_{i=1}^{n} x_i \;\sim\; \mathcal{N}\left(\mu, \frac{1}{n}\sigma^2\right)$

**Proof:** we use the following two properties of normal variables:

1. If $X \sim \mathcal{N}(\mu, \sigma^2)$ and $a$ is a scalar constant, then
$$aX \sim \mathcal{N}(a\mu,\; a^2\sigma^2)$$
2. If $X_1 \sim \mathcal{N}(\mu_1, \sigma_1^2)$ and $X_2 \sim \mathcal{N}(\mu_2, \sigma_2^2)$ are independent, then
$$X_1 + X_2 \sim \mathcal{N}(\mu_1 + \mu_2,\; \sigma_1^2 + \sigma_2^2)$$

- Property 2 implies: $\sum_{i=1}^{n} x_i \sim \mathcal{N}(n\mu,\; n\sigma^2)$
- Property 1 implies:
$$\hat{\mu} = \frac{1}{n}\sum_{i=1}^{n} x_i \;\sim\; \mathcal{N}\left(\frac{1}{n}n\mu,\; \frac{1}{n^2}n\sigma^2\right) = \mathcal{N}\left(\mu, \frac{1}{n}\sigma^2\right) \qquad \blacksquare$$

### Standardizing $\hat{\mu}$

The claim implies the following chain of equivalences:

$$\hat{\mu} \sim \mathcal{N}\left(\mu, \frac{1}{n}\sigma^2\right)
\;\Leftrightarrow\; \hat{\mu} - \mu \sim \mathcal{N}\left(0, \frac{1}{n}\sigma^2\right)
\;\Leftrightarrow\; \frac{\sqrt{n}(\hat{\mu} - \mu)}{\sigma} \sim \mathcal{N}(0, 1)$$

### From standardization to a computable CI

- Since $\frac{\sqrt{n}(\hat{\mu}-\mu)}{\sigma} \sim \mathcal{N}(0,1)$, we can use $\Phi$ (the CDF of $\mathcal{N}(0,1)$) to compute the $1-\alpha$ CI for $\mu$ as a function of $\hat{\mu}, n, \sigma$.
- Because we don't know $\sigma$, we use its MLE: $\hat{\sigma} = \sqrt{\frac{1}{n}\sum_{i=1}^{n}(x_i - \hat{\mu})^2}$.
- The random variable $\frac{\sqrt{n-1}(\hat{\mu}-\mu)}{\hat{\sigma}}$ follows **Student's-t distribution**.
- For large enough $n$, we approximately have: $\frac{\sqrt{n}(\hat{\mu}-\mu)}{\hat{\sigma}} \sim \mathcal{N}(0,1)$.
- Specifically,
$$\Pr\left[\frac{\sqrt{n}(\hat{\mu}-\mu)}{\hat{\sigma}} \le x\right] \xrightarrow{\;n\to\infty\;} \Pr\left[\frac{\sqrt{n}(\hat{\mu}-\mu)}{\sigma} \le x\right] = \Phi(x), \quad \forall x \in \mathbb{R}$$

### CI procedure for the normal mean

1. **Step 1 — compute MLEs:**
$$\hat{\mu} = \frac{1}{n}\sum_{i=1}^{n} x_i \qquad \hat{\sigma} = \sqrt{\frac{1}{n}\sum_{i=1}^{n}(x_i - \hat{\mu})^2}$$
2. **Step 2 — convert $\alpha$ to $z$:**
$$z = \Phi^{-1}\left(1 - \frac{\alpha}{2}\right)$$
3. **Step 3 — compute the $(1-\alpha)$ CI:**
$$\left[\hat{\mu} - \frac{\hat{\sigma}}{\sqrt{n}}z \;,\; \hat{\mu} + \frac{\hat{\sigma}}{\sqrt{n}}z\right]$$

*Figure: standard normal bell curve with the right tail beyond $z$ shaded and labeled $\frac{\alpha}{2}$ — illustrating why $z = \Phi^{-1}(1-\frac{\alpha}{2})$ leaves probability $\alpha/2$ in each tail.*

**Claim:** if $n$ is large enough, then $\mu$ belongs to the CI w.p. $1-\alpha$.

**Proof:** the probability that $\mu$ does **not** belong to the CI is:

$$\Pr\left[\mu \notin \left[\hat{\mu} - \frac{\hat{\sigma}}{\sqrt{n}}z \;,\; \hat{\mu} + \frac{\hat{\sigma}}{\sqrt{n}}z\right]\right]
= \Pr\left[|\mu - \hat{\mu}| > \frac{\hat{\sigma}}{\sqrt{n}}z\right]
= \Pr\left[\left|\frac{\sqrt{n}|\hat{\mu}-\mu|}{\hat{\sigma}}\right| > z\right]$$

Then, using the large-$n$ approximation:

$$\Pr\left[\frac{\sqrt{n}|\hat{\mu}-\mu|}{\hat{\sigma}} > z\right]
\xrightarrow{\;n\to\infty\;} \Pr\left[\frac{\sqrt{n}|\hat{\mu}-\mu|}{\sigma} > z\right]
= 2\Pr\left[\frac{\sqrt{n}(\hat{\mu}-\mu)}{\sigma} > z\right]
= 2\left(1 - \Phi(z)\right) = \alpha \qquad \blacksquare$$

### Worked example: packet rates

**Example:** suppose we recorded packet rates for $n=7$ legitimate network users:
$$D = \{5.3,\; 4.1,\; 10.2,\; 4.3,\; 2.5,\; 5.9,\; 6.2\}$$
Compute an MLE and CI for the average network rate.

1. **Compute MLEs:**
$$\hat{\mu} = \bar{x} = \tfrac{1}{7}(5.3 + 4.1 + 10.2 + 4.3 + 2.5 + 5.9 + 6.2) = 5.5$$
$$\hat{\sigma} = \sqrt{\tfrac{1}{7}\left((5.3-5.5)^2 + (4.1-5.5)^2 + \dots + (6.2-5.5)^2\right)} \approx 2.24$$
2. **Convert $\alpha = 5\%$ to $z$:** $\; z = \Phi^{-1}\left(1-\frac{\alpha}{2}\right) = \Phi^{-1}(0.975) \approx 1.96$
3. **The 95% CI for $\mu$ is:**
$$\left[\hat{\mu} - \frac{\hat{\sigma}}{\sqrt{n}}z,\; \hat{\mu} + \frac{\hat{\sigma}}{\sqrt{n}}z\right]
= \left[5.5 - \frac{2.24}{\sqrt{7}}\,1.96,\; 5.5 + \frac{2.24}{\sqrt{7}}\,1.96\right]
= [3.84\,,\, 7.16]$$

*Figure: the 7 data points plotted on a number line (roughly 2.5 to 10.2), with a dashed red line at $\hat{\mu}=5.5$ and a green bracket marking the 95% CI $[3.84, 7.16]$.*

> **Note:** $n=7$ is generally too small for the normal approximation, so the CI we found in this example is not reliable (too optimistic).

## When The Model Isn't Normal?

When the generating distribution isn't normal, we can use the **Central Limit Theorem (CLT)** to "normalize" it:

> **CLT:** Suppose $X_1, \dots, X_n$ are i.i.d random variables with $\mathbb{E}[X_i] = \mu$, $\mathbb{V}ar[X_i] = \sigma^2$, and let $\hat{\mu} = \frac{1}{n}\sum_{i=1}^{n} X_i$.
> Then as $n \to \infty$, we get:
> $$\sqrt{n}(\hat{\mu} - \mu) \to \mathcal{N}(0, \sigma^2)$$
> [adapted from the version of the CLT introduced in the 1920s by Lindeberg & Lévy]

So, if the following conditions are satisfied:

- $n$ is sufficiently large,
- the MLE of the parameter of interest, $\hat{\theta}$, can be expressed as the **average** of values extracted from i.i.d samples,

then we can use a normal distribution to compute confidence intervals for $\theta$.

## Classification Risk CI

We apply the CLT to approximate a CI for **classification risk**:

- The **risk** of a classifier $\hat{y}$ is defined as:
$$p = R(\hat{y}) = \mathbb{E}_{(x,y)\sim P_{X,Y}}\left[L(\hat{y}(x), y)\right] = \mathbb{E}_{(x,y)\sim P_{X,Y}}\left[1_{\hat{y}(x)\ne y}\right]$$
- Classification risk is typically estimated using some (test) data set:
$$\hat{p} = R(\hat{y}\,;D) = \frac{1}{n}\sum_{i=1}^{n} 1_{\hat{y}(x^{(i)}) \ne y_i}$$
- Treat $p = R(\hat{y})$ as a **parameter of interest**, and $\hat{p} = R(\hat{y}\,;D)$ as its **MLE**.
- Use the CLT to approximate the CI of $p$ around $\hat{p}$.
- Motivating example: say we observed 11 classification errors in a test set with $n = 100$ samples.
  - The empirical risk is $\frac{11}{100} = 0.11$.
  - Can we confidently say that the (true) risk is $< 15\%$?

### Applying the CLT to the empirical risk

- Each error indicator is a Bernoulli variable:
$$\mathbb{E}\left[1_{\hat{y}(x^{(i)}) \ne y_i}\right] = p \;;\qquad \mathbb{V}\mathrm{ar}\left[1_{\hat{y}(x^{(i)}) \ne y_i}\right] = p(1-p)$$
- Because $\hat{p}$ is the average of values extracted from i.i.d samples, the CLT implies that if $n$ is large enough we have:
$$\sqrt{n}(\hat{p} - p) \to \mathcal{N}\big(0,\; p(1-p)\big)$$
- We use $\hat{\sigma} = \sqrt{\hat{p}(1-\hat{p})}$ to approximate $\sqrt{p(1-p)}$ and we approximately have:
$$\frac{\sqrt{n}(\hat{p} - p)}{\hat{\sigma}} \sim \mathcal{N}(0, 1)$$

### CI procedure for classification risk

1. **Step 1 — compute empirical risk:**
$$\hat{p} = \frac{1}{n}\sum_{i=1}^{n} 1_{\hat{y}(x^{(i)}) \ne y_i} \;;\qquad \hat{\sigma} = \sqrt{\hat{p}(1-\hat{p})}$$
2. **Step 2 — convert $\alpha$ to $z$:**
$$z = \Phi^{-1}\left(1 - \frac{\alpha}{2}\right)$$
3. **Step 3 — compute the $(1-\alpha)$ CI:**
$$p \in \left[\hat{p} - \frac{\hat{\sigma}}{\sqrt{n}}z \;,\; \hat{p} + \frac{\hat{\sigma}}{\sqrt{n}}z\right]$$

### Worked example: 11 errors out of $n = 100$

**Example:** 11 classification errors in a test set with $n = 100$ samples.

1. $\hat{p} = \frac{11}{100} = 0.11$; $\;\hat{\sigma} = \sqrt{\hat{p}(1-\hat{p})} \approx 0.31$
2. $\alpha = 0.05 \Rightarrow z = \Phi^{-1}\left(1-\frac{\alpha}{2}\right) = \Phi^{-1}(0.975) \approx 1.96$
3. With probability $1-\alpha = 95\%$, we have:
$$p \in \left[\hat{p} - \frac{\hat{\sigma}}{\sqrt{n}}z \;,\; \hat{p} + \frac{\hat{\sigma}}{\sqrt{n}}z\right]
= \left[0.11 - \frac{0.31}{\sqrt{100}}\,1.96 \;,\; 0.11 + \frac{0.31}{\sqrt{100}}\,1.96\right]$$
$$= [0.11 - 0.061\,,\, 0.11 + 0.061] = [0.049\,,\, 0.171] = 0.11 \pm 0.061$$

- **Conclusion:** so we **can't** say with high confidence that $p < 15\%$.
- **Follow-up question:** what if we observed 1,100 errors in a test set with $n = 10{,}000$ samples?

---

# Clustering

*Study notes derived from the lecture deck `ML11b_Clustering-3.pdf` (CS3141: Machine Learning from Data, 2026). Instructors: Prof. Ilan Gronau, Dr. Alon Kipnis.*

This lecture covers: the clustering problem, region-growing, K-Means, and agglomerative clustering.

## Overview

- Unsupervised Learning and Clustering
- Similarity and Distance Measures
- Region-growing
- The K-Means Algorithm
- Properties of K-Means
- Selecting Number of Clusters
- Agglomerative Clustering

## Unsupervised Learning and Clustering

### Unsupervised Learning

Training data is a matrix of $n$ instances/samples (rows) by $p$ features (columns). Each row is a feature vector $x^{(i)}$ with entries $x_j^{(i)}$.

- In **unsupervised learning**, the data consists of feature vectors $x = (x_1 \dots x_p)$ **without labels** ($y$).
- We are not interested in prediction.
- Our goal is to find **interesting structure or patterns** in the data.
- Common tasks in unsupervised learning:
  - Fitting distributions
  - Clustering / grouping of samples
  - Dimensionality reduction / Visualization

*A figure shows the input data matrix passing through an "Unsupervised Learning" block; the output highlights how samples are grouped/colored — illustrating the discovery of structure without labels.*

### Clustering

- Use the features in the data to segment/separate the instances into groups called **clusters**.
- Elements within the same cluster are conceptually more **similar** to each other than to elements in other groups.
- The key factors that affect clustering:
  - How we measure similarity between samples
  - The clustering objective and algorithm
- Both factors affect the outcome (the inferred clusters).
- The method chosen for similarity measurement and clustering algorithm should be based on what we wish to achieve.

### Example — T-Shirt Sizes

- **The data:** Weight and height measurements of people in the general population.
- **Objective:** Identify the main groups of "sizes" to use for T-shirt sizes.

*Two scatter plots of weight vs. height show the same data clustered at two resolutions: the left partitions into S/M/L (3 sizes), the right into XS/S/M/L/XL (5 sizes) — illustrating that the desired number of clusters depends on the application.*

### Example — Identifying Functional Modules from Protein-Protein Interaction

- **The data:** Protein-Protein Interaction Network.
  - **Nodes** represent individual proteins.
  - **Edges** represent *interaction* between pairs of protein (e.g., physical binding, co-expression, or involvement in the same pathway).
- **Objectives:**
  - **Find protein complexes:** Groups of proteins that physically bind together to perform a specific function (e.g., the ribosome, proteasome).
  - **Find functional modules:** Sets of proteins that work together in a particular cellular process or pathway, even if they don't all physically bind at the same time.

*A network diagram shows proteins colored/shaded into overlapping functional modules (e.g., protein processing, cell wall processing, photosynthesis and carbon fixation), illustrating clustering on graph data.*

### Dataset Examples

What is the desired clustering for these data sets?

*Six example 2D datasets (well-separated blobs, elongated diagonal bands, overlapping blobs, concentric rings, two interleaving arcs/moons, and a uniform square) are shown with "possible clusterings" produced by common methods. The point: the "right" clustering depends on the data geometry, and different methods can yield different, sometimes questionable, partitions (e.g., splitting a uniform square into arbitrary regions).*

## Similarity and Distance Measures

### Similarity

- Two major challenges arise:
  - How to **measure** similarity between samples?
  - How to **evaluate** a given partitioning of the data into clusters?
- We often define **similarity** based on **discrepancy** (**distance**): the less similar two objects are, the greater is their discrepancy.

### Similarity and Discrepancy — Common Measures

| Measure | Distance / discrepancy |
|---|---|
| Euclidean norm | $\|u - v\|_2 := \sqrt{\sum_{t=1}^{d} (u_t - v_t)^2}$ |
| $L_p$ norm | $\|u - v\|_p := \left(\sum_{t=1}^{d} (u_t - v_t)^p\right)^{1/p}$ |
| Cosine | $d_{cos}(u,v) := \dfrac{1 - \cos(\theta(u,v))}{2}$, where $\cos(\theta(u,v)) := \dfrac{u^\top v}{\|u\|\,\|v\|}$ |
| Angle | $d_{angle}(u,v) := \theta(u,v)$ |

*A small diagram shows two vectors $u$ and $v$ with the angle $\theta$ between them, illustrating the cosine/angle discrepancies.*

### Distance Metrics

- A non-negative **discrepancy measure** $d$ on a set $\mathcal{X}$ (with $d : X \times X \to [0, \infty)$) is said to be a **distance metric** if it satisfies the following conditions for any $u, v, w \in \mathcal{X}$:
  - **Identity of indiscernibles:** $d(u,v) = 0 \iff u = v$
  - **Symmetry:** $d(u,v) = d(v,u)$
  - **Triangle inequality:** $d(u,v) \le d(u,w) + d(w,v)$
- The most common distance metrics used for clustering are $L_p$ norms:
$$d_{L_p}(u,v) = \|u - v\|_p := \left(\sum_{t=1}^{d}(u_t - v_t)^p\right)^{\frac{1}{p}}$$
- The $L_2$ norm, which measures **Euclidean distance**, is typically the standard metric used.

### Popular Distance Metrics and Their Unit Balls

Popular distance metrics and their unit ball ($d(0, u) = 1$) in $\mathbb{R}^2$:

- **Manhattan distance:** $d_{L_1}(u, 0) := \sum_{i=1}^{n} |u_i|$ — unit ball is a **diamond** (rotated square).
- **Euclidean distance:** $d_{L_2}(u, 0) := \left(\sum_{i=1}^{n} |u_i|^2\right)^{\frac{1}{2}}$ — unit ball is a **circle**.
- **$L_p$ distance ($p \ge 1$):** $d_{L_p}(0, u) := \left(\sum_{i=1}^{n} |u_i|^p\right)^{\frac{1}{p}}$ — unit ball is a rounded shape between the diamond and the square.
- **$L_\infty$ distance:** $d_{L_\infty}(0, u) = \max_i (|u_i|)$ — unit ball is a **square**.

### Properties of Distance Metrics

- Euclidean distance ($d_{L_2}$) has several key properties that are important to consider when using it for clustering.
- It **is invariant to rigid body transformation** (translation/rotation): distances are preserved.
- It **is not invariant to non-uniform scaling**: stretching axes by different factors changes distances.
- Therefore, **beware of normalizing data before clustering.**

*The bottom figure contrasts the same points before and after per-axis normalization: unnormalized, the data forms two main clusters (left/right); after normalization, it appears as four (or one) main clusters — showing that scaling can change the cluster structure.*

## Region-growing

### Region-growing Clustering

- Place all points separated by some distance threshold $d_0$ in one cluster.
- **The algorithm:**

  While some instances are not assigned to clusters:
  1. Pick an un-clustered element $x$ (cluster seed) and assign it to a new cluster $C_x$.
  2. While there are un-clustered elements $x'$ with $d(x', C_x) \le d_0$:
     - Assign $x'$ to $C_x$.

*An animation still shows a cluster "growing" outward from a seed along a curved band of points within threshold $d_0$ of the current cluster.*

### Region-growing — Key Considerations

- Requires specialized data structures for efficiently maintaining the graph of adjacencies.
- This is often computationally intensive; similar to what we saw in KNN for regression / classification.
- How should we set $d_0$?
- This approach is not typically used for clustering, but can be used for denoising or finding outliers (**DBSCAN**).

*Three panels show the same points with adjacency graphs drawn at $d_0 = 0.3$, $d_0 = 0.1$, and $d_0 = 0.03$. Large $d_0$ links almost everything into one dense component; small $d_0$ leaves points nearly all isolated — illustrating the strong sensitivity to the threshold.*

## The K-Means Algorithm

### Defining a Clustering and Within-Cluster Variation (WCSS)

- Data: $D = \{x_i\}_{i=1}^{n} \subset \mathbb{R}^p$
- A **clustering** of $D$ is defined using a collection of disjoint sets $C_1, \dots, C_k \subseteq \{1, \dots, n\}$ (with $i \in C_j \iff x_i$ belongs to the $j$th cluster) satisfying:
  - $C_1 \cup \dots \cup C_k = \{1, \dots, n\}$ (clusters **cover** the entire data)
  - $C_j \cap C_l = \emptyset$ for $j \ne l$ (clusters are **disjoint**)
- **Objective:** compute clusters that **minimize distances within each cluster** (and **maximize distance between clusters**).
- Formally, this is typically achieved by considering Euclidean distances and minimizing the **within-cluster variation** (sum of squares):
$$\mathrm{WCSS}\left(D, \{C_j\}_{j=1}^{k}\right) := \sum_{j=1}^{k} \sum_{i \in C_j} \|x_i - \mu_j\|^2$$
where $\mu_j = \frac{1}{|C_j|}\sum_{i \in C_j} x_i$ is the **centroid** of cluster $j$. Note $\|x_i - \mu_j\|^2 = d_{L_2}(x_i, \mu_j)^2$.

### WCSS and K-Means

- Given $D$ and the number of clusters $k$, compute clusters $C_1, \dots, C_k$ that minimize the within-cluster variation:
$$\mathrm{WCSS}\left(D, \{C_j\}_{j=1}^{k}\right) := \sum_{j=1}^{k} \sum_{i \in C_j} \|x_i - \mu_j\|^2 \;;\quad \mu_j = \frac{1}{|C_j|}\sum_{i \in C_j} x_i$$
- This can be done by exhaustively examining all partitions of $D$ into $k$ (non-empty) disjoint subsets — but the number of such partitions is $\sim \frac{k^n}{k!}$, so this is infeasible.
- The **K-means algorithm** iteratively decreases WCSS in a greedy way (but does not necessarily converge to the global minimum).

### The K-Means Algorithm (first proposed by S. P. Lloyd in 1957)

- **Input:** Data $D = \{x_i\}_{i=1}^{n} \subset \mathbb{R}^p$ and number of desired clusters $k$.
- **Initialize** $\mu_1, \dots, \mu_k$ (randomly) and initialize $C_1, \dots, C_k$ as empty sets.
- **Until termination:**
  1. For each $i = 1 \dots n$: assign $i$ to the cluster $C_{j^*}$ whose centroid is closest to $x_i$:
  $$j^* = \arg\min_j \|x_i - \mu_j\|^2$$
  2. For each $j = 1 \dots k$: update cluster centroid:
  $$\mu_j = \frac{1}{|C_j|}\sum_{i \in C_j} x_i$$
  3. If centroids remained unchanged, then halt algorithm.

- Note that **step 1 is a (linear) classification task**: assigning each point to its nearest centroid.

### K-Means Demo (k = 2 on 12 points in $\mathbb{R}^2$)

*Execution demo: find $k=2$ clusters in data $D = \{x_i\}_{i=1}^{12} \subset \mathbb{R}^2$.*

*The animation proceeds through the K-means steps:*
- *Initialization: two centroids $\mu_1$ (red $+$) and $\mu_2$ (blue $+$) are placed randomly.*
- *Assignment step (step 1): the plane is split by the straight line $\{x : \|x, \mu_1\| = \|x, \mu_2\|\}$ (the set equidistant from both centroids); each point is colored by its nearest centroid. Because the decision boundary is a straight line, step 1 is a **linear classification task**.*
- *Update step (step 2): each centroid moves to the mean of its assigned points.*
- *Steps repeat; the centroids and boundary shift each iteration until centroids stop changing, at which point the algorithm halts with a red cluster (right) and a blue cluster (left).*

*(An interactive 2D K-means demo is linked in the deck: `http://user.ceng.metu.edu.tr/~akifakkus/courses/ceng574/k-means/`.)*

### K-Means Demo II (k = 4)

The animation illustrates the operation of the K-means algorithm on 2D data with $k = 4$ clusters:
- Left panel shows the four centroids (Xs) and the regions associated with them.
- Right panel tracks the WCSS in every iteration of K-means (we'll prove later that it is guaranteed to **monotonically decrease**).

$$\mathrm{WCSS}\left(D, \{C_j\}_{j=1}^{k}\right) := \sum_{j=1}^{k}\sum_{i \in C_j} \|x_i - \mu_j\|^2$$

*The dataset has four visually separated blobs; as iterations proceed the WCSS curve drops and flattens, confirming monotone decrease toward convergence.*

### Cluster Boundaries and the Voronoi Set

- The boundaries between clusters are **straight lines**.
- This is a property of the region of points closest to a single point out of a fixed set of points.
- Let $x_1, \dots, x_k$ be points in a metric space $X$. The **Voronoi Set** of the point $x_j$ is:
$$V(x_j) := \left\{ x \in X \;\middle|\; d(x_j, x) = \min_{l = 1 \dots k} d(x, x_l) \right\}$$
- $\{V(x_1) \dots V(x_k)\}$ is a **partition** of the space $X$.
- Voronoi sets play a central role in computational geometry.
- (Named after Georgy Voronoy, Russian/Ukrainian mathematician, 1868–1908.)

*Two colored Voronoi diagrams show that with $L_2$ distance the cell boundaries are straight-line polygons, whereas with $L_1$ distance boundaries follow axis-aligned/diagonal segments — the cell shapes depend on the metric.*

## Properties of K-Means

For the analysis, the algorithm is stated as: initialize $\mu_1, \dots, \mu_k$ (randomly) and $C_1, \dots, C_k$ as empty sets, then **repeat until convergence of clusters or cluster centroids**:
1. For each $i = 1 \dots n$: assign $i$ to cluster $C_{j^*}$ that minimizes $\|x_i - \mu_j\|^2$.
2. For each $j = 1 \dots k$: update cluster centroid $\mu_j = \frac{1}{|C_j|}\sum_{i \in C_j} x_i$.

**Remark:** no change in centroids $\iff$ no change in clusters (think why).

### K-Means Complexity

- Each iteration takes $\mathcal{O}(nkp)$ time for computing cluster assignment updates and $\mathcal{O}(np)$ time for updating centroids.
- Number of iterations can be very large (exponential in $n$) in the worst case (over carefully constructed bad datasets).
- In practice, the number of iterations is typically **sub-linear** in $n$.
- The number of iterations is mostly affected by the number of clusters $k$ and the quality of the initial centroids.

### Convergence (overview)

- We'll prove that **WCSS always decreases** from one iteration to the next.
- This implies that WCSS **converges**. Because there is a finite number of partitions, this implies that **clusters converge** (no "infinite loop").
- We'll show that the clustering we converge to is **not necessarily unique** (depends on the random initialization).

### K-Means Convergence — Proof

**Claim:** Within-cluster variation (WCSS) decreases in every iteration, where
$$\mathrm{WCSS}\left(D, \{C_j\}_{j=1}^{k}\right) := \sum_{j=1}^{k}\sum_{i \in C_j} \|x_i - \mu_j\|^2 \;;\quad \mu_j = \frac{1}{|C_j|}\sum_{i \in C_j} x_i$$

**Proof:**

- Redefine WCSS to allow $\mu_1, \dots, \mu_k$ to be **non-centroid** points:
$$\widetilde{\mathrm{WCSS}}\left(D, \{C_j, \mu_j\}_{j=1}^{k}\right) := \sum_{j=1}^{k}\sum_{i \in C_j} \|x_i - \mu_j\|^2$$
- Note that $\mathrm{WCSS}\left(D, \{C_j\}_{j=1}^{k}\right) = \widetilde{\mathrm{WCSS}}\left(D, \{C_j, \mu_j\}_{j=1}^{k}\right)$ when $\mu_j = \frac{1}{|C_j|}\sum_{i \in C_j} x_i$.
- We will show that the two updates in each iteration are designed to **maximally decrease** $\widetilde{\mathrm{WCSS}}$.

**Part I** (assignment step): $\mu_1, \dots, \mu_k$ are fixed, and for each $x_i$ we assign $C_j$ so that
$$j \leftarrow \arg\min_{j'} \|x_i - \mu_{j'}\|^2$$
This solves $\displaystyle \min_{C_1, \dots, C_k} \widetilde{\mathrm{WCSS}}\left(D, \{C_j, \mu_j\}_{j=1}^{k}\right)$ (minimizing over cluster assignments with centroids fixed).

**Part II** (update step): $C_1, \dots, C_k$ are fixed, and we set each $\mu_j$ so that
$$\mu_j \leftarrow \arg\min_{a \in \mathbb{R}^p} \sum_{i \in C_j} \|x_i - a\|^2$$
This solves $\displaystyle \min_{\mu_1, \dots, \mu_k} \widetilde{\mathrm{WCSS}}\left(D, \{C_j, \mu_j\}_{j=1}^{k}\right)$ (minimizing over centroids with clusters fixed); the minimizer is the mean of the cluster.

**Conclusion:** After both updates we get
$$\widetilde{\mathrm{WCSS}}\left(D, \{C_j, \mu_j\}_{j=1}^{k}\right) = \mathrm{WCSS}\left(D, \{C_j\}_{j=1}^{k}\right)$$
Each of the two updates can only decrease (or keep equal) $\widetilde{\mathrm{WCSS}}$, so WCSS decreases in every iteration. $\blacksquare$

### K-Means Non-unique Convergence

Consider a dataset and two possible clustering solutions for it (with associated centroids):

*Two panels show the same points partitioned differently. In the left panel the centroids $\mu_1, \mu_2$ split the data into a "top vs. bottom" clustering; in the right panel into a "left vs. right" clustering. Both are stable under K-means, but the right clustering has lower WCSS (it is the global minimum).*

- Both clustering solutions will **not be updated** by K-means, so they are **"local minima"** of WCSS (the right clustering is the global min).
- It is common to have such local minima, so we should execute K-means from **several initial assignments** to the centroids.
- In the end, we **select the converged solution with minimum WCSS**.

### Between-Cluster Sum-of-Squares (BCSS)

- Recall that our initial objective was to compute clusters that **minimize distances within each cluster** and **maximize distance between clusters**.
- We showed that K-means converges to a (local) minimum of the WCSS, which measures the distances within each cluster:
$$\mathrm{WCSS}\left(D, \{C_j\}_{j=1}^{k}\right) := \sum_{j=1}^{k}\sum_{i \in C_j} \|x_i - \mu_j\|^2 \;;\quad \mu_j = \frac{1}{|C_j|}\sum_{i \in C_j} x_i$$
- We'll prove that **minimizing WCSS necessarily also maximizes the between-cluster sum-of-squares**, which measures the (weighted) distance between clusters:
$$\mathrm{BCSS}\left(D, \{C_j\}_{j=1}^{k}\right) := \sum_{j=1}^{k} |C_j|\, \|\mu_j - \mu\|^2 \;;\quad \mu_j = \frac{1}{|C_j|}\sum_{i \in C_j} x_i \;;\quad \mu = \frac{1}{n}\sum_{i=1}^{n} x_i$$

### Sum of Squares Decomposition

- Given a dataset $D = \{x_i\}_{i=1}^{n}$, define the **total data sum-of-squares**:
$$\mathrm{TSS}(D) := \sum_{i=1}^{n} \|x_i - \mu\|^2 \;;\quad \mu = \frac{1}{n}\sum_{i=1}^{n} x_i$$
- **Claim (sum-of-squares decomposition):** for any clustering $\mathcal{C} = \{C_1 \dots C_k\}$ of $D$ (with associated cluster centroids $\mu_1 \dots \mu_k$), we have:
$$\mathrm{WCSS}(D, \mathcal{C}) + \mathrm{BCSS}(D, \mathcal{C}) = \mathrm{TSS}(D)$$
where
$$\mathrm{WCSS}(D, \mathcal{C}) := \sum_{j=1}^{k}\sum_{i \in C_j}\|x_i - \mu_j\|^2 \;;\quad \mathrm{BCSS}(D, \mathcal{C}) := \sum_{j=1}^{k}|C_j|\,\|\mu_j - \mu\|^2$$
- This claim implies that **minimizing WCSS necessarily maximizes BCSS** (because TSS does not depend on the clustering).
- So, K-means minimizes the distances of samples to the cluster centroid, and it also maximizes the **spread of the cluster centroids**.

### Sum of Squares Decomposition — Proof

**Claim:** $\mathrm{TSS}(D) = \mathrm{WCSS}(D, \mathcal{C}) + \mathrm{BCSS}(D, \mathcal{C})$

**Step 1 — expand the squared distance** from $\mu$ to some $x_i$ (associated with cluster $j$):
$$\|x_i - \mu\|^2 = (x_i - \mu)^\top (x_i - \mu) = \left(x_i - \mu_j + \mu_j - \mu\right)^\top \left(x_i - \mu_j + \mu_j - \mu\right)$$
$$= (x_i - \mu_j)^\top (x_i - \mu_j) + (x_i - \mu_j)^\top(\mu_j - \mu) + (\mu_j - \mu)^\top(x_i - \mu_j) + (\mu_j - \mu)^\top(\mu_j - \mu)$$
$$= \|x_i - \mu_j\|^2 + \|\mu_j - \mu\|^2 + 2(\mu_j - \mu)^\top (x_i - \mu_j)$$

**Step 2 — sum over all $x_i$ in cluster $j$:**
$$\sum_{i \in C_j}\|x_i - \mu\|^2 = \sum_{i \in C_j}\left(\|x_i - \mu_j\|^2 + \|\mu_j - \mu\|^2 + 2(\mu_j - \mu)^\top(x_i - \mu_j)\right)$$
$$= \sum_{i \in C_j}\|x_i - \mu_j\|^2 + |C_j|\,\|\mu_j - \mu\|^2 + 2(\mu_j - \mu)^\top \sum_{i \in C_j}(x_i - \mu_j)$$

**Step 3 — the cross-term vanishes.** Derive the vector sum $\sum_{i \in C_j}(x_i - \mu_j)$:
$$\sum_{i \in C_j}(x_i - \mu_j) = \sum_{i \in C_j} x_i - |C_j|\,\mu_j = \sum_{i \in C_j} x_i - |C_j|\,\frac{1}{|C_j|}\sum_{i \in C_j} x_i = \sum_{i \in C_j} x_i - \sum_{i \in C_j} x_i = 0 \;\; (\in \mathbb{R}^p)$$
So the cross term $2(\mu_j - \mu)^\top \cdot 0 = 0$, and:
$$\sum_{i \in C_j}\|x_i - \mu\|^2 = \sum_{i \in C_j}\|x_i - \mu_j\|^2 + |C_j|\,\|\mu_j - \mu\|^2$$

**Step 4 — sum over all clusters:**
$$\mathrm{TSS}(D) = \sum_{i=1}^{n}\|x_i - \mu\|^2 = \sum_{j=1}^{k}\sum_{i \in C_j}\|x_i - \mu\|^2$$
$$= \sum_{j=1}^{k}\left(\sum_{i \in C_j}\|x_i - \mu_j\|^2 + |C_j|\,\|\mu_j - \mu\|^2\right)$$
$$= \sum_{j=1}^{k}\sum_{i \in C_j}\|x_i - \mu_j\|^2 + \sum_{j=1}^{k}|C_j|\,\|\mu_j - \mu\|^2 = \mathrm{WCSS}(D, \mathcal{C}) + \mathrm{BCSS}(D, \mathcal{C}) \quad \blacksquare$$

### Empty Clusters in K-Means (with fix for empty clusters)

Modified algorithm — initialize $\mu_1, \dots, \mu_k$ (randomly) and $C_1, \dots, C_k$ as empty sets, then **repeat until convergence of cluster centroids**:
1. For each $i = 1 \dots n$: assign $i$ to cluster $C_{j^*}$ that minimizes $\|x_i - \mu_j\|^2$.
2. For each $j = 1 \dots k$:
   - If $C_j \ne \emptyset$, then update cluster centroid: $\mu_j = \frac{1}{|C_j|}\sum_{i \in C_j} x_i$.
   - If $C_j = \emptyset$, then do **one of the following**:
     - Choose an index $i$ randomly and set $\mu_j = x_i$.
     - Discard $C_j$ and $\mu_j$ and continue algorithm with $k - 1$ clusters.
     - Select the non-empty cluster $C_l$ with largest WCSS ($\sum_{i \in C_l}\|x_i - \mu_l\|^2$) and split it randomly into two clusters associated with $C_l$ and $C_j$.

## Selecting Number of Clusters

### Image Compression Example

- Each pixel in an image is represented by a vector in $[0,255]^3$ representing the intensity of Red, Green and Blue colors in that position.
- So, an image can be represented as a sequence/matrix of $n$ vectors in $[0,255]^3$.
- For compression purposes, it is sometimes useful to cluster these $n$ vectors into $k$ clusters and represent each pixel by the centroid of its cluster.
- The original representation requires **24 bits per pixel**.
- The $k$-cluster representation requires $\log(k)$ bits per pixel.

*A photo is split into its Red/Green/Blue channels and its pixels plotted as a point cloud in the RGB cube $[0,255]^3$, illustrating that pixels are 3D vectors that can be clustered.*

Compressed images for different numbers of clusters $k$ (with file sizes; original $\approx$ 86KB):

| $k$ | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|---|---|---|---|---|---|---|---|---|
| Size | 4.4KB | 6.7KB | 8.7KB | 10.6KB | 11.3KB | 13.6KB | 15.3KB | 16.0KB |

*As $k$ grows, the reconstructed image quality improves and the file size increases — showing the compression/quality tradeoff.*

**What is an "optimal" value for $k$?**
- In this example, we may decide to select a value that produces a good tradeoff between compression and image quality.
- Generally, there is **no standard way** to select an "optimal" value of $k$ (but there are some heuristics).

### Choosing The Number of Clusters

- For some data, the number of clusters is quite clear.
  - *Example: a dataset with 5 well-separated blobs — choosing $k = 5$ is relatively clear. With $k = 4$, two blobs get merged; with $k = 6$, one blob is artificially split.*
- For some data, the number of clusters is not very clear.
  - *Example: a diffuse dataset where $k = 2$, $k = 4$, and $k = 5$ all look plausible — the "right" number is ambiguous.*

### The Effect of K on WCSS

- When $k = 1$, then $\mathcal{C} = \{C_1\} = \{\{1 \dots n\}\}$ and $\mathrm{WCSS}(D, \mathcal{C}) = \mathrm{TSS}(D)$.
- When $k = n$, then $\mathcal{C} = \{C_1 \dots C_n\} = \{\{1\} \dots \{n\}\}$ and $\mathrm{WCSS}(D, \mathcal{C}) = 0$.
- Additionally, if for each $k$ we define
$$\mathrm{WCSS}(D, k) = \min_{\mathcal{C} = \{C_1 \dots C_k\}} \mathrm{WCSS}(D, \mathcal{C})$$
then $\mathrm{WCSS}(D, k)$ is **monotonically decreasing** in $k$ (try to prove this).
- This makes it difficult to identify a good value for $k$ (you cannot just minimize WCSS, since larger $k$ always gives smaller WCSS).
- One common approach is to look for an **"elbow"** in the WCSS curve.

*The plot of WCSS vs. number of clusters $k$ drops steeply at first and then flattens; the "elbow" (here around $k = 4$) marks the point of diminishing returns — a heuristic choice for $k$.*

### The Silhouette Coefficient

- The **silhouette value** $S(i)$ of a sample $x_i \in D$ measures how "comfortable" it is within its cluster ($j$ s.t. $i \in C_j$).
- The computation of $S(i)$ is based on two values:
  - **Average distance to samples within the same cluster:**
  $$a(i) = \frac{1}{|C_j|}\sum_{i' \in C_j} d(x_i, x_{i'})$$
  - **Average distance to samples in a (different) closest cluster:**
  $$b(i) = \min_{l \ne j} \frac{1}{|C_l|}\sum_{i' \in C_l} d(x_i, x_{i'})$$
- **Silhouette value:**
$$S(i) = \frac{b(i) - a(i)}{\max\{b(i),\, a(i)\}}$$
- (Note that it is possible to have $b(i) < a(i)$.)
- **Interpretation:** $S(i) \in [-1, 1]$
  - $S(i) = 1 \Rightarrow x_i$ is well-clustered in $C_j$.
  - $S(i) = 0 \Rightarrow x_i$ is on the border between $C_j$ and another "competing" cluster.
  - $S(i) = -1 \Rightarrow x_i$ has poor fit to its cluster $C_j$.
- The silhouette value can be used to **identify outlier samples**.
- The **silhouette coefficient (SC)** measures the "cohesiveness" of a given clustering solution:
$$\mathrm{SC} = \frac{1}{n}\sum_{i=1}^{n} S(i)$$
- We can select the value of $k$ that leads to **maximum SC**.

### K-means — Summary

- Strives to minimize within-cluster variation (WCSS).
- Minimizing WCSS also maximizes between-cluster variation.
- Guaranteed convergence, but **not** to a global minimum.
- No principled way of determining the number of clusters ($k$), but some heuristics.
- K-means can be applied to non-Euclidean distances, with a few complications:
  - Cluster centroids do not minimize WCSS.
  - Total sum-of-squares decomposition does not strictly apply.
- There is a **probabilistic version of K-means** (covered next week).

## Agglomerative Clustering

### Hierarchical Clustering

- **Objective:** define a hierarchy of clusters included in one another using a **dendrogram**, with clusters corresponding to leaves of subtrees.
  - Top layer consists of a single cluster containing all $n$ samples.
  - Bottom layer consists of $n$ singleton clusters — one per sample.
- Hierarchical clustering avoids the need to pre-specify the number of desired clusters ($k$) and allows exploration of data structure at different levels of granularity.
- Two main approaches to construction of the dendrogram:
  - **Bottom-up (agglomerative):** progressively merge pairs of clusters.
  - **Top-down (divisive):** progressively split clusters into two.
- We present here the **agglomerative** approach (bottom-up).

*Example with $n = 5$ samples in 2D: nested boxes group points into $C = \{1,2\}$, $D = \{4,5\}$, $B = \{3, D\}$, and $A = \{B, C\}$ at the top; the corresponding dendrogram is a tree whose subtrees $A, B, C, D$ are the clusters and whose leaves are the 5 samples.*

### Agglomerative Clustering — Algorithm

**Agglomerative clustering:** progressively merge pairs of clusters.
- In each iteration, find a **pair of closest clusters** and merge it (until we are left with one cluster containing all samples).
- Example execution for the dataset:
  1. Merge $\{4\}$ and $\{5\}$ into $D$.
  2. Merge $\{1\}$ and $\{2\}$ into $C$.
  3. Merge $\{3\}$ and $D$ into $B$.
  4. Merge $B$ and $C$ into $A$.
- This requires defining and computing **distances between pairs of clusters**.

### Distances Between Clusters (Linkages)

Different ways to measure distances between clusters $C_1$ and $C_2$:

- **Average distance / average linkage:**
$$d(C_1, C_2) = \frac{1}{|C_1|\,|C_2|}\sum_{x_1 \in C_1,\, x_2 \in C_2} d(x_1, x_2)$$
- **Minimum (set) distance / single linkage:**
$$d(C_1, C_2) = \min_{x_1 \in C_1,\, x_2 \in C_2} d(x_1, x_2)$$
- **Maximum distance / complete linkage:**
$$d(C_1, C_2) = \max_{x_1 \in C_1,\, x_2 \in C_2} d(x_1, x_2)$$
- **Centroid distance:**
$$d(C_1, C_2) = d\big(\mu(C_1), \mu(C_2)\big)$$

*Four diagrams show which point-pairs (or centroids) each linkage uses to define the cluster-to-cluster distance: average linkage draws all cross-pairs, single linkage the closest pair, complete linkage the farthest pair, and centroid distance connects the two cluster centroids.*

### Agglomerative Clustering — Worked Example (single linkage)

Five points in 2D. **Step 1:** compute pairwise distances / dissimilarities:

| | 1 | 2 | 3 | 4 |
|---|---|---|---|---|
| **2** | 0.71 | | | |
| **3** | 0.81 | 1.06 | | |
| **4** | 1.17 | 1.04 | 0.58 | |
| **5** | 1.24 | 1.17 | 0.57 | 0.14 |

The algorithm repeatedly does: **Step 2** — find the closest pair of clusters; **Step 3** — merge the pair and (using **single linkage**, $d(C_1, C_2) = \min_{x_1 \in C_1, x_2 \in C_2} d(x_1, x_2)$) recompute distances from the new cluster to all other clusters.

1. **Merge $\{4\},\{5\}$ into $A$** (smallest distance $0.14$). New distances from $A$ to others (min over members): $d(A,1) = \min(1.17, 1.24) = 1.17$, $d(A,2) = \min(1.04, 1.17) = 1.04$, $d(A,3) = \min(0.58, 0.57) = 0.57$.
2. **Merge $\{1\},\{2\}$ into $C$** (next smallest distance $0.71$). Update distances from $C$ using the minimum over $\{1,2\}$.
3. **Merge $\{3\}, A$ into $B$** (distance $d(A,3) = 0.57$ is the next smallest). Recompute $B$'s distances by single linkage.
4. **Merge $B, C$ into $D$** — this is the final pair, so the algorithm merges it and halts (one cluster containing all samples).

**Dendrogram output:** branch lengths set to approximate the input distances.

*The resulting dendrogram joins 1 and 2 (into $C$) and 4 and 5 (into $A$) at low heights, then attaches 3 to $A$ (forming $B$), then joins $B$ and $C$ at the top ($D$) — heights reflect the merge distances $0.14, 0.57, 0.71, \dots$.*

*(An animated demo of agglomerative clustering with scikit-learn is linked in the deck: `https://dashee87.github.io/data science/general/Clustering-with-Scikit-with-GIFs/`.)*

### Choosing the Number of Clusters (Hierarchical)

In hierarchical clustering, we can select the number of clusters based on the desired **level of resolution** (and **after** clustering).

*A dendrogram is shown with horizontal cut-lines labeled 1–5. Cutting the tree at a given height slices it into that many clusters: a high cut yields few clusters, a low cut yields many — so $k$ is chosen by where you cut, without re-running the algorithm.*

### Dendrograms and Evolutionary Trees

- DNA sequences can be used to reconstruct **evolutionary trees**.
- Trees here represent our inference about **speciation events**.
- Simple methods are based on pairwise distances and agglomerative clustering.
- More sophisticated methods are based on probabilistic models for sequence evolution.

*A phylogenetic tree groups species (bat, tiger, dog, bear, tarsier, macaque, human, chimpanzee, mouse, rat, hamster, chicken) by inferred common ancestry — a real-world dendrogram.*

## Clustering — Summary

- Fundamental task in unsupervised learning (when no labels are available).
- Requires measuring similarities or distances.
- Within/between cluster sum-of-squared distances (WCSS/BCSS) and objectives for minimization/maximization.
- **K-means algorithm:**
  - Very popular and robust — small WCSS and large BCSS.
  - Requires specifying the number of clusters ($k$), and there is not always a clear way to identify a good value of $k$ to use.
- **Hierarchical clustering:**
  - Simpler algorithm that might lead to sub-optimal clustering in terms of WCSS/BCSS.
  - Produces (consistent) clustering solutions for any value of $k$.

### Summary: Two Popular Clustering Methods

- **K-Means Clustering:** Partition data into $k$ clusters by assigning each point to the nearest cluster center and updating the centers to be the mean of assigned points. The algorithm iterates until cluster assignments stabilize, aiming to minimize within-cluster variations.
- **Hierarchical clustering (agglomerative variant):** Builds a tree (dendrogram) of clusters by progressively merging the closest pairs of clusters.


