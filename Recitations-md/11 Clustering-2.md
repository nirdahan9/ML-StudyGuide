# Clustering (Recitation 11 — Clustering 2)

*Source: `Recitations/11 Clustering-2.pdf` (48 pages).*

## Agenda

- Clustering and K-means – recap
- K-means demonstration
- Optimal K
- Exam question

## Clustering – Recap

- Partition **unlabeled** examples into subsets of clusters:
  - Patterns **within** a cluster are very similar
  - Patterns in **different** clusters are very different
- A cluster is a volume of **high-density points** separated from other clusters by relatively **low-density volumes**.
- Clustering is all about modeling the **underlying structure of the feature space** — as opposed to supervised learning, which aims at minimizing the loss with respect to a specified target (e.g. label, value).

### There is no "best" clustering method

- There is no "best" clustering method, but we **can** tell how good the solution it provides is.
- The various approaches may vary in the following:
  - Data Representation
  - Similarity Measures
  - Objective Function
  - Evaluation criteria for quality and validity of the solution

### Objective function

- We want to achieve 'good' clustering. How can we know if the partition of the instances into some $k$ clusters is good or not?
  - **Large distances between** classes
  - **Small distances within** classes

## Centroid-Based Clustering and WCSS – Recap

Centroid-based clustering aims to partition the $n$ samples $(x_1 \dots x_n)$ in $\mathbb{R}^p$ into $k\ (\le n)$ clusters $\{C_1, \dots, C_k\}$ so as to minimize the **within-cluster sum-of-squares**:

$$\mathrm{WCSS}\left(D, \{C_j\}_{j=1}^{k}\right) := \sum_{j=1}^{k} \sum_{i \in C_j} \left\| x_i - \mu_j \right\|^2$$

- where $\mu_j = \frac{1}{|C_j|} \sum_{i \in C_j} x_i$ is the centroid of cluster $j$.
- **K-means** is an iterative update algorithm for minimizing WCSS.

## K-Means Algorithm – Recap

- **Input:** Data $D = \{x_i\}_{i=1}^{n}$ and number of desired clusters $k$
- **Initialize** $\mu_1, \dots, \mu_k$ (randomly) and initialize $C_1, \dots, C_k$ as empty sets
- **Until termination:**
  1. For each $i = 1 \dots n$: assign $i$ to the cluster $C_{j^*}$ whose centroid is closest to $x_i$:
     $$j^* = \arg\min_j \left\| x_i - \mu_j \right\|^2$$
  2. For each $j = 1 \dots k$: update the cluster centroid:
     $$\mu_j = \frac{1}{|C_j|} \sum_{i \in C_j} x_i$$
  3. If centroids remained unchanged, then halt the algorithm.

### K-Means execution example

Steps of a run on data drawn from five 2D Gaussians ("the kind of data K-means is designed for"):

1. Randomly sample $k=3$ initial centroids within the data domain
2. Associate each sample with the nearest centroid
3. Update each centroid to be the mean of the samples associated with it
4. Repeat steps 2 & 3 until convergence has been reached

*Figure: a scatter plot of five 2D Gaussian blobs (Step 0 — the raw, unlabeled data before clustering).*

## K-Means Demonstration

### Generating the data

Data generated using $k=5$ 2D Gaussians via `sklearn`'s `make_blobs`:

```python
from sklearn.datasets import make_blobs

blob_centers = np.array([
    [ 0.2, 2.3],
    [-1.5, 2.3],
    [-2.8, 1.8],
    [-2.8, 2.8],
    [-2.8, 1.3]])
blob_std = np.array([0.4, 0.3, 0.1, 0.1, 0.1])
X, y = make_blobs(n_samples=2000,
                  centers=blob_centers,
                  cluster_std=blob_std)

plt.figure(figsize=(8, 4))
plt.scatter(X[:, 0], X[:, 1], s=4)
plt.xlabel('$x_1$'); plt.ylabel('$x_2$')
plt.show()
```

*Figure: scatter of the generated data ("Generated data: 5 Gaussians, n = 2000") — three small tight blobs on the left, two larger/more spread blobs in the middle and on the right.*

### Using sklearn's K-Means implementation

Defining the `KMeans` object:

```python
from sklearn.cluster import KMeans

# Run with the "wrong" K = 3 and a random init
kmeans = KMeans(n_clusters=3, init='random',
                n_init=1, max_iter=1,
                random_state=0)
```

- The `labels_` member holds the cluster id assigned to each sample:

```python
kmeans.labels_
# array([1, 1, 1, ..., 2, 0, 0])
```

- The `cluster_centers_` member holds the coordinates of the centroids:

```python
kmeans.cluster_centers_
# array([[ 0.20,  2.30],
#        [-1.50,  2.30],
#        [-2.80,  1.97]])
```

Once the `KMeans` object is constructed, it runs the K-means algorithm automatically:

```python
kmeans_iter3 = KMeans(n_clusters=3, init='random',
                      n_init=1, algorithm='full',
                      max_iter=3, random_state=0).fit(X)
```

Use the following settings to apply the **standard** K-means algorithm:

| Setting | Meaning |
|---|---|
| `max_iter` | the (max) number of iterations to run the algorithm |
| `init='random'` | for randomly initializing the centroids |
| `n_init=1` | for a single repetition of the algorithm (one init of centroids) |
| `algorithm='full'` | for the standard K-means algorithm |

### Linear decision boundaries and the Voronoi diagram

- The decision boundaries associated with every cluster (centroid) are **linear**.
- The **Voronoi diagram** depicts the partition of the space into regions associated with the different centroids.
  - Each Voronoi cell contains all points assigned to a given centroid.
  - With fixed centroids, K-means' assignment rule acts like a **linear classifier** — one half-space per cluster.

*Figure: plotting code (`plot_decision_boundaries` — builds a mesh grid, predicts a cluster for each grid point, and draws filled contours) next to the resulting Voronoi diagram: the plane is split into three colored linear regions (red / green / blue), each containing one centroid (marked with an X) and the points assigned to it.*

### K-means demonstration with $k=3$

- Execute K-means on the generated dataset using $k=3$, running the algorithm for three iterations.
- In each iteration we record:
  - The centroids
  - The Voronoi diagram of cluster assignments
  - The WCSS:
    $$\mathrm{WCSS}\left(D, \{C_j\}_{j=1}^{k}\right) := \sum_{j=1}^{k} \sum_{i \in C_j} \left\| x_i - \mu_j \right\|^2, \qquad \mu_j = \frac{1}{|C_j|} \sum_{i \in C_j} x_i$$

*Figure: four panels — "Random init", then "After iteration 1" (WCSS = 986.8), "After iteration 2" (WCSS = 767.3), "After iteration 3" (WCSS = 685.3). The centroids move toward dense regions and the WCSS decreases at each iteration.*

#### Convergence

- K-means **converges** when it reaches an update in which the centroids / cluster assignments don't change.
- After a few more iterations, the run converged to a solution with **WCSS = 677.2**.
- Is this the best solution (that minimizes the WCSS)?

*Figure: converged Voronoi partition (red / blue / green regions) with WCSS = 677.2 — the three left blobs are grouped into one red cluster.*

#### Multiple random initializations

- To obtain the solution that minimizes the WCSS, we typically need to run the algorithm for **multiple different initializations**.
- Two different random initializations converged to different solutions:
  - Random seed 0: **WCSS = 677.2**
  - Random seed 1: **WCSS = 653.2** — the better one (lower WCSS)
- Running with **three** different random initializations (seeds 0, 1, 2), each starts from a different random placement of the three centroids.

*Figure: "Seed 0 / Seed 1 / Seed 2 — step 0" panels show three different random initial centroid placements and their initial Voronoi partitions on the (gray, unassigned) data.*

- Plotting WCSS (also called **inertia**) at each iteration of each of the three runs:
  - Plots are **monotone decreasing**, but might converge to **different solutions**:
    - Seed 0 → final WCSS = 677.2
    - Seed 1 → final WCSS = 653.2
    - Seed 2 → final WCSS = 677.2
  - Best solution found with **WCSS = 653** (using seed 1).

*Figure: WCSS (inertia) vs. iteration curves for the three seeds — all decrease monotonically; seeds 0 and 2 plateau at 677, seed 1 continues down to 653 after ~14 iterations.*

### K-means demonstration with $k = 2, 4$

- Because we don't know how many "real" clusters are in our dataset, we should run K-means with **different values of $k$**.
- Three random runs for $k = 2, 4$, with the minimum-WCSS/inertia solution highlighted in each case:
  - $k=2$: seed 0 → WCSS = 1,149.9; seed 1 → WCSS = 1,149.9; seed 2 → WCSS = 1,149.6 (**best**)
  - $k=4$: seed 0 → WCSS = 635.3; seed 1 → WCSS = 261.8 (**best**); seed 2 → WCSS = 261.8

*Figure: six Voronoi-partition panels (three per value of $k$), with the best run of each row outlined.*

### K-means demonstration with $k = 2, 3, 4$

- Best solutions (min WCSS/inertia) found: $k=2$: WCSS = 1,149.6; $k=3$: WCSS = 653.2; $k=4$: WCSS = 261.8.
- Notice that the **minimum WCSS/inertia decreases with $k$**.

*Figure: side-by-side best partitions for K = 2, 3, 4 showing progressively finer splits of the blobs.*

### K-means demonstration with $k = 2 \dots 8$

Best solutions (min WCSS/inertia) found for $k = 2 \dots 8$:

| $k$ | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|
| min WCSS | 1,149.6 | 653.2 | 261.8 | 211.6 | 169.2 | 141.3 | 118.4 |

- When $k = 5$, K-means finds the centers of the Gaussians we used to generate the data (marked "**ground truth**").
- When $k < 5$, some of the "original clusters" get **merged**.
- When $k > 5$, some of the "original clusters" get **split**.

*Figure: seven Voronoi-partition panels for K = 2 through K = 8; the K = 5 panel is highlighted as matching the ground-truth generating Gaussians.*

### Selecting a "good" value for $k$ — the elbow method

- The min WCSS/inertia is **guaranteed to decrease** with $k$ — so how do we select a "good" value for $k$?
- We can select a value that leads to an **"elbow"** in the curve of WCSS per $k$.

*Figure: WCSS (best of 10 inits) vs. number of clusters K — values 1,150 → 653 → 262 → 212 → 169 → 141 → 118 for K = 2…8, with an elbow marked at K = 4.*

- In our example, we observe an elbow at $k = 4$, which means:
  - A **large decrease** in WCSS when changing $k = 3 \to 4$
  - A **small decrease** in WCSS when changing $k = 4 \to 5$
- So $k = 4$ is a "good" number of clusters.
- Note that this solution **merges two of the Gaussian blobs** we generated.
- The solution with $k = 5$ recovers the blobs, but leads to only a **minor decrease** in WCSS ($261.8 \to 211.6$).

*Figure: the elbow curve alongside the K = 4 partition (WCSS = 261.8) and the K = 5 partition (WCSS = 211.6, matching the ground-truth blobs).*

## The Silhouette Coefficient

- The silhouette value $S_i$ of a sample $x_i \in D$ measures how "comfortable" it is within its cluster.
- The computation of $S_i$ is based on the following two values (assume that $i \in C_j$):
  - Average distance to samples **within the same cluster**:
    $$a_i = \frac{1}{|C_j|} \sum_{i' \in C_j} d\left(x_i, x_{i'}\right)$$
  - Average distance to samples in a (different) **closest cluster**:
    $$b_i = \min_{l \neq j} \frac{1}{|C_l|} \sum_{i' \in C_l} d\left(x_i, x_{i'}\right)$$
  - Silhouette value:
    $$S_i = \frac{b_i - a_i}{\max\{b_i, a_i\}}$$
  - *Note: it is possible to have $b_i < a_i$.*

### Interpreting silhouette values

- $S_i \approx 1$ — the $i$-th sample is **well-clustered**
- $S_i \approx 0$ — the $i$-th sample is on the **"border"** between two clusters
- $S_i < 0$ — the $i$-th sample **should belong to a different cluster** (not $C_j$)

The **silhouette coefficient** is the average $S_i$ over all samples, used to compare different $K$ values:

$$SC = \frac{1}{n} \sum_{i=1}^{n} S(i)$$

### K-means demo – the Silhouette Coefficient

- We computed the silhouette coefficients (SC) of the best solutions found for each $k$.
- **SC is maximized at $k = 4$**, which also corresponds to the elbow in the WCSS curve.
- **Lesson:** K-selection heuristics are useful but **don't always lead to the "true K"** (here the true K is 5).

*Figure: mean silhouette score vs. K — 0.597 (K=2), 0.572 (K=3), 0.689 (K=4, peak), 0.656 (K=5, the true K), 0.602 (K=6), 0.607 (K=7), 0.562 (K=8) — shown next to the WCSS elbow curve, both pointing to K = 4.*

## Weighted K-Means – Question from Exam

**Setup:** The **weighted-K-means** algorithm is a variant of K-means, in which each sample can be given a certain weight ("importance"), such that samples with higher weights will have a **greater influence on the location of the centroids**. The centroids are then calculated using a **weighted average**.

The instance set $S$ (size 5, 2 features):

| | $x$ | $y$ |
|---|---|---|
| $p_1$ | 1 | 0 |
| $p_2$ | 0 | 1 |
| $p_3$ | 2 | 1 |
| $p_4$ | 1 | 2 |
| $p_5$ | 6 | 6 |

Let $w_1 = 1,\ w_2 = 1,\ w_3 = 4,\ w_4 = 4,\ w_5 = 1$ be the weights for $p_1, \dots, p_5$ respectively.

*(The recitation re-shows the K-Means algorithm recap slide here — identical to the algorithm above.)*

### Question 1

**Run the weighted-K-means algorithm with $k = 2$ and starting centers $c_1 = (0,0)$, $c_2 = (2,2)$.**

**Step 0 — Initialize:**
$$c_1 = (0,0), \quad c_2 = (2,2)$$

*Figure: the 5 points drawn in 2D (point size proportional to weight — $p_3, p_4$ are large), with $c_1$ at the origin and $c_2$ at (2,2); $p_5$ is far away at (6,6).*

**Step 1 — Assign each point to the closest center** (squared Euclidean distances):

$$p_1, c_1 : (1-0)^2 + (0-0)^2 = 1; \quad p_1, c_2 : (1-2)^2 + (0-2)^2 = 5 \;\Rightarrow\; C_1 = \{p_1\},\ C_2 = \emptyset$$

$$p_2, c_1 : (0-0)^2 + (1-0)^2 = 1; \quad p_2, c_2 : (0-2)^2 + (1-2)^2 = 5 \;\Rightarrow\; C_1 = \{p_1, p_2\},\ C_2 = \emptyset$$

$$p_3, c_1 : (2-0)^2 + (1-0)^2 = 5; \quad p_3, c_2 : (2-2)^2 + (1-2)^2 = 1 \;\Rightarrow\; C_1 = \{p_1, p_2\},\ C_2 = \{p_3\}$$

$$p_4, c_1 : (1-0)^2 + (2-0)^2 = 5; \quad p_4, c_2 : (1-2)^2 + (2-2)^2 = 1 \;\Rightarrow\; C_1 = \{p_1, p_2\},\ C_2 = \{p_3, p_4\}$$

$$p_5, c_1 : (6-0)^2 + (6-0)^2 = 72; \quad p_5, c_2 : (6-2)^2 + (6-2)^2 = 32 \;\Rightarrow\; C_1 = \{p_1, p_2\},\ C_2 = \{p_3, p_4, p_5\}$$

Resulting assignment table:

| | $x$ | $y$ | $w$ | Assignment |
|---|---|---|---|---|
| $p_1$ | 1 | 0 | 1 | $c_1$ |
| $p_2$ | 0 | 1 | 1 | $c_1$ |
| $p_3$ | 2 | 1 | 4 | $c_2$ |
| $p_4$ | 1 | 2 | 4 | $c_2$ |
| $p_5$ | 6 | 6 | 1 | $c_2$ |

**Step 1 — Update centroids (weighted average):**

$$\text{New centers: } \frac{\sum_{i \in C_j} w_i x_i}{\sum w_i}$$

$$c_1 = \frac{1}{2}(p_1 + p_2) = \frac{1}{2}\big((1,0) + (0,1)\big) = \left(\tfrac{1}{2}, \tfrac{1}{2}\right)$$

$$c_2 = \frac{w_3 p_3 + w_4 p_4 + w_5 p_5}{w_3 + w_4 + w_5} = \frac{4 \cdot (2,1) + 4 \cdot (1,2) + 1 \cdot (6,6)}{9} = (2,2)$$

$$\Rightarrow\; c_1 = \left(\tfrac{1}{2}, \tfrac{1}{2}\right), \quad c_2 = (2,2)$$

*Figure: $c_1$ moves from (0,0) to (0.5, 0.5) — the weighted average of $p_1, p_2$; $c_2$ stays at (2,2) (unchanged) since the heavy points $p_3, p_4$ balance around it.*

**Step 2:** The assignment was not changed — so we are done. Centers stay the same:

$$c_1 = \left(\tfrac{1}{2}, \tfrac{1}{2}\right), \quad c_2 = (2,2)$$

*Figure: "Step 2 — Converged": same partition ($p_1, p_2$ red with $c_1$; $p_3, p_4, p_5$ green with $c_2$), labeled "assignment unchanged".*

### Question 2

**Does the standard K-means algorithm yield a different assignment to clusters when using the same initial centers? Prove your answer.**

**Solution: YES** — standard K-means yields a **different assignment**. The final centers for the standard K-means algorithm are:

$$c_1 = (1,1), \quad c_2 = (6,6)$$

**Proof — run the standard K-means:**

**Step 0 — Initialize:** $c_1 = (0,0),\ c_2 = (2,2)$

**Step 1:** The assignment for step 1 is the same as in Q1 ($C_1 = \{p_1, p_2\}$, $C_2 = \{p_3, p_4, p_5\}$), but the centers are computed **without weights**:

$$c_1 = \frac{1}{2}(p_1 + p_2) = \frac{1}{2}\big((1,0) + (0,1)\big) = \left(\tfrac{1}{2}, \tfrac{1}{2}\right)$$

$$c_2 = \frac{1}{3}(p_3 + p_4 + p_5) = \frac{(2,1) + (1,2) + (6,6)}{3} = (3,3)$$

**Step 2 — Reassign** (distances to $c_1 = (0.5, 0.5)$ and $c_2 = (3,3)$):

$$p_1, c_1 : (1-0.5)^2 + (0-0.5)^2 = 0.5; \quad p_1, c_2 : (1-3)^2 + (0-3)^2 = 13 \;\Rightarrow\; C_1 = \{p_1\},\ C_2 = \emptyset$$

$$p_2, c_1 : (0-0.5)^2 + (1-0.5)^2 = 0.5; \quad p_2, c_2 : (0-3)^2 + (1-3)^2 = 13 \;\Rightarrow\; C_1 = \{p_1, p_2\},\ C_2 = \emptyset$$

$$p_3, c_1 : (2-0.5)^2 + (1-0.5)^2 = 2.5; \quad p_3, c_2 : (2-3)^2 + (1-3)^2 = 5 \;\Rightarrow\; C_1 = \{p_1, p_2, p_3\},\ C_2 = \emptyset$$

$$p_4, c_1 : (1-0.5)^2 + (2-0.5)^2 = 2.5; \quad p_4, c_2 : (1-3)^2 + (2-3)^2 = 5 \;\Rightarrow\; C_1 = \{p_1, p_2, p_3, p_4\},\ C_2 = \emptyset$$

$$p_5, c_1 : (6-0.5)^2 + (6-0.5)^2 = 60.5; \quad p_5, c_2 : (6-3)^2 + (6-3)^2 = 18 \;\Rightarrow\; C_1 = \{p_1, p_2, p_3, p_4\},\ C_2 = \{p_5\}$$

*Figure: "Step 2 — Reassign": $p_3, p_4$ are now closer to $c_1 = (0.5, 0.5)$ than to $c_2 = (3,3)$, so they switch to $C_1$.*

**Step 2 — Update centroids:**

$$c_1 = \frac{1}{4}(p_1 + p_2 + p_3 + p_4) = \frac{1}{4}\big((1,0) + (0,1) + (2,1) + (1,2)\big) = (1,1)$$

$$c_2 = p_5 = (6,6)$$

**Step 3:** Assignment was not changed — so we are done. Centers stay the same:

$$c_1 = (1,1), \quad c_2 = (6,6)$$

Final assignment: $C_1 = \{p_1, p_2, p_3, p_4\}$, $C_2 = \{p_5\}$ — **different** from the weighted-K-means assignment $C_1 = \{p_1, p_2\}$, $C_2 = \{p_3, p_4, p_5\}$. $\blacksquare$

*Figure: "Step 3 — Converged": $c_1$ sits at (1,1) among $p_1 \dots p_4$; $c_2$ coincides with the outlier $p_5$ at (6,6).*

### Question 3

**Now add the point $p_6 = (4, 4)$ with the weight $w_6 = 9$ to your data. If you run both the weighted-k-means algorithm and the standard k-means algorithm on the new dataset, do you get the same *final* cluster assignment? Explain your answer.**

**Solution — Weighted K-means:**

**Step 0 — Initialize:** $c_1 = (0,0),\ c_2 = (2,2)$

**Step 1:** Assignment: $\{p_1, p_2\} \mid \{p_3, p_4, p_5, p_6\}$ (i.e., $p_1, p_2 \to c_1$ and $p_3, p_4, p_5, p_6 \to c_2$). New (weighted) centers:

$$c_1 = \left(\tfrac{1}{2}, \tfrac{1}{2}\right), \quad c_2 = (3,3)$$

*Figure: "Weighted — Step 1": $c_2$ moves from (2,2) to (3,3), pulled toward the heavy point $p_6$ (weight 9, drawn large).*

**Step 2:** Reassignment: $\{p_1, \dots, p_4\} \mid \{p_5, p_6\}$ ($p_3, p_4$ switch to $c_1$). New (weighted) centers:

$$c_1 = (1.3, 1.3), \quad c_2 = (4.2, 4.2)$$

*Figure: "Weighted — Step 2": $c_1$ moves to the weighted average of $p_1 \dots p_4$; $c_2$ moves next to $p_6$ (which dominates with weight 9).*

**Step 3:** Assignment was not changed — so we are done. Centers stay the same:

$$c_1 = (1.3, 1.3), \quad c_2 = (4.2, 4.2)$$

Final weighted assignment table:

| | $x$ | $y$ | $w$ | Assignment |
|---|---|---|---|---|
| $p_1$ | 1 | 0 | 1 | $c_1$ |
| $p_2$ | 0 | 1 | 1 | $c_1$ |
| $p_3$ | 2 | 1 | 4 | $c_1$ |
| $p_4$ | 1 | 2 | 4 | $c_1$ |
| $p_5$ | 6 | 6 | 1 | $c_2$ |
| $p_6$ | 4 | 4 | 9 | $c_2$ |

**Solution — Standard K-means:**

**Step 0 — Initialize:** $c_1 = (0,0),\ c_2 = (2,2)$

**Step 1:** Same assignment as in the weighted run ($\{p_1, p_2\} \mid \{p_3, p_4, p_5, p_6\}$), but the new centers are **unweighted** means:

$$c_1 = \left(\tfrac{1}{2}, \tfrac{1}{2}\right), \quad c_2 = (3.25, 3.25)$$

**Step 2:** Same reassignment as in the weighted run ($\{p_1, \dots, p_4\} \mid \{p_5, p_6\}$). New centers:

$$c_1 = (1,1), \quad c_2 = (5,5)$$

*Figure: "Standard — Step 2": $c_2$ jumps to (5,5) — the plain midpoint of $p_5$ and $p_6$.*

**Step 3:** Assignment was not changed — so we are done. Centers stay the same:

$$c_1 = (1,1), \quad c_2 = (5,5)$$

**Conclusion: We got the same final assignment** ($C_1 = \{p_1, p_2, p_3, p_4\}$, $C_2 = \{p_5, p_6\}$) — **but not with the same cluster centers!** ($c^{std}_1 = (1,1)$ vs. $c^{wtd}_1 = (1.3, 1.3)$; $c^{std}_2 = (5,5)$ vs. $c^{wtd}_2 = (4.2, 4.2)$.)

*Figure: "Standard — Step 3": both final center pairs plotted together — the standard and weighted centers differ, yet induce the same partition of the six points.*

### Question 4

**Does the weighted-k-means algorithm always converge? If so, prove it. If not, show an example where the algorithm fails to converge.**

**Solution: Yes**, the weighted-k-means algorithm always converges.

We first need to define the optimization problem:

$$I = \sum_{k=1}^{K} \sum_{x_i \in C_k} w_i \left\| x_i - \mu_k \right\|^2$$

Assuming we have $m$ samples, we can rewrite it as:

$$I = \sum_{j=1}^{m} w_j \left\| x_j - \mu_{C(x_j)} \right\|^2$$

where $\mu_{C(x_j)}$ is the mean of the cluster that $x_j$ belongs to.

To prove the convergence, we use the **reduction technique** as follows:

1. Let each data point $x_i$ have an associated weight $w_i \in \mathbb{N}$. We construct a new dataset by **duplicating each point $x_i$ exactly $w_i$ times**. Let this new dataset be:
   $$\mathcal{X}' = \bigcup_{i=1}^{n} \{x_i, x_i, \dots, x_i\}$$
2. For any fixed assignment of points to clusters, the total k-means objective (inertia) on the duplicated set is **equal** to the weighted k-means objective on the original set.
3. Under this transformation, it is equivalent to the standard K-means algorithm convergence we saw in the lecture. $\blacksquare$

*Figure: the WCSS-per-iteration plot (three random inits at K = 3) is shown again — monotone decreasing curves illustrating convergence; caption notes the best (min-WCSS) run is Seed 1, which is what scikit-learn's `n_init` keeps.*

## Questions?

*(Closing slide.)*
