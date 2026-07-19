# Non-Linear Classification

> Source: Recitation slides — `08a - NonLinearClassification-3.pdf` (72 pages), course "Machine Learning from Data".

## Agenda

1. Non-linear classification with mapping functions
2. Kernel functions
3. The dual perceptron and dual SVM
4. The RBF kernel

---

## Non-linear Classification Boundaries Via Mapping – Recap

If $D = \{(x^{(i)}, y_i)\}_{i=1}^{n}$ is not linearly separable in $\mathbb{R}^p$, we might be able to classify it by mapping it to a higher dimension and finding a linear separator there.

*Figure: a 2D dataset (blue/red points) separable only by a curvy boundary is mapped into a 3D cube where a flat (linear) hyperplane separates the blue points (above) from the red points (below).*

The procedure:

- Apply a series of $N$ **non-linear functions** $\varphi_1 \dots \varphi_N$ to each sample:

$$\tilde{x}^{(i)} = \varphi\big(x^{(i)}\big) = \Big(\varphi_1\big(x^{(i)}\big), \dots, \varphi_N\big(x^{(i)}\big)\Big) \in \mathbb{R}^N \qquad (\varphi_j : \mathbb{R}^p \to \mathbb{R})$$

- The mapped space, $\mathbb{R}^N$, is called the **ambient space**.
- Apply a linear classification method (Perceptron / SVM / LoR) on $\widetilde{D} = \{(\tilde{x}^{(i)}, y_i)\}_{i=1}^{n}$ to find a separating hyperplane in the ambient space $\mathbb{R}^N$:

$$\widetilde{H}_w = \Big\{ \tilde{x} \;\Big|\; w_0 + \textstyle\sum_{j=1}^{N} w_j \tilde{x}_j = 0 \Big\}$$

- This corresponds to a **non-linear decision boundary** in the original feature space $\mathbb{R}^p$, associated with **a non-linear discriminant function** $f_w(x) = w_0 + \sum_{j=1}^{N} w_j \varphi_j(x)$:

$$H_w = \{ x \mid f_w(x) = 0 \}$$

- The **shape of the decision boundaries** is determined by the mapping functions $\varphi_1 \dots \varphi_N$.

### Non-linear Decision Boundaries – Recap (examples with two features, $\mathbb{R}^p = \mathbb{R}^2$)

*Figure: three 2D scatter plots — (1) hyperbola-like boundary separating the quadrants, (2) a circle separating an inner cluster of `+` points from surrounding points, (3) a curve $x_2 = 9/(x_1^2-9)$ with vertical asymptotes separating red from blue points.*

| Decision boundary | $\varphi(x_1, x_2)$ | $N$ | Weights ($w$) |
|---|---|---|---|
| $x_1 x_2 = 3$ | $(1,\; x_1 x_2)$ | 2 | $(-3,\; 1)$ |
| $x_1^2 + x_2^2 = 1$ | $(1,\; x_1^2,\; x_2^2)$ | 3 | $(1,\; -1,\; -1)$ |
| $x_2 = \dfrac{9}{x_1^2 - 9}$ | $(1,\; x_2,\; x_1^2 x_2)$ | 3 | $(9,\; 9,\; -1)$ |

---

## Exercise 1 – Non-linear Mapping  *(Question from exam!)*

**Problem.** Consider the following data in $\mathbb{R}^2$. Propose a mapping function $\varphi(x_1, x_2)$ that would make this dataset linearly separable in the transformed feature space. Write an explicit expression for the mapping function.

*Figure: 2D scatter plot — a small cluster of Negative (hollow) points around the origin, surrounded by a ring of Positive (filled) points; a dashed circle of radius $\approx 0.6$ around the origin separates them.*

**Solution.**

- Identify the separating circle:

$$\{x \mid x_1^2 + x_2^2 = r^2\} \quad \text{for some } r \approx 0.6$$

- Mapped features:
  - $x_1^2$
  - $x_2^2$
  - $1$ (bias)

**Answer:** $\varphi(x) = (1,\; x_1^2,\; x_2^2)$

With this mapping:

- Separating line in ambient space: $\widetilde{H}_w = \{\tilde{x} \mid w_0 \tilde{x}_0 + w_1 \tilde{x}_1 + w_2 \tilde{x}_2 = 0\}$
- Circular decision boundary in feature space: $H_w = \{x \mid w_0 + w_1 x_1^2 + w_2 x_2^2 = 0\}$

---

## Exercise 2 – Mapping Functions  *(Question from exam!)*

**Problem.** Consider the following data in $\mathbb{R}^2$:

*Figure: four points at the corners of a square (XOR pattern) — Positives at $(1,1)$ and $(-1,-1)$, Negatives at $(1,-1)$ and $(-1,1)$.*

For each of the following mapping functions, specify if after mapping the dataset becomes linearly separable, and if so, determine the weights of the classifier:

1. $\varphi(x) = (1,\; x_1,\; x_2)$
2. $\varphi(x) = (1,\; x_1^2,\; x_2^2)$
3. $\varphi(x) = (x_1 + x_2,\; x_1 - x_2)$
4. $\varphi(x) = (1,\; x_1 x_2)$

**Solution.**

- The dataset is linearly inseparable in the original feature space.
- **Option 1 — Not separable (✗).** It just adds a feature bias, so it will not make the data linearly separable.
- **Option 3 — Not separable (✗).** It involves two linear mappings of the original features, so it also cannot make it linearly separable. We confirm this:
  - Positives: $(1,1) \to (2,0)$; $(-1,-1) \to (-2,0)$
  - Negatives: $(1,-1) \to (0,2)$; $(-1,1) \to (0,-2)$
- **Option 2 — Not separable (✗).** We examine the dataset after the mapping:
  - Pos: $(1,1) \to (1,1,1)$; $(-1,-1) \to (1,1,1)$. Neg: $(1,-1) \to (1,1,1)$; $(-1,1) \to (1,1,1)$
  - All samples are mapped to the same point in the ambient space, so the data is not separable.
- **Option 4 — Separable (✓).** We examine the dataset after the mapping:
  - Pos: $(1,1) \to (1,1)$; $(-1,-1) \to (1,1)$. Neg: $(1,-1) \to (1,-1)$; $(-1,1) \to (1,-1)$
  - The dataset is separable by the discriminant function: $f(x) = x_1 x_2 = 0 + 1 \cdot x_1 x_2$ (positive prediction iff $f(x) \ge 0$)
  - **Weights: $w = (0, 1)$**

---

## Kernel Functions – Recap

- A function $K : \mathbb{R}^p \times \mathbb{R}^p \to \mathbb{R}$ is said to be a **kernel function** for a mapping function $\varphi : \mathbb{R}^p \to \mathbb{R}^N$ iff

$$K(u, v) = \varphi(u)^\top \varphi(v) \qquad \forall u, v \in \mathbb{R}^p$$

- In such a case, the mapping function $\varphi$ is said to **afford the kernel** $K$.

*Figure: the feature space $\mathbb{R}^p$ (2D plane with a non-linear boundary) mapped by $\varphi$ into the ambient space $\mathbb{R}^N$ (3D cube with a linear separator); $K$ acts directly between two points $x^{(i)}, x^{(l)}$ in $\mathbb{R}^p$ and equals the inner product of their images $\tilde{x}^{(i)}, \tilde{x}^{(l)}$ in $\mathbb{R}^N$.*

- If the dimension $N$ of the ambient space is very large, direct classification in that space can be very inefficient.
- Kernel functions allow us to compute the inner product of points in the ambient space $\tilde{x}^{(i)\top}\tilde{x}^{(l)}$ by $K\big(x^{(i)}, x^{(l)}\big)$, which is much more efficient.
- This can be applied to solvers of the **dual SVM** or the **dual Perceptron**, because these algorithms rely on computing inner products of pairs of samples.

---

## Exercise 3 – Kernel Function  *(Question from exam!)*

**Problem.** Recall the following data in $\mathbb{R}^2$ (same as in Exercise 1 — inner negative cluster surrounded by a positive ring). Propose a kernel function $K(u,v) : \mathbb{R}^2 \times \mathbb{R}^2 \to \mathbb{R}$ that will guarantee convergence of the dual perceptron algorithm when applied with this kernel function on this dataset.

**Solution.**

- We need to find a kernel function for the (quadratic) mapping

$$\varphi(x) = (1,\; x_1^2,\; x_2^2)$$

- In the lecture you saw the **quadratic kernel function**:

$$K(u, v) = (1 + u^\top v)^2$$

- This kernel function is appropriate for **all quadratic mappings** (mappings involving monomials of degree $\le 2$ of the features):
  - Assume $\varphi(x) = \big(1,\; x_1^2,\; x_2^2,\; \sqrt{2}x_1,\; \sqrt{2}x_2,\; \sqrt{2}x_1 x_2\big)$  [we don't use features 4–6]
  - Let $u, v$ be two points in the feature space $\mathbb{R}^2$. Then, expanding the kernel:

$$K(u,v) = (1 + u^\top v)^2 = (1 + u_1 v_1 + u_2 v_2)^2 = 1 + u_1^2 v_1^2 + u_2^2 v_2^2 + 2u_1 v_1 + 2u_2 v_2 + 2u_1 v_1 u_2 v_2$$

  - And expanding the inner product of the mapped points:

$$\begin{aligned}
\varphi(u)^\top \varphi(v) &= 1 + u_1^2 v_1^2 + u_2^2 v_2^2 + \sqrt{2}u_1\sqrt{2}v_1 + \sqrt{2}u_2\sqrt{2}v_2 + \sqrt{2}u_1 u_2 \sqrt{2} v_1 v_2 \\
&= 1 + u_1^2 v_1^2 + u_2^2 v_2^2 + 2u_1 v_1 + 2u_2 v_2 + 2u_1 v_1 u_2 v_2 \;=\; K(u, v)
\end{aligned}$$

**Answer:** the kernel function $K(u,v) = (1 + u^\top v)^2$ will guarantee convergence of the dual perceptron algorithm.

---

## The Dual Perceptron – Recap

**The (primal) perceptron algorithm:**

1. Initialize $w \leftarrow 0 \in \mathbb{R}^p$
2. Iterate until termination:
   - For $i = 1 \dots n$:
     - $\hat{y}_i \leftarrow \operatorname{sign}\big(w^\top x^{(i)}\big)$
     - If $(y_i \ne \hat{y}_i)$, then $w \leftarrow w + 2\eta\, y_i x^{(i)}$

**Dual perceptron:**

1. Initialize $\lambda \leftarrow 0 \in \mathbb{R}^n$
2. Iterate until termination:
   - For $i = 1 \dots n$:
     - $\hat{y}_i \leftarrow \operatorname{sign}\Big(\sum_{j=1}^{n} \lambda_j y_j \big(x^{(j)\top} x^{(i)}\big)\Big)$
     - If $(y_i \ne \hat{y}_i)$, then $\lambda_i \leftarrow \lambda_i + 2\eta$

Notes:

- The perceptron algorithm adds to the weight vector small fractions ($2\eta$) of $y_i x^{(i)}$ whenever it encounters a sample $x^{(i)}$ that is misclassified.
- The dual perceptron algorithm records these fractions in the **dual variables** $\lambda \in \mathbb{R}^n$, $\lambda_i \ge 0 \;\; \forall i = 1 \dots n$.
- The main complication is how to compute the predicted $\hat{y}_i$ from the dual variables. Since $w = \sum_{j=1}^{n} \lambda_j y_j x^{(j)}$:

$$w^\top x^{(i)} = \Big(\sum_{j=1}^{n} \lambda_j y_j x^{(j)}\Big)^{\!\top} x^{(i)} = \Big(\sum_{j=1}^{n} \lambda_j y_j x^{(j)\top}\Big) x^{(i)} = \sum_{j=1}^{n} \lambda_j y_j \big(x^{(j)\top} x^{(i)}\big)$$

### The Dual Perceptron with a Kernel

**The (primal) perceptron algorithm on mapped data:**

1. Initialize $\widetilde{w} \leftarrow 0 \in \mathbb{R}^N$
2. Iterate until termination:
   - For $i = 1 \dots n$:
     - $\hat{y}_i \leftarrow \operatorname{sign}\big(\widetilde{w}^\top \varphi(x^{(i)})\big)$
     - If $(y_i \ne \hat{y}_i)$, then $\widetilde{w} \leftarrow \widetilde{w} + 2\eta\, y_i \varphi\big(x^{(i)}\big)$

**Dual perceptron with kernel:**

1. Initialize $\lambda \leftarrow 0 \in \mathbb{R}^n$
2. Iterate until termination:
   - For $i = 1 \dots n$:
     - $\hat{y}_i \leftarrow \operatorname{sign}\Big(\sum_{j=1}^{n} \lambda_j y_j K\big(x^{(j)}, x^{(i)}\big)\Big)$
     - If $(y_i \ne \hat{y}_i)$, then $\lambda_i \leftarrow \lambda_i + 2\eta$

Notes:

- The perceptron algorithm applied to mapped data can be very inefficient when the dimension of the ambient space $\mathbb{R}^N$ is very large.
- The dual perceptron algorithm can be applied with a kernel function to achieve the same goal.
- Samples with $\lambda_i > 0$ are called **"support vectors"**.

---

## Exercise 4 – Dual Perceptron

**Problem.** Recall the following data in $\mathbb{R}^2$ (same as in Exercise 2):

| Sample ID | $x_1$ | $x_2$ | $y$ |
|---|---|---|---|
| 1 | $-1$ | $-1$ | $1$ |
| 2 | $-1$ | $1$ | $-1$ |
| 3 | $1$ | $-1$ | $-1$ |
| 4 | $1$ | $1$ | $1$ |

- In Exercise 2, we saw that this dataset is linearly separable after the mapping $\varphi(x) = (1,\; x_1 x_2)$.
- This mapping is quadratic, so it can be "simulated" by the quadratic kernel function $K(u,v) = (1 + u^\top v)^2$.
- **Execute the dual perceptron algorithm** on this dataset with this kernel and learning rate $\eta = 0.1$ from initial weights $\widetilde{w} = 0$ (in ambient space) until convergence.

Updates of dual perceptron with kernel (used throughout):

- $\hat{y}_i \leftarrow \operatorname{sign}\Big(\sum_{j=1}^{n} \lambda_j y_j K\big(x^{(j)}, x^{(i)}\big)\Big)$
- If $(y_i \ne \hat{y}_i)$, then $\lambda_i \leftarrow \lambda_i + 2\eta$

**Solution.**

**Setup:**

- Here we have $n = 4$ dual variables: $\lambda \in \mathbb{R}^4$.
- Initial weights $\widetilde{w} = (0,0,0,0,0,0)$ (in ambient space) correspond to initial dual variables $\lambda = (0,0,0,0)$.
- Each update involves computing $K\big(x^{(j)}, x^{(i)}\big)$ for pairs of samples. Since these don't change throughout the algorithm, we can **pre-compute all $4 \times 4 = 16$ values**.

**Pre-computing the kernel matrix** — example computations:

$$K\big(x^{(1)}, x^{(1)}\big) = \big(1 + (-1,-1)^\top(-1,-1)\big)^2 = \big(1 + (-1)^2 + (-1)^2\big)^2 = 3^2 = 9$$

$$K\big(x^{(1)}, x^{(2)}\big) = \big(1 + (-1,-1)^\top(-1,1)\big)^2 = \big(1 + (-1)^2 + (-1)\cdot 1\big)^2 = 1^2 = 1$$

$$K\big(x^{(1)}, x^{(3)}\big) = \big(1 + (-1,-1)^\top(1,-1)\big)^2 = \big(1 + (-1)\cdot 1 + (-1)^2\big)^2 = 1^2 = 1$$

$$K\big(x^{(1)}, x^{(4)}\big) = \big(1 + (-1,-1)^\top(1,1)\big)^2 = \big(1 + (-1)\cdot 1 + (-1)\cdot 1\big)^2 = (-1)^2 = 1$$

The full kernel matrix $K\big(x^{(i)}, x^{(j)}\big)$:

| $i \backslash j$ | 1 | 2 | 3 | 4 |
|---|---|---|---|---|
| **1** | 9 | 1 | 1 | 1 |
| **2** | 1 | 9 | 1 | 1 |
| **3** | 1 | 1 | 9 | 1 |
| **4** | 1 | 1 | 1 | 9 |

**Execution** (labels: $y = (1, -1, -1, 1)$):

**Round 1, sample $i=1$** — current $\lambda = (0, 0, 0, 0)$:
- $\hat{y}_1 \leftarrow \operatorname{sign}\Big(\sum_{j=1}^{4} \lambda_j y_j K\big(x^{(j)}, x^{(1)}\big)\Big) = \operatorname{sign}\big(0\cdot 1\cdot 9 + 0\cdot(-1)\cdot 1 + 0\cdot(-1)\cdot 1 + 0\cdot 1\cdot 1\big) = \operatorname{sign}(0) = 1$
- $\hat{y}_1 = y_1$ → no update; $\lambda = (0, 0, 0, 0)$

**Round 1, sample $i=2$** — current $\lambda = (0, 0, 0, 0)$:
- $\hat{y}_2 \leftarrow \operatorname{sign}(0) = 1$
- $\hat{y}_2 \ne y_2$ → $\lambda_2 \leftarrow \lambda_2 + 2\eta = 0.2$; $\lambda = (0, 0.2, 0, 0)$

**Round 1, sample $i=3$** — current $\lambda = (0, 0.2, 0, 0)$:
- $\hat{y}_3 \leftarrow \operatorname{sign}\big(0.2 \cdot (-1)\big) = -1$
- $\hat{y}_3 = y_3$ → no update; $\lambda = (0, 0.2, 0, 0)$

**Round 1, sample $i=4$** — current $\lambda = (0, 0.2, 0, 0)$:
- $\hat{y}_4 \leftarrow \operatorname{sign}\big(0.2 \cdot (-1)\big) = -1$
- $\hat{y}_4 \ne y_4$ → $\lambda_4 \leftarrow \lambda_4 + 2\eta = 0.2$; $\lambda = (0, 0.2, 0, 0.2)$

**Round 2, sample $i=1$** — current $\lambda = (0, 0.2, 0, 0.2)$:
- $\hat{y}_1 \leftarrow \operatorname{sign}\big(0.2 \cdot (-1 + 1)\big) = \operatorname{sign}(0) = 1$
- $\hat{y}_1 = y_1$ → no update; $\lambda = (0, 0.2, 0, 0.2)$

**Round 2, sample $i=2$** — current $\lambda = (0, 0.2, 0, 0.2)$:
- $\hat{y}_2 \leftarrow \operatorname{sign}\big(0.2 \cdot (-9 + 1)\big) = \operatorname{sign}(-1.6) = -1$
- $\hat{y}_2 = y_2$ → no update; $\lambda = (0, 0.2, 0, 0.2)$

**Round 2, sample $i=3$** — current $\lambda = (0, 0.2, 0, 0.2)$:
- $\hat{y}_3 \leftarrow \operatorname{sign}\big(0.2 \cdot (-1 + 1)\big) = \operatorname{sign}(0) = 1$
- $\hat{y}_3 \ne y_3$ → $\lambda_3 \leftarrow \lambda_3 + 2\eta = 0.2$; $\lambda = (0, 0.2, 0.2, 0.2)$

**Round 2, sample $i=4$** — current $\lambda = (0, 0.2, 0.2, 0.2)$:
- $\hat{y}_4 \leftarrow \operatorname{sign}\big(0.2 \cdot (-1 - 1 + 9)\big) = \operatorname{sign}(1.4) = 1$
- $\hat{y}_4 = y_4$ → no update; $\lambda = (0, 0.2, 0.2, 0.2)$

**Round 3, sample $i=1$** — current $\lambda = (0, 0.2, 0.2, 0.2)$:
- $\hat{y}_1 \leftarrow \operatorname{sign}\big(0.2 \cdot (-1 - 1 + 1)\big) = \operatorname{sign}(-0.2) = -1$
- $\hat{y}_1 \ne y_1$ → $\lambda_1 \leftarrow \lambda_1 + 2\eta = 0.2$; $\lambda = (0.2, 0.2, 0.2, 0.2)$

**Round 3, sample $i=2$** — current $\lambda = (0.2, 0.2, 0.2, 0.2)$:
- $\hat{y}_2 \leftarrow \operatorname{sign}\big(0.2 \cdot (1 - 9 - 1 + 1)\big) = \operatorname{sign}(-1.6) = -1$
- $\hat{y}_2 = y_2$ → no update; $\lambda = (0.2, 0.2, 0.2, 0.2)$

**Round 3, sample $i=3$** — current $\lambda = (0.2, 0.2, 0.2, 0.2)$:
- $\hat{y}_3 \leftarrow \operatorname{sign}\big(0.2 \cdot (1 - 1 - 9 + 1)\big) = \operatorname{sign}(-1.6) = -1$
- $\hat{y}_3 = y_3$ → no update; $\lambda = (0.2, 0.2, 0.2, 0.2)$

**Round 3, sample $i=4$** — current $\lambda = (0.2, 0.2, 0.2, 0.2)$:
- $\hat{y}_4 \leftarrow \operatorname{sign}\big(0.2 \cdot (1 - 1 - 1 + 9)\big) = \operatorname{sign}(1.6) = 1$
- $\hat{y}_4 = y_4$ → no update; $\lambda = (0.2, 0.2, 0.2, 0.2)$

**Round 4, sample $i=1$** — current $\lambda = (0.2, 0.2, 0.2, 0.2)$:
- $\hat{y}_1 \leftarrow \operatorname{sign}\big(0.2 \cdot (9 - 1 - 1 + 1)\big) = \operatorname{sign}(1.6) = 1$
- $\hat{y}_1 = y_1$ → no update; $\lambda = (0.2, 0.2, 0.2, 0.2)$
- This $\lambda$ correctly classifies all four samples, so **the dual perceptron algorithm halts**.

### Exercise 4 (cont.) – Classifying an Arbitrary Sample

**Question:** how does this classifier classify an arbitrary sample $(x_1, x_2)$?

Classification rule: $\hat{y}(x) = \operatorname{sign}\Big(\sum_{j=1}^{n} \lambda_j y_j K\big(x^{(j)}, x\big)\Big)$ where $K(u,v) = (1 + u^\top v)^2$.

- Dual parameters: $\lambda = (0.2, 0.2, 0.2, 0.2)$

$$\begin{aligned}
\hat{y}(x) &= \operatorname{sign}\Big(\textstyle\sum_{j=1}^{4} \lambda_j y_j K\big(x^{(j)}, x\big)\Big)
= \operatorname{sign}\Big(\textstyle\sum_{j=1}^{4} 0.2\, y_j K\big(x^{(j)}, x\big)\Big)
= \operatorname{sign}\Big(\textstyle\sum_{j=1}^{4} y_j \big(1 + x^\top x^{(j)}\big)^2\Big) \\
&= \operatorname{sign}\big( (1 - x_1 - x_2)^2 - (1 - x_1 + x_2)^2 - (1 + x_1 - x_2)^2 + (1 + x_1 + x_2)^2 \big)
\end{aligned}$$

Collecting terms:

$$\begin{aligned}
\hat{y}(x) = \operatorname{sign}\big(
&\;1 \cdot (1 - 1 - 1 + 1) \\
+&\; x_1^2 \cdot (1 - 1 - 1 + 1) \\
+&\; x_2^2 \cdot (1 - 1 - 1 + 1) \\
+&\; x_1 \cdot (-2 + 2 - 2 + 2) \\
+&\; x_2 \cdot (-2 - 2 + 2 + 2) \\
+&\; x_1 x_2 \cdot (2 + 2 + 2 + 2)\big) \\
=\operatorname{sign}&(8 x_1 x_2) = \operatorname{sign}(x_1 x_2)
\end{aligned}$$

→ **The classifier we found in Exercise 2** ☺

---

# The Radial Base Function (RBF) Kernel

## Common Kernels in Python `sklearn`

| sklearn function | Kernel formula | Decision boundaries |
|---|---|---|
| `linear_kernel(x,y)` | $K(u,v) = u^\top v$ | Linear decision boundaries |
| `polynomial_kernel(x, y, degree, gamma, coeff0)` | $K(u,v; r, \gamma, c) = (\gamma\, u^\top v + c)^r$ | Polynomial-curved decision boundaries |
| `rbf_kernel(x,y, gamma)` | $K(u,v; \gamma) = \exp\{-\gamma \lVert u - v \rVert_2^2\}$ | Smooth decision boundaries around main clusters of points |
| `sigmoid_kernel(x,y, gamma, coeff0)` | $K(u,v; \gamma, c) = \tanh(\gamma\, u^\top v + c)$ | "S-shaped" decision boundaries |

## The RBF Kernel – Recap

$$K(u, v) = \exp\{-\gamma \lVert u - v \rVert_2^2\}$$

- Popular and flexible kernel function.
- Exponentially decreasing in the distance between two samples.
- Creates decision boundaries around "clusters" of samples with the same class.
- Hyperparameter $\gamma$ controls the steepness of decrease.
- The mapping function $\varphi$ that affords this kernel can be shown to map instances to an inner product space of **infinite dimension**.
- We can use this (simple) kernel **without knowing this mapping**.

## Dual SVM with Soft Margins – Recap

The dual SVM optimization problem with **kernel** and **soft margins**:

$$\max_{\lambda \in \mathbb{R}^n} \left\{ \sum_{i=1}^{n} \lambda_i - \frac{1}{2} \sum_{i=1}^{n} \sum_{l=1}^{n} \lambda_l \lambda_i y_l y_i\, K\big(x^{(l)}, x^{(i)}\big) \right\} \; ; \quad \text{s.t. } \sum_{i=1}^{n} \lambda_i y_i = 0 \;\text{ AND }\; \lambda_i \in [0, C]$$

- An SVM solver that solves the problem above can be applied with **any kernel function** (e.g. RBF) and can implement soft margins.
- The **slackness hyperparameter $C$** controls the amount of margin violations — as we saw in the hinge loss.

## RBF Decision Boundaries

$$K(u, v) = \exp\{-\gamma \lVert u - v \rVert_2^2\}$$

*Figure: SVMs trained with an RBF kernel on three different datasets (interleaved moons, a blue cluster enclosed by red points, and irregularly mixed clusters). The dashed gray line marks the non-linear decision boundaries (approximately); the value of the discriminating function $f(x)$ is indicated by color: blue — positive, red — negative. In all three cases the RBF kernel produces smooth boundaries that wrap around the clusters of each class.*

## RBF Hyperparameter $\gamma$

*Figure: SVMs trained on the same dataset with RBF kernels with different values of hyperparameter $\gamma \in \{0.01,\ 0.1,\ 1.0,\ 5.01\}$. As $\gamma$ grows, the boundary changes from a nearly straight smooth curve to complex tight contours enclosing individual points.*

- Small $\gamma$ → simpler and smoother boundary.
- Large $\gamma$ → more complex boundaries (**beware of overfitting!!**).

## RBF with Hard / Soft Margins

*Figures: RBF-kernel SVM ($\gamma = 0.5$) trained on a 2D dataset with an inner cluster of one class surrounded by the other. Contours shown: $f(x) = 1$, $f(x) = 0$ (the decision boundary), and $f(x) = -1$; circled points are samples on the margin. Three values of the slackness parameter $C$ are compared:*

| Setting | Behavior |
|---|---|
| $\gamma = 0.5$; $C = 1{,}000$ | No margin violations; narrow margins |
| $\gamma = 0.5$; $C = 100$ | Few margin violations; slightly wider margins |
| $\gamma = 0.5$; $C = 10$ | Many margin violations; wide margins |

## SVM Hyperparameter Tuning Example

- We wish to classify noisy "8" and "9" digit images from MNIST using SVMs (like what you did in HW #3 with LoR).

*Figure: a 3×3 grid of noisy 28×28 MNIST digit images labeled 8 or 9.*

- Consider two types of decision boundaries:
  - Linear
  - RBF kernel
- Consider different values of slackness hyperparameter $C$ (and hyperparameter $\gamma$ for the RBF kernel).
- Use 5-fold CV to find the configuration that leads to best generalization.

Grid-search code (computes the 5-fold CV accuracy for each combination of kernel — linear or RBF, slackness $C$, and value of $\gamma$):

```python
param_grid = {
    'C': [0.01, 0.1, 1, 2],  # slackness parameter
    'kernel': ['linear', 'rbf'],
    'gamma': [0.0001, 0.001, 0.01, 0.02, 0.05]  # kernel coefficients
}

cv_scores = []
param_combinations = []

for kernel in param_grid['kernel']:
    for C in param_grid['C']:
        if kernel == 'linear':
            gamma_grid = ['scale']
        else:
            gamma_grid = param_grid['gamma']
        for gamma in gamma_grid:
            svm = SVC(C=C, kernel=kernel, gamma=gamma)
            scores = cross_val_score(svm, X_train, y_train, cv=5)
            mean_score = scores.mean()
            cv_scores.append(mean_score)
```

**Results.**

*Figure: heatmap of the CV accuracies computed for all configurations. Linear SVM column (by $C$): $C=0.01 \to 0.907$, $C=0.1 \to 0.877$, $C=1.0 \to 0.859$, $C=2.0 \to 0.859$. RBF-kernel grid (rows $C$, columns $\gamma$): accuracies range from 0.501 (e.g., for $\gamma = 0.05$ or small $C$ with extreme $\gamma$) up to the 0.91–0.92 region for $C \ge 1$ with $\gamma \in [0.0001, 0.02]$; the best cell, highlighted, is 0.927 at $C = 2.0$, $\gamma = 0.01$.*

**The best configuration (with accuracy of 92.7%) is the SVM with RBF kernel with $\gamma = 0.01$ and slackness $C = 2.0$.**

---

*Final slide: Questions?*
