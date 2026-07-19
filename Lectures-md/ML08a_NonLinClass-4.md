# Non-Linear Classification: Mapping to Higher Dimensions & Kernel Functions

*Source: `ML08a_NonLinClass-4.pdf` — CS3141: Machine Learning from Data (2026), Prof. Ilan Gronau & Dr. Alon Kipnis.*

**Overview (deck outline):**
- Binary (linear) classification – recap
- Nonlinear classification by mapping to higher dimensions
- Motivation for Kernel functions
- Kernel Functions

---

## Binary Linear Classification – Recap

Binary linear classification is based on:

- **Numeric data and binary class labels:** $x \in \mathbb{R}^p$ ; $y \in \{+,-\}$
- **Linear discriminant function:**

$$f_{w_0,w}(x) = w_0 + w^\top x \qquad ; \qquad \hat{y}_{w_0,w}(x) = \mathrm{sign}\big(f_{w_0,w}(x)\big)$$

- **Separating hyperplane:**

$$H_{w_0,w} = \left\{ x \in \mathbb{R}^p \;\middle|\; f_{w_0,w}(x) = 0 \right\}$$

*Figure: standard supervised-learning pipeline — a training data matrix ($n$ instances with features and label $y_i$) plus hyperparameters go into training/learning to produce a model/classifier, which maps a test sample $x$ to a predicted label $\hat{y} \in \{+,-\}$; a 3D plot shows a green separating hyperplane between red and blue point classes.*

## Non-Linear Decision Boundaries

- We sometimes wish to consider decision boundaries that are **not hyperplanes** (non-linear).
- This requires **non-linear discriminant functions**.
- We "simulate" a non-linear discriminant function by **mapping the data to higher dimension** (using non-linear functions) and invoking linear classification in that dimension (like we dealt with non-linear regression).

*Figure: three 2D datasets whose classes are separated by curved boundaries — a blob-shaped region, a hyperbola-like "waist" region, and a circle enclosing one class — none of which can be separated by a straight line.*

---

## Nonlinear Classification by Mapping to Higher Dimensions

### Linearly Separable Data – Example

Consider a linearly **separable** dataset in $\mathbb{R}$ (points on a line, $+$ to the left of 4, $-$ to the right):

- This dataset can be linearly separated by $w = (4, -1)$
- Separating point is $H_w = -\frac{w_0}{w_1} = 4$
- Classification is done by $\hat{y} = \mathrm{sign}(4 - 1 \cdot x)$, and yields correct classification of all training samples.

*Figure: number line from 0 to 10 with blue ($+$) points below ~4 and red ($-$) points above ~4.*

### Linearly Inseparable Data – Example 1

Consider a linearly **inseparable** dataset in $\mathbb{R}$:

- In this dataset, $y = - \;\Leftrightarrow\; x \in [a-b,\, a+b]$ for $a=6,\ b=2$ (negatives in an interval, positives on both sides — no single threshold separates them).
- We map data to $\mathbb{R}^2$ using $\varphi(x) = (x, x^2)$ and then show that the data is linearly separable in the mapped space:

$$y = - \;\Leftrightarrow\; x \in [a-b,\, a+b] \;\Leftrightarrow\; (x-a)^2 < b^2$$
$$\Leftrightarrow\; (a^2 - b^2) - 2a \cdot x + 1 \cdot x^2 < 0$$
$$\Leftrightarrow\; w_0 + w_1 \varphi_1(x) + w_2 \varphi_2(x) < 0$$

where $w_0 = a^2 - b^2\ ,\ w_1 = -2a\ ,\ w_2 = 1$.

*Figure: the 1D points plotted in the plane $(x_1 = x,\ x_2 = x^2)$; they lie on a parabola, and a dotted straight line separates the red interval points from the blue points.*

### Mapping to Higher Dim – Example 2

Consider a linearly **inseparable** dataset in $\mathbb{R}^2$:

- In this dataset, $y = + \;\Leftrightarrow\; x_1 x_2 > a$ (for some unknown $a > 0$).
- We map data to $\mathbb{R}^3$ using $\varphi(x_1, x_2) = (x_1, x_2, x_1 x_2)$ and then show that the data is linearly separable in the mapped space:

$$y = + \;\Leftrightarrow\; x_1 x_2 > a \;\Leftrightarrow\; -a + x_1 x_2 > 0$$
$$\Leftrightarrow\; -a + 0 \cdot x_1 + 0 \cdot x_2 + 1 \cdot x_1 x_2 > 0$$
$$\Leftrightarrow\; w_0 + \textstyle\sum_{j=1}^{3} w_j \varphi_j(x_1, x_2) > 0$$

where $w_0 = -a$ , $w_1 = w_2 = 0$ , $w_3 = 1$.

*Figure: 2D scatter where the decision boundary $x_1 x_2 = a$ is a hyperbola; blue ($+$) points lie beyond the hyperbola branches, red ($-$) points between them.*

### Mapping to Higher Dim – Example 3

Consider a linearly **inseparable** dataset in $\mathbb{R}^2$:

- In this dataset, $y = + \;\Leftrightarrow\; x_1^2 + x_2^2 < r^2$ (for some unknown $r > 0$).
- We map data to $\mathbb{R}^4$ using $\varphi(x_1, x_2) = (x_1, x_2, x_1^2, x_2^2)$ and then show that the data is linearly separable in the mapped space:

$$y = + \;\Leftrightarrow\; x_1^2 + x_2^2 < r^2 \;\Leftrightarrow\; r^2 - x_1^2 - x_2^2 > 0$$
$$\Leftrightarrow\; r^2 + 0 \cdot x_1 + 0 \cdot x_2 - 1 \cdot x_1^2 - 1 \cdot x_2^2 > 0$$
$$\Leftrightarrow\; w_0 + \textstyle\sum_{j=1}^{4} w_j \varphi_j(x_1, x_2) > 0$$

where $w_0 = r^2$ , $w_1 = w_2 = 0$ , $w_3 = w_4 = -1$.

*Figure: 2D scatter with the circle $x_1^2 + x_2^2 = r^2$ centered at the origin; blue ($+$) points inside the circle, red ($-$) points outside.*

### Mapping to Higher Dim – Example 4

Consider a linearly **inseparable** dataset in $\mathbb{R}^2$:

- In this dataset, $y = + \;\Leftrightarrow\; (x_1 - a)^2 + (x_2 - b)^2 < r^2$ (for some unknown $r > 0$ and $a, b \in \mathbb{R}$).
- We map data to $\mathbb{R}^4$ using $\varphi(x_1, x_2) = (x_1, x_2, x_1^2, x_2^2)$ (same mapping as Example 3) and then show that the data is linearly separable in the mapped space:

$$y = + \;\Leftrightarrow\; (x_1 - a)^2 + (x_2 - b)^2 < r^2$$
$$\Leftrightarrow\; r^2 - a^2 - b^2 + 2a x_1 + 2b x_2 - x_1^2 - x_2^2 > 0$$
$$\Leftrightarrow\; w_0 + \textstyle\sum_{j=1}^{4} w_j \varphi_j(x_1, x_2) > 0$$

where $w_0 = r^2 - a^2 - b^2$ , $w_1 = 2a\ ,\ w_2 = 2b$ , $w_3 = w_4 = 1$.

*Figure: 2D scatter with the circle $(x_1 - a)^2 + (x_2 - b)^2 = r^2$ centered off-origin; blue ($+$) points inside, red ($-$) points outside.*

### Mapping to Higher Dim – Formulation

If $D = \{(x^{(i)}, y_i)\}_{i=1}^{n}$ is not linearly separable, we can do the following:

- Apply a series of $N$ **non-linear functions** $\varphi_1 \dots \varphi_N$ to each sample:

$$\tilde{x}^{(i)} \;=\; \varphi\big(x^{(i)}\big) \;=\; \Big(\varphi_1\big(x^{(i)}\big), \dots, \varphi_N\big(x^{(i)}\big)\Big) \in \mathbb{R}^N \quad ; \quad \varphi_j : \mathbb{R}^p \to \mathbb{R}$$

- The mapped space, $\mathbb{R}^N$, is called the **ambient space**.
- Apply a linear classification method (Perceptron / SVM / LoR) on $\widetilde{D} = \{(\tilde{x}^{(i)}, y_i)\}_{i=1}^{n}$ to find a separating hyperplane in the ambient space $\mathbb{R}^N$:

$$\widetilde{H}_w = \Big\{ \tilde{x} \;\Big|\; w_0 + \textstyle\sum_{j=1}^{N} w_j \tilde{x}_j = 0 \Big\}$$

- This corresponds to a **non-linear decision boundary** in the original feature space $\mathbb{R}^p$ associated with **a non-linear discriminant function** $f_w(x) = w_0 + \sum_{j=1}^{N} w_j \varphi_j(x)$:

$$H_w = \{ x \mid f_w(x) = 0 \}$$

- The **shape of the decision boundaries** (circle, quadrant, etc.) is determined by the mapping functions $\varphi_1 \dots \varphi_N$.

### Rational Varieties

- A common approach is to use a set $\varphi_1 \dots \varphi_N$ that are **monomials** of the input features (monomial = products of powers).
- Examples: $x_3^5$ , $x_1^3 x_4^2$ , $x_2 x_4^2 x_6$
- Monomials lead to decision boundaries represented by **rational functions** of the features (rational function = ratio of polynomials).
- Examples for $\mathbb{R}^2$:

| Decision boundary | $\varphi(x_1, x_2)$ | Weights ($w$) |
|---|---|---|
| $x_1 x_2 = 3$ | $(1,\, x_1 x_2)$ | $(-3,\, 1)$ |
| $x_1^2 + x_2^2 = 1$ | $(1,\, x_1^2,\, x_2^2)$ | $(1,\, -1,\, -1)$ |
| $x_2 = \dfrac{9}{x_1^2 - 9}$ | $(1,\, x_2,\, x_1^2 x_2)$ | $(9,\, 9,\, -1)$ |

*Figure: three 2D scatter plots showing the corresponding boundaries — a hyperbola ($x_1x_2=3$), a circle ($x_1^2+x_2^2=1$), and a rational curve with vertical asymptotes at $x_1=\pm 3$.*

- Since you don't typically know what the decision boundaries look like, the common approach is to use the set of **all monomials up to a certain degree ($r$)**.
- This is called the **full rational variety** of order $r$.
- For example, if we have two features ($x \in \mathbb{R}^2$):
  - The full rational variety of order $r = 2$ (full quadratic variety):

  $$\varphi(x_1, x_2) = \left(1,\, x_1,\, x_2,\, x_1^2,\, x_2^2,\, x_1 x_2\right)$$

  - The full rational variety of order $r = 3$ (full cubic variety):

  $$\varphi(x_1, x_2) = \left(1,\, x_1,\, x_2,\, x_1 x_2,\, x_1^2,\, x_2^2,\, x_1^2 x_2,\, x_1 x_2^2,\, x_1^3,\, x_2^3\right)$$

- As an accepted practice, we set $\varphi_0(x) = 1$ to correspond to the intercept weight $w_0$.
- The order of the variety ($r$) is typically considered to be a **hyperparameter** selected using cross validation (similar to what we showed for polynomial regression).

### Mapping to Higher Dim – Demo

Example:

- Apply the following mapping $\varphi: \mathbb{R}^2 \to \mathbb{R}^5$:

$$\varphi(x) = (1,\, x_1,\, x_2,\, x_1^2,\, x_2^2,\, x_1 x_2)$$

- Execute the **Perceptron algorithm in the ambient space**.
- The Perceptron algorithm updates the weight vector $w = (w_0 \dots w_5)$ to find a separating hyperplane in $\mathbb{R}^5$:

$$\widetilde{H}_w = \Big\{ \tilde{x} \;\Big|\; w_0 + \textstyle\sum_{j=1}^{5} w_j \tilde{x}_j = 0 \Big\}$$

- The animation shows the resulting non-linear decision boundary in $\mathbb{R}^2$:

$$\left\{ x \;\middle|\; w_0 + w_1 x_1 + w_2 x_2 + w_3 x_1^2 + w_4 x_2^2 + w_5 x_1 x_2 = 0 \right\}$$

- Misclassified samples are highlighted in yellow, and the sample used for the Perceptron update is highlighted in green.

*Figure (demo animation frames): 2D scatter with an inner blue cluster (Class 1) and an outer ring of red points (Class 2); the perceptron in the ambient space gradually learns a closed curved boundary; a header shows the current weight vector, e.g. $w = (0.10, 0.07, -0.01, 0.05, 0.00, -0.01)$ at iteration 1, with many misclassified points ringed in yellow.*

---

## Motivation for Kernel Functions

### Dimensional Explosion

- The dimension of the ambient space ($N$) can be very large.
- For example, the full rational variety of order $r$ has dimension

$$N = \binom{p + r}{r}$$

where $p$ = dimension of original feature space, $N$ = dimension of ambient space.

- This directly affects the efficiency of the algorithm used for finding the linear classifier in the ambient space (e.g., Perceptron, SVM, LoR).

*Figure: plot of $N$ versus $p$ for $r = 3, 4, 5$ — the ambient dimension grows explosively (e.g., over 40,000 for $r=5$ at $p \approx 19$).*

### Kernel Functions – The Idea

- Kernel functions **emulate the operations done by the learning algorithm** (Perceptron / SVM) in the ambient space $\mathbb{R}^N$ using **direct operations in the original feature space** $\mathbb{R}^p$.
- This is done using the **dual form** of these learning algorithms.

*Figure: the feature space $\mathbb{R}^p$ (plane with a curved boundary $\{x \mid w_0 + \sum_{j=1}^{n} w_j\varphi_j(x) = 0\}$) is mapped by $\varphi$ into the ambient space $\mathbb{R}^N$ (cube with linear separator $\widetilde{H}_w = \{\tilde{x} \mid w_0 + \sum_{j=1}^{n} w_j\tilde{x}_j = 0\}$); the kernel $K$ acts directly between pairs of points $x^{(i)}$ in $\mathbb{R}^p$.*

### The Dual Perceptron – Recap

**Original formulation:**
1. Initialize $w \leftarrow 0 \in \mathbb{R}^p$
2. Iterate until termination:
   - For $i = 1 \dots n$:
     - $\hat{y}_i \leftarrow \mathrm{sign}\big(w^\top x^{(i)}\big)$
     - If $(y_i \neq \hat{y}_i)$, then $w \leftarrow w + 2\eta\, y_i\, x^{(i)}$

**Dual formulation:**
1. Initialize $\lambda \leftarrow 0 \in \mathbb{R}^n$
2. Iterate until termination:
   - For $i = 1 \dots n$:
     - $\hat{y}_i \leftarrow \mathrm{sign}\Big(\sum_{l=1}^{n} \lambda_l\, y_l \Big( {x^{(l)}}^\top x^{(i)} \Big)\Big)$
     - If $(y_i \neq \hat{y}_i)$, then $\lambda_i \leftarrow \lambda_i + 2\eta$

- **Prediction** in the dual perceptron involves taking **inner products** of pairs of samples: $\sum_{l=1}^{n} \lambda_l y_l \big({x^{(l)}}^\top x^{(i)}\big)$ (which is equal to $w^\top x^{(i)}$).
- **Update** in the dual perceptron is trivial — either add $2\eta$ to $\lambda_i$ or not.

### The Dual SVM – Recap

- The **primal** SVM with soft margins:

$$\min_{\substack{(w_0, w) \in \mathbb{R}^{p+1} \\ \xi \in \mathbb{R}^n ;\ \xi \geq 0}} \left\{ \frac{1}{2}\|w\|^2 + C \sum_{i=1}^{n} \xi_i \right\} \; ; \;\; \text{s.t. } y_i\big(w^\top x^{(i)} + w_0\big) \geq 1 - \xi_i \;\; \forall i = 1 \dots n$$

- The **dual** SVM with soft margins:

$$\max_{\lambda \in \mathbb{R}^n} \left\{ \sum_{i=1}^{n} \lambda_i - \frac{1}{2} \sum_{i=1}^{n} \sum_{l=1}^{n} \lambda_l \lambda_i y_l y_i \Big({x^{(l)}}^\top x^{(i)}\Big) \right\} \; ; \;\; \text{s.t. } \sum_{i=1}^{n} \lambda_i y_i = 0 \;\text{ AND }\; \lambda_i \in [0, C]$$

- The objective function of the dual SVM involves taking **inner products** of pairs of samples ${x^{(l)}}^\top x^{(i)}$ as well.

### Kernel Function Motivation

- The dual Perceptron update (for sample $x^{(i)}$):
  - $\hat{y}_i \leftarrow \mathrm{sign}\Big(\sum_{l=1}^{n} \lambda_l y_l \big({x^{(l)}}^\top x^{(i)}\big)\Big)$
  - If $(y_i \neq \hat{y}_i)$, then $\lambda_i \leftarrow \lambda_i + 2\eta$
- The dual SVM with soft margins (objective above) — both use inner products of samples.
- Applying these algorithms on the ambient space ($\tilde{x} \in \mathbb{R}^N$) involves taking **inner products of mapped samples** ${\tilde{x}^{(l)\top}} \tilde{x}^{(i)}$.
- A **kernel function** enables computation of this inner product directly from the samples in the original feature space ($x \in \mathbb{R}^p$):

$$K\big(x^{(l)}, x^{(i)}\big) \;=\; {\tilde{x}^{(l)\top}} \tilde{x}^{(i)}$$

- This can be **much more efficient** than computing the inner product in the high-dimensional ambient space.

---

## Kernel Functions

### Kernel Function – Definition

- A function $K: \mathbb{R}^p \times \mathbb{R}^p \to \mathbb{R}$ is said to be a **kernel function** for a mapping function $\varphi: \mathbb{R}^p \to \mathbb{R}^N$ iff

$$K(u, v) = \varphi(u)^\top \varphi(v) \quad \forall u, v \in \mathbb{R}^p$$

- In such a case, the mapping function $\varphi$ is said to **afford the kernel** $K$.

*Figure: same feature-space/ambient-space diagram — points $x^{(i)}, x^{(l)}$ in $\mathbb{R}^p$ are mapped by $\varphi$ to $\tilde{x}^{(i)}, \tilde{x}^{(l)}$ in $\mathbb{R}^N$; the kernel $K$ computed between the original points equals the inner product of the mapped points.*

### Kernel Function – Example (Full Quadratic Variety)

- Say we wish to consider the **full quadratic variety** for $x \in \mathbb{R}^p$, which includes all monomials of type $x_j\ ,\ x_j^2\ ,\ x_j x_l$.
- This can be achieved by the following mapping:

$$\varphi(x) = \left(1,\, x_1, \dots, x_p,\;\; x_1, x_1^2, \dots x_1 x_p,\;\; x_2, x_2 x_1 \dots x_2 x_p,\; \dots\dots\;\; x_p, x_p x_1 \dots x_p^2\right)$$
$$= \big( x_j x_l \;\big|\; j, l = 0 \dots p \big) \qquad \text{(assuming the convention } x_0 = 1\text{)}$$

- Note that the dimension of the ambient space is $N = (p+1)^2$.
- There is redundancy in this representation, since $x_j x_l = x_l x_j$, but this will simplify the analysis we do next.

**Claim:** The function $K: \mathbb{R}^p \times \mathbb{R}^p \to \mathbb{R}$ below is a kernel for this mapping:

$$K(u, v) = \left(1 + u^\top v\right)^2$$

- Note that computing $\varphi(u)^\top \varphi(v)$ requires $O(p^2)$ time, while $K(u,v)$ can be computed in $O(p)$ time.

**Proof:** For $u, v \in \mathbb{R}^p$, we denote $\tilde{u} := \varphi(u),\ \tilde{v} := \varphi(v) \in \mathbb{R}^N$ and get:

$$\varphi(u)^\top \varphi(v) \;=\; \tilde{u}^\top \tilde{v} \;=\; \sum_{i=1}^{N} \tilde{u}_i \tilde{v}_i \;=\; \sum_{j,l=0}^{p} u_j u_l v_j v_l$$

On the other hand:

$$K(u,v) = (1 + u^\top v)^2 \;=\; \Big(1 + \sum_{j=1}^{p} u_j v_j\Big)^2 \;=\; \Big(\sum_{j=0}^{p} u_j v_j\Big)^2$$
$$= \Big(\sum_{j=0}^{p} u_j v_j\Big)\Big(\sum_{l=0}^{p} u_l v_l\Big) \;=\; \sum_{j,l=0}^{p} u_j u_l v_j v_l \;=\; \varphi(u)^\top \varphi(v) \qquad \blacksquare$$

**Demonstration for $x \in \mathbb{R}^2$:**

- $\varphi(u) = \tilde{u} = \left(1,\, u_1,\, u_2,\;\; u_1,\, u_1^2,\, u_1 u_2,\;\; u_2,\, u_1 u_2,\, u_2^2\right) \in \mathbb{R}^9$
- $\varphi(u)^\top \varphi(v) = 1 + u_1 v_1 + u_2 v_2 + u_1 v_1 + u_1^2 v_1^2 + u_1 u_2 v_1 v_2 + u_2 v_2 + u_1 u_2 v_1 v_2 + u_2^2 v_2^2$
  $$= 1 + u_1^2 v_1^2 + u_2^2 v_2^2 + 2 u_1 v_1 + 2 u_2 v_2 + 2 u_1 u_2 v_1 v_2$$
- $(1 + u^\top v)^2 = (1 + u_1 v_1 + u_2 v_2)^2 = 1 + u_1^2 v_1^2 + u_2^2 v_2^2 + 2u_1 v_1 + 2u_2 v_2 + 2u_1 u_2 v_1 v_2 = \varphi(u)^\top \varphi(v)$ ✓

### Polynomial Kernels

- We established that a kernel for the **full quadratic variety** is:

$$K(u, v) = \left(1 + u^\top v\right)^2$$

- More generally, a kernel for the **full rational variety** of degree $r$ is:

$$K(u, v) = \left(1 + u^\top v\right)^r$$

- It is common to add an intercept term $c \in \mathbb{R}$ to control the relative effect of monomials of different degrees:

$$K(u, v) = \left(c + u^\top v\right)^r$$

- $c = 0$ → **homogenous polynomial kernel**
- $c > 0$ → **non-homogenous polynomial kernel**
- Higher $c$ applies larger "weight" on lower-degree monomials.
- Typically, we set $c = 1$ by default and treat it as a hyperparameter, which can be tuned using cross-validation.

### Using Kernel in the Dual Perceptron

1. **Select a kernel function** $K: \mathbb{R}^p \times \mathbb{R}^p \to \mathbb{R}$ based on the type of decision boundaries we wish to find.
   Example: $K(u, v) = (c + u^\top v)^r$ for rational decision boundaries.
2. **Execute the dual perceptron algorithm with kernel $K$:**
   - Initialize $\lambda \leftarrow 0 \in \mathbb{R}^n$
   - Iterate until termination:
     - For $i = 1 \dots n$:
       - $\hat{y}_i \leftarrow \mathrm{sign}\Big(\sum_{l=1}^{n} \lambda_l\, y_l\, K\big(x^{(l)}, x^{(i)}\big)\Big)$
       - If $(y_i \neq \hat{y}_i)$, then $\lambda_i \leftarrow \lambda_i + 2\eta$

- The term $K\big(x^{(l)}, x^{(i)}\big)$ replaces the inner product $\varphi\big(x^{(l)}\big)^\top \varphi\big(x^{(i)}\big)$ and is typically much more efficient to compute.
- For example, if we wish to apply a rational mapping with degree $r$:
  - The ambient space of the mapping function $\varphi$ has dimension $N = \binom{p+r}{r}$
  - So, $\varphi\big(x^{(l)}\big)^\top \varphi\big(x^{(i)}\big)$ is computed in $\mathcal{O}\Big(\binom{p+r}{r}\Big)$ time.
  - However, $K\big(x^{(l)}, x^{(i)}\big) = (c + u^\top v)^r$ can be computed in $\mathcal{O}(p)$ time (and does not depend on $r$!!).

### Dual Perceptron w. Kernel – Demo

- Use quadratic kernel: $K(u,v) = \left(1 + u^T v\right)^2$
- Decision boundary in $\mathbb{R}^2$:

$$\left\{ x \;\middle|\; w_0 + w_1 2x_1 + w_2 2x_2 + w_3 x_1^2 + w_4 x_2^2 + w_5 2 x_1 x_2 = 0 \right\}$$

*Figure (demo): left panel — the ring dataset with the evolving decision boundary and current weight vector; right panel — bar plot of the dual variables $\lambda_1 \dots \lambda_n$ ("alpha value" per data-point index), which the algorithm increments on misclassification.*

**Considering polynomial kernels with different degree ($r$):**

- Quadratic kernel: $K(u,v) = (1 + u^T v)^2$, $r = 2$
- Cubic kernel: $K(u,v) = (1 + u^T v)^3$, $r = 3$

*Figure (demo): two runs side by side on the same ring dataset — one with the quadratic kernel and one with the cubic kernel — each showing the decision boundary in $\mathbb{R}^2$ and the corresponding dual variables $\lambda_1 \dots \lambda_n$; the kernel degree changes the family of boundaries the algorithm can produce.*

### Using Kernel in the Dual SVM

The dual SVM with soft margins and kernel function $K$:

$$\max_{\lambda \in \mathbb{R}^n} \left\{ \sum_{i=1}^{n} \lambda_i - \frac{1}{2} \sum_{i=1}^{n} \sum_{l=1}^{n} \lambda_l \lambda_i y_l y_i\, K\big(x^{(l)}, x^{(i)}\big) \right\} \; ; \;\; \text{s.t. } \sum_{i=1}^{n} \lambda_i y_i = 0 \;\text{ AND }\; \lambda_i \in [0, C]$$

- The term $K\big(x^{(l)}, x^{(i)}\big)$ replaces the inner product $\varphi\big(x^{(l)}\big)^\top \varphi\big(x^{(i)}\big)$ and is typically much more efficient to compute.
- The use of a kernel function **does not affect the optimization process**, since this mostly involves making small updates to the dual optimization variables $\lambda_1 \dots \lambda_n$.
- The **size of the support**, which is the number of samples that lie exactly on the margin, depends on the dimension of the ambient space (it's typically $N + 1$).
- The **margin has constant width in the ambient space**, but might not have constant width in the feature space.

*Figure: 2D dataset with a linear separator and margin band; support samples ($\lambda_i > 0$) highlighted on the margin.*

### More Kernel Functions — RBF Kernel

- Recall the definition: $K: \mathbb{R}^p \times \mathbb{R}^p \to \mathbb{R}$ is a kernel function for a mapping $\varphi: \mathbb{R}^p \to \mathbb{R}^N$ iff $K(u,v) = \varphi(u)^\top \varphi(v)\ \ \forall u, v \in \mathbb{R}^p$.
- It is possible to define a kernel $K: \mathbb{R}^p \times \mathbb{R}^p \to \mathbb{R}$ **without having an explicit mapping function** $\varphi: \mathbb{R}^p \to \mathbb{R}^N$ in mind.
- **Example:** the **radial base function (RBF)** is a very popular kernel:

$$K(u, v) = \exp\!\left\{ -\gamma \|u - v\|_2^2 \right\}$$

  - Exponentially decreasing in the distance between two samples (like the density of a normal distribution).
  - Hyperparameter $\gamma$ controls the steepness of decrease.
  - The mapping function $\varphi$ that *affords* this kernel can be shown to map instances to an **inner product space of infinite dimension**.
  - We can use this (simple) kernel without knowing this mapping.

### Dual Perceptron w. RBF Kernel – Demo

- Use RBF kernel: $K(u,v) = \exp\{-\gamma \|u - v\|_2^2\}$ ; $\gamma = 0.125$
- Decision boundary in $\mathbb{R}^2$:

$$\left\{ x \;\middle|\; \textstyle\sum_{i=1}^{n} \lambda_i y_i K\big(x, x^{(i)}\big) = 0 \right\}$$

*Figure (demo): the ring dataset again — the RBF-kernel dual perceptron forms a smooth closed boundary around the inner cluster; right panel shows the dual variables $\lambda_1 \dots \lambda_n$.*

### Mercer's Theorem

- **Mercer's theorem** (1909) provides a condition for establishing that $K: \mathbb{R}^p \times \mathbb{R}^p \to \mathbb{R}$ is a **valid kernel** without having to specify a mapping function that affords it.

*(James Mercer, British mathematician, 1883–1932.)*

### Common Kernels in Python sklearn

| sklearn function | Kernel | Decision boundaries |
|---|---|---|
| `linear_kernel(x,y)` | $K(u,v) = u^\top v$ | Linear decision boundaries |
| `polynomial_kernel(x, y, degree, gamma, coeff0)` | $K(u,v;\, r, \gamma, c) = \left(\gamma\, u^\top v + c\right)^r$ | Polynomial-curved decision boundaries |
| `rbf_kernel(x,y, gamma)` | $K(u,v;\, \gamma) = \exp\{-\gamma \|u - v\|_2^2\}$ | Smooth decision boundaries around main clusters of points |
| `sigmoid_kernel(x,y, gamma, coeff0)` | $K(u,v;\, \gamma, c) = \tanh\left(\gamma\, u^\top v + c\right)$ | "S-shaped" decision boundaries |

In practice, kernel functions are typically used in **SVMs** (via the dual SVM with soft margin).

---

## Non-Linear Classification via Mapping and Kernels – Summary

- Non-linear classification can be achieved by applying a **non-linear mapping** from the feature space to an **ambient space**:

$$\varphi : \mathbb{R}^p \to \mathbb{R}^N \quad \text{(typically } N > p\text{)}$$

- Data that is not linearly separable in the feature space $\mathbb{R}^p$ may be linearly separable in the ambient space $\mathbb{R}^N$.
- We can apply any linear classification learning algorithm (e.g., SVM, Perceptron, LoR) to find a linear classifier in the ambient space $\mathbb{R}^N$.
- The choice of the mapping determines the shape of the decision boundaries in the feature space $\mathbb{R}^p$.
- The most common and efficient way to apply non-linear mappings is via **kernel functions**:

$$K(u, v) = \varphi(u)^\top \varphi(v)$$

- This can be done using **dual SVM** (or dual Perceptron), where the training procedure involves computing inner products of samples.
- The **complexity of the kernel** (e.g., degree in polynomial kernels) should be treated as a **hyperparameter** and tuned using **cross-validation** to avoid overfitting.

## Cover's Theorem

> "A complex pattern classification problem, cast in a high dimensional space nonlinearly, is increasingly more likely to be linearly separable."

Cover, T.M., *Geometrical and Statistical properties of systems of linear inequalities with applications in pattern recognition.* IEEE Transactions on Electronic Computers, 1965.

*(Thomas M. Cover, American statistician and information theorist, 1938–2012.)*
