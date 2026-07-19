# Linear Classification

> Source: Recitation 05 slide deck — `05 - LinearClassification.pdf` (63 pages), Machine Learning from Data, Reichman University.

## Agenda

1. Linear classifiers and their geometry
2. Linear separability
3. The Perceptron algorithm
4. Least mean squares (LMS) linear classifier
5. Logistic regression

## The Data

We analyze the same dataset in $\mathbb{R}^2$ for which we constructed decision trees (last week):

| id | $x_1$ | $x_2$ | $y$ |
|----|-------|-------|-----|
| 1  | 1 | 3 | B |
| 2  | 2 | 4 | B |
| 3  | 2 | 5 | B |
| 4  | 3 | 4 | B |
| 5  | 3 | 5 | B |
| 6  | 5 | 2 | B |
| 7  | 4 | 5 | R |
| 8  | 4 | 7 | R |
| 9  | 5 | 4 | R |
| 10 | 6 | 4 | R |
| 11 | 7 | 1 | R |
| 12 | 7 | 2 | R |

*Figure: scatter plot of the 12 samples in the $(x_1, x_2)$ plane — 6 blue points (mostly lower-left) and 6 red points (mostly upper-right), with some overlap in the middle.*

### Recall from last week (decision trees on this data)

- **Optimal split according to one feature:** root split $x_1 \sim 3.5$ ($<$ → Blue, $>$ → Red), with $\text{IG} = 0.655$. *Figure: vertical line at $x_1 \approx 3.5$ splitting the plane.*
- **Tree with zero training error:** root $x_1 \sim 3.5$ ($\text{IG}=0.655$); $<$ → Blue; $>$ → node $x_2 \sim 3$ ($\text{IG}=0.123$); $>$ → Red; $<$ → node $x_1 \sim 6$ ($\text{IG}=0.918$); $<$ → Blue, $>$ → Red. *Figure: axis-aligned splits partitioning the plane into rectangles.*
- **Depth-2 tree with zero training error:** root $x_2 \sim 2.5$ ($\text{IG}=0.027$); $<$ → node $x_1 \sim 6$ ($\text{IG}=0.918$) with $<$ → Blue, $>$ → Red; $>$ → node $x_1 \sim 3.5$ ($\text{IG}=0.991$) with $<$ → Blue, $>$ → Red.

### From trees to linear classifiers

Today we consider **linear classifiers** for this dataset. A linear classifier splits the space into two using a **separating hyperplane**:

$$H_{w_0,w} = \{\, x \in \mathbb{R}^p \mid w_0 + w^\top x = 0 \,\}$$

- The hyperplane is defined by weights $w_0 \in \mathbb{R}$, $w \in \mathbb{R}^p$.
- This split considers a **general linear combination of features**, and not just one feature like in decision trees. *Figure: a slanted line separating the blue and red points.*

## Recap — Binary Linear Classification

- Consider a linear function defined by weights $w_0 \dots w_p$:

$$f_{w_0,w}(x) = w_0 + \sum_{i=1}^{p} w_i x_i = w_0 + w^\top x$$

  [here, we separate the bias term $w_0$ from the remaining weights $w \in \mathbb{R}^p$]

- The function $f_{w_0,w}$ is used as a **discriminant function** for classification:

$$\hat{y}_{w_0,w}(x) = \begin{cases} + & f_{w_0,w}(x) \ge 0 \\ - & f_{w_0,w}(x) < 0 \end{cases}$$

*Figure: a 3D point cloud of red and blue points separated by a green plane — a separating hyperplane in $\mathbb{R}^3$.*

## Exercise 1 — Empirical risk of four linear classifiers

Consider the four linear classifiers defined by the following sets of weights:

1. $w_0 = 0,\; w_1 = 2,\; w_2 = -2$
2. $w_0 = 0,\; w_1 = -1,\; w_2 = 1$
3. $w_0 = 15,\; w_1 = -2,\; w_2 = -2$
4. $w_0 = -8,\; w_1 = 1,\; w_2 = 1$

Determine the empirical risk (average error) of each of these classifiers on this dataset, when considering **Blue as positive** and **Red as negative**.

### Classifier 1: $w_0 = 0, w_1 = 2, w_2 = -2$

- Determine the separating line:

$$H_w = \{(x_1,x_2) \mid w_0 + w_1 x_1 + w_2 x_2 = 0\} = \{(x_1,x_2) \mid 2x_1 - 2x_2 = 0\} = \{(x_1,x_2) \mid x_1 = x_2\}$$

- Which side of the line is classified as positive, and which as negative? Apply the discriminant function $f_w(x) = w_0 + w_1 x_1 + w_2 x_2$ on some samples:
  - $f_w((3,4)) = 0 + 2\cdot 3 - 2 \cdot 4 = -2 < 0$
  - $f_w((5,2)) = 0 + 2\cdot 5 - 2 \cdot 2 = 6 > 0$
- So samples **above** the line are classified as $-$ and samples **below** the line are classified as $+$.
- **Empirical risk: $\frac{9}{12} = 0.75$** (bad)
- Plot the vector $(w_1, w_2)$: this vector is **orthogonal to $H_w$** and it **points in the direction of positive classification** (below the line here). *Figure: line $x_1=x_2$ with arrow $(2,-2)$ pointing down-right.*

### Classifier 2: $w_0 = 0, w_1 = -1, w_2 = 1$

- Separating line:

$$H_w = \{(x_1,x_2) \mid -x_1 + x_2 = 0\} = \{(x_1,x_2) \mid x_1 = x_2\}$$

- This is the **same separating line as classifier 1** (with $w_0=0, w_1=2, w_2=-2$), because the two weight vectors are **proportional**.
- Using the vector $(w_1, w_2) = (-1, 1)$ we determine that this classifier classifies samples **above** the line as $+$.
- **Empirical risk: $\frac{3}{12} = 0.25$** (better)

### Classifier 3: $w_0 = 15, w_1 = -2, w_2 = -2$

- Separating line:

$$H_w = \{(x_1,x_2) \mid w_0 + w_1x_1 + w_2x_2 = 0\} = \{(x_1,x_2) \mid 15 - 2x_1 - 2x_2 = 0\} = \{(x_1,x_2) \mid x_1 + x_2 = 7.5\}$$

- Direction of positive classification according to $(w_1, w_2) = (-2,-2)$: below-left of the line.
- **Empirical risk: $\frac{1}{12} = 0.08$** (very good)

### Classifier 4: $w_0 = -8, w_1 = 1, w_2 = 1$

- Separating line:

$$H_w = \{(x_1,x_2) \mid x_1 + x_2 = 8\}$$

- Direction of positive classification according to $(w_1,w_2) = (1,1)$: above-right of the line.
- There are **two samples that fall exactly on the separating line**. How are they classified?
  - This is something we need to decide beforehand; **the convention is $+$**.
  - Either way, exactly one of these two samples is classified correctly.
- **Empirical risk: $\frac{11}{12} = 0.92$** (very bad)

## Exercise 2 — Linear separability

**Is this dataset linearly separable?** If not — explain why; if yes — specify the weights of a linear classifier that classifies all samples correctly.

**Solution:**

- **Yes, it is.** There is a line that separates the two classes (draw one such line). *Figure: a line through points $(7,0)$ and $(2,7)$ separating all blue points from all red points.*
- What are appropriate weights associated with this classifier?
  - Determine the line equation by using two points on the line, $(7,0)$ and $(2,7)$:

$$H_w = \{(x_1,x_2) \mid 7x_1 + 5x_2 = 49\}$$

  - Determine the direction of correct classification: $w_1, w_2 < 0$ (positive/blue side is below-left).
- Appropriate weights for this classifier:

$$w = (49, -7, -5)$$

- Note that **any positive scaling of this weight vector yields the exact same classification outcome**.

## Exercise 3 — The Perceptron algorithm

**Task:** Apply one round of the Perceptron algorithm on this dataset with learning rate $\eta = 0.05$, starting from initial weight vector $w = (0, -1, 1)$.

**Preprocessing:** before applying the Perceptron algorithm, map the classes to $(-1, 1)$, i.e. $\forall i,\; y_i \in \{-1, 1\}$: Blue $: 1$, Red $: -1$.

**Recall the Perceptron algorithm:**

- Repeat until convergence:
  - For each training sample $(x^{(i)}, y_i) \in D$:   *(one full pass = one "round")*
    1. Compute classification error:
       $$z_i = \operatorname{sign}\left(w^{(t)\top} x^{(i)}\right) - y_i \;\in \{-2, 0, 2\}$$
    2. If $z_i \neq 0$, update weights:
       $$w^{(t+1)} \leftarrow w^{(t)} - \eta\, z_i\, x^{(i)}$$

(Here samples are written in homogeneous form $x^{(i)} = (1, x_1, x_2)$, so the bias is included in $w$.)

*Figure: initial separating line of $w = (0,-1,1)$ is the line $x_1 = x_2$, with $(w_1,w_2) = (-1,1)$ pointing up-left (positive side above the line).*

**One round, traversing samples left→right, bottom→top:**

- Sample $(1, 1, 3)$ is correctly classified, with $\operatorname{sign}(w^\top x^{(i)}) = y_i = 1$. So $z_i = 0$ and $w$ is not updated.
- Same with samples $(1,2,4)$, $(1,2,5)$, $(1,3,4)$, $(1,3,5)$ — no update.
- Sample $(1, 4, 5)$ (a red point) is **misclassified**, with $\operatorname{sign}(w^\top x^{(i)}) = 1$ but $y_i = -1$. So $z_i = 2$ and weights are updated:
  $$w \leftarrow w - \eta\, z_i\, x^{(i)} = (0,-1,1) - 0.05 \cdot 2 \cdot (1,4,5) = (-0.1, -1.4, 0.5)$$
  *Figure: the separating line rotates from $x_1=x_2$ (gray) to a steeper line for $w=(-0.1,-1.4,0.5)$ (green).*
- Sample $(1, 4, 7)$ is correctly classified, with $\operatorname{sign}(w^\top x^{(i)}) = y_i = -1$, so $z_i = 0$ and $w$ is not updated.
  - Note that this sample was **not** correctly classified under the weight vector at the beginning of this round ($w = (0,-1,1)$).
- Sample $(1, 5, 2)$ (a blue point) is **misclassified**, with $\operatorname{sign}(w^\top x^{(i)}) = -1$ but $y_i = 1$. So $z_i = -2$ and weights are updated:
  $$w \leftarrow w - \eta\, z_i\, x^{(i)} = (-0.1, -1.4, 0.5) + 0.05 \cdot 2 \cdot (1,5,2) = (0, -0.9, 0.7)$$
  *Figure: the line rotates back somewhat, from $w=(-0.1,-1.4,0.5)$ (gray) to $w=(0,-0.9,0.7)$ (green).*
- Sample $(1, 5, 4)$ is correctly classified, with $\operatorname{sign}(w^\top x^{(i)}) = y_i = -1$, so $z_i = 0$ and $w$ is not updated.
- Same with samples $(1,6,4)$, $(1,7,1)$, $(1,7,2)$ — no update.
- **All samples have been traversed and the round has ended.** Over the round the weights moved:
  $$(0,-1,1) \;\to\; (-0.1,-1.4,0.5) \;\to\; (0,-0.9,0.7)$$
  *Figure: end-of-round summary showing initial line $w=(0,-1,1)$ (gray) and final line $w=(0,-0.9,0.7)$ (green).*

### Perceptron Execution — Cont'd

- We executed the Perceptron algorithm with the same initial weights $(0,-1,1)$ with a smaller learning rate $\eta = 0.01$ until convergence.
- The algorithm converges to solution $w = (3.55, -0.59, -0.21)$ after **282 rounds**.
- This linear classifier **correctly classifies all samples**.
- The Perceptron is **guaranteed to converge to a separating line when the data is linearly separable** (and $\eta$ is sufficiently small).
- But what happens when the data is **not** linearly separable...?

*Figure: initial line $w^{(0)}=(0,-1,1)$ (gray) vs. converged separating line $w=(3.55,-0.59,-0.21)$ (green) that separates all blue from red points.*

### Perceptron Convergence (non-separable data)

- We moved one positive sample from $(1,3)$ to $(5,6)$ (making the data non-separable) and ran the algorithm with the same initial weights $(0,-1,1)$ and learning rate $\eta = 0.01$ until convergence.
- The algorithm reaches solution $w = (5, -0.98, -0.01)$ after **400 rounds** and **oscillates around this solution** (it does not converge).
- Note that there are **better solutions than this** (with only one classification error).

*Figure: the reached line $w=(5,-0.98,-0.01)$ is nearly vertical at $x_1 = 5$; the moved sample at $(5,6)$ is highlighted.*

## The Least Mean Squares (LMS) Classifier — Recap

A simple linear classifier based on **linear regression**.

**The idea:**

- Map positive class to $+1$ and negative class to $-1$.
- Treat the labels as numeric and use **linear regression** to fit a linear function $f_{(w_0,w)}$ to the training data.
- Classify new samples by $\hat{y}_{w_0,w}(x) = \operatorname{sign}\left(f_{(w_0,w)}(x)\right)$.

**Training:**

- Data: $D = \{(x^{(i)}, y_i)\}_{i=1}^n$; $\; x^{(i)} \in \mathbb{R}^p$; $\; y_i \in \{-1, 1\}$.
- Minimize the mean squared error (MSE) loss:

$$\bar{J}(w_0, w; D) = \frac{1}{n}\sum_{i=1}^{n}\left(f_{(w_0,w)}(x^{(i)}) - y_i\right)^2 = \frac{1}{n}\sum_{i=1}^{n}\left(w_0 + w^\top x^{(i)} - y_i\right)^2$$

- Minimization can be achieved via **gradient descent** or the **pseudoinverse method**.

*Figure: a separating line $H_{(w_0,w)}$ (solid black) with dotted parallel lines through the blue points ($+1$ level) and the red points ($-1$ level) — regression fits the labels as numeric targets.*

## Exercise 4 — One GD step for LMS

**Task:** Apply one update step of the GD algorithm for least mean squares (LMS) on this dataset with learning rate $\eta = 0.05$, starting from initial weight vector $w = (0, -1, 1)$.

**Recall the GD algorithm for LMS:**

- Repeat until convergence:
  1. Compute error vector: $\quad z = Xw^{(t)} - y$
  2. Compute gradient of MSE: $\quad \nabla\bar{J}(w^{(t)}; D) = \frac{2}{n} X^\top z$
  3. Update weights: $\quad w^{(t+1)} \leftarrow w^{(t)} - \eta \nabla\bar{J}(w^{(t)}; D)$

### Step 1: Compute the error vector $z = Xw^{(t)} - y$

First compute $Xw$ (rows of $X$ in homogeneous form $(1, x_1, x_2)$):

$$Xw = \begin{pmatrix} 1&1&3\\ 1&2&4\\ 1&2&5\\ 1&3&4\\ 1&3&5\\ 1&5&2\\ 1&4&5\\ 1&4&7\\ 1&5&4\\ 1&6&4\\ 1&7&1\\ 1&7&2 \end{pmatrix} \begin{pmatrix} 0\\-1\\1 \end{pmatrix} = \begin{pmatrix} 2\\2\\3\\1\\2\\-3\\1\\3\\-1\\-2\\-6\\-5 \end{pmatrix}$$

- Recall that the distance of a sample $x$ from the line is given by $\dfrac{w^\top x}{\lVert (w_1,w_2) \rVert}$. Here, $\lVert (w_1, w_2) \rVert = \sqrt{2}$.
  *Figure: dashed lines parallel to the separating line at levels $w^\top x = 2, 1, 0, -1, -2$ — the entries of $Xw$ are the (unnormalized) signed distances of the samples from the line.*

Then subtract $y$ (with Blue $\to +1$, Red $\to -1$):

$$z = Xw - y = \begin{pmatrix} 2\\2\\3\\1\\2\\-3\\1\\3\\-1\\-2\\-6\\-5 \end{pmatrix} - \begin{pmatrix} 1\\1\\1\\1\\1\\1\\-1\\-1\\-1\\-1\\-1\\-1 \end{pmatrix} = \begin{pmatrix} 1\\1\\2\\0\\1\\-4\\2\\4\\0\\-1\\-5\\-4 \end{pmatrix}$$

- Each entry of $z$ corresponds to the (normalized) distance of the sample from the parallel line $+1$ or $-1$, depending on the class label of the sample. *Figure: dashed blue line at level $w^\top x = 1$ and dashed red line at level $w^\top x = -1$, with sample-to-line distances marked.*

### Step 2: Compute the gradient of the MSE

$$\nabla\bar{J}(w^{(t)}; D) = \frac{2}{n} X^\top z = \frac{1}{6}\begin{pmatrix} -3\\-55\\35 \end{pmatrix}$$

- The gradient is a **linear combination of the samples**.
- Each sample is multiplied by $\frac{2}{n} z_i$.
- The influence of each sample is **proportional to its distance from line $-1$ or $+1$** (depending on its class).

### Step 3: Update the weights

$$w^{(t+1)} \leftarrow w^{(t)} - \eta \nabla\bar{J}(w^{(t)}; D) = (0,-1,1) - 0.05 \cdot \tfrac{1}{6}(-3,-55,35) = \tfrac{1}{120}(3,-65,85) \approx (0.025, -0.542, 0.708)$$

So after one step: $(0,-1,1) \;\to\; (0.025, -0.542, 0.708)$.

**Effect on the loss** (MSE $= \frac{1}{12}\lVert z \rVert^2$):

- Before: $z = (1, 1, 2, 0, 1, -4, 2, 4, 0, -1, -5, -4)$, MSE $= 7.08$.
- After: $z = (0.6, 0.8, 1.5, 0.2, 0.9, -2.3, 2.4, 3.8, 1.2, 0.6, -2.1, -1.4)$, MSE $= 3.11$.

*Figure: the line rotates from $w=(0,-1,1)$ (gray) to the shallower line $w=(0.025,-0.542,0.708)$ (green).*

### LMS Execution — Cont'd

- We executed GD for LMS with the same initial weights $(0,-1,1)$ with a smaller learning rate $\eta = 0.01$ until convergence.
- The algorithm converges to solution $w = (9.96, -1.66, -0.83)$ after **1800 iterations** with loss MSE $= 1.03$.
- When running GD for LMS, we are **guaranteed to reach the minimum MSE** (assuming $\eta$ is sufficiently small).
- In this case, this resulted in a linear classifier that **correctly classifies all samples**.
- However, LMS **doesn't always converge to the best linear separator**...

*Figure: converged LMS line $w=(9.96,-1.66,-0.83)$ (green) separating all samples, next to the initial line $w^{(0)}=(0,-1,1)$ (gray).*

### LMS Convergence (minimum MSE ≠ best separator)

- We moved one positive sample from $(1,3)$ to $(0,0)$ and ran GD for LMS with the same initial weights $(0,-1,1)$ and learning rate $\eta = 0.01$ until convergence.
- The algorithm converges to solution $w = (8.65, -1.73, -0.45)$ after **2200 iterations**.
- This is the solution with (near) **minimum MSE loss**, but it results in **one classification error** (at $(5,2)$) — **even though this dataset is linearly separable**.

*Figure: the moved sample at $(0,0)$ is highlighted; the converged line misclassifies the blue point at $(5,2)$.*

## Logistic Regression (LoR) — Recap

- Recall that parameters $(w_0, w) \in \mathbb{R}^{p+1}$ imply a probability distribution over (positive) class labels across space:

$$\forall x \in \mathbb{R}^p: \quad \hat{y}_{(w_0,w)}(x) = \sigma(w_0 + w^\top x) \quad \text{s.t.} \quad \sigma(t) = \frac{1}{1 + e^{-t}}$$

- We aim for the distribution implied by $\hat{y}$ to be **similar to the distribution** of class labels observed in a given dataset $D = \{(x^{(i)}, y_i)\}_{i=1}^n$.
- This is done by using the **binary cross entropy (BCE)** loss:

$$\text{BCE}(w; D) := -\frac{1}{n}\sum_{(x^{(i)}, y_i) \in D} y_i \log\!\left[\hat{y}_{(w_0,w)}(x)\right] + (1 - y_i)\log\!\left[1 - \hat{y}_{(w_0,w)}(x)\right]$$

- The BCE provides a standard measure for the **dissimilarity between two binary distributions of class labels**: the one implied by $D$ and the one implied by $\hat{y}_{(w_0,w)}$.

**The objective** in LoR is to find $w \in \mathbb{R}^{p+1}$ that minimizes the BCE loss:

$$\text{BCE}(w; D) = -\frac{1}{n}\sum_{(x^{(i)}, y_i) \in D} y_i \log\!\left[\sigma(w^\top x^{(i)})\right] + (1 - y_i)\log\!\left[1 - \sigma(w^\top x^{(i)})\right]$$

- This can be done using a standard gradient descent (GD) algorithm:
  1. Initialize $w^{(0)} \in \mathbb{R}^{p+1}$ randomly.
  2. Until convergence, do:
     $$w^{(t+1)} \leftarrow w^{(t)} - \eta \frac{1}{n}\sum_{i=1}^{n}\left(\sigma\!\left(w^{(t)\top} x^{(i)}\right) - y_i\right) x^{(i)}$$
- As in other GD algorithms, we can apply approximate versions using **mini-batch GD** (shown in Recitation 1).

## Exercise 5 — One GD step for Logistic Regression

**Task:** Apply one update step of the GD algorithm for logistic regression (LoR) on this dataset with learning rate $\eta = 0.05$, starting from initial weight vector $w = (0, -1, 1)$.

**Preprocessing:** before applying the logistic regression algorithm, map the classes to $(0, 1)$, i.e. $\forall i,\; y_i \in \{0, 1\}$: Blue $: 1$, Red $: 0$.

**Recall the GD algorithm for LoR (vectorized):**

- Repeat until convergence:
  1. Compute error vector: $\quad z = \sigma(Xw^{(t)}) - y$
  2. Compute gradient of BCE: $\quad \nabla BCE(w^{(t)}; D) = \frac{1}{n}X^\top z$
  3. Update weights: $\quad w^{(t+1)} \leftarrow w^{(t)} - \eta \nabla BCE(w^{(t)}; D)$

(Equivalent to the sum form: $\nabla BCE(w^{(t)}; D) = \frac{1}{n}\sum_{i=1}^n \left(\sigma(w^{(t)\top}x^{(i)}) - y_i\right)x^{(i)}$.)

### Step 1: Compute the error vector $z = \sigma(Xw^{(t)}) - y$

$Xw$ is the same as in Exercise 4; then apply the sigmoid entrywise:

$$Xw = \begin{pmatrix} 2\\2\\3\\1\\2\\-3\\1\\3\\-1\\-2\\-6\\-5 \end{pmatrix} \;\Rightarrow\; \sigma(Xw^{(t)}) = \begin{pmatrix} 0.88\\0.88\\0.95\\0.73\\0.88\\0.05\\0.73\\0.95\\0.27\\0.12\\0\\0.01 \end{pmatrix}$$

*Figure: the sigmoid curve $\sigma(w^\top x)$ vs. $w^\top x$ from $-10$ to $10$, crossing $0.5$ at $0$ — each sample's score $w^\top x$ is mapped through it.*

Subtract $y$ (Blue $\to 1$, Red $\to 0$):

$$z = \sigma(Xw^{(t)}) - y = \begin{pmatrix} 0.88\\0.88\\0.95\\0.73\\0.88\\0.05\\0.73\\0.95\\0.27\\0.12\\0\\0.01 \end{pmatrix} - \begin{pmatrix} 1\\1\\1\\1\\1\\1\\0\\0\\0\\0\\0\\0 \end{pmatrix} = \begin{pmatrix} -0.12\\-0.12\\-0.05\\-0.27\\-0.12\\-0.95\\0.73\\0.95\\0.27\\0.12\\0\\0.01 \end{pmatrix}$$

*Figure: samples placed on the sigmoid curve — blue points near the top (target 1) with negative errors, red points near the bottom (target 0) with positive errors.*

### Step 2: Compute the gradient of the BCE

$$\nabla BCE(w^{(t)}; D) = \frac{1}{n}X^\top z = \begin{pmatrix} 0.038\\0.207\\0.604 \end{pmatrix}$$

- The gradient is a **linear combination of samples**.
- Each sample is multiplied by $\frac{1}{n} z_i$.

### Step 3: Update the weights

$$w^{(t+1)} \leftarrow w^{(t)} - \eta \nabla BCE(w^{(t)}; D) \approx (0,-1,1) - 0.05 \cdot (0.038, 0.207, 0.604) \approx (-0.002, -1.010, 0.967)$$

So after one step: $(0,-1,1) \;\to\; (-0.002, -1.010, 0.967)$.

**Effect on the loss**, using

$$BCE(w; D) = -\frac{1}{n}\sum_{(x^{(i)},y_i) \in D} y_i \log\!\left[\sigma(w^\top x^{(i)})\right] + (1-y_i)\log\!\left[1 - \sigma(w^\top x^{(i)})\right]$$

- Before: $BCE = 0.311$. After: $BCE = 0.303$.

*Figure: the new line $w=(-0.002,-1.010,0.967)$ (green) is only slightly rotated from the initial $w=(0,-1,1)$ (gray) — LoR updates are small here since most samples are only mildly wrong under the sigmoid.*

### LoR Execution — Cont'd

- We executed GD for LoR with the same initial weights $(0,-1,1)$ with a smaller learning rate $\eta = 0.01$ until convergence (??).
- The algorithm reaches solution $w = (25.9, -4.53, -1.95)$ after **6800 iterations** with BCE loss $= 0.13$ and **no classification errors**.
- However, the algorithm **doesn't converge**, and after **13000 iterations** we reach solution $w = (37.1, -6.07, -3.21)$ with BCE loss $= 0.08$.
- The line very slightly shifted after iteration 7000, and the updates mostly **increase $\lVert(w_1, w_2)\rVert$**.

*Figure: the separating line after 6800 iterations perfectly separates the data; further iterations barely move the line but grow the weight magnitudes.*

### LoR Convergence (I) — linearly separable data

- When data is **linearly separable**, LoR always reaches a solution that **perfectly separates the data**.
- You can also see this in the modified dataset with sample $(1,3)$ moved to $(0,0)$ (not shown here).
- However, it typically takes a lot of time to reach this solution because the **gradient of BCE is very small in this region**.
- BCE continues to drop toward $0$ as $\lVert(w_1,w_2)\rVert$ increases, so the **GD algorithm doesn't converge** for such datasets.

### LoR Convergence (II) — non-separable data

- When data is **not linearly separable**, the BCE loss is **strictly convex** (single local minimum) and LoR **converges to the solution with minimum BCE**.
- For example, when we move sample $(1,3)$ to $(5,6)$, the algorithm reached solution $w = (15.9, -3.53, -0.78)$ after **6800 iterations** with BCE of $0.417$ and **three classification errors**.
- After **10000 iterations** the algorithm reaches solution $w = (23.8, -4.07, -1.26)$ with BCE of $0.400$ and **two classification errors**.
- This is pretty much the convergence point, and after **20000 iterations** we reach $w = (30.8, -4.89, -1.91)$ with BCE of $0.390$.

*Figure: the moved sample at $(5,6)$ is highlighted; the converged line leaves two misclassified points.*

---

*(Final slide: "Questions?")*
