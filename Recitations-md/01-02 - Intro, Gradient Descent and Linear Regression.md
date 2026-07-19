# Recitations 01–02 — Intro, Gradient Descent, Linear Regression

> Merged file — contains the following decks in order: `01 - Intro` `01- Gradient Descent` `02 - Linear Regression`

---

# Introduction

> Source: `Recitations/01 - Intro.pdf` (Recitation 01, Machine Learning from Data, Reichman University). This deck is purely administrative — course logistics only, no technical material.

*Title slide shows a robot pondering a blackboard full of math formulas.*

## TAs

Orr Zwebner, Hagar Dolev Refaeli, Brahan Wassan, Nir Marciano (contact via `@post.runi.ac.il` emails).

## HW

- 6 exercises; a central part of learning ML — theory and applied.
- Exercises are 30% of the course grade (5% each); late submission: 10-point penalty per day.

## Programming exercises — additional points

- The checker is not your debugger: code must run in any environment & OS; if the checker must change something to run your code, you lose points.
- If you change the algorithms, explain why — otherwise it may be taken as a mistake.
- Not a programming course, but code should be readable and well arranged.

## Moodle & Piazza

- All course material on Moodle; Q&A on Piazza.

## Good luck

- A very good course, but not an easy one — among the most practical (theory included), important, and interesting courses of the degree. Good luck!

---

# Gradient Descent

> Study notes converted from the recitation slide deck `Recitations/01- Gradient Descent.pdf` (Machine Learning from Data, Reichman University).

## Agenda

- **Exercise 1:** Gradient descent on a simple 2D function
- **Exercise 2:** Gradient descent on a multi-dimensional function ($d = 10$)
- **Exercise 3:** Analytical solution and comparison with GD
- **Exercise 4:** General vectorized form for quadratic functions
- **Exercise 5:** Gradient descent on a more complicated (non-convex) function

## The Gradient

**The gradient** of a multi-dimensional function $f : \mathbb{R}^d \to \mathbb{R}$ at the point $x \in \mathbb{R}^d$ is a **vector** in $\mathbb{R}^d$ made up of all partial derivatives:

$$\nabla f(x) = \left( \frac{\partial f}{\partial x_1}(x), \dots, \frac{\partial f}{\partial x_i}(x), \dots, \frac{\partial f}{\partial x_d}(x) \right)$$

**Example:** $f(x_1, x_2) = 2x_1 e^{x_2+5}$

- $\frac{\partial f}{\partial x_1}(x_1, x_2) = 2e^{x_2+5}$
- $\frac{\partial f}{\partial x_2}(x_1, x_2) = 2x_1 e^{x_2+5}$
- $\nabla f(x) = \left( \frac{\partial f}{\partial x_1}(x), \frac{\partial f}{\partial x_2}(x) \right) = \left( 2e^{x_2+5},\ 2x_1 e^{x_2+5} \right)$

## Exercise 1: Gradient Descent on a Simple 2D Function

Given the function:

$$f(x_1, x_2) = x_1^2 + x_2^2 - 1.5x_1 x_2 - x_1 - 2x_2$$

**A.** Calculate its gradient
**B.** Use the gradient descent (GD) algorithm to approach its minimum

### Visualizing the function

*3D plot: the surface of $f(x_1, x_2)$ forms an elongated bowl (convex paraboloid-like shape) with a single minimum.*

*Contour plot: elliptical contour lines in the $(x_1, x_2)$ plane, tilted diagonally; the darkest region (lowest values) is centered around $(3, 3)$.*

### Part A: Calculating the gradient

By definition:

$$\nabla f(x_1, x_2) = \left( \frac{\partial f}{\partial x_1}(x_1, x_2), \frac{\partial f}{\partial x_2}(x_1, x_2) \right)$$

The first partial derivative of $f$ (differentiating term by term):

$$\frac{\partial f}{\partial x_1}(x_1, x_2) = 2x_1 + 0 - 1.5x_2 - 1 - 0 = 2x_1 - 1.5x_2 - 1$$

The second partial derivative of $f$:

$$\frac{\partial f}{\partial x_2}(x_1, x_2) = 2x_2 - 1.5x_1 - 2$$

The gradient of $f$:

$$\nabla f(x_1, x_2) = (2x_1 - 1.5x_2 - 1,\ 2x_2 - 1.5x_1 - 2)$$

Can also be written in a vector format:

$$\nabla f(x_1, x_2) = \begin{pmatrix} 2x_1 - 1.5x_2 - 1 \\ 2x_2 - 1.5x_1 - 2 \end{pmatrix}$$

### The Gradient Descent Algorithm

1. Set $t = 0$. Start with an initial "guess" $x^{(0)} \in \mathbb{R}^2$
2. Compute the gradient $\nabla f$ at $x^{(t)}$
3. Step in opposite direction of gradient:
$$x^{(t+1)} \leftarrow x^{(t)} - \eta \nabla f\left(x^{(t)}\right)$$
4. If not converged, then $t \leftarrow t+1$ and go to (2)

The algorithm halts:
- after a predefined number of iterations
- when $\Delta f^{(t)} := \left| f\left(x^{(t)}\right) - f\left(x^{(t+1)}\right) \right|$ reaches a pre-defined threshold

*Figure: a 3D surface with multiple hills and valleys, illustrating a function landscape on which GD takes steps.*

### Part B: Running GD — iteration $t = 0$

1. $t = 0$, $x^{(0)} = \begin{bmatrix} 0 \\ 0 \end{bmatrix}$ — we set $t=0$ and our "guess" will be at $(0,0)$ for now.
2. $\nabla f\left(x_1^{(0)}, x_2^{(0)}\right) = (0 - 1.5 \cdot 0 - 1,\ 2 \cdot 0 - 1.5 \cdot 0 - 2) = (-1, -2)$
3. "Update" $x$, using a learning rate of $\eta = 0.3$:
$$x^{(1)} \leftarrow x^{(0)} - \eta \nabla f\left(x^{(0)}\right) = \begin{bmatrix} 0 \\ 0 \end{bmatrix} - 0.3 \cdot \begin{bmatrix} -1 \\ -2 \end{bmatrix} = \begin{bmatrix} 0.3 \\ 0.6 \end{bmatrix}$$

$$\boxed{x^{(1)} = \begin{bmatrix} 0.3 \\ 0.6 \end{bmatrix}}$$

*Figure: contour plot with an arrow from $(0,0)$ to $(0.3, 0.6)$ showing the first GD step moving toward the darker (lower) region.*

### Iteration $t = 1$

1. $t = 1$, $x^{(1)} = \begin{bmatrix} 0.3 \\ 0.6 \end{bmatrix}$
2. $\nabla f\left(x_1^{(1)}, x_2^{(1)}\right) = (2 \cdot 0.3 - 1.5 \cdot 0.6 - 1,\ 2 \cdot 0.6 - 1.5 \cdot 0.3 - 2) = (-1.3, -1.25)$
3. Update:
$$x^{(2)} \leftarrow \begin{bmatrix} 0.3 \\ 0.6 \end{bmatrix} - 0.3 \cdot \begin{bmatrix} -1.3 \\ -1.25 \end{bmatrix} = \begin{bmatrix} 0.69 \\ 0.975 \end{bmatrix}$$

$$\boxed{x^{(2)} = \begin{bmatrix} 0.69 \\ 0.975 \end{bmatrix}}$$

*Figure: contour plot with arrows tracing the path $(0,0) \to (0.3, 0.6) \to (0.69, 0.975)$.*

### Gradient descent until convergence

*Figure: contour plot showing the full GD trajectory — a chain of points from $(0,0)$ climbing diagonally into the minimum region; the steps get smaller and denser as the algorithm approaches the minimum.*

The algorithm converges to:

$$x^{(\star)} = \begin{bmatrix} 3 \\ 3 \end{bmatrix}$$

### How does the learning rate $\eta$ affect the convergence?

*Figure: two contour plots run for the same number of iterations:*
- *$\eta = 0.02$ (left): a smooth, short blue path — steps are tiny, so after the same number of iterations the algorithm is still far from the minimum (slow convergence).*
- *$\eta = 0.9$ (right): a wildly zig-zagging orange path that jumps back and forth across the minimum region — the learning rate is too large, causing oscillation/overshooting.*

**Takeaway:** too small $\eta$ → very slow convergence; too large $\eta$ → overshooting and zig-zagging (may not converge).

## Exercise 2: Gradient Descent on a Multi-Dimensional Function

Consider the following function $f: \mathbb{R}^d \to \mathbb{R}$:

$$f(x_1 \dots x_d) = 2\sum_{i=1}^{d} x_i^2 - 1.5\sum_{i=2}^{d} x_i \cdot x_{i-1} - \sum_{i=1}^{d} i \cdot x_i$$

*Similar to the function in Exercise 1, but multi-dimensional and with slightly different coefficients.*

**A.** Calculate its gradient
**B.** Use gradient descent (GD) to approach its minimum

### Part A: Partial derivatives

For $i = 1$ (only the terms containing $x_1$ contribute):

$$\frac{\partial f(x_1 \dots x_d)}{\partial x_1} = 4x_1 - 1.5x_2 - 1$$

For $i = d$:

$$\frac{\partial f(x_1 \dots x_d)}{\partial x_d} = 4x_d - 1.5x_{d-1} - d$$

For $i = 2 \dots d-1$ (each middle $x_i$ appears in two cross terms):

$$\frac{\partial f(x_1 \dots x_d)}{\partial x_i} = 4x_i - 1.5x_{i-1} - 1.5x_{i+1} - i$$

Hence, the gradient of $f$:

$$\nabla f(x) = 4x - 1.5x_{shiftUp} - 1.5x_{shiftDown} - (1 \dots d)$$

where

$$x_{shiftUp} = (0, x_1, \dots, x_{d-1}) \quad \text{and} \quad x_{shiftDown} = (x_2, \dots, x_d, 0)$$

### The case $d = 10$

$$\nabla f(x) = 4x - 1.5(0, x_1, \dots, x_9) - 1.5(x_2, \dots, x_{10}, 0) - (1 \dots 10)$$

Can be written in a vector format as well:

$$\nabla f(x) = 4x - 1.5\begin{pmatrix} 0 \\ x_1 \\ \vdots \\ x_9 \end{pmatrix} - 1.5\begin{pmatrix} x_2 \\ \vdots \\ x_{10} \\ 0 \end{pmatrix} - \begin{pmatrix} 1 \\ \vdots \\ \vdots \\ 10 \end{pmatrix}$$

### Part B: Several iterations with $d = 10$, learning rate $\eta = 0.1$

**Iteration $t=0$:** start at $x^{(0)} = \begin{pmatrix} 0 \\ \vdots \\ 0 \end{pmatrix}$

$$f\left(x^{(0)}\right) = 2\sum_{i=1}^{10} 0^2 - 1.5\sum_{i=2}^{10} 0 \cdot 0 - \sum_{i=1}^{10} i \cdot 0 = 0$$

$$\nabla f\left(x^{(0)}\right) = 4 \cdot \begin{pmatrix} 0 \\ \vdots \\ 0 \end{pmatrix} - 1.5\begin{pmatrix} 0 \\ \vdots \\ 0 \end{pmatrix} - 1.5\begin{pmatrix} 0 \\ \vdots \\ 0 \end{pmatrix} - \begin{pmatrix} 1 \\ \vdots \\ 10 \end{pmatrix} = \begin{pmatrix} -1 \\ \vdots \\ -10 \end{pmatrix}$$

Gradient norm:

$$\left\| \nabla f\left(x^{(0)}\right) \right\| = \sqrt{\sum_{i=1}^{10} \left(\nabla f(x^{(0)})_i\right)^2} \approx 19.62$$

Update:

$$x^{(1)} = x^{(0)} - \eta \cdot \nabla f\left(x^{(0)}\right) = \begin{pmatrix} 0 \\ \vdots \\ 0 \end{pmatrix} - 0.1\begin{pmatrix} -1 \\ \vdots \\ -10 \end{pmatrix} = \begin{pmatrix} 0.1 \\ \vdots \\ 1 \end{pmatrix}$$

**Iteration $t=1$:** $x^{(1)} = \begin{pmatrix} 0.1 \\ \vdots \\ 1 \end{pmatrix}$ (i.e., $x_i^{(1)} = 0.1 \cdot i$)

$$f\left(x^{(1)}\right) = 2\sum_{i=1}^{10}(0.1 \cdot i)^2 - 1.5\sum_{i=2}^{10} 0.1 \cdot i \cdot 0.1 \cdot (i-1) - \sum_{i=1}^{10} i \cdot 0.1 \cdot i = -35.75$$

$$\nabla f\left(x^{(1)}\right) = 4 \cdot \begin{pmatrix} 0.1 \\ \vdots \\ 1 \end{pmatrix} - 1.5\begin{pmatrix} 0 \\ 0.1 \\ \vdots \\ 0.9 \end{pmatrix} - 1.5\begin{pmatrix} 0.2 \\ \vdots \\ 1 \\ 0 \end{pmatrix} - \begin{pmatrix} 1 \\ \vdots \\ 10 \end{pmatrix} = \begin{pmatrix} -0.9 \\ \vdots \\ -7.35 \end{pmatrix}$$

$$\left\| \nabla f\left(x^{(1)}\right) \right\| \approx 16.87$$

Update:

$$x^{(2)} = x^{(1)} - \eta \cdot \nabla f\left(x^{(1)}\right) = \begin{pmatrix} 0.1 \\ \vdots \\ 1 \end{pmatrix} - 0.1\begin{pmatrix} -0.9 \\ \vdots \\ -7.35 \end{pmatrix} = \begin{pmatrix} 0.19 \\ \vdots \\ 1.735 \end{pmatrix}$$

### Objective function and gradient norm across iterations ($d = 10$, $\eta = 0.1$)

| $t$ (iteration) | $f\left(x^{(t)}\right)$ | $\left\|\nabla f\left(x^{(t)}\right)\right\|$ |
|---|---|---|
| 1 | $0$ | $19.62$ |
| 2 | $-35.75$ | $16.87$ |
| 10 | $-135.69$ | $5.94$ |
| 50 | $-150.965$ | $0.04$ |
| 100 | $-150.966$ | $0.0001$ |

*Figure: $f(x^{(t)})$ vs. iteration number ($d=10$, $\eta=0.1$) — the objective drops steeply from 0 and flattens out around $-150$ after roughly 20 iterations (~convergence).*

*Figure: gradient norm vs. iteration number ($d=10$, $\eta=0.1$, log scale) — $\|\nabla f(x^{(t)})\|$ decreases linearly on the log scale from ~$10^1$ down to ~$10^{-4}$: the step size keeps getting smaller until convergence.*

### What happens with a larger learning rate? ($d = 10$, $\eta = 0.3$)

*Figure: $f(x)$ vs. iteration number ($d=10$, $\eta=0.3$) — the objective first decreases, but after ~80 iterations it blows up rapidly to large positive values.*

*Figure: gradient norm vs. iteration number ($d=10$, $\eta=0.3$, log scale) — the norm initially decreases, reaches a minimum around iteration 10, then grows exponentially — it **explodes!** The learning rate is too large, so GD diverges.*

# Analytic Solution

## Exercise 3: Analytical Solution and Comparison with GD

We have seen that:

$$\nabla f(x) = 4x - 1.5x_{shiftUp} - 1.5x_{shiftDown} - (1 \dots d)$$

where $x_{shiftUp} = (0, x_1, \dots, x_{d-1})$ and $x_{shiftDown} = (x_2, \dots, x_d, 0)$.

We want to find $x = (x_1, \dots, x_d)$ such that:

$$\nabla f(x) = 0$$

$\nabla f(x) = 0$ implies we have $d$ linear equations:

$$\begin{cases} 4x_1 - 1.5x_2 - 1 = 0 \\ 4x_2 - 1.5x_1 - 1.5x_3 - 2 = 0 \\ \vdots \\ 4x_d - 1.5x_{d-1} - d = 0 \end{cases}$$

We can rewrite the equations:

$$\begin{cases} 4x_1 - 1.5x_2 = 1 \\ 4x_2 - 1.5x_1 - 1.5x_3 = 2 \\ \vdots \\ 4x_d - 1.5x_{d-1} = d \end{cases}$$

Express the equations in a matrix form $A x = b$:

$$\underbrace{\begin{pmatrix} 4 & -1.5 & 0 & & \\ -1.5 & 4 & -1.5 & & \\ & & \ddots & & \\ & & -1.5 & 4 & -1.5 \\ & & 0 & -1.5 & 4 \end{pmatrix}}_{A} \underbrace{\begin{pmatrix} x_1 \\ x_2 \\ x_3 \\ \vdots \\ x_{d-1} \\ x_d \end{pmatrix}}_{x} = \underbrace{\begin{pmatrix} 1 \\ 2 \\ 3 \\ \vdots \\ d-1 \\ d \end{pmatrix}}_{b}$$

So, we can analytically solve this equation by inverting $A$:

$$Ax = b \quad \Longrightarrow \quad x^* = A^{-1}b$$

### Analytical solution vs. Gradient descent for $d = 10$ ($\eta = 0.1$, 100 iterations)

| $x^*$ (analytic) | $x$ (GD) | $\|x^* - x_{GD}\|$ |
|---|---|---|
| 0.996922 | 0.996911 | 1.18e-05 |
| 1.991793 | 1.991771 | 2.26e-05 |
| 2.981193 | 2.981161 | 3.17e-05 |
| 3.958055 | 3.958016 | 3.83e-05 |
| 4.906953 | 4.906911 | 4.18e-05 |
| 5.793820 | 5.793778 | 4.19e-05 |
| 6.543233 | 6.543194 | 3.87e-05 |
| 6.988134 | 6.988102 | 3.22e-05 |
| 6.758459 | 6.758435 | 2.31e-05 |
| 5.034422 | 5.034410 | 1.21e-05 |

$$dist(x^*, x_{GD}) = \| x^* - x_{GD} \| = 9.92e{-}05$$

GD after 100 iterations essentially matches the analytic solution.

### Analytical solution — Notes

- This solution works only because we could invert $A$: the equation $x^* = A^{-1}b$ has a solution.
- This is possible when $f$ is **strictly convex** — meaning there is exactly one minimum, and $\nabla f = 0$ has a unique solution.
- Strict convexity holds when $A$ is **positive definite** — all eigenvalues of $A$ are strictly positive.
- Our $A$ was a specific tridiagonal matrix tied to this particular $f$. What if $f$ has a different structure? We will now look at a more general form of quadratic functions, and see that the same logic applies.

# General Form

## Exercise 4: General Vectorized Form for Quadratic Functions

We solved a specific quadratic function. But GD and the analytic solution actually work for *any* quadratic — let's write the general form.

Let $f: \mathbb{R}^d \to \mathbb{R}$, a function parameterized by a fixed **symmetric** matrix $U \in \mathbb{R}^{d \times d}$ and a fixed vector $v \in \mathbb{R}^d$:

$$f(x_1 \dots x_d) = x^T U x - v^T x = \sum_{i=1}^{d}\sum_{j=1}^{d} x_i x_j U_{ij} - \sum_{k=1}^{d} v_k x_k$$

**Note:** our function from the previous exercises is a special case of this general formula, with

$$U = \begin{pmatrix} 2 & -0.75 & 0 & & \\ -0.75 & 2 & -0.75 & & \\ & & \ddots & & \\ & & -0.75 & 2 & -0.75 \\ & & 0 & -0.75 & 2 \end{pmatrix}, \qquad v = \begin{pmatrix} 1 \\ 2 \\ 3 \\ \vdots \\ d-1 \\ d \end{pmatrix}$$

so that $f(x) = x^T U x - v^T x = \sum_{i=1}^{d}\sum_{j=1}^{d} x_i x_j U_{ij} - \sum_{k=1}^{d} v_k x_k$ reproduces $2\sum_i x_i^2 - 1.5\sum_i x_i x_{i-1} - \sum_i i \cdot x_i$.

**Note 2:** $2U = A$ and $v = b$ (relative to Exercise 3).

### Partial derivatives for the general form

For $f(x_1 \dots x_d) = \sum_{i=1}^{d}\sum_{j=1}^{d} x_i x_j U_{ij} - \sum_{k=1}^{d} v_k x_k$:

$$\frac{\partial f(x_1 \dots x_d)}{\partial x_i} = 2U_{ii} + \sum_{i \neq j} x_j U_{ij} + \sum_{i \neq j} x_j U_{ji} - v_i =$$

$$\underset{\text{symmetry}}{=} 2U_{ii} + 2\sum_{i \neq j} x_j U_{ij} - v_i = 2\sum_{j=1}^{d} x_j U_{ij} - v_i =$$

$$= 2U_{i,-}x - v_i$$

where $U_{i,-}$ is the $i$-th row of $U$. (The two cross-term sums merge into one because $U$ is symmetric: $U_{ij} = U_{ji}$. Note: the diagonal term as written on the slide, $2U_{ii}$, carries an implied factor $x_i$ — i.e., $2U_{ii}x_i$ — which is what allows folding it into the single sum $2\sum_{j=1}^d x_j U_{ij}$.)

### Full vectorized form

$$\nabla f = 2Ux - v$$

This can be used for easy computations of the gradient in GD, or to find the minimum analytically (if $U$ is invertible):

$$\nabla f = 0 \quad \Longleftrightarrow \quad x^* = (2U)^{-1}v = \frac{1}{2}U^{-1}v$$

# Non-convex Functions

## Exercise 5: Gradient Descent on a Non-Convex Function

Consider the function $f: \mathbb{R}^2 \to \mathbb{R}$:

$$f(x_1, x_2) = (x_1^2 - 1)^2 - x_1 + (x_2^2 - 1)^2 - x_2$$

### Visualizing the function

*Figure: contour plot of $f$ over $[-2, 2] \times [-2, 2]$ showing **4 local minima** (marked with stars, one near each of the four quadrants around $(\pm 1, \pm 1)$); the one at the top right (around $(1.1, 1.1)$) is the **global minimum**.*

### Partial derivatives

The partial derivatives of $f$ are:

$$\frac{\partial f(x_1, x_2)}{\partial x_1} = 4x_1(x_1^2 - 1) - 1 \qquad \frac{\partial f(x_1, x_2)}{\partial x_2} = 4x_2(x_2^2 - 1) - 1$$

Now we will see how different starting points result in different convergence points.

### Starting point and convergence point ($\eta = 0.05$, 80 iterations)

*Figure: contour plot with four GD runs — **same algorithm, same learning rate**, started from the four corners $(-1.5, 1.5)$, $(1.5, 1.5)$, $(-1.5, -1.5)$, $(1.5, -1.5)$. Each run converges to the local minimum nearest its starting point (only the run started at $(1.5, 1.5)$ reaches the global minimum).*

**Different start → different result.**

### Conclusions

- GD is not guaranteed to find the global minimum in a non-convex setting
- The minimum it finds depends heavily on **initialization**
- This is exactly the challenge in real models — the loss landscape is highly non-convex

# Recap

- We saw an example of GD optimizing a convex quadratic function in $2D$ and $10D$
- The learning rate $\eta$ controls the speed and stability of convergence
- GD scales to high dimensions: the algorithm stays the same, only visualization changes
- We saw how to derive an analytic solution by setting $\nabla f = 0$
- A general vectorized form for any quadratic $f(x) = x^T U x - v^T x$ with gradient $\nabla f = 2Ux - v$
- For non-convex functions GD can converge to different local minima depending on initialization

*(Final slide: "Questions?")*

---

# Linear Regression

> Source: `Recitations/02 - Linear Regression.pdf` (Machine Learning from Data, Reichman University, Recitation 02, 42 slides).

## Agenda

- Gradient descent remaining exercises
- Linear regression example
- Gradient descent on linear regression
- Mini batch GD on linear regression
- Analytical minimization

## Linear Regression Example — the Dataset

We are given the following dataset:

| House | Size ($X_1$) | Bedrooms ($X_2$) | Price ($y$) |
|-------|--------------|------------------|-------------|
| 1     | 1.0          | 1                | 2.0         |
| 2     | 1.5          | 2                | 3.3         |
| 3     | 2.0          | 2                | 3.8         |
| 4     | 2.5          | 3                | 5.1         |
| 5     | 3.0          | 3                | 5.5         |
| 6     | 3.5          | 4                | 6.2         |

### Visualizing the data

Let's first visualize it — will it be a good candidate for using linear regression?

*Figure: two 2D scatter plots — Price vs. Size and Price vs. Bedrooms — each with a fitted straight line. In both plots the 6 houses lie almost exactly on a line, so each feature alone has a clear linear relationship with price.* But will it work with size + bedrooms combined?

*Figure: a 3D scatter plot (Size × Bedrooms × Price) of the same 6 points, showing that the points also appear to lie near a plane in 3D.*

### The linear model

Let's find the best fit linear model for this dataset:

$$y \;\approx\; f_w(x) \;=\; w_0 + w_1 x_1 + w_2 x_2 \;=\; w^\top x$$

(last equality assumes that we add a bias feature $x_0 = 1$ to each sample)

How do we measure model fit?

## Squared Error Loss (recap from the lecture)

- The *squared error loss* maps each $w \in \mathbb{R}^{p+1}$ to a single value $J(w; D) \in \mathbb{R}$ representing its loss on the **entire training dataset**:

$$J(w; D) := \sum_{i=1}^{n} \left( w^\top x^{(i)} - y_i \right)^2$$

- It is common to measure loss by the *mean squared error (MSE)* (instead of the sum):

$$\bar{J}(w; D) := \frac{1}{n} \sum_{i=1}^{n} \left( w^\top x^{(i)} - y_i \right)^2$$

- Note that the scaling of the loss function **does not influence** the optimal model, which minimizes the loss:

$$w^* = \operatorname{argmin}_{w \in \mathbb{R}^{p+1}} \{\, J(w; D) \,\} = \operatorname{argmin}_{w \in \mathbb{R}^{p+1}} \{\, \bar{J}(w; D) \,\}$$

- Linear regression that minimizes the *squared error loss* is called *least squares (LS)* linear regression.

## Matrix-Vector Representation of Linear Regression

The MSE can also be expressed in the following form:

$$\bar{J}(w; D) = \frac{1}{n} \sum_{i=1}^{n} \underbrace{\left( w^\top x^{(i)} - y_i \right)}_{\text{prediction error for } i\text{-th sample}}{}^2
= \frac{1}{n} (Xw - y)^\top \underbrace{(Xw - y)}_{\text{vector of prediction errors (length } n)}
= \frac{1}{n} \| Xw - y \|_2^2$$

### Formulating the data matrix $X$ and response vector $y$

Adding the bias feature $x_0^{(i)} = 1$ (first column):

$$X = \begin{bmatrix} 1 & 1.0 & 1 \\ 1 & 1.5 & 2 \\ 1 & 2.0 & 2 \\ 1 & 2.5 & 3 \\ 1 & 3.0 & 3 \\ 1 & 3.5 & 4 \end{bmatrix} \in \mathbb{R}^{6\times 3},
\qquad
y = \begin{bmatrix} 2.0 \\ 3.3 \\ 3.8 \\ 5.1 \\ 5.5 \\ 6.2 \end{bmatrix} \in \mathbb{R}^{6}$$

$$f_w\!\left(x^{(i)}\right) = w_0 + w_1 x_1^{(i)} + w_2 x_2^{(i)} = w^\top x^{(i)}$$

## Gradient Descent on Linear Regression

We wish to find a weight vector $w^* \in \mathbb{R}^3$ that minimizes:

$$\bar{J}(w; D) = \frac{1}{n} \sum_{i=1}^{n} \left( w^\top x^{(i)} - y_i \right)^2 = \frac{1}{n} \| Xw - y \|_2^2$$

**1st attempt: use the gradient descent (GD) algorithm.**

### Gradient Descent (recap from lecture)

The MSE loss $J: \mathbb{R}^{p+1} \to \mathbb{R}$ can be minimized as follows:

1. Set $t = 0$. Start with an initial "guess" $w^{(0)} \in \mathbb{R}^{p+1}$
2. Compute the gradient $\nabla J$ at $w^{(t)}$
3. Step in opposite direction of gradient:
   $$w^{(t+1)} \leftarrow w^{(t)} - \eta\, \nabla J\!\left(w^{(t)}\right)$$
   Recall that $-\nabla J$ is in the direction of steepest descent.
4. If not converged, then $t \leftarrow t + 1$ and go to (2)

*Figure: a 3D surface plot of a non-convex loss landscape with several hills and valleys, illustrating a descent step from a starting point.*

Next, we derive an expression for the gradient $\nabla J$.

### The gradient expression

In the lecture you saw that the gradient can be expressed as follows:

$$\nabla J(w) = \frac{2}{n} \sum_{i=1}^{n} \underbrace{\left( w^\top x^{(i)} - y_i \right)}_{\text{prediction error for } i\text{-th sample}} x^{(i)} = \frac{2}{n} X^\top \underbrace{(Xw - y)}_{\text{vector of prediction errors (length } n)}$$

### Computing the gradient (worked example, iteration 1)

We start with an initial guess of $w$: $w^{(0)} = \begin{bmatrix} 0 \\ 0 \\ 0 \end{bmatrix} \in \mathbb{R}^3$

$$\nabla \bar{J}(w; D) = \frac{2}{n} X^\top (X w - y)$$

$$= \frac{2}{n} \begin{bmatrix} 1 & 1 & 1 & 1 & 1 & 1 \\ 1.0 & 1.5 & 2.0 & 2.5 & 3.0 & 3.5 \\ 1 & 2 & 2 & 3 & 3 & 4 \end{bmatrix}
\left( \begin{bmatrix} 1 & 1.0 & 1 \\ 1 & 1.5 & 2 \\ 1 & 2.0 & 2 \\ 1 & 2.5 & 3 \\ 1 & 3.0 & 3 \\ 1 & 3.5 & 4 \end{bmatrix}
\begin{bmatrix} 0 \\ 0 \\ 0 \end{bmatrix} - \begin{bmatrix} 2.0 \\ 3.3 \\ 3.8 \\ 5.1 \\ 5.5 \\ 6.2 \end{bmatrix} \right)$$

$$= \frac{2}{n} \begin{bmatrix} 1 & 1 & 1 & 1 & 1 & 1 \\ 1.0 & 1.5 & 2.0 & 2.5 & 3.0 & 3.5 \\ 1 & 2 & 2 & 3 & 3 & 4 \end{bmatrix}
\underbrace{\begin{bmatrix} -2.0 \\ -3.3 \\ -3.8 \\ -5.1 \\ -5.5 \\ -6.2 \end{bmatrix}}_{\text{vector of prediction errors (length } n)}$$

$$= -\frac{2}{6} \begin{bmatrix} 2.0 + 3.3 + 3.8 + 5.1 + 5.5 + 6.2 \\ 1.0\cdot 2.0 + 1.5\cdot 3.3 + 2.0\cdot 3.8 + 2.5\cdot 5.1 + 3.0\cdot 5.5 + 3.5\cdot 6.2 \\ 1\cdot 2.0 + 2\cdot 3.3 + 2\cdot 3.8 + 3\cdot 5.1 + 3\cdot 5.5 + 4\cdot 6.2 \end{bmatrix}
= -\frac{2}{6} \begin{bmatrix} 25.9 \\ 69.0 \\ 79.6 \end{bmatrix}
= \begin{bmatrix} -8.63 \\ -23.00 \\ -26.53 \end{bmatrix}$$

### Gradient Descent Update (iteration 1)

$$\nabla \bar{J}(w; D) = \frac{2}{n} X^\top (Xw - y) = \begin{bmatrix} -8.63 \\ -23.00 \\ -26.53 \end{bmatrix}$$

$$w^{(1)} \leftarrow w^{(0)} - \eta\, \nabla J\!\left(w^{(0)}\right)
= \begin{bmatrix} 0 \\ 0 \\ 0 \end{bmatrix} - \eta \begin{bmatrix} -8.63 \\ -23.00 \\ -26.53 \end{bmatrix}
= \begin{bmatrix} 0 \\ 0 \\ 0 \end{bmatrix} - 0.01 \begin{bmatrix} -8.63 \\ -23.00 \\ -26.53 \end{bmatrix}
= \begin{bmatrix} -0.0863 \\ -0.2300 \\ -0.2653 \end{bmatrix}$$

(as shown in the slides, with learning rate $\eta = 0.01$)

### 2nd iteration update

$$w^{(1)} = \begin{bmatrix} -0.0863 \\ -0.2300 \\ -0.2653 \end{bmatrix}$$

$$\nabla \bar{J}\!\left(w^{(1)}; D\right) = \frac{2}{n} X^\top \left( X \cdot w^{(1)} - y \right)
= \frac{2}{n} \begin{bmatrix} 1 & 1 & 1 & 1 & 1 & 1 \\ 1.0 & 1.5 & 2.0 & 2.5 & 3.0 & 3.5 \\ 1 & 2 & 2 & 3 & 3 & 4 \end{bmatrix}
\underbrace{\begin{bmatrix} -2.58 \\ -4.26 \\ -4.88 \\ -6.56 \\ -7.07 \\ -8.15 \end{bmatrix}}_{\text{vector of prediction errors (length } n)}
= \begin{bmatrix} -11.17 \\ -28.29 \\ -31.45 \end{bmatrix}$$

$$w^{(2)} \leftarrow w^{(1)} - \eta\, \nabla J\!\left(w^{(1)}\right)
= \begin{bmatrix} -0.0863 \\ -0.2300 \\ -0.2653 \end{bmatrix} - 0.01 \begin{bmatrix} -11.17 \\ -28.29 \\ -31.45 \end{bmatrix}
= \begin{bmatrix} 0.0254 \\ 0.0529 \\ 0.0492 \end{bmatrix}$$

## Mini-Batch Gradient Descent

### Motivation

- What are the disadvantages of using regular gradient descent?
  - Each step requires calculating the gradient using the whole dataset (training set)
  - Specifically calculating a very large matrix multiplication:
    $$(X^\top) \times (Xw - y) \qquad \text{(samples } \times \text{ response errors)}$$
- Mini-batch GD computes the gradients on small (random) sets of instances called **minibatches**
  - Takes less time
  - Approximates the gradient on the data
  - Iterate through many batches to cover entire dataset
- What are the possible disadvantages of a mini batch?

### The algorithm

Mini-batch GD computes the gradients on small random minibatches (of size $b$).

**Inputs:** $D$ — training data, $\eta$ — learning rate, convergence threshold, size of batch ($b$)

1. Start with an initial "guess" $w \in \mathbb{R}^{d+1}$
2. Set $t = 0$
3. Until convergence:
   1. Randomly partition dataset into $n/b$ batches
   2. For each of the $n/b$ batches do:  *(one pass over all batches = an **epoch**)*
      - a) Use the batch of samples to compute an approximation of the gradient of the MSE loss $\nabla \bar{J}(w)$ at $w^{(t)}$
      - b) Update weights using the approximate gradient value
        $$w^{(t+1)} \leftarrow w^{(t)} - \eta\, \nabla J\!\left(w^{(t)}\right)$$

### The mini-batch update

- Let $B \subset \{1, \dots, n\}$ be a batch of size $b$.
- Define: $X_B \in \mathbb{R}^{b \times (p+1)},\; y_B \in \mathbb{R}^b$ — the rows of $X$ and entries of $y$ that correspond to samples in $B$.
- The gradient is computed only on the batch:

$$\nabla J(w; B) = \frac{2}{b} X_B^{T} (X_B w - y_B)$$

- Update rule: $\; w^{(t+1)} = w^{(t)} - \eta \nabla J\!\left(w^{(t)}; B\right)$
- **Key difference:**
  - Batch GD: uses all $n$ samples per update
  - Mini-batch GD: uses only $b < n$ samples per update
    - Iterate through all batches in every epoch (cover entire dataset)
    - Randomly repartition dataset into batches every epoch

### Worked example (Epoch 1)

**Input:** $D$, $\eta = 0.01$, convergence threshold $= 0.001$, size of batch $b = 2$

**Epoch 1: initialize** $w^{(0)} = (0, 0, 0)$

**Step 1 — Randomly partition dataset into $n/b$ batches:**

$$\text{B1: } \{1, 4\}: \quad X_{B1} = \begin{bmatrix} 1 & 1.0 & 1 \\ 1 & 2.5 & 3 \end{bmatrix}, \quad y_{B1} = \begin{bmatrix} 2.0 \\ 5.1 \end{bmatrix}$$

$$\text{B2: } \{2, 6\}: \quad X_{B2} = \begin{bmatrix} 1 & 1.5 & 2 \\ 1 & 3.5 & 4 \end{bmatrix}, \quad y_{B2} = \begin{bmatrix} 3.3 \\ 6.2 \end{bmatrix}$$

$$\text{B3: } \{3, 5\}: \quad X_{B3} = \begin{bmatrix} 1 & 2.0 & 2 \\ 1 & 3.0 & 3 \end{bmatrix}, \quad y_{B3} = \begin{bmatrix} 3.8 \\ 5.5 \end{bmatrix}$$

**Step 2 — For each of the $n/b$ batches do steps (a) and (b):**

#### Batch B1 — gradient and update

a) Use the batch of samples to compute an approximation of the gradient of the MSE loss:

$$\nabla \bar{J}(w; B) = \frac{2}{b} X_B^{T} (X_B w - y_B)
= \frac{2}{2} \begin{bmatrix} 1 & 1 \\ 1.0 & 2.5 \\ 1 & 3 \end{bmatrix}
\left( \begin{bmatrix} 1 & 1.0 & 1 \\ 1 & 2.5 & 3 \end{bmatrix} \begin{bmatrix} 0 \\ 0 \\ 0 \end{bmatrix} - \begin{bmatrix} 2.0 \\ 5.1 \end{bmatrix} \right)
= \begin{bmatrix} 1 & 1 \\ 1.0 & 2.5 \\ 1 & 3 \end{bmatrix} \left( -\begin{bmatrix} 2.0 \\ 5.1 \end{bmatrix} \right)
= \begin{bmatrix} -7.10 \\ -14.75 \\ -17.30 \end{bmatrix}$$

b) Update weights using the approximate gradient value:

$$w^{(1)} \leftarrow w^{(0)} - \eta\, \nabla \bar{J}\!\left(w^{(0)}\right)
= \begin{bmatrix} 0 \\ 0 \\ 0 \end{bmatrix} - 0.01 \begin{bmatrix} -7.10 \\ -14.75 \\ -17.30 \end{bmatrix}
= \begin{bmatrix} 0.0710 \\ 0.1475 \\ 0.1730 \end{bmatrix}$$

#### Batch B2 — gradient and update

a) Compute the gradient approximation on B2 (as computed in the slides):

$$\nabla \bar{J}(w; B) = \frac{2}{b} X_B^{T} (X_B w - y_B)
= \frac{2}{2} \begin{bmatrix} 1 & 1 \\ 1.5 & 1.5 \\ 2 & 4 \end{bmatrix}
\left( \begin{bmatrix} 1 & 1.5 & 2 \\ 1 & 3.5 & 4 \end{bmatrix} \begin{bmatrix} 0.0710 \\ 0.1475 \\ 0.1730 \end{bmatrix} - \begin{bmatrix} 3.3 \\ 6.2 \end{bmatrix} \right)$$

$$= \begin{bmatrix} 1 & 1 \\ 1.0 & 2.5 \\ 1 & 3 \end{bmatrix} \begin{bmatrix} -2.66 \\ -4.92 \end{bmatrix}
= \begin{bmatrix} -7.58 \\ -14.96 \\ -17.42 \end{bmatrix}$$

b) Update weights:

$$w^{(2)} \leftarrow w^{(1)} - \eta\, \nabla \bar{J}\!\left(w^{(1)}\right)
= \begin{bmatrix} 0.0710 \\ 0.1475 \\ 0.1730 \end{bmatrix} - 0.01 \begin{bmatrix} -7.58 \\ -14.96 \\ -17.42 \end{bmatrix}
= \begin{bmatrix} 0.1468 \\ 0.3597 \\ 0.4231 \end{bmatrix}$$

#### Batch B3 — gradient

a) Compute the gradient approximation on B3:

$$\nabla \bar{J}(w; B) = \frac{2}{b} X_B^{T} (X_B w - y_B)
= \frac{2}{2} \begin{bmatrix} 1 & 1 \\ 2.0 & 3.0 \\ 2 & 3 \end{bmatrix}
\left( \begin{bmatrix} 1 & 2.0 & 2 \\ 1 & 3.0 & 3 \end{bmatrix} \begin{bmatrix} 0.1468 \\ 0.3597 \\ 0.4231 \end{bmatrix} - \begin{bmatrix} 3.8 \\ 5.5 \end{bmatrix} \right) = \cdots$$

(the slides leave the remaining arithmetic as an exercise)

#### Repeating until convergence

Until convergence:
1. Randomly partition dataset into $n/b$ batches
2. For each of the $n/b$ batches do:
   - a) Use the batch of samples to compute an approximation of the gradient of the MSE loss: $\nabla \bar{J}(w; B) = \frac{2}{b} X_B^T (X_B w - y_B)$
   - b) Update weights using the approximate gradient value: $w^{(t+1)} \leftarrow w^{(t)} - \eta\, \nabla J\!\left(w^{(t)}\right)$

Each full pass (partition + all batches) is one **epoch**.

### Convergence behavior

*Figure: "Loss Convergence over Iterations" — the loss on the full dataset drops steeply from about 20 to near 0 within roughly 5 iterations, then flattens out near zero for the remaining iterations, illustrating that mini-batch GD converges quickly on this dataset.*

*Figure: "Animated Regression Plane during Mini-Batch GD" — a 3D plot (Size × Bedrooms × Price) with the 6 data points and the regression plane at iteration 0; over the animation the plane rises and tilts to fit the points.*

## Analytical Solution for LS Linear Regression — Recap from class

Recall the expression for the gradient:

$$\nabla J(w; D) = 2 X^\top (Xw - y) = 2 X^\top X w - 2 X^\top y$$

So, the **gradient is zero** iff:

$$X^\top X w = X^\top y$$

- This represents $p + 1$ linear equations for the entries of the weight vector
- These equations have a single solution if the matrix $X^\top X$ is invertible

### The closed-form recipe

- Assume we have the following labeled data:
  - Data matrix $X \in \mathbb{R}^{n \times (p+1)}$
  - Response vector $y \in \mathbb{R}$
- Compute the following $(p+1) \times (p+1)$ matrix:
  $$X^\top X \quad \text{(aka \emph{feature covariance matrix})}$$
- If $X^\top X$ is invertible, compute the following $(p+1) \times n$ matrix:
  $$X^\dagger := (X^\top X)^{-1} X^\top \quad \text{(aka \emph{pseudoinverse matrix})}$$
- The following weight vector **minimizes** $J(w; D)$:
  $$w^* = X^\dagger y$$
- This is a local (and global) minimum because the MSE loss is convex

### Analytical solution — worked example

First, let's compute the *feature covariance matrix*, $X^\top X \in \mathbb{R}^{(p+1)\times(p+1)}$:

$$X^\top X = \begin{bmatrix} 1 & 1 & 1 & 1 & 1 & 1 \\ 1.0 & 1.5 & 2.0 & 2.5 & 3.0 & 3.5 \\ 1 & 2 & 2 & 3 & 3 & 4 \end{bmatrix}
\begin{bmatrix} 1 & 1.0 & 1 \\ 1 & 1.5 & 2 \\ 1 & 2.0 & 2 \\ 1 & 2.5 & 3 \\ 1 & 3.0 & 3 \\ 1 & 3.5 & 4 \end{bmatrix}
= \begin{bmatrix} 6 & 13.5 & 15 \\ 13.5 & 34.75 & 38.5 \\ 15 & 38.5 & 43 \end{bmatrix}$$

Then, let's invert it:

$$(X^\top X)^{-1} = \begin{bmatrix} 1.333 & -0.333 & -0.167 \\ -0.333 & 3.667 & -3.167 \\ -0.167 & -3.167 & 2.917 \end{bmatrix}$$

The *pseudoinverse* matrix:

$$X^\dagger := (X^\top X)^{-1} X^\top
= \begin{bmatrix} \tfrac{4}{3} & -\tfrac{1}{3} & -\tfrac{1}{6} \\ -\tfrac{1}{3} & \tfrac{11}{3} & -\tfrac{19}{6} \\ -\tfrac{1}{6} & -\tfrac{19}{6} & \tfrac{35}{12} \end{bmatrix}
\begin{bmatrix} 1 & 1 & 1 & 1 & 1 & 1 \\ 1.0 & 1.5 & 2.0 & 2.5 & 3.0 & 3.5 \\ 1 & 2 & 2 & 3 & 3 & 4 \end{bmatrix}$$

$$= \begin{bmatrix} 0.833 & 0.500 & 0.333 & 0.000 & -0.167 & -0.500 \\ 0.167 & -1.167 & 0.667 & -0.667 & 1.167 & -0.167 \\ -0.417 & 0.917 & -0.667 & 0.667 & -0.917 & 0.417 \end{bmatrix}$$

The weight vector that minimizes the MSE:

$$w^* = X^\dagger y = \begin{bmatrix} 0.833 & 0.500 & 0.333 & 0.000 & -0.167 & -0.500 \\ 0.167 & -1.167 & 0.667 & -0.667 & 1.167 & -0.167 \\ -0.417 & 0.917 & -0.667 & 0.667 & -0.917 & 0.417 \end{bmatrix}
\begin{bmatrix} 2.0 \\ 3.3 \\ 3.8 \\ 5.1 \\ 5.5 \\ 6.2 \end{bmatrix}
= \begin{bmatrix} 0.5667 \\ 1.0000 \\ 0.6000 \end{bmatrix}$$

### Analytical Solution vs. GD

**The gradient is zero in $w$ iff $w$ solves this set of linear equations:** $X^\top X w = X^\top y$

$$w^* = (X^\top X)^{-1} X^\top y = X^\dagger y = \begin{bmatrix} 0.5667 \\ 1.0000 \\ 0.6000 \end{bmatrix}$$

Now we can compare this with $w^{(3)}$ (mbgd full epoch) from the mini batch to our $w^*$:

$$w^{(3)} = \begin{bmatrix} 0.197752625 \\ 0.491557975 \\ 0.554970475 \end{bmatrix}$$

### Full-batch vs. mini-batch GD (convergence comparison)

*Figure: "Full-batch vs mini-batch GD", first 20 epochs, MSE on the full data (axis 0–5); the dashed line is the analytical minimum, i.e. the analytical MSE from the normal equations $(X^\top X)^{-1} X^\top y$: 0.028889. Mini-batch GD (MSE after each epoch; 3 updates/epoch) drops toward the minimum much faster (within ~3–4 epochs) than full-batch GD (1 iteration = 1 epoch), which takes about 10 epochs; both approach the dashed analytical minimum.*

*Figure: the same comparison on a log-scale MSE axis ("Log MSE — 20 epochs — vs analytical minimum (0.028889)"). Both curves decrease steadily; the mini-batch curve plateaus slightly above the dashed analytical MSE line, and full-batch catches up around epoch ~13. Both methods approach but hover just above the analytical minimum.*

## Sum up

We went through 3 ways to approach Linear regression:

- **Gradient Descent**
  - Computing the loss for the whole data at once
- **Mini batch gradient descent**
  - Working in batches
- **Analytical solutions**
  - Using the inverse matrix

*(Final slide: Questions?)*
