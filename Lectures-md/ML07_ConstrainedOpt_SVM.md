# ML07 — Constrained Optimization 2, SVM

> Merged file — contains the following decks in order: `ML07a_ConstrainedOpt-3` `ML07b_LinClass4_SVM-3`

---

# Optimization with Constraints

> Source: `ML07a_ConstrainedOpt-3.pdf` — CS3141: Machine Learning from Data (2026), Prof. Ilan Gronau, Dr. Alon Kipnis.

Topics of this lecture: **The Lagrangian**, **Gradient Conditions**, **Dual Formulation**.

**Deck outline:**
1. Optimization with constraints — basics
2. The Lagrangian and gradient conditions
3. Min-max formulation
4. The dual max-min problem

---

## Max Margin Linear Classifier — Recap

A max-margin linear classifier is found by solving the following constrained optimization problem:

$$\min_{(w_0\; w)\in\mathbb{R}^{p+1}}\{\|w\|\} \;\; ; \;\; \text{s.t.}\;\; y_i\left(w^\top x^{(i)} + w_0\right) - 1 \ge 0 \quad \forall i = 1 \dots n$$

- $y_i = 1 \;\Rightarrow\; w^\top x^{(i)} + w_0 \ge 1$
- $y_i = -1 \;\Rightarrow\; w^\top x^{(i)} + w_0 \le -1$
- Margin size $= \frac{1}{\|w\|}$ → by minimizing $\|w\|$ we maximize the margin

*Figure: the separating hyperplane $H_{(w_0,w)}$ with the value of $w^\top x + w_0$ ranging over $-2,-1,0,1,2$; the margin band on each side of the hyperplane has width $\frac{1}{\|w\|}$.*

- Last week we saw an **indirect** way to solve this problem by minimizing the *hinge loss*:

$$L_{hinge}(w_0, w; D) = \frac{1}{2}\|w\|^2 + \frac{C}{n}\sum_{i=1}^{n}\max\left\{0\; ;\; 1 - y_i\left(w^\top x^{(i)} + w_0\right)\right\}$$

- Hyperparameter $C$ is used to control the tradeoff between the **margin size** and the amount of **margin violations**
- Today we'll see how to address the constrained optimization problem **directly**:
  - General techniques for dealing with constrained optimization
  - Application of these techniques to the max-margin problem

---

## Optimization With Constraints — Basics

We wish to solve a *constrained minimization problem*:

$$\min_{x\in\mathbb{R}^d}\{f(x)\} \;\; ; \;\; \text{s.t.}\;\; g_i(x) \le 0 \quad \forall i = 1 \dots m$$

- Solving constrained optimization problems **cannot** be done using simple gradient considerations on $f(x)$
- This is because the optimal solution is typically **on the boundaries** of the feasible domain (when some constraints are met with equality)

*Figure: a 1-D function $f(x)$ with feasible domain defined by $g_1(x) = x - 20$ and $g_2(x) = -x$ (i.e. $0 \le x \le 20$). The unconstrained minimum of $f$ lies outside the feasible domain, so the optimal solution point sits on the boundary $x = 20$, where $f(x^*)$ is the constrained minimum — illustrating that the solution is at the boundary, not where $\nabla f = 0$.*

- We'll see several useful concepts for analyzing and solving constrained optimization problems:
  - The **Lagrangian**
  - **Gradient conditions** when constraints are met with equality
  - The **dual** optimization problem
  - **Karush-Kuhn-Tucker (KKT) conditions**

### Notations

- We use $x$ to denote points in the optimization space $\mathbb{R}^d$
- $f$ is the **objective function** and $g_1, \dots, g_m$ are the **constraints**
- If $g_i(x) \le 0 \;\; \forall i = 1 \dots m$, then $x$ is said to be **feasible**
- $x^* \in \mathbb{R}^d$ is said to be a **solution** if:

$$f(x^*) = \min_{x\in\mathbb{R}^d}\{f(x) \mid g_i(x) \le 0 \quad \forall i = 1 \dots m\}$$

**Remarks:**
- We assume that $f, g_1, \dots, g_m$ are continuous and differentiable
- The discussion also applies to *constrained maximization problems*

---

## The Lagrangian

We wish to solve a constrained minimization problem:

$$\min_{x\in\mathbb{R}^d}\{\, f(x) \mid g_i(x) \le 0 \quad \forall i = 1 \dots m \,\}$$

- A useful way to account for constraints is to consider the following function $\mathcal{L} : \mathbb{R}^{d+m} \to \mathbb{R}$, which is called the **Lagrangian**:

$$\mathcal{L}(x, \lambda) = f(x) + \sum_{i=1}^{m}\lambda_i g_i(x) \qquad (\,\lambda = (\lambda_1, \dots, \lambda_m)\,)$$

- The scalar factors $\lambda_1 \dots \lambda_m$ are called **Lagrange multipliers**
- Analyzing the Lagrangian provides useful information on the constrained problem
- We start with a simple special case of constrained minimization, where we have a **single equality constraint**:

$$\min_{x\in\mathbb{R}^d}\{\, f(x) \mid g_1(x) = 0 \,\}$$

---

## Single Equality Constraint

We wish to solve:

$$\min_{x\in\mathbb{R}^d}\{\, f(x) \mid g_1(x) = 0 \,\}$$

The Lagrangian of this problem is:

$$\mathcal{L}(x, \lambda_1) = f(x) + \lambda_1 g_1(x)$$

(this is a function $\mathcal{L} : \mathbb{R}^{d+1} \to \mathbb{R}$)

**Claim:** if $x^* \in \mathbb{R}^d$ solves the constrained minimization problem, then there is $\lambda_1^* \in \mathbb{R}$ such that $\nabla\mathcal{L}(x^*, \lambda_1^*) = 0$

**Why is this useful?**
- Candidate solutions can be found by seeking points in which the gradient of the Lagrangian is zero (in analogy with unconstrained minimization)
- This condition sometimes provides an **analytical solution** to the constrained optimization problem

### Equivalent gradient condition

Notice that:

$$\nabla\mathcal{L}(x, \lambda_1) = 0 \;\;\Leftrightarrow\;\; \nabla f(x) + \lambda_1\nabla g_1(x) = 0 \;\; \text{and} \;\; g_1(x) = 0$$

Because $g_1(x) = 0$ is guaranteed for every feasible solution, the claim can be rephrased:

**Claim:** if $x^* \in \mathbb{R}^d$ solves the constrained minimization problem, then there is $\lambda_1^* \in \mathbb{R}$ such that

$$\nabla f(x^*) + \lambda_1^*\nabla g_1(x^*) = 0$$

(the vectors $\nabla f(x^*)$ and $\nabla g_1(x^*)$ are **proportional**)

### Illustration

*Figure: a topographic contour map of the objective $f(x)$ over $(x_1, x_2)$ (contour levels e.g. 900, 1000), with the closed feasible line $\{x \mid g_1(x) = 0\}$ drawn on top; $\nabla f(x)$ is marked by red arrows at several points on the line. The min point $x^*$ and max point are marked. At these min/max points $\nabla f(x)$ is orthogonal to the feasible line, and at other locations it is not — illustrating the gradient condition.*

### Proof sketch

- **Observation 1:** The gradient $\nabla g_1(x)$ is perpendicular to the surface $\{x \mid g_1(x) = 0\}$.
  *Figure: the closed curve $g_1(x)=0$ with neighboring level sets $g_1(x)=-1$ (inside) and $g_1(x)=1$ (outside); arrows show $\nabla g_1$ pointing perpendicular to the curve at every point.*
- **Observation 2:** $x^*$ belongs to the surface $\{x \mid g_1(x) = 0\}$.
  *Figure: the point $x^*$ marked on the curve, with the arrow $\nabla g_1(x^*)$ perpendicular to the curve at $x^*$.*
- **Observation 3:** If $\nabla f(x^*)$ has any orthogonal component to $\nabla g_1(x^*)$, we could move slightly within $\{x \mid g_1(x) = 0\}$ (in direction $u$ or $-u$ tangent to the surface) and decrease $f(x)$.
  - As this violates the optimality of $x^*$, this means that $\nabla f(x^*)$ **does not have an orthogonal component to** $\nabla g_1(x^*)$
- This implies that $\nabla f(x^*)$ and $\nabla g_1(x^*)$ are in the same (or opposite) direction, and thus there is $\lambda_1 \in \mathbb{R}$ such that:

$$\nabla f(x^*) + \lambda_1\nabla g_1(x^*) = 0 \qquad \blacksquare$$

---

## Usage Examples of Gradient Conditions

### Example 1

Consider the following constrained problem:

$$\min_{x\in\mathbb{R}^2}\{\; x_1^2 + x_2^2 \;\mid\; x_1 + x_2 = 2 \}$$

*Figure: concentric circles (contours of $x_1^2+x_2^2$) and the line $x_1+x_2=2$; the solution is the point where the line is tangent to a circle.*

**Step 1:** Define objective function $f$ and constraint function $g_1$:
- $f(x) = x_1^2 + x_2^2$
- $g_1(x) = 2 - x_1 - x_2$

**Step 2:** Write the Lagrangian:

$$\mathcal{L}(x_1, x_2, \lambda_1) = x_1^2 + x_2^2 + \lambda_1(2 - x_1 - x_2)$$

**Step 3:** Solve $\nabla\mathcal{L}(x_1, x_2, \lambda_1) = 0$:

$$\begin{pmatrix} 2x_1 - \lambda_1 \\ 2x_2 - \lambda_1 \\ 2 - x_1 - x_2 \end{pmatrix} = \begin{pmatrix} 0 \\ 0 \\ 0 \end{pmatrix} \;\;\Rightarrow\;\; \frac{\lambda_1^*}{2} = x_1^* = x_2^* = 1$$

### Example 2

Consider the following constrained problem:

$$\min_{x\in\mathbb{R}^2}\{\; f(x) \;\mid\; x_1^2 + x_2^2 = 3 \;\}$$

where the contours of $f(x)$ are specified in an image.

*Figure: a contour plot of some $f(x)$, with the feasible domain $\{x \mid x_1^2 + x_2^2 = 3\}$ drawn as a red circle of radius $\sqrt{3}$ centered at the origin.*

**Step 1:** Write the Lagrangian:

$$\mathcal{L}(x_1, x_2, \lambda_1) = f(x) + \lambda_1(3 - x_1^2 - x_2^2)$$

**Step 2:** Solve $\nabla\mathcal{L}(x_1, x_2, \lambda_1) = 0$:

$$\Leftrightarrow \;\; \nabla f(x) - 2\lambda_1 x = 0 \;\;\wedge\;\; x_1^2 + x_2^2 = 3$$

$$\Leftrightarrow \;\; \nabla f(x) \propto x \;\;\wedge\;\; x_1^2 + x_2^2 = 3$$

*Figure: on the red circle, the candidate solution points are marked — exactly the points where $\nabla f(x)$ (arrows) is proportional to $x$, i.e. points where the gradient points along the radial direction.*

### Example 3 — entropy upper bound

This claim can also be used to produce a tight upper bound for the entropy:

$$H(p) = -\sum_{i=1}^{k} p_i \log(p_i) \;\le\; \log(k)$$

In Lecture 3 we proved this by using the inequality $\ln(x) \le 1 - \frac{1}{x}$, but this bound can be established more directly using the Lagrangian. You'll see this in the recitation next week.

---

## Multiple Equality Constraints

The claim extends to problems with multiple equality constraints:

$$\min_{x\in\mathbb{R}^d}\{\; f(x) \mid g_i(x) = 0 \quad \forall i = 1 \dots m \;\}$$

The Lagrangian is:

$$\mathcal{L}(x, \lambda) = f(x) + \sum_{i=1}^{m}\lambda_i g_i(x)$$

**Claim:** If $x^* \in \mathbb{R}^d$ solves the constrained minimization problem, then there is $\lambda \in \mathbb{R}^m$ such that $\nabla\mathcal{L}(x^*, \lambda) = 0$, which is equivalent to:

$$\nabla f(x^*) + \sum_{i=1}^{m}\lambda_i\nabla g_i(x^*) = 0 \quad\wedge\quad g_i(x^*) = 0 \quad \forall i = 1 \dots m$$

**Proof sketch:**
- We follow similar arguments as used in the single equality case
- We observe that $\nabla g_i(x)$ is orthogonal to the feasible surface
- This means that for an optimal solution $x^*$ and a vector $u$ such that $u^\top\nabla g_i(x^*) = 0$ for every $i = 1 \dots m$, we also have $u^\top\nabla f(x^*) = 0$
- This implies that $\nabla f(x^*)$ must be a **linear combination** of the $\nabla g_i(x^*)$'s

---

## Min-Max Formulation

Back to **inequality** constraints:

$$\min_{x\in\mathbb{R}^d}\{\; f(x) \mid g_i(x) \le 0 \quad \forall i = 1 \dots m \;\}$$

The Lagrangian is: $\;\mathcal{L}(x, \lambda) = f(x) + \sum_{i=1}^{m}\lambda_i g_i(x)$

**Claim:** This **constrained** optimization problem is equivalent to the **unconstrained** min-max problem:

$$\min_{x\in\mathbb{R}^d}\left\{\max_{\lambda\in\mathbb{R}^m ;\; \lambda\ge 0}\{\mathcal{L}(x, \lambda)\}\right\}$$

**Intuition:**
- The **outer min** enforces the minimization of the objective function
- The **inner max** enforces the constraints via Lagrange multipliers

### Proof of the equivalence

$$\min_{x\in\mathbb{R}^d}\{\; f(x) \mid g_i(x) \le 0 \;\; \forall i = 1 \dots m \;\} \;=\; \min_{x\in\mathbb{R}^d}\left\{\max_{\lambda\in\mathbb{R}^m ;\; \lambda\ge 0}\{\mathcal{L}(x, \lambda)\}\right\}$$

[ shown here for $m = 1$; similar arguments apply also for larger $m$ ]

**Subclaim 1:** If $x^*$ solves the min-max problem, then it satisfies the constraint $g_1(x) \le 0$.
- If $g_1(x) > 0$, then $\max_{\lambda_1\ge 0}\{\mathcal{L}(x, \lambda_1)\}$ is **unbounded**, because we can increase $\lambda_1$ to obtain arbitrarily large $\mathcal{L}(x, \lambda_1) = f(x) + \lambda_1 g_1(x)$
- This implies that such $x$ cannot solve the min-max problem

**Subclaim 2:** If $x$ satisfies the constraint $g_1(x) \le 0$, then $\max_{\lambda_1\ge 0}\{\mathcal{L}(x, \lambda_1)\} = f(x)$.
- $\lambda_1 \ge 0$ → $\lambda_1 g_1(x) \le 0$ → $\mathcal{L}(x, \lambda_1) = f(x) + \lambda_1 g_1(x) \le f(x)$
- So: $\;\max_{\lambda_1\ge 0}\{\mathcal{L}(x, \lambda_1)\} \le f(x)$
- $\lambda_1 = 0$ → $\mathcal{L}(x, \lambda_1 = 0) = f(x) + 0\cdot g_1(x) = f(x)$
- So: $\;\max_{\lambda_1\ge 0}\{\mathcal{L}(x, \lambda_1)\} \ge f(x)$

**Combining the subclaims:**

By Subclaim 1 (the min-max solution must be feasible):

$$\min_{x\in\mathbb{R}^d}\left\{\max_{\lambda_1\ge 0}\{\mathcal{L}(x, \lambda_1)\}\right\} = \min_{x\in\mathbb{R}^d \mid g_1(x)\le 0}\left\{\max_{\lambda_1\ge 0}\{\mathcal{L}(x, \lambda_1)\}\right\}$$

By Subclaim 2 (on the feasible set the inner max equals $f$):

$$\min_{x\in\mathbb{R}^d \mid g_1(x)\le 0}\left\{\max_{\lambda_1\ge 0}\{\mathcal{L}(x, \lambda_1)\}\right\} = \min_{x\in\mathbb{R}^d \mid g_1(x)\le 0}\{\; f(x) \;\} \qquad \blacksquare$$

---

## Complementary Slackness

The constrained optimization problem is equivalent to the unconstrained min-max problem:

$$\min_{x\in\mathbb{R}^d}\{\; f(x) \mid g_i(x) \le 0 \;\; \forall i = 1 \dots m \;\} = \min_{x\in\mathbb{R}^d}\left\{\max_{\lambda\in\mathbb{R}^m ;\; \lambda\ge 0}\{\mathcal{L}(x, \lambda)\}\right\}$$

**What does this imply?**
- If $x^*$ solves the constrained problem, then it also solves the min-max problem with some $\lambda^* \in \mathbb{R}^m$ s.t. $\lambda^* \ge 0$
- For such $x^*, \lambda^*$, we have $f(x^*) = \mathcal{L}(x^*, \lambda^*)$ → $\sum_{i=1}^{m}\lambda_i^* g_i(x^*) = 0$
- This implies the following **complementary slackness** condition:

$$\lambda_i^*\, g_i(x^*) = 0 \quad \forall i = 1, \dots, m$$

$$\left(\; g_i(x^*) < 0 \;\Rightarrow\; \lambda_i^* = 0 \quad \text{and} \quad \lambda_i^* > 0 \;\Rightarrow\; g_i(x^*) = 0 \;\right)$$

---

## The Dual Max-Min Problem

The constrained optimization problem is equivalent to the unconstrained min-max problem (as above). Now we define the **dual max-min problem**:

$$\max_{\lambda\in\mathbb{R}^m ;\; \lambda\ge 0}\left\{\min_{x\in\mathbb{R}^d}\{\mathcal{L}(x, \lambda)\}\right\}$$

The **dual** problem provides a **lower bound** to the (original) **primal** problem.

**Claim:** The dual problem provides a LB to the (original) primal problem:

$$\max_{\lambda\in\mathbb{R}^m ;\; \lambda\ge 0}\left\{\min_{x\in\mathbb{R}^d}\{\mathcal{L}(x, \lambda)\}\right\} \;\le\; \min_{x\in\mathbb{R}^d}\left\{\max_{\lambda\in\mathbb{R}^m ;\; \lambda\ge 0}\{\mathcal{L}(x, \lambda)\}\right\}$$

**Proof:**
- Denote:

$$\mathcal{L}^{\min}(\lambda) := \min_{x\in\mathbb{R}^d}\{\mathcal{L}(x, \lambda)\} \quad ; \quad \mathcal{L}^{\max}(x) := \max_{\lambda\in\mathbb{R}^m ;\; \lambda\ge 0}\{\mathcal{L}(x, \lambda)\}$$

- This implies that $\mathcal{L}^{\min}(\lambda) \le \mathcal{L}(x, \lambda)$ for any $x \in \mathbb{R}^d$, $\lambda \ge 0$
- So, the dual problem provides a LB to $\mathcal{L}^{\max}(x)$ (for any $x \in \mathbb{R}^d$):

$$\max_{\lambda\in\mathbb{R}^m ;\; \lambda\ge 0}\left\{\min_{x\in\mathbb{R}^d}\{\mathcal{L}(x, \lambda)\}\right\} = \max_{\lambda\in\mathbb{R}^m ;\; \lambda\ge 0}\{\mathcal{L}^{\min}(\lambda)\} \;\le\; \max_{\lambda\in\mathbb{R}^m ;\; \lambda\ge 0}\{\,\mathcal{L}(x, \lambda)\,\} = \mathcal{L}^{\max}(x)$$

- Because this is valid for **any** $x \in \mathbb{R}^d$, we get:

$$\max_{\lambda\in\mathbb{R}^m ;\; \lambda\ge 0}\left\{\min_{x\in\mathbb{R}^d}\{\mathcal{L}(x, \lambda)\}\right\} \;\le\; \min_{x\in\mathbb{R}^d}\{\,\mathcal{L}^{\max}(x)\,\} = \min_{x\in\mathbb{R}^d}\left\{\max_{\lambda\in\mathbb{R}^m ;\; \lambda\ge 0}\{\mathcal{L}(x, \lambda)\}\right\} \qquad \blacksquare$$

---

## The Primal-Dual Formulation

The constrained optimization problem is equivalent to the **primal** problem and bounded from below by the **dual** max-min problem:

$$\min_{x\in\mathbb{R}^d}\{\; f(x) \mid g_i(x) \le 0 \;\; \forall i = 1 \dots m \;\} \;=\; \min_{x\in\mathbb{R}^d}\left\{\max_{\lambda\in\mathbb{R}^m ;\; \lambda\ge 0}\{\mathcal{L}(x, \lambda)\}\right\} \;\ge\; \max_{\lambda\in\mathbb{R}^m ;\; \lambda\ge 0}\left\{\min_{x\in\mathbb{R}^d}\{\mathcal{L}(x, \lambda)\}\right\}$$

where $\;\mathcal{L}(x, \lambda) = f(x) + \sum_{i=1}^{m}\lambda_i g_i(x)$

*Figure: a 3-D saddle surface with a marked saddle point ("Min-Max"): moving along one direction the point is a max, along the other a min — illustrating where the primal min-max and dual max-min meet.*

- The dual problem is potentially **easier to solve**, because the inner minimization is **unconstrained** and the outer maximization has **simple constraints** ($\lambda \in \mathbb{R}^m$, $\lambda \ge 0$)
- It is typically solved by requiring $\dfrac{\partial}{\partial x_j}\mathcal{L}(x, \lambda) = 0 \quad \forall j = 1 \dots d$
- In some common scenarios the bound above holds in **equality** and the solutions of the primal and dual problems **coincide** (this will be the case for the max-margin problem)

---

## Karush-Kuhn-Tucker (KKT) Conditions

If $(x^*, \lambda^*)$ jointly solve the primal and dual problem, they satisfy:

- **Primal feasibility:** $\;g_i(x^*) \le 0 \quad \forall i = 1 \dots m$
- **Dual feasibility:** $\;\lambda_i^* \ge 0 \quad \forall i = 1 \dots m$
- **Complementary slackness:** $\;\lambda_i^*\, g_i(x^*) = 0 \quad \forall i = 1 \dots m$
- **Stationarity:** $\;\dfrac{\partial}{\partial x_j}\mathcal{L}(x^*, \lambda^*) = 0 \quad \forall j = 1 \dots d$

These are called the **Karush-Kuhn-Tucker (KKT) conditions**.

---

## Constrained Optimization — Summary

$$\min_{x\in\mathbb{R}^d}\{\; f(x) \mid g_i(x) \le 0 \quad \forall i = 1 \dots m \;\}$$

- The solution of a constrained optimization typically lies **at the boundary** of the feasible region (some constraints satisfied with equality)
- This makes it challenging, because we don't typically have $\nabla f(x) = 0$
- The **Lagrangian** is helpful for analyzing constrained optimization:

$$\mathcal{L}(x, \lambda) = f(x) + \sum_{i=1}^{m}\lambda_i g_i(x)$$

- The constrained optimization problem is **equivalent** to the **primal** max-min problem and **bounded** by the **dual** max-min problem:

$$\min_{x\in\mathbb{R}^d}\left\{\max_{\lambda\in\mathbb{R}^m ;\; \lambda\ge 0}\{\mathcal{L}(x, \lambda)\}\right\} \quad ; \quad \max_{\lambda\in\mathbb{R}^m ;\; \lambda\ge 0}\left\{\min_{x\in\mathbb{R}^d}\{\mathcal{L}(x, \lambda)\}\right\}$$

- In some scenarios, this bound is **tight** and optimization is achieved by **jointly solving the primal and dual problems**
- This is done by enforcing the **KKT conditions** (+ additional tricks)

---

# Linear Classification (4): The Support Vector Machine (SVM), Dual SVM, Dual Perceptron

> Source: `ML07b_LinClass4_SVM-3.pdf` — CS3141: Machine Learning from Data (2026), Prof. Ilan Gronau, Dr. Alon Kipnis.

*Title slide figure: a 2D dataset (red / blue points) separated by a linear classifier with a margin band; the points touching the margin are highlighted (the support vectors).*

## Max-Margin Linear Classifier — Recap

- The objective: find linear separation with **max margin**:

$$
\min_{(w_0,w)\in\mathbb{R}^{p+1}} \{\|w\|\} \quad ; \quad \text{s.t.} \quad y_i\left(w^\top x^{(i)} + w_0\right) - 1 \ge 0 \quad \forall i = 1\ldots n
$$

  (recall that the size of the margin is $\frac{1}{\|w\|}$)

- The objective function for minimization is simple ($\|w\|$), but optimizing **with constraints** is difficult.
- We saw a general approach for solving constrained optimization problems using the **Lagrangian** and the **primal-dual formulation**.
- We'll apply this formulation to the max-margin problem to obtain the **support vector machine (SVM)**.
- We won't see a complete description of a solution to the SVM, but we will understand the fundamental ideas.

*Figure: linearly separable 2D data with a separating hyperplane and its margin band.*

## Overview (deck outline)

1. Primal-dual formulation for max-margin and the support vectors
2. The dual Perceptron
3. The dual SVM and soft margins

---

# Part 1: Primal-Dual Formulation for Max-Margin and the Support Vectors

## Lagrangian of the Max Margin Problem

- Original formulation of the max-margin problem (equivalent squared-norm form):

$$
\min_{(w_0,w)\in\mathbb{R}^{p+1}} \left\{\tfrac{1}{2}\|w\|^2\right\} \quad ; \quad \text{s.t.} \quad y_i\left(w^\top x^{(i)} + w_0\right) - 1 \ge 0 \quad \forall i = 1\ldots n
$$

  - **Objective function:** $f(w_0, w) = \tfrac{1}{2}\|w\|^2$
  - **Constraint functions:** $g_i(w_0, w) = 1 - y_i\left(w^\top x^{(i)} + w_0\right)$

    $g_i(w_0,w) \le 0$ iff sample $x^{(i)}$ satisfies margin constraints.

- The **Lagrangian** of the max margin problem, with $(w_0,w)\in\mathbb{R}^{p+1}$, $\lambda\in\mathbb{R}^n$:

$$
\mathcal{L}(w_0, w, \lambda) \;=\; \tfrac{1}{2}\|w\|^2 + \sum_{i=1}^{n} \lambda_i\left(1 - y_i\left(w^\top x^{(i)} + w_0\right)\right)
$$

## The Primal-Dual Formulation

| Primal problem | Dual problem |
|---|---|
| $\min\limits_{(w_0,w)\in\mathbb{R}^{p+1}} \left\{ \max\limits_{\lambda\in\mathbb{R}^n;\ \lambda\ge 0} \{\mathcal{L}(w_0,w,\lambda)\} \right\}$ | $\max\limits_{\lambda\in\mathbb{R}^n;\ \lambda\ge 0} \left\{ \min\limits_{(w_0,w)\in\mathbb{R}^{p+1}} \mathcal{L}(w_0,w,\lambda) \right\}$ |

- We showed that the **primal** problem is equivalent to the original constrained problem, and the **dual** problem provides a lower bound (LB).
- This LB is **tight** in the case of max-margin (if data is linearly separable), so we can solve the max-margin problem by searching for $(w_0,w)\in\mathbb{R}^{p+1}$ and $\lambda\in\mathbb{R}^n$ that **jointly solve** the primal and dual problems.
- If we wish to find $(w_0, w, \lambda)$ that solves the **dual problem**, then it must solve the internal minimization problem:

$$
\mathcal{L}(w_0, w, \lambda) \;=\; \min_{(w_0', w')\in\mathbb{R}^{p+1}} \mathcal{L}(w_0', w', \lambda)
$$

- This implies that $\dfrac{\partial}{\partial w_j}\mathcal{L}(w_0,w,\lambda) = 0$ for $j = 0\ldots p$ &nbsp; (**KKT stationarity**).

## Partial Derivatives of the Lagrangian

The partial derivatives of the Lagrangian with respect to $w_0 \ldots w_p$:

$$
\frac{\partial}{\partial w_j}\mathcal{L}(w_0,w,\lambda) \;=\; \frac{\partial}{\partial w_j}\tfrac{1}{2}\|w\|^2 + \sum_{i=1}^{n}\lambda_i \frac{\partial}{\partial w_j}\left(1 - y_i\left(w^\top x^{(i)} + w_0\right)\right)
$$

Computing each term:

- $\dfrac{\partial}{\partial w_j}\tfrac{1}{2}\|w\|^2 = \dfrac{\partial}{\partial w_j}\tfrac{1}{2}\sum_{l=1}^{p} w_l^2 = \tfrac{1}{2}\sum_{l=1}^{p}\dfrac{\partial}{\partial w_j} w_l^2 = \begin{cases} 0, & j = 0 \\ w_j, & j > 0 \end{cases}$

- $\dfrac{\partial}{\partial w_j}\left(1 - y_i\left(w^\top x^{(i)} - w_0\right)\right) = -y_i \dfrac{\partial}{\partial w_j}\left(w^\top x^{(i)} + w_0\right) = \begin{cases} -y_i, & j = 0 \\ -y_i x_j^{(i)}, & j > 0 \end{cases}$

Combining:

$$
\frac{\partial}{\partial w_j}\mathcal{L}(w_0,w,\lambda) = \begin{cases} -\sum_{i=1}^{n}\lambda_i y_i, & j = 0 \\[4pt] w_j - \sum_{i=1}^{n}\lambda_i y_i x_j^{(i)}, & j > 0 \end{cases}
$$

That is:

$$
\frac{\partial}{\partial w_0}\mathcal{L}(w_0,w,\lambda) = -\sum_{i=1}^{n}\lambda_i y_i
\qquad ; \qquad
\frac{\partial}{\partial w_j}\mathcal{L}(w_0,w,\lambda) = w_j - \sum_{i=1}^{n}\lambda_i y_i x_j^{(i)}\,, \quad j = 1\ldots p
$$

## KKT Conditions for Optimality

- If $(w_0, w, \lambda)$ solves the **dual problem**, then $\dfrac{\partial}{\partial w_j}\mathcal{L}(w_0,w,\lambda) = 0$ for $j = 0\ldots p$ (the **stationarity** condition).
- Plugging in the partial derivatives:

$$
0 = \frac{\partial}{\partial w_0}\mathcal{L}(w_0,w,\lambda) = -\sum_{i=1}^{n}\lambda_i y_i \;\;\Rightarrow\;\; \sum_{i=1}^{n}\lambda_i y_i = 0
$$

  For $j = 1\ldots p$:

$$
0 = \frac{\partial}{\partial w_j}\mathcal{L}(w_0,w,\lambda) = w_j - \sum_{i=1}^{n}\lambda_i y_i x_j^{(i)} \;\;\Rightarrow\;\; w_j = \sum_{i=1}^{n}\lambda_i y_i x_j^{(i)} \;\;\Rightarrow\;\; w = \sum_{i=1}^{n}\lambda_i y_i x^{(i)}
$$

- We add to this the **complementary slackness** conditions (also one of the KKT conditions), implied by the fact that $(w_0, w, \lambda)$ also solves the **primal problem**:

$$
\forall i = 1\ldots n: \quad \lambda_i > 0 \;\Rightarrow\; g_i(w_0, w) = 0 \;\Rightarrow\; y_i\left(w^\top x^{(i)} + w_0\right) = 1
$$

- This means that $\lambda_i > 0$ only if $x^{(i)}$ is **exactly on the margin**.

## The Support Vectors

If $(w_0, w, \lambda)$ solves the primal and dual problems, then we have:

$$
\sum_{i=1}^{n}\lambda_i y_i = 0
\quad ; \quad
w = \sum_{i=1}^{n}\lambda_i y_i x^{(i)}
\quad ; \quad
\lambda_i > 0 \;\Rightarrow\; y_i\left(w^\top x^{(i)} + w_0\right) = 1
$$

**Conclusions:**

- $w$ is a **positive linear combination** of $y_i x^{(i)}$ for samples that lie **exactly on the margin** of the hyperplane $H_{w_0,w}$.
- These are the **support vectors** of the solution.
- From the condition $\sum_i \lambda_i y_i = 0$: the **sum of the $\lambda_i$ coefficients of positive support vectors is identical to the sum of the $\lambda_i$ coefficients of negative support vectors**.

*Figure: 2D dataset with separating hyperplane and margin band; points on the margin (highlighted) have $\lambda_i > 0$, all other points (both red and blue, away from the margin) have $\lambda_i = 0$.*

### How many samples are in the support?

- For data in $\mathbb{R}^p$, this is **typically $p+1$**.
- *Illustrations:* for $p=1$ (points on a line, 2 support vectors flanking the threshold) and $p=2$ (2D data with 3 support vectors on the margin band).
- If data is "aligned" or has symmetric properties, then the number of samples lying exactly on the margin can be $\ne p+1$ (smaller or larger).

### Toward the dual Perceptron

- The max-margin linear classifier can be found by searching for values of the **dual variables** $\lambda_1 \ldots \lambda_n$ that satisfy the above conditions.
- Note that in other linear classifiers (e.g., the Perceptron and LoR), the weight vector $w$ was also obtained as a linear combination of the samples:

$$
w = \sum_{i=1}^{n}\lambda_i\, x^{(i)}
$$

- We'll next use this fact to introduce the **dual Perceptron** algorithm.

---

# Part 2: The Dual Perceptron

## The Perceptron Update — Revisited

- Recall the perceptron update:
  - **Predict:** $\hat{y}_i = \operatorname{sign}\left(w^\top x^{(i)}\right)$
  - **Update:**
    - If $(y_i = \phantom{-}1 \ne \hat{y}_i)$, then $w \leftarrow w + 2\eta x^{(i)}$
    - If $(y_i = -1 \ne \hat{y}_i)$, then $w \leftarrow w - 2\eta x^{(i)}$

  [ here, $w = (w_0 \ldots w_p)$ includes the bias term and we add $x_0^{(i)} = 1$ ]

- This can be expressed more compactly as:

$$
\text{If } \left(y_i \ne \operatorname{sign}\left(w^\top x^{(i)}\right)\right), \text{ then } w \leftarrow w + 2\eta\, y_i x^{(i)}
$$

- Throughout the perceptron algorithm we **add fractions of $y_i x^{(i)}$ to $w$**.
- Assuming we initialize the algorithm with $w = 0$, we can represent $w$ in each iteration as a positive linear combination of $y_i x^{(i)}$:

$$
w = \sum_{i=1}^{n}\lambda_i y_i x^{(i)} \quad \text{s.t. } \lambda_i \ge 0\,,\; i = 1\ldots n
$$

- The **support vectors** of the solution here are the samples that were identified as **misclassified at some point in the algorithm**.

## The Dual Perceptron Algorithm

*(We assume the convention $\operatorname{sign}(0) = 1$.)*

**Original formulation:**

1. Initialize $w \leftarrow 0 \in \mathbb{R}^p$
2. Iterate until termination:
   - For $i = 1\ldots n$:
     - $\hat{y}_i \leftarrow \operatorname{sign}\left(w^\top x^{(i)}\right)$
     - If $(y_i \ne \hat{y}_i)$, then $w \leftarrow w + 2\eta\, y_i x^{(i)}$

**Dual formulation:**

1. Initialize $\lambda \leftarrow 0 \in \mathbb{R}^n$
2. Iterate until termination:
   - For $i = 1\ldots n$:
     - $\hat{y}_i \leftarrow \operatorname{sign}\left(\sum_{j=1}^{n}\lambda_j y_j \left(x^{(j)\top} x^{(i)}\right)\right)$
     - If $(y_i \ne \hat{y}_i)$, then $\lambda_i \leftarrow \lambda_i + 2\eta$

**Why the dual prediction rule is equivalent** — substituting $w = \sum_j \lambda_j y_j x^{(j)}$:

$$
w^\top x^{(i)}
= \left(\sum_{j=1}^{n}\lambda_j y_j x^{(j)}\right)^{\!\top} x^{(i)}
= \left(\sum_{j=1}^{n}\lambda_j y_j x^{(j)\top}\right) x^{(i)}
= \sum_{j=1}^{n}\lambda_j y_j \left(x^{(j)\top} x^{(i)}\right)
$$

**Observations:**

- Prediction in the dual perceptron involves taking **inner products of pairs of samples**: $\;w^\top x^{(i)} = \sum_{j=1}^{n}\lambda_j y_j \left(x^{(j)\top}x^{(i)}\right)$
- The update becomes trivial — either add $2\eta$ to $\lambda_i$ or not.
- We only need to hold the **positive** $\lambda_i$s, which are associated with the **support vectors**.

---

# Part 3: The Dual SVM and Soft Margins

## The Dual SVM — Derivation

- The dual SVM is derived by taking the dual max-min problem and applying the optimality conditions we reached for $(w_0, w, \lambda)$:

$$
\max_{\lambda\in\mathbb{R}^n;\ \lambda\ge 0} \left\{ \min_{(w_0,w)\in\mathbb{R}^{p+1}} \mathcal{L}(w_0,w,\lambda) \right\}
$$

$$
\sum_{i=1}^{n}\lambda_i y_i = 0
\quad ; \quad
w = \sum_{i=1}^{n}\lambda_i y_i x^{(i)}
\quad ; \quad
\lambda_i > 0 \Rightarrow y_i\left(w^\top x^{(i)} + w_0\right) = 1
$$

- Under these conditions, we can **re-express the Lagrangian**:

$$
\begin{aligned}
\mathcal{L}(w_0,w,\lambda)
&= \tfrac{1}{2}\|w\|^2 + \sum_{i=1}^{n}\lambda_i\left(1 - y_i\left(w^\top x^{(i)} + w_0\right)\right) \\
&= \tfrac{1}{2}w^\top w + \sum_{i=1}^{n}\lambda_i\left(1 - y_i\left(w^\top x^{(i)} + w_0\right)\right) \\
&= \tfrac{1}{2}w^\top w + \sum_{i=1}^{n}\lambda_i - w^\top\left(\sum_{i=1}^{n}\lambda_i y_i x^{(i)}\right) - w_0\sum_{i=1}^{n}\lambda_i y_i \\
&= \tfrac{1}{2}w^\top w + \sum_{i=1}^{n}\lambda_i - w^\top w - w_0 \cdot 0 \\
&= \sum_{i=1}^{n}\lambda_i - \tfrac{1}{2}w^\top w
\end{aligned}
$$

- Continuing, by substituting $w = \sum_i \lambda_i y_i x^{(i)}$ into $w^\top w$:

$$
\begin{aligned}
\mathcal{L}(w_0,w,\lambda)
&= \sum_{i=1}^{n}\lambda_i - \tfrac{1}{2}\, w^\top w \\
&= \sum_{i=1}^{n}\lambda_i - \tfrac{1}{2}\left(\sum_{i=1}^{n}\lambda_i y_i x^{(i)}\right)^{\!\top}\left(\sum_{j=1}^{n}\lambda_j y_j x^{(j)}\right) \\
&= \sum_{i=1}^{n}\lambda_i - \tfrac{1}{2}\sum_{i=1}^{n}\sum_{j=1}^{n}\lambda_i\lambda_j y_i y_j\, x^{(i)\top} x^{(j)}
\end{aligned}
$$

- Because this expression does not depend on $(w_0, w)$, we get:

$$
\min_{(w_0,w)\in\mathbb{R}^{p+1}} \mathcal{L}(w_0,w,\lambda) = \sum_{i=1}^{n}\lambda_i - \tfrac{1}{2}\sum_{i=1}^{n}\sum_{j=1}^{n}\lambda_i\lambda_j y_i y_j\, x^{(i)\top} x^{(j)}
$$

- And we can then **re-express the dual problem**:

$$
\max_{\lambda\in\mathbb{R}^n;\ \lambda\ge 0} \left\{ \sum_{i=1}^{n}\lambda_i - \frac{1}{2}\sum_{i=1}^{n}\sum_{j=1}^{n}\lambda_i\lambda_j y_i y_j\, x^{(i)\top} x^{(j)} \right\}
\quad ; \quad \text{s.t. } \sum_{i=1}^{n}\lambda_i y_i = 0
$$

## The Primal-Dual SVM

- **The primal SVM:**

$$
\min_{(w_0,w)\in\mathbb{R}^{p+1}} \{\|w\|\} \quad ; \quad \text{s.t.} \quad y_i\left(w^\top x^{(i)} + w_0\right) - 1 \ge 0 \quad \forall i = 1\ldots n
$$

- **The dual SVM:**

$$
\max_{\lambda\in\mathbb{R}^n;\ \lambda\ge 0} \left\{ \sum_{i=1}^{n}\lambda_i - \frac{1}{2}\sum_{i=1}^{n}\sum_{j=1}^{n}\lambda_i\lambda_j y_i y_j\, x^{(i)\top} x^{(j)} \right\}
\quad ; \quad \text{s.t. } \sum_{i=1}^{n}\lambda_i y_i = 0
$$

- **Converting dual variables ($\lambda$) to primal variables ($w_0, w$):**
  - The weight vector is obtained by its support:

$$
w = \sum_{i=1}^{n}\lambda_i y_i x^{(i)}
$$

  - The bias term $w_0$ is obtained by applying the margin constraints on **any of the support vectors** (due to complementary slackness):

$$
\lambda_i > 0 \;\Rightarrow\; y_i\left(w^\top x^{(i)} + w_0\right) - 1 = 0 \;\Rightarrow\; w_0 = y_i - w^\top x^{(i)}
$$

- The dual SVM is typically solved by **iterative updates of $\lambda$**, where each update modifies a few $\lambda_i$s and keeps the size of the support small.
- A detailed solution is not in the scope of this course.

**Question:** can we allow some margin violations, like we did when we minimized the hinge loss?

$$
L_{hinge}(w_0, w; D) \;=\; \tfrac{1}{2}\|w\|^2 + \frac{C}{n}\sum_{i=1}^{n}\max\left\{0\, ;\, 1 - y_i\left(w^\top x^{(i)} + w_0\right)\right\}
$$

## Soft Margins

We introduce **slack variables** $\xi_1 \ldots \xi_n$ that measure the margin violations by samples $x^{(i)} \ldots x^{(n)}$, and add these violations to the minimization objective of the constrained optimization problem:

$$
\min_{\substack{(w_0,w)\in\mathbb{R}^{p+1} \\ \xi\in\mathbb{R}^n;\ \xi\ge 0}} \left\{\tfrac{1}{2}\|w\|^2 + C\sum_{i=1}^{n}\xi_i\right\}
\quad ; \quad \text{s.t. } y_i\left(w^\top x^{(i)} + w_0\right) \ge 1 - \xi_i \quad \forall i = 1\ldots n
$$

- Hyperparameter $C$ determines the **weight of margin violations** in the objective and thus controls the amount of margin violations we allow.
- The margin violation is defined as in the **hinge loss**:

$$
\xi_i = L_{hinge}^{(i)} = \max\left\{0\; ;\; 1 - y_i\left(w^\top x^{(i)} + w_0\right)\right\}
$$

  - If $\xi_i = 0$, then $x^{(i)}$ **satisfies** the margin constraints.
  - If $\xi_i > 0$, then $x^{(i)}$ **violates** the margin constraints.
  - If $\xi_i > 1$, then $x^{(i)}$ is **misclassified** &nbsp; ($\operatorname{sign}\left(w^\top x^{(i)} + w_0\right) \ne y_i$).

## Primal and Dual SVM With Soft Margins

- **The primal SVM with soft margins:**

$$
\min_{\substack{(w_0,w)\in\mathbb{R}^{p+1} \\ \xi\in\mathbb{R}^n;\ \xi\ge 0}} \left\{\tfrac{1}{2}\|w\|^2 + C\sum_{i=1}^{n}\xi_i\right\}
\quad ; \quad \text{s.t. } y_i\left(w^\top x^{(i)} + w_0\right) \ge 1 - \xi_i \quad \forall i = 1\ldots n
$$

- **The dual SVM with soft margins:** [ we don't derive it here, but you can try as self exercise ]

$$
\max_{\lambda\in\mathbb{R}^n} \left\{ \sum_{i=1}^{n}\lambda_i - \frac{1}{2}\sum_{i=1}^{n}\sum_{j=1}^{n}\lambda_i\lambda_j y_i y_j\, x^{(i)\top} x^{(j)} \right\}
\quad ; \quad \text{s.t. } \sum_{i=1}^{n}\lambda_i y_i = 0 \;\; \text{AND} \;\; \lambda_i \in [0, C]
$$

  - If $\lambda_i = 0$, then $x^{(i)}$ **satisfies** the margins and **isn't in** the support.
  - If $\lambda_i = C$, then $x^{(i)}$ **violates** the margins and **is in** the support.
  - If $0 < \lambda_i < C$, then $x^{(i)}$ is **exactly** on the margin and **is in** the support.

## SVM — Summary

- The **primal SVM with soft margins**:

$$
\min_{\substack{(w_0,w)\in\mathbb{R}^{p+1} \\ \xi\in\mathbb{R}^n;\ \xi\ge 0}} \left\{\tfrac{1}{2}\|w\|^2 + C\sum_{i=1}^{n}\xi_i\right\}
\quad ; \quad \text{s.t. } y_i\left(w^\top x^{(i)} + w_0\right) \ge 1 - \xi_i \quad \forall i = 1\ldots n
$$

- The **dual SVM with soft margins**:

$$
\max_{\lambda\in\mathbb{R}^n} \left\{ \sum_{i=1}^{n}\lambda_i - \frac{1}{2}\sum_{i=1}^{n}\sum_{j=1}^{n}\lambda_i\lambda_j y_i y_j\, x^{(i)\top} x^{(j)} \right\}
\quad ; \quad \text{s.t. } \sum_{i=1}^{n}\lambda_i y_i = 0 \;\; \text{AND} \;\; \lambda_i \in [0, C]
$$

- Different SVM solvers use a different approach to jointly solve both problems.
- All solvers use the observation that the **support of the optimal solution is expected to be small**.
- The **dual** SVM is particularly useful when extending SVMs to **non-linear classification** (which we discuss next week).
