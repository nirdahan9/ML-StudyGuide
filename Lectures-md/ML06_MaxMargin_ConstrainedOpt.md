# ML06 — Max Margin Classification, Constrained Optimization 1

> Merged file — contains the following decks in order: `ML06a_LinClass3_MaxMargin-3` `ML06b_ConstrainedOpt-2`

---

# Linear Classification (3): Maximizing Classification Margins, Hinge Loss and Sub-Gradient Descent

> Source: `ML06a_LinClass3_MaxMargin-3.pdf` — CS3141: Machine Learning from Data (2026), Prof. Ilan Gronau, Dr. Alon Kipnis.

**Overview of the lecture:**
- Linear classification – recap
- Classification with large margins
- Risk minimization with hinge loss
- Hinge loss and the Perceptron algorithm

---

## Binary Linear Classification – Recap

- We focus on **binary linear classification** of numeric data $x \in \mathbb{R}^p$.
- Classification is defined using a **linear discriminant function** $f_{w_0,w}(x) = w_0 + w^\top x$ and a **separating hyperplane** $H_{(w_0,w)}$:

$$H_{(w_0,w)} = \left\{ x \in \mathbb{R}^p \;\middle|\; f_{w_0,w}(x) = 0 \right\}$$

$$\hat{y}_{w_0,w}(x) = \mathrm{sign}\left( f_{w_0,w}(x) \right), \qquad \hat{y} \in \{+, -\}$$

*Figure: the standard supervised-learning pipeline — training data (an $n \times$ features matrix $x^{(i)}$ with entries $x_j^{(i)}$ and labels $y_i$) plus hyperparameters feed a training/learning procedure that produces a model/classifier; a test sample $x$ is fed to the model to produce a predicted label $\hat{y} \in \{+,-\}$. Accompanied by a 3D plot of red/blue points separated by a green plane (a separating hyperplane in $\mathbb{R}^3$).*

### Three main geometric observations

1. Any vector within $H_{(w_0,w)}$ is orthogonal to $w$.
2. The distance between $x \in \mathbb{R}^p$ and $H_{(w_0,w)}$ is $\dfrac{|w^\top x + w_0|}{\|w\|}$.
3. The "positive side" of $H_{(w_0,w)}$ is the one in the direction pointed to by the vector $w$.

*Figure (illustration for $\mathbb{R}^2$): blue and red point clouds separated by the line $H_{(w_0,w)}$, with the vector $w$ perpendicular to it; parallel gray level lines mark $f_{(w_0,w)}(x)\, (= w^\top x + w_0) = 2, 1, 0, -1, -2$, and consecutive level lines are spaced $\frac{1}{\|w\|}$ apart.*

### Two main scenarios considered so far

**When the data is not linearly separable:**
- The Perceptron algorithm might not converge.
- LMS converges, but loss does not correspond well with classification error.
- LoR (logistic regression) converges and typically results in minimum classification errors (accounting for distance from hyperplane).

*Figure: overlapping blue/red point clouds with a separating line and vector $w$ — no perfect linear separation exists.*

**When the data is linearly separable:**
- The Perceptron algorithm converges to a separating hyperplane.
- LMS converges, but the hyperplane might result in classification errors.
- LoR finds a separating hyperplane, but convergence is tricky ($\|w\|$ increases without bounds).

*Figure: two well-separated clusters (red and green plus marks) with a separating line and vector $w$.*

**Today:** address the challenge of **improving the generalization** of linear classifiers when the data **is linearly separable**.

---

## Classification with Large Margins

### Motivation

- Which of these two separating lines is better? What makes it better?

*Figure: a 2D dataset with $y=-1$ (red) and $y=+1$ (blue) points, and two different separating lines (blue and green) that both classify the training data correctly — motivating a criterion for choosing among separating hyperplanes.*

This motivates the following problem: **Find the separating hyperplane that has the largest classification margin.**

### Margin definition

- The **margin** of a linear classifier (that correctly classifies all samples) is defined by the distance between the hyperplane of that classifier, $H_{(w_0,w)}$, and the sample that is closest to it:

$$\min_{x \in D}\left\{ \mathrm{dist}\left(x, H_{(w_0,w)}\right) \right\}$$

- **Large margins are associated with better generalization**, because they accurately classify test data even when it deviates slightly from training data.
- We will show several optimization schemes for finding the **separating hyperplane with maximum margins**.

*Figure: the same 2D dataset with the two separating lines, each drawn with a shaded band around it representing its margin — the line with the wider band generalizes better.*

### Distance from hyperplane – recap

Key observation (from the recap): the distance between $x \in \mathbb{R}^p$ and $H_{(w_0,w)}$ is $\dfrac{|w^\top x + w_0|}{\|w\|}$.

*Figure (illustration for $\mathbb{R}^2$): a point $x$, its orthogonal projection $x^*$ onto the hyperplane $H_{(w_0,w)}$, and the vector $w$ pointing away from the hyperplane; the distance is measured along the perpendicular from $x$ to $x^*$.*

### Margins of a linear classifier

- The distance between a data instance $x \in \mathbb{R}^p$ and $H_{(w_0,w)}$ is:

$$dist\left(x, H_{(w_0,w)}\right) = \frac{|w^\top x + w_0|}{\|w\|}$$

- A classifier represented by weights $(w_0, w)$ has a **classification margin** of $\delta$ on data $D = \{(x^{(i)}, y_i)\}_{i=1}^n$ iff:
  - $y_i = 1 \;\Rightarrow\; w^\top x^{(i)} + w_0 \ge \delta \|w\|$  (positive data "above" hyperplane)
  - $y_i = -1 \;\Rightarrow\; w^\top x^{(i)} + w_0 \le -\delta \|w\|$  (negative data "below" hyperplane)

- This can be written compactly as:

$$y_i\left(w^\top x^{(i)} + w_0\right) \ge \delta \|w\| \quad \forall i = 1 \dots n
\qquad\Leftrightarrow\qquad
y_i\left(w^\top x^{(i)} + w_0\right) - \delta \|w\| \ge 0 \quad \forall i = 1 \dots n$$

*Figure (illustration for $\mathbb{R}^2$): the hyperplane with level lines of $w^\top x + w_0$ at $2,1,0,-1,-2$; adjacent level lines are $\frac{1}{\|w\|}$ apart; a point $x$ and its projection $x'$ onto the hyperplane.*

### Linear classifier with max margins

- **The max-margin problem:** Find the **maximum** $\delta \in \mathbb{R}^+$ for which there are $w_0 \in \mathbb{R}$, $w \in \mathbb{R}^p$ which satisfy the $n$ inequalities above:

$$\boxed{\;\text{Maximize } \delta \text{ over variables } \delta, w_0 \in \mathbb{R},\, w \in \mathbb{R}^p
\;\text{ subject to: } y_i\left(w^\top x^{(i)} + w_0\right) - \delta \|w\| \ge 0,\ \forall i = 1 \dots n\;}$$

- Because the inequalities above are **not affected by scaling** $w_0$ and $w$ by a constant factor, we may add the assumption that $\|w\| = \frac{1}{\delta}$:
  - Margin constraints $\Rightarrow\; y_i\left(w^\top x^{(i)} + w_0\right) - 1 \ge 0$
  - Optimization objective $\Rightarrow$ Maximize $\frac{1}{\|w\|}$ $\;\equiv\;$ **Minimize $\|w\|$**

- Equivalent reformulation:

$$\boxed{\;\text{Minimize } \|w\| \text{ over variables } w_0 \in \mathbb{R},\, w \in \mathbb{R}^p
\;\text{ subject to: } y_i\left(w^\top x^{(i)} + w_0\right) - 1 \ge 0,\ \forall i = 1 \dots n\;}$$

- The margin is **implicit** here (defined as $\frac{1}{\|w\|}$).

### The max-margin problem

Finding a linear classifier with maximum margins requires solving the following **constrained minimization problem**:

$$\min_{(w_0\ w)\,\in\,\mathbb{R}^{p+1}} \left\{ \|w\| \right\} \; ; \quad \text{s.t. } y_i\left(w^\top x^{(i)} + w_0\right) - 1 \ge 0 \quad \forall i = 1 \dots n$$

- This is a **constrained convex optimization problem**.
- There are different variants of this optimization problem and different algorithms to solve it.
- We'll see two different approaches:
  - **Hinge loss:** converting margin constraints to terms in a loss function and minimizing the loss without constraints (this lecture).
  - **Support vector machine (SVM):** directly solving the constrained problem (next week).

---

## Risk Minimization with Hinge Loss

### Substituting constraints with loss

Starting from the constrained problem above:

- One approach is to **substitute the $n$ margin constraints with terms in the loss function**, then find $(w, w_0)$ that minimize the loss (**empirical risk minimization**).
- The motivation: we get an **unconstrained** minimization and can solve it using gradient descent (GD).
- The loss function will **penalize for violations of the margin constraints**, so the solution strives to eliminate violations.
- The solution **may allow classification errors**, which is not necessarily a bad thing as it can improve the robustness of the classifier (discussed later).

### The hinge loss

- If a sample **satisfies the margin**, it doesn't contribute to the loss:

$$y_i\left(w^\top x^{(i)} + w_0\right) - 1 \ge 0 \;\Rightarrow\; L_{hinge}^{(i)} = 0$$

- If a sample **does not satisfy the margin**, its loss is proportional to its distance from the margin:

$$y_i\left(w^\top x^{(i)} + w_0\right) - 1 \le 0 \;\Rightarrow\; L_{hinge}^{(i)} = 1 - y_i\left(w^\top x^{(i)} + w_0\right)$$

- We thus define the **hinge loss** as:

$$L_{hinge}^{(i)} = \max\left\{\, 0 \;;\; 1 - y_i\left(w^\top x^{(i)} + w_0\right) \,\right\}$$

*Figure: left — plot of $L_{hinge}$ vs. $y_i(w^\top x^{(i)} + w_0)$: a line decreasing linearly from 3.0 at $-2.0$ down to 0 at $1.0$, then flat at 0 afterwards ("hinge" shape). Four samples marked: A ($\approx 1.5$, loss 0), B ($\approx 1.2$, loss 0), C ($\approx 0.5$, loss $\approx 0.5$), D ($\approx -1.0$, loss $\approx 2.0$). Right — 2D data view: hyperplane with margin lines $w^\top x + w_0 = \pm 1$; A (red, far on its correct side) and B (blue, beyond the margin) satisfy the margin and get zero loss; C (blue, inside the margin but correctly classified) has a small positive loss; D (red, on the wrong side) is misclassified and has a large loss.*

- The **total loss** accounts for the **average hinge loss** across data samples and the **margin size**:

$$L_{hinge}(w, w_0; D) = \frac{1}{2}\|w\|^2 + C\,\frac{1}{n}\sum_{i=1}^{n} L_{hinge}^{(i)}$$

### Minimizing risk with hinge loss

We obtained an **unconstrained optimization problem**:

$$\min_{(w_0\ w)\,\in\,\mathbb{R}^{p+1}} \left\{ L_{hinge}(w_0, w; D) \right\}
\quad\text{where}\quad
L_{hinge}(w_0, w; D) = \frac{1}{2}\|w\|^2 + \frac{C}{n}\sum_{i=1}^{n} \max\left\{ 0 \;;\; 1 - y_i\left(w^\top x^{(i)} + w_0\right) \right\}$$

- $\frac{1}{2}\|w\|^2$ is inversely related to margin size $\left(= \frac{1}{\|w\|}\right)$.
- We use $\frac{1}{2}\|w\|^2$ because it is **convenient for gradient calculations**.
- The constant $C$ is a **hyperparameter** which controls the relative effect of margin violations on the loss:
  - **Small $C$** $\Rightarrow$ **wide** margins & **many** margin violations
  - **Large $C$** $\Rightarrow$ **narrow** margins & **few** margin violations

### Margin violation examples

Minimizing hinge loss on a 2D dataset with different values of hyperparameter $C$:

*Figure: three plots of the same 2D dataset (gray cluster vs. blue cluster) with the learned hyperplane and its margin band, for $C = 1000$ (margin width 0.11, essentially no violations), $C = 50$ (margin width 0.29, a few points inside the margin), and $C = 5$ (margin width 0.72, wide margin with several margin violations, including a misclassified point marked by a red star). Illustrates the $C$ tradeoff: smaller $C$ → wider margins but more violations. Image credit: Bzdok, Danilo & Krzywinski, Martin & Altman, Naomi (2018), "Machine learning: Supervised methods", Nature Methods 15, 10.1038/nmeth.4551.*

### Gradient of hinge loss

As always, to minimize this loss we need the gradient $\nabla L_{hinge}(w_0, w; D)$:

$$\frac{\partial}{\partial w_j} L_{hinge}(w_0, w; D)
= \frac{1}{2}\frac{\partial}{\partial w_j}\left(\|w\|^2\right)
+ \frac{C}{n}\sum_{i=1}^{n} \frac{\partial}{\partial w_j} L_{hinge}^{(i)}$$

**First term** (note $j=0$ corresponds to the bias, which does not appear in $\|w\|^2$):

$$\frac{\partial}{\partial w_j}\left(\|w\|^2\right)
= \frac{\partial}{\partial w_j}\sum_{l=1}^{p} w_l^2
= \sum_{l=1}^{p} \frac{\partial}{\partial w_j} w_l^2
= \begin{cases} 0, & j = 0 \\ 2w_j, & j > 0 \end{cases}$$

**Second term** — derivative of the non-truncated part of the per-sample loss:

$$\frac{\partial}{\partial w_j}\left(1 - y_i\left(w^\top x^{(i)} + w_0\right)\right)
= -y_i \frac{\partial}{\partial w_j}\left(w^\top x^{(i)} + w_0\right)
= -y_i \frac{\partial}{\partial w_j}\left(\sum_{l=1}^{p} w_l x_l^{(i)} + w_0\right)
= \begin{cases} -y_i, & j = 0 \\ -y_i x_j^{(i)}, & j > 0 \end{cases}$$

$$= -y_i x_j^{(i)} \quad \text{(if we add bias feature } x_0^{(i)} = 1\text{)}$$

**So**, per sample:

$$\frac{\partial}{\partial w_j} L_{hinge}^{(i)} =
\begin{cases}
-y_i x_j^{(i)}, & y_i\left(w^\top x^{(i)} + w_0\right) < 1 & \leftarrow \text{if } x^{(i)} \text{ violates margins} \\
0, & y_i\left(w^\top x^{(i)} + w_0\right) > 1 & \leftarrow \text{if } x^{(i)} \text{ satisfies margin} \\
\text{NA}, & y_i\left(w^\top x^{(i)} + w_0\right) = 1 & \leftarrow \text{if } x^{(i)} \text{ is on margin}
\end{cases}$$

**In vector form:**

$$\nabla L(w_0, w; D) = \frac{1}{2}\nabla\left(\|w\|^2\right) + \frac{C}{n}\sum_{i=1}^{n} \nabla L_{hinge}^{(i)}$$

- $\nabla\left(\|w\|^2\right) = 2(0, w)$
- $\nabla L_{hinge}^{(i)} =
\begin{cases}
-y_i x^{(i)}, & y_i\left(w^\top x^{(i)} + w_0\right) < 1 & \leftarrow \text{if } x^{(i)} \text{ violates margins} \\
0, & y_i\left(w^\top x^{(i)} + w_0\right) > 1 & \leftarrow \text{if } x^{(i)} \text{ satisfies margin} \\
\text{NA}, & y_i\left(w^\top x^{(i)} + w_0\right) = 1 & \leftarrow \text{if } x^{(i)} \text{ is on margin}
\end{cases}$

- The gradient $\nabla L_{hinge}^{(i)}$ is **undefined** for samples $x^{(i)}$ that fall exactly on the margin boundary $\left(y_i\left(w^\top x^{(i)} + w_0\right) = 1\right)$.
- Because the loss is **continuous**, we can use **any vector between $0$ and $-y_i x^{(i)}$** as a replacement for the gradient, called a **sub-gradient**, in what is called **sub-gradient descent**.

*Figure: the hinge-loss curve again, highlighting the kink at $y_i(w^\top x^{(i)}+w_0)=1$ where the gradient is undefined.*

### Sub-gradient descent for hinge loss

$$L_{hinge}(w_0, w; D) = \frac{1}{2}\|w\|^2 + \frac{C}{n}\sum_{i=1}^{n} \max\left\{ 0 \;;\; 1 - y_i\left(w^\top x^{(i)} + w_0\right) \right\}$$

The hinge loss can be minimized using **sub-gradient descent**:

1. Initialize $w_0 \in \mathbb{R}$, $w \in \mathbb{R}^p$ randomly.
2. Until convergence, do:
   1. For each sample compute its **margin violation** $z_i$:
      $$z_i = \begin{cases} -y_i, & y_i\left(w^\top x^{(i)} + w_0\right) < 1 \\ 0, & y_i\left(w^\top x^{(i)} + w_0\right) \ge 1 \end{cases}$$
   2. $w \;\leftarrow\; w - \eta w - \eta\,\frac{C}{n}\sum_{i=1}^{n} z_i x^{(i)}$
   3. $w_0 \;\leftarrow\; w_0 - \eta\,\frac{C}{n}\sum_{i=1}^{n} z_i$

- The bias parameter ($w_0$) has a slightly different update because it does **not** affect the $\frac{1}{2}\|w\|^2$ term in the loss function.

---

## Hinge Loss and the Perceptron Algorithm

### The shifted hinge loss

- Consider the following **shifted hinge loss**:

$$L_{shiftedHinge}^{(i)} = \max\left\{ 0 \;;\; -y_i\left(w^\top x^{(i)} + w_0\right) \right\}$$

- Loss is truncated at 0 for **all correctly classified samples** (and not just those that satisfy the margin conditions).

*Figure: plot of loss vs. $y_i(w^\top x^{(i)} + w_0)$ showing both curves: $L_{hinge}$ (blue) hits zero at $+1$, while $L_{shifted\,Hinge}$ (red) is the same line shifted left, hitting zero at $0$.*

- The **gradient of the shifted hinge loss**:

$$\nabla L_{shiftedHinge}^{(i)} =
\begin{cases}
-y_i x^{(i)}, & y_i\left(w^\top x^{(i)} + w_0\right) < 0 & \leftarrow \text{if } x^{(i)} \text{ is misclassified} \\
0, & y_i\left(w^\top x^{(i)} + w_0\right) > 0 & \leftarrow \text{if } x^{(i)} \text{ is correctly classified} \\
\text{NA}, & y_i\left(w^\top x^{(i)} + w_0\right) = 0 & \leftarrow \text{if } x^{(i)} \text{ is on hyperplane}
\end{cases}$$

### Minimizing the mean shifted hinge loss

Say we wish to minimize the **mean shifted hinge loss** for a given dataset:

$$L_{shiftedHinge}(w_0, w; D) = \frac{1}{n}\sum_{i=1}^{n} \max\left\{ 0 \;;\; -y_i\left(w^\top x^{(i)} + w_0\right) \right\}$$

The shifted hinge loss can be minimized using **sub-gradient descent**:

1. Initialize $w \in \mathbb{R}^{p+1}$ randomly (including $w_0$).
2. Until convergence, do:
   1. For each sample compute its **classification error** $z_i$:
      $$z_i = \begin{cases} -y_i, & x^{(i)} \text{ is misclassified} \\ 0, & x^{(i)} \text{ is correctly classified} \end{cases}$$
   2. $w \;\leftarrow\; w - \eta\,\frac{1}{n}\sum_{i=1}^{n} z_i x^{(i)}$

- If we execute a **mini-batch version** of this sub-gradient descent algorithm with **one sample per batch**, we get the **Perceptron algorithm**
  (recall that in Perceptron: $z_i = \mathrm{sign}\left(w^\top x^{(i)}\right) - y_i$).

### Perceptron as sub-gradient descent — remarks

- The Perceptron algorithm can be viewed as a mini-batch version of sub-gradient descent for minimizing the average shifted hinge loss.
- Since this loss function is **not strictly convex** when the data is linearly separable (many points with min loss value of 0), this **cannot** be directly used to argue convergence of the Perceptron algorithm.
- Different arguments are used to prove convergence (we only showed a proof sketch).
- Also note that the Perceptron algorithm converges to **some arbitrary separating hyperplane**, which might have **narrow margins**.

---

## Hinge Loss – Summary

- A **large margin linear classifier** can be found by minimizing the hinge loss:

$$L_{hinge}(w_0, w; D) = \frac{1}{2}\|w\|^2 + \frac{C}{n}\sum_{i=1}^{n} \max\left\{ 0 \;;\; 1 - y_i\left(w^\top x^{(i)} + w_0\right) \right\}$$

- This approach is flexible and computationally efficient.
- Hyperparameter $C$ controls the tradeoff between margin size and margin violations (wider margins → more violations).
- Very efficient on large datasets (many samples and many features).
- Modern variants and implementations:
  - **PEGASOS** (Shalev-Shwartz, et al. 2006)
  - **LibLinear** (Fan, et al. 2008)

## Back to the Big Picture

- Recall the original formulation of the max-margin problem:

$$\min_{(w_0\ w)\,\in\,\mathbb{R}^{p+1}} \left\{ \|w\| \right\} \; ; \quad \text{s.t. } y_i\left(w^\top x^{(i)} + w_0\right) - 1 \ge 0 \quad \forall i = 1 \dots n$$

- Minimizing the hinge loss is an **indirect** way to solve this constrained optimization problem by converting constraints to terms in a loss function.
- The original constrained optimization above can also be solved **directly** by a **support vector machine (SVM)**.
- Next: a brief review of the main mathematical approach used for solving constrained optimization problems (simple GD does not work here).
- Then, next week: apply this approach to the max-margin problem to derive the fundamental ideas behind SVM (we won't see a complete solution to SVM).

---

# Optimization with Constraints — The Lagrangian, Gradient Conditions, Dual Formulation

> Source: `ML06b_ConstrainedOpt-2.pdf` — CS3141: Machine Learning from Data (2026), Prof. Ilan Gronau, Dr. Alon Kipnis.

**Overview (deck outline):**
- Optimization with constraints — basics
- The Lagrangian and gradient conditions
- Min-max formulation
- The dual max-min problem

---

## Optimization With Constraints — Basics

We wish to solve a **constrained minimization problem**:

$$\min_{x \in \mathbb{R}^d} \{f(x)\} \quad ; \quad \text{s.t. } g_i(x) \le 0 \quad \forall i = 1 \dots m$$

- Solving constrained optimization problems **cannot** be done using simple gradient considerations on $f(x)$.
- This is because the optimal solution is typically **on the boundaries of the feasible domain** (when some constraints are met with equality).
- We'll see several useful concepts for analyzing and solving constrained optimization problems:
  - The **Lagrangian**
  - **Gradient conditions** when constraints are met with equality
  - The **dual** optimization problem
  - **Karush-Kuhn-Tucker (KKT) conditions**

*Figure: a 1D plot of $f(x)$ with a shaded feasible domain defined by $g_1(x) = \frac{x}{20} - 20$ and $g_2(x) = -x$. The unconstrained minimum of $f$ lies outside the feasible domain; the optimal solution point sits on the boundary of the feasible domain, with value $f(x^*)$ — illustrating that the constrained optimum is typically on the boundary.*

### Notations

- We use $x$ to denote points in the optimization space $\mathbb{R}^d$.
- $f$ is the **objective function** and $g_1, \dots, g_m$ are the **constraints**.
- If $g_i(x) \le 0 \;\; \forall i = 1 \dots m$, then $x$ is said to be **feasible**.
- $x^* \in \mathbb{R}^d$ is said to be a **solution** if:

$$f(x^*) = \min_{x \in \mathbb{R}^d}\{ f(x) \mid g_i(x) \le 0 \quad \forall i = 1 \dots m \}$$

**Remarks:**
- We assume that $f, g_1, \dots, g_m$ are continuous and differentiable.
- The discussion also applies to **constrained maximization problems**.

---

## The Lagrangian

We wish to solve a constrained minimization problem:

$$\min_{x \in \mathbb{R}^d}\{\, f(x) \mid g_i(x) \le 0 \quad \forall i = 1 \dots m \,\}$$

- A useful way to account for constraints is to consider the following function $\mathcal{L} : \mathbb{R}^{d+m} \to \mathbb{R}$, called the **Lagrangian**:

$$\mathcal{L}(x, \lambda) = f(x) + \sum_{i=1}^{m} \lambda_i g_i(x)$$

- The scalar factors $\lambda_1 \dots \lambda_m$ are called **Lagrange multipliers**.
- Analyzing the Lagrangian provides useful information on the constrained problem.
- We start with a simple special case of constrained minimization, with a **single equality constraint**:

$$\min_{x \in \mathbb{R}^d}\{\, f(x) \mid g_1(x) = 0 \,\}$$

---

## Single Equality Constraint

Problem:

$$\min_{x \in \mathbb{R}^d}\{\, f(x) \mid g_1(x) = 0 \,\}$$

The Lagrangian of this problem is:

$$\mathcal{L}(x, \lambda_1) = f(x) + \lambda_1 g_1(x)$$

(this is a function $\mathcal{L} : \mathbb{R}^{d+1} \to \mathbb{R}$)

**Claim:** if $x^* \in \mathbb{R}^d$ solves the constrained minimization problem, then there is $\lambda_1^* \in \mathbb{R}$ such that $\nabla \mathcal{L}(x^*, \lambda_1^*) = 0$.

**Why this is useful?**
- Candidate solutions can be found by seeking points in which the gradient of the Lagrangian is zero (in analogy with unconstrained minimization).
- This condition sometimes provides an **analytical solution** to the constrained optimization problem.

### Rephrasing the claim as a gradient condition

Notice that:

$$\nabla \mathcal{L}(x, \lambda_1) = 0 \;\;\Leftrightarrow\;\; \nabla f(x) + \lambda_1 \nabla g_1(x) = 0 \;\text{ and }\; g_1(x) = 0$$

Because $g_1(x) = 0$ is guaranteed for every feasible solution, the claim can be rephrased:

**Claim:** if $x^* \in \mathbb{R}^d$ solves the constrained minimization problem, then there is $\lambda_1^* \in \mathbb{R}$ such that

$$\nabla f(x^*) + \lambda_1^* \nabla g_1(x^*) = 0$$

(the vectors $\nabla f(x^*)$ and $\nabla g_1(x^*)$ are **proportional**).

### Illustration

*Figure: a topographic contour map of $f(x)$ in the $(x_1, x_2)$ plane, with the feasible line $\{x \mid g_1(x) = 0\}$ drawn as a closed curve on top of the contours; $\nabla f(x)$ is marked by arrows at several points along the curve. The min point $x^*$ and the max point are marked. At these points $\nabla f(x)$ is orthogonal to the feasible line, and in other locations it is not.*

### Proof sketch

- **Observation 1:** The gradient $\nabla g_1(x)$ is perpendicular to the surface $\{x \mid g_1(x) = 0\}$.
  *Figure: the level curve $g_1(x)=0$ with neighboring level curves $g_1(x)=1$ (outside) and $g_1(x)=-1$ (inside); arrows perpendicular to the curve depict $\nabla g_1$ pointing across the level sets.*
- **Observation 2:** $x^*$ belongs to the surface $\{x \mid g_1(x) = 0\}$.
  *Figure: the curve $\{x \mid g_1(x)=0\}$ with the point $x^*$ on it and the vector $\nabla g_1(x^*)$ perpendicular to the curve at $x^*$.*
- **Observation 3:** If $\nabla f(x^*)$ has any orthogonal component to $\nabla g_1(x^*)$, we could move slightly within $\{x \mid g_1(x) = 0\}$ (in direction $u$ or $-u$ tangent to the surface) and decrease $f(x)$.
  - As this violates the optimality of $x^*$, this means that $\nabla f(x^*)$ **does not have an orthogonal component to** $\nabla g_1(x^*)$.
- This implies that $\nabla f(x^*)$ and $\nabla g_1(x^*)$ are in the same (or opposite) direction, and thus there is $\lambda_1 \in \mathbb{R}$ such that:

$$\nabla f(x^*) + \lambda_1 \nabla g_1(x^*) = 0 \qquad \blacksquare$$

*Figure (for Observation 3): at $x^*$ on the feasible curve, tangent directions $u$ and $-u$ are drawn along the curve, with $\nabla g_1(x^*)$ perpendicular to them.*

---

## Usage Examples of Gradient Conditions

### Example 1

Consider the constrained problem:

$$\min_{x \in \mathbb{R}^2}\{\, x_1^2 + x_2^2 \;\mid\; x_1 + x_2 = 2 \,\}$$

*Figure: concentric circular contours of $x_1^2 + x_2^2$ centered at the origin, with the constraint line $x_1 + x_2 = 2$ crossing them; the optimum is where the line is tangent to a contour circle.*

- **Step 1:** Define objective function $f$ and constraint function $g_1$:
  - $f(x) = x_1^2 + x_2^2$
  - $g_1(x) = 2 - x_1 - x_2$
- **Step 2:** Write the Lagrangian:

$$\mathcal{L}(x_1, x_2, \lambda_1) = x_1^2 + x_2^2 + \lambda_1(2 - x_1 - x_2)$$

- **Step 3:** Solve $\nabla \mathcal{L}(x_1, x_2, \lambda_1) = 0 \Leftrightarrow$

$$\begin{pmatrix} 2x_1 - \lambda_1 \\ 2x_2 - \lambda_1 \\ 2 - x_1 - x_2 \end{pmatrix} = \begin{pmatrix} 0 \\ 0 \\ 0 \end{pmatrix} \;\;\Rightarrow\;\; \frac{\lambda_1^*}{2} = x_1^* = x_2^* = 1$$

### Example 2

Consider the constrained problem:

$$\min_{x \in \mathbb{R}^2}\{\, f(x) \;\mid\; x_1^2 + x_2^2 = 3 \,\}$$

where the contours of $f(x)$ are specified in an image.

*Figure: a contour plot of some $f(x)$ with the feasible domain $\{x \mid x_1^2 + x_2^2 = 3\}$ drawn as a red circle over the contours.*

- **Step 1:** Write the Lagrangian:

$$\mathcal{L}(x_1, x_2, \lambda_1) = f(x) + \lambda_1\left(3 - x_1^2 - x_2^2\right)$$

- **Step 2:** Solve $\nabla \mathcal{L}(x_1, x_2, \lambda_1) = 0$

$$\Leftrightarrow \;\; \nabla f(x) - 2\lambda_1 x = 0 \;\;\wedge\;\; x_1^2 + x_2^2 = 3$$

$$\Leftrightarrow \;\; \nabla f(x) \propto x \;\;\wedge\;\; x_1^2 + x_2^2 = 3$$

*Figure: the same contour plot with candidate points marked on the red circle — points where $\nabla f(x)$ (arrows) is proportional to $x$ itself, i.e. points where the gradient is aligned with the radial direction.*

### Example 3 — Entropy upper bound

The claim can also be used to produce a **tight upper bound for the entropy**:

$$H(p) = -\sum_{i=1}^{k} p_i \log(p_i) \;\le\; \log(k)$$

In Lecture 3 we proved this using the inequality $\ln(x) \le 1 - \frac{1}{x}$, but this bound can be established more directly using the Lagrangian. (Shown in the recitation next week.)

---

## Multiple Equality Constraints

The claim extends for problems with multiple equality constraints:

$$\min_{x \in \mathbb{R}^d}\{\, f(x) \mid g_i(x) = 0 \quad \forall i = 1 \dots m \,\}$$

The Lagrangian is:

$$\mathcal{L}(x, \lambda) = f(x) + \sum_{i=1}^{m} \lambda_i g_i(x)$$

**Claim:** If $x^* \in \mathbb{R}^d$ solves the constrained minimization problem, then there is $\lambda \in \mathbb{R}^m$ such that $\nabla \mathcal{L}(x^*, \lambda) = 0$, which is equivalent to:

$$\nabla f(x^*) + \sum_{i=1}^{m} \lambda_i \nabla g_i(x^*) = 0 \;\;\wedge\;\; g_i(x^*) = 0 \quad \forall i = 1 \dots m$$

**Proof sketch:**
- We follow similar arguments as used in the single equality case.
- We observe that $\nabla g_i(x)$ is orthogonal to the feasible surface.
- This means that for an optimal solution $x^*$ and a vector $u$ such that $u^\top \nabla g_i(x^*) = 0$ for every $i = 1 \dots m$, we also have $u^\top \nabla f(x^*) = 0$.
- This implies that $\nabla f(x^*)$ must be a **linear combination** of the $\nabla g_i(x^*)$'s.

---

## Min-Max Formulation

Back to **inequality constraints**:

$$\min_{x \in \mathbb{R}^d}\{\, f(x) \mid g_i(x) \le 0 \quad \forall i = 1 \dots m \,\}$$

The Lagrangian is: $\mathcal{L}(x, \lambda) = f(x) + \sum_{i=1}^{m} \lambda_i g_i(x)$

**Claim:** This **constrained** optimization problem is equivalent to the **unconstrained min-max** problem:

$$\min_{x \in \mathbb{R}^d}\left\{ \max_{\lambda \in \mathbb{R}^m ;\; \lambda \ge 0}\{\mathcal{L}(x, \lambda)\} \right\}$$

**Intuition:**
- The **outer min** enforces the minimization of the objective function.
- The **inner max** enforces the constraints via Lagrange multipliers.

### Proof of the equivalence

$$\min_{x \in \mathbb{R}^d}\{\, f(x) \mid g_i(x) \le 0 \;\; \forall i = 1 \dots m \,\} \;=\; \min_{x \in \mathbb{R}^d}\left\{ \max_{\lambda \in \mathbb{R}^m ;\; \lambda \ge 0}\{\mathcal{L}(x, \lambda)\} \right\}$$

*[Shown here for $m = 1$; similar arguments apply also for larger $m$.]*

**Subclaim 1:** If $x^*$ solves the min-max problem, then it satisfies the constraint $g_1(x) \le 0$.
- If $g_1(x) > 0$, then $\max_{\lambda_1 \ge 0}\{\mathcal{L}(x, \lambda_1)\}$ is **unbounded**, because we can increase $\lambda_1$ to obtain arbitrarily large $\mathcal{L}(x, \lambda_1) = f(x) + \lambda_1 g_1(x)$.
- This implies that such $x$ cannot solve the min-max problem.

**Subclaim 2:** If $x$ satisfies the constraint $g_1(x) \le 0$, then $\max_{\lambda_1 \ge 0}\{\mathcal{L}(x, \lambda_1)\} = f(x)$.
- $\lambda_1 \ge 0 \;\Rightarrow\; \lambda_1 g_1(x) \le 0 \;\Rightarrow\; \mathcal{L}(x, \lambda_1) = f(x) + \lambda_1 g_1(x) \le f(x)$
- So: $\max_{\lambda_1 \ge 0}\{\mathcal{L}(x, \lambda_1)\} \le f(x)$
- $\lambda_1 = 0 \;\Rightarrow\; \mathcal{L}(x, \lambda_1 = 0) = f(x) + 0 \cdot g_1(x) = f(x)$
- So: $\max_{\lambda_1 \ge 0}\{\mathcal{L}(x, \lambda_1)\} = f(x)$

**Combining the subclaims:**

From Subclaim 1 (the outer min can be restricted to the feasible set):

$$\min_{x \in \mathbb{R}^d}\left\{ \max_{\lambda_1 \ge 0}\{\mathcal{L}(x, \lambda_1)\} \right\} \;=\; \min_{x \in \mathbb{R}^d \,\mid\, g_1(x) \le 0}\left\{ \max_{\lambda_1 \ge 0}\{\mathcal{L}(x, \lambda_1)\} \right\}$$

From Subclaim 2 (on the feasible set the inner max equals $f$):

$$\min_{x \in \mathbb{R}^d \,\mid\, g_1(x) \le 0}\left\{ \max_{\lambda_1 \ge 0}\{\mathcal{L}(x, \lambda_1)\} \right\} \;=\; \min_{x \in \mathbb{R}^d \,\mid\, g_1(x) \le 0}\{\, f(x) \,\} \qquad \blacksquare$$

---

## Complementary Slackness

The constrained optimization problem is equivalent to the unconstrained min-max problem (above). **What does this imply?**

- If $x^*$ solves the constrained problem, then it also solves the min-max problem with some $\lambda^* \in \mathbb{R}^m$ s.t. $\lambda^* \ge 0$.
- For such $x^*, \lambda^*$, we have $f(x^*) = \mathcal{L}(x^*, \lambda^*) \;\Rightarrow\; \sum_{i=1}^{m} \lambda_i^* g_i(x^*) = 0$.
- This implies the following **complementary slackness** condition:

$$\lambda_i^* \, g_i(x^*) = 0 \qquad \forall i = 1, \dots, m$$

$$\left(\; g_i(x^*) < 0 \Rightarrow \lambda_i^* = 0 \quad \text{and} \quad \lambda_i^* > 0 \Rightarrow g_i(x^*) = 0 \;\right)$$

---

## The Dual Max-Min Problem

The constrained problem is equivalent to the unconstrained min-max problem (the **primal**). Now we define the **dual max-min** problem:

$$\max_{\lambda \in \mathbb{R}^m ;\; \lambda \ge 0}\left\{ \min_{x \in \mathbb{R}^d}\{\mathcal{L}(x, \lambda)\} \right\}$$

The dual problem provides a **lower bound** to the (original) primal problem.

### Claim: dual $\le$ primal (weak duality)

$$\max_{\lambda \in \mathbb{R}^m ;\; \lambda \ge 0}\left\{ \min_{x \in \mathbb{R}^d}\{\mathcal{L}(x, \lambda)\} \right\} \;\le\; \min_{x \in \mathbb{R}^d}\left\{ \max_{\lambda \in \mathbb{R}^m ;\; \lambda \ge 0}\{\mathcal{L}(x, \lambda)\} \right\}$$

**Proof:**

- Denote:

$$\mathcal{L}^{\min}(\lambda) := \min_{x \in \mathbb{R}^d}\{\mathcal{L}(x, \lambda)\} \quad ; \quad \mathcal{L}^{\max}(x) := \max_{\lambda \in \mathbb{R}^m ;\; \lambda \ge 0}\{\mathcal{L}(x, \lambda)\}$$

- This implies that $\mathcal{L}^{\min}(\lambda) \le \mathcal{L}(x, \lambda)$ for any $x \in \mathbb{R}^d$, $\lambda \ge 0$.
- So, the dual problem provides a lower bound to $\mathcal{L}^{\max}(x)$ (for any $x \in \mathbb{R}^d$):

$$\max_{\lambda \in \mathbb{R}^m ;\; \lambda \ge 0}\left\{ \min_{x \in \mathbb{R}^d}\{\mathcal{L}(x, \lambda)\} \right\} = \max_{\lambda \in \mathbb{R}^m ;\; \lambda \ge 0}\left\{ \mathcal{L}^{\min}(\lambda) \right\} \le \max_{\lambda \in \mathbb{R}^m ;\; \lambda \ge 0}\{\, \mathcal{L}(x, \lambda) \,\} = \mathcal{L}^{\max}(x)$$

- Because this is valid for **any** $x \in \mathbb{R}^d$, we get:

$$\max_{\lambda \in \mathbb{R}^m ;\; \lambda \ge 0}\left\{ \min_{x \in \mathbb{R}^d}\{\mathcal{L}(x, \lambda)\} \right\} \;\le\; \min_{x \in \mathbb{R}^d}\left\{ \mathcal{L}^{\max}(x) \right\} \;=\; \min_{x \in \mathbb{R}^d}\left\{ \max_{\lambda \in \mathbb{R}^m ;\; \lambda \ge 0}\{\mathcal{L}(x, \lambda)\} \right\} \qquad \blacksquare$$

---

## The Primal-Dual Formulation

The constrained optimization problem is **equivalent** to the primal problem and **bounded from below** by the dual max-min problem:

$$\min_{x \in \mathbb{R}^d}\{\, f(x) \mid g_i(x) \le 0 \quad \forall i = 1 \dots m \,\}
\;=\; \min_{x \in \mathbb{R}^d}\left\{ \max_{\lambda \in \mathbb{R}^m ;\; \lambda \ge 0}\{\mathcal{L}(x, \lambda)\} \right\}
\;\ge\; \max_{\lambda \in \mathbb{R}^m ;\; \lambda \ge 0}\left\{ \min_{x \in \mathbb{R}^d}\{\mathcal{L}(x, \lambda)\} \right\}$$

where $\mathcal{L}(x, \lambda) = f(x) + \sum_{i=1}^{m} \lambda_i g_i(x)$.

- The **dual** problem is potentially **easier to solve** because the inner minimization is unconstrained and the outer maximization has simple constraints ($\lambda \in \mathbb{R}^m$, $\lambda \ge 0$).
- It is typically solved by requiring:

$$\frac{\partial}{\partial x_j} \mathcal{L}(x, \lambda) = 0 \qquad \forall j = 1 \dots d$$

- In some common scenarios the bound above **holds in equality** and the solutions of the primal and dual problems **coincide**. (This will be the case for the **max-margin problem**.)

*Figure: a 3D saddle-shaped surface illustrating the min-max point — moving along one direction (green, "min") the point is a minimum, along the other (red, "max") it is a maximum; the saddle point is where the primal min-max and the dual max-min meet.*

---

## Karush-Kuhn-Tucker (KKT) Conditions

If $(x^*, \lambda^*)$ **jointly solve the primal and dual problem**, they satisfy:

| Condition | Statement | Range |
|---|---|---|
| **Primal feasibility** | $g_i(x^*) \le 0$ | $\forall i = 1 \dots m$ |
| **Dual feasibility** | $\lambda_i^* \ge 0$ | $\forall i = 1 \dots m$ |
| **Complementary slackness** | $\lambda_i^* \, g_i(x^*) = 0$ | $\forall i = 1 \dots m$ |
| **Stationarity** | $\frac{\partial}{\partial x_j} \mathcal{L}(x^*, \lambda^*) = 0$ | $\forall j = 1 \dots d$ |

These are called the **Karush-Kuhn-Tucker (KKT) conditions**.

---

## Constrained Optimization — Summary

$$\min_{x \in \mathbb{R}^d}\{\, f(x) \mid g_i(x) \le 0 \quad \forall i = 1 \dots m \,\}$$

- The solution of a constrained optimization typically lies **at the boundary** of the feasible region (some constraints satisfied with equality).
- This makes it challenging, because we don't typically have $\nabla f(x) = 0$.
- The **Lagrangian** is helpful for analyzing constrained optimization:

$$\mathcal{L}(x, \lambda) = f(x) + \sum_{i=1}^{m} \lambda_i g_i(x)$$

- The constrained optimization problem is **equivalent** to the primal max-min problem and **bounded** by the dual max-min problem:

$$\min_{x \in \mathbb{R}^d}\left\{ \max_{\lambda \in \mathbb{R}^m ;\; \lambda \ge 0}\{\mathcal{L}(x, \lambda)\} \right\} \quad ; \quad \max_{\lambda \in \mathbb{R}^m ;\; \lambda \ge 0}\left\{ \min_{x \in \mathbb{R}^d}\{\mathcal{L}(x, \lambda)\} \right\}$$

- In some scenarios, this bound is **tight** and optimization is achieved by **jointly solving the primal and dual problems**.
- This is done by enforcing the **KKT conditions** (+ additional tricks).
