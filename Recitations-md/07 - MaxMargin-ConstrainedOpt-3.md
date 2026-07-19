# Max Margin Classifiers and Constrained Optimization

> Source: Recitation 07 slide deck — `07 - MaxMargin-ConstrainedOpt-3.pdf` (54 pages).

## Agenda

1. Max-Margin Linear Classification
2. Hinge Loss and Soft Margins
3. The Lagrangian
4. Optimization with Equality Constraints
5. Optimization with Inequality Constraints

---

## 1. Max-Margin Linear Classification

### Max Margin Linear Classifier — Recap

- A **max-margin linear classifier** is obtained by solving the following constrained optimization problem:

$$
\min_{(w_0\ w)\in\mathbb{R}^{p+1}} \{\|w\|\} \quad ; \quad \text{s.t.}\quad y_i\left(w^\top x^{(i)} + w_0\right) - 1 \ge 0 \quad \forall i = 1\dots n
$$

- $y_i = 1 \;\Rightarrow\; w^\top x^{(i)} + w_0 \ge 1$
- $y_i = -1 \;\Rightarrow\; w^\top x^{(i)} + w_0 \le -1$
- Margin size $= \frac{1}{\|w\|}$ ➔ by minimizing $\|w\|$ we maximize the margin.

*Figure: a separating hyperplane $H_{(w_0,w)}$ with a shaded band of width $\frac{1}{\|w\|}$ on each side, illustrating that the margin size equals $\frac{1}{\|w\|}$.*

### Exercise 1 — Question from Exam

Consider training data in $\mathbb{R}^2$ with five positive samples that lie on the line $x_1 - x_2 = 1$ and five negative samples that lie on the line $x_1 - x_2 = -1$.

- What is the equation of the max-margin separating line?
- What is the size of the margin of the classifier associated with this line?
- How does the max-margin classifier change when **adding a positive training sample** $x = (2,0)$?
- Suggest an added sample that would decrease the size of the max-margin by 50%? [ Not from the exam ]

*Figure: the dataset drawn in the $(x_1, x_2)$ plane — five blue (positive) points on the line $x_1 - x_2 = 1$ and five red (negative) points on the parallel line $x_1 - x_2 = -1$.*

**Q: What is the equation of the max-margin separating line?**

- The max-margin classifier corresponds to the separating line defined by the equation $x_1 = x_2$ (the line exactly between the two parallel lines).

**Q: What is the size of the margin of the classifier associated with this line?**

- The margin size is the min distance of a sample to the line.
- The distance between the parallel lines in this plot is $\frac{1}{\sqrt{2}}$, so **the margin size is $\frac{1}{\sqrt{2}}$**.

*Figure: the same dataset with the separating line $x_1 = x_2$ drawn between the two sample lines.*

- Note that the weights of this classifier are obtained by any positive scaling of these weights:
$$w_0 = 0,\ w_1 = 1,\ w_2 = -1 \;;\quad w = (0, 1, -1)$$
- The **canonical** max-margin classifier is
$$w = (0, 1, -1)\ ;\ \|w\| = \sqrt{2}$$
  ( this classifier satisfies $y_i\left(w^\top x^{(i)} + w_0\right) \ge 1$ for all samples )

**Q: How does the max-margin classifier change when adding a positive training sample $x = (2,0)$?**

- Adding samples can only **decrease** the size of the max-margins.
- This sample satisfies the margin constraints of the current classifier $w = (0, 1, -1)$.
- So the current classifier is still the max-margin classifier for the extended dataset (nothing changes).

*Figure: the added point $(2,0)$ highlighted on the positive side, lying outside the margin band.*

**Q: Suggest an added sample that would decrease the size of the max-margin by 50%? [ Not from the exam ]**

- We can decrease the size of the max-margin by 50% by adding a positive (or a negative) sample on the line $x_1 = x_2$.
- If we add a positive sample with $x_1 = x_2$, the max-margin classifier will be associated with the line $x_1 - x_2 = -0.5$ and the margin size will be $\frac{1}{2\sqrt{2}}$.

*Figure: a new positive sample highlighted on the line $x_1 = x_2$; the separating line shifts to $x_1 - x_2 = -0.5$, halving the margin.*

---

## 2. Hinge Loss and Soft Margins

### Exercise 2 — Question from Exam

The plots below depict training data in $\mathbb{R}^2$ on which a linear classifier was trained by minimizing the **hinge loss** with different values of the slackness hyperparameter $C$. The two classes (pos/neg) are signified by filled/unfilled circles, and the line represents the linear separator that minimizes the hinge loss.

- Match to each plot an appropriate (and distinct) value for $C$ in $\{0.01,\ 1,\ 100\}$.

*Figure: three scatter plots (A, B, C) of the same 2D dataset, each with a different linear separator. In plots A and C the line leaves one unfilled circle on the filled-circle side; in plot B the line hugs the filled-circle class tightly and separates the classes with no misclassification.*

### Hinge Loss — Recap

- A **large margin linear classifier** can be found by minimizing the hinge loss:

$$
L_{hinge}(w_0, w; D) = \frac{1}{2}\|w\|^2 + \frac{C}{n}\sum_{i=1}^{n} \max\left\{0\ ;\ 1 - y_i\left(w^\top x^{(i)} + w_0\right)\right\}
$$

- Minimization of $\frac{1}{2}\|w\|^2$ ➔ Maximization of the margin size ($\frac{1}{\|w\|}$).
- The hinge loss per sample, $\max\left\{0\ ;\ 1 - y_i\left(w^\top x^{(i)} + w_0\right)\right\}$, measures the distance of sample $x^{(i)}$ from the margin of its class if it's on "the wrong side" of that line.
- Hyperparameter $C$ controls the tradeoff between margin size and margin violations:
  - Small $C$ ➔ large margins; many violations
  - Large $C$ ➔ small margins; few violations

*Figure: left — the hinge loss per sample as a function of $y_i(w^\top x^{(i)} + w_0)$: linearly decreasing until it reaches 0 at value 1, then flat at 0; four points A, B, C, D are marked along it. Right — a margin band plot showing samples A, B (outside the margin, zero loss) and C, D (inside the margin / on the wrong side, positive loss).*

### Exercise 2 — Solution

- Match to each plot an appropriate (and distinct) value for $C$ in $\{0.01,\ 1,\ 100\}$:
  - Small $C$ ➔ large margins, many violations
  - Large $C$ ➔ small margins, few violations
- **Notice that Plots A+C contain at least one misclassified sample (highlighted yellow), which has to violate the margin constraints.**
- **Plot B is the only one consistent with no margin violations and very narrow margins. So we associate it with the largest slackness value $C = 100$.**
- But what is the margin size for each classifier? What about the margins in plots A+C?
  - We can't determine the margins conclusively using the plots, but the plots do give us some information that allows us to determine where the margins are wider.
  - The margin of the classifier in plot A should be at least $\Delta_A$ (see figure), because the positive margin line should touch at least one positive sample ( otherwise, we can shift the separating line rightward and increase the margin size without adding margin violations ).
  - The margin of the classifier in plot C should be roughly $\Delta_C$ (see figure). It can be larger, but likely not as large as $\Delta_A$.
  - So, we associate plot A with the larger margin and smaller slackness $C = 0.01$, and associate plot C with the intermediate margin slackness $C = 1$.

**Final matching: A ➔ $C = 0.01$, B ➔ $C = 100$, C ➔ $C = 1$.**

*Figure: plots A and C annotated with candidate margin lines (red on the negative side, blue on the positive side) showing the margin widths $\Delta_A > \Delta_C$; plot B labeled $C = 100$.*

---

## 3. The Lagrangian

### Constrained Optimization and The Lagrangian — Recap

- Recall the max-margin problem:

$$
\min_{(w_0\ w)\in\mathbb{R}^{p+1}} \{\|w\|\} \quad ; \quad \text{s.t.}\quad y_i\left(w^\top x^{(i)} + w_0\right) - 1 \ge 0 \quad \forall i = 1\dots n
$$

- This problem is a **constrained minimization problem**.
- Standard form of constrained optimization (as we saw in the lecture):

$$
\min_{x\in\mathbb{R}^d} \{f(x)\} \quad ; \quad \text{s.t.}\quad g_i(x) \le 0 \quad \forall i = 1\dots m
$$

- Such problems are solved by analyzing the **Lagrangian** function:

$$
\mathcal{L} : \mathbb{R}^{d+m} \to \mathbb{R} \quad ; \quad \mathcal{L}(x, \lambda) = f(x) + \sum_{i=1}^{m} \lambda_i g_i(x)
$$

- The scalar factors $\lambda_1 \dots \lambda_m$ are called **Lagrange multipliers** and they are additional variables of the Lagrangian (on top of $x \in \mathbb{R}$).

---

## 4. Optimization with Equality Constraints

### The Lagrangian and Equality Constraints — Recap

- If we have a constrained minimization problem with **equality constraints**:

$$
\min_{x\in\mathbb{R}^d} \{f(x)\} \quad ; \quad \text{s.t.}\quad g_i(x) = 0 \quad \forall i = 1\dots m
$$

- The Lagrangian is defined similarly:

$$
\mathcal{L}(x, \lambda) = f(x) + \sum_{i=1}^{m} \lambda_i g_i(x)
$$

- **Claim:** If $x^* \in \mathbb{R}^d$ solves a minimization problem with **eq. constraints**, then there is $\lambda^* \in \mathbb{R}^m$ such that $\nabla\mathcal{L}(x^*, \lambda^*) = 0$.
- We will use this claim to prove the upper bound on the entropy.

### Exercise 3 — Max Entropy via the Lagrangian

- Recall the entropy of a probability distribution over $k$ elements:

$$
H(p) = -\sum_{j=1}^{k} p_j \log(p_j)
$$

- In Lecture 3 we proved that $H(p) \le \log(k)$ using the inequality $\ln(x) \le 1 - \frac{1}{x}$.
- **Use the Lagrangian to prove this upper bound.**
- Note that this requires solving the following optimization problem:

$$
\max\left\{H(p)\ \middle|\ p \in \mathbb{R}^k\ \middle|\ \sum_{j=1}^{k} p_j = 1 \ \wedge\ p_j \ge 0\ \forall j = 1\dots k\right\}
$$

- We start by solving a minimization version of this problem that ignores the non-negativity constraints for $p_j$:

$$
\min\left\{-H(p)\ \middle|\ p \in \mathbb{R}^k\ \middle|\ \sum_{j=1}^{k} p_j = 1\right\}
$$

**Setting up the Lagrangian:**

- The objective function: $f(p) = -H(p) = \sum_{j=1}^{k} p_j \log(p_j)$
- The constraint functions: $g_1(p) = \sum_{j=1}^{k} p_j - 1 \ \ (= 0)$
- The Lagrangian:

$$
\mathcal{L}(p, \lambda_1) = f(p) + \lambda_1 g_1(p) = \sum_{j=1}^{k} p_j \log(p_j) + \lambda_1\left(\sum_{j=1}^{k} p_j - 1\right)
$$

**Partial derivatives of the Lagrangian:**

Derivative with respect to $p_j$ (full derivation):

$$
\begin{aligned}
\frac{\partial}{\partial p_j}\mathcal{L}(p, \lambda_1)
&= \frac{\partial}{\partial p_j}\left(\sum_{l=1}^{k} p_l \log(p_l) + \lambda_1\left(\sum_{l=1}^{k} p_l - 1\right)\right) \\
&= \sum_{l=1}^{k} \frac{\partial}{\partial p_j}\left(p_l \log(p_l)\right) + \lambda_1\left(\sum_{l=1}^{k} \frac{\partial}{\partial p_j}(p_l)\right) \\
&= \frac{\partial}{\partial p_j}\left(p_j \log(p_j)\right) + \lambda_1 \frac{\partial}{\partial p_j}(p_j) \\
&= \frac{p_j}{\ln(2)\, p_j} + \log(p_j) + \lambda_1 \cdot 1 \\
&= \frac{1}{\ln(2)} + \log(p_j) + \lambda_1
\end{aligned}
$$

Derivative with respect to $\lambda_1$:

$$
\begin{aligned}
\frac{\partial}{\partial \lambda_1}\mathcal{L}(p, \lambda_1)
&= \frac{\partial}{\partial \lambda_1}\left(\sum_{l=1}^{k} p_l \log(p_l) + \lambda_1\left(\sum_{l=1}^{k} p_l - 1\right)\right) \\
&= \sum_{l=1}^{k} p_l - 1 \quad (= g_1(p))
\end{aligned}
$$

So:

$$
\frac{\partial}{\partial p_j}\mathcal{L}(p, \lambda_1) = \lambda_1 + \log(p_j) + \frac{1}{\ln(2)}
\quad ; \quad
\frac{\partial}{\partial \lambda_1}\mathcal{L}(p, \lambda_1) = \sum_{l=1}^{k} p_l - 1
$$

**Requiring $\nabla\mathcal{L}(p, \lambda_1) = 0$ ➔ all partial derivatives $= 0$:**

- $\frac{\partial}{\partial \lambda_1}\mathcal{L}(p, \lambda_1) = 0 \;\Rightarrow\; \sum_{l=1}^{k} p_l = 1$, which enforces the constraint.
- $\frac{\partial}{\partial p_j}\mathcal{L}(p, \lambda_1) = 0 \;\forall j = 1\dots k \;\Rightarrow\; \lambda_1 = -\log(p_j) - \frac{1}{\ln(2)} \;\forall j = 1\dots k$
- All $p_j$s must be identical to satisfy these $k$ constraints.
- Because $\sum_{l=1}^{k} p_l = 1$ we get that $p_j = \frac{1}{k}$.

**Conclusion:**

- According to the claim about optimization problems with equality constraints: if a vector $p^* \in \mathbb{R}^k$ solves this problem, then there is $\lambda_1^* \in \mathbb{R}$ such that $\nabla\mathcal{L}(p^*, \lambda_1^*) = 0$.
- The analysis we did above implies that $p^* = \left(\frac{1}{k}, \dots, \frac{1}{k}\right)$ (there are also conditions on $\lambda_1^*$, but those don't matter).
- This implies a max entropy value of

$$
H(p^*) = k\left(-\frac{1}{k}\log\left(\frac{1}{k}\right)\right) = \log(k)
$$

- Note that this optimum is obtained when all $p_j$s are non-negative, which justifies (in hindsight) our decision to ignore these constraints.

---

## 5. Optimization with Inequality Constraints

### Exercise 4 — The Bakery Problem

- A bakery produces magical cakes that require two secret ingredients called Agrion and Bortimus.
- The bakery figured out that their revenue is $3a^2 + 4b^2$ (in USD) when:
  - $a$ is the number of Agrion portions in the cake
  - $b$ is the number of Bortimus portions in the cake
- The bakery wishes to maximize its revenue under the following two constraints:
  - **Budget:** The bakery has a budget of 100 USD per day and portions of the material cost: Agrion $= 5$ USD ; Bortimus $= 8$ USD.
  - **Space:** The bakery warehouse has space for 20 portions of both materials together.
- **How many portions should they buy from each material per day to maximize their revenue under these constraints?**

#### Formulating the problem

- Problem variables: $a, b$ — number of Agrion / Bortimus portions.
- Express problem as canonical constrained minimization problem:

$$
\min_{a,b\in\mathbb{R}} \{f(a,b)\} \quad ; \quad \text{s.t.}\quad g_i(a,b) \le 0 \quad \forall i = 1\dots m
$$

- Objective: maximize revenue

$$
\max\{3a^2 + 4b^2\} = \min\{f(a,b)\} \quad ; \quad f(a,b) = -3a^2 - 4b^2
$$

- Constraints:
  - **Budget:** $5a + 8b \le 100 \;\Rightarrow\; g_1(a,b) = 5a + 8b - 100 \le 0$
  - **Space:** $a + b \le 20 \;\Rightarrow\; g_2(a,b) = a + b - 20 \le 0$

So we wish to solve the following constrained minimization problem:

$$
\min_{a,b\in\mathbb{R}} \{f(a,b)\} \quad ; \quad \text{s.t.}\quad g_i(a,b) \le 0 \quad \forall i = 1\dots m
$$

$$
f(a,b) = -3a^2 - 4b^2
$$

$$
g_1(a,b) = 5a + 8b - 100 \le 0
$$

$$
g_2(a,b) = a + b - 20 \le 0
$$

- In practice, we would also like to require $a, b \ge 0$, since portions can't be negative.
- We will not enforce this requirement, but we will see that the solution we get satisfies it.
- How do we deal with inequality constraints?

### Minimization with Inequality Constraints — Recap

The constrained optimization problem is equivalent to the **primal** problem and **bounded from below** by the **dual** max-min problem:

$$
\min_{x\in\mathbb{R}^d}\left\{\ f(x)\ \middle|\ g_i(x) \le 0 \quad \forall i = 1\dots m\ \right\}
= \min_{x\in\mathbb{R}^d}\left\{\max_{\lambda\in\mathbb{R}^m;\ \lambda\ge 0}\{\mathcal{L}(x,\lambda)\}\right\}
\ge \max_{\lambda\in\mathbb{R}^m;\ \lambda\ge 0}\left\{\min_{x\in\mathbb{R}^d}\{\mathcal{L}(x,\lambda)\}\right\}
$$

where $\mathcal{L}(x,\lambda) = f(x) + \sum_{i=1}^{m}\lambda_i g_i(x)$ is the Lagrangian.

- A common approach to solve such problems is to assume the lower bound above is held in equality.
- This holds in many cases (as will be in our problem and in max-margin).
- This assumption implies a series of conditions on the optimal $x$.

### The KKT Conditions

Assume that the primal and dual problems lead to the same solution:

$$
\min_{x\in\mathbb{R}^d}\left\{\max_{\lambda\in\mathbb{R}^m;\ \lambda\ge 0}\{\mathcal{L}(x,\lambda)\}\right\}
= \max_{\lambda\in\mathbb{R}^m;\ \lambda\ge 0}\left\{\min_{x\in\mathbb{R}^d}\{\mathcal{L}(x,\lambda)\}\right\}
$$

If $(x^*, \lambda^*)$ jointly solve the **primal** and **dual** problem, they satisfy:

1. **Primal feasibility:** $g_i(x^*) \le 0 \quad \forall i = 1\dots m$
2. **Dual feasibility:** $\lambda_i^* \ge 0 \quad \forall i = 1\dots m$
3. **Complementary slackness:** $\lambda_i^*\, g_i(x^*) = 0 \quad \forall i = 1\dots m$ [ because $x^*$ solves the primal problem ]
4. **Stationarity:** $\frac{\partial}{\partial x_j}\mathcal{L}(x^*, \lambda^*) = 0 \quad \forall j = 1\dots d$ [ because $x^*$ solves the dual problem ]

These are called the **Karush-Kuhn-Tucker (KKT)** conditions. We will use these conditions to find the solution to our optimization problem.

### Exercise 4 — KKT Conditions for the Bakery Problem

- Objective function and constraint functions:

$$
f(a,b) = -3a^2 - 4b^2 \ ;\quad g_1(a,b) = 5a + 8b - 100 \ ;\quad g_2(a,b) = a + b - 20
$$

- The Lagrangian:

$$
\mathcal{L}(a, b, \lambda_1, \lambda_2) = f(a,b) + \lambda_1 g_1(a,b) + \lambda_2 g_2(a,b)
$$

- **Primal feasibility:** $g_1(a,b) \le 0\ ,\ g_2(a,b) \le 0$
- **Dual feasibility:** $\lambda_1 \ge 0\ ,\ \lambda_2 \ge 0$
- **Complementary slackness:** $\lambda_1 g_1(a,b) = \lambda_2 g_2(a,b) = 0$
- **Stationarity:** $\frac{\partial}{\partial a}\mathcal{L}(a, b, \lambda_1, \lambda_2) = \frac{\partial}{\partial b}\mathcal{L}(a, b, \lambda_1, \lambda_2) = 0$

We start by deriving the **stationarity constraints**, which should be satisfied by the solution (as a solution to the **dual** problem).

#### Stationarity

$$
\frac{\partial}{\partial a}\mathcal{L}(a, b, \lambda_1, \lambda_2) = \frac{\partial}{\partial b}\mathcal{L}(a, b, \lambda_1, \lambda_2) = 0
$$

Derivative with respect to $a$:

$$
\frac{\partial}{\partial a}\mathcal{L}(a, b, \lambda_1, \lambda_2) = -6a + 5\lambda_1 + \lambda_2
$$

$$
\frac{\partial}{\partial a}\mathcal{L}(a, b, \lambda_1, \lambda_2) = 0 \;\Rightarrow\; a = \frac{1}{6}(5\lambda_1 + \lambda_2)
$$

Derivative with respect to $b$:

$$
\frac{\partial}{\partial b}\mathcal{L}(a, b, \lambda_1, \lambda_2) = -8b + 8\lambda_1 + \lambda_2
$$

$$
\frac{\partial}{\partial b}\mathcal{L}(a, b, \lambda_1, \lambda_2) = 0 \;\Rightarrow\; b = \frac{1}{8}(8\lambda_1 + \lambda_2)
$$

**Stationarity implies:**

$$
a = \frac{1}{6}(5\lambda_1 + \lambda_2) \quad ; \quad b = \frac{1}{8}(8\lambda_1 + \lambda_2)
$$

#### Complementary slackness and case analysis

- Next, we consider the **complementary slackness** conditions:

$$
\lambda_1 g_1(a,b) = \lambda_2 g_2(a,b) = 0
$$

  which should be satisfied by the solution (as a solution to the **primal** problem).
- Recall that complementary slackness implies that if $\lambda_i > 0$, then the $i$-th constraint is satisfied with equality: $g_i(a,b) = 0$.
- We then consider all subsets of constraints that can be satisfied in equality, and use it to distinguish between the following cases:
  - **Case 1:** $g_1(a,b) < 0\ ;\ g_2(a,b) < 0$ ➔ $\lambda_1 = 0\ ;\ \lambda_2 = 0$
  - **Case 2:** $g_1(a,b) < 0\ ;\ g_2(a,b) = 0$ ➔ $\lambda_1 = 0\ ;\ \lambda_2 \ge 0$
  - **Case 3:** $g_1(a,b) = 0\ ;\ g_2(a,b) < 0$ ➔ $\lambda_1 \ge 0\ ;\ \lambda_2 = 0$
  - **Case 4:** $g_1(a,b) = 0\ ;\ g_2(a,b) = 0$ ➔ $\lambda_1 \ge 0\ ;\ \lambda_2 \ge 0$

#### Case 1: $g_1(a,b) < 0\ ;\ g_2(a,b) < 0$ ➔ $\lambda_1 = 0\ ;\ \lambda_2 = 0$

- The stationarity conditions together with $\lambda_1 = \lambda_2 = 0$ imply that:

$$
(a, b) = (0, 0)
$$

- $(a,b) = (0,0)$ is the **global maximum** of the objective function $f(a,b) = -3a^2 - 4b^2$.
- So, this does not (likely) lead to the desired minimum.

#### Case 2: $g_1(a,b) < 0\ ;\ g_2(a,b) = 0$ ➔ $\lambda_1 = 0\ ;\ \lambda_2 \ge 0$

- The stationarity conditions together with $\lambda_1 = 0$ imply:

$$
a = \frac{1}{6}(0 + \lambda_2) = \frac{1}{6}\lambda_2
$$

$$
b = \frac{1}{8}(0 + \lambda_2) = \frac{1}{8}\lambda_2
$$

$$
\Rightarrow\quad (a, b) = \left(\frac{\lambda_2}{6}, \frac{\lambda_2}{8}\right)
$$

- Find values of $a, b$ that satisfy $g_2(a,b) = 0$ and the above equality:

$$
g_2(a,b) = 0 \;\Rightarrow\; a + b = 20
\;\Rightarrow\; \left(\frac{1}{6} + \frac{1}{8}\right)\lambda_2 = 20
\;\Rightarrow\; \lambda_2 = \frac{20 \times 24}{4 + 3} = \frac{480}{7}
\;\Rightarrow\; (a, b) = \left(\frac{\lambda_2}{6}, \frac{\lambda_2}{8}\right) = \left(\frac{80}{7}, \frac{60}{7}\right)
$$

- Check if $g_1(a,b) < 0$:

$$
g_1(a,b) = 5a + 8b - 100 = 5\cdot\frac{80}{7} + 8\cdot\frac{60}{7} - 100 = \frac{400}{7} + \frac{480}{7} - \frac{700}{7} = \frac{180}{7} > 0 \quad ☹
$$

- **Conclusion:** there are no $(a,b)$ that satisfy the stationarity conditions together with $g_1(a,b) < 0$ and $g_2(a,b) = 0$.
- **Case 2 does not lead to minimum solution!**

#### Case 3: $g_1(a,b) = 0\ ;\ g_2(a,b) < 0$ ➔ $\lambda_1 \ge 0\ ;\ \lambda_2 = 0$

- The stationarity conditions together with $\lambda_2 = 0$ imply:

$$
a = \frac{1}{6}(5\lambda_1 + 0) = \frac{5}{6}\lambda_1
$$

$$
b = \frac{1}{8}(8\lambda_1 + 0) = \lambda_1
$$

$$
\Rightarrow\quad (a, b) = \left(\frac{5}{6}\lambda_1, \lambda_1\right)
$$

- Find values of $a, b$ that satisfy $g_1(a,b) = 0$ and the above equality:

$$
g_1(a,b) = 0 \;\Rightarrow\; 5a + 8b = 100
\;\Rightarrow\; \left(\frac{25}{6} + 8\right)\lambda_1 = 100
\;\Rightarrow\; \lambda_1 = \frac{100 \times 6}{25 + 48} = \frac{600}{73}
\;\Rightarrow\; (a, b) = \left(\frac{5}{6}\lambda_1, \lambda_1\right) = \left(\frac{500}{73}, \frac{600}{73}\right)
$$

- Check if $g_2(a,b) < 0$:

$$
g_2(a,b) = a + b - 20 = \frac{500}{73} + \frac{600}{73} - 20 = \frac{500}{73} + \frac{600}{73} - \frac{1460}{73} = -\frac{360}{73} < 0 \quad ☺
$$

- **Conclusion:** only $(a,b) = \left(\frac{500}{73}, \frac{600}{73}\right)$ satisfies the stationarity conditions together with $g_1(a,b) = 0$ and $g_2(a,b) < 0$.
- **This is potentially a minimum solution.**

#### Case 4: $g_1(a,b) = 0\ ;\ g_2(a,b) = 0$ ➔ $\lambda_1 \ge 0\ ;\ \lambda_2 \ge 0$

- Solve the linear equations $g_1(a,b) = 0\ ;\ g_2(a,b) = 0$ to get values for $a, b$:

$$
(5-8)a + (8-8)b - (100 - 8\times 20) = 0 \;\Rightarrow\; a = 20
$$

$$
(5-5)a + (8-5)b - (100 - 5\times 20) = 0 \;\Rightarrow\; b = 0
$$

$$
\Rightarrow\quad (a, b) = (20, 0)
$$

- Apply stationarity conditions to get values for $\lambda_1, \lambda_2$:

$$
5\lambda_1 + \lambda_2 = 6a = 120
$$

$$
8\lambda_1 + \lambda_2 = 8b = 0
$$

$$
\Rightarrow\; 3\lambda_1 = -120 \;\Rightarrow\; \lambda_1 = -40 < 0
$$

- This is inconsistent with the dual feasibility of $\lambda_1$ (it should be non-negative). ☹

#### Review all cases

- **Case 1:** $g_1(a,b) < 0\ ;\ g_2(a,b) < 0$ ➔ $\lambda_1 = 0\ ;\ \lambda_2 = 0$
  ➔ One point satisfies all requirements: $(a,b) = (0,0)$. It is the feasible point that **maximizes** the objective.
- **Case 2:** $g_1(a,b) < 0\ ;\ g_2(a,b) = 0$ ➔ $\lambda_1 = 0\ ;\ \lambda_2 \ge 0$
  ➔ No point satisfies all requirements.
- **Case 3:** $g_1(a,b) = 0\ ;\ g_2(a,b) < 0$ ➔ $\lambda_1 \ge 0\ ;\ \lambda_2 = 0$
  ➔ One point satisfies all requirements: $(a,b) = \left(\frac{500}{73}, \frac{600}{73}\right)$. **It is the feasible point that minimizes the objective.**
- **Case 4:** $g_1(a,b) = 0\ ;\ g_2(a,b) = 0$ ➔ $\lambda_1 \ge 0\ ;\ \lambda_2 \ge 0$
  ➔ No point satisfies all requirements.

#### Final answer

How many portions should they buy from each material per day to maximize their revenue under these constraints?

- The bakery should buy $a = \frac{500}{73} \approx 6.85$ portions of Agrion and $b = \frac{600}{73} \approx 8.22$ portions of Bortimus each day to maximize their revenue under their constraints.
- The (maximum) revenue is $3a^2 + 4b^2 \approx 114.47$ USD.
- The budget constraint is met tightly (with equality):

$$
5a + 8b = \frac{2500}{73} + \frac{4800}{73} = \frac{7300}{73} = 100
$$

- The space constraint is met with slackness:

$$
a + b = \frac{500}{73} + \frac{600}{73} = \frac{1100}{73} \approx 15.07 < 20
$$

---

*Final slide: "Questions?" — end of deck.*
