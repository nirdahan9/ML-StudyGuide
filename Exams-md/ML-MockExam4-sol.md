# Machine Learning from Data — Mock Exam 4 (Practice) — with Solutions

**Style-matched to the Spring 2025 exams (A/B/C)** · **Time limit:** 3 hours
**Instructions:** Answer 4 out of 5 questions (25 points each). Only the formula sheet, a calculator, and a dictionary may be used. Prove or explain all your answers.

> *This practice exam covers course topics that the three real 2025 exams and mock exams 1–3 did not: the directional derivative and steepest-descent direction (Cauchy–Schwarz), the general quadratic form and its convexity; the internals of logistic regression (sigmoid, log-odds, the binary-cross-entropy gradient derivation); kernels in depth (validity, the polynomial and RBF kernels, Mercer's theorem, the dimensional explosion); maximum-likelihood estimation of a Bernoulli parameter together with a MAP hypothesis-decision; and the foundations of clustering (metric axioms and the TSS = WCSS + BCSS decomposition). All topics are drawn from the course lectures/recitations (ML01/Rec01–02, ML04–05, ML08a/Rec08a, ML09/Rec09, ML11/Rec11). Solutions are written with extra intermediate detail.*

---

## Question 1: Gradient Descent — Steepest Descent and Convexity (25 points)

This question studies minimization of a **general quadratic function** $f: \mathbb{R}^d \to \mathbb{R}$,

$$f(x) = x^\top U x - v^\top x$$

where $U \in \mathbb{R}^{d\times d}$ is a **symmetric** matrix and $v \in \mathbb{R}^d$. Items 3–4 use the specific values

$$U = \begin{bmatrix} 2 & 1 \\ 1 & 3 \end{bmatrix}, \qquad v = \begin{bmatrix} 4 \\ 6 \end{bmatrix}.$$

### Item 1 (4 pts)

Derive the gradient $\nabla f(x)$ in terms of $U$, $v$, and $x$. Show the derivation of a single partial derivative and then assemble the gradient vector.

**Solution:** Write $f$ as an explicit double sum plus a single sum:

$$f(x) = \sum_{a=1}^{d}\sum_{b=1}^{d} U_{ab}\,x_a x_b \;-\; \sum_{a=1}^{d} v_a x_a.$$

We differentiate with respect to a single coordinate $x_k$. In the double sum, $x_k$ appears in every term where $a=k$ or $b=k$:

$$\frac{\partial}{\partial x_k}\sum_{a,b} U_{ab}x_a x_b = \underbrace{\sum_{b} U_{kb} x_b}_{a=k} + \underbrace{\sum_{a} U_{ak} x_a}_{b=k} = (Ux)_k + (U^\top x)_k .$$

(The term $a=b=k$, i.e. $U_{kk}x_k^2$, contributes $2U_{kk}x_k$, which is exactly what the two sums give together at that index.) Since $U$ is symmetric, $U^\top = U$, so this equals $2(Ux)_k$. The linear part gives $\frac{\partial}{\partial x_k}\sum_a v_a x_a = v_k$. Therefore

$$\frac{\partial f}{\partial x_k} = 2(Ux)_k - v_k \qquad\Longrightarrow\qquad \boxed{\nabla f(x) = 2Ux - v.}$$

### Item 2 (6 pts)

Recall that for a unit vector $u$ ($\|u\|=1$), the **directional derivative** of $f$ at a point $x$ in direction $u$ is $D_u f(x) = u^\top \nabla f(x)$, and it measures the instantaneous rate of change of $f$ when moving from $x$ in direction $u$. Prove that among all unit directions $u$, the one that **decreases $f$ fastest** (minimizes $D_u f(x)$) is

$$u^\star = -\frac{\nabla f(x)}{\|\nabla f(x)\|},$$

i.e. the negative-gradient direction. This is the direction gradient descent moves in.

**Solution:** We minimize $D_u f(x) = u^\top \nabla f(x)$ over all $u$ with $\|u\|=1$. By the **Cauchy–Schwarz inequality**, for any vectors $u, g$,

$$-\|u\|\,\|g\| \;\le\; u^\top g \;\le\; \|u\|\,\|g\|,$$

and the **left** inequality is an equality **iff** $u$ points in the direction *opposite* to $g$, i.e. $u = -g/\|g\|$ (a negative scalar multiple of $g$). Applying this with $g = \nabla f(x)$ and $\|u\|=1$:

$$D_u f(x) = u^\top \nabla f(x) \;\ge\; -\|u\|\,\|\nabla f(x)\| = -\|\nabla f(x)\|,$$

so $-\|\nabla f(x)\|$ is a lower bound on the directional derivative, and it is attained exactly by

$$u^\star = -\frac{\nabla f(x)}{\|\nabla f(x)\|}.$$

Hence $u^\star$ is the steepest-descent direction, and the fastest rate of decrease is $D_{u^\star} f(x) = -\|\nabla f(x)\|$. (The steepest-*ascent* direction is the opposite, $+\nabla f/\|\nabla f\|$, attaining the right inequality.)

### Item 3 (6 pts)

Using $U, v$ above:

**a.** Compute $\nabla f$ at the point $x = (0,0)$.
**b.** Perform **one** gradient-descent iteration from $x=(0,0)$ with learning rate $\eta = 0.1$.
**c.** At $x=(0,0)$, compute the directional derivative in the direction $u = (1,0)$, and state the steepest-descent unit direction and the fastest rate of decrease.

**Solution:**

**a.** By Item 1, $\nabla f(x) = 2Ux - v$. At $x=(0,0)$ the first term vanishes:

$$\nabla f(0,0) = 2U\begin{bmatrix}0\\0\end{bmatrix} - \begin{bmatrix}4\\6\end{bmatrix} = -v = (-4,\ -6).$$

**b.** The update rule is $x \leftarrow x - \eta\,\nabla f(x)$:

$$x \leftarrow (0,0) - 0.1\cdot(-4,-6) = (0,0) + (0.4, 0.6) = (\mathbf{0.4},\ \mathbf{0.6}).$$

**c.** Directional derivative in $u=(1,0)$:

$$D_u f(0,0) = u^\top\nabla f(0,0) = (1,0)\cdot(-4,-6) = -4.$$

The gradient norm is $\|\nabla f(0,0)\| = \sqrt{(-4)^2+(-6)^2} = \sqrt{52} \approx 7.211$. The steepest-descent unit direction is

$$u^\star = -\frac{(-4,-6)}{\sqrt{52}} = \frac{(4,6)}{\sqrt{52}} \approx (0.5547,\ 0.8321),$$

and the fastest rate of decrease is $D_{u^\star}f(0,0) = -\|\nabla f(0,0)\| = -\sqrt{52} \approx -7.211$ (more negative than the $-4$ obtained in direction $(1,0)$, as it must be).

### Item 4 (4 pts)

**a.** State the condition on $U$ under which $f$ is a **convex** function, and check whether it holds for the $U$ above.
**b.** For this $f$, find the minimizer $x^\star$ analytically (solve $\nabla f = 0$), and explain why gradient descent (with a suitably small $\eta$) is guaranteed to converge to it from any starting point.

**Solution:**

**a.** A twice-differentiable function is convex iff its Hessian is positive **semi**-definite everywhere. Here $\nabla f(x) = 2Ux-v$, so the Hessian is the constant matrix $\nabla^2 f = 2U$. Thus $f$ is convex iff $U \succeq 0$ (PSD), and **strictly** convex iff $U \succ 0$ (PD). For the given $U$, the leading principal minors are $2 > 0$ and $\det U = 2\cdot3 - 1\cdot1 = 5 > 0$, so $U$ is positive **definite** (equivalently, its eigenvalues $\tfrac{5\pm\sqrt{5}}{2}\approx 1.38,\,3.62$ are both positive). Hence $f$ is strictly convex.

**b.** Setting $\nabla f = 2Ux - v = 0$ gives the linear system $2Ux = v$:

$$2U = \begin{bmatrix}4&2\\2&6\end{bmatrix},\quad \det(2U)=20,\quad (2U)^{-1}=\frac{1}{20}\begin{bmatrix}6&-2\\-2&4\end{bmatrix}.$$

$$x^\star = (2U)^{-1}v = \frac{1}{20}\begin{bmatrix}6&-2\\-2&4\end{bmatrix}\begin{bmatrix}4\\6\end{bmatrix} = \frac{1}{20}\begin{bmatrix}24-12\\-8+24\end{bmatrix} = \frac{1}{20}\begin{bmatrix}12\\16\end{bmatrix} = (\mathbf{0.6},\ \mathbf{0.8}).$$

Because $f$ is (strictly) convex, this unique stationary point is the **global** minimum (for convex functions every local minimum is global). Gradient descent on a convex quadratic with a small enough learning rate is a contraction toward $x^\star$, so it converges there from **any** initialization.

### Item 5 (5 pts)

The code below is intended to minimize $f(x)=x^\top U x - v^\top x$ by gradient descent, returning the found minimizer. It contains several errors. Find at least **three** errors, specify the line numbers and erroneous statements, and propose fixes.

```python
def minimize_quadratic(U, v, eta, num_steps, eps=1e-8):
    x = np.zeros(U.shape[0])          # 1
    for step in range(num_steps):     # 2
        grad = 2 * U @ x - v          # 3
        x = x + eta * grad            # 4
        if np.abs(x) < eps:           # 5
            break                     # 6
    return step                       # 7
```

**Solution:**

- **Line 4 — wrong update sign.** `x = x + eta * grad` moves *up* the gradient (this maximizes $f$). It should be `x = x - eta * grad`.
- **Line 5 — wrong stopping test.** `np.abs(x) < eps` tests the *parameter* (and `np.abs` of a vector is a vector, which cannot be used directly in an `if`). We stop when the *gradient* is (near) zero — a stationary point — so it should be `if np.linalg.norm(grad) < eps:`.
- **Line 7 — wrong return value.** `return step` returns the loop counter. It should be `return x` (the found minimizer).

---

## Question 2: Logistic Regression (25 points)

This question studies a **logistic regression** classifier for one feature $x\in\mathbb{R}$ (plus a bias term, so $x^{(i)} = (1, x_i)$ and $w=(w_0,w_1)$). Recall the model predicts the probability of the positive class ($y=1$) as $\sigma(w^\top x)$, where $\sigma(z) = \frac{1}{1+e^{-z}}$ is the **sigmoid**. Items 3 consider the training data:

| $i$ | $x_i$ | $y_i$ |
|-----|-------|-------|
| 1   | −2    | 0     |
| 2   | −1    | 0     |
| 3   | 1     | 1     |
| 4   | 2     | 1     |

### Item 1 (4 pts)

**a.** Write the classifier's predicted probability $\hat{p}(x) = P(y=1\mid x)$ and its decision rule (predict $y=1$ when $\hat p > \tfrac12$). Show that the decision boundary is **linear** in $x$.
**b.** Sketch briefly why the sigmoid is a natural choice (its range and monotonicity).

**Solution:**

**a.** The model is $\hat p(x) = \sigma(w_0 + w_1 x) = \dfrac{1}{1+e^{-(w_0+w_1 x)}}$. We predict $y=1$ iff $\hat p(x) > \tfrac12$. Since $\sigma$ is strictly increasing and $\sigma(0)=\tfrac12$,

$$\hat p(x) > \tfrac12 \iff \sigma(w_0+w_1x) > \sigma(0) \iff w_0 + w_1 x > 0.$$

So the decision boundary is the set $\{x : w_0 + w_1 x = 0\}$, i.e. the single point $x = -w_0/w_1$ — a **linear** (affine) boundary $w^\top x = 0$ in the feature space, exactly like other linear classifiers. The sigmoid only reshapes the *confidence*, not the *shape* of the boundary.

**b.** The sigmoid maps $\mathbb{R}\to(0,1)$, so its output is a valid probability; it is strictly monotonic, so larger $w^\top x$ means higher confidence in class 1; and it is symmetric, $\sigma(-z) = 1-\sigma(z)$, so $P(y=0\mid x) = \sigma(-w^\top x)$.

### Item 2 (7 pts)

The classifier is trained by minimizing the **binary cross-entropy (BCE)** loss

$$J(w) = -\sum_{i=1}^{n}\Big[\, y^{(i)} \ln \hat p^{(i)} + (1-y^{(i)}) \ln(1-\hat p^{(i)})\,\Big], \qquad \hat p^{(i)} = \sigma(w^\top x^{(i)}).$$

Derive the gradient $\nabla J(w)$. You may use the identity $\sigma'(z) = \sigma(z)(1-\sigma(z))$.

**Solution:** Let $z_i = w^\top x^{(i)}$ and $\hat p_i = \sigma(z_i)$. We differentiate one training term $J_i = -[y_i\ln\hat p_i + (1-y_i)\ln(1-\hat p_i)]$ with respect to $w$, using the chain rule $\frac{\partial \hat p_i}{\partial w} = \sigma'(z_i)\,\frac{\partial z_i}{\partial w} = \hat p_i(1-\hat p_i)\,x^{(i)}$.

$$\frac{\partial J_i}{\partial w} = -\left[\frac{y_i}{\hat p_i} - \frac{1-y_i}{1-\hat p_i}\right]\frac{\partial \hat p_i}{\partial w} = -\left[\frac{y_i}{\hat p_i} - \frac{1-y_i}{1-\hat p_i}\right]\hat p_i(1-\hat p_i)\,x^{(i)}.$$

Expand the bracket times $\hat p_i(1-\hat p_i)$:

$$\frac{y_i}{\hat p_i}\hat p_i(1-\hat p_i) - \frac{1-y_i}{1-\hat p_i}\hat p_i(1-\hat p_i) = y_i(1-\hat p_i) - (1-y_i)\hat p_i = y_i - \hat p_i.$$

Therefore $\dfrac{\partial J_i}{\partial w} = -(y_i - \hat p_i)\,x^{(i)} = (\hat p_i - y_i)\,x^{(i)}$, and summing over the dataset:

$$\boxed{\nabla J(w) = \sum_{i=1}^{n}\big(\sigma(w^\top x^{(i)}) - y^{(i)}\big)\,x^{(i)} = X^\top(\hat p - y).}$$

This is the same clean "$(\text{prediction} - \text{target})\times \text{input}$" form as least-squares regression — a hallmark of models trained with a matching loss/link.

### Item 3 (6 pts)

Execute **one** gradient-descent iteration on the dataset above, starting from $w=(0,0)$ with learning rate $\eta = 0.1$. Show all intermediate values, and give the resulting decision boundary. Also compute the BCE loss at $w=(0,0)$.

**Solution:** At $w=(0,0)$, every score is $z_i = 0$, so $\hat p_i = \sigma(0) = 0.5$ for all four samples. Using $\nabla J = \sum_i(\hat p_i - y_i)x^{(i)}$ with $x^{(i)}=(1,x_i)$:

| $i$ | $x^{(i)}=(1,x_i)$ | $y_i$ | $\hat p_i - y_i$ | $(\hat p_i-y_i)x^{(i)}$ |
|-----|----------------|-------|------------------|--------------------------|
| 1 | $(1,-2)$ | 0 | $0.5$ | $(0.5,\ -1.0)$ |
| 2 | $(1,-1)$ | 0 | $0.5$ | $(0.5,\ -0.5)$ |
| 3 | $(1,\ 1)$ | 1 | $-0.5$ | $(-0.5,\ -0.5)$ |
| 4 | $(1,\ 2)$ | 1 | $-0.5$ | $(-0.5,\ -1.0)$ |

Summing the last column: $\nabla J(0,0) = (0.5+0.5-0.5-0.5,\ -1.0-0.5-0.5-1.0) = (\mathbf{0},\ \mathbf{-3})$. The bias gradient is $0$ because the classes are balanced and symmetric about $x=0$. The update:

$$w \leftarrow (0,0) - 0.1\cdot(0,-3) = (\mathbf{0},\ \mathbf{0.3}).$$

The new decision boundary is $w_0 + w_1 x = 0 \Rightarrow 0 + 0.3\,x = 0 \Rightarrow x = 0$. After this step, samples with $x>0$ are predicted 1 and $x<0$ predicted 0 — all four training points are now classified correctly.

**BCE at $w=(0,0)$:** each $\hat p_i = 0.5$, so each term is $-\ln 0.5 = \ln 2$. With $n=4$: $J(0,0) = 4\ln 2 \approx \mathbf{2.773}$. (The first GD step reduces it, since it moved toward correctly separating the data.)

### Item 4 (4 pts)

Interpret the fitted weight $w_1$ through the **log-odds** of the model. What does a one-unit increase in $x$ do to the odds $\frac{P(y=1\mid x)}{P(y=0\mid x)}$?

**Solution:** By definition $P(y=1\mid x) = \sigma(w^\top x)$ and $P(y=0\mid x) = 1-\sigma(w^\top x) = \sigma(-w^\top x)$. Their ratio (the **odds**) is

$$\frac{P(y=1\mid x)}{P(y=0\mid x)} = \frac{\sigma(w^\top x)}{1-\sigma(w^\top x)} = e^{\,w^\top x} = e^{\,w_0 + w_1 x}.$$

Taking logs, the **log-odds** are linear: $\ln\frac{P(y=1\mid x)}{P(y=0\mid x)} = w_0 + w_1 x$. Hence increasing $x$ by one unit adds $w_1$ to the log-odds, i.e. **multiplies the odds by $e^{w_1}$**. (This is why logistic regression is called a *linear* model — it is linear in the log-odds.)

### Item 5 (4 pts)

On a **linearly separable** training set, the (unregularized) BCE minimizer drives $\|w\|\to\infty$. Explain why, and describe how **$L_2$ regularization** fixes this. Write the regularized loss and its gradient.

**Solution:** If the data are separable, there is a direction $w$ with $y^{(i)}(w^\top x^{(i)}) > 0$ for all $i$. Scaling $w \to cw$ with $c\to\infty$ pushes each $\hat p^{(i)}$ toward the correct extreme ($1$ for positives, $0$ for negatives), so every BCE term $\to 0$ and $J(w)\to 0$ — but only in the limit $\|w\|\to\infty$. So the minimizer does not exist at a finite $w$; GD keeps inflating the weights (overconfident, overfit model). **$L_2$ regularization** adds a penalty on the weight magnitude (excluding the bias):

$$J_\lambda(w) = -\sum_i\big[y^{(i)}\ln\hat p^{(i)} + (1-y^{(i)})\ln(1-\hat p^{(i)})\big] + \lambda\sum_{j\ge1} w_j^2,\qquad \nabla J_\lambda(w) = X^\top(\hat p - y) + 2\lambda\,(0, w_1, \dots, w_p).$$

The penalty grows without bound as $\|w\|\to\infty$, so the total loss now has a finite minimizer; it trades a little training fit for smaller, more stable weights (better generalization).

---

## Question 3: Kernels (25 points)

### Item 1 (5 pts)

Recall that $K:\mathbb{R}^p\times\mathbb{R}^p\to\mathbb{R}$ is a **valid kernel** if there exists a feature map $\varphi$ such that $K(u,v)=\varphi(u)^\top\varphi(v)$ for all $u,v$. Show that the **quadratic kernel** $K(u,v) = (1+u^\top v)^2$ over $\mathbb{R}^2$ is a valid kernel, by exhibiting an explicit $\varphi$.

**Solution:** Expand the kernel for $u=(u_1,u_2)$, $v=(v_1,v_2)$:

$$(1+u^\top v)^2 = (1 + u_1v_1 + u_2v_2)^2 = 1 + u_1^2v_1^2 + u_2^2v_2^2 + 2u_1v_1 + 2u_2v_2 + 2u_1u_2v_1v_2.$$

This is an inner product of the following mapping into $\mathbb{R}^6$ (the "quadratic variety"):

$$\varphi(x) = \big(1,\ \sqrt{2}\,x_1,\ \sqrt{2}\,x_2,\ x_1^2,\ x_2^2,\ \sqrt{2}\,x_1x_2\big).$$

Indeed,

$$\varphi(u)^\top\varphi(v) = 1 + 2u_1v_1 + 2u_2v_2 + u_1^2v_1^2 + u_2^2v_2^2 + 2u_1u_2v_1v_2,$$

which matches the expansion above term-by-term. Hence $K(u,v)=\varphi(u)^\top\varphi(v)$ is a valid kernel.

### Item 2 (5 pts)

The **polynomial kernel** of degree $d$ is $K(u,v) = (1+u^\top v)^d$. Its feature map contains all monomials in the $p$ features up to total degree $d$. Recall that the number of such monomials is $N = \binom{p+d}{d}$.

**a.** For $p=10$ features and degree $d=3$, compute $N$.
**b.** Explain, using this number, the computational advantage of the "kernel trick" over working in the explicit feature space $\varphi$.

**Solution:**

**a.** $N = \binom{p+d}{d} = \binom{10+3}{3} = \binom{13}{3} = \dfrac{13\cdot12\cdot11}{3\cdot2\cdot1} = \dfrac{1716}{6} = \mathbf{286}$.

**b.** Working explicitly in the feature space requires forming the $286$-dimensional vectors $\varphi(x)$ and taking their inner products — cost growing with $N$, which explodes for larger $p$ or $d$ (e.g. $p=100,d=5$ gives millions of features). The **kernel trick** evaluates $K(u,v) = (1+u^\top v)^d$ using only a $p$-dimensional inner product $u^\top v$ (here $10$ multiplications) followed by "$+1$, then raise to the $d$-th power" — cost $O(p)$, *independent* of $N$. Dual algorithms (dual Perceptron / dual SVM) that access the data only through inner products can thus operate in the huge $\varphi$-space at the cost of the original $p$-dimensional space.

### Item 3 (5 pts)

The **RBF (Gaussian) kernel** is $K(u,v) = \exp(-\gamma\|u-v\|^2)$ with $\gamma>0$.

**a.** Compute $K(u,u)$ and give the range of possible values of $K(u,v)$.
**b.** Describe how the hyperparameter $\gamma$ affects the classifier: what happens as $\gamma\to 0$ and as $\gamma\to\infty$, and how this relates to underfitting/overfitting.

**Solution:**

**a.** $K(u,u) = \exp(-\gamma\|u-u\|^2) = \exp(0) = 1$. For $u\ne v$, $\|u-v\|^2>0$, so $K(u,v) = \exp(-\gamma\|u-v\|^2) \in (0,1)$. Thus $0 < K(u,v) \le 1$, and it decays smoothly to $0$ as the points get far apart — the kernel acts as a **similarity** measure.

**b.** $\gamma$ controls the "width" of the similarity bump:

- **$\gamma\to 0$:** $K(u,v)\to 1$ for all pairs — every point looks similar to every other. The effective model is very smooth / almost constant → high bias, **underfitting**.
- **$\gamma\to\infty$:** $K(u,v)\to 0$ for any $u\ne v$ (and $=1$ only at $u=v$) — each training point influences only a tiny neighborhood around itself. The decision boundary becomes extremely wiggly, essentially memorizing the training points → **overfitting**.

A good $\gamma$ (chosen by cross-validation, often jointly with the SVM slack $C$) balances these extremes.

### Item 4 (5 pts)

State **Mercer's theorem** in your own words and explain why it is useful. What property must a candidate function $K$ satisfy, and why does validity matter for the convergence of the dual Perceptron / correctness of the dual SVM?

**Solution:** **Mercer's theorem** gives a condition to certify that a symmetric function $K(u,v)$ is a valid kernel — that some feature map $\varphi$ with $K(u,v)=\varphi(u)^\top\varphi(v)$ exists — *without having to construct $\varphi$ explicitly*. The condition is that $K$ be symmetric and **positive semi-definite**: for every finite set of points $x^{(1)},\dots,x^{(m)}$, the Gram matrix $K_{ij} = K(x^{(i)},x^{(j)})$ is symmetric PSD (all eigenvalues $\ge 0$).

**Why it matters:** the dual Perceptron and dual SVM access the data only through kernel evaluations, implicitly running the underlying (linear) algorithm in the feature space defined by $\varphi$. If $K$ is a valid kernel, that feature space genuinely exists and carries a real inner product, so all the guarantees of the linear algorithm carry over: e.g. if the data are linearly separable in $\varphi$-space, the kernelized (dual) Perceptron is guaranteed to converge, and the dual SVM solves a bona-fide convex problem. An invalid $K$ has no corresponding inner-product space, so these guarantees would not hold.

### Item 5 (5 pts)

A kernelized classifier with the RBF kernel ($\gamma = 0.5$) has been trained; its decision function is $f(x) = \sum_{i} \alpha_i y_i K(x^{(i)}, x)$, predicting $\hat y(x) = \operatorname{sign} f(x)$. The support vectors are:

| $i$ | $x^{(i)}$ | $y_i$ | $\alpha_i$ |
|-----|-----------|-------|-----------|
| 1 | $(0,0)$ | $+1$ | $1$ |
| 2 | $(2,2)$ | $-1$ | $1$ |

Classify the test point $x = (0.5,\ 0.5)$.

**Solution:** With the RBF kernel $K(x^{(i)},x) = \exp(-0.5\,\|x^{(i)}-x\|^2)$:

$$\|x^{(1)}-x\|^2 = (0-0.5)^2 + (0-0.5)^2 = 0.5 \Rightarrow K_1 = e^{-0.5\cdot 0.5} = e^{-0.25} \approx 0.7788,$$
$$\|x^{(2)}-x\|^2 = (2-0.5)^2 + (2-0.5)^2 = 1.5^2 + 1.5^2 = 4.5 \Rightarrow K_2 = e^{-0.5\cdot 4.5} = e^{-2.25} \approx 0.1054.$$

Then

$$f(x) = \alpha_1 y_1 K_1 + \alpha_2 y_2 K_2 = (1)(+1)(0.7788) + (1)(-1)(0.1054) = 0.7788 - 0.1054 = 0.6734 > 0.$$

Since $f(x)>0$, the prediction is $\hat y(0.5,0.5) = \mathbf{+1}$. (Intuitively, the test point is much closer to the positive support vector $(0,0)$ than to the negative one $(2,2)$, so the RBF-weighted vote favors the positive class.)

---

## Question 4: Maximum Likelihood and Bayesian Decision (25 points)

### Item 1 (6 pts)

We observe $n$ independent tosses of a coin, of which $k$ landed **heads**. Model each toss as a Bernoulli variable with $P(\text{heads}) = \theta$. Write the (log-)likelihood of the data as a function of $\theta$, derive the maximum-likelihood estimator $\hat\theta$ (show the derivative step), and argue it is a maximum.

**Solution:** The tosses are i.i.d. Bernoulli($\theta$); the probability of a specific sequence with $k$ heads and $n-k$ tails is

$$L(\theta) = \theta^{k}(1-\theta)^{n-k}.$$

Maximizing $L$ is equivalent to maximizing the **log-likelihood** (log is increasing):

$$\ell(\theta) = \ln L(\theta) = k\ln\theta + (n-k)\ln(1-\theta).$$

Differentiate and set to zero:

$$\frac{d\ell}{d\theta} = \frac{k}{\theta} - \frac{n-k}{1-\theta} = 0 \;\Longrightarrow\; k(1-\theta) = (n-k)\theta \;\Longrightarrow\; k - k\theta = n\theta - k\theta \;\Longrightarrow\; \boxed{\hat\theta = \frac{k}{n}.}$$

This is a maximum because $\frac{d^2\ell}{d\theta^2} = -\frac{k}{\theta^2} - \frac{n-k}{(1-\theta)^2} < 0$ for $\theta\in(0,1)$ (the log-likelihood is strictly concave). So the MLE is the empirical head-frequency $k/n$.

### Item 2 (3 pts)

We toss a coin $n=10$ times and observe $k=7$ heads. Give the MLE $\hat\theta$.

**Solution:** $\hat\theta = k/n = 7/10 = \mathbf{0.7}$.

### Item 3 (6 pts)

Now suppose the coin is known to be **one of two types**: a *fair* coin with $\theta_F = 0.5$, or a *biased* coin with $\theta_B = 0.8$. Before seeing the data our prior belief is $P(\text{biased}) = 0.3$, $P(\text{fair}) = 0.7$. Using the same observation ($7$ heads in $10$ tosses), compute the posterior probability of each hypothesis and give the **MAP** decision. Compare it to the pure maximum-likelihood decision (which ignores the prior).

**Solution:** The likelihood of the data ($k=7$, $n=10$) under each hypothesis:

$$L_F = 0.5^{7}(0.5)^{3} = 0.5^{10} = \frac{1}{1024} \approx 9.766\times10^{-4},$$
$$L_B = 0.8^{7}(0.2)^{3} = 0.2097152 \times 0.008 \approx 1.678\times10^{-3}.$$

**Maximum-likelihood decision (no prior):** compare $L_F$ vs $L_B$. Since $L_B > L_F$, ML picks the **biased** coin (consistent with $\hat\theta=0.7$ being closer to $0.8$ than to $0.5$).

**MAP decision (with prior):** multiply by the priors to get the joint probabilities, then normalize:

$$P(\text{fair}, D) = 0.7 \times 9.766\times10^{-4} \approx 6.836\times10^{-4},$$
$$P(\text{biased}, D) = 0.3 \times 1.678\times10^{-3} \approx 5.033\times10^{-4}.$$

$$P(\text{biased}\mid D) = \frac{5.033}{6.836 + 5.033} = \frac{5.033}{11.869} \approx \mathbf{0.424}, \qquad P(\text{fair}\mid D) \approx \mathbf{0.576}.$$

So the **MAP** decision is the **fair** coin. The two rules *disagree*: the data alone favor "biased," but the prior that biased coins are rare ($0.3$) is strong enough to overturn it. This is the classic "likelihood vs. posterior" tension — MAP $=$ ML only when the prior is uniform.

### Item 4 (5 pts)

Keeping the two coin types and the prior $P(\text{biased})=0.3$: out of $10$ tosses, what is the **smallest number of heads** $k$ for which the MAP decision becomes "biased"? (Assume the number of tosses is fixed at $10$.)

**Solution:** MAP picks "biased" iff $P(\text{biased})\,L_B(k) > P(\text{fair})\,L_F(k)$, i.e.

$$0.3\cdot 0.8^{k}0.2^{10-k} \;>\; 0.7\cdot 0.5^{10}.$$

We evaluate the posterior of "biased" as $k$ increases (fixing $n=10$):

| $k$ | 5 | 6 | 7 | 8 | 9 | 10 |
|-----|------|------|------|------|------|------|
| $P(\text{biased}\mid D)$ | 0.044 | 0.156 | 0.424 | **0.747** | 0.922 | 0.979 |
| MAP decision | fair | fair | fair | **biased** | biased | biased |

The posterior crosses $0.5$ between $k=7$ and $k=8$. So the smallest number of heads for which the MAP decision is "biased" is $\boxed{k=8}$. (Note the ML rule flips already at $k\ge 7$, since $L_B>L_F$ there; the prior shifts the MAP threshold up by one.)

### Item 5 (5 pts)

Return to the observation of $7$ heads in $10$ tosses. How large would the prior $P(\text{biased})$ need to be for the **MAP** decision to switch to "biased" at this observation? Give the threshold value and justify.

**Solution:** Let $\pi = P(\text{biased})$, so $P(\text{fair}) = 1-\pi$. MAP prefers "biased" iff

$$\pi\,L_B > (1-\pi)\,L_F \iff \frac{\pi}{1-\pi} > \frac{L_F}{L_B}.$$

The likelihood ratio at $k=7$ is $\dfrac{L_F}{L_B} = \dfrac{9.766\times10^{-4}}{1.678\times10^{-3}} \approx 0.582$. Solving $\dfrac{\pi}{1-\pi} > 0.582$:

$$\pi > \frac{0.582}{1+0.582} \approx \mathbf{0.368}.$$

So if the prior probability of "biased" exceeds $\approx 0.368$, the MAP decision at $7/10$ heads switches to "biased." (Our prior was $0.3 < 0.368$, which is exactly why MAP chose "fair" in Item 3.)

---

## Question 5: Clustering Foundations — Metrics and the WCSS/BCSS Decomposition (25 points)

### Item 1 (5 pts)

A function $d:\mathbb{R}^p\times\mathbb{R}^p\to\mathbb{R}$ is a **metric** if it satisfies four axioms. State them. Then verify that the **squared** Euclidean distance $d(x,y) = \|x-y\|^2$ is **not** a metric, by identifying which axiom fails (give a concrete counterexample).

**Solution:** The metric axioms are, for all $x,y,z$:

1. **Non-negativity:** $d(x,y)\ge 0$.
2. **Identity of indiscernibles:** $d(x,y)=0 \iff x=y$.
3. **Symmetry:** $d(x,y)=d(y,x)$.
4. **Triangle inequality:** $d(x,z)\le d(x,y)+d(y,z)$.

The squared Euclidean distance satisfies (1)–(3) but **violates the triangle inequality (4)**. Counterexample in $\mathbb{R}$: take $x=0$, $y=1$, $z=2$. Then $d(x,z) = (2-0)^2 = 4$, while $d(x,y)+d(y,z) = 1^2 + 1^2 = 2$. Since $4 \not\le 2$, axiom 4 fails, so $\|x-y\|^2$ is not a metric. (The Euclidean distance $\|x-y\|$ itself *is* a metric — squaring breaks the triangle inequality.)

### Item 2 (7 pts)

Let $D = \{x^{(1)},\dots,x^{(n)}\}$ with overall mean $\bar x = \frac1n\sum_i x^{(i)}$, and let a clustering partition the data into clusters $C_1,\dots,C_k$ with centroids $\mu_j = \frac{1}{|C_j|}\sum_{i\in C_j} x^{(i)}$. Define

$$\text{TSS} = \sum_{i=1}^{n}\|x^{(i)} - \bar x\|^2,\quad \text{WCSS} = \sum_{j=1}^{k}\sum_{i\in C_j}\|x^{(i)}-\mu_j\|^2,\quad \text{BCSS} = \sum_{j=1}^{k}|C_j|\,\|\mu_j - \bar x\|^2.$$

Prove the decomposition $\text{TSS} = \text{WCSS} + \text{BCSS}$.

**Solution:** Fix a cluster $C_j$ and consider its contribution to TSS. For each $i\in C_j$, insert $\pm\mu_j$ and expand:

$$\|x^{(i)}-\bar x\|^2 = \|(x^{(i)}-\mu_j) + (\mu_j - \bar x)\|^2 = \|x^{(i)}-\mu_j\|^2 + 2\,(x^{(i)}-\mu_j)^\top(\mu_j-\bar x) + \|\mu_j-\bar x\|^2.$$

Sum over $i\in C_j$. The key is the cross term: since $\mu_j$ is the mean of $C_j$, $\sum_{i\in C_j}(x^{(i)}-\mu_j) = \big(\sum_{i\in C_j}x^{(i)}\big) - |C_j|\mu_j = 0$, so

$$\sum_{i\in C_j} 2\,(x^{(i)}-\mu_j)^\top(\mu_j-\bar x) = 2\Big(\underbrace{\textstyle\sum_{i\in C_j}(x^{(i)}-\mu_j)}_{=\,0}\Big)^\top(\mu_j-\bar x) = 0.$$

The last term is constant over $i\in C_j$, contributing $|C_j|\,\|\mu_j-\bar x\|^2$. Hence

$$\sum_{i\in C_j}\|x^{(i)}-\bar x\|^2 = \sum_{i\in C_j}\|x^{(i)}-\mu_j\|^2 + |C_j|\,\|\mu_j-\bar x\|^2.$$

Summing over all clusters $j=1,\dots,k$ gives exactly $\text{TSS} = \text{WCSS} + \text{BCSS}$. $\blacksquare$

### Item 3 (6 pts)

Consider the one-dimensional dataset $D = \{0,\ 2,\ 4,\ 10,\ 12,\ 14\}$ and the clustering $C_1 = \{0,2,4\}$, $C_2 = \{10,12,14\}$. Compute TSS, WCSS, and BCSS explicitly and verify the decomposition.

**Solution:** The overall mean is $\bar x = \frac{0+2+4+10+12+14}{6} = \frac{42}{6} = 7$.

**TSS:**

$$\text{TSS} = (0-7)^2 + (2-7)^2 + (4-7)^2 + (10-7)^2 + (12-7)^2 + (14-7)^2 = 49+25+9+9+25+49 = \mathbf{166}.$$

**Centroids:** $\mu_1 = \frac{0+2+4}{3} = 2$, $\mu_2 = \frac{10+12+14}{3} = 12$.

**WCSS:**

$$\text{WCSS} = \underbrace{[(0-2)^2+(2-2)^2+(4-2)^2]}_{4+0+4=8} + \underbrace{[(10-12)^2+(12-12)^2+(14-12)^2]}_{4+0+4=8} = \mathbf{16}.$$

**BCSS:**

$$\text{BCSS} = |C_1|(\mu_1-\bar x)^2 + |C_2|(\mu_2-\bar x)^2 = 3\,(2-7)^2 + 3\,(12-7)^2 = 3\cdot 25 + 3\cdot 25 = \mathbf{150}.$$

**Check:** $\text{WCSS} + \text{BCSS} = 16 + 150 = 166 = \text{TSS}$. ✓

### Item 4 (4 pts)

Using the decomposition, explain why K-means (which minimizes WCSS) can equivalently be described as **maximizing BCSS**, and why WCSS alone cannot be used to choose the number of clusters $k$.

**Solution:** For a *fixed* dataset, TSS is a constant (it depends only on the points and their overall mean, not on the clustering). Since $\text{WCSS} = \text{TSS} - \text{BCSS}$, minimizing WCSS is exactly the same objective as **maximizing BCSS** (pushing the cluster centroids apart / making clusters as separated as possible), for any fixed $k$.

WCSS **cannot** be used to choose $k$ because it decreases monotonically as $k$ grows: adding clusters can only shrink within-cluster distances, and at $k=n$ every point is its own centroid, giving $\text{WCSS}=0$. So "minimize WCSS over $k$" degenerately selects $k=n$. Instead one uses the **elbow method** (pick the $k$ where the marginal drop in WCSS flattens) or the **silhouette** coefficient (which rewards both cohesion and separation and is comparable across $k$).

### Item 5 (3 pts)

Suppose we run K-means with $k=2$ on the dataset of Item 3 starting from centroids $\mu_1 = 0$, $\mu_2 = 14$. State the assignment and the updated centroids after one iteration, and explain why the algorithm has already converged.

**Solution:** With $\mu_1=0$, $\mu_2=14$, each point is assigned to the nearer centroid: $\{0,2,4\}$ are closer to $0$ and $\{10,12,14\}$ are closer to $14$ (the midpoint is $7$; $4$ is at distance $4$ from $\mu_1$ vs. $10$ from $\mu_2$, and $10$ is at distance $10$ from $\mu_1$ vs. $4$ from $\mu_2$). So $C_1=\{0,2,4\}$, $C_2=\{10,12,14\}$. Updating centroids to cluster means gives $\mu_1 = 2$, $\mu_2 = 12$.

In the next iteration the assignment would be unchanged (the same points remain closest to $\mu_1=2$ and $\mu_2=12$), so the centroids stop moving — the algorithm has **converged**, at the WCSS $=16$ solution of Item 3.
