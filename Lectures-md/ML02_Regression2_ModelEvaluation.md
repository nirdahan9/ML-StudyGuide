# ML02 — Regression 2, Model Evaluation

> Merged file — contains the following decks in order: `ML02_Regression2` `ML02_ModelEvaluation`

---

# Linear Regression – Part 2

> Source: `ML02_Regression2.pdf` — CS3141: Machine Learning from Data (2026), Prof. Ilan Gronau & Dr. Alon Kipnis, Reichman University. Slides credit: Hastie and Tibshirani, *Statistical Learning*.

**Lecture overview:**
- Recap – regression, linear regression, gradient descent
- Gradient descent for LS linear regression
- Matrix form of LS linear regression and analytical solution
- Correlation analysis
- Polynomial regression

---

## Recap – Regression Problems

- **Training data:** $n$ instances/samples, each with $p$ features. Sample $i$ is $x^{(i)}$ with feature $j$ denoted $x_j^{(i)}$, and label $y_i$.
- **Training/Learning** produces a **Model**; given a **test sample** $x$, the model outputs a **predicted label** $\hat{y}$.

*Figure: schematic of the supervised learning pipeline — a training data table ($n \times p$ features plus a label column) flows through "Training/Learning" into a Model box; a test sample $x$ enters the model and $\hat{y}$ comes out. A scatter plot below shows a test point $x$ on the horizontal axis with unknown response $\hat{y} = ?$, illustrating the regression prediction task.*

## Recap – K Nearest Neighbors

- The learned model consists of a **database with all training samples**; $k$ is a **hyperparameter**.
- **Label prediction:**
  1. Compute $N_k(x) = \{i_1, \dots, i_k\}$ such that for every $i \in N_k(x)$ and $i' \notin N_k(x)$ we have $\|x - x^{(i)}\| \le \|x - x^{(i')}\|$
  2. Predicted label: $\hat{y} = \frac{1}{k} \sum_{i \in N_k(x)} y_i$

*Figure: same pipeline diagram, with the model being a database of all training samples and $k$ fed in as a hyperparameter.*

## Recap – Linear Regression

- The learned model is defined by $p+1$ weights $w \in \mathbb{R}^{p+1}$: $w^* = (w_0^*, \dots, w_p^*)$.
- Label prediction: $\hat{y} = w^\top x$ (simple and efficient).
  - \* We add $x_0 = 1$ to each sample to match $w_0$ (intercept/bias term).
- $w$ represents a **hyperplane** in $\mathbb{R}^{p+1}$ (e.g., a line in $\mathbb{R}^2$ when $p = 1$).
- The model is trained by minimizing the **squared error loss**:

$$J(w; D) = \sum_{i=1}^{n} \left( w^\top x^{(i)} - y_i \right)^2$$

*Figure: pipeline diagram where a column of 1's is prepended to the data matrix (for the bias parameter), and the model box contains the weight vector $w^* = (w_0^*, \dots, w_p^*)$.*

## Recap – Squared Error Loss

- The **squared error loss** maps each $w \in \mathbb{R}^{p+1}$ to a single value $J(w; D) \in \mathbb{R}$ representing its loss on the **entire training dataset**:

$$J(w; D) := \sum_{i=1}^{n} \left( w^\top x^{(i)} - y_i \right)^2$$

- It is common to measure loss by the **mean squared error (MSE)** (instead of the sum):

$$\bar{J}(w; D) := \frac{1}{n} \sum_{i=1}^{n} \left( w^\top x^{(i)} - y_i \right)^2$$

- The scaling of the loss function **does not influence** the optimal model, which minimizes the loss:

$$w^* = \operatorname{argmin}_{w \in \mathbb{R}^{p+1}} \{ J(w; D) \} = \operatorname{argmin}_{w \in \mathbb{R}^{p+1}} \{ \bar{J}(w; D) \}$$

- Linear regression that minimizes the squared error loss is called **least squares (LS)** linear regression.

## Recap – Gradient Descent

- LS linear regression is solved by finding a minimizer for the squared error loss function (sum or mean): $J(w; D) : \mathbb{R}^{p+1} \to \mathbb{R}$.
- One way to do this is by **gradient descent (GD)** — a general method for finding a minimizer of a multi-dimensional function.
- For minimizing $J : \mathbb{R}^{p+1} \to \mathbb{R}$:
  1. Set $t = 0$. Start with an initial "guess" $w^{(0)} \in \mathbb{R}^{p+1}$
  2. Compute the gradient $\nabla J$ at $w^{(t)}$
  3. Step in opposite direction of gradient:
     $$w^{(t+1)} \leftarrow w^{(t)} - \eta \, \nabla J\!\left(w^{(t)}\right)$$
     Recall that $-\nabla J$ is in the direction of **steepest descent**.
  4. If not converged, then $t \leftarrow t + 1$ and go to (2)
- Next: derive an expression for the gradient $\nabla J$.

*Figure: 3D surface plot of a bumpy multi-dimensional function with contour lines below, illustrating gradient descent walking downhill on a loss surface.*

---

## Gradient Descent for LS Linear Regression

### Gradient of the Squared Error Loss

The squared error loss — sum of squared errors (SSE):

$$J(w; D) := \sum_{i=1}^{n} \left( w^\top x^{(i)} - y_i \right)^2$$

**The $j$-th partial derivative of $J(w)$** (for $j = 0, \dots, p$), derived step by step:

1. Derivative of a sum = sum of derivatives:

$$\frac{\partial J}{\partial w_j}(w) = \frac{\partial}{\partial w_j} \sum_{i=1}^{n} \left( w^\top x^{(i)} - y_i \right)^2 = \sum_{i=1}^{n} \frac{\partial}{\partial w_j} \left[ \left( w^\top x^{(i)} - y_i \right)^2 \right]$$

2. Chain rule on each squared term:

$$\frac{\partial}{\partial w_j} \left[ \left( w^\top x^{(i)} - y_i \right)^2 \right] = 2\left( w^\top x^{(i)} - y_i \right) \frac{\partial}{\partial w_j} \left[ w^\top x^{(i)} - y_i \right]$$

3. Derivative of the inner (linear) term — $y_i$ does not depend on $w$:

$$\frac{\partial}{\partial w_j} \left[ w^\top x^{(i)} - y_i \right] = \frac{\partial}{\partial w_j} \left[ w^\top x^{(i)} \right] = \frac{\partial}{\partial w_j} \left[ \sum_{l=0}^{p} w_l x_l^{(i)} \right] = \sum_{l=0}^{p} \frac{\partial}{\partial w_j} \left[ w_l x_l^{(i)} \right] = \sum_{l=0}^{p} x_l^{(i)} \mathbf{1}_{\{l = j\}} = x_j^{(i)}$$

4. Combining:

$$\frac{\partial J}{\partial w_j}(w) = \sum_{i=1}^{n} 2\left( w^\top x^{(i)} - y_i \right) x_j^{(i)}$$

**The gradient** is the vector of partial derivatives:

$$\nabla J(w) = 2 \left( \sum_{i=1}^{n} \left( w^\top x^{(i)} - y_i \right) x_0^{(i)} \; , \dots , \; \sum_{i=1}^{n} \left( w^\top x^{(i)} - y_i \right) x_p^{(i)} \right) = 2 \sum_{i=1}^{n} \left( w^\top x^{(i)} - y_i \right) x^{(i)}$$

- The gradient is a **linear combination of the training samples**:

$$\nabla J(\theta) = \sum_{i=1}^{n} \alpha_i x^{(i)}$$

- The coefficient associated with each sample is proportional to its **prediction error**: $\alpha_i = 2\left( w^\top x^{(i)} - y_i \right)$.

### Gradient Descent Algorithm for Least Squares Linear Regression

1. Set $t = 0$. Start with an initial "guess" $w^{(0)} \in \mathbb{R}^{p+1}$
2. Compute the gradient $\nabla J(w)$ at $w^{(t)}$ using the formula:
   $$\nabla J\!\left(w^{(t)}\right) = 2 \sum_{i=1}^{n} \left( {w^{(t)}}^\top x^{(i)} - y_i \right) x^{(i)}$$
3. Update $w$ in opposite direction of gradient:
   $$w^{(t+1)} \leftarrow w^{(t)} - \eta \nabla J\!\left(w^{(t)}\right)$$
4. If not converged, then $t \leftarrow t + 1$ and go to (2)

---

## Matrix Form of LS Linear Regression and Analytical Solution

### Vectorized Form of the Squared Error Loss

The squared error loss can be expressed using a vector product:

$$J(w; D) := \sum_{i=1}^{n} \left( w^\top x^{(i)} - y_i \right)^2 = \alpha^\top \alpha = \|\alpha\|_2^2$$

where $\alpha \in \mathbb{R}^n$ is the **vector of prediction errors**:

$$\alpha_i = w^\top x^{(i)} - y_i$$

The vector $\alpha$ can be expressed by the following matrix operation:

$$\alpha = Xw - y$$

where

$$X = \begin{bmatrix} \cdots x^{(1)} \cdots \\ \cdots x^{(2)} \cdots \\ \vdots \\ \cdots x^{(n)} \cdots \end{bmatrix} \in \mathbb{R}^{n \times (p+1)} \qquad y = \begin{bmatrix} y_1 \\ y_2 \\ \vdots \\ y_n \end{bmatrix} \in \mathbb{R}^n$$

are the **data matrix** and the **response vector**.

Expanding the loss:

$$
\begin{aligned}
J(w; D) &= \alpha^\top \alpha = \|\alpha\|_2^2 \\
&= (Xw - y)^\top (Xw - y) = \|Xw - y\|_2^2 \\
&= (Xw)^\top(Xw) - (Xw)^\top y - y^\top(Xw) + y^\top y \\
&= w^\top X^\top X w - 2 y^\top X w + y^\top y \\
&= w^\top (X^\top X) w - (2 y^\top X) w + y^\top y
\end{aligned}
$$

### Vectorized Form of the Gradient

$$J(w; D) = \|Xw - y\|_2^2 = w^\top (X^\top X) w - (2 y^\top X) w + y^\top y$$

- The loss function $J(w; D)$ has the following **quadratic form**:

$$J(w; D) = w^\top U w - v^\top w + t$$

where $U = X^\top X$, $v = 2 X^\top y$, and $t = y^\top y$.

- This quadratic function in $w$ has gradient of the following form (see Exercise 4 in Recitation 1/2):

$$
\begin{aligned}
\nabla J(w; D) &= 2Uw - v \\
&= 2 X^\top X w - 2 X^\top y \\
&= 2 X^\top (Xw - y) \\
&\left( = 2 \sum_{i=1}^{n} \left( w^\top x^{(i)} - y_i \right) x^{(i)} \;\; \leftarrow \text{same expression derived earlier} \right)
\end{aligned}
$$

- This form of the gradient provides **more efficient evaluation** when implementing with numpy in Python (compared to Python loops).
- It also implies simple (linear) conditions for **zero gradient**:

$$\nabla J(w; D) = 2 X^\top X w - 2 X^\top y = 0 \quad \Longleftrightarrow \quad X^\top X w = X^\top y$$

- So, if the matrix $X^\top X$ is invertible, the gradient is zero in a **single point** in $\mathbb{R}^{p+1}$:

$$w^* = (X^\top X)^{-1} X^\top y$$

### Analytical Solution for LS Linear Regression

Assume we have the following labeled data:
- Data matrix $X \in \mathbb{R}^{n \times (p+1)}$
- Response vector $y \in \mathbb{R}$

Procedure:
1. Compute the $(p+1) \times (p+1)$ matrix $X^\top X$ (aka **feature covariance matrix**).
2. If $X^\top X$ is invertible, compute the $(p+1) \times n$ matrix:
   $$X^\dagger := (X^\top X)^{-1} X^\top \quad \text{(aka pseudoinverse matrix)}$$
3. The following weight vector **minimizes** $J(w; D)$:
   $$w^* = X^\dagger y$$

**Question 1: how do we know that this is a local minimum?**
- The loss function $J(w; D)$ is a **convex function** in $w$. For convex functions, **any** point $w^*$ with $\nabla f(w^*) = 0$ is a **global** (and hence local) **minimum**.

**Question 2: when is $X^\top X$ invertible?**
- When the columns of $X$ are **linearly independent**.
- Necessary condition: $n \ge p + 1$ (more samples than features).

### Gradient Descent vs. Analytical Solution

- **Gradient descent** applies to loss functions **other than squared error**.
- **Gradient descent** applies even when $X^\top X$ is **singular** (in which case there are many minimizers).
- **Gradient descent** is typically more efficient:
  - Computing the analytical solution takes $\sim O(np^2 + p^3)$
  - Each step in gradient descent takes $\sim O(np)$
  - Gradient descent is better parallelizable
- When $X^\top X$ is invertible, there is a **single local minimum**, and gradient descent will converge to it (if the learning rate is small).
- The **analytical solution** (aka *the pseudo-inverse method*) is useful for **analytics**. See advanced class: "Advanced stat. analysis and model-based learning".

---

## Correlation Analysis

### Pearson's Correlation Coefficient

In linear regression, useful features have a **"near-linear" relationship** with the label.

**Example:** prostate cancer risk factor (lpsa):

$$y \approx f_w(x) = w_0 + w_1 x_1 + w_2 x_2 + w_3 x_3 + w_4 x_4 + w_5 x_5 + w_6 x_6 + w_7 x_7$$

*Figure: a row of scatter plots of lpsa against each of the features — weight, age, lcavol, lbph, svi, lcp, gleason. Some features (e.g., lcavol) show a clear near-linear relationship with lpsa, others (e.g., svi, gleason) are discrete/less linear — illustrating that features differ in their linear affinity to the label.*

**Pearson's correlation coefficient** is a useful measure for **linear affinity**:

$$r := \frac{\sum_{i=1}^{n} (x_i - \bar{x})(y_i - \bar{y})}{\sqrt{\sum_{i=1}^{n} (x_i - \bar{x})^2} \sqrt{\sum_{i=1}^{n} (y_i - \bar{y})^2}} \qquad \text{where } \bar{x} := \frac{1}{n}\sum_{i=1}^{n} x_i \text{ and } \bar{y} := \frac{1}{n}\sum_{i=1}^{n} y_i$$

*Figure: a "strength of relationship" scale from $-1.00$ (perfect negative) through $-.75$ (very large), $-.50$ (large), $-.30$ (medium), $-.10$ (small), $0.0$ (zero), and symmetrically up to $+1.00$ (perfect positive), with five example scatter plots: (a) perfect negative relationship, (b) moderate negative relationship, (c) no relationship, (d) moderate positive relationship, (e) perfect positive relationship.*

### Limitations of Pearson's Correlation

Pearson's correlation coefficient **does not necessarily capture all types of relationships (dependencies)** between variables.

*Figure: grid of scatter plots with their $r$ values. Row 1: tilted elliptical clouds with $r = 1, 0.8, 0.4, 0, -0.4, -0.8, -1$ — $r$ tracks the strength/sign of the linear trend. Row 2: perfectly linear point sets of different slopes, all with $r = 1$ or $r = -1$ (the middle horizontal line has undefined/zero correlation) — $r$ does not measure slope, only linearity. Row 3: strong non-linear structured patterns (wave, rotated square, diamond, parabola, X shape, ring, four clusters), all with $r = 0$ — clear dependencies that Pearson's $r$ completely misses.*

---

## Polynomial Regression

Sometimes the label is not modeled well with a linear function of the features, but with a non-linear **low-degree polynomial**.

**Example:** *Figure: the same scattered data fit twice — a degree-1 fit $f(x) = w_0 + w_1 x$ (a line that misses the curved trend) vs. a degree-2 fit $f(x) = w_0 + w_1 x + w_2 x^2$ (a parabola that follows the data much better).*

- We would like to solve the curve-fitting problem with $F = \{ f \mid f \text{ is a } d\text{-degree polynomial} \}$ for a given value of $d > 1$.
- Can we do this using the algorithm(s) we saw for linear regression? **Yes** — see below.

### Polynomial Regression via Linear Regression

Consider the simple case of a **single feature**:

$$D = \{(x_i, y_i)\}_{i=1}^{n} \qquad (x_i \in \mathbb{R})$$

(the technique shown here generalizes to higher dimensions)

- We create a **separate feature for each power of $x$**:

$$t_j^{(i)} = x_i^j \quad \text{for } j = 0, 1, \dots, k$$

$$X = \begin{bmatrix} 1 & x_1 & x_1^2 & \cdots & x_1^k \\ 1 & x_2 & x_2^2 & \cdots & x_2^k \\ \vdots & \vdots & & \ddots & \vdots \\ 1 & x_n & x_n^2 & \cdots & x_n^k \end{bmatrix} = \begin{bmatrix} 1 & t_1^{(1)} & t_2^{(1)} & \cdots & t_k^{(1)} \\ 1 & t_1^{(2)} & t_2^{(2)} & \cdots & t_k^{(2)} \\ \vdots & \vdots & & \ddots & \vdots \\ 1 & t_1^{(n)} & t_2^{(n)} & \cdots & t_k^{(n)} \end{bmatrix}$$

- The prediction function:

$$f(x) = w_0 + w_1 x + \cdots + w_k x^k = w_0 + w_1 t_1 + \cdots + w_k t_k$$

- We use **gradient descent** (or the pseudo-inverse method) to solve LS linear regression on the **expanded feature matrix**.

### Polynomial Regression – Example

*Figure: "Polynomial Regression Fits" — the same dataset fit with polynomials of degree 1, 2, 3, and 4. Degree 1 (a straight line) fits poorly; degrees 2 and 3 capture the curved hump in the data; degree 4 follows the data even more closely (with an extra wiggle near the edge). Illustrates that increasing the polynomial degree lets the model fit non-linear trends.*

### Polynomial Regression in Higher Dimensions

Consider the general case of **multiple features**:

$$D = \{(x^{(i)}, y_i)\}_{i=1}^{n} \qquad (x^{(i)} \in \mathbb{R}^p)$$

- We create new feature vectors $\{t^{(i)}\}_{i=1}^{n}$, where each entry in $t^{(i)}$ is a **monomial of degree $\le k$** of entries of $x^{(i)}$.
  - Examples of monomials of degree 3 of $x \in \mathbb{R}^3$:
    - $x_2^3$
    - $x_1 x_2 x_3$
    - $x_1 x_3^2$
  - Each vector $t^{(i)}$ consists of $\binom{p+k}{p}$ "monomial features".
- We use **gradient descent** (or the pseudo-inverse method) to solve LS linear regression on the expanded feature matrix.

---

## Summary – Linear Regression

- In linear regression we learn a function of the form $f_w(x) = w^\top x$.
- Least-squares linear regression attempts to minimize the loss function:

$$J(w; D) := \sum_{i=1}^{n} \left( f_w(x^{(i)}) - y_i \right)^2 = \sum_{i=1}^{n} \left( w^\top x^{(i)} - y_i \right)^2$$

- Use **gradient descent** or **pseudo-inverse** to find the optimal parameter vector $w \in \mathbb{R}^{p+1}$.
- **Pearson's correlation coefficient** measures the strength of the **linear relationship** between two variables.
- There could be **non-linear** relationships between variables.
- Linear regression may seem naïve but is generally very **useful**.
- Techniques generalize to find non-linear polynomial relationships.

---

# Performance Evaluation I

> Source: `Lectures/ML02_ModelEvaluation.pdf` — CS3141: Machine Learning from Data (2026), Prof. Ilan Gronau & Dr. Alon Kipnis. Topics: empirical risk, generalization and overfitting, testing, validation, and cross validation.

## Overview

- Empirical risk
- Train/Test split and overfitting
- Validation data and cross validation
- Pruning decision trees using validation data

*(The pruning-with-validation-data bullet appears in the deck's overview slides; the slides in this deck cover the first three topics.)*

## Machine Learning Framework

- **Training data**: a table of $n$ instances/samples, each with $p$ features. The $i$-th sample is $x^{(i)}$, its $j$-th feature is $x_j^{(i)}$, and its label is $y_i$.
- **Training/Learning** takes the training data (together with **hyperparameters**) and produces a **Model / Predictor**.
- At prediction time, a **test sample** $x$ is fed to the model, which outputs a **predicted label** $\hat{y}$.

**Objective:** use training data to learn a model/predictor that will have minimal expected prediction error on "unseen" data.

*Figure: a pipeline diagram — the training-data matrix ($n \times p$ features + label column) and hyperparameters flow into a Training/Learning arrow, producing a Model/Predictor box; a test sample $x$ enters the model, which outputs the predicted label $\hat{y}$.*

## Loss and Empirical Risk

- A **loss function** $L(y, \hat{y}) \geq 0$ measures the prediction error on a **single sample** as the difference between the true label ($y$) and the predicted one ($\hat{y}$).
- The **risk** of a given predictor is its **expected error** (in terms of a given loss function) on unseen data.
- The risk of a given predictor is often approximated using the **empirical risk** (or error rate) on a given (test) dataset.

**In linear regression:**

- For loss, we use the **square error**: $L(y, \hat{y}) := (y - \hat{y})^2$
- Prediction of a linear model $\hat{y}_w$: $\hat{y}_w(x) = w^\top x$
- The empirical risk of $\hat{y}_w$ on dataset $D$:

$$R(\hat{y}_w; D) = \frac{1}{|D|} \sum_{(x,y) \in D} L(y, \hat{y}_w(x)) = \frac{1}{|D|} \sum_{(x,y) \in D} (y - w^\top x)^2$$

## Empirical Risk Minimization

Model fitting (or training) is typically done by the principle of **Empirical Risk Minimization (ERM)**, where we select the predictor that minimizes the empirical risk on a given dataset.

**In linear regression:**

- The empirical risk of $\hat{y}_w$ on dataset $D$:

$$R(\hat{y}_w; D) = \frac{1}{|D|} \sum_{(x,y) \in D} (y - w^\top x)^2$$

- In an ERM approach, we look for

$$w^* = \operatorname{argmin}_w R(\hat{y}_w; D)$$

**Question:** Is it always a good strategy to use ERM on our training data?

## Generalization Error

We distinguish between two types of errors:

- **Training error** measures the risk of a predictor on the training data (aka *approximation error*).
- **Generalization error** measures the risk of a predictor on new data (aka *out-of-sample error*).

Key points:

- Generalization is central for the effectiveness of machine learning.
- A predictor that performs well on training data doesn't necessarily perform well on unseen data.

**Problem:** How can we approximate the generalization error with available data?

## Train/Test Split and Overfitting

### Train/Test Split

**Problem:** How can we approximate the generalization error with available data?

**Solution:** We hide part of the data during training and use it for testing.

1. **Step 1:** Split available data to train/test sets:
   $$D = D_{\text{train}} \cup D_{\text{test}} \quad \text{s.t.} \quad D_{\text{train}} \cap D_{\text{test}} = \emptyset$$
2. **Step 2:** Train a predictor using $D_{\text{train}}$, e.g., $\hat{y}^* = \operatorname{argmin}_{\hat{y}} R(\hat{y}; D_{\text{train}})$
3. **Step 3:** Approximate the generalization error using $R_{\text{test}} := R(\hat{y}^*; D_{\text{test}})$

**Remarks:**

- We sometimes call $D_{\text{train}}$ the **proper train set** to distinguish it from $D$.
- The test set, $D_{\text{test}}$, should **not** be used in any step of training.

*Figure: pipeline diagram — Data $D$ goes through a Train/Test split into $D_{\text{train}}$ and $D_{\text{test}}$; the predictor $\hat{y}$ is trained by minimizing $R_{\text{train}}$ and then evaluated using $R_{\text{test}}$.*

### Example: Polynomial Regression

- **Data:** $D = \{(x_i, y_i)\}_{i=1}^{n}$ where $x_i, y_i \in \mathbb{R}$ (one feature).
- **Objective:** given $k \geq 1$, compute a $k$-degree polynomial that best-fits the data:
  $$\hat{y}_w(x) = w_0 + w_1 x + \dots + w_k x^k$$
  and estimate its generalization error.
- **Solution:**
  - Split available data: $D = D_{\text{train}} \cup D_{\text{test}}$ s.t. $D_{\text{train}} \cap D_{\text{test}} = \emptyset$
  - Use $D_{\text{train}}$ to find the $k$-degree polynomial ($\hat{y}_w$) that minimizes $R_{\text{train}}$
  - Use $D_{\text{test}}$ to compute $R_{\text{test}}$ for $\hat{y}_w$; this approximates the generalization error of $\hat{y}_w$

**Worked run — finding the best-fit polynomial with degrees $k = 1, 2, 3, 6, 8, 10$:**

Train error (risk) $R_{\text{train}} = R(\hat{y}^*; D_{\text{train}})$:

| Degree $k$ | 1 | 2 | 3 | 6 | 8 | 10 |
|---|---|---|---|---|---|---|
| Train MSE | 0.2 | 0.18 | 0.04 | 0.04 | 0.04 | 0.04 |

*Figure: six scatter plots of the train data with the fitted degree-$k$ curve overlaid; the degree-1 line underfits, degree-2 is a shallow curve, and from degree 3 onward the curve tracks the wave-shaped data closely.*

Test error (risk) $R_{\text{test}} = R(\hat{y}^*; D_{\text{test}})$:

| Degree $k$ | 1 | 2 | 3 | 6 | 8 | 10 |
|---|---|---|---|---|---|---|
| Test MSE | 0.41 | 0.27 | 0.08 | 0.07 | 0.1 | 0.2 |

*Figure: the same six fits shown together with held-out test points; low-degree fits miss both train and test points, mid degrees fit both well, and high degrees (8, 10) wiggle to chase train points, hurting test error.*

**Train and test error (risk) as a function of polynomial degree ($k$):**

*Figure: a plot of empirical risk (MSE) vs polynomial degree, with the train-error curve decreasing monotonically toward a low plateau while the test-error curve drops until about degree 3–7 and then rises again for higher degrees (a U-shape).*

- Training error is **guaranteed to decrease** with $k$ (why is this?).
- However, the generalization (test) error does **not**.

### Overfitting

- A predictor that performs well on training data doesn't necessarily perform well on unseen data.
- **Overfitting** occurs when the predictor fits the training data "too closely" and as a result it performs poorly on unseen data.
- This typically occurs when the **model complexity** is "too high" compared to the size of the train data (e.g., the polynomial degree in polynomial regression, the number of features).

*Figure: empirical risk (log scale) vs model "complexity" (low → high) for past data (train) and new data (test); the train curve keeps dropping while the test curve flattens and then rises. Regions are labeled along the complexity axis: "no overfitting" (low complexity), "mild overfitting" (middle), "severe" (high complexity).*

**Question:** How can we find the "right level" of model complexity?

## Validation Data and Cross Validation

### Train/Test Split Revisited

Can we use the Train/Test approach to find the polynomial degree $k^*$ that best fits the data (Train+Test)?

For $k = 1 .. k_{\max}$:

- Use $D_{\text{train}}$ to find the $k$-degree polynomial ($\hat{y}_k$) that minimizes $R_{\text{train}}$
- Use $D_{\text{test}}$ to compute $R_{\text{test}}(\hat{y}_k)$

Pick $k^*$ that minimizes $R_{\text{test}}(\hat{y}_k)$.

**Problem:** because we used $D_{\text{test}}$ when selecting $k^*$, then $R_{\text{test}}(\hat{y}_{k^*})$ is now **not a reliable estimate** of the generalization error — the selection step made the test set **part of training!**

*Figure: diagram where Data $D$ is split into $D_{\text{train}}$/$D_{\text{test}}$; predictors $\hat{y}_1, \hat{y}_2, \dots, \hat{y}_{k_{\max}}$ are each trained on $D_{\text{train}}$, and $k^* = \operatorname{argmin}_k R(\hat{y}_k; D_{\text{test}})$ selects the final predictor $\hat{y}_{k^*}$ — with the selection step flagged as "Part of training!!".*

### Train/Validation/Test Split

- **Validation data** ($D_{\text{val}}$) is held-out when fitting models but used to **select among different trained predictors/models**.
- **Test data** ($D_{\text{test}}$) is held out in **all** steps of training/selecting the final predictor and is used for **estimating its generalization error**.

Procedure:

1. **Step 1:** Split available data to three disjoint subsets: $D_{\text{train}} \cup D_{\text{val}} \cup D_{\text{test}} = D$
2. **Step 2:** Iterate over values of hyperparameter(s) (e.g., poly degree) and for each one use $D_{\text{train}}$ to train a predictor by minimizing $R(\hat{y}; D_{\text{train}})$
3. **Step 3:** Use $D_{\text{val}}$ to evaluate each predictor obtained in step 2 and select the one that minimizes the validation risk: $\hat{y}^* = \operatorname{argmin} R(\hat{y}; D_{\text{val}})$
4. **Step 4:** Use $D_{\text{test}}$ to approximate the generalization error by $R(\hat{y}^*; D_{\text{test}})$

Roles of the three sets:

- $D_{\text{train}}$ is used to **fit** models/predictors.
- $D_{\text{val}}$ is used to **select values for hyperparameters** (e.g., poly degree).
- $D_{\text{test}}$ is used to **assess generalization error**.

*Figure: diagram — Data $D$ is split into Train/Validation/Test; each hyperparameter value $k = 1 .. k_{\max}$ yields a trained predictor $\hat{y}_k$; the validation set selects $k^*$ as the minimizer of validation risk, giving predictor $\hat{y}_{k^*}$; the test set then gives Gen. err. $\approx R(\hat{y}_{k^*}; D_{\text{test}})$.*

### Cross Validation

- We wish to use $D_{\text{train}} \cup D_{\text{val}}$ to compute a predictor $\hat{y}^*$ that would produce a small generalization error (estimated using $D_{\text{test}}$).
- **Problem:** $\hat{y}^*$ depends on the way we choose to split $D_{\text{train}} \cup D_{\text{val}}$.
- To make this more robust, in **cross validation** we consider $m$ (random) Train/Validation splits.
- Use the **average validation risk** $R\big(\hat{y}_k^{(j)}; D_{\text{val}}^{(j)}\big)$ to assess the error associated with a given value of the model hyperparameter ($k$):

$$k^* = \arg\min_k \frac{1}{m} \sum_{j=1}^{m} R\big(\hat{y}_k^{(j)}; D_{\text{val}}^{(j)}\big)$$

*Figure: $m$ horizontal bars (Split 1, Split 2, …, Split $m$), each partitioned into Train and Val portions in different positions; each split $j$ yields a validation risk $R(\hat{y}_k^{(j)}; D_{\text{val}}^{(j)})$.*

**$m$-fold cross validation** (common approach for CV):

- Split off the test set and divide the remaining data into $m$ (nearly) equal disjoint subsets.
- Define $m$ Train/Validation splits where in each one, one of the $m$ subsets is defined as the **validation set** and the remaining $m-1$ subsets make up the **training set**.
- The number of folds ($m$) is typically set to **5 or 10**.

*Figure: Data $D$ is first split into Train+Val and Test $D_{\text{test}}$; the Train+Val block is then partitioned into $m$ stripes, and in Fold 1 the last stripe is Val, in Fold 2 another stripe is Val, …, in Fold $m$ the first stripe is Val — each fold using the remaining stripes as Train.*

### Cross Validation for Polynomial Regression

**Example: fitting a polynomial using $m$-fold cross validation**

1. Split data: $D_{\text{train+val}} \cup D_{\text{test}} = D$
2. Partition $D_{\text{train+val}}$ into $m$ nearly equal subsets (folds)
3. For polynomial degree $k = 1 .. k_{\max}$:
   - a. For fold $j = 1 .. m$:
     - Use $D_{\text{train}}^{(j)}$ (all folds other than the $j$-th) to fit a $k$-degree polynomial:
       $$\hat{y}_k^{(j)} = \operatorname{argmin}_{w \in \mathbb{R}^{k+1}} R\big(\hat{y}_w; D_{\text{train}}^{(j)}\big)$$
     - Use $D_{\text{val}}^{(j)}$ (the $j$-th fold) to compute the validation error $R\big(\hat{y}_k^{(j)}; D_{\text{val}}^{(j)}\big)$
   - b. Calculate the **cross-validation (CV) risk** for a $k$-degree polynomial as
     $$R_{\text{CV}}(k; D_{\text{train+val}}) = \frac{1}{m} \sum_{j=1}^{m} R\big(\hat{y}_k^{(j)}; D_{\text{val}}^{(j)}\big)$$
4. Pick degree $k^*$ that minimizes $R_{\text{CV}}(k; D_{\text{train+val}})$
5. Use $D_{\text{train+val}}$ to fit a $k^*$-degree polynomial (minimize $R(\hat{y}_{k^*}; D_{\text{train+val}})$) and use $D_{\text{test}}$ to estimate its generalization error: $R(\hat{y}_{k^*}; D_{\text{test}})$

### Cross Validation for Poly. Regression — Execution Example

Fitting a 4-degree polynomial to $D_{\text{train+val}}$ with $m = 5$ folds gives per-fold validation MSEs of $0.1,\ 0.04,\ 0.02,\ 0.03,\ 0.07$, so the CV error is:

$$R_{\text{CV}}(k = 4;\ D_{\text{train+val}}) = \frac{1}{5}\left(0.1 + 0.04 + 0.02 + 0.03 + 0.07\right) \approx 0.052$$

*Figure: five scatter plots (Fold 1–5, $k=4$) showing train points and the held-out validation points of each fold with their MSEs (0.1, 0.04, 0.02, 0.03, 0.07); below, a plot of Mean Squared Error vs polynomial degree comparing the CV-error curve with the test-error curve — both are U-shaped, and a dashed vertical line marks the optimal CV degree at $k = 4$.*

## Summary

- **Generalization** is central in machine learning, and we should always consider the possibility of **overfitting**.
- Generalization error is estimated using **test data** that has not been used in any step of the training process.
- **Validation data** can be used to tune model hyperparameters and control complexity:
  - Polynomial regression: set degree of polynomial.
  - K-NN: set the size of the neighborhood ($K$).
- Hyperparameter tuning is typically done using **$m$-fold cross validation**.
- These concepts are also central in **classification** tasks.

*(after Pessach)*
