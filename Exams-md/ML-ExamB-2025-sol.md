# Machine Learning from Data — Exam B (Spring 2025) — with Solutions

**Reichman University**, The Efi Arazi School of Computer Science
**Lecturers:** Prof. Ilan Gronau, Dr. Alon Kipnis · **Time limit:** 3 hours
**Instructions:** Answer 4 out of 5 questions (25 points each). Only the attached formula sheet, a calculator, and a dictionary may be used. Prove or explain all your answers.

---

## Question 1: Linear Regression (25 points)

This question considers **ridge regression**, a variant of linear regression that prioritizes parameter vectors with small $L_2$ norm (excluding the bias term $\theta_0$). This property is achieved by minimizing the following loss function on data represented by a data matrix $X$ and a target vector $y$:

$$J_\lambda(\theta) := J_\lambda(\theta; X, y) := \|X\theta - y\|^2 + \lambda(\|\theta\|^2 - \theta_0^2) = \sum_{i=1}^{n}\left(\theta^\top x^{(i)} - y^{(i)}\right)^2 + \lambda(\theta_1^2 + \dots + \theta_p^2)$$

where $\theta = (\theta_0, \dots, \theta_p)$ is the parameter vector and $\lambda \ge 0$ is a hyperparameter controlling the influence of the added $L_2$ term.

Items 1–4 consider the following training data:

| Index | $x_1$ | $x_2$ | $y$ |
|-------|-------|-------|-----|
| 1     | 1     | 2     | 2   |
| 2     | 2     | 0     | 0   |
| 3     | 3     | 1     | 4   |
| 4     | 0     | −1    | −1  |

### Item 1 (3 pts)

Write down the data matrix $X$ and the target vector $y$ for this data, such that $J_\lambda(\theta) = \|X\theta - y\|^2 + \lambda(\|\theta\|^2 - \theta_0^2)$.

**Solution:**

$$X = \begin{bmatrix} 1 & 1 & 2 \\ 1 & 2 & 0 \\ 1 & 3 & 1 \\ 1 & 0 & -1 \end{bmatrix} \qquad y = \begin{bmatrix} 2 \\ 0 \\ 4 \\ -1 \end{bmatrix}$$

### Item 2 (7 pts)

There is a matrix $X'$ and a vector $y'$ that allow us to simplify the loss expression as: $J_\lambda(\theta) = \|X'\theta - y'\|^2$. The entries of $X'$ and $y'$ depend on the data and the value of $\lambda$. Write down $X'$ and $y'$ as a function of $\lambda$.

**Solution:** We re-express the loss so that the $L_2$ term has a form similar to the error terms in the loss:

$$\begin{aligned}
J_\lambda(\theta; D) &= \|X\theta - y\|^2 + \lambda(\|\theta\|^2 - \theta_0^2) \\
&= \sum_{i=1}^{4}\left(\theta^\top x^{(i)} - y^{(i)}\right)^2 + \lambda(\theta_1^2 + \theta_2^2) \\
&= \sum_{i=1}^{4}\left(\theta^\top x^{(i)} - y^{(i)}\right)^2 + \left(\theta_1\sqrt{\lambda} - 0\right)^2 + \left(\theta_2\sqrt{\lambda} - 0\right)^2
\end{aligned}$$

So we obtain $J_\lambda(\theta; D) = \|X'\theta - y'\|^2$ by:

- In $y'$ we add two zero entries to $y$ ($y'^{(5)} = y'^{(6)} = 0$).
- In $X'$ we add two rows to $X$, $x'^{(5)}$ and $x'^{(6)}$, such that $\theta^\top x'^{(5)} = \theta_1\sqrt{\lambda}$ and $\theta^\top x'^{(6)} = \theta_2\sqrt{\lambda}$. This is achieved by $x'^{(5)} = [\,0\ \sqrt{\lambda}\ 0\,]$ and $x'^{(6)} = [\,0\ 0\ \sqrt{\lambda}\,]$.

$$y' = \begin{bmatrix} 2 \\ 0 \\ 4 \\ -1 \\ 0 \\ 0 \end{bmatrix}
\qquad\text{and}\qquad
X' = \begin{bmatrix} 1 & 1 & 2 \\ 1 & 2 & 0 \\ 1 & 3 & 1 \\ 1 & 0 & -1 \\ 0 & \sqrt{\lambda} & 0 \\ 0 & 0 & \sqrt{\lambda} \end{bmatrix}$$

(There are other ways to obtain this result — e.g., guess $X', y'$ and show that $J_\lambda(\theta) = \|X'\theta - y'\|^2$; the bottom line is that this is an algebraic identity.)

### Item 3 (4 pts)

We wish to **analytically** find the parameter vector $\theta^*$ that minimizes $J_\lambda(\theta)$ for a given value of $\lambda$. Is this possible? Explain.

**Solution:** Yes. It is possible to get an analytical solution because $J_\lambda(\theta; X, y) = J(\theta; X', y')$, where $J$ is the sum-of-squared-error loss of standard linear regression. So by applying the pseudoinverse method on $X', y'$ we obtain the optimal solution:

$$\theta^* = (X'^\top X')^{-1} X'^\top y'$$

### Item 4 (5 pts)

Now assume $\lambda = 1$. We wish to use gradient descent to find $\theta^*$ minimizing $J_{\lambda=1}(\theta)$, starting from $\theta = (0,0,0)$ and applying one iteration with learning rate $\eta = 0.1$. Compute the updated parameter values; describe your computations and give the numeric values.

**Solution:** Since $J_\lambda(\theta)$ can be written as a standard squared error with data matrix $X'$ and response vector $y'$, we use the gradient formula from class:

$$\nabla J_\lambda(\theta) = 2X'^\top(X'\theta - y')$$

Plugging in $\theta = (0,0,0)$:

$$\nabla J_\lambda(0,0,0) = 2X'^\top(X'(0,0,0) - y') = -2X'^\top y'
= -2\begin{bmatrix} 1 & 1 & 1 & 1 & 0 & 0 \\ 1 & 2 & 3 & 0 & \sqrt{\lambda} & 0 \\ 2 & 0 & 1 & -1 & 0 & \sqrt{\lambda} \end{bmatrix}
\begin{bmatrix} 2 \\ 0 \\ 4 \\ -1 \\ 0 \\ 0 \end{bmatrix}
= -2\begin{bmatrix} 2 + 0 + 4 - 1 \\ 2 + 0 + 12 - 0 \\ 4 + 0 + 4 + 1 \end{bmatrix}
= (-10, -28, -18)$$

So the updated parameter vector is:

$$\theta \leftarrow (0,0,0) - \eta\,\nabla J_\lambda(0,0,0) = (0,0,0) - 0.1\cdot(-10,-28,-18) = (\mathbf{1},\ \mathbf{2.8},\ \mathbf{1.8})$$

### Item 5 (6 pts)

The following code is intended to implement gradient descent for minimizing $J_\lambda(\theta)$. Complete the missing parts by filling the blocks labeled 1–5.

```python
import numpy as np                                                  # 1

def get_ridge_grad(theta, X, y, lam):                               # 3
    ...                                                             # 4

def ridge_regression_gd(X, y, eta, num_steps, lam, eps=1e-6):       # 6
    # Add bias column                                               # 7
    X_with_bias = np.concatenate((np.ones((__(1)__, 1)), X), axis=1)  # 8

    # Initialize parameters                                         # 10
    theta = np.zeros(X_with_bias.shape[1])                          # 11

    for step in range(num_steps):                                   # 13
        # Compute prediction                                        # 14
        y_hat = __(2)__                                             # 15
        # Compute gradient with ridge penalty:                      # 16
        grad = get_ridge_grad(theta, X, y, lam)                     # 17
        # Update parameters:                                        # 18
        theta = __(3)__                                             # 19
        # Check for convergence:                                    # 20
        if __(4)__:                                                 # 21
            break                                                   # 22

    # Compute training error -- sum of square errors                # 24
    train_risk = np.mean(__(5)__)                                   # 25
    return theta, train_risk                                        # 26
```

**Solution:**

1. `X.shape[0]`
2. `X_with_bias @ theta`
3. `theta - eta * grad`
4. `np.linalg.norm(grad) < eps`
5. `(y_hat - y) ** 2`

---

## Question 2: Decision Trees (25 points)

Items 1–4 consider the following training data with four binary attributes $X_1, X_2, X_3, X_4$ and a binary class label $Y \in \{+,-\}$:

| $X_1$ | $X_2$ | $X_3$ | $X_4$ | $y$ |
|-------|-------|-------|-------|-----|
| 0 | 0 | 0 | 0 | − |
| 0 | 0 | 1 | 0 | + |
| 0 | 1 | 0 | 1 | + |
| 0 | 1 | 0 | 0 | − |
| 1 | 0 | 0 | 1 | + |
| 1 | 0 | 0 | 0 | − |
| 1 | 1 | 0 | 0 | − |
| 1 | 1 | 1 | 0 | + |

### Item 1 (3 pts)

Calculate the Gini impurity for the entire dataset. Recall that the Gini impurity of a binary distribution with parameter $p$ is $\varphi_{Gini}(p) = 1 - p^2 - (1-p)^2$.

**Solution:** The training data has 4 positive and 4 negative samples, so $p = \frac{1}{2}$ and

$$\varphi_{Gini}\left(\tfrac{1}{2}\right) = 1 - \left(\tfrac{1}{2}\right)^2 - \left(\tfrac{1}{2}\right)^2 = \frac{1}{2}$$

### Item 2 (5 pts)

Calculate the goodness of fit (impurity reduction) when splitting the dataset with attributes $X_1$ and $X_4$ (separate computation for each feature). Use Gini impurity and show all intermediate calculations.

**Solution:**

For $X_1$: $|S_{X_1=1}| = |S_{X_1=0}| = 4$. The class proportions of $S_{X_1=1}$ are $\left(\frac{2}{4},\frac{2}{4}\right) = \left(\frac{1}{2},\frac{1}{2}\right)$, and the same for $S_{X_1=0}$. This implies $\varphi_{Gini}(S_{X_1=1}) = \varphi_{Gini}(S_{X_1=0}) = \varphi_{Gini}\left(\frac{1}{2}\right) = \frac{1}{2}$, so:

$$\Delta\varphi(S, X_1) = \varphi(S) - \frac{|S_{X_1=1}|}{|S|}\varphi(S_{X_1=1}) - \frac{|S_{X_1=0}|}{|S|}\varphi(S_{X_1=0}) = \frac{1}{2} - \frac{4}{8}\cdot\frac{1}{2} - \frac{4}{8}\cdot\frac{1}{2} = \mathbf{0}$$

For $X_4$: $|S_{X_4=1}| = 2$, $|S_{X_4=0}| = 6$. The class proportions of $S_{X_4=1}$ are $(0, 1)$, so $\varphi_{Gini}(S_{X_4=1}) = 1 - 0 - 1^2 = 0$. The class proportions of $S_{X_4=0}$ are $\left(\frac{4}{6},\frac{2}{6}\right) = \left(\frac{2}{3},\frac{1}{3}\right)$, so $\varphi_{Gini}(S_{X_4=0}) = 1 - \left(\frac{2}{3}\right)^2 - \left(\frac{1}{3}\right)^2 = \frac{4}{9}$. So:

$$\Delta\varphi(S, X_4) = \frac{1}{2} - \frac{2}{8}\cdot 0 - \frac{6}{8}\cdot\frac{4}{9} = \frac{1}{2} - \frac{1}{3} = \mathbf{\frac{1}{6}}$$

### Item 3 (5 pts)

Construct a decision tree of minimum depth that achieves zero training error on this dataset. Draw the tree structure and specify the splitting criteria at each node. (Full credit only for a tree with minimal depth; no need to prove minimality.)

**Solution:** A training sample is positive (+) iff $X_4 = 1$ **or** $X_3 = 1$. This means the training data can be accurately classified using only these two features, in one of the following two depth-2 trees (left branch = feature value 0, right branch = feature value 1):

```
        X3?                          X4?
       /    \                       /    \
     X4?     +                    X3?     +
    /   \                        /   \
   −     +                      −     +
```

Since no single feature splits the training data into two pure leaves, there is no depth-1 tree with perfect accuracy.

### Item 4 (2 pts)

Use the tree constructed in Item 3 to classify the test instance $x = (0,1,0,0)$.

**Solution:** In both trees above, the test instance $x = (0,1,0,0)$ is classified as **negative (−)**.

### Item 5 (5 pts)

Assume a general binary-classification scenario, where $p$ is the proportion of positive samples in some decision node. Prove that we are guaranteed to have $\varphi_{Gini}(p) \le \frac{1}{2}$.

**Solution:** The Gini impurity function is $\varphi_{Gini}(p) = 1 - p^2 - (1-p)^2$. Its first derivative is:

$$\varphi'_{Gini}(p) = -2p + 2(1-p) = 2 - 4p$$

Its second derivative is $\varphi''_{Gini}(p) = -4$. Because the second derivative is negative, the function is concave and the point where its first derivative is 0 is its global maximum. This is obtained at $p = \frac{1}{2}$, so:

$$\varphi_{Gini}(p) \le \varphi_{Gini}\left(\tfrac{1}{2}\right) = 1 - \left(\tfrac{1}{2}\right)^2 - \left(1 - \tfrac{1}{2}\right)^2 = 1 - \tfrac{1}{4} - \tfrac{1}{4} = \frac{1}{2}$$

### Item 6 (5 pts)

Consider a decision node associated with $n_+$ positive samples and $n_-$ negative samples ($n = n_+ + n_-$). Prove that if the node is split into two child nodes that have identical proportions of positive samples (identical between the two children), then the impurity reduction of this split is zero — regardless of the impurity measure used.

**Solution:** Denote the sample sets of the two children by $S_1$ and $S_2$, and let $n_+^{(v)}, n_-^{(v)}$ be the numbers of positive and negative samples in $S_v$ (for $v = 1,2$). Since the two children have identical class proportions:

$$\frac{n_+^{(2)}}{n_+^{(2)} + n_-^{(2)}} = \frac{n_+^{(1)}}{n_+^{(1)} + n_-^{(1)}} =: p$$

This implies $n_+^{(1)} = p\,(n_+^{(1)} + n_-^{(1)})$ and $n_+^{(2)} = p\,(n_+^{(2)} + n_-^{(2)})$. So the class proportion in the parent node is:

$$\frac{n_+}{n_+ + n_-} = \frac{n_+^{(1)} + n_+^{(2)}}{n_+^{(1)} + n_-^{(1)} + n_+^{(2)} + n_-^{(2)}} = \frac{p\,(n_+^{(1)} + n_-^{(1)} + n_+^{(2)} + n_-^{(2)})}{n_+^{(1)} + n_-^{(1)} + n_+^{(2)} + n_-^{(2)}} = p$$

Because impurity (Gini, entropy, or other) depends only on class proportions, $\varphi(S) = \varphi(S_1) = \varphi(S_2) = \varphi(p)$. So:

$$\Delta\varphi(S, A) = \varphi(S) - \frac{n^{(1)}}{n}\varphi(S_1) - \frac{n^{(2)}}{n}\varphi(S_2) = \varphi(p)\left(1 - \frac{n^{(1)} + n^{(2)}}{n}\right) = (1-1)\,\varphi(p) = 0$$

---

## Question 3: Linear Classification (25 points)

A trained logistic regression classifier with weight vector $w \in \mathbb{R}^{p+1}$ produces the following output for $n = 6$ test samples (assume $x_0^{(i)} = 1$):

| $i$ | True label | $w^\top x^{(i)}$ |
|-----|-----------|------------------|
| 1 | 1 | 1.4  |
| 2 | 0 | −0.8 |
| 3 | 1 | 0.8  |
| 4 | 0 | −1.6 |
| 5 | 1 | 0.4  |
| 6 | 0 | −0.4 |

### Item 1 (2 pts)

Determine the predicted label for each of the six test samples.

**Solution:** In logistic regression we predict "1" if $\sigma(w^\top x^{(i)}) > \frac{1}{2} \Leftrightarrow w^\top x^{(i)} > 0$, and zero otherwise. Therefore samples 1, 3, 5 are predicted "1" and samples 2, 4, 6 are predicted "0".

### Item 2 (3 pts)

Is this test set linearly separable? Select one — **Necessarily separable | Necessarily inseparable | Insufficient information** — and briefly explain.

**Solution:** The dataset is **necessarily separable**, because $\{x \in \mathbb{R}^{p+1} : w^\top x = 0\}$ is a separating hyperplane.

---

We now extend the test set by adding the following two samples:

| $i$ | True label | $w^\top x^{(i)}$ |
|-----|-----------|------------------|
| 7 | 1 | 1.1 |
| 8 | 0 | 0.2 |

### Item 3 (5 pts)

Is there a linear classifier that achieves $\text{TPR} = 1$ and $\text{FPR} = 0$ on the extended test set ($n = 8$)? Explain. **Reminder:** $\text{TPR} = \frac{TP}{TP+FN}$, $\text{FPR} = \frac{FP}{FP+TN}$.

**Solution:** Yes. The linear classifier with weights $w'$ where $w'_0 = w_0 - 0.3$ and $w'_j = w_j$ for $j = 1, \dots, p$ satisfies $w'^\top x^{(i)} > 0 \Leftrightarrow y^{(i)} = 1$. This means this classifier attains $\text{FPR} = 0$ and $\text{TPR} = 1$.

---

We extend the test set again by adding the following sample:

| $i$ | True label | $w^\top x^{(i)}$ |
|-----|-----------|------------------|
| 9 | 0 | 0.5 |

### Item 4 (5 pts)

Is the extended test set ($n = 9$) linearly separable? Select one — **Necessarily separable | Necessarily inseparable | Insufficient information** — and briefly explain.

**Solution:** **Insufficient information.** The new dataset is not necessarily linearly separable: it is certainly not separated by the given classifier, or by adjusting $w_0$ as in Item 3. However, there may be another linear classifier that separates the data.

---

Items 5–6 refer to a two-dimensional dataset. *Figure: a scatter plot where a small cluster of negative (unfilled) points sits near the origin, surrounded by a ring of positive (filled) points at a radius of roughly 1–2 around it — a circular, non-linearly-separable pattern.*

### Item 5 (5 pts)

Propose a mapping function $\varphi(x_1, x_2)$ that would make this dataset linearly separable in the transformed feature space. Write an explicit expression for the mapping.

**Solution:** The circle defined by $x_1^2 + x_2^2 - r^2$ for $r \approx \frac{1}{2}$ separates the positive and negative points. So the mapping $\varphi(x_1, x_2) = (1,\ x_1^2 + x_2^2)$ guarantees linear separability in the transformed feature space. This specific mapping has two transformed features, but typically we would use the more general quadratic variety:

$$\varphi(x_1, x_2) = (1,\ x_1,\ x_2,\ x_1^2,\ x_2^2,\ x_1 x_2)$$

### Item 6 (5 pts)

Propose a kernel function $K(u,v): \mathbb{R}^2 \times \mathbb{R}^2 \to \mathbb{R}$ that will guarantee convergence of the dual perceptron algorithm when applied with this kernel on the dataset in the figure. Clearly define the kernel and explain why it guarantees convergence.

**Solution:** The quadratic variety $\varphi(x_1,x_2)$ affords the kernel $K(u,v) = (1 + u^\top v)^2$. To establish this we show that $K(u,v) = \varphi(u)^\top\varphi(v)$:

$$K(u,v) = (1 + u^\top v)^2 = (1 + u_1 v_1 + u_2 v_2)^2 = 1 + u_1^2 v_1^2 + u_2^2 v_2^2 + 2u_1 v_1 + 2u_2 v_2 + 2u_1 v_1 u_2 v_2$$

On the other hand, using the following mapping for the quadratic variety: $\varphi(x) = (1,\ \sqrt{2}x_1,\ \sqrt{2}x_2,\ x_1^2,\ x_2^2,\ \sqrt{2}x_1 x_2)$:

$$\varphi(u)^\top\varphi(v) = 1 + 2u_1 v_1 + 2u_2 v_2 + u_1^2 v_1^2 + u_2^2 v_2^2 + 2u_1 u_2 v_1 v_2$$

These two expressions are equivalent. Because the data is linearly separable in the transformed feature space (as established in Item 5), the dual perceptron with this kernel function converges (to a linear separator). (It is enough to explain that the mapping to the full quadratic variety affords the kernel $(1 + u^\top v)^2$.)

---

## Question 4: Support Vector Machine (SVM) (25 points)

### Item 1 (10 pts)

Consider training data in $\mathbb{R}^2$ with five positive samples that lie on the line $x_1 - x_2 = 1$ and five negative samples that lie on the line $x_1 - x_2 = -1$.

**a)** What is the equation of the max-margin separating line?

**Solution:** The max-margin separating hyperplane is $\{(x_1, x_2) \mid x_1 - x_2 = 0\}$, defined by the weight vector $w = (1, -1)$ and bias term $w_0 = 0$. Note that all training samples satisfy:

$$w^\top x^{(i)} = y_i \;\Leftrightarrow\; y_i(w^\top x^{(i)} + w_0) - 1 = 0$$

So all training samples fall on the margin.

**b)** What is the size of the margin of the classifier associated with this line?

**Solution:** Because all samples satisfy $y_i(w^\top x^{(i)} + w_0) - 1 \ge 0$ and some satisfy this with equality, the size of the margin is:

$$\frac{1}{\|w\|} = \frac{1}{\sqrt{1^2 + (-1)^2}} = \frac{1}{\sqrt{2}} = \frac{\sqrt{2}}{2}$$

**c)** How does the max-margin classifier change when **adding a positive training sample** $x = (2,0)$?

**Solution:** Adding $x = (2,0)$ does not affect the max-margin linear separator, because it is correctly classified by $w = (1,-1), w_0 = 0$ and satisfies the margin constraints. Furthermore, the margin cannot grow by adding a sample.

### Item 2 (8 pts)

The plots below depict training data in $\mathbb{R}^2$ on which a linear classifier was trained by minimizing the hinge loss with different values of the slackness hyperparameter $C$. The two classes $\{+1, -1\}$ are shown as filled/unfilled circles, and the line represents the linear separator minimizing the hinge loss. Match each plot in $\{A, B, C\}$ with an appropriate (and distinct) value of $C \in \{0.01,\ 1,\ 100\}$. Justify your answer.

**Reminder:** the hinge loss is

$$L(w, w_0; D) := \frac{1}{2}\|w\|^2 + \frac{C}{n}\sum_{i=1}^{n}\max\{0;\ 1 - y^{(i)}(w^\top x^{(i)} + w_0)\}$$

*Figure: three scatter plots (A, B, C), each with the same two point clouds (unfilled circles at the top-left, filled at the bottom-right) and a separating line. In plot A the line sits farther from the filled cluster (widest margin, some points on the wrong side); in plot B the line separates the classes perfectly; plot C is intermediate.*

**Solution:**

- $C = 100 \to$ **Plot B**. A large value of $C$ implies no (or small) margin violations, and thus also no (or few) misclassifications; plot B is the only one showing no classification errors.
- $C = 0.01 \to$ **Plot A**. A small value of $C$ allows many margin violations and wide margins. The margins are at least as wide as the distance between the line and the closest filled circle, and this distance is larger in plot A than in plot C, which is why plot A matches better here.
- $C = 1 \to$ **Plot C**. An intermediate value of $C$ leads to intermediate margin size and intermediate margin violations. (Note the match for $C=1$ is obtained by eliminating the extreme cases $C = 0.01$ and $C = 100$.)

### Item 3 (7 pts)

The code below implements a process for finding a value for the slackness hyperparameter $C$ using cross validation and minimization of the hinge loss. Unfortunately, this implementation contains several errors. Find at least three errors, specify their line numbers and erroneous statements, and propose a way to fix them. Assume that lines 11–17 do not contain errors.

```python
# Assume here an implementation of an SVM solver that minimizes the hinge loss.
def minimize_hinge_SVM(X, y, C):
    ...

def best_C_cross_validation(X, y, C_values, n_splits=5):
    """
    X : matrix of size n_samples X p_features
    """
    n = X.shape[1]                                                  # 1
    X = np.concatenate([np.ones((n,1)), X], axis=1)                 # 2
    best_C = None                                                   # 3

    min_cv_risk = np.inf                                            # 6
    for C in C_values:                                              # 7
        # find cv risk for each fold                                # 8
        lo_risk = []                                                # 9
        for i in range(n_splits):                                   # 10
            left_out_indices = np.arange(n)[i::k]                   # 11
            X_train = X[[i for i in range(n) if i not in left_out_indices], :]  # 12
            y_train = y[[i for i in range(n) if i not in left_out_indices]]     # 13
            X_val = X[left_out_indices, :]                          # 14
            y_val = y[left_out_indices]                             # 15

            w, w0 = minimize_hinge_SVM(X_train, y_train, C)         # 18-19
            z_pred = X_train @ w + w0                               # 20
            y_pred = np.sign(z_pred)                                # 21
            risk = np.sum(w ** 2)/2 + C * np.mean(np.maximum(1 - z_pred, 0))  # 22
            lo_risk.append(risk)                                    # 23

        if risk < min_cv_risk:                                      # 26
            min_cv_risk = np.mean(lo_risk)                          # 27
            best_C = C                                              # 28

    return best_C                                                   # 31
```

**Solution:**

- **Error 1 — line 1:** `n = X.shape[1]` should be `X.shape[0]`.
- **Error 2 — line 2:** we do not add the constant feature in SVM.
- **Error 3 — line 16 (z_pred):** `z_pred = X_train @ w + w0` should be `z_pred = X_val @ w + w0`.
- **Error 4 — line 17 (risk):** `risk = np.sum(w**2)/2 + C * np.mean(np.maximum(1 - z_pred, 0))` should be `risk = np.mean(y_val != y_pred)`, because we care about the misclassification loss (which measures risk), rather than the hinge loss.
- **Error 5 — line 22 (if):** `if risk < min_cv_risk` should be `if np.mean(lo_risk) < min_cv_risk`, because the CV risk is the average over all iterations, whereas `risk` is the risk of the most recent split.

---

## Question 5: The Gaussian Mixture Model (GMM) and the EM Algorithm (25 points)

### Item 1 (5 pts)

Recall that a one-dimensional GMM with $k = 3$ components is defined by nine real parameters: the three component probabilities ($\pi$) that sum to 1, the three mean values ($\mu$), and the three standard deviations ($\sigma$). Consider the two GMMs parameterized as follows:

$$\text{GMM1: } \pi = \begin{bmatrix}0.4\\0.3\\0.3\end{bmatrix},\ \mu = \begin{bmatrix}10\\20\\25\end{bmatrix},\ \sigma = \begin{bmatrix}4\\2\\2\end{bmatrix}
\qquad\qquad
\text{GMM2: } \pi = \begin{bmatrix}0.3\\0.3\\0.4\end{bmatrix},\ \mu = \begin{bmatrix}10\\20\\25\end{bmatrix},\ \sigma = \begin{bmatrix}3\\2\\1\end{bmatrix}$$

Two of the three plots below (A, B, C) describe the PDFs of these two GMMs (the third does not correspond to either). Specify which plot matches each GMM and explain. **Reminder:** the PDF of a GMM is $p(x; \pi, \mu, \sigma) = \sum_{j=1}^{3}\pi_j\,\phi(x; \mu_j, \sigma_j)$.

*Figure: three density plots, all with bumps near $x = 10, 20, 25$. In plot A the last peak (near 25) is tall and narrow (height ≈ 0.16) while the middle bump is wide and low. In plot B there are three well-separated peaks with a deep dip between the 2nd and 3rd. In plot C the 2nd and 3rd peaks are of similar width and partially merge, with a relatively high density between them.*

**Solution:** **GMM1 matches plot C and GMM2 matches plot A.**

All three plots are PDFs of GMMs with $\mu = (10, 20, 25)$.

GMM2 matches plot A because this is the only plot in which the 2nd Gaussian in the mixture has substantially larger standard deviation than the 3rd Gaussian ($\sigma_2 > \sigma_3$). Plots B and C both correspond to GMMs in which $\sigma_1 > \sigma_2 = \sigma_3$ (which matches GMM1).

Because in GMM1 we have $\sigma_2 = \sigma_3 = 2$, we expect the midpoint at $x = 22.5$ to have relatively high density (it is 1.25 standard deviations from each Gaussian mean), so plot C is a better fit than plot B. Moreover, since in GMM1 $\pi = (0.4, 0.3, 0.3)$, we expect the area below the 1st Gaussian to be slightly larger (by 33%) than the area below each of the other two Gaussians. This also matches plot C, whereas in plot B the area under the 1st Gaussian appears larger than the sum of weights of the other two Gaussians.

---

The remaining items (2–5) consider a probabilistic model for tosses of two types of coin: quarters (Q) and nickels (N):

- The prevalence of quarters is $\pi_Q$; the prevalence of nickels is $1 - \pi_Q$.
- The probability that a quarter falls on heads is $p_{QH}$ (tails with probability $1 - p_{QH}$).
- The probability that a nickel falls on heads is $p_{NH}$ (tails with probability $1 - p_{NH}$).

We estimate the three model parameters $\pi_Q, p_{QH}, p_{NH}$ from a sequence of coin-toss experiments. In each experiment, a coin (quarter or nickel) is selected according to the prevalence of the two types; then it is tossed five times (independent tosses). Four independent experiments gave:

- Experiment 1: **H** T T **H** **H**
- Experiment 2: T T T T T
- Experiment 3: **H** T T **H** T
- Experiment 4: **H** **H** T T **H**

(heads in bold for clarity)

### Item 2 (5 pts)

Assume we know that a quarter was selected in experiment 1, and nickels were selected in experiments 2–4. Write the expression for the log-likelihood in this scenario and specify the maximum likelihood estimates (MLEs) of $\pi_Q, p_{QH}, p_{NH}$, with numeric values.

**Solution:** We first collect the following statistics from the data:

- number of experiments with quarter tosses: $n_Q = 1$; with nickel tosses: $n_N = 3$
- total quarter tosses landing heads (experiment 1): $n_{QH} = 3$; landing tails: $n_{QT} = 2$
- total nickel tosses landing heads (experiments 2–4): $n_{NH} = 5$; landing tails: $n_{NT} = 10$

The log-likelihood:

$$\begin{aligned}
\ell(\pi_Q, p_{QH}, p_{NH}; D) &= n_Q\log(\pi_Q) + n_N\log(1-\pi_Q) + n_{QH}\log(p_{QH}) + n_{QT}\log(1-p_{QH}) + n_{NH}\log(p_{NH}) + n_{NT}\log(1-p_{NH}) \\
&= 1\log(\pi_Q) + 3\log(1-\pi_Q) + 3\log(p_{QH}) + 2\log(1-p_{QH}) + 5\log(p_{NH}) + 10\log(1-p_{NH})
\end{aligned}$$

The MLEs:

$$\pi_Q^* = \frac{n_Q}{n_Q + n_N} = \frac{1}{4} = 0.25 \qquad
p_{QH}^* = \frac{n_{QH}}{n_{QH} + n_{QT}} = \frac{3}{5} = 0.6 \qquad
p_{NH}^* = \frac{n_{NH}}{n_{NH} + n_{NT}} = \frac{5}{15} \approx 0.33$$

---

Now assume that we do not know which coin type was tossed in each experiment, and we apply the EM algorithm. We initialize the parameters as follows and execute one EM iteration:

$$\pi_Q = 0.5 \quad ; \quad p_{QH} = 0.5 \quad ; \quad p_{NH} = 0.8$$

### Item 3 (5 pts)

Compute the responsibility values. Recall that responsibility $r(i, a)$ is the posterior probability that a coin of type $a$ was selected in experiment $i$, for $i \in \{1,\dots,4\}$, $a \in \{Q, N\}$.

**Solution:**

**Experiment 1:**
- Joint probability of selecting a quarter and this toss sequence: $\pi_Q\, p_{QH}^3 (1-p_{QH})^2 = 0.5\cdot 0.5^3\cdot 0.5^2 = 0.5^6 = 0.015625$
- Joint probability of selecting a nickel and this sequence: $\pi_N\, p_{NH}^3(1-p_{NH})^2 = 0.5\cdot 0.8^3\cdot 0.2^2 = 0.01024$
- Sequence probability: $0.015625 + 0.01024 = 0.025865$
- $r(1,Q) = \frac{0.015625}{0.025865} \approx 0.604 \qquad r(1,N) = \frac{0.01024}{0.025865} \approx 0.396$

**Experiment 2:**
- Quarter: $\pi_Q\, p_{QH}^0(1-p_{QH})^5 = 0.5\cdot 0.5^5 = 0.015625$
- Nickel: $\pi_N\, p_{NH}^0(1-p_{NH})^5 = 0.5\cdot 0.2^5 = 0.00016$
- Sequence probability: $0.015625 + 0.00016 = 0.015785$
- $r(2,Q) = \frac{0.015625}{0.015785} \approx 0.990 \qquad r(2,N) = \frac{0.00016}{0.015785} \approx 0.010$

**Experiment 3:**
- Quarter: $\pi_Q\, p_{QH}^2(1-p_{QH})^3 = 0.5^6 = 0.015625$
- Nickel: $\pi_N\, p_{NH}^2(1-p_{NH})^3 = 0.5\cdot 0.8^2\cdot 0.2^3 = 0.00256$
- Sequence probability: $0.015625 + 0.00256 = 0.018185$
- $r(3,Q) = \frac{0.015625}{0.018185} \approx 0.859 \qquad r(3,N) = \frac{0.00256}{0.018185} \approx 0.141$

**Experiment 4:** same head/tail counts as experiment 1, so same responsibilities: $r(4,Q) \approx 0.604$, $r(4,N) \approx 0.396$.

### Item 4 (5 pts)

Use the responsibilities from Item 3 to update the parameters $\pi_Q$ and $p_{QH}$ (no need to update $p_{NH}$). Base your computations on: the expected number of experiments with quarters/nickels, and the expected total number of quarter tosses that landed heads/tails.

**Solution:** We first compute the expected values using the responsibilities:

- Expected number of quarter experiments: $\mathbb{E}[n_Q] = \sum_{i=1}^{4} r(i,Q) = 0.604 + 0.990 + 0.859 + 0.604 = 3.057$
- Expected number of nickel experiments: $\mathbb{E}[n_N] = \sum_{i=1}^{4} r(i,N) = 0.396 + 0.010 + 0.141 + 0.396 = 0.943$
- Expected quarter heads: $\mathbb{E}[n_{QH}] = 0.604\times 3 + 0.990\times 0 + 0.859\times 2 + 0.604\times 3 = 5.342$
- Expected quarter tails: $\mathbb{E}[n_{QT}] = 0.604\times 2 + 0.990\times 5 + 0.859\times 3 + 0.604\times 2 = 9.943$

We then update:

$$\pi_Q \leftarrow \frac{\mathbb{E}[n_Q]}{\mathbb{E}[n_Q] + \mathbb{E}[n_N]} = \frac{3.057}{4} = 0.764
\qquad\qquad
p_{QH} \leftarrow \frac{\mathbb{E}[n_{QH}]}{\mathbb{E}[n_{QH}] + \mathbb{E}[n_{QT}]} = \frac{5.342}{15.285} = 0.349$$

### Item 5 (5 pts)

Now assume we execute one EM iteration after initializing the parameters with:

$$\pi_Q = 0.5 \quad ; \quad p_{QH} = 0.8 \quad ; \quad p_{NH} = 0.8$$

What would be the updated values of $\pi_Q$ and $p_{QH}$? Note that the updated values can be computed with relatively few calculations.

**Solution:** Because $\pi_Q = 0.5$ and $p_{QH} = p_{NH}$, for every $i$ we have $r(i,Q) = r(i,N) = 0.5$. Demonstrating for $i = 1$:

- Quarter: $\pi_Q\, p_{QH}^3(1-p_{QH})^2 = 0.5\cdot 0.8^3\cdot 0.2^2 = 0.01024$
- Nickel: $\pi_N\, p_{NH}^3(1-p_{NH})^2 = 0.5\cdot 0.8^3\cdot 0.2^2 = 0.01024$
- Sequence probability: $0.02048$, so $r(1,Q) = r(1,N) = 0.5$

Because all responsibilities equal 0.5, the expected number of quarter/nickel selections is:

$$\mathbb{E}[n_N] = \mathbb{E}[n_Q] = \sum_{i=1}^{4} r(i,Q) = 4\times 0.5 = 2
\qquad\Rightarrow\qquad
\pi_Q \leftarrow \frac{\mathbb{E}[n_Q]}{\mathbb{E}[n_Q] + \mathbb{E}[n_N]} = \frac{2}{4} = \mathbf{0.5}$$

The expected quarter heads and tails:

$$\mathbb{E}[n_{QH}] = 0.5\times 3 + 0.5\times 0 + 0.5\times 2 + 0.5\times 3 = 4
\qquad
\mathbb{E}[n_{QT}] = 0.5\times 2 + 0.5\times 5 + 0.5\times 3 + 0.5\times 2 = 6$$

$$p_{QH} \leftarrow \frac{\mathbb{E}[n_{QH}]}{\mathbb{E}[n_{QH}] + \mathbb{E}[n_{QT}]} = \frac{4}{4+6} = \frac{4}{10} = \mathbf{0.4}$$

Similarly, we also get $p_{NH} \leftarrow 0.4$, and the EM algorithm converges to these parameter values, because we still have $\pi_Q = 0.5$ and $p_{QH} = p_{NH}$, which implies that all responsibilities will be 0.5 in the next iteration as well.

*Note: the original solution sheet writes $4/10 = 0.2$; the correct value is $4/10 = 0.4$.*
