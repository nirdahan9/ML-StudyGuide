# Machine Learning from Data — Exam C (Spring 2025) — with Solutions

**Reichman University**, The Efi Arazi School of Computer Science
**Lecturers:** Prof. Ilan Gronau, Dr. Alon Kipnis · **Time limit:** 3 hours
**Instructions:** Answer 4 out of 5 questions (25 points each). Only the attached formula sheet, a calculator, and a dictionary may be used. Prove or explain all your answers.

---

## Question 1: Linear Regression (25 points)

This question considers **L1-regularized linear regression**, a variant of linear regression that prioritizes parameter vectors with small $L_1$ norm. This property is achieved by minimizing the following loss function on data $D = \{x^{(i)}, y^{(i)}\}_{i=1}^{n}$ with $x^{(i)} \in \mathbb{R}^p$:

$$J_\lambda(\theta) = J_\lambda(\theta; D) := \sum_{i=1}^{n}\left(\theta_0 + \sum_{j=1}^{p}\theta_j x_j^{(i)} - y^{(i)}\right)^2 + \lambda\left(|\theta_0| + \dots + |\theta_p|\right)$$

where $\theta = (\theta_0, \dots, \theta_p)$ is the parameter vector and $\lambda \ge 0$ is a hyperparameter that controls the influence of the added regularization term. This version of linear regression is typically referred to as **LASSO** (Least Absolute Shrinkage and Selection Operator).

Items 1, 3, and 4 consider the following training data:

| Index | $X_1$ | $X_2$ | $y$ |
|-------|-------|-------|-----|
| 1     | −1    | 1     | 6   |
| 2     | −2    | 0     | 4   |
| 3     | 1     | 3     | 5   |
| 4     | 0     | 1     | 1   |

### Item 1 (4 pts)

Write down the data matrix $X$ and the target vector $y$ for this data, such that $J_\lambda(\theta) = \|X\theta - y\|^2 + \lambda\|\theta\|_1$.

**Solution:**

$$X = \begin{bmatrix} 1 & -1 & 1 \\ 1 & -2 & 0 \\ 1 & 1 & 3 \\ 1 & 0 & 1 \end{bmatrix} \qquad y = \begin{bmatrix} 6 \\ 4 \\ 5 \\ 1 \end{bmatrix}$$

### Item 2 (5 pts)

For a fixed $\lambda > 0$, we wish to minimize $J_\lambda(\theta)$ using gradient descent. Express the gradient of $J_\lambda(\theta)$ as a function of $X, y, \theta, \lambda$. Do not use numeric values for $X$ and $y$. You may assume that all entries of the parameter vector $\theta$ are non-zero. Show all intermediate steps.

**Solution:** The $j$'th partial derivative of $J_\lambda(\theta)$ is:

$$\frac{\partial}{\partial\theta_j}J_\lambda(\theta) = 2\sum_{i=1}^{n} x_j^{(i)}\left(\theta^\top x^{(i)} - y^{(i)}\right) + \lambda\,\text{sign}(\theta_j)$$

where $\text{sign}(\theta_j) \in \{-1, +1\}$ based on the sign of $\theta_j$, for $\theta_j \ne 0$. Defining $\text{sign}(\theta)$ as the vector in $\{-1,+1\}^{p+1}$ whose entries are $\text{sign}(\theta_j)$, the gradient is:

$$\nabla J_\lambda(\theta) = 2X^\top(X\theta - y) + \lambda\,\text{sign}(\theta)$$

### Item 3 (4 pts)

Execute one iteration of the gradient descent algorithm with the dataset above and an initial parameter vector $\theta = (1, -2, 3)$. Assume $\lambda = 1$ and learning rate $\eta = 0.1$. Specify the updated parameter values after this iteration and show all intermediate calculations.

**Solution:** We evaluate the gradient using $X, y$ from Item 1, $\theta = (1,-2,3)$, and $\lambda = 1$:

$$X\theta - y = \begin{bmatrix} 1 & -1 & 1 \\ 1 & -2 & 0 \\ 1 & 1 & 3 \\ 1 & 0 & 1 \end{bmatrix}\begin{bmatrix} 1 \\ -2 \\ 3 \end{bmatrix} - \begin{bmatrix} 6 \\ 4 \\ 5 \\ 1 \end{bmatrix} = \begin{bmatrix} 6 \\ 5 \\ 8 \\ 4 \end{bmatrix} - \begin{bmatrix} 6 \\ 4 \\ 5 \\ 1 \end{bmatrix} = \begin{bmatrix} 0 \\ 1 \\ 3 \\ 3 \end{bmatrix}$$

$$2X^\top(X\theta - y) = 2\begin{bmatrix} 1 & 1 & 1 & 1 \\ -1 & -2 & 1 & 0 \\ 1 & 0 & 3 & 1 \end{bmatrix}\begin{bmatrix} 0 \\ 1 \\ 3 \\ 3 \end{bmatrix} = \begin{bmatrix} 14 \\ 2 \\ 24 \end{bmatrix}$$

$$\nabla J_\lambda(\theta) = 2X^\top(X\theta - y) + \lambda\cdot\text{sign}(\theta) = \begin{bmatrix} 14 \\ 2 \\ 24 \end{bmatrix} + 1\cdot\begin{bmatrix} 1 \\ -1 \\ 1 \end{bmatrix} = \begin{bmatrix} 15 \\ 1 \\ 25 \end{bmatrix}$$

The update is thus:

$$\theta \leftarrow \theta - \eta\,\nabla J_\lambda(\theta) = \begin{bmatrix} 1 \\ -2 \\ 3 \end{bmatrix} - 0.1\begin{bmatrix} 15 \\ 1 \\ 25 \end{bmatrix} = \begin{bmatrix} -0.5 \\ -2.1 \\ 0.5 \end{bmatrix}$$

*Note: the original solution sheet writes the middle gradient entry as $2 - 1 = 0$ and the update as $(-0.5, -2, 0.5)$; the correct arithmetic is $2 + 1\cdot(-1) = 1$, giving $\nabla J = (15, 1, 25)$ and $\theta \leftarrow (-0.5, -2.1, 0.5)$.*

### Item 4 (5 pts)

You continue executing gradient descent until it converges to the parameter vector $\theta^*$. You then compare $\theta^*$ to the parameter vector $\tilde{\theta}$ obtained by:

$$\tilde{\theta} := (X^\top X)^{-1}X^\top y$$

Determine whether $J_\lambda(\theta^*) < J_\lambda(\tilde{\theta})$, $J_\lambda(\theta^*) > J_\lambda(\tilde{\theta})$, or $J_\lambda(\theta^*) = J_\lambda(\tilde{\theta})$. Briefly justify.

**Solution:** We expect gradient descent to converge to a parameter vector $\theta^*$ that minimizes $J_{\lambda=1}(\theta)$. On the other hand, $\tilde{\theta}$ minimizes the sum-of-squares error loss (i.e., $J_{\lambda=0}(\theta)$), so we expect:

$$J_{\lambda=1}(\theta^*) < J_{\lambda=1}(\tilde{\theta})$$

### Item 5 (7 pts)

The code below implements a cross-validation process for finding an optimal value for the hyperparameter $\lambda$ to minimize mean squared error on unseen data. The code contains several errors. Find at least three errors, specify their line numbers and erroneous statements, and propose a fix. Assume that lines 8–13 do not contain errors.

```python
# Assume here an implementation of the gradient descent solver.
def solve_lasso(X, y, lmd):
    ...

def best_lmd_cv(X, y, lmd_values, n_splits=5):
    """
    Find the best regression parameter using n-fold cross-validation.
    X: design matrix (with all ones in the first column)
    y: response vector
    lmd_values: list of ridge regression parameters to try
    n_splits: number of folds
    return: best regression parameter
    """
    n = X.shape[1]                                                  # 1
    best_lmd = None                                                 # 2
                                                                    # 3
    min_cv_risk = np.inf                                            # 4
    for lmd in lmd_values:                                          # 5
        # find cv risk for each fold                                # 6
        lo_risk = []                                                # 7
        for i in range(n_splits):                                   # 8
            left_out_indices = np.arange(n)[i::n_splits]            # 9
            X_train = X[[i for i in range(n) if i not in left_out_indices], :]  # 10
            y_train = y[[i for i in range(n) if i not in left_out_indices]]     # 11
            X_val = X[left_out_indices, :]                          # 12
            y_val = y[left_out_indices]                             # 13
                                                                    # 14
            w_star = solve_lasso(X_train, y_train, lmd)             # 15 (assumed fine)
            y_pred = X_val @ w_star + lmd * np.sum(np.abs(w_star))  # 15
            risk = np.sum((y_train - y_pred) ** 2)                  # 16
            lo_risk.append(risk)                                    # 17
                                                                    # 18-19
        if np.mean(lo_risk) > min_cv_risk:                          # 20
            min_cv_risk = np.sum(lo_risk)                           # 21
            best_lmd = lmd                                          # 22
                                                                    # 23
    return best_lmd                                                 # 24
```

**Solution:**

- **Line 1:** `n = X.shape[1]` should be `X.shape[0]`.
- **Line 15:** `y_pred = X_val @ w_star + lmd * np.sum(np.abs(w_star))` should be `y_pred = X_val @ w_star`.
- **Line 16:** `risk = np.sum((y_train - y_pred) ** 2)` should be `risk = np.sum((y_val - y_pred) ** 2)`.
- **Line 20:** `if np.mean(lo_risk) > min_cv_risk` should be `if np.mean(lo_risk) < min_cv_risk`.
- **Line 21:** `min_cv_risk = np.sum(lo_risk)` should be `min_cv_risk = np.mean(lo_risk)`.

---

## Question 2: Decision Trees (25 points)

A streaming company would like to predict whether a customer would like or dislike a movie based on three attributes:

- Movie genre: Action / Comedy / Drama
- Time watched: Weekend / Weekday
- Customer's age group: Young / Adult

They use the dataset below to construct decision trees to predict reactions:

| Instance id | Genre  | Time    | Age   | Customer Reaction |
|-------------|--------|---------|-------|-------------------|
| 1 | Action | Weekend | Young | − (dislike) |
| 2 | Action | Weekday | Young | + (like)    |
| 3 | Comedy | Weekend | Young | − (dislike) |
| 4 | Comedy | Weekday | Adult | − (dislike) |
| 5 | Drama  | Weekend | Adult | + (like)    |
| 6 | Drama  | Weekday | Adult | + (like)    |

### Item 1 (3 pts)

Compute the Gini impurity of the full dataset.

**Solution:** The dataset has 3 positive instances (+) and 3 negative instances (−), so its Gini impurity is:

$$\varphi_{Gini}\left(\tfrac{1}{2}\right) = 1 - \tfrac{1}{2}^2 - \tfrac{1}{2}^2 = \frac{1}{2}$$

### Item 2 (3 pts)

Compute the Gini impurity reduction obtained by splitting the dataset by the Genre attribute. Show all intermediate steps.

**Solution:** After splitting by Genre we obtain three child nodes:

- **Action:** one positive and one negative instance → Gini impurity $\varphi_{Gini}\left(\frac{1}{2}\right) = \frac{1}{2}$.
- **Comedy:** two negative instances → Gini impurity $\varphi_{Gini}(0) = 0$.
- **Drama:** two positive instances → Gini impurity $\varphi_{Gini}(1) = 0$.

So the impurity reduction is:

$$\Delta\varphi_{Gini}(\text{Genre}) = \frac{1}{2} - \left(\frac{2}{6}\cdot\frac{1}{2} + \frac{2}{6}\cdot 0 + \frac{2}{6}\cdot 0\right) = \frac{1}{2} - \frac{1}{6} = \frac{1}{3}$$

### Item 3 (4 pts)

Repeat Item 2 using entropy instead of Gini impurity.

**Solution:** The entropy of the entire dataset:

$$H\left(\tfrac{1}{2}\right) = -\tfrac{1}{2}\log_2\tfrac{1}{2} - \tfrac{1}{2}\log_2\tfrac{1}{2} = -\log_2\tfrac{1}{2} = 1$$

The entropy of the three child nodes from Item 2: $H\left(\frac{1}{2}\right) = 1$; $H(0) = 0$; $H(1) = 0$. Then:

$$\text{IG}(\text{Genre}) = 1 - \left(\frac{2}{6}\cdot 1 + \frac{2}{6}\cdot 0 + \frac{2}{6}\cdot 0\right) = 1 - \frac{1}{3} = \frac{2}{3}$$

### Item 4 (5 pts)

Construct a decision tree with the smallest number of splits (internal nodes) that classifies the training data above with **zero error**. Draw the tree, specify the splitting criteria at each internal node and the predicted label at each leaf. (Full credit only for trees with a minimal number of splits; no need to prove minimality.)

**Solution:** We need more than one split because none of the three attributes splits the dataset into fully classified child nodes. A tree with two splits is obtained by splitting on the Genre attribute. As seen in Item 2, two of the child nodes are fully classified (Genre=Comedy and Genre=Drama), and the third (Genre=Action) is not. The two instances in that child can be split by the Time attribute, giving two single-instance child nodes. Thus, the only tree with zero training error and only two splits is:

```
Root: Genre?
├─ Action → Time?
│   ├─ Weekend → predict dislike (−)
│   └─ Weekday → predict like (+)
├─ Comedy → predict dislike (−)
└─ Drama  → predict like (+)
```

### Item 5 (3 pts)

The tree from Item 4 is pruned by keeping only its first split (at the root). We receive a new test instance with attributes: Genre=Comedy, Time=Weekday, Age=Young. What does the pruned tree predict for this instance? Did pruning affect the prediction? Briefly explain.

**Solution:** In the pruned tree we have a single split based on the Genre attribute. When classifying the given instance we move to the child associated with Genre=Comedy. This is a pure node associated with label "dislike" (−), so the tree predicts **dislike (−)**. The same prediction is given by the pruned and unpruned tree.

### Item 6 (7 pts)

We now consider decision trees with only one split (**stumps**). For each of the three attributes, evaluate its cross-validation error using the given data and a **leave-one-out** approach (each validation set contains a single instance). Clearly describe the steps of your calculation and determine which attribute is best based on the results. Throughout, the majority prediction of a leaf with an equal number of like (+) and dislike (−) instances should be **dislike (−)**.

**Solution:** The table below summarizes the prediction of every stump tree for each validation sample (erroneous predictions marked "Err"):

| Validation sample | Genre | Time | Age |
|---|---|---|---|
| 1 | + (Err) | − | − |
| 2 | − (Err) | − (Err) | − (Err) |
| 3 | − | − | − |
| 4 | − | + (Err) | + (Err) |
| 5 | + | − (Err) | − (Err) |
| 6 | + | + (Err) | − (Err) |
| **Num. validation errors** | **2** | **4** | **4** |
| **CV error** | $2/6 = 1/3$ | $4/6 = 2/3$ | $4/6 = 2/3$ |

When using the **Genre** attribute, the CV error is smallest ($1/3$), so Genre is the best attribute.

---

## Question 3: Linear Classification (25 points)

This question considers the following training dataset in $\mathbb{R}^2$:

| Sample index | $X_1$ | $X_2$ | $y$ |
|--------------|-------|-------|-----|
| 1 | 2  | 2  | +1 |
| 2 | 3  | 1  | +1 |
| 3 | −2 | −2 | −1 |
| 4 | −3 | −1 | −1 |

### Item 1 (2 pts)

Is this dataset linearly separable? Explain.

**Solution:** The dataset is linearly separable. The two positive samples fall on the line $\{(x_1,x_2) : x_1 + x_2 = 4\}$ and the two negative samples fall on the line $\{(x_1,x_2) : x_1 + x_2 = -4\}$. So the line $L = \{(x_1,x_2) : x_1 + x_2 = 0\}$ separates positive from negative samples.

### Item 2 (8 pts)

Find the max-margin linear classifier for this dataset.

**a.** Express the decision boundary of the classifier.
**b.** Express the decision rule $\hat{y}(x)$ of the classifier.
**c.** Find the value of the classifier's margin.

**Solution:** The line $L$ specified above has equal distance to all samples, meaning it is the max-margin decision boundary. The decision rule is $\text{sign}(x_1 + x_2)$, or $\text{sign}(w^\top x)$ for $w = (0,1,1)$ (assuming an added bias term). The margin is the distance between any sample and the decision boundary:

$$\frac{|w^\top x|}{\sqrt{w_1^2 + w_2^2}} = \frac{4}{\sqrt{2}} = 2\sqrt{2}$$

### Item 3 (5 pts)

Find the least mean squares (LMS) classifier for this dataset. Recall that the LMS classifier is the linear classifier whose weights minimize:

$$J(w) = \frac{1}{n}\sum_{i=1}^{n}\left(w^\top x^{(i)} - y^{(i)}\right)^2$$

Specify the weight vector $w$ of the LMS classifier. Explain.

**Solution:** The weight vector $w = \left(0, \frac{1}{4}, \frac{1}{4}\right)$ satisfies $w^\top x = 1$ for the two positive samples and $w^\top x = -1$ for the two negative samples. So for each training sample $w^\top x^{(i)} - y^{(i)} = 0$, implying the LMS loss is 0. Since the LMS loss is non-negative, this is the minimum possible loss, and $w = \left(0, \frac{1}{4}, \frac{1}{4}\right)$ is the LMS classifier.

### Item 4 (5 pts)

Suppose we extend the training data by adding a new sample: $x^{(5)} = (2,3)$ with label +1. Determine whether adding this sample affects: (a) the max-margin classifier; (b) the LMS classifier. In each case, explain.

**Solution:** Adding $x^{(5)} = (2,3)$ with label +1 **does not affect the max-margin classifier** represented by $w = (0,1,1)$: this sample is correctly classified by this classifier and is farther away from it than the other samples. Since the margin cannot increase by adding samples, this remains the max-margin classifier.

Adding this sample **does change the LMS classifier**, because the LMS loss of $w = \left(0,\frac{1}{4},\frac{1}{4}\right)$ is now $\frac{1}{5}\left(\frac{2+3}{4} - 1\right)^2 = \frac{1}{80}$. This loss can be decreased by moving the line slightly toward the positive samples. In particular, $w = \left(\epsilon, \frac{1}{4}, \frac{1}{4}\right)$ has LMS loss:

$$\frac{1}{5}\left(4\epsilon^2 + \left(\frac{1}{4} - \epsilon\right)^2\right) = \epsilon^2 - \frac{\epsilon}{10} + \frac{1}{80}$$

Any value of $\epsilon \in (0, 0.1)$ leads to LMS loss $< \frac{1}{80}$, implying that the original classifier $w = \left(0,\frac{1}{4},\frac{1}{4}\right)$ no longer minimizes the LMS loss.

### Item 5 (5 pts)

Now suppose we extend the original training data by adding a different sample: $x^{(5)} = (-4,-5)$ with label +1. Since this extended dataset is not linearly separable, we would like to map it into a higher-dimensional space where it will be linearly separable. Propose a mapping $\varphi(x_1, x_2)$ into a higher-dimensional space in which the extended dataset is linearly separable. **Specify the mapping function** $\varphi$ and **express a hyperplane** in the transformed space that separates the positive samples from the negative ones.

**Solution:** A circular decision boundary can separate the two negative samples ($(-2,-2)$ and $(-3,-1)$) from the positive samples. For example, a circle with center $(a,b) = (-2.5,-1.5)$ and radius $r = 0.6$ encloses the two negative samples and excludes the other three. The decision rule associated with this classifier is:

$$\text{sign}\left((x_1-a)^2 + (x_2-b)^2 - r^2\right) = \text{sign}\left(x_1^2 - 2ax_1 + x_2^2 - 2bx_2 + a^2 + b^2 - r^2\right)$$

To find such a decision boundary we should map the data to a feature space that includes $x_1^2, x_2^2, x_1, x_2, 1$. Thus we can use $\varphi(x_1,x_2) = (1, x_1, x_2, x_1^2, x_2^2)$, or a mapping that includes these terms (like the full quadratic variety). A separating hyperplane in the mapped space is:

$$w = (a^2 + b^2 - r^2,\ -2a,\ -2b,\ 1,\ 1)$$

For example, for $(a,b) = (-2.5,-1.5)$ and $r = 0.6$ we get $w = (8.14,\ 5,\ 3,\ 1,\ 1)$.

---

## Question 4: Bayesian Learning (25 points)

A marine biologist studies three similar species of fish: Armfish, Blofish, and Catfish. She wishes to classify them based on two binary features: the existence of an upper fin and the existence of a lower fin. She collected 100 samples along the Herzliya shoreline:

| Species ($y$) | Upper fin ($X_1$) | Lower fin ($X_2$) | Num. of collected samples |
|---------------|-------------------|-------------------|---------------------------|
| A (Armfish) | yes | yes | 32 |
| A           | yes | no  | 16 |
| A           | no  | yes | 8  |
| A           | no  | no  | 4  |
| B (Blofish) | yes | yes | 5  |
| B           | yes | no  | 15 |
| B           | no  | yes | 1  |
| B           | no  | no  | 3  |
| C (Catfish) | yes | yes | 3  |
| C           | yes | no  | 9  |
| C           | no  | yes | 3  |
| C           | no  | no  | 1  |
| **Total**   |     |     | **100** |

The marine biologist used this dataset to train two Bayesian classification models: a **full Bayes** model and a **naïve Bayes** model. Both models use categorical discrete distributions to describe the class-conditional probabilities.

### Item 1 (3 pts)

What are the prior probabilities of the three species that fit this dataset? Specify $\pi_j$ for $j \in \{A, B, C\}$ and briefly explain. These priors are used in the full Bayes and naïve Bayes classifiers in the items below.

**Solution:** The priors are computed from the number of samples associated with each species:

$$\pi_A = \frac{32+16+8+4}{100} = \frac{60}{100} = 0.6 \qquad
\pi_B = \frac{5+15+1+3}{100} = \frac{24}{100} = 0.24 \qquad
\pi_C = \frac{3+9+3+1}{100} = \frac{16}{100} = 0.16$$

---

Items 2–6 consider species prediction for a fish **with an upper fin and no lower fin** ($X_1 = \text{yes}$, $X_2 = \text{no}$) under different classification models.

### Item 2 (5 pts)

Compute the posterior probability for each species label under the **full Bayes** model trained on the data above. Recall that the posterior probability of species $j \in \{A,B,C\}$ for the observed fish is the conditional probability $p(y = j \mid X_1 = \text{yes}, X_2 = \text{no})$. Explain your calculations.

**Solution:** In the full Bayes model, the class-conditional probabilities of the observed features are:

$$p(X_1{=}\text{yes}, X_2{=}\text{no} \mid y{=}A) = \frac{16}{60} \qquad
p(\cdot \mid y{=}B) = \frac{15}{24} \qquad
p(\cdot \mid y{=}C) = \frac{9}{16}$$

The joint probabilities (prior × class-conditional):

$$p(y{=}A, X_1{=}\text{yes}, X_2{=}\text{no}) = \frac{60}{100}\cdot\frac{16}{60} = 0.16 \qquad
p(y{=}B, \cdot) = \frac{24}{100}\cdot\frac{15}{24} = 0.15 \qquad
p(y{=}C, \cdot) = \frac{16}{100}\cdot\frac{9}{16} = 0.09$$

The marginal probability of the observed features is the sum of the three joints: $0.16 + 0.15 + 0.09 = 0.4$. The posteriors are joint / marginal:

$$p(y{=}A \mid \cdot) = \frac{0.16}{0.4} = 0.4 \qquad
p(y{=}B \mid \cdot) = \frac{0.15}{0.4} = 0.375 \qquad
p(y{=}C \mid \cdot) = \frac{0.09}{0.4} = 0.225$$

### Item 3 (5 pts)

Compute the three posterior probabilities under the **naïve Bayes** model trained on the same dataset. Explain your calculations.

**Solution:** In the naïve Bayes model, the class-conditional probability of the observed features is the product of per-feature conditionals: $p(X_1{=}\text{yes}, X_2{=}\text{no}|y{=}j) = p(X_1{=}\text{yes}|y{=}j)\cdot p(X_2{=}\text{no}|y{=}j)$. We derive the six conditional probabilities:

$$p(X_1{=}\text{yes}|y{=}A) = \frac{32+16}{60} = \frac{48}{60} = \frac{4}{5} \qquad
p(X_2{=}\text{no}|y{=}A) = \frac{16+4}{60} = \frac{20}{60} = \frac{1}{3}$$

$$p(X_1{=}\text{yes}|y{=}B) = \frac{5+15}{24} = \frac{20}{24} = \frac{5}{6} \qquad
p(X_2{=}\text{no}|y{=}B) = \frac{15+3}{24} = \frac{18}{24} = \frac{3}{4}$$

$$p(X_1{=}\text{yes}|y{=}C) = \frac{3+9}{16} = \frac{12}{16} = \frac{3}{4} \qquad
p(X_2{=}\text{no}|y{=}C) = \frac{9+1}{16} = \frac{10}{16} = \frac{5}{8}$$

The joint probabilities:

$$p(y{=}A, \cdot) = \frac{3}{5}\cdot\frac{4}{5}\cdot\frac{1}{3} = \frac{4}{25} = 0.16 \qquad
p(y{=}B, \cdot) = \frac{6}{25}\cdot\frac{5}{6}\cdot\frac{3}{4} = \frac{3}{20} = 0.15 \qquad
p(y{=}C, \cdot) = \frac{4}{25}\cdot\frac{3}{4}\cdot\frac{5}{8} = \frac{3}{40} = 0.075$$

The marginal: $0.16 + 0.15 + 0.075 = 0.385$. The posteriors:

$$p(y{=}A \mid \cdot) = \frac{0.16}{0.385} \approx 0.416 \qquad
p(y{=}B \mid \cdot) = \frac{0.15}{0.385} \approx 0.390 \qquad
p(y{=}C \mid \cdot) = \frac{0.075}{0.385} \approx 0.194$$

### Item 4 (2 pts)

What is the predicted species for this fish (upper fin, no lower fin) under each of the two models? Do the classifiers agree?

**Solution:** Under both models (full Bayes and naïve Bayes), the species with the highest posterior probability is **Armfish** (0.4 under full Bayes and 0.416 under naïve Bayes) — so yes, they agree.

### Item 5 (5 pts)

For each model (full Bayes and naïve Bayes), specify the predicted species for the observed fish assuming **uniform prior probabilities**: $\pi_A = \pi_B = \pi_C$ (this is the maximum-likelihood prediction). Explain.

**Solution:** With uniform priors, the prediction is the class with the largest class-conditional probability. For the **full Bayes** model:

$$p(\cdot|y{=}A) = \frac{16}{60} = \frac{4}{15} \approx 0.2667 \qquad
p(\cdot|y{=}B) = \frac{15}{24} = \frac{5}{8} = 0.625 \qquad
p(\cdot|y{=}C) = \frac{9}{16} = 0.5625$$

The predicted species is thus **Blofish**. For the **naïve Bayes** model:

$$p(\cdot|y{=}A) = \frac{4}{5}\cdot\frac{1}{3} = \frac{4}{15} \approx 0.2667 \qquad
p(\cdot|y{=}B) = \frac{5}{6}\cdot\frac{3}{4} = \frac{5}{8} = 0.625 \qquad
p(\cdot|y{=}C) = \frac{3}{4}\cdot\frac{5}{8} = \frac{15}{32} \approx 0.469$$

The predicted species is thus also **Blofish**.

### Item 6 (5 pts)

The marine biologist would like to associate different costs with different classification errors. For example, misclassification of a Catfish as a Blofish should be twice as bad as misclassification of a Blofish as a Catfish. She defines the misclassification cost matrix:

$$\lambda = \begin{bmatrix} 0 & 1 & 2 \\ 1 & 0 & 2 \\ 1 & 1 & 0 \end{bmatrix}$$

Recall that $\lambda_{j,l}$ is the cost of predicting species $j$ when the true species is $l$, with species ordered A, B, C. What is the species that minimizes the expected misclassification risk for the observed fish given this cost matrix? Show your calculations. Use the **full Bayes** model and the priors from Item 1.

**Solution:** The expected prediction risk is obtained by multiplying the cost matrix by the column vector of posterior probabilities (from Item 2):

$$\begin{bmatrix} 0 & 1 & 2 \\ 1 & 0 & 2 \\ 1 & 1 & 0 \end{bmatrix}
\begin{bmatrix} 0.4 \\ 0.375 \\ 0.225 \end{bmatrix}
= \begin{bmatrix} 0.375 + 0.45 \\ 0.4 + 0.45 \\ 0.4 + 0.375 \end{bmatrix}
= \begin{bmatrix} 0.825 \\ 0.85 \\ 0.775 \end{bmatrix}$$

So the prediction minimizing the expected misclassification risk is **species C** (expected risk 0.775).

---

## Question 5: Clustering (25 points)

This question involves clustering the following data in $\mathbb{R}^2$:

| Sample id | $X_1$ | $X_2$ |
|-----------|-------|-------|
| 1 | 1.0 | 1.0 |
| 2 | 1.0 | 2.0 |
| 3 | 2.0 | 1.0 |
| 4 | 6.0 | 6.0 |
| 5 | 6.5 | 7.0 |
| 6 | 7.0 | 6.5 |

### Item 1 (5 pts)

Run one iteration of the K-means algorithm with $k = 2$ using Euclidean distance and initial centroid locations $\mu_1 = (1,1)$, $\mu_2 = (6,6)$. Assign each sample to a centroid, update the centroid locations, and compute WCSS before and after the update. Recall:

$$\text{WCSS} = \sum_{j=1}^{k}\sum_{i \in C_j}\|x^{(i)} - \mu_j\|^2$$

**Solution:** Samples 1–3 are assigned to $\mu_1$ and samples 4–6 to $\mu_2$.

$$\text{WCSS} = 0 + 1 + 1 + 0 + \frac{5}{4} + \frac{5}{4} = 4.5$$

The centroids are updated to the mean of samples 1–3, $\mu_1 = \left(\frac{4}{3}, \frac{4}{3}\right)$, and the mean of samples 4–6, $\mu_2 = (6.5, 6.5)$. The WCSS after the update is:

$$\text{WCSS} = \frac{2}{9} + \frac{5}{9} + \frac{5}{9} + \frac{1}{2} + \frac{1}{4} + \frac{1}{4} = 2\frac{1}{3}$$

*Figure: a scatter plot of the six points with the two updated centroids marked as ×'s — one inside the bottom-left group (samples 1–3) and one inside the top-right group (samples 4–6).*

### Item 2 (3 pts)

What would happen to the WCSS if we ran a second iteration of K-means? Would it increase, decrease, or stay the same? Explain.

**Solution:** The WCSS **stays the same**. There is no change in the cluster assignments in the second iteration, so the centroid locations also remain the same, and the WCSS is unchanged.

### Item 3 (5 pts)

We wish to replace the initial location of the second centroid with $\mu_2 = (a, a)$ for some $a \in \mathbb{R}$. Specify the range of values of $a$ for which the first iteration of K-means results in the same outcome as in Item 1. Assume the initial location of $\mu_1$ remains $(1,1)$.

**Solution:** We achieve the same one-iteration outcome as in Item 1 only if points $x^{(1)}$–$x^{(3)}$ are assigned to one centroid and $x^{(4)}$–$x^{(6)}$ to the other in the first step.

- First, as long as $a > 1$, $x^{(4)}$–$x^{(6)}$ will be assigned to $\mu_2$.
- Second, $\|x^{(1)} - \mu_1\|^2 = 0$, so as long as $a \ne 1$, $x^{(1)}$ is assigned to $\mu_1$.
- Finally, $\|x^{(2)} - \mu_1\|^2 = \|x^{(3)} - \mu_1\|^2 = 1$ and $\|x^{(2)} - \mu_2\|^2 = \|x^{(3)} - \mu_2\|^2 = (a-1)^2 + (a-2)^2 = 2a^2 - 6a + 5$. So as long as $2a^2 - 6a + 5 > 1$, $x^{(2)}, x^{(3)}$ are also assigned to $\mu_1$. This inequality is equivalent to:

$$a^2 - 3a + 2 > 0 \;\Leftrightarrow\; (a-2)(a-1) > 0 \;\Leftrightarrow\; a > 2 \text{ or } a < 1$$

In conclusion, we obtain the same cluster assignment **iff $a > 2$**.

### Item 4 (4 pts)

Suppose instead of minimizing the standard WCSS, we wish to minimize $\widetilde{\text{WCSS}}$ defined as:

$$\widetilde{\text{WCSS}} = \sum_{j=1}^{k}\sum_{i, i' \in C_j}\|x^{(i)} - x^{(i')}\|^2$$

Which modifications, if any, do we need to apply to the K-means algorithm to guarantee reduction of $\widetilde{\text{WCSS}}$ in every update iteration? Provide a brief explanation (no formal proof needed).

**Solution:** In HW5 you proved that $\sum_{i,i' \in C_j}\|x^{(i)} - x^{(i')}\|^2 = 2\sum_{i \in C_j}\|x^{(i)} - \mu_j\|^2$, where $\mu_j = \frac{1}{|C_j|}\sum_{i \in C_j}x^{(i)}$. This implies $\widetilde{\text{WCSS}} = 2\,\text{WCSS}$. Therefore **standard K-means (no modification)** guarantees reduction of $\widetilde{\text{WCSS}}$ in every iteration (because it reduces WCSS).

### Item 5 (8 pts)

The following code is intended to implement the standard K-means algorithm. Complete the missing parts by filling the blocks labeled 1–6.

```python
import numpy as np

def kmeans_step(X, centroids):
    n, d = __(1)__
    k = len(centroids)

    # assignment step
    distances = np.zeros((n, k))
    for i in range(n):
        for j in range(k):
            distances[i, j] = np.sum( __(2)__ )
    cluster_assignments = np.argmin(distances, axis=1)

    # Update step
    new_centroids = np.zeros_like(centroids)
    for j in range(k):
        idx = (cluster_assignments == j)
        if __(3)__ > 0:  # if any points are assigned to the cluster
            new_centroids[j] = X[idx].mean(axis=0)
        else:  # keep the center the same
            new_centroids[j] = centroids[j]

    # compute WCSS
    wcss = np.sum(np.sum((X - __(4)__) ** 2))

    return new_centroids, cluster_assignments, wcss

def run_kmeans(X, initial_centroids, max_iter=100):
    centroids = initial_centroids
    prev_wcss = np.inf
    for i in range(max_iter):
        centroids, clusters, wcss = kmeans_step(X, centroids)
        if __(5)__:
            break
        __(6)__
    return centroids, clusters, wcss
```

**Solution:**

1. `X.shape`
2. `(X[i] - centroids[j]) ** 2`
3. `idx.any()`
4. `new_centroids[cluster_assignments]`
5. `wcss == prev_wcss`
6. `prev_wcss = wcss`
