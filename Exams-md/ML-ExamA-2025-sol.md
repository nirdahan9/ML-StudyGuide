# Machine Learning from Data — Exam A (Spring 2025) — with Solutions

**Reichman University**, The Efi Arazi School of Computer Science
**Lecturers:** Prof. Ilan Gronau, Dr. Alon Kipnis · **Time limit:** 3 hours
**Instructions:** Answer 4 out of 5 questions (25 points each). Only the attached formula sheet, a calculator, and a dictionary may be used. Prove or explain all your answers.

---

## Question 1: Linear Regression (25 points)

This question considers **ridge regression**, a variant of linear regression which prioritizes weight vectors with small $L_2$ norm (excluding the bias term $\theta_0$). This property is achieved by minimizing the following loss function for a given dataset $D$:

$$J_\lambda(\theta; D) := \|X\theta - y\|^2 + \lambda\left(\|\theta\|^2 - \theta_0^2\right)$$

where $\theta = (\theta_0, \dots, \theta_p)$ and $\lambda \ge 0$ is a hyperparameter that controls the influence of the $L_2$ term $(\|\theta\|^2 - \theta_0^2)$. Note that standard linear regression is associated with the loss function $J_{\lambda=0}(\theta; D)$.

Items 1–3 below consider the following training data $D$:

| Index | $x_1$ | $x_2$ | $y$ |
|-------|-------|-------|-----|
| 1     | 1     | 2     | 3   |
| 2     | 2     | 0     | 1   |
| 3     | 3     | 1     | 4   |
| 4     | 0     | −1    | −1  |

### Item 1 (2 pts)

Write down the data matrix $X$, such that the product $X\theta$ produces the vector of model responses $\hat{y}$ on all training samples in $D$, with a given parameter vector $\theta$.

**Solution:**

$$X = \begin{bmatrix} 1 & 1 & 2 \\ 1 & 2 & 0 \\ 1 & 3 & 1 \\ 1 & 0 & -1 \end{bmatrix} \qquad \left(\; y = \begin{bmatrix} 3 \\ 1 \\ 4 \\ -1 \end{bmatrix} \;\right)$$

### Item 2 (8 pts)

Argue that for the training data $D$ as specified above, there exist ten scalar values $a_0, a_1, a_2, b_{01}, b_{02}, b_{12}, c_0, c_1, c_2, d$ such that

$$J_\lambda(\theta; D) = a_0\theta_0^2 + a_1\theta_1^2 + a_2\theta_2^2 + b_{01}\theta_0\theta_1 + b_{02}\theta_0\theta_2 + b_{12}\theta_1\theta_2 + c_0\theta_0 + c_1\theta_1 + c_2\theta_2 + d$$

(You may argue this without explicitly computing the values of all ten scalars.) Conclude your argument by reporting the values of $a_1$ and $d$ in terms of the data values in $D$ and the hyperparameter $\lambda$.

**Solution:**

$$\begin{aligned}
J_\lambda(\theta) &= \|X\theta - y\|^2 + \lambda(\|\theta\|^2 - \theta_0^2) = \sum_{i=1}^{4}\Big(\sum_{t=0}^{2} X_{i,t}\theta_t - y_i\Big)^2 + \lambda\sum_{t=1}^{2}\theta_t^2 \\
&= (\theta_0 + \theta_1 + 2\theta_2 - 3)^2 + (\theta_0 + 2\theta_1 - 1)^2 + (\theta_0 + 3\theta_1 + \theta_2 - 4)^2 + (\theta_0 - \theta_2 + 1)^2 + \lambda(\theta_1^2 + \theta_2^2)
\end{aligned}$$

This is a polynomial of degree 2 in $(\theta_0, \theta_1, \theta_2)$, so it is of the stated form (arguments such as "this is a quadratic expression" are acceptable). Without expanding the full expression we can read off:

$$a_0 = 4,\quad a_1 = 1^2 + 2^2 + 3^2 + \lambda,\quad a_2 = 2^2 + 1 + 1 + \lambda,\quad d = 3^2 + 1^1 + 4^2 + 1^1$$

In particular: $\boxed{a_1 = 14 + \lambda}$ and $\boxed{d = 27}$.

### Item 3 (8 pts)

Suppose the hyperparameter $\lambda$ is fixed. We wish to use gradient descent to find the weight vector $\theta^*$ that minimizes $J_\lambda(\theta)$.

**a.** Express the gradient of $J_\lambda(\theta; D)$ in terms of the parameter vector $\theta$, the data matrix $X$, the response vector $y$, and $\lambda$.

**b.** Evaluate one iteration of the gradient descent algorithm on the dataset $D$ specified above assuming learning rate $\eta = 0.1$, $\lambda = 1$, and an initial parameter vector $\theta = (0,0,0)$. Your answer here should be numerical.

**Solution:**

**(a)** Let $X_t$ denote the $t$'th column of $X$ (for $t \in \{0,1,2\}$). The partial derivatives of $J_\lambda(\theta) = \|X\theta - y\|^2 + \lambda(\|\theta\|^2 - \theta_0^2)$ are:

$$\frac{\partial J_\lambda}{\partial \theta_0} = 2(X\theta - y)^\top X_0, \qquad
\frac{\partial J_\lambda}{\partial \theta_1} = 2(X\theta - y)^\top X_1 + 2\lambda\theta_1, \qquad
\frac{\partial J_\lambda}{\partial \theta_2} = 2(X\theta - y)^\top X_2 + 2\lambda\theta_2$$

The gradient is a vector of these three partial derivatives:

$$\nabla J_\lambda(\theta) = 2X^\top(X\theta - y) + 2\lambda\,(0, \theta_1, \theta_2)$$

**(b)** With the initial parameter vector $\theta = (0,0,0)$:

$$\nabla J_\lambda(0,0,0) = 2X^\top(X(0,0,0) - y) + 2\lambda(0,0,0) = -2X^\top y
= -2 \begin{bmatrix} 1 & 1 & 1 & 1 \\ 1 & 2 & 3 & 0 \\ 2 & 0 & 1 & -1 \end{bmatrix} \begin{bmatrix} 3 \\ 1 \\ 4 \\ -1 \end{bmatrix}
= -2 \begin{bmatrix} 3+1+4-1 \\ 3+2+12-0 \\ 6+0+4+1 \end{bmatrix} = (-14, -34, -22)$$

So the updated parameter vector is:

$$\theta \leftarrow (0,0,0) - \eta\,\nabla J_\lambda(0,0,0) = (0,0,0) - 0.1\cdot(-14,-34,-22) = (\mathbf{1.4},\ \mathbf{3.4},\ \mathbf{2.2})$$

### Item 4 (7 pts)

The code below implements a process for finding a value for the hyperparameter $\lambda$ using cross validation. This code, however, contains several errors. Find at least 3 errors and propose a way to fix them. Assume that lines 9–15 do not contain errors.

```python
# Assume here an implementation of the solver you described in the previous item.
def solve_ridge_regression(X, y, lmd):
    ...

def ridge_reg_best_lmd_cv(X, y, lmd_values, k=5):
    n = X.shape[1]                                                      # 1
    best_lmd = None                                                     # 2
                                                                        # 3
    min_cv_risk = np.inf                                                # 4
    for lmd in lmd_values:                                              # 5
        # find cv risk for each fold                                    # 6
        lo_risk = []                                                    # 7
        for i in range(k):                                              # 8
            left_out_indices = np.arange(n)[i::k]                       # 9
            X_train = X[[i for i in range(n) if i not in left_out_indices], :]   # 10
            y_train = y[[i for i in range(n) if i not in left_out_indices]]      # 11
            X_val = X[left_out_indices, :]                              # 12
            y_val = y[left_out_indices]                                 # 13
                                                                        # 14
            w_star = solve_ridge_regression(X_train, y_train, lmd)      # 15
            y_pred = X_train @ w_star                                   # 16
            risk = np.sum((y_val - y_pred) ** 2) + lmd * np.sum(w_star[1:] ** 2) # 17
            lo_risk.append(risk)                                        # 18
                                                                        # 19
        if risk < min_cv_risk:                                          # 20
            min_cv_risk = np.mean(lo_risk)                              # 21
            best_lmd = lmd                                              # 22
                                                                        # 23
    return best_lmd                                                     # 24
```

**Solution:**

- **Error 1 — line 1:** `n = X.shape[1]` should be `n = X.shape[0]`.
- **Error 2 — line 16:** `y_pred = X_train @ w_star` should be `y_pred = X_val @ w_star`.
- **Error 3 — line 17:** `risk = np.sum((y_val - y_pred) ** 2) + lmd * np.sum(w_star[1:] ** 2)` should be `risk = np.sum((y_val - y_pred) ** 2)`, because we care about the squared error loss, without the $L_2$ term.
- **Error 4 — line 20:** `if risk < min_cv_risk` should be `if np.mean(lo_risk) < min_cv_risk`, because the CV risk is the average over all iterations, and `risk` is only the last risk computed.

---

## Question 2: Clustering (25 points)

Anna and Zack are interested in clustering the following dataset with ten samples in $\mathbb{R}^2$:

| Sample id | $x_1$ | $x_2$ |
|-----------|-------|-------|
| 1         | 1     | 1     |
| 2         | 1.5   | 2     |
| 3         | 4     | 4     |
| 4         | 4.5   | 4.5   |
| 5         | 4.5   | 5     |
| 6         | 6     | 5     |
| 7         | 7     | 6     |
| 8         | 9.5   | 7.5   |
| 9         | 10    | 8     |
| 10        | 11    | 9     |

*Figure: a scatter plot of the ten samples, showing three visible groups — samples 1–2 at the bottom-left, samples 3–7 in the middle, and samples 8–10 at the top-right.*

### Item 1 (2 pts)

They start by executing the K-means algorithm on the dataset to partition it into $k=2$ clusters. Each of them executed the algorithm separately, and they obtained two different clustering solutions. Zack claims that Anna must have made a mistake, while Anna says it's possible to get two different solutions when running K-means on the same dataset with the same $k$. Who is right? Explain based on general properties of the K-means algorithm.

**Solution:** Anna is right. K-means can converge to different clustering solutions from different initializations of the cluster centroids.

### Item 2 (4 pts)

How can Zack and Anna decide which clustering solution is better? Describe the calculations in detail and explain why this is a useful way to compare clustering solutions produced by K-means.

**Solution:** Compare the within-cluster sum of squares (WCSS):

1. For each of the $k=2$ clusters in the given solution, calculate the cluster centroid: $\mu_j = \frac{1}{|C_j|}\sum_{i \in C_j} x_i$
2. Compute $\text{WCSS} = \sum_{j=1}^{k}\sum_{i \in C_j} \|x_i - \mu_j\|^2$

The solution with the smaller WCSS is the better one.

### Item 3 (8 pts)

Anna and Zack wish to find a good value for $k$. They execute K-means with $k = 2, 3, 4$ (finding an optimal solution per $k$), and plot the WCSS of the best solution for each $k$. Of three plots (A–C), determine the most plausible for this dataset. Justify your answer.

*Figure: three line plots of WCSS vs. $k \in \{2,3,4\}$. Plot A decreases steeply from $k=2$ to $k=3$ and then flattens (an "elbow" at $k=3$); Plot B decreases at a roughly constant rate; Plot C decreases and then increases between $k=3$ and $k=4$.*

**Solution:** **Plot A is the most plausible one.**

- Plot C is implausible because it shows an increase in WCSS between $k=3$ and $k=4$, and WCSS should decrease with $k$.
- The dataset has three visible clusters ({1,2}; {3–7}; {8–10}), so we expect the WCSS reduction for $k = 3 \to 4$ to be smaller than for $k = 2 \to 3$. Plot B shows a similar decrease in both steps, which is why it is less plausible than Plot A, which has an "elbow" at $k=3$.

### Item 4 (6 pts)

Anna suggests using **agglomerative hierarchical clustering** with the Manhattan distance ($L_1$) and **single linkage**:

$$d(C_1, C_2) = \min_{x_1 \in C_1,\, x_2 \in C_2} d(x_1, x_2)$$

Describe the computations done in the first three iterations of the algorithm on this dataset. For each iteration, specify the two clusters being merged and the distances between the newly merged cluster and all other clusters. (No need to write the entire distance matrix before the first iteration.)

**Solution:**

**1st iteration:** samples 4 and 5 are the closest to each other: $\|(4.5,4.5)-(4.5,5)\|_1 = \|(0,-0.5)\|_1 = 0.5$. There is no other pair at this distance or smaller. We merge 4 and 5 into cluster {4,5}. Distances from {4,5} to all other clusters:

| Sample $i$    | 1 | 2   | 3 | 6   | 7   | 8   | 9   | 10   |
|---------------|---|-----|---|-----|-----|-----|-----|------|
| $D(\{4,5\},i)$| 7 | 5.5 | 1 | 1.5 | 3.5 | 7.5 | 8.5 | 10.5 |

**2nd iteration:** cluster {4,5} and sample 3 are the closest: $D(\{4,5\},3) = 1$. (There is one pair of samples this close — samples 8, 9 — and no pair closer.) We merge them into cluster {3,4,5}. Distances:

| Sample $i$      | 1 | 2   | 6   | 7   | 8   | 9   | 10   |
|-----------------|---|-----|-----|-----|-----|-----|------|
| $D(\{3,4,5\},i)$| 6 | 4.5 | 1.5 | 3.5 | 7.5 | 8.5 | 10.5 |

**3rd iteration:** samples 8 and 9 are the closest: $\|(9.5,7.5)-(10,8)\|_1 = \|(-0.5,-0.5)\|_1 = 1.0$. We merge 8 and 9 into cluster {8,9}. Distances:

| Cluster $i$    | 1  | 2    | {3,4,5} | 6   | 7 | 10 |
|----------------|----|------|---------|-----|---|----|
| $D(\{8,9\},i)$ | 15 | 13.5 | 7.5     | 3.5 | 2 | 2  |

### Item 5 (5 pts)

Anna wishes to share with Zack the solutions with $k=2$ and $k=3$ clusters implied by her hierarchical clustering. Specify the two clustering solutions and explain. (There is no need to execute the entire algorithm; base your answer on direct observations of the dataset and properties of the algorithm.)

**Solution:**

The solution with $k=3$ clusters is: **{1,2} ; {3–7} ; {8–10}**. These are the three visible clusters in the dataset. The smallest distance between a pair of samples from two of these three clusters is 4 (samples 7 and 8), and every sample has at least one sample at distance < 4 within its own cluster. Therefore, agglomerative clustering with single linkage will not pair up samples between clusters before these three clusters are fully formed.

The solution with $k=2$ clusters is: **{1,2} ; {3–10}**. Given the $k=3$ solution, the $k=2$ solution is obtained by merging the two closest of the three clusters:

$$D(\{1,2\},\{3\text{–}7\}) = D(2,3) = 4.5 \qquad ; \qquad D(\{3\text{–}7\},\{8\text{–}10\}) = D(7,8) = 4$$

So clusters {3–7} and {8–10} are merged into {3–10}.

---

## Question 3: Decision Trees (25 points)

Items 1–3 consider the following training dataset with three binary attributes $X_1, X_2, X_3$ and a binary class label $Y \in \{+,-\}$:

| $X_1$ | $X_2$ | $X_3$ | $Y$ |
|-------|-------|-------|-----|
| 0     | 0     | 0     | −   |
| 1     | 0     | 1     | +   |
| 1     | 1     | 0     | +   |
| 1     | 1     | 1     | −   |

### Item 1 (3 pts)

Is there a decision tree of depth 1 (root node and its children) that classifies the training data with zero training error? If so, specify it; otherwise, explain why not.

**Solution:** There is no such tree, because splitting the dataset according to any single feature leads to at least one impure child:

- Splitting on $X_1$: the child $X_1=1$ has two positive samples (2nd and 3rd) and one negative sample (4th), so the negative sample is misclassified.
- Splitting on $X_2$: the child $X_2=1$ has one positive (3rd) and one negative (4th) sample, so one of them is misclassified. (The child $X_2=0$ also has a classification error.)
- Splitting on $X_3$: the child $X_3=1$ has one positive (2nd) and one negative (4th) sample, so one of them is misclassified. (The child $X_3=0$ also has a classification error.)

### Item 2 (10 pts)

Find a decision tree of minimum depth that achieves zero error on the training data.

**Solution:** **Any decision tree that uses the two features $X_2$ and $X_3$ will have zero training error.** The tree can split on $X_2$ at the root and on $X_3$ in the two child nodes, or split on $X_3$ at the root and on $X_2$ in the two children. Such a tree has four leaves corresponding to all four combinations of values for $X_2$ and $X_3$, and the four training samples have different combinations of these values — so each is mapped to a different leaf associated with its class label. Note that any depth-2 decision tree that uses $X_1$ will have classification errors. Also note that $X_1$ leads to the largest impurity reduction, so the greedy tree-construction algorithm does not find a depth-2 tree with zero training error.

### Item 3 (2 pts)

Describe a test instance $(x_1, x_2, x_3, y)$ that the tree from Item 2 would classify **incorrectly**. The feature vector $(x_1,x_2,x_3)$ must not be present in the training data.

**Solution:** There are four such test instances: $(1,0,0,+)$, $(0,0,1,-)$, $(0,1,0,-)$, $(0,0,0,+)$. These are obtained by taking a training sample, keeping its values for $X_2$ and $X_3$, flipping the class label (to obtain an incorrect classification), and flipping the value of $X_1$ (so that the features are not matched in the training set).

---

Items 4–5 consider a different training dataset with ten binary attributes $X_1 \dots X_{10}$ and a binary class label $Y \in \{+,-\}$. We examine the information gain measure for evaluating goodness-of-split:

$$\text{IG}(S, A) = H(S) - \sum_{v \in \text{Values}(A)} \frac{|S_v|}{|S|} H(S_v)$$

**Reminder:** $S$ is the subset of training data associated with the parent node, $H(S)$ is the entropy impurity measure, $A$ is a candidate attribute for splitting $S$, and $S_v$ is the subset of $S$ of all samples in which attribute $A$ takes the value $v$. The entropy of a distribution over $k$ elements with probabilities $p_1, \dots, p_k$ is $H(p_1,\dots,p_k) = \sum_{j=1}^{k} -p_j \log(p_j)$.

Say that at a certain stage of constructing the tree, we consider splitting a node associated with subset $S$ based on feature $X_7$. For $a \in \{0,1\}$, let $n_a, p_a$ be the number of negative and positive samples in $S$ (respectively) in which $X_7 = a$.

### Item 4 (5 pts)

Express $\text{IG}(S, X_7)$ using $n_0, p_0, p_1, n_1$.

**Solution:** First, $|S_0| = p_0 + n_0$, $|S_1| = p_1 + n_1$, and $|S| = p_0 + p_1 + n_0 + n_1$. Then:

$$H(S_0) = -\frac{p_0}{p_0+n_0}\log\left(\frac{p_0}{p_0+n_0}\right) - \frac{n_0}{p_0+n_0}\log\left(\frac{n_0}{p_0+n_0}\right)$$

since $\frac{p_0}{p_0+n_0}$ and $\frac{n_0}{p_0+n_0}$ are the fractions of positive and negative samples in $S_0$. Similarly:

$$H(S_1) = -\frac{p_1}{p_1+n_1}\log\left(\frac{p_1}{p_1+n_1}\right) - \frac{n_1}{p_1+n_1}\log\left(\frac{n_1}{p_1+n_1}\right)$$

$$H(S) = -\frac{p_0+p_1}{p_0+p_1+n_0+n_1}\log\left(\frac{p_0+p_1}{p_0+p_1+n_0+n_1}\right) - \frac{n_0+n_1}{p_0+p_1+n_0+n_1}\log\left(\frac{n_0+n_1}{p_0+p_1+n_0+n_1}\right)$$

So:

$$\begin{aligned}
\text{IG}(S, X_7) &= H(S) - \frac{|S_0|}{|S|}H(S_0) - \frac{|S_1|}{|S|}H(S_1) \\
&= -\frac{p_0+p_1}{p_0+p_1+n_0+n_1}\log\left(\frac{p_0+p_1}{p_0+p_1+n_0+n_1}\right) - \frac{n_0+n_1}{p_0+p_1+n_0+n_1}\log\left(\frac{n_0+n_1}{p_0+p_1+n_0+n_1}\right) \\
&\quad + \frac{p_0}{p_0+p_1+n_0+n_1}\log\left(\frac{p_0}{p_0+n_0}\right) + \frac{n_0}{p_0+p_1+n_0+n_1}\log\left(\frac{n_0}{p_0+n_0}\right) \\
&\quad + \frac{p_1}{p_0+p_1+n_0+n_1}\log\left(\frac{p_1}{p_1+n_1}\right) + \frac{n_1}{p_0+p_1+n_0+n_1}\log\left(\frac{n_1}{p_1+n_1}\right)
\end{aligned}$$

### Item 5 (5 pts)

Prove the following claim:

$$\frac{n_0}{n_0+p_0} = \frac{n_1}{n_1+p_1} \;\Rightarrow\; \text{IG}(S, X_7) = 0$$

In other words, if the class proportions are identical in the two "branches" of the split, then the information gain is zero.

**Solution:** If $\frac{n_0}{n_0+p_0} = \frac{n_1}{n_1+p_1}$, then also $\frac{p_0+p_1}{p_0+p_1+n_0+n_1} = \frac{p_0}{p_0+n_0} = \frac{p_1}{p_1+n_1}$. Call this ratio $r$. Then:

$$\begin{aligned}
\text{IG}(S, X_7) &= -r\log(r) - (1-r)\log(1-r) \\
&\quad + r\,\frac{p_0}{p_0+p_1}\log(r) + (1-r)\,\frac{n_0}{n_0+n_1}\log(1-r) \\
&\quad + r\,\frac{p_1}{p_0+p_1}\log(r) + (1-r)\,\frac{n_1}{n_0+n_1}\log(1-r) \\
&= r\log(r)\left(-1 + \frac{p_0}{p_0+p_1} + \frac{p_1}{p_0+p_1}\right) + (1-r)\log(1-r)\left(-1 + \frac{n_0}{n_0+n_1} + \frac{n_1}{n_0+n_1}\right) = 0
\end{aligned}$$

---

## Question 4: Linear Classification (25 points)

Items 1–2 consider the following training dataset and the Perceptron algorithm:

| Sample     | $X_1$ | $X_2$ | $X_3$ | $Y$ |
|------------|-------|-------|-------|-----|
| $x^{(1)}$  | 1     | 1     | 0     | 1   |
| $x^{(2)}$  | −1    | 0     | 2     | −1  |
| $x^{(3)}$  | 2     | 1     | 1     | 1   |
| $x^{(4)}$  | 0     | −1    | 1     | −1  |

### Item 1 (8 pts)

We initialize the weights of a linear classifier as $w_0 = -1$, $w_1 = w_2 = w_3 = 0$, and execute one iteration of the Perceptron algorithm by traversing the training samples $x^{(1)}, \dots, x^{(4)}$ once (in that order). Describe the updates to $w = (w_0, w_1, w_2, w_3)$ in this iteration, assuming a learning rate of $\eta = 0.1$.

**Reminder** — one iteration of the Perceptron algorithm: for each training sample $(x^{(i)}, y^{(i)}) \in D$, compute $\hat{y}^{(i)}$; if $\hat{y}^{(i)} \ne y^{(i)}$, update $w \leftarrow w + \Delta w$ where $\Delta w = -\eta(\hat{y}^{(i)} - y^{(i)})x^{(i)}$.

**Solution:** We add the bias term to each sample: $x^{(1)} = [1,1,1,0]$, $x^{(2)} = [1,-1,0,2]$, $x^{(3)} = [1,2,1,1]$, $x^{(4)} = [1,0,-1,1]$.

**$i=1$:**
- $w^\top x^{(1)} = (-1)(1) + 0 + 0 + 0 = -1$
- $\hat{y}^{(1)} = \text{sign}(-1) = -1 \ne 1 = y^{(1)}$
- $\Delta w = -0.1\cdot(-1-1)\cdot[1,1,1,0] = [0.2, 0.2, 0.2, 0]$
- $w \leftarrow [-1,0,0,0] + [0.2,0.2,0.2,0] = [-0.8, 0.2, 0.2, 0]$

**$i=2$:**
- $w^\top x^{(2)} = -0.8 - 0.2 + 0 + 0 = -1$
- $\hat{y}^{(2)} = \text{sign}(-1) = -1 = y^{(2)}$ → weights are not updated: $w = [-0.8, 0.2, 0.2, 0]$

**$i=3$:**
- $w^\top x^{(3)} = -0.8 + 0.4 + 0.2 + 0 = -0.2$
- $\hat{y}^{(3)} = \text{sign}(-0.2) = -1 \ne 1 = y^{(3)}$
- $\Delta w = -0.1\cdot(-1-1)\cdot[1,2,1,1] = [0.2, 0.4, 0.2, 0.2]$
- $w \leftarrow [-0.8,0.2,0.2,0] + [0.2,0.4,0.2,0.2] = [-0.6, 0.6, 0.4, 0.2]$

**$i=4$:**
- $w^\top x^{(4)} = -0.6 + 0 - 0.4 + 0.2 = -0.8$
- $\hat{y}^{(4)} = \text{sign}(-0.8) = -1 = y^{(4)}$ → weights are not updated: $w = [-0.6, 0.6, 0.4, 0.2]$

### Item 2 (3 pts)

What is the predicted label of each of the training samples $x^{(1)}, \dots, x^{(4)}$ **after** the Perceptron iteration computed in Item 1?

**Solution:**

- $w^\top x^{(1)} = -0.6 + 0.6 + 0.4 + 0 = 0.4 \Rightarrow \hat{y}^{(1)} = \mathbf{1}$
- $w^\top x^{(2)} = -0.6 - 0.6 + 0 + 0.4 = -0.8 \Rightarrow \hat{y}^{(2)} = \mathbf{-1}$
- $w^\top x^{(3)} = -0.6 + 1.2 + 0.4 + 0.2 = 1.2 \Rightarrow \hat{y}^{(3)} = \mathbf{1}$
- $w^\top x^{(4)} = -0.6 + 0 - 0.4 + 0.2 = -0.8 \Rightarrow \hat{y}^{(4)} = \mathbf{-1}$

---

Items 3–4 consider the following training dataset and a logistic regression classifier:

| Sample      | $X_1$ | $X_2$ | $Y$  |
|-------------|-------|-------|------|
| $x^{(1)}$   | 1.5   | 0.8   | blue |
| $x^{(2)}$   | 2     | 1.2   | blue |
| $x^{(3)}$   | 3     | 0.9   | blue |
| $x^{(4)}$   | 4     | 1.1   | blue |
| $x^{(5)}$   | 4.8   | 0.7   | blue |
| $x^{(6)}$   | 5.2   | 1.3   | red  |
| $x^{(7)}$   | 6.5   | 0.9   | red  |
| $x^{(8)}$   | 7.5   | 1.1   | red  |
| $x^{(9)}$   | 8.5   | 1.2   | red  |
| $x^{(10)}$  | 9.0   | 0.8   | red  |

### Item 3 (2 pts)

Before training the logistic regression classifier on the dataset above, which transformation should be applied to the target variable $y$?

a. Convert blue/red to −1/1  b. Convert blue/red to 1/0  c. Convert blue/red to 0/1  d. Options (b) and (c) are both valid

**Solution:** Option **d** is the correct one.

### Item 4 (7 pts)

A logistic regression classifier trained on this dataset produces the following conditional probabilities $P(y^{(i)} = \text{red}\,|\,x^{(i)})$:

| Sample | $P(\text{red}\,\|\,x)$ | Sample | $P(\text{red}\,\|\,x)$ |
|--------|------|--------|------|
| $x^{(1)}$ | 0.15 | $x^{(6)}$ | 0.45 |
| $x^{(2)}$ | 0.25 | $x^{(7)}$ | 0.55 |
| $x^{(3)}$ | 0.35 | $x^{(8)}$ | 0.75 |
| $x^{(4)}$ | 0.65 | $x^{(9)}$ | 0.4  |
| $x^{(5)}$ | 0.85 | $x^{(10)}$ | 0.9 |

Draw the ROC curve of this classifier by calculating and plotting 10 points associated with the thresholds $0.1, 0.2, \dots, 1$. Describe all required computations. **Reminder:** $\text{TPR} = \frac{TP}{TP+FN}$, $\text{FPR} = \frac{FP}{FP+TN}$.

**Solution:** We consider as "positive" the samples for which $P(y^{(i)}=\text{red}\,|\,x^{(i)}) \ge \text{thres}$. TPs are "red" samples above the threshold and FPs are "blue" samples above the threshold. (It is also acceptable to use $>$ instead of $\ge$, or to select "blue" as the positive class.)

| thres | Predicted positive | TP | FP | TN | FN | TPR | FPR |
|-------|---------------------|----|----|----|----|-----|-----|
| 0.1 | $x^{(1)},x^{(2)},x^{(3)},x^{(4)},x^{(5)},x^{(6)},x^{(7)},x^{(8)},x^{(9)},x^{(10)}$ | 5 | 5 | 0 | 0 | 1 | 1 |
| 0.2 | $x^{(3)},x^{(4)},x^{(5)},x^{(6)},x^{(7)},x^{(8)},x^{(9)},x^{(10)}$ | 5 | 4 | 1 | 0 | 1 | 0.8 |
| 0.3 | $x^{(4)},x^{(5)},x^{(6)},x^{(7)},x^{(8)},x^{(9)},x^{(10)}$ | 5 | 3 | 2 | 0 | 1 | 0.6 |
| 0.4 | $x^{(4)},x^{(5)},x^{(7)},x^{(8)},x^{(9)},x^{(10)}$ | 5 | 2 | 3 | 0 | 1 | 0.4 |
| 0.5 | $x^{(4)},x^{(5)},x^{(7)},x^{(8)},x^{(10)}$ | 3 | 2 | 3 | 2 | 0.6 | 0.4 |
| 0.6 | $x^{(4)},x^{(5)},x^{(8)},x^{(10)}$ | 2 | 2 | 3 | 3 | 0.4 | 0.4 |
| 0.7 | $x^{(5)},x^{(8)},x^{(10)}$ | 2 | 1 | 4 | 3 | 0.4 | 0.2 |
| 0.8 | $x^{(8)},x^{(10)}$ | 1 | 1 | 4 | 4 | 0.2 | 0.2 |
| 0.9 | $x^{(10)}$ | 1 | 0 | 5 | 4 | 0.2 | 0 |
| 1   | None | 0 | 0 | 5 | 5 | 0 | 0 |

*Figure: the ROC curve plots these 10 (FPR, TPR) points, forming a staircase from (0,0) at $T=1$ up through (0, 0.2), (0.2, 0.2), (0.2, 0.4), (0.4, 0.4), (0.4, 0.6), (0.4, 1), and along the top to (1,1) at $T=0.1$; the diagonal dashed line represents a random classifier.*

### Item 5 (5 pts)

Below is Python code implementing gradient descent for minimizing the Binary Cross-Entropy (BCE) loss of a logistic regression classifier. Complete the four blank expressions (labeled 1–4).

```python
import __(1)__ as np

def sigmoid(z):
    return __(2)__

def logistic_regression_gd(X, y, eta, num_steps):
    # Add bias column
    X_with_bias = np.concatenate((np.ones((X.shape[0], 1)), X), axis=1)

    # Initialize weights
    w = np.zeros(X_with_bias.shape[1])

    for step in range(num_steps):
        z = __(3)__
        y_hat = sigmoid(z)
        grad = X_with_bias.T @ (y_hat - y)
        w = __(4)__

    return w
```

**Solution:**

1. `numpy`
2. `1 / (1 + np.exp(-z))`
3. `X_with_bias @ w`
4. `w - eta * grad`

---

## Question 5: Bayesian Learning (25 points)

A botanist studies two similar species of flowers, Afloris and Bifloris. She wishes to classify them based on two features: color and number of petals. She collected 20 samples in a field in Herzliya park:

| Sample id | Color ($X_1$) | Num petals ($X_2$) | Species ($y$) |
|-----------|---------------|--------------------|---------------|
| 1  | p (purple) | 3 | A (Afloris)  |
| 2  | p (purple) | 5 | A (Afloris)  |
| 3  | r (red)    | 3 | A (Afloris)  |
| 4  | r (red)    | 4 | A (Afloris)  |
| 5  | r (red)    | 4 | A (Afloris)  |
| 6  | r (red)    | 4 | A (Afloris)  |
| 7  | r (red)    | 4 | A (Afloris)  |
| 8  | r (red)    | 5 | A (Afloris)  |
| 9  | p (purple) | 3 | B (Bifloris) |
| 10 | p (purple) | 3 | B (Bifloris) |
| 11 | p (purple) | 3 | B (Bifloris) |
| 12 | p (purple) | 3 | B (Bifloris) |
| 13 | p (purple) | 3 | B (Bifloris) |
| 14 | p (purple) | 4 | B (Bifloris) |
| 15 | p (purple) | 4 | B (Bifloris) |
| 16 | p (purple) | 4 | B (Bifloris) |
| 17 | r (red)    | 3 | B (Bifloris) |
| 18 | r (red)    | 5 | B (Bifloris) |
| 19 | r (red)    | 5 | B (Bifloris) |
| 20 | r (red)    | 5 | B (Bifloris) |

### Item 1 (5 pts)

Train a naïve Bayes classifier on this dataset. The parameters are the prior probabilities $\pi_j$ for $j \in \{A, B\}$ and the class-conditional probabilities $p(X_t = a | y = j)$ for $j \in \{A,B\}$, $t \in \{1,2\}$, and $a$ in the value set of feature $X_t$. Estimate these probabilities assuming feature values are unordered (multinomial conditional distributions). No need for Laplace smoothing or MLE proofs.

**Solution:**

$$\pi_A = \frac{8}{20} = 0.4 \qquad ; \qquad \pi_B = \frac{12}{20} = 0.6$$

| Conditional | $y = A$ | $y = B$ |
|-------------|---------|---------|
| $p(x_1 = \text{p}\mid y)$ | $2/8 = 0.25$ | $8/12 = 2/3 \approx 0.667$ |
| $p(x_1 = \text{r}\mid y)$ | $6/8 = 0.75$ | $4/12 = 1/3 \approx 0.333$ |
| $p(x_2 = 3\mid y)$ | $2/8 = 0.25$ | $6/12 = 0.50$ |
| $p(x_2 = 4\mid y)$ | $4/8 = 0.50$ | $3/12 = 0.25$ |
| $p(x_2 = 5\mid y)$ | $2/8 = 0.25$ | $3/12 = 0.25$ |

### Item 2 (5 pts)

Use the trained naïve Bayes classifier to predict the species of two test samples:

| Sample id | Color ($X_1$) | Num petals ($X_2$) |
|-----------|---------------|--------------------|
| 21 | p (purple) | 5 |
| 22 | r (red)    | 3 |

For each test sample, compute the posterior probability of each species and predict via MAP classification.

**Solution:**

**Sample 21** ($x_1 = \text{p}$, $x_2 = 5$):
- Joint with $y=A$: $\pi_A \cdot p(x_1{=}\text{p}|A)\cdot p(x_2{=}5|A) = 0.4 \times 0.25 \times 0.25 = 0.025$
- Joint with $y=B$: $0.6 \times \frac{2}{3} \times 0.25 = 0.1$
- Marginal: $0.025 + 0.1 = 0.125$
- Posterior for A: $\frac{0.025}{0.125} = 0.2$; posterior for **B**: $\frac{0.1}{0.125} = 0.8$ ← **the MAP**

**Sample 22** ($x_1 = \text{r}$, $x_2 = 3$):
- Joint with $y=A$: $0.4 \times 0.75 \times 0.25 = 0.075$
- Joint with $y=B$: $0.6 \times \frac{1}{3} \times 0.5 = 0.1$
- Marginal: $0.075 + 0.1 = 0.175$
- Posterior for A: $\frac{0.075}{0.175} = \frac{3}{7} \approx 0.429$; posterior for **B**: $\frac{0.1}{0.175} = \frac{4}{7} \approx 0.571$ ← **the MAP**

### Item 3 (3 pts)

Both test samples were classified as the same species. Specify a combination of features (color and number of petals) that results in a MAP classification of the other species. Justify with computations.

**Solution:** Consider a sample with $x_1 = \text{r}$, $x_2 = 4$:
- Joint with $y=A$: $0.4 \times 0.75 \times 0.5 = 0.15$
- Joint with $y=B$: $0.6 \times \frac{1}{3} \times 0.25 = 0.05$
- Marginal: $0.15 + 0.05 = 0.2$
- Posterior for **A**: $\frac{0.15}{0.2} = 0.75$ ← **the MAP**; posterior for B: $0.25$

### Item 4 (7 pts)

The botanist realized that test samples 21–22 were collected from a different field than the training samples, so she doubts the priors estimated in Item 1. Show that the classification results in Item 2 remain unchanged for a wide range of priors: specify the range of prior probabilities for which both predictions remain unchanged. Justify.

**Solution:** The two predictions remain unchanged as long as $\pi_A \in \left[0, \frac{8}{17}\right) \approx [0, 0.471)$ and $\pi_B \in \left(\frac{9}{17}, 1\right] \approx (0.529, 1]$.

**Explanation:** Decreasing $\pi_A$ from its estimated value of 0.4 will not change the predictions, because both samples were classified as B, and decreasing $\pi_A$ cannot switch a MAP prediction from B to A. So we need the largest value of $\pi_A$ that maintains both predictions. Between the two samples, sample 22 is the one whose prediction is most sensitive to the prior, because its class posteriors are closer to each other (0.571 : 0.429 vs. 0.8 : 0.2 for sample 21). We examine its likelihoods:

- Likelihood of $y=A$: $p(x_1{=}\text{r}|A) \times p(x_2{=}3|A) = 0.75 \times 0.25 = \frac{3}{16}$
- Likelihood of $y=B$: $p(x_1{=}\text{r}|B) \times p(x_2{=}3|B) = \frac{1}{3} \times 0.5 = \frac{1}{6}$

To even up the posteriors we would need the inverse ratio between priors: $\pi_A : \pi_B = \frac{1}{6} : \frac{3}{16} = \frac{16}{18} = \frac{8}{9}$. So as long as $\pi_A < \frac{8}{17} \approx 0.471$ and $\pi_B > \frac{9}{17} \approx 0.529$:

$$\pi_A \cdot p(x_1{=}\text{r}|A)\, p(x_2{=}3|A) < \frac{8}{17}\times 0.75 \times 0.25 = \frac{3}{34}
\qquad ; \qquad
\pi_B \cdot p(x_1{=}\text{r}|B)\, p(x_2{=}3|B) > \frac{9}{17}\times \frac{1}{3} \times 0.5 = \frac{3}{34}$$

This guarantees that the MAP of sample 22 remains $y = B$.

### Item 5 (5 pts)

The botanist tells you there are different costs for different classification errors:

- Classifying an Afloris flower as Bifloris costs $\lambda_{BA} = 2$
- Classifying a Bifloris flower as Afloris costs $\lambda_{AB} = 1$

For each of the test samples 21–22, specify the prediction that minimizes the classification risk under the model from Item 1 and these costs. Justify with calculations.

**Solution:**

**Sample 21** ($x_1=\text{p}$, $x_2=5$): posteriors are 0.2 (A) and 0.8 (B). Predicting A gives expected risk $0.8 \times \lambda_{AB} = 0.8$; predicting B gives expected risk $0.2 \times \lambda_{BA} = 0.4$. The risk-minimizing prediction is **class B** (also the MAP prediction).

**Sample 22** ($x_1=\text{r}$, $x_2=3$): posteriors are $\frac{3}{7}$ (A) and $\frac{4}{7}$ (B). Predicting A gives expected risk $\frac{4}{7}\times\lambda_{AB} = \frac{4}{7} \approx 0.571$*; predicting B gives expected risk $\frac{3}{7}\times\lambda_{BA} = \frac{6}{7} \approx 0.857$. The risk-minimizing prediction is **class A** (whereas the MAP prediction is B).

*\*Note: the original solution sheet writes 0.429 here, but $4/7 \approx 0.571$; the conclusion (predict A) is unchanged since $4/7 < 6/7$.*
