# Course Recap and Exam Prep

*Source: Recitation 13 slide deck — "13 ExamPrep.pdf" (32 pages).*

## Agenda

- Linear Regression
- Decision Trees
- Linear Classification
- KNN
- K-Means
- Bayes\MAP Classifiers
- General Questions

## Linear Regression

- Let $D = \left(\{x^{(1)}, y_1\}, \{x^{(2)}, y_2\}, \dots, \{x^{(n)}, y_n\}\right)$ denote our training set, where $x^{(i)} \in \mathbb{R}^p$ and $y_i \in \mathbb{R}$.
- The objective:

$$w_0^*, w^* = \operatorname*{argmin}_{w_0, w} J(w_0, w), \qquad J(w_0, w) = \frac{1}{2m}\sum_{i=1}^{m}\left((w^\top x^{(i)} + w_0) - y_i\right)^2$$

*For simplicity, we use $w$ to denote $(w_0, w) \in \mathbb{R}^{p+1}$.

### Linear Regression — Question 1

**What are the 2 techniques we showed for solving linear regression?**

| Gradient Descent | Analytically using pinv |
|---|---|
| Guess some value for $w$ | Solve $\nabla(\|Xw - y\|^2) = 0$ |
| Repeat until error is small enough: update $w \leftarrow w - \eta \nabla J(w)$ &nbsp;&nbsp; ($\eta$ = learning rate) | Solution: $w = pinv(X)\,y$, where $pinv(X) = (X^\top X)^{-1} X^\top$ |

**Give an argument for preferring pinv.**
- Guaranteed to find global minimum.

**Give an argument for preferring GD.**
- Computationally in-feasible to solve analytically for very large datasets.

### Linear Regression — Question 2

For the rest of the question, assume we decided to go with Gradient Descent.

**Can we change the error function to be:**

$$J(w) = \frac{1}{2n}\sum_{i=1}^{n}\left((w^\top x^{(i)}) - y_i\right)$$

- **No!** This can cause the error to be negative, and so minimizing this value can simply go to $-\infty$.

**Can we change the error function to be:**

$$J(w) = \frac{1}{2n}\sum_{i=1}^{n}\left| (w^\top x^{(i)}) - y_i \right|$$

- **Yes**, but we will need to change the way we compute the gradients, which will be slightly trickier.

## Decision Trees

- Let $D = \left(\{x^{(1)}, y_1\}, \{x^{(2)}, y_2\}, \dots, \{x^{(m)}, y_n\}\right)$ denote our training set, where $x^{(i)} \in \mathbb{R}^p$ and $y_i \in \{1, \dots, c\}$.
- Tree Structure:
  - Each **internal node** (all nodes except the leaves) tests an attribute.
  - Each **branch** corresponds to an attribute value.
  - Each **leaf node** assigns a classification.

*Figure: the classic "play tennis" decision tree — root node tests Outlook (Sunny / Overcast / Rain); the Sunny branch tests Humidity (High → No, Normal → Yes); Overcast → Yes; the Rain branch tests Wind (Strong → No, Weak → Yes). It illustrates internal nodes = attribute tests, branches = attribute values, leaves = classifications.*

### Decision Trees — Question 1

*Figure: a 1-D dataset of 7 points on the x-axis (range roughly 1–4): three blue class$_1$ points at about $x = 1.5, 1.75, 2$; three red class$_0$ points at about $x = 2.75, 3, 3.5$; and one more blue class$_1$ point at about $x = 3.75$ (to the right of the red points).*

**What is the training error of the best DT of depth 1 (single binary split based on threshold)?**
- **1**

**What is the leave-one-out cross validation (LOOCV) error rate of hyperparameter max_depth=1?**
- **1/7**

**What is the training error of the DT obtained by running the tree construction algorithm with max_depth=2?**
- **0**

**What is the LOOCV error rate of hyperparameter max_depth=2?**
- **2/7**

### Decision Trees — Question 2

You've just finished training a DT, and it is getting abnormally bad performance on both your **training** and **test** sets. You know that your implementation has no bugs, so what could be causing the problem?

1. You didn't use post-pruning.
2. **Your tree is too shallow.** *(correct answer — highlighted in the deck)*
3. Your learning rate is too high.
4. You made a bad train-test split.

### Decision Trees — Question 3

**Give an example of data with 2 features where the best decision tree with depth 1 has 50% accuracy on the data, while the tree construction algorithm results in a tree of depth 2 with 100% accuracy.**

*Solution figure: an XOR-style layout of 4 points in the 2-feature plane — a minus at top-left, a plus at top-right, a plus at bottom-left, and a minus at bottom-right. No single axis-aligned split (depth 1) can do better than 50%, but a depth-2 tree separates all four points perfectly.*

## Linear Classification

Consider the training dataset in the table:

| Sample | $X_1$ | $X_2$ | $X_3$ | $Y$ |
|---|---|---|---|---|
| $x^{(1)}$ | 1 | 1 | 0 | 1 |
| $x^{(2)}$ | $-1$ | 0 | 2 | $-1$ |
| $x^{(3)}$ | 2 | 1 | 1 | 1 |
| $x^{(4)}$ | 0 | $-1$ | 1 | $-1$ |

**(1)** Initialize $w_0 = -1,\ w_1 = w_2 = w_3 = 0$; run one round of the Perceptron algorithm with $\eta = 0.1$. Report the resulting weights.
**(2)** Predict the label of each sample at the end of the round.

**Recall the Perceptron algorithm.** For each $(x, y)$:
- compute $\hat{y} = sign(w^\top x)$
- if $\hat{y} \neq y$, then update: $w \leftarrow w - \eta(\hat{y} - y)x$

### (1) One Perceptron round ($\eta = 0.1$), step by step

Add a bias feature to all samples ($x_0^{(i)} = 1$):

| Sample | $X_0$ | $X_1$ | $X_2$ | $X_3$ | $Y$ |
|---|---|---|---|---|---|
| $x^{(1)}$ | 1 | 1 | 1 | 0 | 1 |
| $x^{(2)}$ | 1 | $-1$ | 0 | 2 | $-1$ |
| $x^{(3)}$ | 1 | 2 | 1 | 1 | 1 |
| $x^{(4)}$ | 1 | 0 | $-1$ | 1 | $-1$ |

Initialize weights: $w \leftarrow [-1, 0, 0, 0]$.

**i = 1:** $w^\top x^{(1)} = (-1)(1) + (0)(1) + (0)(1) + (0)(0) = -1$
$\rightarrow \hat{y} = sign(-1) = -1 \neq y = 1$
$\Delta w = -\eta(\hat{y} - y)x^{(1)} = -0.1(-1 - 1)[1,1,1,0] = [0.2, 0.2, 0.2, 0]$
$w \leftarrow [-1,0,0,0] + [0.2,0.2,0.2,0] = [-0.8, 0.2, 0.2, 0]$

**i = 2:** $w^\top x^{(2)} = (-0.8)(1) + (0.2)(-1) + (0.2)(0) + (0)(2) = -1$
$\rightarrow \hat{y} = sign(-1) = -1 = y = -1$
No update ($\hat{y} = y$): $w = [-0.8, 0.2, 0.2, 0]$

**i = 3:** $w^\top x^{(3)} = (-0.8)(1) + (0.2)(2) + (0.2)(1) + (0)(1) = -0.2$
$\rightarrow \hat{y} = sign(-0.2) = -1 \neq y = 1$
$\Delta w = -\eta(\hat{y} - y)x^{(3)} = -0.1(-1 - 1)[1,2,1,1] = [0.2, 0.4, 0.2, 0.2]$
$w \leftarrow [-0.8,0.2,0.2,0] + [0.2,0.4,0.2,0.2] = [-0.6, 0.6, 0.4, 0.2]$

**i = 4:** $w^\top x^{(4)} = (-0.6)(1) + (0.6)(0) + (0.4)(-1) + (0.2)(1) = -0.8$
$\rightarrow \hat{y} = sign(-0.8) = -1 = y = -1$
No update ($\hat{y} = y$): $w = [-0.6, 0.6, 0.4, 0.2]$

**Resulting weights after the round: $w = [-0.6,\ 0.6,\ 0.4,\ 0.2]$**

### (2) Predicted labels after the iteration

With $w = [-0.6, 0.6, 0.4, 0.2]$:

- $w^\top x^{(1)} = 0.4 \rightarrow \hat{y} = sign(0.4) = +1$
- $w^\top x^{(2)} = -0.8 \rightarrow \hat{y} = sign(-0.8) = -1$
- $w^\top x^{(3)} = 1.2 \rightarrow \hat{y} = sign(1.2) = +1$
- $w^\top x^{(4)} = -0.8 \rightarrow \hat{y} = sign(-0.8) = -1$

Predictions: $x^{(1)} \rightarrow +1$, $x^{(2)} \rightarrow -1$, $x^{(3)} \rightarrow +1$, $x^{(4)} \rightarrow -1$.

### (3) Logistic Regression label transformation

**Which of the following transformations is applied when executing logistic regression (LoR) on the dataset in the table?**

| Sample | $X_1$ | $X_2$ | $Y$ |
|---|---|---|---|
| $x^{(1)}$ | 1.5 | 0.8 | blue |
| $x^{(2)}$ | 2 | 1.2 | blue |
| $x^{(3)}$ | 3 | 0.9 | blue |
| $x^{(4)}$ | 4 | 1.1 | blue |
| $x^{(5)}$ | 4.8 | 0.7 | blue |
| $x^{(6)}$ | 5.2 | 1.3 | red |
| $x^{(7)}$ | 6.5 | 0.9 | red |
| $x^{(8)}$ | 7.5 | 1.1 | red |
| $x^{(9)}$ | 8.5 | 1.2 | red |
| $x^{(10)}$ | 9.0 | 0.8 | red |

- (a) blue / red $\rightarrow$ $-1$ / $1$
- (b) blue / red $\rightarrow$ $1$ / $0$
- (c) blue / red $\rightarrow$ $0$ / $1$
- (d) options (b), (c) are valid
- (e) options (a), (b), (c) are valid

**Option (d) is correct.**

## K-Nearest Neighbors (K-NN)

- Let $D = \left(\{x^{(1)}, y_1\}, \{x^{(2)}, y_2\}, \dots, \{x^{(n)}, y_n\}\right)$ denote our training set, where $x^{(i)} \in \mathbb{R}^p$ and $y_i \in \{1, \dots, c\}$ or $y \in \mathbb{R}$.
- **Instance based learning.** Prediction is based on the $k$ nearest neighbors.
- For regression:

$$\hat{f}(x) = \frac{1}{k}\sum_{i=1}^{k} y_i$$

- For classification:

$$\hat{f}(x) = \mathrm{MAJORITY}(\{y_i\})$$

### K-NN — Question 1

Training data (1-D):

| $x$ | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 | 14 | 15 | 16 | 17 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| $y$ | A | A | A | A | B | A | A | A | A | B | B | B | B | A | B | B | B | B |

**What would be the classification of a test sample with $x = 4.2$ according to 1-NN?**
- **B**

**What would be the classification of a test sample with $x = 4.2$ according to 3-NN?**
- **A**

**What is the "leave-one-out" cross validation error of 1-NN? If you need to choose between two or more examples of identical distance, make your choice so that the number of errors is maximized.**
- **8**

**What is the "leave-one-out" cross validation error of 17-NN? If you need to choose between two or more examples of identical distance, make your choice so that the number of errors is maximized.**
- **18**

## Bayesian Classification

**In Bayesian classification, the Maximum A-posteriori (MAP) rule chooses the class $y$ that maximizes which quantity?**

- $P(Y = y)$
- $P(X = x \mid Y = y)$
- $P(Y = y \mid X = x)$
- $P(X = x)$

**Answer: $P(Y = y \mid X = x)$**

### Setup

- Let $D = \left(\{x^{(1)}, y_1\}, \{x^{(2)}, y_2\}, \dots, \{x^{(n)}, y_n\}\right)$ denote our training set, where $x^{(i)} \in \mathbb{R}^d$ and $y_i \in \{1, \dots, c\}$.
- Prediction:

$$\operatorname*{argmax}_{y}\ P(Y = y \mid X = x) = \frac{P(X = x \mid Y = y)\cdot P(Y = y)}{P(X = x)}$$

- $P(Y = y)$ — *prior*
- $P(X = x \mid Y = y)$ — *likelihood*
- $P(Y = y \mid X = x)$ — *posterior*

### Bayesian Classification — Question 1

Given the following conditional probabilities for two features:

| $X_1 =$ | $C_1$ | $C_2$ |
|---|---|---|
| $-1$ | 0.2 | 0.3 |
| $0$ | 0.4 | 0.6 |
| $1$ | 0.4 | 0.1 |

| $X_2 =$ | $C_1$ | $C_2$ |
|---|---|---|
| $-1$ | 0.4 | 0.1 |
| $0$ | 0.5 | 0.3 |
| $1$ | 0.1 | 0.6 |

- Assume $P(Y = C_1) = P(Y = C_2) = 0.5$.
- **Classify the sample $(-1, 1)$ using a naive Bayes classifier.**

**Solution:**

- $P(X = (-1, 1) \mid Y = C_1) = 0.2 \cdot 0.1 = 0.02 \ \Rightarrow\ P(X = (-1, 1), Y = C_1) = 0.5 \cdot 0.02 = 0.01$
- $P(X = (-1, 1) \mid Y = C_2) = 0.3 \cdot 0.6 = 0.18 \ \Rightarrow\ P(X = (-1, 1), Y = C_2) = 0.5 \cdot 0.18 = 0.09$
- So, we predict $Y = C_2$.

### MAP Classifier — Question 1

(Same tables as above; classify $(-1, 1)$ under the naive assumption.)

**Assuming the table values stay the same, what can we change to switch the classification?**

- **Change the priors.** (What is the smallest $P(C_1)$ which will switch the classification?)
- Solve $0.2 * 0.1 * x = 0.3 * 0.6 * (1 - x) \rightarrow x = 0.899$
- So set $P(C_1) = 0.9$.

## General Questions

*The deck presents these as multiple-choice questions; no answer is marked on the slides.*

**Which loss function is minimized when training a binary Logistic Regression model?**

- Mean Squared Error
- Binary Cross-Entropy
- Hinge Loss
- 0–1 Classification Loss
- Euclidian Loss

**The Kernel Perceptron replaces inner products $x_i^\top x_j$ with a kernel function $K(x_i, x_j)$ to allow:**

- faster perceptron updates
- handling nonlinearly separable data via implicit feature mappings
- reducing algorithmic complexity to $O(1)$
- guaranteed global convergence

**Which statement correctly contrasts the Perceptron and Least Mean Squares (LMS) algorithms?**

- Perceptron minimizes hinge loss; LMS minimizes cross-entropy.
- Perceptron uses probabilistic outputs; LMS produces only binary decisions.
- Perceptron converges only if data are linearly separable; LMS converges even when not separable.
- Both guarantee zero training error if data are linearly separable.

**The agglomerative (bottom-up) hierarchical clustering algorithm begins by:**

- splitting all data into two clusters and then further subdividing
- optimizing a global objective function in one shot
- randomly initializing cluster centroids
- assigning each point to one cluster and merging closest clusters iteratively

**The Expectation-Maximization (EM) algorithm for GMMs alternates between:**

- estimating hidden variable posteriors (E-step) and maximizing parameters (M-step)
- selecting hyperparameters and evaluating log-likelihood
- sampling from the mixture components and optimizing the prior
- computing cluster centroids and reassigning data points / assigning each point to one cluster and merging closest clusters iteratively *(the slide's last option contains this run-on text)*

## Closing

Questions? **Good Luck!**
