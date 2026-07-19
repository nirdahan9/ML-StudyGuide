# ML04–05 — Linear Classification: Basics, Logistic Regression

> Merged file — contains the following decks in order: `ML04_LinClass1_Basics` `ML05_LinClass2_LoR`

---

# Linear Classification (1) — Basics

*Source: `ML04_LinClass1_Basics.pdf` — CS3141: Machine Learning from Data (2026), Prof. Ilan Gronau & Dr. Alon Kipnis.*

**Lecture overview:**
- Introduction to linear classification
- Geometry of linear classification
- The least mean squares (LMS) classifier
- The perceptron algorithm

---

## Introduction to Linear Classification

### Classification (recap of the setup)

*Figure: the standard supervised-learning diagram — a training-data table ($n$ instances/samples $x^{(i)}$ with features $x_j^{(i)}$ and label $y_i$) plus hyperparameters feed a Training/Learning process that produces a Model/Predictor; a test sample $x$ is fed to the model, which outputs a predicted label $\hat{y}$.*

- In classification, the predicted label $y$ belongs to an **unordered finite set**.
- We saw decision trees as intuitive methods for classification; they were primarily designed to deal with categorical (non-numeric) features.
- In the next few weeks, we focus on classification of **numeric data** $x \in \mathbb{R}^p$.

### Binary Classification

- We will particularly focus on **binary classification**, where there are two possible class labels, $\hat{y} \in \{+, -\}$:
  - Positive $+$ (typically replaced by $1$)
  - Negative $-$ (typically replaced by $-1$ or $0$)

### Binary Linear Classification

- Consider a linear function defined by weights $w_0 \dots w_p$:

$$f_{w_0,w}(x) \;=\; w_0 + \sum_{i=1}^{p} w_i x_i \;=\; w_0 + w^\top x$$

  [here, we separate the bias term $w_0$ from the remaining weights $w \in \mathbb{R}^p$]

- The function $f_{w_0,w}$ is used as a **discriminant function** for classification:

$$c_{w_0,w}(x) = \begin{cases} + & f_{w_0,w}(x) \ge 0 \\ - & f_{w_0,w}(x) < 0 \end{cases}$$

- The set $H_{w_0,w} = \{\, x \in \mathbb{R}^p \mid f_{w_0,w}(x) = 0 \,\}$ is the **decision boundary** between the classes.
- $H_{w_0,w}$ is a $(p-1)$-dimensional **hyperplane** in $\mathbb{R}^p$. *(Question posed in slide: is $H_{w_0,w}$ a subspace of $\mathbb{R}^p$?)*

*Figure: a 3D cube with red and blue point clouds separated by a green planar surface — a 2-dim hyperplane separating two classes in $\mathbb{R}^3$.*

### Linear Classification vs. Linear Regression

Both use a linear function and its associated $(p-1)$-dimensional hyperplane:

$$f_{w_0,w}(x) = w_0 + w^\top x \quad ; \quad H_{w_0,w} = \{\, x \in \mathbb{R}^p \mid f_{w_0,w}(x) = 0 \,\}$$

- **Linear regression:** seek $w_0 \dots w_p$ such that $f_{w_0,w}(x)$ provides the best approximation for the label $y$ (min distance of points to $H_{w_0,w}$). *(Figure: fitted yellow plane through red data points, $x \in \mathbb{R}^2$, $y \in \mathbb{R}$.)*
- **Linear classification:** seek $w_0 \dots w_p$ such that $H_{w_0,w}$ best **separates** the two classes (min classification error). *(Figure: green plane separating red/blue points, $x \in \mathbb{R}^3$, $y \in \{\text{red}, \text{blue}\}$.)*
- We will see an additional connection between these problems later (the LMS classifier).

---

## Geometry of Linear Classification

**The setup:**
- Data in $\mathbb{R}^p$
- Weights: $w_0 \in \mathbb{R}$, $w \in \mathbb{R}^p$ (bias term $w_0$ considered separately)
- $(p-1)$-dim hyperplane defined by $(w_0, w)$:

$$H_{(w_0,w)} = \{\, x \in \mathbb{R}^p : w_0 + w^\top x = 0 \,\}$$

*All illustrations are for $\mathbb{R}^2$: a line $H_{(w_0,w)}$ with the vector $w$ drawn from the origin, perpendicular to the line.*

### Observation 1: Any direction within $H_{(w_0,w)}$ is orthogonal to $w$

**Proof:** Let $x^{(1)}, x^{(2)}$ be arbitrary points on $H_{(w_0,w)}$. Then:

$$w^\top\left(x^{(1)} - x^{(2)}\right) = w^\top x^{(1)} - w^\top x^{(2)} = (-w_0) - (-w_0) = 0$$

(the middle step holds because $x^{(1)}, x^{(2)} \in H_{(w_0,w)}$, so $w^\top x^{(k)} = -w_0$). $\blacksquare$

### Observation 2: The distance between $H_{(w_0,w)}$ and the origin is $\dfrac{|w_0|}{\|w\|}$

**Proof:** Let $\alpha \in \mathbb{R}$ be arbitrary. For any $x \in \mathbb{R}^p$, its squared distance from the origin satisfies:

$$
\begin{aligned}
\|x\|^2 &= \|x - \alpha w + \alpha w\|^2 \\
&= \|(x - \alpha w) + \alpha w\|^2 \\
&= \|x - \alpha w\|^2 + \|\alpha w\|^2 + 2\alpha w^\top (x - \alpha w) \\
&= \|x - \alpha w\|^2 + \alpha^2 \|w\|^2 + 2\alpha w^\top x - 2\alpha^2 \|w\|^2 \\
&= \|x - \alpha w\|^2 + 2\alpha w^\top x - \alpha^2 \|w\|^2
\end{aligned}
$$

- If $x \in H_{(w_0,w)}$ then $w^\top x = -w_0$, leading to:

$$\|x\|^2 = \|x - \alpha w\|^2 + 2\alpha(-w_0) - \alpha^2\|w\|^2 \;\ge\; 2\alpha(-w_0) - \alpha^2\|w\|^2$$

- Pick $\alpha = \alpha^* = -\dfrac{w_0}{\|w\|^2}$ and define $x^* = \alpha^* w$. Then:
  1. $x^* \in H_{(w_0,w)}$ because $w^\top x^* = \alpha^* \, w^\top w = -\dfrac{w_0}{\|w\|^2}\, w^\top w = -w_0$
  2. $\|x^*\|^2 = 2\alpha^*(-w_0) - \alpha^{*2}\|w\|^2$

- Since the lower bound holds with equality, $x^*$ is a minimizer and the minimum is:

$$\|x^*\|^2 = 2\alpha^*(-w_0) - \alpha^{*2}\|w\|^2 = 2\frac{w_0^2}{\|w\|^2} - \frac{w_0^2 \|w\|^2}{\|w\|^4} = \frac{w_0^2}{\|w\|^2}$$

So the distance is $\sqrt{w_0^2 / \|w\|^2} = |w_0| / \|w\|$. $\blacksquare$

**Consequences of Observations 1–2:**
- The **orientation** of the separating hyperplane is determined by the normalized vector $\dfrac{w}{\|w\|}$.
- The **offset** of this hyperplane w.r.t. the origin is determined by $\dfrac{w_0}{\|w\|}$.
- The **scale** of the weights doesn't affect the hyperplane.

### Observation 3: The distance between $x' \in \mathbb{R}^p$ and $H_{(w_0,w)}$ is $\dfrac{|w^\top x' + w_0|}{\|w\|}$

**Proof:** similar to Observation 2; left as an exercise.

*Figure: point $x$ off the hyperplane, its projection $x'$ on $H_{(w_0,w)}$, distance measured along the direction of $w$.*

### Observation 4: The "direction" of classification

- Note that $(w_0, w)$ and $(-w_0, -w)$ imply the **same** separating hyperplane: $H_{(-w_0,-w)} = H_{(w_0,w)}$.
- However, they imply **opposite** classification:

$$f_{(-w_0,-w)}(x) = -w_0 - w^\top x = -(w_0 + w^\top x) = -f_{(w_0,w)}(x)$$

- So how do we know which side of $H_{(w_0,w)}$ is "positive"?

**Observation 4:** Let $x' \in H_{(w_0,w)}$ be such that $x - x' = \alpha w$ (same as in Obs. 3). Then:

$$\hat{y}_{w_0,w}(x) = \operatorname{sign}(\alpha)$$

**Proof:**

$$
\hat{y}_{w_0,w}(x) = \operatorname{sign}\!\left(f_{(w_0,w)}(x)\right) = \operatorname{sign}\!\left(w_0 + w^\top x\right) = \operatorname{sign}(\alpha)
$$

(recall that we showed $\alpha = \dfrac{w_0 + w^\top x}{\|w\|^2}$). $\blacksquare$

- Informally: the **"positive side" of $H_{(w_0,w)}$ is the one in the direction pointed to by the vector $w$**.

### Geometric Observations — Summary

The main geometric observations we'll use:
- Any direction within $H_{(w_0,w)}$ is orthogonal to $w$.
- The "positive side" of $H_{(w_0,w)}$ is the one in the direction pointed to by the vector $w$.
- The distance between $x \in \mathbb{R}^p$ and $H_{(w_0,w)}$ is $\dfrac{|w^\top x + w_0|}{\|w\|}$.

*Figure (for $\mathbb{R}^2$): the hyperplane $H_{(w_0,w)}$ drawn with parallel level lines of $f_{(w_0,w)}(x) \,(= w^\top x + w_0)$ at values $-2, -1, 0, 1, 2$; consecutive level lines are $\frac{1}{\|w\|}$ apart, and $w$ points toward the increasing (positive) side.*

### Geometric Observations with the Bias Trick

- As in linear regression, we often add a constant bias feature $x_0 = 1$ to be multiplied by $w_0$, and denote $w = (w_0, \dots, w_p)$.
- The discriminant function is:

$$f_w(x) = w^\top x = w_0 + w_1 x_1 + \dots + w_p x_p$$

- The associated hyperplane is $H_w = \{\, x \in \mathbb{R}^{p+1} : f_w(x) = 0 \,\}$.
- The distance between $x \in \mathbb{R}^{p+1}$ and $H_w$ is:

$$\frac{|w^\top x|}{\|(w_1, \dots, w_p)\|} = \frac{|w^\top x|}{\sqrt{w_1^2 + \dots + w_p^2}}$$

*Figure (for $\mathbb{R}^2$): same level-line picture, but the normal direction is $(w_1,\dots,w_p)$ and the gap between consecutive level lines of $f_w(x) \,(= w^\top x)$ is $\frac{1}{\sqrt{w_1^2+\dots+w_p^2}}$.*

---

## The Least Mean Squares (LMS) Classifier

A simple linear classifier based on **linear regression**.

**The idea:**
- Map positive class to $+1$ and negative class to $-1$.
- Treat the labels as numeric and use linear regression to fit a linear function $f_{(w_0,w)}$ to training data.
- Classify new samples by $c(x) = \operatorname{sign}\!\left(f_{(w_0,w)}(x)\right)$.

**Training:**
- Data: $D = \{(x^{(i)}, y_i)\}_{i=1}^{n}$ ; $x^{(i)} \in \mathbb{R}^p$ ; $y_i \in \{-1, 1\}$
- Minimize the **mean squared error (MSE)** loss:

$$\bar{J}(w_0, w; D) \;=\; \frac{1}{n}\sum_{i=1}^{n}\left(f_{(w_0,w)}(x^{(i)}) - y_i\right)^2 \;=\; \frac{1}{n}\sum_{i=1}^{n}\left(w_0 + w^\top x^{(i)} - y_i\right)^2$$

- Minimization can be achieved via **gradient descent** or the **pseudoinverse method**.

### The MSE Loss for Classification

What do we achieve by minimizing MSE? Separate the contribution of $+$/$-$ training samples to the loss:

$$
\bar{J}(w_0, w; D) = \frac{1}{n}\sum_{i=1}^{n}\left(w_0 + w^\top x^{(i)} - y_i\right)^2
= \frac{1}{n}\left(\sum_{(x,+1)\in D}\left(w_0 + w^\top x^{(i)} - 1\right)^2 + \sum_{(x,-1)\in D}\left(w_0 + w^\top x^{(i)} + 1\right)^2\right)
$$

LMS aims to position the separating hyperplane $H_{(w_0,w)}$ such that:
- The $+1$ parallel hyperplane passes through the positive samples.
- The $-1$ parallel hyperplane passes through the negative samples.

In many cases this leads to good classification accuracy — **but not always**.

*Figure: hyperplane $H_{(w_0,w)}$ with parallel dotted level lines at $f = +1$ (through blue/positive points) and $f = -1$ (through red/negative points), spaced $\frac{1}{\|w\|}$ apart.*

### The LMS Classifier Is Not Ideal

Consider the following dataset in $\mathbb{R}^2$ (12 samples: a cluster of 5 blue/positive points on the upper-left, a cluster of 5 red/negative points on the lower-right, plus one red point just above one blue point near the middle):

- LMS will position the separating line so that the $+1$ line almost passes through most positive samples and the $-1$ line almost passes through most negative samples.
- This leads to **training error $= \frac{2}{12}$** — the two middle points (one red, one blue) fall on the wrong side of $H_{(w_0,w)}$.
- **However**, there exists a (tilted) line that separates **all** positive samples from **all** negative samples — that line has **training error $= 0$**.

*Figures: first, a horizontal LMS solution with the two middle points highlighted as misclassified; second, a diagonal line achieving perfect separation of the same dataset.*

### Linear Separability

- A dataset $D = \{(x^{(i)}, y_i)\}_{i=1}^{n}$, $x^{(i)} \in \mathbb{R}^p$, $y_i \in \{+1, -1\}$ is said to be **linearly separable** if there exists a $(p-1)$-dim hyperplane $H_{(w_0,w)}$ that separates all positive samples from all negative samples.
- Formally, there are weights $w_0 \in \mathbb{R}$, $w \in \mathbb{R}^p$ such that:

$$\forall\, (x^{(i)}, y_i) \in D : \quad y_i = \operatorname{sign}\!\left(w_0 + w^\top x^{(i)}\right)$$

- We wish to have a linear classifier that **finds a separating hyperplane when the data is linearly separable** [we saw that LMS does not necessarily find one].

*Figures: a linearly separable 3D example (plane separating red and blue clusters), and two non-linearly-separable examples — green points encircled by red points, and two heavily overlapping point clouds.*

---

## The Perceptron Algorithm

- A classical algorithm for training a linear classifier.
- Developed by **Frank Rosenblatt** in the 1950's as a "mechanistic" explanation/simulation of how brain neurons learn. *(Frank Rosenblatt, American psychologist and "Father of Deep Learning", 1928–1971.)*
- **Guaranteed to find a separating hyperplane when the data is linearly separable.**

*Figure: perceptron diagram — inputs $1, x_1, \dots, x_n$ multiplied by weights $w_0, w_1, \dots, w_n$, fed into a weighted sum $\Sigma$, followed by a step function producing the output.*

*Historical slide: New York Times headline (July 8, 1958) — "NEW NAVY DEVICE LEARNS BY DOING; Psychologist Shows Embryo of Computer Designed to Read and Grow Wiser" — illustrating the (over-)hype around the perceptron at the time.*

### Setup and Objective

- The perceptron algorithm assumes linear classification **without an explicit bias term**:

$$\hat{y}_w(x) = \operatorname{sign}(w^\top x)$$

- So, as in linear regression, we add a constant bias feature $x_0 = 1$ to be multiplied by $w_0$.
- **Data:** $D = \{(x^{(i)}, y_i)\}_{i=1}^{n}$ ; $x^{(i)} \in \mathbb{R}^{p+1}$ ; $y_i \in \{-1, 1\}$
- **Objective:** find $w \in \mathbb{R}^{p+1}$ s.t. $\forall (x^{(i)}, y_i) \in D: \; y_i = \operatorname{sign}\!\left(w^\top x^{(i)}\right)$ (if such $w$ exists).

### The Algorithm

1. Start with a random weight vector $w^{(0)} \in \mathbb{R}^{p+1}$.
2. Repeat until convergence:
   - For each training sample $(x^{(i)}, y_i) \in D$:
     - Compute classification error $z_i = \operatorname{sign}\!\left(w^{(t)\top} x^{(i)}\right) - y_i$ (note that $z_i \in \{-2, 0, 2\}$).
     - If $z_i \ne 0$, update weights: $\; w^{(t+1)} \leftarrow w^{(t)} - \eta\, z_i\, x^{(i)}$

- This *looks like* a gradient descent algorithm, **but it is not** (detailed comparison later).

### Geometry of the Perceptron Update

*(All illustrations for $p = 1$: the $x_0$–$x_1$ plane, with data lying on the vertical line $x_0 = 1$; blue = $+1$, red = $-1$.)*

**Preliminaries:**
- After the bias trick, the data is contained in the $p$-dimensional hyperplane of $\mathbb{R}^{p+1}$ corresponding to $x_0 = 1$.
- $H_w = \{x : w^\top x = 0\}$ is a $p$-dimensional hyperplane in $\mathbb{R}^{p+1}$ that **crosses the origin** (because $w^\top 0 = 0$).
- **Example:** when $p = 1$, data is linearly separable iff there is a threshold separating POS samples from NEG samples. This threshold can be found by "rotating" a line in $\mathbb{R}^2$ that crosses the origin.

**Evaluation:**
- Because $H_w$ crosses the origin: if $x^{(i)}$ and $w$ are on the **same side** of the hyperplane, then $\operatorname{sign}\!\left(w^\top x^{(i)}\right) = +1$.
- Similarly, if $x^{(i)}$ and $w$ are on **different sides**, then $\operatorname{sign}\!\left(w^\top x^{(i)}\right) = -1$.

**Perceptron update — case 1** (false positive at the $i$-th sample): if $\operatorname{sign}\!\left(w^\top x^{(i)}\right) = 1$ and $y^{(i)} = -1$, then

$$z_i = \operatorname{sign}\!\left(w^{(t)\top} x^{(i)}\right) - y_i = 2, \qquad w \leftarrow w - \eta\, z_i\, x^{(i)} = w - 2\eta\, x^{(i)}$$

- The update vector $\Delta w = -2\eta\, x^{(i)}$ is in the **opposite direction** of $x^{(i)}$.
- This pushes the vector $w$ **away from** $x^{(i)}$ and rotates the hyperplane **toward** $x^{(i)}$.

**Perceptron update — case 2** (false negative, at a different sample): if $\operatorname{sign}\!\left(w^\top x^{(i)}\right) = -1$ and $y^{(i)} = 1$, then

$$z_i = \operatorname{sign}\!\left(w^{(t)\top} x^{(i)}\right) - y_i = -2, \qquad w \leftarrow w - \eta\, z_i\, x^{(i)} = w + 2\eta\, x^{(i)}$$

- The update vector $\Delta w = 2\eta\, x^{(i)}$ is in the **same direction** as $x^{(i)}$.
- This pushes the vector $w$ **toward** $x^{(i)}$ and rotates the hyperplane.

**Perceptron update — case 3** (correct classification): if $\operatorname{sign}\!\left(w^\top x^{(i)}\right) = y^{(i)}$, then

$$z_i = \operatorname{sign}\!\left(w^{(t)\top} x^{(i)}\right) - y_i = 0, \qquad w \leftarrow w - \eta\, z_i\, x^{(i)} = w$$

- **No update** results from processing $x^{(i)}$.

### Perceptron Demo

*Figure (animated GIF in the deck): data in $\mathbb{R}^2$ — a blue cluster and an orange cluster — with the decision line gradually rotating/shifting as the perceptron processes samples one by one until it separates the classes. The figure does not show the added bias feature $x_0 = 1$. (Source: nablasquared.com.)*

### Perceptron vs. Gradient Descent (GD)

The perceptron algorithm has features similar to a GD algorithm:
- Iterative updates dictated by modeling errors.
- Step size hyperparameter $\eta$.

However, **it was not developed as a GD algorithm**. Still, we can compare it to a mini-batch GD algorithm for LMS.

### Gradient Descent (GD) for LMS

- Recall that in LMS we minimize the MSE loss (assuming a bias feature $x_0 = 1$ was added to the data):

$$\bar{J}(w; D) = \frac{1}{n}\sum_{i=1}^{n}\left(w^\top x^{(i)} - y_i\right)^2$$

- Recall that the gradient of the MSE loss is:

$$\nabla \bar{J}(w; D) = \frac{2}{n}\sum_{i=1}^{n}\left(w^\top x^{(i)} - y_i\right) x^{(i)}$$

- In **standard GD**, each update of $w$ considers **all** samples — not one-by-one like the perceptron.
- A **mini-batch** version of GD applies an update per batch; with **one sample per batch**, it becomes comparable to the perceptron algorithm.

### Perceptron vs. MB-GD for LMS (batch size = 1)

| The Perceptron algorithm | Mini-batch GD for LMS (batch size = 1; often referred to as *the LMS algorithm*) |
|---|---|
| Repeat until convergence: for each sample $(x^{(i)}, y_i) \in D$, update $w^{(t+1)} \leftarrow w^{(t)} - \eta\, z_i\, x^{(i)}$ | Repeat until convergence: for each sample $(x^{(i)}, y_i) \in D$, update $w^{(t+1)} \leftarrow w^{(t)} - \eta\, z_i\, x^{(i)}$ |
| where $z_i = \operatorname{sign}\!\left(w^{(t)\top} x^{(i)}\right) - y_i$ | where $z_i = w^{(t)\top} x^{(i)} - y_i$ |

These algorithms are similar, but they have very different outcomes:
- **LMS** always converges to some "reasonable" hyperplane (for small enough $\eta$), **but** it might miss a separating hyperplane when the data is linearly separable (as shown in the example).
- **Perceptron** converges to a separating hyperplane if one exists (for small enough $\eta$), **but** it might not converge at all if the data is not linearly separable.

### Perceptron Convergence

When data is linearly separable, the perceptron can be shown to converge using these arguments (we don't prove this):
- Assume a hyperplane $H_w$ that fully separates $+1$ and $-1$ samples (this fixed $w$ is distinguished in the slide from the iterates $w^{(t)}$).
- Bound from **below** the increase of the inner product $w^\top w^{(t)}$ in each update step.
- Bound from **above** the increase of the norm $\|w^{(t)}\|$ in each update step.
- Combine the bounds to show that the number of update steps is **finite**.
- This means the algorithm reached a $w^{(t)}$ that correctly classifies all samples.

**Remark:** the convergence proof does **not** use a decrease of some loss function as an argument.

---

## Linear Classification — Summary

- Linear classification uses a $(p-1)$-dim hyperplane $H_{(w_0,w)}$ defined by weights $w_0 \in \mathbb{R}$, $w \in \mathbb{R}^p$ to separate between two classes ($+/-$).
- Useful geometry can be leveraged for analysis and interpretation: $w$ is normal to the hyperplane and points to the positive side; level lines of $f_{(w_0,w)}(x) = w^\top x + w_0$ are parallel to $H_{(w_0,w)}$ and spaced $\frac{1}{\|w\|}$ apart.

We saw two approaches for linear classification:

- **Least mean squares (LMS):**
  - Reduction to linear regression.
  - Guaranteed convergence via GD.
  - Is **not** guaranteed to find a linear separator when one exists.
- **The Perceptron algorithm:**
  - Classical ML algorithm from the 1950's; ideas propagated to artificial neural networks.
  - Guaranteed to find a linear separator when one exists.
  - Might **not** converge when data is not linearly separable.

Due to their limitations, these algorithms are **not commonly used in practice**.

## Next: Logistic Regression

Next week: a more useful approach to linear classification called **logistic regression**:
- Based on a loss function that corresponds to the negative data's likelihood (unlike in LMS).
- This loss can be minimized using GD (but no analytic solution).
- When data is linearly separable, the separating hyperplane(s) is approached by minimizing this loss (but there is a twist).

---

# Linear Classification (2): Logistic Regression (LoR), Binary Cross Entropy, Multi-class Linear Classification

> Source: `ML05_LinClass2_LoR.pdf` — CS3141: Machine Learning from Data (2026), Prof. Ilan Gronau & Dr. Alon Kipnis (Reichman University). 60 slides.

**Overview of the lecture:**
- Linear classification – recap
- Logistic Regression (LoR) basics
- The binary cross entropy (BCE) loss
- Gradient descent for optimizing LoR
- Performance evaluation metrics for binary (linear) classifiers
- Multi-class linear classification

---

## 1. Linear Classification – Recap

### Binary linear classification

- We focus on **binary linear classification** of numeric data $x \in \mathbb{R}^p$.
- Classification is defined using a **linear discriminant function** $f_{w_0,w}(x) = w_0 + w^\top x$ and a **separating hyperplane** $H_{w_0,w}$:

$$H_{w_0,w} \;=\; \{\, x \in \mathbb{R}^p \;\mid\; w_0 + w^\top x = 0 \,\}$$

$$\hat{y}_{w_0,w}(x) = \operatorname{sign}\left(f_{w_0,w}(x)\right)$$

*Figure: the standard supervised-learning pipeline — training data (feature matrix with labels $y_i$) plus hyper-parameters feed a training/learning process that produces a model/classifier; a test sample $x$ is fed to the classifier, which outputs a predicted label $\hat{y} \in \{+,-\}$. A 3D scatter shows red/blue points separated by a green hyperplane.*

### Three main geometric observations

1. Any vector within $H_{(w_0,w)}$ is orthogonal to $w$.
2. The distance between $x \in \mathbb{R}^p$ and $H_{(w_0,w)}$ is $\frac{|w^\top x + w_0|}{\lVert w \rVert}$.
3. The "positive side" of $H_{(w_0,w)}$ is the one in the direction pointed to by the vector $w$.

*Figure (illustration in $\mathbb{R}^2$): red/blue point clouds with the hyperplane $H_{(w_0,w)}$ as a thick line, the vector $w$ orthogonal to it, and parallel gray level lines of $f_{(w_0,w)}(x) \; (= w^\top x + w_0)$ at values $2,1,0,-1,-2$, spaced $\frac{1}{\lVert w \rVert}$ apart.*

### Two approaches seen so far for linear classification

- **Least mean squares (LMS):**
  - Reduction to linear regression
  - Guaranteed convergence via GD
  - Is **not** guaranteed to find a linear separator when one exists
- **The Perceptron algorithm:**
  - Classical ML algorithm from the 1950's; ideas propagated to Neural Networks
  - Guaranteed to find a linear separator when one exists
  - Might **not** converge when data is not linearly separable

Due to their limitations, these algorithms are not commonly used in practice.

---

## 2. Logistic Regression (LoR) — Introduction

- Logistic regression (LoR) is a **linear classification** method (the name is a bit misleading).
- It is a very popular linear classifier and is an important building block in *artificial neural networks*.
- Based on a loss function that corresponds to classification error (unlike in LMS).
- This loss can be minimized using GD.
- When data is linearly separable, the separating hyperplane(s) minimize the loss (with a twist…).
- Elegant generalization for more than two classes.

---

## 3. Logistic Regression (LoR) Basics

### A probabilistic classifier

- A LoR classifier produces for each potential sample $x \in \mathbb{R}^p$ the **probability for positive classification**:

$$\hat{y}_{(w_0,w)}(x) \in [0,1]$$

- A sample $x$ is classified as positive **iff** $\hat{y}_{(w_0,w)}(x) \ge 0.5$.
- LoR makes the following assumption about $\hat{y}_{(w_0,w)}$:

$$\log\left[\frac{\hat{y}_{(w_0,w)}(x)}{1 - \hat{y}_{(w_0,w)}(x)}\right] \;=\; w_0 + w^\top x$$

- The term inside the $\log[\,]$ is the **odds** of positive-to-negative classification.
- The term $w_0 + w^\top x$ represents the distance of $x$ from the hyperplane $H_{(w_0,w)}$ (in units of $\frac{1}{\lVert w \rVert}$).

### The log odds requirement — implications

What does this **linear log odds assumption** imply?

- Samples for which $\hat{y}_{(w_0,w)}(x) \approx \frac{1}{2}$ are **close to** $H_{(w_0,w)}$:

$$\hat{y}_{(w_0,w)}(x) = \tfrac{1}{2} \;\Rightarrow\; \frac{\hat{y}_{(w_0,w)}(x)}{1-\hat{y}_{(w_0,w)}(x)} = 1 \;\Rightarrow\; \log\left[\frac{\hat{y}_{(w_0,w)}(x)}{1-\hat{y}_{(w_0,w)}(x)}\right] = 0$$

- Samples for which $\hat{y}_{(w_0,w)}(x) \approx 1$ are **far from** $H_{(w_0,w)}$ **in the direction of** $w$:

$$\hat{y}_{(w_0,w)}(x) \to 1 \;\Rightarrow\; \frac{\hat{y}_{(w_0,w)}(x)}{1-\hat{y}_{(w_0,w)}(x)} \to \infty \;\Rightarrow\; \log\left[\frac{\hat{y}_{(w_0,w)}(x)}{1-\hat{y}_{(w_0,w)}(x)}\right] \to \infty$$

- Samples for which $\hat{y}_{(w_0,w)}(x) \approx 0$ are **far from** $H_{(w_0,w)}$ **in the opposite direction of** $w$:

$$\hat{y}_{(w_0,w)}(x) \to 0 \;\Rightarrow\; \frac{\hat{y}_{(w_0,w)}(x)}{1-\hat{y}_{(w_0,w)}(x)} \to 0 \;\Rightarrow\; \log\left[\frac{\hat{y}_{(w_0,w)}(x)}{1-\hat{y}_{(w_0,w)}(x)}\right] \to -\infty$$

*Figure: plotting $\hat{y}_{(w_0,w)}(x)$ against the signed distance $w^\top x + w_0$ gives a red S-shaped curve — a **sigmoid shape**: value $\frac{1}{2}$ exactly on the hyperplane $H_{(w_0,w)}$, approaching $1$ far in the direction of $w$ and approaching $0$ far in the opposite direction.*

### The sigmoid-shaped function

- Assume that $\hat{y}_{(w_0,w)}(x) = \sigma(w_0 + w^\top x)$ for some function $\sigma: \mathbb{R} \to \mathbb{R}$.
- The log-odds condition implies that

$$\log\left[\frac{\sigma(t)}{1-\sigma(t)}\right] = t \quad \forall t \in \mathbb{R}$$

- This functional equation implies a specific expression for $\sigma(\,)$…

### Inverting the log-odds

Assume that $\log\left[\frac{s}{1-s}\right] = t$ for all $t \in \mathbb{R}$, $s \in (0,1)$. We express $s$ as a function of $t$:

$$\log\left[\frac{s}{1-s}\right] = t \;\Rightarrow\; \frac{s}{1-s} = e^t \;\Rightarrow\; s = e^t(1-s) = e^t - s\,e^t$$

$$\Rightarrow\; s + s e^t = e^t \;\Rightarrow\; s(1+e^t) = e^t \;\Rightarrow\; s = \frac{e^t}{1+e^t} = \frac{1}{1+e^{-t}}$$

- We call $\sigma(t) := \frac{1}{1+e^{-t}}$ the **logistic** function.

### The logistic function

$$\log\left[\frac{\hat{y}_{(w_0,w)}(x)}{1-\hat{y}_{(w_0,w)}(x)}\right] = w_0 + w^\top x \;\; ; \;\; \hat{y}_{(w_0,w)}(x) = \sigma(w_0 + w^\top x) \quad\Rightarrow\quad \sigma(t) = \frac{1}{1+e^{-t}}$$

The *logistic function* has the desired sigmoid shape:

- $\sigma(0) = \frac{1}{1+1} = \frac{1}{2}$
- $\sigma(t) \xrightarrow[t\to\infty]{} \frac{1}{1+0} = 1$
- $\sigma(t) \xrightarrow[t\to-\infty]{} 0$
- More generally: $\sigma(-t) = 1 - \sigma(t) \;\; \forall t \in \mathbb{R}$ (you can prove as a simple exercise)

*Figure: plot of $\sigma(t)$ for $t \in [-10, 10]$ — an S-shaped curve rising from $0$ to $1$, crossing $0.5$ at $t=0$.*

### Logistic regression basics

- Parameters $(w_0, w) \in \mathbb{R}^{p+1}$ imply the probability of a positive label:

$$\hat{y}_{(w_0,w)}(x) = \sigma(w_0 + w^\top x) \quad \text{s.t.} \quad \sigma(t) = \frac{1}{1+e^{-t}}$$

  (positive classification is associated with samples $x$ s.t. $\hat{y}_{(w_0,w)}(x) \ge 0.5$)

- This function form is implied by the log-odds condition:

$$\log\left[\frac{\hat{y}_{(w_0,w)}(x)}{1-\hat{y}_{(w_0,w)}(x)}\right] = w_0 + w^\top x$$

- The training objective of LoR is to find $(w_0, w)$ that:
  - Associates positive samples with high $\hat{y}_{(w_0,w)}(x)$ (near 1)
  - Associates negative samples with low $\hat{y}_{(w_0,w)}(x)$ (near 0)
- This is done by associating positive samples with $y=1$, associating negative samples with $y=0$, and fitting a logistic function to these values — hence *logistic regression*.

### Logistic regression — illustration (one-dim data, $x^{(i)} \in \mathbb{R}$)

- Associate: positive samples $\Rightarrow y = 1$ ; negative samples $\Rightarrow y = 0$.
  - This association introduces an additional dimension for $y$.
- Find a logistic function that best approximates the data:
  - The weights imply a logistic function across space $\sigma(w_0 + wx)$.
  - Dashed lines represent the difference between the true labels ($y$) and the predicted probabilities ($\hat{y}_{(w_0,w)}(x) = \sigma(w_0 + w_1 x)$).
  - Find weights $(w_0, w)$ that **minimize the overall error** across the dataset.

*Figure: 1-D data on a number line (blue = positive, red = negative, partially overlapping around $x \in [2,8]$) is lifted to a 2-D plot with positives at $y=1$ and negatives at $y=0$; a red decreasing sigmoid curve $\hat{y}_{(w_0,w)}(x) = \sigma(w_0 + w_1 x)$ is fit through them, with dashed vertical error segments from each point to the curve.*

### Controlling the sigmoid shape

The parameters $(w_0, w) \in \mathbb{R}^{p+1}$ influence the shape of the sigmoid $\hat{y}_{(w_0,w)}(x) = \sigma(w_0 + w_1 x)$ as follows:

- The hyperplane $H_{w_0,w}$ determines the **center of the sigmoid** and is not affected by the scale of $(w_0, w)$.
- The **steepness of the sigmoid** is determined by $\lVert w \rVert$.

*Figure: for $x \in \mathbb{R}$ — a sigmoid $\sigma(w_0 + w_1 x)$ centered at $H_w = -\frac{w_0}{w_1}$; for $x \in \mathbb{R}^2$ — a 3D sigmoid surface over the plane with the separating hyperplane $H_w$ as a vertical plane through its center.*

---

## 4. The Binary Cross Entropy (BCE) Loss

### Definition and motivation

- Recall that parameters $(w_0, w) \in \mathbb{R}^{p+1}$ imply a probability distribution over (positive) class labels across space:

$$\forall x \in \mathbb{R}^p: \quad \hat{y}_{(w_0,w)}(x) = \sigma(w_0 + w^\top x) \quad \text{s.t.} \quad \sigma(t) = \frac{1}{1+e^{-t}}$$

- We aim for the distribution implied by $\hat{y}$ to be **similar to the distribution** of class labels observed in a given dataset:

$$D = \left\{ \left(x^{(i)}, y_i\right) \right\}_{i=1}^{n}$$

- This is done by using the *binary cross entropy (BCE)* loss:

$$\mathrm{BCE}(w;D) \;:=\; -\frac{1}{n} \sum_{(x^{(i)},y_i)\in D} y_i \log\left[\hat{y}_{(w_0,w)}(x)\right] + (1-y_i)\log\left[1 - \hat{y}_{(w_0,w)}(x)\right]$$

- The BCE provides a standard measure for the dissimilarity between two binary distributions of class labels: the one implied by $D$ and the one implied by $\hat{y}_{(w_0,w)}$.

### Entropy and cross entropy background

- Recall the *(binary) entropy* of a binary distribution $p = (p_1, p_2)$:

$$H(p) := -p_1 \log(p_1) - p_2 \log(p_2)$$

  - Entropy is a common measure of distribution uncertainty.

- The *binary cross-entropy (BCE)* between two binary distributions $p, q$:

$$H(p,q) := -p_1 \log(q_1) - p_2 \log(q_2)$$

  - Cross entropy is a common measure of dissimilarity between two distributions.
  - Note that it is not necessarily symmetric: $H(p,q) \ne H(q,p)$.

- In the case of the BCE loss function:
  - The distribution $p$ reflects the **label identity**: $p = (y,\, 1-y)$.
    (Note that $y=1 \Rightarrow p=(1,0)$ and $y=0 \Rightarrow p=(0,1)$.)
  - The distribution $q$ reflects the **predicted probability**: $q = \left(\hat{y}_{(w_0,w)}(x)\,,\, 1-\hat{y}_{(w_0,w)}(x)\right)$.

### The BCE loss function — illustration

The objective in LoR is to find $w \in \mathbb{R}^{p+1}$ that minimizes the BCE loss, where $\hat{y}_{(w_0,w)}(x) = \sigma(w_0 + w_1 x)$.

*Figure (one-dim data, $x^{(i)} \in \mathbb{R}$): the fitted sigmoid with dashed error segments $err_i$ between each label ($0$ or $1$) and the curve; the loss can be written as $\mathrm{BCE} = -\frac{1}{n}\sum_i \log(1 - err_i)$.*

---

## 5. Gradient Descent for Optimizing LoR

### Minimizing the BCE loss — setup

The objective in LoR is to find $w \in \mathbb{R}^{p+1}$ that minimizes the BCE loss.

To simplify the analysis of the gradient of this function, we apply the following standard steps (as we did also for linear regression):

- We "merge" $w_0$ into the weight vector (i.e., now $w \in \mathbb{R}^{p+1}$).
- We add a bias feature $x_0^{(i)} = 1$ to all data samples.

The BCE loss is now re-expressed as follows:

$$\mathrm{BCE}(w;D) \;=\; -\frac{1}{n} \sum_{(x^{(i)},y_i)\in D} y_i \log\left[\sigma\left(w^\top x^{(i)}\right)\right] + (1-y_i)\log\left[1 - \sigma\left(w^\top x^{(i)}\right)\right]$$

We express the gradient of this loss function by deriving its partial derivatives:

$$\frac{\partial}{\partial w_j}\left(\frac{1}{n}\sum_{i=1}^{n} -y_i \log\left[\sigma\left(w^\top x^{(i)}\right)\right] - (1-y_i)\left(\log\left[1-\sigma\left(w^\top x^{(i)}\right)\right]\right)\right)$$

$$= \frac{1}{n}\sum_{i=1}^{n} -y_i \frac{\partial}{\partial w_j}\log\left[\sigma\left(w^\top x^{(i)}\right)\right] - (1-y_i)\frac{\partial}{\partial w_j}\log\left[1-\sigma\left(w^\top x^{(i)}\right)\right]$$

(we derive these two expressions next)

### Gradient of BCE loss — first term

$$\frac{\partial}{\partial w_j}\left(\log[\sigma(w^\top x)]\right) = \frac{1}{\sigma(w^\top x)} \frac{\partial}{\partial w_j}\left(\sigma(w^\top x)\right) = \frac{1}{\sigma(w^\top x)}\, \sigma'(w^\top x)\, \frac{\partial}{\partial w_j}(w^\top x)$$

$$= \frac{1}{\sigma(w^\top x)}\, \sigma'(w^\top x) \sum_{l=0}^{p} \frac{\partial}{\partial w_j}(w_l x_l) = \frac{1}{\sigma(w^\top x)}\, \sigma'(w^\top x)\; x_j = \frac{\sigma'(w^\top x)}{\sigma(w^\top x)}\, x_j$$

We need to express the derivative $\sigma'(t)$.

### Derivative of the sigmoid

Recall the sigmoid (logistic) function: $\sigma(t) = \frac{1}{1+e^{-t}}$. We express its derivative:

$$\frac{\partial}{\partial t}\sigma(t) = \frac{\partial}{\partial t}\left((1+e^{-t})^{-1}\right) = -(1+e^{-t})^{-2}\frac{\partial}{\partial t}(e^{-t}) = -(1+e^{-t})^{-2}(-e^{-t})$$

$$= \frac{1}{1+e^{-t}}\cdot\frac{e^{-t}}{1+e^{-t}} = \frac{1}{1+e^{-t}}\left(1 - \frac{1}{1+e^{-t}}\right) = \sigma(t)\big(1-\sigma(t)\big)$$

### Gradient of BCE loss — cont'd

Plugging $\sigma'(w^\top x) = \sigma(w^\top x)\left(1-\sigma(w^\top x)\right)$ into the first term:

$$\frac{\partial}{\partial w_j}\left(\log[\sigma(w^\top x)]\right) = \frac{\sigma'(w^\top x)}{\sigma(w^\top x)}\, x_j = \frac{\sigma(w^\top x)\left(1-\sigma(w^\top x)\right)}{\sigma(w^\top x)}\, x_j = \left(1-\sigma(w^\top x)\right) x_j$$

Similarly, for the second term:

$$\frac{\partial}{\partial w_j}\left(\log[1-\sigma(w^\top x)]\right) = \frac{1}{1-\sigma(w^\top x)}\frac{\partial}{\partial w_j}\left(1-\sigma(w^\top x)\right) = \frac{1}{1-\sigma(w^\top x)}\left(-\frac{\partial}{\partial w_j}\left(\sigma(w^\top x)\right)\right)$$

Using $\frac{\partial}{\partial w_j}\left(\sigma(w^\top x)\right) = \sigma(w^\top x)\left(1-\sigma(w^\top x)\right)x_j$ (shown above):

$$= \frac{1}{1-\sigma(w^\top x)}\left(-\sigma(w^\top x)\left(1-\sigma(w^\top x)\right)x_j\right) = -\frac{\sigma(w^\top x)\left(1-\sigma(w^\top x)\right)}{1-\sigma(w^\top x)}\, x_j = -\sigma(w^\top x)\, x_j$$

### The $j$th partial derivative of the BCE loss

$$\frac{\partial}{\partial w_j}\left(\frac{1}{n}\sum_{i=1}^{n} -y_i \log\left[\sigma\left(w^\top x^{(i)}\right)\right] - (1-y_i)\left(\log\left[1-\sigma\left(w^\top x^{(i)}\right)\right]\right)\right)$$

$$= \frac{1}{n}\sum_{i=1}^{n} -y_i\left(1-\sigma\left(w^\top x^{(i)}\right)\right)x_j^{(i)} + (1-y_i)\,\sigma\left(w^\top x^{(i)}\right)x_j^{(i)}$$

$$= \frac{1}{n}\sum_{i=1}^{n}\left(-y_i + y_i\,\sigma\left(w^\top x^{(i)}\right) + \sigma\left(w^\top x^{(i)}\right) - y_i\,\sigma\left(w^\top x^{(i)}\right)\right)x_j^{(i)}$$

$$= \frac{1}{n}\sum_{i=1}^{n}\left(-y_i + \sigma\left(w^\top x^{(i)}\right)\right)x_j^{(i)} \;=\; \frac{1}{n}\sum_{i=1}^{n}\left(\sigma\left(w^\top x^{(i)}\right) - y_i\right)x_j^{(i)}$$

### The gradient of the BCE loss

$$\nabla \mathrm{BCE}(w;D) \;=\; \frac{1}{n}\sum_{i=1}^{n}\left(\sigma\left(w^\top x^{(i)}\right) - y_i\right)x^{(i)}$$

- Like the $\nabla J$ in linear regression, the $\nabla BCE$ is a linear combination of samples, where the coefficients are proportional to error terms (here: $\sigma\left(w^\top x^{(i)}\right) - y_i$).
- However, since the error terms are not linear, we **cannot analytically find $w$** for which $\nabla BCE = 0$ (as we could for $\nabla J$ using the pseudoinverse method).
- Still, we can apply gradient descent.

### Gradient descent for LoR — algorithm

This can be done using a standard gradient descent (GD) algorithm:

1. Initialize $w^{(0)} \in \mathbb{R}^{p+1}$ randomly.
2. Until convergence, do:

$$w^{(t+1)} \leftarrow w^{(t)} - \eta\,\frac{1}{n}\sum_{i=1}^{n}\left(\sigma\left({w^{(t)}}^\top x^{(i)}\right) - y_i\right)x^{(i)}$$

- As in other GD algorithms, we can apply approximate versions using mini-batch GD (shown in Recitation 1).

### Gradient descent for LoR — demo (one feature, $x \in \mathbb{R}$)

- Red line depicts $\sigma(w_0 + w_1 x)$.
- Dashed lines show the error terms used in the GD updates: $\sigma\left(w_0 + w_1 x^{(i)}\right) - y_i$.
- The center of the sigmoid: $-\frac{w_0}{w_1}$.
- The steepness of the sigmoid: $|w_1|$.

*Figure: an animated demo — top: the logistic regression curve over the 1-D data with error terms and current BCE loss; bottom: the convex bowl-shaped BCE loss surface over $(w_0, w_1)$, with a dot showing GD's current position descending toward the minimum.*

### Gradient descent for LoR — demo (two features, $x \in \mathbb{R}^2$)

- Sigmoid surface: $\sigma(w_0 + w_1 x_1 + w_2 x_2)$.
- Dashed lines show the error terms used in the GD updates: $\sigma\left(w_0 + w_1 x_1^{(i)} + w_2 x_2^{(i)}\right) - y_i$.
- The center of the sigmoid (white band) indicates the separating line: $H = \{(x_1,x_2)\mid w_0 + w_1 x_1 + w_2 x_2 = 0\}$.
- The steepness of the sigmoid: $\lVert(w_1,w_2)\rVert = \sqrt{w_1^2 + w_2^2}$.

*Figure: top — 3D sigmoid surface over the $(x_1,x_2)$ plane fitting the labeled points, with error terms as dashed lines; bottom — contour plot of the BCE loss over $(w_2, w_1)$ with GD's position marked, converging to the single minimum.*

### Convergence of GD for LoR

- The BCE loss is *convex* ➜ it **does not have multiple local minima**.
- When the data is *not linearly separable*, BCE has a **single local minimum** (some positive value), and GD will converge to it.
- When the data *is linearly separable*, BCE has **no local minimum**, but it **approaches zero** when we use a separating hyperplane:
  - Let $w$ be weights associated with a hyperplane that perfectly separates the data: $w^\top x^{(i)} > 0 \Leftrightarrow y_i = 1$.
  - Then for any scaling factor $\alpha > 1$, we have:

$$\mathrm{BCE}(w;D) \;>\; \mathrm{BCE}(\alpha w;D) \;>\; 0$$

  - This means that we can increase $\lVert w \rVert$ without changing the hyperplane itself (increase the slope of the sigmoid).
- So, in theory, when the data is *linearly separable*, the loss approaches 0 as we scale a separating hyperplane such that $\lVert w \rVert^2 \to \infty$. However, convergence to this solution might be tricky.
- This can be addressed by adding a regularizing term of $\lVert w \rVert^2$ to the BCE loss.

### Linear classification algorithms — update rules compared

- **Perceptron algorithm update** (Not GD !!) $\;(y_i \in \{-1,1\})$:

$$w \leftarrow w - \eta\left(\operatorname{sign}\left(w^\top x^{(i)}\right) - y^{(i)}\right)x^{(i)}$$

- **Update in GD for least mean squares (LMS)** $\;(y_i \in \{-1,1\})$:

$$w \leftarrow w - \eta\,\frac{2}{n}\sum_{i=1}^{n}\left(w^\top x^{(i)} - y^{(i)}\right)x^{(i)}$$

- **Update in GD for logistic regression (LoR)** $\;(y_i \in \{0,1\})$:

$$w \leftarrow w - \eta\,\frac{1}{n}\sum_{i=1}^{n}\left(\sigma\left(w^\top x^{(i)}\right) - y^{(i)}\right)x^{(i)}$$

---

## 6. Performance Evaluation Metrics for Binary (Linear) Classifiers

### Classification error types

Given data and a binary classifier, each sample is associated with one of the following categories:

- **True positive (TP)** – correctly classified positive sample
- **True negative (TN)** – correctly classified negative sample
- **False positive (FP)** – negative sample misclassified as positive
- **False negative (FN)** – positive sample misclassified as negative

*Figure: two overlapping red/blue point clouds with a separating line; individual points near the boundary are labeled TP, FP, FN, TN according to their true color vs. the side of the line they fall on.*

### Trading off FP vs. FN

- When training a classifier (e.g. via LoR), we typically aim to minimize the overall number of training errors (FP + FN).
- However, in some scenarios, we may prefer to avoid one type of error at the expense of the other.
- For example, in disease diagnosis, FNs are typically considered worse than FPs, because a FP might be reclassified as negative with additional tests.
- With linear classifiers, we can control the rate of FPs and FNs by **shifting the separating hyperplane** (changing $w_0$).
- In LoR, this can also be done by **modifying the classification threshold** (default is at $\hat{y}_{(w_0,w)}(x) = 0.5$).

### Tuning the classification threshold — worked example

- We trained a LoR classifier on one-dimensional data (blue = positive, red = negative, overlapping around the boundary), obtaining a decreasing sigmoid $\hat{y}_{(w_0,w)}(x) = \sigma(w_0 + w_1 x)$; samples with $\hat{y}_{(w_0,w)}(x) \ge 0.5$ (left of $H_w = -\frac{w_0}{w_1}$) are classified positive, and samples with $\hat{y}_{(w_0,w)}(x) < 0.5$ negative.
- **This classifier has two FNs and one FP.**
- **Increasing the classification threshold from 0.5 to 0.62** converts one FP to a TN, but also one TP to a FN.
- The same effect can be obtained by keeping a classification threshold of 0.5 and increasing $w_0$ (to some $w_0' < w_0$), i.e., using $\hat{y}_{(w_0',w)}(x) = \sigma(w_0' + w_1 x)$ — this shifts the decision boundary without changing the slope.

*Figure sequence: the sigmoid with the positive region (blue background) and negative region (red background); raising the threshold moves the decision boundary left, relabeling points — one red point becomes TN while one blue point becomes an additional FN; the equivalent $w_0'$ version shows the hyperplane itself shifted (dashed line at the old position).*

### Key Performance Indicators (KPIs)

Different metrics are used to capture the accuracy of a binary classifier:

- **Accuracy** $= \frac{\mathrm{TP}+\mathrm{TN}}{\mathrm{P}+\mathrm{N}} = \frac{\mathrm{TP}+\mathrm{TN}}{\mathrm{TP}+\mathrm{TN}+\mathrm{FP}+\mathrm{FN}}$
- **True positive rate (TPR)** $= \frac{\mathrm{TP}}{\mathrm{P}} = \frac{\mathrm{TP}}{\mathrm{TP}+\mathrm{FN}}$ (also called *Recall*)
- **False positive rate (FPR)** $= \frac{\mathrm{FP}}{\mathrm{N}} = \frac{\mathrm{FP}}{\mathrm{FP}+\mathrm{TN}}$ (also called *Fall-out*)
- **Positive predicted value (PPV)** $= \frac{\mathrm{TP}}{\mathrm{TP}+\mathrm{FP}}$ (also called *Precision*)
- **$F_1$ score** $= 2\,\frac{\mathrm{TPR}\times\mathrm{PPV}}{\mathrm{TPR}+\mathrm{PPV}}$ (the harmonic mean of *Precision* and *Recall*)

These measures are called *key performance indicators (KPIs)* and each one focuses on different aspects of accuracy. (More details and examples in the recitation.)

### ROC and PR curves

- We can evaluate all "shifted" versions of a given linear classifier by computing their KPIs and plotting one against the other.
- *Receiver operating characteristic (ROC) curve*: TPR (recall) $= \frac{\mathrm{TP}}{\mathrm{TP}+\mathrm{FN}}$ vs. FPR (fall-out) $= \frac{\mathrm{FP}}{\mathrm{FP}+\mathrm{TN}}$.
- *Precision-recall (PR) curve*: PPV (precision) $= \frac{\mathrm{TP}}{\mathrm{TP}+\mathrm{FP}}$ vs. TPR (recall) $= \frac{\mathrm{TP}}{\mathrm{TP}+\mathrm{FN}}$.
- The overall utility of this family of classifiers is measured by the *area under the curves (AUC)* for ROC and/or PR. (More details and examples in the recitation.)

*Figure: the point clouds with a double-headed arrow indicating shifting the separating hyperplane; an ROC plot of True Positive Rate vs. False Positive Rate showing a curve bowing toward the top-left above the diagonal, with AUC = 0.85.*

---

## 7. Multi-class Linear Classification

### Multi-class classification

- We wish to classify data into $k > 2$ possible classes.
- Example — MNIST data:
  - 70,000 bitmap images ($28 \times 28$) with their digit label "0"–"9".
  - We'd like to train a classifier to predict the digit from the image.
- Each image is flattened (with a bias feature) into $x \in \mathbb{R}^{28\times 28 + 1} = \mathbb{R}^{785}$; the model/predictor outputs a class label $y \in \{0,\dots,9\}$.

*Figure: a grid of handwritten MNIST digits; a sample image of a "5" flattened into a feature vector, passed through a model that outputs the class label 5 among the ten options.*

### One vs. All (OvA) binary classifier

We wish to classify data into $k > 2$ possible classes using linear classifiers (that we train using LoR):

- Train $k$ separate binary classifiers $\hat{y}_{w^{(1)}} \dots \hat{y}_{w^{(k)}}$ using LoR.
- Classifier $\hat{y}_{w^{(j)}}$ discriminates class $j$ from **all other classes**:

$$\hat{y}_{w^{(j)}} = \sigma\left({w^{(j)}}^\top x\right) \qquad (\text{"}j\text{" is compared to "not } j\text{"})$$

- This is called a *One vs. All (OvA)* classifier.

*Figure: MNIST "5" image as $x \in \mathbb{R}^{785}$ multiplied by $w^{(5)} \in \mathbb{R}^{785}$ and passed through $\sigma$; if $\sigma({w^{(5)}}^\top x) \ge 0.5$ output "5", if $< 0.5$ output "Not 5".*

### Combining OvA classifiers

- Train $k$ separate binary classifiers $\hat{y}_{w^{(1)}} \dots \hat{y}_{w^{(k)}}$ using LoR.
- Aggregate the $k$ classifiers into a $(p+1)\times k$ matrix $W$.
- Compute the vector $\sigma(W^\top x) \in \mathbb{R}^k$ of classification probs, and select its **max index** $j$.

*Figure: for MNIST, $W \in \mathbb{R}^{785\times 10}$; the input $x \in \mathbb{R}^{785}$ is mapped to $\sigma(W^\top x)$, and an argmax over the 10 entries outputs the predicted digit (5).*

**Remarks:**

- The max index of $\sigma(W^\top x)$ is the same as the max index of $W^\top x$.
- $[\,W^\top x\,]_j =$ dist of $x$ to the hyperplane of the $j$-th classifier (in units of $1/\lVert w \rVert$).
- $[\sigma(W^\top x)]_j =$ prob of labeling $x$ with "$j$" by the $j$-th classifier (according to the LoR model).

### Classification of MNIST data — example

The ten OvA LoR classifiers trained on the MNIST data:

- $w^{(j)} \in \mathbb{R}^{785}$; shown as $28 \times 28$ bitmaps without $w_0^{(j)}$.

*Figure: the ten weight vectors $w^{(0)},\dots,w^{(9)}$ rendered as heat-map bitmaps (red = positive weights, blue = negative weights); each roughly traces the shape of its digit.*

**Do the images below correspond to the digit 3?** (checking with classifier $w^{(3)}$, using the element-wise product $x \odot w^{(3)}$):

- Image of a "1": ${w^{(3)}}^\top x = -0.74$ — the sigmoid value is below $0.5$ ⇒ classified "not 3".
- Image of a "3": ${w^{(3)}}^\top x = 8.45$ — the sigmoid value is near $1$ ⇒ classified "3".

*Figure: each input image, the weight bitmap $w^{(3)}$, and their element-wise product $x \odot w^{(3)}$; a sigmoid plot marks where each score lands relative to the 0.5 threshold.*

---

## 8. Logistic Regression — Summary

- Logistic regression (LoR) is one of the most popular approaches for **linear classification** (and is used in artificial neural networks).
- Based on the assumption of linear log-odds:

$$\log\left[\frac{\hat{y}_{(w_0,w)}(x)}{1-\hat{y}_{(w_0,w)}(x)}\right] = w_0 + w^\top x \quad\Rightarrow\quad \hat{y}_{(w_0,w)}(x) = \frac{1}{1+e^{-(w_0+w^\top x)}}$$

- This probabilistic model implies the *binary cross entropy (BCE)* loss, which is minimized using gradient descent (GD).
- LoR is typically applied to data that is *not linearly separable*, and then you need to consider evaluation metrics (e.g. precision, recall).
- If data is *linearly separable*, BCE approaches 0 as we scale a separating hyperplane, but convergence of GD can be tricky (so, the Perceptron algorithm is still preferable for this case).
- Extends to multiple classes, e.g., using one-vs-all (OvA).
