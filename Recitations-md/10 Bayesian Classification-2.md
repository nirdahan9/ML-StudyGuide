# Bayesian Classification (Recitation 10)

> Source: `Recitations/10 Bayesian Classification-2.pdf` (65 slides, Reichman University — Machine Learning from Data).

## Agenda

1. Bayesian classification
2. Full and naïve Bayes classifiers
3. Influence of prior on classification
4. Classification loss
5. Laplace smoothing

## Basic Concepts in Bayesian Classification

- **Conditional Probability (Likelihood):** $P(X = x \mid Y = y)$
  - Probability of the features given the class label
  - Typically learned from data
- **Joint Probability:** $P(X = x, Y = y)$
  - Probability of the features jointly with the class label
  - Product of conditional and prior probabilities:

$$P(X = x, Y = y) = P(Y = y)\,P(X = x \mid Y = y)$$

- **Posterior Probability:** $P(Y = y \mid X = x)$
  - Probability of the class label given the features
  - Obtained by Bayes law:

$$P(Y = y \mid X = x) = \frac{P(X = x, Y = y)}{P(X = x)} = \frac{P(Y = y)\,P(X = x \mid Y = y)}{P(X = x)}$$

## Basic Principles of Bayesian Classification

- Bayesian classification predicts the class label that **maximizes the posterior probability** $P(Y = y \mid X = x)$.
- This is the same as maximizing the **joint probability** $P(X = x, Y = y)$, because $P(X = x)$ doesn't depend on the class label.
- If needed, the data probability $P(X = x)$ can be obtained by:

$$P(X = x) = \sum_y P(X = x, Y = y) = \sum_y P(Y = y)\,P(X = x \mid Y = y)$$

## Plant Classification — based on exam question (MOED A 2025)

- A botanist studies two similar species of flowers, **A**floris and **B**ifloris.
- She wishes to classify them based on two features: **color** ($X_1$) and **number of petals** ($X_2$).
- She collected 20 samples in a field in Herzliya park and recorded them in the following table.
- We will help her train and apply classifiers based on this dataset.

| Sample id ($i$) | Color ($X_1$) | # petals ($X_2$) | Species ($y$) |
|---|---|---|---|
| 1 | p (purple) | 3 | A (Afloris) |
| 2 | p (purple) | 5 | A (Afloris) |
| 3 | r (red) | 3 | A (Afloris) |
| 4 | r (red) | 4 | A (Afloris) |
| 5 | r (red) | 4 | A (Afloris) |
| 6 | r (red) | 4 | A (Afloris) |
| 7 | r (red) | 4 | A (Afloris) |
| 8 | r (red) | 5 | A (Afloris) |
| 9 | p (purple) | 3 | B (Bifloris) |
| 10 | p (purple) | 3 | B (Bifloris) |
| 11 | p (purple) | 3 | B (Bifloris) |
| 12 | p (purple) | 3 | B (Bifloris) |
| 13 | p (purple) | 3 | B (Bifloris) |
| 14 | p (purple) | 4 | B (Bifloris) |
| 15 | p (purple) | 4 | B (Bifloris) |
| 16 | p (purple) | 4 | B (Bifloris) |
| 17 | r (red) | 3 | B (Bifloris) |
| 18 | r (red) | 5 | B (Bifloris) |
| 19 | r (red) | 5 | B (Bifloris) |
| 20 | r (red) | 5 | B (Bifloris) |

## Training a Bayesian Classifier — recap

**Training** given training data $D = \{(x^{(i)}, y^{(i)})\}_{i=1}^{n}$:

1. For each class label $j = 1 \ldots k$: *(Afloris and Bifloris in our case)*
   1. Identify training data for class $y$: $D_y = \{(x, y') \in D \mid y' = y\}$
   2. Estimate the **class prior probability** $\hat{\pi}_y = |D_y| / |D|$
   3. Estimate the **class conditional** $f_{X \mid Y=y}$ for class $y$ by fitting a $p$-dimensional PDF to $D_y$ *(here: a multinomial distribution, based on normalized counts)*

**In Naïve Bayes:**

- For each feature $j = 1 \ldots p$:
  - Estimate the **feature-specific class conditional** $f_{X_j \mid Y=y}$ for feature $j$ and class $y$ by fitting a 1D PDF to $D_{yj} = \{x_j \mid x \in D_y\}$ *(here: a multinomial distribution, based on normalized counts)*

## Exercise 1 — Train full & naïve Bayes classifiers

We wish to help the botanist train a **full Bayes** and a **naïve Bayes** classifier based on this dataset.

- Assume that the class label (species) and the features (color and number of petals) are **categorical random variables**.
- We need to estimate the **class priors** and the **class conditional probabilities** of the features.

### Step 1: counts per configuration

The parameters of both models depend on the number of samples in each configuration $(x_1, x_2, y)$. So, we first compute counts for each of the possible $2 \times 3 \times 2 = 12$ configurations:

| Color ($X_1$) | # petals ($X_2$) | Species ($y$) | Count |
|---|---|---|---|
| p | 3 | A | 1 |
| p | 4 | A | 0 |
| p | 5 | A | 1 |
| r | 3 | A | 1 |
| r | 4 | A | 4 |
| r | 5 | A | 1 |
| p | 3 | B | 5 |
| p | 4 | B | 3 |
| p | 5 | B | 0 |
| r | 3 | B | 1 |
| r | 4 | B | 0 |
| r | 5 | B | 3 |

### Step 2: prior probabilities (shared by both models)

$\pi_j$ for $j \in \{\mathrm{A}, \mathrm{B}\}$ (A — Afloris; B — Bifloris):

$$\pi_\mathrm{A} = \frac{|D_\mathrm{A}|}{|D|} = \frac{8}{20} = 0.4 \qquad ; \qquad \pi_\mathrm{B} = \frac{|D_\mathrm{B}|}{|D|} = \frac{12}{20} = 0.6$$

### Step 3a: class conditionals — full Bayes

Class conditional probabilities $p(x_1, x_2 \mid y) = P(X_1 = x_1, X_2 = x_2 \mid Y = y)$ for all combinations of values $(x_1, x_2, y)$:

- These are obtained by the number of samples with configuration $(x_1, x_2, y)$ divided by $|D_y|$ (the number of samples in class $y$).

| $x_1$ | $x_2$ | $y$ | $p(x_1, x_2 \mid y)$ |
|---|---|---|---|
| p | 3 | A | $1/8 = 0.125$ |
| p | 4 | A | $0/8 = 0$ |
| p | 5 | A | $1/8 = 0.125$ |
| r | 3 | A | $1/8 = 0.125$ |
| r | 4 | A | $4/8 = 0.5$ |
| r | 5 | A | $1/8 = 0.125$ |
| p | 3 | B | $5/12 \approx 0.417$ |
| p | 4 | B | $3/12 = 0.25$ |
| p | 5 | B | $0/12 = 0$ |
| r | 3 | B | $1/12 \approx 0.083$ |
| r | 4 | B | $0/12 = 0$ |
| r | 5 | B | $3/12 = 0.25$ |

- Note that **some class conditional probabilities are 0**, which could be problematic *(we return to this issue later)*.

### Step 3b: class conditionals — naïve Bayes

Class conditional probabilities are computed **separately for each feature**: $P(X_j = x_j \mid Y = y)$ for all combinations of $(j, x_j, y)$. The counts per feature are obtained by summing the joint configuration counts:

| Feature ($j$) | Value ($x_j$) | Species ($y$) | Count | $P(X_j = x_j \mid Y = y)$ |
|---|---|---|---|---|
| 1 | p | A | $1 + 0 + 1 = 2$ | $2/8 = 0.25$ |
| 1 | r | A | $1 + 4 + 1 = 6$ | $6/8 = 0.75$ |
| 2 | 3 | A | $1 + 1 = 2$ | $2/8 = 0.25$ |
| 2 | 4 | A | $0 + 4 = 4$ | $4/8 = 0.5$ |
| 2 | 5 | A | $1 + 1 = 2$ | $2/8 = 0.25$ |
| 1 | p | B | $5 + 3 + 0 = 8$ | $8/12 \approx 0.667$ |
| 1 | r | B | $1 + 0 + 3 = 4$ | $4/12 \approx 0.333$ |
| 2 | 3 | B | $5 + 1 = 6$ | $6/12 = 0.5$ |
| 2 | 4 | B | $3 + 0 = 3$ | $3/12 = 0.25$ |
| 2 | 5 | B | $0 + 3 = 3$ | $3/12 = 0.25$ |

### Summary of the trained models

- **Prior probabilities** (shared by the full and naïve Bayes models): $\pi_\mathrm{A} = 0.4$ ; $\pi_\mathrm{B} = 0.6$
- **Full Bayes:** the 12-row table of joint class conditionals $p(x_1, x_2 \mid y)$ above.
- **Naïve Bayes:** the 10-row table of per-feature class conditionals $P(X_j = x_j \mid Y = y)$ above.

## Exercise 2 — Predict

We now would like to help the botanist use the two classifiers we trained to predict the species of several samples she collected:

| Sample id ($i$) | Color ($X_1$) | Num petals ($X_2$) | Species ($y$) |
|---|---|---|---|
| 21 | p (purple) | 5 | ? |
| 22 | r (red) | 3 | ? |

**Tasks:**

- For each sample, compute the **posterior probability** for it to belong to each of the two species based on the two Bayes models trained in Exercise 1.
- Use these posterior probabilities to predict its species based on **MAP classification**.
- Do the two classifiers agree on the MAP classification of these samples?

For each sample and each classifier we need to compute: the joint probabilities $P(X=x, Y=\mathrm{A})$ and $P(X=x, Y=\mathrm{B})$, the marginal data probability $P(X=x)$, and the posterior probabilities $P(Y=\mathrm{A} \mid X=x)$ and $P(Y=\mathrm{B} \mid X=x)$.

### Sample 21 $(x_1, x_2) = (\mathrm{p}, 5)$, full Bayes

| Quantity | Computation |
|---|---|
| Joint probability $P(X=x, Y=\mathrm{A})$ | $\pi_\mathrm{A} \times p(\mathrm{p}, 5 \mid \mathrm{A}) = 0.4 \times 0.125 = 0.05$ |
| Joint probability $P(X=x, Y=\mathrm{B})$ | $\pi_\mathrm{B} \times p(\mathrm{p}, 5 \mid \mathrm{B}) = 0.6 \times 0 = 0.0$ |
| Marginal data probability $P(X=x)$ | $P(X=x, Y=\mathrm{A}) + P(X=x, Y=\mathrm{B}) = 0.05 + 0 = 0.05$ |
| Posterior $P(Y=\mathrm{A} \mid X=x)$ | $\dfrac{P(X=x, Y=\mathrm{A})}{P(X=x)} = \dfrac{0.05}{0.05} = 1$ |
| Posterior $P(Y=\mathrm{B} \mid X=x)$ | $\dfrac{P(X=x, Y=\mathrm{B})}{P(X=x)} = \dfrac{0}{0.05} = 0$ |

### Sample 21, naïve Bayes

| Quantity | Computation |
|---|---|
| Joint probability $P(X=x, Y=\mathrm{A})$ | $\pi_\mathrm{A} \times P(X_1{=}\mathrm{p} \mid \mathrm{A}) \times P(X_2{=}5 \mid \mathrm{A}) = 0.4 \times 0.25 \times 0.25 = 0.025$ |
| Joint probability $P(X=x, Y=\mathrm{B})$ | $\pi_\mathrm{B} \times P(X_1{=}\mathrm{p} \mid \mathrm{B}) \times P(X_2{=}5 \mid \mathrm{B}) = 0.6 \times 0.667 \times 0.25 = 0.1$ |
| Marginal data probability $P(X=x)$ | $0.025 + 0.1 = 0.125$ |
| Posterior $P(Y=\mathrm{A} \mid X=x)$ | $\dfrac{0.025}{0.125} = 0.2$ |
| Posterior $P(Y=\mathrm{B} \mid X=x)$ | $\dfrac{0.1}{0.125} = 0.8$ |

### Sample 21 — full Bayes vs. naïve Bayes

| Quantity | Full Bayes | Naïve Bayes |
|---|---|---|
| $P(X=x, Y=\mathrm{A})$ | **0.05** | 0.025 |
| $P(X=x, Y=\mathrm{B})$ | 0 | **0.1** |
| $P(X=x)$ | 0.05 | 0.125 |
| $P(Y=\mathrm{A} \mid X=x)$ | **1** (MAP) | 0.2 |
| $P(Y=\mathrm{B} \mid X=x)$ | 0 | **0.8** (MAP) |

- The **full Bayes** classifier predicts this sample to belong to species **Afloris** ($y = \mathrm{A}$).
- The **naïve Bayes** classifier predicts this sample to belong to species **Bifloris** ($y = \mathrm{B}$).

### Sample 22 $(x_1, x_2) = (\mathrm{r}, 3)$, full Bayes

| Quantity | Computation |
|---|---|
| Joint probability $P(X=x, Y=\mathrm{A})$ | $\pi_\mathrm{A} \times p(\mathrm{r}, 3 \mid \mathrm{A}) = 0.4 \times 0.125 = 0.05$ |
| Joint probability $P(X=x, Y=\mathrm{B})$ | $\pi_\mathrm{B} \times p(\mathrm{r}, 3 \mid \mathrm{B}) = 0.6 \times 0.083 = 0.05$ |
| Marginal data probability $P(X=x)$ | $0.05 + 0.05 = 0.1$ |
| Posterior $P(Y=\mathrm{A} \mid X=x)$ | $\dfrac{0.05}{0.1} = 0.5$ |
| Posterior $P(Y=\mathrm{B} \mid X=x)$ | $\dfrac{0.05}{0.1} = 0.5$ |

### Sample 22, naïve Bayes

| Quantity | Computation |
|---|---|
| Joint probability $P(X=x, Y=\mathrm{A})$ | $\pi_\mathrm{A} \times P(X_1{=}\mathrm{r} \mid \mathrm{A}) \times P(X_2{=}3 \mid \mathrm{A}) = 0.4 \times 0.75 \times 0.25 = 0.075$ |
| Joint probability $P(X=x, Y=\mathrm{B})$ | $\pi_\mathrm{B} \times P(X_1{=}\mathrm{r} \mid \mathrm{B}) \times P(X_2{=}3 \mid \mathrm{B}) = 0.6 \times 0.333 \times 0.5 = 0.1$ |
| Marginal data probability $P(X=x)$ | $0.075 + 0.1 = 0.175$ |
| Posterior $P(Y=\mathrm{A} \mid X=x)$ | $\dfrac{0.075}{0.175} = \dfrac{3}{7}$ |
| Posterior $P(Y=\mathrm{B} \mid X=x)$ | $\dfrac{0.1}{0.175} = \dfrac{4}{7}$ |

### Sample 22 — full Bayes vs. naïve Bayes

| Quantity | Full Bayes | Naïve Bayes |
|---|---|---|
| $P(X=x, Y=\mathrm{A})$ | 0.05 | 0.075 |
| $P(X=x, Y=\mathrm{B})$ | 0.05 | 0.1 |
| $P(X=x)$ | 0.1 | 0.175 |
| $P(Y=\mathrm{A} \mid X=x)$ | 0.5 (MAP?) | 0.429 |
| $P(Y=\mathrm{B} \mid X=x)$ | 0.5 (MAP?) | **0.571** (MAP) |

- The **full Bayes** classifier assigns the **same** joint / posterior probabilities to both classes ($y = \mathrm{A}$ / $\mathrm{B}$) — the MAP prediction is a tie.
- The **naïve Bayes** classifier predicts this sample to belong to species **Bifloris** ($y = \mathrm{B}$).

## Exercise 3 — Analyzing the naïve Bayes classifier

The naïve Bayes classifier produces the same prediction (species B) for both samples.

**Task:** Specify all combinations of features (color and number of petals) for which the naïve Bayes classifier would result in a MAP classification for **species A**.

### Solution

We wish to find all combinations $(x_1, x_2)$ for which the naïve Bayes classifier predicts $y = \mathrm{A}$. These $(x_1, x_2)$ should satisfy:

$$\frac{\pi_\mathrm{A} \times P(X_1 = x_1 \mid \mathrm{A}) \times P(X_2 = x_2 \mid \mathrm{A})}{\pi_\mathrm{B} \times P(X_1 = x_1 \mid \mathrm{B}) \times P(X_2 = x_2 \mid \mathrm{B})} > 1$$

We plug in the prior probabilities ($\pi_\mathrm{A} = 0.4$, $\pi_\mathrm{B} = 0.6$) and get this condition on the class-conditional probabilities:

$$\frac{P(X_1 = x_1 \mid \mathrm{A}) \times P(X_2 = x_2 \mid \mathrm{A})}{P(X_1 = x_1 \mid \mathrm{B}) \times P(X_2 = x_2 \mid \mathrm{B})} > \frac{3}{2}$$

Equivalently: which $(x_1, x_2)$ satisfy

$$\frac{P(X_1 = x_1 \mid \mathrm{A})}{P(X_1 = x_1 \mid \mathrm{B})} \times \frac{P(X_2 = x_2 \mid \mathrm{A})}{P(X_2 = x_2 \mid \mathrm{B})} > \frac{3}{2} \; ?$$

**We consider the feature values one by one:**

$$x_1 = \mathrm{p}: \ \frac{P(X_1 = x_1 \mid \mathrm{A})}{P(X_1 = x_1 \mid \mathrm{B})} = \frac{3}{8} \quad ; \quad x_1 = \mathrm{r}: \ \frac{P(X_1 = x_1 \mid \mathrm{A})}{P(X_1 = x_1 \mid \mathrm{B})} = \frac{9}{4}$$

$$x_2 = 3: \ \frac{P(X_2 = x_2 \mid \mathrm{A})}{P(X_2 = x_2 \mid \mathrm{B})} = \frac{1}{2} \quad ; \quad x_2 = 4: \ \frac{P(X_2 = x_2 \mid \mathrm{A})}{P(X_2 = x_2 \mid \mathrm{B})} = 2 \quad ; \quad x_2 = 5: \ \frac{P(X_2 = x_2 \mid \mathrm{A})}{P(X_2 = x_2 \mid \mathrm{B})} = 1$$

Now we need to look for assignments for $X_1$ and $X_2$ for which the product of ratios of conditional probabilities can be $> \frac{3}{2}$:

- Under $X_1 = \mathrm{p}$, the maximum ratio of conditional probabilities is $\frac{3}{8} \times 2 = \frac{3}{4} < \frac{3}{2}$.
- So, the only value of $X_1$ that satisfies the condition above is $X_1 = \mathrm{r}$.
- Given $X_1 = \mathrm{r}$, the two assignments $X_2 = 4$ and $X_2 = 5$ satisfy the requirement, with ratios of conditional probabilities $\frac{9}{4} \times 2 = \frac{9}{2} > \frac{3}{2}$ and $\frac{9}{4} \times 1 = \frac{9}{4} > \frac{3}{2}$.

**Answer:** The feature vectors for which the naïve Bayes classifier predicts species Afloris are $(x_1, x_2) = (\mathbf{r}, \mathbf{4})$ and $(x_1, x_2) = (\mathbf{r}, \mathbf{5})$.

## Exercise 4 — Influence of the prior

- The botanist realized that the two test samples 21–22 were collected from a **different field** than the one from which she collected the training samples 1–20.
- Consequently, she is not sure that the prior probabilities estimated in Exercise 1 are relevant for the classification of the two test samples.
- **Task:** To reassure her, find the **range of prior probabilities** for which the predictions given in Exercise 2 based on the **naïve Bayes classifier** remain unchanged (both samples predicted as B).

### Solution

We revisit the computation of the joint probabilities with the class labels for the two samples, keeping the priors $\pi_\mathrm{A}, \pi_\mathrm{B}$ as unknowns:

**Sample 21** $(\mathrm{p}, 5)$:

$$P(X=x, Y=\mathrm{A}) = \pi_\mathrm{A} \times P(X_1{=}\mathrm{p} \mid \mathrm{A}) \times P(X_2{=}5 \mid \mathrm{A}) = \frac{1}{16}\pi_\mathrm{A}$$

$$P(X=x, Y=\mathrm{B}) = \pi_\mathrm{B} \times P(X_1{=}\mathrm{p} \mid \mathrm{B}) \times P(X_2{=}5 \mid \mathrm{B}) = \frac{1}{6}\pi_\mathrm{B}$$

Requiring $P(X=x, Y=\mathrm{B}) > P(X=x, Y=\mathrm{A})$ gives:

$$\Rightarrow \frac{\pi_\mathrm{B}}{\pi_\mathrm{A}} > \frac{6}{16} = \frac{3}{8}$$

**Sample 22** $(\mathrm{r}, 3)$:

$$P(X=x, Y=\mathrm{A}) = \pi_\mathrm{A} \times P(X_1{=}\mathrm{r} \mid \mathrm{A}) \times P(X_2{=}3 \mid \mathrm{A}) = \frac{3}{16}\pi_\mathrm{A}$$

$$P(X=x, Y=\mathrm{B}) = \pi_\mathrm{B} \times P(X_1{=}\mathrm{r} \mid \mathrm{B}) \times P(X_2{=}3 \mid \mathrm{B}) = \frac{1}{6}\pi_\mathrm{B}$$

$$\Rightarrow \frac{\pi_\mathrm{B}}{\pi_\mathrm{A}} > \frac{18}{16} = \frac{9}{8}$$

To guarantee that the naïve Bayes classifier would predict species Bifloris for **both** samples, we need to have (the binding constraint is the second one):

$$\frac{\pi_\mathrm{B}}{\pi_\mathrm{A}} > \frac{9}{8} \;\Leftrightarrow\; \frac{\pi_\mathrm{B}}{1 - \pi_\mathrm{B}} > \frac{9}{8} \;\Leftrightarrow\; 8\pi_\mathrm{B} > 9(1 - \pi_\mathrm{B}) \;\Leftrightarrow\; 17\pi_\mathrm{B} > 9 \;\Leftrightarrow\; \pi_\mathrm{B} > \frac{9}{17} \approx 0.529$$

**Answer:**

$$\pi_\mathrm{B} > \frac{9}{17} \approx 0.529 \qquad ; \qquad \pi_\mathrm{A} < \frac{8}{17} \approx 0.471$$

As long as $\pi_\mathrm{B} \in \left(\frac{9}{17},\, 1\right]$ (or $\pi_\mathrm{A} \in \left[0,\, \frac{8}{17}\right)$), both samples will be classified as Bifloris.

## Exercise 5 — Classification loss

After convincing the botanist that the priors estimated in Exercise 1 are valid for samples 21–22, she tells you that there are different costs associated with different types of classification error:

- Classifying an Afloris flower as Bifloris costs $\lambda_{\mathrm{BA}} = 2$
- Classifying a Bifloris flower as Afloris costs $\lambda_{\mathrm{AB}} = 1$

**Tasks:**

- For each sample (21–22), compute the **expected classification risk (cost)** associated with each species under the naïve Bayes model learned in Exercise 1.
- For each sample, specify the predicted species that **minimizes the expected risk**.

### Solution

The classification loss matrix (rows = predicted, columns = true class; order A, B):

$$\lambda = \begin{pmatrix} 0 & 1 \\ 2 & 0 \end{pmatrix}$$

The **expected classification risk** of predicting $Y = y$:

$$\sum_{y'} P(Y = y' \mid X = x)\, \lambda_{y, y'}$$

*Explanation:* we consider all options for the true class label ($y'$) and use their posterior probabilities to compute an average loss / cost.

In our case (two classes) this is:

$$P(Y = \mathrm{A} \mid X = x)\, \lambda_{y, \mathrm{A}} + P(Y = \mathrm{B} \mid X = x)\, \lambda_{y, \mathrm{B}} = P(Y = \bar{y} \mid X = x)\, \lambda_{y, \bar{y}}$$

where $\bar{y}$ is the "opposite" class to $y$ (the diagonal entries of $\lambda$ are 0).

Recall the posterior probabilities under the naïve Bayes model for each of the two samples (from Exercise 2):

| | Sample 21 | Sample 22 |
|---|---|---|
| $P(Y = \mathrm{A} \mid X = x)$ | $\frac{1}{5}$ | $\frac{3}{7}$ |
| $P(Y = \mathrm{B} \mid X = x)$ | $\frac{4}{5}$ | $\frac{4}{7}$ |

The resulting expected loss values for each sample and each class label (minimum-loss label in **bold**):

| Predicted | Sample 21 | Sample 22 |
|---|---|---|
| $Y = \mathrm{A}$ | $\frac{4}{5}\lambda_{\mathrm{AB}} = \frac{4}{5}$ | $\mathbf{\frac{4}{7}\lambda_{\mathrm{AB}} = \frac{4}{7}}$ |
| $Y = \mathrm{B}$ | $\mathbf{\frac{1}{5}\lambda_{\mathrm{BA}} = \frac{2}{5}}$ | $\frac{3}{7}\lambda_{\mathrm{BA}} = \frac{6}{7}$ |

**Answer:** the labels with min loss for each sample (the highlighted cells in the slide's loss table) are:

- Sample 21: predict $y = \mathrm{B}$ (expected loss $\frac{2}{5} < \frac{4}{5}$)
- Sample 22: predict $y = \mathrm{A}$ (expected loss $\frac{4}{7} < \frac{6}{7}$)

The slide also fills the predictions into the samples table:

| id | $\mathbf{x}_1$ | $\mathbf{x}_2$ | $y$ |
|---|---|---|---|
| 21 | p | 5 | **A** |
| 22 | r | 3 | **B** |

*Note: the slide appears inconsistent here — the $y$ values filled into its samples table (21 → A, 22 → B) are swapped relative to the min-loss cells highlighted in its own loss table (21 → B with loss $\frac{2}{5}$, 22 → A with loss $\frac{4}{7}$), which follow from the computation above.*

## Exercise 6 — Zero counts

- The botanist discovered **four new flower samples** with $X_2 = 6$ petals.
- All four are from the **Afloris** species — see the updated configuration-count table (rows involving $X_2 = 6$ are highlighted on the slide, shown in bold here):

| Color ($X_1$) | # petals ($X_2$) | Species ($y$) | Count |
|---|---|---|---|
| p | 3 | A | 1 |
| p | 4 | A | 0 |
| p | 5 | A | 1 |
| **p** | **6** | **A** | **1** |
| r | 3 | A | 1 |
| r | 4 | A | 4 |
| r | 5 | A | 1 |
| **r** | **6** | **A** | **3** |
| p | 3 | B | 5 |
| p | 4 | B | 3 |
| p | 5 | B | 0 |
| **p** | **6** | **B** | **0** |
| r | 3 | B | 1 |
| r | 4 | B | 0 |
| r | 5 | B | 3 |
| **p** | **6** | **B** | **0** |

*Note: the last row is printed on the slide as "p 6 B 0", duplicating the earlier "p 6 B" row — apparently a typo for "r 6 B 0" (the count slides of the next exercise indeed compute $n_{2,6,\mathrm{B}} = 0 + 0 = 0$ from two rows).*

- Fitting a discrete naïve Bayes model to this dataset would give us

$$P(X_2 = 6 \mid Y = \mathrm{B}) = \frac{0}{12} = 0$$

- This means that any sample with $X_2 = 6$ petals will have **zero posterior probability** for being classified as Bifloris.
- However, we don't know that it's **impossible** for a Bifloris flower to have 6 petals.
- All we know is that the frequency of such flowers is approximately $< \frac{1}{n}$ (but could still be $> 0$).

## Laplace Smoothing

- **Laplace smoothing** is a simple standard technique used in discrete naïve Bayes models to **avoid zero class conditional probabilities**.
- It effectively adds to the training set one "virtual sample" for each possible value of a given feature.
- **Formula for class-conditional:**

$$P(X_j = a \mid Y = y) = \frac{n_{j,a,y} + 1}{n_y + |A_j|}$$

  - $n_{j,a,y}$ — # samples in training set where $X_j = a$ and $Y = y$
  - $n_y$ — # samples in training set where $Y = y$
  - $A_j$ — the set of all possible values for $X_j$

- There's a **generalized version** in which each "virtual sample" has weight $\alpha$:

$$P(X_j = a \mid Y = y) = \frac{n_{j,a,y} + \alpha}{n_y + \alpha|A_j|}$$

($\alpha$ is called the **smoothing parameter**.)

## Exercise 6 — Zero counts and Laplace smoothing

**Task:** Fit a discrete naïve Bayes model to this dataset (the 24-sample dataset above, including the four new $X_2 = 6$ samples) and apply Laplace smoothing:

$$P(X_j = a \mid Y = y) = \frac{n_{j,a,y} + 1}{n_y + |A_j|}$$

### Solution

In this dataset:

- $n_\mathrm{A} = 12$ ; $n_\mathrm{B} = 12$
- $A_1 = \{\mathrm{p}, \mathrm{r}\}$ ; $A_2 = \{3, 4, 5, 6\}$

Per-feature counts (obtained by summing the joint configuration counts) and the resulting smoothed class conditionals, compared side-by-side with the unsmoothed values:

| Feature ($j$) | Value ($a$) | Species ($y$) | Count ($n_{j,a,y}$) | $P(X_j = a \mid Y = y)$ (Laplace) | Without smoothing |
|---|---|---|---|---|---|
| 1 | p | A | $1 + 0 + 1 + 1 = 3$ | $(3+1)/(12+2) \approx 0.286$ | $3/12 = 0.25$ |
| 1 | r | A | $1 + 4 + 1 + 3 = 9$ | $(9+1)/(12+2) \approx 0.714$ | $9/12 = 0.75$ |
| 2 | 3 | A | $1 + 1 = 2$ | $(2+1)/(12+4) = 0.1875$ | $2/12 \approx 0.167$ |
| 2 | 4 | A | $0 + 4 = 4$ | $(4+1)/(12+4) = 0.3125$ | $4/12 \approx 0.333$ |
| 2 | 5 | A | $1 + 1 = 2$ | $(2+1)/(12+4) = 0.1875$ | $2/12 \approx 0.167$ |
| 2 | 6 | A | $1 + 3 = 4$ | $(4+1)/(12+4) = 0.3125$ | $4/12 \approx 0.333$ |
| 1 | p | B | $5 + 3 + 0 + 0 = 8$ | $(8+1)/(12+2) \approx 0.643$ | $8/12 \approx 0.667$ |
| 1 | r | B | $1 + 0 + 3 + 0 = 4$ | $(4+1)/(12+2) \approx 0.357$ | $4/12 \approx 0.333$ |
| 2 | 3 | B | $5 + 1 = 6$ | $(6+1)/(12+4) = 0.4375$ | $6/12 = 0.5$ |
| 2 | 4 | B | $3 + 0 = 3$ | $(3+1)/(12+4) = 0.25$ | $3/12 = 0.25$ |
| 2 | 5 | B | $0 + 3 = 3$ | $(3+1)/(12+4) = 0.25$ | $3/12 = 0.25$ |
| 2 | 6 | B | $0 + 0 = 0$ | $(0+1)/(12+4) = \mathbf{0.0625}$ | $\mathbf{0/12 = 0}$ |

*The slide highlights the unsmoothed $0/12 = 0$ entry — the zero class conditional that Laplace smoothing turns into $0.0625 > 0$.*

*(The deck ends with a "Questions?" slide.)*
