# ML10 — Bayesian Classification, Probabilistic Models 2

> Merged file — contains the following decks in order: `ML10a_BayesianClassification-2` `ML10b_ProbModels2-2`

---

# Bayesian Classification

> Source: `ML10a_BayesianClassification-2.pdf` — CS3141: Machine Learning from Data (2026), Prof. Ilan Gronau & Dr. Alon Kipnis. Topics: Bayesian learning, Naïve Bayes.

**Overview (deck outline):**
- Probabilistic models for classification
- Bayesian classification
- Classification loss and minimizing risk
- Modeling Multiple Features
- Naïve Bayes

---

## Probabilistic Models for Classification

### Probabilistic Classification

- **Training:** Use data to fit probability distributions to data
- **Prediction:** Use the learned distributions to predict a class label ($y$) given a feature vector ($x$)

*Figure: training data table of $n$ instances (feature vectors $x^{(i)}$ with labels $y_i$) feeds a Training/Learning step that produces a Model/Predictor $P_{X,Y}$; a test sample $x$ enters the model, which outputs the predicted label $\hat{y}$.*

The pipeline:

1. **Step 1:** Collect samples from the different classes $D = \{x^{(i)}, y_i\}_{i=1}^n$
2. **Step 2:** Use $D$ to learn a **joint probability** distribution of features and class label $P_{X,Y}$
3. **Step 3:** Use the learned joint distribution to classify new samples

→ Step 2 was covered last week (distribution fitting); **Step 3 is the topic today**.

*Figure ("Learn" vs "Classify"): left — per-class petal-length histograms with fitted density curves (setosa, versicolor, virginica); right — the fitted class-conditional densities used to classify a new point (a petal-length value marked on the axis), illustrating that classification picks the class whose density explains the point best.*

### Joint and Conditional Probabilities

- $\Pr[X=x, Y=y]$: the probability of the event
  $$\{X=x, Y=y\} = \{\omega : X(\omega)=x \ and \ Y(\omega)=y\}$$
- $P_{X,Y}$: joint probability distribution of random variables $X$ and $Y$ (can be represented using the joint CDF, or joint PMF if both are discrete, or joint PDF if both are continuous)
- $P_{X|Y=y}$: the distribution of $X$ conditioned on the event $Y=y$
- If $X$ is continuous and $Y$ is discrete, then $P_{X|Y=y}$ is a continuous distribution with PDF
  $$f_{X|Y=y}(x) = F'_{X|Y=y}(x), \qquad F_{X|Y=y}(x) = \Pr[X \le x \mid Y=y]$$
- $P_{X,Y}(x,y)$: the joint PMF or PDF (depending on context) of joint observation $(x,y)$

### Fisher's Iris Dataset

- 150 Iris flowers from **three species (classes)**: *Iris virginica*, *Iris versicolor*, *Iris setosa*
- Recorded measurements of **four features**: petal length, petal width, sepal length, sepal width ($x \in \mathbb{R}^4$)
- Presented in Fisher's 1936 paper: "*The use of multiple measurements in taxonomic problems*" (Ronald Aylmer Fisher, British statistician, biologist, and geneticist, 1890–1962)
- Used here to illustrate probabilistic approaches to classification

*Figure: photos of the three iris species and a flower image marking the petal and sepal measurements.*

### Single Feature (Univariate) Maximum Likelihood

- Observing iris specimens from the three species, with *petal length* ($x$) histograms per class (setosa, versicolor, virginica). (*Not the actual data used by Fisher in his study.*)

*Figure: overlaid class histograms of petal length ("Data Histogram by Class") — virginica concentrated around small values (~2), versicolor around ~5 (narrow), setosa spread widely around ~6–7.*

- We can fit *class conditional* PDFs $P_{X|Y} = f_{X|Y}$ **separately for each class**, using *parametric estimation* (e.g., Gaussians)

*Figure: three per-class panels (y = virginica, y = versicolor, y = setosa), each showing the class histogram (density scale) with a fitted Gaussian dashed curve.*

- Recall that we can use a different family of distributions or *non-parametric* estimation (e.g. G-KDE)

**Maximum-likelihood prediction.** Using the learned *class conditional* PDFs, predict the class label of input $x$ as the one that **maximizes the likelihood**:

$$\hat{y}(x) \;=\; \operatorname*{argmax}_{y}\{f_{X|Y=y}(x)\}$$

**Example:** which species has higher likelihood under $x = 5.1$?

$$f_{X|Y=\text{virg}}(x) < 0.001 \;;\quad f_{X|Y=\text{vers}}(x) \approx 0.35 \;;\quad f_{X|Y=\text{seto}}(x) \approx 0.15$$

→ $\hat{y}(x) = \textit{versicolor}$

- **But what if we know that *Iris setosa* is much more common than *versicolor*?**

---

## Bayesian Classification

### Prior & Posterior Probabilities

- Problem: diagnosing a rare disease (e.g. COVID) using a diagnostic test with the following probabilities for negative/positive results for healthy/infected individuals:

$P_{X|Y}$:

| $y$ \ $x$ | negative | positive |
|---|---|---|
| **healthy** | 0.98 | 0.02 |
| **infected** | 0.01 | 0.99 |

- What's the probability that I'm infected if I tested positive?
  $$\Pr[Y=\text{inf} \mid X=\text{pos}] \;=\; ?$$
- This is the *posterior probability*
- We wish to compute the posterior probability $P_{Y|X}$ from $P_{X|Y}$ specified in the table above
- This requires knowledge of the *prior probability* of being infected $\Pr[Y=\text{inf}]$ and application of *Bayes' law*

**Computing the posterior.** Assume that **0.1% of the population is infected** ($\Pr[Y=\text{inf}] = 0.001$).

We apply *Bayes' law* (Thomas Bayes, English mathematician, 1702–1761):

$$\Pr[A|B] = \frac{\Pr[B|A]\,\Pr[A]}{\Pr[B]} \quad \left(= \frac{\Pr[A,B]}{\Pr[B]}\right)$$

$$\Pr[Y=\text{inf} \mid X=\text{pos}] = \frac{\Pr[X=\text{pos}|Y=\text{inf}]\,\Pr[Y=\text{inf}]}{\Pr[X=\text{pos}]} = \frac{\Pr[X=\text{pos}, Y=\text{inf}]}{\Pr[X=\text{pos}]}$$

$$= \frac{\Pr[X=\text{pos},\, Y=\text{inf}]}{\Pr[X=\text{pos},\, Y=\text{inf}] + \Pr[X=\text{pos},\, Y=\text{hlth}]} = \frac{0.99 \times 0.001}{0.99 \times 0.001 \;+\; 0.02 \times 0.999} \;\approx\; 5\%$$

**Interpretation:**
- Assuming a prior probability of infection of 0.1%, a positive test increases the (posterior) probability of infection to ~5%:
  $$\Pr[Y=\text{inf} \mid X=\text{pos}] \approx 5\%$$
- However, the most probable diagnostic is that I am healthy:
  $$\Pr[Y=\text{hlth} \mid X=\text{pos}] \approx 95\%$$
- This is called the *maximum a-posteriori (MAP)* prediction
- Note: I might still want to seek treatment, because the cost of treating a healthy person is much lower than the cost of not treating an infected person (…costs are discussed later)

### Maximum A-posteriori (MAP) Prediction

*Maximum a-posteriori (MAP)* class prediction returns the class label $j$ that maximizes the *posterior probability*:

$$\underbrace{\Pr[Y=y \mid X=x]}_{\text{Posterior probability}} \;=\; \frac{\overbrace{\pi_y}^{\text{Class prior}}\ \overbrace{f_{X|Y=y}(x)}^{\text{Class conditional likelihood}}}{\underbrace{f_X(x)}_{\text{Data likelihood}}}$$

- The data likelihood can be expressed as:
  $$f_X(x) = \sum_y \pi_y f_{X|Y=y}(x)$$
- Because the class label $y$ does not affect $f_X(x)$, we get:
  $$\hat{y}(x) \;=\; \operatorname*{argmax}_y\{\Pr[Y=y \mid X=x]\} \;=\; \operatorname*{argmax}_y\{\pi_y\, f_{X|Y=y}(x)\}$$

### MAP Class Prediction — Example

Predict the MAP species for a sample with petal length $x = 5.1$cm, assuming the following species prevalence (*class priors*):

$$\pi_{\text{virg}} = 0.15 \;;\quad \pi_{\text{vers}} = 0.25 \;;\quad \pi_{\text{seto}} = 0.60$$

$$f_{X|Y=\text{virg}}(x) < 0.001 \;;\quad f_{X|Y=\text{vers}}(x) \approx 0.35 \;;\quad f_{X|Y=\text{seto}}(x) \approx 0.15$$

Joint probabilities:

$$P_{X,Y}(x,\text{virg}) < 0.00015 \;;\quad P_{X,Y}(x,\text{vers}) \approx 0.088 \;;\quad P_{X,Y}(x,\text{seto}) \approx 0.090$$

Posteriors:

$$P_{Y|X}(\text{virg}) < 0.001 \;;\quad P_{Y|X}(\text{vers}) \approx 0.494 \;;\quad P_{Y|X}(\text{seto}) \approx 0.506$$

→ $\hat{y}(x) = \textit{setosa}$

where the data likelihood is

$$f_X(5.1) = \pi_{\text{virg}} f_{X|Y=\text{virg}}(5.1) + \pi_{\text{vers}} f_{X|Y=\text{vers}}(5.1) + \pi_{\text{seto}} f_{X|Y=\text{seto}}(5.1) \approx 0.178$$

*Figure: the three fitted class-conditional densities with the query point $x=5.1$ marked; versicolor has the highest likelihood there, but the setosa prior (0.60) flips the MAP decision to setosa.*

### Training a Bayesian Classifier

- Training data $D = \{(x_i, y_i)\}_{i=1}^n$ can be used to fit *class priors* ($\pi_y$) and *class conditionals* ($f_{X|Y}$) that together define the joint probability of the feature(s) and the class label:
  $$P_{X,Y}(x,y) \;=\; \pi_y\, f_{X|Y=y}(x)$$
- The *class priors* are defined by parameters $\pi = (\pi_1, \dots, \pi_k)$ where
  $$\pi_y = \Pr[Y=y]$$
- The MLEs of these parameters are obtained using the class proportions in the training data (similar proof to MLE of binomial):
  $$\hat{\pi}_y = \frac{1}{n}\sum_{i=1}^n 1_{y_i = y}$$
- The *class conditionals* are represented by PDFs: $\{f_{X|Y=y}\}_y$
- Each PDF $f_{X|Y=y}$ is **fit separately** to the subset of the training data corresponding to class $y$, $D_y = \{x \mid (x,y) \in D\}$ (e.g., using parametric estimation, as shown last week)

---

## Classification Loss and Minimizing Risk

### Classification Risk

- Recall that standard classification loss is defined using class identity:
  $$L(y', y) = 1_{y' \neq y}$$
- So, the *risk* of classifier $\hat{y}$ for data distributed according to $P_{X,Y}$ is
  $$R(\hat{y}; P_{X,Y}) = \mathbb{E}_{P_{X,Y}}\left[1_{\hat{y}(X) \neq Y}\right] = \Pr[\hat{y}(X) \neq Y]$$
  $$= \int \Bigg(\sum_{y' \neq \hat{y}(x)} \pi_{y'}\, f_{X|Y=y'}(x)\Bigg) dx = \int \Bigg(\sum_{y'} \pi_{y'}\, f_{X|Y=y'}(x)\, 1_{\hat{y}(x) \neq y'}\Bigg) dx$$
- Classifying $\hat{y}(x) = y$ associates instance $x$ with the following risk:
  $$\sum_{y' \neq y} \pi_{y'}\, f_{X|Y=y'}(x) = \sum_{y'} \pi_{y'}\, f_{X|Y=y'}(x) \;-\; \pi_y\, f_{X|Y=y}(x)$$
  $$= \sum_{y'} P_{X,Y}(x, y') \;-\; \pi_y\, f_{X|Y=y}(x) \;=\; f_X(x) \;-\; \pi_y\, f_{X|Y=y}(x)$$
- This implies that the **Bayesian classifier minimizes the risk** by:
  $$\hat{y}(x) \;=\; \operatorname*{argmax}_y\left\{\, \pi_y\, f_{X|Y=y}(x)\, \right\}$$

### Classification Loss Matrix

- We can use more complex loss functions that associate different classification errors with different *cost* / *loss*
- For each pair of classes $y, y'$, the entry $\lambda_{y,y'}$ reflects the loss of predicting class $y$ for an instance whose true class is $y'$
- Example *loss matrix* for the diagnostic problem (rows = predicted: healthy, infected; columns = true: healthy, infected):
  $$\lambda = \begin{pmatrix} 0 & 50 \\ 1 & 0 \end{pmatrix}$$
  - High cost associated with misdiagnosing an infected person and not giving them treatment
  - Low cost of misdiagnosing a healthy person, and giving unnecessary treatment
- Example *loss matrix* for the Iris dataset (rows = predicted: virg, vers, seto; columns = true: virg, vers, seto):
  $$\lambda = \begin{pmatrix} 0 & 2 & 3 \\ 1 & 0 & 3 \\ 1 & 1 & 0 \end{pmatrix}$$
  - Misclassification of *seto* as *vers* has high cost (3)
  - Misclassification of *vers* as *seto* has low cost (1)

### Expected Classification Risk — cont'd

- Classification loss defined using a *loss matrix* $L(y, y') = \lambda_{y', y}$ implies that the *risk* of classifier $\hat{y}$ under $P_{X,Y}$ can be expressed as:
  $$R(\hat{y}; P_{X,Y}) = \mathbb{E}_{P_{X,Y}}\left[\lambda_{\hat{y}(X), Y}\right] = \int \Bigg(\sum_{y'} \pi_{y'}\, f_{X|Y=y'}(x)\, \lambda_{\hat{y}(x), y'}\Bigg) dx$$
- Classifying $\hat{y}(x) = y$ associates instance $x$ with the following risk:
  $$\sum_{y'} \pi_{y'}\, f_{X|Y=y'}(x)\, \lambda_{y, y'}$$
- So, a Bayes classifier with loss matrix $\lambda$ **minimizes the risk** by the following prediction:
  $$\hat{y}(x) \;=\; \operatorname*{argmin}_y\left\{\sum_{y'} \pi_{y'}\, f_{X|Y=y'}(x)\, \lambda_{y, y'}\right\}$$

### Classification Loss — Example

- Bayesian classification: $\hat{y}(x) = \operatorname*{argmin}_y\{\sum_{y'} \pi_{y'}\, f_{X|Y=y'}(x)\, \lambda_{y,y'}\}$
- Class prediction for $x = 5.1$:
  $$\pi_{\text{virg}} = 0.15 \;;\quad \pi_{\text{vers}} = 0.25 \;;\quad \pi_{\text{seto}} = 0.60$$
  $$f_{X|Y=\text{virg}}(x) < 0.001 \;;\quad f_{X|Y=\text{vers}}(x) \approx 0.35 \;;\quad f_{X|Y=\text{seto}}(x) \approx 0.15$$
  $$P_{X,Y}(x,\text{virg}) < 0.00015 \;;\quad P_{X,Y}(x,\text{vers}) \approx 0.088 \;;\quad P_{X,Y}(x,\text{seto}) \approx 0.090$$

$$\hat{y}(x) = \operatorname*{argmin}_y\left\{ \begin{pmatrix} 0 & 2 & 3 \\ 1 & 0 & 3 \\ 1 & 1 & 0 \end{pmatrix} \begin{pmatrix} 0.0001 \\ 0.088 \\ 0.090 \end{pmatrix} \right\} = \operatorname*{argmin}_y\left\{ \begin{pmatrix} 0.446 \\ 0.270 \\ 0.089 \end{pmatrix} \right\} = \textit{setosa}$$

- The posterior probability is similar for *versicolor* (0.088) and *setosa* (0.090), but the expected risk is much larger for *versicolor* (0.270) than *setosa* (0.089), due to the high cost of misclassifying samples from *setosa* ($\lambda_{\text{setosa},*} = 3$)

### Influence of Loss and Priors on Prediction

$$\hat{y}(x) \;=\; \operatorname*{argmin}_y\left\{\sum_{y'} \pi_{y'}\, f_{X|Y=y'}(x)\, \lambda_{y, y'}\right\}$$

Factors that influence classification:
- $\pi$ — prior class probabilities
- $f_{X|Y}$ — likelihood of data ($x$) under a given class
- $\lambda$ — the loss of misclassification (depending on type of error)

Special cases of Bayesian classification:
- *Maximum A-posteriori (MAP)*: costs are uniform $\;(\lambda_{y,y'} = 1_{y \neq y'}\,,\ \forall y, y')$
- *Maximum likelihood (ML)*: costs and priors are uniform $\;(\lambda_{y,y'} = 1_{y \neq y'}$ and $\pi_y = \pi_{y'}\,,\ \forall y, y')$

**Illustration.** With
$$\lambda 1 = \begin{pmatrix} 0 & 1 & 1 \\ 1 & 0 & 1 \\ 1 & 1 & 0 \end{pmatrix}, \qquad \lambda 2 = \begin{pmatrix} 0 & 2 & 3 \\ 1 & 0 & 3 \\ 1 & 1 & 0 \end{pmatrix}$$

three settings are compared (class order: virginica, versicolor, setosa):
- $\pi = \left(\frac{1}{3}, \frac{1}{3}, \frac{1}{3}\right)$, $\lambda 1$ (ML)
- $\pi = \left(\frac{1}{10}, \frac{3}{10}, \frac{6}{10}\right)$, $\lambda 1$ (MAP)
- $\pi = \left(\frac{1}{10}, \frac{3}{10}, \frac{6}{10}\right)$, $\lambda 2$

*Figure: the three class-conditional densities over petal length $x$, and below them three horizontal bars showing the predicted species $\hat{y}(x)$ across the $x$ axis for each setting. Moving from ML to MAP to the non-uniform loss $\lambda 2$, the versicolor decision region progressively shrinks and the setosa region grows — priors and misclassification costs shift the decision boundaries.*

---

## Modeling Multiple Features

### Gaussian Discriminant Analysis (GDA)

- In the Iris dataset, each of the three class conditionals $f_{X|Y}$ is a 4-dimensional probability distribution (we have $p = 4$ features)
- One way to fit these distributions to data is to model each one as a 4-dimensional Gaussian
- This is called *Gaussian discriminant analysis (GDA)*

*Figure: GDA for the Iris dataset projected onto two features ($x_1$ = sepal length, $x_2$ = petal length) — each class's fitted 2D Gaussian is drawn as an ellipse (with its mean marked X) around the class's scatter points.*

### Recap: Fitting Multivariate Gaussians

$$X \sim \mathcal{N}(\mu, \Sigma) \;\Leftrightarrow\; f_X(x) = \frac{1}{\sqrt{(2\pi)^p |\Sigma|}} \exp\left\{-\frac{1}{2}(x-\mu)^\top \Sigma^{-1} (x-\mu)\right\}$$

- The distribution is defined by $p + \frac{1}{2}p(p+1)$ scalar parameters ($p$ entries of $\mu$ and $\frac{1}{2}p(p+1)$ distinct entries of the symmetric $\Sigma$)
- Given training data $D = \{x^{(i)}\}_{i=1}^n$:
  - The mean $\mu$ is estimated by maximum likelihood:
    $$\hat{\mu} \;=\; \bar{x} \;=\; \frac{1}{n}\sum_{i=1}^n x^{(i)}$$
  - The MLE of $\Sigma$ is more complicated to compute, but when $n \gg p^2$ the *sample covariance matrix* provides a good approximation:
    $$\hat{\Sigma} \;=\; \frac{1}{n}\sum_{i=1}^n \left(x^{(i)} - \bar{x}\right)\left(x^{(i)} - \bar{x}\right)^\top$$

### GDA vs. LDA — Parameter Counts

- GDA requires $k\left(p + \frac{1}{2}p(p+1)\right)$ parameters for all class conditionals (in the Iris dataset $3 \times (4 + 10) = 42$ parameters)
- The number of parameters can be reduced to $kp + \frac{1}{2}p(p+1)$ by assuming **the same covariance matrix for all classes** (in the Iris dataset $3 \times 4 + 10 = 22$ parameters)
- This is called *Linear discriminant analysis (LDA)*. It's the approach Fisher suggested in his paper

*Figure: side-by-side scatterplots (sepal length vs petal length). "GDA for Iris dataset": each class has its own ellipse shape/orientation. "LDA for Iris dataset": all three class ellipses share the same shape and orientation (shared covariance), only their centers differ.*

### Product of Marginals

- Fitting a $p$-dimensional distribution to data might be complex and can lead to overfitting ($\mathcal{O}(p^2)$ parameters per class)
- An alternative approach is to approximate each $p$-dimensional class conditional $P_{X|Y=y}$ using a product of feature-specific marginal probability distributions:
  $$P_{X|Y=y}(x) = \prod_{t=1}^{p} P_{X_t|Y=y}(x_t)$$
- This requires fitting $p$ one-dimensional feature-specific distributions, which typically involves $\mathcal{O}(p)$ parameters (per class)
- **Question:** When does the equality above hold?

---

## Naïve Bayes

### Conditional Independence — Example 1

- A student's grade in Physics ($X_{\text{phys}}$), Computer Science ($X_{\text{CS}}$) and Math ($X_{\text{math}}$) are all dependent (correlated)
- However, the dependence between the student's knowledge of physics and CS **could be** fully explained by their math skills
- In other words, if we know a student's math grade (e.g., $X_{\text{math}} = 90$), their physics grade is irrelevant for knowing their CS grade
- In such a case, we say that $X_{\text{physics}}$ and $X_{\text{CS}}$ are *conditionally independent* given $X_{\text{math}}$:
  $$X_{\text{physics}} \perp\!\!\!\perp X_{\text{CS}} \;\big|\; X_{\text{math}}$$
- However, $X_{\text{physics}}$ and $X_{\text{CS}}$ are still *marginally dependent*

*Figure: a diagram with a "Math" node with arrows pointing to "Computer Science" and "Physics" — math skill is the common cause of both grades.*

### Conditional Independence — Example 2

- Consider the problem of diagnosing COVID19 using two tests: $X_1$ (antigen), $X_2$ (PCR)
- We'd like to use the two test results ($X_1$ and $X_2$) to diagnose the disease status ($Y \in \{\text{healthy}, \text{infected}\}$)
- The two test results are *marginally dependent*, because a positive result in one increases the probability of a positive result in the other
- However, since this dependence is **fully explained** by the disease status ($Y$), we say that the test results are *conditionally independent* given $Y$: $\;X_1 \perp\!\!\!\perp X_2 \mid Y$
- $X_1 \perp\!\!\!\perp X_2 \mid Y$ iff for every $x_1, x_2, y$, we have:
  $$P_{X|Y=y}(x_1, x_2) \;=\; P_{X_1|Y=y}(x_1) \times P_{X_2|Y=y}(x_2)$$

### Conditional Independence — Definition

**Conditional independence:** $X_1 \perp\!\!\!\perp X_2 \mid Y$, iff for every $x_1, x_2, y$ we have:

$$P_{X_1, X_2|Y=y}(x_1, x_2) \;=\; P_{X_1|Y=y}(x_1) \times P_{X_2|Y=y}(x_2)$$

**Example:**
- There is positive correlation between $X_1, X_2$
- Within each class, $X_1, X_2$ are (conditionally) independent
- Thus, the three class conditionals can be represented as products of *marginal densities*:
  $$f_{X_1, X_2|Y=y} = f_{X_1|Y=y} \times f_{X_2|Y=y}$$

*Figure: scatterplot of three class clusters arranged along a diagonal (marginally $X_1,X_2$ are positively correlated), with per-class marginal densities $f_{X_1|Y}$ and $f_{X_2|Y}$ drawn on the axes; within each class cluster the two features are independent (round clusters). Marginals shown are schematic Gaussians.*

### Naïve Bayes

- *Naïve Bayes* assumes that $X_s \perp\!\!\!\perp X_t \mid Y$ for every feature pair $t, s \in \{1, \dots, p\}$
- Class conditional probabilities under Naïve Bayes:
  $$f_{X|Y=y}(x) \;=\; \prod_{t=1}^{p} f_{X_t|Y=y}(x_t)$$
- The *marginal densities* $\{f_{X_t|Y=y}\}_{t=1}^p$ are univariate PDFs and can be fitted to data using a simple 1D distribution
- Classification is done by maximizing the joint probability:
  $$\hat{y}(x) \;=\; \operatorname*{argmax}_y\left\{\pi_y \times f_{X|Y=y}(x)\right\} \;=\; \operatorname*{argmax}_y\left\{\pi_y \times \prod_{t=1}^{p} f_{X_t|Y=y}(x_t)\right\}$$

### Naïve Bayes COVID Diagnosis — Worked Example

Two tests, $X_1$ (antigen) and $X_2$ (PCR), with feature-specific class conditionals:

$P_{X_1|Y=y}$:

| $y$ \ $X_1$ | neg | pos |
|---|---|---|
| **healthy** | 0.98 | 0.02 |
| **infected** | 0.01 | 0.99 |

$P_{X_2|Y=y}$:

| $y$ \ $X_2$ | neg | pos |
|---|---|---|
| **healthy** | 0.999 | 0.001 |
| **infected** | 0.01 | 0.99 |

- We assume a prior probability of $\pi_{\text{inf}} = 0.001$ for being infected, and use it to compute joint probabilities for test results and disease status:
  $$P_{X_1, X_2, Y}(x_1, x_2, y) \;=\; \pi_y \times P_{X_1|Y=y}(x_1) \times P_{X_2|Y=y}(x_2)$$
- If $X_1 = X_2 = \text{pos}$, then:
  - $\Pr[Y=\text{inf},\, X_1 = X_2 = \text{pos}] = 0.001 \times 0.99 \times 0.99 \approx 0.00099$
  - $\Pr[Y=\text{hlth},\, X_1 = X_2 = \text{pos}] = 0.999 \times 0.02 \times 0.001 \approx 0.0002$
  - So, we predict disease status $\hat{y}(x_1, x_2) = \text{inf}$

### Limitations of Naïve Bayes

In some cases, Naïve Bayes may not classify well.

**Example:**
- Predicting class labels jointly from $X_1, X_2$ is easy because $f_{X_1,X_2|Y=A}$ is **very different** from $f_{X_1,X_2|Y=B}$
- The dependence between $X_1, X_2$ is strong even when conditioning on the class label
- The marginals fitted to data are very similar ($f_{X_1|Y=y} \approx f_{X_2|Y=y}$)
- This leads to poor performance of a Naïve Bayes classifier because
  $$f_{X_1|Y=A} \times f_{X_2|Y=A} \;\approx\; f_{X_1|Y=B} \times f_{X_2|Y=B}$$

*Figure: scatter of two classes (A blue, B orange) that are separable jointly but whose per-feature marginal densities ($f_{X_1|Y}$, $f_{X_2|Y}$, estimated using G-KDE) almost coincide. The product $f_{X_1|Y} \times f_{X_2|Y}$ — "what Naïve Bayes sees" — is a single overlapping blob, so class information is lost.*

### Conditionally Dependent Features

- Features are not typically independent, even when conditioning on the class label
- Naïve Bayes may still lead to **reasonably accurate** classification even when this **assumption is not met**

*Figure: left — real data where classes A and B have conditionally dependent (tilted, correlated) clusters, with per-class marginals on the axes; right — data re-generated according to $f_{X_1|Y} \times f_{X_2|Y}$ ("what Naïve Bayes sees"): the clusters lose their within-class correlation but remain separable, so classification still works.*

### Naïve Bayes vs. Gaussian Discriminant Analysis

- Features are not typically independent, even when conditioning on the class label
- Naïve Bayes may still lead to **reasonably accurate** classification even when this **assumption is not met**
- The figure illustrates the difference between two approaches:
  - **Naïve Bayes.** We fit a **diagonal** covariance matrix
  - **Gaussian Discriminant Analysis (GDA).** We use the (full) ML Gaussian covariance matrix estimate

*Figure: two class clusters with both fits overlaid — solid ellipses are the full-covariance GDA fits (tilted, matching the within-class correlation), dashed ellipses are the Naïve Bayes fits (axis-aligned, since the covariance is diagonal).*

### Conditionally Dependent Features — Fisher's Iris Data

Fisher's data for 3×50 samples shown in feature-pair scatterplots:
- Petal length and width appear to be highly correlated, even within species (conditional dependence)
- Naïve Bayes on these two features would still produce relatively accurate species classification

*Figure: matrix of pairwise scatterplots of the four iris features (sepal length, sepal width, petal length, petal width), colored by species (virginica, versicolor, setosa); the petal length vs petal width panel shows strong within-species correlation.*

---

## Bayesian Classification — Summary

### Training

Given training data $D = \left\{\left(x^{(i)}, y_i\right)\right\}_{i=1}^n$:

- For each class label $y$:
  1. Identify training data for class $y$: $D_y = \{(x, y') \in D \mid y' = y\}$ and estimate the **class prior probability** $\hat{\pi}_y = |D_y| / |D|$
  2. Estimate the **class conditional** $f_{X|Y=y}$ by fitting a $p$-dimensional PDF to $D_y$ (e.g., nonparametric KDE, $p$-dimensional Gaussian)

**In Naïve Bayes:**
  - For each feature $t = 1 \dots p$: estimate the **feature-specific class conditional** $f_{X_t|Y=y}$ by fitting a 1D PDF to $D_{yt} = \{x_t \mid x \in D_y\}$ (e.g., nonparametric KDE, 1D Gaussian, **some other distribution**)

### Trained Model and Class Prediction

**Trained model** consists of the following for each class $y$:
- Prior probability $\hat{\pi}_y$
- $p$-dimensional class conditional PDF $f_{X|Y=y}$
  - **In Naïve Bayes:** $p \times$ 1D class conditional PDFs $\{f_{X_t|Y=y}\}_{t=1}^p$

**Class prediction:** given input $x \in \mathbb{R}^p$ and loss matrix $\lambda$:
- For each class label $y$:
  - Compute $q_y(x) = P_{X,Y}(x, y) = \hat{\pi}_y\, f_{X|Y=y}(x)$
  - **In Naïve Bayes:**
    - For each feature $t = 1 \dots p$, compute $q_{ty}(x_t) = f_{X_t|Y=y}(x_t)$
    - Compute $q_y(x) = P_{X,Y}(x, y) = \hat{\pi}_y \prod_{t=1}^{p} q_{ty}(x_t)$
- Return class label:
  $$\widehat{y}(x) = \operatorname*{argmin}_y\left\{\sum_{y'} q_{y'}(x)\, \lambda_{y, y'}\right\} = \operatorname*{argmin}_y\left\{(\lambda q)_y\right\}$$
  (product of matrix $\lambda$ with column vector $q$)

### Key Takeaways

- Learning a joint probability model for the features and class label $f_{X,Y}$ can help us classify samples
- With multiple features, we can fit a $p$-dimensional joint distribution of all features (conditional on class label):
  - No conditional independence assumptions on the features
  - Restricts the types of distributions we can assume (e.g. multivariate normal) and might lead to overfitting
- The Naïve Bayes approach fits a 1D marginal distribution separately to each feature and uses the product of marginals to approximate their joint distribution (conditional on class label):
  - Assumes conditional independence between features (which typically does not strictly hold)
  - Quite effective in practice, even when assumptions are not met
- Class prediction minimizes the expected risk:
  $$\hat{y}(x) \;=\; \operatorname*{argmin}_y\left\{\sum_{y'} \hat{\pi}_{y'}\, f_{X|Y=y'}(x)\, \lambda_{y, y'}\right\}$$
  [ In Naïve Bayes we have $f_{X|Y=y'}(x) = \prod_{t=1}^{p} f_{X_t|Y=y'}(x_t)$ ]
- Maximum a-posteriori (MAP) classification — when loss is uniform across different types of errors:
  $$\hat{y}(x) \;=\; \operatorname*{argmax}_y\left\{\hat{\pi}_y\, f_{X|Y=y}(x)\right\}$$
- Maximum likelihood (ML) classification — when loss and class priors are uniform:
  $$\hat{y}(x) \;=\; \operatorname*{argmax}_y\left\{f_{X|Y=y}(x)\right\}$$

### Different Classification Methods

Different classifiers tend to partition the feature space in different ways.

*Figure: three 2D two-class datasets (rows), each classified by Nearest Neighbors, Decision Tree, Naive Bayes, and Logistic Regression (columns), showing each method's decision regions and training accuracy. Nearest Neighbors and Decision Trees produce irregular/axis-aligned partitions with higher train accuracy (e.g. 0.95/0.99, 0.91/0.96, 0.93/0.97), while Naive Bayes and Logistic Regression produce smoother boundaries (e.g. 0.96/0.96, 0.89/0.89, 0.90/0.91).*


---

# Probabilistic Models in Machine Learning 2

> Source: `Lectures/ML10b_ProbModels2-2.pdf` — CS3141: Machine Learning from Data (2026), Prof. Ilan Gronau & Dr. Alon Kipnis.
> Topics: confidence in parametric estimation, comparing classifiers, nonparametric estimation, likelihood in logistic regression.

**Overview:**
- Confidence in estimation
- Non-parametric estimation
- Logistic regression revisited

---

## Confidence in Estimation

### Parametric Estimation – Recap

- Parametric estimation assumes the data $D = \{x^{(i)}\}_{i=1}^{n} \subset \mathbb{R}^p$ is sampled from some probability distribution $P_{X|\theta}$ where $\theta$ is unknown.
- The MLE $\hat{\theta}$ is expected to be close to the true value $\theta$.
- **But how close is it?** This is what we assess using a **confidence interval (CI)**.

*Figure: pipeline diagram — the distribution $P_{X|\theta}$ is sampled to produce the data $D$, and the MLE procedure produces $\hat{\theta}$; below, a number line shows the point $\hat{\theta}$ (MLE) with an interval around it labeled "CI for $\theta$".*

### Confidence Interval (CI)

- The MLE $\hat{\theta}$ can be viewed as a **random variable** that depends on the generating distribution $P_{X|\theta}$ and the size of the dataset ($n$).
- By characterizing the probability distribution of $\hat{\theta}$ (given $\theta, n$), we compute an interval around $\hat{\theta}$ that contains $\theta$ with some high probability $1-\alpha$ (e.g., $\alpha = 5\% \Rightarrow 1-\alpha = 95\%$).

### CI for Normal Mean Estimation

Assume each data instance in $D = \{x_1, \dots, x_n\} \subset \mathbb{R}$ is sampled **independently** from the same **normal distribution** $\mathcal{N}(\mu, \sigma^2)$.

- The MLE of the normal mean is $\hat{\mu} = \bar{x} = \frac{1}{n}\sum_{i=1}^{n} x_i$.
- The MLE $\hat{\mu}$ is a random variable whose distribution depends on $\mu, \sigma^2, n$.

*Figure: five panels ("Experiment 1"–"Experiment 5"), each showing $n$ sample points $x_i$ on the interval $[-2,2]$ with a dashed red line at the sample's $\hat{\mu}$; below, a number line marks the five resulting $\hat{\mu}$ values — illustrating that $\hat{\mu}$ varies from sample to sample, i.e., it is a random variable.*

**Claim:** $\hat{\mu} = \frac{1}{n}\sum_{i=1}^{n} x_i \;\sim\; \mathcal{N}\!\left(\mu, \tfrac{1}{n}\sigma^2\right)$

**Proof:** We use the following two properties of normal variables:

1. If $X \sim \mathcal{N}(\mu, \sigma^2)$ and $a$ is a scalar constant, then
$$aX \sim \mathcal{N}(a\mu, a^2\sigma^2)$$
2. If $X_1 \sim \mathcal{N}(\mu_1, \sigma_1^2)$ and $X_2 \sim \mathcal{N}(\mu_2, \sigma_2^2)$ are independent, then
$$X_1 + X_2 \sim \mathcal{N}(\mu_1 + \mu_2,\; \sigma_1^2 + \sigma_2^2)$$

- Property 2 implies: $\;\sum_{i=1}^{n} X_i \sim \mathcal{N}(n\mu, n\sigma^2)$
- Property 1 implies: $\;\hat{\mu} = \frac{1}{n}\sum_{i=1}^{n} X_i \sim \mathcal{N}\!\left(\tfrac{1}{n}n\mu, \tfrac{1}{n^2}n\sigma^2\right) = \mathcal{N}\!\left(\mu, \tfrac{1}{n}\sigma^2\right)$ $\;\blacksquare$

**Standardization** — the claim implies the following chain of equivalences:

$$\hat{\mu} \sim \mathcal{N}\!\left(\mu, \tfrac{1}{n}\sigma^2\right)
\;\Leftrightarrow\;
\hat{\mu} - \mu \sim \mathcal{N}\!\left(0, \tfrac{1}{n}\sigma^2\right)
\;\Leftrightarrow\;
\frac{\sqrt{n}(\hat{\mu} - \mu)}{\sigma} \sim \mathcal{N}(0, 1)$$

- This allows us to use $\Phi$ (the CDF of $\mathcal{N}(0,1)$) to compute the $1-\alpha$ CI for $\mu$ as a function of $\hat{\mu}, n, \sigma$.
- Because we don't know $\sigma$, we would like to use its MLE:
$$\hat{\sigma} = \sqrt{\tfrac{1}{n}\sum_{i=1}^{n}(x_i - \hat{\mu})^2}$$
- The random variable $\frac{\sqrt{n}(\hat{\mu}-\mu)}{\hat{\sigma}}$ follows a **student-t distribution**.
- For large enough $n$, we approximately have: $\;\frac{\sqrt{n}(\hat{\mu}-\mu)}{\hat{\sigma}} \sim \mathcal{N}(0, 1)$

#### CI procedure for the normal mean

1. **Step 1:** compute MLEs:
$$\hat{\mu} = \frac{1}{n}\sum_{i=1}^{n} x_i \qquad \hat{\sigma} = \sqrt{\frac{1}{n}\sum_{i=1}^{n}(x_i - \hat{\mu})^2}$$
2. **Step 2:** convert $\alpha$ to $z$:
$$z = \Phi^{-1}\!\left(1 - \frac{\alpha}{2}\right)$$
3. **Step 3:** compute the $(1-\alpha)$ CI:
$$\left[\hat{\mu} - \frac{\hat{\sigma}}{\sqrt{n}}z \;,\; \hat{\mu} + \frac{\hat{\sigma}}{\sqrt{n}}z\right]$$

*Figure: standard normal bell curve centered at 0, with the right tail beyond $z$ shaded and labeled $\frac{\alpha}{2}$ — illustrating why $z = \Phi^{-1}(1-\frac{\alpha}{2})$ leaves probability $\alpha/2$ in each tail.*

**Claim:** If $n$ is large enough, then $\mu$ belongs to the CI w.p. $1-\alpha$.

**Proof:** the probability that $\mu$ does **not** belong to the CI is:

$$\Pr\left[\mu \notin \left[\hat{\mu} - \frac{\hat{\sigma}}{\sqrt{n}}z, \hat{\mu} + \frac{\hat{\sigma}}{\sqrt{n}}z\right]\right]
= \Pr\left[|\mu - \hat{\mu}| > \frac{\hat{\sigma}}{\sqrt{n}}z\right]
= \Pr\left[\frac{\sqrt{n}\,|\hat{\mu}-\mu|}{\hat{\sigma}} > z\right]$$

- When $n$ is large enough, we approximately have $\frac{\sqrt{n}(\hat{\mu}-\mu)}{\hat{\sigma}} \sim \mathcal{N}(0,1)$
- So,
$$\Pr\left[\frac{\sqrt{n}\,|\hat{\mu}-\mu|}{\hat{\sigma}} > z\right]
= 2\Pr\left[\frac{\sqrt{n}(\hat{\mu}-\mu)}{\hat{\sigma}} > z\right]
= 2\big(1 - \Phi(z)\big) = \alpha \qquad \blacksquare$$

#### Worked example: packet rates

**Example:** Suppose we recorded packet rates for $n = 7$ legitimate network users:
$$D = \{5.3,\; 4.1,\; 10.2,\; 4.3,\; 2.5,\; 5.9,\; 6.2\}$$
Compute an MLE and CI for the average network rate.

1. Compute MLEs:
$$\hat{\mu} = \bar{x} = \tfrac{1}{7}(5.3 + 4.1 + 10.2 + 4.3 + 2.5 + 5.9 + 6.2) = 5.5$$
$$\hat{\sigma} = \sqrt{\tfrac{1}{7}\big((5.3-5.5)^2 + (4.1-5.5)^2 + \cdots + (6.2-5.5)^2\big)} \approx 2.24$$
2. Convert $\alpha = 5\%$ to $z$: $\;z = \Phi^{-1}\!\left(1 - \frac{\alpha}{2}\right) = \Phi^{-1}(0.975) \approx 1.96$
3. The 95% CI for $\mu$ is
$$\left[\hat{\mu} - \frac{\hat{\sigma}}{\sqrt{n}}z,\; \hat{\mu} + \frac{\hat{\sigma}}{\sqrt{n}}z\right]
= \left[5.5 - \frac{2.24}{\sqrt{7}}1.96,\; 5.5 + \frac{2.24}{\sqrt{7}}1.96\right]
= [3.84,\; 7.16]$$

*Figure: the 7 data points plotted on a line, with a dashed red line at $\hat{\mu}$ and a green segment showing the 95% CI around it.*

> **Note:** $n=7$ is generally too small for the normal approximation, so the CI we found in this example is not reliable (too optimistic).

### When The Model Isn't Normal?

When the generating distribution isn't normal, we can use the **Central Limit Theorem (CLT)** to "normalize" it:

> Suppose $X_1, \dots, X_n$ are i.i.d random variables with $\mathbb{E}[X_i] = \mu$, $\mathbb{V}ar[X_i] = \sigma^2$ and let $\hat{\mu} = \frac{1}{n}\sum_{i=1}^{n} X_i$.
> Then as $n \to \infty$, we get:
> $$\sqrt{n}(\hat{\mu} - \mu) \to \mathcal{N}(0, \sigma^2)$$
> [ adapted from version of CLT introduced in the 1920s by Lindeberg & Lévy ]

- So, if the following conditions are satisfied:
  - $n$ is sufficiently large
  - The MLE of the parameter of interest, $\hat{\theta}$, can be expressed as the average of values extracted from i.i.d samples

  then we can use a normal distribution to compute confidence intervals for $\theta$.

### Classification Risk CI (Comparing Classifiers)

We apply the CLT to approximate a CI for **classification risk**:

- The **risk** of a classifier $\hat{y}$ is defined as follows:
$$p = R(\hat{y}) = \mathbb{E}_{(x,y)\sim P_{X,Y}}[L(\hat{y}(x), y)] = \mathbb{E}_{(x,y)\sim P_{X,Y}}\big[1_{\hat{y}(x)\neq y}\big]$$
- Classification risk is typically estimated using some (test) data set:
$$\hat{p} = R(\hat{y}\,;D) = \frac{1}{n}\sum_{i=1}^{n} 1_{\hat{y}(x^{(i)})\neq y_i}$$
- Treat $p = R(\hat{y})$ as a parameter of interest, and $\hat{p} = R(\hat{y}\,;D)$ as its MLE; use the CLT to approximate the CI of $p$ around $\hat{p}$.
- Expectation: $\mathbb{E}\big[1_{\hat{y}(x^{(i)})\neq y_i}\big] = p$ ; Variance: $\mathbb{V}ar\big[1_{\hat{y}(x^{(i)})\neq y_i}\big] = p(1-p)$
- Because $\hat{p}$ is the average of values extracted from i.i.d samples, the CLT implies that if $n$ is large enough we have:
$$\sqrt{n}(\hat{p} - p) \to \mathcal{N}\big(0, p(1-p)\big)$$
- We use $\hat{\sigma} = \sqrt{\hat{p}(1-\hat{p})}$ to approximate $\sqrt{p(1-p)}$ and we approximately have:
$$\frac{\sqrt{n}(\hat{p} - p)}{\hat{\sigma}} \sim \mathcal{N}(0, 1)$$

#### CI procedure for classification risk

1. **Step 1:** compute empirical risk: $\;\hat{p} = \frac{1}{n}\sum_{i=1}^{n} 1_{\hat{y}(x^{(i)})\neq y_i}$ ; $\;\hat{\sigma} = \sqrt{\hat{p}(1-\hat{p})}$
2. **Step 2:** convert $\alpha$ to $z$: $\;z = \Phi^{-1}\!\left(1 - \frac{\alpha}{2}\right)$
3. **Step 3:** compute the $(1-\alpha)$ CI: $\;p \in \left[\hat{p} - \frac{\hat{\sigma}}{\sqrt{n}}z \;,\; \hat{p} + \frac{\hat{\sigma}}{\sqrt{n}}z\right]$

#### Worked example: 11 errors out of 100

**Example:** 11 classification errors in a test set with $n = 100$ samples. The empirical risk is $\frac{11}{100} = 0.11$. Can we confidently say that the (true) risk is $< 15\%$?

1. $\hat{p} = \frac{11}{100} = 0.11$ ; $\;\hat{\sigma} = \sqrt{\hat{p}(1-\hat{p})} \approx 0.31$
2. $\alpha = 0.05 \Rightarrow z = \Phi^{-1}\!\left(1 - \frac{\alpha}{2}\right) = \Phi^{-1}(0.975) \approx 1.96$
3. With probability $1-\alpha = 95\%$, we have:
$$p \in \left[\hat{p} - \frac{\hat{\sigma}}{\sqrt{n}}z \;,\; \hat{p} + \frac{\hat{\sigma}}{\sqrt{n}}z\right]
= \left[0.11 - \frac{0.31}{\sqrt{100}}1.96 \;,\; 0.11 + \frac{0.31}{\sqrt{100}}1.96\right]$$
$$= [0.11 - 0.061,\; 0.11 + 0.061] = [0.049,\; 0.171] = 0.11 \pm 0.061$$

- So, we **can't** say with high confidence that $p < 15\%$.
- **Follow-up question:** What if we observed 1,100 errors in a test set with $n = 10{,}000$ samples? (Same $\hat{p} = 0.11$, but a larger $n$ shrinks the CI by the factor $\sqrt{n}$.)

---

## Non-Parametric Estimation

### Packet Rate Distribution – Revisited

- We wish to learn the distribution of packet rates of legitimate users.
- We observe rates of legitimate users and summarize them in an empirical distribution – a **histogram**.
- We wish to estimate the generating distribution $f_X$ **without assuming a parametric model**.
- In non-parametric estimation, we compute an estimate $\hat{f}_X$ as a **smooth version of the histogram**.

*Figure: two histograms of network traffic (packets/ms) — one for $n=500$ legitimate users and one for $n=50$ legitimate users — each overlaid with a dashed red curve $\hat{f}$ that smoothly follows the histogram's shape (the $n=50$ estimate is bumpier / multi-modal).*

### Non-Parametric Estimation: Gaussian Kernel Density Estimation

Compute an estimate $\hat{f}_X$ as a **smooth** version of the empirical distribution (histogram).

**Example: Gaussian Kernel Density Estimation (G-KDE)**

$$\hat{f}_{X|h}(x) = \frac{1}{n\,h}\sum_{i=1}^{n} \phi\!\left(\frac{x - x_i}{h}\right)$$

where $\phi$ is the PDF of $\mathcal{N}(0,1)$ and $h$ is the **bandwidth hyperparameter**.

- This is a valid density function (integrates to 1).
- It is a "smooth version" of the histogram.
- The smoothness of the PDF is controlled by the bandwidth $h$.
- The function $\phi$ can be replaced by any symmetric PDF.

*Figure: the same two histograms ($n=500$ and $n=50$ legitimate users) with the G-KDE curve $\hat{f}$ overlaid, showing that KDE smooths the histogram.*

### Parametric vs. Non-Parametric Estimation

**Advantages of non-parametric estimation:**
- Can fit complex distributions (e.g., multi-modal distributions).
- No assumptions required about the generating distribution.

**Advantages of parametric estimation:**
- Few parameters ⇒ reliable estimation from a small dataset (assuming the correct form of the generating distribution).
- No hyperparameters required.
- Estimated parameters typically provide useful summaries of the training data (e.g. mean and sample variance).
- Efficient representation of the learned distribution and efficient computation of the probability density of new data samples.

---

## Logistic Regression Revisited

### Logistic Regression (LoR) – Recap

- Recall that in logistic regression (LoR), we **minimize the BCE loss**:
$$\mathrm{BCE}(w; D) = -\frac{1}{n}\sum_{(x^{(i)}, y_i)\in D} y_i \log\!\big[\sigma\big(w^\top x^{(i)}\big)\big] + (1 - y_i)\log\!\big[1 - \sigma\big(w^\top x^{(i)}\big)\big]$$
- BCE measures the dissimilarity between the distribution of the true labels ($y_i$) and the distribution implied by the prediction probabilities of the LoR model ($\hat{y}_i = \sigma(w^\top x^{(i)})$).
- However, we can show that the same objective is reached by **maximizing the likelihood** under the probabilistic model of LoR.

### The LoR Log Likelihood

- Recall that in LoR: $\;\Pr[Y = 1 \mid X = x] = \sigma(w^\top x)$
- Given a dataset:
$$D = \big\{(x^{(i)}, y_i)\big\}_{i=1}^{n}\;,\quad x^{(i)} \in \mathbb{R}^{p+1}\;,\quad x_0^{(i)} = 1\;,\quad \forall i = 1 \dots n$$
- The log-likelihood of a LoR model with weights $w \in \mathbb{R}^{p+1}$ is:

$$\begin{aligned}
l(w; D) &= \log\Big(\prod_{i=1}^{n} \Pr[Y = y_i \mid X = x^{(i)}]\Big) \\
&= \sum_{i=1}^{n} \log\big(\Pr[Y = y_i \mid X = x^{(i)}]\big) \\
&= \sum_{i|y_i=1} \log\Big(\sigma\big(w^\top x^{(i)}\big)\Big) + \sum_{i|y_i=0} \log\Big(1 - \sigma\big(w^\top x^{(i)}\big)\Big) \\
&= \sum_{i=1}^{n} y_i \log\Big(\sigma\big(w^\top x^{(i)}\big)\Big) + (1 - y_i)\log\Big(1 - \sigma\big(w^\top x^{(i)}\big)\Big)
\end{aligned}$$

- The BCE loss of the same LoR model is:
$$\mathrm{BCE}(w; D) = -\frac{1}{n}\sum_{i=1}^{n} y_i \log\Big(\sigma\big(w^\top x^{(i)}\big)\Big) + (1 - y_i)\log\Big(1 - \sigma\big(w^\top x^{(i)}\big)\Big)$$
- So, we get
$$\mathrm{BCE}(w; D) = -\frac{1}{n}\, l(w; D)$$
and **minimizing the BCE loss is the same as maximizing the log-likelihood**.
