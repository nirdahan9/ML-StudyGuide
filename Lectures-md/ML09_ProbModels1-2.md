# Probabilistic Models in Machine Learning

> Source: `ML09_ProbModels1-2.pdf` — CS3141: Machine Learning from Data (Reichman University, Prof. Ilan Gronau & Dr. Alon Kipnis). Topics: probabilistic models for classification, parameter estimation, maximum likelihood, Gaussian distributions.

**Lecture overview:**
- Probabilistic models in machine learning
- Recap of basic concepts in probability theory
- Parametric estimation and maximum likelihood
- The normal distribution
- Multivariate Gaussians
- Non-parametric estimation
- Logistic regression revisited

---

## 1. Probabilistic Models in Machine Learning

### Classification – Recap

*Figure: standard supervised-learning diagram — training data (feature matrix $x_j^{(i)}$ with labels $y_i$, $n$ instances/samples) + hyper-parameters feed a Training/Learning process that produces a Model/Predictor, which maps a test sample $x$ to a predicted label $\hat{y}$.*

- Decision trees provide intuitive and flexible methods for classification (primarily designed to deal with categorical features)
- Linear classifiers + Kernels classify data based on shape of the decision boundaries
- Another approach is to **learn the distribution** of each class and use this to classify samples

### Probabilistic Classification

- Probabilistic classification is based on the idea that the **distribution** of the feature values (measurement) in **each class** can be used to predict the class by observing feature values
- Two main challenges:
  - Learning / fitting (multivariate) distributions ← *this lecture*
  - Using learned class distributions to classify data ← *next lecture*

### Probabilistic Classification – Example (Fisher's Iris dataset)

We wish to classify Iris flowers into three species (*Iris virginica*, *Iris versicolor*, *Iris setosa*) based on **petal length**. (Dataset revisited in greater detail next week.)

- **Step 1:** Record the petal lengths of flowers in each species
  *(Figure: histogram of recorded petal lengths per species — setosa, versicolor, virginica each form a separate cluster of counts along the petal-length axis.)*
- **Step 2:** Use recorded length to learn a probability distribution of petal length per species
  *(Figure: the per-species histograms with fitted probability density function curves overlaid — one bell-shaped PDF per species.)*
- **Step 3:** Use the learned probability distributions to classify a newly sampled iris flower based on its petal length
  *(Figure: the three learned PDFs; a new sample's petal length (dashed vertical line) falls where the versicolor density is highest, so it is classified as versicolor.)*

→ We discuss Step 2 (Learn) today and Step 3 (Classify) next week.

### Beyond Classification

Learning the probability distribution of the data is useful in machine learning beyond applications in classification.

**Example 1: Anomaly Detection in Network Traffic**
- A useful indicator for **suspicious activity** is the number of packets (messages) sent per second – **the network packet rate**
- We **learn** the distribution of packet rates of legitimate users
- We use this distribution to compute the **probability** that a user with a given packet rate is **legitimate**
- **Remark:** if we had packet rates of illegitimate users, we could solve this using classification (legitimate vs. illegitimate)

*Figure: recorded rates of legitimate packets (dots along the "1000 packets / sec" axis) with a learned bell-shaped probability density function fitted over them; the tail area under the curve at a given rate gives Prob(legit).*

**Example 2: Estimate click rate of advertisements**
- A useful indicator for **ad effectiveness** is the probability that a user clicks on it when displayed – **the click-through rate (CTR)**
- We wish to estimate this probability by observing ad impressions and checking whether they result in clicks

*Figure: stem plot of click outcomes (0/1) per impression id (1–20); the goal is to infer CTR $p = ?$ from these binary observations.*

- Estimating the probability distribution of data is an **unsupervised learning** task – does not require labeled data (no $y$)
- We will discuss other unsupervised learning tasks later in the course

---

## 2. Recap of Basic Concepts in Probability Theory

- A **probability space** is defined by the space of possible outcomes ($\Omega$) and a probability measure ($\Pr$) on that space
  - Example – two fair and independent die tosses:
    - $\Omega = \{1 \dots 6\}^2$
    - $\Pr[(1,1)] = \frac{1}{36}$ ; $\Pr[(1,2)] = \frac{1}{36}$ ; $\Pr[(2,1)] = \frac{1}{36}$ …
- A **random variable** assigns each outcome with a real value: $X : \Omega \to \mathbb{R}$
  - Example – $X =$ *sum of die results*:

$$\Pr[X = 3] = \Pr[\{\omega \in \Omega : X(\omega) = 3\}] = \Pr[\{(1,2),(2,1)\}] = \frac{2}{36} = \frac{1}{18}$$

$$\Pr[X = 6] = \Pr[\{\omega \in \Omega : X(\omega) = 6\}] = \frac{5}{36}$$

- The distribution of a random variable $X$ is associated with:
  - A **cumulative distribution function (CDF):** $F_X : \mathbb{R} \to [0,1]$, which satisfies $F_X(x) = \Pr[X \le x]$
  - A **probability mass function (PMF)** (for discrete distributions): $P_X : \mathbb{R} \to [0,1]$, which satisfies $P_X(x) = \Pr[X = x]$
  - A **probability density function (PDF)** (for continuous distributions): $f_X : \mathbb{R} \to \mathbb{R}$, which satisfies $F_X(x) = \int_{-\infty}^{x} f_X(t)\,dt$

---

## 3. Parametric Estimation and Maximum Likelihood

### Parametric Estimation

- Assume that data is sampled from a probability distribution with PDF $f_X$ (for continuous values; or PMF $P_X$ for discrete values)
- Use observed data $D = \{x^{(i)}\}_{i=1}^{n}$ to compute an estimate $\hat{f}$ of the PDF $f_X$ (or an estimate $\hat{P}$ of the PMF $P_X$)
- In **parametric estimation**, we assume a parametric form for the true distribution $f_X = f_{X|\theta}$ and we find an estimate $\hat{\theta}$ of the parameters $\theta$ and use $\hat{f} = f_{X|\hat{\theta}}$
- Later, we'll discuss a **non-parametric** approach for estimation

### Parametric Estimation – Example (CTR)

Recall the example of estimating the click-through rate (CTR) of an ad:

- The CTR is the probability, $p$, that a user clicks on an ad when it is displayed (impression)
- The probabilistic model: An ad with CTR $p$ that was displayed $n$ times (to different users) will be clicked $X$ times, where

$$X \sim \mathrm{Binom}(n, p) \quad ; \quad \Pr[X = x] = \frac{n!}{x!\,(n-x)!} \cdot p^x (1-p)^{n-x}$$

- The PMF $P_X$ is defined by a **single parameter** $\theta = p \in [0,1]$
- Say we observed an ad with $n$ impressions and $x$ clicks
- We wish to compute the value $\hat{\theta}$ that maximizes the *likelihood*:

$$\hat{\theta} = \theta^* = \operatorname{argmax}_{\theta} \{P_{X|\theta}(x)\}$$

- **Example:** $x = 6$ clicks in $n = 20$ impressions. Can you guess the answer? *(intuitively $6/20$)*

### The Likelihood

- Assume that the observed data $D = \{x_i\}_{i=1}^{n}$ was generated by a probabilistic model $P_{X|\theta}$ parameterized by $\theta \in \mathbb{R}^d$
- The **likelihood function** $L : \mathbb{R}^d \to [0,1]$ is defined as:

$$L(\theta; D) = P_{X|\theta}(D|\theta)$$

  $L(\theta; D)$ is the probability of observing $D$ under the probabilistic model with parameter values $\theta$

**In the CTR example:**
- The probabilistic model is $X \sim \mathrm{Binom}(n,p)$ with $\theta = p$
- Say we observe $D = $ "$x$ clicks in $n$ impressions"
- The likelihood function $L : \mathbb{R} \to [0,1]$ is:

$$L(\theta; D) = \Pr[X = x\,|\,\theta] = \binom{n}{x} \theta^x (1-\theta)^{n-x}$$

### Maximum Likelihood

- The **maximum likelihood estimator (MLE)** of $\theta$ given the data $D$ is the maximizer $\theta^*$ of the likelihood function:

$$\theta^* = \operatorname{argmax}_\theta\, L(\theta; D)$$

- This can be found **analytically** or using **gradient descent**

### MLE for Binomial Distribution

In a binomial model (e.g., CTR example) we have:

$$\theta^* = \operatorname{argmax}_\theta\, L(\theta; D) = \operatorname{argmax}_\theta \binom{n}{x} \theta^x (1-\theta)^{n-x}$$

We find $\theta^*$ analytically by checking when $L'(\theta) = 0$:

$$
\begin{aligned}
L'(\theta) &= \binom{n}{x}\left(x\theta^{x-1}(1-\theta)^{n-x} - \theta^x (n-x)(1-\theta)^{n-x-1}\right) \\
&= \binom{n}{x}\theta^{x-1}(1-\theta)^{n-x-1}\left(x(1-\theta) - \theta(n-x)\right) \\
&= \binom{n}{x}\theta^{x-1}(1-\theta)^{n-x-1}\left(x - \theta x - \theta n + \theta x\right) \\
&= \binom{n}{x}\theta^{x-1}(1-\theta)^{n-x-1}\left(x - \theta n\right)
\end{aligned}
$$

- So, $L'(\theta) = 0$ iff $\theta \in \left\{0, \frac{x}{n}, 1\right\}$
- $L(0) = L(1) = 0$ → $0, 1$ are **minimizers** of $L(\theta)$
- So, $\frac{x}{n}$ is the unique maximizer of $L(\theta)$ (assuming that $x \notin \{0, n\}$)

→ **The MLE is $\hat{p} = \theta^* = \frac{x}{n}$, which is the intuitive estimator for $p$.**

**Numeric example:** an ad received $x = 5$ clicks in $n = 20$ impressions.
- Its CTR maximum likelihood estimate is $\hat{p} = \frac{5}{20} = 0.25$
- The estimated distribution of the number of clicks for this ad in $n = 20$ impressions is $\mathrm{Binom}(n, 0.25)$
  *(Figure: bar plot of the PMF $P(X=k)$ of $\mathrm{Binom}(20, 0.25)$, peaked at $k = 5$.)*

### CTR Example – cont'd (two time intervals)

Now, we examine the number of clicks on an ad in **two separate** time intervals:

| Interval ID | Displays | Num clicks |
|---|---|---|
| 1 | 20 | 5 |
| 2 | 25 | 4 |

- Our model: $X_i \sim \mathrm{Binom}(n_i, p), \quad i = 1,2$
  - One CTR parameter $\theta = p$ shared by all time intervals
  - Assume independence across intervals
- Data $D = \{(n_1, x_1), (n_2, x_2)\}$
- The likelihood:

$$
\begin{aligned}
L(\theta; D) &= \Pr[X_1 = x_1|\theta, n_1]\,\Pr[X_2 = x_2|\theta, n_2] \\
&= \binom{n_1}{x_1}\theta^{x_1}(1-\theta)^{n_1 - x_1}\binom{n_2}{x_2}\theta^{x_2}(1-\theta)^{n_2 - x_2} \\
&= \binom{n_1}{x_1}\binom{n_2}{x_2}\theta^{(x_1+x_2)}(1-\theta)^{(n_1+n_2)-(x_1+x_2)}
\end{aligned}
$$

- This function has the form $f(\theta) = A\theta^B(1-\theta)^C$
- We saw that such a function has a single maximizer at $\theta^* = \frac{B}{B+C}$
- So, the MLE is:

$$\hat{p} = \theta^* = \frac{x_1 + x_2}{n_1 + n_2}$$

- In our case: $\dfrac{5+4}{20+25} = \dfrac{9}{45} = 0.2$

### Log Likelihood

- In many situations we assume **simple random sampling (SRS)**: $D = \{x^{(i)}\}_{i=1}^{n}$ where $x^{(i)} \sim P_\theta$ and each sample is independent from all others
- The likelihood in such a case:

$$L(\theta; D) = \Pr[X_1 = x_1, X_2 = x_2, \dots, X_n = x_n | H_\theta] = P_\theta(x_1)P_\theta(x_2)\cdots P_\theta(x_n) = \prod_{i=1}^{n} P_\theta(x_i)$$

- Since the likelihood is a product of many terms, it is typically simpler to analyze the **log-likelihood**:

$$\ell(\theta; D) := \log[L(\theta; D)] = \sum_{i=1}^{n} \log[P_\theta(x_i)]$$

- Note that $L$ and $\ell$ have the same maximizers, because log is a monotone increasing function:

$$L(\theta_1) > L(\theta_2) \iff \ell(\theta_1) > \ell(\theta_2)$$

---

## 4. The Normal Distribution

### Modeling Packet Rate with the Normal Distribution

- We wish to learn the distribution of packet rates of legitimate users
- Assume data is generated from some parameterized distribution with PDF $f_{X|\theta}$
- Use observed packet rates of legitimate users, $D = \{x_i\}_{i=1}^{n}$, to compute an estimate $\hat{f} = f_{X|\hat{\theta}}$ of this probability distribution
- A **normal distribution** is often assumed (in the absence of any specific knowledge about the distribution that generated the data)
- The normal distribution is parameterized by its mean $\mu$ and variance $\sigma^2$: $\theta = (\mu, \sigma^2)$

*Figure: network traffic histogram of $n = 50$ legitimate users (frequency vs. 1000 packets/sec), with the true $f_X$ and the fitted $f_{X|\hat{\theta}}$ bell curves overlaid — the fitted normal closely tracks the data.*

### The Normal (Gaussian) Distribution

*(Named after Karl Friedrich Gauss, 1777–1855, German mathematician, astronomer & physicist.)*

$$X \sim \mathcal{N}(\mu, \sigma^2)$$

- **PDF:** $f_X(x) = \dfrac{1}{\sqrt{2\pi\sigma^2}}\, e^{-\frac{(x-\mu)^2}{2\sigma^2}}$
- **CDF:** $F_X(x) = \int_{-\infty}^{x} f_X(t)\,dt$
- PDF of $\mathcal{N}(0,1)$ is denoted $\phi(x)$; CDF of $\mathcal{N}(0,1)$ is denoted $\Phi(x)$
- Similar bell-shape curve for all $\mu, \sigma^2$
- $\mu = \mathbb{E}[X]$ is the location of the center of the bell curve
- $\sigma^2 = \mathbb{V}\mathrm{ar}[X]$ controls the width of the curve
- The **68-95-99.7 rule**: probability mass within $\pm 1\sigma$, $\pm 2\sigma$, $\pm 3\sigma$ of $\mu$
- Gaussians are common in data analysis/modeling

*Figure: bell-shaped PDF centered at $\mu$ with width $\sigma$, annotated with the 68%/95%/99.7% intervals; next to it the S-shaped CDF rising from 0 to 1, passing through its steepest point at $\mu$ (values marked at $\mu - \sigma$, $\mu$, $\mu + \sigma$).*

### MLE of Normally Distributed Data

- Data: $D = \{x_1, \dots, x_n\}$
- Assume a probabilistic model in which each data instance $x_i$ is sampled **independently** from the same normal distribution $\mathcal{N}(\mu, \sigma^2)$
- The model parameters are $\theta = (\mu, \sigma^2)$
- The log-likelihood: $\ell(\theta; D) := \log[L(\theta; D)]$

$$
\begin{aligned}
\ell(\theta; D) &= \log\!\left[f_{X_1,\dots,X_n|\theta}(x_1, \dots, x_n)\right] \\
&= \log\!\left[\prod_{i=1}^{n} f_{X_i|\theta}(x_i)\right] \\
&= \sum_{i=1}^{n} \log\!\left[f_{X_i|\theta}(x_i)\right] \\
&= \sum_{i=1}^{n} \log\!\left[\frac{1}{\sqrt{2\pi\sigma^2}} e^{-\frac{(x_i-\mu)^2}{2\sigma^2}}\right] \\
&= -\frac{n}{2}\log[2\pi\sigma^2] - \sum_{i=1}^{n}\frac{(x_i-\mu)^2}{2\sigma^2}
\end{aligned}
$$

- We wish to find $\theta = (\mu, \sigma^2)$ that maximizes $\ell(\theta; D)$ for given data $D$
- The log likelihood is a function $\ell : \mathbb{R}^2 \to \mathbb{R}$, and we find its maximizers by finding $\theta$s satisfying $\nabla \ell(\theta) = 0$

**Finding $\theta = (\mu, V)$ where $\nabla\ell(\theta) = 0$** (we use $V = \sigma^2$ to denote variance here):

Partial derivative with respect to $\mu$:

$$
\begin{aligned}
\frac{\partial}{\partial \mu}\ell(\mu, V) &= -\frac{\partial}{\partial \mu}\sum_{i=1}^{n}\frac{(x_i-\mu)^2}{2V} \\
&= -\sum_{i=1}^{n}\frac{\partial}{\partial \mu}\frac{(x_i-\mu)^2}{2V} \\
&= -\sum_{i=1}^{n}\frac{-2(x_i-\mu)}{2V} \\
&= \sum_{i=1}^{n}\frac{x_i}{V} - \sum_{i=1}^{n}\frac{\mu}{V} \\
&= \frac{1}{V}\sum_{i=1}^{n}x_i - \frac{\mu}{V}n \\
&= \frac{1}{V}\left(\sum_{i=1}^{n}x_i - \mu n\right)
\end{aligned}
$$

Setting $\frac{\partial}{\partial \mu}\ell(\mu, V) = \frac{1}{V}\left(\sum_{i=1}^{n}x_i - \mu n\right) = 0$:

$$\Rightarrow \quad \mu = \frac{1}{n}\sum_{i=1}^{n}x_i = \bar{x} \qquad (\mu \text{ is set to the average value in } D)$$

Partial derivative with respect to $V$:

$$
\begin{aligned}
\frac{\partial}{\partial V}\ell(\mu, V) &= -\frac{\partial}{\partial V}\frac{n}{2}\log[2\pi V] \;-\; \frac{\partial}{\partial V}\sum_{i=1}^{n}\frac{(x_i-\mu)^2}{2V} \\
&= -\frac{n}{2V} \;-\; \sum_{i=1}^{n}\frac{\partial}{\partial V}\frac{(x_i-\mu)^2}{2V} \\
&= -\frac{n}{2V} \;+\; \sum_{i=1}^{n}\frac{(x_i-\mu)^2}{2V^2} \\
&= \frac{1}{2V^2}\left(-nV + \sum_{i=1}^{n}(x_i-\mu)^2\right) \\
&= \frac{1}{2V^2}\left(\sum_{i=1}^{n}(x_i-\mu)^2 - nV\right)
\end{aligned}
$$

Setting $\frac{\partial}{\partial V}\ell(\mu, V) = \frac{1}{2V^2}\left(\sum_{i=1}^{n}(x_i-\mu)^2 - nV\right) = 0$:

$$\Rightarrow \quad V = \frac{1}{n}\sum_{i=1}^{n}(x_i-\mu)^2 = \frac{1}{n}\sum_{i=1}^{n}(x_i-\bar{x})^2$$

($V$ is the average of squared distances from the mean of $D$)

- This is the global maximum of the likelihood function (why is this?)
- **The MLE is:**

$$\hat{\theta} = (\hat{\mu}, \hat{V}) = \left(\ \bar{x}\ ,\ \frac{1}{n}\sum_{i=1}^{n}(x_i - \bar{x})^2\ \right)$$

### Packet Rate Example – Cont'd (numeric)

- Suppose we recorded packet rates for $n = 7$ legitimate network users: $D = \{5.3,\ 4.1, 10.2,\ 4.3,\ 2.5,\ 5.9,\ 6.2\}$
- Assuming these rates are independently sampled from a normal distribution $\mathcal{N}(\mu, V)$, we can compute MLEs for $\mu$ and $V$:
  - $\hat{\mu} = \bar{x} = \frac{1}{7}(5.3 + 4.1 + 10.2 + 4.3 + 2.5 + 5.9 + 6.2) = 5.5$
  - $\hat{V} = \frac{1}{7}\left((5.3-5.5)^2 + (4.1-5.5)^2 + \cdots + (6.2-5.5)^2\right) \approx 5.03$
  - $\hat{\sigma} = \sqrt{\hat{V}} \approx 2.24$

*Figure: fitted normal PDF over the 7 data points (green dots on the packets/sec axis), with a dashed red vertical line at $\hat{\mu}$ and a bracket of width $\hat{\sigma}$ showing the fitted spread.*

---

## 5. Multivariate Gaussians

### Multivariate Continuous Distribution

- A multivariate continuous distribution over $\mathbb{R}^p$ is defined using a multidimensional PDF $f_{X_1,\dots,X_p} : \mathbb{R}^p \to \mathbb{R}$ which is non-negative and integrates to 1

*Figure: three views of a 2D PDF over Feature 1 × Feature 2 — (1) the 3D bell-shaped surface of PDF values; (2) an iso-contour plane slicing the surface at a fixed PDF value; (3) the resulting iso-contours: concentric closed curves (here circles) in the feature plane.*

### Multivariate Gaussians – Definition

A $p$-variate normal distribution (or $p$-dimensional Gaussian) is defined by:
- A mean vector $\mu \in \mathbb{R}^p$
- A non-singular (invertible) covariance matrix $\Sigma \in \mathbb{R}^{p \times p}$

$$X \sim \mathcal{N}(\mu, \Sigma) \iff f_X(x) = \frac{1}{\sqrt{(2\pi)^p |\Sigma|}}\exp\left\{-\frac{1}{2}(x-\mu)^\top \Sigma^{-1}(x-\mu)\right\}$$

where $|\Sigma|$ is the **determinant** of $\Sigma$ and $\Sigma^{-1}$ is the **inverse** of $\Sigma$.

**Special case 1: single feature ($p = 1$):**
- $\mu$ and $\Sigma$ are scalars – mean ($\mu$) and variance ($\sigma^2$)
- $|\Sigma| = \sigma^2$ and $\Sigma^{-1} = \frac{1}{\sigma^2}$
- So:

$$f_X(x) = \frac{1}{\sqrt{2\pi\sigma^2}}\, e^{-\frac{(x-\mu)^2}{2\sigma^2}}$$

**Special case 2: zero covariance between variables** ($\Sigma$ is a diagonal matrix):
- $\Sigma_{t,t}$ is the variance of the $t^{\text{th}}$ feature: $\Sigma_{t,t} = \sigma_t^2$
- $|\Sigma|$ is the product of these variances: $|\Sigma| = \prod_{t=1}^{p}\sigma_t^2$
- $\frac{1}{2}(x-\mu)^\top\Sigma^{-1}(x-\mu) = \sum_{t=1}^{p}\frac{(x_t-\mu_t)^2}{2\sigma_t^2}$
  (using $v^\top A v = \sum_{t=1}^{p} v_t^2 A_{t,t}$ for diagonal $A$)
- So:

$$f_X(x) = \frac{1}{\sqrt{(2\pi)^p \prod_{t=1}^{p}\sigma_t^2}}\, e^{-\sum_{t=1}^{p}\frac{(x_t-\mu_t)^2}{2\sigma_t^2}} = \prod_{t=1}^{p}\frac{1}{\sqrt{2\pi\sigma_t^2}}\, e^{-\frac{(x_t-\mu_t)^2}{2\sigma_t^2}}$$

→ **product of (independent) univariate normal distributions**

### Examples of 2D Gaussians

$$\Sigma = \begin{pmatrix} \sigma_1^2 & \rho\sigma_1\sigma_2 \\ \rho\sigma_1\sigma_2 & \sigma_2^2 \end{pmatrix}$$

- $\sigma_1^2$ – variance of $x_1$
- $\sigma_2^2$ – variance of $x_2$
- $\rho$ – correlation between $x_1$ and $x_2$; recall that

$$\rho(X, Y) = \frac{\mathbb{C}\mathrm{ov}[X,Y]}{\sqrt{\mathbb{V}\mathrm{ar}[X]\,\mathbb{V}\mathrm{ar}[Y]}}$$

*Figure: six 2D Gaussian examples (3D surface + iso-contour plot for each), for combinations of $\sigma_2 = \sigma_1$ vs. $\sigma_2 = 2\sigma_1$ and $\rho = 0,\ 0.75,\ -0.75$: with $\rho = 0$ and equal variances the contours are circles; unequal variances make axis-aligned ellipses; positive $\rho$ tilts the ellipses along the main diagonal, negative $\rho$ along the anti-diagonal.*

- **Iso-contours of 2D Gaussians are ellipses** with shape and orientation of the ellipse determined by the covariance matrix

### Fitting Multivariate Gaussians

$$X \sim \mathcal{N}(\mu, \Sigma) \iff f_X(x) = \frac{1}{\sqrt{(2\pi)^p |\Sigma|}}\exp\left\{-\frac{1}{2}(x-\mu)^\top \Sigma^{-1}(x-\mu)\right\}$$

- The distribution is defined by $p + \frac{1}{2}p(p+1)$ scalar parameters ($p$ entries of $\mu$ and $\frac{1}{2}p(p+1)$ distinct entries of the symmetric $\Sigma$)
- Given training data $D = \{x^{(i)}\}_{i=1}^{n}$:
  - The mean $\mu$ is estimated by maximum likelihood:

$$\hat{\mu} = \bar{x} = \frac{1}{n}\sum_{i=1}^{n}x^{(i)}$$

  - The MLE of $\Sigma$ is more complicated to compute, but can be shown to be:

$$\hat{\Sigma} = \frac{1}{n}\sum_{i=1}^{n}(x^{(i)} - \bar{x})(x^{(i)} - \bar{x})^\top$$

---

## 6. Non-Parametric Estimation

### Packet Rate Distribution – Revisited

- We wish to learn the distribution of packet rates of legitimate users
- We observe rates of legitimate users and summarize them in an empirical distribution – **histogram**
- We wish to estimate the generating distribution $f_X$ **without assuming a parametric model**
- In non-parametric estimation, we compute an estimate $\hat{f}_X$ as a **smooth version of the histogram**

*Figure: network traffic histograms for $n = 500$ and $n = 50$ legitimate users (frequency vs. packets/ms), each overlaid with a dashed smooth estimate $\hat{f}$ that follows the histogram's multi-modal shape.*

### Non-Parametric Estimation (Gaussian Kernel Density Estimation)

Compute an estimate $\hat{f}_X$ as a **smooth** version of the empirical distribution (histogram).

**Example: Gaussian Kernel Density Estimation (G-KDE):**

$$\hat{f}_{X|h}(x) = \frac{1}{n\,h}\sum_{i=1}^{n}\phi\!\left(\frac{x - x_i}{h}\right)$$

where $\phi$ is the PDF of $\mathcal{N}(0,1)$ and $h$ is the **bandwidth hyperparameter**.

- This is a valid density function (integrates to 1)
- It is a "smooth version" of the histogram
- The smoothness of the PDF is controlled by the bandwidth $h$
- The function $\phi$ can be replaced by any symmetric PDF

*Figure: the same two histograms ($n = 500$ and $n = 50$ legit users) with the G-KDE estimate $\hat{f}$ (dashed red) smoothly tracing the empirical distribution.*

### Parametric vs. Non-Parametric Estimation

**Advantages of non-parametric estimation:**
- Can fit complex distributions (e.g., multi-modal distributions)
- No assumptions required about the generating distribution

**Advantages of parametric estimation:**
- Few parameters → reliable estimation from small dataset (assuming the correct form of the generating distribution)
- No hyperparameters required
- Estimated parameters typically provide useful summaries of the training data (e.g. mean and sample variance)
- Efficient representation of the learned distribution and efficient computation of the probability density of new data samples

---

## 7. Logistic Regression Revisited

### Logistic Regression (LoR) – Recap

- Recall that in logistic regression (LoR), we **minimize the BCE** loss:

$$\mathrm{BCE}(w; D) = -\frac{1}{n}\sum_{(x^{(i)}, y_i)\in D} y_i\log\!\left[\sigma\!\left(w^\top x^{(i)}\right)\right] + (1 - y_i)\log\!\left[1 - \sigma\!\left(w^\top x^{(i)}\right)\right]$$

- BCE measures the dissimilarity between the distribution of the true labels ($y_i$) and the distribution implied by the prediction probabilities of the LoR model ($\hat{y}_i = \sigma(w^\top x^{(i)})$)
- However, we can show that the same objective is reached by **maximizing the likelihood** under the probabilistic model of LoR

### The LoR Log Likelihood

- Recall that in LoR: $\Pr[Y = 1 | X = x] = \sigma(w^\top x)$
- Given a dataset:

$$D = \left\{\left(x^{(i)}, y_i\right)\right\}_{i=1}^{n}\ ,\quad x^{(i)} \in \mathbb{R}^{p+1}\ ,\quad x_0^{(i)} = 1\ ,\quad \forall i = 1 \dots n$$

- The log-likelihood of a LoR model with weights $w \in \mathbb{R}^{p+1}$ is:

$$
\begin{aligned}
l(w; D) &= \log\!\left(\prod_{i=1}^{n}\Pr[Y = y_i | X = x^{(i)}]\right) \\
&= \sum_{i=1}^{n}\log\!\left(\Pr[Y = y_i | X = x^{(i)}]\right) \\
&= \sum_{i|y_i=+}\log\!\left(\sigma\!\left(w^\top x^{(i)}\right)\right) + \sum_{i|y_i=-}\log\!\left(1 - \sigma\!\left(w^\top x^{(i)}\right)\right) \\
&= \sum_{i=1}^{n} y_i\log\!\left(\sigma\!\left(w^\top x^{(i)}\right)\right) + (1 - y_i)\log\!\left(1 - \sigma\!\left(w^\top x^{(i)}\right)\right)
\end{aligned}
$$

- The BCE loss of the same LoR model is:

$$\mathrm{BCE}(w; D) = -\frac{1}{n}\sum_{i=1}^{n} y_i\log\!\left(\sigma\!\left(w^\top x^{(i)}\right)\right) + (1 - y_i)\log\!\left(1 - \sigma\!\left(w^\top x^{(i)}\right)\right)$$

- So, we get $\mathrm{BCE}(w; D) = -\frac{1}{n}\,l(w; D)$, and **minimizing the BCE loss is the same as maximizing the log-likelihood**

---

## 8. Summary

- Fitting probability distributions to data is an important **unsupervised learning** task (no need for labels $y$)
- In **parametric estimation**, we fit a distribution by assuming some parametric form (e.g., binomial, normal, etc.) and estimating the parameters of the distribution
- Parametric estimation is typically done by maximizing the **(log) likelihood**
- (Multivariate) Normal distributions are useful when we don't have a clear generative model for the data
- In **non-parametric estimation**, we fit a probability density function by smoothing the empirical distribution of the data without knowing the form of the generating distribution
