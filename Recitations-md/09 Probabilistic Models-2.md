# Probabilistic Models (Recitation 09)

*Source: `Recitations/09 Probabilistic Models-2.pdf` (78 slides).*

**Agenda:**
- Probability Theory – Recap
- Bayesian decision making
- Empirical estimation 2D Gaussian
- Analytical decomposition of a multivariate Gaussian

---

# Probability Theory – Recap

## Sample Space

- A **sample space** is a set of events which lists all possible outcomes:
  - Coin toss: $S = \{H, T\}$
  - Rolling a die: $S = \{1,2,3,4,5,6\}$
  - Rolling two dice: $S = \{(1,1), (1,2), (1,3), (1,4), \dots, (6,5), (6,6)\}$
  - A person's height: $S = [0, 3]$
- Think of the sample space as "the universe of things that can happen."

## Random Events

- Any **subset** of the sample space is called an **event**.
- Example (rolling two dice): $E = \{(1,6), (2,5), (3,4), (4,3), (5,2), (6,1)\}$, i.e. the event "sum of the 2 dice is equal to 7".
- Think of an event as "some of those things" you care about inside the sample space.
- Basic operations on events:
  - **Union:** $E_1 \cup E_2$ ("$E_1$ or $E_2$")
  - **Intersection:** $E_1 \cap E_2$ ("$E_1$ and $E_2$")
  - **Complement:** $E^c = S \setminus E$ ("not $E$")

## Axioms & Operations

- **Probability function ($P$):** a mapping $P: \Omega \to [0,1]$ from events $E \subseteq \Omega$ to real numbers, such that:
  - **Non-negativity:** $\forall E,\ P(E) \ge 0$
  - **Normalization:** $P(\Omega) = 1$
  - **Additivity:** if $E_1 \cap E_2 = \emptyset$, then $P(E_1 \cup E_2) = P(E_1) + P(E_2)$
- **Example – roll a die:** $\Omega = \{1,2,3,4,5,6\}$
  - $E = even = \{2,4,6\}$, $\ P(E) = P(\{2,4,6\}) = \frac{3}{6} = 0.5$
  - $E =$ "$x \le 2$ or $x \ge 5$" $= \{1,2,5,6\}$, $\ P(E) = \frac{4}{6} = 0.667\ldots$

## Random Variable

- A **random variable** is some function of the outcome event: $X: \Omega \to \mathbb{R}$.
- Example: the sum of two dice (not the two numbers that come up). Let $X$ denote the sum of two dice rolls:
  - $X(\{1,3\}) = 4$
  - $X(\{6,5\}) = 11$
- We can ask what is the probability of seeing a specific $X$:
  - $P(X = 1) = 0$
  - $P(X = 2) = P(\{1,1\}) = \frac{1}{36}$
  - $P(X = 4) = P(\{(1,3), (3,1), (2,2)\}) = \frac{3}{36}$

## Expectation

- The **expected value** of a random variable:
  - Discrete variable:
$$E[X] = \sum_{x} x\, p(x)$$
    where $p$ is the probability mass function (pmf).
  - Continuous variable:
$$E[X] = \int_{-\infty}^{\infty} x f(x)\, dx$$
    where $f$ is the probability density function (pdf).

## Variance and Standard Deviation

- **Variance:**
$$\sigma^2 = var(X) = E[(x - \mu)^2]$$
- **Standard deviation** (= square root of the variance):
$$\sigma = \sqrt{var(X)} = \sqrt{E[(x - \mu)^2]}$$

## Inclusion-Exclusion Principle

*Figure: Venn diagram of three overlapping circles $A$, $B$, $C$ inside the entire sample space ($P(S)=1$), highlighting the pairwise overlaps $P(AB)$, $P(AC)$, $P(BC)$ and the triple overlap $P(ABC)$ — illustrating why overlaps must be subtracted (and the triple overlap added back).*

- $P(A \cup B) = P(A) + P(B) - P(A \cap B)$
- $P(A \cup B \cup C) = ?$ Derivation:
$$
\begin{aligned}
P\big((A \cup B) \cup C\big) &= P(A \cup B) + P(C) - P\big((A \cup B) \cap C\big) \\
&= P(A) + P(B) - P(A \cap B) + P(C) - P\big((A \cap C) \cup (B \cap C)\big) \\
&= P(A) + P(B) - P(A \cap B) + P(C) - P(A \cap C) - P(B \cap C) + P(A \cap B \cap C) \\
&= P(A) + P(B) + P(C) - P(A \cap B) - P(A \cap C) - P(B \cap C) + P(A \cap B \cap C)
\end{aligned}
$$

## Conditional Probability

- The chance of $A$, given we know $B$ happened:
$$P(A|B) = \frac{P(A \cap B)}{P(B)}, \quad \text{given that } P(B) > 0$$

*Figure: diagram of a sample space $\Omega$ containing event $A$ (probability regions: $0.3$ inside $A$ only) and events $B_1$ (0.1, fully inside $A$), $B_2$ (0.12 inside $A$, 0.04 outside $A$), and $B_3$ (0.1, fully outside $A$); the remaining region has probability $0.34$.*

Worked mini-examples from the diagram:
- $P(A|B_1) = \frac{P(A \cap B_1)}{P(B_1)} = \frac{0.1}{0.1} = 1$
- $P(A|B_2) = \frac{P(A \cap B_2)}{P(B_2)} = \frac{0.12}{0.16} = 0.75$
- $P(A|B_3) = \frac{P(A \cap B_3)}{P(B_3)} = \frac{0}{0.1} = 0$

## Independent Events

- If $P(A \cap B) = P(A)P(B)$ then $A$ & $B$ are **independent**.
- From conditional probability we get:
$$P(A|B) = \frac{P(A \cap B)}{P(B)} \implies P(A \cap B) = P(A|B)P(B)$$
- If $A$ & $B$ are independent:
$$P(A)P(B) = P(A \cap B) = P(A|B)P(B) \implies P(A) = P(A|B)$$
  and also $P(B) = P(B|A)$.

## Bayes' Rule

- Conditional probability: $P(A|B) = \frac{P(A \cap B)}{P(B)}$, given that $P(B) > 0$.
- **Bayes Rule:**
$$P(A|B) = \frac{P(B|A)P(A)}{P(B)}, \quad \text{given that } P(B) > 0$$
- Update your belief $P(A)$ (e.g. prior) when you observe evidence $B$, via the likelihood $P(B|A)$.
- Intuitively: "flip" conditional probability — use likelihood $P(B|A)$ and prior $P(A)$ to get posterior $P(A|B)$.

## Bayes Rule Example (exam survey)

A survey was conducted among students who passed and failed the MOED ALEPH exam in the Machine Learning course in 2025:
- 90% of the students passed the exam and 10% failed.
- Among students who passed: 90% learned for the exam / 10% didn't learn.
- Among students who failed: 5% learned for the exam / 95% didn't learn.

**Question:** What is the probability of success given that a student learned or didn't learn for the exam?

**Events:** PASS – passed; FAIL – failed; L – learned; NL – didn't learn. We wish to compute $P(\text{PASS}|\text{L})$ and $P(\text{PASS}|\text{NL})$.

**What we know:**
- $P(\text{PASS}) = 0.9$; $\ P(\text{FAIL}) = 0.1$
- $P(\text{L}|\text{PASS}) = 0.9$; $\ P(\text{NL}|\text{PASS}) = 0.1$
- $P(\text{L}|\text{FAIL}) = 0.05$; $\ P(\text{NL}|\text{FAIL}) = 0.95$

**Step 1: compute joint probabilities:**
- $P(\text{L} \cap \text{PASS}) = P(\text{PASS}) \times P(\text{L}|\text{PASS}) = 0.9 \times 0.9 = 0.81$
- $P(\text{NL} \cap \text{PASS}) = P(\text{PASS}) \times P(\text{NL}|\text{PASS}) = 0.9 \times 0.1 = 0.09$
- $P(\text{L} \cap \text{FAIL}) = P(\text{FAIL}) \times P(\text{L}|\text{FAIL}) = 0.1 \times 0.05 = 0.005$
- $P(\text{NL} \cap \text{FAIL}) = P(\text{FAIL}) \times P(\text{NL}|\text{FAIL}) = 0.1 \times 0.95 = 0.095$

**Step 2: compute marginal probabilities for L and NL:**
- $P(\text{L}) = P(\text{L} \cap \text{PASS}) + P(\text{L} \cap \text{FAIL}) = 0.81 + 0.005 = 0.815$
- $P(\text{NL}) = P(\text{NL} \cap \text{PASS}) + P(\text{NL} \cap \text{FAIL}) = 0.09 + 0.095 = 0.185$

**Step 3: compute posterior probabilities for PASS given L and NL:**
- $P(\text{PASS}|\text{L}) = \frac{P(\text{L} \cap \text{PASS})}{P(\text{L})} = \frac{0.81}{0.815} \approx 0.99$
- $P(\text{PASS}|\text{NL}) = \frac{P(\text{NL} \cap \text{PASS})}{P(\text{NL})} = \frac{0.09}{0.185} \approx 0.49$

---

# Bayesian Decision Making

*("Welcome to RUNI casino!")*

## Exercise 1 – The RUNI Casino

**Setup:**
- The famous RUNI casino game is a coin flip: **double or lose your money**.
- The rumor is that some of the coins in the casino are **rigged**! In the rigged coin, heads has an **80% chance**.
- The scenario: you are approaching your table and want to know what you should bet.
- Your **prior assumption**: 50% chance to select a rigged coin.
- What would you do?

### Step 1: Deciding by likelihood

- **Suggestion:** select a coin, flip it 10 times and use the results to decide if the coin is fair or not.
- The **likelihood** of observing $n_H$ heads and $n_T$ tails is:
$$\binom{10}{n_T} \cdot P(T)^{n_T} \cdot P(H)^{n_H}$$
- **We observed 8 heads!**
  - Fair: $\ P(D|\text{fair coin}) = \binom{10}{2} \cdot 0.5^8 \cdot 0.5^2 \approx 0.044$
  - Rigged: $\ P(D|\text{rigged coin}) = \binom{10}{2} \cdot 0.8^8 \cdot 0.2^2 \approx 0.301$
- The "rigged coin" hypothesis has **higher likelihood**, so we conclude that the **coin is rigged**.

### Step 2: What in our assumption could have misled us?

- Your private detective tells you now that the number of fair and rigged coins in the casino is **not equal**!
- If there is just a **single rigged coin out of 1000**, will you still conclude that the coin you selected is rigged?

### Bayesian decision making (principle)

- What we care about is **not the likelihood** $P(Data\,|\,Hypothesis)$ but the **posterior probability** $P(Hypothesis\,|\,Data)$.
- We can compute the posterior probability from the likelihood if we know the **prior probabilities** of the competing hypotheses:
$$P(Hypothesis|Data) = \frac{P(Data|Hypothesis) \times P(Hypothesis)}{P(Data)}$$
  where $P(Hypothesis)$ is the prior probability of the hypothesis, and
$$P(Data) = \sum_h P(Data|h) \times P(h)$$
- Let's apply the Bayesian principle to our casino decision.

### Step 3: Deciding by posterior (prior 1:1000)

We have two hypotheses:
- **Fair coin:** prior probability $P(\text{fair coin}) = 0.999$; likelihood $P(D|\text{fair coin}) = \binom{10}{2} \cdot 0.5^8 \cdot 0.5^2 \approx 0.044$
- **Rigged coin:** prior probability $P(\text{rigged coin}) = 0.001$; likelihood $P(D|\text{rigged coin}) = \binom{10}{2} \cdot 0.8^8 \cdot 0.2^2 \approx 0.301$

**Joint probabilities with the data:**
- Fair coin: $P(D,\ \text{fair coin}) \approx 0.999 \times 0.044 \approx 0.044$
- Rigged coin: $P(D,\ \text{rigged coin}) \approx 0.001 \times 0.301 \approx 0.0003$

**Posterior probability of a rigged coin:**
$$
\begin{aligned}
P(\text{rigged coin}|D) &= \frac{P(Data|\text{rigged coin}) \times P(\text{rigged coin})}{P(Data)} \\
&= \frac{P(Data|\text{rigged coin}) \times P(\text{rigged coin})}{P(Data|\text{rigged coin}) \times P(\text{rigged coin}) + P(Data|\text{fair coin}) \times P(\text{fair coin})} \\
&= \frac{0.0003}{0.0003 + 0.044} = 0.007 < 1\%
\end{aligned}
$$

**Posterior probability of a fair coin:**
$$P(\text{fair coin}|D) = \frac{P(Data|\text{fair coin}) \times P(\text{fair coin})}{P(Data)} = \frac{0.044}{0.0003 + 0.044} = 0.993 > 99\%$$

**Interpretation:**
- Before any observation, there is a 1:1000 chance for the selected coin to be rigged.
- After observing 10 tosses of a coin (8 heads + 2 tails), the chance of the coin to be rigged increased to 1:100, but it's still not $> 50\%$.
- So, the **rational conclusion is that the coin is fair** (despite the observation having higher likelihood under a rigged-coin hypothesis).

### Step 4: How imbalanced can the prior be?

**Question:** how imbalanced can the prior be for us to conclude that the coin is rigged after 8 heads and 2 tails?

We have two hypotheses (with unknown prior $p$):
- **Fair coin:** prior $P(\text{fair coin}) = 1 - p$; likelihood $P(D|\text{fair coin}) = \binom{10}{2} \cdot 0.5^8 \cdot 0.5^2 \approx 0.044$
- **Rigged coin:** prior $P(\text{rigged coin}) = p$; likelihood $P(D|\text{rigged coin}) = \binom{10}{2} \cdot 0.8^8 \cdot 0.2^2 \approx 0.301$

**Joint probabilities with the data:**
- Fair coin: $P(D,\ \text{fair coin}) \approx 0.044(1 - p)$
- Rigged coin: $P(D,\ \text{rigged coin}) \approx 0.301 p$

The posterior probability of a rigged coin:
$$P(\text{rigged coin}|D) = \frac{P(Data|\text{rigged coin}) \times P(\text{rigged coin})}{P(Data|\text{rigged coin}) \times P(\text{rigged coin}) + P(Data|\text{fair coin}) \times P(\text{fair coin})}$$

This will be 50% when the two joint probabilities are equal:
$$0.044(1 - p) = 0.301 p \iff 0.044 = 0.345 p \iff p = 0.128$$

So the posterior is 50% when there is a prior probability of $p = 0.128$ of a rigged coin (and a prior of $0.872$ for a fair coin).

**Answer:** If there is a prior probability $> 12.8\%$ for selecting a rigged coin, then we will think the coin is rigged after seeing 8 heads and 2 tails.

**Question:** what if we don't have any prior information about the proportion of rigged/fair coins?

**Answer:** We toss the coin many times. As the number of tosses $\to \infty$, the hypothesis with the highest posterior probability is the one with the highest likelihood.

---

# Multivariate Normal Distributions

## Exercise 2 – Parameter Estimation of Normal Distributions

Suppose we are monitoring a network and have collected a small dataset of $n = 5$ observations for two features:
- $x_1$: Packet rate
- $x_2$: Payload size

The dataset $D$ is: $\{(1,1), (2,3), (3,3), (4,5), (5,3)\}$

**Tasks:**
1. Calculate the Maximum Likelihood Estimate (MLE) for the mean and variance of each dimension individually.
2. Write down the resulting 1D marginal distributions, $X_1$ and $X_2$ (assume they are Gaussian).
3. Calculate the Maximum Likelihood Estimate (MLE) for the mean vector $\mu$ and the full $2 \times 2$ covariance matrix $\Sigma$ directly from the dataset.
4. Write down the resulting 2D joint Multivariate Gaussian distribution.
5. Based on part 3, write down the resulting 1D marginal distributions, $X_1$ and $X_2$.

The dataset can be written as a matrix:
$$D = \begin{bmatrix} 1 & 1 \\ 2 & 3 \\ 3 & 3 \\ 4 & 5 \\ 5 & 3 \end{bmatrix}$$

### Recap from lecture: MLE of normally distributed data

- Data: $D = \{x_1, \dots, x_n\}$
- The log-likelihood:
$$\ell(\theta; D) = -\frac{n}{2}\log[2\pi\sigma^2] - \sum_{i=1}^{n} \frac{(x_i - \mu)^2}{2\sigma^2}$$
- Finding $\theta = (\mu, V)$ where $\nabla\ell(\theta) = 0$ (we use $V = \sigma^2$ to denote variance here):
$$\mu = \frac{1}{n}\sum_{i=1}^{n} x_i = \bar{x} \quad (\mu \text{ is set to the average value in } D)$$
$$V = \frac{1}{n}\sum_{i=1}^{n} (x_i - \mu)^2 = \frac{1}{n}\sum_{i=1}^{n} (x_i - \bar{x})^2 \quad (V \text{ is the average of squared distances from the mean of } D)$$
- This is the global maximum of the likelihood function (why is this?)
- The MLE is:
$$\hat{\theta} = (\hat{\mu}, \hat{V}) = \left(\bar{x},\ \frac{1}{n}\sum_{i=1}^{n} (x_i - \bar{x})^2\right)$$

### Part 1: MLE per dimension

Separate the values for each feature: $X_1 = [1, 2, 3, 4, 5]$, $\ X_2 = [1, 3, 3, 5, 3]$.

**MLE mean:**
$$\hat{\mu}_1 = \frac{1 + 2 + 3 + 4 + 5}{5} = \frac{15}{5} = 3$$
$$\hat{\mu}_2 = \frac{1 + 3 + 3 + 5 + 3}{5} = \frac{15}{5} = 3$$

**MLE variance:**
$$\hat{V}_1 = \frac{1}{5}\sum (x_{i,1} - 3)^2 = \frac{(-2)^2 + (-1)^2 + 0^2 + 1^2 + 2^2}{5} = \frac{10}{5} = 2$$
$$\hat{V}_2 = \frac{1}{5}\sum (x_{i,2} - 3)^2 = \frac{(-2)^2 + 0^2 + 0^2 + 2^2 + 0^2}{5} = \frac{8}{5} = 1.6$$

**Result:** $\hat{\mu}_1 = 3,\ \hat{V}_1 = 2$; $\ \hat{\mu}_2 = 3,\ \hat{V}_2 = 1.6$.

### Part 2: 1D marginal distributions

- Marginal distribution for $X_1$: $\ X_1 \sim \mathcal{N}(\mu_1 = 3,\ \sigma_1^2 = 2)$
- Marginal distribution for $X_2$: $\ X_2 \sim \mathcal{N}(\mu_2 = 3,\ \sigma_2^2 = 1.6)$

### Recap from lecture: Multivariate Gaussians

A $p$-variate normal distribution (or $p$-dimensional Gaussian) is defined by:
- A mean vector $\mu \in \mathbb{R}^p$
- A non-singular (invertible) covariance matrix $\Sigma \in \mathbb{R}^{p \times p}$

$$X \sim \mathcal{N}(\mu, \Sigma) \iff f_X(x) = \frac{1}{\sqrt{(2\pi)^p |\Sigma|}} \exp\left\{-\frac{1}{2}(x - \mu)^\top \Sigma^{-1} (x - \mu)\right\}$$

where $|\Sigma|$ is the determinant of $\Sigma$ and $\Sigma^{-1}$ is the inverse of $\Sigma$.

**Special case 1: single feature ($p = 1$):**
- $\mu$ and $\Sigma$ are scalars — mean ($\mu$) and variance ($\sigma^2$)
- $\Sigma = \sigma^2$ and $\Sigma^{-1} = \frac{1}{\sigma^2}$
- So:
$$f_X(x) = \frac{1}{\sqrt{2\pi\sigma^2}} e^{-\frac{(x - \mu)^2}{2\sigma^2}}$$

### Recap from lecture: Fitting Multivariate Gaussians

- The distribution is defined by $p + \frac{1}{2}p(p+1)$ scalar parameters ($p$ entries of $\mu$ and $\frac{1}{2}p(p+1)$ distinct entries of the symmetric $\Sigma$).
- Given training data $D = \{x^{(i)}\}_{i=1}^{n}$:
  - The mean $\mu$ is estimated by maximum likelihood:
$$\hat{\mu} = \bar{x} = \frac{1}{n}\sum_{i=1}^{n} x^{(i)}$$
  - The MLE of $\Sigma$ is more complicated to compute, but when $n \gg p^2$ the *sample covariance matrix* provides a good approximation:
$$\hat{\Sigma} = \frac{1}{n}\sum_{i=1}^{n} (x^{(i)} - \bar{x})(x^{(i)} - \bar{x})^\top$$

### Part 3: MLE of the mean vector $\mu$ and covariance matrix $\Sigma$

**Mean vector:**
$$\hat{\mu} = \bar{x} = \frac{1}{5}\sum_{i=1}^{5} x^{(i)} = \frac{1}{5}\left(\begin{bmatrix}1\\1\end{bmatrix} + \begin{bmatrix}2\\3\end{bmatrix} + \begin{bmatrix}3\\3\end{bmatrix} + \begin{bmatrix}4\\5\end{bmatrix} + \begin{bmatrix}5\\3\end{bmatrix}\right) = \begin{bmatrix}3\\3\end{bmatrix}$$

**Covariance matrix:** $\hat{\Sigma} = \frac{1}{5}\sum_{i=1}^{5} (x^{(i)} - \bar{\mu})(x^{(i)} - \bar{\mu})^\top$, computing each outer product:

$$i = 1 \to \left(\begin{bmatrix}1\\1\end{bmatrix} - \begin{bmatrix}3\\3\end{bmatrix}\right)\left(\begin{bmatrix}1\\1\end{bmatrix} - \begin{bmatrix}3\\3\end{bmatrix}\right)^{T} = \begin{bmatrix}-2\\-2\end{bmatrix}\begin{bmatrix}-2\\-2\end{bmatrix}^{T} = \begin{bmatrix}4 & 4\\ 4 & 4\end{bmatrix}$$

$$i = 2 \to \left(\begin{bmatrix}2\\3\end{bmatrix} - \begin{bmatrix}3\\3\end{bmatrix}\right)\left(\begin{bmatrix}2\\3\end{bmatrix} - \begin{bmatrix}3\\3\end{bmatrix}\right)^{T} = \begin{bmatrix}-1\\0\end{bmatrix}\begin{bmatrix}-1\\0\end{bmatrix}^{T} = \begin{bmatrix}1 & 0\\ 0 & 0\end{bmatrix}$$

$$i = 3 \to \left(\begin{bmatrix}3\\3\end{bmatrix} - \begin{bmatrix}3\\3\end{bmatrix}\right)\left(\begin{bmatrix}3\\3\end{bmatrix} - \begin{bmatrix}3\\3\end{bmatrix}\right)^{T} = \begin{bmatrix}0\\0\end{bmatrix}\begin{bmatrix}0\\0\end{bmatrix}^{T} = \begin{bmatrix}0 & 0\\ 0 & 0\end{bmatrix}$$

$$i = 4 \to \left(\begin{bmatrix}4\\5\end{bmatrix} - \begin{bmatrix}3\\3\end{bmatrix}\right)\left(\begin{bmatrix}4\\5\end{bmatrix} - \begin{bmatrix}3\\3\end{bmatrix}\right)^{T} = \begin{bmatrix}1\\2\end{bmatrix}\begin{bmatrix}1\\2\end{bmatrix}^{T} = \begin{bmatrix}1 & 2\\ 2 & 4\end{bmatrix}$$

$$i = 5 \to \left(\begin{bmatrix}5\\3\end{bmatrix} - \begin{bmatrix}3\\3\end{bmatrix}\right)\left(\begin{bmatrix}5\\3\end{bmatrix} - \begin{bmatrix}3\\3\end{bmatrix}\right)^{T} = \begin{bmatrix}2\\0\end{bmatrix}\begin{bmatrix}2\\0\end{bmatrix}^{T} = \begin{bmatrix}4 & 0\\ 0 & 0\end{bmatrix}$$

Summing and averaging:
$$\hat{\Sigma} = \frac{1}{5}\left(\begin{bmatrix}4 & 4\\ 4 & 4\end{bmatrix} + \begin{bmatrix}1 & 0\\ 0 & 0\end{bmatrix} + \begin{bmatrix}0 & 0\\ 0 & 0\end{bmatrix} + \begin{bmatrix}1 & 2\\ 2 & 4\end{bmatrix} + \begin{bmatrix}4 & 0\\ 0 & 0\end{bmatrix}\right) = \frac{1}{5}\begin{bmatrix}10 & 6\\ 6 & 8\end{bmatrix} = \begin{bmatrix}2 & 1.2\\ 1.2 & 1.6\end{bmatrix}$$

**Result:**
$$\hat{\mu} = \begin{bmatrix}3\\3\end{bmatrix}, \qquad \hat{\Sigma} = \begin{bmatrix}2 & 1.2\\ 1.2 & 1.6\end{bmatrix}$$

### Part 4: The 2D joint Multivariate Gaussian distribution

$$X \sim \mathcal{N}\left(\mu = \begin{bmatrix}3\\3\end{bmatrix},\ \Sigma = \begin{bmatrix}2 & 1.2\\ 1.2 & 1.6\end{bmatrix}\right)$$

The off-diagonal entries ($1.2$) are **the covariance between $X_1$ and $X_2$**.

### Part 5: 1D marginals from the joint distribution

$$X_1 \sim \mathcal{N}(\mu_1 = 3,\ \sigma_1^2 = 2)$$
$$X_2 \sim \mathcal{N}(\mu_2 = 3,\ \sigma_2^2 = 1.6)$$

**Same thing as in part 1!** (The marginals are read directly off $\mu$ and the diagonal of $\Sigma$.)

*Figure: $X_1$ and $X_2$ joint distribution plot — 2D Gaussian density contours (tilted ellipses, positively inclined due to the positive covariance 1.2) centered at $(3,3)$ with the 5 data points marked in red, plus the two 1D marginal bell curves $P(X_1)$ (top) and $P(X_2)$ (right). It illustrates that the fitted joint Gaussian captures both spreads and the positive correlation between the features.*

## Exercise 3 – Multivariate Gaussians

Let $X = \begin{bmatrix} x_1 \\ x_2 \\ x_3 \end{bmatrix}$ be a random vector in $\mathbb{R}^3$ that follows a 3D Multivariate Gaussian distribution, $X \sim \mathcal{N}(\mu, \Sigma)$. The distribution is parameterized as follows:

$$\mu = \begin{bmatrix} 1 \\ 0 \\ -1 \end{bmatrix}, \qquad \Sigma = \begin{bmatrix} 4 & 2 & 0 \\ 2 & 9 & -3 \\ 0 & -3 & 16 \end{bmatrix}$$

**Tasks:**
1. Write down the explicit 1D Probability Density Functions (PDFs) for the marginal distributions $X_1$ and $X_3$.
2. Calculate the correlation coefficient $\rho_{2,3}$ (the correlation between feature $x_2$ and feature $x_3$).

### Part 1: Explicit 1D marginal PDFs for $X_1$ and $X_3$

Read the marginal parameters off $\mu$ and the diagonal of $\Sigma$:
$$X_1 \sim \mathcal{N}(\mu_1 = 1,\ \sigma_1^2 = 4)$$
$$X_3 \sim \mathcal{N}(\mu_3 = -1,\ \sigma_3^2 = 16)$$

General form of a 1D Gaussian PDF:
$$p(X = x) = f_X(x) = \frac{1}{\sqrt{2\pi\sigma^2}} e^{-\frac{(x - \mu)^2}{2\sigma^2}}$$

Plugging in:
$$p(X_1 = x_1) = f_{X_1}(x_1) = \frac{1}{\sqrt{2\pi \cdot 4}} e^{-\frac{(x_1 - 1)^2}{2 \cdot 4}} = \frac{1}{\sqrt{8\pi}} e^{-\frac{(x_1 - 1)^2}{8}}$$

$$p(X_3 = x_3) = f_{X_3}(x_3) = \frac{1}{\sqrt{2\pi \cdot 16}} e^{-\frac{(x_3 + 1)^2}{2 \cdot 16}} = \frac{1}{\sqrt{32\pi}} e^{-\frac{(x_3 + 1)^2}{32}}$$

*Figure: $X_1$ and $X_3$ joint distribution plot with 20 random points — since $Cov(X_1, X_3) = 0$, the density contours are axis-aligned ellipses centered at $(1, -1)$, with the marginal bell curves $P(X_1)$ (top, narrower) and $P(X_3)$ (right, wider) alongside.*

### Part 2: Correlation coefficient $\rho_{2,3}$

The correlation coefficient:
$$\rho_{i,j} = \frac{Cov(X_i, X_j)}{\sigma_i \sigma_j}$$

$$\rho_{2,3} = \frac{Cov(X_2, X_3)}{\sigma_2 \sigma_3} = \frac{-3}{\sqrt{9} \cdot \sqrt{16}} = \frac{-3}{3 \cdot 4} = -\frac{1}{4}$$

*Figure: $X_2$ and $X_3$ joint distribution plot with 20 random points, where $X_2 \sim \mathcal{N}(\mu_2 = 0, \sigma_2^2 = 9)$, $X_3 \sim \mathcal{N}(\mu_3 = -1, \sigma_3^2 = 16)$ and $\rho_{2,3} = -\frac{1}{4}$ — the density contours are ellipses tilted downward (negative slope), reflecting the negative correlation.*

### What would happen if the correlation became 0?

Change the covariance entry to zero:
$$\Sigma = \begin{bmatrix} 4 & 2 & 0 \\ 2 & 9 & \mathbf{0} \\ 0 & \mathbf{0} & 16 \end{bmatrix} \implies \rho_{2,3} = 0$$

**What would happen to the joint distribution?**
- Stay the same?
- Get wider?
- Turn left? Turn right?
- Aligned to axis?
- Get narrower?

*Figure: with $\rho_{2,3} = 0$, the joint distribution plot of $X_2$ and $X_3$ shows density contour ellipses that are now **aligned to the axes** (no tilt) — the ellipse "turned" so its principal axes coincide with the coordinate axes.*

**And the marginals?**

*Figure: the same axis-aligned joint plot shown together with the marginal curves — the marginals $P(X_2)$ and $P(X_3)$ **stay exactly the same** ($X_2 \sim \mathcal{N}(0, 9)$, $X_3 \sim \mathcal{N}(-1, 16)$), since the marginals depend only on $\mu$ and the diagonal of $\Sigma$, not on the covariance.*

---

*Final slide: Questions?*
