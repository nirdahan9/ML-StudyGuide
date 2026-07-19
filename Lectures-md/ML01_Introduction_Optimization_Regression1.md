# ML01 — Introduction, Optimization, Regression 1

> Merged file — contains the following decks in order: `ML01_Introduction` `ML01_Optimization` `ML01_Regression1`

---

# Introduction

> Source: `ML01_Introduction.pdf` — CS3141: Machine Learning from Data (2025), Prof. Ilan Gronau & Dr. Alon Kipnis, Reichman University. Slide credit: Hastie and Tibshirani, *Statistical Learning*.

## Machine Learning and AI

*Figure: nested-circles (Venn) diagram showing that Machine Learning (ML) is a subfield of Artificial Intelligence (AI), Deep Learning (DL) is a subfield of ML, and Large Language Models (LLMs, e.g. GPT) are a small subset within DL.*

## Machine Learning vs. Traditional Programming

**Learning** is the process of improving performance on a task through experience.

*Figure: two flow diagrams contrasting the paradigms — Traditional Programming takes **Rules** as input and outputs a **Program**; Machine Learning takes **(input, answer) pairs** as input and outputs a **Program (rules)**.*

**Traditional programming** — use explicit rules (code) to solve a problem.
- Example: recognize handwritten digits (0–9) from an image:
  - Rule 1: identify single circular form as 0
  - Rule 2: identify approximate vertical line as 1
  - Rule 3: ...
- Problem: difficult to determine a complete set of rules.

**Machine learning** — use data to learn rules for solving a problem.
- Example: recognizing handwritten digits (0–9) from an image:
  - Collect hundreds of images of digits with their "labels" ('0'–'9')
  - Apply a ML method to the collected images to produce a program that labels any image given to it as input

## Why Machine Learning?

**Let the data speak!** Instead of writing rules, we provide examples and let the computer learn patterns and rules from them:

- We provide thousands of labeled examples (e.g., images of digits with labels 0–9)
- A *learning algorithm* examines these examples and uses them to construct a program for making predictions
- This program can then be applied to new examples it has not seen before to *predict* their labels

The learned program is called a **model**.

## Where Machine Learning Shines

- **Massive Data:** lots of data but no clear rules (e.g., speech & image recognition)
- **Complex Patterns:** the patterns are too complex for humans to program explicitly (e.g., handwritten digits, fraud detection, medical diagnosis)
- **Adaptability:** unlike traditional rule-based systems, ML models can improve as more data become available

## Examples of Machine Learning Applications

- Customize an email spam detection system
- Optical character recognition (OCR)
- Identify the risk factors for prostate cancer
- Convert audio speech to a sequence of phonemes
- Classify a tissue sample into one of several cancer classes, based on a gene expression profile
- Establish the relationship between salary and demographic variables in population survey data

### Example: Spam Detection

- **Data:** 4601 emails sent to someone named George (at HP labs before 2000), each labeled as **spam** or **not spam**
- **Goal:** build a customized spam filter
- **Features:** relative frequencies of 57 of the most commonly occurring words and punctuation marks in these email messages

*Figure: table of average relative frequencies of selected words/punctuation in spam vs. regular email — spam has high frequency of words like "free" (0.52), "!" (0.51), "remove" (0.28), while regular email has high frequency of "george" (1.27) and "hp" (0.90) — illustrating that word frequencies discriminate spam from non-spam.*

| | george | you | hp | free | ! | edu | remove |
|---|---|---|---|---|---|---|---|
| **spam** | 0.00 | 2.26 | 0.02 | 0.52 | 0.51 | 0.01 | 0.28 |
| **email** | 1.27 | 1.27 | 0.90 | 0.07 | 0.11 | 0.29 | 0.01 |

*(Image and example credit: Hastie, Tibshirani, and Friedman, The Elements of Statistical Learning, 2009.)*

### Example: Optical Character Recognition (OCR)

- **Data:** images represent digits taken from 5-digit US ZIP codes
- **Goal:** recognize the digit in an image (quickly and accurately)
- **Features:** $28 \times 28$ eight-bit grayscale maps, with each pixel ranging in intensity from 0 to 255

*Figure: grid of sample handwritten digit images (0–9, several handwriting styles per digit) showing the high variability in how the same digit can be written.*

### Example: Identify the Risk Factors for Prostate Cancer

- **Data:** clinical measures in 97 men who were about to receive a radical prostatectomy
- **Goal:** predict the levels of log prostate specific antigen (`lpsa`) from other measurements (that are easier to obtain)
- Image shows scatter plots between several common clinical measurements, including the target `lpsa`

*Figure: pairwise scatter-plot matrix of the clinical variables (`lpsa`, `lcavol`, `lweight`, `age`, `lbph`, `svi`, `lcp`, `gleason`) — illustrating the pairwise relationships between features and the target `lpsa` (e.g., `lcavol` shows a clear positive association with `lpsa`).*

## Learning Essentials

1. **Collect data** and assign a *label* to each data instance:
   - spam / not spam
   - 0 / 1 / ... / 9
   - lpsa measurement
2. **Decide** on measurable *features* from which you wish to predict the *label*
   - We do not know in advance if a feature is useful or not ("kitchen sink" approach)
3. **Train** a *model* for predicting the *label* from the *features* by applying an appropriate learning algorithm to the collected (training) data
4. **Predict** *labels* of new data instances using the trained *model*

> We do not provide the rules to solve the desired task; the learning algorithm should determine useful rules from the training data.

## Terminology and Notations

- Each data point is called an **instance** (or a **sample**)
- Each data instance is defined by a vector of $p$ **features** (also called: *attributes, inputs, covariates, regressors, independent variables*), which we will typically denote by $x$
- Each data instance is typically associated with a **label** (also called: *response, target, dependent variable*), which we will denote by $y$
  - In **regression** problems: $y$ is quantitative (typically a real value in $\mathbb{R}$)
  - In **classification** problems: $y$ is a value from a finite (unordered) set (e.g., { spam, not spam }, {'0', '1', ..., '9'})
- ML models are trained using a **training set** of samples:
  $$D = \{(x_1, y_1), \ldots, (x_n, y_n)\}$$
- In some cases, instances in the training set do not include labels. This is the **unsupervised training** scenario (discussed later in the course)

## Performance Evaluation

Because we don't have a "proof" that our model (program) works, we need **empirical methods** to evaluate it:

- How do we measure the expected accuracy of a trained model on samples it hasn't seen during training?
- How much error do we allow? Can we expect perfect accuracy?
- How can we assess if a data set and learning algorithm is expected to allow for sufficiently accurate learning?

## Example: The Netflix Challenge

- Netflix recommends a movie (or a show) to a user based on how they predict a user will rate it on a scale of 1–5
- In 2006, Netflix launched a competition to see if someone can improve their prediction model by more than 10% (a prize of \$1,000,000)
- **Training data:** ratings of 18,000 movies by 400,000 users
- Training data is very **sparse** (~98% missing cells in the matrix), and some of these missing cells are used to test performance
- **Question:** what are the features and labels here?

*Figure: users × movies rating matrix (users U1–U5, movies such as Jurassic Park, The Notebook, Inception, Little Miss Sunshine, The Matrix) with known ratings 1–5 in some cells and "?" in the many missing cells — illustrating the sparse matrix-completion nature of the task.*

*Figure (outcome): screenshots of the Netflix Prize leaderboard and the winning team — the Grand Prize was won in 2009 by team "BellKor's Pragmatic Chaos" with test RMSE = 0.8567, a 10.06% improvement, receiving the \$1,000,000 prize.*

---

# Function Minimization

> Source: `ML01_Optimization.pdf` — CS3141: Machine Learning from Data (2025), Prof. Ilan Gronau & Dr. Alon Kipnis, Reichman University.

## Minimizing a Multi-Dimensional Function $f:\mathbb{R}^d \to \mathbb{R}$

**Problem definition:** given a function $f:\mathbb{R}^d \to \mathbb{R}$ and a domain $\mathfrak{D} \subseteq \mathbb{R}^d$, we wish to compute:

$$\min_{x \in \mathfrak{D}} f(x)$$

- We typically wish to find the set of **minimizers** of $f$ in $\mathfrak{D}$:

$$\operatorname{argmin}_{\mathfrak{D}} f(x) = \left\{ x^* \in \mathfrak{D} \;\middle|\; f(x^*) = \min_{x \in \mathfrak{D}} f(x) \right\}$$

- A point may be a minimizer only in a small domain around it, and then it is referred to as a **local minimum**.
- All the discussion here can be applied to **maximization** problems by noticing that

$$\max_{x \in \mathfrak{D}} f(x) = \min_{x \in \mathfrak{D}} \left( -f(x) \right)$$

### Example of an $\mathbb{R}^2 \to \mathbb{R}$ function — topographic map

*Figure: a topographic map (of Har Ramon) as an example of a function $f(x_1, x_2)$ = elevation. The marked point at $f(x_1, x_2) = 1020\,[\text{m}]$ is a local maximum; contour lines are level sets of the function.*

### Other graphical descriptions of $\mathbb{R}^2 \to \mathbb{R}$ functions

*Figure: four visualizations of the same bell-shaped function — a 2-D contour plot, contour rings drawn in 3-D at their height, a 3-D surface plot, and a heatmap (color encodes function value).*

*Figure (more illustrations): several 3-D surface plots of $\mathbb{R}^2 \to \mathbb{R}$ functions (e.g., $\cos(y)\sin(x)$, multi-peak "egg-carton" surfaces, a convex bowl), showing landscapes with multiple local minima/maxima versus a single valley.*

## Minimizing a 1-D Function $f:\mathbb{R} \to \mathbb{R}$

**Problem definition:** given a function $f:\mathbb{R} \to \mathbb{R}$ and a domain $\mathfrak{D} \subseteq \mathbb{R}$, we wish to find $\min_{x \in \mathfrak{D}} f(x)$ and $\operatorname{argmin}_{\mathfrak{D}} f(x) = \{ x^* \in \mathfrak{D} \,|\, f(x^*) = \min_{x \in \mathfrak{D}} f(x) \}$.

- If $f$ is differentiable in $\mathfrak{D}$, then we can find minimizers by identifying points $x \in \mathfrak{D}$ where the derivative is zero: $\frac{\mathrm{d}f}{\mathrm{d}x}(x) = 0$.
- Additional conditions should be applied to identify minimizers in this set (e.g., 2nd derivative is positive).
- However, in some cases there is no straightforward way to **analytically** identify points with zero derivative.
- In those cases we can apply a simple search strategy to find local minima.

*Figure: a 1-D curve $f(x)$ annotated with a local maximum, a global maximum, a local minimum, and a global minimum tending to $-\infty$ — illustrating that zero-derivative points can be minima, maxima, local or global.*

### 1-D search algorithm (derivative descent)

If $f$ is differentiable in $\mathfrak{D}$ and we cannot analytically identify zero-derivative points, then we apply the following **search algorithm**:

1. Start with an initial "guess" $x^{(0)} \in \mathbb{R}$ and initialize $t = 0$.
2. Compute the derivative $\frac{\mathrm{d}f}{\mathrm{d}x}(x)$ at $x^{(t)}$.
3. Update $x$ in "opposite direction" of derivative:
   $$x^{(t+1)} \leftarrow x^{(t)} - \eta\, \frac{d}{dx} f\!\left(x^{(t)}\right)$$
   \* $\eta > 0$ is called the **step size**.
4. If not converged, then $t \leftarrow t + 1$ and go to (2).

*Figure: a convex-valley curve with the tangent line at the current point; the negative slope indicates the update direction toward the valley's minimum.*

### The Step Size $\eta$

| Small step size $\eta$ | Large step size $\eta$ |
|---|---|
| Slow (but safe) convergence | Faster progression, but we might "overshoot" the local minimum, leading to oscillations around it or skipping to the next "valley". |

*Figure: two copies of the same multi-valley curve with a starting point near a local maximum, contrasting the small-step trajectory (slowly descending into the nearest valley) with the large-step trajectory (jumping over/oscillating around minima).*

## Generalizing the Idea to Multi-D Functions

We can minimize a function $f:\mathbb{R}^d \to \mathbb{R}$ by iteratively updating

$$x^{(t)} = \left( x_1^{(t)}, \ldots, x_d^{(t)} \right)$$

- **Which direction should we choose?**
  - The direction of **steepest descent**.
- **How do we compute the direction of steepest descent?**
  - Compute the **steepness of descent** as a function of the direction using *directional derivatives*.
  - Find the direction that produces the **maximum steepness of descent**.
- We do this by first recalling some basic concepts in multi-dimensional calculus.

*Figure: a contour map (level curves labeled 100, 140, 150, 190) with a point on the 190-level curve and an arrow pointing toward the 100-level basin — the steepest-descent direction crosses contour lines toward lower values.*

## Calculus Recap — Partial Derivative

**The partial derivative** of a multi-dimensional function $f:\mathbb{R}^d \to \mathbb{R}$ in the $i$-th coordinate at point $x \in \mathbb{R}^d$ is the **scalar value** obtained by:

$$\frac{\partial f}{\partial x_i}(x) \;=\; \lim_{h \to 0} \frac{f(x + h e_i) - f(x)}{h}$$

(where $e_i$ is the (unit) vector with 1 in the $i$-th coordinate: $e_i = (0, \cdots, 0, 1, 0, \cdots, 0)$)

- If $f$ is differentiable, its $i$-th partial derivative can be computed by differentiating by $x_i$ while keeping the other coordinates constants.

**Example:** $f(x_1, x_2) = 2 x_1 e^{x_2 + 5}$

- $\dfrac{\partial f}{\partial x_1}(x_1, x_2) = 2 e^{x_2 + 5}$
- $\dfrac{\partial f}{\partial x_2}(x_1, x_2) = 2 x_1 e^{x_2 + 5}$

## Calculus Recap — Gradient

**The gradient** of a multi-dimensional differentiable function $f:\mathbb{R}^d \to \mathbb{R}$ at the point $x \in \mathbb{R}^d$ is a **vector** in $\mathbb{R}^d$ made up of all partial derivatives:

$$\nabla f(x) = \left( \frac{\partial f}{\partial x_1}(x), \ldots, \frac{\partial f}{\partial x_i}(x), \ldots, \frac{\partial f}{\partial x_d}(x) \right)$$

**Example:** $f(x_1, x_2) = 2 x_1 e^{x_2 + 5}$

- $\dfrac{\partial f}{\partial x_1}(x_1, x_2) = 2 e^{x_2 + 5}$
- $\dfrac{\partial f}{\partial x_2}(x_1, x_2) = 2 x_1 e^{x_2 + 5}$
- $\nabla f(x) = \left( \dfrac{\partial f}{\partial x_1}(x), \dfrac{\partial f}{\partial x_2}(x) \right) = \left( 2 e^{x_2 + 5},\; 2 x_1 e^{x_2 + 5} \right)$

- We will prove next that the vector $-\nabla f(x)$ points to the **direction of steepest descent**.

## Calculus Recap — Directional Derivative

**The directional derivative** of a multi-dimensional function $f:\mathbb{R}^d \to \mathbb{R}$ at the point $x \in \mathbb{R}^d$ in direction defined by $u \in \mathbb{R}^d$ with $\|u\|_2 = 1$ is the **scalar value** obtained by:

$$\mathrm{D}_u f(x) = \lim_{h \to 0} \frac{f(x + h \cdot u) - f(x)}{h}$$

- $\mathrm{D}_u f(x)$ is the **rate of change of $f$ at point $x$ in the direction $u$**.
- Note that the $i$-th partial derivative is the directional derivative in direction $u = e_i$ (parallel to the $i$-th axis):

$$\frac{\partial f}{\partial x_i}(x) = \mathrm{D}_{e_i} f(x)$$

- For general $u \in \mathbb{R}^d$ with $\|u\|_2 = 1$ the directional derivative can be computed as follows:

$$\mathrm{D}_u f(x) \;=\; \sum_{i=1}^{d} u_i \frac{\partial f}{\partial x_i}(x) \;=\; u^\top \nabla f(x)$$

*Figure: a contour map with a unit-length arrow $u$ at a point, decomposed into its axis components $u_1 e_1$ and $u_2 e_2$ — the setup used in the proof below.*

### Claim and proof (case $d = 2$)

**Claim:** for $f:\mathbb{R}^2 \to \mathbb{R}$ and $u \in \mathbb{R}^2$ with $\|u\|_2 = 1$ we have:

$$\mathrm{D}_u f(x) \;=\; u_1 \frac{\partial f}{\partial x_1}(x) + u_2 \frac{\partial f}{\partial x_2}(x)$$

**Proof:**

If $u_2 = 0$ then $u_1 = 1$, $u = e_1$ and we already saw $\mathrm{D}_{e_1} f(x) = \frac{\partial f}{\partial x_1}(x)$. Similarly if $u_1 = 0$. Henceforth, assume $u_1 \neq 0$ and $u_2 \neq 0$.

**Step 1 — split the limit** (add and subtract $f(x + h u_2 e_2)$):

$$
\begin{aligned}
\mathrm{D}_u f(x)
&= \lim_{h \to 0} \frac{f(x + h \cdot u) - f(x)}{h} \\
&= \lim_{h \to 0} \frac{f(x + h \cdot u) - f(x + h u_2 e_2) + f(x + h u_2 e_2) - f(x)}{h} \\
&= \lim_{h \to 0} \frac{f(x + h \cdot u) - f(x + h u_2 e_2)}{h} + \lim_{h \to 0} \frac{f(x + h u_2 e_2) - f(x)}{h}
\end{aligned}
$$

**Step 2 — evaluate the second limit:**

$$
\begin{aligned}
\lim_{h \to 0} \frac{f(x + h u_2 e_2) - f(x)}{h}
&= u_2 \lim_{h \to 0} \frac{f(x + h u_2 e_2) - f(x)}{u_2 h} \\
&= u_2 \lim_{g \to 0} \frac{f(x + g e_2) - f(x)}{g} \qquad (\text{where } g = u_2 h) \\
&= u_2 \frac{\partial f}{\partial x_2}(x)
\end{aligned}
$$

**Step 3 — evaluate the first limit** (unless $u_1 = 0$):

$$
\begin{aligned}
\lim_{h \to 0} \frac{f(x + h \cdot u) - f(x + h u_2 e_2)}{h}
&= u_1 \lim_{h \to 0} \frac{f(x + h u_2 e_2 + h u_1 e_1) - f(x + h u_2 e_2)}{u_1 h} \\
&= u_1 \lim_{g \to 0} \frac{f\!\left(x + \frac{g}{u_1} e_2 + g e_1\right) - f\!\left(x + \frac{g}{u_1} e_2\right)}{g} \qquad (\text{where } g = u_1 h) \\
&= u_1 \lim_{g \to 0} \frac{\partial f}{\partial x_1}\!\left(x + \frac{g}{u_1} e_2\right) \;=\; u_1 \frac{\partial f}{\partial x_1}(x)
\end{aligned}
$$

**Conclusion:**

$$\mathrm{D}_u f(x) = u_1 \frac{\partial f}{\partial x_1}(x) + u_2 \frac{\partial f}{\partial x_2}(x) \qquad Q.E.D$$

This can be generalized to higher dimension ($d > 2$) and expressed as:

$$\mathrm{D}_u f(x) \;=\; u^\top \nabla f(x)$$

## Steepest Ascent and Descent

Given $\mathrm{D}_u f(x) = u^\top \nabla f(x)$ — **which direction $u$ minimizes/maximizes $\mathrm{D}_u f(x)$ at a given point $x$?**

- Recall that the **Cauchy-Schwartz inequality** states that for any $u, v \in \mathbb{R}^d$,
  $$|u^\top v| \le \|u\|_2 \cdot \|v\|_2$$
  with equality if and only if $u = \gamma \cdot v$ for some $\gamma \in \mathbb{R}$.
- So, the steepest change $|\mathrm{D}_u f(x)| = |u^\top \nabla f(x)|$ is obtained by selecting the direction of the gradient: $u = \gamma \cdot \nabla f(x)$.
- Maximum **upward** steepness is achieved in direction
  $$u = \frac{\nabla f(x)}{\|\nabla f(x)\|_2}$$
- Maximum **downward** steepness is achieved in direction
  $$u = -\frac{\nabla f(x)}{\|\nabla f(x)\|_2}$$

Summary (illustrated on a 3-D mountain surface and its contour map, with $\nabla f(x)$ drawn at a point):

- **Steepest ascent** $\Leftrightarrow$ direction of gradient.
- **Steepest descent** $\Leftrightarrow$ opposite to gradient.
- **No ascent/descent** $\Leftrightarrow$ $\perp$ to gradient (moving along a contour line).

*Figures: three variants of the same mountain-surface + contour-map picture; the red arrow is $\nabla f(x)$ and the dashed arrow shows a movement direction — aligned with the gradient (ascent), opposite it (descent), or perpendicular to it (no change in $f$). Interactive demo: https://mathinsight.org/applet/directional_derivative_mountain*

## Gradient Descent

**Gradient descent** is a general iterative process for finding a minimizer of function $f:\mathbb{R}^d \to \mathbb{R}$:

1. Set $t = 0$. Start with an initial "guess" $x^{(0)} \in \mathfrak{D}$.
2. Compute the gradient $\nabla f$ at $x^{(t)}$.
3. Step in **opposite direction of gradient**:
   $$x^{(t+1)} \leftarrow x^{(t)} - \eta \nabla f\!\left(x^{(t)}\right)$$
4. If not converged, then $t \leftarrow t + 1$ and go to (2).

*Figure: a multi-valley 3-D surface with its contour map projected underneath and the current GD point marked — the landscape on which GD iterates.*

**Notes:**

- The updates are **simultaneous in all $d$ directions** (recall that $x \in \mathbb{R}^d$).
- **Convergence check:** when $\left| f\!\left(x^{(t)}\right) - f\!\left(x^{(t+1)}\right) \right|$ or $\left\| \nabla f\!\left(x^{(t)}\right) \right\|$ are below a pre-defined threshold.
- The starting point $x^{(0)}$ and the learning rate $\eta$ may affect convergence.

**The learning rate:**

- If $\eta$ is small, convergence might require many iterations.
- If $\eta$ is large, the process might not converge.
- We can implement a **learning schedule** where the **learning rate** $\eta$ decreases with $t$.

## Closed-form Minimization

For some multi-dimensional functions $f:\mathbb{R}^d \to \mathbb{R}$ we might be able to **analytically** find minimizers $\operatorname{argmin}_{\mathfrak{D}} f(x)$.

- For a general differentiable $f:\mathbb{R}^d \to \mathbb{R}$, we have
  $$x^* \in \operatorname{argmin}_{\mathfrak{D}} f(x) \;\Rightarrow\; \nabla f(x^*) = 0 \qquad \text{(why is this?)}$$
- So, minimizers are contained in the set $\{ x : \nabla f(x) = 0 \}$ (other than maybe the boundaries of the domain $\mathfrak{D}$).
- Note that
  $$\nabla f(x) = 0 \;\Leftrightarrow\; \frac{\partial f}{\partial x_j}(x) = 0 \;\; \forall j = 1 \ldots d$$
- If the set $\{ x : \nabla f(x) = 0 \}$ can be analytically computed, we can enumerate its members and test if they are minimizers (or local maxima or a saddle point), e.g., by taking second derivatives.

## Convex Optimization

- Many learning algorithms minimize a **loss function** that measures how well the model fits the training data.
- In some cases, this loss function is **convex**. A convex function has the property that **every local minimum is also a global minimum**.
- When GD is applied to a convex function, it converges to the global minimum regardless of the starting point $x^{(0)}$ (if the learning rate $\eta$ is sufficiently small).
- Sometimes the minimum can be found **analytically** by solving equations obtained from setting derivatives to zero.
- But even in those cases it might be simpler and more efficient to find the minimum using GD.

*Figure: a convex bowl-shaped 3-D surface with a gradient-descent path from a starting point down to the single global minimum.*

---

# Regression (1)

> Source: `ML01_Regression1.pdf` — CS3141: Machine Learning from Data (2025), Prof. Ilan Gronau & Dr. Alon Kipnis (slides credit: Hastie and Tibshirani, *Statistical Learning*).

**Lecture topics:**
- Regression by K Nearest Neighbors (K-NN)
- Linear Regression
- Least Squares

---

## Simple (Single-Feature) Regression

**House pricing example:**
- We are interested in the **price** of a house as a function of its **size**.
- We want to **learn** a function from the size of the house $X$ (feature) to the price $Y$ (label).
- **Training data:** $D = \{(x_i, y_i)\}_{i=1}^{n}$
  - Ten **instances** ($n = 10$)
  - One **feature** (size) ($p = 1$), $x_i \in \mathbb{R}$
  - Real-valued **label** (price), $y_i \in \mathbb{R}$

| Size [square feet] (X) | Price [$1000s] (Y) |
|---|---|
| 1400 | 245 |
| 1600 | 312 |
| 1700 | 279 |
| 1875 | 308 |
| 1100 | 199 |
| 1550 | 219 |
| 2350 | 405 |
| 2450 | 324 |
| 1425 | 319 |
| 1700 | 255 |

*Figure: scatter plot of the 10 training points (X = square feet, Y = price in $1000s), showing a roughly increasing trend of price with size.*

---

## One-Dimensional Regression

**Prediction challenge:** Given house of size $x$, estimate its price $\hat{y} = \hat{y}(x)$.

*Figure: the scatter plot with a vertical dotted line at a new query size $x$ and an unknown $\hat{y} = ?$ to be predicted.*

### Approach 1: Database Matching
- If there is a house in our training dataset with the given size ($x$), output its price.
- If there are several houses in our training dataset with the given size ($x$), output their average price.

### Approach 1': Nearest Neighbor
- Output the price of the house in the training dataset with nearest size to given size ($x$).

*Figure: the query line at $x$ snaps to the single closest training point, whose price is returned as $\hat{y}$.*

### Approach 1'': K Nearest Neighbors (K-NN)
- Output the average price for the $k$ houses in the training dataset with sizes nearest to given size ($x$).
- $k$ is a **hyperparameter** of the K-NN algorithm.

*Figure: with $k = 4$, the 4 training points nearest to $x$ are boxed and their average price gives $\hat{y}$.*

---

## K-Nearest Neighbors

**K-nearest neighbor (K-NN) prediction:**
1. Identify the $k$ instances in the training set closest to $x$: $N_k(x)$.
2. Compute the K-NN prediction, $\hat{y}$, for the label of $x$:

$$\hat{y} = \frac{1}{k} \sum_{i \,:\, x_i \in N_k(x)} y_i$$

**Advantages of K-NN:**
- Does not require any explicit **model assumptions**.
- K-NN can also be used for **classification tasks** (select the majority class), which we will see later in the semester.
- Can control the quality of the prediction by **tuning hyperparameter $k$**:
  - Small $k$ → lower error on training samples, but less smooth.
  - Large $k$ → higher error on training samples, but more smooth (better generalization).
- [Next week: a general approach for tuning hyperparameters.]

**Limitations of K-NN:**
- With multiple features, appropriate **feature scaling** is required, because the set $N_k(x)$ depends on the scale of each feature.
- The model is **inefficient**: it requires to **memorize the entire training set** using some data structure that allows efficient extraction of $N_k(x)$.

---

## Approach 2: Curve Fitting

- **Training:** Find a function $f_{\theta^*}$ that **best fits** the training dataset out of a parameterized **family** of functions $F = \{f_\theta(x)\}_{\theta \in \Theta}$.
- **Prediction:** Given some $x$, output $\hat{y} = f_{\theta^*}(x)$.

The question is which family of functions $F$ to use.

*Figure: a smooth (wiggly) red curve fitted through the house-price scatter; the prediction $\hat{y}$ is read off the curve at the query $x$.*

---

## One-Dimensional Linear Regression

**Linear regression** (with one feature):
- Uses the curve fitting approach with the family of **linear functions**:

$$F = \{f_\theta(x)\}_{\theta \in \Theta} = \{w_0 + w_1 x\}_{(w_0, w_1) \in \mathbb{R}^2}$$

- The family of linear functions is parameterized by vectors $w \in \mathbb{R}^2$.
- How do we find the linear function that best fits the data?
- Before discussing this, we define the general multi-dimensional case.

*Figure: a straight red line fitted through the house-price scatter plot.*

---

## Linear Regression (General)

Linear regression learns a **linear relationship** between the features, $x \in \mathbb{R}^p$, and the label (or response), $y \in \mathbb{R}$.

*Figure: 3D plot of a fitted plane over two features $X_1, X_2$ with data points scattered around it — the linear model in $p = 2$.*

- Despite the over-simplicity of the linearity assumption, linear regression is extremely useful for **two main reasons**:
  - It has a relatively **simple solution** (we see next week).
  - The learned **parameters (weights)** provide useful information on the **influence of each feature** on the label / response.

> "Essentially, all models are wrong, but some are useful" — George Box

### Example 1: Predicting house prices by relevant house features
- **Label / response** $y \in \mathbb{R}$: house price (USD).
- **Features** $x \in \mathbb{R}^6$:
  - $x_1$: Size (square feet)
  - $x_2$: Number of bedrooms
  - $x_3$: Number of bathrooms
  - $x_4$: Year built (e.g., 1993)
  - $x_5$: Neighborhood crime rate (reported incidents per week)
  - $x_6$: Distance to RUNI (km)

$$y \approx f_w(x) = w_0 + w_1 x_1 + w_2 x_2 + w_3 x_3 + w_4 x_4 + w_5 x_5 + w_6 x_6$$

- We wish to learn model parameters $w = (w_0, w_1, \dots, w_6) \in \mathbb{R}^7$ that provide a good approximation for observed instances of houses.

### Example 2: Predicting sales by advertising strategy
- **Label / response** $y \in \mathbb{R}$: total sales of a given product (in USD).
- **Features** $x \in \mathbb{R}^3$:
  - $x_1$: Number of ads on TV (per month)
  - $x_2$: Number of ads on the radio (per month)
  - $x_3$: Number of ads on the internet (per month)

$$y \approx f_w(x) = w_0 + w_1 x_1 + w_2 x_2 + w_3 x_3$$

- We wish to learn model parameters $w = (w_0, w_1, w_2, w_3) \in \mathbb{R}^4$ that provide a good approximation for observed sales data.

*Figure: three scatter plots of Total sales vs. TV / Radio / Internet ads, each with a fitted line — TV shows the strongest linear trend, Internet the weakest.*

### Example 3: Predicting prostate specific antigen levels
Predicting the **log-levels of prostate specific antigen (lpsa)** as a function of **seven common** medical measurements:
- **Label / response** $y \in \mathbb{R}$: log-levels of prostate specific antigen (lpsa).
- **Features** $x \in \mathbb{R}^7$:
  - $x_1$: Weight (kg)
  - $x_2$: Age (years)
  - ... (also: lcavol, lbph, svi, lcp, gleason)

$$y \approx f_w(x) = w_0 + w_1 x_1 + w_2 x_2 + w_3 x_3 + w_4 x_4 + w_5 x_5 + w_6 x_6 + w_7 x_7$$

- We wish to learn model parameters $w = (w_0, w_1, \dots, w_7) \in \mathbb{R}^8$ that provide a good approximation for observed lpsa values.

*Figure: a row of scatter plots of lpsa against each of the seven features (weight, age, lcavol, lbph, svi, lcp, gleason), showing varying degrees of association.*

---

## Linear Regression – Notations

- Label / response $y \in \mathbb{R}$.
- Feature vector $x \in \mathbb{R}^p$.
- Model parameters ($\theta$): $w = (w_0, w_1, \dots, w_p) \in \mathbb{R}^{p+1}$.
- **Linear model:**

$$y \approx f_w(x) = w_0 + w_1 x_1 + \dots + w_p x_p = w_0 + \sum_{j=1}^{p} w_j x_j$$

- We wish to fit the linear model to $n$ training samples:

$$D = \left\{ (x^{(i)}, y_i) \right\}_{i=1}^{n} \quad \text{where } x^{(i)} \in \mathbb{R}^p,\ y_i \in \mathbb{R}$$

- To simplify notation, we add a **0th feature** to every sample ($x_0^{(i)} = 1$), associated with the coefficient of the **bias (or intercept) parameter** $w_0$.
- The model prediction of a training sample can then be expressed as:

$$f_w\!\left(x^{(i)}\right) = \sum_{j=0}^{p} w_j\, x_j^{(i)} = \left\langle x^{(i)}, \theta \right\rangle = \theta^\top x^{(i)}$$

---

## Linear Regression – Geometry

- **Linear model:**

$$y \approx f_w(x) = w_0 + \sum_{j=1}^{p} w_j x_j = w^\top x \qquad (\text{with added bias term } x_0 = 1)$$

- Each parameter vector $w \in \mathbb{R}^{p+1}$ represents a **hyperplane** in $\mathbb{R}^{p+1}$.
- Examples:
  - $p = 1$: a fitted **line** in the $(X, Y)$ plane.
  - $p = 2$: a fitted **plane** in $(X_1, X_2, Y)$ space.

*Figure: side-by-side plots — a fitted line through 2D points ($p=1$) and a fitted plane through 3D points ($p=2$).*

- The **prediction error** of a sample $(x^{(i)}, y^{(i)})$ is the difference:

$$f_w\!\left(x^{(i)}\right) - y^{(i)} = w^\top x^{(i)} - y^{(i)}$$

*Figure: the same line/plane plots with vertical segments from each data point to the fitted line/plane — these vertical distances are the prediction errors.*

---

## The Squared Error Loss

- Linear model: $y \approx f_w(x) = w_0 + \sum_{j=1}^{p} w_j x_j = \theta^\top X$ (with added bias term $x_0 = 1$).
- Each parameter vector $w \in \mathbb{R}^{p+1}$ represents a hyperplane in $\mathbb{R}^{p+1}$.
- The prediction error of a sample $(x^{(i)}, y^{(i)})$ is the difference $f_w(x^{(i)}) - y^{(i)} = w^\top x^{(i)} - y^{(i)}$.
- The **squared error loss** on the training data is defined as the **sum of squares of prediction errors**:

$$J(w; D) := \sum_{i=1}^{n} \left( f_w\!\left(x^{(i)}\right) - y_i \right)^2 = \sum_{i=1}^{n} \left( w^\top x^{(i)} - y_i \right)^2$$

- The loss function maps each $w \in \mathbb{R}^{p+1}$ to a single value $J(\theta; D) \in \mathbb{R}$ representing the loss of the model represented by $w$ on the **entire training dataset**.

---

## Least Squares Linear Regression

- The squared error loss on the training data $D = \{(x^{(i)}, y_i)\}_{i=1}^{n}$:

$$J(w; D) := \sum_{i=1}^{n} \left( f_w\!\left(x^{(i)}\right) - y_i \right)^2 = \sum_{i=1}^{n} \left( w^\top x^{(i)} - y_i \right)^2$$

- Linear regression that **minimizes the squared error loss** is called **least squares linear regression**, and is the standard form of linear regression (other variants exist):

$$w^* = \operatorname{argmin}_{w \in \mathbb{R}^{p+1}} J(w; D)$$

- Note that $J(w; D)$ is a $(p+1)$-dimensional function: $J : \mathbb{R}^{p+1} \to \mathbb{R}$.
- Next, we see general approaches for minimizing multi-dimensional functions (analytically or via search).
- Next week we will see how to apply these optimization approaches to least squares linear regression.

---

## Lecture 1 Summary

- In Machine Learning, we use training data $D = \{(x^{(i)}, y_i)\}_{i=1}^{n}$ to produce a program (model), $f$, that generates a prediction of the label ($y$) from a feature vector ($x$): $y \approx f(x)$.
- In **regression**, the feature vector $x$ and the label $y$ are real: $x \in \mathbb{R}^p$, $y \in \mathbb{R}$.
- In **linear regression**, the prediction function is linear: $y \approx f_w(x) = w^\top x$.
- The standard approach for fitting a linear function to data is to **minimize** the *squared error loss* (**least squares linear regression**):

$$J(w; D) := \sum_{i=1}^{n} \left( f_w\!\left(x^{(i)}\right) - y_i \right)^2 = \sum_{i=1}^{n} \left( w^\top x^{(i)} - y_i \right)^2$$

- We saw general approaches for minimizing multi-dimensional functions: **gradient descent** + **analytic minimalization**.
- **Next week** we see how to apply these approaches to minimize the squared error loss.
