# ML13 — PCA & LDA, Course Recap

> Merged file — contains the following decks in order: `ML13a_PCA_LDA` `ML13b_Course_Recap`

---

# Linear Dimensionality Reduction (PCA & LDA)

*Study notes faithfully condensed from the course slide deck `ML13a_PCA_LDA.pdf` (CS3141: Machine Learning from Data, 2026). Covers Principal Component Analysis (PCA) and Linear Discriminant Analysis (LDA).*

## Overview

- Overview of Principal Component Analysis (PCA)
- Computing Principal Components (PCs)
- Proportion of Variance Explained (PVA)
- PCA in Practice
- Linear Discriminant Analysis (LDA)

## Unsupervised Learning

- In **unsupervised learning**, the data consists of feature vectors $x = (x_1 \dots x_p)$ **without labels** ($y$).
- We are **not** interested in prediction.
- Our goal is to find **interesting structure or patterns** in the data.
- Common tasks in unsupervised learning:
  - Fitting distributions
  - Clustering / grouping of samples
  - **Dimensionality reduction / Visualization**

*Training data is an $n \times p$ matrix: $n$ instances/samples (rows), $p$ features (columns), each sample denoted $x^{(i)}$.*

## Principal Component Analysis (PCA)

- PCA is a **geometric approach** to *dimensionality reduction* and data representation.
- PCA applies a **linear transformation** to the data to new axes, called *principal components (PCs)*, such that:
  - PCs are **orthogonal** to each other (mutually uncorrelated)
  - PCs **maximize variance** (spread) of the projected data

*Example in 2D: original features $X_1, X_2$ are correlated (data forms a diagonal cloud). After PCA, the transformed features $Z_1, Z_2$ are uncorrelated, with $Z_1$ carrying the maximum variance (data cloud is spread along the horizontal $Z_1$ axis).*

### Why PCA is useful

- PCA finds a **sequence of linear combinations** of the features that have **maximum variance** and are **mutually uncorrelated**.
- PCA is useful for a variety of things:
  - **Revealing** dominant patterns or trends in high-dimensional data
  - **Visualization** of high-dimensional datasets in 2D (or 3D)
  - **Dimensionality Reduction:**
    - Data compression via projection onto the top $k$ components that convey most of the variance
    - Simplifying classifiers and avoiding overfitting (few features)
    - Improving numerical stability
  - **Denoising data:** high-variance components represent the main signal and low-variance components represent noise

### PCA Example — Genes Mirror Geography within Europe

*[Novembre et al. 2008]*

- Data:
  - Samples: $n = 3{,}000$ European individuals with known recent descent lineages
  - Features: genotypes at $d \approx 500{,}000$ sites in the human genome
- The figure shows the projection of the $n \times d$ data matrix onto the **first two PCs**.
- This projection reveals alignment with the geographical map of Europe.

*Figure: the 2D scatter of individuals colored by country, when plotted on PC1 vs PC2, reproduces the geographic layout of Europe — nearby countries land near each other.*

## Computing Principal Components (PCs)

### Data Centering

- Data $D = \{x^{(i)}\}_{i=1}^{n}$, $x^{(i)} \in \mathbb{R}^d$.
- Since we focus on **data variance**, we first **"center"** the data to ensure
$$\sum_{i=1}^{n} x^{(i)} = 0 \in \mathbb{R}^d$$
- If the "raw" dataset is $D_{raw} = \{x_{raw}^{(i)}\}_{i=1}^{n}$, then centering is achieved by the simple transformation:
$$\bar{x}_{raw} = \frac{1}{n}\sum_{i=1}^{n} x_{raw}^{(i)} \quad ; \quad x^{(i)} \leftarrow x_{raw}^{(i)} - \bar{x}_{raw}$$

*Figure: the raw data cloud $D_{raw}$ centered at $\bar{x}_{raw}$ is shifted so the centered cloud $D$ has its mean $\bar{x}$ at the origin.*

### The 1st Principal Component (PC)

- Centered data $D = \{x^{(i)}\}_{i=1}^{n}$, $x^{(i)} \in \mathbb{R}^d$ s.t. $\bar{x} = 0$.
- We represent $D$ using the matrix $X = [X_1 | \dots | X_d] \in \mathbb{R}^{n \times d}$ (where $X_{ij} = x_j^{(i)}$).
- We consider **normalized** linear combinations of $X_1, \dots, X_d$ represented by a vector of coefficients $\phi_1 \in \mathbb{R}^d$ s.t. $\|\phi_1\| = 1$.
- The result of this linear combination is $Z_1 \in \mathbb{R}^n$:
$$Z_1 = \phi_{11}X_1 + \phi_{12}X_2 + \cdots + \phi_{1d}X_d = \{\phi_1^\top x^{(i)}\}_{i=1}^{n}$$
- This defines a **projection** of the $n$ samples in $\mathbb{R}^d$ onto $\mathbb{R}$.
- Out of all normalized linear combinations, we wish to find one that **maximizes the transformed sum-of-squares (sample variance)**:
$$\sum_{i=1}^{n} Z_{1i}^2 = \sum_{i=1}^{n}\left(\phi_1^\top x^{(i)}\right)^2$$
- The vector $\phi_1$ that solves this is called the **1st PC loading vector**; the corresponding $Z_1$ is the **1st PC**.

#### Optimization problem for the 1st PC

- The **1st PC loading vector** $\phi_1 \in \mathbb{R}^d$ solves the constrained optimization problem:
$$\phi_1 = \operatorname*{argmax}_{\phi \in \mathbb{R}^d} \sum_{i=1}^{n}\left(\phi^\top x^{(i)}\right)^2 \quad \text{s.t.} \quad \|\phi\| = 1$$
- The **1st PC** is $Z_1 = \{\phi_1^\top x^{(i)}\}_{i=1}^{n} \in \mathbb{R}^n$.

*Geometric interpretation (for $d = 2$): $\phi_1 = (\phi_{11}, \phi_{12})$ is a unit vector defining a line through the origin; each sample $x^{(i)} = (X_{1i}, X_{2i})$ projects onto that line, giving the scalar $Z_{1i} = \phi_1^\top x^{(i)}$ (its signed distance along the line).*

- **By maximizing the variance, we minimize the mean squared Euclidean distance** of the samples from the line represented by $\phi_1$.

#### Analytic solution (eigenvector)

- This optimization can be solved **analytically** by finding the **eigenvector** $\phi_1$ of the $d \times d$ sample covariance matrix
$$\hat{\Sigma} = \frac{1}{n} X^\top X$$
that corresponds to its **largest eigenvalue** $\lambda_1$.
- The eigenvalue $\lambda_1$ is the **sum-of-squares** of $Z_1$:
$$\lambda_1 = \sum_{i=1}^{n} Z_{1i}^2 = \sum_{i=1}^{n}\left(\phi_1^\top x^{(i)}\right)^2$$

### The 2nd PC

- Centered data: $X = [X_1 | \dots | X_d] \in \mathbb{R}^{n \times d}$ s.t. $\sum_{i=1}^{n} X_{ji} = 0 \; \forall j = 1 \dots d$.
- The **first PC** of $X$ is a normalized linear combination of $X_1, \dots, X_d$ with **maximum sum-of-squares**.
- The **second PC** of $X$ is a normalized linear combination of $X_1, \dots, X_d$ with **maximum variance among those that are uncorrelated with $Z_1$**:
$$Z_2 = \phi_{21}X_1 + \phi_{22}X_2 + \cdots + \phi_{2d}X_d = X\phi_2 \in \mathbb{R}^n$$
- The **2nd PC loading vector** $\phi_2 \in \mathbb{R}^d$ solves:
$$\phi_2 = \operatorname*{argmax}_{\phi \in \mathbb{R}^d} \sum_{i=1}^{n}\left(\phi^\top x^{(i)}\right)^2 \quad \text{s.t.} \quad \|\phi\| = 1 \;\; \text{and} \;\; \phi^\top \phi_1 = 0$$
- Requiring $\phi_2$ and $\phi_1$ to be **orthogonal** ensures that $Z_2$ and $Z_1$ are **uncorrelated**.

### The 1st and 2nd PCs

- 1st PC loading vector solves: $\phi_1 = \operatorname*{argmax}_{\phi} \sum_{i=1}^{n}(\phi^\top x^{(i)})^2$ s.t. $\|\phi\| = 1$.
- 2nd PC loading vector solves: $\phi_2 = \operatorname*{argmax}_{\phi} \sum_{i=1}^{n}(\phi^\top x^{(i)})^2$ s.t. $\|\phi\| = 1$ and $\phi^\top \phi_1 = 0$.
- $\phi_1$ and $\phi_2$ define a **plane in $\mathbb{R}^d$** that is **closest to the $n$ samples** (minimizes the mean squared Euclidean distance).

*Figure: 3D data points fit a best-fitting plane spanned by $\phi_1$ and $\phi_2$; re-plotting the data in principal-component space $(Z_1, Z_2)$ flattens the cloud onto that plane.*

### Optimizing the $j$-th PC

- The **$j$-th PC loading vector** $\phi_j \in \mathbb{R}^d$ solves:
$$\phi_j = \operatorname*{argmax}_{\phi \in \mathbb{R}^d} \sum_{i=1}^{n}\left(\phi^\top x^{(i)}\right)^2 \quad \text{s.t.} \quad \|\phi\| = 1 \;\; \text{and} \;\; \phi^\top \phi_l = 0, \; \forall l = 1 \dots j-1$$
- Solved **analytically** by finding the eigenvector $\phi_j$ of the $d \times d$ sample covariance matrix $\hat{\Sigma} = \frac{1}{n}X^\top X$ corresponding to its **$j$-th largest eigenvalue** $\lambda_j$.
- The eigenvalue $\lambda_j$ is the variance of $Z_j = \{\phi_j^\top x^{(i)}\}_{i=1}^{n}$:
$$\lambda_j = \sum_{i=1}^{n} Z_{ji}^2 = \sum_{i=1}^{n}\left(\phi_j^\top x^{(i)}\right)^2$$
- The number of PCs $\le \min(n-1, d)$.
- The first $k$ PCs define a $k$-dimensional hyperplane in $\mathbb{R}^d$ that is closest to the $n$ samples (minimizes the mean squared Euclidean distance).

### PCA Algorithm

*(assume that $n > d$)*

1. **Center the data** (subtract the mean):
$$X = X_{raw} - \bar{X}_{raw} \in \mathbb{R}^{n \times d}$$
2. **Compute sample covariance matrix:**
$$\hat{\Sigma} = \frac{1}{n} X^\top X \in \mathbb{R}^{d \times d}$$
3. **Compute eigenvectors:**
$$\hat{\Sigma} = \Phi \, \operatorname{diag}[\lambda_1, \dots, \lambda_d] \, \Phi^\top$$
where $\Phi = [\phi_1 | \dots | \phi_d] \in \mathbb{R}^{d \times d}$, $\Phi^\top \Phi = I_d$, and $\lambda_1 \ge \lambda_2 \ge \cdots \ge \lambda_d$.
4. **Project centered data onto eigenvectors:**
$$Z = X\Phi \in \mathbb{R}^{n \times d} \qquad (Z_j = X\phi_j \in \mathbb{R}^n)$$

**Illustration for $d = 2$:**

- Centering: $x^{(i)} = x_{raw}^{(i)} - \bar{x}_{raw}$.
- Covariance matrix entries:
$$\hat{\Sigma} = \begin{bmatrix} \hat{\Sigma}_{11} & \hat{\Sigma}_{21} \\ \hat{\Sigma}_{12} & \hat{\Sigma}_{22} \end{bmatrix}, \qquad \hat{\Sigma}_{jl} = \frac{1}{n} X_j^\top X_l = \frac{1}{n}\sum_{i=1}^{n} x_j^{(i)} x_l^{(i)}$$
- Eigendecomposition:
$$\hat{\Sigma} = \begin{bmatrix} \phi_{11} & \phi_{21} \\ \phi_{12} & \phi_{22} \end{bmatrix} \begin{pmatrix} \lambda_1 & 0 \\ 0 & \lambda_2 \end{pmatrix} \begin{bmatrix} \phi_{11} & \phi_{12} \\ \phi_{21} & \phi_{22} \end{bmatrix}$$
  - **normalization:** $\phi_{11}^2 + \phi_{12}^2 = \phi_{21}^2 + \phi_{22}^2 = 1$
  - **orthogonality:** $\phi_{11}\phi_{21} + \phi_{12}\phi_{22} = 0$
  - **sort eigenvalues:** $\lambda_1 \ge \lambda_2$
- **Fact:** the diagonalizing matrix of a covariance matrix is an **orthogonal** matrix (its inverse is its transpose).

*Figure (pipeline for $d=2$): raw cloud $X$ centered around $\bar{x}$ → centered cloud $X_c$ → eigenvectors drawn as axes scaled by $\sqrt{\lambda_1}\,\phi_1$ (long axis) and $\sqrt{\lambda_2}\,\phi_2$ (short axis) → rotated cloud in $(Z_1, Z_2)$ coordinates, spread mainly along $Z_1$.*

## Proportion of Variance Explained (PVA)

### Total Sum-of-Squares Preservation

- The total sum-of-squares in the (centered) data satisfies:
$$\text{TSS} = \sum_{i=1}^{n} \|x_i - \bar{x}\|^2 = \sum_{i=1}^{n}\sum_{j=1}^{d} x_{ij}^2 = \sum_{j=1}^{d}\sum_{i=1}^{n} x_{ij}^2 =: \sum_{j=1}^{d} \text{SS}[X_j]$$
- This is exactly $\text{TSS}(D)$, as seen in K-means.
- **TSS is preserved** after transforming the data (by rotation) to the principal component axes:
$$\text{TSS}(D) = \sum_{j=1}^{d} \text{SS}[X_j] = \sum_{j=1}^{d} \text{SS}[Z_j]$$
- The SS explained by the $j$-th PC is:
$$\text{SS}[Z_j] = \sum_{i=1}^{n} z_{ji}^2 = n\,\lambda_j$$
- So total SS preservation implies:
$$\text{TSS}(D) = n \sum_{j=1}^{d} \lambda_j$$

### Proportion Variance Explained (PVA / PVE)

- Total SS preservation:
$$\text{TSS}(D) = \sum_{j=1}^{d} \text{SS}[X_j] = \sum_{j=1}^{d} \text{SS}[Z_j] = n\sum_{j=1}^{d}\lambda_j$$
- The **proportion variance explained (PVE)** of the $j$-th PC is:
$$\frac{\text{SS}[Z_j]}{\text{TSS}(D)} = \frac{\lambda_j}{\sum_{l=1}^{p}\lambda_l}$$
- The PVE plot is sometimes called a **"scree plot"** (תרשים אבני סחף) due to its shape.
- The PVEs sum to one and are sometimes displayed in **cumulative** form.

*Figure: the scree plot of PVE vs PC number drops sharply and levels off; the cumulative plot rises quickly (e.g., first 2 PCs ≈ 80%, then 88.1%, 90.8%, 93.5%, 95.9%, 98.0%, 100%) — most variance is captured by the first few PCs.*

### PVA and Dimensionality Reduction

- In many applications, we keep the **top $k$ PCs**:
$$\tilde{Z} = [Z_1 | Z_2 | \dots | Z_k] \in \mathbb{R}^{n \times k}$$
- These top $k$ PCs are selected so that together they have a **high cumulative PVA**.
- We may select $k$ at the **"elbow"** of the scree plot (the early PCs before the elbow are *important*; those after are *disposable*).
- We **can't** finetune $k$ using a validation set (because PCA is unsupervised — there is no label/loss to validate against).

## PCA in Practice

### PCA Example 1 — Principal Faces

- Data: $n$ grayscale images of faces, each size $50 \times 37$.
- After vectorization: $x^{(i)} \in \mathbb{R}^d$ where $d = 50 \times 37 = 1850$.
- We apply PCA to the centered data $\{x^{(i)} - \bar{x}\}_{i=1}^{n}$ to obtain the PC loading matrix:
$$\Phi = [\phi_1 | \dots | \phi_{1850}] \in \mathbb{R}^{d \times d}$$
- Data samples after centering and rotating to the PC axes:
$$z^{(i)} = \Phi^\top(x^{(i)} - \bar{x})$$
- Each sample is a **linear combination of PC loading vectors**:
$$x^{(i)} = \bar{x} + \Phi z^{(i)} = \bar{x} + \sum_{j=1}^{d} z_j^{(i)}\phi_j = \bar{x} + z_1^{(i)}\phi_1 + z_2^{(i)}\phi_2 + z_3^{(i)}\phi_3 + \cdots$$

*Figures: $\bar{x}$ is an average "ghost" face; the top nine PC loading vectors $\phi_1 \dots \phi_9$ shown as $50 \times 37$ images ("eigenfaces") capture increasingly fine facial variation; a face is reconstructed by adding weighted eigenfaces (example coefficients $-1.37, -2.65, -0.072, \dots$).*

#### How many PCs do we need?

- We can approximate images using a linear combination of the loading vectors of the **top $k$ PCs**:
$$x^{(i)} \approx \bar{x} + \sum_{j=1}^{k} z_j^{(i)}\phi_j$$
- **95% of the variance** is explained by the top $k = 170$ PCs.
- This lets us represent an image using $k = 170$ features $(z_1^{(i)} \dots z_k^{(i)})$ instead of the $d = 50 \times 37 = 1850$ original features.
- For many applications (like face recognition), this approximation is good enough.

*Figures: PVA-of-$j$-th-PC curve decays very fast (near-zero after the first few dozen PCs). Reconstruction example: original vs. reconstruction with $k = 170$ (nearly identical) vs. with $k = 10$ (blurry) vs. with 1 PC (only a faint average face).*

### PCA Example 2 — Genetic Map of Europe

*[Novembre et al. 2008]* — same study as the earlier PCA example: $n = 3{,}000$ European individuals, $d \approx 500{,}000$ genotype sites; projecting the $n \times d$ matrix onto the first two PCs recovers the geographical map of Europe.

### When to apply PCA / Limitations

**When should we apply PCA?**
- Original features are **correlated**
- To reduce dimensions for **compression / de-noising**
- To **visualize** data in 2D/3D
- As **pre-processing before other ML tasks** (e.g., classification or clustering) to de-noise the data and/or reduce overfitting

**Limitations of PCA:**
- We **lose semantics** of the original features
- May **discard useful (small-variance) components**
- **Only finds linear structure**

### PCA Only Finds Linear Structure

- **PCA on genetic data:** there is a lot of "linear structure" — the main classes of interest are **well separated** when projected onto the first two PCs *(Novembre et al. 2008)*.
- **PCA of MNIST data:** classes of interest (digits) are **not separated well** when projected onto the first two PCs — the digit clusters heavily overlap in PC1–PC2 space, because the class structure is nonlinear.

## Linear Discriminant Analysis (LDA)

### Explained Variance in Labeled Data

- The 1st PC $\phi_1$ **maximizes** the post-projection **total variance (sum-of-squares)**:
$$\text{TSS}(\phi) := \sum_{i=1}^{n}\left(\phi^\top(x^{(i)} - \mu)\right)^2 \quad ; \quad \mu = \bar{x} = \frac{1}{n}\sum_{i=1}^{n} x^{(i)}$$
- Now assume we have **labeled data** in which each sample $x^{(i)}$ has a label $y_i \in \{1 \dots k\}$.
- The total post-projection sum-of-squares can be **split into within- and between-class sum-of-squares**:
$$\text{TSS}(\phi) = \text{WCSS}(\phi) + \text{BCSS}(\phi)$$
$$\text{WCSS}(\phi) := \sum_{j=1}^{k}\sum_{i \in C_j}\left(\phi^\top(x^{(i)} - \mu_j)\right)^2 \quad ; \quad \text{BCSS}(\phi) := \sum_{j=1}^{k} |C_j|\left(\phi^\top(\mu_j - \mu)\right)^2$$
$$C_j = \{i \mid y_i = j\} \quad ; \quad \mu_j = \frac{1}{|C_j|}\sum_{i \in C_j} x^{(i)}$$

where $\text{WCSS}$ = within-class sum-of-squares (spread of each class around its own mean $\mu_j$) and $\text{BCSS}$ = between-class sum-of-squares (spread of class means $\mu_j$ around the global mean $\mu$, weighted by class size $|C_j|$).

### Fisher's Linear Discriminant

- In this labeled scenario, we might wish to find a linear combination $\phi$ that **maximizes Fisher's linear discriminant criterion**, defined as the ratio:
$$\frac{\text{BCSS}(\phi)}{\text{WCSS}(\phi)}$$
- This maximizes between-class spread while minimizing within-class spread — i.e., finds the projection direction $\phi$ along which the classes are best separated.
- *(This was the main topic of Ronald Aylmer Fisher's 1936 paper — "The use of multiple measurements in taxonomic problems" — on the Iris dataset.)*

*Figure: two classes (red circles, blue squares) projected onto a direction $\phi$; a good $\phi$ makes the two projected 1D densities (bumps at the bottom) well separated, with large gap between class means and small within-class spread.*

### The $j$-th Linear Discriminant

- The **$j$-th linear discriminant** is the linear combination $\tilde{\phi}_j$ that solves:
$$\tilde{\phi}_j = \operatorname*{argmax}_{\phi \in \mathbb{R}^d} \frac{\text{BCSS}(\phi)}{\text{WCSS}(\phi)} \quad \text{s.t.} \quad \|\phi\| = 1 \;\; \text{and} \;\; \phi^\top \tilde{\phi}_l = 0, \; \forall l = 1 \dots j-1$$
- These vectors can be found by computing the **eigenvectors (and eigenvalues)** of a $d \times d$ matrix that represents the ratio $\frac{\text{BCSS}(\phi)}{\text{WCSS}(\phi)}$ *(proof not shown here)*.
- This is **analogous** to how PCs are found by computing eigenvectors (and eigenvalues) of a $d \times d$ sample covariance matrix $\hat{\Sigma}$.

### LDA vs. PCA

- **PCA** finds "directions" useful for **data representation**, but these directions are **not necessarily useful to discriminate** between different classes.
- **LDA** finds directions that **best discriminate between classes**, but these directions might convey a **small portion of the data variation**.
- Linear classifiers like **LoR and SVM** also find a "direction" of good separation, but they do **not explicitly maximize discrimination**.

| PCA | LDA |
|-----|-----|
| Finds axes of maximum (total) variance (PCs) | Finds the axes that account for the most variance **between classes** (discriminant direction(s)) |
| **Unsupervised** | **Supervised** |

*Figure (Iris data): PCA projection onto the first 2 PCs keeps the classes somewhat overlapping; LDA projection onto the first 2 linear discriminants separates Setosa / Versicolor / Virginica more cleanly.*

### LDA vs. PCA / LoR / SVM — Worked Example

- **Data:** collection of images of digits **8 and 9** (as two classes).
- We fit a **normal distribution** to the distribution of projected values per class.
- **Separability** is measured by:
$$\Delta = \sqrt{\frac{\text{BCSS}(\phi)}{\text{WCSS}(\phi)}} = \frac{\sqrt{2}\,|\mu_1 - \mu_2|}{\sqrt{\sigma_1^2 + \sigma_2^2}}$$

Projecting the same data onto different directions gives different separability:

| Direction | Fitted class distributions | Separability $\Delta$ |
|-----------|----------------------------|-----------------------|
| **1st PC** (projection on $\phi_1$) | $\mathcal{N}(\mu=-2.28, \sigma=6.32)$ vs $\mathcal{N}(\mu=2.26, \sigma=6.20)$ | $\Delta = 0.72$ |
| **1st LD** (projection on $\tilde{\phi}_1$) | $\mathcal{N}(\mu=-2.63, \sigma=1.12)$ vs $\mathcal{N}(\mu=2.62, \sigma=0.87)$ | $\Delta = 5.24$ |
| **LoR** separator ($w^\top x$) | $\mathcal{N}(\mu=-15.43, \sigma=9.27)$ vs $\mathcal{N}(\mu=15.34, \sigma=6.59)$ | $\Delta = 3.83$ |
| **SVM** separator ($w^\top x$) | $\mathcal{N}(\mu=-10.82, \sigma=6.97)$ vs $\mathcal{N}(\mu=10.76, \sigma=4.95)$ | $\Delta = 3.57$ |

- **Conclusion:** the 1st **LD** gives the best separation ($\Delta = 5.24$), far better than the 1st **PC** ($\Delta = 0.72$). LoR and SVM also separate the classes well ($\Delta = 3.83$ and $3.57$) but not as well as LDA, since they do not explicitly maximize the discrimination ratio.

### Gaussian Discriminant Analysis (GDA) — recall from Lecture 10

- **Gaussian discriminant analysis (GDA)** (also *quadratic analysis*) is **Bayesian classification with normal ($\mathcal{N}$) class conditionals**:
$$f_{XY}(x, y = j) = \pi_j \, \mathcal{N}(x \mid \mu_j, \Sigma_j)$$
- In this context, **LDA is a special case of GDA** in which all class conditionals **share the same covariance matrix $\Sigma$**.

*Figure (Iris, sepal length vs petal length): in GDA each class has its own covariance (ellipses of different shapes/orientations); in LDA all class ellipses share the same shape/orientation (common $\Sigma$).*

## PCA and LDA — Summary

- **Dimensionality reduction** is useful for a variety of purposes:
  - Visualization in 2D/3D
  - Data compression
  - Reducing "noise" and avoiding overfitting in downstream ML tasks
- **PCA** finds **orthogonal components of maximal variance** in **unlabeled** data (**unsupervised**).
- **LDA** finds the axes that account for the **most variance between classes** in **labeled** data (**supervised**).
- Both dimensionality reduction methods are **linear**.
- There are **non-linear** dimensionality reduction methods, such as **UMAP** and **t-SNE**, that aim to **preserve local structure** (e.g., pairwise distances).

---

# Course Recap

> Source: `ML13b_Course_Recap.pdf` — CS3141: Machine Learning from Data (2026), Prof. Ilan Gronau & Dr. Alon Kipnis (34 slides).

*Title slide shows a collage of course figures: a gradient-descent path on a 3D loss surface, a degree-3 polynomial fit to train/test data, a decision tree (Outlook/Humidity/Wind), a 3D logistic-regression sigmoid surface, an RBF-kernel decision boundary, a scatter of 4 clusters, and Gaussian-mixture ellipses over data.*

## Overview

- Supervised Learning
- Unsupervised Learning
- Optimization

---

# Supervised Learning

*Diagram: training data is a table of $n$ instances/samples, each with features $x$ (entry $x_i^{(i)}$ of sample $x^{(i)}$) and a label $y_i$. Training/Learning (guided by hyper-parameters) produces a Model/Predictor; given a test sample $x$, it outputs a predicted label $\hat{y}$.*

- In **regression** problems, the label $y$ and features are numeric values (in $\mathbb{R}$).
- In **classification** problems, the (class) label $y$ and (some of) the features are categorical (finite unordered).

## K-Nearest Neighbors (K-NN)

*Figure: 1D price-prediction example — for a query point $x$ (dashed vertical line), the $k=4$ nearest training samples are boxed and their average gives $\hat{y}$.*

- Identify $k$ samples in the training set $N_k(x)$ that are nearest to the given feature vector ($x$).
- In **regression** — average value; in **classification** — majority label:

$$\hat{y} = \frac{1}{k}\sum_{i\,:\,x_i \in N_k(x)} y_i \qquad ; \qquad \hat{y} = \operatorname*{argmax}_{j}\big|\{y_i = j \mid x_i \in N_k(x)\}\big|$$

- Hyperparameter: $k$ — the number of neighbors.

**Pros**
- Provides good fit to training data with minimal assumptions.

**Cons**
- Not very efficient.
- Requires determining "nearest" samples, which is not always straightforward in a high-dimensional space.

## Polynomial Regression

*Figure: same 1D price data with a fitted polynomial curve; prediction at query $x$ is the curve value $\hat{y}$.*

- **Training:** Find a function $f_{\theta^*}$ that **best fits** the training dataset out of a **family** of degree-$k$ polynomials $F_k = \{f_\theta\}_{\theta \in \Theta}$.
- **Prediction:** Given some $x$, output $\hat{y} = f_{\theta^*}(x)$.
- Hyperparameter: $k$ — max degree of the polynomial.

**Training procedure:**
1. Transform features using a series of functions $\{\varphi_t(x)\}_{t=1}^{N}$ that "generate" all monomials up to degree $k$.
2. Solve linear regression on the mapped features (in $\mathbb{R}^N$) by minimizing *the sum-of-square differences* loss (via gradient descent or pseudo-inverse).

## Classification via Decision Trees

*Figure: example decision tree — root splits on Outlook (Sunny/Overcast/Rain); Sunny branch splits on Humidity (Normal→"yes", High→"no"); Overcast→"yes"; Rain branch splits on Wind (Weak→"yes", Strong→"no").*

- Features/attributes can be categorical or numeric values.
- Training DTs via iterative node splitting using the attribute that leads to **maximum impurity reduction**.
- Hyperparameters: various factors that control halting conditions, e.g. max-depth; max-leaves; min-samples-leaf; min-impurity-decrease.
- Important concepts:
  - Entropy
  - Gini Impurity
  - Information gain / gain ratio

**Pros**
- When features are categorical (other classification methods are less natural in this setting).
- Adapts well to many scenarios; no specific modeling assumptions.

**Cons**
- Trained model is typically very large and inefficient (large tree).
- Rectangular decision boundaries when features are continuous.
- Need to control overfitting by tuning many hyperparameters and/or post-pruning.

## Classification via Perceptron

*Figure: perceptron diagram — inputs $1, x_1, \dots, x_{n-1}, x_n$ multiplied by weights $w_0, w_1, \dots, w_{n-1}, w_n$, summed ($\Sigma$), passed through a step function to give the output; plus a 3D plot of a separating plane between red and blue point clouds.*

- Finds *linear separation*.
- Non-linear separation boundaries can be found by mapping features into the ambient space using mapping functions $\{\varphi_t(x)\}_{t=1}^{N}$.
- More efficient learning of non-linear boundaries using the *dual perceptron* with *kernel functions*.
- **Not a practical algorithm** (SVM is the better alternative).

## Classification via Logistic Regression (LoR)

*Figure: 3D logistic-regression sigmoid surface over features $x_0, x_1$ with sample points and their costs (costs: 0.926).*

- Finds *linear decision boundaries*.
- Most effective when there is no pure linear separation.
- Probabilistic model motivated by low penalties for errors near decision boundaries.
- Minimize the *binary cross entropy loss (BCE)*.
- Natural extension to multiple classes.
- No hyperparameters.

## Classification via Support Vector Machine (SVM)

*Figure: max-margin linear separator between two classes; margin width 0.72; support vectors circled on the margin boundaries.*

- Finds *linear decision boundaries* with *max margins*.
- *Kernel functions* can be used with *dual SVM* to find non-linear decision boundaries.
- Slack variables for allowing soft margins + classification errors.
- Hinge loss can be used to bypass constrained optimization.
- Hyperparameters: kernel function, params to kernel, $C$ (slackness).

**Pros**
- The "go-to" method for classification.
- Flexible decision boundaries (via kernels) and allowance of classification errors (via slack variables).
- Some interpretability via support vectors.

**Cons**
- Relatively heavy to train.

## Bayesian Classification

*Figure: Iris data in the plane ($x_1$ = sepal length, $x_2$ = petal length) with a fitted Gaussian ellipse per class (red/green/blue) and class means marked x.*

- Features are typically numeric, but some can be categorical.
- Training: fitting *class priors* and *class conditional distributions* via *maximum-likelihood (ML)* estimation (see unsupervised learning).
- Prediction by minimizing expected risk:

$$\hat{y}(x) = \operatorname*{argmin}_{y}\left\{\sum_{y'} \pi_{y'}\, f_{X\mid Y=y'}(x)\, \lambda_{y,y'}\right\}$$

- Typically, no hyperparameters.
- Simpler variants:
  - **MAP** (uniform cost $\lambda$)
  - **ML** (uniform priors $\pi$)
  - **Naïve Bayes** (features are *conditionally independent*)

**Pros**
- Easily scaled to multiple classes.
- Flexibility implied by tuning costs for different classification errors.
- "Flexible" decision boundaries (depending on fit distributions).

**Cons**
- Learning class conditionals and priors is challenging in high dimensions.

## Train and Test Risk

- The *risk* of a given model is its **expected error**, where error is measured using some *loss function*.

*Figure: error rate vs. model "complexity" — Training Risk decreases monotonically with complexity while Testing Risk is U-shaped; left of the minimum is underfitting, right is overfitting, and the "Best Fit" is at the testing-risk minimum.*

## Train → Validate → Test

*Diagram: Data $D$ is split into Train/Validation/Test. $K$ training runs on $D_{\text{train}}$ produce predictors $\hat{y}_1, \hat{y}_2, \dots, \hat{y}_K$; the best one is selected on the validation set, and the test set estimates its generalization error.*

- $D_{\text{train}}$ is used to fit models.
- $D_{\text{val}}$ is used to select values for hyperparameters:

$$\hat{y}^* = \operatorname{argmin}\, R(\hat{y};\, D_{\text{val}})$$

- $D_{\text{test}}$ is used to assess generalization error: $\text{Gen. err.} \approx R(\hat{y}^*;\, D_{\text{test}})$.

## Cross Validation (m-fold)

- Cross validation is used to obtain more robust estimates of risk that do not depend on a specific partitioning of the data.
- $m$-fold CV:
  1. Partition data into $m$ equally sized blocks.
  2. In each split, one of the $m$ blocks is used for validation and the remaining $m-1$ blocks are used for training.

*Diagram: Data $D$ → Train/Test split; the Train+Val portion is partitioned into $m$ blocks, and in Fold $1, 2, \dots, m$ a different block serves as validation while the rest train; $D_{\text{test}}$ is held out.*

## Evaluating Classifiers

**Confusion matrix** (rows = predicted class, columns = true class):

| Predicted \ True | virginica | versicolor | setosa |
|---|---|---|---|
| **virginica** | 31 (20%) | 14 (9%) | 5 (3%) |
| **versicolor** | 12 (8%) | 37 (25%) | 1 (0.7%) |
| **setosa** | 11 (7.3%) | 0 (0%) | 39 (26%) |

**Evaluation metrics:**
- False positives/negatives
- Precision (PPV), Recall
- F1 score
- ROC AUC

*Figure: ROC curves (1000 samples) — TPR vs. FPR for an excellent classifier (AUC = 1.000), a moderate one (AUC = 0.848), a poor one (AUC = 0.585), and the random-guess diagonal.*

## Supervised Learning — Summary

| Method | Feature type | Related concepts |
|---|---|---|
| **K-NN** (for regression and classification) | Mostly numerical but can be adapted | — |
| **Linear/Polynomial regression** | Numerical | Normalization, Pearson correlation, Pseudo-inverse |
| **Decision trees** | Any type | Entropy, Gini, Information gain, Relative gain, Chi-square test |
| **Bayes classifiers** (full / naïve) | Mostly numeric but can be applied to categorical | Probability distributions, prior and posterior probabilities, conditional independence |
| **Logistic regression** (for classification!) | Numerical | Log-odds, binary cross entropy (BCE) |
| **SVM** (and perceptron) | Numeric | Max-margins, hinge loss, mapping to high dim + kernels, slack variables |

---

# Unsupervised Learning

*Diagram: training data is a table of $n$ instances/samples with $d$ features and no label column; Training/Learning discovers structure (illustrated by coloring/grouping the samples).*

- In **unsupervised learning**, the data consists of feature vectors $x = (x_1 \dots x_d)$ without labels ($y$).
- Our goal is to find **interesting structure or patterns** in the data:
  - Learning data distribution
  - Clustering / grouping of samples
  - Dimensionality reduction (not for exam)

## Learning Data Distribution

*Figures: a histogram with a smoothed non-parametric estimate $\hat{f}$ vs. the true density $f_X$; a histogram with a fitted parametric density $f_{X\mid\hat{\theta}}$ vs. $f_X$; and a 2D scatter (Duration vs. Delay) with fitted Gaussian-mixture ellipses.*

- *Parametric estimation* via *maximum-likelihood* (typically *log-likelihood*).
- *Non-parametric* estimation via smoothing of histogram.
- Useful for class conditionals in Bayesian classification and understanding main properties of data (mean, modes, variation).
- Types of distributions:
  - **Discrete:** Binomial, Poisson, Exponential
  - **Normal (univariate / multivariate Gaussians)** ← particularly useful
  - Gaussian mixture models (GMMs)

### Estimation confidence

- In parametric estimation, we should also consider estimation confidence.
- Similar concept used to compare the accuracies of classifiers.

*Figure: standard normal density illustrating the $1-\alpha$ confidence interval of $Z \sim \mathcal{N}(0,1)$ — the interval $[-z, z]$ with left tail mass $\Phi(-z)$ and right tail mass $1 - \Phi(z)$.*

## Expectation Maximization

*Figure: 2D scatter (Duration vs. Delay) with Gaussian-mixture component ellipses fit by EM.*

- Specialized optimization technique for complex probabilistic models.
- Useful when the likelihood is simplified when introducing hidden variables (e.g. cluster labels, components in a mixture model).
- Iterative but does not require defining a learning rate (unlike GD).

## Clustering

*Figures: four toy datasets showing clustering results (well-separated blobs, concentric rings, unevenly sized blobs, two moons — with runtimes .02s/.01s/.01s/.63s); and an evolutionary tree (dendrogram) of animals (bat, tiger, dog, bear, tarsier, macaque, human, chimpanzee, mouse, rat, hamster, chicken).*

- Partitioning a dataset into "closely clustered" subsets of samples.
- Clusters help describe structure of data and sometimes the generative process (like in the example of evolutionary trees).
- **K-means** minimizes the *within-cluster spread* (and maximizes the between-cluster spread) for a given number of clusters ($k$); related to estimating GMMs.
- **Hierarchical clustering** constructs a hierarchy of clusters represented by a *dendrogram* (binary rooted tree with samples as leaves).

## Dimensionality Reduction

- PCA + LDA.
- Not for exam this year.

*Figures: PCA of genetic data reproducing the map of Europe (PC1/PC2), and a face image reconstructed with 1 principal component.*

---

# Optimization

## Optimization of Multidimensional Functions

*Figure: gradient-descent path on a 3D surface with multiple minima.*

- Involves understanding the *gradient*.
- Can be solved analytically if we can find points with zero gradient:
  - Pseudoinverse method for linear regression
  - ML estimates for many distributions
- Iterative optimization via *gradient descent*:
  - Tune *learning rate*
  - Heuristic choice of initial value (might need to consider several starting points if function has local minima)
  - Stochastic versions for efficiency (use batch)
  - Sub-gradient descent when gradient has non-continuous points (used for hinge loss)

## Minimizing Loss Via GD

Loss functions minimized using gradient descent:

- **Least squares** (linear regression):

$$J(\theta; D) \coloneqq \sum_{i=1}^{n}\left(f_\theta\!\left(x^{(i)}\right) - y_i\right)^2 = \sum_{i=1}^{n}\left(\theta^\top x^{(i)} - y_i\right)^2$$

- **Binary cross entropy** (logistic regression):

$$\mathrm{BCE}(w; D) \coloneqq \sum_{i=1}^{n} -y^{(i)}\log\!\left[\sigma\!\left(w^\top x^{(i)}\right)\right] - \left(1 - y^{(i)}\right)\log\!\left[1 - \sigma\!\left(w^\top x^{(i)}\right)\right]$$

- **Hinge loss** (SVMs):

$$L_{\mathrm{hinge}}(w, w_0; D) = \frac{1}{2}\lVert w\rVert^2 + \frac{C}{n}\sum_{i=1}^{n}\max\!\left\{0\ ;\ 1 - y^{(i)}\left(w^\top x^{(i)} + w_0\right)\right\}$$

## Optimization With Constraints

*Figures: contour plot of an objective with a circular constraint region, and a topographic-map analogy of following gradients along a constrained path.*

- Uses the *Lagrangian* and *Lagrange multipliers*.
- Min-max and dual max-min formulations.
- The dual optimization problem.
- Complementary slackness.

We saw this in the context of SVMs to understand the support vectors and derive the dual problem (on which we can apply kernels):

- **Primal problem** (with slack variables for margin violations):

$$\min_{\substack{w_0,\, w \in \mathbb{R}^{p+1} \\ \xi \in \mathbb{R}^{n};\ \xi \geq 0}} \left\{\frac{1}{2}\lVert w\rVert^2 + C\sum_{i=1}^{n}\xi_i\right\} \quad ; \quad \text{s.t. } y^{(i)}\left(w^\top x^{(i)} + w_0\right) \geq 1 - \xi_i \quad \forall i = 1 \dots n$$

- **Dual problem** (with slack variables for margin violations):

$$\max_{\lambda \in \mathbb{R}^n} \left\{\sum_{i=1}^{n}\lambda_i - \frac{1}{2}\sum_{i=1}^{n}\sum_{j=1}^{n}\lambda_i \lambda_j\, y^{(i)} y^{(j)}\, {x^{(i)}}^\top x^{(j)}\right\} \quad ; \quad \text{s.t. } \sum_{i=1}^{n}\lambda_i\, y^{(i)} = 0$$

---

*Closing slide: "Happy (and quiet) Summer!!"*
