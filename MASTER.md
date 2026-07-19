# Machine Learning from Data — Master Study Guide

> **Entry point** for exam preparation. Course: CS3141 "Machine Learning from Data" (Prof. Ilan Gronau & Dr. Alon Kipnis).
> This file maps the full course content across `Lectures-md/` (12 files covering 21 original decks) and `Recitations-md/` (11 files covering 14 original decks) — faithful English Markdown conversions of the original course slide decks (`Lectures/`, `Recitations/` PDFs).

---

## How these files work (read this first — humans and LLMs)

- **Mostly one file per lecture number / recitation number**, with some merges: weeks whose lecture was split into several decks (ML01, ML02, ML06, ML07, ML10, ML11, ML13) are single files, and some adjacent sessions are also merged — lectures 04+05 (`ML04-05_LinClass_Basics_LoR.md`), recitations 01+02 (`01-02 - Intro, Gradient Descent and Linear Regression.md`), and recitations 03+04 (`03-04 - Decision Trees.md`). Every merged file starts with a short "Merged file" preamble, and each original deck inside keeps its own `#` title and source-PDF note, separated by `---`.
- **Every deck's content mirrors its source slides exactly**: same topics, same notation, same worked examples — nothing added from outside the course, nothing important dropped. If a topic is not in these files, it was not taught.
- **Math is LaTeX** (`$...$` inline, `$$...$$` display), using the course's own notation.
- **Figures/plots** are replaced by short *italic descriptions* of what they show and what conclusion they illustrate.
- **Recitation files contain fully worked exercises** with every solution step and numeric computation — these are the closest thing to exam-style practice.
- A few files include short italic notes flagging **apparent typos/inconsistencies in the original slides** — the transcription follows the slide, the note explains the discrepancy.
- The `01 - Intro` deck (first part of the merged recitations 01–02 file) is administrative only.

### Known content overlaps (intentional, from the course itself)

| Overlap | Where | Note |
|---|---|---|
| Constrained optimization | `ML06` (part 2) ≈ `ML07` (part 1) | The ML07 deck repeats the ML06 constrained-opt deck almost fully and adds the max-margin framing. Studying ML07's version alone is sufficient. |
| Confidence intervals | `ML11` (part 1) ⊂ `ML10` (part 2) | ML10's ProbModels2 deck contains the CI material plus KDE and LoR-likelihood; ML11's Confidence deck is the standalone CI treatment. |
| KDE + LoR log-likelihood | `ML09` and `ML10` (part 2) | Both decks end with the same two sections. |
| Classifier evaluation | `ML04-05` (part 2, intro) and `Recitations-md/06 - Classification Evaluation-2` (deep) | The recitation is the thorough treatment (ROC/PR tables, exam question). |

---

## Course map — topic hierarchy

The course has **4 big parts**. Each unit below lists its files (L = lecture, R = recitation) and subtopics.

### Part I — Foundations: Optimization & Regression

**Unit 1: Introduction to ML**
- L: [ML01, part 1 — Introduction](Lectures-md/ML01_Introduction_Optimization_Regression1.md) — ML vs. traditional programming, applications (spam, OCR, Netflix), terminology: instance, features $x$, label $y$, training set $D$; regression vs. classification; supervised vs. unsupervised.

**Unit 2: Optimization & Gradient Descent** *(toolbox used by almost every later unit)*
- L: [ML01, part 2 — Optimization](Lectures-md/ML01_Introduction_Optimization_Regression1.md) — min/argmin, local minima; partial derivatives, gradient, directional derivative ($D_u f = u^\top \nabla f$, with proof); steepest descent via Cauchy–Schwartz; the GD algorithm, learning rate $\eta$; closed-form minimization ($\nabla f = 0$); convexity (local = global).
- R: [01–02, part 2 — Gradient Descent](Recitations-md/01-02%20-%20Intro,%20Gradient%20Descent%20and%20Linear%20Regression.md) — 5 worked exercises: GD on 2D quadratic (iterations by hand, $\eta$ comparison), high-dimensional GD, analytic solution via linear system $Ax=b$, general quadratic form $f(x)=x^\top Ux - v^\top x$ with $\nabla f = 2Ux - v$, non-convex function (initialization determines the minimum).

**Unit 3: Linear Regression**
- L: [ML01, part 3 — Regression 1](Lectures-md/ML01_Introduction_Optimization_Regression1.md) — K-NN regression, curve fitting, linear model $\hat y = w^\top x$ (bias trick $x_0=1$), squared-error loss $J(w;D)$, least squares.
- L: [ML02, part 1 — Regression 2](Lectures-md/ML02_Regression2_ModelEvaluation.md) — gradient of the LS loss (full derivation), matrix form ($X$, loss $\frac{1}{n}\|Xw-y\|^2$, gradient $\frac{2}{n}X^\top(Xw-y)$), analytical solution / pseudoinverse $w^*=(X^\top X)^{-1}X^\top y$, GD-vs-analytic complexity trade-off, Pearson correlation $r$ and its limits, polynomial regression.
- R: [01–02, part 3 — Linear Regression](Recitations-md/01-02%20-%20Intro,%20Gradient%20Descent%20and%20Linear%20Regression.md) — house-price worked example: GD iterations with full matrix arithmetic, **mini-batch GD** (epochs, batches, worked Epoch 1), normal equations and pseudoinverse computed by hand, convergence comparisons.

**Unit 4: Model Evaluation & Generalization** *(concepts reused in every later unit)*
- L: [ML02, part 2 — Model Evaluation](Lectures-md/ML02_Regression2_ModelEvaluation.md) — loss, risk, empirical risk, ERM; training vs. generalization error; train/test split; **overfitting** and model complexity; train/validation/test; **m-fold cross-validation** (algorithm + worked 5-fold example).

### Part II — Supervised Classification

**Unit 5: Decision Trees**
- L: [ML03_DecisionTrees](Lectures-md/ML03_DecisionTrees.md) — tree structure, queue-based construction; impurity: **Gini** and **entropy**; impurity reduction = **information gain** (full tennis-dataset construction); split information & **gain ratio**; continuous features (dynamic thresholds, space partitioning); 0-1 loss, overfitting; **pre/post-pruning** with validation and CV.
- R: [03–04, part 1 — Decision Trees 1](Recitations-md/03-04%20-%20Decision%20Trees.md) — classification with a given tree, impurity/IG/gain-ratio computations by hand, full step-by-step tree-construction trace, train vs. test error.
- R: [03–04, part 2 — Decision Trees 2](Recitations-md/03-04%20-%20Decision%20Trees.md) — continuous features in $\mathbb{R}^2$: best split via entropy (all thresholds computed), depth-2 trees, minimal-depth trees, **LOOCV** worked example.

**Unit 6: Linear Classification — basics**
- L: [ML04–05, part 1 — Linear Classification Basics](Lectures-md/ML04-05_LinClass_Basics_LoR.md) — discriminant function, separating hyperplane; geometry (4 observations with proofs: $w$ orthogonal, distances); **LMS** (classification via regression, its failure case); linear separability; **Perceptron** (algorithm, update geometry, convergence).
- R: [05 - LinearClassification](Recitations-md/05%20-%20LinearClassification.md) — empirical risk of given classifiers, deriving separating weights, full Perceptron trace, LMS gradient step by hand, LoR gradient step by hand; convergence behavior on separable vs. non-separable data.

**Unit 7: Logistic Regression & Classifier Evaluation**
- L: [ML04–05, part 2 — Logistic Regression](Lectures-md/ML04-05_LinClass_Basics_LoR.md) — probabilistic classifier, linear log-odds → **sigmoid**; **binary cross-entropy** loss; full gradient derivation + GD; convexity; regularization; TP/FP/TN/FN, Accuracy/TPR/FPR/PPV/F1, **ROC and PR curves, AUC**; multi-class **One-vs-All** (MNIST example).
- R: [06 - Classification Evaluation-2](Recitations-md/06%20-%20Classification%20Evaluation-2.md) — confusion matrices, KPI computations for 3 COVID tests, full 13-row threshold table → ROC (AUC 0.677) and PR curves, class-imbalance effects, exam question (ROC by moving a 1-D threshold, AUC = 0.96).

**Unit 8: Max Margin, Constrained Optimization & SVM** *(mathematically heaviest unit)*
- L: [ML06, part 1 — Max Margin](Lectures-md/ML06_MaxMargin_ConstrainedOpt.md) — margins, distance to hyperplane, max-margin problem → min $\|w\|$; **hinge loss** ($\frac{1}{2}\|w\|^2 + \frac{C}{n}\sum$), sub-gradient descent, role of $C$; Perceptron as one-sample sub-gradient descent.
- L: [ML07, part 1 — Constrained Optimization](Lectures-md/ML07_ConstrainedOpt_SVM.md) (supersedes ML06 part 2) — **Lagrangian**, Lagrange multipliers; equality constraints (gradient conditions + proofs, worked examples incl. entropy bound $H(p)\le\log k$); min-max formulation, **complementary slackness**, dual problem, weak duality, **KKT conditions**.
- L: [ML07, part 2 — SVM](Lectures-md/ML07_ConstrainedOpt_SVM.md) — Lagrangian of max-margin, KKT → $w=\sum\lambda_i y_i x^{(i)}$; **support vectors**; **dual Perceptron**; **dual SVM** (full derivation); **soft margins** (slack variables $\xi_i$, $\lambda_i\in[0,C]$).
- R: [07 - MaxMargin-ConstrainedOpt-3](Recitations-md/07%20-%20MaxMargin-ConstrainedOpt-3.md) — exam questions: max-margin line by hand (margin $\frac{1}{\sqrt 2}$), matching plots to $C\in\{0.01,1,100\}$, max-entropy Lagrangian proof, bakery KKT problem (full 4-case complementary-slackness analysis).

**Unit 9: Non-linear Classification & Kernels**
- L: [ML08a_NonLinClass-4](Lectures-md/ML08a_NonLinClass-4.md) — feature mappings to higher dimensions (interval/circle/hyperbola examples with derived weights), rational varieties, dimensional explosion $N=\binom{p+r}{r}$; **kernel functions** (quadratic kernel $(1+u^\top v)^2$ with proof, polynomial, **RBF**), kernelized dual Perceptron/SVM, Mercer's theorem, Cover's theorem.
- R: [08a - NonLinearClassification-3](Recitations-md/08a%20-%20NonLinearClassification-3.md) — choosing mappings (circular data, XOR), quadratic-kernel expansion proof, **full dual-Perceptron execution with a kernel matrix**, RBF hyperparameters $\gamma$ and $C$, MNIST grid-search example.

### Part III — Probabilistic Models

**Unit 10: Probability, MLE & Parametric Estimation**
- L: [ML09_ProbModels1-2](Lectures-md/ML09_ProbModels1-2.md) — probability recap (spaces, RVs, CDF/PMF/PDF); **likelihood and MLE** (binomial/CTR full derivation $\hat p = x/n$, log-likelihood); **normal distribution** MLE for $(\mu, V)$; **multivariate Gaussians** ($\hat\mu$, $\hat\Sigma$); **KDE** (non-parametric); LoR log-likelihood ≡ minimizing BCE.
- R: [09 Probabilistic Models-2](Recitations-md/09%20Probabilistic%20Models-2.md) — probability-theory recap with Bayes worked example; casino coin exercise (likelihood vs. posterior decision, prior threshold); multivariate-Gaussian MLE computed fully by hand; 3D Gaussian marginals and correlation.

**Unit 11: Confidence Intervals**
- L: [ML11, part 1 — Confidence](Lectures-md/ML11_Confidence_Clustering.md) (also inside [ML10, part 2](Lectures-md/ML10_BayesianClassification_ProbModels2.md)) — CI definition ($1-\alpha$ coverage); CI for normal mean (proof, standardization, Student's-t), 3-step procedure + worked example; **CLT**; **CI for classification risk** (Bernoulli variance, worked example: 11/100 errors → CI $[0.049, 0.171]$).

**Unit 12: Bayesian Classification**
- L: [ML10, part 1 — Bayesian Classification](Lectures-md/ML10_BayesianClassification_ProbModels2.md) — prior/posterior, Bayes' law (COVID-test example); **MAP prediction**; **loss matrices and risk-minimizing prediction** (MAP and ML as special cases); Gaussian Discriminant Analysis, parameter counts; **conditional independence → Naïve Bayes** (definition, examples, limitations, NB vs. GDA).
- R: [10 Bayesian Classification-2](Recitations-md/10%20Bayesian%20Classification-2.md) — training full-Bayes vs. naïve-Bayes classifiers from a data table (all counts/conditionals), prediction for new samples, prior influence, classification-loss exercise, **zero counts → Laplace smoothing** (formula + full smoothed-vs-unsmoothed table).

### Part IV — Unsupervised Learning

**Unit 13: Clustering**
- L: [ML11, part 2 — Clustering](Lectures-md/ML11_Confidence_Clustering.md) — distance metrics ($L_p$ norms, metric axioms); region-growing/DBSCAN note; **K-means** (WCSS objective, Lloyd's algorithm, convergence proof, Voronoi sets, BCSS/TSS decomposition); choosing $K$: **elbow method, silhouette coefficient**; **agglomerative clustering** (4 linkage measures, dendrograms, worked single-linkage example).
- R: [11 Clustering-2](Recitations-md/11%20Clustering-2.md) — K-means run in sklearn (inits, inertia, elbow at $k=4$, silhouette); **weighted K-means exam question** (full runs, proofs about assignments and convergence).

**Unit 14: GMMs & EM**
- L: [ML12_GMM_EM-2](Lectures-md/ML12_GMM_EM-2.md) — Gaussian mixture models, why MLE is hard; **EM algorithm** (E-step responsibilities, M-step updates), convergence to local maximum; MAP-assignment variant; connection to K-means and Bayesian classification.
- R: [12 Hierarchical Clustering GMMs and EM-2](Recitations-md/12%20Hierarchical%20Clustering%20GMMs%20and%20EM-2.md) — agglomerative clustering by hand (single vs. complete linkage, full distance-matrix merges, dendrograms); GMM exam question; **two-coin EM model** (complete-data likelihood, sufficient statistics, full EM execution with every responsibility computed); EM vs. MAP-based updates; EM for GMMs.

**Unit 15: Dimensionality Reduction**
- L: [ML13, part 1 — PCA & LDA](Lectures-md/ML13_PCA_LDA_Course_Recap.md) — **PCA**: centering, 1st/j-th principal components as eigenvectors, 4-step algorithm, PVE and scree plots, eigenfaces, limitations (linear only); **LDA**: within/between-class sums of squares, Fisher's criterion, LDA vs. PCA, digits 8/9 separability example.
- ⚠️ **Not exam material:** per the course's final recap lecture, the lecture-13 topics (PCA & LDA) are **excluded from the exam**. Skip them when time is short; none of the past or mock exams test them.

### Recap & Exam Practice

- L: [ML13, part 2 — Course Recap](Lectures-md/ML13_PCA_LDA_Course_Recap.md) — the course's own end-to-end recap of all topics (good orientation pass and final review).
- R: [13 ExamPrep](Recitations-md/13%20ExamPrep.md) — exam-style questions with solutions across: linear regression (GD vs. pinv, valid loss functions), decision trees (LOOCV, XOR depth), Perceptron full round, K-NN + LOOCV, MAP/naïve Bayes, plus 5 multiple-choice recap questions (left unanswered in the deck).
- **Past exams (Spring 2025, with official solutions)** in `Exams-md/`:
  - [Exam A](Exams-md/ML-ExamA-2025-sol.md) — ridge regression (quadratic form, GD, CV-code bugs), clustering (K-means vs. hierarchical single-linkage $L_1$), decision trees (min-depth, IG proof), linear classification (Perceptron trace, ROC table, LoR code), Bayesian learning (naïve Bayes botanist, prior ranges, loss matrix).
  - [Exam B](Exams-md/ML-ExamB-2025-sol.md) — ridge as augmented least squares ($X', y'$), decision-tree proofs (Gini $\le \frac12$, zero-IG split), logistic regression (separability, TPR/FPR), kernels, SVM (max margin, matching $C$ plots, CV-code bugs), GMM + two-coin EM.
  - [Exam C](Exams-md/ML-ExamC-2025-sol.md) — LASSO (sign-gradient, GD step, CV-code bugs), decision trees (stumps + LOOCV), max-margin vs. LMS, feature mappings, full-Bayes vs. naïve-Bayes (3 classes, cost matrix), K-means (WCSS, initialization range, code fill-in).
- **Mock exams (practice, style/difficulty-matched to 2025; cover topics the real exams didn't)** in `Exams-md/`; Hebrew versions with separate solutions are on the course-map site (sections "מבחני תרגול" and "פתרונות"):
  - [Mock Exam 1](Exams-md/ML-MockExam1-sol.md) — weighted linear regression, continuous-feature trees + gain ratio, K-NN (LOOCV, scaling, regression), MLE + confidence intervals, model evaluation/overfitting.
  - [Mock Exam 2](Exams-md/ML-MockExam2-sol.md) — mini-batch GD, Lagrange/KKT + SVM dual (support vectors, λ's), kernelized dual Perceptron on XOR, Laplace smoothing, silhouette + complete linkage.
  - [Mock Exam 3](Exams-md/ML-MockExam3-sol.md) — GD learning-rate/convergence analysis, One-vs-All + precision/recall/F1/PR curve, multivariate Gaussian MLE + GDA, EM on a real 1-D GMM, weighted K-means.
  - [Mock Exam 4](Exams-md/ML-MockExam4-sol.md) — directional derivative + steepest descent (Cauchy–Schwarz) on a general quadratic + convexity, logistic-regression internals (sigmoid/log-odds/BCE-gradient derivation), kernels in depth (validity, polynomial & RBF, Mercer, dimensional explosion), Bernoulli MLE + MAP hypothesis-decision, clustering foundations (metric axioms + TSS=WCSS+BCSS decomposition).
  - [Mock Exam 5](Exams-md/ML-MockExam5-sol.md) — normal-equations derivation + Pearson correlation & its limits + polynomial regression, decision-tree pre/post-pruning on a validation set, soft-margin SVM (slack ξ, box constraint 0≤λ≤C, hinge objective), Gaussian Naïve Bayes (continuous features, linear boundary, vs GDA), one EM iteration + hard-EM/K-means connection.
  - [Mock Exam 6](Exams-md/ML-MockExam6-sol.md) — ERM & cross-validation model-selection (invalid test-set selection), hyperplane geometry (w⊥boundary, distance) + Perceptron run & convergence, Lagrange/KKT + max-entropy H(p)≤log k, Bayes' law medical test (base-rate fallacy) + cost-sensitive decision, agglomerative average linkage vs single/complete.

---

## Dependency graph (what builds on what)

```
Optimization/GD (U2) ──► Linear Regression (U3) ──► LoR (U7)
        │                        │
        │                Model Evaluation (U4) ──► used by ALL classifiers (CV, overfitting, ROC)
        │
        └──► Max Margin (U8a) ──► Constrained Opt/KKT (U8b) ──► SVM dual (U8c) ──► Kernels (U9)

Probability/MLE (U10) ──► Confidence Intervals (U11)
        │
        └──► Bayesian Classification (U12) ──► GMM & EM (U14)
                                                    ▲
K-means / Clustering (U13) ─────────────────────────┘ (EM generalizes K-means)

PCA/LDA (U15) — mostly standalone; uses eigendecomposition + within/between-class variance ideas
Decision Trees (U5) — standalone; uses entropy (shared with U8 max-entropy example) and evaluation (U4)
```

---

## Learning stages (suggested study plan)

Each stage ends with a **checkpoint** — if you can do it, move on. Recitation exercises are the best self-test; try solving them before reading the solutions.

### Stage 0 — Orientation (½ day)
Read the Course Recap ([ML13, part 2](Lectures-md/ML13_PCA_LDA_Course_Recap.md)) once, without stopping on details. Goal: know what exists and how it connects.

### Stage 1 — Foundations (1 day) · Units 1–4
Files: [ML01](Lectures-md/ML01_Introduction_Optimization_Regression1.md) → [ML02](Lectures-md/ML02_Regression2_ModelEvaluation.md), with [Rec 01–02](Recitations-md/01-02%20-%20Intro,%20Gradient%20Descent%20and%20Linear%20Regression.md).
**Checkpoint:** run 2 GD iterations by hand on a quadratic; write the LS gradient and pseudoinverse solution from memory; explain train/validation/test and m-fold CV and why selecting hyperparameters on the test set is invalid.

### Stage 2 — Trees & Linear Classifiers (1–1.5 days) · Units 5–7
Files: [ML03](Lectures-md/ML03_DecisionTrees.md) + [Rec 03–04](Recitations-md/03-04%20-%20Decision%20Trees.md), then [ML04–05](Lectures-md/ML04-05_LinClass_Basics_LoR.md) + [Rec 05](Recitations-md/05%20-%20LinearClassification.md) + [Rec 06](Recitations-md/06%20-%20Classification%20Evaluation-2.md).
**Checkpoint:** compute entropy/Gini/IG for a small table and build the greedy tree; trace one Perceptron round; derive the LoR gradient; fill a confusion matrix and build a ROC curve from a threshold table.

### Stage 3 — SVM & Kernels (1–1.5 days) · Units 8–9 *(hardest math — budget time)*
Files: [ML06 part 1](Lectures-md/ML06_MaxMargin_ConstrainedOpt.md) → [ML07](Lectures-md/ML07_ConstrainedOpt_SVM.md) (its part 1 supersedes ML06 part 2) + [Rec 07](Recitations-md/07%20-%20MaxMargin-ConstrainedOpt-3.md), then [ML08a](Lectures-md/ML08a_NonLinClass-4.md) + [Rec 08a](Recitations-md/08a%20-%20NonLinearClassification-3.md).
**Checkpoint:** state KKT conditions and use complementary slackness on a small problem; explain support vectors from $w=\sum\lambda_i y_i x^{(i)}$; write soft-margin primal and dual; prove $(1+u^\top v)^2$ is a kernel for the quadratic mapping; run kernelized dual Perceptron on 4 points.

### Stage 4 — Probabilistic Models (1 day) · Units 10–12
Files: [ML09](Lectures-md/ML09_ProbModels1-2.md) + [Rec 09](Recitations-md/09%20Probabilistic%20Models-2.md), then CIs ([ML11 part 1](Lectures-md/ML11_Confidence_Clustering.md) or [ML10 part 2](Lectures-md/ML10_BayesianClassification_ProbModels2.md)), then [ML10 part 1](Lectures-md/ML10_BayesianClassification_ProbModels2.md) + [Rec 10](Recitations-md/10%20Bayesian%20Classification-2.md).
**Checkpoint:** derive the binomial MLE; fit a multivariate Gaussian by hand; build a CI for classification risk; train full-Bayes vs. naïve-Bayes from a count table and predict with a loss matrix; apply Laplace smoothing.

### Stage 5 — Unsupervised (1 day) · Units 13–15
Files: [ML11 part 2](Lectures-md/ML11_Confidence_Clustering.md) + [Rec 11](Recitations-md/11%20Clustering-2.md), [ML12](Lectures-md/ML12_GMM_EM-2.md) + [Rec 12](Recitations-md/12%20Hierarchical%20Clustering%20GMMs%20and%20EM-2.md), [ML13 part 1](Lectures-md/ML13_PCA_LDA_Course_Recap.md).
**Checkpoint:** run 2 K-means iterations by hand and explain WCSS convergence; run agglomerative clustering with single/complete linkage on a distance matrix; compute EM responsibilities for one data point and one M-step update; write the PCA algorithm's 4 steps and explain PVE; contrast PCA and LDA.

### Stage 6 — Integration & Exam Simulation (last day)
- Take the real past exams in `Exams-md/` ([A](Exams-md/ML-ExamA-2025-sol.md), [B](Exams-md/ML-ExamB-2025-sol.md), [C](Exams-md/ML-ExamC-2025-sol.md)) under exam conditions — 3 hours, 4 of 5 questions — before reading the solutions.
- Then take the six mock exams ([1](Exams-md/ML-MockExam1-sol.md), [2](Exams-md/ML-MockExam2-sol.md), [3](Exams-md/ML-MockExam3-sol.md), [4](Exams-md/ML-MockExam4-sol.md), [5](Exams-md/ML-MockExam5-sol.md), [6](Exams-md/ML-MockExam6-sol.md)) — they cover the in-scope topics the real exams skipped (K-NN, CIs, KKT/dual, kernels-in-action, Laplace smoothing, silhouette, mini-batch GD, OvA/PR, GDA, weighted K-means, and — in 4–6 — steepest descent/convexity, LoR internals, RBF/Mercer, Bernoulli MLE+MAP, TSS/BCSS, normal equations + Pearson r, tree pruning, soft-margin SVM, Gaussian NB, ERM/CV, hyperplane geometry, max-entropy/KKT, Bayes-rule medical test, average linkage). Hebrew versions are on the course-map site.
- Work through [Rec 13 ExamPrep](Recitations-md/13%20ExamPrep.md) as a mock exam (solutions included; the 5 final MC questions are unanswered — answer them yourself and verify against the relevant units).
- Re-solve the exam-flagged exercises: Rec 07 (max margin + KKT), Rec 06 (ROC), Rec 11 (weighted K-means), Rec 10 (Bayes), Rec 03–04 part 2 (LOOCV).
- Skim all lecture "Summary" sections (each lecture deck ends with one).

---

## Notes for LLMs assisting with these files

1. **Stay inside the course scope.** Use only the terminology and methods that appear in these files (e.g., the course treats the Perceptron as sub-gradient descent on shifted hinge loss; multi-class is One-vs-All only; no neural networks, no boosting/random forests).
2. **Follow the course notation**: training set $D=\{(x_i,y_i)\}_{i=1}^n$, $p$ features, bias trick $x_0=1$, empirical risk $R(\hat y; D)$, loss $L(y,\hat y)$, discriminant $f_{w_0,w}$, responsibilities in EM, WCSS/BCSS/TSS in clustering.
3. **When quizzing the user**, prefer questions modeled on the recitation exercises and Rec 13; they reflect the exam style (hand computations, short proofs, multiple choice).
4. **File lookup**: one MD file per lecture week in `Lectures-md/` (merged weeks are named `ML<week>_<topics>.md`; a "part" in this guide = one original deck inside a merged file) and one per recitation in `Recitations-md/` (`<##> - <topic>.md`). Original PDFs live in `Lectures/` and `Recitations/`; merged PDFs (`lectures-merged.pdf`, `recitations-merged.pdf`, `lecs_and_recs_merged.pdf`) are at the repo root. Past exams (Spring 2025 Moed A/B/C with official solutions) are in `Exams-md/` (`ML-Exam<A|B|C>-2025-sol.md`); a few arithmetic typos in the official solutions are flagged with italic *Note:* lines.
5. Slide-inconsistency notes inside files are transcription annotations, not course content.
