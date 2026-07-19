# Evaluating Binary Classifiers

> Source: `Recitations/06 - Classification Evaluation-2.pdf` (Recitation 06 — Classification Evaluation, 65 slides).

**Agenda**
1. Motivation Example
2. Confusion Matrix
3. Key Performance Indicators (KPIs)
4. ROC & PR Curves
5. Question from an exam

---

## 1. A Motivating Example

- I receive about 200 emails per day — a mix of work, family, newsletters, and spam.
- My inbox gets flooded with promotional emails, phishing attempts, and random spam.
- I tend to miss important emails from my boss, family emergencies, or bill notifications.
- I want to filter spam and promotions using a spam filter model.

**Comparing two spam filters:** We wish to compare two spam filters (A vs. B) and test them on a collection of spam emails and a collection of non-spam emails. Based on the results below, which filter is better?

*Figure: bar chart of "Percent detected as spam" for the two filters on each collection. On spam emails, filter A detects ~98% vs. filter B ~85%. On non-spam emails, filter A wrongly flags ~15% vs. filter B ~2%. Neither filter dominates: A catches more spam but also flags more legitimate email — so "which is better" depends on which type of error matters more. This motivates evaluation measures beyond a single number.*

---

## 2. Confusion Matrix

- The confusion matrix describes all possible pairs of predicted and true class labels.
- If we have $k$ possible classes, this results in a $k \times k$ matrix.
- In binary classification, this results in a $2 \times 2$ matrix:

| True \ Predicted | positive | negative |
|---|---|---|
| **positive** | True Positive (TP) | False Negative (FN) |
| **negative** | False Positive (FP) | True Negative (TN) |

### Exercise 1

We tested a binary classifier on data and obtained the results in the table. Complete the confusion matrix for this classifier.

| id | True label ($y$) | Predicted label ($\hat{y}$) |
|---|---|---|
| 1 | P | P |
| 2 | P | P |
| 3 | P | P |
| 4 | N | P |
| 5 | N | P |
| 6 | N | N |
| 7 | N | N |
| 8 | N | N |
| 9 | N | N |
| 10 | N | N |
| 11 | N | N |
| 12 | P | N |
| 13 | P | N |
| 14 | P | N |

**Solution** (counting each pair, revealed cell by cell in the slides):
- $TP = 3$ — ids 1–3: true P, predicted P.
- $FP = 2$ — ids 4–5: true N, predicted P.
- $TN = 6$ — ids 6–11: true N, predicted N.
- $FN = 3$ — ids 12–14: true P, predicted N.

| True \ Predicted | positive | negative |
|---|---|---|
| **positive** | TP = 3 | FN = 3 |
| **negative** | FP = 2 | TN = 6 |

---

## 3. Key Performance Indicators (KPIs)

Key performance indicators (KPIs) are measures of accuracy that use the values in the confusion matrix in different ways:

$$\text{Accuracy} = \frac{TP + TN}{P + N} = \frac{TP + TN}{TP + TN + FP + FN}$$

$$\text{Recall (True positive rate)} = \frac{TP}{P} = \frac{TP}{TP + FN}$$

$$\text{Precision (Positive predicted value)} = \frac{TP}{TP + FP}$$

$$\text{FPR (False positive rate)} = \frac{FP}{N} = \frac{FP}{FP + TN}$$

$$F_1 \text{ score} = 2\,\frac{\text{Recall} \times \text{Precision}}{\text{Recall} + \text{Precision}}$$

- Each KPI focuses on different aspects of accuracy.
- We'll see this in the following exercise.

### Exercise 2

- We developed three tests for COVID19.
- We evaluated the three tests on 1,000 individuals with known disease status (50 positives and 950 negatives) and obtained the confusion matrices below.
- Compute the KPIs for the three tests.

| Test A | Pred P | Pred N |
|---|---|---|
| **True P** | $TP = 45$ | $FN = 5$ |
| **True N** | $FP = 95$ | $TN = 855$ |

| Test B | Pred P | Pred N |
|---|---|---|
| **True P** | $TP = 25$ | $FN = 25$ |
| **True N** | $FP = 45$ | $TN = 905$ |

| Test C | Pred P | Pred N |
|---|---|---|
| **True P** | $TP = 0$ | $FN = 50$ |
| **True N** | $FP = 0$ | $TN = 950$ |

#### Accuracy

$$\text{Accuracy} = \frac{TP + TN}{P + N} = \frac{TP + TN}{TP + TN + FP + FN}$$

- Test A: $\text{Accuracy} = \frac{45 + 855}{1000} = \frac{900}{1000} = 90\%$
- Test B: $\text{Accuracy} = \frac{25 + 905}{1000} = \frac{930}{1000} = 93\%$
- Test C: $\text{Accuracy} = \frac{0 + 950}{1000} = \frac{950}{1000} = 95\%$

Test A has the lowest accuracy (90%), Test B has 93%, and Test C has the highest accuracy (95%). Is Test C a better test?

> Overall prediction accuracy is not necessarily a useful measure if the classes are highly imbalanced (one class has much higher frequency than the others).

#### Recall (TPR)

$$\text{Recall (TPR)} = \frac{TP}{P} = \frac{TP}{TP + FN}$$

Recall measures the % of the positive samples that are correctly classified.

- Test A: $\text{Recall} = \frac{45}{50} = 90\%$
- Test B: $\text{Recall} = \frac{25}{50} = 50\%$
- Test C: $\text{Recall} = \frac{0}{50} = 0\%$

Interpretation:
- Test A correctly classifies 90% of infected individuals.
- Test B correctly classifies 50% of infected individuals.
- Test C doesn't make any positive prediction, so it misclassifies all infected individuals.
- However, Test A also identified 95 healthy individuals as infected.

#### FPR (Fall-out)

$$\text{FPR (also called Fall-out)} = \frac{FP}{N} = \frac{FP}{FP + TN}$$

FPR measures the % of the negative samples that are incorrectly classified.

- Test A: $\text{FPR} = \frac{95}{950} = 10\%$
- Test B: $\text{FPR} = \frac{45}{950} = 4.7\%$
- Test C: $\text{FPR} = \frac{0}{950} = 0\%$

Interpretation:
- Test A incorrectly classifies 10% of healthy individuals.
- Test B incorrectly classifies 4.7% of healthy individuals.
- Test C doesn't make any positive prediction, so it correctly classifies all healthy individuals.

#### Precision (PPV)

$$\text{Precision (PPV)} = \frac{TP}{TP + FP}$$

Precision measures the % of correctly classified samples out of all samples that are classified as positive.

- Test A: $\text{Precision} = \frac{45}{45 + 95} = 32\%$
- Test B: $\text{Precision} = \frac{25}{25 + 45} = 36\%$
- Test C: $\text{Precision} = \frac{0}{0 + 0} = \text{undefined}$

Test B has slightly higher precision (36%) than Test A (32%), but in both cases most of the individuals that are classified as infected are healthy.

#### F1 score

$$F_1 = 2\,\frac{\text{Recall} \times \text{Precision}}{\text{Recall} + \text{Precision}}$$

The $F_1$ score is the harmonic mean of the Precision and Recall:

$$\text{harmonicMean}(a, b) = \frac{1}{\text{mean}\left(\frac{1}{a}, \frac{1}{b}\right)}$$

It provides a common and effective performance measure that accounts for possible class imbalance (unlike Accuracy).

- Test A: $TPR = 90\%$, $PPV = 32\%$ $\Rightarrow$ $F_1 = 2\,\frac{0.9 \times 0.32}{0.9 + 0.32} = 47\%$
- Test B: $TPR = 50\%$, $PPV = 36\%$ $\Rightarrow$ $F_1 = 2\,\frac{0.5 \times 0.36}{0.5 + 0.36} = 42\%$
- Test C: $TPR = 0\%$, $PPV = \text{undefined}$ $\Rightarrow$ $F_1 = \text{undefined}$

#### All KPIs — summary

| KPI | Test A | Test B | Test C |
|---|---|---|---|
| Accuracy | 90% | 93% | **95%** |
| Recall | **90%** | 50% | 0% |
| FPR | 10% | 4.7% | **0%** |
| Precision | 32% | **36%** | undefined |
| $F_1$ | **47%** | 42% | undefined |

(Bold = best value of each KPI, as highlighted in the slide.) **Which COVID test will you want to use?** Each KPI ranks the tests differently — despite Test C's top accuracy and FPR it is useless (never predicts positive), while Test A leads in Recall and $F_1$.

---

## 4. ROC & PR Curves

### Back to Our Simple Binary Classifier

- Recall the binary classifier from Exercise 1.
- This turned out to be a linear classifier for 2D data ($x \in \mathbb{R}^2$), trained using LoR (Logistic Regression).
- The results in the table represent its performance on a test set (confusion matrix from Exercise 1: $TP=3$, $FN=3$, $FP=2$, $TN=6$).
- Let's examine the linear classifier on this test set...

### The LoR Classifier

Below we see the test set in $\mathbb{R}^2$ shown with the separating line $H_w$ (where $w = (w_0, w_1, w_2)$).

*Figure: 2D scatter of the 14 test points (blue = P, red = N) with the separating line $H_w$ and its normal direction $(w_1, w_2)$. Parallel gray level-lines mark constant values of $w_0 + w_1x_1 + w_2x_2$ (…, −5, …, 0, 1, 2, …), and the sigmoid $\sigma(t) = \frac{1}{1+e^{-t}}$ maps them to constant probability lines $p_w(y=1|x) = \sigma(w_0 + w_1x_1 + w_2x_2)$ with values … 0.02, 0.2, 0.3, 0.5, 0.7, 0.8, 0.98 … The default classifier predicts P on the 0.5-and-above side of the line.*

The classifier's probability outputs on the test set (sorted in decreasing probability):

| id | $y$ | $p_w(y=1\|x)$ | $\hat{y}$ (threshold 0.5) |
|---|---|---|---|
| 1 | P | 0.95 | P |
| 2 | P | 0.9 | P |
| 3 | P | 0.65 | P |
| 4 | N | 0.6 | P |
| 5 | N | 0.55 | P |
| 6 | P | 0.45 | N |
| 7 | N | 0.4 | N |
| 8 | N | 0.4 | N |
| 9 | N | 0.35 | N |
| 10 | N | 0.3 | N |
| 11 | P | 0.21 | N |
| 12 | N | 0.13 | N |
| 13 | P | 0.01 | N |
| 14 | N | 0.01 | N |

- We can consider **"shifted" versions** of this classifier that use different thresholds (than the default 0.5) for positive classification.

*Figure: the same 2D plot with a wide double-headed arrow perpendicular to $H_w$, showing that changing the threshold slides the separating line along the probability level-lines. In the table, everything above the threshold line becomes P and everything below becomes N.*

**Example — threshold 0.3 (greater or equal):** all samples with $p_w(y=1|x) \geq 0.3$ are classified P. Compared to threshold 0.5, ids 6–10 flip from N to P (id 6: 0.45, ids 7–8: 0.4, id 9: 0.35, id 10: 0.3), while ids 11–14 remain N.

### ROC and PR Curves — definitions

- We can evaluate all "shifted" versions of a given linear classifier by computing their KPIs and plotting one against the other.
- **Receiver operating characteristic (ROC) curve:**

$$\text{Recall (TPR)} = \frac{TP}{TP + FN} \quad \text{vs.} \quad \text{FPR} = \frac{FP}{FP + TN}$$

- **Precision-recall (PR) curve:**

$$\text{Precision (PPV)} = \frac{TP}{TP + FP} \quad \text{vs.} \quad \text{Recall (TPR)} = \frac{TP}{TP + FN}$$

- The overall utility of this family of classifiers is measured by the **area under the curves (AUC)** for ROC and/or PR.

*Figure: a 2D two-class point cloud with the separating line sliding along its normal $w$ (all "shifted" classifiers), and a sample ROC curve of TPR vs. FPR rising above the diagonal with AUC = 0.85.*

### Exercise 3

- Consider different "shifted" versions of this classifier that use different thresholds for positive classification.
- Plot the ROC and PR curves for this family of classifiers and compute their AUCs.

**Solution.** Data has $P = 6$ positives and $N = 8$ negatives. We sweep the threshold from 1.00 down to 0.00, choosing threshold values between consecutive distinct probabilities; at each threshold, every sample with $p_w(y=1|x)$ at or above it is classified P. For each threshold we count TP and FP and compute (the slides fill this table row by row):

$$\text{TPR} = \frac{TP}{TP+FN}, \qquad \text{FPR} = \frac{FP}{FP+TN}, \qquad \text{Precision} = \frac{TP}{TP+FP}$$

| Thres | TP | FP | TPR / Recall | FPR | Precision |
|---|---|---|---|---|---|
| 1.00 | 0 | 0 | $0/6 = 0$ | $0/8 = 0$ | $0/0 = $ NA |
| 0.93 | 1 | 0 | $1/6 = 0.167$ | $0/8 = 0$ | $1/1 = 1$ |
| 0.70 | 2 | 0 | $2/6 = 0.33$ | $0/8 = 0$ | $2/2 = 1$ |
| 0.63 | 3 | 0 | $3/6 = 0.5$ | $0/8 = 0$ | $3/3 = 1$ |
| 0.58 | 3 | 1 | $3/6 = 0.5$ | $1/8 = 0.125$ | $3/4 = 0.75$ |
| 0.50 | 3 | 2 | $3/6 = 0.5$ | $2/8 = 0.25$ | $3/5 = 0.6$ |
| 0.43 | 4 | 2 | $4/6 = 0.667$ | $2/8 = 0.25$ | $4/6 = 0.667$ |
| 0.38 | 4 | 4 | $4/6 = 0.667$ | $4/8 = 0.5$ | $4/8 = 0.5$ |
| 0.33 | 4 | 5 | $4/6 = 0.667$ | $5/8 = 0.625$ | $4/9 = 0.44$ |
| 0.25 | 4 | 6 | $4/6 = 0.667$ | $6/8 = 0.75$ | $4/10 = 0.4$ |
| 0.20 | 5 | 6 | $5/6 = 0.833$ | $6/8 = 0.75$ | $5/11 = 0.45$ |
| 0.05 | 5 | 7 | $5/6 = 0.833$ | $7/8 = 0.875$ | $5/12 = 0.417$ |
| 0.00 | 6 | 8 | $6/6 = 1$ | $8/8 = 1$ | $6/14 = 0.429$ |

(At threshold 0.00 everything is classified P, so $TP = 6$, $FP = 8$.)

#### Exercise 3 — ROC Curve

- Each point in the ROC curve corresponds to a different threshold.
- The area under the curve (AUC) is **0.677** here; it measures the overall ROC performance.

*Figure: the ROC curve — TPR/Recall vs. FPR/Fall-out — as a step curve through the 13 points from the table, from (0,0) up to (1,1). The points for threshold = 0.38 (FPR 0.5, TPR 0.667) and threshold = 0.20 (FPR 0.75, TPR 0.833) are labeled. The dashed diagonal is the random classifier (AUC = 0.5); the curve stays mostly above it.*

#### Exercise 3 — PR Curve

- Each point in the PR curve corresponds to a different threshold.
- The area under the curve (AUC) is **0.66** here; it measures the overall performance.

*Figure: the PR curve — Precision/PPV vs. Recall/TPR — through the same 13 threshold points: it rises to precision 1 for recalls up to 0.5, then drops in a zig-zag (0.75, 0.6, 0.667, 0.5, 0.44, 0.4, 0.45, 0.417) to 0.429 at recall 1. The points for threshold = 0.38 and threshold = 0.20 are labeled. The dashed horizontal line is the random classifier at precision = positive fraction (AUC = 0.429).*

### ROC & PR Curves — classifier quality

- Representative curves of classifiers of different quality: **Ideal**, **Good**, **Poor**, **Random**.
- **ROC-AUC** provides an effective measure when the dataset is balanced.
- **PR-AUC** better accounts for imbalance between the two classes.

*Figure: side-by-side ROC and PR plots. ROC: the ideal classifier hugs the top-left corner (TPR = 1 at FPR = 0), a good classifier bows well above the diagonal, a poor one lies just above it, and random is the diagonal. PR: the ideal classifier holds precision = 1 for all recall, a good classifier stays high and decays toward the positive-class fraction, a poor one drops quickly toward it, and random is a horizontal line at the positive-class fraction.*

### PR Curves Sensitivity

- The PR curve and PR-AUC are particularly sensitive to the samples with the **highest prediction probabilities**.

*Figure: three panels, each showing the top-10 probability-sorted samples (prob, label) of an imbalanced dataset and the resulting PR curve. Baseline: PR-AUC = 0.098. Switching only the sample with the highest probability from Negative to Positive raises the AUC to 0.137; switching the sample with the 2nd highest probability from Positive to Negative lowers it to 0.074. A single label flip at the top of the ranking changes PR-AUC dramatically.*

---

## 5. Exercise 4 — Question from Exam

- Consider the following data set in $\mathbb{R}$ labeled with two classes (o : neg ; x : pos).
- The vertical line represents a classifier trained using LoR (for 1D data this is a simple threshold value), with samples to the right of the line classified as positive.
- **Construct the ROC curve for this classifier.**

*Figure: 10 points on the real line at $x = 1, \dots, 10$: negatives (o) at 1, 2, 3, 4, 6 and positives (x) at 5, 7, 8, 9, 10 — so $P = 5$, $N = 5$. The trained classifier is a vertical line between 5 and 6 (at 5.5); everything to its right is predicted positive.*

**Solution.**

- Note that we do **not** need to know the classification probabilities.
- We simply move the "hyperplane", which here is a point in $\mathbb{R}$.
- Here the threshold is not of probability, but of the **location of the separating point (hyperplane)**.
- We fill the table like in Exercise 3, sliding the separating point from right to left (thresholds between consecutive sample locations); samples to the right of the threshold are classified positive:

$$\text{TPR} = \frac{TP}{TP+FN}, \qquad \text{FPR} = \frac{FP}{FP+TN}$$

| Thres | TP | FP | TPR | FPR |
|---|---|---|---|---|
| 10.5 | 0 | 0 | $0/5 = 0$ | $0/5 = 0$ |
| 9.5 | 1 | 0 | $1/5 = 0.2$ | $0/5 = 0$ |
| 8.5 | 2 | 0 | $2/5 = 0.4$ | $0/5 = 0$ |
| 7.5 | 3 | 0 | $3/5 = 0.6$ | $0/5 = 0$ |
| 6.5 | 4 | 0 | $4/5 = 0.8$ | $0/5 = 0$ |
| 5.5 | 4 | 1 | $4/5 = 0.8$ | $1/5 = 0.2$ |
| 4.5 | 5 | 1 | $5/5 = 1$ | $1/5 = 0.2$ |
| 3.5 | 5 | 2 | $5/5 = 1$ | $2/5 = 0.4$ |
| 2.5 | 5 | 3 | $5/5 = 1$ | $3/5 = 0.6$ |
| 1.5 | 5 | 4 | $5/5 = 1$ | $4/5 = 0.8$ |
| 0.5 | 5 | 5 | $5/5 = 1$ | $5/5 = 1$ |

- Now we plot the 11 points in the ROC curve.

$$\text{AUC} = 1 - 0.2 \times 0.2 = 0.96$$

*Figure: the ROC curve rises vertically along FPR = 0 from (0,0) to (0, 0.8), steps right to (0.2, 0.8), up to (0.2, 1), then runs along TPR = 1 to (1,1). The dashed diagonal is the random classifier. The curve covers the whole unit square except the $0.2 \times 0.2$ notch near the top-left, hence AUC $= 1 - 0.2 \times 0.2 = 0.96$.*

---

*Final slide: "Questions?" (administrative).*
