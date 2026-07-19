# NumPy לשאלות קוד במבחן — מתוך HW1–HW6

שני סוגי שאלות הקוד במבחן: **השלמת `__(k)__`** ו**מציאת שגיאות בשורה ממוספרת**.
שניהם רצים על אותם דפוסים בדיוק מהתרגילים. הדף בנוי: נוטציות ← מלכודות ← קוד לפי נושא.

---

## 1. נוטציות בסיס — צריך להיות אוטומטי

### צורות (shapes)

| ביטוי | משמעות |
|---|---|
| `X.shape` | tuple, למשל `(n, p)` |
| `X.shape[0]` | n = מספר הדגימות |
| `X.shape[1]` | p = מספר הפיצ'רים (כולל bias אם הוסף) |
| `len(X)` | זהה ל-`X.shape[0]` במערך דו-ממדי |
| `X.T` | טרנספוז — `(n,p)` הופך ל-`(p,n)` |
| `X.ravel()` / `X.flatten()` | שיטוח ל-1D. `ravel` = view, `flatten` = copy |
| `X.reshape(-1, 1)` | וקטור עמודה `(n,1)`; ה-`-1` מחושב אוטומטית |
| `X.reshape(1, -1)` | וקטור שורה `(1,n)` |
| `X.astype(float)` | המרת טיפוס |
| `X.copy()` | העתקה — בלי זה שינוי משנה את המקור |

### axis — הכי חשוב, והכי נופלים עליו

הכלל: `axis` הוא **הציר שנעלם**.

```python
A.shape == (n, p)
np.sum(A, axis=0)   # (p,)  — סכום לאורך העמודות, מקבלים ערך לכל פיצ'ר
np.sum(A, axis=1)   # (n,)  — סכום לאורך השורות,  מקבלים ערך לכל דגימה
np.sum(A)           # סקלר
np.sum(A, axis=1, keepdims=True)   # (n,1) — שומר על הממד לצורך broadcasting
```

- **מיצוע פר-פיצ'ר** (means של גאוסיאן, HW5): `axis=0`
- **מרחק/נורמה פר-דגימה** (KNN, k-means): `axis=1`
- **נרמול responsibilities לכל נקודה** (GMM): `axis=1, keepdims=True`

### Broadcasting

```python
X - x        # (n,p) - (p,)   → מחסיר את x מכל שורה
X - mu       # (n,1) - (k,)   → (n,k)  ← זה הטריק של norm_pdf ב-HW6
w * A        # (k,)  * (n,k)  → מכפיל כל עמודה במשקל שלה
```
כלל: מיישרים ימינה, ממד של 1 או חסר → נמתח.

### פעולות מטריצה

```python
X @ w        # מכפלת מטריצות (מומלץ)
X.dot(w)     # זהה
np.dot(a, b) # זהה
X * Y        # ⚠️ elementwise! לא כפל מטריצות
X ** 2       # ⚠️ elementwise, לא X@X
```

---

## 2. מלכודות — כאן מוחבאות השגיאות במבחן

מדורג לפי **תדירות בפועל** ב-11 שאלות הקוד שבששת המבחנים:

| # | הביטוי הנכון | מבחנים |
|---|---|---|
| 1 | `theta = theta - eta * grad` — צעד ה-GD | 5/6 |
| 2 | `n = X.shape[0]` — לא `[1]` | 3/6 |
| 3 | `if np.mean(lo_risk) < min_cv_risk` | 3/6 |
| 4 | `y_pred = X_val @ w_star` — לא `X_train` | 3/6 |
| 5 | `risk = np.sum((y_val - y_pred) ** 2)` — בלי עונש | 3/6 |
| 6 | `np.linalg.norm(grad) < eps` — תנאי עצירה | 2/6 |
| 7 | `r.sum(axis=1, keepdims=True)` — משמעת axis | 2/6 |
| 8 | `(count + 1) / (nc + n_values[j])` — מכנה Laplace | 1/6 |

פירוט:

1. **`n = X.shape[1]` ← `n = X.shape[0]`** — נשתל ב**כל שלוש** שאלות ה-CV (מועדים א׳, ב׳, ג׳).
   השגיאה העקבית ביותר בקורס. n הוא מספר **הדגימות** = שורות. שקטה לגמרי: הקוד רץ.
2. **סימן/אופרטור בצעד ה-GD** — `theta + eta*grad` (עולים במעלה הגרדיאנט, תרגול 1)
   ו-`theta - eta + g` (חיבור במקום כפל, תרגול 3).
3. **`if risk < min_cv_risk`** ← `if np.mean(lo_risk) < min_cv_risk`.
   `risk` הוא ה-fold האחרון בלבד; סיכון CV הוא **ממוצע על כל ה-folds**.
4. **`min_cv_risk = np.sum(lo_risk)`** ← `np.mean(lo_risk)`, ו-**סימן ההשוואה** `>` ← `<` (מועד ג׳).
5. **חיזוי על ה-train** — `X_train @ w_star` ← `X_val @ w_star`. גם `y_train` ← `y_val`.
6. **העונש זולג לסיכון** — `+ lmd*np.sum(w[1:]**2)` בתוך ה-risk. הרגולריזציה היא **רק באימון**.
   במועד ב׳ אותו דבר בלבוש hinge: `np.sum(w**2)/2 + C*np.mean(np.maximum(1-z_pred,0))`
   ← צריך `np.mean(y_val != y_pred)` (הפסד 0-1).
7. **עמודת bias ב-SVM** — לא מוסיפים; `w0` הוא פרמטר נפרד (מועד ב׳).
8. **`np.zeros(p)` אחרי הוספת bias** ← `np.zeros(p + 1)` (תרגול 1).
9. **תנאי עצירה על הפרמטר** — `np.abs(theta) < eps` ← `np.abs(g) < eps`. עוצרים על **הגרדיאנט**.
10. **ערך החזרה שגוי** — `return step` (מונה הלולאה) ו-`return best_score` (ניקוד במקום מחלקה).
11. **חלוקה ב-n חסרה** — `(2/n) * X.T @ (X@w - y)`. בלי `2/n` זה גרדיאנט של SSE, לא MSE.
12. **ערבוב לוגים והסתברויות** — `score += cond[...]` ← `score += np.log(cond[...])`.
13. **הרגולריזציה על ה-bias** — `w_star[1:]` ולא `w_star`. לא מרגלרים את w₀.

מלכודות numpy כלליות:

```python
np.array([1,2]) / 2       # → float, בסדר
X[0] = 5                  # ⚠️ משנה את המקור. צריך X = X.copy() קודם
a == b                    # מערך בוליאני, לא bool יחיד
if a == b:                # ⚠️ ValueError. צריך np.all(a==b) או np.any(a==b)
np.std(x)                 # ddof=0 כברירת מחדל → MLE (חלוקה ב-N)
np.std(x, ddof=1)         # מדגמי (חלוקה ב-N-1)
np.cov(X)                 # ⚠️ rowvar=True — שורות = משתנים!
np.cov(X, rowvar=False)   # ← זה מה שרוצים כשעמודות = פיצ'רים
```

---

## 3. אינדוקסים וחיתוכים

```python
X[:, -1]              # עמודה אחרונה = labels (HW2, HW5)
X[:, :-1]             # כל הפיצ'רים בלי הlabel
X[i:i+batch_size]     # מיני-באץ' (HW1, HW3)
X[mask]               # boolean masking
X[indices]            # fancy indexing לפי מערך אינדקסים

# הדפוס המרכזי — סינון לפי label:
class_data = dataset[dataset[:, -1] == self.class_value]     # HW5
subset     = data[data[:, feature] == value]                  # HW2
cluster_px = X[cluster_assignments == j]                      # HW6

# חיתוך ל-CV במבחנים:
left_out_indices = np.arange(n)[i::k]        # כל k-י החל מ-i
mask = np.ones(n, dtype=bool); mask[left_out_indices] = False
X_train, X_val = X[mask], X[~mask]

# בחירת ערך לפי אינדקס פר-שורה:
min_distances = distances[cluster_assignments, np.arange(X.shape[0])]   # HW6
```

---

## 4. הפונקציות שחוזרות בכל התרגילים

### יצירה

```python
np.zeros((n, 1))          np.ones((n, 1))         np.zeros_like(centroids)
np.eye(n)                 np.arange(0, 1, 0.01)   np.diag(c)
np.full(n, val)           np.inf                  np.nan
```

### חיבור מערכים — ⚠️ שימו לב לסדר, זו שאלת מבחן קלאסית

```python
np.hstack((np.ones((n,1)), X))              # bias בהתחלה  (HW1)
np.hstack((X, np.ones((n,1))))              # bias בסוף     (HW3) ← שונה!
np.concatenate((np.ones((n,1)), X), axis=1) # שקול ל-hstack
np.vstack([X_left, X_right])                # ערימה אנכית
np.vstack(X_folds[:i] + X_folds[i+1:])      # איחוד folds    (HW4)
np.array_split(X, n_folds)                  # פיצול ל-folds
```
**הסדר קובע מה `w[0]` ומה `w[-1]`** — משפיע על `w_star[1:]` ברגולריזציה.

### רדוקציה וסטטיסטיקה

```python
np.sum  np.mean  np.max  np.min  np.std  np.var  np.median
np.argmax(scores, axis=1)     # אינדקס המקסימום → OvA (HW3)
np.argmin(distances, axis=0)  # שיוך לצנטרואיד   (HW6)
np.argsort(distances)[:k]     # k השכנים הקרובים  (HW1)
np.unique(labels)                              # ערכים ייחודיים ממוינים
np.unique(labels, return_counts=True)          # (values, counts) ← HW2/HW5
np.all(labels == labels[0])   np.any(mask)
np.cov(data, rowvar=False, ddof=0)
```

### לוגי / תנאי

```python
np.where(y == self.class_names[0], 0, 1)   # מיפוי תוויות ל-{0,1}  (HW3)
np.where(y == 0, -1, y)                    # מיפוי ל-{-1,1}        (HW4)
np.where(probs >= t, 1, 0)                 # סף ל-ROC              (HW3)
np.where(count == max_count)[0]            # אינדקסים שמקיימים תנאי — ⚠️ ה-[0]!
mask = (a > tol) & (a < C - tol)           # ⚠️ & ולא and, וסוגריים חובה
np.maximum(0, margins)                     # hinge — elementwise
np.max(margins)                            # ⚠️ שונה! מקסימום של המערך כולו
np.sign(w)                                 # תת-גרדיאנט של L1
np.abs(w)                                  # |w|
```

### מתמטיקה

```python
np.exp  np.log  np.log2  np.sqrt  np.power(a, b)  np.pi
np.linalg.norm(v)                    # נורמה L2
np.linalg.norm(X - x, axis=1)        # מרחק פר-שורה         (HW1 KNN)
np.linalg.norm(X - c, ord=p, axis=1) # מרחק L_p              (HW6)
np.linalg.inv(A)      np.linalg.det(A)      np.linalg.pinv(A)  # ⚠️ אסור ב-HW1
```

### אקראיות

```python
np.random.seed(1)                            # לפני כל שימוש באקראיות
np.random.permutation(X.shape[0])            # ערבוב לפני epoch
np.random.choice(X.shape[0], size=k, replace=False)   # דגימה בלי החזרה (HW6)
np.random.randn(p)                           # נורמלי סטנדרטי
np.random.random((p, 1))                     # אחיד [0,1)
np.random.shuffle(data_Xy)                   # in-place! מערבב את המקור
rng = np.random.default_rng(seed)            # API חדש (HW4)
```

---

## 5. קטעי קוד ליבה — לפי נושא

### רגרסיה לינארית + GD (HW1)

```python
def add_bias_feature(X):
    n = X.shape[0]
    return np.hstack((np.ones((n, 1)), X))

def compute_mean_squared_error(X, y, w):
    n = X.shape[0]
    perror = X @ w - y
    return (perror.T @ perror) / n          # = np.mean(perror ** 2)

def gradient_descent(X, y, w, eta, num_iters):
    w = w.copy()
    J_history = []
    n = X.shape[0]
    for _ in range(num_iters):
        gradient = (2 / n) * X.T @ (X @ w - y)      # ← הנוסחה שחייבים לדעת
        w = w - eta * gradient
        J_history.append(compute_mean_squared_error(X, y, w))
    return w, J_history
```

עצירה לפי נורמת גרדיאנט:
```python
if np.linalg.norm(gradient) < epsilon:
    break
```

Pseudo-inverse (בלי `np.linalg.pinv`):
```python
w_star = np.linalg.inv(X.T @ X) @ X.T @ y
```

Mini-batch:
```python
for _ in range(num_epochs):
    shuffled_indices = np.random.permutation(X.shape[0])
    X_shuffled, y_shuffled = X[shuffled_indices], y[shuffled_indices]
    for i in range(0, X.shape[0], batch_size):
        X_batch = X_shuffled[i:i + batch_size]
        y_batch = y_shuffled[i:i + batch_size]
        # עדכון w על הבאץ'
    J_history.append(compute_mean_squared_error(X, y, w))   # ← פעם אחת ל-epoch
```

LASSO (תת-גרדיאנט) ו-Ridge:
```python
grad_lasso = (2/n) * X.T @ (X @ w - y) + lmda * np.sign(w)
grad_ridge = (2/n) * X.T @ (X @ w - y) + 2 * lam * w        # לרוב בלי w[0]
w_ridge    = np.linalg.inv(X.T @ X + lam * np.eye(p)) @ X.T @ y
```

KNN:
```python
for x in X_test:
    distances = np.linalg.norm(X_train - x, axis=1)    # ← axis=1
    nearest_indices = np.argsort(distances)[:k]
    y_pred.append(np.mean(y_train[nearest_indices]))
```

### עצי החלטה (HW2)

```python
labels = data[:, -1]
_, count = np.unique(labels, return_counts=True)
p = count / len(labels)

gini    = 1.0 - np.sum(p ** 2)
entropy = -np.sum(p * np.log2(p))
```

פיצול ו-goodness:
```python
for value in np.unique(data[:, feature]):
    groups[value] = data[data[:, feature] == value]

weighted_impurity = 0.0
split_info = 0.0
for subset in groups.values():
    weight = subset.shape[0] / data.shape[0]
    weighted_impurity += self.impurity_func(subset) * weight
    if self.gain_ratio and weight != 0:
        split_info -= weight * np.log2(weight)

goodness = parent_impurity - weighted_impurity
if self.gain_ratio and split_info != 0:
    goodness /= split_info        # Gain Ratio = Information Gain / Split Info
```

חיזוי רוב עם שובר-שוויון לאינדקס הנמוך:
```python
unique_labels, count = np.unique(labels, return_counts=True)
candidates = np.where(count == np.max(count))[0]
pred = unique_labels[candidates[0]]
```

### רגרסיה לוגיסטית (HW3)

```python
def sigmoid(z):
    return 1 / (1 + np.exp(-z))

class_1_prob = 1 / (1 + np.exp(-X.dot(self.w_)))

# מיפוי תוויות ל-{0,1} — תמיד לפני האימון
self.class_names = np.unique(y)
y_01 = np.where(y == self.class_names[0], 0, 1)

# הגרדיאנט של BCE — ⚠️ שימו לב: אין סיגמואיד' בנוסחה, זה פשוט (p - y)
gradient = X.T.dot(y_pred_prob - y_01) / X.shape[0]
self.w_ -= self.learning_rate * gradient

# BCE loss
loss = -np.mean(y_01 * np.log(p) + (1 - y_01) * np.log(1 - p))

# התכנסות
if abs(self.loss_history_[-2] - self.loss_history_[-1]) < self.eps:
    break
```

מטריקות:
```python
tp = int(np.sum((y_true == pos) & (y_pred == pos)))
fp = int(np.sum((y_true != pos) & (y_pred == pos)))
tn = int(np.sum((y_true != pos) & (y_pred != pos)))
fn = int(np.sum((y_true == pos) & (y_pred != pos)))

tpr = tp / (tp + fn)          # recall
fpr = fp / (fp + tn)
precision = tp / (tp + fp)
accuracy  = (tp + tn) / total
f1 = 2 * precision * tpr / (precision + tpr)
```

ROC ו-One-vs-All:
```python
prob_thresholds = np.arange(0, 1, 0.01)
y_pred_binary = np.where(positive_class_probs >= t, 1, 0)

scores[:, j] = classifier.predict_proba(X)          # (n_samples, n_classes)
y_pred = self.classes_[np.argmax(scores, axis=1)]   # ← axis=1
```

### SVM (HW4)

```python
n = X.shape[0]
margins = 1.0 - y * raw_predictions             # y*(<w,x>+w0) → margin
reg_term   = 0.5 * np.sum(self.w ** 2)
hinge_term = self.C / n * np.sum(np.maximum(0, margins))
loss = reg_term + hinge_term

violate_mask = (margins > 0).astype(float)      # מי מפר את המרג'ין
dw  = self.w - self.C / n * (X.T @ (y * violate_mask))
dw0 = -self.C / n * np.sum(y * violate_mask)

y_pred = 2.0 * (raw_predictions >= 0) - 1.0     # ← טריק המרה ל-{-1,1}
y_pred = np.sign(z_pred)                        # חלופה שמופיעה במבחנים
```

QP הדואלי:
```python
y_col = y.reshape(-1, 1)
P = (y_col @ y_col.T) * K              # P_ij = y_i·y_j·K(x_i,x_j)  — ⚠️ * ולא @
q = -np.ones(n)
G = np.vstack([np.eye(n), -np.eye(n)])              # 0 ≤ λ ≤ C
h = np.concatenate([self.C * np.ones(n), np.zeros(n)])
A = y.reshape(1, -1)                                # Σ λ_i·y_i = 0
b = np.zeros(1)
```

קרנלים:
```python
# פולינומי
(gamma * (x @ z.T) + coef0) ** degree

# RBF — ⚠️ הטריק של פתיחת ריבוע המרחק
X_norm = np.sum(x ** 2, axis=1)[:, None]     # (n,1)
Z_norm = np.sum(z ** 2, axis=1)[None, :]     # (1,m)
distances = X_norm + Z_norm - 2.0 * (x @ z.T)
K = np.exp(-gamma * distances)
```

Cross-validation:
```python
X_folds = np.array_split(X, n_folds)
for i in range(n_folds):
    X_val = X_folds[i]
    X_train = np.vstack(X_folds[:i] + X_folds[i+1:])     # ← איחוד הרשימות
    clf = copy.deepcopy(classifier)                       # ⚠️ deepcopy!
    clf.fit(X_train, y_train)
    accuracy_i = np.mean(clf.predict(X_val).ravel() == y_val.ravel())
```

### Bayes / MLE (HW5)

```python
# Poisson: log P(X=k) = k·log(λ) − λ − log(k!)
log_p = k * np.log(rate) - rate - log_factorial
lambda_mle = np.mean(samples)

# רווח סמך: λ ± z·sqrt(λ/n)
z = statistics.NormalDist().inv_cdf(1 - alpha / 2)
standard_error = math.sqrt(lambda_mle / n)

# נורמלי חד-ממדי
p = (1 / (std * np.sqrt(2*np.pi))) * np.exp(-0.5 * ((x - mean)/std)**2)

# נורמלי רב-ממדי
d = len(mean)
x_minus_mean = np.array(x) - np.array(mean)
exponent = -0.5 * x_minus_mean.T @ np.linalg.inv(cov) @ x_minus_mean
denominator = np.power(2*np.pi, d/2) * np.sqrt(np.linalg.det(cov))
pdf = np.exp(exponent) / denominator

# fit — הדפוס שחוזר בכל המחלקות
class_data = dataset[dataset[:, -1] == self.class_value]
self.prior = len(class_data) / len(dataset)
self.means = np.mean(class_data[:, :-1], axis=0)              # ← axis=0
self.stds  = np.std(class_data[:, :-1], axis=0, ddof=0)       # MLE
self.cov   = np.cov(class_data[:, :-1], rowvar=False, ddof=0) # ⚠️ rowvar=False

# MAP
joint_prob = self.get_prior() * self.get_instance_likelihood(x)
pred = 0 if posterior_0 > posterior_1 else 1

# Laplace smoothing: (n_ij + 1) / (n_y + |V_j|)
self.probabilities[(i, value)] = (count + 1) / (len(class_data) + len(self.feature_values[i]))
```

### k-means ו-GMM (HW6)

```python
# אתחול
indices = np.random.choice(X.shape[0], size=k, replace=False)
centroids = X[indices]

# מרחקים — shape (k, num_pixels)
distances = np.zeros((k, X.shape[0]))
for i, centroid in enumerate(centroids):
    distances[i] = np.linalg.norm(X.astype(np.float64) - centroid, ord=p, axis=1)

cluster_assignments = np.argmin(distances, axis=0)     # ⚠️ axis=0 כי (k, n)

# עדכון
for j in range(k):
    cluster_pixels = X[cluster_assignments == j]
    if len(cluster_pixels) > 0:
        new_centroids[j] = np.mean(cluster_pixels, axis=0)
    else:
        new_centroids[j] = X[np.random.choice(X.shape[0])]   # אשכול ריק

# WCSS
min_distances = distances[cluster_assignments, np.arange(X.shape[0])]
WCSS = np.sum(min_distances ** p)
```

GMM / EM:
```python
x = np.reshape(x, (-1, 1))                     # (n,1) — קריטי ל-broadcasting
prob = (1/(sigma*np.sqrt(2*np.pi))) * np.exp(-0.5*((x - mu)/sigma)**2)   # (n,k)

prob = np.sum(weights * comp_pdfs, axis=1, keepdims=True)   # gmm_pdf → (n,1)

# E-step
weighted_pdfs = self.weights * norm_pdf(X, self.mus, self.sigmas)
self.responsibilities = weighted_pdfs / np.sum(weighted_pdfs, axis=1, keepdims=True)

# M-step
N_k = np.sum(self.responsibilities, axis=0)                 # ← axis=0, (k,)
self.weights = N_k / X.shape[0]
self.mus     = np.sum(self.responsibilities * X, axis=0) / N_k
self.sigmas  = np.sqrt(np.sum(self.responsibilities * (X - self.mus)**2, axis=0) / N_k)

# loss = negative log likelihood
c = -np.sum(np.log(self.pdf(X)))

# Naive Bayes GMM — MAP בלוגים
log_posteriors[:, i] = np.log(self.prior[cls])
log_posteriors[:, i] += np.log(pdfs.flatten())
best_class_indices = np.argmax(log_posteriors, axis=1)
```

---

## 6. שלד ה-CV שחוזר כמעט בכל מבחן

זה הקטע שהכי כדאי לשנן — הוא הופיע במבחנים A, B ו-C עם וריאציות:

```python
def best_param_cv(X, y, param_values, k=5):
    n = X.shape[0]                                        # ← [0]! לא [1]
    best_param = None
    min_cv_risk = np.inf                                  # ← inf, ומשווים עם <
    for param in param_values:
        lo_risk = []
        for i in range(k):
            left_out_indices = np.arange(n)[i::k]         # fold i
            mask = np.ones(n, dtype=bool)
            mask[left_out_indices] = False
            X_train, y_train = X[mask],  y[mask]
            X_val,   y_val   = X[~mask], y[~mask]
            w_star = solve(X_train, y_train, param)
            y_pred = X_val @ w_star                       # ← val, לא train
            risk = np.sum((y_val - y_pred) ** 2)          # ← y_val, ובלי עונש
            lo_risk.append(risk)
        if np.mean(lo_risk) < min_cv_risk:                # ← mean, ו-<
            min_cv_risk = np.mean(lo_risk)                # ← mean, לא sum
            best_param = param
    return best_param
```

**איך זה נבדק בפועל:** בשלושת מועדי 2025 זו הייתה אותה שאלה עם פותר מתחלף —
`solve_ridge_regression` (א׳), `minimize_hinge_SVM` (ב׳), `solve_lasso` (ג׳).
חמש נקודות התורפה המסומנות הן בדיוק השגיאות שנשתלו.

הערה על ה-bias: מועד ב׳ שתל `X = np.concatenate([np.ones((n,1)), X], axis=1)`
כשגיאה — **ב-SVM לא מוסיפים עמודת bias**, כי `w0` הוא פרמטר נפרד. ברגרסיה כן.
