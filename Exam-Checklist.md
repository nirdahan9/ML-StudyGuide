# ✅ צ׳קליסט למידה למבחן — Machine Learning from Data

> **קורס:** CS3141 "Machine Learning from Data" (פרופ׳ Ilan Gronau ו-ד״ר Alon Kipnis).
> **מקורות שנסרקו:** כל 13 קבצי ההרצאות (`Lectures-md/`), כל 11 קבצי התרגולים (`Recitations-md/`), תרגול הכנה למבחן (Rec 13), 3 מבחני 2025 עם פתרונות + 3 מבחני תרגול (`Exams-md/`), וקובץ הסיכום המרכזי `MASTER.md`.
> **מבנה המבחן:** 5 שאלות של 25 נק׳ כל אחת, עונים על 4 מתוך 5 (3 שעות). כל שאלה = יחידת לימוד אחת, לרוב עם חלק חישובי-ידני + הוכחה קצרה + קריאה/תיקון קוד NumPy/sklearn.
>
> **איך משתמשים:** עוברים נושא-נושא ומסמנים `[x]` כשאתם יכולים לפתור תרגיל בנושא **בלי** להסתכל בפתרון. סעיף שאתם לא בטוחים בו — סמנו והחזירו אליו.
> **הערת היקף:** כל נושא ברשימה נלמד בקורס ונמצא בחומר הבחינה. נושאים שנלמדו אך **הוצאו במפורש** מהמבחן (PCA/LDA / הפחתת מימד) מרוכזים בסוף הקובץ תחת "מחוץ לחומר" — הם **לא** חלק מהצ׳קליסט.

---

## 🧰 חלק א׳ — יסודות: אופטימיזציה ורגרסיה

### יחידה 1 — מבוא ל-Machine Learning  ·  *(ML01 ח״א)*
- [x] ML מול תכנות מסורתי; מתי ולמה משתמשים ב-ML; היכן ML "זורח"
- [x] יישומים לדוגמה: זיהוי spam, OCR, גורמי סיכון (prostate cancer), אתגר Netflix
- [x] Learning essentials — מרכיבי בעיית למידה
- [x] טרמינולוגיה ונוטציה: instance, features $x$, label $y$, training set $D=\{(x_i,y_i)\}_{i=1}^n$, $p$ תכונות
- [x] Regression מול Classification; Supervised מול Unsupervised
- [x] Performance evaluation (הצגה ראשונית)

### יחידה 2 — אופטימיזציה ו-Gradient Descent  ·  *(ML01 ח״ב + Rec 01–02 ח״ב)*  ⚙️ *כלי שחוזר כמעט בכל יחידה*
- [x] מזעור פונקציה רב-מימדית $f:\mathbb{R}^d\to\mathbb{R}$: $\min$ מול $\arg\min$; מינימום מקומי מול גלובלי
- [x] מזעור 1-D: אלגוריתם ירידה לפי נגזרת; גודל הצעד (learning rate) $\eta$
- [x] Calculus recap: נגזרת חלקית, gradient $\nabla f$, נגזרת כיוונית $D_u f = u^\top\nabla f$ **(כולל הוכחה)**
- [ ] כיוון הירידה התלולה (steepest descent) דרך אי-שוויון Cauchy–Schwartz
- [ ] אלגוריתם Gradient Descent; תפקיד $\eta$ (התכנסות מול divergence)
- [x] מזעור אנליטי (closed-form) ע״י $\nabla f = 0$
- [x] אופטימיזציה קמורה (convex): מינימום מקומי = גלובלי
- [ ] **תרגול:** GD על ריבועית דו-מימדית ביד (איטרציות, השוואת $\eta$)
- [ ] **תרגול:** GD ממדי גבוה ($d=10$); נורמת הגרדיאנט לאורך האיטרציות
- [ ] **תרגול:** פתרון אנליטי דרך מערכת לינארית $Ax=b$
- [ ] **תרגול:** צורה ריבועית כללית $f(x)=x^\top Ux - v^\top x$ עם $\nabla f = 2Ux - v$
- [ ] **תרגול:** פונקציה לא-קמורה — נקודת ההתחלה קובעת לאיזה מינימום מתכנסים

### יחידה 3 — רגרסיה לינארית + K-NN  ·  *(ML01 ח״ג, ML02 ח״א + Rec 01–02 ח״ג)*
- [x] רגרסיה חד-תכונתית; Database matching → Nearest Neighbor → **K-NN**
- [x] **K-Nearest Neighbors** לרגרסיה (curve fitting); בחירת $K$; השפעת סקיילינג/נרמול תכונות
- [x] מודל לינארי $\hat y = w^\top x$; **bias trick** ($x_0=1$)
- [x] דוגמאות: מחירי דירות, מכירות מול פרסום, רמות PSA
- [x] נוטציה וגאומטריה של רגרסיה לינארית
- [x] **Squared Error Loss** $J(w;D)$; Least Squares
- [ ] גרדיאנט של loss ה-LS **(גזירה מלאה)**
- [x] צורה וקטורית/מטריצית: $\frac1n\lVert Xw-y\rVert^2$, גרדיאנט $\frac2n X^\top(Xw-y)$
- [x] פתרון אנליטי / pseudoinverse: $w^*=(X^\top X)^{-1}X^\top y$
- [ ] Trade-off סיבוכיות: GD מול פתרון אנליטי
- [x] **Pearson's correlation** $r$ ומגבלותיו
- [x] **רגרסיה פולינומית** (דרך רגרסיה לינארית; במימדים גבוהים)
- [x] **תרגול:** דוגמת מחירי דירות — איטרציות GD עם אריתמטיקה מטריצית מלאה
- [x] **תרגול:** **Mini-Batch GD** (epochs, batches, Epoch 1 מפורט)
- [ ] **תרגול:** normal equations / pseudoinverse ביד; השוואת התכנסות full-batch מול mini-batch
- [ ] **[מבחן]** רגרסיה עם **regularization** — Ridge / LASSO / weighted (מבוסס על GD + צורה ריבועית + איבר עונש $\lVert w\rVert^2$; Ridge = augmented least squares; LASSO = sign-gradient)

### יחידה 4 — הערכת מודל והכללה (Model Evaluation)  ·  *(ML02 ח״ב)*  📏 *מושגים שחוזרים בכל מסווג*
- [ ] מסגרת ה-ML (framework); loss, empirical risk, **ERM**
- [ ] Generalization error (train מול test)
- [x] Train/Test split; **overfitting** וסיבוכיות מודל (דוגמת רגרסיה פולינומית)
- [x] Train / Validation / Test split — ולמה אסור לבחור היפר-פרמטרים על ה-test
- [ ] **Cross Validation (m-fold)** — אלגוריתם + דוגמה מפורטת (5-fold); CV לרגרסיה פולינומית

---

## 🎯 חלק ב׳ — סיווג מונחה (Supervised Classification)

### יחידה 5 — עצי החלטה (Decision Trees)  ·  *(ML03 + Rec 03–04)*
- [x] בעיות סיווג; Regression מול Classification; דוגמאות (חתולים, tennis)
- [x] אימון מסווג
- [x] מבנה עץ; סיווג בעזרת עץ; מטרת בניית העץ
- [x] דוגמת בנייה מלאה — Tennis ($n=14$)
- [ ] אלגוריתם הבנייה (מבוסס queue)
- [x] **Impurity:** הגדרה ותכונות נדרשות; Impurity reduction
- [x] **Gini impurity**
- [ ] **Entropy (Shannon):** אנטרופיה מקסימלית **(טענה + הוכחה)**; אנטרופיה כמדד impurity → **Information Gain**; בניית עץ tennis מלא לפי IG
- [ ] Attribute costs; **Split information**; **Gain Ratio**
- [x] **תכונות רציפות:** discretization; dynamic splitting (ספים דינמיים); חלוקת מרחב רציף
- [ ] Empirical risk ו-**0-1 loss**; overfitting בעצים
- [ ] מניעת overfitting: כיוון היפר-פרמטרים; CV לעצים; **Pre-pruning** (early stopping); **Post-pruning**
- [ ] **תרגול:** סיווג עם עץ נתון; impurity/IG/gain-ratio ביד; trace בנייה שלב-אחר-שלב; train מול test error
- [ ] **תרגול:** תכונות רציפות ב-$\mathbb{R}^2$ — split מיטבי לפי entropy (חישוב כל הספים); עצי עומק-2; עצי עומק מינימלי; הגעה ל-0 שגיאת אימון
- [ ] **תרגול:** **LOOCV** — דוגמה מפורטת

### יחידה 6 — סיווג לינארי: יסודות  ·  *(ML04–05 ח״א + Rec 05)*
- [x] Setup של סיווג; binary classification; **binary linear classification**
- [x] Linear classification מול linear regression
- [x] **גאומטריה — 4 תצפיות (עם הוכחות):**
  - [x] כל כיוון במישור $H_{(w_0,w)}$ אורתוגונלי ל-$w$
  - [x] מרחק המישור מהראשית $=\dfrac{|w_0|}{\lVert w\rVert}$
  - [x] מרחק נקודה $x'$ מהמישור $=\dfrac{|w^\top x'+w_0|}{\lVert w\rVert}$
  - [x] "כיוון" הסיווג; ניסוח עם bias trick
- [x] מסווג **LMS** (סיווג דרך רגרסיה); MSE loss לסיווג; למה LMS לא אידיאלי (מקרה כישלון)
- [x] **Linear separability**
- [x] **אלגוריתם Perceptron:** setup ומטרה; האלגוריתם; גאומטריית העדכון; Perceptron מול GD; GD ל-LMS; Perceptron כמו MB-GD (batch=1); **התכנסות Perceptron**
- [ ] **תרגול:** empirical risk של 4 מסווגים; גזירת משקולות מפרידות; separability
- [ ] **תרגול:** trace מלא של Perceptron; התכנסות על נתונים לא פריקים
- [ ] **תרגול:** צעד GD של LMS ביד; התכנסות (min MSE ≠ המפריד הטוב ביותר)

### יחידה 7 — Logistic Regression והערכת מסווגים  ·  *(ML04–05 ח״ב + Rec 05, Rec 06)*
- [x] מסווג הסתברותי; log-odds לינארי → **sigmoid**; היפוך log-odds; הפונקציה הלוגיסטית; שליטה בצורת ה-sigmoid
- [x] **Binary Cross Entropy (BCE) loss:** הגדרה ומוטיבציה; רקע entropy/cross-entropy
- [ ] **GD ל-LoR:** מזעור BCE; נגזרת ה-sigmoid; הנגזרת החלקית ה-$j$; **הגרדיאנט המלא (גזירה מלאה)**; האלגוריתם; קמירות; demos (תכונה אחת/שתיים); התכנסות
- [ ] השוואת כללי עדכון: Perceptron / LMS / LoR
- [ ] **Regularization** — הוספת איבר $\lVert w\rVert^2$ ל-BCE
- [ ] **מדדי הערכה:** סוגי שגיאה TP/FP/TN/FN; trade-off FP↔FN; כיוון סף הסיווג
- [ ] **KPIs:** Accuracy, Recall/**TPR**, **FPR**, Precision/**PPV**, **F1**
- [ ] **עקומות ROC ו-PR**, **AUC**
- [x] **Multi-class:** **One-vs-All (OvA)**; שילוב מסווגי OvA; דוגמת MNIST
- [ ] **תרגול (05):** צעד GD של LoR ביד; התכנסות על נתונים פריקים/לא-פריקים
- [x] **תרגול (06):** confusion matrix; KPIs ל-3 בדיקות COVID; טבלת סף מלאה (13 שורות) → ROC (AUC 0.677) + PR; השפעת class-imbalance; רגישות עקומת PR; **שאלת מבחן** (ROC ע״י הזזת סף 1-D, AUC=0.96)

### יחידה 8 — Max Margin, אופטימיזציה עם אילוצים ו-SVM  ·  *(ML06, ML07 + Rec 07)*  🧮 *היחידה המתמטית הכבדה ביותר*
- [x] **Max Margin:** margins; מרחק מהמישור; margins של מסווג; מסווג max-margin; בעיית max-margin → $\min\lVert w\rVert$
- [x] **Hinge loss:** החלפת אילוצים ב-loss; hinge loss; מזעור risk עם hinge; דוגמאות margin violation; גרדיאנט של hinge; **sub-gradient descent**; תפקיד $C$
- [ ] Perceptron כ-sub-gradient descent על shifted hinge loss
- [x] **אופטימיזציה עם אילוצים:** basics ונוטציה; **הלגראנז׳יאן** ומכפילי Lagrange
- [x] אילוץ שוויון יחיד: תנאי הגרדיאנט **(+ הוכחה)**; דוגמאות שימוש (כולל חסם אנטרופיה $H(p)\le\log k$)
- [x] מספר אילוצי שוויון; **ניסוח Min-Max** (הוכחת שקילות)
- [x] **Complementary slackness**; **בעיה דואלית** (max-min); **weak duality** (dual $\le$ primal); ניסוח primal-dual
- [ ] **תנאי KKT**
- [x] **SVM:** לגראנז׳יאן של max-margin; ניסוח primal-dual; נגזרות חלקיות; KKT → $w=\sum_i\lambda_i y_i x^{(i)}$
- [x] **Support Vectors** (וכמה דגימות ב-support)
- [ ] **Dual Perceptron**; **Dual SVM** (גזירה מלאה); primal-dual SVM
- [ ] **Soft Margins:** משתני slack $\xi_i$, $\lambda_i\in[0,C]$; SVM primal ו-dual עם soft margins
- [x] **תרגול:** קו max-margin ביד (margin $\tfrac{1}{\sqrt2}$); התאמת גרפים ל-$C\in\{0.01,1,100\}$
- [x] **תרגול:** hinge loss ו-soft margins; max-entropy דרך הלגראנז׳יאן (הוכחה)
- [ ] **תרגול:** בעיית המאפייה (Bakery) — אילוצי אי-שוויון + KKT + ניתוח 4 מקרים של complementary slackness

### יחידה 9 — סיווג לא-לינארי ו-Kernels  ·  *(ML08a + Rec 08a)*
- [x] גבולות החלטה לא-לינאריים; **מיפוי למימד גבוה** (דוגמאות: קטע/מעגל/היפרבולה עם גזירת משקולות); ניסוח כללי
- [ ] Rational varieties; **התפוצצות מימדית** $N=\binom{p+r}{r}$
- [x] **Kernel functions:** הרעיון; הגדרה; **kernel ריבועי** $(1+u^\top v)^2$ **(+ הוכחה)**; polynomial kernels; **RBF kernel**
- [x] שימוש ב-kernel ב-dual Perceptron וב-dual SVM
- [ ] **משפט Mercer**; kernels נפוצים ב-sklearn; **משפט Cover**
- [x] **תרגול:** בחירת מיפויים (נתונים מעגליים, XOR); הוכחת פיתוח ה-kernel הריבועי
- [ ] **תרגול:** הרצה מלאה של **dual Perceptron עם מטריצת kernel**; סיווג דגימה שרירותית
- [ ] **תרגול:** היפר-פרמטר $\gamma$ של RBF; RBF עם hard/soft margins; כיוון היפר-פרמטרים ל-SVM (grid search, MNIST)

---

## 🎲 חלק ג׳ — מודלים הסתברותיים

### יחידה 10 — הסתברות, MLE ואמידה פרמטרית  ·  *(ML09 + Rec 09)*
- [x] **Recap הסתברות:** מרחב מדגם, מאורעות, אקסיומות/פעולות, משתנה מקרי, תוחלת, שונות/סטיית תקן, הכלה-הפרדה, הסתברות מותנית, מאורעות בלתי-תלויים, **כלל בייס**
- [x] סיווג הסתברותי (דוגמת Iris); "מעבר לסיווג"
- [x] אמידה פרמטרית; דוגמת CTR
- [ ] **Likelihood**; **MLE**; **MLE לבינומי** ($\hat p = x/n$, גזירה מלאה); CTR בשני מרווחי זמן; **Log-likelihood**
- [ ] **התפלגות נורמלית:** מודל packet rate; ההתפלגות הנורמלית; **MLE של נתונים נורמליים** ($\mu, V$); דוגמה נומרית
- [x] **Multivariate Gaussians:** התפלגות רציפה רב-מימדית; הגדרה; דוגמאות 2D; **fitting** ($\hat\mu, \hat\Sigma$)
- [x] **אמידה לא-פרמטרית:** **KDE** (Gaussian Kernel Density Estimation); parametric מול non-parametric
- [x] LoR revisited: **LoR log-likelihood** ≡ מזעור BCE
- [x] **תרגול:** recap הסתברות + דוגמת בייס (survey); **קזינו RUNI** (החלטה לפי likelihood מול posterior, סף prior, עד כמה ה-prior יכול להיות לא-מאוזן)
- [x] **תרגול:** MLE של multivariate Gaussian ביד; marginals חד-מימדיים; מקדם קורלציה $\rho$; מה קורה כשהקורלציה 0

### יחידה 11 — רווחי סמך (Confidence Intervals)  ·  *(ML11 ח״א = ML10 ח״ב)*
- [x] הגדרת CI (כיסוי $1-\alpha$)
- [x] **CI לתוחלת נורמלית:** התפלגות ה-MLE $\hat\mu$; standardization; **Student's t**; פרוצדורת 3 השלבים + דוגמה מפורטת (packet rates)
- [x] כשהמודל לא נורמלי → **CLT**
- [x] **CI ל-classification risk** (שונות Bernoulli); הפרוצדורה; דוגמה מפורטת (11/100 שגיאות → CI $[0.049, 0.171]$)

### יחידה 12 — סיווג בייסיאני (Bayesian Classification)  ·  *(ML10 ח״א + Rec 10)*
- [x] סיווג הסתברותי; הסתברויות joint ו-conditional; Iris; MLE חד-משתני (univariate)
- [x] **Prior ו-Posterior**; חוק בייס (דוגמת בדיקת COVID)
- [x] **חיזוי MAP** (Maximum A-posteriori) + דוגמה
- [x] אימון מסווג בייסיאני
- [x] **Classification risk**; **מטריצת loss**; expected risk; דוגמת loss; השפעת ה-loss וה-priors (MAP ו-ML כמקרים פרטיים)
- [ ] **מודל של מספר תכונות:** **GDA** (Gaussian Discriminant Analysis); fitting multivariate Gaussians; GDA מול LDA — ספירת פרמטרים; product of marginals
- [x] **Naïve Bayes:** אי-תלות מותנית (דוגמאות + הגדרה); Naïve Bayes; דוגמת COVID מפורטת; מגבלות; תכונות תלויות מותנית; NB מול GDA
- [ ] **תרגול:** סיווג צמחים (MOED A 2025); אימון full-Bayes מול naïve-Bayes מטבלה (counts, priors, conditionals)
- [x] **תרגול:** חיזוי דגימות חדשות (full מול naïve); ניתוח NB; השפעת ה-prior; classification loss
- [ ] **תרגול:** **zero counts → Laplace smoothing** (נוסחה + טבלה מוחלקת מול לא-מוחלקת)

---

## 🔍 חלק ד׳ — למידה לא-מונחית (Unsupervised)

### יחידה 13 — אשכול (Clustering)  ·  *(ML11 ח״ב + Rec 11)*
- [x] Unsupervised learning ו-clustering; דוגמאות (מידות חולצות, מודולים פונקציונליים ב-PPI)
- [x] **מדדי דמיון ומרחק:** similarity/discrepancy; **distance metrics**; נורמות $L_p$ וכדורי היחידה שלהן; אקסיומות מטריקה
- [x] Region-growing / DBSCAN (הערה); שיקולים עיקריים
- [x] **K-Means:** הגדרת clustering ו-**WCSS**; אלגוריתם **Lloyd**; demos ($k=2$, $k=4$); **Voronoi sets** / גבולות אשכול
- [x] סיבוכיות K-means; **התכנסות** (סקירה + **הוכחה**); התכנסות לא-יחידה
- [x] **BCSS**; **פירוק Sum-of-Squares** (TSS = WCSS + BCSS, **+ הוכחה**); אשכולות ריקים (ותיקון)
- [x] **בחירת $K$:** דוגמת דחיסת תמונה; השפעת $K$ על WCSS; **שיטת המרפק (elbow)**; **Silhouette coefficient**
- [x] **אשכול היררכי / Agglomerative:** האלגוריתם; **4 מדדי linkage**; דוגמה מפורטת (single linkage); בחירת מספר אשכולות; **dendrograms** / עצים אבולוציוניים
- [x] **תרגול:** K-means ב-sklearn (inits, inertia, $K=3$ "שגוי", elbow ב-$k=4$); Voronoi; אתחולים אקראיים מרובים; silhouette (פרשנות)
- [x] **תרגול:** **Weighted K-Means — שאלת מבחן** (הרצות מלאות, הוכחות על שיוכים והתכנסות)

### יחידה 14 — GMM ו-EM  ·  *(ML12 + Rec 12)*
- [x] מוטיבציה (Old Faithful); נתונים multi-modal
- [x] **Gaussian Mixture Model (GMM):** הגדרה; דוגמה; **GMM likelihood**; למה MLE קשה
- [x] **GMM ו-Generalized K-Means:** clustering ומודלי תערובת; uniform isotropic GMM; labels כפרמטרים (ו-WCSS); K-means מול GMM; generalized K-means
- [x] **אלגוריתם EM:** K-means revisited; עדכון מבוסס-posterior; **E-step (responsibilities)** + **M-step (עדכוני פרמטרים)**; EM ל-GMMs; EM על Old Faithful; מסגרת EM כללית; תכונות (התכנסות למקסימום מקומי); וריאנט מבוסס-MAP
- [x] **תרגול:** אשכול היררכי ביד (single מול complete linkage, מיזוגים לפי מטריצת מרחקים $L_1$, dendrograms)
- [x] **תרגול:** **שאלת מבחן GMM**
- [x] **תרגול:** **מודל שני-מטבעות (two-coin) EM** — complete-data likelihood, MLEs, סטטיסטיקות מספיקות, הרצת EM מלאה (כל ה-responsibilities + M-step)
- [x] **תרגול:** EM מול עדכונים מבוססי-MAP; EM ל-GMMs (responsibilities, עדכוני פרמטרים, דוגמה רצה)

---

## 🧩 מיומנויות רוחביות (נבדקות בכל שאלה במבחן)

- [ ] **קוד NumPy / sklearn:** קריאה, מילוי חוסר (fill-in), ותיקון באגים בקוד של GD / Cross-Validation / K-means / SVM solver (ראו `Exercises/numpy-exam-cheatsheet.md`)
- [x] **חישוב ידני מדויק** של איטרציות (GD, Perceptron, EM, K-means) ומטריצות
- [x] **הוכחות קצרות** בסגנון הקורס (גזירת גרדיאנטים, תנאי KKT, פירוק SoS, חסמי אנטרופיה)
- [x] **LOOCV / m-fold CV** כמסגרת הערכה החוצה מספר יחידות (עצים, K-NN, בחירת מודל)

---

## 📝 תרגול מבחן — לפי מה שהופיע בפועל (`Exams-md/`)

> כל מבחן: 5 שאלות (עונים על 4). השאלה הראשונה כמעט תמיד **רגרסיה לינארית** בווריאציה כלשהי.

- [ ] **Exam A 2025:** ridge regression (צורה ריבועית, GD, באגים בקוד CV) · clustering (K-means מול single-linkage ב-$L_1$) · decision trees (עומק מינימלי, הוכחת IG) · linear classification (Perceptron trace, טבלת ROC, קוד LoR) · Bayesian (naïve Bayes, טווחי prior, מטריצת loss)
- [ ] **Exam B 2025:** ridge כ-augmented least squares ($X', y'$) · הוכחות decision trees (Gini $\le\tfrac12$, split עם IG אפס) · logistic regression (separability, TPR/FPR) · **SVM** (max margin, התאמת גרפים ל-$C$, באגים בקוד CV) · **GMM + two-coin EM**
- [ ] **Exam C 2025:** **LASSO** (sign-gradient, צעד GD, באגים בקוד CV) · decision trees (stumps + LOOCV) · max-margin מול LMS · feature mappings · full-Bayes מול naïve-Bayes (3 מחלקות, cost matrix) · K-means (WCSS, טווח אתחול, מילוי קוד)
- [ ] **Mock 1:** weighted linear regression · עצים עם תכונות רציפות + gain ratio · **K-NN** (LOOCV, scaling, regression) · MLE + confidence intervals · model evaluation / overfitting
- [ ] **Mock 2:** mini-batch GD · Lagrange/KKT + SVM dual (support vectors, $\lambda$-ים) · dual Perceptron עם kernel על XOR · Laplace smoothing · silhouette + complete linkage
- [ ] **Mock 3:** GD learning-rate / התכנסות · One-vs-All + precision/recall/F1/PR · multivariate Gaussian MLE + GDA · EM על GMM חד-מימדי · weighted K-means
- [ ] **Rec 13 (ExamPrep):** רגרסיה (GD מול pinv, פונקציות loss חוקיות) · עצים (LOOCV, עומק XOR) · Perceptron round · K-NN + LOOCV · MAP/naïve Bayes · **5 שאלות אמריקאיות** (ענו בעצמכם)

---

## ⛔ מחוץ לחומר הבחינה (נלמד אך הוצא במפורש)

> לא לתרגל לקראת המבחן — מסומן כאן רק כדי לוודא שהצ׳קליסט מלא ולא "שכח" נושא.

- **הפחתת מימד לינארית — PCA ו-LDA** (הרצאה ML13 ח״א). מצוטט מ-**recap הקורס עצמו**: *"Dimensionality reduction — Not for exam this year"* / *"PCA + LDA. Not for exam this year."* אף אחד ממבחני 2025 או ממבחני התרגול לא בודק אותם.
- החלק המנהלי בתחילת Rec 01 (TAs, HW, Moodle/Piazza) — לא חומר לימוד.

---

*נבנה מסריקה מלאה של ההרצאות, התרגולים, מבחני 2025 ומבחני התרגול. אם נוסף חומר או השתנה היקף המבחן — עדכנו את הרשימה בהתאם.*
