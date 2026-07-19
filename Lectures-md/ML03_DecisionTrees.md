# Decision Trees

> Study notes based on the lecture slides `ML03_DecisionTrees.pdf` — CS3141: Machine Learning from Data (2026), Prof. Ilan Gronau & Dr. Alon Kipnis.

**Deck topics:** Classification • Decision trees • Impurity • Entropy and information gain • Attribute costs and gain ratio • Continuous features • Empirical risk and overfitting • Avoiding overfitting by pre- and post-pruning.

---

## 1. Classification Problems

### Regression vs. Classification

*Figure: training data as an $n \times p$ matrix (rows = instances/samples, columns = features, plus a label column $y_i$); a Training/Learning arrow produces a Model, which maps a test sample $x$ to a predicted label $\hat{y}$.*

- In **regression problems**, the label $y$ and features $x_1 \dots x_p$ are numeric values (typically $\mathbb{R}$ or a subset of $\mathbb{R}$).
  - The solution leads to an explicit function $f : \mathbb{R}^p \to \mathbb{R}$ (e.g., linear regression).
- In **classification problems**, the class label and (some of) the features are taken from a **finite unordered set** of values.

### Example 1 — Cat classification

Classify cats into one of three categories: "cute" / "nasty" / "neutral".

- **Class label** ($Y$): $y \in \{\text{Cute, Neutral, Nasty}\}$
- **Features / Attributes** ($X$):
  | Feature | Domain | Type |
  |---|---|---|
  | Gender | {Male, Female} | Discrete categorical |
  | Hair | {Gray, Black, Blond, Red, Brown} | Discrete categorical |
  | Eyes | {Blue, Brown, Green, Hazel, Yellow} | Discrete categorical |
  | Weight | $[0,25]$ kg | Continuous numeric |
  | Age | $[0,40]$ years | Continuous numeric |

### Example 2 — Playing tennis

Determine whether a given day is good or not for playing tennis.

- **Class label** ($Y$): $y \in \{\text{Yes, No}\}$ — binary label
- **Features / Attributes** ($X$), all discrete categorical:
  - Outlook $\in$ {Sunny, Overcast, Rain}
  - Temperature $\in$ {Hot, Mild, Cool}
  - Humidity $\in$ {Normal, High}
  - Wind $\in$ {Weak, Strong}

### Training a Classifier

- The training set typically covers a **portion** of the entire *instance space*.
- A **consistent model** correctly classifies all samples in the training set:
  $$\hat{y}\big(x^{(i)}\big) = y_i \quad \text{for } i = 1 \dots n$$
- An **agnostic model** provides the most accurate classification on the training set under some constraints (like the approximation in regression).

---

## 2. Decision Trees

### Tree structure

- Each **internal node** (+ root) is labeled by an **attribute** (feature).
- Each **branch** is labeled by a **value (or range)** of the attribute of the parent node.
- Each **leaf** is labeled by a **class label** (decision).

*Figure: example tree for the tennis problem — root "Outlook" with branches Sunny → "Humidity" node (Normal → "yes", High → "no"), Overcast → leaf "yes", Rain → "Wind" node (Weak → "yes", Strong → "no").*

### Using the tree for classification

- Example 1: (Outlook==Rain) AND (Wind==Strong) $\Rightarrow \hat{y} =$ "no"
- Example 2: (Outlook==Sunny) AND (Humidity==Normal) $\Rightarrow \hat{y} =$ "yes"

*(Each classification is a path from the root to a leaf following the branches that match the sample's attribute values.)*

### Decision tree construction — objective

- There are **many** trees that correctly classify all training samples (assuming no contradictions in the training set).
- Objective: construct a tree that provides **low classification error on the training set with few queries (small depth)**.
- This approach can be used to construct a *consistent classifier* or an *agnostic classifier* (by setting a cutoff to depth).

### Construction example — the Tennis training set ($n = 14$ days)

| Day | Outlook | Temperature | Humidity | Wind | PlayTennis ($y$) |
|---|---|---|---|---|---|
| 1 | Sunny | Hot | High | Weak | No |
| 2 | Sunny | Hot | High | Strong | No |
| 3 | Overcast | Hot | High | Weak | Yes |
| 4 | Rain | Mild | High | Weak | Yes |
| 5 | Rain | Cool | Normal | Weak | Yes |
| 6 | Rain | Cool | Normal | Strong | No |
| 7 | Overcast | Cool | Normal | Strong | Yes |
| 8 | Sunny | Mild | High | Weak | No |
| 9 | Sunny | Cool | Normal | Weak | Yes |
| 10 | Rain | Mild | Normal | Weak | Yes |
| 11 | Sunny | Mild | Normal | Strong | Yes |
| 12 | Overcast | Mild | High | Strong | Yes |
| 13 | Overcast | Hot | Normal | Weak | Yes |
| 14 | Rain | Mild | High | Strong | No |

Overall: 9 Yes / 5 No.

- **Splitting by Outlook:** root (9,5) → Sunny: (2 Yes, 3 No); Overcast: (4 Yes, 0 No) — **fully classified**; Rain: (3 Yes, 2 No).
- **Splitting by Humidity:** root (9,5) → Normal: (6 Yes, 1 No); High: (3 Yes, 4 No).
- Which attribute would we choose? If we formally quantify the **"goodness of a split"**, we could select the attribute that leads to the best split, then continue iteratively with the resulting children.

### Decision Tree Construction Algorithm

1. Initialize queue $Q$ with root node $v_{root}$ associated with **all** training samples.
2. While $Q$ isn't empty, do:
   1. Pop node $v$ out of $Q$, and let $S$ be the set of samples associated with $v$.
   2. If all samples in $S$ have the same class label $y$, designate $v$ as a **leaf** with class label $y$ and continue. *(We'll also see relaxed criteria for leaves.)*
   3. For each attribute $A$, do:
      - Split $S$ into subsets according to possible values of $A$.
      - Evaluate "goodness of split".
   4. Designate $v$ as an **internal node** and associate it with the attribute $A$ with the **best split**.
   5. Add to $Q$ the children of $v$ (associated with the appropriate subsets obtained by partitioning $S$ based on $A$).

This approach was first suggested by Ross Quinlan in the **ID3 algorithm** [Quinlan 1986].

---

## 3. Impurity

### Definition and required properties

- The objective of a node split is to **reduce the level of uncertainty** in label assignment (also called *impurity*, *confusion*, or *uncertainty*).
- Each node is associated with the set $S$ of training samples; the impurity of $S$, $\varphi(S)$, is a function of the **class proportions** in $S$.
- Assuming $k$ possible classes (values of label $y$), $\varphi$ should satisfy the following intuitive properties:
  - $\varphi$ is a **non-negative** function in the relevant range: $\mathfrak{D} = \big\{ p \in [0,1]^k \;\big|\; \sum_{j=1}^{k} p_j = 1 \big\}$
  - $\varphi$ is **"symmetric"**, e.g., $\varphi(0.1,0.3,0.4) = \varphi(0.3,0.4,0.1)$
  - $\operatorname{argmin}_{\mathfrak{D}} \varphi(p) = \{ p \mid \exists j : p_j = 1 \}$ (minimum at pure nodes)
  - $\operatorname{argmax}_{\mathfrak{D}} \varphi(p) = \big\{ p \mid \forall j : p_j = \tfrac{1}{k} \big\}$ (maximum at the uniform distribution)
- Example (tennis root split by Outlook): $\varphi(1,0) < \varphi(0.64,0.36) < \varphi(0.6,0.4) = \varphi(0.4,0.6)$
- We will see two specific impurity functions: **Gini** and **Entropy**.

### Impurity Reduction

The **impurity reduction** of splitting $S$ based on attribute $A$ is the difference between the impurity of $S$ and the **weighted average impurity** of the subsets of $S$ associated with different values of $A$:

$$\Delta\varphi(S, A) = \varphi(S) - \sum_{v \in \mathbf{Values}(A)} \frac{|S_v|}{|S|}\, \varphi(S_v)$$

Example:
$$\Delta\varphi(S, \text{Outlook}) = \varphi(0.64,0.36) - \Big( \tfrac{5}{14}\varphi(0.4,0.6) + \tfrac{4}{14}\varphi(1,0) + \tfrac{5}{14}\varphi(0.6,0.4) \Big)$$

### Gini Impurity

*(Named after Corrado Gini, 1884–1965, Italian statistician and sociologist.)*

$$\varphi_{Gini}(p) := 1 - \sum_{j=1}^{k} p_j^2$$

**Properties:**
- $\varphi_{Gini}(p) \ge 0$ (because $\sum_{j=1}^{k} p_j^2 \le \sum_{j=1}^{k} p_j = 1$)
- $\varphi_{Gini}(1,0,\dots,0) = 1 - (1 + 0 + \dots + 0) = 0$ — if the node is **pure** (all samples belong to one class), the impurity is 0.
- $\varphi_{Gini}\big(\tfrac{1}{k},\dots,\tfrac{1}{k}\big) = 1 - k\,\tfrac{1}{k^2} = 1 - \tfrac{1}{k}$
- $\varphi_{Gini}(p) \le 1 - \tfrac{1}{k}$ (show that $\nabla \varphi_{Gini}(p) = 0$ for $p = \big(\tfrac{1}{k},\dots,\tfrac{1}{k}\big)$) — **max impurity when the classes are uniformly distributed**.
- **Note:** Gini impurity measures the probability that two random samples associated with a node have **different class labels**. [Shown in HW #2]

**Example — splitting the tennis root by Outlook:**
- $\varphi(0.64,0.36) = 1 - 0.64^2 - 0.36^2 = 0.46$
- $\varphi(0.4,0.6) = \varphi(0.6,0.4) = 1 - 0.4^2 - 0.6^2 = 0.48$
- $\varphi(1,0) = 1 - 1 - 0 = 0$
- $\Delta\varphi = 0.46 - \big( \tfrac{5}{14}\,0.48 + \tfrac{4}{14}\,0 + \tfrac{5}{14}\,0.48 \big) = 0.46 - 0.34 = 0.12$

**Example — splitting the tennis root by Humidity:**
- $\varphi(0.64,0.36) = 0.46$
- $\varphi(0.86,0.14) = 1 - 0.86^2 - 0.14^2 = 0.24$ (Normal: 6 Yes, 1 No)
- $\varphi(0.43,0.57) = 1 - 0.43^2 - 0.57^2 = 0.49$ (High: 3 Yes, 4 No)
- $\Delta\varphi = 0.46 - \big( \tfrac{7}{14}\,0.24 + \tfrac{7}{14}\,0.49 \big) = 0.46 - 0.365 = 0.095$

**Conclusion:** in the example, we prefer splitting the root node using **Outlook** ($\Delta\varphi = 0.12 > 0.095$); we still need to compare against the other two attributes.

---

## 4. Entropy and Information Gain

### Shannon's Entropy

*(Claude Shannon, 1916–2001, American mathematician, electrical engineer, statistician; founder of Information Theory.)*

Shannon's entropy measures the **uncertainty** in a random experiment:

$$\varphi_{Entropy}(p) := H(p) := -\sum_{j=1}^{k} p_j \log(p_j)$$

- Outcome "$j$" occurs with probability $p_j$.
- The logarithm's base is typically 2 ($\log \leftrightarrow \log_2$).

**Properties:**
- $H$ is symmetric (e.g., $H(0.1,0.3,0.4) = H(0.3,0.4,0.1)$)
- $H(p) \ge 0$ (because $\log(p_j) \le 0$)
- $H(1,0,\dots,0) = -\log(1) = 0$ (with the convention $0 \cdot \text{"}\log 0\text{"} := 0$) — **min impurity when the node is fully classified**.
- $H\big(\tfrac{1}{k},\dots,\tfrac{1}{k}\big) = -k\,\tfrac{1}{k}\log\big(\tfrac{1}{k}\big) = \log(k)$
- $H(p) \le \log(k)$ — **max impurity when the classes are uniformly distributed** (proved below).

### Maximum Entropy — claim and proof

**Claim:** $H(p) \le \log_2(k)$ with equality if and only if $p_1 = \dots = p_k$.

**Proof:** Use the inequality $\ln(x) \ge 1 - \frac{1}{x}$ for $x > 0$ to show that $\log_2(k) - H(p) \ge 0$:

*Figure: plot of $\ln(x)$ (solid) vs. $1 - 1/x$ (dashed) for $x>0$ — the curves touch only at $x=1$ and $\ln(x)$ lies above elsewhere, illustrating the inequality.*

$$
\begin{aligned}
\big(\log_2(k) - H(p)\big)\ln(2)
&= \Big( \textstyle\sum_{j=1}^{k} p_j \log_2(k) + \sum_{j=1}^{k} p_j \log_2(p_j) \Big)\ln(2) \\
&= \textstyle\sum_{j=1}^{k} p_j \ln(k) + \sum_{j=1}^{k} p_j \ln(p_j) \\
&= \textstyle\sum_{j=1}^{k} p_j \big( \ln(k) + \ln(p_j) \big) \\
&= \textstyle\sum_{j=1}^{k} p_j \ln(k\, p_j) \\
&\ge \textstyle\sum_{j=1}^{k} p_j \Big( 1 - \frac{1}{k\, p_j} \Big) = \textstyle\sum_{j=1}^{k} \Big( p_j - \frac{1}{k} \Big) \\
&= \textstyle\sum_{j=1}^{k} p_j - \sum_{j=1}^{k} \frac{1}{k} = 1 - 1 = 0 \qquad \blacksquare
\end{aligned}
$$

### Entropy as Impurity Measure — Information Gain

The reduction in uncertainty induced by a split is called the **information gain (IG)**:

$$\mathrm{IG}(S, A) \;:=\; \Delta\varphi_{Entropy}(S, A) \;:=\; H(S) - \sum_{v \in Values(A)} \frac{|S_v|}{|S|}\, H(S_v)$$

In each step, we split based on the attribute that **maximizes the information gain** when splitting the given node — the split that reduces uncertainty the most.

### Worked example — building the full tennis tree with IG

Root set $S$: 9 Yes / 5 No, so $H(S) = H(0.64,0.36)$.

**Step 1 — choose the root attribute.**

*Splitting by Outlook* (Sunny: 2/3, Overcast: 4/0, Rain: 3/2):
- $H(S) = H(0.64,0.36) = -0.64\log(0.64) - 0.36\log(0.36) = 0.41 + 0.53 = 0.94$
- $H(0.4,0.6) = H(0.6,0.4) = 0.97$ (recall that max entropy is $\log(2) = 1$)
- $H(1,0) = 0$
- $\mathrm{IG}(S,\text{Outlook}) = 0.94 - \big( \tfrac{5}{14}\,0.97 + \tfrac{4}{14}\,0 + \tfrac{5}{14}\,0.97 \big) = 0.94 - 0.67 = \mathbf{0.27}$

*Splitting by Temperature* (Hot: 2/2, Mild: 4/2, Cool: 3/1):
- $H(0.5,0.5) = 1.0$; $\;H(0.67,0.33) = 0.91$; $\;H(0.75,0.25) = 0.81$
- $\mathrm{IG}(S,\text{Temp}) = 0.94 - \big( \tfrac{4}{14}\,1.0 + \tfrac{6}{14}\,0.91 + \tfrac{4}{14}\,0.81 \big) = 0.94 - 0.91 = \mathbf{0.03}$

*Splitting by Humidity* (Normal: 6/1, High: 3/4):
- $H(0.86,0.14) = 0.58$; $\;H(0.43,0.57) = 0.99$
- $\mathrm{IG}(S,\text{Humidity}) = 0.94 - \big( \tfrac{7}{14}\,0.58 + \tfrac{7}{14}\,0.99 \big) = 0.94 - 0.785 = \mathbf{0.135}$

*Splitting by Wind* (Weak: 6/2, Strong: 3/3):
- $H(0.75,0.25) = 0.81$; $\;H(0.5,0.5) = 1.0$
- $\mathrm{IG}(S,\text{Wind}) = 0.94 - \big( \tfrac{8}{14}\,0.81 + \tfrac{6}{14}\,1.0 \big) = 0.94 - 0.89 = \mathbf{0.05}$

**Comparison:** $\mathrm{IG}(S,\text{Outlook}) = 0.27$ is the highest (vs. Temperature 0.03, Humidity 0.135, Wind 0.05).
- Note that information gain $> 0$ for all four splits.
- Is information gain always guaranteed to be non-negative? [You show this in HW #2]

$\Rightarrow$ Associate root node $v_1$ with attribute **Outlook** and add three child nodes $v_2$ (Sunny), $v_3$ (Overcast), $v_4$ (Rain) to the algorithm's queue.

**Step 2 — split $v_2$** ($S_2 = \{$samples in which Outlook==Sunny$\}$, 2 Yes / 3 No, $H(0.4,0.6) = 0.97$):

*By Temperature* (Hot: 0/2, Mild: 1/1, Cool: 1/0):
$$\mathrm{IG}(S_2, \text{Temp}) = H(0.4,0.6) - \Big( \tfrac{2}{5}H(0,1) + \tfrac{2}{5}H\big(\tfrac{1}{2},\tfrac{1}{2}\big) + \tfrac{1}{5}H(1,0) \Big) = 0.97 - \tfrac{2}{5}\,1.0 = 0.57$$

*By Humidity* (Normal: 2/0, High: 0/3):
$$\mathrm{IG}(S_2, \text{Humidity}) = H(0.4,0.6) - \Big( \tfrac{2}{5}H(1,0) + \tfrac{3}{5}H(0,1) \Big) = 0.97 - 0 = 0.97$$

- The two child nodes are **fully classified**.
- This is the highest possible information gain, so there is **no need to check attribute Wind**.
- Associate $v_2$ with **Humidity** and add child nodes $v_5, v_6$ to the queue.

**Step 3 — node $v_3$** ($S_3 = \{$Outlook==Overcast$\}$, 4 Yes / 0 No): the node is fully classified ($H(1,0) = 0$) $\Rightarrow$ designate it as a **leaf labeled "Yes"**.

**Step 4 — split $v_4$** ($S_4 = \{$Outlook==Rain$\}$, 3 Yes / 2 No, $H(0.6,0.4) = 0.97$):

*By Temperature* (Hot: 0/0, Mild: 2/1, Cool: 1/1):
$$\mathrm{IG}(S_4, \text{Temp}) = H(0.6,0.4) - \Big( \tfrac{3}{5}H(0.67,0.33) + \tfrac{2}{5}H(0.5,0.5) \Big) = 0.97 - \Big( \tfrac{3}{5}\,0.91 + \tfrac{2}{5}\,1.0 \Big) = 0.97 - 0.95 = 0.02$$

*By Humidity* (Normal: 2/1, High: 1/1):
$$\mathrm{IG}(S_4, \text{Humidity}) = H(0.6,0.4) - \Big( \tfrac{3}{5}H(0.67,0.33) + \tfrac{2}{5}H(0.5,0.5) \Big) = 0.97 - 0.95 = 0.02$$

*By Wind* (Weak: 3/0, Strong: 0/2):
$$\mathrm{IG}(S_4, \text{Wind}) = H(0.6,0.4) - \Big( \tfrac{3}{5}H(1,0) + \tfrac{2}{5}H(0,1) \Big) = 0.97 - 0 = 0.97$$

- The two child nodes are fully classified ($H = 0$), so this is the highest possible information gain.
- Associate $v_4$ with **Wind** and add child nodes $v_7, v_8$ to the queue.

**Step 5 — remaining nodes.** All remaining nodes in the queue $v_5 \dots v_8$ are fully classified ($H = 0$); designate them as leaves labeled by the class of their samples:
- $v_5$ (Humidity==Normal): 2/0 → "Yes"; $v_6$ (Humidity==High): 0/3 → "No"
- $v_7$ (Wind==Weak): 3/0 → "Yes"; $v_8$ (Wind==Strong): 0/2 → "No"

**Resulting tree:**

```
v1: Outlook
├── Sunny    → v2: Humidity
│               ├── Normal → v5: "Yes"
│               └── High   → v6: "No"
├── Overcast → v3: "Yes"
└── Rain     → v4: Wind
                ├── Weak   → v7: "Yes"
                └── Strong → v8: "No"
```

- All leaves are fully classified ($H = 0$), implying that the decision tree is **fully consistent** with the training set.
- When the training set is large, it may be beneficial to modify the stopping criterion to reduce tree depth and avoid **overfitting** (discussed later).

---

## 5. Attribute Costs and Gain Ratio

### Impurity measures — recap

- Impurity of $S$ is a function of the **class proportions** in $S$. Two basic impurity functions:
  - **Gini:** $\varphi_{Gini}(p) := 1 - \sum_{j=1}^{k} p_j^2$
  - **Entropy:** $\varphi_{Entropy}(p) := -\sum_{j=1}^{k} p_j \log(p_j)$
- Impurity reduction uses the (weighted) average impurity of subsets of $S$ associated with different attribute values:
  $$\Delta\varphi(S, A) = \varphi(S) - \sum_{v \in Values(A)} \frac{|S_v|}{|S|}\, \varphi(S_v)$$
- The **standard** tree construction algorithm selects for a given node the attribute that **maximizes the impurity reduction**.

### Attribute Costs

- In some settings we may wish to apply other considerations to selecting the splitting attribute, such as the **cost** of evaluating the attribute (some attributes might be more "expensive").
- In these settings, select the attribute maximizing:
  $$\frac{\Delta\varphi(S, A)}{\mathrm{cost}(A)}$$
- Note: the cost of an attribute does **not** depend on how it splits the data $S$ of the node in question.

### Split Information

- Observation: attributes with **more possible values** typically lead to higher impurity reduction, **regardless of how informative they are** — partitioning $S$ into a larger number of random subsets leads to larger impurity reduction.
- This can be counteracted by dividing the impurity reduction by the **split information** of the attribute:
  $$\mathrm{SplitInfo}(S, A) := H\left( \frac{|S_{v1}|}{|S|}, \frac{|S_{v2}|}{|S|}, \cdots \right) = -\sum_{v \in Values(A)} \frac{|S_v|}{|S|} \log\left( \frac{|S_v|}{|S|} \right)$$
- $\mathrm{SplitInfo}(S,A)$ depends on the distribution of $A$'s **values** in $S$ and **not** on class labels.

### Gain Ratio

- Information gain (impurity reduction via entropy) depends on the **distribution of class labels** in $S$ and in $S$'s children split according to $A$'s values:
  $$\mathrm{IG}(S, A) = H\left( \frac{|S^{\mathrm{lab1}}|}{|S|}, \frac{|S^{\mathrm{lab2}}|}{|S|}, \cdots \right) - \sum_{v \in Values(A)} \frac{|S_v|}{|S|}\, H\left( \frac{|S_v^{\mathrm{lab1}}|}{|S_v|}, \frac{|S_v^{\mathrm{lab2}}|}{|S_v|}, \cdots \right)$$
- A common approach to counteract the effect of attributes with very different value distributions is to select the attribute maximizing the **gain ratio**:
  $$\mathrm{GainRatio}(S, A) := \frac{\mathrm{IG}(S, A)}{\mathrm{SplitInfo}(S, A)}$$
- Note: unlike $\mathrm{cost}(A)$, which is constant across nodes, $\mathrm{SplitInfo}(S, A)$ depends on the set $S$ being split.

---

## 6. Continuous Features

Some data features might come in a continuous numeric domain — recall the cat classification example: Weight $\in [0,25]$ kg and Age $\in [0,40]$ years are continuous numeric features.

### Approach 1: Discretization

Discretize the continuous domain into **pre-defined bins**.

- Example — the "Age" feature represented by four discrete bins:
  - Young: Age $\in [0,5)$ years
  - Adult: Age $\in [5,15)$ years
  - Old: Age $\in [15,25)$ years
  - Ultra-Old: Age $\in [25,-)$ years
- Simple approach, but requires **prior knowledge** of "informative" bin boundaries.

### Approach 2: Dynamic Splitting

Dynamically split the continuous domain:
- Applied in **every step** of the tree construction algorithm.
- Considers splitting the (current) domain of the continuous feature into **two sub-domains**.
- Considers **all possible thresholds** for splitting.

**Example** (15 cats sorted by Age; classes cute / neutral / nasty):

| Age | 0.3 | 0.8 | 1.5 | 1.9 | 2.2 | 2.2 | 3.7 | 5.1 | 6.7 | 8.2 | 8.5 | 9.3 | 11.1 | 13.6 | 14.1 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Class | cute | cute | cute | neutral | neutral | cute | nasty | neutral | cute | neutral | cute | nasty | neutral | neutral | nasty |

$$\varphi(S) = \varphi\big( \tfrac{6}{15}, \tfrac{6}{15}, \tfrac{3}{15} \big) \underset{(\varphi := H)}{=} 1.52$$

- $\varphi(S, \text{Age} \lessgtr 3) = \tfrac{6}{15}\,\varphi\big( \tfrac{4}{6}, \tfrac{2}{6}, 0 \big) + \tfrac{9}{15}\,\varphi\big( \tfrac{2}{9}, \tfrac{4}{9}, \tfrac{3}{9} \big) \underset{(\varphi := H)}{=} 1.29$
- $\varphi(S, \text{Age} \lessgtr 9) = \tfrac{11}{15}\,\varphi\big( \tfrac{6}{11}, \tfrac{4}{11}, \tfrac{1}{11} \big) + \tfrac{4}{15}\,\varphi\big( 0, \tfrac{2}{4}, \tfrac{2}{4} \big) \underset{(\varphi := H)}{=} 1.24$

**Procedure:**
1. **Sort** samples in $S$ according to the feature's value.
2. Consider as thresholds all **mean values of consecutive samples** (can save time by skipping thresholds between samples with the same label class).
3. Select the threshold that leads to the **largest impurity reduction**.

Note: a continuous feature can be **split multiple times** in a path from the root of a decision tree to a leaf.

### Decision Trees Partition Continuous Space

Consider the combined space of all continuous features:
- Each **internal node** of the decision tree corresponds to a **hyperplane** splitting that space in two.
- Each **decision node** is a **multi-dimensional rectangle**.

*Figure: 2-D feature space (Age in years vs. Weight in kg) with colored sample points, partitioned into axis-aligned rectangles by the tree $v_1{:}\ A \lessgtr 8.9$; $v_2{:}\ W \lessgtr 4$; $v_3{:}\ W \lessgtr 10$; $v_4{:}\ A \lessgtr 1.7$; $v_5{:}\ W \lessgtr 15$; $v_6{:}\ W \lessgtr 18$. Each leaf (class-colored) corresponds to one rectangle of the partition; the same features (Age, Weight) are re-split at multiple depths.*

---

## 7. Empirical Risk and Overfitting

### Loss and Empirical Risk — recap

- A **loss function** $L(y, \hat{y}) \ge 0$ measures the prediction error on a single sample as the difference between the true label ($y$) and the predicted one ($\hat{y}$).
- The **risk** of a given predictor is its **expected error** (in terms of a given loss function) on **unseen data**.
- The risk is often approximated using the **empirical risk** (or *error rate*) on a given (test) dataset.

**In linear regression:**
- Square error loss: $L(y, \hat{y}) := (y - \hat{y})^2$
- Empirical risk of a linear predictor $\hat{y}_w$ on dataset $D$:
  $$R(\hat{y}_w; D) = \frac{1}{|D|} \sum_{(x,y) \in D} L(y, \hat{y}_w(x)) = \frac{1}{|D|} \sum_{(x,y) \in D} (y - w^\top x)^2$$

**In classification:**
- **0-1 loss:** $L(y, \hat{y}) = 1_{y \neq \hat{y}}$
- Empirical risk of a classifier $c$ on dataset $D$:
  $$R(c; D) = \frac{1}{|D|} \sum_{(x,y) \in D} L(y, c(x)) = \frac{1}{|D|} \sum_{(x,y) \in D} 1_{y \neq c(x)}$$
- We typically consider model **accuracy** (the inverse of risk):
  $$\mathrm{Acc}(c; D) = 1 - R(c; D)$$

### Empirical Risk Minimization and Overfitting

- **Empirical Risk Minimization (ERM) principle:** pick the predictor that minimizes the empirical risk (i.e., works best on a given dataset).
- In classification this typically means constructing a classifier with **maximum accuracy** on a given training set.
- However, high training accuracy does **not** necessarily mean good **generalization** — high accuracy on unseen (test) data.

*Figure (overfitting): accuracy vs. number of nodes in the tree — training accuracy (blue) keeps rising toward ~0.9+ as the tree grows, while test accuracy (red) rises to ~0.82 at around 25 nodes and then declines to ~0.72. Leaves in "incomplete" decision trees are associated with their most frequent class label.*

### Overfitting in Decision Trees

- The training accuracy can typically reach **100%** if we continue the splitting algorithm until leaves are homogeneous (unless there are samples with identical attribute values and conflicting labels).
- Overfitting can be avoided by **halting the splitting algorithm at an earlier stage**.
- Halting conditions can be set based on:
  - The depth of the tree reached `max_depth`
  - The number of leaves in the tree reached `max_leaf_nodes`
  - A node is associated with fewer samples than `min_samples_leaf`
  - The impurity decrease of the best split of a node falls below `min_impurity_decrease`
  - Etc.

*Figure: the signature of `sklearn.tree.DecisionTreeClassifier` (with `criterion='gini'`, `splitter='best'`, etc.), highlighting the hyperparameters `max_depth`, `min_samples_leaf`, `max_leaf_nodes`, `min_impurity_decrease`.*

---

## 8. Avoiding Overfitting by Pre- and Post-Pruning

### Hyperparameter Tuning

- Overfitting of decision trees can be avoided by setting **hyperparameters** that define halting conditions for the tree construction algorithm: `max_depth`, `max_leaf_nodes`, `min_samples_leaf`, `min_impurity_decrease`, ...
- Hyperparameter values can be set using a **validation set**.

*Figure: data $D$ split into Train ($D_{\mathrm{train}}$) / Validation ($D_{\mathrm{val}}$) / Test ($D_{\mathrm{test}}$); predictors $\hat{y}_1, \hat{y}_2, \dots, \hat{y}_{k_{\max}}$ are trained for the candidate hyperparameter values, the best one $k^*$ is selected by risk on the validation set, and the generalization error is estimated as $\mathrm{Gen.\ err.} \approx R(\hat{y}_{k^*}; D_{\mathrm{test}})$.*

### Cross Validation for Decision Trees

**Example: tune the `max_depth` hyperparameter.**

1. Split data $D_{\mathrm{train+val}} \cup D_{\mathrm{test}} = D$.
2. Partition $D_{\mathrm{train+val}}$ into $m$ nearly equal **folds**.
3. For $d$ in $1..d_{\max}$:
   1. For fold $j = 1..m$:
      - Use $D_{\mathrm{train}}^{(j)}$ (all folds other than the $j$-th) to construct a DT of depth $d$: $DT_d^{(j)}$.
      - Use $D_{\mathrm{val}}^{(j)}$ (the $j$-th fold) to compute validation accuracy: $ACC\big(DT_d^{(j)}; D_{\mathrm{val}}^{(j)}\big)$.
   2. Calculate the **cross-validation (CV) accuracy** for a $d$-depth decision tree:
      $$ACC_{\mathrm{CV}}(d; D_{\mathrm{train+val}}) = \frac{1}{m} \sum_{j=1}^{m} ACC\big(DT_d^{(j)}; D_{\mathrm{val}}^{(j)}\big)$$
4. Set the hyperparameter:
   $$\texttt{max\_depth} \leftarrow \operatorname{argmax}_d \big\{ ACC_{\mathrm{CV}}(d; D_{\mathrm{train+val}}) \big\}$$

### Pre-Pruning (Early Stopping)

- Consider different **value combinations** of hyperparameters.
- Estimate the generalization error of each combination (e.g., using CV).
- Select the combination that results in the highest estimated generalization accuracy (lowest error) and use it to reconstruct a tree.
- This process is called **pre-pruning** or **early stopping**, because we control the size of the tree by setting hyperparameter values **before** the final construction.

### Post-Pruning

- **Split** data into training and validation data (and hold test data aside) — a *fixed* validation set: no CV and no folds.
- **Construct** a tree using training data (this step might use pre-pruning to determine hyperparameter values).
- **Prune** splits that don't contribute to **validation accuracy**:
  1. For each internal node in the tree, compute the improvement in validation accuracy obtained by pruning it (turning it into a leaf).
  2. Prune the internal node for which the validation accuracy increase was largest.
  3. Go to (a) unless validation accuracy was not significantly increased by the last pruning.

**Question:** how do we assess *significance* of the increase in classification accuracy? [might be discussed later in the semester]

*Figure (pruning $v_6$): in the Age–Weight partition, the rectangle of node $v_6$ ($W \lessgtr 18$) contains a single (green) validation instance that the sub-tree misclassifies; turning $v_6$ into a leaf increases validation accuracy by $\frac{1}{|D_{\mathrm{val}}|}$.*

*Figure (pruning $v_5$): the same green validation instance also lies in the larger rectangle of node $v_5$ ($W \lessgtr 15$); pruning $v_5$ (replacing its whole sub-tree, including $v_6$, by a leaf) does NOT increase validation accuracy — so per-node evaluation matters.*

---

## Summary

- **Classification** deals with discrete (unordered) class labels; features (attributes) can be discrete or continuous.
- **Decision trees** are intuitive classification algorithms that "interrogate" the data one attribute at a time — leading to **interpretable** models.
- The iterative construction algorithm **greedily** reduces impurity in each step; this approach **may not be optimal**.
- Impurity can be measured by **Gini** or **Entropy**.
- Original iterative algorithm proposed by Quinlan in 1986: **Iterative Dichotomiser 3 (ID3)** — considered only discrete attributes, used entropy for impurity and simple halting criteria.
- Advanced version proposed by Quinlan in 1993: **C4.5** — deals with (1) continuous attributes, (2) tree pruning, (3) attribute costs, (4) imputation (not discussed here).
