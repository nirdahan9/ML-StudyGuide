# Recitations 03–04 — Decision Trees 1 & 2

> Merged file — contains the following decks in order: `03 - Decision Trees 1` `04 - Decision Trees 2`

---

# Decision Trees (Recitation 03)

*Source: `Recitations/03 - Decision Trees 1.pdf` (81 slides).*

## Agenda

1. Classification using decision trees
2. Impurity measures: Gini and Entropy
3. Impurity reduction and information gain
4. Training and test error of a decision tree
5. Tree construction algorithm
6. Gain Ratio

## A classification problem

- Scientists have discovered two new species of plants: **Afloris** and **Bifloris**.
- They wish to classify plants in the field into one of the two species. They consider three attributes:
  - Flower color: { Red, Purple, Blue, White, Yellow }
  - Plant height: { Tall, Medium, Short }
  - Leaf style: { Wide, Narrow }
- They construct decision trees to classify plants into species based on their attributes.

## Exercise 1 — Classifying with a given decision tree

Classify each plant (table row) using the decision tree below:

| Plant height | Flower color | Leaf style | Species |
|---|---|---|---|
| Short | Purple | Narrow | ? |
| Medium | Blue | Narrow | ? |
| Tall | Red | Wide | ? |

*The slide shows a decision tree diagram (reproduced below as a nested list): decision nodes are labeled by attributes, edges are labeled by attribute values (of the parent node), and leaf nodes are labeled by class labels.*

- **Flower color**
  - Red → **Plant height**
    - Tall → *Bifloris*
    - Med → **Leaf style**
      - Wide → *Afloris*
      - Narrow → *Bifloris*
    - Short → *Afloris*
  - Purple → *Afloris*
  - Blue → **Leaf style**
    - Wide → *Afloris*
    - Narrow → **Plant height**
      - Tall → *Afloris*
      - Med → *Bifloris*
      - Short → *Bifloris*
  - White → *Bifloris*
  - Yellow → **Leaf style**
    - Wide → *Afloris*
    - Narrow → *Bifloris*

Terminology highlighted on the slides:

- **Decision nodes** — labeled by attributes.
- **Edges** — labeled by attribute values (of the parent node).
- **Leaf nodes** — labeled by class labels.
- **Tree depth = 3** — the number of edges in the longest path from root to leaf.

**Solution** (traverse the tree from the root, following the edge matching each attribute value):

| Plant height | Flower color | Leaf style | Species |
|---|---|---|---|
| Short | Purple | Narrow | **Afloris** (Purple → Afloris) |
| Medium | Blue | Narrow | **Bifloris** (Blue → Leaf style: Narrow → Plant height: Med → Bifloris) |
| Tall | Red | Wide | **Bifloris** (Red → Plant height: Tall → Bifloris) |

## The training dataset (used in Exercises 2–7)

Dataset of 12 sample plants:

| # | Plant height | Flower color | Leaf style | Species |
|---|---|---|---|---|
| 1 | Short | Red | Narrow | Afloris |
| 2 | Short | Purple | Wide | Bifloris |
| 3 | Short | Blue | Narrow | Bifloris |
| 4 | Short | White | Narrow | Afloris |
| 5 | Medium | Red | Narrow | Afloris |
| 6 | Medium | Blue | Wide | Afloris |
| 7 | Medium | Purple | Wide | Bifloris |
| 8 | Medium | White | Narrow | Afloris |
| 9 | Medium | Yellow | Narrow | Bifloris |
| 10 | Tall | Yellow | Narrow | Bifloris |
| 11 | Tall | Blue | Wide | Afloris |
| 12 | Tall | Purple | Wide | Afloris |

## Impurity — recap

- Impurity measures the amount of **uncertainty** we have in a set of samples regarding the class label.
- It is a function of the class frequencies within the set:

$$p = (p_1, \ldots, p_k)$$

where $p_j$ is the frequency of class $j$ in a given set of samples.

- It is **minimized** when one class dominates the set: $p = (0, \ldots, 0, 1, 0, \ldots, 0)$.
- It is **maximized** when all classes have the same frequency: $p = \left(\frac{1}{k}, \ldots, \frac{1}{k}\right)$.
- Two common measures of impurity used when constructing decision trees:
  - **Gini impurity:** $\varphi_{\text{Gini}}(p) := 1 - \sum_{j=1}^{k} p_j^2$
  - **Entropy:** $\varphi_{\text{Entropy}}(p) := H(p) := -\sum_{j=1}^{k} p_j \log(p_j)$

(All logarithms are base 2 unless stated otherwise.)

### Warmup exercise

Compute the Gini and entropy impurities of the following frequency vectors:

- $p = (0.4,\ 0.6)$
  - $\varphi_{\text{Gini}}(p) := 1 - \sum_{j=1}^{k} p_j^2 = 1 - (0.4)^2 - (0.6)^2 = 1 - 0.16 - 0.36 = 0.48$
  - $\varphi_{\text{Entropy}}(p) := H(p) := -\sum_{j=1}^{k} p_j \log(p_j) = -0.4\log(0.4) - 0.6\log(0.6) \approx 0.53 + 0.44 = 0.97$
- $p = (0.4,\ 0.6,\ 0)$
  - $\varphi_{\text{Gini}}(p) := 1 - (0.4)^2 - (0.6)^2 - (0)^2 = 1 - 0.16 - 0.36 - 0 = 0.48$
  - $\varphi_{\text{Entropy}}(p) := H(p) = -0.4\log(0.4) - 0.6\log(0.6) - 0\log(0) \approx 0.53 + 0.44 + 0 = 0.97$
- $p = (0.25,\ 0.25,\ 0.25,\ 0.25)$
  - $\varphi_{\text{Gini}}(p) := 1 - 4 \times (0.25)^2 = 1 - 0.25 = 0.75$
  - $\varphi_{\text{Entropy}}(p) := H(p) = -4 \times 0.25\log(0.25) = -\log(0.25) = \log(4) = 2$

## Exercise 2 — Impurity of the dataset

For the 12-plant dataset above, compute the dataset's impurity based on: Gini impurity; Entropy.

**Solution.** Compute the class frequencies:

$$p_{\text{A}} = \frac{7}{12} \approx 0.583 \qquad p_{\text{B}} = \frac{5}{12} \approx 0.417$$

**Gini impurity:**

$$\varphi_{\text{Gini}} := 1 - \sum_{j=1}^{k} p_j^2 = 1 - p_{\text{A}}^2 - p_{\text{B}}^2 = 1 - \frac{49}{144} - \frac{25}{144} = \frac{70}{144} \approx 0.486$$

**Entropy:**

$$\varphi_{\text{Entropy}} := -\sum_{j=1}^{k} p_j \log(p_j) = -p_{\text{A}}\log(p_{\text{A}}) - p_{\text{B}}\log(p_{\text{B}}) \approx 0.4538 + 0.5262 = 0.98$$

## Impurity reduction — recap

- The goodness of a split of a set of samples is associated with the **reduction of impurity** of the set after its split:

$$\Delta\varphi(S, A) = \varphi(S) - \sum_{v \in \text{Values}(A)} \frac{|S_v|}{|S|}\, \varphi(S_v)$$

where $\varphi(S)$ is the impurity of the set, $\varphi(S_v)$ is the impurity of each subset of the split, and $\frac{|S_v|}{|S|}$ is the relative size of each subset of the split.

- When using **Entropy** to measure impurity, impurity reduction is also called **information gain (IG)**.

## Exercise 3 — Choosing the best splitting attribute

Which of the three attributes leads to the largest reduction in entropy impurity (information gain) on the 12-plant dataset?

**Solution.**

**Impurity of the entire set:**

$$\varphi(S) = -\tfrac{7}{12}\log(\tfrac{7}{12}) - \tfrac{5}{12}\log(\tfrac{5}{12}) \approx 0.98$$

**Splitting by plant height** (Short: {1,2,3,4} → 2 A, 2 B; Medium: {5,6,7,8,9} → 3 A, 2 B; Tall: {10,11,12} → 2 A, 1 B):

$$\varphi(S_{\text{short}}) = -\tfrac{2}{4}\log\tfrac{2}{4} - \tfrac{2}{4}\log\tfrac{2}{4} = 0.5 + 0.5 = 1 \qquad ;\ |S_{\text{short}}| = 4$$

$$\varphi(S_{\text{med}}) = -\tfrac{3}{5}\log\tfrac{3}{5} - \tfrac{2}{5}\log\tfrac{2}{5} \approx 0.441 + 0.529 = 0.96 \qquad ;\ |S_{\text{med}}| = 5$$

$$\varphi(S_{\text{tall}}) = -\tfrac{2}{3}\log\tfrac{2}{3} - \tfrac{1}{3}\log\tfrac{1}{3} \approx 0.390 + 0.528 = 0.92 \qquad ;\ |S_{\text{tall}}| = 3$$

Impurity reduction / information gain:

$$\Delta\varphi = \varphi(S) - \tfrac{4}{12}\varphi(S_{\text{short}}) - \tfrac{5}{12}\varphi(S_{\text{med}}) - \tfrac{3}{12}\varphi(S_{\text{tall}}) \approx 0.98 - 0.33 - 0.40 - 0.23 = 0.02$$

**Splitting by flower color** (Red: {1,5} both A; Yellow: {9,10} both B; White: {4,8} both A; Purple: {2,7,12} → 1 A, 2 B; Blue: {3,6,11} → 2 A, 1 B):

$$\varphi(S_{\text{red}}) = -\tfrac{2}{2}\log\tfrac{2}{2} - \tfrac{0}{2}\log\tfrac{0}{2} = 0 + 0 = 0$$

$$\varphi(S_{\text{red}}) = \varphi(S_{\text{yellow}}) = \varphi(S_{\text{white}}) = 0 \qquad ;\ |S_{\text{red}}| = |S_{\text{yellow}}| = |S_{\text{white}}| = 2$$

$$\varphi(S_{\text{purple}}) = -\tfrac{1}{3}\log\tfrac{1}{3} - \tfrac{2}{3}\log\tfrac{2}{3} \approx 0.528 + 0.390 = 0.92$$

$$\varphi(S_{\text{purple}}) = \varphi(S_{\text{blue}}) \approx 0.92 \qquad ;\ |S_{\text{purple}}| = |S_{\text{blue}}| = 3$$

Impurity reduction / information gain:

$$\Delta\varphi \approx 0.98 - \tfrac{2}{12}\cdot 0 - \tfrac{2}{12}\cdot 0 - \tfrac{2}{12}\cdot 0 - \tfrac{3}{12}\cdot 0.92 - \tfrac{3}{12}\cdot 0.92 = 0.52$$

**Splitting by leaf style** (Narrow: 7 samples → 4 A, 3 B; Wide: 5 samples → 3 A, 2 B):

$$\varphi(S_{\text{narrow}}) = -\tfrac{4}{7}\log\tfrac{4}{7} - \tfrac{3}{7}\log\tfrac{3}{7} \approx 0.985 \qquad ;\ |S_{\text{narrow}}| = 7$$

$$\varphi(S_{\text{wide}}) = -\tfrac{3}{5}\log\tfrac{3}{5} - \tfrac{2}{5}\log\tfrac{2}{5} \approx 0.971 \qquad ;\ |S_{\text{wide}}| = 5$$

Impurity reduction / information gain:

$$\Delta\varphi = \varphi(S) - \tfrac{7}{12}\varphi(S_{\text{narrow}}) - \tfrac{5}{12}\varphi(S_{\text{wide}}) \approx 0.98 - 0.5746 - 0.4046 = 0.0008$$

**Summary:**

| Attribute | $\Delta\varphi$ |
|---|---|
| Plant height | $\approx 0.02$ |
| Flower color | $\approx 0.52$ |
| Leaf style | $\approx 0.0008$ |

→ Attribute **"flower color"** leads to the highest impurity reduction.
→ Therefore, **"flower color" is selected as the splitting attribute**.

## Exercise 4 — Training error of the depth-1 tree

What is the training error of the resulting depth=1 tree?

**Solution steps:**

1. Use attribute "flower color" to split the dataset.
2. Associate each leaf with its **majority class label**.
3. Count samples that are falsely classified.
4. Training error $= \dfrac{\#\text{ misclassified in training}}{\text{total training}} = \dfrac{2}{12} \approx 0.167$

*The slide shows the depth-1 tree: root "Flower color" with five leaves, each listing its training samples and its majority-label:*

- Red → samples 1: Afloris, 5: Afloris → leaf label **Afloris**
- Purple → samples 2: Bifloris, 7: Bifloris, 12: Afloris → leaf label **Bifloris** (sample 12 misclassified)
- Blue → samples 3: Bifloris, 6: Afloris, 11: Afloris → leaf label **Afloris** (sample 3 misclassified)
- White → samples 4: Afloris, 8: Afloris → leaf label **Afloris**
- Yellow → samples 9: Bifloris, 10: Bifloris → leaf label **Bifloris**

Recall that the **empirical risk** of classifier $c$ on dataset $D$:

$$R(c; D) = \frac{1}{|D|} \sum_{(x,y) \in D} L(y, c(x)) = \frac{1}{|D|} \sum_{(x,y) \in D} 1_{y \neq c(x)}$$

## Tree construction (reconstruction) algorithm — recap

- Initialize queue $Q$ with root node $v_{root}$ associated with all training samples
- While $Q$ isn't empty, do:
  - Pop node $v$ out of $Q$, and let $S$ be the set of samples associated with $v$
  - If all samples in $S$ have the same class label, $y$, then designate $v$ as a leaf in the tree
  - Otherwise:
    - Evaluate impurity reduction for each attribute $A$ (we'll use Entropy / IG)
    - Associate internal node $v$ with the attribute $A$ that has **largest impurity reduction**
    - Compute children of $v$, associated with the subsets of $S$ defined according to different values of attribute $A$
    - Add the children of $v$ to $Q$

## Exercise 5 — Constructing a complete decision tree

Use the iterative splitting algorithm to reconstruct a complete decision tree for the given dataset (use **Entropy** as the impurity measure).

**Solution — trace of the algorithm:**

**Step 1 — root.** Initialize queue $Q$ with root node $v_{root}$ associated with all training samples. $Q: (v_1)$.

**Step 2 — pop $v_1$ (all 12 samples).** Not homogeneous, so evaluate the impurity reduction (IG) for each attribute. We computed the IG of all attributes in Exercise 3:

- Plant height: $\Delta\varphi \approx 0.02$
- Flower color: $\Delta\varphi \approx 0.52$ ← largest IG
- Leaf style: $\Delta\varphi \approx 0.0008$

Associate $v_1$ with attribute **Flower color**. Compute its children (the subsets were computed in Exercise 4) and add them to $Q$: $Q: (v_2, v_3, v_4, v_5, v_6)$.

- $v_2$ (Red): {1: Afloris, 5: Afloris}
- $v_3$ (Purple): {2: Bifloris, 7: Bifloris, 12: Afloris}
- $v_4$ (Blue): {3: Bifloris, 6: Afloris, 11: Afloris}
- $v_5$ (White): {4: Afloris, 8: Afloris}
- $v_6$ (Yellow): {9: Bifloris, 10: Bifloris}

**Step 3 — pop $v_2$.** All samples have the same class label → designate $v_2$ as a leaf: **Afloris**. $Q: (v_3, v_4, v_5, v_6)$.

**Step 4 — pop $v_3$ (Purple: samples 2, 7, 12).** Not homogeneous. Evaluate impurity reduction (IG) of node $v_3$ for each attribute $A$:

- Impurity of entire set (1 Afloris, 2 Bifloris):

$$\varphi(S) = -\tfrac{1}{3}\log(\tfrac{1}{3}) - \tfrac{2}{3}\log(\tfrac{2}{3}) \approx 0.92$$

- Splitting by **plant height**:

$$\varphi(S_{\text{short}}) = -\tfrac{0}{1}\log\tfrac{0}{1} - \tfrac{1}{1}\log\tfrac{1}{1} = 0 \quad ;\ |S_{\text{short}}| = 1$$
$$\varphi(S_{\text{med}}) = -\tfrac{0}{1}\log\tfrac{0}{1} - \tfrac{1}{1}\log\tfrac{1}{1} = 0 \quad ;\ |S_{\text{med}}| = 1$$
$$\varphi(S_{\text{tall}}) = -\tfrac{1}{1}\log\tfrac{1}{1} - \tfrac{0}{1}\log\tfrac{0}{1} = 0 \quad ;\ |S_{\text{tall}}| = 1$$
$$\Rightarrow \text{IG} = \Delta\varphi \approx 0.92 - 0 = 0.92$$

- Splitting by **leaf style**:

$$|S_{\text{narrow}}| = 0$$
$$\varphi(S_{\text{wide}}) = -\tfrac{1}{3}\log\tfrac{1}{3} - \tfrac{2}{3}\log\tfrac{2}{3} \approx 0.92 \quad ;\ |S_{\text{wide}}| = 3$$
$$\Rightarrow \text{IG} = \Delta\varphi = 0.92 - \tfrac{3}{3}\cdot 0.92 = 0$$

Since $\text{IG(plant height)} \approx 0.92$ and $\text{IG(leaf style)} = 0$, associate $v_3$ with **Plant height**. Children: $v_7$ (Short: {2: Bifloris}), $v_8$ (Med: {7: Bifloris}), $v_9$ (Tall: {12: Afloris}). Add them to $Q$: $Q: (v_4, v_5, v_6, v_7, v_8, v_9)$.

**Step 5 — pop $v_4$ (Blue: samples 3, 6, 11).** Not homogeneous. Evaluate impurity reduction (IG) of node $v_4$ for each attribute $A$:

- Impurity of entire set (2 Afloris, 1 Bifloris):

$$\varphi(S) = -\tfrac{2}{3}\log(\tfrac{2}{3}) - \tfrac{1}{3}\log(\tfrac{1}{3}) \approx 0.92$$

- Splitting by **plant height**:

$$\varphi(S_{\text{short}}) = -\tfrac{0}{1}\log\tfrac{0}{1} - \tfrac{1}{1}\log\tfrac{1}{1} = 0 \quad ;\ |S_{\text{short}}| = 1$$
$$\varphi(S_{\text{med}}) = -\tfrac{0}{1}\log\tfrac{0}{1} - \tfrac{1}{1}\log\tfrac{1}{1} = 0 \quad ;\ |S_{\text{med}}| = 1$$
$$\varphi(S_{\text{tall}}) = -\tfrac{1}{1}\log\tfrac{1}{1} - \tfrac{0}{1}\log\tfrac{0}{1} = 0 \quad ;\ |S_{\text{tall}}| = 1$$
$$\Rightarrow \text{IG} = \Delta\varphi \approx 0.92 - 0 = 0.92$$

- Splitting by **leaf style**:

$$\varphi(S_{\text{narrow}}) = -\tfrac{0}{1}\log\tfrac{0}{1} - \tfrac{1}{1}\log\tfrac{1}{1} = 0 \quad ;\ |S_{\text{narrow}}| = 1$$
$$\varphi(S_{\text{wide}}) = -\tfrac{2}{2}\log\tfrac{2}{2} - \tfrac{0}{2}\log\tfrac{0}{2} = 0 \quad ;\ |S_{\text{wide}}| = 2$$
$$\Rightarrow \text{IG} = \Delta\varphi \approx 0.92 - 0 = 0.92$$

Because "plant height" and "leaf style" have the **same IG** ($\approx 0.92$), we select **"leaf style"** because it results in **fewer children**; other tie-breakers are also valid. Children: $v_{10}$ (Narrow: {3: Bifloris}), $v_{11}$ (Wide: {6: Afloris, 11: Afloris}). Add them to $Q$: $Q: (v_5, v_6, v_7, v_8, v_9, v_{10}, v_{11})$.

**Step 6 — remaining nodes.** All remaining nodes in the queue are homogeneous, so we designate them as leaves with the appropriate class label. $Q: ()$.

**Final tree** *(as drawn on the slide, with node numbers $v_1, \ldots, v_{11}$)*:

- $v_1$: **Flower color**
  - Red → $v_2$: leaf **Afloris** (samples 1, 5)
  - Purple → $v_3$: **Plant height**
    - Short → $v_7$: leaf **Bifloris** (sample 2)
    - Med → $v_8$: leaf **Bifloris** (sample 7)
    - Tall → $v_9$: leaf **Afloris** (sample 12)
  - Blue → $v_4$: **Leaf style**
    - Narrow → $v_{10}$: leaf **Bifloris** (sample 3)
    - Wide → $v_{11}$: leaf **Afloris** (samples 6, 11)
  - White → $v_5$: leaf **Afloris** (samples 4, 8)
  - Yellow → $v_6$: leaf **Bifloris** (samples 9, 10)

## Exercise 6 — Training and test error of the reconstructed tree

**What is the training error of the resulting tree?**

Training error is **0**, because all leaves of the reconstructed tree were homogeneous.

**Compute the test error of this tree using the test data below:**

| Plant height | Flower color | Leaf style | Species |
|---|---|---|---|
| Short | Purple | Narrow | Bifloris |
| Medium | Blue | Narrow | Afloris |
| Tall | Red | Wide | Afloris |

Classify each test sample with the tree:

- (Short, Purple, Narrow): Purple → Plant height → Short → predicted **Bifloris** — correct ✓
- (Medium, Blue, Narrow): Blue → Leaf style → Narrow → predicted **Bifloris** — true label Afloris, misclassified ✗
- (Tall, Red, Wide): Red → predicted **Afloris** — correct ✓

$$\text{Test error is } \frac{1}{3} \approx 0.33$$

## Gain ratio — recap

- **Observation:** attributes with more values tend to lead to larger impurity reduction (because they will more likely have small homogeneous children).
- In our example:
  - Plant height: $\text{IG} = 0.98 - \tfrac{4}{12}\cdot 1.00 - \tfrac{5}{12}\cdot 0.96 - \tfrac{3}{12}\cdot 0.92 = 0.02$
  - Leaf style: $\text{IG} = 0.98 - \tfrac{7}{12}\cdot 0.985 - \tfrac{5}{12}\cdot 0.971 = 0.0008$
  - Flower color: $\text{IG} = 0.98 - \tfrac{2}{12}\cdot 0 - \tfrac{2}{12}\cdot 0 - \tfrac{2}{12}\cdot 0 - \tfrac{3}{12}\cdot 0.92 - \tfrac{3}{12}\cdot 0.92 = 0.52$
  - Note the three small and homogeneous children when splitting by flower color.
- **Gain ratio** allows us to counteract this, by dividing information gain by the split information:

$$\text{GainRatio}(S, A) := \frac{\text{IG}(S, A)}{\text{SplitInfo}(S, A)}$$

- **Information gain** depends on the distribution of class labels in $S$ and $S$'s children split according to $A$'s values:

$$\text{IG}(S, A) = H\!\left(\frac{|S^{\text{lab1}}|}{|S|}, \frac{|S^{\text{lab2}}|}{|S|}, \cdots\right) - \sum_{v \in Values(A)} \frac{|S_v|}{|S|}\, H\!\left(\frac{|S_v^{\text{lab1}}|}{|S_v|}, \frac{|S_v^{\text{lab2}}|}{|S_v|}, \cdots\right)$$

- **Split information** is given by the entropy of the distribution of $A$'s **values** in $S$ (not class labels!!):

$$\text{SplitInfo}(S, A) := H\!\left(\frac{|S_{v1}|}{|S|}, \frac{|S_{v2}|}{|S|}, \cdots\right)$$

## Exercise 7 — Gain ratio

For the same 12-plant dataset: which of the three attributes leads to the largest **gain ratio**?

**Solution.** Compute the gain ratio of each attribute:

**Plant height:**

$$\text{IG} = 0.98 - \tfrac{4}{12}\cdot 1.00 - \tfrac{5}{12}\cdot 0.96 - \tfrac{3}{12}\cdot 0.92 = 0.02$$

$$\text{SplitInfo} = -\tfrac{4}{12}\log\left(\tfrac{4}{12}\right) - \tfrac{5}{12}\log\left(\tfrac{5}{12}\right) - \tfrac{3}{12}\log\left(\tfrac{3}{12}\right) \approx 1.55$$

$$\Rightarrow \text{GainRatio} \approx \frac{0.02}{1.55} \approx 0.013$$

**Leaf style:**

$$\text{IG} = 0.98 - \tfrac{7}{12}\cdot 0.985 - \tfrac{5}{12}\cdot 0.971 = 0.0008$$

$$\text{SplitInfo} = -\tfrac{7}{12}\log\left(\tfrac{7}{12}\right) - \tfrac{5}{12}\log\left(\tfrac{5}{12}\right) \approx 0.98$$

$$\Rightarrow \text{GainRatio} \approx \frac{0.0008}{0.98} \approx 0.0008$$

**Flower color:**

$$\text{IG} = 0.98 - \tfrac{2}{12}\cdot 0 - \tfrac{2}{12}\cdot 0 - \tfrac{2}{12}\cdot 0 - \tfrac{3}{12}\cdot 0.92 - \tfrac{3}{12}\cdot 0.92 = 0.52$$

$$\text{SplitInfo} = -3 \times \tfrac{2}{12}\log\left(\tfrac{2}{12}\right) - 2 \times \tfrac{3}{12}\log\left(\tfrac{3}{12}\right) \approx 2.29$$

$$\Rightarrow \text{GainRatio} \approx \frac{0.52}{2.29} \approx 0.227 \quad \leftarrow \textbf{highest gain ratio}$$

- **Flower color** is the most informative attribute about the plant species, even after considering that it has many possible values.

---

*Final slide: "Questions?"*

---

# Decision Trees 2

*Source: Recitation slide deck "04 - Decision Trees 2.pdf" (49 slides), Machine Learning from Data.*

## Agenda

1. Binary splits with continuous features
2. Reconstructing decision trees for continuous features
3. Minimal-depth decision trees
4. Leave-one-out cross-validation (LOOCV)

## The Data

We wish to use decision trees to classify the following dataset in $\mathbb{R}^2$:

| id | $x_1$ | $x_2$ | $y$ |
|----|-------|-------|-----|
| 1  | 1 | 3 | B |
| 2  | 2 | 4 | B |
| 3  | 2 | 5 | B |
| 4  | 3 | 4 | B |
| 5  | 3 | 5 | B |
| 6  | 5 | 2 | B |
| 7  | 4 | 5 | R |
| 8  | 4 | 7 | R |
| 9  | 5 | 4 | R |
| 10 | 6 | 4 | R |
| 11 | 7 | 1 | R |
| 12 | 7 | 2 | R |

*Figure: 2D scatter plot of the 12 samples in the $(x_1, x_2)$ plane — Blue points cluster on the left/lower region (plus one Blue at $(5,2)$), Red points on the right/upper region.*

## Exercise 1 — Best Binary Split (Maximum Information Gain)

**Task:** Find the split of this dataset that maximizes the information gain (i.e., the decrease in entropy impurity).

### Impurity of the entire dataset

$$\varphi_{\text{Entropy}}(S) = H\left(\frac{6}{12}, \frac{6}{12}\right) = -\frac{1}{2}\log\frac{1}{2} - \frac{1}{2}\log\frac{1}{2} = 1.0$$

We now need to consider **all possible thresholds** for $x_1$ and $x_2$ and select among them the binary split that results in the smallest average entropy.

### Thresholds for $x_1$

Procedure:

1. Sort the samples according to $x_1$.
2. Traverse thresholds between adjacent values.

For example, for the threshold $x_1 = 1.5$:

- $|S_{x_1<1.5}| = 1$, $\quad H(S_{x_1<1.5}) = H\left(\frac{1}{1}, \frac{0}{1}\right) = 0$
- $|S_{x_1>1.5}| = 11$, $\quad H(S_{x_1>1.5}) = H\left(\frac{5}{11}, \frac{6}{11}\right) = 0.994$
- Average entropy: $\frac{1}{12}H\left(\frac{1}{1},\frac{0}{1}\right) + \frac{11}{12}H\left(\frac{5}{11},\frac{6}{11}\right) = 0 + \frac{11}{12}\cdot 0.994 = 0.911$

All thresholds for $x_1$:

- **$x_1 = 1.5$:** $\;\frac{1}{12}H\left(\frac{1}{1},\frac{0}{1}\right) + \frac{11}{12}H\left(\frac{5}{11},\frac{6}{11}\right) = 0 + \frac{11}{12}\cdot 0.994 = 0.911$
- **$x_1 = 2.5$:** $\;\frac{3}{12}H\left(\frac{3}{3},\frac{0}{3}\right) + \frac{9}{12}H\left(\frac{3}{9},\frac{6}{9}\right) = 0 + \frac{9}{12}\cdot 0.918 = 0.689$
- **$x_1 = 3.5$:** $\;\frac{5}{12}H\left(\frac{5}{5},\frac{0}{5}\right) + \frac{7}{12}H\left(\frac{1}{7},\frac{6}{7}\right) = 0 + \frac{7}{12}\cdot 0.592 = 0.345$
- **$x_1 = 4.5$:** $\;\frac{7}{12}H\left(\frac{5}{7},\frac{2}{7}\right) + \frac{5}{12}H\left(\frac{1}{5},\frac{4}{5}\right) = \frac{7}{12}\cdot 0.863 + \frac{5}{12}\cdot 0.722 = 0.804$
- **$x_1 = 5.5$:** $\;\frac{9}{12}H\left(\frac{6}{9},\frac{3}{9}\right) + \frac{3}{12}H\left(\frac{0}{3},\frac{3}{3}\right) = \frac{9}{12}\cdot 0.918 + 0 = 0.689$
- The average entropy at the threshold $x_1 = 6.5$ is higher. *(Why? — question posed in the slides.)*

**Conclusion for $x_1$:** the threshold $x_1 = 3.5$ results in the minimum average entropy ($0.345$).

### Thresholds for $x_2$

Sort the samples according to $x_2$ and traverse thresholds between adjacent values:

- **$x_2 = 1.5$:** $\;\frac{1}{12}H\left(\frac{0}{1},\frac{1}{1}\right) + \frac{11}{12}H\left(\frac{6}{11},\frac{5}{11}\right) = 0 + \frac{11}{12}\cdot 0.994 = 0.911$
- **$x_2 = 2.5$:** $\;\frac{3}{12}H\left(\frac{1}{3},\frac{2}{3}\right) + \frac{9}{12}H\left(\frac{5}{9},\frac{4}{9}\right) = \frac{3}{12}\cdot 0.918 + \frac{9}{12}\cdot 0.991 = 0.973$
- **$x_2 = 3.5$:** $\;\frac{4}{12}H\left(\frac{2}{4},\frac{2}{4}\right) + \frac{8}{12}H\left(\frac{4}{8},\frac{4}{8}\right) = \frac{4}{12}\cdot 1.0 + \frac{8}{12}\cdot 1.0 = 1.0$
- **$x_2 = 4.5$:** $\;\frac{8}{12}H\left(\frac{4}{8},\frac{4}{8}\right) + \frac{4}{12}H\left(\frac{2}{4},\frac{2}{4}\right) = \frac{8}{12}\cdot 1.0 + \frac{4}{12}\cdot 1.0 = 1.0$
- **$x_2 = 6$:** $\;\frac{11}{12}H\left(\frac{6}{11},\frac{5}{11}\right) + \frac{1}{12}H\left(\frac{0}{1},\frac{1}{1}\right) = \frac{11}{12}\cdot 0.994 + 0 = 0.911$

**Conclusion for $x_2$:** the thresholds $x_2 = 1.5$ and $x_2 = 6$ result in the minimum average entropy ($0.911$).

### Best split overall

- Threshold $x_1 = 3.5$ gives the minimum average entropy among all $x_1$ splits ($0.345$).
- Thresholds $x_2 = 1.5$ and $x_2 = 6$ give the minimum average entropy among all $x_2$ splits ($0.911$).
- **The best binary split is according to $x_1$ with threshold $x_1 = 3.5$**, which leads to information gain:

$$\text{IG}(S, x_1{\sim}3.5) = H(S) - 0.345 = 1.0 - 0.345 = 0.655$$

### Resulting depth-1 tree

*Figure: the 2D plot with a vertical split line at $x_1 = 3.5$; all 5 Blue points except $(5,2)$ lie to its left, all Red points to its right.*

The decision tree:

- Root: $x_1 \sim 3.5$ $\;(\text{IG} = 0.655)$
  - $<$ : leaf **Blue**
  - $>$ : leaf **Red**

**Question (slide):** What is the training error of this decision tree? *(Only the Blue sample at $(5,2)$ falls in the Red leaf — see Exercise 3.)*

## Exercise 2 — Splitting the Leaves (Depth-2 Tree)

**Task:** Find the optimal binary splits of the leaves of this tree to get a depth-2 decision tree.

- The **left leaf is homogeneous** (Blue), so no further split is required.
- The **right leaf is not homogeneous**, so we can continue to split it.
- We should consider **(again) all possible thresholds for $x_1$ and $x_2$** — even though we already split according to $x_1$.

### The right-leaf subset ($x_1 > 3.5$)

| id | $x_1$ | $x_2$ | $y$ |
|----|-------|-------|-----|
| 7  | 4 | 5 | R |
| 8  | 4 | 7 | R |
| 9  | 5 | 4 | R |
| 6  | 5 | 2 | B |
| 10 | 6 | 4 | R |
| 11 | 7 | 1 | R |
| 12 | 7 | 2 | R |

Impurity of this dataset:

$$\varphi(S) = H\left(\frac{1}{7}, \frac{6}{7}\right) = 0.592$$

We again consider all possible thresholds for $x_1$ and $x_2$ and select the binary split with the smallest average entropy.

### Thresholds for $x_1$ (sorted by $x_1$)

- **$x_1 = 4.5$:** $\;\frac{2}{7}H\left(\frac{0}{2},\frac{2}{2}\right) + \frac{5}{7}H\left(\frac{1}{5},\frac{4}{5}\right) = 0 + \frac{5}{7}\cdot 0.722 = 0.516$
- **$x_1 = 5.5$:** $\;\frac{4}{7}H\left(\frac{1}{4},\frac{3}{4}\right) + \frac{3}{7}H\left(\frac{0}{3},\frac{3}{3}\right) = \frac{4}{7}\cdot 0.811 + 0 = 0.463$
- Threshold $x_1 = 6.5$ produces average entropy that is larger than that at $x_1 = 5.5$. *(Why? — question posed in the slides.)*
- **Minimum for $x_1$:** threshold $x_1 = 5.5$ with average entropy $0.463$.

### Thresholds for $x_2$ (sorted by $x_2$)

- **$x_2 = 1.5$:** $\;\frac{1}{7}H\left(\frac{0}{1},\frac{1}{1}\right) + \frac{6}{7}H\left(\frac{1}{6},\frac{5}{6}\right) = 0 + \frac{6}{7}\cdot 0.65 = 0.557$
- **$x_2 = 3$:** $\;\frac{3}{7}H\left(\frac{1}{3},\frac{2}{3}\right) + \frac{4}{7}H\left(\frac{0}{4},\frac{4}{4}\right) = \frac{3}{7}\cdot 0.918 + 0 = 0.393$
- Thresholds at $x_2 = 4.5$ and $x_2 = 6$ produce average entropy that is larger than that at $x_2 = 3$.
- **Minimum for $x_2$:** threshold $x_2 = 3$ with average entropy $0.393$.

### Best split of the right leaf

- Threshold $x_1 = 5.5$: minimum average entropy among $x_1$ splits ($0.463$).
- Threshold $x_2 = 3$: minimum average entropy among $x_2$ splits ($0.393$).
- **Best binary split: according to $x_2$ with threshold $x_2 = 3$**, which leads to information gain:

$$\text{IG}(S, x_2{\sim}3) = H(S) - 0.393 = 0.516 - 0.393 = 0.123$$

*(as written in the slides)*

### Resulting depth-2 tree

*Figure: the 2D plot now shows the vertical line $x_1 = 3.5$ and, in the right region only, a horizontal line at $x_2 = 3$.*

- Root: $x_1 \sim 3.5$ $\;(\text{IG} = 0.655)$
  - $<$ : leaf **Blue**
  - $>$ : node $x_2 \sim 3$ $\;(\text{IG} = 0.123)$
    - $<$ : leaf **Red**
    - $>$ : leaf **Red**

**Question (slide):** What is the training error of this decision tree?

## Exercise 3 — Reaching Zero Training Error

**Task:** Extend this tree with an additional split to reduce the training error to 0.

- The **left Red leaf** (region $x_1 > 3.5$, $x_2 < 3$) is the **only one that results in a training error** — for the sample at $(5,2)$.
- We can eliminate this error by splitting this leaf according to threshold $x_1 = 6$.

The information gain of this split:

$$\text{IG} = H\left(\left(\frac{1}{3}, \frac{2}{3}\right)\right) = 0.918$$

### Resulting tree

*Figure: the 2D plot now shows the vertical line at $x_1 = 3.5$, the horizontal line at $x_2 = 3$ in the right region, and an additional vertical line at $x_1 = 6$ below $x_2 = 3$. All rectangles in the plot (leaves in the decision tree) are homogeneous.*

- Root: $x_1 \sim 3.5$ $\;(\text{IG} = 0.655)$
  - $<$ : leaf **Blue**
  - $>$ : node $x_2 \sim 3$ $\;(\text{IG} = 0.123)$
    - $<$ : node $x_1 \sim 6$ $\;(\text{IG} = 0.918)$
      - $<$ : leaf **Blue**
      - $>$ : leaf **Red**
    - $>$ : leaf **Red**

## Exercise 4 — Minimal-Depth Decision Trees

**Question:** Is this tree the min-depth tree with zero training error?

**Answer: No.** By using a *poor* split for the root (low IG), we split the dataset into two subsets that can each be split **once** to obtain full classification accuracy:

- Root split: $x_2 \sim 2.5$ with $\text{IG} = 0.027$ (a very low information gain).

*Figure: the 2D plot with a horizontal line at $x_2 = 2.5$ separating the 3 bottom points from the rest.*

Notice that the two children of the root are then split with very high IG:

- Root: $x_2 \sim 2.5$ $\;(\text{IG} = 0.027)$
  - $<$ : node $x_1 \sim 6$ $\;(\text{IG} = 0.918)$
    - $<$ : leaf **Blue**
    - $>$ : leaf **Red**
  - $>$ : node $x_1 \sim 3.5$ $\;(\text{IG} = 0.991)$
    - $<$ : leaf **Blue**
    - $>$ : leaf **Red**

*Figure: the 2D plot shows the horizontal line $x_2 = 2.5$, a vertical line at $x_1 = 6$ below it, and a vertical line at $x_1 = 3.5$ above it — a depth-2 tree with zero training error.*

## M-fold Cross Validation — Recap

- Divide the dataset into $m$ (nearly) equal disjoint folds.
- Define $m$ Train/Validation splits, where in each one:
  - One of the $m$ folds is defined as the validation set.
  - The remaining $m-1$ folds make up the training set.
- In **leave-one-out cross validation (LOOCV)** each fold contains **one sample** (one sample is left out from training and used for validation).

*Figure: a "Train + Val" dataset divided into folds $1 \dots m$; the $m$ validation splits are shown as columns, where in split $j$ fold $j$ is marked "Val" and all other folds are marked "Train".*

## Exercise 5 — LOOCV Error of Depth-1 Trees

**Task:** Use the leave-one-out approach to compute the cross-validation (CV) error of depth-1 trees on this dataset.

### The LOOCV procedure

- For each sample $i = 1 \dots n$ (here $n = 12$):
  1. Determine the best binary split of the remaining $n-1$ samples.
  2. Record the classification outcome of the resulting tree on the $i$-th sample:

$$\text{err}_i = \begin{cases} 0 & \text{sample } i \text{ is correctly classified} \\ 1 & \text{otherwise} \end{cases}$$

- The LOOCV error is:

$$\frac{1}{n}\sum_{i=1}^{n}\text{err}_i$$

### Leaving out sample 1 at $(1,3)$

- Determine the best binary split of the remaining $n-1$ samples:
  - Splitting according to $x_1$: top candidates are the thresholds $x_1 = 3.5$ and $x_1 = 5.5$; threshold $x_1 = 3.5$ leads to larger IG because the homogeneous child is larger.
  - Splitting according to $x_2$: all thresholds result in much smaller IG (similarly to when splitting the entire set).
  - So the best split is according to $x_1 \sim 3.5$ (as in the complete dataset).
- Record the classification outcome on the left-out sample:
  - Samples with $x_1 < 3.5$ are classified as Blue, so the sample is **correctly classified**.
  - $\text{err}_1 = 0$

### Leaving out sample 2 at $(2,4)$

- Similar arguments can be used to show that the largest IG is obtained when splitting according to $x_1 \sim 3.5$ (as in the complete dataset).
- This sample is also correctly classified, so $\text{err}_2 = 0$.

### Leaving out samples 3, 4, 5

- When each of these samples is left out, we get the same optimal split according to $x_1 \sim 3.5$ (as in the complete dataset).
- The resulting tree correctly classifies samples 3, 4, 5, so:

$$\text{err}_3 = \text{err}_4 = \text{err}_5 = 0$$

### Leaving out each of the Red samples

- When each of these samples is left out, we still get the same optimal split according to $x_1 \sim 3.5$ (as in the complete dataset).
- Since all Red samples have $x_1 > 3.5$, they are correctly classified by this tree, and $\text{err}_i = 0$ for all of the Red samples.

### Leaving out the sample at $(5,2)$

- Now the split at $x_1 \sim 3.5$ is **clearly optimal** because it leads to $\text{IG} \approx 1$ and zero training error (on the 11 training samples).
- Since this sample has $x_1 > 3.5$ but it is **Blue**, it is falsely classified as Red, and we have $\text{err}_i = 1$.

### The LOOCV error

- We got $\text{err}_i = 0$ for all samples other than the one at $(5,2)$. Therefore, the LOOCV error is:

$$\frac{1}{n}\sum_{i=1}^{n}\text{err}_i = \frac{1}{12}$$

- Notice that in this case, the **LOOCV error is the same as the training error** of the optimal depth-1 tree on the entire dataset.
- This is because the optimal depth-1 tree **did not change** when we removed each sample from the dataset separately.
- This will **not** be the case if the identity of the best split is sensitive to minor changes in the data.

---

*Final slide: "Questions?"*
