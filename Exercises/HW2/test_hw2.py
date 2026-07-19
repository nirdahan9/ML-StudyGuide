"""
Tests for hw2.py – Decision Tree implementation.

7 tests per function (12 functions = 84 tests total).

Data convention: every array passed to hw2 functions is 2-D with the
LAST column holding the class label.
"""

import numpy as np
import pytest

from hw2 import (
    calc_gini,
    calc_entropy,
    DecisionNode,
    DecisionTree,
    depth_pruning,
    cross_validate_depth,
    build_best_tree,
)

# ─────────────────────────────────────────────────────────────────────────────
# Shared helpers
# ─────────────────────────────────────────────────────────────────────────────


def make_separable(n_per_class: int = 4) -> np.ndarray:
    """
    Return a dataset that feature-0 perfectly separates.
      feature 0 : 'a' → label 'e',  'b' → label 'p'
      feature 1 : 'x'/'y' noise (not predictive, goodness-of-split = 0)
    Rows are interleaved so consecutive CV folds are class-balanced.
    """
    rows = []
    for i in range(n_per_class):
        noise = "x" if i % 2 == 0 else "y"
        rows.append(("a", noise, "e"))
        rows.append(("b", noise, "p"))
    return np.array(rows)


def make_pure(n: int = 6, label: str = "p") -> np.ndarray:
    """All rows have the same label."""
    return np.column_stack([np.array(["a"] * n), np.array([label] * n)])


def _node(data: np.ndarray, impurity=calc_gini, **kw) -> DecisionNode:
    return DecisionNode(data, impurity, **kw)


def _tree(data: np.ndarray, impurity=calc_gini, max_depth: int = 1000) -> DecisionTree:
    t = DecisionTree(data, impurity, max_depth=max_depth)
    t.build_tree()
    return t


# ─────────────────────────────────────────────────────────────────────────────
# 1. calc_gini  (7 tests)
# ─────────────────────────────────────────────────────────────────────────────


class TestCalcGini:
    def test_pure_dataset_returns_zero(self):
        data = make_pure()
        assert calc_gini(data) == pytest.approx(0.0)

    def test_balanced_binary_returns_half(self):
        # 4 'p' and 4 'e' → Gini = 1 − 2·(0.5)² = 0.5
        data = np.array([["a", "p"], ["b", "p"], ["c", "e"], ["d", "e"]])
        assert calc_gini(data) == pytest.approx(0.5)

    def test_single_sample_returns_zero(self):
        data = np.array([["a", "p"]])
        assert calc_gini(data) == pytest.approx(0.0)

    def test_three_equal_classes(self):
        # 1/3 each → Gini = 1 − 3·(1/3)² = 2/3
        data = np.array([["a", "x"], ["b", "y"], ["c", "z"]])
        expected = 1 - 3 * (1 / 3) ** 2
        assert calc_gini(data) == pytest.approx(expected)

    def test_known_proportions_3_to_1(self):
        # 3 'p' and 1 'e' → Gini = 1 − (0.75² + 0.25²) = 0.375
        data = np.array([["a", "p"], ["b", "p"], ["c", "p"], ["d", "e"]])
        expected = 1 - (0.75 ** 2 + 0.25 ** 2)
        assert calc_gini(data) == pytest.approx(expected)

    def test_only_last_column_is_used_for_labels(self):
        # Three feature columns, only the last is the label
        data = np.array(
            [["f0", "f1", "p"], ["f0", "f1", "p"], ["f0", "f1", "e"], ["f0", "f1", "e"]]
        )
        assert calc_gini(data) == pytest.approx(0.5)

    def test_result_is_in_valid_range(self):
        np.random.seed(0)
        labels = np.random.choice(["a", "b", "c", "d"], 200)
        data = np.column_stack([labels, labels])  # last col = label
        g = calc_gini(data)
        assert 0.0 <= g <= 1.0


# ─────────────────────────────────────────────────────────────────────────────
# 2. calc_entropy  (7 tests)
# ─────────────────────────────────────────────────────────────────────────────


class TestCalcEntropy:
    def test_pure_dataset_returns_zero(self):
        data = make_pure()
        assert calc_entropy(data) == pytest.approx(0.0)

    def test_balanced_binary_returns_one_bit(self):
        # 50/50 → H = 1 (log₂ convention used in the notebook)
        data = np.array([["a", "p"], ["b", "p"], ["c", "e"], ["d", "e"]])
        assert calc_entropy(data) == pytest.approx(1.0)

    def test_single_sample_returns_zero(self):
        data = np.array([["a", "p"]])
        assert calc_entropy(data) == pytest.approx(0.0)

    def test_three_equal_classes(self):
        # 1/3 each → H = log₂(3) ≈ 1.585
        data = np.array([["a", "x"], ["b", "y"], ["c", "z"]])
        expected = np.log2(3)
        assert calc_entropy(data) == pytest.approx(expected)

    def test_known_proportions_3_to_1(self):
        # 3 'p' (0.75) and 1 'e' (0.25)
        data = np.array([["a", "p"], ["b", "p"], ["c", "p"], ["d", "e"]])
        p1, p2 = 0.75, 0.25
        expected = -(p1 * np.log2(p1) + p2 * np.log2(p2))
        assert calc_entropy(data) == pytest.approx(expected)

    def test_only_last_column_is_used_for_labels(self):
        data = np.array(
            [["f0", "f1", "p"], ["f0", "f1", "p"], ["f0", "f1", "e"], ["f0", "f1", "e"]]
        )
        assert calc_entropy(data) == pytest.approx(1.0)

    def test_result_is_in_valid_range(self):
        np.random.seed(1)
        labels = np.random.choice(["a", "b", "c"], 200)
        data = np.column_stack([labels, labels])
        e = calc_entropy(data)
        assert 0.0 <= e <= np.log2(3) + 1e-9


# ─────────────────────────────────────────────────────────────────────────────
# 3. DecisionNode.calc_node_pred  (7 tests)
# ─────────────────────────────────────────────────────────────────────────────


class TestCalcNodePred:
    def test_single_class_returned(self):
        data = make_pure(label="e")
        node = _node(data)
        assert node.pred == "e"

    def test_majority_class_returned(self):
        # 3 'p', 1 'e' → majority is 'p'
        data = np.array([["a", "p"], ["b", "p"], ["c", "p"], ["d", "e"]])
        node = _node(data)
        assert node.pred == "p"

    def test_single_sample(self):
        data = np.array([["a", "p"]])
        node = _node(data)
        assert node.pred == "p"

    def test_tie_resolved_to_lowest_sorted_label(self):
        # 2 'e' and 2 'p' — np.unique sorts → 'e' has index 0 → 'e' wins
        data = np.array([["x", "e"], ["y", "e"], ["z", "p"], ["w", "p"]])
        node = _node(data)
        assert node.pred == "e"

    def test_three_classes_majority_wins(self):
        # 3 'x', 1 'y', 1 'z' → 'x' wins
        data = np.array(
            [["a", "x"], ["b", "x"], ["c", "x"], ["d", "y"], ["e", "z"]]
        )
        node = _node(data)
        assert node.pred == "x"

    def test_three_way_tie_picks_first_sorted_label(self):
        # 'a', 'b', 'c' each once → 'a' has the lowest sorted index
        data = np.array([["x", "a"], ["y", "b"], ["z", "c"]])
        node = _node(data)
        assert node.pred == "a"

    def test_pred_belongs_to_label_set(self):
        data = make_separable(n_per_class=5)
        node = _node(data)
        unique_labels = np.unique(data[:, -1])
        assert node.pred in unique_labels


# ─────────────────────────────────────────────────────────────────────────────
# 4. DecisionNode.add_child  (7 tests)
# ─────────────────────────────────────────────────────────────────────────────


class TestAddChild:
    def _parent(self) -> DecisionNode:
        return _node(make_separable())

    def test_children_initially_empty(self):
        parent = self._parent()
        assert parent.children == []
        assert parent.children_values == []

    def test_child_appears_in_children(self):
        parent = self._parent()
        child = self._parent()
        parent.add_child(child, "v1")
        assert child in parent.children

    def test_value_appears_in_children_values(self):
        parent = self._parent()
        parent.add_child(self._parent(), "alpha")
        assert "alpha" in parent.children_values

    def test_multiple_children_preserved_in_order(self):
        parent = self._parent()
        c1, c2, c3 = self._parent(), self._parent(), self._parent()
        parent.add_child(c1, "v1")
        parent.add_child(c2, "v2")
        parent.add_child(c3, "v3")
        assert parent.children == [c1, c2, c3]
        assert parent.children_values == ["v1", "v2", "v3"]

    def test_children_and_values_stay_aligned(self):
        parent = self._parent()
        for i in range(4):
            parent.add_child(self._parent(), f"val{i}")
        assert len(parent.children) == len(parent.children_values) == 4

    def test_added_child_is_decision_node_instance(self):
        parent = self._parent()
        child = self._parent()
        parent.add_child(child, "x")
        assert isinstance(parent.children[0], DecisionNode)

    def test_add_child_does_not_return_value(self):
        parent = self._parent()
        result = parent.add_child(self._parent(), "v")
        assert result is None


# ─────────────────────────────────────────────────────────────────────────────
# 5. DecisionNode.goodness_of_split  (7 tests)
# ─────────────────────────────────────────────────────────────────────────────


class TestGoodnessOfSplit:
    def test_perfect_split_feature_has_positive_goodness(self):
        data = make_separable()
        node = _node(data)
        goodness, _ = node.goodness_of_split(0)
        assert goodness > 0

    def test_perfect_split_entropy_equals_one(self):
        # 50-50 parent, each child pure → IG = 1.0
        data = make_separable()
        node = _node(data, calc_entropy)
        goodness, _ = node.goodness_of_split(0)
        assert goodness == pytest.approx(1.0)

    def test_noise_feature_goodness_is_zero(self):
        # Feature 1 is not predictive (goodness = 0)
        data = make_separable()
        node = _node(data)
        goodness, _ = node.goodness_of_split(1)
        assert goodness == pytest.approx(0.0)

    def test_pure_node_goodness_is_zero(self):
        data = make_pure()
        node = _node(data)
        goodness, _ = node.goodness_of_split(0)
        assert goodness == pytest.approx(0.0)

    def test_groups_cover_all_rows(self):
        data = make_separable()
        node = _node(data)
        _, groups = node.goodness_of_split(0)
        total = sum(len(v) for v in groups.values())
        assert total == len(data)

    def test_groups_keys_match_feature_unique_values(self):
        data = make_separable()
        node = _node(data)
        _, groups = node.goodness_of_split(0)
        expected_keys = set(np.unique(data[:, 0]))
        assert set(groups.keys()) == expected_keys

    def test_gain_ratio_flag_produces_valid_score(self):
        data = make_separable()
        node_ratio = _node(data, calc_entropy, gain_ratio=True)
        goodness, _ = node_ratio.goodness_of_split(0)
        # For balanced perfect split: GainRatio = IG/SplitInfo = 1.0/1.0 = 1.0
        assert goodness == pytest.approx(1.0)


# ─────────────────────────────────────────────────────────────────────────────
# 6. DecisionNode.split  (7 tests)
# ─────────────────────────────────────────────────────────────────────────────


class TestSplit:
    def test_split_creates_children(self):
        data = make_separable()
        node = _node(data)
        node.split()
        assert len(node.children) > 0

    def test_best_feature_selected(self):
        # Feature 0 perfectly separates; feature 1 is noise → feature 0 picked
        data = make_separable()
        node = _node(data)
        node.split()
        assert node.feature == 0

    def test_pure_node_stays_leaf(self):
        data = make_pure()
        node = _node(data)
        node.split()
        assert len(node.children) == 0
        assert node.terminal

    def test_max_depth_reached_node_becomes_leaf(self):
        data = make_separable()
        # depth == max_depth → must not split
        node = _node(data, depth=3, max_depth=3)
        node.split()
        assert len(node.children) == 0
        assert node.terminal

    def test_children_values_match_feature_unique_values(self):
        data = make_separable()
        node = _node(data)
        node.split()
        expected = set(np.unique(data[:, node.feature]))
        assert set(node.children_values) == expected

    def test_children_are_decision_node_instances(self):
        data = make_separable()
        node = _node(data)
        node.split()
        for child in node.children:
            assert isinstance(child, DecisionNode)

    def test_children_depth_is_parent_plus_one(self):
        data = make_separable()
        node = _node(data, depth=2)
        node.split()
        for child in node.children:
            assert child.depth == 3


# ─────────────────────────────────────────────────────────────────────────────
# 7. DecisionTree.build_tree  (7 tests)
# ─────────────────────────────────────────────────────────────────────────────


class TestBuildTree:
    def test_root_is_not_none_after_build(self):
        t = _tree(make_separable())
        assert t.root is not None

    def test_root_is_decision_node(self):
        t = _tree(make_separable())
        assert isinstance(t.root, DecisionNode)

    def test_pure_dataset_root_is_terminal_leaf(self):
        t = _tree(make_pure())
        assert t.root.terminal

    def test_single_sample_tree_is_leaf(self):
        data = np.array([["a", "p"]])
        t = _tree(data)
        assert t.root is not None
        assert t.root.terminal

    def test_max_depth_respected_across_all_nodes(self):
        data = make_separable(n_per_class=10)
        for max_d in [1, 2, 3]:
            t = _tree(data, max_depth=max_d)
            queue = [t.root]
            while queue:
                node = queue.pop()
                assert node.depth <= max_d
                queue.extend(node.children)

    def test_all_leaves_marked_terminal(self):
        t = _tree(make_separable())
        queue = [t.root]
        while queue:
            node = queue.pop()
            if not node.children:
                assert node.terminal

    def test_entropy_impurity_also_builds_tree(self):
        t = _tree(make_separable(), impurity=calc_entropy)
        assert t.root is not None


# ─────────────────────────────────────────────────────────────────────────────
# 8. DecisionTree.predict  (7 tests)
# ─────────────────────────────────────────────────────────────────────────────


class TestPredict:
    def test_returns_a_value(self):
        data = make_separable()
        t = _tree(data)
        assert t.predict(data[0]) is not None

    def test_correct_prediction_for_class_e(self):
        data = make_separable()
        t = _tree(data)
        # All rows with feature0='a' are class 'e'
        e_row = data[data[:, 0] == "a"][0]
        assert t.predict(e_row) == "e"

    def test_correct_prediction_for_class_p(self):
        data = make_separable()
        t = _tree(data)
        p_row = data[data[:, 0] == "b"][0]
        assert t.predict(p_row) == "p"

    def test_prediction_belongs_to_training_labels(self):
        data = make_separable()
        t = _tree(data)
        unique_labels = np.unique(data[:, -1])
        for row in data:
            assert t.predict(row) in unique_labels

    def test_perfect_accuracy_on_separable_data(self):
        data = make_separable()
        t = _tree(data)
        correct = sum(1 for row in data if t.predict(row) == row[-1])
        assert correct == len(data)

    def test_predict_on_pure_data_tree(self):
        data = make_pure(label="p")
        t = _tree(data)
        assert t.predict(data[0]) == "p"

    def test_predict_with_depth_1_tree(self):
        data = make_separable()
        t = _tree(data, max_depth=1)
        for row in data:
            assert t.predict(row) in np.unique(data[:, -1])


# ─────────────────────────────────────────────────────────────────────────────
# 9. DecisionTree.calc_accuracy  (7 tests)
# ─────────────────────────────────────────────────────────────────────────────


class TestCalcAccuracy:
    def test_perfect_accuracy_on_separable_training_data(self):
        data = make_separable()
        t = _tree(data)
        assert t.calc_accuracy(data) == pytest.approx(1.0)

    def test_accuracy_on_pure_training_set(self):
        data = make_pure(label="p")
        t = _tree(data)
        assert t.calc_accuracy(data) == pytest.approx(1.0)

    def test_accuracy_in_zero_to_one_range(self):
        data = make_separable(n_per_class=6)
        t = _tree(data, max_depth=1)
        acc = t.calc_accuracy(data)
        assert 0.0 <= acc <= 1.0

    def test_single_sample_accuracy(self):
        data = np.array([["a", "p"]])
        t = _tree(data)
        assert t.calc_accuracy(data) == pytest.approx(1.0)

    def test_accuracy_returns_numeric_type(self):
        data = make_separable()
        t = _tree(data)
        acc = t.calc_accuracy(data)
        assert isinstance(acc, (float, np.floating))

    def test_accuracy_on_held_out_validation_set(self):
        train = make_separable(n_per_class=6)
        val = make_separable(n_per_class=3)
        t = _tree(train)
        assert t.calc_accuracy(val) == pytest.approx(1.0)

    def test_depth_1_already_sufficient_for_separable_data(self):
        # Feature 0 splits perfectly at depth 1 → 100 % accuracy
        data = make_separable(n_per_class=10)
        t = _tree(data, max_depth=1)
        assert t.calc_accuracy(data) == pytest.approx(1.0)


# ─────────────────────────────────────────────────────────────────────────────
# 10. depth_pruning  (7 tests)
# ─────────────────────────────────────────────────────────────────────────────


class TestDepthPruning:
    @pytest.fixture(autouse=True)
    def _data(self):
        data = make_separable(n_per_class=20)  # 40 rows
        split = len(data) * 3 // 4
        self.X_train = data[:split]
        self.X_val = data[split:]

    def test_returns_two_sequences(self):
        result = depth_pruning(self.X_train, self.X_val)
        assert len(result) == 2

    def test_each_list_has_ten_elements(self):
        tr, va = depth_pruning(self.X_train, self.X_val)
        assert len(tr) == 10
        assert len(va) == 10

    def test_all_accuracy_values_in_range(self):
        tr, va = depth_pruning(self.X_train, self.X_val)
        for acc in list(tr) + list(va):
            assert 0.0 <= acc <= 1.0

    def test_training_accuracy_is_non_decreasing_with_depth(self):
        tr, _ = depth_pruning(self.X_train, self.X_val)
        for i in range(len(tr) - 1):
            assert tr[i] <= tr[i + 1] + 1e-9

    def test_max_depth_10_gives_perfect_training_accuracy(self):
        tr, _ = depth_pruning(self.X_train, self.X_val)
        assert tr[-1] == pytest.approx(1.0)

    def test_max_depth_1_gives_perfect_accuracy_for_separable_data(self):
        # Feature 0 already separates perfectly at depth 1
        tr, va = depth_pruning(self.X_train, self.X_val)
        assert tr[0] == pytest.approx(1.0)
        assert va[0] == pytest.approx(1.0)

    def test_lists_contain_numeric_values(self):
        tr, va = depth_pruning(self.X_train, self.X_val)
        for acc in list(tr) + list(va):
            assert isinstance(acc, (float, int, np.floating, np.integer))


# ─────────────────────────────────────────────────────────────────────────────
# 11. cross_validate_depth  (7 tests)
# ─────────────────────────────────────────────────────────────────────────────


class TestCrossValidateDepth:
    @pytest.fixture(autouse=True)
    def _data(self):
        # 50 interleaved rows → 10 per fold when num_folds=5
        self.data = make_separable(n_per_class=25)

    def test_returns_two_values(self):
        result = cross_validate_depth(self.data, num_folds=5)
        assert len(result) == 2

    def test_cv_acc_has_ten_elements(self):
        _, cv_acc = cross_validate_depth(self.data, num_folds=5)
        assert len(cv_acc) == 10

    def test_best_depth_is_in_valid_range(self):
        best_depth, _ = cross_validate_depth(self.data, num_folds=5)
        assert 1 <= best_depth <= 10

    def test_cv_acc_values_in_range(self):
        _, cv_acc = cross_validate_depth(self.data, num_folds=5)
        for acc in cv_acc:
            assert 0.0 <= acc <= 1.0

    def test_tie_broken_by_smallest_depth(self):
        # Pure data → all depths achieve 100 % CV accuracy → depth 1 wins
        n = 50
        f0 = np.array(["a"] * (n // 2) + ["b"] * (n // 2))
        labels = np.full(n, "p")
        # interleave so folds are valid
        idx = np.empty(n, dtype=int)
        idx[0::2] = np.arange(n // 2)
        idx[1::2] = np.arange(n // 2, n)
        data_pure = np.column_stack([f0[idx], labels[idx]])
        best_depth, _ = cross_validate_depth(data_pure, num_folds=5)
        assert best_depth == 1

    def test_works_with_different_num_folds(self):
        for folds in [2, 3, 5]:
            best_depth, cv_acc = cross_validate_depth(self.data, num_folds=folds)
            assert 1 <= best_depth <= 10
            assert len(cv_acc) == 10

    def test_separable_data_selects_depth_one(self):
        # Data separable at depth 1 → all depths ≥ 1 are tied → depth 1 wins
        best_depth, _ = cross_validate_depth(self.data, num_folds=5)
        assert best_depth == 1


# ─────────────────────────────────────────────────────────────────────────────
# 12. build_best_tree  (7 tests)
# ─────────────────────────────────────────────────────────────────────────────


class TestBuildBestTree:
    @pytest.fixture(autouse=True)
    def _data(self):
        data = make_separable(n_per_class=30)  # 60 interleaved rows
        self.X_train = data[:48]
        self.X_test = data[48:]

    def test_returns_four_values(self):
        result = build_best_tree(self.X_train, self.X_test, num_folds=5)
        assert len(result) == 4

    def test_final_tree_is_decision_tree_instance(self):
        final_tree, _, _, _ = build_best_tree(self.X_train, self.X_test, num_folds=5)
        assert isinstance(final_tree, DecisionTree)

    def test_final_tree_has_been_built(self):
        final_tree, _, _, _ = build_best_tree(self.X_train, self.X_test, num_folds=5)
        assert final_tree.root is not None

    def test_best_depth_in_valid_range(self):
        _, best_depth, _, _ = build_best_tree(self.X_train, self.X_test, num_folds=5)
        assert 1 <= best_depth <= 10

    def test_train_accuracy_in_range(self):
        _, _, train_acc, _ = build_best_tree(self.X_train, self.X_test, num_folds=5)
        assert 0.0 <= train_acc <= 1.0

    def test_test_accuracy_in_range(self):
        _, _, _, test_acc = build_best_tree(self.X_train, self.X_test, num_folds=5)
        assert 0.0 <= test_acc <= 1.0

    def test_separable_data_achieves_perfect_accuracy(self):
        _, _, train_acc, test_acc = build_best_tree(
            self.X_train, self.X_test, num_folds=5
        )
        assert train_acc == pytest.approx(1.0)
        assert test_acc == pytest.approx(1.0)
