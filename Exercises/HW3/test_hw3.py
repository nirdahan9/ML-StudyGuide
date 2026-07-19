"""
Comprehensive tests for hw3.py — 7 tests per function/method.

Functions under test:
  1. add_bias_term
  2. LogisticRegressionGD.predict_proba
  3. LogisticRegressionGD.predict
  4. LogisticRegressionGD.BCE_loss + fit (GD)
  5. calc_metrics
  6. fpr_tpr_per_threshold

Bonus: LogisticRegressionGD_MB.fit, OneVsAllClassifier
"""

import numpy as np
import pytest

from hw3 import (
    add_bias_term,
    LogisticRegressionGD,
    LogisticRegressionGD_MB,
    calc_metrics,
    fpr_tpr_per_threshold,
    OneVsAllClassifier,
)


# ─────────────────────────────────────────────────────────────
#  Helpers
# ─────────────────────────────────────────────────────────────

def _make_lr(w, class_names=None):
    """Return a LogisticRegressionGD with weights and class_names pre-set."""
    model = LogisticRegressionGD()
    model.w_ = np.array(w, dtype=float)
    model.class_names = np.array(class_names if class_names is not None else [0, 1])
    return model


def _separable_dataset(n=60, seed=0):
    """Binary linearly-separable dataset (with bias column prepended)."""
    rng = np.random.default_rng(seed)
    X_pos = np.hstack([np.ones((n, 1)), rng.standard_normal((n, 1)) + 4])
    X_neg = np.hstack([np.ones((n, 1)), rng.standard_normal((n, 1)) - 4])
    X = np.vstack([X_pos, X_neg])
    y = np.array([1] * n + [0] * n)
    return X, y


# ─────────────────────────────────────────────────────────────
#  1. add_bias_term  (7 tests)
# ─────────────────────────────────────────────────────────────

class TestAddBiasTerm:

    def test_output_shape_2d(self):
        """Output should have exactly one extra column."""
        X = np.array([[1.0, 2.0, 3.0],
                      [4.0, 5.0, 6.0]])
        out = add_bias_term(X)
        assert out.shape == (2, 4), f"Expected (2,4), got {out.shape}"

    def test_one_column_is_all_ones(self):
        """The bias column must be entirely 1s."""
        X = np.array([[2.0, 3.0],
                      [4.0, 5.0],
                      [6.0, 7.0]])
        out = add_bias_term(X)
        has_ones_col = any(np.all(out[:, j] == 1) for j in range(out.shape[1]))
        assert has_ones_col, "No column of all 1s found in output."

    def test_original_values_preserved(self):
        """All original feature values must appear unchanged."""
        X = np.array([[1.0, 2.0],
                      [3.0, 4.0]])
        out = add_bias_term(X)
        if np.all(out[:, 0] == 1):          # bias prepended
            np.testing.assert_array_equal(out[:, 1:], X)
        else:                               # bias appended
            np.testing.assert_array_equal(out[:, :-1], X)

    def test_single_sample(self):
        """Works correctly when there is only one sample."""
        X = np.array([[7.0, 8.0, 9.0]])
        out = add_bias_term(X)
        assert out.shape == (1, 4)

    def test_single_feature(self):
        """Works correctly when there is only one feature."""
        X = np.array([[1.0], [2.0], [3.0]])
        out = add_bias_term(X)
        assert out.shape == (3, 2)

    def test_does_not_modify_input(self):
        """The original array X must not be mutated."""
        X = np.array([[1.0, 2.0],
                      [3.0, 4.0]])
        X_orig = X.copy()
        add_bias_term(X)
        np.testing.assert_array_equal(X, X_orig)

    def test_large_random_array(self):
        """Works for a large array and adds exactly one bias column."""
        rng = np.random.default_rng(42)
        X = rng.standard_normal((200, 50))
        out = add_bias_term(X)
        assert out.shape == (200, 51)
        ones_cols = [j for j in range(out.shape[1]) if np.all(out[:, j] == 1)]
        assert len(ones_cols) >= 1, "No bias column found."


# ─────────────────────────────────────────────────────────────
#  2. LogisticRegressionGD.predict_proba  (7 tests)
# ─────────────────────────────────────────────────────────────

class TestPredictProba:

    def test_output_shape(self):
        """Returns a 1-D array with one entry per sample."""
        model = _make_lr([0.0, 1.0, -1.0])
        X = np.ones((5, 3))
        out = model.predict_proba(X)
        assert out.shape == (5,)

    def test_output_in_0_1(self):
        """All probabilities must lie in [0, 1]."""
        rng = np.random.default_rng(7)
        model = _make_lr(rng.standard_normal(4))
        X = rng.standard_normal((100, 4))
        out = model.predict_proba(X)
        assert np.all(out >= 0) and np.all(out <= 1)

    def test_large_positive_dot_product_near_one(self):
        """sigmoid of a very large positive number → probability near 1."""
        model = _make_lr([1.0, 1.0])
        X = np.array([[1000.0, 1000.0]])
        assert model.predict_proba(X)[0] > 0.999

    def test_large_negative_dot_product_near_zero(self):
        """sigmoid of a very large negative number → probability near 0."""
        model = _make_lr([1.0, 1.0])
        X = np.array([[-1000.0, -1000.0]])
        assert model.predict_proba(X)[0] < 0.001

    def test_zero_weights_give_half(self):
        """With all-zero weights, sigmoid(0) = 0.5 for every sample."""
        model = _make_lr([0.0, 0.0, 0.0])
        X = np.random.randn(20, 3)
        np.testing.assert_allclose(model.predict_proba(X), 0.5)

    def test_single_sample(self):
        """Works with exactly one input sample."""
        model = _make_lr([0.5, -0.5])
        X = np.array([[1.0, 2.0]])
        out = model.predict_proba(X)
        assert out.shape == (1,)
        assert 0 <= out[0] <= 1

    def test_sigmoid_antisymmetry(self):
        """sigmoid(-z) = 1 - sigmoid(z)."""
        model = _make_lr([1.0, -2.0])
        X_pos = np.array([[3.0, 1.0]])
        X_neg = -X_pos
        p = model.predict_proba(X_pos)[0]
        q = model.predict_proba(X_neg)[0]
        np.testing.assert_allclose(p + q, 1.0, atol=1e-10)


# ─────────────────────────────────────────────────────────────
#  3. LogisticRegressionGD.predict  (7 tests)
# ─────────────────────────────────────────────────────────────

class TestPredict:

    def test_output_shape(self):
        model = _make_lr([0.0, 1.0])
        X = np.ones((10, 2))
        assert model.predict(X).shape == (10,)

    def test_default_threshold_high_prob_is_positive(self):
        """With very positive weights, should predict the positive class."""
        model = _make_lr([100.0])
        X = np.ones((5, 1))
        preds = model.predict(X)
        assert np.all(preds == model.class_names[1])

    def test_default_threshold_low_prob_is_negative(self):
        """With very negative weights, should predict the negative class."""
        model = _make_lr([-100.0])
        X = np.ones((5, 1))
        preds = model.predict(X)
        assert np.all(preds == model.class_names[0])

    def test_custom_threshold_lower(self):
        """With threshold 0.4, a prob=0.5 sample should be predicted positive."""
        model = _make_lr([0.0])            # sigmoid(0) = 0.5
        X = np.array([[0.0]])
        assert model.predict(X, threshold=0.4)[0] == model.class_names[1]

    def test_custom_threshold_higher(self):
        """With threshold 0.6, a prob=0.5 sample should be predicted negative."""
        model = _make_lr([0.0])
        X = np.array([[0.0]])
        assert model.predict(X, threshold=0.6)[0] == model.class_names[0]

    def test_returns_original_class_labels_not_01(self):
        """Predictions must use the actual class_names values (e.g. 6/8)."""
        model = _make_lr([100.0, 0.0], class_names=[6, 8])
        X = np.array([[1.0, 0.0]])         # large dot product → class 8
        pred = model.predict(X)[0]
        assert pred in (6, 8)



# ─────────────────────────────────────────────────────────────
#  4a. LogisticRegressionGD.BCE_loss  (7 tests)
# ─────────────────────────────────────────────────────────────

class TestBCELoss:

    def test_returns_scalar(self):
        model = _make_lr([0.0, 0.0])
        X = np.ones((5, 2))
        y = np.array([0, 1, 0, 1, 0])
        assert np.isscalar(model.BCE_loss(X, y))

    def test_loss_is_nonnegative(self):
        rng = np.random.default_rng(3)
        model = _make_lr(rng.standard_normal(3))
        X = rng.standard_normal((30, 3))
        y = rng.integers(0, 2, size=30)
        assert model.BCE_loss(X, y) >= 0

    def test_zero_weights_balanced_data_equals_log2(self):
        """
        With zero weights sigmoid=0.5 for all samples.
        BCE = -[y*log(0.5) + (1-y)*log(0.5)] = log(2) ≈ 0.693 per sample.
        """
        model = _make_lr([0.0])
        X = np.ones((100, 1))
        y = np.array([0, 1] * 50)
        np.testing.assert_allclose(model.BCE_loss(X, y), np.log(2), atol=1e-6)

    def test_normalized_by_n_samples(self):
        """Doubling the dataset should NOT change the normalized loss."""
        model = _make_lr([0.0])
        X1 = np.ones((10, 1))
        y1 = np.array([0, 1] * 5)
        X2 = np.vstack([X1, X1])
        y2 = np.hstack([y1, y1])
        np.testing.assert_allclose(model.BCE_loss(X1, y1),
                                   model.BCE_loss(X2, y2), atol=1e-10)

    def test_loss_decreases_after_fit(self):
        """After training, the loss on the training set should be lower."""
        X, y = _separable_dataset()
        model = LogisticRegressionGD(max_iter=200, learning_rate=0.1)
        # record loss before fit
        model.class_names = np.array([0, 1])
        model.w_ = np.zeros(X.shape[1])
        loss_before = model.BCE_loss(X, y)
        model.fit(X, y)
        loss_after = model.BCE_loss(X, y)
        assert loss_after < loss_before

    def test_non_default_class_names(self):
        """Works when class_names are not [0, 1] (e.g. digits 6 and 8)."""
        model = LogisticRegressionGD()
        model.class_names = np.array([6, 8])
        model.w_ = np.zeros(1)
        X = np.ones((4, 1))
        y = np.array([6, 8, 6, 8])
        # same as zero-weights balanced → log(2)
        np.testing.assert_allclose(model.BCE_loss(X, y), np.log(2), atol=1e-6)


# ─────────────────────────────────────────────────────────────
#  4b. LogisticRegressionGD.fit  (7 tests)
# ─────────────────────────────────────────────────────────────

class TestFitGD:

    def test_loss_history_populated(self):
        X, y = _separable_dataset()
        model = LogisticRegressionGD(max_iter=20)
        model.fit(X, y)
        assert model.loss_history_ is not None
        assert len(model.loss_history_) > 0

    def test_loss_monotonically_non_increasing(self):
        """BCE loss should never increase between iterations (for small lr)."""
        X, y = _separable_dataset(seed=1)
        model = LogisticRegressionGD(max_iter=200, learning_rate=0.01)
        model.fit(X, y)
        losses = model.loss_history_
        diffs = np.diff(losses)
        assert np.all(diffs <= 1e-7), f"Loss increased at some iteration: {diffs[diffs > 1e-7]}"

    def test_stops_early_at_convergence(self):
        """Should converge before max_iter on an easy dataset."""
        X, y = _separable_dataset(n=100)
        model = LogisticRegressionGD(max_iter=100_000, eps=1e-3, learning_rate=0.5)
        model.fit(X, y)
        assert len(model.loss_history_) < 100_000

    def test_weights_are_updated(self):
        """Weights must be meaningfully different from near-zero initialisation."""
        X, y = _separable_dataset()
        model = LogisticRegressionGD(max_iter=200)
        model.fit(X, y)
        assert np.any(np.abs(model.w_) > 1e-5)

    def test_predict_after_fit_returns_valid_labels(self):
        """After fit, predict must return labels from {class_names[0], class_names[1]}."""
        X, y = _separable_dataset()
        model = LogisticRegressionGD(max_iter=100)
        model.fit(X, y)
        preds = model.predict(X)
        assert set(preds.tolist()).issubset({0, 1})

    def test_high_accuracy_on_separable_data(self):
        """Should achieve >90% accuracy on a linearly separable problem."""
        X, y = _separable_dataset(n=100)
        model = LogisticRegressionGD(max_iter=1000, learning_rate=0.1)
        model.fit(X, y)
        acc = np.mean(model.predict(X) == y)
        assert acc > 0.90, f"Accuracy too low: {acc:.2%}"


# ─────────────────────────────────────────────────────────────
#  5. calc_metrics  (7 tests)
# ─────────────────────────────────────────────────────────────

class TestCalcMetrics:

    def test_perfect_classifier(self):
        y_true = np.array([1, 1, 0, 0, 1])
        y_pred = np.array([1, 1, 0, 0, 1])
        m = calc_metrics(y_true, y_pred, positive_class=1)
        assert m['tp'] == 3
        assert m['fp'] == 0
        assert m['tn'] == 2
        assert m['fn'] == 0
        np.testing.assert_allclose(m['accuracy'], 1.0)
        np.testing.assert_allclose(m['tpr'], 1.0)
        np.testing.assert_allclose(m['fpr'], 0.0)

    def test_all_wrong_classifier(self):
        y_true = np.array([1, 1, 0, 0])
        y_pred = np.array([0, 0, 1, 1])
        m = calc_metrics(y_true, y_pred, positive_class=1)
        assert m['tp'] == 0
        assert m['tn'] == 0
        assert m['fp'] == 2
        assert m['fn'] == 2
        np.testing.assert_allclose(m['accuracy'], 0.0)

    def test_all_predicted_positive(self):
        y_true = np.array([1, 1, 0, 0])
        y_pred = np.array([1, 1, 1, 1])
        m = calc_metrics(y_true, y_pred, positive_class=1)
        assert m['tp'] == 2
        assert m['fn'] == 0
        assert m['fp'] == 2
        assert m['tn'] == 0
        np.testing.assert_allclose(m['tpr'], 1.0)
        np.testing.assert_allclose(m['fpr'], 1.0)

    def test_tpr_fpr_tnr_fnr(self):
        y_true = np.array([1, 1, 1, 1, 0, 0, 0, 0])
        y_pred = np.array([1, 1, 0, 0, 1, 0, 0, 0])
        m = calc_metrics(y_true, y_pred, positive_class=1)
        np.testing.assert_allclose(m['tpr'], 0.5)   # 2/4
        np.testing.assert_allclose(m['fnr'], 0.5)   # 2/4
        np.testing.assert_allclose(m['fpr'], 0.25)  # 1/4
        np.testing.assert_allclose(m['tnr'], 0.75)  # 3/4

    def test_f1_score(self):
        # tp=2, fp=1, fn=1  →  precision=2/3, recall=2/3, f1=2/3
        y_true = np.array([1, 1, 1, 0, 0])
        y_pred = np.array([1, 1, 0, 1, 0])
        m = calc_metrics(y_true, y_pred, positive_class=1)
        np.testing.assert_allclose(m['f1'], 2/3, atol=1e-8)

    def test_precision(self):
        # tp=1, fp=1  →  precision=0.5
        y_true = np.array([1, 1, 0, 0, 0])
        y_pred = np.array([1, 0, 1, 0, 0])
        m = calc_metrics(y_true, y_pred, positive_class=1)
        np.testing.assert_allclose(m['precision'], 0.5, atol=1e-8)

    def test_non_default_positive_class_label(self):
        """Works with arbitrary positive-class labels (e.g. digit 8 vs 6)."""
        y_true = np.array([6, 8, 6, 8, 6])
        y_pred = np.array([6, 8, 8, 8, 6])
        m = calc_metrics(y_true, y_pred, positive_class=8)
        assert m['tp'] == 2
        assert m['fp'] == 1
        assert m['fn'] == 0
        assert m['tn'] == 2
        np.testing.assert_allclose(m['accuracy'], 4/5)


# ─────────────────────────────────────────────────────────────
#  6. fpr_tpr_per_threshold  (7 tests)
# ─────────────────────────────────────────────────────────────

class TestFprTprPerThreshold:

    # Shared fixture
    _y   = np.array([1, 1, 1, 0, 0, 0])
    _prb = np.array([0.9, 0.7, 0.8, 0.4, 0.2, 0.6])

    def test_output_length_matches_thresholds(self):
        """fpr and tpr must each have one entry per threshold in [0, 1)."""
        fpr, tpr = fpr_tpr_per_threshold(self._y, self._prb, positive_class=1)
        expected = len(np.arange(0, 1, 0.01))
        assert len(fpr) == expected
        assert len(tpr) == expected

    def test_values_in_range_0_to_1(self):
        fpr, tpr = fpr_tpr_per_threshold(self._y, self._prb, positive_class=1)
        assert all(0 <= v <= 1 for v in fpr), "FPR out of [0,1]"
        assert all(0 <= v <= 1 for v in tpr), "TPR out of [0,1]"

    def test_threshold_zero_all_predicted_positive(self):
        """At threshold=0 every sample is predicted positive → TPR=1, FPR=1."""
        fpr, tpr = fpr_tpr_per_threshold(self._y, self._prb, positive_class=1)
        np.testing.assert_allclose(tpr[0], 1.0, atol=1e-8)
        np.testing.assert_allclose(fpr[0], 1.0, atol=1e-8)

    def test_very_high_threshold_nothing_predicted_positive(self):
        """At threshold=0.99 nothing is predicted positive → TPR=0, FPR=0."""
        fpr, tpr = fpr_tpr_per_threshold(self._y, self._prb, positive_class=1)
        # index 99 corresponds to threshold 0.99
        np.testing.assert_allclose(tpr[99], 0.0, atol=1e-8)
        np.testing.assert_allclose(fpr[99], 0.0, atol=1e-8)

    def test_tpr_non_increasing_with_threshold(self):
        """TPR should be non-increasing as the threshold rises."""
        fpr, tpr = fpr_tpr_per_threshold(self._y, self._prb, positive_class=1)
        diffs = np.diff(tpr)
        assert np.all(diffs <= 1e-9), "TPR should not increase with threshold."

    def test_raises_on_no_positive_samples(self):
        y_no_pos = np.array([0, 0, 0])
        probs = np.array([0.3, 0.6, 0.9])
        with pytest.raises(ValueError):
            fpr_tpr_per_threshold(y_no_pos, probs, positive_class=1)

    def test_raises_on_all_positive_samples(self):
        y_all_pos = np.array([1, 1, 1])
        probs = np.array([0.3, 0.6, 0.9])
        with pytest.raises(ValueError):
            fpr_tpr_per_threshold(y_all_pos, probs, positive_class=1)


# ─────────────────────────────────────────────────────────────
#  7. LogisticRegressionGD_MB.fit  (7 tests)
# ─────────────────────────────────────────────────────────────

class TestFitMB:

    def test_loss_history_populated(self):
        X, y = _separable_dataset()
        model = LogisticRegressionGD_MB(num_epochs=5, batch_size=16)
        model.fit(X, y)
        assert model.loss_history_ is not None
        assert len(model.loss_history_) > 0

    def test_weights_updated(self):
        X, y = _separable_dataset()
        model = LogisticRegressionGD_MB(num_epochs=5, batch_size=20)
        model.fit(X, y)
        assert np.any(np.abs(model.w_) > 1e-5)

    def test_can_predict_after_fit(self):
        X, y = _separable_dataset()
        model = LogisticRegressionGD_MB(num_epochs=5, batch_size=32)
        model.fit(X, y)
        preds = model.predict(X)
        assert set(preds.tolist()).issubset({0, 1})

    def test_loss_generally_decreases_over_epochs(self):
        """Average loss in the second half of training ≤ first half."""
        X, y = _separable_dataset(n=100)
        model = LogisticRegressionGD_MB(num_epochs=30, batch_size=32,
                                        learning_rate=0.1, random_state=0)
        model.fit(X, y)
        losses = np.array(model.loss_history_)
        mid = len(losses) // 2
        assert losses[mid:].mean() <= losses[:mid].mean() + 0.1

    def test_batch_size_larger_than_dataset(self):
        """Batch size > n_samples should be handled gracefully (single batch)."""
        X, y = _separable_dataset(n=20)
        model = LogisticRegressionGD_MB(num_epochs=5, batch_size=1000)
        model.fit(X, y)
        assert model.loss_history_ is not None

    def test_num_epochs_override_via_argument(self):
        """Passing num_epochs to fit() must override self.num_epochs."""
        X, y = _separable_dataset(n=40)
        model = LogisticRegressionGD_MB(num_epochs=200, batch_size=20)
        model.fit(X, y, num_epochs=3)
        n_batches_per_epoch = max(1, len(y) // 20)
        assert len(model.loss_history_) <= 3 * n_batches_per_epoch + 3

    def test_high_accuracy_on_separable_data(self):
        """Mini-batch GD should also achieve >85% on an easy dataset."""
        X, y = _separable_dataset(n=100)
        model = LogisticRegressionGD_MB(num_epochs=50, batch_size=32,
                                        learning_rate=0.1, random_state=42)
        model.fit(X, y)
        acc = np.mean(model.predict(X) == y)
        assert acc > 0.85, f"Accuracy too low: {acc:.2%}"


# ─────────────────────────────────────────────────────────────
#  8. OneVsAllClassifier  (7 tests)
# ─────────────────────────────────────────────────────────────

def _3class_dataset(n=30, seed=0):
    """3-class separable dataset (bias column pre-added)."""
    rng = np.random.default_rng(seed)
    X0 = np.hstack([np.ones((n, 1)), rng.standard_normal((n, 1)) - 5])
    X1 = np.hstack([np.ones((n, 1)), rng.standard_normal((n, 1))])
    X2 = np.hstack([np.ones((n, 1)), rng.standard_normal((n, 1)) + 5])
    X = np.vstack([X0, X1, X2])
    y = np.array([0] * n + [1] * n + [2] * n)
    return X, y


class TestOneVsAll:

    def test_fit_creates_one_classifier_per_class(self):
        X, y = _3class_dataset()
        ova = OneVsAllClassifier(learning_rate=0.1)
        ova.fit(X, y)
        assert len(ova.classifiers_) == 3

    def test_classes_stored_sorted(self):
        X, y = _3class_dataset()
        ova = OneVsAllClassifier(learning_rate=0.1)
        ova.fit(X, y)
        np.testing.assert_array_equal(ova.classes_, np.array([0, 1, 2]))

    def test_predict_proba_shape(self):
        X, y = _3class_dataset()
        ova = OneVsAllClassifier(learning_rate=0.1)
        ova.fit(X, y)
        scores = ova.predict_proba(X)
        assert scores.shape == (X.shape[0], 3)

    def test_predict_proba_values_in_0_1(self):
        X, y = _3class_dataset()
        ova = OneVsAllClassifier(learning_rate=0.1)
        ova.fit(X, y)
        scores = ova.predict_proba(X)
        assert np.all(scores >= 0) and np.all(scores <= 1)

    def test_predict_output_shape(self):
        X, y = _3class_dataset()
        ova = OneVsAllClassifier(learning_rate=0.1)
        ova.fit(X, y)
        preds = ova.predict(X)
        assert preds.shape == (X.shape[0],)

    def test_predict_returns_valid_class_labels(self):
        X, y = _3class_dataset()
        ova = OneVsAllClassifier(learning_rate=0.1)
        ova.fit(X, y)
        preds = ova.predict(X)
        assert set(preds.tolist()).issubset({0, 1, 2})

    def test_high_accuracy_on_separable_data(self):
        """OvA should achieve >80% accuracy on a clearly separable 3-class problem."""
        X, y = _3class_dataset(n=60, seed=5)
        ova = OneVsAllClassifier(learning_rate=0.1)
        ova.fit(X, y)
        acc = np.mean(ova.predict(X) == y)
        assert acc > 0.80, f"Accuracy too low: {acc:.2%}"
