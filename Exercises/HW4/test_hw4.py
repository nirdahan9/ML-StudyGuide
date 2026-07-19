"""
Tests for hw4.py — covers all 5 TODO functions:
  1. LinearSVM.compute_hinge_loss_gradients
  2. is_separating_hyperplane
  3. cross_validation
  4. KernelSVM._lambda_to_weights
  5. KernelSVM.fit
"""

import numpy as np
import pytest
from hw4 import LinearSVM, is_separating_hyperplane, cross_validation, KernelSVM, sample_data


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def numerical_gradient(func, x, eps=1e-5):
    """Central-difference numerical gradient of func at x (x is a numpy array)."""
    grad = np.zeros_like(x, dtype=float)
    it = np.nditer(x, flags=["multi_index"])
    while not it.finished:
        idx = it.multi_index
        old = float(x[idx])
        x[idx] = old + eps
        f_plus = func(x.copy())
        x[idx] = old - eps
        f_minus = func(x.copy())
        grad[idx] = (f_plus - f_minus) / (2 * eps)
        x[idx] = old
        it.iternext()
    return grad


def make_separated_2d(n=20, gap=3.0, seed=0):
    """Two Gaussian clusters well separated in 2D, labels in {-1, 1}."""
    rng = np.random.default_rng(seed)
    X_pos = rng.normal(loc=[gap, gap], scale=0.2, size=(n, 2))
    X_neg = rng.normal(loc=[-gap, -gap], scale=0.2, size=(n, 2))
    X = np.vstack([X_pos, X_neg])
    y = np.array([1] * n + [-1] * n)
    return X, y


# ===========================================================================
# 1. LinearSVM.compute_hinge_loss_gradients
# ===========================================================================

class TestComputeHingeLossGradients:

    @staticmethod
    def _svm(w, w0, C=1.0):
        svm = LinearSVM(C=C)
        svm.w = np.array(w, dtype=float).reshape(-1, 1)
        svm.w0 = float(w0)
        return svm

    # --- output types / shapes ---

    def test_loss_is_scalar(self):
        svm = self._svm([1.0, 0.0], 0.0)
        X = np.array([[1.0, 0.0], [-1.0, 0.0]])
        y = np.array([[1.0], [-1.0]])
        loss, _, _ = svm.compute_hinge_loss_gradients(X, y, X @ svm.w + svm.w0)
        assert np.isscalar(loss) or np.asarray(loss).shape == (), \
            f"loss should be scalar, got shape {np.asarray(loss).shape}"

    def test_dw_shape(self):
        svm = self._svm([1.0, 0.0], 0.0)
        X = np.array([[1.0, 0.0], [-1.0, 0.0]])
        y = np.array([[1.0], [-1.0]])
        _, dw, _ = svm.compute_hinge_loss_gradients(X, y, X @ svm.w + svm.w0)
        assert dw.shape == (2, 1), f"Expected dw shape (2,1), got {dw.shape}"

    def test_dw0_is_scalar(self):
        svm = self._svm([1.0, 0.0], 0.0)
        X = np.array([[1.0, 0.0], [-1.0, 0.0]])
        y = np.array([[1.0], [-1.0]])
        _, _, dw0 = svm.compute_hinge_loss_gradients(X, y, X @ svm.w + svm.w0)
        assert np.isscalar(dw0) or np.asarray(dw0).shape == (), \
            f"dw0 should be scalar, got shape {np.asarray(dw0).shape}"

    # --- loss value correctness ---

    def test_no_violation_loss_equals_reg_term(self):
        """No margin violation → loss = 0.5 * ||w||^2."""
        # w=[2,0], w0=0 → f([1,0])=2, y*f=2≥1; f([-1,0])=-2, y*f=2≥1
        svm = self._svm([2.0, 0.0], 0.0, C=1.0)
        X = np.array([[1.0, 0.0], [-1.0, 0.0]])
        y = np.array([[1.0], [-1.0]])
        loss, _, _ = svm.compute_hinge_loss_gradients(X, y, X @ svm.w + svm.w0)
        assert np.isclose(loss, 2.0), f"Expected 2.0, got {loss}"

    def test_all_zero_weights_loss(self):
        """w=0, w0=0 → every point violates; loss = C/n * n = C."""
        svm = self._svm([0.0], 0.0, C=1.0)
        X = np.array([[1.0], [-1.0]])
        y = np.array([[1.0], [-1.0]])
        loss, _, _ = svm.compute_hinge_loss_gradients(X, y, X @ svm.w + svm.w0)
        # reg=0, hinge = C/2*(1+1) = 1
        assert np.isclose(loss, 1.0), f"Expected 1.0, got {loss}"

    def test_partial_violation_loss(self):
        """Only one of two points violates the margin."""
        # w=[1,0], w0=0, C=1; X=[[2,0],[0.5,0]], y=[[1],[1]]
        # raw=[2, 0.5]; y*raw=[2, 0.5]; only idx-1 violated, hinge=0.5
        # loss = 0.5*1 + 1/2*0.5 = 0.75
        svm = self._svm([1.0, 0.0], 0.0, C=1.0)
        X = np.array([[2.0, 0.0], [0.5, 0.0]])
        y = np.array([[1.0], [1.0]])
        loss, _, _ = svm.compute_hinge_loss_gradients(X, y, X @ svm.w + svm.w0)
        assert np.isclose(loss, 0.75), f"Expected 0.75, got {loss}"

    def test_boundary_point_no_hinge_contribution(self):
        """y_i * raw_pred_i == 1 (margin boundary) → hinge = 0."""
        svm = self._svm([1.0], 0.0, C=1.0)
        X = np.array([[1.0]])
        y = np.array([[1.0]])
        loss, _, _ = svm.compute_hinge_loss_gradients(X, y, X @ svm.w + svm.w0)
        assert np.isclose(loss, 0.5), f"Expected 0.5 (reg only), got {loss}"

    def test_loss_non_negative(self):
        """Loss should always be ≥ 0."""
        rng = np.random.default_rng(99)
        svm = LinearSVM(C=2.0)
        svm.w = rng.standard_normal((4, 1))
        svm.w0 = float(rng.standard_normal())
        X = rng.standard_normal((30, 4))
        y = np.sign(rng.standard_normal((30, 1)))
        y[y == 0] = 1.0
        loss, _, _ = svm.compute_hinge_loss_gradients(X, y, X @ svm.w + svm.w0)
        assert float(loss) >= 0.0, f"Loss must be non-negative, got {loss}"

    def test_c_scales_hinge_term(self):
        """Doubling C doubles the hinge term (reg term is 0 when w=0)."""
        svm1 = self._svm([0.0], 0.0, C=1.0)
        svm2 = self._svm([0.0], 0.0, C=2.0)
        X = np.array([[1.0], [-1.0]])
        y = np.array([[1.0], [-1.0]])
        raw = X @ svm1.w + svm1.w0  # all zeros
        loss1, _, _ = svm1.compute_hinge_loss_gradients(X, y, raw)
        loss2, _, _ = svm2.compute_hinge_loss_gradients(X, y, raw)
        assert np.isclose(loss2, 2 * loss1), \
            f"Doubling C should double loss when w=0: {loss1}, {loss2}"

    # --- gradient correctness ---

    def test_no_violation_dw_equals_w(self):
        """No margin violation → dw = w."""
        svm = self._svm([2.0, 0.0], 0.0, C=1.0)
        X = np.array([[1.0, 0.0], [-1.0, 0.0]])
        y = np.array([[1.0], [-1.0]])
        _, dw, _ = svm.compute_hinge_loss_gradients(X, y, X @ svm.w + svm.w0)
        np.testing.assert_allclose(dw.ravel(), svm.w.ravel(), atol=1e-8,
                                   err_msg="dw should equal w when no violations")

    def test_no_violation_dw0_is_zero(self):
        """No margin violation → dw0 = 0."""
        svm = self._svm([2.0, 0.0], 0.0, C=1.0)
        X = np.array([[1.0, 0.0], [-1.0, 0.0]])
        y = np.array([[1.0], [-1.0]])
        _, _, dw0 = svm.compute_hinge_loss_gradients(X, y, X @ svm.w + svm.w0)
        assert np.isclose(float(dw0), 0.0), f"Expected dw0=0, got {dw0}"

    def test_all_violated_dw(self):
        """w=0, w0=0: dw = w - C/n * X.T @ y = 0 - C/n * X.T @ y."""
        # X=[[1],[-1]], y=[[1],[-1]], raw=[0,0], both violated
        # dw = 0 - 1/2 * [[1*1 + (-1)*(-1)]] = -1.0
        svm = self._svm([0.0], 0.0, C=1.0)
        X = np.array([[1.0], [-1.0]])
        y = np.array([[1.0], [-1.0]])
        _, dw, _ = svm.compute_hinge_loss_gradients(X, y, X @ svm.w + svm.w0)
        np.testing.assert_allclose(dw, np.array([[-1.0]]), atol=1e-8)

    def test_all_violated_dw0(self):
        """w=0, w0=0, y sums to 0 → dw0 = 0."""
        svm = self._svm([0.0], 0.0, C=1.0)
        X = np.array([[1.0], [-1.0]])
        y = np.array([[1.0], [-1.0]])
        _, _, dw0 = svm.compute_hinge_loss_gradients(X, y, X @ svm.w + svm.w0)
        assert np.isclose(float(dw0), 0.0), f"Expected dw0=0, got {dw0}"

    def test_partial_violation_dw(self):
        """Partial violation — only violated point contributes to dw hinge term."""
        svm = self._svm([1.0, 0.0], 0.0, C=1.0)
        X = np.array([[2.0, 0.0], [0.5, 0.0]])
        y = np.array([[1.0], [1.0]])
        # violated: idx-1 only; dw = w - C/n * x_viol * y_viol
        # = [1,0] - 1/2 * [0.5,0] * 1 = [0.75, 0]
        _, dw, _ = svm.compute_hinge_loss_gradients(X, y, X @ svm.w + svm.w0)
        np.testing.assert_allclose(dw, np.array([[0.75], [0.0]]), atol=1e-8)

    def test_partial_violation_dw0(self):
        """dw0 = -C/n * y_violated."""
        svm = self._svm([1.0, 0.0], 0.0, C=1.0)
        X = np.array([[2.0, 0.0], [0.5, 0.0]])
        y = np.array([[1.0], [1.0]])
        # only idx-1 violated, y_viol=1 → dw0 = -1/2 * 1 = -0.5
        _, _, dw0 = svm.compute_hinge_loss_gradients(X, y, X @ svm.w + svm.w0)
        assert np.isclose(float(dw0), -0.5), f"Expected -0.5, got {dw0}"

    def test_numerical_gradient_dw(self):
        """dw matches finite-difference numerical gradient."""
        rng = np.random.default_rng(7)
        n, p = 12, 3
        X = rng.standard_normal((n, p))
        y = np.sign(rng.standard_normal((n, 1)))
        y[y == 0] = 1.0
        C = 0.5

        svm = LinearSVM(C=C)
        svm.w = rng.standard_normal((p, 1))
        svm.w0 = float(rng.standard_normal())

        def loss_fn(w):
            raw = X @ w + svm.w0
            return 0.5 * np.sum(w ** 2) + C / n * np.sum(np.maximum(0, 1 - y * raw))

        raw_pred = X @ svm.w + svm.w0
        _, dw, _ = svm.compute_hinge_loss_gradients(X, y, raw_pred)
        num_dw = numerical_gradient(loss_fn, svm.w.copy())
        np.testing.assert_allclose(dw, num_dw, rtol=1e-4, atol=1e-4,
                                   err_msg="dw does not match numerical gradient")

    def test_numerical_gradient_dw0(self):
        """dw0 matches finite-difference numerical gradient."""
        rng = np.random.default_rng(8)
        n, p = 10, 2
        X = rng.standard_normal((n, p))
        y = np.sign(rng.standard_normal((n, 1)))
        y[y == 0] = 1.0
        C = 2.0

        svm = LinearSVM(C=C)
        svm.w = rng.standard_normal((p, 1))
        svm.w0 = float(rng.standard_normal())
        w_fixed = svm.w.copy()

        def loss_fn_w0(w0_arr):
            w0 = w0_arr[0]
            raw = X @ w_fixed + w0
            return 0.5 * np.sum(w_fixed ** 2) + C / n * np.sum(np.maximum(0, 1 - y * raw))

        raw_pred = X @ svm.w + svm.w0
        _, _, dw0 = svm.compute_hinge_loss_gradients(X, y, raw_pred)
        num_dw0 = numerical_gradient(loss_fn_w0, np.array([svm.w0]))
        assert np.isclose(float(dw0), float(num_dw0[0]), rtol=1e-4, atol=1e-4), \
            f"dw0={dw0} doesn't match numerical gradient {num_dw0[0]}"

    # --- integration: fit converges ---

    def test_fit_decreases_loss(self):
        """After fitting, loss should decrease from initial infinity."""
        X, y = make_separated_2d(n=30, seed=1)
        svm = LinearSVM(C=1.0, max_iter=500, learning_rate=0.05)
        svm.fit(X, y)
        assert svm.loss_history[-1] < np.inf

    def test_fit_predicts_correctly_on_separable(self):
        """fit() should achieve high accuracy on well-separated data."""
        X, y = make_separated_2d(n=40, gap=5.0, seed=2)
        svm = LinearSVM(C=5.0, max_iter=5000, learning_rate=0.05)
        svm.fit(X, y)
        acc = np.mean(svm.predict(X).ravel() == y)
        assert acc > 0.9, f"Expected >90% train accuracy, got {acc:.4f}"


# ===========================================================================
# 2. is_separating_hyperplane
# ===========================================================================

class TestIsSeparatingHyperplane:

    def test_returns_bool(self):
        X, y = make_separated_2d()
        result = is_separating_hyperplane(X, y, C=1.0)
        assert isinstance(result, (bool, np.bool_)), f"Expected bool, got {type(result)}"

    def test_separable_data_large_c(self):
        """Well-separated data + large C → separating hyperplane found."""
        X, y = make_separated_2d(n=30, gap=5.0, seed=3)
        assert is_separating_hyperplane(X, y, C=100.0)

    def test_separable_data_small_c_might_not_separate(self):
        """Very small C may not find a separating hyperplane (soft-margin allows errors)."""
        X, y = make_separated_2d(n=30, gap=1.0, seed=4)
        # With C very small, the classifier barely penalizes violations
        result = is_separating_hyperplane(X, y, C=0.001)
        assert isinstance(result, (bool, np.bool_))

    def test_non_separable_low_c_returns_false(self):
        """Overlapping classes with low C should return False."""
        # Create interleaved (non-separable) data
        rng = np.random.default_rng(5)
        X = rng.standard_normal((60, 2))
        y = np.array([1, -1] * 30)  # alternating labels → not separable
        result = is_separating_hyperplane(X, y, C=0.01)
        assert result is False or result == False

    def test_notebook_training_data_c30(self):
        """The notebook's 4D training set should have a separating hyperplane at C=30."""
        mu1 = np.array([-1.0, 1.0, -2.0, -1.0])
        mu2 = np.array([1.0, -1.0, 1.5, 2.0])
        X_train, y_train = sample_data(4, np.vstack([mu1, mu2]), 300, 300, seed=5)
        assert is_separating_hyperplane(X_train, y_train, C=30)

    def test_notebook_training_data_c0_1_not_separating(self):
        """The notebook's 4D training set should NOT be separating at C=0.1."""
        mu1 = np.array([-1.0, 1.0, -2.0, -1.0])
        mu2 = np.array([1.0, -1.0, 1.5, 2.0])
        X_train, y_train = sample_data(4, np.vstack([mu1, mu2]), 300, 300, seed=5)
        assert not is_separating_hyperplane(X_train, y_train, C=0.1)

    def test_uses_default_svm_params(self):
        """Function must use default LinearSVM params (max_iter=100000, etc.)."""
        # Test that it doesn't crash and returns a reasonable result
        X, y = make_separated_2d(n=20, gap=4.0, seed=6)
        result = is_separating_hyperplane(X, y, C=10.0)
        assert isinstance(result, (bool, np.bool_))

    def test_separating_means_zero_train_error(self):
        """If True is returned, all training points should be correctly classified."""
        X, y = make_separated_2d(n=20, gap=5.0, seed=7)
        if is_separating_hyperplane(X, y, C=50.0):
            # Verify by actually fitting
            svm = LinearSVM(C=50.0, max_iter=100000, learning_rate=0.05, eps=1e-10,
                            random_state=42)
            svm.fit(X, y)
            acc = np.mean(svm.predict(X).ravel() == y)
            assert acc == 1.0, f"is_separating_hyperplane=True but train acc={acc}"


# ===========================================================================
# 3. cross_validation
# ===========================================================================

class TestCrossValidation:

    def _data(self, seed=0):
        return make_separated_2d(n=50, gap=4.0, seed=seed)

    def test_returns_float(self):
        X, y = self._data()
        clf = LinearSVM(C=1.0, max_iter=2000)
        acc = cross_validation(X, y, n_folds=5, classifier=clf)
        assert isinstance(acc, (float, np.floating)), f"Expected float, got {type(acc)}"

    def test_accuracy_in_unit_interval(self):
        X, y = self._data()
        clf = LinearSVM(C=1.0, max_iter=2000)
        acc = cross_validation(X, y, n_folds=5, classifier=clf)
        assert 0.0 <= acc <= 1.0, f"Accuracy {acc} outside [0, 1]"

    def test_high_accuracy_on_separable_data(self):
        """CV accuracy should be high for well-separated data."""
        X, y = self._data()
        clf = LinearSVM(C=10.0, max_iter=10000)
        acc = cross_validation(X, y, n_folds=5, classifier=clf)
        assert acc > 0.9, f"Expected >90% CV accuracy on separable data, got {acc}"

    def test_reproducibility_same_seed(self):
        X, y = self._data()
        clf1 = LinearSVM(C=1.0, max_iter=2000)
        clf2 = LinearSVM(C=1.0, max_iter=2000)
        acc1 = cross_validation(X, y, n_folds=5, classifier=clf1, random_state=42)
        acc2 = cross_validation(X, y, n_folds=5, classifier=clf2, random_state=42)
        assert acc1 == acc2, "Same random_state must yield identical accuracy"

    def test_different_seeds_may_differ(self):
        """Different seeds don't crash and each returns a valid accuracy."""
        X, y = self._data(seed=1)
        clf1 = LinearSVM(C=1.0, max_iter=2000)
        clf2 = LinearSVM(C=1.0, max_iter=2000)
        acc1 = cross_validation(X, y, n_folds=5, classifier=clf1, random_state=1)
        acc2 = cross_validation(X, y, n_folds=5, classifier=clf2, random_state=99)
        assert 0.0 <= acc1 <= 1.0
        assert 0.0 <= acc2 <= 1.0

    def test_2_fold(self):
        X, y = self._data()
        clf = LinearSVM(C=5.0, max_iter=5000)
        acc = cross_validation(X, y, n_folds=2, classifier=clf)
        assert 0.0 <= acc <= 1.0

    def test_10_fold(self):
        X, y = self._data()
        clf = LinearSVM(C=5.0, max_iter=5000)
        acc = cross_validation(X, y, n_folds=10, classifier=clf)
        assert 0.0 <= acc <= 1.0

    def test_does_not_modify_original_data(self):
        X, y = self._data()
        X_copy = X.copy()
        y_copy = y.copy()
        clf = LinearSVM(C=1.0, max_iter=500)
        cross_validation(X, y, n_folds=5, classifier=clf)
        np.testing.assert_array_equal(X, X_copy, err_msg="X was modified")
        np.testing.assert_array_equal(y, y_copy, err_msg="y was modified")

    def test_n_folds_equal_n_samples_loocv(self):
        """n_folds == n_samples implements leave-one-out CV."""
        X = np.array([[2.0, 0.0], [-2.0, 0.0], [1.9, 0.1], [-1.9, -0.1]])
        y = np.array([1, -1, 1, -1])
        clf = LinearSVM(C=10.0, max_iter=10000)
        acc = cross_validation(X, y, n_folds=4, classifier=clf)
        assert 0.0 <= acc <= 1.0

    def test_higher_c_higher_accuracy_on_separable(self):
        """For separable data, increasing C should not hurt CV accuracy."""
        X, y = self._data()
        clf_low = LinearSVM(C=0.01, max_iter=5000)
        clf_high = LinearSVM(C=50.0, max_iter=5000)
        acc_low = cross_validation(X, y, n_folds=5, classifier=clf_low, random_state=1)
        acc_high = cross_validation(X, y, n_folds=5, classifier=clf_high, random_state=1)
        assert acc_high >= acc_low - 0.1, \
            f"Higher C should not significantly hurt accuracy on separable data: {acc_low} vs {acc_high}"

    def test_repeated_calls_consistent(self):
        """Calling cross_validation twice on the same clf returns same result (no state leak)."""
        X, y = self._data()
        clf = LinearSVM(C=2.0, max_iter=2000)
        acc1 = cross_validation(X, y, n_folds=5, classifier=clf, random_state=42)
        acc2 = cross_validation(X, y, n_folds=5, classifier=clf, random_state=42)
        assert np.isclose(acc1, acc2), "Repeated CV with same seed should give identical result"


# ===========================================================================
# 4. KernelSVM._lambda_to_weights
# ===========================================================================

class TestLambdaToWeights:

    @staticmethod
    def _svm_with_svs(X, lambda_star, gamma=1.0, tol=1e-5, C=10.0):
        """Build a KernelSVM and set support_vectors_ as fit() would."""
        svm = KernelSVM(C=C, kernel="rbf", gamma=gamma, tol=tol)
        svm._gamma = gamma
        svm.support_mask = lambda_star > tol
        svm.support_vectors_ = X[svm.support_mask]
        return svm

    def test_w_shape(self):
        """w should have shape (n_support_vectors, 1)."""
        X = np.array([[1.0, 0.0], [-1.0, 0.0], [0.5, 0.5], [-0.5, -0.5]])
        y = np.array([1.0, -1.0, 1.0, -1.0])
        lambda_star = np.array([0.4, 0.4, 0.0, 0.0])
        svm = self._svm_with_svs(X, lambda_star)
        w, _ = svm._lambda_to_weights(X, y, lambda_star)
        n_sv = int(np.sum(lambda_star > svm.tol))
        assert w.shape == (n_sv, 1), f"Expected w shape ({n_sv}, 1), got {w.shape}"

    def test_w0_is_scalar(self):
        """w0 should be a scalar."""
        X = np.array([[2.0, 0.0], [-2.0, 0.0]])
        y = np.array([1.0, -1.0])
        lambda_star = np.array([0.3, 0.3])
        svm = self._svm_with_svs(X, lambda_star, C=1.0)
        _, w0 = svm._lambda_to_weights(X, y, lambda_star)
        assert np.isscalar(w0) or np.asarray(w0).shape == (), \
            f"w0 should be scalar, got {type(w0)}"

    def test_w_values_are_lambda_times_y(self):
        """w_j = lambda_j * y_j for each support vector."""
        X = np.array([[2.0, 0.0], [-2.0, 0.0]])
        y = np.array([1.0, -1.0])
        lambda_star = np.array([0.3, 0.3])
        svm = self._svm_with_svs(X, lambda_star, C=1.0)
        w, _ = svm._lambda_to_weights(X, y, lambda_star)
        # Expected: [[0.3 * 1.0], [0.3 * (-1.0)]] = [[0.3], [-0.3]]
        expected_w = np.array([[0.3], [-0.3]])
        np.testing.assert_allclose(w, expected_w, atol=1e-6,
                                   err_msg="w should be lambda * y for each support vector")

    def test_non_support_vectors_excluded(self):
        """Points with lambda ≤ tol should not appear in w."""
        X = np.array([[1.0, 0.0], [-1.0, 0.0], [0.5, 0.0]])
        y = np.array([1.0, -1.0, 1.0])
        lambda_star = np.array([0.5, 0.5, 0.0])  # third point is NOT a SV
        svm = self._svm_with_svs(X, lambda_star, C=2.0)
        w, _ = svm._lambda_to_weights(X, y, lambda_star)
        assert w.shape[0] == 2, f"Only 2 SVs, but got w.shape={w.shape}"

    
    def test_via_full_fit_weights_shape(self):
        """After fit(), w has shape (n_support_vectors, 1)."""
        X, y = make_separated_2d(n=20, gap=3.0, seed=10)
        svm = KernelSVM(C=5.0, kernel="rbf", gamma=0.5, tol=1e-5)
        svm.fit(X, y)
        n_sv = svm.support_vectors_.shape[0]
        assert svm.w.shape == (n_sv, 1), \
            f"Expected w shape ({n_sv}, 1), got {svm.w.shape}"


# ===========================================================================
# 5. KernelSVM.fit
# ===========================================================================

class TestKernelSVMFit:

    def _data(self, n=30, seed=0):
        return make_separated_2d(n=n, gap=3.0, seed=seed)

    def test_returns_self(self):
        X, y = self._data()
        svm = KernelSVM(C=1.0, kernel="rbf", gamma=0.5)
        result = svm.fit(X, y)
        assert result is svm, "fit() should return self"

    def test_sets_support_vectors(self):
        X, y = self._data()
        svm = KernelSVM(C=1.0, kernel="rbf", gamma=0.5)
        svm.fit(X, y)
        assert svm.support_vectors_ is not None
        assert svm.support_vectors_.ndim == 2
        assert svm.support_vectors_.shape[1] == X.shape[1]

    def test_sets_w_and_w0(self):
        X, y = self._data()
        svm = KernelSVM(C=1.0, kernel="rbf", gamma=0.5)
        svm.fit(X, y)
        assert svm.w is not None
        assert svm.w0 is not None

    def test_sets_lambda_star(self):
        X, y = self._data()
        svm = KernelSVM(C=1.0, kernel="rbf", gamma=0.5)
        svm.fit(X, y)
        assert svm.lambda_star is not None
        assert len(svm.lambda_star) == len(y)

    def test_lambda_star_lower_bound(self):
        """lambda_i >= 0 (dual feasibility)."""
        X, y = self._data()
        svm = KernelSVM(C=1.0, kernel="rbf", gamma=0.5)
        svm.fit(X, y)
        assert np.all(svm.lambda_star >= -1e-4), \
            f"lambda_star has values below 0: {svm.lambda_star.min()}"

    def test_lambda_star_upper_bound(self):
        """lambda_i <= C (dual feasibility)."""
        X, y = self._data()
        C = 2.0
        svm = KernelSVM(C=C, kernel="rbf", gamma=0.5)
        svm.fit(X, y)
        assert np.all(svm.lambda_star <= C + 1e-4), \
            f"lambda_star has values above C={C}: {svm.lambda_star.max()}"

    def test_dual_equality_constraint(self):
        """sum(lambda_i * y_i) ≈ 0 (dual equality constraint)."""
        X, y = self._data()
        svm = KernelSVM(C=5.0, kernel="rbf", gamma=1.0)
        svm.fit(X, y)
        y_pm1 = np.where(y == 0, -1.0, y.astype(float))
        residual = abs(np.dot(svm.lambda_star, y_pm1))
        assert residual < 1e-3, f"Equality constraint violated: |sum(lambda*y)|={residual}"

    def test_predict_returns_pm1_only(self):
        """predict() must return only {-1, 1}."""
        X, y = self._data()
        svm = KernelSVM(C=1.0, kernel="rbf", gamma=0.5)
        svm.fit(X, y)
        preds = svm.predict(X)
        unique = set(np.unique(preds))
        assert unique.issubset({-1.0, 1.0}), f"Unexpected prediction values: {unique}"

    def test_score_in_unit_interval(self):
        """score() should always be in [0, 1]."""
        X, y = self._data()
        svm = KernelSVM(C=1.0, kernel="rbf", gamma=0.5)
        svm.fit(X, y)
        s = svm.score(X, y)
        assert 0.0 <= s <= 1.0, f"score={s} outside [0,1]"

    def test_support_vectors_are_subset_of_training(self):
        """Every support vector must be a training point."""
        X, y = self._data()
        svm = KernelSVM(C=1.0, kernel="rbf", gamma=0.5)
        svm.fit(X, y)
        for sv in svm.support_vectors_:
            in_X = np.any(np.all(np.isclose(X, sv[None, :]), axis=1))
            assert in_X, f"Support vector {sv} not found in training data"

    def test_gamma_none_defaults_to_1_over_n_features(self):
        """When gamma=None, _gamma should be set to 1/n_features after fit."""
        X, y = self._data()
        svm = KernelSVM(C=1.0, kernel="rbf", gamma=None)
        svm.fit(X, y)
        assert np.isclose(svm._gamma, 1.0 / X.shape[1]), \
            f"Expected _gamma={1.0/X.shape[1]}, got {svm._gamma}"

    def test_p_matrix_structure(self):
        """P = outer product of (y * K) — verify QP is set up correctly via dual constraint."""
        # Indirect: if P is wrong, the dual constraint sum(lambda*y)=0 will be violated.
        # This is already covered by test_dual_equality_constraint.
        # Here we just verify the solver ran (lambda_star not all-zero).
        X, y = self._data(n=20)
        svm = KernelSVM(C=1.0, kernel="rbf", gamma=1.0)
        svm.fit(X, y)
        assert np.any(svm.lambda_star > svm.tol), \
            "No support vectors found — P/q setup may be wrong"

    def test_labels_0_1_converted(self):
        """fit() should work when labels are in {0, 1} instead of {-1, 1}."""
        X, _ = self._data()
        y_01 = (np.array([1] * 30 + [-1] * 30) == 1).astype(int)  # {0, 1}
        svm = KernelSVM(C=5.0, kernel="rbf", gamma=0.5)
        svm.fit(X, y_01)
        preds = svm.predict(X)
        assert set(np.unique(preds)).issubset({-1.0, 1.0})


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
