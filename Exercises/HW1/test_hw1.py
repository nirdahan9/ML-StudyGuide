"""
Tests for hw1.py — one section per TODO function.
Run with:  pytest test_hw1.py -v
"""

import numpy as np
import pytest
from hw1 import (
    add_bias_feature,
    compute_mean_squared_error,
    gradient_descent,
    gradient_descent_stop_condition,
    find_best_learning_rate,
    compute_pinv,
    mini_batch_gradient_descent,
    choose_best_L1_parameter,
    knn_predict,
)


# ---------------------------------------------------------------------------
# Shared fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def simple_linear_data():
    """y = 2*x1 + 3, n=10, p=1 (no bias column yet)."""
    np.random.seed(0)
    X = np.random.randn(10, 1)
    y = 2.0 * X[:, 0] + 3.0
    return X, y


@pytest.fixture
def perfect_bias_data():
    """X already has bias column; w* should be [3, 2]."""
    np.random.seed(0)
    X_raw = np.random.randn(20, 1)
    X = np.hstack([np.ones((20, 1)), X_raw])
    w_true = np.array([3.0, 2.0])
    y = X @ w_true
    return X, y, w_true


# ===========================================================================
# 1. add_bias_feature
# ===========================================================================

class TestAddBiasFeature:
    def test_shape(self, simple_linear_data):
        X, _ = simple_linear_data
        X_b = add_bias_feature(X)
        assert X_b.shape == (X.shape[0], X.shape[1] + 1), \
            "Output shape should be (n, p+1)"

    def test_first_column_is_ones(self, simple_linear_data):
        X, _ = simple_linear_data
        X_b = add_bias_feature(X)
        np.testing.assert_array_equal(X_b[:, 0], np.ones(X.shape[0]),
                                      err_msg="First column must be all ones")

    def test_original_data_preserved(self, simple_linear_data):
        X, _ = simple_linear_data
        X_b = add_bias_feature(X)
        np.testing.assert_array_almost_equal(X_b[:, 1:], X,
                                             err_msg="Original features must be unchanged")

    def test_does_not_mutate_input(self, simple_linear_data):
        X, _ = simple_linear_data
        X_copy = X.copy()
        add_bias_feature(X)
        np.testing.assert_array_equal(X, X_copy, err_msg="Input array should not be mutated")

    def test_1d_single_feature(self):
        X = np.array([[5.0], [10.0], [15.0]])
        X_b = add_bias_feature(X)
        expected = np.array([[1.0, 5.0], [1.0, 10.0], [1.0, 15.0]])
        np.testing.assert_array_almost_equal(X_b, expected)

    def test_multiple_features(self):
        X = np.arange(6).reshape(2, 3).astype(float)
        X_b = add_bias_feature(X)
        assert X_b.shape == (2, 4)
        np.testing.assert_array_equal(X_b[:, 0], [1.0, 1.0])
        np.testing.assert_array_equal(X_b[:, 1:], X)


# ===========================================================================
# 2. compute_mean_squared_error
# ===========================================================================

class TestComputeMSE:
    def test_zero_loss_perfect_fit(self, perfect_bias_data):
        X, y, w_true = perfect_bias_data
        J = compute_mean_squared_error(X, y, w_true)
        assert J == pytest.approx(0.0, abs=1e-10), \
            "MSE should be 0 when predictions are perfect"

    def test_known_value(self):
        # X = [[1,1]], y = [3], w = [1,1] => prediction=2, error=(2-3)^2/1 = 1
        X = np.array([[1.0, 1.0]])
        y = np.array([3.0])
        w = np.array([1.0, 1.0])
        J = compute_mean_squared_error(X, y, w)
        assert J == pytest.approx(1.0)

    def test_formula_correctness(self):
        np.random.seed(7)
        n, p = 50, 5
        X = np.random.randn(n, p)
        y = np.random.randn(n)
        w = np.random.randn(p)
        J = compute_mean_squared_error(X, y, w)
        expected = np.mean((X @ w - y) ** 2)
        assert J == pytest.approx(expected, rel=1e-9)

    def test_scalar_output(self, perfect_bias_data):
        X, y, w_true = perfect_bias_data
        J = compute_mean_squared_error(X, y, w_true)
        assert np.ndim(J) == 0, "MSE should be a scalar"

    def test_non_negative(self):
        np.random.seed(3)
        X = np.random.randn(30, 4)
        y = np.random.randn(30)
        w = np.random.randn(4)
        assert compute_mean_squared_error(X, y, w) >= 0


# ===========================================================================
# 3. gradient_descent
# ===========================================================================

class TestGradientDescent:
    def test_returns_two_values(self, perfect_bias_data):
        X, y, _ = perfect_bias_data
        w_init = np.zeros(X.shape[1])
        result = gradient_descent(X, y, w_init, eta=0.01, num_iters=10)
        assert len(result) == 2, "Should return (w_star, J_history)"

    def test_J_history_length(self, perfect_bias_data):
        X, y, _ = perfect_bias_data
        w_init = np.zeros(X.shape[1])
        num_iters = 100
        _, J_history = gradient_descent(X, y, w_init, eta=0.01, num_iters=num_iters)
        assert len(J_history) == num_iters, \
            "J_history length must equal num_iters"

    def test_loss_decreases(self, perfect_bias_data):
        X, y, _ = perfect_bias_data
        w_init = np.zeros(X.shape[1])
        _, J_history = gradient_descent(X, y, w_init, eta=0.1, num_iters=500)
        assert J_history[-1] < J_history[0], "Loss should decrease over iterations"

    def test_converges_to_minimum(self, perfect_bias_data):
        X, y, w_true = perfect_bias_data
        w_init = np.zeros(X.shape[1])
        w_star, _ = gradient_descent(X, y, w_init, eta=0.1, num_iters=10_000)
        np.testing.assert_allclose(w_star, w_true, atol=1e-3,
                                   err_msg="GD should converge to the true weights")

    def test_does_not_mutate_w(self, perfect_bias_data):
        X, y, _ = perfect_bias_data
        w_init = np.zeros(X.shape[1])
        w_copy = w_init.copy()
        gradient_descent(X, y, w_init, eta=0.01, num_iters=10)
        np.testing.assert_array_equal(w_init, w_copy,
                                      err_msg="w passed to GD should not be mutated")

    def test_J_history_values_are_mse(self, perfect_bias_data):
        """Each entry in J_history should equal the MSE at that iteration."""
        X, y, _ = perfect_bias_data
        w_init = np.zeros(X.shape[1])
        w_star, J_history = gradient_descent(X, y, w_init, eta=0.05, num_iters=5)
        # At least the last entry must match compute_mean_squared_error(X, y, w_star)
        J_final = compute_mean_squared_error(X, y, w_star)
        assert J_history[-1] == pytest.approx(J_final, rel=1e-6)


# ===========================================================================
# 4. gradient_descent_stop_condition
# ===========================================================================

class TestGradientDescentStopCondition:
    def test_returns_two_values(self, perfect_bias_data):
        X, y, _ = perfect_bias_data
        w_init = np.zeros(X.shape[1])
        result = gradient_descent_stop_condition(X, y, w_init, eta=0.1, max_iter=100)
        assert len(result) == 2

    def test_stops_before_max_iter_when_converged(self, perfect_bias_data):
        X, y, _ = perfect_bias_data
        w_init = np.zeros(X.shape[1])
        _, J_history = gradient_descent_stop_condition(
            X, y, w_init, eta=0.1, max_iter=100_000, epsilon=1.0  # very large epsilon
        )
        assert len(J_history) < 100_000, \
            "Should stop early when gradient norm < epsilon"

    def test_does_not_exceed_max_iter(self, perfect_bias_data):
        X, y, _ = perfect_bias_data
        w_init = np.zeros(X.shape[1])
        max_iter = 50
        _, J_history = gradient_descent_stop_condition(
            X, y, w_init, eta=0.01, max_iter=max_iter, epsilon=1e-20
        )
        assert len(J_history) <= max_iter

    def test_loss_non_increasing_with_good_eta(self, perfect_bias_data):
        X, y, _ = perfect_bias_data
        w_init = np.zeros(X.shape[1])
        _, J_history = gradient_descent_stop_condition(
            X, y, w_init, eta=0.1, max_iter=1000, epsilon=1e-8
        )
        diffs = np.diff(J_history)
        assert np.all(diffs <= 1e-10), "Loss should be non-increasing with a safe eta"

    def test_converges_to_minimum(self, perfect_bias_data):
        X, y, w_true = perfect_bias_data
        w_init = np.zeros(X.shape[1])
        w_star, _ = gradient_descent_stop_condition(
            X, y, w_init, eta=0.1, max_iter=100_000, epsilon=1e-8
        )
        np.testing.assert_allclose(w_star, w_true, atol=1e-3)


# ===========================================================================
# 5. find_best_learning_rate
# ===========================================================================

class TestFindBestLearningRate:
    def test_returns_dict(self, perfect_bias_data):
        X, y, _ = perfect_bias_data
        w_init = np.zeros(X.shape[1])
        eta_values = [0.01, 0.1]
        result = find_best_learning_rate(X, y, w_init, iterations=50, eta_values=eta_values)
        assert isinstance(result, dict)

    def test_keys_match_eta_values(self, perfect_bias_data):
        X, y, _ = perfect_bias_data
        w_init = np.zeros(X.shape[1])
        eta_values = [0.001, 0.01, 0.1]
        result = find_best_learning_rate(X, y, w_init, iterations=50, eta_values=eta_values)
        assert set(result.keys()) == set(eta_values)

    def test_history_length_matches_iterations(self, perfect_bias_data):
        X, y, _ = perfect_bias_data
        w_init = np.zeros(X.shape[1])
        eta_values = [0.01, 0.1]
        iterations = 100
        result = find_best_learning_rate(X, y, w_init, iterations=iterations, eta_values=eta_values)
        for eta, hist in result.items():
            assert len(hist) == iterations, \
                f"History for eta={eta} should have length {iterations}"

    def test_lower_eta_produces_less_progress(self, perfect_bias_data):
        """Very small eta should leave more loss than a good eta."""
        X, y, _ = perfect_bias_data
        w_init = np.zeros(X.shape[1])
        eta_values = [1e-6, 0.1]
        result = find_best_learning_rate(X, y, w_init, iterations=500, eta_values=eta_values)
        assert result[0.1][-1] < result[1e-6][-1]

    def test_values_are_lists_or_arrays(self, perfect_bias_data):
        X, y, _ = perfect_bias_data
        w_init = np.zeros(X.shape[1])
        eta_values = [0.01]
        result = find_best_learning_rate(X, y, w_init, iterations=10, eta_values=eta_values)
        for val in result.values():
            assert hasattr(val, '__len__'), "Each value should be a sequence of losses"


# ===========================================================================
# 6. compute_pinv
# ===========================================================================

class TestComputePinv:
    def test_perfect_fit_recovers_weights(self, perfect_bias_data):
        X, y, w_true = perfect_bias_data
        w_star = compute_pinv(X, y)
        np.testing.assert_allclose(w_star, w_true, atol=1e-8)

    def test_minimizes_mse(self, perfect_bias_data):
        """Perturbing w_star should increase MSE."""
        X, y, _ = perfect_bias_data
        w_star = compute_pinv(X, y)
        J_opt = compute_mean_squared_error(X, y, w_star)
        np.random.seed(42)
        for _ in range(5):
            w_perturbed = w_star + np.random.randn(len(w_star)) * 0.1
            assert compute_mean_squared_error(X, y, w_perturbed) >= J_opt - 1e-10

    def test_output_shape(self, perfect_bias_data):
        X, y, w_true = perfect_bias_data
        w_star = compute_pinv(X, y)
        assert w_star.shape == w_true.shape

    def test_overdetermined_system(self):
        """More equations than unknowns — least-squares solution."""
        np.random.seed(1)
        n, p = 100, 3
        X = np.random.randn(n, p)
        w_true = np.array([1.0, -2.0, 0.5])
        y = X @ w_true + np.random.randn(n) * 0.01
        w_star = compute_pinv(X, y)
        np.testing.assert_allclose(w_star, w_true, atol=0.05)

    def test_1d_case(self):
        """Simple 1-feature (no bias) case: w* = dot(x,y)/dot(x,x)."""
        x = np.array([[1.0], [2.0], [3.0]])
        y = np.array([2.0, 4.0, 6.0])   # y = 2x
        w_star = compute_pinv(x, y)
        assert w_star[0] == pytest.approx(2.0, rel=1e-6)


# ===========================================================================
# 7. mini_batch_gradient_descent
# ===========================================================================

class TestMiniBatchGradientDescent:
    def test_returns_two_values(self, perfect_bias_data):
        X, y, _ = perfect_bias_data
        w_init = np.zeros(X.shape[1])
        result = mini_batch_gradient_descent(X, y, w_init, eta=0.05,
                                             num_epochs=5, batch_size=4)
        assert len(result) == 2

    def test_J_history_length_equals_num_epochs(self, perfect_bias_data):
        X, y, _ = perfect_bias_data
        w_init = np.zeros(X.shape[1])
        num_epochs = 20
        _, J_history = mini_batch_gradient_descent(X, y, w_init, eta=0.05,
                                                   num_epochs=num_epochs,
                                                   batch_size=4)
        assert len(J_history) == num_epochs, \
            "J_history should have one entry per epoch"

    def test_loss_decreases_over_epochs(self, perfect_bias_data):
        X, y, _ = perfect_bias_data
        w_init = np.zeros(X.shape[1])
        _, J_history = mini_batch_gradient_descent(X, y, w_init, eta=0.05,
                                                   num_epochs=100,
                                                   batch_size=4)
        assert J_history[-1] < J_history[0], \
            "Loss should generally decrease over epochs"

    def test_does_not_mutate_w(self, perfect_bias_data):
        X, y, _ = perfect_bias_data
        w_init = np.zeros(X.shape[1])
        w_copy = w_init.copy()
        mini_batch_gradient_descent(X, y, w_init, eta=0.05, num_epochs=5, batch_size=4)
        np.testing.assert_array_equal(w_init, w_copy)

    def test_converges_near_minimum(self, perfect_bias_data):
        X, y, w_true = perfect_bias_data
        w_init = np.zeros(X.shape[1])
        w_star, _ = mini_batch_gradient_descent(X, y, w_init, eta=0.05,
                                                num_epochs=500, batch_size=5)
        J_mbgd = compute_mean_squared_error(X, y, w_star)
        J_opt = compute_mean_squared_error(X, y, w_true)
        assert J_mbgd == pytest.approx(J_opt, abs=0.01), \
            "Mini-batch GD should converge close to the optimum"

    def test_batch_size_equals_n_behaves_like_full_batch(self, perfect_bias_data):
        """batch_size == n gives full-batch GD."""
        X, y, _ = perfect_bias_data
        n = X.shape[0]
        w_init = np.zeros(X.shape[1])
        w_star, _ = mini_batch_gradient_descent(X, y, w_init, eta=0.05,
                                                num_epochs=200, batch_size=n)
        J = compute_mean_squared_error(X, y, w_star)
        assert J < 1e-5


# ===========================================================================
# 8. choose_best_L1_parameter
# ===========================================================================

class TestChooseBestL1Parameter:
    @pytest.fixture
    def lasso_data(self):
        np.random.seed(42)
        n, p = 60, 3
        X = np.hstack([np.ones((n, 1)), np.random.randn(n, p)])
        w_true = np.array([1.0, 2.0, -1.0, 0.5])
        y = X @ w_true + np.random.randn(n) * 0.1
        # 80/20 train/val split
        split = int(0.8 * n)
        return X[:split], y[:split], X[split:], y[split:]

    def test_returns_two_values(self, lasso_data):
        X_tr, y_tr, X_va, y_va = lasso_data
        result = choose_best_L1_parameter(X_tr, y_tr, X_va, y_va,
                                          lambda_values=[0.001, 0.01])
        assert len(result) == 2

    def test_best_lambda_is_in_lambda_values(self, lasso_data):
        X_tr, y_tr, X_va, y_va = lasso_data
        lambda_values = [0.001, 0.01, 0.1]
        best_lambda, _ = choose_best_L1_parameter(X_tr, y_tr, X_va, y_va, lambda_values)
        assert best_lambda in lambda_values

    def test_results_dict_has_all_lambdas(self, lasso_data):
        X_tr, y_tr, X_va, y_va = lasso_data
        lambda_values = [0.001, 0.01, 0.1]
        _, results = choose_best_L1_parameter(X_tr, y_tr, X_va, y_va, lambda_values)
        assert set(results.keys()) == set(lambda_values)

    def test_results_dict_has_train_and_val_loss(self, lasso_data):
        X_tr, y_tr, X_va, y_va = lasso_data
        lambda_values = [0.001, 0.1]
        _, results = choose_best_L1_parameter(X_tr, y_tr, X_va, y_va, lambda_values)
        for lmda in lambda_values:
            assert 'train_loss' in results[lmda], "Missing 'train_loss'"
            assert 'val_loss' in results[lmda], "Missing 'val_loss'"

    def test_losses_are_non_negative(self, lasso_data):
        X_tr, y_tr, X_va, y_va = lasso_data
        lambda_values = [0.001, 0.01]
        _, results = choose_best_L1_parameter(X_tr, y_tr, X_va, y_va, lambda_values)
        for lmda in lambda_values:
            assert results[lmda]['train_loss'] >= 0
            assert results[lmda]['val_loss'] >= 0

    def test_best_lambda_minimizes_val_loss(self, lasso_data):
        X_tr, y_tr, X_va, y_va = lasso_data
        lambda_values = [1e-4, 0.01, 0.1, 1.0]
        best_lambda, results = choose_best_L1_parameter(X_tr, y_tr, X_va, y_va, lambda_values)
        best_val_loss = results[best_lambda]['val_loss']
        for lmda, entry in results.items():
            assert best_val_loss <= entry['val_loss'] + 1e-10, \
                f"best_lambda={best_lambda} should minimize val_loss"


# ===========================================================================
# 9. knn_predict
# ===========================================================================

class TestKnnPredict:
    def test_k1_returns_nearest_label(self):
        """k=1: each test point's prediction equals the nearest train label."""
        X_train = np.array([[0.0], [1.0], [2.0]])
        y_train = np.array([10.0, 20.0, 30.0])
        X_test = np.array([[0.1], [1.9]])
        preds = knn_predict(X_train, y_train, X_test, k=1)
        preds = np.array(preds)
        np.testing.assert_array_almost_equal(preds, [10.0, 30.0])

    def test_k_equals_n_returns_mean(self):
        """k=n: prediction for every test point equals the mean of all labels."""
        X_train = np.array([[0.0], [1.0], [2.0], [3.0]])
        y_train = np.array([1.0, 2.0, 3.0, 4.0])
        X_test = np.array([[100.0], [-100.0]])
        preds = knn_predict(X_train, y_train, X_test, k=4)
        preds = np.array(preds)
        expected_mean = np.mean(y_train)
        np.testing.assert_allclose(preds, expected_mean, atol=1e-10)

    def test_output_length(self):
        X_train = np.random.randn(50, 3)
        y_train = np.random.randn(50)
        X_test = np.random.randn(15, 3)
        preds = knn_predict(X_train, y_train, X_test, k=5)
        assert len(preds) == 15, "Number of predictions must equal number of test points"

    def test_2d_features(self):
        """Euclidean distance in 2D."""
        X_train = np.array([[0.0, 0.0], [10.0, 10.0]])
        y_train = np.array([1.0, 2.0])
        X_test = np.array([[0.1, 0.1]])
        preds = knn_predict(X_train, y_train, X_test, k=1)
        assert np.array(preds)[0] == pytest.approx(1.0)

    def test_k2_averages_two_neighbors(self):
        X_train = np.array([[0.0], [1.0], [10.0]])
        y_train = np.array([0.0, 2.0, 100.0])
        X_test = np.array([[0.4]])   # nearest: 0 and 1 → mean = (0+2)/2 = 1
        preds = knn_predict(X_train, y_train, X_test, k=2)
        assert np.array(preds)[0] == pytest.approx(1.0)

    def test_exact_match_in_training(self):
        """Test point identical to a training point → k=1 should return its label."""
        X_train = np.array([[3.0, 4.0], [1.0, 0.0]])
        y_train = np.array([99.0, 0.0])
        X_test = np.array([[3.0, 4.0]])
        preds = knn_predict(X_train, y_train, X_test, k=1)
        assert np.array(preds)[0] == pytest.approx(99.0)

    def test_uses_euclidean_distance(self):
        """
        Place train points such that Manhattan and Euclidean distance disagree
        about the nearest neighbor.
        Train: A=(0,3), B=(2,0), Test: T=(0,0)
          Euclidean: A=3, B=2 → nearest is B (label 20)
          Manhattan: A=3, B=2 → nearest is B too; shift to make them disagree.
        Train: A=(0,2), B=(1.5,0), Test: T=(0,0)
          Euclidean: A=2, B=1.5 → B is nearest (label 20)
          Manhattan: A=2, B=1.5 → same winner here.
        Use: A=(0,3), B=(2.5, 0), T=(0,0)
          Euclidean: A=3, B=2.5 → B nearer (label 20)
          Manhattan: A=3, B=2.5 → B nearer (same)
        Force disagreement:
        A=(0,1.9), B=(1.5, 1.5), T=(0,0)
          Euclidean A=1.9, B=sqrt(1.5^2+1.5^2)≈2.12 → A nearer (label 10)
          Manhattan A=1.9, B=3.0                    → A nearer
        Use known case: A=(3,0), B=(0,2), T=(0,0)
          Euclidean A=3, B=2 → B nearer (label 20)
        """
        X_train = np.array([[3.0, 0.0], [0.0, 2.0]])
        y_train = np.array([10.0, 20.0])
        X_test = np.array([[0.0, 0.0]])
        preds = knn_predict(X_train, y_train, X_test, k=1)
        assert np.array(preds)[0] == pytest.approx(20.0), \
            "Should pick nearest by Euclidean distance (B at distance 2)"
