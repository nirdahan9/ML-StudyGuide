"""
Comprehensive test suite for hw6.py (K-means + Gaussian Mixture Models).

Run with:  pytest test_hw6.py -v

Covers every function/class required by the assignment, with many edge cases:
    1.  get_random_centroids
    2.  l_p_dist_from_centroids
    3.  kmeans
    4.  norm_pdf
    5.  gmm_pdf
    6.  GMM            (fit / expectation / maximization / loss / pdf)
    7.  NaiveBayesGMM  (fit / predict)

Tests rely only on numpy, scipy (for ground-truth reference values) and the
Python standard library, and do not read or write any files (no dependency on
the gate-new.png image). Style follows ../HW5/test_hw5_updated.py.
"""

import numpy as np
import pytest
import scipy.stats

from hw6 import (
    get_random_centroids,
    l_p_dist_from_centroids,
    kmeans,
    norm_pdf,
    gmm_pdf,
    GMM,
    NaiveBayesGMM,
)


# ---------------------------------------------------------------------------
# Shared synthetic data and helpers
# ---------------------------------------------------------------------------

def _random_image(seed=0, n=400):
    """A flat synthetic 'image' of shape (n, 3) with uint8 RGB pixels."""
    rng = np.random.RandomState(seed)
    return (rng.rand(n, 3) * 255).astype(np.uint8)


def _three_color_image(per_color=120, seed=0):
    """Pixels tightly clustered around 3 well-separated colors (uint8)."""
    rng = np.random.RandomState(seed)
    centers = np.array([[20, 20, 20], [128, 200, 60], [240, 30, 230]], dtype=float)
    parts = [np.clip(c + rng.randn(per_color, 3) * 3, 0, 255) for c in centers]
    X = np.vstack(parts).astype(np.uint8)
    return X, centers


def _lp_reference(X, centroids, p):
    """Brute-force (k, num_pixels) L_p distance reference, computed in float."""
    Xf = X.astype(float)
    k = len(centroids)
    out = np.zeros((k, Xf.shape[0]))
    for j in range(k):
        out[j] = (np.abs(Xf - centroids[j].astype(float)) ** p).sum(axis=1) ** (1.0 / p)
    return out


def _make_separated_1d(seed=0, n=400, centers=(-3.0, 3.0), sigma=0.4):
    """Two well-separated 1-D Gaussian clusters, scaled to match GMM init."""
    rng = np.random.RandomState(seed)
    return np.concatenate([rng.normal(c, sigma, n) for c in centers])


def _make_2class_2feat(seed=0, n=300):
    """Two well-separated classes in 2-D; returns (X, y)."""
    rng = np.random.RandomState(seed)
    X0 = rng.normal([-3.0, -3.0], 0.5, size=(n, 2))
    X1 = rng.normal([3.0, 3.0], 0.5, size=(n, 2))
    X = np.vstack([X0, X1])
    y = np.array([0] * n + [1] * n)
    perm = rng.permutation(len(y))
    return X[perm], y[perm]


def _make_3class_2feat(seed=0, n=200):
    """Three well-separated classes in 2-D; returns (X, y)."""
    rng = np.random.RandomState(seed)
    centers = {0: [-4.0, 0.0], 1: [0.0, 4.0], 2: [4.0, 0.0]}
    Xs, ys = [], []
    for cls, c in centers.items():
        Xs.append(rng.normal(c, 0.4, size=(n, 2)))
        ys.append(np.full(n, cls))
    X = np.vstack(Xs)
    y = np.concatenate(ys)
    perm = rng.permutation(len(y))
    return X[perm], y[perm]


# A seed for which GMM(k=2) reliably separates well-scaled clusters (verified).
GMM_SAFE_SEED = 0


# ===========================================================================
# 1. get_random_centroids
# ===========================================================================

class TestGetRandomCentroids:
    def test_output_shape(self):
        X = _random_image()
        assert get_random_centroids(X, 12, random_state=42).shape == (12, 3)

    def test_k_distinct_pixels(self):
        X = _random_image()
        c = get_random_centroids(X, 10, random_state=1)
        # sampling is without replacement -> distinct indices (and here distinct rows)
        assert len(np.unique(c, axis=0)) == 10

    def test_reproducible_with_same_seed(self):
        X = _random_image()
        a = get_random_centroids(X, 7, random_state=123)
        b = get_random_centroids(X, 7, random_state=123)
        np.testing.assert_array_equal(a, b)

    def test_different_seed_differs(self):
        X = _random_image()
        a = get_random_centroids(X, 12, random_state=1)
        b = get_random_centroids(X, 12, random_state=2)
        assert not np.array_equal(a, b)

    def test_all_centroids_are_pixels_of_X(self):
        X = _random_image()
        c = get_random_centroids(X, 15, random_state=5)
        for row in c:
            assert np.any(np.all(X == row, axis=1))

    def test_k_equals_one(self):
        X = _random_image()
        c = get_random_centroids(X, 1, random_state=0)
        assert c.shape == (1, 3)

    def test_k_equals_num_pixels_returns_permutation(self):
        X = _random_image(n=20)
        c = get_random_centroids(X, 20, random_state=0)
        assert c.shape == (20, 3)
        # all original pixels are present (it is a permutation of the rows)
        assert len(np.unique(c, axis=0)) == len(np.unique(X, axis=0))

    def test_runs_without_random_state(self):
        X = _random_image()
        c = get_random_centroids(X, 5)
        assert c.shape == (5, 3)


# ===========================================================================
# 2. l_p_dist_from_centroids
# ===========================================================================

class TestLpDistFromCentroids:
    def test_output_shape_is_k_by_num_pixels(self):
        X = _random_image(n=50)
        c = get_random_centroids(X, 8, random_state=0)
        assert l_p_dist_from_centroids(X, c, p=2).shape == (8, 50)

    def test_entry_orientation_j_i(self):
        # entry [j, i] must be the distance of pixel i from centroid j
        X = np.array([[0, 0, 0], [10, 0, 0], [0, 10, 0]], dtype=float)
        c = np.array([[0, 0, 0], [0, 10, 0]], dtype=float)
        d = l_p_dist_from_centroids(X, c, p=2)
        assert d[0, 0] == pytest.approx(0.0)      # pixel 0 from centroid 0
        assert d[1, 2] == pytest.approx(0.0)      # pixel 2 from centroid 1
        assert d[0, 1] == pytest.approx(10.0)     # pixel 1 from centroid 0

    def test_euclidean_matches_reference(self):
        X = _random_image(n=60)
        c = get_random_centroids(X, 6, random_state=3)
        np.testing.assert_allclose(l_p_dist_from_centroids(X, c, 2), _lp_reference(X, c, 2))

    def test_manhattan_p1_matches_reference(self):
        X = _random_image(n=60)
        c = get_random_centroids(X, 6, random_state=3)
        np.testing.assert_allclose(l_p_dist_from_centroids(X, c, 1), _lp_reference(X, c, 1))

    def test_general_p3_matches_reference(self):
        X = _random_image(n=60)
        c = get_random_centroids(X, 4, random_state=7)
        np.testing.assert_allclose(l_p_dist_from_centroids(X, c, 3), _lp_reference(X, c, 3))

    def test_distance_to_self_is_zero(self):
        X = _random_image(n=30)
        c = X[:5].copy()
        d = l_p_dist_from_centroids(X, c, p=2)
        for j in range(5):
            assert d[j, j] == pytest.approx(0.0)

    def test_uint8_no_overflow_regression(self):
        # pixel channel < centroid channel must NOT wrap around (uint8 underflow bug)
        X = np.array([[10, 10, 10]], dtype=np.uint8)
        c = np.array([[200, 200, 200]], dtype=np.uint8)
        d = l_p_dist_from_centroids(X, c, p=2)
        assert d[0, 0] == pytest.approx(np.sqrt(3 * 190.0 ** 2))

    def test_single_centroid(self):
        X = _random_image(n=40)
        c = get_random_centroids(X, 1, random_state=0)
        d = l_p_dist_from_centroids(X, c, p=2)
        assert d.shape == (1, 40)
        assert np.all(d >= 0)

    def test_all_distances_nonnegative(self):
        X = _random_image(n=80)
        c = get_random_centroids(X, 10, random_state=2)
        assert np.all(l_p_dist_from_centroids(X, c, 2) >= 0)


# ===========================================================================
# 3. kmeans
# ===========================================================================

class TestKMeans:
    def test_returns_three_outputs_with_right_shapes(self):
        X = _random_image(n=200)
        centroids, assignments, wcss = kmeans(X, k=5, p=2, max_iter=50, random_state=0)
        assert centroids.shape == (5, 3)
        assert assignments.shape == (200,)
        assert np.isscalar(wcss) or np.ndim(wcss) == 0

    def test_assignments_are_integer_and_in_range(self):
        X = _random_image(n=150)
        _, assignments, _ = kmeans(X, k=6, p=2, random_state=1)
        assert np.issubdtype(assignments.dtype, np.integer)
        assert assignments.min() >= 0 and assignments.max() < 6

    def test_wcss_nonnegative(self):
        X = _random_image(n=120)
        _, _, wcss = kmeans(X, k=4, p=2, random_state=2)
        assert wcss >= 0

    def test_relative_wcss_at_most_one(self):
        # WCSS can never exceed the total sum of squares (clustering >= global mean)
        X = _random_image(n=300)
        tss = np.sum((X.astype(float) - X.astype(float).mean(axis=0)) ** 2)
        for k in [2, 5, 8]:
            _, _, wcss = kmeans(X, k=k, p=2, random_state=10 + k)
            assert wcss / tss <= 1 + 1e-9

    def test_k1_centroid_is_global_mean_and_wcss_equals_tss(self):
        X = _random_image(n=250)
        centroids, _, wcss = kmeans(X, k=1, p=2, random_state=0)
        tss = np.sum((X.astype(float) - X.astype(float).mean(axis=0)) ** 2)
        np.testing.assert_allclose(centroids[0], X.astype(float).mean(axis=0))
        assert wcss == pytest.approx(tss)

    def test_wcss_non_increasing_in_k(self):
        X = _random_image(n=300)
        prev = np.inf
        for k in [1, 2, 4, 8]:
            _, _, wcss = kmeans(X, k=k, p=2, random_state=4)
            assert wcss <= prev + 1e-6
            prev = wcss

    def test_wcss_consistent_with_returned_centroids(self):
        # the returned WCSS must equal sum of min-dist^p recomputed from the outputs
        X = _random_image(n=200)
        centroids, assignments, wcss = kmeans(X, k=5, p=2, random_state=3)
        d = l_p_dist_from_centroids(X, centroids, p=2)
        recomputed = np.sum(d[assignments, np.arange(X.shape[0])] ** 2)
        assert wcss == pytest.approx(recomputed, rel=1e-9)

    def test_reproducible_with_same_random_state(self):
        X = _random_image(n=200)
        c1, a1, w1 = kmeans(X, k=5, p=2, random_state=7)
        c2, a2, w2 = kmeans(X, k=5, p=2, random_state=7)
        np.testing.assert_array_equal(a1, a2)
        np.testing.assert_allclose(c1, c2)
        assert w1 == pytest.approx(w2)

    def test_recovers_well_separated_clusters(self):
        # k-means (no k-means++) is init-sensitive; use best-of-N restarts by WCSS,
        # as k-means is used in practice, so the test is robust rather than lucky.
        X, centers = _three_color_image()
        centroids, assignments, wcss = min(
            (kmeans(X, k=3, p=2, random_state=s) for s in range(6)),
            key=lambda result: result[2],
        )
        # each true center should have a matching learned centroid nearby
        for c in centers:
            assert np.min(np.linalg.norm(centroids.astype(float) - c, axis=1)) < 10
        # 3 tight clusters -> very small relative WCSS
        tss = np.sum((X.astype(float) - X.astype(float).mean(axis=0)) ** 2)
        assert wcss / tss < 0.05

    def test_empty_cluster_does_not_crash(self):
        # only 2 distinct colors but k=4 forces empty clusters -> must be handled
        X = np.array([[0, 0, 0]] * 8 + [[255, 255, 255]] * 8, dtype=np.uint8)
        centroids, _, wcss = kmeans(X, k=4, p=2, random_state=3)
        assert centroids.shape == (4, 3)
        assert np.all(np.isfinite(centroids))
        assert np.isfinite(wcss)

    def test_max_iter_one_still_valid(self):
        X = _random_image(n=120)
        centroids, assignments, wcss = kmeans(X, k=4, p=2, max_iter=1, random_state=0)
        assert centroids.shape == (4, 3)
        assert assignments.shape == (120,)
        assert np.isfinite(wcss)

    def test_p1_runs_and_wcss_nonnegative(self):
        X = _random_image(n=150)
        _, _, wcss = kmeans(X, k=4, p=1, random_state=1)
        assert wcss >= 0


# ===========================================================================
# 4. norm_pdf
# ===========================================================================

class TestNormPdf:
    def test_standard_normal_at_zero(self):
        assert norm_pdf(0, 0, 1).item() == pytest.approx(1 / np.sqrt(2 * np.pi))

    def test_matches_scipy_various(self):
        for x, mu, sigma in [(1, 0, 1), (2, 1, 0.5), (-3, 2, 2), (0.5, 0.5, 3)]:
            assert norm_pdf(x, mu, sigma).item() == pytest.approx(scipy.stats.norm.pdf(x, mu, sigma))

    def test_scalar_params_shape_is_n_by_1(self):
        x = np.linspace(-3, 3, 11)
        assert norm_pdf(x, 0, 1).shape == (11, 1)

    def test_vector_params_broadcast_to_n_by_k(self):
        x = np.linspace(-3, 3, 20)
        out = norm_pdf(x, np.array([0.0, 2.0, 5.0]), np.array([1.0, 2.0, 0.5]))
        assert out.shape == (20, 3)

    def test_accepts_python_list_params_regression(self):
        # mus/sigmas passed as python lists (as the notebook does) must not raise
        x = np.linspace(-4, 12, 50)
        out = norm_pdf(x, [0, 2, 8], [1, 3, 3])
        assert out.shape == (50, 3)
        np.testing.assert_allclose(out[:, 1], scipy.stats.norm.pdf(x, 2, 3))

    def test_vector_columns_match_scipy(self):
        x = np.linspace(-5, 5, 30)
        mus, sigmas = [0.0, 1.0], [1.0, 2.0]
        out = norm_pdf(x, mus, sigmas)
        for j in range(2):
            np.testing.assert_allclose(out[:, j], scipy.stats.norm.pdf(x, mus[j], sigmas[j]))

    def test_symmetric_around_mean(self):
        mu, sigma = 5, 2
        assert norm_pdf(mu + 1.3, mu, sigma).item() == pytest.approx(norm_pdf(mu - 1.3, mu, sigma).item())

    def test_peak_at_mean(self):
        mu, sigma = 3, 1
        peak = norm_pdf(mu, mu, sigma).item()
        for d in [0.5, 1, 2, 5]:
            assert norm_pdf(mu + d, mu, sigma).item() < peak

    def test_larger_sigma_lower_peak(self):
        assert norm_pdf(0, 0, 2).item() < norm_pdf(0, 0, 1).item()

    def test_integrates_to_one(self):
        xx = np.linspace(-30, 30, 6000)
        vals = norm_pdf(xx, 1.5, 2.5).ravel()
        assert np.trapezoid(vals, xx) == pytest.approx(1.0, abs=1e-3)


# ===========================================================================
# 5. gmm_pdf
# ===========================================================================

class TestGmmPdf:
    def test_output_shape_is_n_by_1(self):
        x = np.linspace(-5, 15, 40)
        out = gmm_pdf(x, [0.4, 0.6], [0.0, 5.0], [1.0, 2.0])
        assert out.shape == (40, 1)

    def test_single_component_equals_norm_pdf(self):
        x = np.linspace(-4, 4, 25)
        g = gmm_pdf(x, [1.0], [0.0], [1.0])
        np.testing.assert_allclose(g.ravel(), scipy.stats.norm.pdf(x, 0, 1))

    def test_matches_weighted_sum_of_components(self):
        x = np.linspace(-4, 12, 80)
        weights = np.array([0.4, 0.2, 0.3])
        weights = weights / weights.sum()
        mus, sigmas = [0, 2, 8], [1, 3, 3]
        expected = sum(w * scipy.stats.norm.pdf(x, m, s)
                       for w, m, s in zip(weights, mus, sigmas))
        np.testing.assert_allclose(gmm_pdf(x, weights, mus, sigmas).ravel(), expected)

    def test_accepts_python_lists_regression(self):
        x = np.linspace(-4, 12, 30)
        out = gmm_pdf(x, [0.4, 0.2, 0.3], [0, 2, 8], [1, 3, 3])
        assert out.shape == (30, 1)
        assert np.all(out >= 0)

    def test_integrates_to_one(self):
        xx = np.linspace(-40, 60, 8000)
        w = np.array([0.4, 0.2, 0.3]); w = w / w.sum()
        vals = gmm_pdf(xx, w, [0, 2, 8], [1, 3, 3]).ravel()
        assert np.trapezoid(vals, xx) == pytest.approx(1.0, abs=2e-3)

    def test_uniform_weights_average_of_components(self):
        x = np.array([0.0, 1.0, 2.0])
        out = gmm_pdf(x, [0.5, 0.5], [0.0, 2.0], [1.0, 1.0]).ravel()
        expected = 0.5 * scipy.stats.norm.pdf(x, 0, 1) + 0.5 * scipy.stats.norm.pdf(x, 2, 1)
        np.testing.assert_allclose(out, expected)


# ===========================================================================
# 6. GMM  (fit / expectation / maximization / loss / pdf)
# ===========================================================================

class TestGMM:
    def test_fit_losses_monotonically_non_increasing(self):
        x = _make_separated_1d(seed=GMM_SAFE_SEED)
        gmm = GMM(k=2, random_state=GMM_SAFE_SEED, max_iter=500)
        gmm.fit(x)
        losses = np.array(gmm.losses)
        assert np.all(np.diff(losses) <= 1e-6)

    def test_fit_losses_are_positive(self):
        x = _make_separated_1d(seed=GMM_SAFE_SEED)
        gmm = GMM(k=2, random_state=GMM_SAFE_SEED)
        gmm.fit(x)
        assert np.all(np.array(gmm.losses) > 0)

    def test_weights_sum_to_one_after_fit(self):
        x = _make_separated_1d(seed=GMM_SAFE_SEED)
        gmm = GMM(k=2, random_state=GMM_SAFE_SEED)
        gmm.fit(x)
        assert gmm.weights.sum() == pytest.approx(1.0)

    def test_sigmas_positive_after_fit(self):
        x = _make_separated_1d(seed=GMM_SAFE_SEED)
        gmm = GMM(k=2, random_state=GMM_SAFE_SEED)
        gmm.fit(x)
        assert np.all(gmm.sigmas > 0)

    def test_converges_before_max_iter_on_easy_data(self):
        x = _make_separated_1d(seed=GMM_SAFE_SEED)
        gmm = GMM(k=2, random_state=GMM_SAFE_SEED, max_iter=10000)
        gmm.fit(x)
        assert len(gmm.losses) - 1 < 10000

    def test_recovers_two_separated_clusters(self):
        x = _make_separated_1d(seed=GMM_SAFE_SEED, centers=(-3.0, 3.0))
        gmm = GMM(k=2, random_state=GMM_SAFE_SEED, max_iter=2000)
        gmm.fit(x)
        mus = np.sort(gmm.mus)
        assert mus[0] == pytest.approx(-3.0, abs=0.4)
        assert mus[1] == pytest.approx(3.0, abs=0.4)

    def test_k1_uses_empirical_mean_and_std(self):
        x = _make_separated_1d(seed=GMM_SAFE_SEED)
        gmm = GMM(k=1, random_state=GMM_SAFE_SEED)
        gmm.fit(x)
        assert gmm.mus[0] == pytest.approx(np.mean(x), abs=1e-6)
        assert gmm.sigmas[0] == pytest.approx(np.std(x), abs=1e-6)
        assert gmm.weights[0] == pytest.approx(1.0)

    def test_pdf_shape_is_n_by_1(self):
        x = _make_separated_1d(seed=GMM_SAFE_SEED)
        gmm = GMM(k=2, random_state=GMM_SAFE_SEED)
        gmm.fit(x)
        assert gmm.pdf(np.linspace(-6, 6, 33)).shape == (33, 1)

    def test_pdf_integrates_to_one(self):
        x = _make_separated_1d(seed=GMM_SAFE_SEED)
        gmm = GMM(k=2, random_state=GMM_SAFE_SEED)
        gmm.fit(x)
        xx = np.linspace(-20, 20, 8000)
        assert np.trapezoid(gmm.pdf(xx).ravel(), xx) == pytest.approx(1.0, abs=2e-3)

    def test_pdf_matches_gmm_pdf_with_fitted_params(self):
        x = _make_separated_1d(seed=GMM_SAFE_SEED)
        gmm = GMM(k=2, random_state=GMM_SAFE_SEED)
        gmm.fit(x)
        xx = np.linspace(-6, 6, 40)
        expected = gmm_pdf(xx, gmm.weights, gmm.mus, gmm.sigmas)
        np.testing.assert_allclose(gmm.pdf(xx), expected)

    def test_loss_matches_manual_negative_log_likelihood(self):
        x = _make_separated_1d(seed=GMM_SAFE_SEED)
        gmm = GMM(k=2, random_state=GMM_SAFE_SEED)
        gmm.fit(x)
        manual = -np.sum(np.log(gmm_pdf(x, gmm.weights, gmm.mus, gmm.sigmas).ravel()))
        assert gmm.loss(x) == pytest.approx(manual)

    def test_expectation_responsibilities_shape_and_rows_sum_to_one(self):
        x = _make_separated_1d(seed=GMM_SAFE_SEED, n=120)
        gmm = GMM(k=3, random_state=GMM_SAFE_SEED)
        gmm.init_params(np.reshape(x, (-1, 1)))
        gmm.expectation(x)
        r = gmm.responsibilities
        assert r.shape == (x.shape[0], 3)
        np.testing.assert_allclose(r.sum(axis=1), np.ones(x.shape[0]))

    def test_maximization_keeps_weights_normalized(self):
        x = _make_separated_1d(seed=GMM_SAFE_SEED, n=120)
        gmm = GMM(k=2, random_state=GMM_SAFE_SEED)
        gmm.init_params(np.reshape(x, (-1, 1)))
        gmm.expectation(x)
        gmm.maximization(x)
        assert gmm.weights.sum() == pytest.approx(1.0)
        assert np.all(gmm.sigmas > 0)

    def test_accepts_1d_and_column_input(self):
        x = _make_separated_1d(seed=GMM_SAFE_SEED)
        g1 = GMM(k=2, random_state=GMM_SAFE_SEED); g1.fit(x)
        g2 = GMM(k=2, random_state=GMM_SAFE_SEED); g2.fit(x.reshape(-1, 1))
        np.testing.assert_allclose(np.sort(g1.mus), np.sort(g2.mus))

    def test_reproducible_with_same_seed(self):
        x = _make_separated_1d(seed=GMM_SAFE_SEED)
        g1 = GMM(k=2, random_state=GMM_SAFE_SEED); g1.fit(x)
        g2 = GMM(k=2, random_state=GMM_SAFE_SEED); g2.fit(x)
        np.testing.assert_allclose(g1.mus, g2.mus)
        np.testing.assert_allclose(g1.sigmas, g2.sigmas)
        np.testing.assert_allclose(g1.weights, g2.weights)


# ===========================================================================
# 7. NaiveBayesGMM  (fit / predict)
# ===========================================================================

class TestNaiveBayesGMM:
    def test_fit_builds_prior_and_gmm_dict(self):
        X, y = _make_2class_2feat(seed=0)
        nb = NaiveBayesGMM(k=1, random_state=0)
        nb.fit(X, y)
        assert set(nb.prior.keys()) == {0, 1}
        assert set(nb.gmm_dict.keys()) == {(0, 0), (0, 1), (1, 0), (1, 1)}

    def test_prior_sums_to_one(self):
        X, y = _make_2class_2feat(seed=0)
        nb = NaiveBayesGMM(k=1, random_state=0)
        nb.fit(X, y)
        assert sum(nb.prior.values()) == pytest.approx(1.0)

    def test_prior_matches_class_fractions(self):
        X, y = _make_2class_2feat(seed=0)
        nb = NaiveBayesGMM(k=1, random_state=0)
        nb.fit(X, y)
        assert nb.prior[0] == pytest.approx(np.mean(y == 0))
        assert nb.prior[1] == pytest.approx(np.mean(y == 1))

    def test_predict_output_shape_is_n_by_1(self):
        X, y = _make_2class_2feat(seed=0)
        nb = NaiveBayesGMM(k=1, random_state=0)
        nb.fit(X, y)
        assert nb.predict(X).shape == (X.shape[0], 1)

    def test_predict_labels_within_class_set(self):
        X, y = _make_2class_2feat(seed=0)
        nb = NaiveBayesGMM(k=1, random_state=0)
        nb.fit(X, y)
        assert set(np.unique(nb.predict(X))).issubset({0, 1})

    def test_high_accuracy_on_separable_data(self):
        X, y = _make_2class_2feat(seed=0)
        nb = NaiveBayesGMM(k=1, random_state=0)
        nb.fit(X, y)
        acc = np.mean(nb.predict(X).ravel() == y.ravel())
        assert acc >= 0.95

    def test_accepts_y_as_column_vector(self):
        X, y = _make_2class_2feat(seed=0)
        nb = NaiveBayesGMM(k=1, random_state=0)
        nb.fit(X, y.reshape(-1, 1))
        assert nb.predict(X).shape == (X.shape[0], 1)
        assert np.mean(nb.predict(X).ravel() == y.ravel()) >= 0.95

    def test_predict_matches_manual_log_posterior_argmax(self):
        X, y = _make_2class_2feat(seed=0)
        nb = NaiveBayesGMM(k=1, random_state=0)
        nb.fit(X, y)
        Xq = X[:25]
        classes = list(nb.prior.keys())
        manual = []
        for x in Xq:
            scores = []
            for cls in classes:
                s = np.log(nb.prior[cls])
                for f in range(X.shape[1]):
                    s += np.log(nb.gmm_dict[(cls, f)].pdf(np.array([x[f]])).ravel()[0])
                scores.append(s)
            manual.append(classes[int(np.argmax(scores))])
        np.testing.assert_array_equal(nb.predict(Xq).ravel(), np.array(manual))

    def test_works_with_three_classes(self):
        X, y = _make_3class_2feat(seed=0)
        nb = NaiveBayesGMM(k=1, random_state=0)
        nb.fit(X, y)
        assert set(nb.prior.keys()) == {0, 1, 2}
        acc = np.mean(nb.predict(X).ravel() == y.ravel())
        assert acc >= 0.95

    def test_works_with_k2_components(self):
        X, y = _make_2class_2feat(seed=0)
        nb = NaiveBayesGMM(k=2, random_state=0)
        nb.fit(X, y)
        acc = np.mean(nb.predict(X).ravel() == y.ravel())
        assert acc >= 0.9

    def test_predict_on_2d_grid_does_not_crash(self):
        # mirrors plot_decision_regions: predict over a meshgrid of points
        X, y = _make_2class_2feat(seed=0)
        nb = NaiveBayesGMM(k=1, random_state=0)
        nb.fit(X, y)
        xx1, xx2 = np.meshgrid(np.linspace(-6, 6, 40), np.linspace(-6, 6, 40))
        grid = np.array([xx1.ravel(), xx2.ravel()]).T
        preds = nb.predict(grid)
        assert preds.shape == (grid.shape[0], 1)
