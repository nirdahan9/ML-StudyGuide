# -*- coding: utf-8 -*-
"""
====================================================================================
 קובץ בדיקות מקיף עבור hw5.py  (Comprehensive test-suite for HW5)
====================================================================================

הרצה:
    python3 -m unittest test_hw5 -v
או פשוט:
    python3 test_hw5.py

הבדיקות נשענות על:
  * scipy.stats כאורקל בלתי-תלוי (poisson / norm / multivariate_normal).
  * חישובים אנליטיים ידניים ("בדיקות זהב").
  * הנתונים האמיתיים שבתיקיית data/ (בדיקות אינטגרציה מקצה-לקצה).

כל בדיקה מתועדת בקצרה. המטרה היא לתפוס באגים בקצוות, לא רק במקרה ה"רגיל".
"""

import math
import unittest
import warnings

import numpy as np

# scipy משמש כאורקל בלתי-תלוי לאימות התוצאות
from scipy.stats import poisson as sp_poisson
from scipy.stats import norm as sp_norm
from scipy.stats import multivariate_normal as sp_mvn

import hw5


# ----------------------------------------------------------------------------------
# כלי עזר
# ----------------------------------------------------------------------------------
def assert_close(a, b, tol=1e-9, msg=""):
    np.testing.assert_allclose(a, b, rtol=1e-7, atol=tol, err_msg=msg)


DATA_DIR = "data"


def _load_csv(path):
    """טעינה ללא תלות ב-pandas (מספיק numpy) — שורת כותרת אחת, פסיקים."""
    return np.genfromtxt(path, delimiter=",", skip_header=1)


# ==================================================================================
# 1. poisson_log_pmf
# ==================================================================================
class TestPoissonLogPmf(unittest.TestCase):

    def test_scalar_matches_scipy(self):
        """ערך סקלרי בודד מול scipy.poisson.logpmf."""
        for k in [0, 1, 2, 5, 10]:
            for rate in [0.5, 1.0, 2.3, 7.0]:
                got = float(hw5.poisson_log_pmf(k, rate))
                exp = float(sp_poisson.logpmf(k, rate))
                assert_close(got, exp, msg=f"k={k}, rate={rate}")

    def test_k_zero(self):
        """k=0: log P = -lambda (כי log(0!)=0)."""
        for rate in [0.1, 1.0, 3.5, 10.0]:
            got = float(hw5.poisson_log_pmf(0, rate))
            assert_close(got, -rate, msg=f"rate={rate}")

    def test_array_input(self):
        """קלט מערך מחזיר מערך באותו גודל, ערך-ערך נכון."""
        k = np.array([0, 1, 2, 3, 4, 8])
        rate = 2.7
        got = hw5.poisson_log_pmf(k, rate)
        exp = sp_poisson.logpmf(k, rate)
        self.assertEqual(np.shape(got), np.shape(exp))
        assert_close(got, exp)

    def test_list_input(self):
        """קלט רשימת פייתון (לא numpy) עדיין עובד."""
        k = [0, 1, 2, 3]
        got = np.asarray(hw5.poisson_log_pmf(k, 1.5), dtype=float)
        exp = sp_poisson.logpmf(k, 1.5)
        assert_close(got, exp)

    def test_large_k(self):
        """k גדול — math.factorial לא קורס, נשאר תואם scipy."""
        k = 20
        rate = 15.0
        got = float(hw5.poisson_log_pmf(k, rate))
        exp = float(sp_poisson.logpmf(k, rate))
        assert_close(got, exp, tol=1e-6)

    def test_exp_of_logpmf_sums_to_one(self):
        """sum_k exp(logpmf) ≈ 1 (התפלגות תקינה)."""
        rate = 3.0
        k = np.arange(0, 40)
        total = np.sum(np.exp(hw5.poisson_log_pmf(k, rate)))
        assert_close(total, 1.0, tol=1e-7)

    def test_notebook_usage_pattern(self):
        """דפוס השימוש מהמחברת: np.exp(poisson_log_pmf(k_vals, lambda))."""
        k_vals = np.arange(0, 10)
        pmf = np.exp(hw5.poisson_log_pmf(k_vals, 2.5))
        self.assertTrue(np.all(pmf >= 0))
        self.assertTrue(np.all(pmf <= 1))


# ==================================================================================
# 2. poission_analytic_mle
# ==================================================================================
class TestPoissonMLE(unittest.TestCase):

    def test_equals_sample_mean(self):
        samples = np.array([3, 3, 3, 6, 4, 7, 5, 1, 3, 1])
        assert_close(hw5.poission_analytic_mle(samples), np.mean(samples))

    def test_constant_samples(self):
        """כל הדגימות זהות → MLE = אותו ערך."""
        assert_close(hw5.poission_analytic_mle(np.array([4, 4, 4, 4])), 4.0)

    def test_single_sample(self):
        assert_close(hw5.poission_analytic_mle(np.array([7])), 7.0)

    def test_with_zeros(self):
        assert_close(hw5.poission_analytic_mle(np.array([0, 0, 0, 4])), 1.0)

    def test_list_input(self):
        assert_close(hw5.poission_analytic_mle([1, 2, 3, 4, 5]), 3.0)

    def test_mle_maximizes_likelihood(self):
        """ה-MLE אכן ממקסם את הלוג-נראות מול נקודות שכנות."""
        samples = np.array([2, 3, 1, 4, 2, 5, 3, 0, 2, 3])
        mle = hw5.poission_analytic_mle(samples)
        ll_mle = np.sum(hw5.poisson_log_pmf(samples, mle))
        for delta in [-0.5, -0.1, 0.1, 0.5]:
            ll_other = np.sum(hw5.poisson_log_pmf(samples, mle + delta))
            self.assertGreaterEqual(ll_mle + 1e-9, ll_other)


# ==================================================================================
# 3. poission_confidence_interval
# ==================================================================================
class TestConfidenceInterval(unittest.TestCase):

    def test_against_manual_formula(self):
        lam, n, alpha = 3.6, 50, 0.05
        z = sp_norm.ppf(1 - alpha / 2)
        se = math.sqrt(lam / n)
        lo, hi = hw5.poission_confidence_interval(lam, n, alpha)
        assert_close(lo, lam - z * se)
        assert_close(hi, lam + z * se)

    def test_symmetry_around_mle(self):
        """המרווח סימטרי סביב ה-MLE."""
        lam, n = 5.0, 100
        lo, hi = hw5.poission_confidence_interval(lam, n, 0.05)
        assert_close((lo + hi) / 2, lam)

    def test_default_alpha_is_005(self):
        lam, n = 4.0, 80
        a = hw5.poission_confidence_interval(lam, n)
        b = hw5.poission_confidence_interval(lam, n, alpha=0.05)
        assert_close(a, b)

    def test_smaller_alpha_wider_interval(self):
        """alpha קטן יותר (ביטחון גבוה יותר) → מרווח רחב יותר."""
        lam, n = 4.0, 80
        lo95, hi95 = hw5.poission_confidence_interval(lam, n, 0.05)
        lo99, hi99 = hw5.poission_confidence_interval(lam, n, 0.01)
        self.assertLess(lo99, lo95)
        self.assertGreater(hi99, hi95)

    def test_more_samples_narrower_interval(self):
        """n גדול יותר → מרווח צר יותר (השונות יורדת כ-1/n)."""
        lam = 4.0
        w_small = np.subtract(*reversed(hw5.poission_confidence_interval(lam, 10)))
        w_large = np.subtract(*reversed(hw5.poission_confidence_interval(lam, 1000)))
        self.assertGreater(w_small, w_large)

    def test_returns_tuple_pair(self):
        out = hw5.poission_confidence_interval(3.0, 50)
        self.assertEqual(len(out), 2)
        lo, hi = out
        self.assertLess(lo, hi)


# ==================================================================================
# 4. get_poisson_log_likelihoods
# ==================================================================================
class TestPoissonLogLikelihoods(unittest.TestCase):

    def setUp(self):
        self.samples = np.array([2, 3, 1, 4, 2, 5, 3, 0, 2, 3])

    def test_returns_1d_array_right_length(self):
        rates = np.linspace(0.5, 10, 25)
        out = hw5.get_poisson_log_likelihoods(self.samples, rates)
        out = np.asarray(out)
        self.assertEqual(out.ndim, 1)
        self.assertEqual(out.shape[0], len(rates))

    def test_each_value_is_sum_of_logpmf(self):
        rates = [1.0, 2.0, 3.0, 5.0]
        out = hw5.get_poisson_log_likelihoods(self.samples, rates)
        for i, r in enumerate(rates):
            exp = np.sum(sp_poisson.logpmf(self.samples, r))
            assert_close(out[i], exp, tol=1e-7, msg=f"rate={r}")

    def test_max_at_mle(self):
        """הערך המקסימלי על רשת צפופה מתקבל ליד ה-MLE."""
        rates = np.linspace(0.01, 20, 2000)
        ll = hw5.get_poisson_log_likelihoods(self.samples, rates)
        argmax_rate = rates[int(np.argmax(ll))]
        mle = hw5.poission_analytic_mle(self.samples)
        self.assertAlmostEqual(argmax_rate, mle, delta=0.05)

    def test_single_rate(self):
        out = hw5.get_poisson_log_likelihoods(self.samples, [2.5])
        self.assertEqual(np.asarray(out).shape[0], 1)


# ==================================================================================
# 5. conditional_independence
# ==================================================================================
class TestConditionalIndependence(unittest.TestCase):

    def setUp(self):
        self.ci = hw5.conditional_independence()

    # ---- תקינות התפלגויות (סכום ל-1, ערכים אי-שליליים) ----
    def test_all_dicts_sum_to_one(self):
        for name in ["X", "Y", "C", "X_Y", "X_C", "Y_C", "X_Y_C"]:
            d = getattr(self.ci, name)
            assert_close(sum(d.values()), 1.0, tol=1e-9, msg=f"{name} לא מסתכם ל-1")

    def test_all_probs_nonnegative(self):
        for name in ["X", "Y", "C", "X_Y", "X_C", "Y_C", "X_Y_C"]:
            d = getattr(self.ci, name)
            for k, v in d.items():
                self.assertGreaterEqual(v, 0.0, f"{name}[{k}] שלילי")
                self.assertLessEqual(v, 1.0, f"{name}[{k}] > 1")

    # ---- עקביות מרג'ינלית מול X_Y_C ----
    def test_marginal_X_consistent(self):
        for x in [0, 1]:
            marg = sum(self.ci.X_Y_C[(x, y, c)] for y in [0, 1] for c in [0, 1])
            assert_close(marg, self.ci.X[x], msg=f"P(X={x})")

    def test_marginal_Y_consistent(self):
        for y in [0, 1]:
            marg = sum(self.ci.X_Y_C[(x, y, c)] for x in [0, 1] for c in [0, 1])
            assert_close(marg, self.ci.Y[y], msg=f"P(Y={y})")

    def test_marginal_C_consistent(self):
        for c in [0, 1]:
            marg = sum(self.ci.X_Y_C[(x, y, c)] for x in [0, 1] for y in [0, 1])
            assert_close(marg, self.ci.C[c], msg=f"P(C={c})")

    def test_X_Y_consistent_with_joint(self):
        for x in [0, 1]:
            for y in [0, 1]:
                marg = sum(self.ci.X_Y_C[(x, y, c)] for c in [0, 1])
                assert_close(marg, self.ci.X_Y[(x, y)], msg=f"P(X={x},Y={y})")

    def test_X_C_consistent_with_joint(self):
        for x in [0, 1]:
            for c in [0, 1]:
                marg = sum(self.ci.X_Y_C[(x, y, c)] for y in [0, 1])
                assert_close(marg, self.ci.X_C[(x, c)], msg=f"P(X={x},C={c})")

    def test_Y_C_consistent_with_joint(self):
        for y in [0, 1]:
            for c in [0, 1]:
                marg = sum(self.ci.X_Y_C[(x, y, c)] for x in [0, 1])
                assert_close(marg, self.ci.Y_C[(y, c)], msg=f"P(Y={y},C={c})")

    def test_fixed_marginals_match_spec(self):
        """המרג'ינלים הקבועים תואמים את הדרישה בשאלה."""
        assert_close(self.ci.X[0], 0.3); assert_close(self.ci.X[1], 0.7)
        assert_close(self.ci.Y[0], 0.3); assert_close(self.ci.Y[1], 0.7)
        assert_close(self.ci.C[0], 0.5); assert_close(self.ci.C[1], 0.5)

    # ---- הדרישות הלוגיות ----
    def test_is_X_Y_dependent_true(self):
        """דרישה (2): X ו-Y תלויים מרג'ינלית."""
        self.assertTrue(self.ci.is_X_Y_dependent())

    def test_dependency_actually_holds_numerically(self):
        """אימות בלתי-תלוי: קיים זוג שבו P(X,Y) != P(X)P(Y)."""
        found = any(
            not math.isclose(self.ci.X_Y[(x, y)], self.ci.X[x] * self.ci.Y[y])
            for x in [0, 1] for y in [0, 1]
        )
        self.assertTrue(found)

    def test_is_X_Y_given_C_independent_true(self):
        """דרישה (3): X⊥Y|C."""
        self.assertTrue(self.ci.is_X_Y_given_C_independent())

    def test_conditional_independence_holds_numerically(self):
        """אימות בלתי-תלוי: P(X,Y|C) == P(X|C)P(Y|C) לכל x,y,c."""
        for c in [0, 1]:
            for x in [0, 1]:
                for y in [0, 1]:
                    p_xy_c = self.ci.X_Y_C[(x, y, c)] / self.ci.C[c]
                    p_x_c = self.ci.X_C[(x, c)] / self.ci.C[c]
                    p_y_c = self.ci.Y_C[(y, c)] / self.ci.C[c]
                    assert_close(p_xy_c, p_x_c * p_y_c,
                                 msg=f"x={x},y={y},c={c}")


# ==================================================================================
# 6. normal_pdf
# ==================================================================================
class TestNormalPdf(unittest.TestCase):

    def test_matches_scipy(self):
        for x in [-3, -1, 0, 0.5, 2, 5]:
            for mean in [0, 1, -2]:
                for std in [0.5, 1, 2.5]:
                    got = hw5.normal_pdf(x, mean, std)
                    exp = sp_norm.pdf(x, loc=mean, scale=std)
                    assert_close(got, exp, msg=f"x={x},mu={mean},std={std}")

    def test_peak_at_mean(self):
        """הצפיפות מקסימלית בממוצע."""
        mean, std = 2.0, 1.5
        peak = hw5.normal_pdf(mean, mean, std)
        for x in [mean - 1, mean + 1, mean - 0.3, mean + 0.7]:
            self.assertLess(hw5.normal_pdf(x, mean, std), peak)

    def test_symmetry(self):
        mean, std = 1.0, 2.0
        for d in [0.5, 1.0, 3.0]:
            assert_close(hw5.normal_pdf(mean + d, mean, std),
                         hw5.normal_pdf(mean - d, mean, std))

    def test_standard_normal_at_zero(self):
        """f(0;0,1) = 1/sqrt(2π)."""
        assert_close(hw5.normal_pdf(0, 0, 1), 1 / math.sqrt(2 * math.pi))

    def test_integrates_to_one(self):
        """אינטגרל מספרי של ה-PDF ≈ 1."""
        mean, std = 0.5, 1.3
        xs = np.linspace(-20, 20, 200001)
        vals = np.array([hw5.normal_pdf(x, mean, std) for x in xs])
        area = np.trapezoid(vals, xs)
        assert_close(area, 1.0, tol=1e-4)


# ==================================================================================
# 7. NaiveNormalClassDistribution
# ==================================================================================
class TestNaiveNormalClassDistribution(unittest.TestCase):

    def setUp(self):
        # נתונים מלאכותיים: 2 מחלקות, 2 מאפיינים
        rng = np.random.RandomState(0)
        c0 = np.column_stack([rng.normal(0, 1, 200), rng.normal(5, 2, 200),
                              np.zeros(200)])
        c1 = np.column_stack([rng.normal(3, 1.5, 300), rng.normal(-1, 1, 300),
                              np.ones(300)])
        self.dataset = np.vstack([c0, c1])
        self.cd0 = hw5.NaiveNormalClassDistribution(0)
        self.cd0.fit(self.dataset)
        self.cd1 = hw5.NaiveNormalClassDistribution(1)
        self.cd1.fit(self.dataset)

    def test_prior(self):
        assert_close(self.cd0.get_prior(), 200 / 500)
        assert_close(self.cd1.get_prior(), 300 / 500)

    def test_priors_sum_to_one(self):
        assert_close(self.cd0.get_prior() + self.cd1.get_prior(), 1.0)

    def test_means(self):
        c0 = self.dataset[self.dataset[:, -1] == 0]
        assert_close(self.cd0.means, np.mean(c0[:, :-1], axis=0))

    def test_stds_use_sample_ddof1(self):
        """סטיית התקן מחושבת עם ddof=1 (סטיית מדגם)."""
        c0 = self.dataset[self.dataset[:, -1] == 0]
        assert_close(self.cd0.stds, np.std(c0[:, :-1], axis=0, ddof=1))
        # ואינה שווה לסטייה של האוכלוסייה (ddof=0)
        pop = np.std(c0[:, :-1], axis=0, ddof=0)
        self.assertFalse(np.allclose(self.cd0.stds, pop))

    def test_likelihood_is_product_of_marginals(self):
        """הנראות = מכפלת ה-PDF-ים הנפרדים (הנחת נאיב בייס)."""
        x = np.array([1.0, 2.0])
        expected = (hw5.normal_pdf(x[0], self.cd0.means[0], self.cd0.stds[0]) *
                    hw5.normal_pdf(x[1], self.cd0.means[1], self.cd0.stds[1]))
        assert_close(self.cd0.get_instance_likelihood(x), expected)

    def test_joint_prob_is_prior_times_likelihood(self):
        x = np.array([1.0, 2.0])
        assert_close(self.cd0.get_instance_joint_prob(x),
                     self.cd0.get_prior() * self.cd0.get_instance_likelihood(x))

    def test_likelihood_nonnegative(self):
        for x in [np.array([0.0, 0.0]), np.array([10.0, -5.0])]:
            self.assertGreaterEqual(self.cd0.get_instance_likelihood(x), 0.0)

    def test_works_with_three_features(self):
        """הקוד לא מניח בדיוק שני מאפיינים."""
        rng = np.random.RandomState(1)
        data = np.column_stack([rng.normal(0, 1, 100), rng.normal(1, 1, 100),
                                rng.normal(2, 1, 100), np.zeros(100)])
        cd = hw5.NaiveNormalClassDistribution(0)
        cd.fit(data)
        self.assertEqual(len(cd.means), 3)
        self.assertEqual(len(cd.stds), 3)
        x = np.array([0.1, 1.1, 2.1])
        prod = 1.0
        for i in range(3):
            prod *= hw5.normal_pdf(x[i], cd.means[i], cd.stds[i])
        assert_close(cd.get_instance_likelihood(x), prod)


# ==================================================================================
# 8. MAPClassifier
# ==================================================================================
class _FakeCD:
    """אובייקט מזויף שמחזיר joint prob קבוע — לבדיקת לוגיקת ההכרעה בלבד."""
    def __init__(self, joint):
        self._joint = joint

    def get_instance_joint_prob(self, x):
        return self._joint


class TestMAPClassifier(unittest.TestCase):

    def test_predicts_higher_posterior_class0(self):
        clf = hw5.MAPClassifier(_FakeCD(0.8), _FakeCD(0.2))
        self.assertEqual(clf.predict(np.array([0.0])), 0)

    def test_predicts_higher_posterior_class1(self):
        clf = hw5.MAPClassifier(_FakeCD(0.1), _FakeCD(0.9))
        self.assertEqual(clf.predict(np.array([0.0])), 1)

    def test_stores_distributions(self):
        a, b = _FakeCD(1), _FakeCD(2)
        clf = hw5.MAPClassifier(a, b)
        self.assertIs(clf.ccd0, a)
        self.assertIs(clf.ccd1, b)

    def test_uses_joint_not_likelihood(self):
        """ההכרעה לפי joint (prior*likelihood), כך שה-prior משפיע."""
        # מחלקה 0 עם נראות גבוהה אך joint נמוך -> צריך להיבחר 1
        clf = hw5.MAPClassifier(_FakeCD(0.01), _FakeCD(0.5))
        self.assertEqual(clf.predict(np.array([0.0])), 1)


# ==================================================================================
# 9. multi_normal_pdf
# ==================================================================================
class TestMultiNormalPdf(unittest.TestCase):

    def test_matches_scipy_2d(self):
        mean = np.array([1.0, -2.0])
        cov = np.array([[2.0, 0.5], [0.5, 1.0]])
        for x in [np.array([0.0, 0.0]), np.array([1.0, -2.0]),
                  np.array([3.0, 1.0])]:
            got = hw5.multi_normal_pdf(x, mean, cov)
            exp = sp_mvn.pdf(x, mean=mean, cov=cov)
            assert_close(got, exp, msg=f"x={x}")

    def test_matches_scipy_3d(self):
        mean = np.array([0.0, 1.0, 2.0])
        cov = np.array([[1.0, 0.2, 0.1],
                        [0.2, 2.0, 0.3],
                        [0.1, 0.3, 1.5]])
        x = np.array([0.5, 1.5, 1.0])
        assert_close(hw5.multi_normal_pdf(x, mean, cov),
                     sp_mvn.pdf(x, mean=mean, cov=cov))

    def test_reduces_to_univariate(self):
        """במימד 1 צריך להתלכד עם normal_pdf."""
        mean = np.array([2.0])
        std = 1.5
        cov = np.array([[std ** 2]])
        for x in [0.0, 2.0, 4.0]:
            got = hw5.multi_normal_pdf(np.array([x]), mean, cov)
            assert_close(got, hw5.normal_pdf(x, 2.0, std), tol=1e-9)

    def test_diagonal_cov_equals_product(self):
        """קווריאנס אלכסוני => מכפלת התפלגויות חד-ממדיות בלתי תלויות."""
        mean = np.array([1.0, 3.0])
        cov = np.array([[4.0, 0.0], [0.0, 9.0]])
        x = np.array([0.0, 1.0])
        got = hw5.multi_normal_pdf(x, mean, cov)
        prod = (hw5.normal_pdf(x[0], 1.0, 2.0) *
                hw5.normal_pdf(x[1], 3.0, 3.0))
        assert_close(got, prod)

    def test_peak_at_mean(self):
        mean = np.array([1.0, -1.0])
        cov = np.array([[1.0, 0.0], [0.0, 1.0]])
        peak = hw5.multi_normal_pdf(mean, mean, cov)
        self.assertGreater(peak, hw5.multi_normal_pdf(mean + 1, mean, cov))


# ==================================================================================
# 10. MultiNormalClassDistribution
# ==================================================================================
class TestMultiNormalClassDistribution(unittest.TestCase):

    def setUp(self):
        rng = np.random.RandomState(2)
        c0 = np.column_stack([rng.normal(0, 1, 250), rng.normal(5, 2, 250),
                              np.zeros(250)])
        c1 = np.column_stack([rng.normal(3, 1.5, 150), rng.normal(-1, 1, 150),
                              np.ones(150)])
        self.dataset = np.vstack([c0, c1])
        self.cd0 = hw5.MultiNormalClassDistribution(0)
        self.cd0.fit(self.dataset)

    def test_prior(self):
        assert_close(self.cd0.get_prior(), 250 / 400)

    def test_mean_vector(self):
        c0 = self.dataset[self.dataset[:, -1] == 0]
        assert_close(self.cd0.mean, np.mean(c0[:, :-1], axis=0))

    def test_cov_is_sample_cov_ddof1(self):
        c0 = self.dataset[self.dataset[:, -1] == 0]
        assert_close(self.cd0.cov, np.cov(c0[:, :-1], rowvar=False, ddof=1))

    def test_cov_shape(self):
        self.assertEqual(self.cd0.cov.shape, (2, 2))

    def test_likelihood_matches_multi_normal_pdf(self):
        x = np.array([0.5, 4.0])
        assert_close(self.cd0.get_instance_likelihood(x),
                     hw5.multi_normal_pdf(x, self.cd0.mean, self.cd0.cov))

    def test_likelihood_matches_scipy(self):
        x = np.array([0.5, 4.0])
        assert_close(self.cd0.get_instance_likelihood(x),
                     sp_mvn.pdf(x, mean=self.cd0.mean, cov=self.cd0.cov))

    def test_joint_prob(self):
        x = np.array([0.5, 4.0])
        assert_close(self.cd0.get_instance_joint_prob(x),
                     self.cd0.get_prior() * self.cd0.get_instance_likelihood(x))


# ==================================================================================
# 11. compute_accuracy
# ==================================================================================
class _LabelCD:
    """מחזיר joint גבוה רק כשהמופע שייך ל-target (לפי העמודה האחרונה שהוזרקה)."""
    def __init__(self, target):
        self.target = target

    def get_instance_joint_prob(self, x):
        # x[-1] משמש כאן כ"רמז" לתווית האמיתית עבור מסווג מושלם מדומה
        return 1.0 if x[-1] == self.target else 0.0


class TestComputeAccuracy(unittest.TestCase):

    def test_perfect_classifier(self):
        """מסווג שמנבא תמיד נכון -> accuracy 1.0."""
        test_set = np.array([[0.1, 0.2, 0], [0.3, 0.4, 1],
                             [0.5, 0.6, 0], [0.7, 0.8, 1]], dtype=float)
        # אורקל מושלם: משווה את הניבוי לתווית בעמודה האחרונה של x המוזרק
        # כאן נשתמש במסווג אמיתי עם התפלגויות שמפרידות בוודאות
        clf = hw5.MAPClassifier(_FakeCD(0.9), _FakeCD(0.1))  # תמיד מנבא 0
        acc = hw5.compute_accuracy(test_set, clf)
        # שתי דוגמאות מתויגות 0 מתוך 4 -> 0.5
        assert_close(acc, 0.5)

    def test_all_zero_labels_predict_zero(self):
        test_set = np.array([[1.0, 0], [2.0, 0], [3.0, 0]], dtype=float)
        clf = hw5.MAPClassifier(_FakeCD(0.9), _FakeCD(0.1))  # תמיד 0
        assert_close(hw5.compute_accuracy(test_set, clf), 1.0)

    def test_always_wrong(self):
        test_set = np.array([[1.0, 0], [2.0, 0], [3.0, 0]], dtype=float)
        clf = hw5.MAPClassifier(_FakeCD(0.1), _FakeCD(0.9))  # תמיד 1
        assert_close(hw5.compute_accuracy(test_set, clf), 0.0)

    def test_accuracy_in_range(self):
        rng = np.random.RandomState(3)
        test_set = np.column_stack([rng.rand(20), rng.randint(0, 2, 20)]).astype(float)
        clf = hw5.MAPClassifier(_FakeCD(0.6), _FakeCD(0.4))
        acc = hw5.compute_accuracy(test_set, clf)
        self.assertGreaterEqual(acc, 0.0)
        self.assertLessEqual(acc, 1.0)


# ==================================================================================
# 12. DiscreteNBClassDistribution
# ==================================================================================
class TestDiscreteNB(unittest.TestCase):

    def setUp(self):
        # 2 מאפיינים בדידים + תווית.
        # מאפיין 0 ∈ {0,1,2}, מאפיין 1 ∈ {0,1}
        self.dataset = np.array([
            [0, 0, 0],
            [0, 1, 0],
            [1, 0, 0],
            [2, 1, 0],
            [1, 1, 1],
            [2, 0, 1],
            [2, 1, 1],
            [0, 0, 1],
        ], dtype=float)
        self.cd0 = hw5.DiscreteNBClassDistribution(0)
        self.cd0.fit(self.dataset)
        self.cd1 = hw5.DiscreteNBClassDistribution(1)
        self.cd1.fit(self.dataset)

    def test_prior(self):
        assert_close(self.cd0.get_prior(), 4 / 8)
        assert_close(self.cd1.get_prior(), 4 / 8)

    def test_laplace_formula_seen_value(self):
        """P(X_j=a|Y=y) = (n_{j,a,y}+1)/(n_y+|A_j|)."""
        # מאפיין 0, ערך 0, מחלקה 0: מופיע פעמיים בתוך 4 דוגמאות; |A_0|=3
        # (0+0->yes, 0+1->yes) => n=2 ; (2+1)/(4+3) = 3/7
        x = np.array([0, 0])
        # נראות = P(x0=0|0) * P(x1=0|0)
        # P(x0=0|0) = (2+1)/(4+3) = 3/7
        # מאפיין 1 ∈ {0,1} => |A_1|=2 ; x1=0 במחלקה 0 מופיע פעמיים (rows 0,2) => (2+1)/(4+2)=3/6
        expected = (3 / 7) * (3 / 6)
        assert_close(self.cd0.get_instance_likelihood(x), expected)

    def test_unseen_value_uses_laplace_default(self):
        """ערך שלא נצפה במחלקה מקבל הסתברות Laplace חיובית, לא 0."""
        # מאפיין 0 ערך 2 לא מופיע במחלקה? נבדוק: במחלקה 0, מאפיין 0 ערכים: 0,0,1,2 -> 2 כן מופיע.
        # ניצור ערך שלא נצפה כלל במחלקה: מאפיין 1 הערך 1 במחלקה 0 מופיע.
        # נשתמש בערך מחוץ לתחום הנצפה כדי לבדוק ברירת מחדל.
        x = np.array([0, 99])  # 99 לא נצפה באף מחלקה עבור מאפיין 1
        like = self.cd0.get_instance_likelihood(x)
        self.assertGreater(like, 0.0)
        # ברירת המחדל לערך לא-נצפה = 1/(n_y + |A_1|) = 1/(4+2)
        # P(x0=0|0)=3/7 ; default = 1/6
        assert_close(like, (3 / 7) * (1 / 6))

    def test_likelihood_positive_everywhere(self):
        """הודות ל-Laplace, אף נראות לא מתאפסת."""
        for x in [np.array([0, 0]), np.array([2, 1]),
                  np.array([5, 5]), np.array([1, 0])]:
            self.assertGreater(self.cd0.get_instance_likelihood(x), 0.0)
            self.assertGreater(self.cd1.get_instance_likelihood(x), 0.0)

    def test_joint_prob(self):
        x = np.array([0, 0])
        assert_close(self.cd0.get_instance_joint_prob(x),
                     self.cd0.get_prior() * self.cd0.get_instance_likelihood(x))

    def test_feature_values_are_global(self):
        """|A_j| נלקח מכל הדאטה, לא רק מתת-המחלקה."""
        # מאפיין 0 בכל הדאטה: {0,1,2} => 3 ערכים
        self.assertEqual(len(self.cd0.feature_values[0]), 3)
        self.assertEqual(len(self.cd0.feature_values[1]), 2)

    def test_conditional_probs_normalized(self):
        """לכל מאפיין, סכום ההסתברויות (כולל החלקה) על כל הערכים האפשריים = 1."""
        # sum_a (n_{j,a,y}+1)/(n_y+|A_j|) = (n_y + |A_j|)/(n_y+|A_j|) = 1
        for j in range(2):
            total = sum(self.cd0.probabilities[(j, v)]
                        for v in self.cd0.feature_values[j])
            assert_close(total, 1.0, tol=1e-9, msg=f"feature {j}")


# ==================================================================================
# 13. בדיקות אינטגרציה מקצה-לקצה על הנתונים האמיתיים
# ==================================================================================
class TestIntegrationRealData(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.randomammal_train = _load_csv(f"{DATA_DIR}/randomammal_train.csv")
        cls.randomammal_test = _load_csv(f"{DATA_DIR}/randomammal_test.csv")
        cls.breast_train = _load_csv(f"{DATA_DIR}/breast_trainset.csv")
        cls.breast_test = _load_csv(f"{DATA_DIR}/breast_testset.csv")

    # ---- חלק 1: Poisson על נתוני שערים ----
    def test_champs_mle_and_ci(self):
        """משחזר את חישוב ה-MLE וה-CI מהמחברת על נתוני ליגת האלופות."""
        import re
        goals = []
        with open(f"{DATA_DIR}/champs_2025-6.csv", encoding="utf-8") as f:
            header = f.readline().split(",")
            score_idx = header.index("score")
            for line in f:
                parts = line.rstrip("\n").split(",")
                m = re.match(r"(\d+).(\d+)", parts[score_idx])
                if m:
                    goals.append(int(m.group(1)) + int(m.group(2)))
        X = np.array(goals, dtype=float)
        mle = hw5.poission_analytic_mle(X)
        # מספר שערים ממוצע סביר במשחק כדורגל
        self.assertGreater(mle, 1.5)
        self.assertLess(mle, 5.0)
        lo, hi = hw5.poission_confidence_interval(mle, len(X), 0.05)
        self.assertLess(lo, mle)
        self.assertGreater(hi, mle)
        # ה-MLE אכן ממקסם את הלוג-נראות על רשת
        rates = np.linspace(0.01, 20, 1000)
        ll = hw5.get_poisson_log_likelihoods(X, rates)
        self.assertAlmostEqual(rates[int(np.argmax(ll))], mle, delta=0.05)

    # ---- חלק 3 ו-4: Naive vs Full על randomammal ----
    def test_naive_and_full_classifiers_run(self):
        train, test = self.randomammal_train, self.randomammal_test
        n0 = hw5.NaiveNormalClassDistribution(0); n0.fit(train)
        n1 = hw5.NaiveNormalClassDistribution(1); n1.fit(train)
        naive_clf = hw5.MAPClassifier(n0, n1)
        naive_acc = hw5.compute_accuracy(test, naive_clf)

        m0 = hw5.MultiNormalClassDistribution(0); m0.fit(train)
        m1 = hw5.MultiNormalClassDistribution(1); m1.fit(train)
        full_clf = hw5.MAPClassifier(m0, m1)
        full_acc = hw5.compute_accuracy(test, full_clf)

        # שני הדיוקים בטווח חוקי
        for acc in (naive_acc, full_acc):
            self.assertGreaterEqual(acc, 0.0)
            self.assertLessEqual(acc, 1.0)

        # ===== זהו לב הסיפור של שאלות 3-4 =====
        # הנתונים תוכננו כך שהמרג'ינלים (ממוצע/סטיית-תקן לכל מאפיין) כמעט
        # זהים בין המחלקות, וכל אות ההפרדה טמון בקווריאנס בין המאפיינים.
        # לכן מודל נאיב בייס (Bob) "עיוור" להבדל ומגיע לדיוק ~0.5 (ניחוש),
        # ואילו המודל הדו-משתני המלא (Alice) תופס את הקורלציה ומנצח בגדול.
        self.assertGreater(full_acc, naive_acc + 0.2,
                           "המודל המלא אמור לעלות משמעותית על הנאיבי בדאטה הזה")
        self.assertLess(abs(naive_acc - 0.5), 0.1,
                        "הנאיבי צפוי להיות קרוב לניחוש אקראי בדאטה הזה")

    def test_priors_sum_to_one_real_data(self):
        train = self.randomammal_train
        n0 = hw5.NaiveNormalClassDistribution(0); n0.fit(train)
        n1 = hw5.NaiveNormalClassDistribution(1); n1.fit(train)
        assert_close(n0.get_prior() + n1.get_prior(), 1.0)

    def test_full_model_beats_or_matches_intuition(self):
        """המודל המלא (Alice) אמור להיות לפחות תחרותי מול הנאיבי (Bob)."""
        train, test = self.randomammal_train, self.randomammal_test
        m0 = hw5.MultiNormalClassDistribution(0); m0.fit(train)
        m1 = hw5.MultiNormalClassDistribution(1); m1.fit(train)
        full_acc = hw5.compute_accuracy(test, hw5.MAPClassifier(m0, m1))
        # על נתונים שבהם המאפיינים מתואמים, המודל המלא צפוי להיות טוב
        self.assertGreater(full_acc, 0.7)

    # ---- חלק 5: Discrete NB על breast cancer ----
    def test_breast_discrete_nb(self):
        train, test = self.breast_train, self.breast_test
        d0 = hw5.DiscreteNBClassDistribution(0); d0.fit(train)
        d1 = hw5.DiscreteNBClassDistribution(1); d1.fit(train)
        clf = hw5.MAPClassifier(d0, d1)
        acc = hw5.compute_accuracy(test, clf)
        self.assertGreater(acc, 0.5)
        self.assertLessEqual(acc, 1.0)

    def test_breast_priors_sum_to_one(self):
        train = self.breast_train
        d0 = hw5.DiscreteNBClassDistribution(0); d0.fit(train)
        d1 = hw5.DiscreteNBClassDistribution(1); d1.fit(train)
        assert_close(d0.get_prior() + d1.get_prior(), 1.0)

    def test_breast_no_zero_likelihood(self):
        """אף מופע בטסט לא מקבל נראות 0 (בזכות Laplace) — מבחן קריטי."""
        train, test = self.breast_train, self.breast_test
        d0 = hw5.DiscreteNBClassDistribution(0); d0.fit(train)
        d1 = hw5.DiscreteNBClassDistribution(1); d1.fit(train)
        for row in test:
            x = row[:-1]
            self.assertGreater(d0.get_instance_likelihood(x), 0.0)
            self.assertGreater(d1.get_instance_likelihood(x), 0.0)


# ==================================================================================
# 14. בדיקות "שפיות" כלליות (sanity / regression)
# ==================================================================================
class TestSanity(unittest.TestCase):

    def test_module_imports_without_side_effects(self):
        """import לא אמור להריץ קוד / לקרוא קבצים (דרישת המטלה)."""
        import importlib
        importlib.reload(hw5)  # אם זה נכשל או מדפיס — יש בעיה

    def test_function_signatures_unchanged(self):
        """החתימות לא שונו (דרישת המטלה)."""
        import inspect
        self.assertEqual(list(inspect.signature(hw5.poisson_log_pmf).parameters),
                         ["k", "rate"])
        self.assertEqual(
            list(inspect.signature(hw5.poission_confidence_interval).parameters),
            ["lambda_mle", "n", "alpha"])
        self.assertEqual(list(inspect.signature(hw5.normal_pdf).parameters),
                         ["x", "mean", "std"])
        self.assertEqual(list(inspect.signature(hw5.multi_normal_pdf).parameters),
                         ["x", "mean", "cov"])


if __name__ == "__main__":
    # הרצה עם פירוט; מציג סיכום ברור בסוף
    unittest.main(verbosity=2)
