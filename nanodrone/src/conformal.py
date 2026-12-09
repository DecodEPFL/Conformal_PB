"""Statistical safety verification of a frozen controller (paper, Sec. III-B).

With m independent calibration trajectories, the number N of safe ones is Bin(m, p), p = P(Psi_safe <= tau_safe):
  * exact_interval:             Clopper-Pearson bounds [p_LB, p_UB], Eqs. (9)-(11);
  * verdict:                    certified / ruled out / inconclusive;
  * k_star, alpha_des:          certifying count and design risk level of Theorem 2, Eqs. (16)-(17);
  * certification_probability:  Eq. (19); forecast_budget uses it for checkpoint selection;
  * dkwm_interval:              DKWM interval, for comparison.
"""
import math

from scipy.stats import beta, binom

CERTIFIED, RULED_OUT, INCONCLUSIVE = "certified", "ruled_out", "inconclusive"


def _check_level(name, value):
    if not 0.0 < value < 1.0:
        raise ValueError(f"{name} must be in (0, 1), got {value}")


def exact_interval(n_safe, m, delta_l, delta_u):
    """Eq. (11): P(p_LB <= p <= p_UB) >= 1 - delta_l - delta_u over the calibration draw."""
    if not 0 <= n_safe <= m or m < 1:
        raise ValueError("Need 0 <= n_safe <= m and m >= 1")
    _check_level("delta_l", delta_l)
    _check_level("delta_u", delta_u)
    if n_safe == 0:
        lower = 0.0
    elif n_safe == m:
        lower = delta_l ** (1.0 / m)
    else:
        lower = float(beta.ppf(delta_l, n_safe, m - n_safe + 1))
    if n_safe == 0:
        upper = 1.0 - delta_u ** (1.0 / m)
    elif n_safe == m:
        upper = 1.0
    else:
        upper = float(beta.ppf(1.0 - delta_u, n_safe + 1, m - n_safe))
    return lower, upper


def verdict(p_lb, p_ub, alpha):
    """Certified if p_LB >= 1 - alpha, ruled out if p_UB < 1 - alpha, inconclusive otherwise."""
    if p_lb >= 1.0 - alpha:
        return CERTIFIED
    if p_ub < 1.0 - alpha:
        return RULED_OUT
    return INCONCLUSIVE


def k_star(m, alpha, delta_l):
    """Eq. (17): min k with P[Bin(m, 1 - alpha) >= k] <= delta_l. Certified iff N >= k_star."""
    _check_level("alpha", alpha)
    _check_level("delta_l", delta_l)
    k = int(binom.ppf(1.0 - delta_l, m, 1.0 - alpha)) + 1
    while k > 0 and binom.sf(k - 2, m, 1.0 - alpha) <= delta_l:   # P[X >= k - 1] <= delta_l
        k -= 1
    while binom.sf(k - 1, m, 1.0 - alpha) > delta_l:              # P[X >= k] > delta_l
        k += 1
    return k


def alpha_des(m, alpha, delta_l, eta):
    """Eq. (16): certification has probability >= 1 - eta iff p >= 1 - alpha_des."""
    _check_level("eta", eta)
    k = k_star(m, alpha, delta_l)
    if k > m:
        raise ValueError(f"m = {m} is too small to certify at alpha = {alpha}")
    return 1.0 - float(beta.ppf(1.0 - eta, k, m - k + 1))


def certification_probability(m, p, alpha, delta_l):
    """Eq. (19): P[Bin(m, p) >= k*(m)], the probability that a calibration set of size m certifies."""
    return float(binom.sf(k_star(m, alpha, delta_l) - 1, m, p))


def forecast_budget(p, alpha, delta_l, eta, m_max):
    """Smallest m <= m_max whose certification probability at p is >= 1 - eta, else None."""
    _check_level("eta", eta)
    for m in range(1, int(m_max) + 1):
        if certification_probability(m, p, alpha, delta_l) >= 1.0 - eta:
            return m
    return None


def dkwm_interval(n_safe, m, delta):
    """[p_hat - eps_m, p_hat + eps_m] clipped to [0, 1], with eps_m = sqrt(log(2/delta)/(2m))."""
    _check_level("delta", delta)
    eps = math.sqrt(math.log(2.0 / delta) / (2.0 * m))
    p_hat = n_safe / m
    return max(0.0, p_hat - eps), min(1.0, p_hat + eps)
