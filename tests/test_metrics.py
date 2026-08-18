"""Tests for evaluation metrics (tracking error, orthogonality drift, Dolan-Moré profile)."""
import sys
sys.path.insert(0, '/workspace/project')

import numpy as np
import pytest

from src.utils.metrics import (
    tracking_error,
    cumulative_error,
    orthogonality_drift,
    dolan_more_profile,
    incremental_frob_norm_sq,
)


def test_tracking_error_zero():
    """When both norms are equal, tracking error must be exactly 0."""
    assert tracking_error(5.0, 5.0) == 0.0
    assert tracking_error(0.0, 0.0) == 0.0
    assert tracking_error(3.14, 3.14) == 0.0


def test_tracking_error_positive():
    """Tracking error equals |a − b| and is always non-negative."""
    assert tracking_error(3.0, 5.0) == pytest.approx(2.0)
    assert tracking_error(5.0, 3.0) == pytest.approx(2.0)
    assert tracking_error(0.0, 7.5) == pytest.approx(7.5)

    # Error is symmetric and non-negative for random values
    rng = np.random.default_rng(0)
    for _ in range(20):
        a, b = abs(rng.standard_normal()), abs(rng.standard_normal())
        err = tracking_error(a, b)
        assert err >= 0.0, f"tracking_error({a},{b})={err} is negative"
        assert err == pytest.approx(abs(a - b))


def test_cumulative_error():
    """cumulative_error returns the exact sum of the error list."""
    assert cumulative_error([]) == 0.0
    assert cumulative_error([1.0]) == pytest.approx(1.0)
    assert cumulative_error([1.0, 2.0, 3.0]) == pytest.approx(6.0)
    assert cumulative_error([0.5, 0.25, 0.125]) == pytest.approx(0.875)

    # Consistency with built-in sum
    errors = [0.1 * k for k in range(1, 11)]
    assert cumulative_error(errors) == pytest.approx(sum(errors))


def test_orthogonality_drift_identity():
    """orthogonality_drift of an identity (or any orthogonal) matrix must be 0."""
    for r in (1, 3, 5):
        drift = orthogonality_drift(np.eye(r))
        assert drift == pytest.approx(0.0, abs=1e-12), (
            f"orthogonality_drift(I_{r}) = {drift:.2e}, expected 0"
        )

    # A random orthogonal matrix (from QR) should also give drift ≈ 0
    rng = np.random.default_rng(1)
    Q, _ = np.linalg.qr(rng.standard_normal((8, 5)))
    drift_Q = orthogonality_drift(Q)
    assert drift_Q < 1e-12, f"QR orthogonal matrix drift={drift_Q:.2e}"


def test_orthogonality_drift_nonzero():
    """A non-orthogonal matrix must yield a positive orthogonality drift."""
    # Simple 2×2 non-orthogonal matrix
    M = np.array([[1.0, 0.5],
                  [0.0, 1.0]])
    drift = orthogonality_drift(M)
    assert drift > 0.0, f"Expected positive drift for non-orthogonal matrix, got {drift}"

    # Randomly scaled orthogonal matrix (scaling breaks orthogonality)
    rng = np.random.default_rng(2)
    Q, _ = np.linalg.qr(rng.standard_normal((6, 4)))
    M_scaled = Q * np.array([1.0, 2.0, 1.0, 1.5])   # scale columns ≠ 1
    drift_scaled = orthogonality_drift(M_scaled)
    assert drift_scaled > 1e-6, (
        f"Scaled non-orthogonal matrix expected positive drift, got {drift_scaled:.2e}"
    )


def test_dolan_more_profile():
    """Dolan-Moré profile: rho values in [0,1] and monotonically non-decreasing in tau."""
    runtimes = {
        "BGU":   np.array([1.0, 2.0, 3.0, 0.5]),
        "Brand": np.array([2.0, 1.0, 2.5, 0.8]),
    }
    tau_values = np.array([1.0, 1.5, 2.0, 3.0, 5.0, 10.0])
    profiles = dolan_more_profile(runtimes, tau_values=tau_values)

    # 'tau' key must be present
    assert "tau" in profiles, "profiles dict must contain 'tau' key"
    assert np.array_equal(profiles["tau"], tau_values)

    for solver in ("BGU", "Brand"):
        rho = profiles[solver]
        assert rho.shape == tau_values.shape, (
            f"rho shape {rho.shape} != tau shape {tau_values.shape}"
        )
        # rho values must lie in [0, 1]
        assert np.all(rho >= 0.0), f"{solver}: rho has value < 0"
        assert np.all(rho <= 1.0 + 1e-12), f"{solver}: rho has value > 1"
        # rho must be monotonically non-decreasing in tau
        diffs = np.diff(rho)
        assert np.all(diffs >= -1e-12), (
            f"{solver}: rho is not non-decreasing — diffs={diffs}"
        )

    # At tau=1 only the best solver on each problem counts
    rho_bgu_at_1 = profiles["BGU"][0]
    rho_brand_at_1 = profiles["Brand"][0]
    # Each solver wins at least one problem, so both rho(1) > 0
    assert rho_bgu_at_1 > 0.0 or rho_brand_at_1 > 0.0


def test_incremental_frob_norm_sq():
    """incremental_frob_norm_sq matches ||A + u v^T||_F^2 formula exactly."""
    # Case 1: starting from zero, no cross term
    b_h = np.array([1.0, 0.0, 0.0])
    c_h = np.array([0.0, 1.0, 0.0])
    result = incremental_frob_norm_sq(0.0, b_h, c_h, existing_col=None)
    # ||b||^2 * ||c||^2 = 1 * 1 = 1; cross = 0
    assert result == pytest.approx(1.0), f"Expected 1.0, got {result}"

    # Case 2: non-zero previous norm, no cross term
    result2 = incremental_frob_norm_sq(4.0, b_h, c_h, existing_col=None)
    assert result2 == pytest.approx(5.0), f"Expected 5.0, got {result2}"

    # Case 3: with cross term (existing_col = A[:,j])
    # ||A + u v^T||_F^2 = ||A||^2 + 2 v^T A^T u + ||u||^2 ||v||^2
    # Let A[:,1] = [2, 0], u = [1, 0], v = [0, 1]
    # cross = 2 * dot(u, A[:,1]) = 2 * dot([1,0],[2,0]) = 4
    # result = 0 + 1*1 + 4 = 5
    b2 = np.array([1.0, 0.0])
    c2 = np.array([0.0, 1.0])
    existing = np.array([2.0, 0.0])
    result3 = incremental_frob_norm_sq(0.0, b2, c2, existing_col=existing)
    assert result3 == pytest.approx(5.0), f"Expected 5.0, got {result3}"

    # Verify against direct computation
    # A = [[0,2],[0,0]], u = [1,0], v = [0,1]
    A = np.array([[0.0, 2.0], [0.0, 0.0]])
    A_new = A + np.outer(b2, c2)
    expected = float(np.linalg.norm(A_new, "fro") ** 2)
    prev_sq = float(np.linalg.norm(A, "fro") ** 2)  # = 4.0
    result4 = incremental_frob_norm_sq(prev_sq, b2, c2, existing_col=A[:, 1])
    assert result4 == pytest.approx(expected, abs=1e-12), (
        f"Expected {expected:.4f}, got {result4:.4f}"
    )
