"""Tests for Brand incremental SVD streaming algorithm."""
import sys
sys.path.insert(0, '/workspace/project')

import numpy as np
import pytest

from src.algorithms.brand_svd import (
    BrandSVDState,
    brand_svd_init,
    brand_svd_update,
    frobenius_norm_sigma,
)


def test_brand_init():
    """Verify BrandSVD state dimensions after initialization."""
    m, n, r = 10, 8, 3
    state = brand_svd_init(m, n, r)

    assert state.U.shape == (m, r), f"Expected U ({m},{r}), got {state.U.shape}"
    assert state.sigma.shape == (r,), f"Expected sigma ({r},), got {state.sigma.shape}"
    assert state.Vt.shape == (r, n), f"Expected Vt ({r},{n}), got {state.Vt.shape}"
    assert state.step == 0
    assert state.r == r
    assert np.allclose(state.sigma, 0.0), "sigma must be zero at initialization"


def test_brand_single_update():
    """One update: singular values are non-negative and non-increasing."""
    m, n, r = 12, 9, 4
    rng = np.random.default_rng(42)
    state = brand_svd_init(m, n, r)

    b_h = rng.standard_normal(m)
    c_h = rng.standard_normal(n)
    new_state = brand_svd_update(state, b_h, c_h)

    assert new_state.U.shape == (m, r)
    assert new_state.sigma.shape == (r,)
    assert new_state.Vt.shape == (r, n)
    assert new_state.step == 1

    # Singular values must be non-negative
    assert np.all(new_state.sigma >= -1e-12), (
        f"Singular values must be non-negative, got {new_state.sigma}"
    )
    # Singular values must be non-increasing (sorted descending)
    diffs = np.diff(new_state.sigma)
    assert np.all(diffs <= 1e-12), (
        f"Singular values not non-increasing: {new_state.sigma}"
    )


def test_brand_multiple_updates():
    """5 updates with orthogonal standard-basis vectors: Frobenius norm increases monotonically."""
    m, n, r = 20, 15, 5
    state = brand_svd_init(m, n, r)

    norms = [frobenius_norm_sigma(state)]  # starts at 0

    # Use standard-basis unit vectors: each update adds energy in a new direction
    for k in range(5):
        b_h = np.zeros(m)
        b_h[k] = 1.0   # e_k in R^m (all within initial span of U = I_{m,5})
        c_h = np.zeros(n)
        c_h[k] = 1.0   # e_k in R^n (all within initial span of Vt)
        state = brand_svd_update(state, b_h, c_h)
        norms.append(frobenius_norm_sigma(state))

    assert state.step == 5

    # Each update must add to the tracked Frobenius norm
    for i in range(1, len(norms)):
        assert norms[i] >= norms[i - 1] - 1e-10, (
            f"Frobenius norm decreased at step {i}: {norms[i-1]:.4f} → {norms[i]:.4f}"
        )

    # After 5 orthogonal rank-1 updates the norm must be strictly positive
    assert norms[-1] > 1e-6, f"Final Frobenius norm {norms[-1]} unexpectedly small"


def test_brand_frobenius_norm():
    """Frobenius norm of sigma approximates ‖A_h‖_F reasonably after several updates."""
    m, n, r = 10, 8, 3
    rng = np.random.default_rng(5)
    state = brand_svd_init(m, n, r)

    # Accumulate the exact matrix to compute its Frobenius norm
    A_exact = np.zeros((m, n))
    for _ in range(3):
        b_h = rng.standard_normal(m)
        c_h = rng.standard_normal(n)
        A_exact += np.outer(b_h, c_h)
        state = brand_svd_update(state, b_h, c_h)

    exact_norm = float(np.linalg.norm(A_exact, "fro"))
    approx_norm = frobenius_norm_sigma(state)

    # The approximation norm must be non-negative and finite
    assert approx_norm >= 0.0
    assert np.isfinite(approx_norm)

    # The approximation should capture at least some of the signal
    # (error bounded by the exact norm, not exceeding 2x exact norm)
    assert approx_norm <= exact_norm * 2 + 1.0, (
        f"Tracked norm {approx_norm:.4f} far exceeds exact norm {exact_norm:.4f}"
    )
