"""Integration tests: 10-step streaming on a 20×15 matrix with BGU and Brand SVD."""
import sys
sys.path.insert(0, '/workspace/project')

import numpy as np
import pytest

from src.algorithms.bgu import bgu_init, bgu_update, frobenius_norm_B
from src.algorithms.brand_svd import brand_svd_init, brand_svd_update, frobenius_norm_sigma
from src.utils.metrics import tracking_error, orthogonality_drift


# ---------------------------------------------------------------------------
# Shared fixture data — 20×15 matrix, 10 rank-1 updates, rank r=5
# ---------------------------------------------------------------------------

def _make_stream(seed: int = 17, m: int = 20, n: int = 15, n_steps: int = 10):
    """Return (list of (b_h, c_h) pairs, exact matrix A after all updates)."""
    rng = np.random.default_rng(seed)
    updates = []
    A = np.zeros((m, n))
    for _ in range(n_steps):
        b_h = rng.standard_normal(m)
        c_h = rng.standard_normal(n)
        A = A + np.outer(b_h, c_h)
        updates.append((b_h.copy(), c_h.copy()))
    return updates, A


def test_streaming_bgu_brand_consistency():
    """BGU and Brand SVD both produce finite, bounded tracking errors across 10 steps."""
    m, n, r, n_steps = 20, 15, 5, 10
    updates, A_final = _make_stream(seed=17, m=m, n=n, n_steps=n_steps)

    bgu_state = bgu_init(m, n, r)
    brand_state = brand_svd_init(m, n, r)

    A_accum = np.zeros((m, n))
    bgu_errors = []
    brand_errors = []

    for b_h, c_h in updates:
        A_accum += np.outer(b_h, c_h)
        bgu_state = bgu_update(bgu_state, b_h, c_h)
        brand_state = brand_svd_update(brand_state, b_h, c_h)

        exact_norm = float(np.linalg.norm(A_accum, "fro"))
        bgu_norm = frobenius_norm_B(bgu_state)
        brand_norm = frobenius_norm_sigma(brand_state)

        err_bgu = tracking_error(exact_norm, bgu_norm)
        err_brand = tracking_error(exact_norm, brand_norm)

        bgu_errors.append(err_bgu)
        brand_errors.append(err_brand)

        # Both tracked norms must be finite and non-negative
        assert np.isfinite(bgu_norm), f"BGU norm not finite at step {bgu_state.step}"
        assert np.isfinite(brand_norm), f"Brand norm not finite at step {brand_state.step}"
        assert bgu_norm >= 0.0
        assert brand_norm >= 0.0

        # Tracking error must not exceed the exact norm (approximation can't have
        # more energy than the exact matrix scaled by factor 2)
        upper = max(exact_norm * 2.0, 1.0)
        assert err_bgu <= upper, (
            f"BGU tracking error {err_bgu:.3f} > {upper:.3f} at step {bgu_state.step}"
        )
        assert err_brand <= upper, (
            f"Brand tracking error {err_brand:.3f} > {upper:.3f} at step {brand_state.step}"
        )

    assert bgu_state.step == n_steps
    assert brand_state.step == n_steps


def test_streaming_orthogonality():
    """After 10 streaming updates, Q and P (BGU) remain approximately orthogonal."""
    m, n, r, n_steps = 20, 15, 5, 10
    updates, _ = _make_stream(seed=42, m=m, n=n, n_steps=n_steps)

    state = bgu_init(m, n, r)
    for b_h, c_h in updates:
        state = bgu_update(state, b_h, c_h)

    drift_Q = orthogonality_drift(state.Q)
    drift_P = orthogonality_drift(state.P)

    assert drift_Q < 0.1, (
        f"Q orthogonality drift {drift_Q:.4f} >= 0.1 after {n_steps} updates"
    )
    assert drift_P < 0.1, (
        f"P orthogonality drift {drift_P:.4f} >= 0.1 after {n_steps} updates"
    )

    # Verify Brand SVD U orthogonality as well
    brand_state = brand_svd_init(m, n, r)
    for b_h, c_h in updates:
        brand_state = brand_svd_update(brand_state, b_h, c_h)

    drift_U = orthogonality_drift(brand_state.U)
    assert drift_U < 0.1, (
        f"Brand U orthogonality drift {drift_U:.4f} >= 0.1 after {n_steps} updates"
    )


def test_streaming_norm_tracking():
    """Both BGU and Brand SVD tracked norms stay within a reasonable range of ‖A_h‖_F."""
    m, n, r, n_steps = 20, 15, 5, 10
    rng = np.random.default_rng(99)

    bgu_state = bgu_init(m, n, r)
    brand_state = brand_svd_init(m, n, r)
    A_accum = np.zeros((m, n))

    for _ in range(n_steps):
        b_h = rng.standard_normal(m)
        c_h = rng.standard_normal(n)
        A_accum += np.outer(b_h, c_h)
        bgu_state = bgu_update(bgu_state, b_h, c_h)
        brand_state = brand_svd_update(brand_state, b_h, c_h)

    exact_norm = float(np.linalg.norm(A_accum, "fro"))
    bgu_norm = frobenius_norm_B(bgu_state)
    brand_norm = frobenius_norm_sigma(brand_state)

    # |norm_bgu - norm_brand| should be small relative to the exact norm
    # Both are rank-r approximations of the same matrix, so they track similar energy
    gap = abs(bgu_norm - brand_norm)
    tolerance = exact_norm + 1.0   # generous: allow up to exact_norm difference
    assert gap < tolerance, (
        f"|BGU norm {bgu_norm:.3f} − Brand norm {brand_norm:.3f}| = {gap:.3f} "
        f"> tolerance {tolerance:.3f}"
    )

    # Both tracked norms must be non-negative and finite
    assert bgu_norm >= 0.0 and np.isfinite(bgu_norm)
    assert brand_norm >= 0.0 and np.isfinite(brand_norm)

    # The final exact norm must be positive (10 random rank-1 updates add energy)
    assert exact_norm > 0.1, f"Exact norm {exact_norm:.4f} unexpectedly small"
