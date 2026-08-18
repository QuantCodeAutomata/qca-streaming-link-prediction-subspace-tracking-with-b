"""Tests for the BGU (Bidiagonal Givens Update) streaming algorithm."""
import sys
sys.path.insert(0, '/workspace/project')

import numpy as np
import pytest

from src.algorithms.bgu import (
    BGUState,
    bgu_init,
    bgu_update,
    bgu_bidiagonalise,
    frobenius_norm_B,
)


def test_bgu_init():
    """Verify BGU state dimensions after initialization to zero factorisation."""
    m, n, r = 20, 15, 3
    state = bgu_init(m, n, r)

    assert state.Q.shape == (m, r), f"Expected Q shape ({m},{r}), got {state.Q.shape}"
    assert state.B.shape == (r, r), f"Expected B shape ({r},{r}), got {state.B.shape}"
    assert state.P.shape == (n, r), f"Expected P shape ({n},{r}), got {state.P.shape}"
    assert state.step == 0, "Initial step counter must be 0"
    assert state.r == r, f"state.r should equal r={r}"
    # B must be zero at init
    assert np.allclose(state.B, 0.0), "B must be zero at initialization"


def test_bgu_update_single():
    """One rank-1 update: dimensions stay unchanged and step counter increments."""
    m, n, r = 10, 8, 3
    rng = np.random.default_rng(42)
    state = bgu_init(m, n, r)

    b_h = rng.standard_normal(m)
    c_h = rng.standard_normal(n)
    new_state = bgu_update(state, b_h, c_h)

    assert new_state.Q.shape == (m, r), f"Q shape changed after update"
    assert new_state.B.shape == (r, r), f"B shape changed after update"
    assert new_state.P.shape == (n, r), f"P shape changed after update"
    assert new_state.step == 1, "Step counter must be 1 after one update"
    assert len(new_state.ortho_log) == 1, "ortho_log should have one entry"


def test_bgu_bidiagonal_core():
    """bgu_bidiagonalise on a 6×6 matrix (Givens path) must return exact upper-bidiagonal B."""
    rng = np.random.default_rng(0)
    K = rng.standard_normal((6, 6))
    Q2, B_bd, P2 = bgu_bidiagonalise(K)

    # Reconstruction: K ≈ Q2 @ B_bd @ P2^T
    recon = Q2 @ B_bd @ P2.T
    assert np.allclose(recon, K, atol=1e-10), (
        f"Reconstruction error {np.linalg.norm(recon - K):.2e} exceeds tolerance"
    )

    # Q2 must be orthogonal
    I6 = np.eye(6)
    assert np.allclose(Q2.T @ Q2, I6, atol=1e-10), "Q2 is not orthogonal"

    # P2 must be orthogonal
    assert np.allclose(P2.T @ P2, I6, atol=1e-10), "P2 is not orthogonal"

    # B_bd must be upper bidiagonal: zeros below diagonal and above first superdiagonal
    n = B_bd.shape[0]
    for i in range(n):
        for j in range(n):
            if j < i:
                assert abs(B_bd[i, j]) < 1e-10, (
                    f"B_bd[{i},{j}]={B_bd[i,j]:.2e} non-zero below diagonal"
                )
            if j > i + 1:
                assert abs(B_bd[i, j]) < 1e-10, (
                    f"B_bd[{i},{j}]={B_bd[i,j]:.2e} non-zero above superdiagonal"
                )


def test_bgu_frobenius_norm():
    """frobenius_norm_B must be non-negative and finite after several updates."""
    m, n, r = 10, 8, 3
    rng = np.random.default_rng(1)
    state = bgu_init(m, n, r)
    for _ in range(3):
        state = bgu_update(state, rng.standard_normal(m), rng.standard_normal(n))

    norm_val = frobenius_norm_B(state)
    assert norm_val >= 0.0, f"Frobenius norm {norm_val} is negative"
    assert np.isfinite(norm_val), "Frobenius norm is not finite"


def test_bgu_multiple_updates():
    """10 consecutive updates: Q and P remain approximately orthogonal (drift < 0.1)."""
    m, n, r = 20, 15, 3
    rng = np.random.default_rng(7)
    state = bgu_init(m, n, r)

    for _ in range(10):
        state = bgu_update(state, rng.standard_normal(m), rng.standard_normal(n))

    assert state.step == 10, "step counter must equal number of updates"

    ortho_Q = float(np.linalg.norm(state.Q.T @ state.Q - np.eye(r), "fro"))
    ortho_P = float(np.linalg.norm(state.P.T @ state.P - np.eye(r), "fro"))
    assert ortho_Q < 0.1, f"Q orthogonality drift {ortho_Q:.4f} >= 0.1"
    assert ortho_P < 0.1, f"P orthogonality drift {ortho_P:.4f} >= 0.1"

    # All entries must be finite
    assert np.all(np.isfinite(state.Q)), "Q contains non-finite entries"
    assert np.all(np.isfinite(state.B)), "B contains non-finite entries"
    assert np.all(np.isfinite(state.P)), "P contains non-finite entries"


def test_bgu_edge_case_delta_zero():
    """When b_h lies in span(Q), delta ≈ 0; update must remain numerically stable."""
    m, n, r = 10, 8, 3
    rng = np.random.default_rng(42)
    state = bgu_init(m, n, r)

    # One regular update to obtain a non-trivial Q
    state = bgu_update(state, rng.standard_normal(m), rng.standard_normal(n))

    # Pick b_h = first column of Q (already in span of Q)
    b_in_span = state.Q[:, 0].copy()

    # Verify delta is numerically zero before calling update
    b_plus = state.Q.T @ b_in_span
    b_perp = b_in_span - state.Q @ b_plus
    delta = float(np.linalg.norm(b_perp))
    assert delta < 1e-12, f"delta={delta:.2e} should be ≈ 0 for b_h in span(Q)"

    # Update must not crash and must produce finite output
    c_h2 = rng.standard_normal(n)
    new_state = bgu_update(state, b_in_span, c_h2)
    assert np.all(np.isfinite(new_state.Q)), "Q contains non-finite values after delta≈0 update"
    assert np.all(np.isfinite(new_state.B)), "B contains non-finite values after delta≈0 update"
    assert np.all(np.isfinite(new_state.P)), "P contains non-finite values after delta≈0 update"


def test_bgu_small_matrix():
    """5×4 matrix, r=2: single update produces correct shapes and finite values."""
    m, n, r = 5, 4, 2
    rng = np.random.default_rng(99)
    state = bgu_init(m, n, r)

    assert state.Q.shape == (m, r)
    assert state.B.shape == (r, r)
    assert state.P.shape == (n, r)

    new_state = bgu_update(state, rng.standard_normal(m), rng.standard_normal(n))

    assert new_state.Q.shape == (m, r), "Q shape wrong after update on 5×4 matrix"
    assert new_state.B.shape == (r, r), "B shape wrong after update on 5×4 matrix"
    assert new_state.P.shape == (n, r), "P shape wrong after update on 5×4 matrix"
    assert new_state.step == 1
    assert np.all(np.isfinite(new_state.B)), "B contains non-finite values"
