"""Tests for the BHU (Bidiagonal Householder Update) streaming algorithm."""
import sys
sys.path.insert(0, '/workspace/project')

import numpy as np
import pytest

from src.algorithms.bhu import (
    BHUState,
    bhu_init,
    bhu_update,
    bhu_bidiagonalise,
    frobenius_norm_B,
)


def test_bhu_init():
    """Verify BHU state dimensions after initialization."""
    m, n, r = 10, 8, 3
    state = bhu_init(m, n, r)

    assert state.Q.shape == (m, r), f"Expected Q ({m},{r}), got {state.Q.shape}"
    assert state.B.shape == (r, r), f"Expected B ({r},{r}), got {state.B.shape}"
    assert state.P.shape == (n, r), f"Expected P ({n},{r}), got {state.P.shape}"
    assert state.step == 0
    assert state.r == r
    assert np.allclose(state.B, 0.0), "B must be zero at initialization"


def test_bhu_update():
    """Single update: B shape is preserved and step increments."""
    m, n, r = 12, 9, 4
    rng = np.random.default_rng(10)
    state = bhu_init(m, n, r)

    b_h = rng.standard_normal(m)
    c_h = rng.standard_normal(n)
    new_state = bhu_update(state, b_h, c_h)

    assert new_state.Q.shape == (m, r)
    assert new_state.B.shape == (r, r), f"B shape changed after BHU update"
    assert new_state.P.shape == (n, r)
    assert new_state.step == 1


def test_bhu_bidiagonal():
    """After multiple BHU updates, B must be approximately upper bidiagonal."""
    m, n, r = 15, 12, 4
    rng = np.random.default_rng(3)
    state = bhu_init(m, n, r)

    for _ in range(5):
        state = bhu_update(state, rng.standard_normal(m), rng.standard_normal(n))

    B = state.B
    # Check zeros below main diagonal
    for i in range(r):
        for j in range(i):
            assert abs(B[i, j]) < 1e-10, (
                f"B[{i},{j}]={B[i,j]:.2e} — non-zero below diagonal"
            )
    # Check zeros strictly above first superdiagonal
    for i in range(r):
        for j in range(i + 2, r):
            assert abs(B[i, j]) < 1e-10, (
                f"B[{i},{j}]={B[i,j]:.2e} — non-zero above superdiagonal"
            )


def test_bhu_frobenius_norm():
    """frobenius_norm_B must be non-negative and finite."""
    m, n, r = 10, 8, 3
    rng = np.random.default_rng(5)
    state = bhu_init(m, n, r)
    for _ in range(4):
        state = bhu_update(state, rng.standard_normal(m), rng.standard_normal(n))

    norm_val = frobenius_norm_B(state)
    assert norm_val >= 0.0, f"Frobenius norm {norm_val} is negative"
    assert np.isfinite(norm_val), "Frobenius norm is not finite"


def test_bhu_householder_bidiagonalise():
    """bhu_bidiagonalise on a small matrix must yield exact upper-bidiagonal decomposition."""
    rng = np.random.default_rng(77)
    # Test on a 4×4 and a 5×5 matrix
    for size in (4, 5):
        K = rng.standard_normal((size, size))
        Q_h, B_bd, P_h = bhu_bidiagonalise(K)

        # Q_h and P_h must be orthogonal
        assert np.allclose(Q_h.T @ Q_h, np.eye(size), atol=1e-10), (
            f"Q_h not orthogonal for size={size}"
        )
        assert np.allclose(P_h.T @ P_h, np.eye(size), atol=1e-10), (
            f"P_h not orthogonal for size={size}"
        )

        # Reconstruction: K ≈ Q_h @ B_bd @ P_h^T
        recon = Q_h @ B_bd @ P_h.T
        assert np.allclose(recon, K, atol=1e-10), (
            f"Reconstruction error={np.linalg.norm(recon-K):.2e} for size={size}"
        )

        # B_bd must be upper bidiagonal
        for i in range(size):
            for j in range(size):
                if j < i:
                    assert abs(B_bd[i, j]) < 1e-10, (
                        f"B_bd[{i},{j}]={B_bd[i,j]:.2e} below diagonal (size={size})"
                    )
                if j > i + 1:
                    assert abs(B_bd[i, j]) < 1e-10, (
                        f"B_bd[{i},{j}]={B_bd[i,j]:.2e} above superdiagonal (size={size})"
                    )
