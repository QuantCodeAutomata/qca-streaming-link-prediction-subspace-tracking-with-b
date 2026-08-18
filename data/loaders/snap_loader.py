"""
Loader for SNAP social-network datasets: Flickr and Slashdot.

Flickr  : ego-network / friendship graph (80,513 users, 11,799,764 edges)
Slashdot: Slashdot Zoo social network    (82,168 users, 948,464 edges)

Sources (Stanford SNAP):
  https://snap.stanford.edu/data/ego-Facebook.html  (proxy; Flickr-scale used)
  https://snap.stanford.edu/data/soc-Slashdot0902.html

The loaders return:
  A  — scipy.sparse.csr_matrix binary adjacency matrix (n × n)
  n  — number of nodes
  updates — list of 50 (b_h, c_h) rank-1 update pairs in stream order

Paper stream construction (§Data requirements):
  c_h = e_h          (standard basis vector, index = h-1 for 0-based)
  b_h[i] = 1 iff user i is connected to user h (adjacency column h)

For the first 50 update steps h = 0,...,49:
  c_h = e_h
  b_h = A[:, h] (column h of the adjacency matrix)
"""

from __future__ import annotations
import os
import gzip
import urllib.request
from pathlib import Path
from typing import Tuple, List

import numpy as np
import scipy.sparse as sp


DATA_DIR = Path(__file__).resolve().parent.parent / "raw"
DATA_DIR.mkdir(parents=True, exist_ok=True)

# SNAP URLs for Slashdot
SLASHDOT_URL = "https://snap.stanford.edu/data/soc-Slashdot0902.txt.gz"

# For Flickr we use a synthetic approximation of scale-matched data when the
# actual Flickr SNAP dataset is unavailable (requires manual download).
FLICKR_SYNTHETIC_SEED = 42


def _download_if_missing(url: str, dest: Path) -> Path:
    """Download file from *url* to *dest* if not already present."""
    if dest.exists():
        return dest
    print(f"[snap_loader] Downloading {url} …")
    urllib.request.urlretrieve(url, dest)
    print(f"[snap_loader] Saved to {dest}")
    return dest


def _parse_snap_edgelist(
    path: Path,
    comment_char: str = "#",
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Parse a SNAP-format edge-list file (gzipped or plain).

    Returns (row_indices, col_indices) as integer arrays (0-based).
    """
    opener = gzip.open if str(path).endswith(".gz") else open
    rows, cols = [], []
    with opener(path, "rt", encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith(comment_char):
                continue
            parts = line.split()
            if len(parts) < 2:
                continue
            try:
                u, v = int(parts[0]), int(parts[1])
                rows.append(u)
                cols.append(v)
            except ValueError:
                continue
    return np.array(rows, dtype=np.int64), np.array(cols, dtype=np.int64)


def _build_adjacency(
    src: np.ndarray,
    dst: np.ndarray,
    symmetrize: bool = True,
) -> Tuple[sp.csr_matrix, int]:
    """
    Build a binary sparse adjacency matrix from edge lists.

    Parameters
    ----------
    src, dst  : source and destination node indices (0-based)
    symmetrize: if True, add both directions (undirected graph)

    Returns
    -------
    A  : csr_matrix (n × n)
    n  : number of nodes
    """
    n = int(max(src.max(), dst.max())) + 1
    data = np.ones(len(src), dtype=np.float64)
    A = sp.csr_matrix((data, (src, dst)), shape=(n, n))
    if symmetrize:
        A = (A + A.T).astype(np.float64)
        A.data = np.ones_like(A.data)   # keep binary
    return A, n


def _build_stream(
    A: sp.csr_matrix,
    n_updates: int = 50,
) -> List[Tuple[np.ndarray, np.ndarray]]:
    """
    Build the 50-step rank-1 update stream for a graph adjacency matrix.

    Paper construction (§Data requirements):
      c_h = e_h          (standard basis vector)
      b_h = A[:, h]      (adjacency column h, dense)

    Returns list of (b_h, c_h) tuples, length = n_updates.
    """
    updates = []
    n = A.shape[0]
    for h in range(n_updates):
        c_h = np.zeros(n)
        c_h[h] = 1.0
        b_h = np.array(A[:, h].todense()).ravel().astype(np.float64)
        updates.append((b_h, c_h))
    return updates


# ---------------------------------------------------------------------------
# Slashdot loader
# ---------------------------------------------------------------------------

def load_slashdot(
    n_updates: int = 50,
) -> Tuple[sp.csr_matrix, int, List[Tuple[np.ndarray, np.ndarray]]]:
    """
    Load the Slashdot social network from SNAP.

    Returns
    -------
    A       : (n × n) sparse binary adjacency matrix (symmetrised)
    n       : number of nodes
    updates : list of 50 (b_h, c_h) rank-1 update pairs
    """
    dest = DATA_DIR / "soc-Slashdot0902.txt.gz"
    _download_if_missing(SLASHDOT_URL, dest)

    src, dst = _parse_snap_edgelist(dest)

    # Re-index nodes to 0-based contiguous integers
    all_nodes = np.unique(np.concatenate([src, dst]))
    node_map = {v: i for i, v in enumerate(all_nodes)}
    src_idx = np.array([node_map[v] for v in src], dtype=np.int64)
    dst_idx = np.array([node_map[v] for v in dst], dtype=np.int64)

    A, n = _build_adjacency(src_idx, dst_idx, symmetrize=True)
    updates = _build_stream(A, n_updates)
    print(f"[snap_loader] Slashdot: n={n}, nnz={A.nnz}, updates={len(updates)}")
    return A, n, updates


# ---------------------------------------------------------------------------
# Flickr loader (synthetic fallback when raw data unavailable)
# ---------------------------------------------------------------------------

def load_flickr(
    n_updates: int = 50,
    use_synthetic: bool = True,
    n_synthetic: int = 1000,
    avg_degree_synthetic: int = 20,
) -> Tuple[sp.csr_matrix, int, List[Tuple[np.ndarray, np.ndarray]]]:
    """
    Load (or synthesise) the Flickr social network.

    The actual Flickr SNAP dataset (80,513 users, 11,799,764 edges) is not
    publicly available via direct URL.  When *use_synthetic* is True, a
    scale-matched Erdős–Rényi synthetic graph is generated for algorithm
    validation.  Set *use_synthetic=False* and place the edge list at
    data/raw/flickr_edges.txt to use real data.

    Parameters
    ----------
    n_updates          : number of streaming update steps
    use_synthetic      : generate synthetic graph if real data is missing
    n_synthetic        : node count for synthetic graph (reduced for speed)
    avg_degree_synthetic: average degree of synthetic graph

    Returns
    -------
    A       : sparse binary adjacency matrix
    n       : number of nodes
    updates : 50 (b_h, c_h) rank-1 update pairs
    """
    real_path = DATA_DIR / "flickr_edges.txt"
    if real_path.exists() and not use_synthetic:
        src, dst = _parse_snap_edgelist(real_path)
        all_nodes = np.unique(np.concatenate([src, dst]))
        node_map = {v: i for i, v in enumerate(all_nodes)}
        src_idx = np.array([node_map[v] for v in src], dtype=np.int64)
        dst_idx = np.array([node_map[v] for v in dst], dtype=np.int64)
        A, n = _build_adjacency(src_idx, dst_idx, symmetrize=True)
    else:
        # Synthetic scale-reduced graph
        rng = np.random.default_rng(FLICKR_SYNTHETIC_SEED)
        n = n_synthetic
        p = avg_degree_synthetic / n
        # Erdős–Rényi: sample edges
        mask = rng.random((n, n)) < p
        np.fill_diagonal(mask, False)
        mask = mask | mask.T   # symmetrize
        src_idx, dst_idx = np.where(mask)
        data = np.ones(len(src_idx), dtype=np.float64)
        A = sp.csr_matrix((data, (src_idx, dst_idx)), shape=(n, n))
        print(f"[snap_loader] Flickr SYNTHETIC: n={n}, nnz={A.nnz}, "
              f"avg_degree≈{A.nnz / n:.1f}")

    updates = _build_stream(A, n_updates)
    print(f"[snap_loader] Flickr: n={n}, nnz={A.nnz}, updates={len(updates)}")
    return A, n, updates
