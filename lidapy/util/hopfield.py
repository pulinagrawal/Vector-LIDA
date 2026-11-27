"""
Modern (dense) Hopfield network — Ramsauer et al. 2020, "Hopfield Networks is All You Need".

Update rule (one step):
    xi_new = V @ softmax(beta * K.T @ xi)

  K : (d, N) stored keys (one pattern per column)
  V : (d_v, N) stored values; V = K for autoassociative memory
  xi: (d,) query / state
  beta: inverse temperature. High beta -> retrieve a single pattern;
        low beta -> retrieve a blend (metastable state over similar patterns).

Energy (autoassociative case) that each update decreases:
    E(xi) = -1/beta * logsumexp(beta * K.T @ xi) + 0.5 * xi @ xi + const
"""

import numpy as np


def _softmax(z, axis=0):
    z = z - z.max(axis=axis, keepdims=True)  # numerical stability
    e = np.exp(z)
    return e / e.sum(axis=axis, keepdims=True)


def _logsumexp(z, axis=0):
    m = z.max(axis=axis, keepdims=True)
    return (m + np.log(np.exp(z - m).sum(axis=axis, keepdims=True))).squeeze(axis)


class ModernHopfield:
    def __init__(self, dim, value_dim=None, beta=8.0, normalize=True):
        """
        dim:        embedding dimension of keys/queries
        value_dim:  dimension of values (None -> autoassociative, values = keys)
        beta:       inverse temperature
        normalize:  L2-normalize keys and queries so similarity = cosine.
                    Recommended for real embeddings with varying norms.
        """
        self.dim = dim
        self.value_dim = value_dim
        self.beta = beta
        self.normalize = normalize
        self.K = np.zeros((dim, 0))
        self.V = np.zeros((value_dim or dim, 0))

    # ---------- storage ----------
    def _norm(self, X, axis=0):
        if not self.normalize:
            return X
        return X / (np.linalg.norm(X, axis=axis, keepdims=True) + 1e-12)

    def store(self, keys, values=None):
        """
        keys:   (n, dim) array of embeddings (one per row, as they usually come)
        values: (n, value_dim) array, or None for autoassociative storage
        Storage is just appending columns — no training, no interference at write time.
        """
        keys = np.atleast_2d(keys).T                     # -> (dim, n)
        keys = self._norm(keys)
        self.K = np.hstack([self.K, keys])
        if values is None:
            if self.value_dim is not None:
                raise ValueError("Heteroassociative memory needs values.")
            self.V = self.K
        else:
            self.V = np.hstack([self.V, np.atleast_2d(values).T])

    @property
    def n_patterns(self):
        return self.K.shape[1]

    # ---------- retrieval ----------
    def attention(self, queries, beta=None):
        """Softmax weights over stored patterns. queries: (m, dim) -> (N, m)."""
        beta = self.beta if beta is None else beta
        Q = self._norm(np.atleast_2d(queries).T)          # (dim, m)
        return _softmax(beta * self.K.T @ Q, axis=0)      # (N, m)

    def retrieve(self, queries, beta=None, steps=1, tol=1e-6):
        """
        queries: (m, dim) or (dim,) array.
        steps:   number of update iterations. One step usually converges
                 when patterns are well separated. Iterating only makes sense
                 for autoassociative memory (output lives in key space).
        Returns retrieved patterns (m, value_dim) and attention weights (m, N).
        """
        single = np.ndim(queries) == 1
        Q = np.atleast_2d(queries).astype(float)
        hetero = self.V is not self.K

        for _ in range(steps):
            A = self.attention(Q, beta)                   # (N, m)
            out = (self.V @ A).T                          # (m, d_v)
            if hetero:
                break                                     # can't iterate across spaces
            if np.max(np.abs(out - Q)) < tol:
                Q = out
                break
            Q = out

        out = Q if not hetero else out
        A = A.T
        return (out[0], A[0]) if single else (out, A)

    def energy(self, xi, beta=None):
        """Energy of a state (autoassociative). Lower = closer to a stored attractor."""
        beta = self.beta if beta is None else beta
        xi = self._norm(np.asarray(xi, float))
        lse = _logsumexp(beta * self.K.T @ xi[:, None], axis=0)[0]
        return -lse / beta + 0.5 * xi @ xi

    def nearest(self, queries, beta=None):
        """Index of the most-attended stored pattern for each query."""
        return self.attention(queries, beta).argmax(axis=0)


# ---------------------------------------------------------------------------
if __name__ == "__main__":
    rng = np.random.default_rng(0)
    d, N = 128, 1000

    # 1) Autoassociative: store N random embeddings, recall from corrupted cues
    X = rng.standard_normal((N, d))
    mem = ModernHopfield(dim=d, beta=16.0)
    mem.store(X)

    noise = 1.0  # noise std equal to signal std -> cosine to original ~0.7
    cues = X[:200] + noise * rng.standard_normal((200, d))
    idx = mem.nearest(cues)
    print(f"[auto]   stored={mem.n_patterns}, d={d}, "
          f"recall accuracy from noisy cues: {(idx == np.arange(200)).mean():.3f}")

    # Partial cue: zero out half the dimensions (pattern completion)
    partial = X[:200].copy()
    partial[:, d // 2:] = 0
    out, _ = mem.retrieve(partial, steps=3)
    Xn = X[:200] / np.linalg.norm(X[:200], axis=1, keepdims=True)
    cos = (out * Xn).sum(1) / np.linalg.norm(out, axis=1)
    print(f"[auto]   pattern completion from half-cue: mean cosine to original = {cos.mean():.3f}")

    # Effect of beta: low beta blends patterns, high beta separates them
    for b in (1.0, 4.0, 16.0, 64.0):
        acc = (mem.nearest(cues, beta=b) == np.arange(200)).mean()
        w = mem.attention(cues, beta=b).max(axis=0).mean()
        print(f"[beta]   beta={b:>5}: accuracy={acc:.3f}, mean max-attention weight={w:.3f}")

    # 2) Heteroassociative: key embedding -> value vector (e.g. state -> return/action)
    vals = rng.standard_normal((N, 8))
    hmem = ModernHopfield(dim=d, value_dim=8, beta=32.0)
    hmem.store(X, vals)
    v_hat, _ = hmem.retrieve(cues)
    err = np.linalg.norm(v_hat - vals[:200], axis=1).mean() / np.linalg.norm(vals[:200], axis=1).mean()
    print(f"[hetero] relative value-recall error from noisy keys: {err:.3f}")

    # Energy: stored pattern sits lower than a random state
    print(f"[energy] stored pattern E={mem.energy(X[0]):.3f}, "
          f"random state E={mem.energy(rng.standard_normal(d)):.3f}")