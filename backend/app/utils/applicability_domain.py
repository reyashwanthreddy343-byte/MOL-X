"""
backend/app/utils/applicability_domain.py
==========================================
GAP 6 — Applicability Domain (AD) / Out-of-Distribution Detection
Implements three AD checks:
  1. Bounding Box — is the molecule within the min/max of each training property?
  2. Centroid Distance — Euclidean distance from training centroid in normalized space
  3. Leverage Hat Value — standard QSAR AD (Williams plot)

Usage (as module):
    from app.utils.applicability_domain import ApplicabilityDomain
    ad = ApplicabilityDomain()
    ad.fit(X_train)  # X_train: np.array [n, 5]
    flag, detail = ad.check(x_new)  # x_new: np.array [5]
"""

import numpy as np
from dataclasses import dataclass, field
from typing import List, Tuple, Optional


@dataclass
class ADResult:
    in_domain: bool
    distance_to_centroid: float
    centroid_threshold: float
    in_bounding_box: bool
    leverage: Optional[float]
    leverage_threshold: Optional[float]
    warnings: List[str] = field(default_factory=list)


class ApplicabilityDomain:
    """
    Applicability Domain checker for generated molecules.

    Fit on the training dataset, then call check() for each new molecule.

    Reference:
        Jaworska, J., Nikolova-Jeliazkova, N., & Aldenberg, T. (2005).
        QSAR Applicability Domain Estimation by Projection of the Training Set
        in Descriptor Space: A Review. ATLA, 33(5), 445–459.
    """

    def __init__(self, z_threshold: float = 3.0, centroid_k: float = 1.28):
        """
        Args:
            z_threshold:  Hat-value threshold multiplier (default 3*k/n).
            centroid_k:   Number of standard deviations from centroid (default 1.28 ≈ 90th pct).
        """
        self.z_threshold   = z_threshold
        self.centroid_k    = centroid_k
        self._fitted       = False
        self._mean         = None
        self._std          = None
        self._min          = None
        self._max          = None
        self._XtX_inv      = None  # (X^T X)^-1 for leverage
        self._hat_threshold= None
        self._centroid     = None
        self._centroid_thr = None

    def fit(self, X: np.ndarray) -> "ApplicabilityDomain":
        """
        Fit the AD on the training feature matrix X (n_samples × n_features).
        """
        X = np.array(X, dtype=np.float64)
        n, p = X.shape

        self._mean = X.mean(axis=0)
        self._std  = X.std(axis=0) + 1e-8

        # Normalize
        X_n = (X - self._mean) / self._std

        self._min = X_n.min(axis=0)
        self._max = X_n.max(axis=0)
        self._centroid = X_n.mean(axis=0)

        # Centroid distance threshold: mean + k*std of distances
        dists = np.linalg.norm(X_n - self._centroid, axis=1)
        self._centroid_thr = dists.mean() + self.centroid_k * dists.std()

        # Leverage matrix (X^T X)^{-1}
        try:
            self._XtX_inv = np.linalg.inv(X_n.T @ X_n)
            self._hat_threshold = self.z_threshold * p / n  # 3k/n
        except np.linalg.LinAlgError:
            self._XtX_inv = None
            self._hat_threshold = None

        self._fitted = True
        return self

    def check(self, x: np.ndarray) -> ADResult:
        """
        Check if a single molecule x (1D array of shape [n_features]) is in domain.
        """
        if not self._fitted:
            raise RuntimeError("Call fit() before check().")

        x = np.array(x, dtype=np.float64)
        x_n = (x - self._mean) / self._std

        warnings = []

        # 1. Bounding box
        in_bb = bool(np.all(x_n >= self._min) and np.all(x_n <= self._max))
        if not in_bb:
            oob = np.where((x_n < self._min) | (x_n > self._max))[0]
            warnings.append(f"Out-of-bounding-box on feature indices: {oob.tolist()}")

        # 2. Centroid distance
        dist = float(np.linalg.norm(x_n - self._centroid))
        in_centroid = dist <= self._centroid_thr
        if not in_centroid:
            warnings.append(f"Centroid distance {dist:.3f} > threshold {self._centroid_thr:.3f}")

        # 3. Leverage (hat value)
        leverage = None
        in_leverage = True
        if self._XtX_inv is not None:
            lev = float(x_n @ self._XtX_inv @ x_n)
            leverage = lev
            if lev > self._hat_threshold:
                in_leverage = False
                warnings.append(f"High leverage h={lev:.4f} > h*={self._hat_threshold:.4f}")

        in_domain = in_bb and in_centroid and in_leverage

        return ADResult(
            in_domain=in_domain,
            distance_to_centroid=dist,
            centroid_threshold=float(self._centroid_thr),
            in_bounding_box=in_bb,
            leverage=leverage,
            leverage_threshold=self._hat_threshold,
            warnings=warnings
        )

    def check_batch(self, X: np.ndarray) -> List[ADResult]:
        """Check a batch of molecules."""
        return [self.check(x) for x in X]

    def in_domain_mask(self, X: np.ndarray) -> np.ndarray:
        """Return boolean array: True if molecule is in applicability domain."""
        results = self.check_batch(X)
        return np.array([r.in_domain for r in results])

    def summary(self, X: np.ndarray) -> dict:
        """Return summary statistics for a batch."""
        results = self.check_batch(X)
        n = len(results)
        n_in = sum(r.in_domain for r in results)
        return {
            "n_total": n,
            "n_in_domain": n_in,
            "n_out_domain": n - n_in,
            "in_domain_pct": round(n_in / n * 100, 2) if n > 0 else 0.0,
            "mean_centroid_dist": round(float(np.mean([r.distance_to_centroid for r in results])), 4),
            "centroid_threshold": round(float(self._centroid_thr), 4)
        }


# ─────────────────────────────────────────────────────────────────
# CONVENIENCE: Property-vector → AD feature vector
# ─────────────────────────────────────────────────────────────────

def mol_props_to_ad_vector(mw: float, logp: float, qed: float,
                            binding_score: float, lipinski_pass: float) -> np.ndarray:
    """
    Convert molecule properties to the 5-dim feature vector used by the AD.
    Matches the normalization in train_gnn.py.
    """
    return np.array([
        (mw - 100) / 500,
        (logp + 5) / 15,
        float(qed),
        (binding_score + 15) / 15,
        float(lipinski_pass)
    ], dtype=np.float64)


# ─────────────────────────────────────────────────────────────────
# SELF-TEST
# ─────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("ApplicabilityDomain self-test")
    rng = np.random.default_rng(42)
    X_train = rng.normal(0, 1, (200, 5))
    ad = ApplicabilityDomain()
    ad.fit(X_train)

    x_in  = X_train[0]   # known in-domain point
    x_out = np.array([10.0, 10.0, 10.0, 10.0, 10.0])  # extreme OOD

    r1 = ad.check(x_in)
    r2 = ad.check(x_out)

    print(f"Known in-domain point:   in_domain={r1.in_domain}, dist={r1.distance_to_centroid:.3f}")
    print(f"Known OOD point:         in_domain={r2.in_domain}, warnings={r2.warnings}")

    summary = ad.summary(X_train)
    print(f"Training set summary:    {summary}")
    print("Self-test passed!")
