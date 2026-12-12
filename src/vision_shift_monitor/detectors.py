import numpy as np
from scipy.spatial.distance import cdist
from scipy.special import softmax


def msp(logits: np.ndarray) -> np.ndarray:
    """Maximum softmax probability per image."""
    return softmax(logits, axis=1).max(axis=1)


class MSPDetector:
    name = "msp"

    def __init__(self, ref_emb, ref_logits):
        self.ref_mean = float(msp(ref_logits).mean())

    def score(self, emb, logits) -> float:
        return self.ref_mean - float(msp(logits).mean())


class MMDDetector:
    name = "mmd"

    def __init__(self, ref_emb, ref_logits, n_ref: int = 1000, seed: int = 0):
        rng = np.random.default_rng(seed)
        idx = rng.choice(len(ref_emb), size=min(n_ref, len(ref_emb)), replace=False)
        self.ref = ref_emb[idx].astype(np.float64)
        d2 = cdist(self.ref, self.ref, "sqeuclidean")
        self.gamma = 1.0 / (2.0 * np.median(d2[np.triu_indices_from(d2, k=1)]))
        k = np.exp(-self.gamma * d2)
        np.fill_diagonal(k, 0.0)
        m = len(self.ref)
        self._kyy = k.sum() / (m * (m - 1))

    def score(self, emb, logits) -> float:
        x = emb.astype(np.float64)
        n = len(x)
        kxx = np.exp(-self.gamma * cdist(x, x, "sqeuclidean"))
        np.fill_diagonal(kxx, 0.0)
        kxy = np.exp(-self.gamma * cdist(x, self.ref, "sqeuclidean"))
        return float(kxx.sum() / (n * (n - 1)) + self._kyy - 2.0 * kxy.mean())


def calibrate_threshold(clean_scores, alpha: float) -> float:
    """Alarm when score exceeds the (1 - alpha) quantile of scores on clean batches."""
    return float(np.quantile(clean_scores, 1.0 - alpha))