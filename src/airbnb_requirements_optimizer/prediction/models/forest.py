import numpy as np

from ..base import FeatureBinner, Predictor, RegressionTree


class RandomForestPredictor(Predictor):
    """
    Random forest regressor (bagging of histogram regression trees).

    Parameters
    ----------
    n_trees: int, default = 100
        Number of trees.
    max_depth: int | None, default = None
        Maximum depth of each tree. None = unlimited.
    min_samples_leaf: int, default = 3
        Minimum samples in each child of a split.
    max_features: int | float | None, default = 0.33
        Candidate features per node (int = absolute, float = fraction, None = all).
    max_bins: int, default = 32
        Bins per column used by the tree (dummies always get 2).
    bootstrap: bool, default = True
        Whether each tree is grown on a bootstrap sample.
    oob: bool, default = False
        If True (and bootstrap), computes ``oob_prediction_`` (out-of-bag predictions).
    seed: int | None, default = 0
        Seed for reproducibility.
    """

    def __init__(
        self, n_trees: int = 100, max_depth: int | None = None, min_samples_leaf: int = 3, max_features: int | float | None = 0.33, max_bins: int = 32, bootstrap: bool = True, oob: bool = False, seed: int | None = 0) -> None:
        super().__init__()
        self.n_trees = n_trees
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.max_bins = max_bins
        self.bootstrap = bootstrap
        self.oob = oob
        self.seed = seed

    def _fit(self, X: np.ndarray, y: np.ndarray) -> None:
        n = len(y)
        rng = np.random.default_rng(self.seed)

        self.binner = FeatureBinner(self.max_bins).fit(X)
        Xb = self.binner.transform(X)
        n_bins = self.binner.n_bins

        self.trees_: list[RegressionTree] = []
        importances = np.zeros(X.shape[1])

        track_oob = self.oob and self.bootstrap
        if track_oob:
            oob_sum = np.zeros(n)
            oob_cnt = np.zeros(n)

        for _ in range(self.n_trees):
            idx = rng.integers(0, n, size=n) if self.bootstrap else None
            tree = RegressionTree(
                max_depth=self.max_depth,
                min_samples_leaf=self.min_samples_leaf,
                max_features=self.max_features,
            )
            tree.fit(Xb, y, sample_idx=idx, rng=rng, n_bins=n_bins)
            self.trees_.append(tree)
            importances += tree._importances

            if track_oob:
                out = np.ones(n, dtype=bool)
                out[idx] = False
                rows = np.nonzero(out)[0]
                if rows.size:
                    oob_sum[rows] += tree.predict(Xb[rows])
                    oob_cnt[rows] += 1

        total = importances.sum()
        self.feature_importances_ = importances / total if total > 0 else importances

        if track_oob:
            with np.errstate(invalid="ignore", divide="ignore"):
                self.oob_prediction_ = np.where(oob_cnt > 0, oob_sum / oob_cnt, np.nan)

    def _predict(self, X: np.ndarray) -> np.ndarray:
        Xb = self.binner.transform(X)
        out = np.zeros(len(Xb))
        for tree in self.trees_:
            out += tree.predict(Xb)
        return out / len(self.trees_)

    def __repr__(self) -> str:
        return (f"RandomForestPredictor(n_trees={self.n_trees}, max_depth={self.max_depth}, "
                f"min_samples_leaf={self.min_samples_leaf}, max_features={self.max_features})")