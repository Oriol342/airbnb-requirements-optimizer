import numpy as np

from ..base import FeatureBinner, Predictor, RegressionTree


class GradientBoostingPredictor(Predictor):
    """
    Gradient boosting regressor (Friedman) with squared-error loss, shrinkage and row subsampling.

    Each stage fits a shallow regression tree to the residuals (negative gradient of the
    squared error). For skewed targets such as price, wrap it in ``LogTarget`` (registry
    entry "gb_log") instead of changing the loss.

    Parameters
    ----------
    n_estimators: int, default = 200
        Maximum number of boosting stages.
    learning_rate: float, default = 0.1
        Shrinkage applied to each tree.
    max_depth: int, default = 4
        Depth of each tree (3-6 is typical).
    min_samples_leaf: int, default = 5
        Minimum samples in each child of a split.
    subsample: float, default = 0.8
        Fraction of rows (without replacement) used by each tree (stochastic GB). 1.0 = all.
    max_features: int | float | None, default = None
        Candidate features per node.
    max_bins: int, default = 32
        Bins per column used by the tree.
    n_iter_no_change: int | None, default = None
        If set, holds out ``validation_fraction`` of the rows and stops when the validation MSE
        has not improved for this many stages; the ensemble is truncated to the best stage.
    validation_fraction: float, default = 0.1
        Fraction held out for early stopping (only used if n_iter_no_change is set).
    seed: int | None, default = 0
        Seed for reproducibility.
    """

    def __init__(self, n_estimators: int = 200, learning_rate: float = 0.1, max_depth: int = 4, min_samples_leaf: int = 5, subsample: float = 0.8, max_features: int | float | None = None, max_bins: int = 32, n_iter_no_change: int | None = None, validation_fraction: float = 0.1, seed: int | None = 0) -> None:
        super().__init__()
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.subsample = subsample
        self.max_features = max_features
        self.max_bins = max_bins
        self.n_iter_no_change = n_iter_no_change
        self.validation_fraction = validation_fraction
        self.seed = seed

    def _fit(self, X: np.ndarray, y: np.ndarray) -> None:
        n = len(y)
        rng = np.random.default_rng(self.seed)

        self.binner_ = FeatureBinner(self.max_bins).fit(X)
        Xb = self.binner_.transform(X)
        n_bins = self.binner_.n_bins

        if self.n_iter_no_change:
            perm = rng.permutation(n)
            n_val = max(1, int(round(n * self.validation_fraction)))
            val_idx, train_idx = perm[:n_val], perm[n_val:]
        else:
            val_idx, train_idx = None, np.arange(n)

        self.f0_ = float(y[train_idx].mean())
        F = np.full(n, self.f0_)
        n_sub = max(1, int(round(self.subsample * len(train_idx))))

        self.trees_: list[RegressionTree] = []
        importances = np.zeros(X.shape[1])
        best_val, best_m, wait = np.inf, -1, 0

        for m in range(self.n_estimators):
            residual = y - F
            idx = train_idx if n_sub >= len(train_idx) else rng.choice(train_idx, size=n_sub, replace=False)
            tree = RegressionTree(
                max_depth=self.max_depth,
                min_samples_leaf=self.min_samples_leaf,
                max_features=self.max_features,
            )
            tree.fit(Xb, residual, sample_idx=idx, rng=rng, n_bins=n_bins)
            F += self.learning_rate * tree.predict(Xb)
            self.trees_.append(tree)
            importances += tree._importances

            if val_idx is not None:
                val_mse = float(np.mean((y[val_idx] - F[val_idx]) ** 2))
                if val_mse < best_val - 1e-12:
                    best_val, best_m, wait = val_mse, m, 0
                else:
                    wait += 1
                    if wait >= self.n_iter_no_change:
                        break

        if val_idx is not None:
            self.trees_ = self.trees_[:best_m + 1]
            self.val_mse = best_val

        self.n_estimators_ = len(self.trees_)
        total = importances.sum()
        self.feature_importances_ = importances / total if total > 0 else importances

    def _predict(self, X: np.ndarray) -> np.ndarray:
        Xb = self.binner_.transform(X)
        out = np.zeros(len(Xb))
        for tree in self.trees_:
            out += tree.predict(Xb)
        return self.f0_ + self.learning_rate * out

    def __repr__(self) -> str:
        return (f"GradientBoostingPredictor(n_estimators={self.n_estimators}, "
                f"learning_rate={self.learning_rate}, max_depth={self.max_depth}, "
                f"subsample={self.subsample})")