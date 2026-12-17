from abc import ABC, abstractmethod

import numpy as np
import pandas as pd


class Predictor(ABC):
    """ Common interface for all predictors """ 
    
    def __init__(self) -> None:
        self.feature_names: list[str] | None = None
        self.is_fitted: bool = False

    def fit(self, X, y) -> Predictor:
        """ 
        Trains the model 
        
        Parameters
        ----------
        X: any
            The features.
        y: any 
            The target.

        Returns
        -------
        Predictor
            It erturns itself.
        """ 
        self.is_fitted = False

        X_arr, names = self._to_array(X)
        y_arr = np.asarray(y, dtype=np.float64).ravel()

        if len(X_arr) != len(y_arr):
            raise ValueError(f"X and y arrays have different lenght ({len(X_arr)} != {len(y_arr)}).")

        if X_arr.ndim != 2:
            raise ValueError("X must be a 2D array.")

        if X_arr.shape[0] == 0 or X_arr.shape[1] == 0:
            raise ValueError("X cannot be empty.")

        if not np.isfinite(X_arr).all():
            raise ValueError("X contains NaN or infinite values.")

        if not np.isfinite(y_arr).all():
            raise ValueError("y contains NaN or infinite values.")

        self.n_features = X_arr.shape[1]
        self.feature_names = names

        self._fit(X_arr, y_arr)

        self.is_fitted = True

        return self

    def predict(self, X) -> np.ndarray:
        """ 
        Predicts the target based on features

        Parameters
        ----------
        X: np.ndarray
            The features

        Returns
        -------
        np.ndarray
            The predicted target
        """

        if not self.is_fitted:
            raise RuntimeError(f"{type(self).__name__} is not trained")

        X_arr, names = self._to_array(X)

        if X_arr.shape[1] != self.n_features:
            raise ValueError(f"Expected {self.n_features} features, got {X_arr.shape[1]}.")

        if names is not None and self.feature_names is not None and names != self.feature_names:
            raise ValueError("The columns do not match (name or order) with the training columns.")

        return self._predict(X_arr)

    @abstractmethod
    def _fit(self, X: np.ndarray, y: np.ndarray) -> None: ...

    @abstractmethod
    def _predict(self, X: np.ndarray) -> np.ndarray: ...

    @staticmethod
    def _to_array(X) -> tuple[np.ndarray, list[str] | None]:
        """ 
        Static method that transfroms an array-like to a numpy array.

        Parameters
        ----------
        X: any (array-like)
            The array to transfrom.

        Returns
        -------
        tuple[np.ndarray, list[str] | None]
            Tuple with the transfromed array and the column names if available.
        """ 

        if isinstance(X, pd.DataFrame):
            return X.to_numpy(dtype=np.float64), list(X.columns)

        arr = np.asarray(X, dtype=np.float64)

        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
            
        return arr, None

    def __repr__(self) -> str:
        return f"{type(self).__name__}()"

class FeatureBinner:
    """
    Quantile binner that maps each column to ``uint8`` codes.

    Columns with at most ``max_bins`` distinct values get one bin per value (lossless, which is
    the case for dummies); the others are split on quantiles.

    Parameters
    ----------
    max_bins: int, default = 32
        Maximum number of bins per column (2 <= max_bins <= 255).
    """

    def __init__(self, max_bins: int = 32) -> None:
        if not 2 <= max_bins <= 255:
            raise ValueError("max_bins must be in [2, 255].")
        self.max_bins = max_bins
        self.edges: list[np.ndarray] | None = None
        self.n_bins: int = 0

    def fit(self, X: np.ndarray) -> FeatureBinner:
        """ Computes the bin edges of every column. Returns itself. """
        X = np.asarray(X, dtype=np.float64)
        edges = []
        for j in range(X.shape[1]):
            col = X[:, j]
            uniq = np.unique(col)
            if len(uniq) <= self.max_bins:
                e = (uniq[:-1] + uniq[1:]) / 2.0
            else:
                q = np.linspace(0.0, 1.0, self.max_bins + 1)[1:-1]
                e = np.unique(np.quantile(col, q))
            edges.append(e)
        self.edges = edges
        self.n_bins = max(len(e) for e in edges) + 1
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        """ Maps X to ``uint8`` bin codes (bin = number of edges strictly below the value). """
        if self.edges is None:
            raise RuntimeError("FeatureBinner is not fitted.")

        X = np.asarray(X, dtype=np.float64)
        out = np.empty(X.shape, dtype=np.uint8)

        for j, e in enumerate(self.edges):
            out[:, j] = np.searchsorted(e, X[:, j], side="left")

        return out

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        return self.fit(X).transform(X)


class RegressionTree:
    """
    Regression tree on binned features, trained with the MSE criterion.

    Parameters
    ----------
    max_depth: int | None, default = None
        Maximum depth (root = depth 0). None means unlimited.
    min_samples_leaf: int, default = 1
        Minimum number of samples in each child of a split.
    max_features: int | float | None, default = None
        Candidate features per node: int = absolute number, float = fraction of the columns,
        None = all. If no valid split is found among the sampled features, the remaining
        features are tried before declaring the node a leaf.
    min_gain: float, default = 0.0
        Minimum reduction of the sum of squared errors required to split.
    """

    def __init__(self, max_depth: int | None = None, min_samples_leaf: int = 1, max_features: int | float | None = None, min_gain: float = 0.0) -> None:
        self.max_depth = max_depth
        self.min_samples_leaf = max(1, int(min_samples_leaf))
        self.max_features = max_features
        self.min_gain = min_gain
        self.is_fitted = False

    def fit(self, Xb: np.ndarray, y: np.ndarray, sample_idx: np.ndarray | None = None, rng: np.random.Generator | None = None, n_bins: int | None = None) -> RegressionTree:
        """
        Grows the tree.

        Parameters
        ----------
        Xb: np.ndarray
            Binned features (``uint8``), shape (n_samples, n_features).
        y: np.ndarray
            Target (or residuals, when boosting), shape (n_samples,).
        sample_idx: np.ndarray | None
            Rows used to grow the tree. Repeated indices are allowed (bootstrap). None = all rows.
        rng: np.random.Generator | None
            Random generator for the feature sampling (only used if max_features is set).
        n_bins: int | None
            Number of bins (``binner.n_bins_``). If None it is inferred from Xb.

        Returns
        -------
        RegressionTree
            It returns itself.
        """
        Xb = np.asarray(Xb)
        y = np.asarray(y, dtype=np.float64).ravel()
        n_samples, n_features = Xb.shape

        if len(y) != n_samples:
            raise ValueError(f"Xb and y have different length ({n_samples} != {len(y)}).")

        rng = rng if rng is not None else np.random.default_rng()

        n_bins = int(n_bins) if n_bins else int(Xb.max()) + 1

        k = self._resolve_max_features(n_features)

        max_depth = np.inf if self.max_depth is None else self.max_depth

        all_feats = np.arange(n_features)

        root_idx = np.arange(n_samples) if sample_idx is None else np.asarray(sample_idx)

        feature: list[int] = []
        threshold: list[int] = []
        left: list[int] = []
        right: list[int] = []
        value: list[float] = []
        importances = np.zeros(n_features)
        depth_reached = 0

        def new_node() -> int:
            feature.append(-1)
            threshold.append(0)
            left.append(-1)
            right.append(-1)
            value.append(0.0)
            return len(feature) - 1

        stack = [(new_node(), root_idx, 0)]
        while stack:
            node, idx, depth = stack.pop()
            yi = y[idx]
            value[node] = float(yi.mean())
            depth_reached = max(depth_reached, depth)

            if depth >= max_depth or len(idx) < 2 * self.min_samples_leaf or len(idx) < 2:
                continue
            if np.ptp(yi) == 0.0:
                continue

            if k < n_features:
                feats = rng.choice(n_features, size=k, replace=False)
            else:
                feats = all_feats
            split = self._best_split(Xb, yi, idx, feats, n_bins)
            if split is None and k < n_features:
                rest = np.setdiff1d(all_feats, feats, assume_unique=True)
                split = self._best_split(Xb, yi, idx, rest, n_bins)
            if split is None:
                continue

            f, b, gain = split
            importances[f] += gain
            go_left = Xb[idx, f] <= b
            feature[node], threshold[node] = int(f), int(b)
            l, r = new_node(), new_node()
            left[node], right[node] = l, r
            stack.append((r, idx[~go_left], depth + 1))
            stack.append((l, idx[go_left], depth + 1))

        self.feature_ = np.asarray(feature, dtype=np.int64)
        self.threshold_ = np.asarray(threshold, dtype=np.int64)
        self.left_ = np.asarray(left, dtype=np.int64)
        self.right_ = np.asarray(right, dtype=np.int64)
        self.value_ = np.asarray(value, dtype=np.float64)
        self.n_features_ = n_features
        self.n_nodes_ = len(feature)
        self.depth_ = depth_reached
        self._importances = importances
        self.is_fitted = True
        return self

    def _resolve_max_features(self, n_features: int) -> int:
        mf = self.max_features
        if mf is None:
            return n_features
        if isinstance(mf, float):
            return int(min(n_features, max(1, round(mf * n_features))))
        return int(min(n_features, max(1, mf)))

    def _best_split(self, Xb: np.ndarray, yi: np.ndarray, idx: np.ndarray, feats: np.ndarray, n_bins: int) -> tuple[int, int, float] | None:
        """
        Best split among ``feats`` for the node holding rows ``idx``.

        Evaluates every (feature, bin) candidate at once: one bincount for counts, one for
        sums, then cumulative sums. The gain is the reduction of the sum of squared errors.
        Returns (feature, bin, gain) or None if no valid split exists.
        """
        if n_bins < 2 or len(feats) == 0:
            return None

        n = len(idx)
        F = len(feats)
        msl = self.min_samples_leaf

        sub = Xb[idx]
        if F != Xb.shape[1]:
            sub = sub[:, feats]

        yc = yi - yi.mean()  # centered: avoids cancellation in the gain
        total = yc.sum()

        codes = (sub.astype(np.int64) + np.arange(F, dtype=np.int64) * n_bins).ravel()
        size = F * n_bins
        cnt = np.bincount(codes, minlength=size).reshape(F, n_bins)
        sm = np.bincount(codes, weights=np.repeat(yc, F), minlength=size).reshape(F, n_bins)

        cl = np.cumsum(cnt, axis=1)[:, :-1]
        sl = np.cumsum(sm, axis=1)[:, :-1]
        cr = n - cl
        sr = total - sl

        valid = (cl >= msl) & (cr >= msl)
        if not valid.any():
            return None

        gain = sl ** 2 / np.maximum(cl, 1) + sr ** 2 / np.maximum(cr, 1) - total ** 2 / n
        gain = np.where(valid, gain, -np.inf)

        best = int(np.argmax(gain))
        fi, b = divmod(best, n_bins - 1)
        g = float(gain[fi, b])
        if g <= self.min_gain + 1e-12:
            return None
        return int(feats[fi]), int(b), g

    def predict(self, Xb: np.ndarray) -> np.ndarray:
        """
        Predicts for binned features (same binner as in fit).

        Parameters
        ----------
        Xb: np.ndarray
            Binned features, shape (n_samples, n_features).

        Returns
        -------
        np.ndarray
            Predictions, shape (n_samples,).
        """
        if not self.is_fitted:
            raise RuntimeError("RegressionTree is not fitted.")
        Xb = np.asarray(Xb)
        if Xb.shape[1] != self.n_features_:
            raise ValueError(f"Expected {self.n_features_} features, got {Xb.shape[1]}.")

        node = np.zeros(len(Xb), dtype=np.int64)
        for _ in range(self.depth_ + 1):
            f = self.feature_[node]
            rows = np.nonzero(f >= 0)[0]
            if rows.size == 0:
                break
            cur = node[rows]
            go_left = Xb[rows, f[rows]] <= self.threshold_[cur]
            node[rows] = np.where(go_left, self.left_[cur], self.right_[cur])
        return self.value_[node]

    @property
    def feature_importances_(self) -> np.ndarray:
        """ Total SSE reduction per feature, normalised to sum 1 (zeros if the tree is a stump). """
        total = self._importances.sum()
        return self._importances / total if total > 0 else self._importances.copy()

    def __repr__(self) -> str:
        return (f"RegressionTree(max_depth={self.max_depth}, min_samples_leaf={self.min_samples_leaf}, "
                f"max_features={self.max_features})")

