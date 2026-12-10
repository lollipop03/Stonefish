"""Zero-dependency, vectorized NumPy tree ensembles for tactical & Roguelike modeling.

Implements compact flat-array CART trees with precomputed quantile binning so fitting
~100 trees on 1,000-5,000 samples finishes in a few seconds with minimal RAM (~few MiB),
avoiding heavy runtime dependencies on memory-constrained CPU hosts:
  - `RandomForestModel`: bootstrap-aggregated CART regressor or binary probability classifier.
  - `ExtraTreesModel`: extremely randomized trees (random split thresholds per candidate feature).
  - `GradientBoostedTreesModel`: additive depth-limited CART with shrinkage (`loss="mse" | "logloss"`),
    using L2-regularized Newton leaf updates for calibrated binary probabilities.
  - `LinearRidgeModel`: standardized closed-form L2 linear regressor / L2 logistic baseline.
  - Standard evaluation metrics: `roc_auc_score`, `brier_score`, `binary_log_loss`, `mae_score`, `rmse_score`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


# ------------------------------------------------------------------ Evaluation Metrics
def mae_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    yt = np.asarray(y_true, dtype=np.float64).ravel()
    yp = np.asarray(y_pred, dtype=np.float64).ravel()
    return float(np.mean(np.abs(yt - yp))) if yt.size else 0.0


def rmse_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    yt = np.asarray(y_true, dtype=np.float64).ravel()
    yp = np.asarray(y_pred, dtype=np.float64).ravel()
    return float(np.sqrt(np.mean((yt - yp) ** 2))) if yt.size else 0.0


def brier_score(y_true: np.ndarray, p_pred: np.ndarray) -> float:
    yt = np.asarray(y_true, dtype=np.float64).ravel()
    pp = np.clip(np.asarray(p_pred, dtype=np.float64).ravel(), 0.0, 1.0)
    return float(np.mean((yt - pp) ** 2)) if yt.size else 0.0


def binary_log_loss(y_true: np.ndarray, p_pred: np.ndarray, eps: float = 1e-6) -> float:
    yt = np.asarray(y_true, dtype=np.float64).ravel()
    pp = np.clip(np.asarray(p_pred, dtype=np.float64).ravel(), eps, 1.0 - eps)
    return float(-np.mean(yt * np.log(pp) + (1.0 - yt) * np.log(1.0 - pp))) if yt.size else 0.0


def roc_auc_score(y_true: np.ndarray, scores: np.ndarray) -> float:
    """Exact rank-based ROC-AUC handling tied scores via mid-ranks (returns 0.5 if single-class)."""
    yt = np.asarray(y_true, dtype=np.float64).ravel()
    sc = np.asarray(scores, dtype=np.float64).ravel()
    pos = yt > 0.5
    n_pos = int(pos.sum())
    n_neg = int(yt.size - n_pos)
    if n_pos == 0 or n_neg == 0:
        return 0.5
    order = np.argsort(sc, kind="mergesort")
    sc_s = sc[order]
    pos_s = pos[order]
    ranks = np.empty(sc_s.size, dtype=np.float64)
    i = 0
    n = sc_s.size
    while i < n:
        j = i + 1
        while j < n and sc_s[j] == sc_s[i]:
            j += 1
        ranks[i:j] = 0.5 * (i + j - 1) + 1.0
        i = j
    sum_pos_ranks = float(ranks[pos_s].sum())
    return float((sum_pos_ranks - n_pos * (n_pos + 1) * 0.5) / (n_pos * n_neg))


def expected_calibration_error(y_true: np.ndarray, p_pred: np.ndarray, n_bins: int = 10) -> float:
    yt = np.asarray(y_true, dtype=np.float64).ravel()
    pp = np.clip(np.asarray(p_pred, dtype=np.float64).ravel(), 0.0, 1.0)
    if yt.size == 0:
        return 0.0
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = float(yt.size)
    for b in range(n_bins):
        lo, hi = edges[b], edges[b + 1]
        mask = (pp >= lo) & (pp <= hi if b == n_bins - 1 else pp < hi)
        cnt = int(mask.sum())
        if cnt > 0:
            ece += (cnt / n) * abs(float(yt[mask].mean()) - float(pp[mask].mean()))
    return float(ece)


def _sigmoid(z: np.ndarray) -> np.ndarray:
    zc = np.clip(z, -24.0, 24.0)
    return 1.0 / (1.0 + np.exp(-zc))


# ------------------------------------------------------------------ Compact Flat CART Tree
@dataclass
class _FlatTree:
    feat: np.ndarray    # (M,) int32, -1 for leaf
    thresh: np.ndarray  # (M,) float32
    left: np.ndarray    # (M,) int32
    right: np.ndarray   # (M,) int32
    value: np.ndarray   # (M,) float32
    max_depth: int

    def predict(self, X: np.ndarray) -> np.ndarray:
        n = X.shape[0]
        if n == 0:
            return np.empty((0,), dtype=np.float64)
        node = np.zeros((n,), dtype=np.int32)
        feat = self.feat
        thresh = self.thresh
        left = self.left
        right = self.right
        rows = np.arange(n, dtype=np.int32)
        for _ in range(self.max_depth):
            f = feat[node]
            active = f >= 0
            if not bool(active.any()):
                break
            act_r = rows[active]
            act_n = node[active]
            go_l = X[act_r, f[active]] <= thresh[act_n]
            node[active] = np.where(go_l, left[act_n], right[act_n])
        return self.value[node].astype(np.float64)


def _compute_bin_edges(X: np.ndarray, max_bins: int = 24) -> list[np.ndarray]:
    _, d = X.shape
    qs = np.linspace(0.0, 1.0, max_bins + 1)[1:-1]
    edges_list: list[np.ndarray] = []
    for j in range(d):
        col = X[:, j]
        finite = col[np.isfinite(col)]
        if finite.size <= 1:
            edges_list.append(np.empty((0,), dtype=np.float32))
            continue
        uniq = np.unique(finite)
        if uniq.size <= max_bins:
            edges = (0.5 * (uniq[:-1] + uniq[1:])).astype(np.float32)
        else:
            raw_q = np.quantile(finite, qs)
            edges = np.unique(raw_q).astype(np.float32)
        edges_list.append(edges)
    return edges_list


def _digitize_matrix(X: np.ndarray, edges_list: list[np.ndarray]) -> np.ndarray:
    n, d = X.shape
    xb = np.zeros((n, d), dtype=np.uint8)
    for j, edges in enumerate(edges_list):
        if edges.size > 0:
            xb[:, j] = np.searchsorted(edges, X[:, j], side="right").astype(np.uint8)
    return xb


def _fit_cart_tree(
    X_bin: np.ndarray,
    edges_list: list[np.ndarray],
    grad: np.ndarray,
    hess: np.ndarray | None,
    sample_idx: np.ndarray,
    rng: np.random.Generator,
    *,
    max_depth: int,
    min_samples_leaf: int,
    max_features: int,
    reg_lambda: float = 0.0,
    extra_random: bool = False,
    extra_splits: int = 2,
    importances: np.ndarray | None = None,
) -> _FlatTree:
    n_feats = X_bin.shape[1]
    feat_l: list[int] = []
    thresh_l: list[float] = []
    left_l: list[int] = []
    right_l: list[int] = []
    val_l: list[float] = []
    depth_seen = 0

    def _leaf_val(idx: np.ndarray) -> float:
        gs = float(grad[idx].sum())
        if hess is None:
            return gs / max(1.0, float(idx.size) + reg_lambda)
        hs = float(hess[idx].sum())
        return gs / max(1e-6, hs + reg_lambda)

    def _build(idx: np.ndarray, depth: int) -> int:
        nonlocal depth_seen
        if depth > depth_seen:
            depth_seen = depth
        nid = len(feat_l)
        lv = _leaf_val(idx)
        feat_l.append(-1)
        thresh_l.append(0.0)
        left_l.append(-1)
        right_l.append(-1)
        val_l.append(lv)

        n_cur = idx.size
        if depth >= max_depth or n_cur < 2 * min_samples_leaf:
            return nid

        g_sub = grad[idx]
        g_tot = float(g_sub.sum())
        h_sub = hess[idx] if hess is not None else None
        h_tot = float(h_sub.sum()) if h_sub is not None else float(n_cur)
        parent_score = (g_tot * g_tot) / max(1e-9, h_tot + reg_lambda)

        if max_features >= n_feats:
            cand_cols = np.arange(n_feats)
        else:
            cand_cols = rng.choice(n_feats, size=max_features, replace=False)

        best_gain = 1e-9
        best_feat = -1
        best_bin = -1

        for j in cand_cols:
            edges = edges_list[int(j)]
            n_e = edges.size
            if n_e == 0:
                continue
            b_col = X_bin[idx, int(j)]
            if extra_random:
                b_min = int(b_col.min())
                b_max = int(b_col.max())
                if b_min >= b_max:
                    continue
                n_try = min(extra_splits, b_max - b_min)
                c_bins = rng.integers(b_min, b_max, size=n_try)
                for tb in c_bins:
                    mask_l = b_col <= tb
                    cl = int(mask_l.sum())
                    cr = n_cur - cl
                    if cl < min_samples_leaf or cr < min_samples_leaf:
                        continue
                    gl = float(g_sub[mask_l].sum())
                    gr = g_tot - gl
                    if h_sub is None:
                        hl = float(cl)
                        hr = float(cr)
                    else:
                        hl = float(h_sub[mask_l].sum())
                        hr = h_tot - hl
                    gain = (gl * gl) / max(1e-9, hl + reg_lambda) + (gr * gr) / max(1e-9, hr + reg_lambda) - parent_score
                    if gain > best_gain:
                        best_gain = gain
                        best_feat = int(j)
                        best_bin = int(tb)
                continue
            nb = n_e + 1
            cnts = np.bincount(b_col, minlength=nb)
            nz = np.flatnonzero(cnts)
            if nz.size <= 1:
                continue
            c_l = np.cumsum(cnts[:-1])
            c_r = n_cur - c_l
            valid = (c_l >= min_samples_leaf) & (c_r >= min_samples_leaf)
            if not bool(valid.any()):
                continue
            g_bins = np.bincount(b_col, weights=g_sub, minlength=nb)
            g_l = np.cumsum(g_bins[:-1])
            g_r = g_tot - g_l
            if h_sub is None:
                h_l = c_l.astype(np.float64)
                h_r = c_r.astype(np.float64)
            else:
                h_bins = np.bincount(b_col, weights=h_sub, minlength=nb)
                h_l = np.cumsum(h_bins[:-1])
                h_r = h_tot - h_l
            valid_bins = np.flatnonzero(valid)
            if extra_random and valid_bins.size > extra_splits:
                valid_bins = rng.choice(valid_bins, size=extra_splits, replace=False)
            scores = (
                (g_l[valid_bins] ** 2) / np.maximum(1e-9, h_l[valid_bins] + reg_lambda)
                + (g_r[valid_bins] ** 2) / np.maximum(1e-9, h_r[valid_bins] + reg_lambda)
                - parent_score
            )
            loc = int(np.argmax(scores))
            gain = float(scores[loc])
            if gain > best_gain:
                best_gain = gain
                best_feat = int(j)
                best_bin = int(valid_bins[loc])

        if best_feat < 0:
            return nid

        go_l = X_bin[idx, best_feat] <= best_bin
        l_idx = idx[go_l]
        r_idx = idx[~go_l]
        if l_idx.size < min_samples_leaf or r_idx.size < min_samples_leaf:
            return nid

        if importances is not None:
            importances[best_feat] += best_gain
        feat_l[nid] = best_feat
        thresh_l[nid] = float(edges_list[best_feat][best_bin])
        left_l[nid] = _build(l_idx, depth + 1)
        right_l[nid] = _build(r_idx, depth + 1)
        return nid

    _build(sample_idx, 0)
    return _FlatTree(
        feat=np.asarray(feat_l, dtype=np.int32),
        thresh=np.asarray(thresh_l, dtype=np.float32),
        left=np.asarray(left_l, dtype=np.int32),
        right=np.asarray(right_l, dtype=np.int32),
        value=np.asarray(val_l, dtype=np.float32),
        max_depth=depth_seen,
    )


def _resolve_max_features(max_features: str | float | int, d: int) -> int:
    if isinstance(max_features, str):
        if max_features == "sqrt":
            return max(1, int(round(math.sqrt(d))))
        if max_features == "log2":
            return max(1, int(round(math.log2(max(2, d)))))
        return d
    if isinstance(max_features, float) and 0.0 < max_features <= 1.0:
        return max(1, int(round(d * max_features)))
    return max(1, min(d, int(max_features)))


# ------------------------------------------------------------------ Forest & Boosting Models
class RandomForestModel:
    """Bagged CART ensemble (`is_classifier=True` outputs clipped probability in `[0, 1]`)."""

    def __init__(
        self,
        *,
        n_estimators: int = 80,
        max_depth: int = 7,
        min_samples_leaf: int = 4,
        max_features: str | float | int = "sqrt",
        max_bins: int = 24,
        bootstrap: bool = True,
        extra_random: bool = False,
        extra_splits: int = 2,
        is_classifier: bool = False,
        reg_lambda: float = 0.0,
        seed: int = 0,
    ) -> None:
        self.n_estimators = int(n_estimators)
        self.max_depth = int(max_depth)
        self.min_samples_leaf = int(min_samples_leaf)
        self.max_features = max_features
        self.max_bins = int(max_bins)
        self.bootstrap = bool(bootstrap)
        self.extra_random = bool(extra_random)
        self.extra_splits = int(extra_splits)
        self.is_classifier = bool(is_classifier)
        self.reg_lambda = float(reg_lambda)
        self.seed = int(seed)
        self.trees: list[_FlatTree] = []
        self.feature_importances_: np.ndarray = np.zeros((0,), dtype=np.float64)
        self.n_features_: int = 0
        self.fallback_value_: float = 0.0

    def fit(self, X: np.ndarray, y: np.ndarray) -> "RandomForestModel":
        Xa = np.nan_to_num(np.asarray(X, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        ya = np.asarray(y, dtype=np.float64).ravel()
        n, d = Xa.shape
        self.n_features_ = d
        self.fallback_value_ = float(ya.mean()) if n > 0 else 0.0
        self.trees = []
        imp = np.zeros((d,), dtype=np.float64)
        if n == 0 or d == 0:
            self.feature_importances_ = imp
            return self
        edges = _compute_bin_edges(Xa, max_bins=self.max_bins)
        xb = _digitize_matrix(Xa, edges)
        mf = _resolve_max_features(self.max_features, d)
        rng = np.random.default_rng(self.seed)
        all_idx = np.arange(n, dtype=np.int32)
        for _ in range(self.n_estimators):
            idx = rng.integers(0, n, size=n, dtype=np.int32) if self.bootstrap else all_idx
            self.trees.append(
                _fit_cart_tree(
                    xb,
                    edges,
                    ya,
                    None,
                    idx,
                    rng,
                    max_depth=self.max_depth,
                    min_samples_leaf=self.min_samples_leaf,
                    max_features=mf,
                    reg_lambda=self.reg_lambda,
                    extra_random=self.extra_random,
                    extra_splits=self.extra_splits,
                    importances=imp,
                )
            )
        tot_imp = float(imp.sum())
        self.feature_importances_ = (imp / tot_imp) if tot_imp > 1e-12 else imp
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        Xa = np.nan_to_num(np.asarray(X, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        if Xa.ndim == 1:
            Xa = Xa[None, :]
        if not self.trees:
            return np.full((Xa.shape[0],), self.fallback_value_, dtype=np.float64)
        acc = np.zeros((Xa.shape[0],), dtype=np.float64)
        for tr in self.trees:
            acc += tr.predict(Xa)
        acc /= float(len(self.trees))
        if self.is_classifier:
            return np.clip(acc, 0.0, 1.0)
        return acc

    def predict_with_std(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return `(mean, std)` across trees for epistemic uncertainty-aware routing/search."""
        Xa = np.nan_to_num(np.asarray(X, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        if Xa.ndim == 1:
            Xa = Xa[None, :]
        if not self.trees:
            m = np.full((Xa.shape[0],), self.fallback_value_, dtype=np.float64)
            return m, np.zeros_like(m)
        preds = np.stack([tr.predict(Xa) for tr in self.trees], axis=0)
        mean = preds.mean(axis=0)
        std = preds.std(axis=0)
        if self.is_classifier:
            mean = np.clip(mean, 0.0, 1.0)
        return mean, std

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload: dict[str, Any] = {
            "kind": np.array("rf"),
            "meta": np.array([len(self.trees), self.n_features_, int(self.is_classifier)], dtype=np.int32),
            "fallback": np.array([self.fallback_value_], dtype=np.float64),
            "importances": self.feature_importances_,
            "depths": np.array([t.max_depth for t in self.trees], dtype=np.int32),
        }
        for i, t in enumerate(self.trees):
            payload[f"f_{i}"] = t.feat
            payload[f"t_{i}"] = t.thresh
            payload[f"l_{i}"] = t.left
            payload[f"r_{i}"] = t.right
            payload[f"v_{i}"] = t.value
        np.savez_compressed(path, **payload)

    @classmethod
    def load(cls, path: Path) -> "RandomForestModel":
        d = np.load(path, allow_pickle=False)
        n_trees, n_feat, is_cls = (int(x) for x in d["meta"])
        m = cls(n_estimators=n_trees, is_classifier=bool(is_cls))
        m.n_features_ = n_feat
        m.fallback_value_ = float(d["fallback"][0])
        m.feature_importances_ = d["importances"].astype(np.float64)
        depths = d["depths"]
        m.trees = [
            _FlatTree(d[f"f_{i}"], d[f"t_{i}"], d[f"l_{i}"], d[f"r_{i}"], d[f"v_{i}"], int(depths[i]))
            for i in range(n_trees)
        ]
        return m


class ExtraTreesModel(RandomForestModel):
    """Extremely Randomized Trees (unbootstrapped or subsampled randomized threshold splits)."""

    def __init__(self, *, extra_splits: int = 2, bootstrap: bool = False, **kwargs: Any) -> None:
        kwargs["extra_random"] = True
        kwargs["extra_splits"] = extra_splits
        kwargs["bootstrap"] = bootstrap
        super().__init__(**kwargs)


class GradientBoostedTreesModel:
    """Shallow shrinkage CART booster (`loss='mse'` for regression, `loss='logloss'` for binary prob)."""

    def __init__(
        self,
        *,
        n_estimators: int = 80,
        learning_rate: float = 0.08,
        max_depth: int = 4,
        min_samples_leaf: int = 6,
        subsample: float = 0.8,
        colsample: float = 0.8,
        reg_lambda: float = 2.0,
        max_bins: int = 24,
        loss: str = "mse",  # "mse" | "logloss"
        seed: int = 0,
    ) -> None:
        self.n_estimators = int(n_estimators)
        self.learning_rate = float(learning_rate)
        self.max_depth = int(max_depth)
        self.min_samples_leaf = int(min_samples_leaf)
        self.subsample = float(subsample)
        self.colsample = float(colsample)
        self.reg_lambda = float(reg_lambda)
        self.max_bins = int(max_bins)
        self.loss = str(loss)
        self.seed = int(seed)
        self.base_score_: float = 0.0
        self.trees: list[_FlatTree] = []
        self.feature_importances_: np.ndarray = np.zeros((0,), dtype=np.float64)
        self.n_features_: int = 0

    def fit(self, X: np.ndarray, y: np.ndarray) -> "GradientBoostedTreesModel":
        Xa = np.nan_to_num(np.asarray(X, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        ya = np.asarray(y, dtype=np.float64).ravel()
        n, d = Xa.shape
        self.n_features_ = d
        self.trees = []
        imp = np.zeros((d,), dtype=np.float64)
        if n == 0 or d == 0:
            self.base_score_ = 0.0
            self.feature_importances_ = imp
            return self
        mean_y = float(ya.mean())
        if self.loss == "logloss":
            p0 = min(1.0 - 1e-5, max(1e-5, mean_y))
            self.base_score_ = math.log(p0 / (1.0 - p0))
        else:
            self.base_score_ = mean_y
        raw = np.full((n,), self.base_score_, dtype=np.float64)
        edges = _compute_bin_edges(Xa, max_bins=self.max_bins)
        xb = _digitize_matrix(Xa, edges)
        mf = _resolve_max_features(self.colsample, d)
        sub_n = max(1, min(n, int(round(n * self.subsample))))
        rng = np.random.default_rng(self.seed)
        for _ in range(self.n_estimators):
            if self.loss == "logloss":
                p = _sigmoid(raw)
                g = ya - p
                h: np.ndarray | None = np.maximum(1e-4, p * (1.0 - p))
            else:
                g = ya - raw
                h = None
            idx = rng.choice(n, size=sub_n, replace=False).astype(np.int32) if sub_n < n else np.arange(n, dtype=np.int32)
            tr = _fit_cart_tree(
                xb,
                edges,
                g,
                h,
                idx,
                rng,
                max_depth=self.max_depth,
                min_samples_leaf=self.min_samples_leaf,
                max_features=mf,
                reg_lambda=self.reg_lambda,
                importances=imp,
            )
            self.trees.append(tr)
            raw += self.learning_rate * tr.predict(Xa)
        tot_imp = float(imp.sum())
        self.feature_importances_ = (imp / tot_imp) if tot_imp > 1e-12 else imp
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        Xa = np.nan_to_num(np.asarray(X, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        if Xa.ndim == 1:
            Xa = Xa[None, :]
        raw = np.full((Xa.shape[0],), self.base_score_, dtype=np.float64)
        lr = self.learning_rate
        for tr in self.trees:
            raw += lr * tr.predict(Xa)
        return _sigmoid(raw) if self.loss == "logloss" else raw


class LinearRidgeModel:
    """Standardized L2 ridge regressor (or Newton-IRLS L2 logistic classifier) baseline."""

    def __init__(self, *, alpha: float = 5.0, is_classifier: bool = False, max_iter: int = 25) -> None:
        self.alpha = float(alpha)
        self.is_classifier = bool(is_classifier)
        self.max_iter = int(max_iter)
        self.mean_: np.ndarray = np.zeros((0,), dtype=np.float64)
        self.std_: np.ndarray = np.ones((0,), dtype=np.float64)
        self.w_: np.ndarray = np.zeros((0,), dtype=np.float64)
        self.b_: float = 0.0

    def fit(self, X: np.ndarray, y: np.ndarray) -> "LinearRidgeModel":
        Xa = np.nan_to_num(np.asarray(X, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
        ya = np.asarray(y, dtype=np.float64).ravel()
        n, d = Xa.shape
        self.mean_ = Xa.mean(axis=0) if n else np.zeros(d)
        std = Xa.std(axis=0) if n else np.ones(d)
        self.std_ = np.where(std > 1e-6, std, 1.0)
        Xs = (Xa - self.mean_) / self.std_
        if n == 0 or d == 0:
            self.w_ = np.zeros(d)
            self.b_ = 0.0
            return self
        Xb = np.concatenate([Xs, np.ones((n, 1), dtype=np.float64)], axis=1)
        reg = np.eye(d + 1, dtype=np.float64) * self.alpha
        reg[-1, -1] = 1e-6
        if not self.is_classifier:
            theta = np.linalg.solve(Xb.T @ Xb + reg, Xb.T @ ya)
        else:
            theta = np.zeros(d + 1, dtype=np.float64)
            p0 = min(1.0 - 1e-4, max(1e-4, float(ya.mean())))
            theta[-1] = math.log(p0 / (1.0 - p0))
            for _ in range(self.max_iter):
                p = _sigmoid(Xb @ theta)
                w = np.maximum(1e-4, p * (1.0 - p))
                H = (Xb.T * w) @ Xb + reg
                g = Xb.T @ (ya - p) - reg @ theta
                step = np.linalg.solve(H, g)
                theta += step
                if float(np.max(np.abs(step))) < 1e-5:
                    break
        self.w_ = theta[:-1]
        self.b_ = float(theta[-1])
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        Xa = np.nan_to_num(np.asarray(X, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
        if Xa.ndim == 1:
            Xa = Xa[None, :]
        z = ((Xa - self.mean_) / self.std_) @ self.w_ + self.b_
        return _sigmoid(z) if self.is_classifier else z
