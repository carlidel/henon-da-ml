"""FLI-threshold and LightGBM survival baselines.

Both predict S_k = P(T >= t_k) per orbit and horizon; predictions are made
monotone in k by a cumulative minimum.

* FLI threshold: one cut on the Birkhoff FLI at the feature horizon per
  horizon, tuned on the training orbits for balanced accuracy (an orbit
  survives iff its FLI is below the cut; NaN counts as chaotic).
* LightGBM: one binary classifier of 1[T >= t_k] per horizon on the
  standardised orbit + map features, up to ``lgbm_rounds`` with early
  stopping on the validation split.
"""

from __future__ import annotations

import logging

import numpy as np


def monotone(s: np.ndarray) -> np.ndarray:
    """Cumulative minimum along the last (horizon) axis."""
    return np.minimum.accumulate(s, axis=-1)


# ---------------------------------------------------------------- FLI threshold
def _balanced_accuracy(pred, y):
    pos, neg = y == 1, y == 0
    tpr = (pred[pos] == 1).mean() if pos.any() else 1.0
    tnr = (pred[neg] == 0).mean() if neg.any() else 1.0
    return 0.5 * (tpr + tnr)


def fit_fli_threshold(fli: np.ndarray, surv: np.ndarray) -> np.ndarray:
    """Cut per horizon maximising balanced accuracy of 'survives iff fli < cut'.

    fli (N,), surv (N, K) 0/1 -> thresholds (K,).
    """
    f = np.where(np.isfinite(fli), fli, np.inf)
    finite = np.isfinite(f)
    cands, inverse = np.unique(f[finite], return_inverse=True)
    mids = np.concatenate([[-np.inf], 0.5 * (cands[1:] + cands[:-1]), [np.inf]])
    if len(cands) == 0:  # no finite FLI: every cut predicts "lost"
        return np.full(surv.shape[1], mids[0])
    out = []
    for k in range(surv.shape[1]):
        y = surv[:, k]
        n_pos, n_neg = int((y == 1).sum()), int((y == 0).sum())
        # cut i keeps the orbits with one of the i smallest FLI values: cumulative
        # counts over the sorted values give every cut in one pass
        pos = np.concatenate([[0], np.cumsum(np.bincount(inverse, weights=y[finite] == 1,
                                                         minlength=len(cands)))])
        neg = np.concatenate([[0], np.cumsum(np.bincount(inverse, weights=y[finite] == 0,
                                                         minlength=len(cands)))])
        tpr = pos / n_pos if n_pos else np.ones_like(pos)
        tnr = (n_neg - neg) / n_neg if n_neg else np.ones_like(neg)
        out.append(mids[int(np.argmax(0.5 * (tpr + tnr)))])
    return np.array(out)


def predict_fli_threshold(fli: np.ndarray, cuts: np.ndarray) -> np.ndarray:
    f = np.where(np.isfinite(fli), fli, np.inf)
    return monotone((f[:, None] < cuts[None, :]).astype(float))


# ---------------------------------------------------------------- LightGBM
def fit_lightgbm(x_train, surv_train, x_val=None, surv_val=None, rounds=500, early_stopping=25,
                 num_leaves=31, seed=0):
    """One classifier per horizon; a constant model when a horizon has one class."""
    import lightgbm as lgb

    log = logging.getLogger(__name__)
    models = []
    for k in range(surv_train.shape[1]):
        log.info("LightGBM horizon %d/%d: %d training rows", k + 1, surv_train.shape[1],
                 len(surv_train))
        y = surv_train[:, k]
        if y.min() == y.max():
            models.append(float(y[0]))
            continue
        params = {"objective": "binary", "learning_rate": 0.05, "num_leaves": num_leaves,
                  "min_data_in_leaf": 5, "feature_fraction": 0.9, "bagging_fraction": 0.9,
                  "bagging_freq": 1, "seed": seed, "verbose": -1, "num_threads": 0}
        dtrain = lgb.Dataset(x_train, y)
        valid_sets, callbacks = [], []
        if x_val is not None and len(x_val) and surv_val[:, k].min() != surv_val[:, k].max():
            valid_sets = [lgb.Dataset(x_val, surv_val[:, k], reference=dtrain)]
            callbacks = [lgb.early_stopping(early_stopping, verbose=False)]
        models.append(lgb.train(params, dtrain, num_boost_round=rounds, valid_sets=valid_sets,
                                callbacks=callbacks))
    return models


def predict_lightgbm(models, x) -> np.ndarray:
    cols = []
    for m in models:
        if isinstance(m, float):
            cols.append(np.full(len(x), m))
        else:
            cols.append(m.predict(x, num_iteration=m.best_iteration or None))
    return monotone(np.column_stack(cols))


def flat_features(lines) -> np.ndarray:
    """(L * R, F + G): orbit features with the pair's map features appended."""
    n_l, n_r, _ = lines.x_orbit.shape
    xm = np.repeat(lines.x_map[:, None, :], n_r, axis=1)
    return np.concatenate([lines.x_orbit, xm], axis=-1).reshape(n_l * n_r, -1)
