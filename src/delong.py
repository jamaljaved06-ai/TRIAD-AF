"""Fast DeLong test for two correlated ROC curves.

Implements the algorithm of Sun and Xu, "Fast Implementation of DeLong's Algorithm for Comparing the
Areas Under Correlated Receiver Operating Characteristic Curves", IEEE Signal Processing Letters
21(11):1389-1393, 2014, which computes the DeLong (1988) covariance structure in O(n log n).

The test is paired: both predictors must be evaluated on the same samples in the same order.
"""

import numpy as np
from scipy import stats


def _midrank(x):
    order = np.argsort(x)
    ranked = np.empty(len(x), dtype=float)
    sorted_x = x[order]
    i = 0
    while i < len(x):
        j = i
        while j < len(x) and sorted_x[j] == sorted_x[i]:
            j += 1
        ranked[i:j] = 0.5 * (i + j - 1) + 1
        i = j
    out = np.empty(len(x), dtype=float)
    out[order] = ranked
    return out


def _structural_components(predictions, n_pos):
    """V10 and V01 placement values for each predictor."""
    m, n = n_pos, predictions.shape[1] - n_pos
    pos = predictions[:, :n_pos]
    neg = predictions[:, n_pos:]
    k = predictions.shape[0]

    tx = np.empty([k, m]); ty = np.empty([k, n]); tz = np.empty([k, m + n])
    for r in range(k):
        tx[r] = _midrank(pos[r])
        ty[r] = _midrank(neg[r])
        tz[r] = _midrank(predictions[r])

    auc = (tz[:, :m].sum(axis=1) / m - (m + 1) / 2) / n
    v01 = (tz[:, :m] - tx) / n
    v10 = 1 - (tz[:, m:] - ty) / m
    return auc, v01, v10


def delong_roc_test(y_true, prob_a, prob_b):
    """Two-sided DeLong test that AUC(a) equals AUC(b) on the same samples.

    Returns (auc_a, auc_b, difference, p_value).
    """
    y_true = np.asarray(y_true).astype(int)
    order = np.argsort(-y_true, kind='mergesort')          # positives first, order preserved
    label = y_true[order]
    n_pos = int(label.sum())
    assert 0 < n_pos < len(label), 'both classes must be present'

    predictions = np.vstack([np.asarray(prob_a)[order], np.asarray(prob_b)[order]])
    auc, v01, v10 = _structural_components(predictions, n_pos)

    m, n = n_pos, len(label) - n_pos
    s01 = np.cov(v01)
    s10 = np.cov(v10)
    cov = s01 / m + s10 / n

    contrast = np.array([[1.0, -1.0]])
    var = float((contrast @ cov @ contrast.T).item())
    diff = float(auc[0] - auc[1])
    if var <= 0:
        return float(auc[0]), float(auc[1]), diff, 1.0
    z = diff / np.sqrt(var)
    p = 2 * stats.norm.sf(abs(z))
    return float(auc[0]), float(auc[1]), diff, float(p)


def mcnemar_exact(y_true, pred_a, pred_b):
    """Exact McNemar test on paired binary decisions.

    Returns (n01, n10, p_value), where n01 counts samples a got wrong and b got right,
    and n10 the reverse.
    """
    y_true = np.asarray(y_true).astype(bool)
    a = np.asarray(pred_a).astype(bool)
    b = np.asarray(pred_b).astype(bool)
    a_correct, b_correct = (a == y_true), (b == y_true)
    n01 = int((~a_correct & b_correct).sum())
    n10 = int((a_correct & ~b_correct).sum())
    if n01 + n10 == 0:
        return n01, n10, 1.0
    p = float(stats.binomtest(min(n01, n10), n01 + n10, 0.5).pvalue)
    return n01, n10, min(1.0, p)
