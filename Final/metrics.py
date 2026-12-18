"""Metrics used for all models in the final comparison."""
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching
from sklearn.metrics import average_precision_score, precision_recall_fscore_support

Q = [.97, .99, .995]

def calibrate_threshold(validation_scores, quantile=.99):
    scores = np.asarray(validation_scores, dtype=np.float64)
    if not scores.size or not np.isfinite(scores).all() or not 0 < quantile < 1:
        raise ValueError("Threshold requires finite validation scores and quantile in (0,1)")
    return float(np.quantile(scores, quantile))


def events(labels):
    mask = np.asarray(labels, dtype=bool)
    differences = np.diff(np.r_[False, mask, False].astype(int))
    return list(zip(np.flatnonzero(differences == 1), np.flatnonzero(differences == -1) - 1))


def evaluate(labels, scores, predictions):
    y, scores, pred = np.asarray(labels), np.asarray(scores), np.asarray(predictions)
    if not (y.ndim == scores.ndim == pred.ndim == 1 and len(y) == len(scores) == len(pred) and len(y)):
        raise ValueError("Labels, scores and predictions must be aligned nonempty vectors")
    if not np.isfinite(scores).all() or not np.isin(y, [0, 1]).all() or not np.isin(pred, [0, 1]).all():
        raise ValueError("Finite scores and binary labels/predictions required")
    precision, recall, f1, _ = precision_recall_fscore_support(y, pred, average="binary", zero_division=0)
    truth_events, pred_events = events(y), events(pred)
    matches = 0
    if truth_events and pred_events:
        # Edges mean any interval intersection. Maximize pair count, NOT overlap length.
        edges = np.array([[a <= d and c <= b for c, d in pred_events] for a, b in truth_events], dtype=np.int8)
        assignment = maximum_bipartite_matching(csr_matrix(edges), perm_type="column")
        matches = int((assignment >= 0).sum())
    event_p = matches / len(pred_events) if pred_events else 0.0
    event_r = matches / len(truth_events) if truth_events else None
    event_f1 = None
    if truth_events:
        event_f1 = 2 * event_p * event_r / (event_p + event_r) if event_p + event_r else 0.0
    false_positives = int(((y == 0) & (pred == 1)).sum())
    return {"ap": float(average_precision_score(y, scores)) if y.any() else None,
            "point_precision": float(precision), "point_recall": float(recall), "point_f1": float(f1),
            "event_precision": event_p if truth_events else None, "event_recall": event_r, "event_f1": event_f1,
            "event_tp": matches, "true_events": len(truth_events), "predicted_events": len(pred_events),
            "positive_points": int(y.sum()), "test_points": len(y), "false_positives": false_positives,
            "false_positives_per_1000": 1000.0 * false_positives / len(y)}

def metrics(y, val, test, q, ucr):
    tau = calibrate_threshold(val, q)
    mask = (test > tau).astype(int)
    m = evaluate(y, test, mask)
    m["outside"] = sum(not y[i:j + 1].any() for i, j in events(mask))
    m["unmatched_overlap"] = m["predicted_events"] - m["outside"] - m["event_tp"]
    m["outside_per_1000"] = 1000.0 * m["outside"] / len(y)
    m["threshold"] = tau
    if ucr:
        top = int(np.argmax(test))
        m["top1"] = int(y[top] == 1)
        m["top1_100"] = int(y[max(0, top - 100):top + 101].any())
    return m

def evaluate_pair(ds, sid, model, seed, y, val, test, v):
    if val.shape != (v,) or test.shape != y.shape or not np.isfinite(test).all():
        raise ValueError((sid, model, val.shape, test.shape))
    return [dict(dataset=ds, series_id=sid, model=model, seed=seed, q=q,
                 **metrics(y, val, test, q, ds == 'UCR')) for q in Q]

def pair_stat(a, b):
    """Paired per-series bootstrap of mean(a - b); 10,000 draws with a fixed seed."""
    delta = (a - b).dropna().sort_index()
    sample = np.random.default_rng(6412).choice(delta.to_numpy(), (10000, len(delta)))
    lo, hi = np.quantile(sample.mean(axis=1), [.025, .975])
    return dict(n=len(delta), difference=delta.mean(), lo=lo, hi=hi, gain=int((delta > .01).sum()),
                loss=int((delta < -.01).sum()), similar=int((abs(delta) <= .01).sum()))
