"""Reproduce the report tables offline, or evaluate new KAN-AD exports."""
import argparse
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching
from sklearn.metrics import average_precision_score, precision_recall_fscore_support

from series_data import ROOT, REF, CST, kan_inputs, local_path

Q = [.97, .99, .995]
SEEDS = [42, 43, 44]
KEY = ['dataset', 'series_id', 'model', 'seed', 'q']
COLS = ['ap', 'point_f1', 'event_f1', 'event_recall', 'top1', 'top1_100']


# Point, event and ranking metrics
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


# Score import and archived runs
def new_output(mode):
    folder = ROOT / 'outputs/FITS_final' / (mode + datetime.now().strftime('_%Y%m%d_%H%M%S_%f'))
    folder.mkdir(parents=True)
    return folder


def load_scores(root, dataset, sid, seed, nval, ntest):
    """Support both the historical export and the canonical names."""
    folder = local_path(root) / dataset / f'seed{seed}'
    name = sid.removesuffix('.csv')
    old = name.replace('/', '__') if dataset == 'NAB' else CST[sid]
    pairs = [[folder / f'{stem}_{part}.npy' for part in ('val', 'test')]
             for stem in dict.fromkeys([name, old])]
    found = [pair for pair in pairs if all(p.is_file() for p in pair)]
    if len(found) != 1:
        raise ValueError(f'Expected one complete score pair for {sid} in {folder}, found {len(found)}')
    val, test = [np.load(p, allow_pickle=False) for p in found[0]]
    for path, scores, length in zip(found[0], (val, test), (nval, ntest)):
        if scores.shape != (length,) or not np.isfinite(scores).all():
            raise ValueError(f'Expected {length} finite scores in {path}, got shape {scores.shape}')
    return val, test


def kan_metrics(root):
    rows = []
    for ds, count in [('NAB', 58), ('UCR', 203)]:
        ids = set()
        for sid, x, y, a, b in kan_inputs(ds):
            ids.add(sid)
            for seed in SEEDS:
                val, test = load_scores(root, ds, sid, seed, b-a, len(x)-b)
                rows.extend(evaluate_pair(ds, sid, 'KAN-AD', seed, y[b:], val, test, b-a))
        if len(ids) != count:
            raise ValueError(f'{ds} expected {count} series, found {len(ids)}')
    return pd.DataFrame(rows)


def archive(kan_dir=None):
    runs, edges, budgets = [pd.read_csv(REF / (name + '.csv'))
                            for name in ('per_run', 'edge_error', 'budget_runs')]
    if kan_dir is not None:
        runs = pd.concat([runs[runs.model != 'KAN-AD'], kan_metrics(kan_dir)], ignore_index=True)
    validate_archive(runs)
    return runs, edges, budgets


def validate_archive(runs):
    expected = set()
    for ds, n in [('NAB', 58), ('UCR', 250)]:
        ids = set(runs.loc[runs.dataset == ds, 'series_id'])
        if len(ids) != n or (ds == 'UCR' and not set(CST) <= ids):
            raise ValueError(f'Unexpected IDs for {ds}')
        for sid in ids:
            models = {'Persistence': [0], 'Reconstruction': SEEDS, 'Forecast-FITS': SEEDS,
                      'Recon-LastPos': SEEDS if ds == 'NAB' else [42]}
            if ds == 'NAB' or sid in CST:
                models['KAN-AD'] = SEEDS
            expected.update((ds, sid, model, seed, q) for model, seeds in models.items()
                            for seed in seeds for q in Q)
    if len(runs) != len(expected) or set(runs[KEY].itertuples(index=False, name=None)) != expected:
        raise ValueError('Incomplete or duplicate model, series, seed or quantile coverage')


def subsets(frame):
    nab = frame[frame.dataset == 'NAB']
    ucr = frame[frame.dataset == 'UCR']
    return pd.concat([nab.assign(subset='NAB'),
                      ucr[ucr.series_id.isin(CST)].assign(subset='UCR_common'),
                      ucr[ucr.model != 'KAN-AD'].assign(subset='UCR_full')], ignore_index=True)


def paired_results(positive, columns):
    pairs = [('Forecast-FITS', 'Reconstruction'), ('Forecast-FITS', 'KAN-AD'),
             ('Forecast-FITS', 'Persistence'), ('Recon-LastPos', 'Reconstruction'),
             ('Recon-LastPos', 'Forecast-FITS'), ('KAN-AD', 'Reconstruction')]
    rows = []
    for subset, group in positive[positive.q == .99].groupby('subset'):
        for left, right in pairs:
            frame = group[group.model.isin([left, right])]
            if frame.model.nunique() != 2:
                continue
            # UCR last-position scores only exist for seed 42.
            if left == 'Recon-LastPos' and subset != 'NAB':
                frame = frame[frame.seed == 42]
            means = frame.groupby(['series_id', 'model'])[columns].mean()
            for metric in columns:
                table = means[metric].unstack().dropna()
                if not table.empty:
                    rows.append(dict(subset=subset, method=left, baseline=right, metric=metric,
                                     seeds=','.join(map(str, sorted(set(frame.seed) - {0}))),
                                     **pair_stat(table[left], table[right])))
    return pd.DataFrame(rows)


def summarize(runs, edges, budgets, out):
    if runs.duplicated(KEY).any():
        raise ValueError('Duplicate run keys')
    def save(frame, name):
        frame.to_csv(out / (name + '.csv'), index=False)
        return frame

    d = subsets(runs)
    # Table D1 uses the same fixed boundaries and labels across methods.
    parts = pd.read_csv(REF / 'partitions.csv').assign(model='all')
    selected = runs[['dataset', 'series_id']].drop_duplicates()
    parts = subsets(parts.merge(selected, validate='many_to_one'))
    coverage = parts.groupby(['subset', 'partition'], sort=False).agg(
        observations=('points', 'sum'), positives=('positives', 'sum'),
        with_events=('positives', lambda x: (x > 0).sum()), series=('series_id', 'size'))
    coverage['positive_rate'] = coverage.positives / coverage.observations
    save(coverage.reset_index(), 'partitions')
    cols = [c for c in COLS if c in d]
    idx = ['subset', 'model', 'seed', 'q']
    positive = d[d.positive_points > 0]
    normal = d[d.positive_points == 0]
    by_seed = positive.groupby(idx)[cols].mean()
    by_seed['n_positive'] = positive.groupby(idx).size()
    by_seed['normal_fp_per_1000'] = normal.groupby(idx).false_positives_per_1000.mean()
    by_seed['n_normal'] = normal.groupby(idx).size()
    by_seed = save(by_seed.reset_index(), 'by_seed')
    primary = by_seed[by_seed.q == .99]
    main = save(primary[primary.seed.isin([0, 42])], 'main')
    summary = primary.groupby(['subset','model'])[cols + ['normal_fp_per_1000']].agg(['mean','std','count'])
    summary.columns = ['_'.join(c) for c in summary.columns]
    save(summary.reset_index(), 'seed_stability')
    paired = save(paired_results(positive, cols), 'paired')
    means = positive.groupby(['subset','model','series_id','q'])[cols+['positive_points']].mean().reset_index()
    save(means.groupby(['subset','model','q'])[cols].mean().reset_index(), 'thresholds')
    main_rows = positive[positive.seed.isin([0,42]) & (positive.q == .99)]
    alarm_cols = ['true_events','predicted_events','outside','unmatched_overlap','event_tp']
    alarms = main_rows.groupby(['subset','model'])[alarm_cols].sum()
    assert (alarms.predicted_events == alarms.outside + alarms.unmatched_overlap + alarms.event_tp).all()
    alarms['outside_fraction'] = alarms.outside / alarms.predicted_events.replace(0, np.nan)
    save(alarms.reset_index(), 'alarms')
    ratios = ['edge_over_interior','lastpos_over_forecast']
    edge_stats = edges.groupby('dataset')[ratios].quantile([.25,.5,.75]).rename_axis(['dataset','quantile'])
    save(edge_stats.reset_index(), 'edge_summary')
    ucr = means[(means.q == .99) & means.model.isin(['Reconstruction','Forecast-FITS'])
                & means.subset.isin(['UCR_common','UCR_full'])].copy()
    if ucr.series_id.nunique() == 250:
        cuts = ucr.drop_duplicates('series_id').positive_points.quantile([1/3,2/3]).tolist()
        ucr['length_group'] = pd.cut(ucr.positive_points, [0,*cuts,np.inf])
        g = ucr.groupby(['subset','length_group','model'], observed=True)
        length = g[['ap','top1','top1_100']].mean().join(g.size().rename('series'))
        save(length.reset_index(), 'ucr_length')
    if not budgets.empty:
        study = subsets(budgets.assign(model='Reconstruction')).query('positive_points > 0')
        curve = study.groupby(['subset','budget']).agg(series=('series_id','size'),
            median_mse=('validation_mse','median'), mean_ap=('ap','mean'),
            point_f1=('point_f1','mean'), event_f1=('event_f1','mean')).reset_index()
        save(curve, 'budget_summary')
        changes = []
        for subset, group in study.groupby('subset'):
            p = group.pivot(index='series_id', columns='budget', values=['ap','validation_mse'])
            for lo, hi in [(10,50),(50,100),(100,200),(10,200),(50,200)]:
                lower = p.validation_mse[hi] < p.validation_mse[lo] - 1e-10
                delta = (p.ap[hi] - p.ap[lo])[lower]
                changes.append(dict(subset=subset, start=lo, end=hi, series=len(p), lower_mse=len(delta),
                    unchanged_mse=((p.validation_mse[hi]-p.validation_mse[lo]).abs()<=1e-10).sum(),
                    ap_up=(delta>1e-10).sum(), ap_down=(delta< -1e-10).sum(), tie=(delta.abs()<=1e-10).sum(),
                    **pair_stat(p.ap[hi], p.ap[lo])))
        save(pd.DataFrame(changes), 'budget_directions')
    return main, summary, paired


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--kan-dir', type=Path, help='Replace archived KAN-AD rows with scores from this directory')
    args = parser.parse_args()
    runs, edges, budgets = archive(args.kan_dir)
    out = new_output('rescore' if args.kan_dir else 'replay')
    if args.kan_dir:
        runs.to_csv(out / 'per_run.csv', index=False)
    _, summary, _ = summarize(runs, edges, budgets, out)
    print(summary[['ap_mean','ap_std','event_recall_mean']].round(4))
    print('Results saved in', out)
