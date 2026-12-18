"""Offline checks. Run python -m unittest -v from Final/."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from evaluate import ROOT, archive, load_scores, summarize, validate_archive
from metrics import metrics
from series_data import parse_ucr_member


class ReportTest(unittest.TestCase):
    def test_replay(self):
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder)
            runs, edges, budgets = archive()
            self.assertEqual(len(runs), 10089)
            self.assertEqual(len(runs[runs.model == 'KAN-AD']), 2349)
            with self.assertRaises(ValueError):
                validate_archive(runs.iloc[1:])
            _, summary, paired = summarize(runs, edges, budgets, out)
            stored = ROOT / 'results'
            self.assertEqual({p.name for p in out.glob('*.csv')},
                             {p.name for p in stored.glob('*.csv')})
            for p in out.glob('*.csv'):
                with self.subTest(file=p.name):
                    pd.testing.assert_frame_equal(pd.read_csv(p), pd.read_csv(stored / p.name),
                                                  check_dtype=False, rtol=1e-7, atol=1e-10)
            self.assertAlmostEqual(summary.loc[('UCR_common','KAN-AD'), 'ap_mean'], .107, places=3)
            self.assertEqual(summary.loc[('NAB','KAN-AD'), 'ap_count'], 3)
            for ds, expected in [('NAB', [.0936,.0284,.1773]), ('UCR_common', [.1018,.0525,.1544])]:
                row = paired[(paired.subset == ds) & (paired.method == 'Forecast-FITS')
                             & (paired.baseline == 'Reconstruction') & (paired.metric == 'event_recall')]
                np.testing.assert_array_equal(row[['difference','lo','hi']].round(4).values, [expected])

    def test_inclusive_labels(self):
        for end in [4, 5]:
            name = f'UCR_Anomaly_FullData/001_UCR_Anomaly_sample_3_4_{end}.txt'
            _, _, labels = parse_ucr_member(name, b'0 1 2 3 4 5')
            np.testing.assert_array_equal(labels, [0, 0, 0, 1, int(end == 5), 0])

    def test_score_import(self):
        with tempfile.TemporaryDirectory() as folder:
            for ds, sid, key in [('NAB','a/b.csv','a__b'), ('UCR','109_1sddb40','1sddb40')]:
                path = Path(folder) / ds / 'seed43'
                path.mkdir(parents=True)
                np.save(path / (key + '_val.npy'), [1., 2.])
                np.save(path / (key + '_test.npy'), [3.])
                _, test = load_scores(folder, ds, sid, 43, 2, 1)
                self.assertEqual(test[0], 3.)
                with self.assertRaises(ValueError):
                    load_scores(folder, ds, sid, 43, 3, 1)
                np.save(path / (key + '_test.npy'), [np.nan])
                with self.assertRaises(ValueError):
                    load_scores(folder, ds, sid, 43, 2, 1)

    def test_no_point_adjustment(self):
        m = metrics(np.array([1,1,1,1]), np.ones(4), np.array([2.,1.,3.,1.]), .99, True)
        self.assertEqual((m['predicted_events'], m['event_tp']), (2, 1))
        self.assertAlmostEqual(m['point_f1'], 2/3)
        self.assertAlmostEqual(m['event_f1'], 2/3)
        self.assertEqual(m['event_recall'], 1.)
