"""Portable synthetic tests for the Fox scoring rules. Run python -B test_fox.py."""
import unittest
from decimal import Decimal

import numpy as np
import pandas as pd

import fox_grade
import fox_score
import score


def fixture(grades=(-15, -7, -2, 0, 1, 3, 5, 8)):
    """A small complete panel with all five detection groups and two eligible pairs."""
    grades = np.asarray(grades)
    n = len(grades)
    truth = pd.DataFrame({
        'case': np.arange(n + 4),
        'kind': ['fox'] * n + ['pro', 'pro', 'bot', 'bot'],
        'game_id': list(range(n)) + [n, n, n + 1, n + 1],
        'side': ['B'] * n + ['B', 'W', 'B', 'W'],
        'player': np.arange(n + 4),
        'grade': np.r_[grades, np.full(4, np.nan)],
        'elo': np.r_[fox_grade.anchor(grades), 2900., 3800., 3900., 6350.],
    })
    pred = truth[['case', 'elo']].rename(columns={'elo': 'estimate'})
    pred['p_bot'] = truth.kind.eq('bot').astype(float)
    return truth, pred


class FoxScoreTest(unittest.TestCase):
    def test_grade_grid_and_ties(self):
        grid = fox_grade.anchor(np.arange(-17, 10))
        self.assertEqual(len(grid), 27)
        self.assertTrue((np.diff(grid) > 0).all())
        np.testing.assert_allclose(fox_grade.anchor([-17, 0, 1, 9]), [58.7, 1522.5, 1649., 2873.1])
        np.testing.assert_array_equal(fox_grade.snap(grid), grid)
        for lo, hi in zip(grid, grid[1:]):
            mid = float((Decimal(str(round(float(lo), 1))) + Decimal(str(round(float(hi), 1)))) / 2)
            self.assertEqual(fox_grade.snap(mid), lo)
            self.assertEqual(fox_grade.snap(np.nextafter(mid, -np.inf)), lo)
            self.assertEqual(fox_grade.snap(np.nextafter(mid, np.inf)), hi)
        np.testing.assert_array_equal(fox_grade.snap([-1e6, 1e6]), grid[[0, -1]])

    def test_bad_inputs(self):
        truth, pred = fixture()
        for value in (np.nan, np.inf, -np.inf):
            with self.assertRaises(ValueError):
                fox_grade.snap(value)
        for value in (-18, 10, .5, np.nan, np.inf):
            with self.assertRaises(ValueError):
                fox_grade.anchor(value)
        for field, value in [('estimate', np.nan), ('estimate', np.inf),
                             ('p_bot', .01), ('p_bot', -1.), ('p_bot', 1.01), ('p_bot', np.nan)]:
            bad = pred.copy()
            bad.loc[0, field] = value
            with self.assertRaises(ValueError):
                score.evaluate(truth, bad)
        for bad in (pred.iloc[1:], pd.concat([pred, pred.iloc[:1]]), pred.assign(extra=0)):
            with self.assertRaises(ValueError):
                score.evaluate(truth, bad)
        truth.loc[0, 'elo'] += .5
        with self.assertRaises(ValueError):
            score.evaluate(truth, pred)

    def test_oracle(self):
        truth, pred = fixture()
        report = score.evaluate(truth, pred)
        self.assertAlmostEqual(report['total'], 100.)
        self.assertAlmostEqual(report['base'], 100.)
        self.assertAlmostEqual(report['parts']['fox'], 100.)
        self.assertAlmostEqual(report['metrics']['fox']['slope'], 1.)
        self.assertEqual(report['unweighted_raw_rmse']['all'], 0.)

    def test_one_grade_everywhere(self):
        truth, pred = fixture()
        pred.loc[0, 'estimate'] = fox_grade.anchor(-12)
        pred.loc[4, 'estimate'] = fox_grade.anchor(2)
        # Keep fractional professional and bot estimates unchanged.
        pred.loc[8, 'estimate'] += .25
        pred.loc[10, 'estimate'] -= .75
        changed = pred.iloc[::-1].copy()
        changed.loc[changed.case.lt(8), 'estimate'] += np.arange(8) + 1.
        backup = changed.copy()
        restored = fox_score.canonical(truth, changed)
        pd.testing.assert_frame_equal(restored.sort_values('case'), pred)
        report = score.evaluate(truth, pred)
        self.assertEqual(report, score.evaluate(truth, changed))
        self.assertEqual(score.legacy_evaluate(truth, pred), score.legacy_evaluate(truth, changed))
        self.assertEqual(report['parts'], score.legacy_evaluate(truth, changed)['parts'])
        pd.testing.assert_frame_equal(changed, backup)
        squared = (pred.estimate - truth.elo) ** 2
        for group, rows in [('kyu', slice(0, 4)), ('dan', slice(4, 8)), ('fox', slice(0, 8))]:
            actual = report['metrics'][group]
            expected = np.sqrt(squared.iloc[rows].mean())
            self.assertAlmostEqual(actual['rmse'], expected)
            self.assertAlmostEqual(actual['unweighted_rmse'], expected)
            if group != 'fox':
                self.assertAlmostEqual(actual['raw_rmse'], expected)
        self.assertAlmostEqual(report['unweighted_raw_rmse']['fox'], np.sqrt(squared.iloc[:8].mean()))
        self.assertAlmostEqual(report['unweighted_raw_rmse']['all'], np.sqrt(squared.mean()))
        self.assertEqual(report['metrics']['kyu']['count_2'], 3)
        self.assertEqual(report['metrics']['kyu']['count_4'], 4)
        self.assertEqual(report['metrics']['dan']['count_1'], 4)

    def test_equal_rank_then_player_then_appearance(self):
        truth, pred = fixture([-5, -5, -5, -5, -1, 1])
        # One rank has two players, one playing three times. The other has one player.
        truth.loc[:2, 'player'] = 0
        pred.loc[:1, 'estimate'] = fox_grade.anchor(-4)
        result = score.evaluate(truth, pred)['metrics']['kyu']
        self.assertEqual(result['count_0'], 3)
        self.assertAlmostEqual(result['unweighted_0'], 3 / 5)
        self.assertAlmostEqual(result['within_0'], 1 - .5 * .5 * (2 / 3))
        gap = fox_grade.anchor(-4) - fox_grade.anchor(-5)
        self.assertAlmostEqual(result['rmse'], gap * np.sqrt(1 / 6))
        self.assertAlmostEqual(result['unweighted_rmse'], gap * np.sqrt(2 / 5))

    def test_scale_in_both_directions(self):
        for change in (.1, .25, .5, 1.):
            for k in (1 - change, 1 + change):
                self.assertAlmostEqual(fox_score.scale_factor(k), 1 - change)
        for grades, direction in [([-7, -3, 2, 5], -1), ([-14, -8, 6, 9], 1)]:
            truth, pred = fixture([-12, -6, 3, 7])
            pred.loc[:3, 'estimate'] = fox_grade.anchor(grades)
            report = score.evaluate(truth, pred)
            details = report['metrics']['fox']
            k = np.polyfit(truth.elo.iloc[:4], pred.estimate.iloc[:4], 1)[0]
            self.assertGreater(direction * (k - 1), 0.)
            self.assertAlmostEqual(details['slope'], k)
            self.assertAlmostEqual(details['scale_factor'], 1 - abs(k - 1))
            self.assertGreater(details['scale_deduction'], 0.)
            self.assertAlmostEqual(report['parts']['fox'], details['before_scale'] * details['scale_factor'])

    def test_exact_and_rmse_points(self):
        for name, grade, scale in [('kyu', -10, 130.), ('dan', 3, 115.)]:
            truth, pred = fixture([grade] * 10 + [0, 1])
            previous = -1.
            # All ten target cases have equal weight. Improvement continues past 30%.
            for hits in (0, 3, 4, 6, 9, 10):
                pred.loc[:9, 'estimate'] = fox_grade.anchor([grade] * hits + [grade + 1] * (10 - hits))
                g = truth.iloc[:10].copy().assign(band=grade, estimate=pred.estimate.iloc[:10])
                record = fox_score.group_report(g, name, score.weights)
                self.assertAlmostEqual(record['exact_points'], hits * 10.)
                self.assertGreater(record['exact_points'], previous)
                previous = record['exact_points']
            points = []
            for distant in [grade, grade + 1, grade + 3, 9 if name == 'kyu' else -17]:
                g['estimate'] = fox_grade.anchor(distant)
                rmse = abs(fox_grade.anchor(distant) - fox_grade.anchor(grade))
                points.append(fox_score.group_report(g, name, score.weights)['rmse_points'])
                self.assertAlmostEqual(points[-1], 100 / (1 + (rmse / scale) ** 2))
            self.assertTrue(np.isfinite(points).all() and np.all(np.diff(points) < 0) and points[-1] > 0.)


def main():
    unittest.main(module=__name__, argv=['test_fox.py'])


if __name__ == '__main__':
    main()
