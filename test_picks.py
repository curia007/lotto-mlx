import unittest
from unittest.mock import patch
from research import dashboard
from research.picks import distinct_white, ORDER


class Picks(unittest.TestCase):
    def test_identical(self):
        p={n:[5/69]*69 for n in ORDER}
        picks=distinct_white(p)
        self.assertEqual(len(set(map(tuple,picks.values()))),5)
        self.assertEqual(picks['lstm'],[1,2,3,4,5])
        p['mlp'][5]=.2
        self.assertIn(6, distinct_white(p)['mlp'])
        self.assertEqual(len(set().union(*picks.values())),25)

    def test_conflict(self):
        p={n:[0.0]*69 for n in ORDER}
        for i,n in enumerate(ORDER):
            p[n][5*i:5*i+5]=[1.0]*5
        p['lstm'][4]=.6
        p['lstm'][5]=.7
        picks=distinct_white(p)
        self.assertIn(5,picks['lstm'])
        self.assertIn(6,picks['transformer'])

    def test_holdout(self):
        with patch.object(dashboard,'distinct_white',wraps=distinct_white) as check:
            dashboard.historical()
            self.assertEqual(check.call_count,60)
            for call in check.call_args_list:
                selections=distinct_white(*call.args)
                self.assertEqual(len(set().union(*selections.values())),25)
                for pick in selections.values():
                    self.assertEqual(len(set(pick)),5)
                    self.assertTrue(1<=min(pick)<=max(pick)<=69)

    def test_red(self):
        from research.picks import distinct_red
        p={n:[1/26]*26 for n in ORDER}
        self.assertEqual(list(distinct_red(p).values()),[[1],[2],[3],[4],[5]])
        p['mlp'][1]=.3
        self.assertEqual(distinct_red(p)['mlp'],[2])
        with patch.object(dashboard,'distinct_red',wraps=distinct_red) as check:
            rows=dashboard.historical()
            self.assertEqual(check.call_count,60)
            for call in check.call_args_list:
                selected=distinct_red(*call.args)
                self.assertEqual(len({v[0] for v in selected.values()}),5)
            for day in {r['draw'] for r in rows}:
                self.assertLessEqual(sum(r['red_hit'] for r in rows if r['draw']==day),1)
