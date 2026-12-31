import unittest
from .run import *


class Tests(unittest.TestCase):
    def test_digits(self):
        p=encode(['007','007']).reshape(2,3,10)
        f=forecast('2026-01-01',p,[])
        self.assertEqual(score(f,'070')['hits'],[1]*4)
        self.assertEqual(score(f,'007')['hits'],[3]*4)
        self.assertEqual(score(f,'007')['brier'],[0]*4)
        self.assertNotIn('hits',score(f,None))

    def test_archive(self):
        rows=parse((ROOT/'archive.html').read_text())
        self.assertEqual(rows['Night']['2026-11-09'],'001')
        self.assertEqual(rows['Day']['2026-10-10'],'023')
        for s in HOURS:
            tests=json.loads((ROOT/s/'backtest.json').read_text())
            self.assertEqual(len(tests),60)
            self.assertEqual(tests[0]['weights'],[.5]*3)
            self.assertTrue(np.allclose(np.array([f['probs'] for f in tests]).sum(-1),1))

    def test_unique(self):
        f=forecast('2026-01-02',encode(['007','007']).reshape(2,3,10),[])
        f['probs'].append(f['probs'][0])
        selected=unique_picks(f)
        self.assertEqual(len(set(selected)),5)
        self.assertEqual(selected[0],'007')
        f['selected']=selected
        self.assertEqual(score(f,selected[2])['hits'].count(3),1)
        for s in HOURS:
            held=json.loads((ROOT/s/'mlp_holdout.json').read_text())
            for f in json.loads((ROOT/s/'backtest.json').read_text()):
                f['probs'].append(held[f['draw']])
                self.assertTrue(np.allclose(np.array(f['probs'][-1]).sum(-1),1))
                self.assertEqual(len(set(unique_picks(f))),5)
