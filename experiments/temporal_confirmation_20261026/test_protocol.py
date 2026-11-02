import unittest
import numpy as np
from run import cohorts,BLOCKS,BUDGETS,shift_pairs

class ConfirmationProtocol(unittest.TestCase):
    def test_people_disjoint(self):
        groups=cohorts();a=set(groups['development']);b=set(groups['confirmation'])
        self.assertEqual(len(a),16);self.assertEqual(len(b),16);self.assertFalse(a&b);self.assertEqual(len(a|b),32)

    def test_all_calibration_precedes_every_block(self):
        for budget in BUDGETS:
            for test in BLOCKS.values():self.assertLess(budget-1,min(test))
        self.assertEqual(len(set(np.concatenate(list(BLOCKS.values())))),30)

    def test_pair_reproducibility_and_limits(self):
        for budget in BUDGETS:
            p=shift_pairs(1,budget,0);np.testing.assert_array_equal(p,shift_pairs(1,budget,0))
            self.assertEqual(len(set(map(tuple,p))),19)
            self.assertTrue(((p[:,0]>0)&(p[:,0]<budget)&(p[:,1]>0)&(p[:,1]<10)).all())

if __name__=='__main__':unittest.main()
