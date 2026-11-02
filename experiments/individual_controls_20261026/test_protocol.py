import unittest
import numpy as np
from run import split_trials,permuted_labels,score

class Protocol(unittest.TestCase):
    def test_split_and_window_disjointness(self):
        y=np.array([0]*14+[1]*26)
        for seed in [8,18,28]:
            train,test=split_trials(y,seed)
            self.assertEqual(len(train),30); self.assertEqual(len(test),10)
            self.assertFalse(set(train)&set(test))
            ids=np.repeat(np.arange(40),58)
            self.assertFalse(np.any(np.isin(ids,train)&np.isin(ids,test)))

    def test_permutation_preserves_counts_and_trial_blocks(self):
        y=np.array([0]*14+[1]*26); train,test=split_trials(y,8)
        yp=permuted_labels(y,train,test,1,8,1)
        self.assertFalse(np.array_equal(y,yp))
        for part in [train,test]: np.testing.assert_array_equal(np.bincount(y[part]),np.bincount(yp[part]))
        windows=np.repeat(yp,58).reshape(40,58)
        self.assertTrue((windows==windows[:,:1]).all())
        np.testing.assert_array_equal(yp,permuted_labels(y,train,test,1,8,1))

    def test_trial_metric_probability_average(self):
        prob=np.tile([.9,.1],(116,1)); prob[58:]=[.2,.8]
        result=score(np.array([0,1]),prob)
        self.assertEqual(result['trial']['samples'],2)
        self.assertEqual(result['trial']['balanced_accuracy'],1)
        self.assertEqual(result['window']['samples'],116)

if __name__=='__main__':unittest.main()
