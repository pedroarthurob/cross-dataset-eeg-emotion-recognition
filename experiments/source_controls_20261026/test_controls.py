"""Small mathematical and isolation checks for new experimental helpers."""
import unittest
import numpy as np
from sklearn.preprocessing import StandardScaler
from run import align_target, matrix_power, transform, metrics

class Controls(unittest.TestCase):
    def test_alignment_identity(self):
        x=np.random.RandomState(1).normal(size=(200,8)).astype('float32')
        np.testing.assert_allclose(align_target(x,x),x,atol=1e-6)

    def test_regularized_covariance_mapping(self):
        rng=np.random.RandomState(2)
        source=rng.normal(size=(200,8))*np.arange(1,9)
        target=rng.normal(size=(300,8))+4
        cs=np.cov(source,rowvar=False)+np.eye(8)
        ct=np.cov(target,rowvar=False)+np.eye(8)
        a=matrix_power(ct,-.5)@matrix_power(cs,.5)
        np.testing.assert_allclose(a.T@ct@a,cs,rtol=1e-10,atol=1e-10)
        np.testing.assert_allclose(align_target(source,target).mean(0),source.mean(0),atol=1e-6)

    def test_scaler_never_refits_on_evaluation(self):
        rng=np.random.RandomState(3)
        train=np.exp(rng.normal(size=(100,160))).astype('float32')
        scaler=StandardScaler().fit(transform(train,'ce_logpsd'))
        before=scaler.mean_.copy()
        shifted=transform(train*100,'ce_logpsd',scaler)
        np.testing.assert_array_equal(scaler.mean_,before)
        self.assertGreater(shifted.mean(),3)

    def test_subject_metric_not_pooled(self):
        y=np.array([0,1,0,1,0,1]); p=np.array([0,1,1,0,1,0]); g=np.array(['a','a','b','b','b','b'])
        result=metrics(y,p,g)
        self.assertAlmostEqual(result['balanced_accuracy'],1/3)
        self.assertEqual(result['mean_subject_balanced_accuracy'],.5)

if __name__=='__main__': unittest.main()
