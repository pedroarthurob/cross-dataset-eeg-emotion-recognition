import importlib.util
from pathlib import Path
import unittest

spec=importlib.util.spec_from_file_location('coral_test',Path(__file__).with_name('run.py'))
r=importlib.util.module_from_spec(spec);spec.loader.exec_module(r)


class CoralTests(unittest.TestCase):
    def test_covariance_formula_and_symmetry(self):
        a=r.np.array([[1.,2.,3.],[4.,1.,6.],[2.,5.,4.],[1.,1.,1.]])
        b=r.np.array([[2.,4.,3.],[3.,2.,4.],[7.,1.,2.]])
        expected=((r.np.cov(a,rowvar=False,ddof=1)-r.np.cov(b,rowvar=False,ddof=1))**2).sum()/(4*9)
        ta,tb=r.torch.tensor(a),r.torch.tensor(b)
        self.assertAlmostEqual(float(r.coral_loss(ta,tb)),expected,places=12)
        self.assertEqual(float(r.coral_loss(ta,ta)),0.)
        self.assertAlmostEqual(float(r.coral_loss(tb,ta)),expected,places=12)
        self.assertAlmostEqual(float(r.coral_loss(ta+10,tb-20)),expected,places=12)
        with self.assertRaises(ValueError):r.coral_loss(ta[:1],tb)

    def test_gradients_on_both_domains(self):
        r.torch.manual_seed(2)
        a=r.torch.randn(4,3,dtype=r.torch.float64,requires_grad=True)
        b=r.torch.randn(5,3,dtype=r.torch.float64,requires_grad=True)
        self.assertTrue(r.torch.autograd.gradcheck(r.coral_loss,(a,b)))
        r.coral_loss(a,b).backward()
        self.assertGreater(float(a.grad.norm()),0.);self.assertGreater(float(b.grad.norm()),0.)

    def test_forward_preserves_original_network(self):
        net=r.engine.SmallNet();x=r.torch.randn(15,310)
        r.engine.seed_everything(8);expected=net(x)
        r.engine.seed_everything(8);actual,hidden=r.forward_hidden(net,x)
        self.assertTrue(r.torch.equal(expected,actual));self.assertEqual(tuple(hidden.shape),(15,64))

    def test_selection_uses_validation_and_prefers_first_tie(self):
        records=[]
        for wd,lam in r.candidates('deep_coral'):
            for i in range(4):
                history=[{'validation':{'selection_score':.4},'train':{'selection_score':.99}} for _ in range(30)]
                history[4]['validation']['selection_score']=.5
                records.append({'candidate':wd,'coral_weight':lam,'status':'complete','history':history,'path':str(i)})
        chosen=r.choose(records,'deep_coral')
        self.assertEqual((chosen['candidate'],chosen['coral_weight'],chosen['epoch']),(.01,.1,5))
        records[-1]['history'][8]['validation']['selection_score']=.9
        chosen=r.choose(records,'deep_coral');self.assertEqual((chosen['candidate'],chosen['coral_weight'],chosen['epoch']),(.001,10.,9))


if __name__=='__main__':unittest.main()
