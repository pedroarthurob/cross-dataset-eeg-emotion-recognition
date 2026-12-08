"""Synthetic participant isolation and validation-only selection checks."""
import importlib.util
from pathlib import Path
import unittest
import numpy as np
import torch

spec=importlib.util.spec_from_file_location('nested_fra_ger',Path(__file__).with_name('run.py'))
run=importlib.util.module_from_spec(spec);spec.loader.exec_module(run)


class NestedTests(unittest.TestCase):
    def test_nested_people_and_sampling_exclude_outer_test(self):
        data={'dataset':np.array([d for d in run.DATASETS for p in range(1,9) for s in range(1,3) for w in range(6)]),
              'person':np.array([p for d in run.DATASETS for p in range(1,9) for s in range(1,3) for w in range(6)]),
              'session':np.array([s for d in run.DATASETS for p in range(1,9) for s in range(1,3) for w in range(6)])}
        for item in run.nested_splits(run.base.make_splits()):
            outer=run.base.test_rows(data,item['outer'])
            for inner in item['inner']:
                val=run.base.test_rows(data,inner)
                self.assertFalse(np.intersect1d(val,outer).size)
                for rows in run.base.training_pools(data,inner).values():
                    self.assertFalse(np.intersect1d(rows,outer).size)
                    self.assertFalse(np.intersect1d(rows,val).size)

    def test_logistic_selection_uses_validation_not_training(self):
        records=[]
        for c in run.C_VALUES:
            for fold in range(2):
                records.append({'candidate':c,'status':'complete','path':f'{c}-{fold}',
                    'history':[{'train':{'selection_score':1 if c==1 else 0},
                                'validation':{'selection_score':0.6 if c==0.01 else 0.4}}]})
        self.assertEqual(run.choose(records,'logistic')['candidate'],0.01)

    def test_mlp_common_epoch_averages_folds_and_seeds(self):
        records=[]
        for decay in run.DECAYS:
            for i in range(4):
                scores=np.full(30,0.4)
                scores[4]=0.6 if decay==run.DECAYS[0] else 0.5
                records.append({'candidate':decay,'status':'complete','path':f'{decay}-{i}',
                    'history':[{'validation':{'selection_score':float(v)}} for v in scores]})
        chosen=run.choose(records,'mlp')
        self.assertEqual(chosen['epoch'],5)
        self.assertEqual(chosen['candidate'],run.DECAYS[0])
        for r in records:
            r['history']=[{'validation':{'selection_score':0.5}} for _ in range(30)]
        self.assertEqual(run.choose(records,'mlp')['epoch'],1)
        self.assertEqual(run.choose(records,'mlp')['candidate'],run.DECAYS[0])

    def test_person_scores_give_equal_weight_to_people_and_bases(self):
        data={'dataset':np.array(['FRA']*30+['GER']*3),'person':np.array([1]*30+[2]*3)}
        y=np.tile([0,1,2],11);pred=y.copy();pred[30:]=[1,2,0]
        scores=run.person_scores(data,np.arange(33),y,pred)
        self.assertEqual(scores['selection_score'],0.5)

    def test_net_shape_dropout_eval_and_cpu_repeatability(self):
        run.seed_everything(8);a=run.SmallNet()
        run.seed_everything(8);b=run.SmallNet()
        x=torch.ones(7,310)
        a.eval();b.eval()
        torch.testing.assert_close(a(x),b(x),rtol=0,atol=0)
        self.assertEqual(a(x).shape,(7,3))
        a.train();self.assertFalse(torch.equal(a(x),a(x)))


if __name__=='__main__':unittest.main()
