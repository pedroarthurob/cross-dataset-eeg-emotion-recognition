import importlib.util
from pathlib import Path
import unittest

spec=importlib.util.spec_from_file_location('larger_test',Path(__file__).with_name('run.py'))
run=importlib.util.module_from_spec(spec);spec.loader.exec_module(run)


class ProtocolTests(unittest.TestCase):
    def test_architecture_and_private_adapter(self):
        old_source=(run.OLD/'run.py').read_bytes()
        run.configure()
        self.assertEqual(sum(p.numel() for p in run.LargerNet().parameters()),48259)
        self.assertEqual(tuple(run.LargerNet()(run.torch.zeros(7,310)).shape),(7,3))
        self.assertEqual(run.engine.MAX_EPOCHS,60)
        self.assertEqual(run.engine.OUT,run.OUT)
        self.assertEqual(run.base.HERE,run.ROOT/'experiments/fra_ger_logistic_v1')
        self.assertEqual((run.OLD/'run.py').read_bytes(),old_source)

    def test_validation_only_selection_and_tie(self):
        run.configure();records=[]
        for candidate in run.engine.DECAYS:
            for j in range(4):
                hist=[{'validation':{'selection_score':0.4},'train':{'selection_score':0.99}} for _ in range(60)]
                hist[6]['validation']['selection_score']=0.5
                records.append({'candidate':candidate,'status':'complete','history':hist,'path':str(j)})
        chosen=run.engine.choose(records,'mlp')
        self.assertEqual(chosen['candidate'],0.01);self.assertEqual(chosen['epoch'],7)
        self.assertEqual(chosen['validation_score'],0.5)
        records[-1]['history'][14]['validation']['selection_score']=0.9
        chosen=run.engine.choose(records,'mlp')
        self.assertEqual(chosen['candidate'],0.001);self.assertEqual(chosen['epoch'],15)

    def test_preserved_nested_participants(self):
        import json
        splits=json.loads((run.OLD/'splits.json').read_text())
        run.engine.validate_nested(splits)
        self.assertEqual(len(splits),4)


if __name__=='__main__':unittest.main()
