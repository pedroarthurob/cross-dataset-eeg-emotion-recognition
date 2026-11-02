import unittest
import numpy as np
from run import presentation_order,CONDITIONS,TEST,shifts,metric,fit_predict

class TemporalProtocol(unittest.TestCase):
    def test_order_uses_presentation_not_video(self):
        rows=[{'Participant_id':'1','Trial':str(40-i),'Experiment_id':str(i+1),'Start_time':str((40-i)*100)} for i in range(40)]
        order,times=presentation_order(rows,1)
        np.testing.assert_array_equal(order,np.arange(39,-1,-1));self.assertTrue((np.diff(times)>0).all())

    def test_forward_and_nested(self):
        for train in CONDITIONS.values():self.assertLess(max(train),min(TEST))
        for a,b in [('first5','first10'),('first10','first20'),('first20','first30')]:self.assertTrue(set(CONDITIONS[a])<set(CONDITIONS[b]))
        self.assertEqual(len(CONDITIONS['recent10']),len(CONDITIONS['first10']))

    def test_circular_shifts(self):
        pairs=shifts(1,0,5);self.assertEqual(len(set(map(tuple,pairs))),19)
        y=np.array([0,1,1,0,1])
        for a,b in pairs:
            self.assertTrue(0<a<5 and 0<b<10)
            yp=np.roll(y,a);np.testing.assert_array_equal(np.bincount(yp),np.bincount(y))
            self.assertEqual(int(np.sum(yp!=np.roll(yp,1))),int(np.sum(y!=np.roll(y,1))))

    def test_single_class_handling(self):
        p,model=fit_predict(np.zeros((58,2)),np.ones(58,dtype=int),np.zeros((10,2)))
        self.assertTrue((p[:,1]==1).all());self.assertIn('fallback',model)
        self.assertIsNone(metric(np.ones(10),p.argmax(1))['balanced_accuracy'])

if __name__=='__main__':unittest.main()
