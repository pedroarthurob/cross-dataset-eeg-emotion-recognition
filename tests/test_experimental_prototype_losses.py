import unittest
import torch
from experiments.reproduction_audit_20261025.prototype_losses import prototype_losses


class PrototypeGradientTests(unittest.TestCase):
    def test_alignment_step_moves_same_class_centers_together(self):
        source=torch.tensor([[0.,0.],[2.,0.]],requires_grad=True)
        target=torch.tensor([[1.,0.],[4.,0.]],requires_grad=True)
        labels=torch.tensor([0,1])
        loss=prototype_losses(source,labels,target,labels)[2]
        gs,gt=torch.autograd.grad(loss,(source,target))
        updated=prototype_losses(source-.1*gs,labels,target-.1*gt,labels)[2]
        self.assertLess(updated.item(),loss.item())

    def test_separation_step_increases_distance(self):
        source=torch.tensor([[0.,0.],[2.,0.]],requires_grad=True)
        target=torch.empty(0,2,requires_grad=True)
        loss=prototype_losses(source,torch.tensor([0,1]),target,torch.empty(0,dtype=torch.long))[0]
        grad,=torch.autograd.grad(loss,source)
        after=source-.1*grad
        self.assertGreater(torch.linalg.vector_norm(after[0]-after[1]).item(),2.)

    def test_missing_target_classes_produce_no_fabricated_alignment(self):
        source=torch.randn(4,3,requires_grad=True)
        target=torch.empty(0,3,requires_grad=True)
        losses=prototype_losses(source,torch.zeros(4,dtype=torch.long),target,torch.empty(0,dtype=torch.long))
        self.assertEqual(sum(losses).item(),0.)
        sum(losses).backward()
        self.assertTrue(torch.isfinite(source.grad).all())

    def test_identical_centers_are_finite(self):
        source=torch.ones(4,3,requires_grad=True)
        target=torch.ones(4,3,requires_grad=True)
        labels=torch.tensor([0,0,1,1])
        sum(prototype_losses(source,labels,target,labels)).backward()
        self.assertTrue(torch.isfinite(source.grad).all())
        self.assertTrue(torch.isfinite(target.grad).all())

if __name__=='__main__': unittest.main()
