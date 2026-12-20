import unittest
import torch
from torch import nn
from experiments.reliable_lpr.transition_adapter import TransitionAdapter
from experiments.reliable_lpr.historical_constraint import HistoricalConstraint

class ToyKT(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding=nn.Embedding(6,4)
        self.lstm=nn.LSTM(4,4,batch_first=True)
        self.head=nn.Linear(4,3)
    def encode(self,q,r,state=None):
        return self.lstm(self.embedding(q+3*r),state)
    def score(self,h,q):
        return (h*self.head.weight[q]).sum(-1)+self.head.bias[q]

class DynamicsTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.model=ToyKT().eval()
        self.adapter=TransitionAdapter(self.model,rank=2,radius=.05)
        self.rng=torch.Generator().manual_seed(42)
    def test_zero(self):
        model=self.adapter.build(torch.zeros_like(self.adapter.weight))
        for a,b in zip(self.model.parameters(),model.parameters()):
            torch.testing.assert_close(a,b)
    def test_projection(self):
        d=self.adapter.project(torch.randn_like(self.adapter.weight))
        self.assertLessEqual(float(d.norm()),self.adapter.bound+1e-6)
        self.assertLessEqual(int(torch.linalg.matrix_rank(d)),2)
        self.adapter.build(d)
    def test_isolation(self):
        before={k:v.clone() for k,v in self.model.state_dict().items()}
        d=self.adapter.sample(self.rng)
        candidate=self.adapter.build(d)
        for k,v in self.model.state_dict().items():
            torch.testing.assert_close(v,before[k])
            if k!="lstm.weight_hh_l0":
                torch.testing.assert_close(candidate.state_dict()[k],v)
        self.assertFalse(torch.equal(candidate.lstm.weight_hh_l0,self.model.lstm.weight_hh_l0))
    def test_historical_nominal(self):
        q=torch.tensor([[0,1,2],[2,1,0]])
        r=torch.tensor([[1,0,1],[0,1,0]])
        mask=torch.ones(2,2,dtype=torch.bool)
        groups=torch.tensor([[0,1],[1,0]])
        constraint=HistoricalConstraint(self.model,[(q,r,mask,groups)],min_group=1)
        self.assertTrue(constraint.check(self.model)["accepted"])
        candidate=self.adapter.build(torch.zeros_like(self.adapter.weight))
        self.assertTrue(constraint.check(candidate)["accepted"])

if __name__=="__main__":
    unittest.main()
