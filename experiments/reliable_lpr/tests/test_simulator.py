import unittest
import torch
from torch import nn
from experiments.reliable_lpr.simulator import Simulator

class Toy(nn.Module):
    def __init__(self):
        super().__init__()
        self.n_questions=4
        self.head=nn.Linear(1,4)
        with torch.no_grad():
            self.head.weight.fill_(1)
            self.head.bias.zero_()
    def score(self,h,q):
        return (h*self.head.weight[q]).sum(-1)+self.head.bias[q]
    def update(self,q,r,state=None):
        h=torch.zeros(1,q.shape[0],1) if state is None else state[0]
        h=h+(2*r.float()-1).sum(1).reshape(1,-1,1)
        return h,torch.zeros_like(h)

class TestSimulator(unittest.TestCase):
    def setUp(self):
        self.model=Toy()
        self.mapping={"a":0,"b":1,"c":2}
        self.protocol={"practice":["a","b"],"probes":{"k":["c"]}}
        self.sim=Simulator(self.model,self.mapping,self.protocol,"cpu")
        self.state=(torch.zeros(1,2,1),torch.zeros(1,2,1))
    def test_overlap(self):
        with self.assertRaises(ValueError):
            Simulator(self.model,self.mapping,{"practice":["c"],"probes":{"k":["c"]}},"cpu")
    def test_feedback(self):
        s,d,y=self.sim.step(self.state,torch.tensor([0,1]),torch.tensor([.1,.9]))
        self.assertEqual(y.tolist(),[1,0])
        torch.testing.assert_close(d[:,0],torch.tensor([1.,-1.]).sigmoid())
        self.assertTrue(torch.equal(self.state[0],torch.zeros_like(self.state[0])))
    def test_illegal_action(self):
        with self.assertRaises(ValueError):
            self.sim.step(self.state,torch.tensor([0,2]),torch.tensor([.1,.9]))
    def test_invalid_uniform(self):
        with self.assertRaises(ValueError):
            self.sim.step(self.state,torch.tensor([0,1]),torch.tensor([.1,1.]))
    def test_batch_parity(self):
        a=torch.tensor([0,1]);u=torch.tensor([.1,.9])
        _,d,y=self.sim.step(self.state,a,u)
        for i in range(2):
            _,di,yi=self.sim.step(tuple(x[:,i:i+1] for x in self.state),a[i:i+1],u[i:i+1])
            torch.testing.assert_close(di,d[i:i+1])
            torch.testing.assert_close(yi,y[i:i+1])

if __name__=="__main__":
    unittest.main()
