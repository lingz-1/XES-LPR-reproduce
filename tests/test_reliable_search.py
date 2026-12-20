import unittest
from types import SimpleNamespace
from unittest.mock import patch
import torch
from experiments.reliable_lpr.adversarial_search import search

MODULE="experiments.reliable_lpr.adversarial_search"

class Adapter:
    weight=torch.zeros(1,1)
    def sample(self,generator,scale):
        return torch.ones_like(self.weight)
    def build(self,delta):
        return SimpleNamespace(n_questions=2,idx=int(delta.item()),update=lambda q,r:(torch.zeros(1,1,1),torch.zeros(1,1,1)))

class SearchTest(unittest.TestCase):
    def run_search(self,objective,accept=True):
        task=SimpleNamespace(task_id="t",questions=["q"],responses=[1])
        state=(torch.zeros(1,1,1),torch.zeros(1,1,1))
        rows=[("t","s",state,torch.tensor([.2]),torch.tensor([True]))]
        constraint=SimpleNamespace(check=lambda model:{"accepted":model.idx==0 or accept})
        policy=SimpleNamespace(choose=lambda *args:None)
        def gain(sim,*args):
            absolute=torch.tensor([.2 if sim.idx==0 else .1])
            relative=torch.tensor([-.1 if sim.idx==0 else .05])
            return {"policy":{"gain":absolute},"relative_gain":relative}
        with patch(MODULE+".Simulator",side_effect=lambda model,*args:model),patch(MODULE+".reference_callback",return_value=None),patch(MODULE+".paired_gain",side_effect=gain) as rollout:
            delta,report=search(Adapter(),constraint,{},{"q":0},[task],{"q"},rows,policy,lambda sim:None,torch.zeros(1,2,1),torch.zeros(1,2,1),torch.Generator(),trials=1,objective=objective)
            return float(delta.item()),report,rollout.call_count
    def test_absolute(self):
        d,r,n=self.run_search("absolute")
        self.assertEqual(d,1)
        self.assertEqual(n,2)
    def test_relative(self):
        d,r,n=self.run_search("relative")
        self.assertEqual(d,0)
        self.assertEqual(n,2)
    def test_reject(self):
        d,r,n=self.run_search("absolute",False)
        self.assertEqual(d,0)
        self.assertEqual(n,1)
        self.assertEqual(r["accepted"],1)

if __name__=="__main__":
    unittest.main()
