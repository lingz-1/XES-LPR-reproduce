import unittest
import sys
from types import SimpleNamespace
from unittest.mock import patch
import torch
from experiments.reliable_lpr.protocol import partition
from experiments.reliable_lpr.robust_ppo import robust_update
from experiments.reliable_lpr.ppo import Policy

class IntegrationTest(unittest.TestCase):
    def test_partition(self):
        module=SimpleNamespace(build_pools=lambda *args,**kwargs:({"a":["q2"]},{"a":["q1"]}))
        with patch.dict(sys.modules,{"probe_selection":module}):
            p=partition({"q1":["a"],"q2":["a"],"q3":["b"]},{"q1":2,"q2":3,"q3":1},{})
        self.assertEqual(p["practice"],["q2","q3"])
        self.assertEqual(p["probes"],{"a":["q1"]})
        self.assertEqual(p["coverage"]["excluded_diagnostic_kcs"],["b"])
    def test_robust_update(self):
        from test_reliable_dynamics import ToyKT
        from experiments.reliable_lpr.transition_adapter import TransitionAdapter
        from experiments.reliable_lpr.historical_constraint import HistoricalConstraint
        from experiments.reliable_lpr.simulator import Simulator
        from experiments.reliable_lpr.reference_policy import ReferencePolicy
        model=ToyKT()
        model.n_questions=3
        model.update=lambda q,r,state=None:model.encode(q,r,state)[1]
        # Bind update as a class method so deepcopy uses the candidate instance.
        del model.update
        with patch.object(ToyKT,"update",lambda self,q,r,state=None:self.encode(q,r,state)[1],create=True):
            mapping={"q0":0,"q1":1,"q2":2}
            protocol={"practice":["q0","q1"],"probes":{"a":["q2"]},"practice_by_kc":{"a":["q0","q1"]}}
            sim=Simulator(model,mapping,protocol,"cpu")
            task=SimpleNamespace(task_id="t",student_id="s",questions=["q0"],responses=[1],targets=["a"])
            state=model.update(torch.tensor([[0]]),torch.tensor([[1]]))
            rows=[("t","s",state,sim.diagnose(state)[0],torch.tensor([True]))]*2
            q=torch.tensor([[0,1,2]]);r=torch.tensor([[1,0,1]])
            constraint=HistoricalConstraint(model,[(q,r,torch.ones(1,2,dtype=torch.bool),torch.zeros(1,2,dtype=torch.long))])
            adapter=TransitionAdapter(model,rank=1,radius=0.)
            ref=lambda s:ReferencePolicy(s,protocol,[],"mixed")
            policy=Policy(ref(sim).links)
            opt=torch.optim.Adam(policy.parameters(),lr=.001)
            result=robust_update(adapter,constraint,protocol,mapping,[task],set(mapping),rows,policy,opt,ref,torch.Generator().manual_seed(1),horizon=2,search_repeats=1,trials=1,search_generator=torch.Generator().manual_seed(2))
            self.assertEqual(result["selected_delta_norm"],0.)
            self.assertTrue(torch.isfinite(torch.tensor(result["training"]["loss"])))

if __name__=="__main__":
    unittest.main()
