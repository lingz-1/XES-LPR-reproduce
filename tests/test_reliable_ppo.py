import unittest
import torch
from experiments.reliable_lpr.ppo import Policy,update,ep_value
from experiments.reliable_lpr.graph_features import prerequisite_matrix

class ReliablePPOTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.links=torch.tensor([[1,0,1],[0,1,1]],dtype=torch.float32)
        self.diag=torch.tensor([[.2,.8],[.7,.3]])
        self.goal=torch.tensor([[True,False],[False,True]])
        self.tried=torch.zeros(2,3,dtype=torch.bool)
    def test_capacity(self):
        a=Policy(self.links)
        b=Policy(self.links,torch.eye(2))
        self.assertEqual(sum(p.numel() for p in a.parameters()),sum(p.numel() for p in b.parameters()))
    def test_vector_time(self):
        for matrix in (None,torch.eye(2)):
            p=Policy(self.links,matrix)
            d,v=p(self.diag,self.goal,self.tried,torch.tensor([0,1]),2)
            for i in range(2):
                one,val=p(self.diag[i:i+1],self.goal[i:i+1],self.tried[i:i+1],i,2)
                torch.testing.assert_close(d.probs[i],one.probs[0])
                torch.testing.assert_close(v[i],val[0])
    def test_update(self):
        for matrix in (None,torch.eye(2)):
            p=Policy(self.links,matrix)
            opt=torch.optim.Adam(p.parameters(),lr=.001)
            records=[]
            with torch.no_grad():
                for t in range(3):
                    d,v=p(self.diag,self.goal,self.tried,t,3)
                    a=torch.tensor([0,1])
                    records.append((self.diag,self.goal,self.tried,a,d.log_prob(a),v,torch.tensor([.1,-.05])))
            before=[x.detach().clone() for x in p.parameters()]
            result=update(p,opt,records,epochs=1,minibatch=4)
            self.assertTrue(torch.isfinite(torch.tensor(result["loss"])))
            self.assertTrue(any(not torch.equal(x,y) for x,y in zip(before,p.parameters())))
    def test_ep_reward_telescopes_and_zero_denominator(self):
        goal=torch.tensor([[True,True],[True,False]])
        initial=torch.tensor([[.2,.8],[.9,.2]])
        middle=torch.tensor([[.6,.8],[.8,.2]])
        final=torch.tensor([[.6,.3],[.7,.2]])
        denom=((initial<.5)&goal).sum(1)
        v0=ep_value(initial,goal,denom)
        v1=ep_value(middle,goal,denom)
        v2=ep_value(final,goal,denom)
        torch.testing.assert_close((v1-v0)+(v2-v1),v2-v0)
        self.assertEqual(float((v2-v0)[0]),0.)
        self.assertEqual(float((v2-v0)[1]),0.)

    def test_action_mask(self):
        links=torch.tensor([[1,0,0,0],[0,1,0,0],[0,0,1,0]],dtype=torch.float32)
        pre=torch.zeros(3,3)
        pre[2,1]=1
        policy=Policy(links,candidate_matrix=pre)
        diag=torch.tensor([[.2,.4,.3]])
        goal=torch.tensor([[False,False,True]])
        tried=torch.zeros(1,4,dtype=torch.bool)
        dist,_=policy(diag,goal,tried,0,3)
        self.assertEqual(float(dist.probs[0,0]),0.)
        self.assertEqual(float(dist.probs[0,3]),0.)
        self.assertGreater(float(dist.probs[0,1]),0.)
        self.assertGreater(float(dist.probs[0,2]),0.)
        tried[0,1]=True
        tried[0,2]=True
        dist,_=policy(diag,goal,tried,1,3)
        self.assertEqual(float(dist.probs[0,0]),0.)
        self.assertEqual(float(dist.probs[0,3]),0.)
    def test_directed_closure(self):
        m=prerequisite_matrix(["a","b","c"],[("a","b"),("b","c")],"cpu")
        self.assertTrue(m[2,0])
        self.assertTrue(m[2,1])
        self.assertFalse(m[0,2])
        self.assertFalse(m.diag().any())

if __name__=="__main__":
    unittest.main()
