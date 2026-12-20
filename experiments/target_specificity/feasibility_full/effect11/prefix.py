from pathlib import Path
import sys,torch,numpy as np
o=Path(__file__).resolve().parent
p=o.parents[5]/'XES-LPR-reproduce/artifacts/ppo20_qdkt_v2'
sys.path.insert(0,str(p))
from sample_eval import Simulator,get_adapter,Public,load_model,draws,play,seeds
@torch.no_grad()
def run():
 e=Simulator(get_adapter(),'valid')
 pub=Public(e)
 for fb in ('threshold','bernoulli'):
    paths=[]; results=[]
    for s in seeds:
        u=None if fb=='threshold' else draws(e.tasks,s)
        for seed in seeds:
            net=load_model(seed,0)
            gen=torch.Generator().manual_seed(10000+s)
            pieces=[play(e,pub,ix,net,0,False,None if u is None else u[ix],gen) for ix in torch.arange(len(e.tasks)).split(64)]
            paths.append(torch.cat([x[1] for x in pieces]))
            results.append(torch.cat([x[0][:,:2] for x in pieces]))
            print(fb,s,seed,results[-1].mean(0),flush=True)
    np.savez(o/(fb+'.npz'),paths=torch.stack(paths).numpy(),results=torch.stack(results).numpy())
    print('mean',torch.stack(results).mean((0,1)),flush=True)
if __name__=='__main__':run()
